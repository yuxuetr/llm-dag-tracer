"""Unit tests for repository classification and zero-weight safetensors header auditing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from transformers import DeepseekV3Config, Qwen2Config

from llm_dag_tracer.repo_probe import (
  classify_repo_files,
  enrich_graph_ir,
  format_unsupported_repo_error,
  load_safetensors_audit,
  parse_generation_info,
  parse_preprocessor_info,
  parse_quantization_dict,
  parse_tokenizer_info,
  probe_repository,
  read_local_safetensors_header,
)
from llm_dag_tracer.tracer import trace_model


def _write_fake_safetensors(
  path: Path,
  tensor_specs: dict[str, tuple[str, list[int], int]],
  metadata: dict[str, str] | None = None,
) -> None:
  """Writes a valid minimal .safetensors header + zero-filled stub payload (tiny size)."""
  header: dict[str, object] = {}
  if metadata is not None:
    header["__metadata__"] = metadata
  offset = 0
  for name, (dtype, shape, nbytes) in tensor_specs.items():
    header[name] = {
      "dtype": dtype,
      "shape": shape,
      "data_offsets": [offset, offset + nbytes],
    }
    offset += nbytes
  header_bytes = json.dumps(header).encode("utf-8")
  # Only header bytes are inspected by read_local_safetensors_header; write header cleanly.
  with path.open("wb") as fh:
    fh.write(struct.pack("<Q", len(header_bytes)))
    fh.write(header_bytes)


@pytest.mark.parametrize(
  "fault",
  [
    None,
    "ignored",
    "ignored_header",
    "changed_total",
    "short_total",
    "wrong_payload_size",
    "offset",
    "truncated",
    "oversized",
    "extra",
  ],
)
def test_hub_stops_at_real_header_boundary(monkeypatch, fault):
  from contextlib import contextmanager

  from llm_dag_tracer import repo_probe as rp

  header = (Path(__file__).parent / "fixtures/headers/qwen2.5-0.5b.json").read_bytes()
  prefix = struct.pack("<Q", len(header))
  reads = []
  revision = "a" * 40

  class Session:
    def get(self, url, *, headers, timeout):
      pytest.fail(f"unbounded response read for {headers.get('range')}")

    @contextmanager
    def stream(self, method, url, *, headers, timeout):
      assert method == "GET" and f"/resolve/{revision}/model.safetensors" in url
      assert headers["Accept-Encoding"] == "identity"
      requested = headers["Range"]
      reads.append(requested)
      start, end = map(int, requested.removeprefix("bytes=").split("-"))
      assert (start, end) in ((0, 7), (8, 32287))
      self.status_code = 200 if fault == "ignored" or (start and fault == "ignored_header") else 206
      self.headers = {"Content-Range": f"bytes {start}-{end}/988097824"}
      if start and fault == "changed_total":
        self.headers = {"Content-Range": f"bytes {start}-{end}/988097825"}
      if fault == "short_total":
        self.headers = {"Content-Range": f"bytes {start}-{end}/7"}
      if fault == "wrong_payload_size":
        self.headers = {"Content-Range": f"bytes {start}-{end}/988097823"}
      if fault == "offset":
        self.headers["Content-Range"] = "bytes 1-8/988097824"
      yield self

    def iter_raw(self):
      assert fault not in ("ignored", "short_total", "offset"), (
        "read a body without validating the range"
      )
      assert len(reads) == 1 or fault not in ("ignored_header", "changed_total")
      if len(reads) == 1:
        yield struct.pack("<Q", 2**40) if fault == "oversized" else prefix
      else:
        yield header[:32]
        yield header[32:-1] if fault == "truncated" else header[32:]
        if fault == "extra":
          yield b"!"

  monkeypatch.setattr("huggingface_hub.utils.get_session", lambda: Session())
  monkeypatch.setattr("huggingface_hub.hf_api.get_session", lambda: Session())
  probe = rp.RepoProbeResult(
    "transformers", "org/model", False, None, frozenset({"model.safetensors"}), revision=revision
  )
  if fault:
    with pytest.raises(ValueError):
      rp._load_safetensors_raw(probe, candidate_keys=set())
    assert len(reads) == (
      2
      if fault in ("truncated", "extra", "ignored_header", "changed_total", "wrong_payload_size")
      else 1
    )
  else:
    audit = rp._load_safetensors_raw(probe, candidate_keys=set())
    assert audit is not None and len(audit.tensors) == 290
    assert reads == ["bytes=0-7", "bytes=8-32287"]


@pytest.mark.parametrize("status", [200, 206])
def test_modelscope_checks_range_before_reading(monkeypatch, status):
  from contextlib import nullcontext

  from llm_dag_tracer import repo_probe as rp

  class Response:
    def __init__(self):
      self.status = status
      self.headers = {"Content-Range": "bytes 0-7/20"}

    def read(self, size):
      assert status == 206 and size == 8
      return b"x" * size

  response = Response()
  monkeypatch.setattr(rp.urllib.request, "urlopen", lambda *a, **kw: nullcontext(response))

  def fetch():
    return rp._http_get_bytes("https://modelscope.cn", headers={"Range": "bytes=0-7"})

  if status == 206:
    assert fetch() == b"x" * 8
  else:
    with pytest.raises(ValueError, match="honor"):
      fetch()


@pytest.mark.parametrize("sharded", [False, True])
def test_hub_request_binds_config_and_headers_to_one_commit(tmp_path, monkeypatch, sharded):
  from types import SimpleNamespace

  from llm_dag_tracer import meta_loader as ml
  from llm_dag_tracer import repo_probe as rp

  repo = "org/moving"
  config = tmp_path / "config.json"
  config.write_text('{"model_type":"qwen2"}')
  shard = "model.safetensors"
  index = tmp_path / "model.safetensors.index.json"
  index.write_text(json.dumps({"weight_map": {"w": shard}}))
  revisions = iter(["a" * 40, "b" * 40, None])
  seen = {}

  class Api:
    def list_repo_files(self, name, *, revision=None):
      seen["files"] = revision
      return [config.name, shard, index.name] if sharded else [config.name, shard]

    def get_sharded_safetensors_metadata(self, *args, **kwargs):
      assert seen["files"] is None, "this endpoint always follows main"
      raise OSError("exercise the index fallback")

  def header(probe, file, **kwargs):
    seen[file] = probe.revision
    return {"w": rp._RawTensorHeader(dtype="float32", shape=[2], nbytes=8, shard=file)}, {}

  monkeypatch.setattr(rp, "_read_remote_safetensors_header", header)

  def download(*, filename, revision=None, **kwargs):
    seen[filename] = revision
    return str(tmp_path / filename)

  def auto_config(name, *, revision=None, **kwargs):
    seen["config"] = revision
    return Qwen2Config()

  monkeypatch.setattr(rp, "HfApi", lambda **kw: Api())
  monkeypatch.setattr(rp, "hf_hub_download", download)
  monkeypatch.setattr(
    ml.hub, "resolve_revision", lambda *a, **kw: SimpleNamespace(resolved=next(revisions))
  )
  monkeypatch.setattr(ml.hub, "cached_file", lambda *a, **kw: str(config))
  monkeypatch.setattr(ml.AutoConfig, "from_pretrained", auto_config)
  for expected in ("a" * 40, "b" * 40, None):
    with rp.repo_session_scope():
      seen.clear()
      probe = probe_repository(repo)
      loaded = ml._load_config_with_source(repo, False)
      audit = rp._load_safetensors_raw(probe, candidate_keys=set())
      assert audit is not None and audit.all_shards_parsed
      assert probe.revision == loaded[-1] == expected
      files = {"files", "config", config.name, shard}
      if sharded:
        files.add(index.name)
      assert seen == dict.fromkeys(files, expected)
      assert probe_repository(tmp_path).revision is None


def test_captured_graph_rejects_unrelated_headers_before_mutation(monkeypatch, tmp_path):
  from dataclasses import replace
  from types import SimpleNamespace

  import torch
  from transformers import Qwen2ForCausalLM

  from llm_dag_tracer import repo_probe as rp

  cfg = Qwen2Config(
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=3,
    vocab_size=128,
    tie_word_embeddings=False,
  )
  with torch.device("meta"):
    reference = Qwen2ForCausalLM(cfg)
  tensors = {}
  offset = 0
  for name, param in reference.named_parameters():
    tensors[name] = SimpleNamespace(
      dtype="F32", shape=list(param.shape), data_offsets=(offset, offset + param.nbytes)
    )
    offset += param.nbytes
  graph = trace_model(cfg, seq_len=4, enrich=False)
  graph.model.model_id = "test/qwen"
  graph.model.source_revision = "a" * 40
  probe = rp.RepoProbeResult(
    repo_kind="transformers",
    source=graph.model.model_id,
    is_local=False,
    local_dir=None,
    revision=graph.model.source_revision,
    files=frozenset({"model.safetensors"}),
  )
  reads = []

  def header(source, file, **kwargs):
    reads.append((source.source, source.revision))
    return rp._convert_hf_file_metadata(file, SimpleNamespace(tensors=tensors, metadata={}))

  monkeypatch.setattr(rp, "_read_remote_safetensors_header", header)
  enriched, warnings = enrich_graph_ir(graph, probe.source, probe=probe)
  assert not warnings and enriched is not None and enriched.safetensors is not None
  coverage = enriched.safetensors.coverage
  assert coverage is not None and coverage.verified_params == offset // 4
  saved = graph.model_dump()
  for other in (
    replace(probe, source="test/other"),
    replace(probe, revision="b" * 40),
    replace(probe, revision=None),
    probe_repository(tmp_path),
  ):
    with pytest.raises(ValueError, match="source"):
      enrich_graph_ir(graph, other.source, probe=other)
    with pytest.raises(ValueError, match="source"):
      load_safetensors_audit(other, graph)
    assert graph.model_dump() == saved
  assert reads == [(probe.source, probe.revision)]


@pytest.mark.parametrize("aggregate", [False, True])
@pytest.mark.parametrize("fault", ["missing", "duplicate", "swapped", "extra", "duplicate_index"])
def test_remote_index_owns_each_observed_tensor(tmp_path, monkeypatch, aggregate, fault):
  from types import SimpleNamespace

  from llm_dag_tracer import repo_probe as rp

  index = tmp_path / "model.safetensors.index.json"
  weights = {"a": "one.safetensors", "b": "two.safetensors"}
  index.write_text(json.dumps({"weight_map": weights}))
  probe = rp.RepoProbeResult(
    "transformers",
    "org/model",
    False,
    None,
    frozenset([index.name, *weights.values()]),
    revision=None if aggregate else "a" * 40,
  )
  headers = {"one.safetensors": ["a"], "two.safetensors": ["b"]}

  class Api:
    def parse_safetensors_file_metadata(self, repo, shard, **kwargs):
      names = headers[shard]
      tensors = {
        name: SimpleNamespace(dtype="F32", shape=[1], data_offsets=(4 * i, 4 * i + 4))
        for i, name in enumerate(names)
      }
      return SimpleNamespace(metadata={}, tensors=tensors)

    def get_sharded_safetensors_metadata(self, repo, **kwargs):
      files = {s: self.parse_safetensors_file_metadata(repo, s) for s in headers}
      derived = {k: s for s, keys in headers.items() for k in keys}
      return SimpleNamespace(metadata={}, files_metadata=files, weight_map=derived)

  monkeypatch.setattr(rp, "HfApi", lambda **kw: Api())

  def header(source, file, **kwargs):
    return rp._convert_hf_file_metadata(
      file, Api().parse_safetensors_file_metadata(source.source, file)
    )

  monkeypatch.setattr(rp, "_read_remote_safetensors_header", header)
  monkeypatch.setattr(rp, "hf_hub_download", lambda **kw: str(index))

  def load():
    return rp._load_safetensors_raw(probe, candidate_keys=set(), all_shards=True)

  valid = load()
  assert valid is not None and valid.all_shards_parsed and valid.tensors.keys() == weights.keys()
  if fault == "duplicate_index":
    index.write_text(
      '{"weight_map":{"a":"bad.safetensors","a":"one.safetensors","b":"two.safetensors"}}'
    )
  elif fault == "swapped":
    headers["one.safetensors"], headers["two.safetensors"] = ["b"], ["a"]
  else:
    headers["two.safetensors"] = {"missing": [], "duplicate": ["a", "b"], "extra": ["b", "c"]}[
      fault
    ]
  with pytest.raises(ValueError, match="shard|duplicate"):
    load()


def test_cached_shards_reject_duplicate_without_poisoning_retry(tmp_path, monkeypatch):
  from llm_dag_tracer import repo_probe as rp

  index = tmp_path / "model.safetensors.index.json"
  index.write_text('{"weight_map":{"w":"one.safetensors","v":"two.safetensors"}}')
  probe = rp.RepoProbeResult(
    "transformers", "org/model", False, None, frozenset([index.name]), hub="modelscope"
  )
  monkeypatch.setattr(rp, "_http_get_bytes", lambda *a, **kw: index.read_bytes())
  specs = {"w": ("F32", [1], 4)}
  _write_fake_safetensors(tmp_path / "one.safetensors", specs)
  monkeypatch.setattr(
    rp,
    "_read_remote_safetensors_header",
    lambda probe, file, **kw: read_local_safetensors_header(tmp_path / file),
  )
  with rp.repo_session_scope():

    def load():
      return rp._load_safetensors_raw(probe, candidate_keys=set(), all_shards=True)

    partial = load()
    assert partial is not None and partial.parsed_shards == 1 and not partial.all_shards_parsed
    other = tmp_path / "two.safetensors"
    _write_fake_safetensors(other, specs)
    with pytest.raises(ValueError, match="shard"):
      load()
    assert partial.tensors["w"].shard == "one.safetensors"
    _write_fake_safetensors(other, {"v": ("F32", [1], 4)})
    complete = load()
    assert (
      complete is not None and complete.all_shards_parsed and set(complete.tensors) == {"w", "v"}
    )


def test_classify_repo_kinds_and_diffusers_components(tmp_path: Path) -> None:
  assert classify_repo_files({"config.json", "model.safetensors"}) == "transformers"
  assert classify_repo_files({"adapter_config.json", "adapter_model.safetensors"}) == "peft_adapter"
  assert classify_repo_files({"model_index.json"}) == "diffusers"
  assert classify_repo_files({"qwen-q4_k_m.gguf"}) == "gguf"
  assert classify_repo_files({"README.md"}) == "unknown"

  diff_dir = tmp_path / "flux_mock"
  diff_dir.mkdir()
  (diff_dir / "model_index.json").write_text(
    json.dumps(
      {
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
      }
    ),
    encoding="utf-8",
  )
  probe = probe_repository(diff_dir)
  assert probe.repo_kind == "diffusers"
  assert probe.diffusers_components == {
    "transformer": "diffusers.FluxTransformer2DModel",
    "vae": "diffusers.AutoencoderKL",
  }
  msg = format_unsupported_repo_error(probe)
  assert "FluxTransformer2DModel" in msg


def test_untied_qwen3_head_and_k_projection_require_direct_evidence(tmp_path: Path) -> None:
  cfg = Path(__file__).parent / "fixtures/upstream/qwen3-8b.json"
  ir = trace_model(cfg, seq_len=8, enrich=False)
  (tmp_path / "config.json").write_bytes(cfg.read_bytes())
  k = "model.layers.0.self_attn.k_proj.weight"
  head = "lm_head.weight"
  params = {w.fqn: w for w in ir.weights if w.kind == "param"}
  specs = {n: ("BF16", w.shape, w.numel * 2) for n, w in params.items()}
  assert specs[k][1] == [1024, 4096]

  def audit():
    _write_fake_safetensors(tmp_path / "model.safetensors", specs)
    report, _ = load_safetensors_audit(probe_repository(tmp_path), ir)
    assert report is not None
    return report

  assert not audit().missing_traced_weights
  specs[k] = ("BF16", [4096, 1024], specs[k][2])
  assert audit().missing_traced_weights == [k]
  assert params[k].checkpoint_status == "shape_mismatch"
  assert params[k].checkpoint_shape == [4096, 1024]
  specs[k] = ("BF16", [1024, 4096], specs[k][2])
  del specs[head]
  assert audit().missing_traced_weights == [head]
  assert params[head].checkpoint_status == "missing"
  assert not params[head].tied_aliases


def test_packed_and_transposed_checkpoint_layouts_are_scoped(tmp_path: Path) -> None:
  from llm_dag_tracer.schema import WeightSpec

  cfg = Qwen2Config(
    hidden_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=64,
    vocab_size=64,
  )
  ir = trace_model(cfg, seq_len=8, enrich=False)
  (tmp_path / "config.json").write_text(cfg.to_json_string())
  ir.model.model_type = "qwen3_vl_moe_text"
  key = "model.layers.0.mlp.experts.gate_up_proj"
  ir.weights = [
    WeightSpec(
      id="w0", fqn=key, kind="param", shape=[4, 128, 32], dtype="bfloat16", numel=16384, bytes=32768
    ),
    WeightSpec(
      id="w1",
      fqn="q_proj.weight",
      kind="param",
      shape=[32, 32],
      dtype="bfloat16",
      numel=1024,
      bytes=2048,
    ),
  ]
  _write_fake_safetensors(
    tmp_path / "model.safetensors",
    {
      key: ("BF16", [4, 32, 128], 32768),
      "q_proj.qweight": ("I32", [4, 32], 512),
    },
  )
  audit, _ = load_safetensors_audit(probe_repository(tmp_path), ir)
  assert audit is not None and audit.coverage is not None
  assert audit.fused_or_packed_traced_weights == 2
  assert audit.coverage.unverified_layout == 2
  assert not audit.missing_traced_weights
  ir.model.model_type = "qwen3_moe"
  audit, _ = load_safetensors_audit(probe_repository(tmp_path), ir)
  assert audit is not None
  assert audit.missing_traced_weights == [key]


def test_single_file_safetensors_audit_tied_lm_head_and_mixed_dtype(tmp_path: Path) -> None:
  cfg = Qwen2Config(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=512,
    tie_word_embeddings=True,
    dtype="bfloat16",
  )
  (tmp_path / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  ir = trace_model(cfg, mode="prefill", seq_len=8, fold_layers=True)

  specs: dict[str, tuple[str, list[int], int]] = {}
  for w in ir.weights:
    if w.kind != "param" or w.fqn == "lm_head.weight":
      continue
    if w.fqn.endswith("q_proj.weight"):
      specs[w.fqn] = ("F8_E4M3", w.shape, w.numel)
      specs[f"{w.fqn}_scale_inv"] = ("F32", [1, 1], 4)
    else:
      specs[w.fqn] = ("BF16", w.shape, w.numel * 2)

  sf_path = tmp_path / "model.safetensors"
  _write_fake_safetensors(sf_path, specs, metadata={"format": "pt"})
  headers, meta = read_local_safetensors_header(sf_path)
  assert meta == {"format": "pt"}
  assert headers["model.layers.0.self_attn.q_proj.weight"].dtype == "float8_e4m3fn"

  probe = probe_repository(tmp_path)
  assert probe.repo_kind == "transformers"
  audit, loaded = load_safetensors_audit(probe, ir)
  assert audit is not None
  assert loaded == ["model.safetensors"]
  assert audit.sharded is False
  assert audit.all_shards_parsed is True
  assert audit.quant_aux_tensor_count == 1
  assert audit.missing_traced_weights == []
  assert audit.tied_traced_weights == 1
  assert audit.lm_head_tied is True
  assert audit.coverage is not None
  assert audit.coverage.verified_params == ir.summary.traced_param_count
  assert any(n.startswith("model.layers.3.") for n in audit.coverage.missing)
  head = next(w for w in ir.weights if w.fqn == "lm_head.weight")
  assert head.tied_aliases == ["model.embed_tokens.weight"]
  assert head.checkpoint_shape == [512, 128]
  embedding = specs.pop("model.embed_tokens.weight")
  specs["lm_head.weight"] = embedding
  _write_fake_safetensors(sf_path, specs)
  reverse, _ = load_safetensors_audit(probe_repository(tmp_path), ir)
  assert reverse is not None
  assert reverse.tied_traced_weights == 1
  assert not reverse.missing_traced_weights
  assert audit.total_bytes == sum(v[2] for v in specs.values())

  q_w = next(w for w in ir.weights if w.fqn.endswith("q_proj.weight"))
  assert q_w.checkpoint_status == "matched"
  assert q_w.checkpoint_dtype == "float8_e4m3fn"
  assert q_w.checkpoint_bytes == q_w.numel

  dtypes = {d.dtype for d in audit.dtype_breakdown}
  assert {"bfloat16", "float8_e4m3fn", "float32"} == dtypes


def test_sharded_safetensors_folded_layer_remap_moe_unstacked_and_mtp_extra(
  tmp_path: Path,
) -> None:
  cfg = DeepseekV3Config(
    hidden_size=128,
    intermediate_size=256,
    moe_intermediate_size=64,
    num_hidden_layers=5,
    first_k_dense_replace=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    kv_lora_rank=32,
    q_lora_rank=48,
    qk_rope_head_dim=16,
    v_head_dim=32,
    qk_nope_head_dim=16,
    n_routed_experts=4,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=2,
    n_shared_experts=1,
    vocab_size=256,
    dtype="bfloat16",
  )
  (tmp_path / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  ir = trace_model(cfg, mode="prefill", seq_len=4, fold_layers=True)
  # Folded layer 0 -> original [0, 1] (dense); folded layer 1 -> original [2, 3, 4] (moe).
  shard1: dict[str, tuple[str, list[int], int]] = {}
  shard2: dict[str, tuple[str, list[int], int]] = {}

  for w in ir.weights:
    if w.kind != "param":
      continue
    mapped = w.fqn.replace("model.layers.1.", "model.layers.2.")
    if mapped.endswith(".experts.gate_up_proj"):
      stem = mapped.removesuffix(".gate_up_proj")
      for e in range(4):
        shard2[f"{stem}.{e}.gate_proj.weight"] = ("F8_E4M3", [64, 128], 64 * 128)
        shard2[f"{stem}.{e}.up_proj.weight"] = ("F8_E4M3", [64, 128], 64 * 128)
        shard2[f"{stem}.{e}.gate_proj.weight_scale_inv"] = ("F32", [1, 1], 4)
    elif mapped.endswith(".experts.down_proj"):
      stem = mapped.removesuffix(".down_proj")
      for e in range(4):
        shard2[f"{stem}.{e}.down_proj.weight"] = ("F8_E4M3", [128, 64], 128 * 64)
    else:
      shard1[mapped] = ("BF16", w.shape, w.numel * 2)

  # Add extra MTP layer index 5 (>= num_hidden_layers=5).
  shard2["model.layers.5.eh_proj.weight"] = ("BF16", [128, 256], 128 * 256 * 2)
  shard2["model.layers.5.enorm.weight"] = ("BF16", [128], 256)

  _write_fake_safetensors(tmp_path / "model-00001-of-00002.safetensors", shard1)
  _write_fake_safetensors(tmp_path / "model-00002-of-00002.safetensors", shard2)
  weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1}
  weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2})
  (tmp_path / "model.safetensors.index.json").write_text(
    json.dumps(
      {
        # Intentionally inflated like real DeepSeek-V3 index.json to verify we prefer data_offsets.
        "metadata": {"total_size": 999_999_999},
        "weight_map": weight_map,
      }
    ),
    encoding="utf-8",
  )

  probe = probe_repository(tmp_path)
  audit, _ = load_safetensors_audit(probe, ir)
  assert audit is not None
  assert audit.sharded is True
  assert audit.num_shards == 2
  assert audit.parsed_shards == 2
  assert audit.all_shards_parsed is True
  assert audit.index_total_size == 999_999_999
  expected_bytes = sum(v[2] for v in shard1.values()) + sum(v[2] for v in shard2.values())
  assert audit.total_bytes == expected_bytes
  assert audit.fused_or_packed_traced_weights >= 2
  assert audit.missing_traced_weights == []
  assert audit.extra_layer_indices == [5]
  assert audit.extra_key_prefixes == {"model.layers.5": 2}
  assert audit.quant_aux_tensor_count == 4
  assert audit.lm_head_tied is False


@pytest.mark.parametrize("bad", [[1, True], [2, "3"], [3, None], -1, False, 1.5, []])
def test_generation_rejects_invalid_stop_sets(bad):
  with pytest.raises(ValueError, match="eos_token_id"):
    parse_generation_info({"eos_token_id": bad})
  assert parse_generation_info({"eos_token_id": None}).eos_token_id == []
  assert parse_generation_info({"eos_token_id": [0, 2]}).eos_token_id == [0, 2]


@pytest.mark.parametrize(
  "raw,expected",
  [
    ({"quant_method": ["fp8"]}, {"quant_method": "unknown", "bits": None}),
    ({"quant_method": "fp8", "bits": -1}, {"bits": None}),
    ({"quant_method": "awq", "bits": 2**32}, {"bits": None}),
    ({"quant_method": "fp8", "bits": True}, {"bits": None}),
    ({"quant_method": "fp8", "bits": 4}, {"bits": None}),
    ({"quant_method": "fp8", "load_in_4bit": True}, {"bits": None}),
    ({"load_in_4bit": "false"}, {"bits": None}),
    ({"load_in_8bit": 1}, {"bits": None}),
    ({"config_groups": {"group": {"weights": {"num_bits": 0}}}}, {"bits": None}),
    (
      {"fmt": {"label": "e4m3"}, "activation_scheme": False},
      {"fmt": None, "activation_scheme": None},
    ),
    ({"quant_method": "fp8", "weight_block_size": [128]}, {"weight_block_size": None}),
    ({"quant_method": "fp8", "weight_block_size": [0, 128]}, {"weight_block_size": None}),
    ({"quant_method": "fp8", "weight_block_size": [128, 128.0]}, {"weight_block_size": None}),
    (
      {"quant_method": "FP8", "weight_block_size": [32, 32], "activation_scheme": "dynamic"},
      {
        "quant_method": "fp8",
        "bits": 8,
        "weight_block_size": [32, 32],
        "activation_scheme": "dynamic",
      },
    ),
    ({"load_in_4bit": True, "bnb_4bit_quant_type": "nf4"}, {"bits": 4, "fmt": "nf4"}),
    ({"quant_method": "awq", "bits": 4, "group_size": -1}, {"bits": 4, "group_size": -1}),
  ],
)
def test_quantization_summary_types(raw, expected):
  result = parse_quantization_dict(raw)
  assert result is not None and result.raw == raw and result.raw is not raw
  assert result.model_dump(include=set(expected)) == expected


def test_p1_auxiliary_metadata_parsers_and_sentinel_sanitization() -> None:
  pre = parse_preprocessor_info(
    {
      "processor_class": "Qwen2_5_VLProcessor",
      "image_processor_type": "Qwen2VLImageProcessor",
      "size": {"longest_edge": 12845056, "shortest_edge": 3136},
      "patch_size": 14,
      "temporal_patch_size": 2,
      "merge_size": 2,
      "do_normalize": True,
      "image_mean": [0.48, 0.45, 0.4],
      "image_std": [0.27, 0.26, 0.27],
    },
    source_file="preprocessor_config.json",
  )
  assert pre.min_pixels == 3136
  assert pre.max_pixels == 12845056
  assert pre.patch_size == 14
  assert pre.merge_size == 2

  gen = parse_generation_info(
    {
      "do_sample": True,
      "temperature": 0.7,
      "top_p": 0.8,
      "top_k": 20,
      "bos_token_id": 151643,
      "eos_token_id": [151645, 151643],
    }
  )
  assert gen.bos_token_id == [151643]
  assert gen.eos_token_id == [151645, 151643]
  assert gen.temperature == 0.7

  # Sentinel 1e30 model_max_length must normalize to None so Rust u64 never overflows.
  tok = parse_tokenizer_info(
    {
      "tokenizer_class": "Qwen2Tokenizer",
      "model_max_length": 1000000000000000019884624838656,
      "eos_token": {"__type": "AddedToken", "content": "<|im_end|>"},
      "added_tokens_decoder": {
        "151643": {"content": "<|endoftext|>", "special": True},
        "151644": {"content": "<|im_start|>", "special": True},
        "151645": {"content": "<|fim_prefix|>", "special": False},
      },
    },
    repo_files=frozenset({"tokenizer_config.json", "chat_template.jinja"}),
  )
  assert tok.model_max_length is None
  assert tok.eos_token == "<|im_end|>"
  assert tok.added_tokens_count == 3
  assert tok.special_tokens_count == 2
  assert tok.special_tokens == ["<|endoftext|>", "<|im_start|>"]
  assert tok.has_chat_template is True


def test_enrich_graph_ir_local_dir_and_corrupt_file_warning_fallback(
  tmp_path: Path,
) -> None:
  cfg = Qwen2Config(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=512,
    dtype="bfloat16",
  )
  (tmp_path / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  (tmp_path / "generation_config.json").write_text(
    json.dumps({"temperature": 0.6, "top_p": 0.95, "eos_token_id": [1, 2]}),
    encoding="utf-8",
  )
  (tmp_path / "tokenizer_config.json").write_text("{not valid json", encoding="utf-8")
  (tmp_path / "preprocessor_config.json").write_text(
    json.dumps(
      {"image_processor_type": "SiglipImageProcessor", "size": {"height": 384, "width": 384}}
    ),
    encoding="utf-8",
  )

  ir = trace_model(cfg, mode="prefill", seq_len=8, fold_layers=True)
  enrichment, warns = enrich_graph_ir(ir, tmp_path)
  assert enrichment is not None
  assert ir.enrichment == enrichment
  assert enrichment.repo_kind == "transformers"
  assert enrichment.generation is not None
  assert enrichment.generation.temperature == 0.6
  assert enrichment.preprocessor is not None
  assert enrichment.preprocessor.size == {"height": 384, "width": 384}
  assert enrichment.tokenizer is None
  assert any("tokenizer_config.json" in w for w in warns)


def test_peft_lora_adapter_chaining_node_annotations_and_dora(
  tmp_path: Path,
) -> None:
  import pytest

  from llm_dag_tracer.exporter import ir_to_model_explorer_graph

  base_dir = tmp_path / "base_qwen"
  base_dir.mkdir()
  cfg = Qwen2Config(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=512,
    dtype="bfloat16",
  )
  (base_dir / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")

  adapter_dir = tmp_path / "lora_qwen"
  adapter_dir.mkdir()
  (adapter_dir / "adapter_config.json").write_text(
    json.dumps(
      {
        "peft_type": "LORA",
        "base_model_name_or_path": str(base_dir),
        "task_type": "CAUSAL_LM",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
        "rank_pattern": {"v_proj": 4},
        "use_dora": True,
      }
    ),
    encoding="utf-8",
  )
  _write_fake_safetensors(
    adapter_dir / "adapter_model.safetensors",
    {
      "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("BF16", [8, 128], 2048),
      "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("BF16", [128, 8], 2048),
    },
  )

  ir = trace_model(adapter_dir, mode="prefill", seq_len=8, fold_layers=True)
  assert ir.model.model_id == "lora_qwen"
  assert ir.enrichment is not None
  assert ir.enrichment.repo_kind == "peft_adapter"
  assert "adapter_config.json" in ir.enrichment.files_loaded
  assert "adapter_model.safetensors" in ir.enrichment.files_loaded

  ad = ir.enrichment.adapter
  assert ad is not None
  assert ad.peft_type == "LORA"
  assert ad.use_dora is True
  assert ad.matched_traced_nodes == 2
  # 4 folded layers * 2 modules per layer = 8 full adapted modules.
  assert ad.matched_full_modules == 8
  # q_proj: [128, 128] r=8 + DoRA out(128) = 8*(128+128)+128 = 2176
  # v_proj: [64, 128]  r=4 + DoRA out(64)  = 4*(128+64)+64   = 832
  expected_per_layer = (8 * (128 + 128) + 128) + (4 * (128 + 64) + 64)
  assert ad.estimated_trainable_params == expected_per_layer * 4
  assert ad.estimated_trainable_bytes == expected_per_layer * 4 * 2
  assert ad.adapter_safetensors_bytes == 4096
  assert ad.adapter_safetensors_tensors == 2

  q_node = next(n for n in ir.nodes if n.label == "q_proj")
  assert q_node.attrs["adapter"] == "DoRA"
  assert q_node.attrs["lora_rank"] == "8"
  assert q_node.attrs["lora_scale"] == "2"

  me = ir_to_model_explorer_graph(ir)
  assert "adapter" in me["groupNodeAttributes"][""]
  me_q = next(n for n in me["nodes"] if n["label"] == "q_proj")
  assert me_q["style"]["borderColor"] == "#6a1b9a"

  # all-linear + missing base_model_name_or_path requires --base-model override.
  orphan_dir = tmp_path / "lora_orphan"
  orphan_dir.mkdir()
  (orphan_dir / "adapter_config.json").write_text(
    json.dumps(
      {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 16,
        "target_modules": "all-linear",
        "exclude_modules": ["down_proj"],
      }
    ),
    encoding="utf-8",
  )
  with pytest.raises(ValueError, match="base_model_name_or_path"):
    trace_model(orphan_dir, mode="prefill", seq_len=8)

  ir_override = trace_model(orphan_dir, mode="prefill", seq_len=8, base_model=base_dir)
  assert ir_override.enrichment is not None
  assert ir_override.enrichment.adapter is not None
  # 7 linear projections per layer (q/k/v/o/gate/up/down) minus down_proj = 6 (lm_head excluded).
  assert ir_override.enrichment.adapter.matched_traced_nodes == 6
  assert ir_override.enrichment.adapter.matched_full_modules == 24


def test_seq2seq_shared_decoder_embed_tokens_tied_audit(tmp_path: Path) -> None:
  from transformers import T5Config

  cfg = T5Config(
    vocab_size=128,
    d_model=32,
    d_kv=8,
    d_ff=64,
    num_layers=3,
    num_decoder_layers=3,
    num_heads=4,
  )
  assert cfg.tie_word_embeddings
  tied_fqns = {
    "encoder.embed_tokens.weight",
    "decoder.embed_tokens.weight",
    "lm_head.weight",
  }

  ir = trace_model(cfg, component="decoder", mode="prefill", seq_len=8, fold_layers=True)
  base_specs: dict[str, tuple[str, list[int], int]] = {
    w.fqn: ("F32", w.shape, w.numel * 4)
    for w in ir.weights
    if w.kind == "param" and w.fqn not in tied_fqns and w.fqn != "shared.weight"
  }

  # Checkpoint deduplicates tied encoder/decoder embeddings + lm_head into `shared.weight`.
  shared_dir = tmp_path / "with_shared"
  shared_dir.mkdir()
  (shared_dir / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  with_shared = dict(base_specs)
  with_shared["shared.weight"] = ("F32", [128, 32], 128 * 32 * 4)
  _write_fake_safetensors(shared_dir / "model.safetensors", with_shared)
  audit_shared, _ = load_safetensors_audit(probe_repository(shared_dir), ir)
  assert audit_shared is not None
  assert audit_shared.missing_traced_weights == []
  assert audit_shared.tied_traced_weights == 3
  statuses = {w.fqn: w.checkpoint_status for w in ir.weights if w.fqn in tied_fqns}
  assert statuses == dict.fromkeys(tied_fqns, "tied")

  # Negative check: without any embedding tensor in checkpoint, decoder embedding stays missing.
  no_emb_dir = tmp_path / "without_shared"
  no_emb_dir.mkdir()
  (no_emb_dir / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  _write_fake_safetensors(no_emb_dir / "model.safetensors", base_specs)
  audit_missing, _ = load_safetensors_audit(probe_repository(no_emb_dir), ir)
  assert audit_missing is not None
  assert "decoder.embed_tokens.weight" in audit_missing.missing_traced_weights


def test_extra_layer_stats_and_index_size_mismatch_ratio(tmp_path: Path) -> None:
  """Verifies per-extra-layer parameter/byte/dtype breakdown and >1% index_total_size ratio."""
  cfg = Qwen2Config(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    dtype="bfloat16",
  )
  ir = trace_model(cfg, mode="prefill", seq_len=8, fold_layers=True)

  shard0_specs: dict[str, tuple[str, list[int], int]] = {}
  for w in ir.weights:
    if w.kind == "param":
      shard0_specs[w.fqn] = ("BF16", w.shape, w.numel * 2)
  # Add synthetic extra MTP layer `model.layers.2` mixing FP8, BF16, FP32 + a quant aux scale tensor.
  shard1_specs: dict[str, tuple[str, list[int], int]] = {
    "model.layers.2.self_attn.q_proj.weight": ("F8_E4M3", [32, 32], 1024),
    "model.layers.2.self_attn.q_proj.weight_scale_inv": ("F32", [1, 1], 4),
    "model.layers.2.embed_tokens.weight": ("BF16", [64, 32], 4096),
    "model.layers.2.mlp.gate.e_score_correction_bias": ("F32", [8], 32),
  }
  actual_total_bytes = sum(b for _, _, b in shard0_specs.values()) + sum(
    b for _, _, b in shard1_specs.values()
  )

  # 1. Inflated index.json (~2.0x) with all_shards=True reports mismatch ratio + exact extra_layer_stats.
  inflated_dir = tmp_path / "inflated"
  inflated_dir.mkdir()
  (inflated_dir / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  _write_fake_safetensors(inflated_dir / "model-00001-of-00002.safetensors", shard0_specs)
  _write_fake_safetensors(inflated_dir / "model-00002-of-00002.safetensors", shard1_specs)
  weight_map = {
    **dict.fromkeys(shard0_specs, "model-00001-of-00002.safetensors"),
    **dict.fromkeys(shard1_specs, "model-00002-of-00002.safetensors"),
  }
  (inflated_dir / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": actual_total_bytes * 2}, "weight_map": weight_map}),
    encoding="utf-8",
  )
  audit, _ = load_safetensors_audit(probe_repository(inflated_dir), ir, all_shards=True)
  assert audit is not None
  assert audit.all_shards_parsed is True
  assert audit.total_bytes == actual_total_bytes
  assert audit.index_size_mismatch_ratio == 2.0
  assert audit.quant_aux_tensor_count == 1
  assert audit.quant_aux_elements == 1
  assert audit.quant_aux_bytes == 4
  assert audit.extra_layer_indices == [2]
  assert len(audit.extra_layer_stats) == 1
  stat = audit.extra_layer_stats[0]
  assert stat.layer_index == 2
  assert stat.prefix == "model.layers.2"
  assert stat.tensor_count == 3  # excludes weight_scale_inv
  assert stat.non_aux_param_count == 32 * 32 + 64 * 32 + 8
  assert stat.bytes == 1024 + 4096 + 32
  assert sum(d.param_count for d in stat.dtype_breakdown) == stat.non_aux_param_count
  assert sum(d.bytes for d in stat.dtype_breakdown) == stat.bytes
  assert [d.dtype for d in stat.dtype_breakdown] == ["bfloat16", "float8_e4m3fn", "float32"]

  # 2. Exact match (and <=1% tolerance) leaves index_size_mismatch_ratio as None.
  exact_dir = tmp_path / "exact"
  exact_dir.mkdir()
  (exact_dir / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  _write_fake_safetensors(exact_dir / "model-00001-of-00002.safetensors", shard0_specs)
  _write_fake_safetensors(exact_dir / "model-00002-of-00002.safetensors", shard1_specs)
  (exact_dir / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": actual_total_bytes}, "weight_map": weight_map}),
    encoding="utf-8",
  )
  audit_exact, _ = load_safetensors_audit(probe_repository(exact_dir), ir, all_shards=True)
  assert audit_exact is not None
  assert audit_exact.index_size_mismatch_ratio is None

  # Within 1% (0.5% delta) also stays None.
  within_1pct = int(actual_total_bytes * 1.005)
  (exact_dir / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": within_1pct}, "weight_map": weight_map}),
    encoding="utf-8",
  )
  audit_tol, _ = load_safetensors_audit(probe_repository(exact_dir), ir, all_shards=True)
  assert audit_tol is not None
  assert audit_tol.index_size_mismatch_ratio is None

  # 3. Single-file checkpoint (no index_total_size) leaves index_size_mismatch_ratio as None.
  single_dir = tmp_path / "single"
  single_dir.mkdir()
  (single_dir / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  _write_fake_safetensors(single_dir / "model.safetensors", shard0_specs)
  audit_single, _ = load_safetensors_audit(probe_repository(single_dir), ir)
  assert audit_single is not None
  assert audit_single.index_size_mismatch_ratio is None
  assert audit_single.extra_layer_stats == []

  # 4. Partial shard parsing (all_shards_parsed=False) must NOT set index_size_mismatch_ratio.
  partial_dir = tmp_path / "partial"
  partial_dir.mkdir()
  (partial_dir / "config.json").write_text(cfg.to_json_string(), encoding="utf-8")
  _write_fake_safetensors(partial_dir / "model-00001-of-00002.safetensors", shard0_specs)
  (partial_dir / "model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": actual_total_bytes * 2}, "weight_map": weight_map}),
    encoding="utf-8",
  )
  audit_partial, _ = load_safetensors_audit(probe_repository(partial_dir), ir, all_shards=True)
  assert audit_partial is not None
  assert audit_partial.all_shards_parsed is False
  assert audit_partial.index_size_mismatch_ratio is None
  assert len(audit_partial.extra_layer_stats) == 1
  assert audit_partial.extra_layer_stats[0].tensor_count == 3
  assert audit_partial.extra_layer_stats[0].non_aux_param_count == 0
  assert audit_partial.quant_aux_tensor_count == 1
  assert audit_partial.quant_aux_elements is None
  assert audit_partial.quant_aux_bytes is None


def test_remote_no_enrich_dispatches_non_transformers_repos(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Verifies --no-enrich still dispatches remote diffusers, lerobot, and peft_adapter repos."""
  from llm_dag_tracer import diffusers_loader, lerobot_loader
  from llm_dag_tracer import tracer as tracer_mod
  from llm_dag_tracer.repo_probe import RepoProbeResult

  # Create real minimal local base Qwen2 dir so tracing completes end-to-end offline.
  base_cfg = Qwen2Config(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    dtype="bfloat16",
  )
  base_dir = tmp_path / "base_qwen"
  base_dir.mkdir()
  (base_dir / "config.json").write_text(base_cfg.to_json_string(), encoding="utf-8")

  def _forbid_enrich(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("enrich_graph_ir must not be called when enrich=False")

  def _forbid_adapter_info(*_args: object, **_kwargs: object) -> object:
    raise AssertionError(
      "load_adapter_info (and safetensors header read) must not run when enrich=False"
    )

  monkeypatch.setattr(tracer_mod, "enrich_graph_ir", _forbid_enrich)
  monkeypatch.setattr(tracer_mod, "load_adapter_info", _forbid_adapter_info)

  real_probe = tracer_mod.probe_repository
  real_read_json = tracer_mod.read_repo_json
  dispatched: list[tuple[str, str]] = []
  read_files: list[str] = []

  def _fake_probe(source: str | Path, *, timeout: float = 15.0) -> RepoProbeResult:
    s = str(source)
    if s == "remote-org/mock-diffusers":
      return RepoProbeResult(
        repo_kind="diffusers",
        source=s,
        is_local=False,
        local_dir=None,
        files=frozenset({"model_index.json", "transformer/config.json"}),
        pipeline_class="MockPipeline",
        diffusers_components={"transformer": "diffusers.MockTransformer"},
      )
    if s == "remote-org/mock-lerobot":
      return RepoProbeResult(
        repo_kind="lerobot",
        source=s,
        is_local=False,
        local_dir=None,
        files=frozenset({"config.json", "model.safetensors"}),
        pipeline_class="lerobot.vqbet",
        lerobot_policy_type="vqbet",
      )
    if s == "remote-org/mock-lora":
      return RepoProbeResult(
        repo_kind="peft_adapter",
        source=s,
        is_local=False,
        local_dir=None,
        files=frozenset({"adapter_config.json", "adapter_model.safetensors"}),
      )
    if s == "remote-org/offline-llm":
      raise OSError("network offline")
    if s == str(base_dir):
      from dataclasses import replace

      return replace(real_probe(source, timeout=timeout), revision="a" * 40)
    return real_probe(source, timeout=timeout)

  def _fake_read_json(
    probe: RepoProbeResult, filename: str, *, timeout: float = 15.0
  ) -> dict[str, object] | None:
    read_files.append(f"{probe.source}:{filename}")
    if probe.source == "remote-org/mock-lora" and filename == "adapter_config.json":
      return {"peft_type": "LORA", "base_model_name_or_path": str(base_dir)}
    return real_read_json(probe, filename, timeout=timeout)

  def _fake_prepare_diffusers(probe: RepoProbeResult, **_kwargs: object) -> tuple[object, str]:
    dispatched.append(("diffusers", probe.source))
    return tracer_mod.prepare_meta_model(base_cfg, seq_len=4), "transformer"

  def _fake_prepare_lerobot(probe: RepoProbeResult, **_kwargs: object) -> object:
    dispatched.append(("lerobot", probe.source))
    return tracer_mod.prepare_meta_model(base_cfg, seq_len=4)

  monkeypatch.setattr(tracer_mod, "probe_repository", _fake_probe)
  monkeypatch.setattr(tracer_mod, "read_repo_json", _fake_read_json)
  monkeypatch.setattr(diffusers_loader, "prepare_diffusers_model", _fake_prepare_diffusers)
  monkeypatch.setattr(lerobot_loader, "prepare_lerobot_model", _fake_prepare_lerobot)

  # 1. Remote Diffusers with enrich=False dispatches to prepare_diffusers_model.
  ir_diff = trace_model("remote-org/mock-diffusers", seq_len=4, enrich=False)
  assert ir_diff.enrichment is None
  assert ("diffusers", "remote-org/mock-diffusers") in dispatched

  # 2. Remote LeRobot with enrich=False dispatches to prepare_lerobot_model.
  ir_lr = trace_model("remote-org/mock-lerobot", seq_len=4, enrich=False)
  assert ir_lr.enrichment is None
  assert ("lerobot", "remote-org/mock-lerobot") in dispatched

  # 3. Remote PEFT adapter with enrich=False resolves base_model via adapter_config.json without safetensors reads.
  ir_lora = trace_model("remote-org/mock-lora", seq_len=4, enrich=False)
  assert ir_lora.enrichment is None
  assert ir_lora.model.model_id == "remote-org/mock-lora"
  assert ir_lora.model.source_revision is None
  assert "remote-org/mock-lora:adapter_config.json" in read_files

  # 4. With explicit base_model override, adapter_config.json isn't even fetched under enrich=False.
  read_files.clear()
  ir_lora_ovr = trace_model("remote-org/mock-lora", base_model=base_dir, seq_len=4, enrich=False)
  assert ir_lora_ovr.enrichment is None
  assert ir_lora_ovr.model.model_id == "remote-org/mock-lora"
  assert ir_lora_ovr.model.source_revision is None
  assert read_files == []

  # 5. Co-located adapter_config.json + preprocessor_config.json on transformers repo stay untouched when enrich=False.
  (base_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
  (base_dir / "preprocessor_config.json").write_text(
    json.dumps({"sampling_rate": 16000}), encoding="utf-8"
  )
  ir_coloc = trace_model(base_dir, component="auto", seq_len=4, enrich=False)
  assert ir_coloc.enrichment is None
  assert not any("preprocessor_config.json" in item for item in read_files)

  # 6. Offline remote probe failure under enrich=False falls back silently to cached config loader.
  real_prepare_meta = tracer_mod.prepare_meta_model

  def _fake_prepare_cached(source: object, **kwargs: object) -> object:
    if source == "remote-org/offline-llm":
      return real_prepare_meta(base_cfg, seq_len=4)
    return real_prepare_meta(source, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(tracer_mod, "prepare_meta_model", _fake_prepare_cached)
  ir_offline = trace_model("remote-org/offline-llm", seq_len=4, enrich=False)
  assert ir_offline.enrichment is None
  assert not any("Skipped repository enrichment" in w for w in ir_offline.trace.warnings)


def test_modelscope_source_parsing_probe_range_read_and_missing_model_type(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  from llm_dag_tracer import repo_probe as rp

  assert rp.parse_modelscope_source(
    "https://www.modelscope.cn/models/GensPI/Motubrain2.0-Base"
  ) == ("GensPI/Motubrain2.0-Base", "master")
  assert rp.parse_modelscope_source(
    "https://modelscope.cn/models/Qwen/Qwen3-8B/files?foo=1#bar"
  ) == ("Qwen/Qwen3-8B", "master")
  assert rp.parse_modelscope_source("https://www.modelscope.cn/models/org/repo/tree/v2.1") == (
    "org/repo",
    "v2.1",
  )
  assert rp.parse_modelscope_source(
    "https://www.modelscope.cn/models/org/repo/file/view/dev/config.json"
  ) == ("org/repo", "dev")
  assert rp.parse_modelscope_source("modelscope:LLM-Research/gemma-3-27b-it") == (
    "LLM-Research/gemma-3-27b-it",
    "master",
  )
  assert rp.parse_modelscope_source("modelscope:org/repo@main") == ("org/repo", "main")
  assert rp.parse_modelscope_source("Qwen/Qwen3-8B") is None
  assert rp.parse_modelscope_source("https://huggingface.co/Qwen/Qwen3-8B") is None
  assert rp.parse_modelscope_source("modelscope:../escape") is None

  # Build a tiny framed safetensors header (zero payload bytes required for Range reads).
  sf_header = json.dumps(
    {
      "__metadata__": {"format": "pt"},
      "model.embed_tokens.weight": {
        "dtype": "BF16",
        "shape": [128, 32],
        "data_offsets": [0, 8192],
      },
      "lm_head.weight": {
        "dtype": "BF16",
        "shape": [128, 32],
        "data_offsets": [8192, 16384],
      },
    }
  ).encode("utf-8")
  sf_prefix = struct.pack("<Q", len(sf_header)) + sf_header

  mini_cfg = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "tie_word_embeddings": False,
  }
  range_calls: list[str] = []

  def _fake_http_get(
    url: str, *, headers: dict[str, str] | None = None, timeout: float = 15.0
  ) -> bytes:
    _ = timeout
    if "api/v1/models/org/ms-qwen/repo/files" in url:
      return json.dumps(
        {
          "Data": {
            "Files": [
              {"Name": "config.json", "Path": "config.json", "Type": "blob"},
              {"Name": "tokenizer_config.json", "Path": "tokenizer_config.json", "Type": "blob"},
              {"Name": "model.safetensors", "Path": "model.safetensors", "Type": "blob"},
            ]
          }
        }
      ).encode("utf-8")
    if "api/v1/models/org/ms-diff/repo/files" in url:
      if "Root=transformer" in url:
        return json.dumps(
          {
            "Data": {
              "Files": [{"Name": "config.json", "Path": "transformer/config.json", "Type": "blob"}]
            }
          }
        ).encode("utf-8")
      return json.dumps(
        {
          "Data": {
            "Files": [
              {"Name": "model_index.json", "Path": "model_index.json", "Type": "blob"},
              {"Name": "transformer", "Path": "transformer", "Type": "tree"},
            ]
          }
        }
      ).encode("utf-8")
    if url.endswith("/org/ms-diff/resolve/master/model_index.json"):
      return json.dumps(
        {
          "_class_name": "FluxPipeline",
          "transformer": ["diffusers", "FluxTransformer2DModel"],
        }
      ).encode("utf-8")
    if url.endswith("/org/ms-qwen/resolve/master/config.json"):
      return json.dumps(mini_cfg).encode("utf-8")
    if url.endswith("/org/ms-qwen/resolve/master/tokenizer_config.json"):
      return json.dumps({"tokenizer_class": "Qwen2TokenizerFast", "model_max_length": 4096}).encode(
        "utf-8"
      )
    if url.endswith("/org/ms-qwen/resolve/master/model.safetensors"):
      rng = (headers or {}).get("Range", "")
      range_calls.append(rng)
      assert rng.startswith("bytes="), f"expected Range header, got {rng!r}"
      start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
      return sf_prefix[int(start_s) : int(end_s) + 1]
    raise AssertionError(f"unexpected URL: {url}")

  def _forbid_hf(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("Hugging Face API must not be called for ModelScope sources")

  monkeypatch.setattr(rp, "_http_get_bytes", _fake_http_get)
  monkeypatch.setattr(rp, "HfApi", _forbid_hf)
  monkeypatch.setattr(rp, "hf_hub_download", _forbid_hf)

  probe = rp.probe_repository("https://www.modelscope.cn/models/org/ms-qwen")
  assert probe.hub == "modelscope"
  assert probe.source == "org/ms-qwen"
  assert probe.revision == "master"
  assert probe.repo_kind == "transformers"

  ir = trace_model("https://www.modelscope.cn/models/org/ms-qwen", seq_len=4, enrich=True)
  assert ir.model.model_id == "org/ms-qwen"
  assert ir.enrichment is not None
  assert ir.enrichment.source == "org/ms-qwen"
  assert ir.enrichment.tokenizer is not None
  assert ir.enrichment.tokenizer.tokenizer_class == "Qwen2TokenizerFast"
  assert ir.enrichment.safetensors is not None
  assert ir.enrichment.safetensors.total_bytes == 16384
  assert ir.enrichment.safetensors.total_tensors == 2
  assert len(range_calls) == 2

  diff_probe = rp.probe_repository("modelscope:org/ms-diff")
  assert diff_probe.hub == "modelscope"
  assert diff_probe.repo_kind == "diffusers"
  assert diff_probe.pipeline_class == "FluxPipeline"
  assert "transformer/config.json" in diff_probe.files

  # Custom standalone config.json without model_type gives an actionable diagnostic.
  custom_dir = tmp_path / "custom_wam"
  custom_dir.mkdir()
  (custom_dir / "config.json").write_text(
    json.dumps({"video_dim": 48, "action_dim": 55, "width": 4096, "depth": 24}),
    encoding="utf-8",
  )
  with pytest.raises(ValueError, match=r"model_type.*trace_nn_module"):
    trace_model(custom_dir, seq_len=4)


def test_hub_token_env_resolution_and_auth_headers(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  from llm_dag_tracer import meta_loader as ml
  from llm_dag_tracer import repo_probe as rp

  for var in (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_READ_TOKEN",
    "MODELSCOPE_API_TOKEN",
    "MODELSCOPE_READ_TOKEN",
  ):
    monkeypatch.delenv(var, raising=False)

  assert rp.resolve_hf_token() is None
  assert rp.resolve_modelscope_token() is None

  # HF precedence: HF_TOKEN > HUGGING_FACE_HUB_TOKEN > HUGGINGFACE_HUB_READ_TOKEN
  monkeypatch.setenv("HUGGINGFACE_HUB_READ_TOKEN", "  hf_read_tok  ")
  assert rp.resolve_hf_token() == "hf_read_tok"
  monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_legacy_tok")
  assert rp.resolve_hf_token() == "hf_legacy_tok"
  monkeypatch.setenv("HF_TOKEN", "hf_primary_tok")
  assert rp.resolve_hf_token() == "hf_primary_tok"
  monkeypatch.setenv("HF_TOKEN", "   ")
  assert rp.resolve_hf_token() == "hf_legacy_tok"

  # ModelScope precedence: MODELSCOPE_API_TOKEN > MODELSCOPE_READ_TOKEN
  monkeypatch.setenv("MODELSCOPE_READ_TOKEN", "  ms_read_tok ")
  assert rp.resolve_modelscope_token() == "ms_read_tok"
  monkeypatch.setenv("MODELSCOPE_API_TOKEN", "ms_api_tok")
  assert rp.resolve_modelscope_token() == "ms_api_tok"

  # Verify HF token is forwarded into HfApi, hf_hub_download, and AutoConfig.from_pretrained.
  monkeypatch.delenv("HF_TOKEN", raising=False)
  monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
  seen_hf_api_tokens: list[object] = []
  seen_dl_tokens: list[object] = []
  seen_autoconfig_tokens: list[object] = []

  class _FakeApi:
    def __init__(self, *, token: object = None) -> None:
      seen_hf_api_tokens.append(token)

    def list_repo_files(self, _repo_id: str, *, revision=None) -> list[str]:
      assert revision is None
      return ["config.json"]

  def _fake_download(*, repo_id: str, filename: str, token: object = None, revision=None) -> str:
    assert revision is None
    _ = repo_id, filename
    seen_dl_tokens.append(token)
    raise OSError("stop after capturing token")

  monkeypatch.setattr(rp, "HfApi", _FakeApi)
  monkeypatch.setattr(rp, "hf_hub_download", _fake_download)
  monkeypatch.setattr(ml.hub, "resolve_revision", lambda *a, **kw: None, raising=False)
  probe = rp.probe_repository("org/gated-demo")
  assert probe.repo_kind == "transformers"
  assert seen_hf_api_tokens == ["hf_read_tok"]
  assert seen_dl_tokens == ["hf_read_tok"]

  def _fake_from_pretrained(source: str, **kwargs: object) -> object:
    _ = source
    seen_autoconfig_tokens.append(kwargs.get("token"))
    return Qwen2Config(
      hidden_size=16,
      intermediate_size=32,
      num_hidden_layers=1,
      num_attention_heads=2,
      num_key_value_heads=2,
      vocab_size=64,
    )

  monkeypatch.setattr(ml.AutoConfig, "from_pretrained", staticmethod(_fake_from_pretrained))
  cfg, model_id = ml.load_config("org/gated-demo")
  assert model_id == "org/gated-demo"
  assert cfg.model_type == "qwen2"
  assert seen_autoconfig_tokens == ["hf_read_tok"]

  # Verify ModelScope Authorization Bearer header is attached and merged with Range headers.
  seen_ms_headers: list[dict[str, str] | None] = []
  sf_header = json.dumps({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode(
    "utf-8"
  )
  sf_prefix = struct.pack("<Q", len(sf_header)) + sf_header

  def _fake_ms_get(
    url: str, *, headers: dict[str, str] | None = None, timeout: float = 15.0
  ) -> bytes:
    _ = timeout
    seen_ms_headers.append(headers)
    if "repo/files" in url:
      return json.dumps(
        {
          "Data": {
            "Files": [{"Name": "model.safetensors", "Path": "model.safetensors", "Type": "blob"}]
          }
        }
      ).encode("utf-8")
    rng = (headers or {}).get("Range", "")
    start_s, end_s = rng.removeprefix("bytes=").split("-", 1)
    return sf_prefix[int(start_s) : int(end_s) + 1]

  monkeypatch.setattr(rp, "_http_get_bytes", _fake_ms_get)
  rp._list_modelscope_files("org/ms-private", "master")
  probe = rp.RepoProbeResult(
    "transformers", "org/ms-private", False, None, frozenset(), hub="modelscope"
  )
  rp._read_remote_safetensors_header(probe, "model.safetensors")
  assert len(seen_ms_headers) == 3
  assert seen_ms_headers[0] == {"Authorization": "Bearer ms_api_tok"}
  assert seen_ms_headers[1] == {"Authorization": "Bearer ms_api_tok", "Range": "bytes=0-7"}
  assert seen_ms_headers[2] is not None
  assert seen_ms_headers[2]["Authorization"] == "Bearer ms_api_tok"
  assert seen_ms_headers[2]["Range"].startswith("bytes=8-")


def test_legacy_florence2_vendored_safetensors_audit_zero_missing() -> None:
  from llm_dag_tracer.repo_probe import (
    _RawSafetensorsData,
    _RawTensorHeader,
    audit_safetensors_against_ir,
  )
  from llm_dag_tracer.schema import (
    GraphIR,
    GraphSummary,
    LayerFoldingInfo,
    ModelMetadata,
    TraceConfig,
    WeightSpec,
  )

  # Native transformers Florence2Model / XVLA traced parameter FQNs across all 11 rename rules + tied shared.weight.
  traced_fqns = [
    "model.vlm.vision_tower.convs.0.conv.weight",
    "model.vlm.vision_tower.convs.0.norm.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.conv1.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.norm1.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.window_attn.qkv.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.conv2.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.norm2.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.ffn.fc1.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.conv1.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.norm1.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.channel_attn.qkv.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.norm2.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.ffn.fc2.weight",
    "model.vlm.multi_modal_projector.image_projection.weight",
    "model.vlm.multi_modal_projector.image_proj_norm.weight",
    "model.vlm.multi_modal_projector.image_position_embed.row_embeddings.weight",
    "model.vlm.multi_modal_projector.visual_temporal_embed.pos_idx_to_embed",
    "model.vlm.language_model.shared.weight",
    "model.vlm.language_model.encoder.embed_positions.weight",
    "model.vlm.language_model.encoder.layers.0.self_attn.q_proj.weight",
    "model.transformer.blocks.0.norm1.weight",
  ]
  # Vendored Microsoft Florence-2 checkpoint layout (with shared.weight deduplicated into encoder.embed_tokens.weight).
  ckpt_keys = [
    "model.vlm.vision_tower.convs.0.proj.weight",
    "model.vlm.vision_tower.convs.0.norm.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.conv1.fn.dw.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.window_attn.norm.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.window_attn.fn.qkv.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.conv2.fn.dw.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.ffn.norm.weight",
    "model.vlm.vision_tower.blocks.0.0.spatial_block.ffn.fn.net.fc1.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.conv1.fn.dw.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.channel_attn.norm.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.channel_attn.fn.qkv.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.ffn.norm.weight",
    "model.vlm.vision_tower.blocks.0.0.channel_block.ffn.fn.net.fc2.weight",
    "model.vlm.image_projection",
    "model.vlm.image_proj_norm.weight",
    "model.vlm.image_pos_embed.row_embeddings.weight",
    "model.vlm.visual_temporal_embed.pos_idx_to_embed",
    "model.vlm.language_model.model.encoder.embed_tokens.weight",
    "model.vlm.language_model.model.encoder.embed_positions.weight",
    "model.vlm.language_model.model.encoder.layers.0.self_attn.q_proj.weight",
    "model.transformer.blocks.0.norm1.weight",
  ]
  ir = GraphIR(
    model=ModelMetadata(
      model_id="lerobot/xvla-demo", model_type="lerobot_xvla", component="policy", dtype="float32"
    ),
    trace=TraceConfig(mode="prefill", granularity="module", export_strategy="export_non_strict"),
    layer_folding=LayerFoldingInfo(
      folded=False, original_num_layers=0, traced_num_layers=0, mappings=[]
    ),
    weights=[
      WeightSpec(id=f"w{i}", fqn=f, shape=[4, 4], dtype="float32", numel=16, bytes=64, kind="param")
      for i, f in enumerate(traced_fqns)
    ],
    summary=GraphSummary(
      num_nodes=0,
      num_ops=0,
      num_edges=0,
      traced_param_count=len(traced_fqns) * 16,
      traced_param_bytes=len(traced_fqns) * 64,
      full_param_count=len(traced_fqns) * 16,
      full_param_bytes=len(traced_fqns) * 64,
    ),
  )
  tensors = {
    k: _RawTensorHeader(dtype="float32", shape=[4, 4], nbytes=64, shard="model.safetensors")
    for k in ckpt_keys
  }
  raw = _RawSafetensorsData(
    sharded=False,
    num_shards=1,
    parsed_shards=1,
    all_shards_parsed=True,
    weight_map={k: "model.safetensors" for k in ckpt_keys},
    tensors=tensors,
    index_total_size=None,
    format_metadata={"format": "pt"},
    files_loaded=["model.safetensors"],
  )
  audit = audit_safetensors_against_ir(raw, ir)
  assert audit.missing_traced_weights == ["model.vlm.language_model.shared.weight"]
  shared = next(w for w in ir.weights if w.fqn.endswith(".shared.weight"))
  shared.tied_aliases = ["model.vlm.language_model.encoder.embed_tokens.weight"]
  audit = audit_safetensors_against_ir(raw, ir)
  assert audit.missing_traced_weights == []
  assert audit.matched_traced_weights == len(traced_fqns) - 1
  assert audit.tied_traced_weights == 1


def test_repo_session_cache_deduplicates_multi_mode_and_multi_component_io(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """T101: request-scoped _RepoSessionCache deduplicates repo I/O without global stale state."""
  from transformers import T5Config

  import llm_dag_tracer.repo_probe as rp
  from llm_dag_tracer import extract_bundle, extract_graph
  from llm_dag_tracer.schema import GraphIR
  from llm_dag_tracer.tracer import trace_components

  # 1. Mocked remote ModelScope multi-shard (--mode both): list_files, config, aux JSON,
  #    index.json, and needed Range shard headers must each be fetched ONCE across both modes.
  qwen_cfg = Qwen2Config(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=256,
    tie_word_embeddings=True,
    dtype="bfloat16",
  )
  ref_ir = trace_model(qwen_cfg, mode="prefill", seq_len=4, fold_layers=True)

  # Distribute weights across 10 shards (> 8 threshold so all_shards=False parses only needed shards).
  shard_specs: dict[str, dict[str, tuple[str, list[int], int]]] = {
    f"model-{i:05d}-of-00010.safetensors": {} for i in range(1, 11)
  }
  weight_map: dict[str, str] = {}
  for w in ref_ir.weights:
    if w.kind != "param" or w.fqn == "lm_head.weight":
      continue
    shard_name = (
      "model-00001-of-00010.safetensors" if "embed" in w.fqn else "model-00002-of-00010.safetensors"
    )
    shard_specs[shard_name][w.fqn] = ("BF16", list(w.shape), w.numel * 2)
    weight_map[w.fqn] = shard_name
  # Put unreferenced layer 1 weights in shards 3..10 so shards 3..9 stay unparsed under all_shards=False.
  for s_idx in range(3, 11):
    sname = f"model-{s_idx:05d}-of-00010.safetensors"
    k = f"model.layers.1.dummy_{s_idx}.weight"
    shard_specs[sname][k] = ("BF16", [4, 4], 32)
    weight_map[k] = sname

  def _make_sf_header_bytes(specs: dict[str, tuple[str, list[int], int]]) -> bytes:
    hdr: dict[str, object] = {"__metadata__": {"format": "pt"}}
    off = 0
    for name, (dt, shp, nb) in specs.items():
      hdr[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + nb]}
      off += nb
    raw = json.dumps(hdr).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw

  remote_blobs: dict[str, bytes] = {
    "config.json": qwen_cfg.to_json_string().encode("utf-8"),
    "tokenizer_config.json": json.dumps({"tokenizer_class": "Qwen2TokenizerFast"}).encode("utf-8"),
    "generation_config.json": json.dumps({"do_sample": True, "temperature": 0.6}).encode("utf-8"),
    "model.safetensors.index.json": json.dumps(
      {
        "metadata": {"total_size": 123456},
        "weight_map": weight_map,
      }
    ).encode("utf-8"),
  }
  for sname, specs in shard_specs.items():
    remote_blobs[sname] = _make_sf_header_bytes(specs)

  list_calls = 0
  json_fetches: dict[str, int] = {}
  shard_range_fetches: dict[str, int] = {}

  def _fake_ms_list(
    repo_id: str, revision: str = "master", *, timeout: float = 15.0
  ) -> frozenset[str]:
    nonlocal list_calls
    _ = (repo_id, revision, timeout)
    list_calls += 1
    return frozenset(remote_blobs.keys())

  def _fake_http_get(
    url: str, *, headers: dict[str, str] | None = None, timeout: float = 15.0
  ) -> bytes:
    _ = timeout
    import urllib.parse

    parsed = urllib.parse.urlparse(url)
    _, _, tail = parsed.path.partition("/resolve/master/")
    fp = urllib.parse.unquote(tail)
    blob = remote_blobs[fp]
    if headers and "Range" in headers:
      rng = headers["Range"].removeprefix("bytes=")
      start_s, end_s = rng.split("-", 1)
      start, end = int(start_s), int(end_s)
      if start == 0 and end == 7:
        shard_range_fetches[fp] = shard_range_fetches.get(fp, 0) + 1
      return blob[start : end + 1]
    json_fetches[fp] = json_fetches.get(fp, 0) + 1
    return blob

  monkeypatch.setattr(rp, "_list_modelscope_files", _fake_ms_list)
  monkeypatch.setattr(rp, "_http_get_bytes", _fake_http_get)

  bundle = extract_bundle(
    "modelscope:DemoOrg/QwenMock",
    modes=("prefill", "decode"),
    seq_len=4,
    cache_len=8,
    include_model_explorer=False,
    ir_indent=None,
  )
  irs = [GraphIR.model_validate_json(raw) for raw in bundle["irs_json"]]
  assert [ir.trace.mode for ir in irs] == ["prefill", "decode"]
  assert list_calls == 1
  assert json_fetches == {
    "config.json": 1,
    "model.safetensors.index.json": 1,
    "generation_config.json": 1,
    "tokenizer_config.json": 1,
  }
  # Needed shards (1, 2, and last shard 10) fetched exactly once across prefill + decode.
  assert shard_range_fetches == {
    "model-00001-of-00010.safetensors": 1,
    "model-00002-of-00010.safetensors": 1,
    "model-00010-of-00010.safetensors": 1,
  }
  for ir in irs:
    assert ir.enrichment is not None
    assert ir.enrichment.safetensors is not None
    assert ir.enrichment.safetensors.missing_traced_weights == []
    assert ir.enrichment.tokenizer is not None
    assert ir.enrichment.tokenizer.tokenizer_class == "Qwen2TokenizerFast"
    assert ir.enrichment.generation is not None
    assert ir.enrichment.generation.temperature == 0.6

  # 2. Local multi-component (`trace_components` on T5 encoder+decoder): probe & safetensors load ONCE.
  t5_dir = tmp_path / "t5_local"
  t5_dir.mkdir()
  t5_cfg = T5Config(
    vocab_size=256,
    d_model=64,
    d_kv=16,
    d_ff=128,
    num_layers=2,
    num_decoder_layers=2,
    num_heads=4,
  )
  (t5_dir / "config.json").write_text(t5_cfg.to_json_string(), encoding="utf-8")
  (t5_dir / "generation_config.json").write_text(json.dumps({"temperature": 0.5}), encoding="utf-8")
  _write_fake_safetensors(
    t5_dir / "model.safetensors",
    {"shared.weight": ("F32", [256, 64], 256 * 64 * 4)},
  )

  local_sf_loads = 0
  probe_uncached_calls = 0
  orig_read_local_sf = rp.read_local_safetensors_header
  orig_probe_uncached = rp._probe_repository_uncached

  def _counting_read_local_sf(path: Path) -> tuple[dict[str, rp._RawTensorHeader], dict[str, str]]:
    nonlocal local_sf_loads
    local_sf_loads += 1
    return orig_read_local_sf(path)

  def _counting_probe_uncached(source: str | Path, *, timeout: float = 15.0) -> rp.RepoProbeResult:
    nonlocal probe_uncached_calls
    probe_uncached_calls += 1
    return orig_probe_uncached(source, timeout=timeout)

  monkeypatch.setattr(rp, "read_local_safetensors_header", _counting_read_local_sf)
  monkeypatch.setattr(rp, "_probe_repository_uncached", _counting_probe_uncached)
  comp_irs = trace_components(t5_dir, seq_len=4, enrich=True)
  assert [ir.model.component for ir in comp_irs] == ["text_encoder", "decoder"]
  assert probe_uncached_calls == 1
  assert local_sf_loads == 1

  # 3. Zero global stale state: modifying generation_config.json between standalone calls is observed.
  (t5_dir / "generation_config.json").write_text(json.dumps({"temperature": 0.9}), encoding="utf-8")
  ir_after = extract_graph(t5_dir, component="text_encoder", seq_len=4, enrich=True)
  assert ir_after.enrichment is not None
  assert ir_after.enrichment.generation is not None
  assert ir_after.enrichment.generation.temperature == 0.9
  assert probe_uncached_calls == 2
  assert local_sf_loads == 2


def test_probe_repository_report_covers_all_repo_kinds(tmp_path: Path) -> None:
  """T105: zero-weight probe_repository_report inspects traceable & non-traceable repos."""
  from llm_dag_tracer import probe_repository_report, probe_repository_report_json

  # 1. Transformers repo with FP8 quantization, sharded safetensors, tokenizer, generation.
  tf_dir = tmp_path / "tf_fp8"
  tf_dir.mkdir()
  cfg_dict = Qwen2Config(
    architectures=["Qwen2ForCausalLM"],
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=256,
    max_position_embeddings=32768,
    dtype="bfloat16",
  ).to_dict()
  cfg_dict["quantization_config"] = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
  }
  (tf_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
  (tf_dir / "tokenizer_config.json").write_text(
    json.dumps({"tokenizer_class": "Qwen2TokenizerFast", "model_max_length": 32768}),
    encoding="utf-8",
  )
  (tf_dir / "generation_config.json").write_text(
    json.dumps({"do_sample": True, "temperature": 0.7, "eos_token_id": [151645]}),
    encoding="utf-8",
  )
  _write_fake_safetensors(
    tf_dir / "model-00001-of-00002.safetensors",
    {"model.embed_tokens.weight": ("BF16", [256, 64], 256 * 64 * 2)},
  )
  _write_fake_safetensors(
    tf_dir / "model-00002-of-00002.safetensors",
    {
      "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [64, 64], 4096),
      "model.layers.0.self_attn.q_proj.weight_scale_inv": ("F32", [1, 1], 4),
    },
  )
  (tf_dir / "model.safetensors.index.json").write_text(
    json.dumps(
      {
        "metadata": {"total_size": 999_999},
        "weight_map": {
          "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
          "model.layers.0.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
          "model.layers.0.self_attn.q_proj.weight_scale_inv": "model-00002-of-00002.safetensors",
        },
      }
    ),
    encoding="utf-8",
  )

  rep = probe_repository_report(tf_dir)
  assert rep["hub"] == "local"
  assert rep["repo_kind"] == "transformers"
  assert rep["traceable_components"] == ["auto"]
  assert rep["config_summary"]["model_type"] == "qwen2"
  assert rep["config_summary"]["architectures"] == ["Qwen2ForCausalLM"]
  assert rep["config_summary"]["max_position_embeddings"] == 32768
  assert rep["config_summary"]["quantization"]["quant_method"] == "fp8"
  assert len(rep["safetensors"]) == 1
  sf0 = rep["safetensors"][0]
  assert sf0["subdir"] == ""
  assert sf0["total_tensors"] == 3
  assert sf0["total_bytes"] == 256 * 64 * 2 + 4096 + 4
  assert sf0["quant_aux_tensor_count"] == 1
  assert sf0["quant_aux_elements"] == 1
  assert sf0["quant_aux_bytes"] == 4
  assert sf0["index_size_mismatch_ratio"] is not None
  assert rep["tokenizer"]["tokenizer_class"] == "Qwen2TokenizerFast"
  assert rep["generation"]["temperature"] == 0.7
  # Pure JSON roundtrip helper matches dict payload.
  assert json.loads(probe_repository_report_json(tf_dir, indent=None)) == rep

  # 2. Standalone .safetensors directory without config.json succeeds non-fatally.
  sf_only = tmp_path / "sf_only"
  sf_only.mkdir()
  _write_fake_safetensors(
    sf_only / "weights.safetensors",
    {"w": ("F16", [16, 16], 512)},
  )
  rep_sf = probe_repository_report(sf_only)
  assert rep_sf["repo_kind"] == "unknown"
  assert rep_sf["traceable_components"] == []
  assert len(rep_sf["safetensors"]) == 1
  assert rep_sf["safetensors"][0]["total_bytes"] == 512

  # 3. GGUF-only directory succeeds non-fatally and lists .gguf files.
  gguf_dir = tmp_path / "gguf_only"
  gguf_dir.mkdir()
  (gguf_dir / "tiny-q4_k_m.gguf").write_bytes(b"GGUF")
  rep_gguf = probe_repository_report(gguf_dir)
  assert rep_gguf["repo_kind"] == "gguf"
  assert rep_gguf["gguf_files"] == ["tiny-q4_k_m.gguf"]
  assert rep_gguf["traceable_components"] == []

  # 4. Custom standalone config.json lacking model_type (e.g. Motubrain-style) succeeds non-fatally.
  custom_dir = tmp_path / "custom_repo"
  custom_dir.mkdir()
  (custom_dir / "config.json").write_text(
    json.dumps({"world_dim": 1024, "action_dim": 14}), encoding="utf-8"
  )
  _write_fake_safetensors(
    custom_dir / "model.safetensors",
    {"world.proj.weight": ("BF16", [8, 8], 128)},
  )
  rep_custom = probe_repository_report(custom_dir)
  assert rep_custom["repo_kind"] == "transformers"
  assert rep_custom["missing_model_type_keys"] == ["action_dim", "world_dim"]
  assert rep_custom["traceable_components"] == []
  assert rep_custom["safetensors"][0]["total_bytes"] == 128

  # 5. Diffusers multi-component pipeline inspects per-component safetensors subdirs.
  diff_dir = tmp_path / "diff_mini"
  (diff_dir / "transformer").mkdir(parents=True)
  (diff_dir / "vae").mkdir(parents=True)
  (diff_dir / "model_index.json").write_text(
    json.dumps(
      {
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
      }
    ),
    encoding="utf-8",
  )
  _write_fake_safetensors(
    diff_dir / "transformer" / "diffusion_pytorch_model.safetensors",
    {"proj.weight": ("BF16", [8, 8], 128)},
  )
  _write_fake_safetensors(
    diff_dir / "vae" / "diffusion_pytorch_model.safetensors",
    {"conv.weight": ("F32", [4, 4], 64)},
  )
  rep_diff = probe_repository_report(diff_dir)
  assert rep_diff["repo_kind"] == "diffusers"
  assert rep_diff["pipeline_class"] == "FluxPipeline"
  assert set(rep_diff["traceable_components"]) >= {"transformer", "vae_encoder", "vae_decoder"}
  sf_by_sub = {item["subdir"]: item for item in rep_diff["safetensors"]}
  assert sf_by_sub["transformer"]["total_bytes"] == 128
  assert sf_by_sub["vae"]["total_bytes"] == 64


def test_header_offsets_and_shard_integrity(tmp_path: Path):
  from llm_dag_tracer.repo_probe import _load_local_safetensors

  f = tmp_path / "part.safetensors"
  for offsets in [[1, 3], [-1, 1], [2, 1], [False, 2], [0]]:
    data = json.dumps({"w": {"shape": [1], "dtype": "F16", "data_offsets": offsets}}).encode()
    f.write_bytes(struct.pack("<Q", len(data)) + data)
    with pytest.raises(ValueError, match="offset"):
      read_local_safetensors_header(f)
  f.write_bytes(struct.pack("<Q", 30) + b"{}")
  with pytest.raises(ValueError, match="header length"):
    read_local_safetensors_header(f)
  _write_fake_safetensors(f, {"w": ("F16", [1], 2)})
  (tmp_path / "config.json").write_text('{"model_type":"demo"}')
  index = tmp_path / "model.safetensors.index.json"
  for bad in ["../part.safetensors", "/tmp/part.safetensors"]:
    index.write_text(json.dumps({"weight_map": {"w": bad}}))
    with pytest.raises(ValueError, match="shard"):
      _load_local_safetensors(probe_repository(tmp_path))
  index.write_text(json.dumps({"weight_map": {"w": f.name, "v": "other.safetensors"}}))
  partial = _load_local_safetensors(probe_repository(tmp_path))
  assert partial is not None and not partial.all_shards_parsed
  other = tmp_path / "other.safetensors"
  _write_fake_safetensors(other, {"w": ("F16", [1], 2)})
  with pytest.raises(ValueError, match="shard"):
    _load_local_safetensors(probe_repository(tmp_path))
  _write_fake_safetensors(other, {"v": ("F16", [1], 2)})
  complete = _load_local_safetensors(probe_repository(tmp_path))
  assert complete is not None and complete.all_shards_parsed
  index.write_text('{"weight_map":{"w":"part.safetensors","w":"other.safetensors"}}')
  with pytest.raises(ValueError, match="duplicate"):
    _load_local_safetensors(probe_repository(tmp_path))
