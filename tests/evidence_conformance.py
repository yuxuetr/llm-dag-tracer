"""Replay the public cohort with a native binary. Run separately in each environment."""

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from contextlib import chdir
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from operator_gaps import capture
from test_upstream import (
  FIXTURES,
  SOURCES,
  SPEECH_CONFIGS,
  T5_VARIANTS,
  public_config,
  write_pooling,
  write_sentence_repo,
)

from llm_dag_tracer import trace_components, trace_model
from llm_dag_tracer.schema import GraphIR
from llm_dag_tracer.verify import (
  _pinned_inventory,
  bind_source,
  compare_config,
  elementwise_flops,
  evaluate,
  operator_work,
  qwen4_hybrid_paths,
  sdpa_work,
  verify_sources,
)

TASKS = {
  "bert-large-uncased": ({"name": "masked_lm", "resolved_class": "BertForMaskedLM"}, [1, 8, 30522]),
  "bge-m3": (
    {"name": "embedding", "resolved_class": "XLMRobertaModel", "pooling": "cls_token"},
    [1, 1024],
  ),
  "roberta-large-mnli": (
    {"name": "classifier", "resolved_class": "RobertaForSequenceClassification"},
    [1, 3],
  ),
}


def graphs(name: str, directory: Path) -> list[GraphIR]:
  config = public_config(name)
  if name in TASKS:
    # Resolve a local archive under the public ID. Preserve the original bytes
    # and exercise the pooling declaration independently of the task lock.
    repo = SOURCES[name][0]
    root = directory / repo
    root.mkdir(parents=True)
    if name == "bge-m3":
      write_sentence_repo(root, name, "cls_token")
    (root / "config.json").write_bytes((FIXTURES / f"{name}.json").read_bytes())
    with chdir(directory):
      return [trace_model(repo, seq_len=8, enrich=name == "bge-m3")]
  if name in ("t5-small", "bart-base"):
    return list(trace_components(config, seq_len=8, enrich=False))
  if name == "qwen3-embedding-8b":
    write_sentence_repo(directory, name, "lasttoken")
    return [trace_model(directory, seq_len=8)]
  if name in ("qwen3-8b", "gpt2-xl"):
    config["_name_or_path"] = SOURCES[name][0]
  result = [trace_model(config, seq_len=8, enrich=False)]
  if name in ("qwen3-8b", "qwen2-5-vl-72b"):
    result.append(trace_model(config, mode="decode", cache_len=13, enrich=False))
  return result


def expected_fields(family: str, component: str) -> set[str]:
  """Reviewed declarations and derivations for the pinned fixtures only."""
  common = {"model_type", "architectures", "hidden_size", "num_hidden_layers", "vocab_size"}
  width = {"num_attention_heads", "head_dim"}
  dense = (
    common
    | width
    | {
      "intermediate_size",
      "activation",
      "norm_eps",
      "max_position_embeddings",
    }
  )
  if family == "qwen2_5_omni" and component == "audio":
    return dense - {"vocab_size", "norm_eps"}
  if family in {"bart", "distilbert", "opt"}:
    return dense - {"norm_eps"}
  if family in {"bloom", "falcon"}:
    return common | width | {"norm_eps"}
  if family == "mamba":
    return common | {"intermediate_size", "activation", "norm_eps"}
  if family == "t5":
    return dense - {"activation"}
  if family == "mt5":
    return dense - {"max_position_embeddings"}
  if family in {"gptj", "gpt_neo"}:
    return (dense - {"intermediate_size"}) | ({"layer_types"} if family == "gpt_neo" else set())
  if family in {
    "mistral",
    "phi",
    "phi3",
    "qwen2",
    "qwen3",
    "qwen2_5_vl",
    "qwen2_5_omni",
    "qwen4_moe",
  }:
    dense.update(("num_key_value_heads", "rope_theta"))
  if family in {"qwen2_5_vl", "qwen2_5_omni", "qwen4_moe"}:
    dense.add("rope_scaling")
  if family == "qwen2_5_vl":
    dense.remove("model_type")
  if family == "qwen4_moe":
    dense.remove("intermediate_size")
    dense.update(("num_experts", "num_experts_per_tok", "layer_types"))
    dense.update(("moe_intermediate_size", "shared_intermediate_size"))
  return dense


def port_shape(item: dict, field: str) -> list[int]:
  mode, role = field.split("_")
  if mode == "cache":
    trace = next(t for t in item["traces"] if t["mode"] == "decode")
    return trace[role + "s"][-1]["shape"]
  if mode in ("encoder", "decoder"):
    # The paired seq2seq reference reports contain one prefill per component.
    mode = "prefill"
  trace = next(t for t in item["traces"] if t["mode"] == mode)
  key = "outputs" if role == "output" else "inputs"
  index = {"mask": 1, "position": 2}.get(role, 0)
  return trace[key][index]["shape"]


def check_declarations(config: dict, doc: dict, binary: Path | None = None) -> Counter[str]:
  """Mutate one observation at a time, keeping the independent raw input fixed."""
  counts: Counter[str] = Counter()
  for i, component in enumerate(doc["components"]):
    expected = expected_fields(config["model_type"], component["id"])
    # The Qwen3 embedding fixture uses a pooled backbone from a causal checkpoint.
    modes = {t["mode"] for t in component["traces"]}
    if config["model_type"] in ("t5", "mt5", "longt5", "umt5", "bart"):
      if component["id"] == "decoder":
        expected.update(("decoder_input", "decoder_output"))
      elif component["id"] == "text_encoder":
        expected.update(("encoder_input", "encoder_output"))
    if (
      config["model_type"]
      in {
        "bloom",
        "falcon",
        "gpt2",
        "gpt_neo",
        "gpt_neox",
        "gptj",
        "mamba",
        "mistral",
        "opt",
        "phi",
        "phi3",
        "qwen2",
        "qwen3",
        "qwen4_moe",
      }
      and component["id"] == "text"
      and not component.get("pooling")
    ):
      if "prefill" in modes:
        expected.update(("prefill_input", "prefill_mask", "prefill_output"))
      if "decode" in modes:
        expected.update(("decode_input", "decode_mask", "decode_position", "decode_output"))
        if config["model_type"] == "qwen3":
          expected.update(("cache_input", "cache_output", "cache_storage"))
    rows = compare_config(config, doc, component["id"])
    declared = Counter(r["field"] for r in rows if r["expected"] is not None)
    assert declared == Counter(expected), (expected - declared.keys(), declared - Counter(expected))
    for j, row in enumerate(rows):
      counts[row["status"]] += 1
      if row["expected"] is None:
        assert row["status"] == "unknown" and row["reason"] == "missing_declaration", row
        continue
      assert row["status"] == "match", row
      candidate = deepcopy(doc)
      item = candidate["components"][i]
      field = row["field"]
      port = field.startswith(("prefill_", "decode_", "encoder_", "decoder_")) or field in (
        "cache_input",
        "cache_output",
      )
      if port:
        port_shape(item, field)[1] += 1
      elif field == "cache_storage":
        trace = next(t for t in item["traces"] if t["mode"] == "decode")
        widths = trace["cache"]["per_layer_elems_per_token"]
        widths[0] -= 1
        widths[1] += 1
      elif field == "layer_types":
        item["layers"][0]["type"] = "wrong"
      elif field == "rope_scaling":
        # Change a declared member, leaving additional framework defaults alone.
        settings = item["architecture"][field]
        key = next(iter(row["expected"]))
        settings[key] = "wrong"
      elif field in ("model_type", "architectures"):
        item[field] = ["WrongModel"] if field == "architectures" else "wrong"
      else:
        item["architecture"][field] = "wrong" if field == "activation" else row["observed"] + 1
      changed = compare_config(config, candidate, component["id"])
      assert changed[j]["status"] == "mismatch", (row, changed[j])
      assert [
        k for k, pair in enumerate(zip(rows, changed, strict=True)) if pair[0] != pair[1]
      ] == [j], row
      counts["mutations"] += 1
      if field in ("model_type", "architectures"):
        counts["loss_ineligible"] += 1
        continue
      missing = deepcopy(doc)
      item = missing["components"][i]
      path = row["pointer"]
      if port:
        port_shape(item, field)[1] = -1
      elif field == "cache_storage":
        trace = next(t for t in item["traces"] if t["mode"] == "decode")
        trace["cache"]["per_layer_elems_per_token"] = None
        path += "/per_layer_elems_per_token"
      elif field == "layer_types":
        item["layers"][0]["type"] = None
        path += "/0/type"
      else:
        item["architecture"][field] = None
      if not port:
        missing["evidence"][path] = {"state": "unknown", "reason": "unavailable_metadata"}
      if binary:
        subprocess.run(
          [binary, "evidence", "validate", "-"],
          input=json.dumps(missing).encode(),
          stdout=subprocess.DEVNULL,
          check=True,
        )
      lost = compare_config(config, missing, component["id"])
      assert lost[j]["status"] == "unknown", (row, lost[j])
      for key in ("field", "pointer", "expected", "source", "unit"):
        assert lost[j][key] == row[key], (row, lost[j])
      assert [k for k, (a, b) in enumerate(zip(rows, lost, strict=True)) if a != b] == [j], row
      counts["loss_mutations"] += 1
  return counts


def check_identity(binary: Path) -> None:
  """Resolve a Hub cache entry offline. Only the snapshot carries a revision."""
  repo, revision, digest = SOURCES["qwen3-8b"]
  lock = {"model_id": repo, "revision": revision, "raw_sha256": digest}
  raw = (Path(__file__).parent / "fixtures/upstream/qwen3-8b.json").read_bytes()
  with TemporaryDirectory() as tmp:
    cache = Path(tmp) / ("models--" + repo.replace("/", "--"))
    (cache / "refs").mkdir(parents=True)
    (cache / "refs/main").write_text(revision)
    snapshot = cache / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_bytes(raw)
    graph = Path(tmp) / "graph_ir.json"
    subprocess.run(
      [
        sys.executable,
        "-m",
        "llm_dag_tracer.cli",
        "extract",
        repo,
        "--mode",
        "decode",
        "--no-enrich",
        "--format",
        "ir",
        "--out-dir",
        tmp,
      ],
      env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": tmp},
      stdout=subprocess.DEVNULL,
      check=True,
    )
    model = json.loads(graph.read_bytes())["model"]
    assert model["source_revision"] == revision, model.get("source_revision")
    report = subprocess.check_output([binary, "evidence", "export", graph])
    subprocess.run(
      [binary, "evidence", "validate", "-"], input=report, check=True, capture_output=True
    )
    doc = json.loads(report)
    assert (
      model["config_sources"]["raw_config_sha256"] == doc["identity"]["raw_config_sha256"] == digest
    )
    for key, value in {
      "model_id": repo,
      "source_revision": revision,
      "config_sha256": "fd4b10f2795e3d106d9452f6b36aba1bc573c1a3a846f8968ae209cd0e191ce9",
    }.items():
      assert model[key] == doc["identity"][key] == value, key
    assert bind_source(raw, doc, lock)[1] == "captured"


def check_cli(binary: Path) -> None:
  root = Path(__file__).resolve().parent
  report = root.parent / "examples/qwen3-8b.evidence.json"
  config = root / "fixtures/upstream/qwen3-8b.json"

  def check(path: Path, code: int, *flags: str) -> dict:
    run = subprocess.run(
      [
        sys.executable,
        "-m",
        "llm_dag_tracer.verify",
        path,
        config,
        "--tracer",
        binary,
        "--component",
        "text",
        *flags,
      ],
      check=False,
      capture_output=True,
    )
    assert run.returncode == code and b"Traceback" not in run.stderr, (
      path.name,
      flags,
      code,
      run.returncode,
      run.stderr,
    )
    if code == 2:
      assert not run.stdout
      return {}
    result = json.loads(run.stdout)
    assert result["passed"] == (code == 0)
    return result

  assert check(report, 0)["identity"] == "missing"
  assert (
    check(report, 0, "--strict", "--require-mode", "decode")["coverage"]["models"]["compared"] == 1
  )
  assert check(report, 1, "--strict", "--require-mode", "prefill")["failures"] == ["mode:prefill"]
  check(report, 2, "--require-mode", "decode")
  fields = ("head_dim", "intermediate_size", "norm_eps")
  required = ["--strict", *(arg for field in fields for arg in ("--require-field", field))]
  check(report, 0, *required)
  with TemporaryDirectory() as tmp:
    for field in fields:
      path = Path(tmp) / f"{field}.json"
      doc = json.loads(report.read_bytes())
      arch = doc["components"][0]["architecture"]
      arch[field] *= 2
      path.write_text(json.dumps(doc))
      assert check(path, 1, *required)["failures"] == [f"field:{field}"]
      arch[field] = None
      doc["evidence"][f"/components/0/architecture/{field}"] = {
        "state": "unknown",
        "reason": "unavailable_metadata",
      }
      path.write_text(json.dumps(doc))
      assert check(path, 1, *required)["failures"] == [f"field:{field}"]
      exploratory = check(path, 0)
      assert [r["status"] for r in exploratory["rows"] if r["field"] == field] == ["unknown"]
      del arch[field]
      path.write_text(json.dumps(doc))
      check(path, 2, *required)
    wrong = Path(tmp) / "wrong.json"
    doc = json.loads(report.read_bytes())
    doc["components"][0]["architecture"]["activation"] = "relu"
    wrong.write_text(json.dumps(doc))
    subprocess.run([binary, "evidence", "validate", wrong], stdout=subprocess.DEVNULL, check=True)
    assert check(wrong, 1)["failures"] == ["field:activation"]
    wrong.write_text("{}")
    check(wrong, 2)


def check_batch(binary: Path) -> None:
  root = Path(__file__).resolve().parents[1]
  with TemporaryDirectory() as tmp:
    base = Path(tmp)
    report = (root / "examples/qwen3-8b.evidence.json").read_bytes()
    (base / "good.json").write_bytes(report)
    (base / "config.json").write_bytes(
      (root / "tests/fixtures/upstream/qwen3-8b.json").read_bytes()
    )
    (base / "bad.json").write_text("{}")
    doc = json.loads(report)
    doc["components"][0]["architecture"]["activation"] = "relu"
    (base / "wrong.json").write_text(json.dumps(doc))
    doc = json.loads(report)
    arch = "/components/0/architecture"
    doc["evidence"][arch] = doc["evidence"].pop(arch + "/hidden_size")
    (base / "inherited.json").write_text(json.dumps(doc))
    del doc["components"][0]["architecture"]
    doc["evidence"] = {k: v for k, v in doc["evidence"].items() if not k.startswith(arch)}
    (base / "omitted.json").write_text(json.dumps(doc))
    good = {"report": "good.json", "config": "config.json", "component": "text"}
    manifest = base / "inputs.json"
    command = [
      sys.executable,
      "-m",
      "llm_dag_tracer.verify",
      "--batch",
      manifest,
      "--tracer",
      binary,
      "--strict",
    ]
    manifest.write_text(
      json.dumps(
        [
          good,
          dict(good, report="bad.json"),
          dict(good, config="gone"),
          dict(good, component="vision"),
          dict(good, report="wrong.json"),
          {},
          dict(good, report="inherited.json"),
          dict(good, report="omitted.json"),
          good,
        ]
      )
    )
    runs = [subprocess.run(command, check=False, capture_output=True) for _ in range(2)]
    assert all(r.returncode == 1 and b"Traceback" not in r.stderr for r in runs), runs[0].stderr
    assert runs[0].stdout == runs[1].stdout and tmp.encode() not in runs[0].stdout
    result = json.loads(runs[0].stdout)
    assert [r["status"] for r in result["items"]] == [
      "passed",
      "invalid",
      "missing",
      "unsupported",
      "failed",
      "invalid",
      "passed",
      "failed",
      "passed",
    ]
    assert result["items"][4]["result"]["failures"] == ["field:activation"]
    assert result["items"][7]["result"]["failures"] == [
      "field:hidden_size",
      "field:num_hidden_layers",
    ]
    manifest.write_text(json.dumps([good]))
    assert json.loads(subprocess.check_output(command))["passed"]
    manifest.write_text("[]")
    assert subprocess.run(command, check=False, capture_output=True).returncode == 2


def synthetic_header(config: dict) -> dict:
  """Independent layouts for the two pinned fixtures. No module names from the tracer."""
  tensors = {}
  offset = 0
  gpt = config["model_type"] == "gpt2"

  def add(name: str, *shape: int):
    nonlocal offset
    end = offset + math.prod(shape) * (4 if gpt else 2)
    tensors[name] = {
      "dtype": "F32" if gpt else "BF16",
      "shape": shape,
      "data_offsets": [offset, end],
    }
    offset = end

  if gpt:
    w = config["n_embd"]
    add("transformer.wte.weight", config["vocab_size"], w)
    add("transformer.wpe.weight", config["n_positions"], w)
    for i in range(config["n_layer"]):
      base = f"transformer.h.{i}."
      for norm in ("ln_1", "ln_2"):
        add(base + norm + ".weight", w)
        add(base + norm + ".bias", w)
      for part, x, y in (
        ("attn.c_attn", w, 3 * w),
        ("attn.c_proj", w, w),
        ("mlp.c_fc", w, 4 * w),
        ("mlp.c_proj", 4 * w, w),
      ):
        add(base + part + ".weight", x, y)
        add(base + part + ".bias", y)
    add("transformer.ln_f.weight", w)
    add("transformer.ln_f.bias", w)
    return tensors

  assert config["model_type"] == "qwen3" and not config["tie_word_embeddings"]
  w, f, head = config["hidden_size"], config["intermediate_size"], config["head_dim"]
  q, kv = head * config["num_attention_heads"], head * config["num_key_value_heads"]
  add("model.embed_tokens.weight", config["vocab_size"], w)
  for i in range(config["num_hidden_layers"]):
    base = f"model.layers.{i}."
    for part, width in (("q", q), ("k", kv), ("v", kv)):
      add(base + f"self_attn.{part}_proj.weight", width, w)
    add(base + "self_attn.o_proj.weight", w, q)
    for part in ("q", "k"):
      add(base + f"self_attn.{part}_norm.weight", head)
    for part in ("gate", "up"):
      add(base + f"mlp.{part}_proj.weight", f, w)
    add(base + "mlp.down_proj.weight", w, f)
    add(base + "input_layernorm.weight", w)
    add(base + "post_attention_layernorm.weight", w)
  add("model.norm.weight", w)
  add("lm_head.weight", config["vocab_size"], w)
  return tensors


def check_inventory(name: str, doc: dict, binary: Path, traces: list[GraphIR]) -> int:
  """Compare an independent config-derived header to the full official meta inventory."""
  import torch
  from transformers import GPT2Config, GPT2LMHeadModel, Qwen3Config, Qwen3ForCausalLM

  repo, revision, digest = SOURCES[name]
  raw = (Path(__file__).parent / "fixtures/upstream" / f"{name}.json").read_bytes()
  cfg = public_config(name)
  tied = name == "gpt2-xl"
  with torch.device("meta"):
    model = (
      GPT2LMHeadModel(GPT2Config.from_dict(cfg.copy()))
      if tied
      else Qwen3ForCausalLM(Qwen3Config.from_dict(cfg.copy()))
    )
    if model.config.dtype is not None:
      assert isinstance(model.config.dtype, torch.dtype)
      torch.nn.Module.to(model, dtype=model.config.dtype)
    model.tie_weights()
  output = model.get_output_embeddings()
  assert output is not None
  assert (model.get_input_embeddings().weight is output.weight) == tied
  assert doc["components"][0]["parameters"]["tie_word_embeddings"] is tied
  params = dict(model.named_parameters())
  assert len(params) == (580 if tied else 399)
  stored = set(model.state_dict())
  assert stored - params.keys() == ({"lm_head.weight"} if tied else set())
  assert not stored.intersection(dict(model.named_buffers()))
  expected = {k: [list(p.shape), str(p.dtype).removeprefix("torch.")] for k, p in params.items()}
  tensors = synthetic_header(cfg)

  def compare(buffers: list[str]) -> dict:
    data = json.dumps(tensors).encode()
    spec = {
      "sha256": hashlib.sha256(data).hexdigest(),
      "component": "text",
      "tensors": expected,
      "buffers": buffers,
    }
    lock = {"model_id": repo, "revision": revision, "raw_sha256": digest, "header": spec}
    return verify_sources(raw, doc, "text", lock, data)["checkpoint"]

  result = compare([])
  assert result["status"] == "matched_inventory", result
  assert result["matched"] == len(params)
  assert result["framework_unique"] == sum(p.numel() for p in params.values())
  if not tied:
    # Previously recorded geometry of the original five Qwen3-8B shard headers.
    assert (
      result["header_sha256"] == "c759a42e49102959fb29cbf67b87815895a6830a2f09207c87c7235c88605fd0"
    )
  check_native_headers(binary, traces, raw, tensors, result, tied)
  key = "transformer.ln_f.weight" if tied else "model.norm.weight"
  assert compare([key])["status"] == "conflict"
  tensors["other.weight"] = tensors.pop(key)
  wrong = compare([])
  assert wrong["issues"] == {key: ["missing"], "other.weight": ["unexpected"]}
  assert wrong["status"] == "mismatch" and wrong["storage_bytes"] == result["storage_bytes"]
  return len(params)


def check_native_headers(
  binary: Path, traces: list[GraphIR], raw: bytes, tensors: dict, reference: dict, tied: bool
) -> None:
  """Run synthetic header prefixes through enrichment and the native coverage gate."""
  from llm_dag_tracer.repo_probe import enrich_graph_ir

  key = "transformer.h.47.attn.c_attn.weight" if tied else "model.layers.35.self_attn.k_proj.weight"
  with TemporaryDirectory() as temp:
    root = Path(temp)
    (root / "config.json").write_bytes(raw)
    for transpose in (False, True):
      header = deepcopy(tensors)
      if transpose:
        header[key]["shape"] = header[key]["shape"][::-1]
      data = json.dumps(header).encode()
      (root / "model.safetensors").write_bytes(len(data).to_bytes(8, "little") + data)
      for graph in traces:
        ir = graph.model_copy(deep=True)
        _, warnings = enrich_graph_ir(ir, root, all_shards=True)
        assert not warnings, warnings
        exported = subprocess.check_output(
          [binary, "evidence", "export", "-"], input=ir.model_dump_json().encode()
        )
        subprocess.run(
          [binary, "evidence", "validate", "-"], input=exported, check=True, capture_output=True
        )
        doc = json.loads(exported)
        result = verify_sources(raw, doc, "text")
        check = evaluate(result, strict=True, checkpoint="complete")
        weights = doc["components"][0]["traces"][0]["weights"]
        assert result["identity"] == "missing"
        assert not evaluate(result, strict=True, identity="captured")["passed"]
        assert weights["total_bytes"] == reference["storage_bytes"]
        coverage = weights["coverage"]
        if transpose:
          assert check["failures"] == ["checkpoint:complete"]
          assert weights["status"] == "shape_mismatch"
          assert coverage["shape_mismatches"] == [key]
        else:
          assert check["passed"], weights
          assert weights["header_sha256"] == reference["header_sha256"]
          assert coverage["verified_params"] == reference["framework_unique"]
          assert weights["total_tensors"] == reference["matched"]


def check_vl_decode(binary: Path, doc: dict, prefill_only: dict) -> None:
  from llm_dag_tracer.verify import evaluate

  config = (Path(__file__).parent / "fixtures/upstream" / "qwen2-5-vl-72b.json").read_bytes()

  def verify_decode(document):
    result = verify_sources(config, document, "text")
    return evaluate(result, strict=True, modes=("decode",))

  assert verify_decode(doc)["passed"]
  # Preserve unique parameters and move the token table into
  # an untraced projection. Conservation alone cannot reject this report.
  swapped = deepcopy(doc)
  params = swapped["components"][0]["parameters"]
  parts = params["breakdown"]
  parts["embedding"], parts["output_head"] = parts["output_head"], parts["embedding"]
  params["active_excl_embedding"] = params["active_incl_embedding"] - parts["embedding"]
  subprocess.run(
    [binary, "evidence", "validate", "-"],
    input=json.dumps(swapped).encode(),
    check=True,
    capture_output=True,
  )
  assert verify_decode(swapped)["failures"] == ["component_inventory"]
  decode, prefill = doc["components"][0]["traces"]
  assert decode["mode"] == "decode" and prefill["mode"] == "prefill"
  assert len(doc["components"][0]["layers"]) == 80
  changed = deepcopy(doc)
  cache = changed["components"][0]["traces"][0]["cache"]
  cache["per_layer_elems_per_token"][47] += 1
  cache["total_elems_per_token"] += 1
  cache["total_bytes_per_token"] += 2
  subprocess.run(
    [binary, "evidence", "validate", "-"],
    input=json.dumps(changed).encode(),
    check=True,
    capture_output=True,
  )
  assert verify_decode(changed)["failures"] == ["text_cache"]
  assert "mode:decode" in verify_decode(prefill_only)["failures"]


def check_task(name: str, doc: dict, binary: Path) -> int:
  repo, revision, digest = SOURCES[name]
  pin, shape = TASKS[name]
  raw = (FIXTURES / f"{name}.json").read_bytes()
  lock = {"model_id": repo, "revision": revision, "raw_sha256": digest, "task": pin}

  def status(document):
    return verify_sources(raw, document, "text", lock)["task"]["status"]

  assert doc["components"][0]["traces"][0]["outputs"][0]["shape"] == shape
  assert status(doc) == "match"
  wrong = deepcopy(doc)
  component = wrong["components"][0]
  if name == "bge-m3":
    component["pooling"] = "lasttoken"
  else:
    component["resolved_class"] = (
      "RobertaForMaskedLM" if name.startswith("bert") else "BertForSequenceClassification"
    )
  assert status(wrong) == "mismatch"

  # Keep each negative control structurally valid. Native rejection alone
  # would leave the independent task comparison untested.
  changes = 0
  for key in ("inputs", "mask", "seq_len", "token_axis", "mask_batch", "token_dtype"):
    changed = deepcopy(doc)
    trace = changed["components"][0]["traces"][0]
    tokens, mask = trace["inputs"]
    expected = "unknown"
    if key == "inputs":
      del trace["inputs"]
      del changed["evidence"]["/components/0/traces/0/inputs"]
    elif key == "mask":
      trace["inputs"].remove(mask)
    elif key == "seq_len":
      del trace["seq_len"]
    else:
      expected = "mismatch"
      if key == "token_axis":
        tokens["shape"][1] += 1
      elif key == "mask_batch":
        mask["shape"][0] += 1
      else:
        tokens["dtype"] = "float32"
    subprocess.run(
      [binary, "evidence", "validate", "-"],
      input=json.dumps(changed).encode(),
      stdout=subprocess.DEVNULL,
      check=True,
    )
    assert status(changed) == expected, (name, key)
    explicit = verify_sources(raw, changed, "text", task=pin["name"])
    assert explicit["task"]["status"] == expected, (name, key)
    changes += 1
  return changes


def check_nested_tasks(binary: Path) -> None:
  # Synthetic local repository. Each parent width disagrees with the
  # BERT component, including the opposite label count for a reranker.
  for task, cls, field, expected in (
    ("encoder", "BertModel", "hidden_size", 16),
    ("embedding", "BertModel", "hidden_size", 16),
    ("masked_lm", "BertForMaskedLM", "vocab_size", 47),
    ("classifier", "BertForSequenceClassification", "num_labels", 3),
    ("reranker", "BertForSequenceClassification", "num_labels", 1),
  ):
    text = {
      "model_type": "bert",
      "architectures": [cls],
      "hidden_size": 16,
      "num_hidden_layers": 1,
      "num_attention_heads": 2,
      "intermediate_size": 32,
      "vocab_size": 47,
      "num_labels": 1 if task == "reranker" else 3,
    }
    parent = {
      "model_type": "llava",
      "architectures": ["LlavaForConditionalGeneration"],
      "hidden_size": 77,
      "vocab_size": 87,
      "num_labels": 3 if task == "reranker" else 1,
      "text_config": text,
    }
    raw = json.dumps(parent).encode()
    repo = "sample/nested-bert"
    pin = {"name": task, "resolved_class": cls}
    lock = {
      "model_id": repo,
      "revision": "1" * 40,
      "raw_sha256": hashlib.sha256(raw).hexdigest(),
      "task": pin,
    }
    with TemporaryDirectory() as temp, chdir(temp):
      root = Path(repo)
      root.mkdir(parents=True)
      if task == "embedding":
        pin["pooling"] = "cls_token"
        write_pooling(root, pin["pooling"], text["hidden_size"])
      (root / "config.json").write_bytes(raw)
      graph = trace_model(repo, seq_len=8, enrich=task == "embedding")
      path = Path("graph.json")
      path.write_text(graph.model_dump_json())
      doc = json.loads(subprocess.check_output([binary, "evidence", "export", path]))
    shape = doc["components"][0]["traces"][0]["outputs"][0]["shape"]
    assert shape[-1] == expected
    for width in (expected, parent[field]):
      shape[-1] = width
      failures = []
      if task == "embedding" and width != expected:
        # Native validation requires the pooled and reported widths to agree.
        # A coherent substitution must fail both independent comparisons.
        doc["components"][0]["architecture"]["hidden_size"] = width
        failures.append("field:hidden_size")
      subprocess.run(
        [binary, "evidence", "validate", "-"],
        input=json.dumps(doc).encode(),
        stdout=subprocess.DEVNULL,
        check=True,
      )
      assert evaluate(verify_sources(raw, doc, "text"), strict=True)["failures"] == failures
      if width != expected:
        failures.append(f"task:{task}")
      for checks in (
        verify_sources(raw, doc, "text", lock=lock),
        verify_sources(raw, doc, "text", task=task),
      ):
        result = evaluate(checks, strict=True)
        assert result["failures"] == failures, (task, width, result["failures"])


def check_elementwise(graph: GraphIR) -> Counter[str]:
  """Cross-check meta replay with the actual outputs recorded by torch.export."""
  report = elementwise_flops(graph)
  nodes = (n for n in graph.nodes if n.op in ("aten.add.Tensor", "aten.mul.Tensor"))
  counts: Counter[str] = Counter()
  for node, row in zip(nodes, report["rows"], strict=True):
    assert node.flops == 0 and node.repeat_count and node.repeat_count > 0, node.id
    assert (row["node_id"], row["op"]) == (node.id, node.op)
    (out,) = node.outputs
    assert all(d >= 0 for d in out.shape)
    if out.dtype in ("float16", "bfloat16", "float32", "float64"):
      status, value = "counted", math.prod(out.shape)
    else:
      assert out.dtype in ("bool", "int32", "int64"), out.dtype
      status, value = "non_floating", 0
    assert row["status"] == status and row["traced_flops"] == value, row
    assert row["expanded_flops"] == value * node.repeat_count, row
    op = node.op.split(".")[1]
    counts[f"{op}_{status}"] += 1
    counts["elementwise_traced"] += value
    counts["elementwise_expanded"] += value * node.repeat_count
  assert report["traced_subtotal"] == counts["elementwise_traced"]
  assert report["expanded_subtotal"] == counts["elementwise_expanded"]
  for key, count in report["counts"].items():
    assert count == counts[f"add_{key}"] + counts[f"mul_{key}"], key
  return counts


def check_operator_work(graph: GraphIR) -> Counter[str]:
  """Check the pinned exports from tensor sizes independently of meta execution."""
  report = operator_work(graph)
  rows = iter(report["rows"])
  counts: Counter[str] = Counter()
  calls: Counter[str] = Counter()
  expanded: Counter[str] = Counter()
  for node in graph.nodes:
    if node.kind != "op" or not node.inputs:
      continue
    op = node.op
    shape = node.inputs[0].shape
    n = math.prod(shape)
    other = {}
    if op in ("nn.Linear", "aten.linear.default") and len(node.inputs) == 3:
      _, weight, bias = node.inputs
      assert weight.shape == [bias.shape[0], shape[-1]]
      assert node.outputs[0].shape == shape[:-1] + bias.shape
      assert node.flops == 2 * n * bias.shape[0]
      value = math.prod(shape[:-1]) * bias.shape[0]
    elif op in ("nn.Conv1d", "aten.conv1d.default") and len(node.inputs) == 3:
      _, weight, bias = node.inputs
      channels, width, kernel = weight.shape
      batch, inputs, length = shape
      stride, pad, dilation = [
        json.loads(node.attrs.get(f"arg_{k}", d))[0]
        for k, d in [(3, "[1]"), (4, "[0]"), (5, "[1]")]
      ]
      groups = int(node.attrs.get("arg_6", "1"))
      assert width * groups == inputs and channels % groups == 0 and bias.shape == [channels]
      steps = (length + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1
      assert node.outputs[0].shape == [batch, channels, steps]
      value = batch * channels * steps
      assert node.flops == 2 * value * width * kernel
    elif op == "aten.addmm.default":
      bias, left, right = node.inputs
      tokens, inner = left.shape
      assert right.shape == [inner, bias.shape[0]] and not node.attrs
      assert node.outputs[0].shape == [tokens, *bias.shape]
      value = tokens * bias.shape[0]
      assert node.flops == 2 * inner * value
    elif op == "aten.baddbmm.default":
      # Locked BLOOM scales each 64-wide dot product, then adds ALiBi.
      assert node.attrs == {"beta": "1.0", "alpha": "0.125"}
      assert [t.shape for t in node.inputs] == [[16, 1, 8], [16, 8, 64], [16, 64, 8]]
      assert node.outputs[0].shape == [16, 8, 8]
      value = 2 * 16 * 8 * 8
      assert node.flops == 64 * value
    elif op == "aten.avg_pool1d.default":
      assert node.attrs == {"arg_1": "[2]", "arg_2": "[2]"} and shape[-1] % 2 == 0
      assert node.outputs[0].shape == [*shape[:-1], shape[-1] // 2]
      value = n
    elif op in (
      "aten.abs.default",
      "aten.sign.default",
      "aten.pow.Tensor_Tensor",
      "aten.pow.Scalar",
    ):
      value = 0
      if node.outputs[0].dtype not in ("int32", "int64"):
        other = {op.split(".")[1]: math.prod(node.outputs[0].shape)}
    elif op in ("aten.clamp_min.default", "aten.maximum.default"):
      value = 0
      if node.outputs[0].dtype not in ("int32", "int64"):
        other = {"comparisons": math.prod(node.outputs[0].shape)}
    elif op == "aten.div_.Tensor":
      assert node.inputs[0].role == "activation" and node.inputs[0].source_output_index == 0
      assert node.inputs[1].shape == [*shape[:-1], 1]
      value = n
    elif op in ("aten.rsub.Scalar", "aten.reciprocal.default"):
      value = n
    elif op in ("aten.add.Tensor", "aten.mul.Tensor", "aten.sub.Tensor", "aten.div.Tensor"):
      value = math.prod(node.outputs[0].shape)
    elif op in ("aten.square.default", "aten.add_.Tensor"):
      assert node.outputs[0].shape == shape and node.outputs[0].dtype == node.inputs[0].dtype
      if op == "aten.add_.Tensor":
        assert node.inputs[0].role == "activation"
        if node.inputs[0].dtype != "int64":
          assert len(node.inputs) == 2 and node.inputs[1].shape == shape
      value = n
    elif op == "aten.clamp.default":
      assert node.outputs[0].shape == shape
      value = 0
      if node.inputs[0].dtype == "float16":
        assert node.attrs == {"arg_1": "-64504.0", "arg_2": "64504.0"}
        other = {"comparisons": 2 * n}
      else:
        keys = graph.trace.cache_len + graph.trace.seq_len
        assert node.inputs[0].dtype == "int32" and node.attrs == {
          "arg_1": "0",
          "arg_2": str(keys - 1),
        }
    elif op == "aten.sum.dim_IntList":
      value = n - math.prod(node.outputs[0].shape)
    elif op == "aten.mean.dim":
      value = n
    elif op == "aten.cumsum.default":
      axis = int(node.attrs["arg_1"]) % len(shape)
      value = n - math.prod(shape[:axis] + shape[axis + 1 :])
    elif op == "aten.layer_norm.default":
      assert len(node.inputs) == 3 and node.inputs[1].shape == shape[-1:]
      groups = math.prod(shape[:-1])
      value, other = groups * (7 * shape[-1] + 1), {"rsqrt": groups}
    elif op == "aten.linalg_vector_norm.default":
      assert node.attrs["arg_2"] == "[-1]"
      groups = math.prod(shape[:-1])
      value, other = groups * (2 * shape[-1] - 1), {"sqrt": groups}
    elif op == "aten.softmax.int":
      assert node.attrs["arg_1"] == "-1"
      groups = math.prod(shape[:-1])
      value = groups * (3 * shape[-1] - 1)
      other = {"comparisons": groups * (shape[-1] - 1), "exp": n}
    elif op == "aten.scatter_add_.default" and node.outputs[0].dtype == "bfloat16":
      # The Qwen4 window includes an extra group. Only source elements are added.
      _, index, source = node.inputs
      assert index.shape == source.shape and node.attrs == {"arg_1": "1"}
      assert source.shape[:2] == [graph.trace.batch_size, graph.trace.seq_len]
      value = 0
    elif op == "aten.softplus.default":
      assert not node.attrs and node.outputs[0].shape == shape and n > 0
      other = {"comparisons": n}
      value = 0
    elif op == "aten.pow.Tensor_Scalar":
      value = n * {"2": 1, "3.0": 2}[node.attrs["arg_1"]]
    elif op == "aten.gelu.default":
      assert not node.attrs
      value, other = 4 * n, {"erf": n}
    elif op in ("aten.silu.default", "aten.sigmoid.default", "aten.exp.default"):
      value = n * {"aten.silu.default": 3, "aten.sigmoid.default": 2, "aten.exp.default": 0}[op]
      other = {"exp": n}
    elif op == "aten.neg.default":
      assert node.outputs[0].shape == shape and node.outputs[0].dtype == node.inputs[0].dtype
      value = 0
      if node.inputs[0].dtype in ("int32", "int64"):
        counts["work_neg_non_floating"] += 1
      else:
        other = {"neg": n}
    elif op in (
      "aten.rsqrt.default",
      "aten.tanh.default",
      "aten.relu.default",
      "aten.sin.default",
      "aten.cos.default",
      "aten.log.default",
      "aten.sqrt.default",
    ):
      value = 0
      other = {"comparisons" if op == "aten.relu.default" else op.split(".")[1]: n}
    else:
      continue
    row = next(rows, None)
    assert row and (row["node_id"], row["op"]) == (node.id, op), node.id
    repeat = node.repeat_count
    assert repeat and repeat > 0
    if op in ("nn.Linear", "aten.linear.default"):
      counts["work_linear_bias"] += value * repeat
    elif op == "aten.addmm.default":
      counts["work_addmm_bias"] += value * repeat
    elif op == "aten.baddbmm.default":
      counts["work_baddbmm_output"] += value * repeat
    elif op in ("nn.Conv1d", "aten.conv1d.default"):
      counts["work_conv1d_bias"] += value * repeat
    else:
      assert node.flops == 0
    (out,) = node.outputs
    if op == "aten.scatter_add_.default":
      size = math.prod(node.inputs[2].shape)
      assert row["status"] == "unknown" and row["reason"] == "requires_binary_attention_mask"
      assert row["traced_flops"] is row["expanded_flops"] is None
      assert row["if_binary_attention_mask"] == {
        "traced_flops": size,
        "expanded_flops": size * repeat,
      }
    elif op == "aten.softplus.default":
      assert row["status"] == "unknown" and row["reason"] == "data_dependent_softplus"
      assert row["traced_flops"] is row["expanded_flops"] is None
      for mode, size in (("traced", out.shape), ("expanded", [*out.shape, repeat])):
        limit = math.prod(size)
        assert row["softplus_bounds"][mode] == {
          "scalar_flops": [0, 0],
          "exp": [0, limit],
          "log1p": [0, limit],
        }
    elif out.dtype in ("int32", "int64", "bool"):
      assert op in (
        "aten.add.Tensor",
        "aten.add_.Tensor",
        "aten.mul.Tensor",
        "aten.sub.Tensor",
        "aten.cumsum.default",
        "aten.neg.default",
        "aten.abs.default",
        "aten.clamp_min.default",
        "aten.clamp.default",
      )
      assert row["status"] == "non_floating", row
      value = 0
    else:
      assert row["status"] == "counted", row
    scaled = {key: amount * repeat for key, amount in other.items()}
    if op not in ("aten.softplus.default", "aten.scatter_add_.default"):
      assert (row["traced_flops"], row["expanded_flops"]) == (value, value * repeat), row
    assert row.get("traced_other", {}) == other and row.get("expanded_other", {}) == scaled, row
    counts[f"work_{row['status']}"] += 1
    counts["work_traced"] += value
    counts["work_expanded"] += value * repeat
    # Keep explicit sqrt distinct from calls inside vector norms.
    name = op.split(".")[1]
    if name in ("sub", "div"):
      counts[f"work_explicit_{name}"] += value * repeat
    elif name in ("sin", "cos", "log", "sqrt"):
      counts[f"work_explicit_{name}"] += scaled[name]
    calls.update(other)
    expanded.update(scaled)
  assert next(rows, None) is None
  assert report["traced_subtotal"] == counts["work_traced"]
  assert report["expanded_subtotal"] == counts["work_expanded"]
  assert report["traced_other"] == dict(calls) and report["expanded_other"] == dict(expanded)
  for key, count in report["counts"].items():
    assert count == counts[f"work_{key}"]
  counts.update({f"work_expanded_{key}": count for key, count in expanded.items()})
  return counts


def check_sdpa(graph: GraphIR) -> Counter[str]:
  """Check dense products with PyTorch and reference work per softmax row."""
  from torch.utils.flop_counter import sdpa_flop_count

  report = sdpa_work(graph)
  nodes = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  assert report["counts"] == {"match": len(nodes), "unknown": 0, "mismatch": 0}
  traced: Counter[str] = Counter()
  expanded: Counter[str] = Counter()
  for node, row in zip(nodes, report["rows"], strict=True):
    assert row["node_id"] == node.id and node.repeat_count and node.repeat_count > 0
    q, k, v = node.inputs[:3]
    (out,) = node.outputs
    assert out.shape == [*q.shape[:-1], v.shape[-1]]
    matrix = sdpa_flop_count(q.shape, k.shape, v.shape)
    assert matrix == node.flops == row["recorded_flops"]
    width = k.shape[-2]
    groups = math.prod(out.shape[:-1])
    scale = float(node.attrs.get("scale", 1 / math.sqrt(q.shape[-1])))
    extra = int(scale != 1) + int(len(node.inputs) == 4 and node.inputs[3].dtype != "bool")
    work = {
      "matrix_flops": matrix,
      "scalar_flops": groups * (width * (2 + extra) + width - 1),
      "exp": groups * width,
      "comparisons": groups * (width - 1),
    }
    scaled = {unit: n * node.repeat_count for unit, n in work.items()}
    assert row["traced"] == work and row["expanded"] == scaled
    traced.update(work)
    expanded.update(scaled)
  assert report["traced"] == dict(traced) and report["expanded"] == dict(expanded)
  return Counter({"sdpa_nodes": len(nodes), **{f"sdpa_{k}": v for k, v in expanded.items()}})


def check_qwen_parents(binary: Path, output: Path) -> Counter[str]:
  import torch
  from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration

  counts = Counter()
  for name in ("qwen2-5-vl-72b", "qwen2-5-omni-7b"):
    repo, revision, digest = SOURCES[name]
    raw = (FIXTURES / f"{name}.json").read_bytes()
    lock = {"model_id": repo, "revision": revision, "raw_sha256": digest}
    omni = name == "qwen2-5-omni-7b"
    towers = ["text", "vision", "audio"] if omni else ["text", "vision"]
    doc = export_pair(binary, output / f"{name}.json", repo, raw, repo, towers)

    def check(candidate, raw=raw, lock=lock):
      subprocess.run(
        [binary, "evidence", "validate", "-"],
        input=json.dumps(candidate).encode(),
        check=True,
        stdout=subprocess.DEVNULL,
      )
      return evaluate(verify_sources(raw, candidate, "text", lock), strict=True, identity="pinned")

    clean = check(doc)
    assert clean["passed"]
    inv = clean["multimodal"]
    assert inv["status"] == "match" and inv["shared"] == 0
    assert inv["parent"] == sum(inv[k] for k in towers) + inv["untraced_lm_head"]
    assert inv["breakdown_status"] == dict.fromkeys(towers, "match")
    assert inv["untraced_lm_head"] == (544_997_376 if omni else 1_245_708_288)
    if omni:
      with torch.device("meta"):
        parent = Qwen2_5OmniForConditionalGeneration(
          Qwen2_5OmniConfig.from_dict(public_config(name))
        )
        parent.tie_weights()
      thinker = set(parent.thinker.parameters())
      rest = set(parent.parameters()) - thinker
      assert sum(p.numel() for p in thinker) == inv["parent"] == 8_931_813_888
      assert rest == set(parent.talker.parameters()) | set(parent.token2wav.parameters())
      assert sum(p.numel() for p in rest) == 1_351_360_256 + 449_051_264
    for i, c in enumerate(doc["components"]):
      key = c["id"]
      for role in ("attention_or_ssm", "other" if key == "audio" else "dense_ffn"):
        changed = deepcopy(doc)
        bucket = changed["components"][i]["parameters"]["breakdown"]
        target = "other" if key == "text" else "output_head"
        bucket[role] -= 1
        bucket[target] += 1
        bad = check(changed)
        assert bad["failures"] == ["component_inventory"]
        assert bad["multimodal"]["differences"] == {f"{key}.{role}": -1, f"{key}.{target}": 1}
        counts["tower_transfers"] += 1
      changed = deepcopy(doc)
      del changed["components"][i]["parameters"]["breakdown"]
      missing = check(changed)
      assert missing["failures"] == [f"breakdown:{key}"]
      assert missing["multimodal"]["breakdown_status"][key] == "unknown"
      counts["tower_omissions"] += 1
    partial = export_pair(binary, output / "partial" / f"{name}.json", repo, raw, repo, ["text"])
    checked = check(partial)
    assert checked["passed"] and checked["multimodal"]["status"] == "unknown"
    assert checked["multimodal"]["missing_components"] == sorted(towers[1:])
    assert checked["multimodal"]["breakdown_status"] == {"text": "match"}
    assert check(doc) == clean
  assert counts == {"tower_transfers": 10, "tower_omissions": 5}
  return counts


def check_omni_audio(binary: Path) -> Counter[str]:
  # This extra graph exercises the audio tower independently of the pinned text report.
  name = "qwen2-5-omni-7b"
  config = public_config(name)
  graph = trace_model(config, component="audio", seq_len=8, enrich=False)
  with TemporaryDirectory() as temp:
    path = Path(temp) / "graph_ir_audio.json"
    path.write_text(graph.model_dump_json())
    raw = subprocess.check_output([binary, "evidence", "export", path])
  subprocess.run(
    [binary, "evidence", "validate", "-"], input=raw, check=True, stdout=subprocess.DEVNULL
  )
  doc = json.loads(raw)
  result = verify_sources((FIXTURES / f"{name}.json").read_bytes(), doc, "audio")
  required = ("num_attention_heads", "head_dim", "intermediate_size", "max_position_embeddings")
  assert evaluate(result, strict=True, fields=required)["passed"]
  inventory = result["multimodal"]
  assert inventory["scope"] == "thinker" and inventory["status"] == "unknown"
  assert inventory["projection_widths"] == {"audio": "match", "vision": "unknown"}
  for lost in (False, True):
    changed = deepcopy(doc)
    trace = changed["components"][0]["traces"][0]
    if lost:
      del trace["outputs"]
    else:
      trace["outputs"][0]["shape"].reverse()
    altered = verify_sources((FIXTURES / f"{name}.json").read_bytes(), changed, "audio")
    failures = evaluate(altered, strict=True, fields=required)["failures"]
    assert failures == (
      ["projection_width"] if lost else ["component_inventory", "projection_width"]
    )
  missing = evaluate(result, strict=True, fields=("num_key_value_heads",))
  assert missing["failures"] == ["field:num_key_value_heads"]
  counts = check_declarations(config, doc, binary)
  assert counts["match"] == counts["mutations"] == 9 and counts["loss_mutations"] == 7
  return Counter({f"omni_audio_{key}": n for key, n in counts.items()})


def export_pair(binary: Path, report: Path, repo: str, raw: bytes, source, components=None) -> dict:
  with TemporaryDirectory() as temp:
    root = Path(temp) / repo
    root.mkdir(parents=True)
    (root / "config.json").write_bytes(raw)
    with chdir(temp):
      pair = trace_components(source, components=components, seq_len=8, enrich=False)
    files = []
    for graph in pair:
      path = Path(temp) / f"graph_ir_{graph.model.component}.json"
      path.write_text(graph.model_dump_json())
      files.append(path)
    data = subprocess.check_output([binary, "evidence", "export", *files])
    assert temp.encode() not in data
    capture(files, data)
  report.parent.mkdir(parents=True, exist_ok=True)
  report.write_bytes(data)
  subprocess.run([binary, "evidence", "validate", report], stdout=subprocess.DEVNULL, check=True)
  return json.loads(data)


QWEN_AUDIO_RAW_SHA256 = "ab122e112e2450f10cec59216185bd519ccd7529c79d4c1c00255d43b97a037d"


def _paired_export(binary: Path, repo: str, revision: str | None) -> bytes:
  from llm_dag_tracer.repo_probe import repo_session_scope

  with repo_session_scope():
    graphs = []
    for mode in ("prefill", "decode"):
      graph = trace_model(repo, mode=mode, seq_len=8, cache_len=13)
      assert graph.model.source_revision == revision
      assert graph.enrichment and graph.enrichment.safetensors, graph.trace.warnings
      path = Path(f"graph_ir_{mode}.json")
      path.write_text(graph.model_dump_json())
      graphs.append(path)
    data = subprocess.check_output([binary, "evidence", "export", *graphs])
    subprocess.run(
      [binary, "evidence", "validate", "-"], input=data, check=True, capture_output=True
    )
    return data


def check_paired_header(binary: Path, output: Path, *, live: bool) -> None:
  """Use the original bytes offline. Only a fresh Hub resolution may claim capture."""
  import torch
  from transformers import Qwen2Config, Qwen2ForCausalLM

  name = "qwen2.5-0.5b"
  repo, revision, digest = SOURCES[name]
  raw = (FIXTURES / f"{name}.json").read_bytes()
  header = (FIXTURES.parent / "headers" / f"{name}.json").read_bytes()
  cfg = Qwen2Config.from_dict(json.loads(raw))
  assert cfg.dtype == torch.bfloat16
  with torch.device("meta"):
    model = Qwen2ForCausalLM(cfg).bfloat16()
  assert model.lm_head.weight is model.model.embed_tokens.weight
  tensors = {
    k: [list(p.shape), str(p.dtype).removeprefix("torch.")] for k, p in model.named_parameters()
  }
  assert len(tensors) == 290 and "lm_head.weight" not in tensors
  spec = {
    "component": "text",
    "revision": revision,
    "sha256": "bd808652be103f0e4e29786b9aa8829e0f38607880486926c7246ee2de577a76",
    "tensors": tensors,
  }
  lock = {"model_id": repo, "revision": revision, "raw_sha256": digest, "header": spec}
  modes = ("prefill", "decode")
  with TemporaryDirectory() as tmp, chdir(tmp):
    if not live:
      root = Path(repo)
      root.mkdir(parents=True)
      (root / "config.json").write_bytes(raw)
      (root / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    data = _paired_export(binary, repo, revision if live else None)
  doc = json.loads(data)
  result = verify_sources(raw, doc, "text", lock, header)
  assert result["identity"] == ("captured" if live else "archived")
  identity = "captured" if live else "pinned"
  for requirement in ("inventory", "complete"):
    checked = evaluate(result, strict=True, identity=identity, modes=modes, checkpoint=requirement)
    assert checked["passed"], checked["failures"]
  inventory = result["checkpoint"]
  assert inventory["header_sha256"] == result["native_header_sha256"]
  assert inventory["storage_bytes"] == sum(p.nbytes for p in model.parameters()) == 988_065_536
  assert inventory["unique_params"] == 494_032_768
  assert inventory["matched"] == len(tensors)
  with pytest.raises(ValueError, match="revision"):
    verify_sources(raw, doc, "text", dict(lock, header=dict(spec, revision="a" * 40)), header)
  missing = verify_sources(raw, doc, "text", lock)
  assert evaluate(missing, strict=True, checkpoint="inventory")["failures"] == [
    "checkpoint:inventory"
  ]
  key = "model.layers.23.self_attn.k_proj.weight"
  tensors[key][0].reverse()
  damaged = verify_sources(raw, doc, "text", lock, header)
  assert damaged["checkpoint"]["issues"] == {key: ["shape"]}
  assert evaluate(damaged, strict=True, checkpoint="complete")["failures"] == ["checkpoint"]
  output.mkdir(parents=True, exist_ok=True)
  (output / f"{name}.json").write_bytes(data)
  print(repo, revision, result["identity"], result["traces"], inventory)


def check_cohort_pairs(binary: Path, output: Path) -> None:
  from checkpoint_cohort import reconcile_layout
  from generative_cohort import check_inventory
  from test_phimoe import phi_generation_control, phi_pair
  from test_sharded_headers import (
    DEEPSEEK_FP8,
    DOTS,
    PAIRED,
    SMOL,
    STACKED,
    full_inventory,
    ocr_interfaces,
    paired_header,
    unpack_pair,
  )

  from llm_dag_tracer.repo_probe import read_indexed_safetensors
  from llm_dag_tracer.verify import layer_structure

  modes = ("prefill", "decode")
  for repo in (*PAIRED, SMOL, DOTS, *DEEPSEEK_FP8):
    with TemporaryDirectory() as tmp, chdir(tmp):
      raw, path, lock = unpack_pair(Path(tmp), repo)
      header = paired_header(path, lock)
      model, tensors = full_inventory(path, repo)
      lock["header"]["tensors"] = tensors
      data = _paired_export(binary, repo, None)
      doc = json.loads(data)
      (item,) = doc["components"]
      check_inventory(model, item)
      result = verify_sources(raw, doc, "text", lock, header)
      assert result["identity"] == "archived"
      checked = evaluate(
        result, strict=True, modes=modes, identity="pinned", checkpoint="inventory"
      )
      inventory = result["checkpoint"]
      assert inventory["header_sha256"] == result["native_header_sha256"]
      if repo in DEEPSEEK_FP8:
        declared = json.loads(path.read_bytes())["metadata"]["total_size"]
        assert inventory["index_total_size"] == declared != inventory["storage_bytes"]
        assert inventory["status"] == "conflict" and not inventory["issues"]
        assert inventory["unique_params"] == inventory["framework_unique"]
        assert checked["failures"] == ["checkpoint", "checkpoint:inventory"]
      elif isinstance(header, Path):
        assert (
          inventory["storage_bytes"] == json.loads(header.read_bytes())["metadata"]["total_size"]
        )
      if repo == SMOL:
        assert checked["failures"] == ["checkpoint", "checkpoint:inventory"]
        assert inventory["issues"] == {name: ["dtype"] for name in tensors}
        assert inventory["declared_dtypes"] == {"/torch_dtype": "bfloat16"}
        assert inventory["trace_dtypes"] == dict.fromkeys(modes, "bfloat16")
        assert inventory["dtype_mismatches"] == [
          {
            "expected": "bfloat16",
            "stored": "float32",
            "tensor_count": 272,
            "storage_bytes": 538_060_032,
          }
        ]
      elif repo not in DEEPSEEK_FP8:
        assert checked["passed"], checked["failures"]
        assert "dtype_mismatches" not in inventory
      native = evaluate(result, strict=True, modes=modes, identity="pinned", checkpoint="complete")
      if repo == SMOL:
        assert native["failures"] == ["checkpoint"]
      elif repo in (*STACKED, DOTS, *DEEPSEEK_FP8):
        expected = ["checkpoint"] if repo in DEEPSEEK_FP8 else []
        assert native["failures"] == [*expected, "checkpoint:complete"]
        assert set(result["traces"].values()) == {"unverified_layout"}
        cfg = json.loads(raw)
        dense = cfg.get("first_k_dense_replace", cfg.get("num_dense_layers", 0))
        banks = 2 * (cfg["num_hidden_layers"] - dense)
        assert all(t["weights"]["coverage"]["unverified_layout"] == banks for t in item["traces"])
        if repo == DOTS:
          # This additional release has no matching original capture to replay later.
          archive = read_indexed_safetensors(path)
          layouts = []
          for mode in modes:
            graph = GraphIR.model_validate_json(Path(f"graph_ir_{mode}.json").read_bytes())
            assert (
              layer_structure(model, graph)["parameters"]["unique"] == inventory["unique_params"]
            )
            trace = next(t for t in item["traces"] if t["mode"] == mode)
            layouts.append(
              reconcile_layout(graph, cfg, archive, trace["weights"]["coverage"], inventory)
            )
          assert layouts[0] == layouts[1] and layouts[0]["banks"] == banks
      else:
        assert native["passed"], native["failures"]
    name = repo.replace("/", "--") if repo == DOTS else repo.split("/")[-1].lower()
    (output / f"{name}.json").write_bytes(data)
    print(repo, lock["revision"], result["identity"], result["traces"], inventory)

  with TemporaryDirectory() as tmp:
    ocr = ocr_interfaces(Path(tmp))
  (output / "deepseek-ocr.interfaces.json").write_text(json.dumps(ocr, indent=2) + "\n")
  print(ocr)

  with TemporaryDirectory() as tmp:
    phi, index, lock = phi_pair(Path(tmp))
    inventory = _pinned_inventory(index, lock, "text")
    assert inventory["issues"] == {}
    assert inventory["unique_params"] == sum(p.numel() for p in phi.parameters())
    # Relabel only a local control. Its evidence must fail to bind to the release.
    raw = (index.parent / "config.json").read_bytes()
    config = json.loads(raw)
    control = dict(config, architectures=[type(phi).__name__])
    paths, notes = [], {}
    for mode in modes:
      graph = trace_model(control, mode=mode, seq_len=4097, cache_len=4096, enrich=False)
      notes[mode] = graph.trace.warnings
      path = Path(tmp) / f"control-{mode}.json"
      path.write_text(graph.model_dump_json())
      paths.append(path)
    data = subprocess.check_output([binary, "evidence", "export", *paths])
    subprocess.run(
      [binary, "evidence", "validate", "-"], input=data, check=True, capture_output=True
    )
    doc = json.loads(data)
    (item,) = doc["components"]
    check_inventory(phi, item)
    with pytest.raises(ValueError, match="config digest"):
      bind_source(raw, doc)
    rows = compare_config(config, doc, "text")
    assert [r["field"] for r in rows if r["status"] in {"conflict", "mismatch"}] == [
      "architectures"
    ]
    assert {"rope_scaling", "moe_intermediate_size"} <= {
      r["field"] for r in rows if r["status"] == "match"
    }
    summary = {
      "model_id": lock["model_id"],
      "revision": lock["revision"],
      "raw_sha256": lock["raw_sha256"],
      "index_sha256": lock["header"]["sha256"],
      "declared_class": phi.config.architectures[0],
      "built_in_class": type(phi).__name__,
      "exact_class": phi.config.architectures == [type(phi).__name__],
      "inventory": inventory,
      "built_in_control": {
        "config_sha256": doc["identity"]["config_sha256"],
        "generation": phi_generation_control(phi, raw),
        "provenance": doc["provenance"],
        "moe_intermediate_size": item["architecture"]["moe_intermediate_size"],
        "parameters": item["parameters"],
        "warnings": notes,
      },
    }
  (output / "phi-3.5-moe-instruct.inventory.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(summary)


def check_cached_snapshots(binary: Path, output: Path) -> None:
  """Require real offline Hub refs. Never seed the cache from the fixture manifest."""
  from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

  if not HF_HUB_OFFLINE:
    raise SystemExit("cached snapshots require HF_HUB_OFFLINE=1")
  cases = {
    "qwen3-8b": "text",
    "qwen4-35b-a3b": "text",
    "qwen2-5-vl-72b": "text",
    "qwen2-5-omni-7b": "text",
    "t5-small": "text_encoder",
    "whisper-large-v3": "encoder",
    "qwen2-audio-7b": "audio",
  }
  output.mkdir(parents=True, exist_ok=True)
  for name, component in cases.items():
    repo, revision, digest = (SOURCES | SPEECH_CONFIGS)[name]
    if name == "qwen2-audio-7b":
      digest = QWEN_AUDIO_RAW_SHA256
    lock = {"model_id": repo, "revision": revision, "raw_sha256": digest}
    cache = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    raw = (cache / "snapshots" / revision / "config.json").read_bytes()
    graph = trace_model(repo, component=component, seq_len=8, enrich=False)
    data = subprocess.check_output(
      [binary, "evidence", "export", "-"], input=graph.model_dump_json().encode()
    )
    subprocess.run(
      [binary, "evidence", "validate", "-"], input=data, check=True, capture_output=True
    )
    doc = json.loads(data)
    assert doc["identity"]["raw_config_sha256"] == digest
    assert not any(d["code"] == "weak_identity" for d in doc.get("diagnostics", []))
    result = verify_sources(raw, doc, component, lock)
    checked = evaluate(result, strict=True, identity="captured")
    assert checked["passed"], (name, checked["failures"])
    assert result["traces"] == {"prefill": "absent"}
    for key, value in (("model_id", "org/wrong"), ("revision", "0" * 40)):
      with pytest.raises(ValueError, match="mismatch"):
        bind_source(raw, doc, {**lock, key: value})
    with pytest.raises(ValueError, match="raw config digest"):
      bind_source(raw + b" ", doc, lock)
    archived = deepcopy(doc)
    del archived["identity"]["source_revision"]
    assert bind_source(raw, archived, lock)[1] == "archived"
    assert bind_source(raw, archived)[1] == "missing"
    (output / f"{name}.json").write_bytes(data)
    print(name, component, revision, result["identity"])


def check_causal_ports(binary: Path, raw: bytes, original: dict) -> int:
  """Replay the prefill and decode regressions on real exported tensors."""
  doc = deepcopy(original)
  assert evaluate(verify_sources(raw, doc, "text"), strict=True)["passed"]
  edits, unknown = [], []
  for trace in doc["components"][0]["traces"]:
    inputs = trace["inputs"]
    if trace["mode"] == "prefill":
      ids, mask = inputs
      (logits,) = trace["outputs"]
      batch, length, vocab = logits["shape"]
      edits.extend(
        [
          (ids, "shape", [batch, length + 1], "prefill_input"),
          (ids, "dtype", "float32", "prefill_input"),
          (ids, "name", "decoder_input_ids", "prefill_input"),
          (mask, "shape", [batch, 1], "prefill_mask"),
          (mask, "dtype", "bool", "prefill_mask"),
          (mask, "name", "position_ids", "prefill_mask"),
          (logits, "shape", [batch, 1, vocab], "prefill_output"),
          (logits, "dtype", "int64", "prefill_output"),
          (logits, "name", "last_hidden_state", "prefill_output"),
          (logits, "shape", [batch, length, 1], "prefill_output"),
          (logits, "shape", [batch, -1, 1], "prefill_output"),
        ]
      )
      unknown.append((logits, "shape", [batch, -1, vocab], "prefill_output"))
    else:
      mask, position = inputs[1:3]
      batch, past = trace["batch_size"], trace["cache_len"]
      edits.extend(
        [
          (mask, "shape", [batch, past], "decode_mask"),
          (mask, "dtype", "float32", "decode_mask"),
          (mask, "name", "bad_mask", "decode_mask"),
          (position, "shape", [batch, past + 1], "decode_position"),
          (position, "dtype", "int32", "decode_position"),
          (position, "name", "other_position", "decode_position"),
        ]
      )
      unknown.extend(
        [
          (mask, "shape", [batch, -1], "decode_mask"),
          (position, "shape", [-1, 1], "decode_position"),
        ]
      )
  return check_port_edits(binary, raw, doc, "text", edits, unknown)


def check_cache_ports(binary: Path, raw: bytes, original: dict) -> int:
  """Challenge a verified public report without changing the archive candidate."""
  doc = deepcopy(original)
  trace = next(t for t in doc["components"][0]["traces"] if t["mode"] == "decode")
  cache = trace["cache"]
  inputs, outputs = trace["inputs"], trace["outputs"]
  if cache["cache_kind"] == "standard_kv":
    key, value = inputs[3:5]
    batch, heads, history, width = key["shape"]
    rates = cache["per_layer_elems_per_token"].copy()
    rates[0] -= 1
    rates[1] += 1
    edits = [
      (key, "shape", [batch, heads + 1, history, width], "cache_input"),
      (key, "name", "past_key_999", "cache_input"),
      (value, "dtype", "int64", "cache_input"),
      (outputs[1], "shape", [batch, heads, history + 1, width + 1], "cache_output"),
      (outputs[2], "shape", [batch, heads, history + 2, width], "cache_output"),
      (cache, "per_layer_elems_per_token", rates, "cache_storage"),
    ]
    unknown = [
      (key, "shape", [batch, heads, -1, width], "cache_input"),
      (trace, "outputs", outputs[:2] + outputs[3:], "cache_output"),
    ]
  else:
    past = inputs[-1]["shape"].copy()
    past[-1] += 1
    indexed = doc["components"][0]["model_type"] == "deepseek_v32"
    edits = [
      (inputs[-1], "shape", past, "indexed_cache" if indexed else "cache_input"),
      (outputs[-1], "dtype", "int64", "indexed_cache" if indexed else "cache_output"),
      (
        cache,
        "fixed_state_bytes",
        cache["fixed_state_bytes"] + 1,
        "indexed_cache" if indexed else "cache_storage",
      ),
    ]
    unknown = []
    # The pre-existing indexed contract compares an exact tensor map.
    shape = [*outputs[-1]["shape"][:-1], -1]
    if indexed:
      edits.append((outputs[-1], "shape", shape, "indexed_cache"))
    else:
      unknown.append((outputs[-1], "shape", shape, "cache_output"))
  return check_port_edits(binary, raw, doc, "text", edits, unknown)


def check_speech_ports(binary: Path, raw: bytes, original: dict, component: str) -> int:
  """Each edit must pass native validation and fail one model-specific requirement."""
  doc = deepcopy(original)
  (trace,) = next(c for c in doc["components"] if c["id"] == component)["traces"]
  assert evaluate(verify_sources(raw, doc, component), strict=True)["passed"]
  inputs, output = trace["inputs"], trace["outputs"][0]
  batch, length, width = output["shape"]
  edits = [
    (output, "name", "unexpected", "speech_output"),
    (output, "dtype", "int64", "speech_output"),
    (output, "shape", [batch * length, width], "speech_output"),
    (output, "shape", [batch, length + 1, width], "speech_output"),
    (inputs[0], "shape", [batch + 1, *inputs[0]["shape"][1:]], "speech_input"),
  ]
  if component == "decoder":
    edits.append((inputs[1], "shape", [batch, 750, 1280], "speech_input"))
    if trace["mode"] == "decode":
      edits.extend(
        [
          (trace["cache"], "fixed_state_bytes", 0, "whisper_cache"),
          (inputs[4], "shape", inputs[2]["shape"], "speech_input"),
          (trace["outputs"][1], "shape", inputs[2]["shape"], "speech_output"),
        ]
      )
  unknown = [(output, "shape", [batch, -1, width], "speech_output")]
  return check_port_edits(binary, raw, doc, component, edits, unknown)


def check_port_edits(
  binary: Path, raw: bytes, doc: dict, component: str, edits: list, unknown: list
) -> int:
  for status, cases in (("mismatch", edits), ("unknown", unknown)):
    for target, key, value, field in cases:
      saved = target[key]
      target[key] = value
      subprocess.run(
        [binary, "evidence", "validate", "-"],
        input=json.dumps(doc).encode(),
        check=True,
        stdout=subprocess.DEVNULL,
      )
      report = evaluate(verify_sources(raw, doc, component), strict=True)
      assert report["failures"] == [f"field:{field}"], (component, key, value, report["failures"])
      assert [r["status"] for r in report["rows"] if r["field"] == field] == [status]
      target[key] = saved
  return len(edits) + len(unknown)


def check_speech(binary: Path, output: Path) -> Counter[str]:
  counts: Counter[str] = Counter()
  for name, (repo, revision, digest) in SPEECH_CONFIGS.items():
    raw = (FIXTURES / f"{name}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    components = ["encoder", "decoder"]
    if name == "qwen2-audio-7b":
      # Restore the original trailing space before authenticating the archive.
      raw = raw.replace(b"],\n", b"], \n", 1)
      digest = QWEN_AUDIO_RAW_SHA256
      components = ["audio", "text"]
    lock = {"model_id": repo, "revision": revision, "raw_sha256": digest}
    doc = export_pair(binary, output / f"{name}.json", repo, raw, repo, components)
    assert doc["identity"]["raw_config_sha256"] == digest
    assert {c["id"] for c in doc["components"]} == set(components)
    encoder = components[0]
    fields = ("num_mel_bins", "input_frames")
    result = verify_sources(raw, doc, encoder, lock)
    counts["speech_port_rejections"] += check_speech_ports(binary, raw, doc, encoder)
    if name == "whisper-large-v3":
      counts["speech_port_rejections"] += check_speech_ports(binary, raw, doc, "decoder")
      # Keep the extra cached step separate from the archived prefill pair.
      graph = trace_model(
        FIXTURES / f"{name}.json",
        component="decoder",
        mode="decode",
        cache_len=13,
        batch_size=2,
        enrich=False,
      )
      data = subprocess.check_output(
        [binary, "evidence", "export", "-"], input=graph.model_dump_json().encode()
      )
      subprocess.run(
        [binary, "evidence", "validate", "-"], input=data, check=True, stdout=subprocess.DEVNULL
      )
      counts["speech_port_rejections"] += check_speech_ports(
        binary, raw, json.loads(data), "decoder"
      )
    inventory = result["multimodal"]
    assert inventory["status"] == inventory["role_status"] == inventory["buffer_status"] == "match"
    if encoder == "audio":
      assert inventory["parent"] == 8_397_094_912
      text = verify_sources(raw, doc, "text", lock)
      required = ("effective.hidden_size", "effective.num_hidden_layers")
      assert evaluate(text, strict=True, fields=required, identity="pinned")["passed"]
      assert evaluate(text, strict=True)["failures"] == [
        "field:hidden_size",
        "field:num_hidden_layers",
      ]
      for key, value in zip(required, (4096, 32), strict=True):
        field = key.split(".")[1]
        rows = {r["field"]: r for r in text["rows"]}
        assert rows[key]["expected"] == value and rows[field]["status"] == "unknown"
        for wrong in (value - 1, None):
          changed = deepcopy(doc)
          item = next(c for c in changed["components"] if c["id"] == "text")
          item["architecture"][field] = wrong
          if field == "num_hidden_layers" and wrong is not None:
            # Preserve v1 stack length and evidence targets for a coordinated truncation.
            item["layers"].pop()
            base = rows[key]["pointer"].split("/architecture/")[0]
            del changed["evidence"][f"{base}/layers/{wrong}/type"]
          if wrong is None:
            changed["evidence"][rows[key]["pointer"]] = {
              "state": "unknown",
              "reason": "unavailable_metadata",
            }
          subprocess.run(
            [binary, "evidence", "validate", "-"],
            input=json.dumps(changed).encode(),
            stdout=subprocess.DEVNULL,
            check=True,
          )
          check = verify_sources(raw, changed, "text", lock)
          assert evaluate(check, strict=True, fields=required)["failures"] == ["field:" + key]
      stale = deepcopy(doc)
      stale["provenance"]["transformers_version"] = "unknown"
      check = verify_sources(raw, stale, "text", lock)
      assert evaluate(check, strict=True, fields=required)["failures"] == [
        "field:" + k for k in required
      ]
      with pytest.raises(ValueError, match="raw config digest"):
        verify_sources(raw.rstrip(), doc, "text", lock)
      assert inventory["parent_only"] == inventory["projector"] == 5_246_976
      assert inventory["projection_widths"] == {"audio": "match"}
      changed = deepcopy(doc)
      audio = next(c for c in changed["components"] if c["id"] == "audio")
      hidden = audio["traces"][0]["outputs"][0]
      assert hidden["shape"] == [1, 750, 1280]
      for shape, state in (([1, 1280, 750], "mismatch"), ([1, 750, -1], "unknown")):
        hidden["shape"] = shape
        checked = verify_sources(raw, changed, encoder, lock)
        assert checked["multimodal"]["projection_widths"]["audio"] == state
        assert "projection_width" in evaluate(checked, strict=True, fields=fields)["failures"]
    assert evaluate(result, strict=True, identity="pinned", fields=fields)["passed"], result
    counts["speech_reports"] += 1
    for axis, field in enumerate(fields, 1):
      for value in (7, -1):
        changed = deepcopy(doc)
        item = next(c for c in changed["components"] if c["id"] == encoder)
        feat = next(t for t in item["traces"][0]["inputs"] if t["name"] == "input_features")
        feat["shape"][axis] = value
        subprocess.run(
          [binary, "evidence", "validate", "-"],
          input=json.dumps(changed).encode(),
          stdout=subprocess.DEVNULL,
          check=True,
        )
        rows = compare_config(json.loads(raw), changed, encoder)
        statuses = {r["field"]: r["status"] for r in rows if r["field"] in fields}
        expected = dict.fromkeys(fields, "match")
        expected[field] = "unknown" if value == -1 else "mismatch"
        assert statuses == expected
        counts["speech_losses" if value == -1 else "speech_mutations"] += 1
  assert counts == {
    "speech_reports": 2,
    "speech_mutations": 4,
    "speech_losses": 4,
    "speech_port_rejections": 29,
  }
  return counts


def check_t5_variants(binary: Path, output: Path) -> Counter[str]:
  """Keep archived declarations distinct from the typed UMT5 control."""
  from transformers import UMT5Config

  totals = {"mt5-small": 172_119_424, "long-t5-local-base": 222_903_552, "umt5-small": 175_333_376}
  output.mkdir(parents=True, exist_ok=True)
  counts: Counter[str] = Counter()
  for name, (repo, revision, digest) in T5_VARIANTS.items():
    config = public_config(name)
    raw = (FIXTURES / f"{name}.json").read_bytes()
    source = UMT5Config.from_dict(config.copy()) if name == "umt5-small" else repo
    # Effective digests include the installed transformers_version.
    folder = output / "effective" if name == "umt5-small" else output
    doc = export_pair(binary, folder / f"{name}.json", repo, raw, source)
    assert doc["parent_parameters"]["unique"] == totals[name]
    assert {c["id"] for c in doc["components"]} == {"text_encoder", "decoder"}
    if name == "umt5-small":
      assert doc["identity"]["config_origin"] == "effective"
      effective = UMT5Config.from_dict(config.copy()).to_dict()
      for key in ("_name_or_path", "_commit_hash"):
        effective.pop(key, None)
      canonical = json.dumps(effective, sort_keys=True, separators=(",", ":")).encode()
      assert doc["identity"]["config_sha256"] == hashlib.sha256(canonical).hexdigest()
      try:
        bind_source(raw, doc)
      except ValueError as exc:
        assert "declared config digest" in str(exc)
      else:
        raise AssertionError("An effective digest cannot bind the raw UMT5 archive")
      counts["effective"] += 1
      typed_digest = doc["identity"]["config_sha256"]
      # Keep this extra control outside the 32 original operator audit reports.
      with TemporaryDirectory() as temp:
        doc = export_pair(binary, Path(temp) / f"{name}.json", repo, raw, repo)
      lock = {"model_id": repo, "revision": revision, "raw_sha256": digest}
      assert doc["identity"]["raw_config_sha256"] == digest
      assert bind_source(raw, doc, lock) == (config, "archived")
      assert doc["identity"]["config_sha256"] != typed_digest
      assert doc["parent_parameters"]["unique"] == totals[name]
      for side, task in (("text_encoder", "encoder"), ("decoder", "decoder")):
        result = verify_sources(raw, doc, side, lock, task=task)
        assert evaluate(result, strict=True, identity="pinned")["passed"]
        assert result["effective_config_sha256"] == typed_digest
        rows = {r["field"]: r for r in result["rows"]}
        assert rows["model_type"]["status"] == "unknown"
        assert rows["effective.model_type"]["status"] == "match"
        assert rows["effective.model_type"]["expected"] == "umt5"
        assert evaluate(result, strict=True, fields=("model_type",))["failures"] == [
          "field:model_type"
        ]
      for invalid in (raw + b" ", b""):
        with pytest.raises(ValueError):
          verify_sources(invalid, doc, "decoder", lock)
      changed = deepcopy(doc)
      next(c for c in changed["components"] if c["id"] == "decoder")["model_type"] = "mt5"
      bad = verify_sources(raw, changed, "decoder", lock)
      assert evaluate(bad, strict=True)["failures"] == ["field:effective.model_type"]
      changed = deepcopy(doc)
      changed["identity"]["config_sha256"] = typed_digest
      with pytest.raises(ValueError, match="normalized config digest"):
        verify_sources(raw, changed, "decoder", lock)
      with pytest.raises(ValueError, match="revision mismatch"):
        changed = deepcopy(doc)
        changed["identity"]["source_revision"] = "0" * 40
        verify_sources(raw, changed, "decoder", lock)
      changed = deepcopy(doc)
      changed["provenance"]["transformers_version"] = "unknown"
      stale = verify_sources(raw, changed, "decoder", lock)
      assert "effective_config_sha256" not in stale
      assert evaluate(stale, strict=True)["failures"] == ["field:effective.model_type"]
      counts["raw_umt5"] += 1
      continue
    lock = {"model_id": repo, "revision": revision, "raw_sha256": digest}
    assert doc["identity"]["raw_config_sha256"] == digest
    encoder = verify_sources(raw, doc, "text_encoder", lock, task="encoder")
    assert evaluate(encoder, strict=True, identity="pinned")["passed"]
    decoder = verify_sources(raw, doc, "decoder", lock)
    required = ("activation", "intermediate_size", "head_dim", "tie_word_embeddings")
    assert evaluate(decoder, strict=True, fields=required, identity="pinned")["passed"]
    counts.update(check_declarations(config, doc, binary))
    wrong = next(c for c in doc["components"] if c["id"] == "text_encoder")
    wrong["resolved_class"] = "T5EncoderModel"
    subprocess.run(
      [binary, "evidence", "validate", "-"],
      input=json.dumps(doc).encode(),
      stdout=subprocess.DEVNULL,
      check=True,
    )
    result = verify_sources(raw, doc, "text_encoder", lock, task="encoder")
    assert evaluate(result, strict=True)["failures"] == ["field:resolved_class", "task:encoder"]
    counts["wrong_encoder"] += 1
  assert counts["match"] == counts["mutations"] == 50 and counts["loss_mutations"] == 42
  assert counts["effective"] == 1 and counts["wrong_encoder"] == 2
  return Counter({f"t5_variant_{key}": n for key, n in counts.items()})


def replay(binary: Path, output: Path) -> Counter[str]:
  def export(files: list[Path]) -> bytes:
    return subprocess.check_output([binary, "evidence", "export", *files])

  output.mkdir(parents=True, exist_ok=True)
  counts: Counter[str] = Counter()
  for name in sorted(SOURCES):
    with TemporaryDirectory() as temp:
      files = []
      traces = graphs(name, Path(temp))
      for i, graph in enumerate(traces):
        counts.update(check_elementwise(graph))
        counts.update(check_operator_work(graph))
        counts.update(check_sdpa(graph))
        if name == "qwen4-35b-a3b":
          import torch
          from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeTextConfig

          text = Qwen4MoeConfig.from_dict(public_config(name)).text_config
          assert isinstance(text, Qwen4MoeTextConfig)
          with torch.device("meta"):
            model = Qwen4MoeForCausalLM(text)
          assert qwen4_hybrid_paths(model, graph) == {
            "indexed_layers": 10,
            "ple_layers": 1,
            "expert_layers": 40,
            "expert_projection_macs": 9_059_696_640,
          }
        path = Path(temp) / f"graph_ir_{i}.json"
        path.write_text(graph.model_dump_json())
        files.append(path)
      raw = export(files)
      capture(files, raw)
      if name == "qwen2-5-vl-72b":
        check_vl_decode(binary, json.loads(raw), json.loads(export(files[:1])))
      assert raw == export(files[::-1]), name
      assert not any(s in raw for s in (temp.encode(), b"/Users/", b"/private/", b"hf_", b"sk-")), (
        name
      )
    report = output / f"{name}.json"
    report.write_bytes(raw)
    subprocess.run([binary, "evidence", "validate", report], stdout=subprocess.DEVNULL, check=True)
    doc = json.loads(raw)
    counts.update(check_declarations(public_config(name), doc, binary))
    if name in ("qwen3-8b", "gpt2-xl", "qwen4-35b-a3b", "mamba-130m-hf"):
      config = (FIXTURES / f"{name}.json").read_bytes()
      counts["causal_port_rejections"] += check_causal_ports(binary, config, doc)
    if name in ("bart-base", "t5-small", "qwen2-5-vl-72b", "qwen2-5-omni-7b"):
      component = "text_encoder" if name in ("bart-base", "t5-small") else "text"
      config = (FIXTURES / f"{name}.json").read_bytes()
      result = verify_sources(config, doc, component, task="encoder")
      assert evaluate(result, strict=True)["passed"], name
    if name in TASKS:
      counts["task_input_mutations"] += check_task(name, doc, binary)
      counts["verified_tasks"] += 1
    if name in ("qwen3-8b", "gpt2-xl"):
      counts["inventory_tensors"] += check_inventory(name, doc, binary, traces)
      counts["synthetic_header_traces"] += len(traces)
    counts["reports"] += 1
    for c in doc["components"]:
      counts["components"] += 1
      counts["resolved_class"] += int(bool(c["resolved_class"]))
      counts["parameters"] += int(c["parameters"]["unique"] > 0)
      for key, value in c["architecture"].items():
        counts[key] += int(value is not None)
      counts["layers"] += len(c.get("layers", []))
      counts["typed_layers"] += sum(layer["type"] is not None for layer in c.get("layers", []))
      for trace in c["traces"]:
        counts["traces"] += 1
        counts["outputs"] += int("outputs" in trace)
        counts["weights_" + trace["weights"]["status"]] += 1
        counts["compute_" + trace["compute"]["coverage"]] += 1
        counts["cache"] += int("cache" in trace)
  return counts


if __name__ == "__main__":
  if not __debug__:
    raise SystemExit("conformance requires enabled assertions")
  if sys.argv[3:] in (["--paired-header"], ["--live-paired-header"]):
    check_paired_header(
      Path(sys.argv[1]).resolve(), Path(sys.argv[2]), live=sys.argv[3] == "--live-paired-header"
    )
    if sys.argv[3] == "--paired-header":
      check_cohort_pairs(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    raise SystemExit(0)
  if sys.argv[3:] == ["--cached-snapshots"]:
    check_cached_snapshots(Path(sys.argv[1]), Path(sys.argv[2]))
    raise SystemExit(0)
  binary, output = map(Path, sys.argv[1:])
  check_identity(binary)
  check_cli(binary)
  check_batch(binary)
  check_nested_tasks(binary.resolve())
  counts = replay(binary, output)
  with TemporaryDirectory() as temp:
    counts.update(check_qwen_parents(binary, Path(temp)))
  counts.update(check_omni_audio(binary))
  counts.update(check_speech(binary, output / "speech"))
  counts.update(check_t5_variants(binary, output / "t5-variants"))
  if (
    counts["reports"] != 27
    or counts["traces"] != 31
    or counts["compute_partial"] != counts["traces"]
    or not counts["sdpa_nodes"]
    or not counts["work_neg_non_floating"]
    or any(not counts[f"work_explicit_{k}"] for k in ("sub", "div", "sin", "cos", "log", "sqrt"))
    or any(
      not counts[f"work_expanded_{k}"]
      for k in ("rsqrt", "sqrt", "exp", "tanh", "erf", "comparisons", "neg")
    )
    or any(
      not counts[f"{op}_{status}"]
      for op in ("add", "mul")
      for status in ("counted", "non_floating")
    )
    or counts["verified_tasks"] != 3
    or counts["task_input_mutations"] != 18
    or counts["causal_port_rejections"] != 56
    or counts["inventory_tensors"] != 979
    or counts["synthetic_header_traces"] != 3
    or counts["mutations"] != counts["match"]
    or counts["loss_mutations"] + counts["loss_ineligible"] != counts["match"]
    or counts["loss_mutations"] < 268
    or counts["match"] < 325
  ):
    raise SystemExit(f"unexpected conformance coverage {counts}")
  print(json.dumps(counts, sort_keys=True))
