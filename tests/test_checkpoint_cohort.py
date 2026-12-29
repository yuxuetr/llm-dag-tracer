"""Public checkpoint coverage must keep the original identities and denominators."""

import pytest
from generative_cohort import load_pins
from test_sharded_headers import DEEPSEEK_FP8, NEXT


@pytest.mark.parametrize("repo", [*DEEPSEEK_FP8, NEXT])
def test_released_mtp_scope(tmp_path, repo):
  import json

  from checkpoint_cohort import check_released_mtp
  from test_sharded_headers import full_inventory, unpack_pair

  from llm_dag_tracer import verify
  from llm_dag_tracer.repo_probe import read_indexed_safetensors

  raw, index, lock = unpack_pair(tmp_path, repo)
  model, _ = full_inventory(index, repo)
  cfg = json.loads(raw)
  tensors = read_indexed_safetensors(
    index,
    index_sha256=lock["header"]["sha256"],
    shard_digests={k: v["sha256"] for k, v in lock["header"]["shards"].items()},
  ).tensors
  if repo == NEXT:
    mtp = verify._qwen3_next_mtp(
      cfg, {k: (v.shape, v.dtype) for k, v in tensors.items() if k.startswith("mtp.")}
    )
  else:
    from llm_dag_tracer.deepseek_fp8 import verify_storage

    mtp = verify_storage(cfg, tensors)["mtp"]
  assert mtp
  overrides = {}
  if repo == NEXT:
    overrides = {"num_mtp_layers": 1, "mtp_layer_types": ["full_attention"]}
  elif repo == DEEPSEEK_FP8[-1]:
    overrides = {
      "num_mtp_layers": 1,
      "mtp_layer_types": ["indexed_attention"],
      "mtp_mlp_layer_types": ["sparse"],
    }
  before = model.config.to_dict()
  result = check_released_mtp(model, tensors, mtp)
  assert result == {
    "stored_tensors": mtp["tensors"],
    "config_blocker": "num_mtp_layers" if overrides else None,
    "overrides": overrides,
    "additional_parameters": {
      "deepseek_v3": 11_610_067_968,
      "deepseek_v32": 11_624_027_392,
      "qwen3_next": 1_650_471_424,
    }[cfg["model_type"]],
    "meta_logits": [1, 1, cfg["vocab_size"]],
    "draft_cache_length": 8,
    "accepted_tokens": None,
  }
  assert model.config.to_dict() == before
  key = "mtp.fc.weight" if repo == NEXT else "model.layers.61.eh_proj.weight"
  with pytest.raises(ValueError, match="MTP storage"):
    check_released_mtp(model, tensors.keys() - {key}, mtp)
  with pytest.raises(ValueError, match="MTP parameters"):
    check_released_mtp(model, tensors, dict(mtp, elements=mtp["elements"] + 1))
  model.config.num_mtp_layers = 2
  with pytest.raises(ValueError, match="MTP depth"):
    check_released_mtp(model, tensors, mtp)


@pytest.mark.parametrize("change", ["head", "block", "parameters", "calls"])
def test_released_mtp_requires_live_shared_path(tmp_path, change, monkeypatch):
  from copy import deepcopy

  from checkpoint_cohort import check_released_mtp
  from test_sharded_headers import full_inventory, unpack_pair
  from transformers.modeling_layers import MtpModel

  _, index, _ = unpack_pair(tmp_path, DEEPSEEK_FP8[0])
  model, tensors = full_inventory(index, DEEPSEEK_FP8[0])
  init = MtpModel.__init__

  def altered(self, *args, **kwargs):
    init(self, *args, **kwargs)
    if change == "head":
      self.shared_head = deepcopy(self.shared_head)
    elif change == "block":
      self.layers[0].mtp_block = model.model.layers[0]
    elif change == "parameters":
      self.layers[0].mtp_block.mlp = args[0].model.layers[-1].mlp
    else:
      self.layers[0].forward = lambda embeddings, hidden, **kw: hidden

  monkeypatch.setattr(MtpModel, "__init__", altered)
  with pytest.raises(ValueError, match=f"MTP {change}"):
    check_released_mtp(model, tensors, {"tensors": 1564, "elements": 13_463_426_048})


@pytest.fixture
def capture():
  pin = load_pins()[0]
  return pin, {
    "identity": {
      "config_origin": "declared",
      "config_sha256": "f" * 64,
      "model_id": pin["repo"],
      "raw_config_sha256": pin["sha256"],
      "source_revision": pin["revision"],
    },
    "components": [
      {
        "id": "text",
        "model_type": pin["family"],
        "resolved_class": pin["architecture"],
        "traces": [
          {
            "mode": mode,
            "batch_size": 1,
            "seq_len": seq,
            "cache_len": cache,
            "weights": {"status": status},
          }
          for mode, seq, cache, status in [
            ("prefill", 8, 0, "absent"),
            ("decode", 1, 13, "index_only"),
          ]
        ],
      }
    ],
  }


def test_dtype_conflict_still_requires_storage_and_active_counts(tmp_path):
  import json

  from checkpoint_cohort import reconcile_layout, storage_delta
  from test_sharded_headers import SMOL, full_inventory, paired_header, unpack_pair

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.repo_probe import _load_local_safetensors, probe_repository

  raw, path, lock = unpack_pair(tmp_path, SMOL)
  model, lock["header"]["tensors"] = full_inventory(path, SMOL)
  inventory = verify._pinned_inventory(paired_header(path, lock), lock, "text")
  inventory.update(status="mismatch", framework_unique=sum(p.numel() for p in model.parameters()))
  archive = _load_local_safetensors(probe_repository(path.parent))
  graph = trace_model(path.parent, seq_len=8)
  cfg = json.loads(raw)
  cfg.setdefault("tie_word_embeddings", model.config.tie_word_embeddings)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  assert reconcile_layout(graph, cfg, archive, coverage, inventory) == {}
  assert inventory["unique_params"] is None and inventory["status"] == "mismatch"
  inventory.update(
    declared_dtypes={"/torch_dtype": cfg["torch_dtype"]},
    trace_dtypes={"prefill": "bfloat16", "decode": "bfloat16"},
  )
  assert storage_delta(cfg, archive, inventory) == {
    "reference": "hypothetical_bfloat16",
    "reference_bytes": 269_030_016,
    "stored_minus_reference_bytes": 269_030_016,
    "by_dtype": {"float32": 269_030_016},
  }
  for edit in (
    {"declared_dtypes": {}},
    {"trace_dtypes": {"prefill": "bfloat16", "decode": "float32"}},
    {"unique_params": inventory["framework_unique"]},
    {"index_total_size": 269_030_016},
  ):
    with pytest.raises(ValueError, match="storage"):
      storage_delta(cfg, archive, dict(inventory, **edit))
  with pytest.raises(ValueError, match="storage"):
    storage_delta(dict(cfg, dtype="float32"), archive, inventory)
  with pytest.raises(ValueError, match="SmolLM storage"):
    storage_delta({k: v for k, v in cfg.items() if k != "torch_dtype"}, archive, inventory)
  for field in ("active_param_count_incl_embedding", "active_param_count_excl_embedding"):
    total = getattr(graph.summary, field)
    setattr(graph.summary, field, total + 1)
    with pytest.raises(ValueError, match=field):
      reconcile_layout(graph, cfg, archive, coverage, inventory)
    setattr(graph.summary, field, total)
  for edit in ({"storage_bytes": 0}, {"issues": {"lm_head.weight": ["shape"]}}):
    with pytest.raises(ValueError, match="mismatched inventory"):
      reconcile_layout(graph, cfg, archive, coverage, dict(inventory, **edit))
  next(w for w in graph.weights if w.fqn == "lm_head.weight").tied_aliases = []
  with pytest.raises(ValueError, match="alias"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)


def test_dense_storage_reconciles_both_sides_of_omitted_alias(tmp_path):
  import json

  from checkpoint_cohort import reconcile_layout
  from test_sharded_headers import DENSE, full_inventory, unpack_pair

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.repo_probe import read_indexed_safetensors

  raw, index, lock = unpack_pair(tmp_path, DENSE)
  _, lock["header"]["tensors"] = full_inventory(index, DENSE)
  inventory = verify._pinned_inventory(index, lock, "text")
  archive = read_indexed_safetensors(index)
  graph = trace_model(index.parent, seq_len=8)
  cfg = json.loads(raw)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  assert coverage["verified"] == 435
  assert reconcile_layout(graph, cfg, archive, coverage, inventory) == {}
  embedding = next(w for w in graph.weights if w.fqn == "model.embed_tokens.weight")
  embedding.tied_aliases = []
  with pytest.raises(ValueError, match="alias"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)


@pytest.mark.parametrize(
  "repo",
  [
    "Qwen/Qwen3-0.6B",
    "state-spaces/mamba-370m-hf",
    "LiquidAI/LFM2-350M",
    "Qwen/Qwen3-1.7B",
    "tiiuae/falcon-40b",
    "ibm-granite/granite-3.0-1b-a400m-base",
  ],
)
def test_layout_requires_both_aliases(tmp_path, repo):
  import json

  from checkpoint_cohort import reconcile_layout
  from test_sharded_headers import PAIRED, full_inventory, paired_header, unpack_pair

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.repo_probe import _load_local_safetensors, probe_repository

  raw, path, lock = unpack_pair(tmp_path, repo)
  model, lock["header"]["tensors"] = full_inventory(path, repo)
  inventory = verify._pinned_inventory(paired_header(path, lock), lock, "text")
  archive = _load_local_safetensors(probe_repository(path.parent))
  graph = trace_model(path.parent, seq_len=8)
  cfg = json.loads(raw)
  cfg.setdefault("tie_word_embeddings", model.config.tie_word_embeddings)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  assert reconcile_layout(graph, cfg, archive, coverage, inventory) == {}
  with pytest.raises(ValueError, match="coverage"):
    reconcile_layout(graph, cfg, archive, dict(coverage, verified=0), inventory)
  head = next(w for w in graph.weights if w.fqn == "lm_head.weight")
  head.tied_aliases = []
  with pytest.raises(ValueError, match="alias"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)
  assert repo in PAIRED


def test_capture_preserves_each_mode(capture):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  assert check_capture(pin, doc) == {"prefill": "absent", "decode": "index_only"}


@pytest.mark.parametrize(
  "key,value",
  [
    ("model_id", "some/other"),
    ("source_revision", "a" * 40),
    ("raw_config_sha256", "a" * 64),
    ("config_origin", "effective"),
    ("source", "another/repo"),
  ],
)
def test_capture_requires_pinned_identity(capture, key, value):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  doc["identity"][key] = value
  with pytest.raises(ValueError, match="identity"):
    check_capture(pin, doc)


@pytest.mark.parametrize(
  "key,value",
  [("resolved_class", "Other"), ("id", "vision"), ("model_type", "other")],
)
def test_capture_requires_exact_task(capture, key, value):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  doc["components"][0][key] = value
  with pytest.raises(ValueError, match="component"):
    check_capture(pin, doc)


@pytest.mark.parametrize(
  "change", ["duplicate", "missing", "batch_size", "seq_len", "cache_len", "mode"]
)
def test_capture_checks_profiles(capture, change):
  from checkpoint_cohort import check_capture

  pin, doc = capture
  traces = doc["components"][0]["traces"]
  if change == "duplicate":
    traces.append(traces[0])
  elif change == "missing":
    traces.pop()
  else:
    traces[1][change] = 2 if change != "mode" else "prefill"
  with pytest.raises(ValueError, match="profile"):
    check_capture(pin, doc)


def test_paired_replays_cover_all_pinned_public_passes():
  import json

  from evidence_mutations import unavailable_pins
  from test_sharded_headers import DEEPSEEK_FP8, DOTS, HEADERS, PAIRED, SMOL

  eligible = {
    pin["repo"]
    for expansion in (False, True)
    for pin in load_pins(expansion=expansion)
    if pin["repo"] not in unavailable_pins(expansion)
  }
  pinned = json.loads((HEADERS / "pins.json").read_bytes())
  assert DOTS in pinned and DOTS not in eligible
  assert "rednote-hilab/dots.llm1.base" not in pinned
  assert eligible.intersection(pinned) == {*PAIRED, SMOL, *DEEPSEEK_FP8}
  assert set(PAIRED).isdisjoint(DEEPSEEK_FP8)
  assert SMOL not in PAIRED and len(set(PAIRED)) == len(PAIRED) == 62
  assert len(eligible - pinned.keys()) == 3


def test_unavailable_archives_require_reviewed_revisions():
  from checkpoint_cohort import unavailable_archive
  from evidence_mutations import unavailable_pins
  from test_sharded_headers import DEEPSEEK_FP8, PAIRED, SMOL

  pins = [
    pin
    for expanded in (False, True)
    for pin in load_pins(expansion=expanded)
    if pin["repo"] not in unavailable_pins(expanded)
    and pin["repo"] not in (*PAIRED, SMOL, *DEEPSEEK_FP8)
  ]
  assert {p["repo"]: unavailable_archive(p)["reason"] for p in pins} == {
    "RWKV/rwkv-4-169m-pile": "no_safetensors",
    "nvidia/Nemotron-Mini-4B-Instruct": "no_safetensors",
    "rednote-hilab/dots.llm1.base": "missing_indexed_shards",
  }
  for pin in pins:
    for change in ({"revision": "0" * 40}, {"repo": SMOL}, {"sha256": "0" * 64}):
      with pytest.raises(ValueError, match="unreviewed"):
        unavailable_archive({**pin, **change})


@pytest.mark.parametrize(
  "family,entries,container_bytes", [("nemotron", 11, 8_381_129_342), ("rwkv", 8, 677_440_778)]
)
def test_missing_safetensors_cannot_use_meta_or_converted_files(
  tmp_path, monkeypatch, family, entries, container_bytes
):
  import json

  import checkpoint_cohort as cohort
  import verification_matrix as matrix

  pin = next(p for p in load_pins() if p["family"] == family)
  gap = cohort.unavailable_archive(pin)
  files = gap["files"]
  assert len(files) == entries and files["pytorch_model.bin"] == container_bytes
  if family == "nemotron":
    assert files["nemo/nemotron-mini-4b-instruct.nemo"] == 8_386_488_320
  assert not any(".safetensors" in filename for filename in files)
  assert gap["reason"] == "no_safetensors"

  # A local conversion cannot supply an observation for the original revision.
  name = pin["repo"].split("/")[-1].lower()
  (tmp_path / (name + ".json")).write_text('{"source":"converted"}')
  doc = {
    "components": [
      {
        "traces": [
          {"mode": mode, "weights": {"status": "unavailable"}} for mode in ("prefill", "decode")
        ]
      }
    ]
  }
  case: dict = dict(pin, cohort="public", cells=[])
  matrix.checkpoint(case, doc, tmp_path / "unused", tmp_path)
  assert case["archive_gap"] == gap and "archive" not in case
  assert {r["field"] for r in case["cells"]} == matrix.STORAGE.keys()
  assert all(
    r["status"] == "unknown" and r["reason"] == "no_safetensors" and not r["comparisons"]
    for r in case["cells"]
  )

  filename = pin["repo"].replace("/", "--") + ".json"
  raw = (cohort.HEADERS / "unpaired" / filename).read_bytes()
  monkeypatch.setattr(cohort, "HEADERS", tmp_path)
  (tmp_path / "unpaired").mkdir()
  path = tmp_path / "unpaired" / filename
  changed = json.loads(raw)
  changed["files"]["model.safetensors"] = changed["files"].pop("pytorch_model.bin")
  path.write_text(json.dumps(changed))
  with pytest.raises(ValueError, match="unreviewed"):
    cohort.unavailable_archive(pin)
  path.write_bytes(raw)
  assert cohort.unavailable_archive(pin) == gap


def test_dots_missing_shards_are_bound_to_the_original_listing(tmp_path):
  import hashlib
  import lzma
  import math
  from collections import Counter

  from checkpoint_cohort import unavailable_archive
  from test_sharded_headers import DOTS, HEADERS, full_inventory, unpack_pair

  from llm_dag_tracer import verify
  from llm_dag_tracer.schema import read_json_unique

  pin = next(p for p in load_pins() if p["family"] == "dots1")
  gap = unavailable_archive(pin)
  assert gap["missing_shards"] == [f"model-{i:05}-of-00067.safetensors" for i in range(1, 68)]
  assert gap["indexed_tensors"] == 24_231 and gap["listed_shards"] == []
  assert gap["index_total_size"] == 285_548_763_392

  # Same declaration, independent repository. Only use the common config for the expectation.
  _, control, lock = unpack_pair(tmp_path, DOTS)
  assert lock["raw_sha256"] == pin["sha256"] and lock["revision"] != pin["revision"]
  assert control.read_bytes() == lzma.decompress(
    (HEADERS / "unpaired/dots.index.json.xz").read_bytes()
  )
  _, expected = full_inventory(control, DOTS)
  assert read_json_unique(control.read_bytes())["weight_map"].keys() == expected.keys()
  assert 2 * sum(math.prod(t[0]) for t in expected.values()) == gap["index_total_size"]
  raw = lzma.decompress((HEADERS / "unpaired/dots.header.json.xz").read_bytes())
  assert hashlib.sha256(raw).hexdigest() == gap["header_sha256"]
  report = verify.compare_header(raw, {k: (shape, dtype) for k, (shape, dtype) in expected.items()})
  assert Counter(tuple(v) for v in report["issues"].values()) == {
    ("unexpected",): 165,
    ("missing",): 24_058,
    ("shape", "dtype"): 173,
  }
  entries = read_json_unique(raw)
  del entries["__metadata__"]
  offset = 0
  for t in sorted(entries.values(), key=lambda v: v["data_offsets"][0]):
    end = offset + 4 * math.prod(t["shape"])
    assert t["dtype"] == "F32" and t["data_offsets"] == [offset, end]
    offset = end
  assert len(entries) == 338 and offset == report["storage_bytes"]
  assert offset + 8 + len(raw) == gap["files"]["model.safetensors"]
  assert unavailable_archive(pin) == gap


@pytest.mark.parametrize("expansion,count", [(False, 15), (True, 54)])
def test_batch_reports_require_exact_filenames(tmp_path, expansion, count):
  from checkpoint_cohort import batch_reports
  from evidence_mutations import unavailable_pins

  for pin in load_pins(expansion=expansion):
    if pin["repo"] not in unavailable_pins(expansion):
      (tmp_path / (pin["repo"].replace("/", "--") + ".json")).touch()
  files = batch_reports(tmp_path, expansion)
  assert len(files) == count
  first = next(iter(files))
  first.unlink()
  with pytest.raises(ValueError, match="missing"):
    batch_reports(tmp_path, expansion)
  (tmp_path / "wrong.json").touch()
  with pytest.raises(ValueError, match="extra"):
    batch_reports(tmp_path, expansion)
  first.touch()
  with pytest.raises(ValueError, match="extra"):
    batch_reports(tmp_path, expansion)


@pytest.mark.parametrize(
  "change",
  [
    "version",
    "compute",
    "dtype",
    "layer",
    "origin",
    "absent",
    "digest",
    "head_alias",
    "missing_alias",
    "model_id",
    "config_sha256",
    "raw_config_sha256",
  ],
)
def test_archive_must_match_capture_and_storage(capture, change):
  from copy import deepcopy

  from checkpoint_cohort import compare_replay

  _, doc = capture
  doc["provenance"] = {"transformers_version": "5.26.0"}
  item = doc["components"][0]
  item["layers"] = [{"index": 0, "type": "full_attention"}]
  item["parameters"] = {"tie_word_embeddings": True}
  for t in item["traces"]:
    t.update(dtype="float32", compute={"coverage": "partial"}, weights={"status": "absent"})
  archived = deepcopy(doc)
  del archived["identity"]["source_revision"]
  weights = {
    "status": "complete",
    "all_shards_parsed": True,
    "header_sha256": "b" * 64,
    "lm_head_tied": True,
  }
  other = archived["components"][0]
  for t in other["traces"]:
    t["weights"] = weights.copy()
  original = deepcopy(doc)
  compare_replay(doc, archived)
  assert doc == original and all(t["weights"] == weights for t in other["traces"])
  trace = other["traces"][1]
  if change == "version":
    archived["provenance"]["transformers_version"] = "5.28.0.dev0"
  elif change == "compute":
    trace["compute"]["coverage"] = "complete"
  elif change == "dtype":
    trace["dtype"] = "float16"
  elif change == "layer":
    other["layers"][0]["type"] = "linear_attention"
  elif change == "origin":
    archived["identity"]["source_revision"] = doc["identity"]["source_revision"]
  elif change == "absent":
    trace["weights"] = {"status": "absent"}
  elif change in ("head_alias", "missing_alias"):
    for t in other["traces"]:
      if change == "head_alias":
        t["weights"]["lm_head_tied"] = False
      else:
        del t["weights"]["lm_head_tied"]
  elif change in archived["identity"]:
    archived["identity"][change] = "d" * 64
  else:
    trace["weights"]["header_sha256"] = "c" * 64
  with pytest.raises(ValueError):
    compare_replay(doc, archived)
