"""Raw field counts stay independent of the architecture verdicts."""

import hashlib
import json

import pytest
import transformers
from config_inventory import inventory, pinned_cases, read_config
from evidence_mutations import unavailable_pins
from generative_cohort import load_pins
from matrix_controls import observation


def test_fp8_grid_requires_unique_block_dimensions():
  from config_review import fp8_block_size

  assert fp8_block_size([([1024, 1024], [32, 64]), ([65, 3], [3, 1])]) == [32, 16]
  for shapes in (
    [],
    [([128, 128], [1, 1])],
    [([1024, 1024], [32, 64]), ([35, 3], [2, 1])],  # Axis zero admits 32 and 33.
    [([1024, 1024], [32, 64]), ([35, 3], [1, 1])],
    [([1024, 1024], [32, 64]), ([35, 3], [2, 0])],
    [([1024, 1024], [32, 64]), ([35, 3], [2, True])],
  ):
    with pytest.raises(ValueError, match="block"):
      fp8_block_size(shapes)


def test_storage_review_rejects_a_different_pin():
  from config_review import storage_fields

  assert storage_fields({"repo": "other"}) == {"selectors": {}}
  with pytest.raises(ValueError, match="identity"):
    storage_fields({"repo": "deepseek-ai/DeepSeek-R1", "revision": "0" * 40, "sha256": "a" * 64})


@pytest.mark.parametrize("name", ["DeepSeek-R1", "DeepSeek-V3", "DeepSeek-V3.2"])
def test_fp8_activation_layout(tmp_path, name):
  from dataclasses import replace

  from checkpoint_cohort import unpack_pair
  from fp8_fields import activation_layout, layout_matches

  from llm_dag_tracer.repo_probe import read_indexed_safetensors

  raw, index, _ = unpack_pair(tmp_path, "deepseek-ai/" + name)
  cfg = json.loads(raw)
  tensors = read_indexed_safetensors(index).tensors
  selector = activation_layout(cfg, tensors)
  indexed = name.endswith("3.2")
  dense = 610 if indexed else 488
  assert selector["scope"] == "quantized_layout"
  assert selector["observed"] == "dynamic" and selector["control"] == "static"
  assert selector["activation_elements"] == 0
  assert selector["control_elements"] == dense + 116 * 256
  assert selector["linears"] == dense and selector["expert_banks"] == 116
  assert selector["decoder_pairs"] == dense + 58 * 256 * 3
  assert selector["meta_scale_dtype"] == ("float8_e8m0fnu" if indexed else "float32")
  inputs = {"/" + k: {"value": v} for k, v in cfg.items()}
  assert layout_matches(selector, inputs)
  for field in ("control", "control_elements", "linears", "expert_banks", "meta_scale_dtype"):
    assert not layout_matches(dict(selector, **{field: None}), inputs)
  assert not layout_matches(dict(selector, activation_elements=False), inputs)
  assert not layout_matches(dict(selector, scope="inference"), inputs)
  if name == "DeepSeek-R1":
    for key in (
      "model.layers.60.mlp.experts.255.up_proj.weight_scale_inv",
      "model.layers.0.self_attn.q_a_proj.weight",
    ):
      entry = tensors[key]
      tensors[key] = replace(entry, shape=entry.shape[::-1])
      with pytest.raises(ValueError, match="FP8"):
        activation_layout(cfg, tensors)
      tensors[key] = entry
    tensors["model.layers.0.self_attn.q_a_proj.activation_scale"] = entry
    with pytest.raises(ValueError, match="activation_scale"):
      activation_layout(cfg, tensors)


def test_fp8_scale_rounding_is_synthetic(tmp_path):
  from copy import deepcopy

  from checkpoint_cohort import unpack_pair
  from fp8_fields import conversion_matches, scale_conversion

  raw, _, _ = unpack_pair(tmp_path, "deepseek-ai/DeepSeek-V3.2")
  quant = json.loads(raw)["quantization_config"]
  selector = scale_conversion(quant)
  assert selector["scope"] == "synthetic_conversion"
  assert selector["observed"] == "ue8m0" and selector["control"] == "float"
  assert selector["effective"]["scales"] == [1 / 128, 1 / 32, 1.0, 1 / 64, 1 / 32, 1 / 128]
  assert selector["effective"]["values"] == [384, -288, 0, 448, 240, -448]
  assert selector["control_effective"]["values"] == [448, -448, 0, 448, 448, -448]
  assert selector["control_effective"]["scales"] == pytest.approx(
    [3 / 448, 9 / 448, 1, 7 / 448, 7.5 / 448, 3.5 / 448]
  )
  assert conversion_matches(selector)
  for side in ("effective", "control_effective"):
    for key in ("values", "scales", "restored"):
      broken = deepcopy(selector)
      broken[side][key][2] = False
      assert not conversion_matches(broken)
      broken[side][key][2] = -1.0
      assert not conversion_matches(broken)
  for field in selector:
    assert not conversion_matches({k: v for k, v in selector.items() if k != field})
  for scope in ("inference", "storage", "quantized_layout"):
    assert not conversion_matches(dict(selector, scope=scope))
  for change in ({"weight_block_size": [64, 128]}, {"scale_fmt": "float"}, {"scale_fmt": None}):
    with pytest.raises(ValueError, match="FP8"):
      scale_conversion(dict(quant, **change))


def graph_context():
  from generative_cohort import PUBLIC_REQUESTS

  return {
    "component": "text",
    "profiles": [dict(request, dtype="float32") for request in PUBLIC_REQUESTS],
    "graph_sha256": {"prefill": "a" * 64, "decode": "b" * 64},
  }


def test_review_requires_localized_typed_evidence_and_same_build():
  from copy import deepcopy

  from config_review import reconcile

  identity = {
    **graph_context(),
    "row": 1,
    "repo": "test/model",
    "revision": "a" * 40,
    "sha256": "b" * 64,
    "architecture": "TinyForCausalLM",
    "report_sha256": "c" * 64,
    "provenance": {"transformers_version": "T"},
  }
  raw = {
    "/use_sliding_window": {"type": "bool", "value": False, "coverage": "uncovered"},
    "/max_window_layers": {"type": "int", "value": 4, "coverage": "uncovered"},
    "/other": {"type": "int", "value": 4, "coverage": "uncovered"},
  }
  base = dict(identity, raw=raw)
  selectors = {
    "use_sliding_window": {
      "source": "/use_sliding_window",
      "expected": False,
      "observed": False,
      "status": "verified",
      "scope": "inference",
    },
    "max_window_layers": {
      "source": "/max_window_layers",
      "expected": 4,
      "observed": 4,
      "status": "verified",
      "scope": "inactive",
    },
  }
  cache = dict(
    identity, selectors=selectors, sliding_window={"behavior": "disabled", "status": "verified"}
  )
  reports: dict = {
    "decoders": dict(identity, selectors={}),
    "storage": dict(identity, selectors={}),
    "recurrent": dict(identity, selectors={}),
    "cache": cache,
    "positions": dict(identity, selectors={}),
    "routers": dict(identity, selectors={}),
  }
  clean = reconcile(base, list(raw), reports)
  assert [item["scope"] for item in clean] == ["inference", "inactive", "unresolved"]
  for name in ("decoders", "routers", "positions", "recurrent"):
    for edit in (
      {"component": "audio"},
      {"profiles": None},
      {"profiles": identity["profiles"][::-1]},
      {"profiles": [identity["profiles"][0], dict(identity["profiles"][1], seq_len=True)]},
      {"profiles": [dict(identity["profiles"][0], dtype="float16"), identity["profiles"][1]]},
      {"graph_sha256": {"prefill": "a" * 64}},
      {"graph_sha256": dict(identity["graph_sha256"], decode="c" * 64)},
    ):
      with pytest.raises(ValueError, match=name):
        reconcile(base, list(raw), {**reports, name: {**reports[name], **edit}})
  assert clean[0]["source"] == "/use_sliding_window" and clean[0]["value"] is False
  assert clean[-1]["audit"] is None
  for key, value in [
    ("revision", "d" * 40),
    ("report_sha256", "e" * 64),
    ("provenance", {"transformers_version": "foreign"}),
    ("row", 2),
    ("repo", "test/other"),
    ("selectors", {}),
  ]:
    with pytest.raises(ValueError, match="test/model"):
      reconcile(base, list(raw), dict(reports, cache=dict(cache, **{key: value})))
  for key, value in [
    ("source", "/other"),
    ("expected", 0),
    ("observed", 0),
    ("status", "unknown"),
    ("scope", "other"),
  ]:
    broken = deepcopy(reports)
    broken["cache"]["selectors"]["use_sliding_window"][key] = value
    with pytest.raises(ValueError, match="use_sliding_window"):
      reconcile(base, list(raw), broken)
  with pytest.raises(ValueError):
    reconcile(base, [*raw, "/other"], reports)
  with pytest.raises(ValueError):
    reconcile(base, list(raw), dict(reports, routers=cache))
  assert reconcile(base, list(raw), reports) == clean

  block = "quantization_config/weight_block_size/0"
  activation = "quantization_config/activation_scheme"
  raw["/" + block] = {"type": "int", "value": 128, "coverage": "uncovered"}
  raw["/" + activation] = {"type": "str", "value": "dynamic", "coverage": "uncovered"}
  storage = reports["storage"]["selectors"]
  reports["storage"].update(header_sha256="1" * 64, index_sha256="2" * 64, pairs=8)
  storage[block] = {
    "source": "/" + block,
    "expected": 128,
    "observed": 128,
    "scope": "storage",
    "status": "verified",
  }
  items = reconcile(base, list(raw), reports)
  assert [item["scope"] for item in items[-2:]] == ["storage", "unresolved"]
  storage[block]["scope"] = "inference"
  with pytest.raises(ValueError, match="unproven"):
    reconcile(base, list(raw), reports)
  storage[block]["scope"] = "storage"
  storage[activation] = {
    "source": "/" + activation,
    "expected": "dynamic",
    "observed": "dynamic",
    "scope": "storage",
    "status": "verified",
  }
  with pytest.raises(ValueError, match="wrong storage selectors"):
    reconcile(base, list(raw), reports)


@pytest.mark.parametrize(
  ("name", "key", "value", "scope", "evidence"),
  [
    ("routers", "output_router_logits", False, "inactive", {"returned": {"disabled": [0, 0]}}),
    ("routers", "moe_layer_freq", 1, "stored_only", {}),
    ("positions", "no_rope_layer_interval", 4, "overridden", {}),
    ("recurrent", "mamba_chunk_size", 8, "prefill", {}),
    (
      "recurrent",
      "d_inner",
      160,
      "stored_only",
      {"effective": 2048, "matches_effective": False, "canonical": "intermediate_size"},
    ),
    (
      "recurrent",
      "time_step_floor",
      0.0001,
      "initialization",
      {"samples": 8, "clamped": 0, "control_clamped": 8},
    ),
  ],
)
def test_review_does_not_promote_limited_evidence(name, key, value, scope, evidence):
  from config_inventory import typed
  from config_review import CONTROLS, IDENTITY, reconcile

  identity = {k: "test" for k in IDENTITY}
  identity.update(graph_context())
  path = "/" + key
  raw = {path: dict(typed(value), coverage="uncovered")}
  base = dict(identity, raw=raw)
  reports: dict[str, dict] = {k: dict(identity, selectors={}) for k in CONTROLS}
  if key == "output_router_logits":
    reports[name]["excluded"] = "no expert router"
  selector = dict(
    evidence, source=path, expected=value, observed=value, status="verified", scope=scope
  )
  reports[name]["selectors"][key] = selector
  clean = reconcile(base, [path], reports)
  assert clean[0]["scope"] == scope
  selector["scope"] = "inference"
  with pytest.raises(ValueError, match=key):
    reconcile(base, [path], reports)
  selector["scope"] = scope
  for field, original in evidence.items():
    del selector[field]
    with pytest.raises(ValueError, match=key):
      reconcile(base, [path], reports)
    selector[field] = original
  assert reconcile(base, [path], reports) == clean
  raw[path]["type"] = "str"
  with pytest.raises(ValueError, match=key):
    reconcile(base, [path], reports)


def test_review_limits_decoder_alias_to_its_owner_and_preserves_fresh_matrix():
  from config_inventory import typed
  from config_review import CONTROLS, IDENTITY, reconcile
  from decoder_fields import selector

  identity = {k: "test" for k in IDENTITY}
  identity.update(graph_context())
  identity["architecture"] = "Lfm2ForCausalLM"
  config = {"tie_embedding": True, "intermediate_size": 50}
  raw: dict[str, dict] = {"/" + k: dict(typed(v), coverage="uncovered") for k, v in config.items()}
  base = dict(identity, raw=raw)
  reports: dict[str, dict] = {k: dict(identity, selectors={}) for k in CONTROLS}
  checks: dict[str, dict] = {"width": {"observed": 50, "status": "verified"}}
  tie = selector(config, "tie_embedding", True, "inference", True, False, False)
  size = selector(config, "intermediate_size", 50, "overridden", 50, 100, 50, block_control=100)
  reports["decoders"].update(
    checks=checks, selectors={"tie_embedding": tie, "intermediate_size": size}
  )
  clean = reconcile(base, list(raw), reports)
  assert [item["scope"] for item in clean] == ["inference", "overridden"]
  for row, key, bad in (
    (tie, "effective", 1),
    (tie, "control_effective", True),
    (tie, "control", 0),
    (size, "scope", "inference"),
    (size, "block_control", 50),
    (size, "effective", 16),
    (checks["width"], "status", "unknown"),
  ):
    old = row[key]
    row[key] = bad
    with pytest.raises(ValueError, match="unproven"):
      reconcile(base, list(raw), reports)
    row[key] = old

  link = {
    "pointer": "/cells/51/comparisons/1",
    "field": "parameters.tie_word_embeddings",
    "status": "verified",
    "kind": "direct",
  }
  raw["/tie_embedding"].update(coverage="direct", checks=[link])
  assert reconcile(base, list(raw), reports) == clean
  for key, bad in (
    ("status", "unknown"),
    ("field", "architecture.tie_word_embeddings"),
    ("kind", "indirect"),
  ):
    old = link[key]
    link[key] = bad
    with pytest.raises(ValueError, match="changed review input"):
      reconcile(base, list(raw), reports)
    link[key] = old

  granite = dict(identity, architecture="GraniteMoeHybridForCausalLM")
  foreign: dict[str, dict] = {k: dict(granite, selectors={}) for k in CONTROLS}
  with pytest.raises(ValueError, match="wrong decoders selectors"):
    reconcile(dict(granite, raw=raw), ["/intermediate_size"], foreign)
  foreign["decoders"].update(checks=checks, selectors={"intermediate_size": size})
  with pytest.raises(ValueError, match="unproven"):
    reconcile(dict(granite, raw=raw), ["/intermediate_size"], foreign)


def test_review_recomputes_decoder_controls_from_typed_inputs():
  from config_inventory import typed
  from config_review import CONTROLS, IDENTITY, reconcile
  from decoder_fields import selector

  identity = {k: "test" for k in IDENTITY}
  identity.update(graph_context())
  identity["architecture"] = "Lfm2ForCausalLM"
  cfg = {
    "num_heads": 4,
    "block_auto_adjust_ff_dim": False,
    "block_ffn_dim_multiplier": 0.5,
    "block_multiple_of": 8,
    "block_ff_dim": 50,
  }
  raw = {"/" + key: dict(typed(value), coverage="uncovered") for key, value in cfg.items()}
  paths = [p for p in raw if p != "/block_ff_dim"]
  base = dict(identity, raw=raw)
  reports: dict[str, dict] = {k: dict(identity, selectors={}) for k in CONTROLS}
  controls = {
    "num_heads": selector(
      cfg, "num_heads", 4, "stored_only", 4, 8, 4, consumer="num_attention_heads"
    ),
    "block_auto_adjust_ff_dim": selector(
      cfg, "block_auto_adjust_ff_dim", False, "inference", 50, True, 16
    ),
    "block_ffn_dim_multiplier": selector(
      cfg, "block_ffn_dim_multiplier", 0.5, "inactive", 50, 2.0, 50, enabled_control=72
    ),
    "block_multiple_of": selector(
      cfg, "block_multiple_of", 8, "inactive", 50, 100, 50, enabled_control=100
    ),
  }
  reports["decoders"].update(
    checks={"width": {"observed": 50, "status": "verified"}}, selectors=controls
  )
  clean = reconcile(base, paths, reports)
  for key, field in (
    ("num_heads", "control"),
    ("block_auto_adjust_ff_dim", "control_effective"),
    ("block_multiple_of", "control"),
    ("block_multiple_of", "enabled_control"),
    ("block_ffn_dim_multiplier", "enabled_control"),
  ):
    controls[key][field] += 1
    with pytest.raises(ValueError, match=key):
      reconcile(base, paths, reports)
    controls[key][field] -= 1
  assert reconcile(base, paths, reports) == clean


def test_review_rejects_unsupported_softmax_precision():
  from config_review import supported_scope
  from decoder_fields import selector

  key = "attention_softmax_in_fp32"
  observed = {"sdpa": "unknown", "eager": "float32"}
  row = {
    "architecture": "Starcoder2ForCausalLM",
    "checks": {"layers": {"observed": 32, "status": "verified"}},
  }
  evidence = selector(
    {key: True}, key, True, "stored_only", observed, False, observed.copy(), consumer="softmax"
  )
  assert supported_scope("decoders", key, row, evidence, {})
  for bad in (
    {"scope": "inference"},
    {"control_effective": None},
    {"control": 0},
    {"consumer": "norm_epsilon"},
    {
      "effective": dict(observed, sdpa="float32"),
      "control_effective": dict(observed, sdpa="float32"),
    },
  ):
    assert not supported_scope("decoders", key, row, dict(evidence, **bad), {})


def test_mamba_review_binds_state_control_to_declared_width():
  from config_inventory import typed
  from config_review import supported_scope
  from decoder_fields import selector

  key = "ssm_cfg"
  row = {
    "architecture": "MambaForCausalLM",
    "checks": {"layers": {"observed": 48, "status": "verified"}},
  }
  inputs = {"/state_size": typed(16), "/num_hidden_layers": typed(48)}
  item = selector({key: {}}, key, {}, "stored_only", 16, {"d_state": 32}, 16, consumer="state_size")
  assert supported_scope("decoders", key, row, item, inputs)
  for edit in (
    {"control": {"d_state": True}},
    {"effective": 8, "control_effective": 8},
    {"scope": "inference"},
  ):
    assert not supported_scope("decoders", key, row, dict(item, **edit), inputs)
  for field in inputs:
    assert not supported_scope(
      "decoders", key, row, item, {k: v for k, v in inputs.items() if k != field}
    )


def test_granite_controls_are_bound_to_attention_layers_and_routing():
  from config_inventory import typed
  from config_review import supported_scope
  from decoder_fields import selector

  raw = {
    "num_hidden_layers": 2,
    "layer_types/0": "mamba",
    "layer_types/1": "attention",
    "num_local_experts": 0,
    "num_experts_per_tok": 0,
    "shared_intermediate_size": 64,
    "position_embedding_type": "nope",
    "normalization_function": "rmsnorm",
    "intermediate_size": 48,
    "rope_theta": 10000,
  }
  inputs = {"/" + k: typed(v) for k, v in raw.items()}
  row = {
    "architecture": "GraniteMoeHybridForCausalLM",
    "checks": {"layers": {"observed": 2, "status": "verified"}},
  }
  rows = {
    "position_embedding_type": selector(
      raw, "position_embedding_type", "nope", "inference", [], "rope", [1]
    ),
    "normalization_function": selector(
      raw,
      "normalization_function",
      "rmsnorm",
      "stored_only",
      "GraniteMoeHybridRMSNorm",
      "layernorm",
      "GraniteMoeHybridRMSNorm",
      consumer="model.norm",
    ),
    "rope_theta": selector(
      raw,
      "rope_theta",
      10000,
      "inactive",
      "disabled",
      20000,
      "disabled",
      enabled=10000,
      enabled_control=20000,
    ),
    "intermediate_size": selector(
      raw,
      "intermediate_size",
      48,
      "inactive",
      64,
      96,
      64,
      enabled=48,
      enabled_control=96,
      shared_control=128,
    ),
  }
  for key, item in rows.items():
    assert supported_scope("decoders", key, row, item, inputs)
    for detail in set(item) - {"source", "expected", "observed", "status"}:
      assert not supported_scope(
        "decoders", key, row, {k: v for k, v in item.items() if k != detail}, inputs
      )
  for key, field, bad in (
    ("position_embedding_type", "/layer_types/0", "attention"),
    ("position_embedding_type", "/layer_types/0", None),
    ("rope_theta", "/position_embedding_type", "rope"),
    ("intermediate_size", "/num_local_experts", False),
    ("intermediate_size", "/shared_intermediate_size", 48),
  ):
    changed = {**inputs, field: typed(bad)}
    assert not supported_scope("decoders", key, row, rows[key], changed)


def test_review_checklist_matches_the_frozen_pointer_set():
  from config_review import checklist

  work = checklist()
  assert len(work) == 60 and sum(map(len, work.values())) == 291
  assert all(len(paths) == len(set(paths)) for paths in work.values())
  # Independent digest of the sorted (repo, pointer) pairs in T773 config-review.csv.
  keys = sorted((repo, path) for repo, paths in work.items() for path in paths)
  assert hashlib.sha256(json.dumps(keys).encode()).hexdigest() == (
    "bf86e3aedc38490d22f7649facc79c6066c76615f5ab467b7d4e6ea35409041c"
  )


def test_raw_paths_do_not_inherit_parent_credit():
  raw = {
    "model_type": "qwen3_moe",
    "hidden_size": 8,
    "torch_dtype": "bfloat16",
    "sliding_window": None,
    "rope_scaling": {"type": "linear", "factor": 2.0},
    "mlp_only_layers": [],
    "use_cache": False,
  }
  rows = [
    observation("architecture", key, {}, raw[key], raw[key], unit, "/" + key, "/arch/" + key)
    for key, unit in (("hidden_size", "channels"), ("rope_scaling", "settings"))
  ]
  clean = inventory(raw, rows)
  fields = clean["raw"]
  assert clean["top_level"] == 7 and len(fields) == 8
  assert fields["/hidden_size"]["coverage"] == "direct"
  assert fields["/rope_scaling/factor"]["type"] == "float"
  assert fields["/rope_scaling/factor"]["coverage"] == "direct"
  assert fields["/sliding_window"]["type"] == "null"
  assert "/sliding_window" not in clean["defaults"]
  assert clean["raw_leaves"] == sum(clean["counts"].values()) == 8
  assert clean["default_leaves"] == len(clean["defaults"])
  assert fields["/use_cache"]["type"] == "bool" and fields["/use_cache"]["value"] is False
  assert fields["/use_cache"]["coverage"] == "uncovered"
  assert fields["/mlp_only_layers"]["value"] == []
  assert clean["aliases"]["torch_dtype"] == "dtype"
  assert "/dtype" not in clean["defaults"] and "/use_cache" not in clean["defaults"]
  assert "/attention_bias" in clean["defaults"]
  assert "/rope_parameters" not in clean["defaults"]
  changed = dict(raw, rope_scaling={"type": "linear", "new/a~b": [True]}, new_key=0)
  result = inventory(changed, rows)
  assert result["unmapped"] == ["/new_key", "/rope_scaling/new~1a~0b/0"]
  assert "/rope_scaling/factor" not in result["raw"]
  assert result["raw"]["/hidden_size"] == fields["/hidden_size"]
  assert inventory(raw, rows) == clean


def test_absent_or_invalid_evidence_never_becomes_a_direct_comparison():
  raw = {"model_type": "qwen2", "num_attention_heads": 1, "rope_scaling": None}
  row = observation(
    "architecture", "num_attention_heads", {}, 1, 1, "heads", "/num_attention_heads", "/heads"
  )
  assert inventory(raw, [row])["raw"]["/num_attention_heads"]["coverage"] == "direct"
  changed = dict(raw, num_attention_heads=True)
  assert inventory(changed, [row])["raw"]["/num_attention_heads"]["coverage"] == "uncovered"
  row["comparisons"][0].update(expected=None, source=None, status="unknown")
  row["status"] = "unknown"
  assert inventory(raw, [row])["raw"]["/num_attention_heads"]["coverage"] == "uncovered"
  assert inventory(raw, [row])["raw"]["/rope_scaling"]["coverage"] == "uncovered"


def test_aliases_defaults_and_derived_width_are_separate():
  raw = {"model_type": "lfm2", "block_ff_dim": 120, "tie_embedding": True}
  check = observation(
    "architecture",
    "intermediate_size",
    {},
    256,
    256,
    "channels",
    "derived:/block_ff_dim*2/3,block_ffn_dim_multiplier,block_multiple_of",
    "/width",
  )
  result = inventory(raw, [check])
  width = result["raw"]["/block_ff_dim"]
  assert width["value"] == 120 and width["coverage"] == "indirect"
  assert width["checks"][0]["pointer"] == "/cells/0/comparisons/0"
  assert not {"/intermediate_size", "/tie_word_embeddings"} & result["defaults"].keys()
  assert inventory(raw, [])["raw"]["/block_ff_dim"]["coverage"] == "uncovered"
  assert (
    inventory(dict(raw, block_ff_dim=256), [check])["raw"]["/block_ff_dim"]["coverage"]
    == "indirect"
  )
  bamba = inventory({"model_type": "bamba"}, [])
  assert bamba["defaults"]["/time_step_limit/1"] == {"type": "float", "value": "inf"}
  json.dumps(bamba, allow_nan=False)


def test_pinned_input_rejects_foreign_bytes_and_missing_nested_setting(tmp_path):
  raw = b'{"model_type":"llama","architectures":["LlamaForCausalLM"],"rope_scaling":{"factor":2}}'
  digest = hashlib.sha256(raw).hexdigest()
  pin = {
    "repo": "test/tiny",
    "revision": "a" * 40,
    "sha256": digest,
    "family": "llama",
    "architecture": "LlamaForCausalLM",
  }
  path = tmp_path / "models--test--tiny" / "snapshots" / pin["revision"] / "config.json"
  path.parent.mkdir(parents=True)
  path.write_bytes(raw)
  assert read_config(pin, tmp_path) == json.loads(raw)
  for other in (raw + b" ", raw.replace(b'"factor":2', b""), raw.replace(b"2", b"1")):
    path.write_bytes(other)
    with pytest.raises(ValueError, match="digest"):
      read_config(pin, tmp_path)
  path.write_bytes(raw)
  assert read_config(pin, tmp_path) == json.loads(raw)


def test_pinned_worklist_cannot_be_chosen_by_the_capture():
  cases = [
    dict(
      pin,
      cohort="public",
      batch="expansion" if expansion else "primary",
      input_sha256=pin["sha256"],
      native={"status": "passed", "stage": "report"},
      provenance={"transformers_version": transformers.__version__},
    )
    for expansion in (False, True)
    for pin in load_pins(expansion=expansion)
    if pin["repo"] not in unavailable_pins(expansion)
  ]
  clean = pinned_cases(cases)
  assert len(clean) == 69 and clean[47]["repo"] == "Qwen/Qwen2.5-7B-Instruct"
  for edit in (
    {"revision": "0" * 40},
    {"input_sha256": "0" * 64},
    {"batch": "expansion"},
    {"architecture": "Foreign"},
    {"provenance": {"transformers_version": "other"}},
    {"native": {"status": "failed"}},
  ):
    with pytest.raises(ValueError):
      pinned_cases([dict(cases[0], **edit), *cases[1:]])
  for changed in (cases[1:], cases[1:] + cases[1:2], cases + cases[:1]):
    with pytest.raises(ValueError):
      pinned_cases(changed)
  assert pinned_cases(cases[::-1]) == clean


def test_review_generation_counts_require_a_separate_head_and_cache_observation():
  from config_inventory import typed
  from config_review import supported_scope

  row = {
    **graph_context(),
    "architecture": "BambaForCausalLM",
    "checks": {"layers": {"status": "verified", "observed": 32}},
  }
  inputs = {"/num_hidden_layers": typed(32)}
  item = {
    "scope": "generation",
    "expected": 1,
    "control": 2,
    "effective": [1, 1],
    "control_effective": [2, 1],
    "caller": 5,
    "forward": [8, 1],
    "cache_lengths": [8, 13, 14],
  }
  key = "num_logits_to_keep"
  assert supported_scope("decoders", key, row, item, inputs)
  for field in item:
    assert not supported_scope(
      "decoders", key, row, {k: v for k, v in item.items() if k != field}, inputs
    )
  for edit in (
    {"scope": "inference"},
    {"effective": [True, 1]},
    {"control_effective": [2, 2]},
    {"cache_lengths": [8, 13, 13]},
    {"forward": [1, 1]},
    {"expected": True},
  ):
    assert not supported_scope("decoders", key, row, {**item, **edit}, inputs)
  assert not supported_scope(
    "decoders", key, dict(row, architecture="MambaForCausalLM"), item, inputs
  )


def test_review_zamba_requires_both_schedules_and_every_owner():
  from config_inventory import typed
  from config_review import supported_scope

  row = {
    "architecture": "ZambaForCausalLM",
    "checks": {"layers": {"status": "verified", "observed": 10}},
  }
  inputs = {
    "/num_hidden_layers": typed(10),
    "/attn_layer_period": typed(3),
    "/attn_layer_offset": typed(2),
    **{f"/layers_block_type/{i}": typed("hybrid" if i in (2, 6) else "mamba") for i in range(10)},
  }
  for key, control, enabled in (
    ("attn_layer_period", 4, [2, 5, 9]),
    ("attn_layer_offset", 0, [2, 3, 6, 9]),
  ):
    item = {
      "scope": "overridden",
      "expected": inputs["/" + key]["value"],
      "control": control,
      "effective": [2, 6],
      "control_effective": [2, 6],
      "enabled": [2, 5, 8],
      "enabled_control": enabled,
    }
    assert supported_scope("decoders", key, row, item, inputs)
    for field in item:
      assert not supported_scope(
        "decoders", key, row, {k: v for k, v in item.items() if k != field}, inputs
      )
    for field in inputs:
      assert not supported_scope(
        "decoders", key, row, item, {k: v for k, v in inputs.items() if k != field}
      )
    for field in ("effective", "control_effective", "enabled", "enabled_control"):
      assert not supported_scope(
        "decoders", key, row, dict(item, **{field: item[field][::-1]}), inputs
      )


def test_review_mixer_checks_owners_and_canonical_settings():
  from config_inventory import typed
  from config_review import supported_scope

  row = {
    "architecture": "NemotronHForCausalLM",
    "checks": {"layers": {"status": "verified", "observed": 56}},
  }
  inputs = {
    "/num_hidden_layers": typed(56),
    "/num_key_value_heads": typed(8),
    "/layer_norm_epsilon": typed(1e-5),
  }
  for key, value, effective, consumer in (
    ("use_mamba_kernels", True, "aten.conv1d.default", "meta"),
    ("num_query_groups", 8, 8, "num_key_value_heads"),
    ("rms_norm_eps", 1e-5, 1e-5, "layer_norm_epsilon"),
  ):
    item = {
      "scope": "stored_only",
      "expected": value,
      "effective": effective,
      "control": False if value is True else 2 * value,
      "control_effective": effective,
      "consumer": consumer,
    }
    assert supported_scope("decoders", key, row, item, inputs)
    for edit in (
      {"consumer": "gpu"},
      {"scope": "inference"},
      {"control_effective": None},
      {"effective": None},
    ):
      assert not supported_scope("decoders", key, row, {**item, **edit}, inputs)
    if consumer != "meta":
      assert not supported_scope("decoders", key, row, item, {**inputs, "/" + consumer: typed(1)})
  act = {
    "scope": "inference",
    "expected": "silu",
    "control": "relu",
    "effective": "silu",
    "control_effective": "relu",
  }
  assert supported_scope("decoders", "mamba_hidden_act", row, act, inputs)
  assert not supported_scope("decoders", "hidden_mamba_act", row, act, inputs)
  assert not supported_scope(
    "decoders", "mamba_hidden_act", row, dict(act, control_effective="silu"), inputs
  )
