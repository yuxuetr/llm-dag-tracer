"""Raw field counts stay independent of the architecture verdicts."""

import hashlib
import json

import pytest
import transformers
from config_inventory import inventory, pinned_cases, read_config
from evidence_mutations import unavailable_pins
from generative_cohort import load_pins
from matrix_controls import observation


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
