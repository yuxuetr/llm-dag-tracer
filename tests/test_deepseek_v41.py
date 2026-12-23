"""Independent checks against DeepSeek's two unmodified V4.1-Flash config files."""

import hashlib
import json
from pathlib import Path

import pytest
from generative_cohort import load_pins

from llm_dag_tracer.deepseek_v41 import compare_configs

SNAPSHOT = Path(__file__).parent / "fixtures/upstream/deepseek-v41-flash"
ROOT = (SNAPSHOT / "config.json").read_bytes()
INFERENCE = (SNAPSHOT / "inference/config.json").read_bytes()
PIN = next(p for p in load_pins() if p["repo"] == "deepseek-ai/DeepSeek-V4.1-Flash")
REV = PIN["revision"]


def compare(root=ROOT, inference=INFERENCE):
  return compare_configs(root, inference, config_revision=REV, inference_revision=REV)


def test_release_covers_every_supplied_model_arg():
  report = compare()
  assert report["status"] == "match"
  assert report["repo"] == PIN["repo"]
  assert report["revision"] == REV
  assert report["sources"]["config.json"]["sha256"] == PIN["sha256"]
  flat = json.loads(INFERENCE)
  assert (
    report["sources"]["inference/config.json"]["sha256"] == hashlib.sha256(INFERENCE).hexdigest()
  )
  fields = report["fields"]
  assert len(fields) == 64
  assert fields.keys() == flat.keys()
  for name, row in fields.items():
    assert row["status"] == "match"
    assert len(row["claims"]) == 2
    assert row["claims"][f"inference/config.json#/{name}"] == flat[name]
  assert report["model_dtype"] == "bfloat16"
  for arg, (pointer, value) in {
    "dtype": ("quantization_config/quant_method", "fp8"),
    "expert_dtype": ("quantization_config/expert_dtype", "fp4"),
    "dim": ("text_config/hidden_size", 5120),
    "vision_dim": ("vision_config/hidden_size", 1024),
    "head_dim": ("text_config/head_dim", 512),
    "rope_head_dim": ("text_config/qk_rope_head_dim", 64),
    "index_head_dim": ("text_config/index_head_dim", 128),
    "original_seq_len": ("text_config/rope_scaling/original_max_position_embeddings", 65536),
    "rope_factor": ("text_config/rope_scaling/factor", 16),
    "n_activated_experts": ("text_config/num_experts_per_tok", 6),
    "dspark_n_activated_experts": ("text_config/dspark_num_experts_per_tok", 3),
    "vision_max_wh_ratio": ("vision_config/max_wh_ratio", None),
    "vision_rope_theta": ("vision_config/rope_theta", 10000),
    "rope_theta": ("text_config/rope_theta", 10000),
  }.items():
    assert fields[arg]["claims"][f"config.json#/{pointer}"] == value


@pytest.mark.parametrize("wrong", ["main", "a" * 40])
def test_wrong_revision_cannot_pass_with_the_same_bytes(wrong):
  for left, right in [(wrong, REV), (REV, wrong), (wrong, wrong)]:
    report = compare_configs(ROOT, INFERENCE, config_revision=left, inference_revision=right)
    assert report["status"] == "conflict"
    assert report["sources"]["config.json"]["revision"] == left
    assert report["sources"]["inference/config.json"]["revision"] == right


def test_digest_change_is_visible_even_if_all_fields_agree():
  for name, report in [
    ("config.json", compare(ROOT + b" ")),
    ("inference/config.json", compare(ROOT, INFERENCE + b" ")),
  ]:
    assert report["status"] == report["sources"][name]["status"] == "conflict"
    assert all(r["status"] == "match" for r in report["fields"].values())


def test_all_model_args_detect_individual_substitutions_and_omissions():
  flat = json.loads(INFERENCE)
  for key in flat:
    changed = {**flat, key: "wrong"}
    report = compare(ROOT, json.dumps(changed).encode())
    assert report["status"] == "conflict"
    assert [k for k, v in report["fields"].items() if v["status"] == "conflict"] == [key]
    del changed[key]
    row = compare(ROOT, json.dumps(changed).encode())["fields"][key]
    assert row["status"] == "unknown"
    assert len(row["claims"]) == 1


def test_missing_config_does_not_supply_toy_defaults():
  for left, right in [(None, INFERENCE), (ROOT, None), (None, None)]:
    report = compare(left, right)
    assert report["status"] == "unknown"
    assert all(r["status"] == "unknown" for r in report["fields"].values())


def test_conflicting_alias_keeps_both_claims_and_the_other_component():
  root = json.loads(ROOT)
  root["text_config"]["dim"] = 1024
  rows = compare(json.dumps(root).encode())["fields"]
  assert rows["dim"] == {
    "status": "conflict",
    "claims": {
      "config.json#/text_config/hidden_size": 5120,
      "config.json#/text_config/dim": 1024,
      "inference/config.json#/dim": 5120,
    },
  }
  assert rows["vision_dim"]["status"] == "match"


def test_root_omission_is_distinct_from_explicit_null_or_a_sibling():
  root = json.loads(ROOT)
  del root["vision_config"]["max_wh_ratio"]
  del root["vision_config"]["rope_theta"]
  rows = compare(json.dumps(root).encode())["fields"]
  assert rows["vision_max_wh_ratio"]["status"] == rows["vision_rope_theta"]["status"] == "unknown"
  assert rows["rope_theta"]["status"] == "match"


def test_bool_cannot_substitute_for_integer_inside_or_outside_a_list():
  flat = json.loads(INFERENCE)
  flat["n_shared_experts"] = True
  flat["compress_ratios"][0] = False
  rows = compare(ROOT, json.dumps(flat).encode())["fields"]
  assert rows["n_shared_experts"]["status"] == rows["compress_ratios"]["status"] == "conflict"


@pytest.mark.parametrize("invalid", [b'{"dim": 0, "dim": 5120}', b'{"dim": NaN}'])
def test_invalid_inputs_fail_closed(invalid):
  with pytest.raises(ValueError):
    compare(ROOT, invalid)


def test_invalid_scope_names_the_input():
  with pytest.raises(TypeError, match="inference/config.json"):
    compare(ROOT, b"[]")
  with pytest.raises(TypeError, match="config.json#/vision_config"):
    compare(b'{"vision_config": []}')


def test_missing_both_sides_stays_unknown():
  root = json.loads(ROOT)
  flat = json.loads(INFERENCE)
  del root["text_config"]["num_hidden_layers"]
  del flat["n_layers"]
  report = compare(json.dumps(root).encode(), json.dumps(flat).encode())
  assert report["fields"]["n_layers"] == {"status": "unknown", "claims": {}}


def test_neighbor_cannot_claim_this_release():
  neighbor = (SNAPSHOT.parent / "qwen3-8b.json").read_bytes()
  with pytest.raises(ValueError, match="model_type"):
    compare(neighbor)
