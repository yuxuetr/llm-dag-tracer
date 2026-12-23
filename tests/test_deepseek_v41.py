"""Independent checks against DeepSeek's two unmodified V4.1-Flash config files."""

import hashlib
import itertools
import json
from pathlib import Path

import pytest
from generative_cohort import load_pins

from llm_dag_tracer import deepseek_v41

SNAPSHOT = Path(__file__).parent / "fixtures/upstream/deepseek-v41-flash"
ROOT = (SNAPSHOT / "config.json").read_bytes()
INFERENCE = (SNAPSHOT / "inference/config.json").read_bytes()
PIN = next(p for p in load_pins() if p["repo"] == "deepseek-ai/DeepSeek-V4.1-Flash")
REV = PIN["revision"]


def compare(root: bytes | None = ROOT, inference: bytes | None = INFERENCE):
  return deepseek_v41.compare_configs(root, inference, config_revision=REV, inference_revision=REV)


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
    report = deepseek_v41.compare_configs(
      ROOT, INFERENCE, config_revision=left, inference_revision=right
    )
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


def test_schedule_keeps_vision_and_draft_out_of_the_backbone():
  schedule = compare()["schedule"]
  layers = schedule["layers"]
  assert len(layers) == 43
  assert schedule["vision_layers"] == 32
  assert [row["layer"] for row in layers] == list(range(43))
  assert [row["component"] for row in layers] == ["encoder"] * 20 + ["decoder"] * 20 + ["draft"] * 3
  assert [row["ratio"] for row in layers] == [0] * 2 + [2] * 18 + [1] * 20 + [0] * 3
  assert [row["role"] for row in layers] == (
    ["window"] * 2
    + (["full"] + ["reuse"] * 5) * 3
    + ["full"]
    + ["reuse"] * 3
    + (["reindex"] + ["reuse"] * 3) * 4
    + ["window"] * 3
  )
  for row in layers[:2] + layers[40:]:
    assert row["kv_source"] is row["index_source"] is row["candidate_source"] is None
  for i, row in enumerate(layers[2:40], 2):
    assert row["kv_source"] == min(20, 2 + 6 * ((i - 2) // 6))
    assert row["index_source"] == (row["kv_source"] if i < 20 else i - i % 4)
    assert row["candidate_source"] == (20 if i in (20, 24, 28, 32, 36) else None)


@pytest.mark.parametrize(
  ("key", "value", "error"),
  [
    ("n_layers", 43, "n_layers"),
    ("vision_n_layers", 40, "vision_n_layers"),
    ("n_mtp_layers", 0, "n_mtp_layers"),
    ("dspark_block_size", 0, "dspark_block_size"),
    ("kv_source_layers", [2, 8, 8, 20], "kv_source_layers"),
    ("index_source_layers", [2, 8, 14, 20, 28, 24, 32, 36], "index_source_layers"),
    ("kv_source_layers", [8, 14, 20], "layer 2.*producer"),
    ("index_source_layers", [8, 14, 20, 24, 28, 32, 36], "layer 2.*index"),
    ("kv_source_layers", [2, 8, 14], "layer 20.*producer"),
    ("index_source_layers", [2, 8, 14, 20, 25, 28, 32, 36], "layer 24"),
    ("index_source_layers", [2, 8, 14, 20, 24, 28, 32, 40], "index_source_layers"),
    ("kv_source_layers", [False, 8, 14, 20], "kv_source_layers"),
    ("candidate_source_layer", 19, "candidate_source_layer"),
  ],
)
def test_schedule_rejects_invalid_sources_and_depths(key, value, error):
  args = json.loads(INFERENCE)
  args[key] = value
  with pytest.raises(ValueError, match=error):
    deepseek_v41.attention_schedule(args)


def test_every_distinct_ratio_swap_and_single_deletion_is_detected():
  args = json.loads(INFERENCE)
  ratios = args["compress_ratios"]
  for i, j in itertools.combinations(range(len(ratios)), 2):
    if ratios[i] != ratios[j]:
      changed = ratios.copy()
      changed[i], changed[j] = ratios[j], ratios[i]
      with pytest.raises(ValueError, match=f"compress_ratios/{i}:"):
        deepseek_v41.attention_schedule({**args, "compress_ratios": changed})
  for key in ("compress_ratios", "kv_source_layers", "index_source_layers"):
    values = args[key]
    for i in range(len(values)):
      with pytest.raises(ValueError, match="inference/config.json"):
        deepseek_v41.attention_schedule({**args, key: values[:i] + values[i + 1 :]})


def test_release_schedule_requires_the_verified_pair():
  assert compare(ROOT, None)["schedule"] is None
  assert compare(ROOT + b" ")["schedule"] is None
  root = json.loads(ROOT)
  args = json.loads(INFERENCE)
  root["text_config"]["compress_ratios"][2] = args["compress_ratios"][2] = 1
  report = compare(json.dumps(root).encode(), json.dumps(args).encode())
  assert report["status"] == "conflict"
  assert report["schedule"] is None
  with pytest.raises(ValueError, match="compress_ratios/2"):
    deepseek_v41.attention_schedule(args)


def test_deepseek_v4_has_43_backbone_layers_and_no_csa2_schedule():
  from transformers.models.auto.configuration_auto import CONFIG_MAPPING

  v4 = CONFIG_MAPPING["deepseek_v4"]()
  assert v4.num_hidden_layers == 43
  assert set(v4.compress_rates.values()) == {4, 128}
  with pytest.raises(ValueError, match="model_type"):
    compare(v4.to_json_string().encode())
  with pytest.raises(ValueError, match="n_layers"):
    deepseek_v41.attention_schedule(v4.to_dict())
  assert len(v4.layer_types) == 43
