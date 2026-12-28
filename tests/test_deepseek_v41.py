"""Independent checks against DeepSeek's two unmodified V4.1-Flash config files."""

import hashlib
import itertools
import json
import tarfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from generative_cohort import load_pins
from sympy import nextprime

from llm_dag_tracer import deepseek_v41
from llm_dag_tracer import deepseek_v41_attention as attention
from llm_dag_tracer import deepseek_v41_backbone as backbone
from llm_dag_tracer import deepseek_v41_dspark as draft
from llm_dag_tracer import deepseek_v41_trace as release
from llm_dag_tracer import deepseek_v41_vision as vision
from llm_dag_tracer.deepseek_v41_backbone import backbone_inventory, engram_history, route_experts
from llm_dag_tracer.deepseek_v41_checkpoint import _reconcile, check_checkpoint
from llm_dag_tracer.deepseek_v41_trace import check_component, trace_release
from llm_dag_tracer.repo_probe import read_indexed_safetensors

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


def port_fields(root):
  """Static precedence controls for the reviewed paths, including a config-stage rejection."""
  text, image = root["text_config"], root["vision_config"]
  (declared,) = root["architectures"]
  mapped = "DeepseekV4ForCausalLM" if declared == "DeepseekV41ForCausalLM" else declared
  width = root.get("hidden_size", text["hidden_size"])
  # vLLM sets vision fields after the base initializer. SGLang uses setdefault.
  return {
    "vllm": (declared, width, image["hidden_size"]),
    "sglang": (mapped, width, root.get("vision_dim", image["hidden_size"])),
    "mlx_vlm": ("Model", width, root.get("vision_hidden_size", image["hidden_size"])),
    "mlx_lm": (
      "engram_rejected" if text["engram_layer_ids"] else "text_only",
      text["hidden_size"],
      None,
    ),
  }


def test_reviewed_config_paths_preserve_upstream_disagreements():
  root = json.loads(ROOT)
  assert port_fields(root) == {
    "vllm": ("DeepseekV41ForCausalLM", 5120, 1024),
    "sglang": ("DeepseekV4ForCausalLM", 5120, 1024),
    "mlx_vlm": ("Model", 5120, 1024),
    "mlx_lm": ("engram_rejected", 5120, None),
  }
  assert root == json.loads(ROOT)
  changed = {**root, "hidden_size": 4096, "vision_dim": 800, "vision_hidden_size": 900}
  assert port_fields(changed) == {
    "vllm": ("DeepseekV41ForCausalLM", 4096, 1024),
    "sglang": ("DeepseekV4ForCausalLM", 4096, 800),
    "mlx_vlm": ("Model", 4096, 900),
    "mlx_lm": ("engram_rejected", 5120, None),
  }
  root["architectures"] = ["Other"]
  assert port_fields(root)["sglang"][0] == "Other"
  root["text_config"]["engram_layer_ids"] = []
  assert port_fields(root)["mlx_lm"][0] == "text_only"
  assert compare(json.dumps(root).encode())["status"] == "conflict"
  del root["vision_config"]
  with pytest.raises(KeyError, match="vision_config"):
    port_fields(root)


def check_shared_reads(text, rows):
  """Compare MLX's latest eligible producers with the independent author state machine."""
  for field in ("kv_source_layer_ids", "index_source_layer_ids"):
    ids = text[field]
    if ids != sorted(set(ids)) or any(
      type(i) is not int or not 0 <= i < text["num_hidden_layers"] or not text["compress_ratios"][i]
      for i in ids
    ):
      raise ValueError(f"invalid source in {field}")
  kv = set(text["kv_source_layer_ids"])
  index = set(text["index_source_layer_ids"])
  source = text["candidate_source_layer_id"]
  compressed = rescored = reused_candidates = 0
  for i, (ratio, row) in enumerate(zip(text["compress_ratios"], rows, strict=True)):
    if row["layer"] != i or row["ratio"] != ratio:
      raise ValueError(f"wrong layer or compression ratio at {i}")
    if not ratio:
      if any(row[k] is not None for k in ("kv_source", "index_source", "candidate_source")):
        raise ValueError(f"unexpected source at {i}")
      continue
    compressed += 1
    written = max((j for j in kv if j <= i and text["compress_ratios"][j]), default=None)
    scored = max((j for j in index if j <= i), default=None)
    if written != row["kv_source"] or scored != row["index_source"]:
      raise ValueError(f"wrong KV or index source at {i}")
    if i in index:
      rescored += 1
      keys = max((j for j in kv & index if j <= i), default=None)
      if keys != written:
        raise ValueError(f"wrong index key source at {i}")
      # The producer itself has no cross-layer read. Later reindexers consume it.
      candidates = source if 0 <= source <= i and text["candidate_topk_blocks"] > 0 else None
      if candidates != row["candidate_source"]:
        raise ValueError(f"wrong candidate source at {i}")
      reused_candidates += int(candidates is not None and source < i)
  return compressed, rescored, reused_candidates


@pytest.mark.parametrize(
  "key", ["kv_source_layer_ids", "index_source_layer_ids", "candidate_source_layer_id"]
)
def test_mlx_shared_reads_against_each_author_layer(key):
  text = json.loads(ROOT)["text_config"]
  rows = compare()["schedule"]["layers"]
  assert check_shared_reads(text, rows) == (38, 8, 4)
  if isinstance(text[key], list):
    for extra in (text[key][-1], 41):
      with pytest.raises(ValueError, match="source"):
        check_shared_reads({**text, key: [*text[key], extra]}, rows)
    text[key][-1] -= 1
  else:
    text[key] += 1
  with pytest.raises(ValueError, match="source"):
    check_shared_reads(text, rows)
  del text[key]
  with pytest.raises(KeyError, match=key):
    check_shared_reads(text, rows)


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


def check_cache_step(step, length, batch):
  # Independent release groups, separate from schedule reconstruction and tensor sizes.
  assert len(step["layers"]) == 40
  assert step["packed_global_bytes"] == batch * (3 * (length // 2) + length) * 356
  assert step["partial_bytes"] == batch * 3 * (length % 2) * 2 * 512 * 4
  for i, row in enumerate(step["layers"]):
    owner = None if i < 2 else min(20, 2 + 6 * ((i - 2) // 6))
    source = owner if i < 20 else i - i % 4
    groups = 0 if i < 2 else length // 2 if i < 20 else length
    assert row["kv_source"] == owner
    assert row["index_source"] == source
    assert row["candidate_source"] == (20 if i in (20, 24, 28, 32, 36) else None)
    assert row["global_rows"] == groups
    assert row["packed_global_bytes"] == (batch * groups * 356 if i == owner else 0)
    assert row["pending"] == (length % 2 if i in (2, 8, 14) else 0)


@pytest.mark.parametrize("prefix", [1, 2, 8, 13, 127, 128, 129, 513, 1025])
def test_cache_replay_uses_shared_rows_and_carries_odd_groups(prefix):
  result = attention.replay_attention(
    json.loads(INFERENCE), prefix_length=prefix, capacity=1031, batch_size=2
  )
  assert result["packed"] == {
    "main_row_bytes": 288,
    "index_row_bytes": 68,
    "bytes_per_token": 890,
    "published_bytes_per_token": 890,
    "difference": 0,
  }
  assert result["allocated_bytes"] == {
    "backbone_windows": 40 * 2 * 128 * 512 * 2,
    "draft_windows": 3 * 2 * 128 * 512 * 2,
    "main": 2 * (3 * 515 + 1031) * 512 * 2,
    "index": 2 * (3 * 515 + 1031) * 128 * 2,
    "compressor": 3 * 2 * 2 * 2 * 512 * 4,
  }
  for phase, length in [("prefill", prefix), ("decode", prefix + 1)]:
    step = result[phase]
    check_cache_step(step, length, 2)
    for row in step["layers"]:
      n = row["global_rows"]
      queries = length if phase == "prefill" else 1
      local = length if phase == "prefill" else 128
      assert row["kv_shape"] == [2, local + n, 512]
      assert row["indices_shape"] == [2, queries, min(local, 128) + min(n, 512)]
      assert row["window_slot"] == (length - 1) % 128
      writes = 0
      if row["layer"] in (2, 8, 14, 20):
        writes = n if phase == "prefill" else int(length % 2 == 0 or row["layer"] == 20)
      assert row["written_rows"] == writes
      assert row["candidate_shape"] == (
        [2, queries, length] if row["candidate_source"] == 20 else None
      )


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("prefix", [1, 5, 6, 127])
def test_compressed_history_before_fp4(ratio, prefix):
  # Full-prefix reference. The release's YaRN breakpoints are floor(15.45), ceil(24.71).
  gen = torch.Generator().manual_seed(398)
  length = prefix + 5
  values = torch.randn(2, length, 512, generator=gen)
  gate = torch.randn(values.shape, generator=gen) * 4
  projection = torch.randn(128, 512, generator=gen).bfloat16()
  norm = torch.rand(512, generator=gen).bfloat16()
  k_norm = torch.rand(128, generator=gen).bfloat16()
  bank = attention._Bank(2, length, ratio, projection, norm, k_norm)
  if ratio == 2:
    with pytest.raises(ValueError, match="gate"):
      bank.append(values[:, :1], 0, None)
  bands = torch.arange(32)
  freq = 160000.0 ** (-bands / 32) * (1 - 15 / 16 * ((bands - 15) / 10).clamp(0, 1))

  def rotate(x, positions):
    pairs = torch.view_as_complex(x[..., -64:].float().unflatten(-1, (32, 2)))
    phase = torch.outer(positions.float(), freq)
    rotated = torch.view_as_real(pairs * torch.polar(torch.ones_like(phase), phase)).flatten(-2)
    return torch.cat((x[..., :-64], rotated.bfloat16()), -1)

  def normalize(x, weight):
    return torch.nn.functional.rms_norm(x.float(), weight.shape, weight.float(), 1e-20).bfloat16()

  start = 0
  for end in range(prefix, length + 1):
    chunk = values[:, start:end]
    written = bank.append(
      chunk if ratio == 2 else chunk.bfloat16(), start, gate[:, start:end] if ratio == 2 else None
    )
    rows, pending = divmod(end, ratio)
    assert written == rows - start // ratio
    assert (bank.rows, bank.pending) == (rows, pending)
    start = end
    if pending:
      assert torch.equal(bank.values[:, 0], values[:, end - 1])
      assert torch.equal(bank.scores[:, 0], gate[:, end - 1])
    if not rows:
      continue
    pooled = values[:, : rows * ratio]
    if ratio == 2:
      # Two-way softmax is a sigmoid of the logit difference.
      share = (gate[:, 1 : 2 * rows : 2] - gate[:, : 2 * rows : 2]).sigmoid()
      pooled = torch.lerp(pooled[:, ::2], pooled[:, 1::2], share)
    latent = normalize(pooled.bfloat16(), norm)
    key = normalize(latent @ projection.T, k_norm)
    positions = torch.arange(rows) * ratio
    for actual, raw in ((bank.main, latent), (bank.keys, key)):
      torch.testing.assert_close(actual[:, :rows], rotate(raw, positions), atol=0.02, rtol=0.01)
      assert not torch.equal(actual[:, :rows], rotate(raw, positions + 1))
    if rows > 1:
      wrong = normalize(rotate(latent, positions) @ projection.T, k_norm)
      assert not torch.allclose(bank.keys[:, :rows], rotate(wrong, positions), atol=0.02, rtol=0.01)
  with pytest.raises(ValueError, match="prefix"):
    bank.append(values[:, :1], length - 1, None)


@pytest.mark.parametrize(
  "key",
  [
    "rope_head_dim",
    "original_seq_len",
    "compress_rope_theta",
    "rope_factor",
    "beta_fast",
    "beta_slow",
    "norm_eps",
  ],
)
def test_compression_settings(key):
  args = json.loads(INFERENCE)
  args[key] *= 2
  with pytest.raises(ValueError, match=key):
    attention.replay_attention(args, prefix_length=1, capacity=2)
  del args[key]
  with pytest.raises(ValueError, match=key):
    attention.replay_attention(args, prefix_length=1, capacity=2)


def test_cache_oracle_rejects_consumer_charges_and_dropped_pending_state():
  step = attention.replay_attention(json.loads(INFERENCE), prefix_length=127, capacity=128)[
    "prefill"
  ]
  check_cache_step(step, 127, 1)
  step["layers"][3]["packed_global_bytes"] = step["layers"][2]["packed_global_bytes"]
  with pytest.raises(AssertionError):
    check_cache_step(step, 127, 1)
  step["layers"][3]["packed_global_bytes"] = 0
  step["layers"][8]["pending"] = 0
  with pytest.raises(AssertionError):
    check_cache_step(step, 127, 1)


@pytest.mark.parametrize(
  ("prefix", "capacity", "batch"), [(0, 8, 1), (1, 1, 1), (13, 8, 1), (2, 8, 0), (True, 8, 1)]
)
def test_invalid_cache_extent(prefix, capacity, batch):
  with pytest.raises(ValueError, match="capacity"):
    attention.replay_attention(
      json.loads(INFERENCE), prefix_length=prefix, capacity=capacity, batch_size=batch
    )


def test_cache_requires_all_reviewed_dimensions():
  args = json.loads(INFERENCE)
  del args["index_head_dim"]
  with pytest.raises(ValueError, match="index_head_dim"):
    attention.replay_attention(args, prefix_length=8, capacity=9)
  args["index_head_dim"] = 64
  with pytest.raises(ValueError, match="index_head_dim"):
    attention.replay_attention(args, prefix_length=8, capacity=9)


def test_causal_selection_keeps_newest_block_and_reindex_uses_mask():
  # Three queries with one, three and five visible rows. The newest block
  # must survive even when every older block has a higher score.
  args = dict(json.loads(INFERENCE), index_topk=3, candidate_block_size=2, candidate_topk_blocks=2)
  scores = torch.tensor([[[9.0, 8.0, 7.0, 6.0, 5.0]]]).expand(1, 3, 5)
  visible = torch.tensor([[1], [3], [5]])
  selected, mask = attention._select_positions(args, scores, visible, 8, 20, None)
  assert mask is not None
  assert mask.tolist() == [
    [
      [True, True, False, False, False],
      [True, True, True, True, False],
      [True, True, False, False, True],
    ]
  ]
  assert selected.tolist() == [[[8, -1, -1], [8, 9, 10], [8, 9, 10]]]
  selected, _ = attention._select_positions(args, scores.flip(-1), visible, 8, 24, mask)
  assert selected.tolist() == [[[8, -1, -1], [8, 9, 10], [8, 9, 12]]]


def test_reindex_requires_the_matching_candidate_mask():
  args = json.loads(INFERENCE)
  scores = torch.arange(18.0).reshape(2, 1, 9)
  visible = torch.tensor([[9]])
  mask = torch.ones_like(scores, dtype=torch.bool)
  for layer, bad in (
    (20, mask),
    (14, mask),
    (24, None),
    (28, mask[:1]),
    (32, mask[..., :1]),
    (36, mask.int()),
  ):
    with pytest.raises(ValueError, match=f"layer {layer}.*candidate"):
      attention._select_positions(args, scores, visible, 128, layer, bad)
  # An empty candidate set must not make the arbitrary -inf ties reachable.
  rows, _ = attention._select_positions(args, scores, visible, 128, 36, ~mask)
  assert (rows == -1).all()
  rows, flags = attention._select_positions(args, scores, torch.tensor([[0]]), 128, 14, None)
  assert (rows == -1).all() and flags is None


@pytest.mark.parametrize("length", [16383, 16384, 16385, 16392, 16393])
def test_mlx_candidate_blocks_across_first_eviction(length):
  args = json.loads(INFERENCE)
  text = json.loads(ROOT)["text_config"]
  visible = torch.tensor([[length]])
  ascending = torch.arange(length, dtype=torch.float32)
  scores = torch.stack((ascending, -ascending))[:, None]
  rows, mask = attention._select_positions(args, scores, visible, 128, 20, None)
  assert mask is not None
  # MLX-LM sends one flag per block. Only the newest block is compulsory.
  blocks = (length + 7) // 8
  flags = torch.ones(2, 1, blocks, dtype=torch.bool)
  if blocks > 2048:
    flags[0, :, : blocks - 2048] = False
    flags[1, :, 2047:-1] = False
  assert torch.equal(mask[..., ::8], flags)
  restored = flags.repeat_interleave(8, -1)[..., :length]
  assert torch.equal(restored, mask)
  positions = torch.arange(length) + 128
  assert torch.equal(rows[:, 0], torch.stack((positions[-512:], positions[:512])))
  expected = torch.stack((positions[restored[0, 0]][:512], positions[restored[1, 0]][-512:]))
  for layer in text["index_source_layer_ids"]:
    if layer > text["candidate_source_layer_id"]:
      picked, _ = attention._select_positions(args, -scores, visible, 128, layer, restored)
      assert torch.equal(picked[:, 0], expected)
  if blocks > 2048:
    swapped, _ = attention._select_positions(args, -scores, visible, 128, 24, restored.flip(0))
    assert not torch.equal(swapped[:, 0], expected)


def test_window_indices_are_causal_and_wrap_in_age_order():
  cpu = torch.device("cpu")
  assert attention._window_indices(4, 0, 6, cpu).tolist() == [
    [0, -1, -1, -1],
    [0, 1, -1, -1],
    [0, 1, 2, -1],
    [0, 1, 2, 3],
    [1, 2, 3, 4],
    [2, 3, 4, 5],
  ]
  assert attention._window_indices(4, 1, 1, cpu).tolist() == [[-1, -1, 0, 1]]
  assert attention._window_indices(4, 3, 1, cpu).tolist() == [[0, 1, 2, 3]]
  assert attention._window_indices(4, 4, 1, cpu).tolist() == [[1, 2, 3, 0]]


def test_backbone_meta_shapes_match_independent_release_formulas():
  report = backbone_inventory(json.loads(INFERENCE))
  d = 5120
  vocab = 129280
  expert = 3 * d * 2304
  attention_weights = 64 + 1280 * (d + 64 * 512 + 1) + 512 * (d + 1) + 1024 * (64 * 512 + 8 * d)
  owner = 512 * (d + 128 + 1) + 128
  indexer = 32 * (128 * 1280 + d)
  hc = 2 * (24 * (4 * d + 1) + 3)
  proj = 24 * 256 * 5 * d + 8 * d
  totals = []
  assert len(report["layers"]) == 40
  for i, row in enumerate(report["layers"]):
    attn = attention_weights
    if i in (2, 8, 14, 20):
      attn += owner + (512 * d if i < 20 else 0)
    if i in (2, 8, 14, 20, 24, 28, 32, 36):
      attn += indexer
    table = {1: 384006168, 14: 384016682}.get(i, 0) * 256
    dense = attn + hc + 2 * d + 384 * (d + 2) + (proj if table else 0)
    assert row["attention"] == attn
    assert row["mhc"] == hc
    assert row["routed"] == 384 * expert
    assert row["shared"] == expert
    assert row["table"] == table
    assert row["unique"] == dense + 385 * expert + table
    assert row["active"] == dense - 384 + 7 * expert + (24 * 256 if table else 0)
    totals.append(row["active"])
  tables = (384006168 + 384016682) * 256
  backbone = (
    40 * (attention_weights + hc + 2 * d + 384 * (d + 2) + 385 * expert)
    + 4 * owner
    + 3 * 512 * d
    + 8 * indexer
    + 2 * vocab * d
    + d
  )
  assert report["unique"] == backbone + 2 * proj + tables
  assert report["without_tables"] == backbone + 2 * proj
  assert report["engram_tables"] == tables
  assert report["active"] == {
    "ced_bulk_prefill": sum(totals[:20]) + d + owner,
    "reference_prefill_nonfinal": sum(totals) + d + d,
    "reference_prefill_final": sum(totals) + d + d + vocab * d,
    "decode": sum(totals) + d + d + vocab * d,
  }
  assert report["storage_bytes"]["fp4"] == 384 * 40 * expert // 2
  assert report["storage_bytes"]["fp4_scales"] == 384 * 40 * expert // 32
  assert report["storage_bytes"]["table_scales"] == tables // 32
  assert report["storage_bytes"]["tables"] == tables
  fp32 = vocab * d + 40 * (64 + 2 * 384 + hc) + 6 * 512 * d
  fp8 = (
    40 * (1280 * (d + 64 * 512) + 512 * d + 1024 * 8 * d + expert)
    + 8 * 32 * 128 * 1280
    + 2 * 24 * 256 * 5 * d
  )
  bf16 = backbone + 2 * proj - fp32 - fp8 - 40 * 384 * expert
  assert report["storage_bytes"]["bf16"] == 2 * bf16
  assert report["storage_bytes"]["fp32"] == 4 * fp32
  assert report["storage_bytes"]["fp8"] == fp8
  assert report["storage_bytes"]["fp8_scales"] == fp8 // 1024


@pytest.mark.parametrize(
  ("field", "bad"),
  [
    ("n_routed_experts", 128),
    ("n_activated_experts", 3),
    ("n_shared_experts", 2),
    ("gate_temp", 0.5),
    ("norm_topk_prob", False),
    ("hc_mult", 3),
    ("engram_layer_ids", [1, 15]),
    ("engram_num_embeddings", [384006168]),
    ("engram_num_embeddings", [384016682, 384006168]),
    ("engram_num_embeddings", [384006168, 384016681]),
  ],
)
def test_backbone_rejects_draft_and_invalid_table_layouts(field, bad):
  args = json.loads(INFERENCE)
  with pytest.raises(ValueError, match=field):
    backbone_inventory({**args, field: bad})


def test_image_bias_changes_selection_without_changing_score_weights():
  logits = torch.arange(384, dtype=torch.float32).repeat(2, 1)
  text = torch.zeros(384)
  image = torch.zeros(384)
  text[0] = 50
  image[1] = 70
  weights, ids = route_experts(logits, text, image, torch.tensor([False, True]))
  assert ids.tolist() == [[0, 383, 382, 381, 380, 379], [1, 383, 382, 381, 380, 379]]
  base = torch.logaddexp(logits, torch.zeros_like(logits)).sqrt().gather(-1, ids)
  torch.testing.assert_close(weights, 1.5 * base / base.sum(-1, keepdim=True))
  wrong = base.clone()
  wrong[:, 0] += torch.tensor([50, 70])
  wrong = 1.5 * wrong / wrong.sum(-1, keepdim=True)
  assert not torch.allclose(weights, wrong)


def test_image_history_barrier_survives_the_prefill_decode_boundary():
  tokens = torch.tensor([[3, 4, 9, 6, 7, 8, 10]])
  image = tokens == 9
  rows = engram_history(tokens, image, pad_id=2)
  assert rows.tolist() == [
    [
      [3, 2, 2, 2],
      [4, 3, 2, 2],
      [2, 2, 2, 2],
      [6, 2, 2, 2],
      [7, 6, 2, 2],
      [8, 7, 6, 2],
      [10, 8, 7, 6],
    ]
  ]
  assert not torch.equal(rows, engram_history(tokens, torch.zeros_like(image), pad_id=2))
  for i in range(1, tokens.size(1)):
    start = max(0, i - 3)
    step = engram_history(tokens[:, start : i + 1], image[:, start : i + 1], pad_id=2)
    assert torch.equal(step[:, -1], rows[:, i])


@pytest.mark.parametrize("key", ["engram_compressed_vocab_size", "engram_pad_id"])
def test_engram_inventory_requires_hash_settings(key):
  args = json.loads(INFERENCE)
  with pytest.raises(ValueError, match=key):
    backbone_inventory({k: v for k, v in args.items() if k != key})
  with pytest.raises(ValueError, match=key):
    backbone_inventory({**args, key: args[key] + 1})


def test_engram_token_map_normalizes_raw_bytes_spaces_and_added_ids():
  from tokenizers import Tokenizer, decoders, models

  vocab = [
    "The",
    " thé",
    "ＴＨＥ",
    " ",
    "\t",
    "\n\r",
    "<0xC3>",
    "<0xC4>",
    "\u0301",
    "\u0300",
    "<pad>",
  ]
  tokenizer = Tokenizer(models.WordLevel({v: i for i, v in enumerate(vocab)}))
  tokenizer.decoder = decoders.ByteFallback()
  tokenizer.add_special_tokens(["<pad>", "THE "])
  assert backbone._compressed_ids(tokenizer) == [0, 0, 0, 1, 1, 1, 2, 3, 4, 5, 6, 0]
  with pytest.raises(ValueError, match="tokenizer.json"):
    backbone.engram_token_map(json.loads(INFERENCE), tokenizer.to_str().encode())
  with pytest.raises(ValueError, match="tokenizer.json"):
    backbone.engram_token_map(json.loads(INFERENCE), b"")


def test_engram_addresses_match_scalar_lookback_and_split_decode():
  text = json.loads(ROOT)["text_config"]
  ids = torch.tensor([[0, 4, 8, 9, 7, 99091, 2, 5], [5, 2, 7, 9, 3, 8, 0, 1]])
  image = ids == 9
  image[0, 2] = True
  args = json.loads(INFERENCE)
  # Synthetic compressed pad differs from the raw token ID.
  actual = backbone.engram_addresses(args, ids, image, compressed_pad_id=11)
  assert actual.shape == (2, 8, 2, 24) and actual.dtype == torch.int64
  # Generate the independent MLX-VLM layout from the nested text config.
  prime = text["engram_vocab_size"] - 1
  bound = (2**63 - 1) // text["engram_compressed_vocab_size"] // 2
  for layer, index in enumerate(text["engram_layer_ids"]):
    rng = np.random.default_rng(10007 * index)
    factors = [2 * int(x) + 1 for x in rng.integers(0, bound, size=4, dtype=np.int64)]
    offset = 0
    for column in range(24):
      prime = int(nextprime(prime))
      for b, tokens in enumerate(ids.tolist()):
        history = []
        for i, token in enumerate(tokens):
          history = [] if image[b, i] else [token, *history]
          key = 0
          for j in range(2 + column // 8):
            key ^= factors[j] * (history[j] if j < len(history) else 11)
          assert actual[b, i, layer, column] == offset + key % prime
      offset += prime
    assert offset == text["engram_num_embeddings"][layer]
  for i in range(1, ids.size(1)):
    step = slice(max(0, i - 3), i + 1)
    result = backbone.engram_addresses(args, ids[:, step], image[:, step], compressed_pad_id=11)
    assert torch.equal(result[:, -1], actual[:, i])
  wrong = backbone.engram_addresses(args, ids, image, compressed_pad_id=2)
  assert not torch.equal(wrong, actual)
  assert torch.equal(wrong[:, -1], actual[:, -1])


def test_engram_addresses_reject_wrong_layout_and_unmapped_ids():
  args = json.loads(INFERENCE)
  ids = torch.tensor([[1, 2, 3]])
  mask = ids == 2
  for bad in (ids.float(), -ids, ids + 99089):
    with pytest.raises(ValueError, match="compressed"):
      backbone.engram_addresses(args, bad, mask, compressed_pad_id=0)
  for pad in (True, -1, 99092):
    with pytest.raises(ValueError, match="pad"):
      backbone.engram_addresses(args, ids, mask, compressed_pad_id=pad)
  for key in ("engram_layer_ids", "engram_num_embeddings"):
    with pytest.raises(ValueError, match=key):
      backbone.engram_addresses({**args, key: args[key][::-1]}, ids, mask, compressed_pad_id=0)


@pytest.mark.parametrize(
  ("size", "patches", "features"),
  [
    ((1, 1), (39, 39), (13, 13)),
    ((544, 544), (39, 39), (13, 13)),
    ((560, 574), (41, 40), (14, 14)),
    ((600, 630), (45, 43), (15, 15)),
    ((4096, 4096), (93, 93), (31, 31)),
    ((1000000, 1), (3, 3063), (1, 1021)),
    ((1, 1000000), (1533, 3), (511, 1)),
  ],
)
def test_vision_grid_padding_and_budget(size, patches, features):
  plan = vision.plan_prompt(json.loads(INFERENCE), [7, 129264, 8], [size])
  height, width = features
  types = [0] + ([1] * width + [2]) * height + [3]
  assert len(types) <= 1024
  assert plan["spans"] == [{"start": 1, "patches": patches, "features": features}]
  assert plan["ids"] == [7] + [129264] * len(types) + [8]
  assert plan["types"] == [-1, *types, -1]


def test_vision_span_routes_and_decode_after_multiple_images():
  args = json.loads(INFERENCE)
  plain = vision.plan_prompt(args, [8, 9], [])
  assert plain == {"ids": [8, 9], "types": [-1, -1], "spans": []}
  vl = vision.plan_prompt(args, [8, 129264, 9, 129264], [(544, 544), (560, 574)])
  assert [s["start"] for s in vl["spans"]] == [1, 186]
  for prompt in (plain, vl):
    step = vision.plan_prompt(args, [10], [], start_pos=len(prompt["ids"]))
    assert step == {"ids": [10], "types": [-1], "spans": []}
    mask = torch.tensor([prompt["types"] + step["types"]]) >= 0
    ids = torch.tensor([prompt["ids"] + step["ids"]])
    _, experts = route_experts(
      torch.zeros((*ids.shape, 384)), torch.arange(384), -torch.arange(384), mask
    )
    assert torch.equal(experts[..., 0] == 0, ids == 129264)
    history = engram_history(ids, mask, pad_id=2)
    assert history[0, -1].tolist() == ([10, 9, 8, 2] if prompt is plain else [10, 2, 2, 2])
  with pytest.raises(ValueError, match="prefill"):
    vision.plan_prompt(args, [129264], [(544, 544)], start_pos=1)
  assert vision.plan_prompt(args, [129264], [], start_pos=1)["types"] == [-1]


def test_mlx_span_merge_and_engram_barrier():
  args = json.loads(INFERENCE)
  prompt = vision.plan_prompt(args, [129263, 129264, 129265], [(560, 574)])
  codes = torch.tensor(prompt["types"][1:-1])
  rows, cols = prompt["spans"][0]["features"]
  features = torch.arange(rows * cols)
  # The MLX-VLM gather uses a prefix count, then replaces delimiters.
  order = (codes == 1).int().cumsum(0) - 1
  merged = features[order.clamp(0, len(features) - 1)]
  merged[codes == 0], merged[codes == 2], merged[codes == 3] = -1, -2, -3
  expected = vision.image_span(
    features[:, None], (rows, cols), torch.tensor([-1]), torch.tensor([-2]), torch.tensor([-3])
  )
  assert torch.equal(merged, expected.flatten())
  assert not torch.equal(merged, expected.flatten().flip(0))
  ids = torch.tensor([prompt["ids"] + [9, 10]])
  mask = ids == args["image_token_id"]
  assert torch.equal(mask[0], torch.tensor(prompt["types"] + [-1, -1]) >= 0)
  history = engram_history(ids, mask, pad_id=2)
  assert history[0, -1].tolist() == [10, 9, 129265, 2]
  assert history[0, 1:-3].eq(2).all()
  assert not torch.equal(history, engram_history(ids, mask | (ids == 129265), pad_id=2))


def test_vision_coordinate_markers_detect_wrong_order_and_zero_padding():
  rgb = torch.arange(3 * 56 * 70).reshape(3, 56, 70)
  patches = vision.patchify(rgb, 14)
  expected = torch.stack(
    [rgb[:, y : y + 14, x : x + 14] for y in range(0, 56, 14) for x in range(0, 70, 14)]
  )
  torch.testing.assert_close(patches, expected)
  with pytest.raises(AssertionError):
    torch.testing.assert_close(
      patches.view(4, 5, 3, 14, 14).transpose(0, 1).flatten(0, 1), expected
    )
  markers = patches[:, :2, 0, 0].float() + 1
  tiles = vision.align_tiles(markers, (4, 5), 3)
  for cell, (row, col) in zip(tiles, [(0, 0), (0, 3), (3, 0), (3, 3)], strict=True):
    assert cell.tolist() == [
      markers[y * 5 + x, c].item() if y < 4 and x < 5 else 0
      for c in range(2)
      for y in range(row, row + 3)
      for x in range(col, col + 3)
    ]
  span = vision.image_span(
    torch.arange(6).view(6, 1), (2, 3), torch.tensor([-1]), torch.tensor([-2]), torch.tensor([-3])
  )
  assert span.flatten().tolist() == [-1, 0, 1, 2, -2, 3, 4, 5, -2, -3]


def test_vision_full_meta_inventory_and_projector_dependency():
  path = vision.VisionPrefill(json.loads(INFERENCE), [8, 129264, 9], [(560, 574)])
  d = 1024
  block = 4 * d * (d + 1) + 3 * d * 2816 + 2 * d
  tower = d * (3 * 14**2 + 1) + 32 * block + d
  projector = 5120 * (9 * d + 1 + 5120 + 1)
  assert len(path.blocks) == 32
  assert sum(p.numel() for p in path.parameters()) == tower + projector + 3 * 5120
  assert all(p.is_meta for p in path.parameters())
  x = torch.empty(1, 214, 5120, device="meta", dtype=torch.bfloat16)
  rgb = torch.empty(3, 574, 560, device="meta", dtype=torch.bfloat16)
  y = path(x, rgb)
  assert y.shape == x.shape and y.dtype == x.dtype
  weights = list(path.parameters())
  assert all(g is not None for g in torch.autograd.grad(y.sum(), weights, allow_unused=True))
  # A same-width residual shortcut would silently bypass the last projection.
  last = path.get_parameter("aligner.2.weight")
  path.aligner[2] = torch.nn.Identity()
  bypass = path(x, rgb)
  assert bypass.shape == y.shape
  assert torch.autograd.grad(bypass.sum(), last, allow_unused=True) == (None,)
  with pytest.raises(ValueError, match="pixels"):
    path(x, rgb.transpose(1, 2))
  with pytest.raises(ValueError, match="image"):
    path(x)


def test_vision_inputs_require_the_reviewed_release():
  from transformers.models.auto.configuration_auto import CONFIG_MAPPING

  args = json.loads(INFERENCE)
  for key in ("vision_max_wh_ratio", "vision_dim", "vision_patch_size", "image_token_id"):
    altered = args.copy()
    del altered[key]
    with pytest.raises(ValueError, match=key):
      vision.plan_prompt(altered, [8], [])
    with pytest.raises(ValueError, match=key):
      vision.plan_prompt({**args, key: 0}, [8], [])
  with pytest.raises(ValueError, match="vision"):
    vision.plan_prompt(CONFIG_MAPPING["deepseek_v4"]().to_dict(), [8], [])
  with pytest.raises(ValueError, match="placeholder"):
    vision.plan_prompt(args, [129264], [])
  with pytest.raises(ValueError, match="size"):
    vision.plan_prompt(args, [129264], [(True, 12)])


def test_streaming_draft_taps():
  args = json.loads(INFERENCE)
  increments = torch.randn(40, 2, 9, 4, 8, generator=torch.Generator().manual_seed(398))
  state = torch.zeros_like(increments[0])
  taps, boundaries = [], [state]
  for index, update in enumerate(increments):
    if index in args["dspark_target_layer_ids"]:
      taps.append(sum(state.unbind(2)) / args["hc_mult"])
    state = state.roll(1, dims=2) + update
    boundaries.append(state)
  states = torch.stack(boundaries)
  chunks = [draft.draft_inputs(chunk) for chunk in states.split([6, 1, 1, 1], dim=2)]
  torch.testing.assert_close(torch.cat(chunks, dim=1), torch.cat(taps, dim=-1))
  assert not torch.equal(draft.draft_inputs(states.roll(-1, 0)), torch.cat(taps, dim=-1))
  with pytest.raises(ValueError, match="boundaries"):
    draft.draft_inputs(states[:-1])


def test_dspark_pre_block_taps_and_ordinary_output():
  # Boundary i is the input to i and the output of i-1. Vary every stream.
  states = torch.arange(41 * 4, dtype=torch.float32).reshape(41, 1, 1, 4, 1)
  taps = draft.draft_inputs(states)
  targets = json.loads(ROOT)["text_config"]["dspark_target_layer_ids"]
  # The V4.1 capture runs before attention. The adjacent post-block branch reads L+1.
  assert torch.equal(taps, states[targets].mean(dim=3).view_as(taps))
  assert not torch.equal(taps, states[[i + 1 for i in targets]].mean(dim=3).view_as(taps))
  assert taps.tolist() == [[[149.5, 153.5, 157.5]]]
  model = draft.DSpark(json.loads(INFERENCE))
  states = torch.empty(41, 1, 2, 4, 5120, device="meta", dtype=torch.bfloat16)
  normed = torch.empty(1, 2, 5120, device="meta", dtype=torch.bfloat16)
  calls = []
  for stage in model.mtp:
    stage.register_forward_hook(lambda *_: calls.append(1))
  logits, taps = model.ordinary_outputs(states, normed)
  assert logits.shape == (1, 129280) and taps.shape == (1, 2, 15360)
  assert not calls
  grads = torch.autograd.grad(logits.sum(), list(model.parameters()), allow_unused=True)
  assert [
    n for (n, _), g in zip(model.named_parameters(), grads, strict=True) if g is not None
  ] == ["head.weight"]


def test_dspark_sharing_is_identity_and_independent_parameter_count():
  model = draft.DSpark(json.loads(INFERENCE))
  assert len(model.mtp) == 3
  assert all(s.embed is model.embed and s.head is model.head for s in model.mtp)
  assert model.head.weight is not model.embed.weight
  d, v, k = 5120, 129280, 256
  attention_weights = 64 + 1280 * (d + 64 * 512 + 1) + 512 * (d + 1) + 1024 * (64 * 512 + 8 * d)
  hc = 2 * (24 * (4 * d + 1) + 3)
  moe = 129 * 3 * d * 2304 + 128 * (d + 2)
  extra = 3 * (attention_weights + hc + 2 * d + moe) + 3 * d * d + 2 * d + 2 * v * k + d + k
  assert model.extra_parameters() == extra
  assert sum(p.numel() for p in model.parameters()) == extra + 2 * v * d
  assert all(p.is_meta for p in model.parameters())
  model.mtp[1].head = torch.nn.Linear(d, v, device="meta", bias=False)
  with pytest.raises(ValueError, match="mtp.1.head"):
    model.extra_parameters()


def test_dspark_rejects_missing_and_reordered_stages_before_replay():
  model = draft.DSpark(json.loads(INFERENCE))
  model.mtp[0], model.mtp[1] = model.mtp[1], model.mtp[0]
  with pytest.raises(ValueError, match="mtp.0.*40"):
    model.extra_parameters()
  with torch.device("meta"):
    inputs = (torch.zeros(1, dtype=torch.long), torch.empty(1, 1, 15360, dtype=torch.bfloat16))
  with pytest.raises(ValueError, match="mtp.0.*40"):
    model(*inputs)
  with pytest.raises(ValueError, match="mtp.0.*40"):
    torch.export.export(model, inputs, strict=False)
  del model.mtp[0]
  with pytest.raises(ValueError, match="three"):
    model.extra_parameters()


@pytest.mark.parametrize("prefix", [1, 127, 128, 129, 255])
@torch.no_grad()
def test_dspark_windows_match_author_ring_across_updates(prefix):
  model = draft.DSpark(json.loads(INFERENCE))
  # Project a short marker stream with the real KV normalization and absolute RoPE.
  gen = torch.Generator().manual_seed(480)
  main = torch.randn(2, prefix + 4, 8, generator=gen)
  stages = list(model.mtp)
  full = []
  for stage in stages:
    assert isinstance(stage, draft._DraftBlock)
    stage.wkv = torch.nn.Linear(8, 512, bias=False)
    stage.wkv.weight.normal_(generator=gen)
    stage.kv_norm = torch.nn.RMSNorm(512, eps=1e-20)
    full.append(stage.kv(main, 0))
  reference = torch.stack(full)
  ring = torch.empty(3, 2, 128, 512)
  cache = None
  start = 0
  for end in range(prefix, prefix + 5):
    for position in range(start, end):
      ring[:, :, position % 128] = reference[:, :, position]
    order = torch.arange(max(0, end - 128), end) % 128
    updated = []
    for stage in stages:
      assert isinstance(stage, draft._DraftBlock)
      updated.append(stage.update_window(main[:, start:end], start, cache))
    cache = torch.stack(updated)
    torch.testing.assert_close(cache, ring[:, :, order], rtol=1e-5, atol=1e-5)
    if end > 1:
      assert not torch.equal(cache, ring[:, :, order.flip(0)])
    start = end


@pytest.mark.parametrize("prefix", [1, 127, 128, 129])
def test_dspark_prefill_seeds_windows_then_decodes_five_positions(prefix):
  model = draft.DSpark(json.loads(INFERENCE))
  seed = torch.empty(2, device="meta", dtype=torch.long)
  main = torch.empty(2, prefix, 15360, device="meta", dtype=torch.bfloat16)
  calls = []
  for stage in model.mtp:
    stage.register_forward_hook(lambda stage, *_: calls.append(stage.layer_id))
  (cache,) = model(seed, main)
  assert not calls
  assert cache.shape == (3, 2, min(128, prefix), 512)
  assert cache.dtype == torch.bfloat16
  if prefix == 1:
    weights = list(model.parameters())
    grads = torch.autograd.grad(cache.sum(), weights, allow_unused=True, retain_graph=True)
    assert {
      name for (name, _), g in zip(model.named_parameters(), grads, strict=True) if g is not None
    } == {
      "main_proj.weight",
      "main_norm.weight",
      *(f"mtp.{i}.{name}.weight" for i in range(3) for name in ("wkv", "kv_norm")),
    }
  updated, ids, logits, confidence = model(seed, main[:, :1], cache, start_pos=prefix)
  assert calls == [40, 41, 42]
  assert updated.shape == (3, 2, min(128, prefix + 1), 512)
  assert ids.shape == (2, 6) and ids.dtype == torch.long
  assert logits.shape == (2, 5, 129280) and confidence.shape == (2, 5)
  assert confidence.dtype == logits.dtype == torch.float32
  if prefix == 1:
    weights = list(model.parameters())
    grads = torch.autograd.grad(logits.sum() + confidence.sum(), weights, allow_unused=True)
    # The text correction enters only discrete TopK indices. The VL correction is unused.
    assert [
      name for (name, _), g in zip(model.named_parameters(), grads, strict=True) if g is None
    ] == [f"mtp.{i}.{name}" for i in range(3) for name in ("bias", "bias_vl")]
  with pytest.raises(ValueError, match="window"):
    model(seed, main[:, :1], cache[:, :, 1:], start_pos=prefix)


def test_dspark_uses_text_top_three_and_markov_previous_token():
  weights, indices = draft.draft_route(torch.arange(128).float()[None], torch.arange(128).neg())
  assert indices.tolist() == [[0, 1, 2]]
  scores = torch.logaddexp(torch.arange(3).float(), torch.zeros(3)).sqrt()
  torch.testing.assert_close(weights[0], scores * 1.5 / scores.sum())
  assert draft.draft_ids(torch.tensor([8, 9])).tolist() == [[n] + [128799] * 4 for n in (8, 9)]
  # The next id depends on the previous choice, not on the initial id at every step.
  table = torch.nn.Embedding.from_pretrained(torch.eye(3))
  transition = torch.nn.Linear(3, 3, bias=False)
  transition.weight = torch.nn.Parameter(torch.eye(3).roll(1, dims=0))
  ids, logits, features = draft.markov_chain(
    torch.tensor([2]), torch.zeros(1, 5, 3), table, transition
  )
  assert ids.tolist() == [[2, 0, 1, 2, 0, 1]]
  assert logits.argmax(-1).tolist() == [[0, 1, 2, 0, 1]]
  assert features.argmax(-1).tolist() == [[2, 0, 1, 2, 0]]


def test_dspark_settings_are_not_backbone_defaults():
  from transformers.models.auto.configuration_auto import CONFIG_MAPPING

  args = json.loads(INFERENCE)
  for key, value in [
    ("dspark_target_layer_ids", [38, 39, 40]),
    ("dspark_target_layer_ids", [39, 38, 37]),
    ("dspark_n_routed_experts", 384),
    ("dspark_n_activated_experts", 6),
    ("dspark_markov_rank", 0),
    ("dspark_block_size", 6),
    ("dspark_noise_token_id", 0),
  ]:
    with pytest.raises(ValueError, match=key):
      draft.DSpark({**args, key: value})
    with pytest.raises(ValueError, match=key):
      draft.DSpark({k: v for k, v in args.items() if k != key})
  with pytest.raises(ValueError, match="n_layers"):
    draft.DSpark(CONFIG_MAPPING["deepseek_v4"]().to_dict())


def test_dspark_export_uses_only_text_corrections_and_shared_parameters():
  model = draft.DSpark(json.loads(INFERENCE))
  model.extra_parameters()
  with torch.device("meta"):
    inputs = (
      torch.empty(1, dtype=torch.long),
      torch.empty(1, 1, 15360, dtype=torch.bfloat16),
      torch.empty(3, 1, 128, 512, dtype=torch.bfloat16),
    )
  program = torch.export.export(model, inputs, kwargs={"start_pos": 129}, strict=False)
  params = program.graph_signature.inputs_to_parameters
  used = {params[n.name] for n in program.graph.nodes if n.name in params and n.users}
  # Export may choose any alias as canonical. Resolve aliases against the original tree.
  assert {id(model.get_parameter(n)) for n in used} == {
    id(p) for n, p in model.named_parameters() if not n.endswith(".bias_vl")
  }
  topk = [n for n in program.graph.nodes if str(n.target) == "aten.topk.default"]
  assert [n.args[1] for n in topk] == [3, 3, 3]
  for i, n in enumerate(topk):
    correction = next(iter(n.all_input_nodes))
    assert {params.get(p.name) for p in correction.all_input_nodes} == {None, f"mtp.{i}.bias"}


@pytest.mark.parametrize("batch", [1, 2])
def test_dspark_rope_uses_adjacent_pairs_and_absolute_position(batch):
  x = torch.arange(batch * 2 * 3 * 128, dtype=torch.float32).view(batch, 2, 3, 128)
  y = draft._rope(x, 129)
  pairs = torch.view_as_complex(x[..., 64:].unflatten(-1, (32, 2)))
  phases = torch.outer(torch.tensor([129.0, 130.0]), 1 / 10000 ** (torch.arange(0, 64, 2) / 64))
  expected = torch.view_as_real(pairs * torch.exp(1j * phases[:, None, :])).flatten(-2)
  torch.testing.assert_close(y[..., :64], x[..., :64])
  torch.testing.assert_close(y[..., 64:], expected, atol=0.01, rtol=1e-5)
  torch.testing.assert_close(draft._rope(x[:, :, 0], 129), y[:, :, 0])
  torch.testing.assert_close(draft._rope(y, 129, True), x, atol=0.001, rtol=1e-5)


def test_component_export_blocks_missing_mixed_or_changed_release():
  for root, flat, rev, status in [
    (ROOT, None, REV, "unknown"),
    (None, INFERENCE, REV, "unknown"),
    (ROOT, INFERENCE, "a" * 40, "conflict"),
    (ROOT + b" ", INFERENCE, REV, "conflict"),
  ]:
    report, groups = trace_release(root, flat, config_revision=REV, inference_revision=rev)
    assert report["config"]["status"] == status
    assert not groups and report["scope"] == "config_only"
  with pytest.raises(ValueError, match="model_type"):
    trace_release(
      b'{"model_type":"deepseek_v4"}', INFERENCE, config_revision=REV, inference_revision=REV
    )
  report, groups = trace_release(
    ROOT, INFERENCE, config_revision=REV, inference_revision=REV, static_only=True
  )
  assert not groups and report["scope"] == "static_only"
  assert report["backbone"]["unique"] == 748494684784
  assert report["draft_extra"] == 14225362530
  assert report["parent_verified"] is False


def test_component_export_without_auto_config_and_full_depth_parity(monkeypatch):
  from transformers import AutoConfig

  def unexpected(*args, **kwargs):
    raise AssertionError("local release must not require AutoConfig")

  monkeypatch.setattr(AutoConfig, "from_pretrained", unexpected)
  monkeypatch.setattr(AutoConfig, "for_model", unexpected)
  report, groups = trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)
  assert report["scope"] == "local_components"
  assert not report["parent_verified"] and "sparse_attn" in report["unsupported_kernels"]
  assert set(groups) == {"vision", "dspark", "routing_history"}
  assert report["draft_extra"] == 14225362530
  assert report["vision_parity"]["depth"] == 32
  for component, graphs in groups.items():
    assert [g.trace.mode for g in graphs] == (
      ["prefill"] if component == "vision" else ["prefill", "decode"]
    )
    for g in graphs:
      assert g.model.component == component
      assert g.model.model_id == PIN["repo"] and g.model.source_revision == REV
      assert g.model.config_sources["raw_config_sha256"] == PIN["sha256"]
      assert g.model.architectures == ["DeepseekV41ForCausalLM"]
      assert (
        g.model.resolved_class
        == {
          "vision": "VisionPrefill",
          "dspark": "DraftReplay",
          "routing_history": "RoutingHistory",
        }[component]
      )
      assert g.trace.export_strategy != "draft_export"
      assert g.summary.num_ops > 0
      assert (
        g.summary.full_param_count
        == {"vision": 485268480, "dspark": 15549189730, "routing_history": 768}[component]
      )
      assert (g.trace.seq_len, g.trace.cache_len) == (
        (214, 0) if g.trace.mode == "prefill" else (1, 214)
      )
  v = groups["vision"][0]
  assert v.layer_folding.folded and v.layer_folding.mappings[0].original_layer_indices == list(
    range(32)
  )
  assert v.summary.traced_param_count == 86881280
  assert v.summary.full_param_bytes == 970670080
  assert v.outputs[0].shape == [1, 214, 5120]
  assert [o.shape for o in groups["dspark"][0].outputs] == [[3, 1, 128, 512]]
  assert [o.shape for o in groups["dspark"][1].outputs] == [
    [3, 1, 128, 512],
    [1, 6],
    [1, 5, 129280],
    [1, 5],
  ]
  assert groups["dspark"][0].summary.active_param_count_incl_embedding is None
  assert [o.shape for o in groups["routing_history"][1].outputs] == [
    [1, 1, 6],
    [1, 1, 6],
    [1, 1, 4],
  ]


def test_component_export_catches_same_size_layer_change(monkeypatch):
  original = vision.VisionPrefill.__init__

  def edit(self, *args, **kwargs):
    original(self, *args, **kwargs)
    if not kwargs.get("folded"):
      self.aligner[1] = torch.nn.ReLU()

  monkeypatch.setattr(vision.VisionPrefill, "__init__", edit)
  with pytest.raises(ValueError, match="vision.*operator"):
    trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)


def test_export_binds_actual_draft_reads_to_the_root(monkeypatch):
  def shifted(states):
    return torch.cat([states[i].mean(2) for i in (38, 39, 40)], dim=-1)

  monkeypatch.setattr(release, "draft_inputs", shifted)
  with pytest.raises(ValueError, match="dspark/prefill"):
    trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)


def test_release_binds_history_draft_and_cache_to_the_same_positions():
  report, groups = trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)
  root = json.loads(ROOT)

  def reject(mapping, key, value, reason):
    original = mapping[key]
    assert original != value
    mapping[key] = value
    with pytest.raises(ValueError, match=reason):
      release._check_boundaries(root, report, groups)
    mapping[key] = original

  first, second = (report["backbone"]["layers"][i] for i in (1, 14))
  reject(first, "table", second["table"], "Engram.*1")
  reject(second, "engram_projection_and_norms", 0, "Engram.*14")
  for i, mode in enumerate(("prefill", "decode")):
    cache = report["attention"][mode]["layers"]
    for layer, field, bad in (
      (2, "written_rows", 1),
      (8, "pending", 2),
      (13, "kv_source", 2),
      (17, "global_rows", 106),
      (24, "index_source", 20),
      (28, "candidate_source", None),
      (39, "window_slot", 87),
    ):
      reject(cache[layer], field, bad, f"attention/{mode}.*layer {layer}")
    reject(report["attention"][mode], "layers", cache[:-1], f"attention/{mode}")
    history = groups["routing_history"][i]
    correction = next(n for n in history.nodes if n.op == "aten.where.self")
    correction.inputs[1], correction.inputs[2] = correction.inputs[2], correction.inputs[1]
    with pytest.raises(ValueError, match=f"history/{mode}"):
      release._check_boundaries(root, report, groups)
    correction.inputs[1], correction.inputs[2] = correction.inputs[2], correction.inputs[1]
    for node in history.nodes:
      if node.op in ("aten.flip.default", "aten.cumsum.default", "aten.ge.Scalar"):
        reject(node.attrs, "arg_1", "[1]" if "flip" in node.op else "1", f"history/{mode}")
      if node.op == "aten.masked_fill.Scalar":
        reject(node.attrs, "arg_2", "1", f"history/{mode}")
    graph = groups["dspark"][i]
    if mode == "decode":
      output = next(n for n in graph.nodes if n.kind == "output" and n.label == "logits")
      output.label = "missing"
      with pytest.raises(ValueError, match="dspark/decode"):
        release._check_boundaries(root, report, groups)
      output.label = "logits"
    picks = [n for n in graph.nodes if n.op == "aten.select.int" and n.inputs[0].shape[0] == 41]
    assert len(picks) == 3
    for pick in picks:
      reject(pick.attrs, "arg_2", "40", f"dspark/{mode}")
    edge = next(e for e in graph.edges if e.src_node == picks[0].id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match=f"dspark/{mode}"):
      release._check_boundaries(root, report, groups)
    graph.edges.append(edge)
    old = graph.trace.cache_len
    graph.trace.cache_len = 1
    with pytest.raises(ValueError, match=f"dspark/{mode}"):
      release._check_boundaries(root, report, groups)
    graph.trace.cache_len = old
  release._check_boundaries(root, report, groups)


def test_release_binds_unbiased_scores_to_returned_and_applied_expert_weights():
  from test_semantics import find, parent, rewire

  report, groups = trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)
  root = json.loads(ROOT)
  for name, mode in (
    ("routing_history", "prefill"),
    ("routing_history", "decode"),
    ("dspark", "decode"),
  ):
    graph = groups[name][int(mode == "decode")]

    def reject(reason=f"{name}/{mode}"):
      with pytest.raises(ValueError, match=reason):
        release._check_boundaries(root, report, groups)

    def swap(node, port, other, index=0, graph=graph):
      old, position = parent(graph, node, port), node.inputs[port].source_output_index
      rewire(graph, node, port, other, index)
      reject()
      rewire(graph, node, port, old, position)

    gathers = [n for n in graph.nodes if n.op == "aten.gather.default"]
    assert len(gathers) == (3 if name == "dspark" else 1)
    for i, gather in enumerate(gathers):
      choice = parent(graph, gather, 1)
      corrected = parent(graph, choice)
      swap(gather, 0, corrected)
      swap(corrected, 0, parent(graph, parent(graph, gather)))
      swap(gather, 1, choice, 0)
      edge = next(e for e in graph.edges if e.dst_node == gather.id and e.dst_port == 0)
      graph.edges.remove(edge)
      reject()
      graph.edges.append(edge)
      if name == "dspark":
        other = parent(graph, gathers[(i + 1) % 3], 1)
        for matrix in ("up_gate", "down"):
          swap(find(graph, f"mtp.{i}.{matrix}"), 1, other, 1)
        swap(gather, 1, other, 1)
    for node in graph.nodes:
      if node.op == "aten.mul.Tensor" and node.attrs.get("arg_1") == "1.5":
        node.attrs["arg_1"] = "2.0"
        reject()
        node.attrs["arg_1"] = "1.5"
      if (
        node.op == "aten.add.Tensor"
        and node.attrs.get("arg_1") == "1e-20"
        and parent(graph, node).op == "aten.sum.dim_IntList"
      ):
        node.attrs["arg_1"] = "1e-6"
        reject()
        node.attrs["arg_1"] = "1e-20"
      if node.op == "aten.clamp_max.default":
        node.attrs["arg_1"] = "8"
        reject()
        node.attrs["arg_1"] = "10"
    if name == "routing_history":
      weights = next(n for n in graph.nodes if n.kind == "output" and n.label == "weights")
      swap(weights, 0, gathers[0])
    else:
      scales = [
        n for n in graph.nodes if n.op == "aten.mul.Tensor" and n.attrs.get("arg_1") == "1.5"
      ]
      assert len(scales) == 3
      for i, scale in enumerate(scales):
        expand = next(
          n
          for n in graph.nodes
          if n.op == "aten.unsqueeze.default" and n.inputs[0].source_node_id == scale.id
        )
        swap(expand, 0, scales[(i + 1) % 3])
    release._check_boundaries(root, report, groups)


def test_dspark_checks_each_live_rms_norm_including_reused_kv_projections():
  from test_semantics import parent, rewire

  report, groups = trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)
  root = json.loads(ROOT)
  for graph, count in zip(groups["dspark"], (4, 17), strict=True):
    norms = [n for n in graph.nodes if n.op == "aten.rms_norm.default"]
    assert len(norms) == count
    for node in norms:
      for key, bad in (("arg_3", "1e-6"), ("arg_1", "[1]")):
        old, node.attrs[key] = node.attrs[key], bad
        with pytest.raises(ValueError, match=f"dspark/{graph.trace.mode}"):
          release._check_boundaries(root, report, groups)
        node.attrs[key] = old
    kv = [
      n
      for n in norms
      if n.namespace.endswith("/kv_norm") and n.inputs[0].shape[1] == graph.trace.seq_len
    ]
    assert len(kv) == 3
    old = parent(graph, kv[1])
    rewire(graph, kv[1], 0, parent(graph, kv[0]))
    with pytest.raises(ValueError, match=f"dspark/{graph.trace.mode}"):
      release._check_boundaries(root, report, groups)
    rewire(graph, kv[1], 0, old)
    release._check_boundaries(root, report, groups)


def test_dspark_decode_requires_ordered_markov_steps_and_confidence():
  from test_semantics import parent, rewire

  report, groups = trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)
  root = json.loads(ROOT)
  graph = groups["dspark"][1]

  def reject(node, port, replacement, index=0):
    old, position = parent(graph, node, port), node.inputs[port].source_output_index
    rewire(graph, node, port, replacement, index)
    with pytest.raises(ValueError, match="dspark/decode"):
      release._check_boundaries(root, report, groups)
    rewire(graph, node, port, old, position)

  ids, logits, features = [
    n for n in graph.nodes if n.op == "aten.stack.default" and n.attrs == {"arg_1": "1"}
  ]
  for i in range(5):
    other = (i + 1) % 5
    score, lookup = parent(graph, logits, i), parent(graph, features, i)
    reject(score, 0, parent(graph, score), other)
    reject(score, 1, parent(graph, parent(graph, logits, other), 1))
    reject(lookup, 1, parent(graph, ids, 0 if i else 1))
    reject(ids, i + 1, parent(graph, ids, other + 1))
    reject(features, i, parent(graph, features, other))
    score.attrs["alpha"] = "0"
    with pytest.raises(ValueError, match="dspark/decode"):
      release._check_boundaries(root, report, groups)
    del score.attrs["alpha"]
  edge = next(e for e in graph.edges if e.dst_node == features.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match="dspark/decode"):
    release._check_boundaries(root, report, groups)
  graph.edges.append(edge)
  release._check_boundaries(root, report, groups)


def test_component_observations_reject_wrong_draft_and_missing_outputs():
  # Isolate local cross-checks after native validation. The full CLI uses the real exporter.
  def trace(mode, **shapes):
    n = 214 if mode == "prefill" else 1
    if "updated_windows" in shapes:
      inputs = [("seed", "int64", [1]), ("boundaries", "bfloat16", [41, 1, n, 4, 5120])]
      if mode == "decode":
        inputs.append(("windows", "bfloat16", [3, 1, 128, 512]))
    else:
      h = [1, 214 if mode == "prefill" else 4]
      inputs = [
        ("scores", "float32", [1, n, 384]),
        ("compressed_ids", "int64", h),
        ("token_types", "int64", h),
      ]
    dtypes = {
      "updated_windows": "bfloat16",
      "draft_ids": "int64",
      "experts": "int64",
      "history": "int64",
      "merged": "bfloat16",
    }
    return {
      "mode": mode,
      "inputs": [{"name": name, "shape": shape, "dtype": dtype} for name, dtype, shape in inputs],
      "outputs": [
        {"name": name, "shape": shape, "dtype": dtypes.get(name, "float32")}
        for name, shape in shapes.items()
      ],
    }

  window = [3, 1, 128, 512]
  item = {
    "id": "dspark",
    "resolved_class": "DraftReplay",
    "architecture": {
      "num_hidden_layers": 3,
      "num_experts": 128,
      "num_experts_per_tok": 3,
      "hidden_size": 5120,
      "head_dim": 512,
      "num_attention_heads": 64,
      "vocab_size": 129280,
    },
    "traces": [
      trace("prefill", updated_windows=window),
      trace(
        "decode", updated_windows=window, draft_ids=[1, 6], logits=[1, 5, 129280], confidence=[1, 5]
      ),
    ],
  }
  cfg = json.loads(ROOT)
  assert check_component(cfg, item, 214) == []
  for key, index, field, value in (
    ("inputs", 1, "shape", [40, 1, 1, 4, 5120]),
    ("inputs", 2, "shape", [3, 1, 127, 512]),
    ("inputs", 0, "dtype", "float32"),
    ("outputs", 2, "dtype", "bfloat16"),
  ):
    slot = item["traces"][1][key][index]
    old, slot[field] = slot[field], value
    assert check_component(cfg, item, 214)[0]["field"] == "dspark/decode/" + key
    slot[field] = old
  item["architecture"]["num_experts_per_tok"] = 6
  issues = check_component(cfg, item, 214)
  assert len(issues) == 1 and issues[0]["expected"] == 3 and issues[0]["observed"] == 6
  assert "num_experts_per_tok" in issues[0]["field"]
  item["architecture"]["num_experts_per_tok"] = 3
  item["traces"][1]["outputs"].pop()
  assert check_component(cfg, item, 214)[0]["field"] == "dspark/decode/outputs"
  gate = {
    "id": "routing_history",
    "resolved_class": "RoutingHistory",
    "traces": [
      trace("prefill", weights=[1, 214, 6], experts=[1, 214, 6], history=[1, 214, 4]),
      trace("decode", weights=[1, 1, 6], experts=[1, 1, 6], history=[1, 1, 4]),
    ],
  }
  assert check_component(cfg, gate, 214) == []
  gate["traces"][1]["inputs"][1]["shape"] = [1, 3]
  assert check_component(cfg, gate, 214)[0]["field"] == "routing_history/decode/inputs"
  gate["traces"][1]["inputs"][1]["shape"] = [1, 4]
  gate["traces"][1]["outputs"][1]["shape"] = [1, 1, 3]
  assert check_component(cfg, gate, 214)[0]["field"] == "routing_history/decode/outputs"
  gate["traces"].pop()
  assert check_component(cfg, gate, 214)[0]["observed"] is None


def checkpoint_index(tmp_path):
  with tarfile.open(SNAPSHOT / "headers.tar.xz") as archive:
    archive.extractall(tmp_path, filter="data")
  index = tmp_path / "model.safetensors.index.json"
  for path in tmp_path.glob("*.safetensors"):
    prefix = path.read_bytes()[:8]
    assert path.stat().st_size == 8 + int.from_bytes(prefix, "little")
  return index


def test_checkpoint_full_release_and_missing_shards(tmp_path):
  index = checkpoint_index(tmp_path)
  args = json.loads(INFERENCE)
  report = check_checkpoint(index, args, revision=REV, model_parallel=8)
  assert report["status"] == "match"
  assert report["coverage"] == "complete"
  assert report["shards"] == report["expected_shards"] == 48
  assert report["observed_tensors"] == report["indexed_tensors"] == 96_085
  assert report["storage_bytes"] == report["index_total_size"] == 510_286_023_000
  assert report["components"] == {
    "text": 748_494_684_784,
    "vision": 485_268_480,
    "draft": 14_225_362_530,
  }
  # 43 mHC pairs have trainable 3-element scales, distinct from E8M0 blocks.
  assert report["scale_bytes"] == 23_563_015_184
  assert report["fp4_elements"] == (384 * 40 + 128 * 3) * 3 * 5120 * 2304
  assert report["unique_params"] == 763_205_315_794
  assert report["engram_padding_rows"] == [0, 6]
  assert report["engram_padding_bytes"] == 6 * (256 + 8)

  last = tmp_path / "model-00048-of-00048.safetensors"
  last.unlink()
  sample = check_checkpoint(index, args, revision=REV)
  assert sample["engram_padding_bytes"] == 0
  assert (sample["coverage"], sample["status"]) == ("sampled", "partial")
  assert sample["missing_shards"] == [last.name] and sample["shards"] == 47
  assert sample["observed_tensors"] == 96_079
  assert sample["observed_bytes"] < report["storage_bytes"]
  for field in ("unique_params", "storage_bytes", "components", "scale_bytes", "fp4_elements"):
    assert sample[field] is None
  for path in tmp_path.glob("*.safetensors"):
    path.unlink()
  empty = check_checkpoint(index, args, revision=REV)
  assert (empty["status"], empty["coverage"]) == ("unknown", "index_only")
  assert empty["unique_params"] is None and empty["shards"] == 0


def test_checkpoint_binds_index_and_each_available_header(tmp_path):
  index = checkpoint_index(tmp_path)
  args = json.loads(INFERENCE)
  with pytest.raises(ValueError, match="revision"):
    check_checkpoint(index, args, revision="0" * 40)
  with pytest.raises(ValueError, match="model_parallel"):
    check_checkpoint(index, args, revision=REV, model_parallel=3)
  first = tmp_path / "model-00001-of-00048.safetensors"
  first.write_bytes(first.read_bytes().replace(b"BF16", b"F16 ", 1))
  with pytest.raises(ValueError, match="shard digest.*00001"):
    check_checkpoint(index, args, revision=REV)
  index.write_bytes(index.read_bytes() + b" ")
  with pytest.raises(ValueError, match="index digest"):
    check_checkpoint(index, args, revision=REV)


def test_checkpoint_faults_independent_of_raw_byte_pins(tmp_path):
  index = checkpoint_index(tmp_path)
  data = read_indexed_safetensors(index)
  args = json.loads(INFERENCE)
  for key in (
    "layers.0.attn.wq_a.weight",
    "layers.0.ffn.experts.0.w2.weight",
    "layers.14.engram.embed.scale",
    "mtp.0.main_proj.weight",
    "vision.blocks.31.mlp.w1.weight",
  ):
    tensor = data.tensors[key]
    data.tensors[key] = replace(tensor, shape=tensor.shape[::-1])
    with pytest.raises(ValueError, match=key):
      _reconcile(data, args)
    data.tensors[key] = tensor
  key = "layers.0.ffn.experts.0.w2.scale"
  scale = data.tensors[key]
  data.tensors[key] = replace(scale, dtype="int8")
  with pytest.raises(ValueError, match=key):
    _reconcile(data, args)
  data.tensors[key] = scale
  with pytest.raises(ValueError, match="total_size"):
    _reconcile(replace(data, index_total_size=0), args)
  data.weight_map["mtp.0.head.weight"] = data.weight_map["head.weight"]
  with pytest.raises(ValueError, match="mtp.0.head.weight"):
    _reconcile(data, args)

  # A second appearance of a valid weight must fail before dictionaries merge.
  path = tmp_path / "model-00002-of-00048.safetensors"
  header = json.loads(path.read_bytes()[8:])
  header["head.weight"] = {"shape": [0], "dtype": "BF16", "data_offsets": [0, 0]}
  raw = json.dumps(header).encode()
  path.write_bytes(len(raw).to_bytes(8, "little") + raw)
  with pytest.raises(ValueError, match="indexed shard.*00002"):
    read_indexed_safetensors(index)


def test_flash_intercomponent_handoffs():
  from test_semantics import parent, rewire

  report, groups = trace_release(ROOT, INFERENCE, config_revision=REV, inference_revision=REV)
  root = json.loads(ROOT)

  def check():
    release._check_boundaries(root, report, groups)

  def edit(obj, key, new, reason):
    old = obj[key]
    assert old != new
    obj[key] = new
    with pytest.raises(ValueError, match=reason):
      check()
    obj[key] = old

  edit(groups, "vision", [], "vision")
  edit(report["attention"]["packed"], "main_row_bytes", 289, "attention.*main_row_bytes")
  edit(report["attention"], "prefix_length", 213, "attention.*prefix_length")
  prompt = report["prompt"]
  for i in (1, 2, 16, 212):
    edit(prompt["types"], i, -1, "vision")
    edit(prompt["ids"], i, 8, "vision")
  edit(prompt["spans"][0], "patches", (40, 41), "vision")
  graph = groups["vision"][0]
  merged = parent(graph, next(n for n in graph.nodes if n.kind == "output"))
  pieces = parent(graph, merged)
  visual = parent(graph, parent(graph, pieces, 1))
  edit(parent(graph, pieces, 2).attrs, "arg_2", "212", "vision")
  start = parent(graph, visual)
  rewire(graph, visual, 0, parent(graph, visual, 2))
  with pytest.raises(ValueError, match="vision"):
    check()
  rewire(graph, visual, 0, start)
  activation = next(n for n in graph.nodes if n.op == "aten.gelu.default")
  old = activation.op
  activation.op = "aten.relu.default"
  with pytest.raises(ValueError, match="vision"):
    check()
  activation.op = old

  for i, mode in enumerate(("prefill", "decode")):
    part = report["attention"][mode]
    for field in ("partial_bytes", "packed_global_bytes"):
      edit(part, field, part[field] + 1, f"attention/{mode}.*{field}")
    for layer, field in (
      (2, "packed_global_bytes"),
      (20, "candidate_shape"),
      (21, "kv_shape"),
      (39, "indices_shape"),
    ):
      edit(part["layers"][layer], field, None, f"attention/{mode}.*{field}")
    draft_graph = groups["dspark"][i]
    result = next(n for n in draft_graph.nodes if n.label == "updated_windows")
    stack = parent(draft_graph, result)
    first = parent(draft_graph, stack)
    edit(first.attrs, "arg_2", "-127", f"dspark/{mode}")
    rewire(draft_graph, stack, 0, parent(draft_graph, stack, 1))
    with pytest.raises(ValueError, match=f"dspark/{mode}"):
      check()
    rewire(draft_graph, stack, 0, first)
    if i:
      select = parent(draft_graph, parent(draft_graph, first))
      edit(select.attrs, "arg_2", "1", "dspark/decode")
      joined = next(
        n
        for n in draft_graph.nodes
        if n.op == "aten.cat.default" and n.inputs[0].source_node_id == first.id
      )
      rewire(draft_graph, joined, 0, parent(draft_graph, stack, 1))
      with pytest.raises(ValueError, match="dspark/decode"):
        check()
      rewire(draft_graph, joined, 0, first)
  check()

  # Distinct synthetic compressed IDs expose the exact first visible text
  # after the final image delimiter and the tail crossing into decode.
  types = torch.tensor([prompt["types"] + [-1]])
  ids = torch.arange(100, 315).unsqueeze(0)
  barrier = types >= 0
  full = engram_history(ids, barrier, pad_id=2)
  assert full[0, 1:213].eq(2).all()
  assert full[0, -2:].tolist() == [[313, 2, 2, 2], [314, 313, 2, 2]]
  tail = engram_history(ids[:, -4:], barrier[:, -4:], pad_id=2)
  assert torch.equal(tail[:, -1], full[:, -1])
