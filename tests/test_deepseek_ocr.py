"""Two independent releases using the original DeepEncoder and MHA language path."""

import json
from pathlib import Path

import pytest
import torch
from test_sharded_headers import OCR, unpack_pair

from llm_dag_tracer import trace_model
from llm_dag_tracer.deepseek_ocr import DecoderReplay, compare_release

SVG = "baidu/Unlimited-SVG"


@pytest.fixture(params=[OCR, SVG])
def pair(request, tmp_path):
  raw, index, lock = unpack_pair(tmp_path, request.param)
  return raw, index, lock


def test_decoder(pair):
  raw, _, lock = pair
  repo = lock["model_id"]
  report = compare_release(repo, lock["revision"], raw)
  assert report["status"] == "match" and not report["issues"]
  assert report["defaults"]["moe_layer_freq"] == 1
  assert report["defaults"]["norm_topk_prob"] is False
  assert report["defaults"]["scoring_func"] == "softmax"
  assert report["defaults"]["routed_scaling_factor"] == 1
  model = DecoderReplay(repo, lock["revision"], raw)
  assert model.config.max_position_embeddings == (8192 if repo == OCR else 32768)
  assert (model.config.rope_parameters or {}).get("rope_theta") == 10000
  assert model.config._attn_implementation == "eager"
  assert all(type(layer.self_attn).__name__ == "LlamaAttention" for layer in model.model.layers)
  assert [hasattr(layer.mlp, "experts") for layer in model.model.layers] == [False] + [True] * 11
  shared = model.get_parameter("model.layers.1.mlp.shared_experts.gate_proj.weight")
  assert shared.shape == (1792, 1280)
  assert model.lm_head.weight is not model.model.embed_tokens.weight
  assert all(p.is_meta and p.dtype == torch.bfloat16 for p in model.parameters())
  n = 2 * 129280 * 1280 + 1280 + 12 * (4 * 1280**2 + 2 * 1280)
  n += 3 * 1280 * 6848 + 11 * (1280 * 64 + 66 * 3 * 1280 * 896)
  assert sum(p.numel() for p in model.parameters()) == n == 2_934_734_080
  graph = model.trace()
  assert graph.model.model_id == repo and graph.model.source_revision == lock["revision"]
  assert graph.model.resolved_class == "DecoderReplay"
  assert graph.model.head_dim == 128
  assert graph.trace.export_strategy != "draft_export"
  assert graph.summary.full_param_count == n
  active = n - 11 * (64 - 6) * 3 * 1280 * 896
  assert graph.summary.active_param_count_incl_embedding == active == 739_605_760
  assert graph.summary.active_param_count_excl_embedding == active - 129280 * 1280 == 574_127_360
  assert (
    sum(
      w.fqn.endswith((".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight"))
      for w in graph.weights
    )
    == 48
  )
  assert sum("topk" in node.op for node in graph.nodes if node.kind == "op") == 11
  assert graph.outputs[0].shape == [1, 8, 129280] and graph.outputs[0].dtype == "float32"
  assert len(graph.outputs) == 25
  assert all(t.shape == [1, 10, 8, 128] for t in graph.outputs[1:])


@pytest.mark.parametrize(
  "key,bad",
  [
    ("use_mla", True),
    ("use_mla", 0),
    ("kv_lora_rank", 512),
    ("qk_rope_head_dim", 64),
    ("num_key_value_heads", 2),
    ("first_k_dense_replace", False),
    ("moe_layer_freq", 2),
    ("norm_topk_prob", True),
    ("topk_method", "gready"),
    ("max_position_embeddings", None),
  ],
)
def test_decoder_conflicts(pair, key, bad):
  raw, _, lock = pair
  cfg = json.loads(raw)
  repo, rev = lock["model_id"], lock["revision"]
  if key == "max_position_embeddings":
    bad = 32768 if repo == OCR else 8192
  for prefix, section in (("", cfg), ("/language_config", cfg["language_config"])):
    section[key] = bad
    altered = json.dumps(cfg).encode()
    report = compare_release(repo, rev, altered)
    issue = report["issues"][prefix + "/" + key]
    assert issue["status"] == "conflict" and issue["observed"] == bad
    assert report["status"] == "conflict"
    with pytest.raises(ValueError, match=key):
      DecoderReplay(repo, rev, altered)


def test_missing_is_distinct_from_null(pair):
  raw, _, lock = pair
  repo, rev = lock["model_id"], lock["revision"]
  assert compare_release(repo, rev, None)["status"] == "unknown"
  assert compare_release(repo, "f" * 40, raw)["status"] == "conflict"
  assert compare_release(repo, rev, raw + b" ")["status"] == "conflict"
  cfg = json.loads(raw)
  del cfg["language_config"]["kv_lora_rank"]
  del cfg["kv_lora_rank"]
  report = compare_release(repo, rev, json.dumps(cfg).encode())
  for path in ["/kv_lora_rank", "/language_config/kv_lora_rank"]:
    assert report["issues"][path] == {"status": "unknown", "expected": None}


def test_mha_router_preserves_unselected_mass(pair):
  raw, _, lock = pair
  gate = DecoderReplay(lock["model_id"], lock["revision"], raw).get_submodule(
    "model.layers.1.mlp.gate"
  )
  gate.to_empty(device="cpu")
  with torch.no_grad():
    weight = gate.get_parameter("weight")
    weight.zero_()
    weight[:, 0] = torch.arange(64) / 16
    scores, weights, ids = gate(torch.ones(1, 1, 1280, dtype=torch.bfloat16))
  assert weights.dtype == torch.float32
  torch.testing.assert_close(weights, scores.float().softmax(-1).gather(-1, ids))
  assert set(ids[0].tolist()) == set(range(58, 64))
  assert weights.sum() < 1


def test_native_v2_retains_mla():
  path = Path(__file__).parent / "fixtures/configs/deepseek_v2.json"
  cfg = json.loads(path.read_bytes())
  graph = trace_model(cfg, seq_len=8, enrich=False)
  assert any("kv_a_proj_with_mqa" in w.fqn for w in graph.weights)
  cfg["kv_lora_rank"] = 0
  with pytest.raises(ValueError, match="kv_lora_rank"):
    trace_model(cfg, seq_len=8, enrich=False)
