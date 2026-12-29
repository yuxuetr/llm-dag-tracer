from copy import deepcopy

import pytest

from llm_dag_tracer import trace_model
from llm_dag_tracer.causal_inventory import full_model


@pytest.fixture(scope="module")
def pair():
  cfg = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "hidden_size": 32,
    "num_hidden_layers": 3,
    "intermediate_size": 64,
    "vocab_size": 128,
    "tie_word_embeddings": True,
  }
  original = trace_model(cfg, mode="decode", cache_len=13, enrich=False)
  request = {"mode": "decode", "seq_len": 1, "batch_size": 2, "cache_len": 7, "dtype": "bfloat16"}
  graph = trace_model(cfg, **request, enrich=False)
  return full_model(cfg).eval(), original, graph, request


def test_profile_retained_bytes_and_products(pair):
  from request_profiles import profile_check

  model, base, g, request = pair
  result = profile_check(*pair)
  assert result["status"] == "verified"
  assert result["retained_bytes"] == [2 * 3 * 2 * 2 * 8 * n * 2 for n in (7, 8)]
  assert result["expanded_products"]["output_head"] == 2 * 2 * 32 * 128
  assert result["expanded_products"]["attention"] == 2 * 2 * 3 * (
    32 * (32 + 16 + 16 + 32) + 2 * 32 * 8
  )
  assert result["active_incl_embedding"] == result["unique"] == g.summary.full_param_count
  assert result["aliases"] == [["lm_head.weight", "model.embed_tokens.weight"]]
  for key, value in (
    ("dtype", "float16"),
    ("cache_len", 6),
    ("batch_size", 1),
    ("mode", "prefill"),
  ):
    with pytest.raises(ValueError, match="request"):
      profile_check(model, base, g, dict(request, **{key: value}))
  assert profile_check(*pair) == result


@pytest.mark.parametrize(
  "fault", ["batch", "alias", "active", "repeat", "bytes", "port", "precision"]
)
def test_profile_rejects_substitutions(pair, fault):
  from request_profiles import profile_check

  model, base, g, request = pair
  altered = deepcopy(g)
  if fault == "batch":
    altered.summary.full_flops //= 2
  if fault == "alias":
    next(w for w in altered.weights if w.tied_aliases).tied_aliases.clear()
  if fault == "active":
    altered.summary.active_param_count_incl_embedding += 1
  if fault == "repeat":
    next(n for n in altered.nodes if n.flops and n.repeat_count == 3).repeat_count *= 3
  if fault == "bytes":
    altered.summary.kv_cache.total_bytes_per_token *= 2
  if fault == "port":
    altered.outputs[1].shape[-2] -= 1
  if fault == "precision":
    altered.outputs[1].dtype = "float16"
  with pytest.raises(ValueError):
    profile_check(model, base, altered, request)


def test_mixed_window_requests_count_only_retained_elements():
  from request_profiles import request_profiles
  from test_cache_profiles import tiny

  cfg = dict(
    tiny("qwen2"),
    use_sliding_window=True,
    sliding_window=16,
    max_position_embeddings=32,
    layer_types=["sliding_attention", "full_attention"],
  )
  base = trace_model(cfg, mode="decode", cache_len=13, enrich=False)
  checks = request_profiles(cfg, full_model(cfg).eval(), [base])["checks"]
  assert set(checks) == {"decode/7", "decode/16"}
  assert all(v["status"] == "verified" for v in checks.values()), checks
  # Batch two, K and V, two heads, width eight, BF16. One layer clips at 15.
  assert checks["decode/7"]["retained_bytes"] == [128 * 14, 128 * 16]
  assert checks["decode/16"]["retained_bytes"] == [128 * 31, 128 * 32]


def test_mixed_state_precision_is_per_plane():
  from recurrent_numerics import tiny_config
  from request_profiles import request_profiles

  cfg = tiny_config("mamba").to_dict()
  cfg["architectures"] = ["MambaForCausalLM"]
  base = trace_model(cfg, mode="decode", cache_len=13, enrich=False)
  check = request_profiles(cfg, full_model(cfg).eval(), [base])["checks"]["decode/7"]
  assert check["status"] == "verified", check
  # Two rows, two original layers. Convolution in BF16 and recurrent state in FP32.
  assert check["retained_bytes"] == [2 * 2 * 64 * (4 * 2 + 8 * 4)] * 2
