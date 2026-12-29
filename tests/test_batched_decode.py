import pytest
import torch
from batched_decode import continuation, expected_slots

from llm_dag_tracer.causal_inventory import full_model


@pytest.fixture
def dense():
  config = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "vocab_size": 128,
  }
  ports = [
    {"name": f"past_{kind}_0", "shape": [1, 2, 13, 8], "dtype": "float32"}
    for kind in ("key", "value")
  ]
  outputs = [dict(p, name=p["name"].replace("past", "present"), shape=[1, 2, 14, 8]) for p in ports]
  return full_model(config).eval(), {
    "slots": expected_slots([0, 0], ports, outputs),
    "fixed": 0,
    "slope": 256,
    "logits_dtype": "float32",
    "vocab": 128,
    "depth": 2,
  }


def test_multiple_decode_handoffs(dense):
  model, plan = dense
  for batch in (1, 2, 3):
    for history in (7, 13):
      run = continuation(model, plan, batch, history)
      assert run["status"] == "verified" and len(run["steps"]) == 3
      for j, step in enumerate(run["steps"]):
        assert step["logits"] == [batch, 1 if j else history, 128]
        assert step["bytes"] == batch * (history + j) * 256
        assert step["position"] == history + j


@pytest.mark.parametrize("fault", ["stale", "drop", "dtype"])
def test_second_decode_rejects_stale_or_missing_state(dense, fault):
  from copy import deepcopy

  model, plan = dense
  clean = continuation(model, plan, 2, 7)
  inputs = []

  def interfere(module, args, kwargs):
    if "cache" not in kwargs:
      return
    if not inputs:
      inputs.append(deepcopy(kwargs["cache"]))
      return
    if fault == "stale":
      kwargs["cache"] = inputs[0]
    elif fault == "drop":
      kwargs.pop("cache")
    return args, kwargs

  def corrupt(module, args, result):
    if fault == "dtype" and result.cache.get_seq_length() == 9:
      result.cache.layers[1].keys = result.cache.layers[1].keys.to(torch.float16)

  with (
    model.register_forward_pre_hook(interfere, with_kwargs=True),
    model.register_forward_hook(corrupt),
  ):
    changed = continuation(model, plan, 2, 7)
  assert changed["status"] == "mismatch"
  assert changed["steps"][:2] == clean["steps"][:2]
  assert changed["steps"][2]["errors"]
  assert continuation(model, plan, 2, 7) == clean


def test_cache_owner_and_growth_are_bound():
  key = {"name": "past_key_0", "shape": [1, 2, 13, 8], "dtype": "float32"}
  output = dict(key, name="present_key_0", shape=[1, 2, 14, 8])
  for owners, inputs, outputs in (
    ([1], [key], [output]),
    ([0], [key, key], [output]),
    ([0], [key], []),
    ([0], [key], [dict(output, shape=[1, 2, 13, 8])]),
  ):
    with pytest.raises(ValueError):
      expected_slots(owners, inputs, outputs)


@pytest.mark.parametrize("position", [None, True, 8.0, 7])
def test_invalid_owner_counter_cannot_pass(dense, position):
  model, plan = dense

  def corrupt(module, args, output):
    layer = output.cache.layers[1]
    if layer.get_seq_length() == 8:
      layer.get_seq_length = lambda: position

  with model.register_forward_hook(corrupt):
    result = continuation(model, plan, 2, 7)
  assert result["status"] == "mismatch"
  assert result["steps"][1]["errors"] == ["position_1"]
  assert continuation(model, plan, 2, 7)["status"] == "verified"


def test_meta_counter_without_value_stays_partial():
  from recurrent_numerics import tiny_config

  cfg = tiny_config("mamba").to_dict()
  cfg["architectures"] = ["MambaForCausalLM"]
  model = full_model(cfg).eval()
  plan = {
    "slots": {
      f"{name}_{i}": ([1, 64, n], "float32", False)
      for i in range(2)
      for name, n in (("conv", 4), ("recurrent", 8))
    },
    "fixed": 2 * 64 * (4 + 8) * 4,
    "slope": 0,
    "depth": 2,
    "logits_dtype": "float32",
    "vocab": 128,
  }
  result = continuation(model, plan, 3, 7)
  assert result["status"] == "partial"
  assert len(result["steps"]) == 3
  for step in result["steps"]:
    assert step["position"] is None and step["meta_counters"] == [0, 1]
    assert not step["errors"] and step["bytes"] == 3 * plan["fixed"]


@pytest.mark.parametrize("history", [7, 13])
@torch.no_grad()
def test_padded_cpu_continuations_match_isolated_prefixes(history):
  from itertools import permutations

  from transformers import Qwen2Config, Qwen2ForCausalLM

  cfg = Qwen2Config(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    pad_token_id=0,
  )
  cfg._attn_implementation = "eager"
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(763)
    model = Qwen2ForCausalLM(cfg).eval()
  ids = torch.arange(1, 3 * (history + 2) + 1).reshape(3, -1)
  ids[1, :1] = 0
  ids[2, :2] = 0
  for order in permutations(range(3)):
    batch = ids[list(order)]
    cache = None
    for step in range(3):
      end = history + step
      start = end - 1 if step else 0
      mask = batch[:, :end].ne(0).long()
      pos = (mask.cumsum(1) - 1).clamp_min(0)
      result = model(
        input_ids=batch[:, start:end],
        cache=cache,
        use_cache=True,
        attention_mask=mask,
        position_ids=pos[:, start:],
      )
      cache = result.cache
      assert cache is not None and cache.get_seq_length() == end
      for i, pad in enumerate(order):
        full = model(input_ids=batch[i : i + 1, pad:end], use_cache=True)
        torch.testing.assert_close(result.logits[i, -1], full.logits[0, -1], atol=2e-6, rtol=2e-5)
        for layer, ref in zip(cache.layers, full.cache.layers, strict=True):
          for key in ("keys", "values"):
            torch.testing.assert_close(
              getattr(layer, key)[i, :, pad:], getattr(ref, key)[0], atol=2e-6, rtol=2e-5
            )
