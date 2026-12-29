import pytest
from cache_profiles import cache_settings, window_observation

from llm_dag_tracer.causal_inventory import full_model


def tiny(family):
  return {
    "model_type": family,
    "architectures": ["SmolLM3ForCausalLM" if family == "smollm3" else "Qwen2ForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "use_cache": family != "smollm3",
    "use_sliding_window": False,
    "sliding_window": None if family == "smollm3" else 131072,
  }


def test_cache_default_and_both_overrides_use_the_same_mask():
  raw = tiny("smollm3")
  model = full_model(raw).eval()
  result = cache_settings(raw, model, ["full_attention"] * 2)
  cache = result["use_cache"]
  assert cache["default"] is True and cache["declared"] is cache["effective"] is False
  assert cache["status"] == "verified"
  assert [x["override"] for x in cache["requests"]] == [None, False, True]
  assert [x["observed"] for x in cache["requests"]] == [False, False, True]
  assert cache["mask"] == [1, 1, 13, 13]
  assert result["sliding_window"]["behavior"] == "no_window"
  assert len(result["mask_controls"]) == 6
  for check in result["mask_controls"]:
    if check["status"] == "unsupported":
      assert "item()" in check["reason"] and check["observed"] is None
  model.config.use_cache = True
  assert cache_settings(raw, model, ["full_attention"] * 2)["use_cache"]["status"] == "mismatch"
  model.config.use_cache = False
  assert cache_settings(raw, model, ["full_attention"] * 2) == result


@pytest.mark.parametrize("active", [False, True])
def test_disabled_window_needs_observed_layers(active):
  raw = dict(tiny("qwen2"), use_sliding_window=active, max_window_layers=0)
  model = full_model(raw).eval()
  schedule = ["sliding_attention" if active else "full_attention"] * 2
  result = cache_settings(raw, model, schedule)
  window = result["sliding_window"]
  assert window["status"] == "verified" and window["declared"] == 131072
  assert window["default"] == 4096 and window["effective"] == (131072 if active else None)
  assert window["behavior"] == ("active" if active else "disabled")
  assert window["observed"] == [window["effective"]] * 2
  assert window_observation(raw, model.config, schedule, None)["status"] == "unknown"
  assert window["request"] == {"use_cache": True}
  for change in ({"sliding_window": True}, {"use_sliding_window": 0}):
    with pytest.raises(ValueError, match="sliding_window"):
      cache_settings(dict(raw, **change), model, schedule)
  model.config.use_sliding_window = not active
  assert cache_settings(raw, model, schedule)["sliding_window"]["status"] == "mismatch"
  model.config.use_sliding_window = active
  wrong = ["full_attention" if active else "sliding_attention", schedule[1]]
  assert cache_settings(raw, model, wrong)["sliding_window"]["status"] == "mismatch"
  assert cache_settings(raw, model, schedule) == result


def test_missing_cache_output_cannot_prove_a_disabled_request():
  raw = tiny("qwen2")
  model = full_model(raw).eval()

  def remove_cache(module, args, output):
    del output.cache
    return output

  handle = model.register_forward_hook(remove_cache)
  try:
    result = cache_settings(raw, model, ["full_attention"] * 2)
    assert result["use_cache"]["status"] == "unknown"
    assert result["sliding_window"]["status"] == "unknown"
  finally:
    handle.remove()
  assert cache_settings(raw, model, ["full_attention"] * 2)["use_cache"]["status"] == "verified"
