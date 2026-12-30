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


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("blocks", [["recurrent", "attention"], ["recurrent"], ["attention"]])
def test_gemma_cache_owners(blocks, fold, monkeypatch):
  from generative_cohort import check_cache_step
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = blocks
  cfg.lru_width, cfg.conv1d_width, cfg.attention_window_size = 48, 2, 6
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(
    cfg,
    mode="decode",
    batch_size=2,
    cache_len=8 if fold else 3,
    fold_layers=fold,
    dtype="bfloat16",
    enrich=False,
  )
  recurrent = cfg.layer_types.count("linear_attention")
  clean = check_cache_step(model, graph)
  assert clean == {
    "layers": 4,
    "fixed_state_bytes": recurrent * 48 * (2 + 4),
    "total_bytes_per_token": (4 - recurrent) * 2 * 64 * 2,
  }
  if recurrent:
    last = 2 if "attention" in blocks else 3
    block = model.model.layers[last].temporal_block
    assert block.conv1d_state is block.rg_lru.recurrent_states is None
    native = type(block).forward
    for fault in ("stale", "missing"):

      def drop(self, x, *args, kind=fault, **kwargs):
        before = self.conv1d_state
        output = native(self, x, *args, **kwargs)
        if x.size(1) == 1:
          if kind == "missing":
            self.rg_lru.recurrent_states = None
          else:
            self.conv1d_state = before
        return output

      with monkeypatch.context() as change:
        change.setattr(type(block), "forward", drop)
        with pytest.raises(ValueError, match="missing RecurrentGemma history|stale RecurrentGemma"):
          check_cache_step(model, graph)
  with monkeypatch.context() as change:
    change.setattr(graph.summary.kv_cache, "fixed_state_bytes", clean["fixed_state_bytes"] + 1)
    with pytest.raises(ValueError, match="fixed_state_bytes"):
      check_cache_step(model, graph)
  assert check_cache_step(model, graph) == clean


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


@pytest.mark.parametrize("cutoff", [0, 1, 2, 5])
def test_cutoff_selects_original_layers_even_with_an_unchanged_window(cutoff):
  raw = dict(tiny("qwen2"), use_sliding_window=True, max_window_layers=cutoff, sliding_window=8)
  model = full_model(raw).eval()
  schedule = ["full_attention" if i < cutoff else "sliding_attention" for i in range(2)]
  clean = cache_settings(raw, model, schedule)
  window = clean["sliding_window"]
  assert window["status"] == "verified"
  assert window["observed"] == [None if i < cutoff else 8 for i in range(2)]
  assert clean["selectors"]["max_window_layers"]["scope"] == "inference"
  assert clean["selectors"]["max_window_layers"]["status"] == "verified"
  changed = cache_settings(dict(raw, max_window_layers=cutoff + 1), model, schedule)
  assert changed["selectors"]["max_window_layers"]["status"] == "mismatch"
  assert changed["sliding_window"]["status"] == "mismatch"
  with pytest.raises(ValueError, match="max_window_layers"):
    cache_settings(dict(raw, max_window_layers=True), model, schedule)
  assert cache_settings(raw, model, schedule) == clean


def test_explicit_mask_overrides_cutoff_and_disabled_window_can_be_retained():
  kinds = ["sliding_attention", "full_attention"]
  raw = dict(tiny("qwen2"), use_sliding_window=True, max_window_layers=1, layer_types=kinds)
  model = full_model(raw).eval()
  result = cache_settings(raw, model, kinds)
  assert result["selectors"]["max_window_layers"]["scope"] == "overridden"
  assert result["sliding_window"]["observed"] == [131072, None]
  raw = dict(tiny("smollm3"), sliding_window=32, max_window_layers=1)
  model = full_model(raw).eval()
  result = cache_settings(raw, model, ["full_attention"] * 2)
  assert result["sliding_window"]["status"] == "verified"
  assert result["sliding_window"]["effective"] == 32
  assert result["sliding_window"]["observed"] == [None, None]
  assert result["selectors"]["max_window_layers"]["scope"] == "stored_only"


def test_inactive_window_still_needs_typed_input_and_observed_cache():
  raw = dict(tiny("qwen2"), max_window_layers=3)
  model = full_model(raw).eval()
  schedule = ["full_attention"] * 2
  result = cache_settings(raw, model, schedule)
  assert result["selectors"]["max_window_layers"]["scope"] == "inactive"
  assert result["selectors"]["use_sliding_window"]["scope"] == "inference"
  changed = cache_settings(dict(raw, max_window_layers=2), model, schedule)
  assert changed["selectors"]["max_window_layers"]["status"] == "mismatch"
  assert changed["sliding_window"]["status"] == "verified"
  assert changed["selectors"]["use_sliding_window"] == result["selectors"]["use_sliding_window"]
  assert cache_settings(raw, model, schedule) == result


def test_stale_full_layers_cannot_hide_a_uniform_window():
  import torch
  from transformers import DynamicCache, MistralConfig

  config = MistralConfig(num_hidden_layers=2, sliding_window=32)
  cache = DynamicCache(config=MistralConfig(num_hidden_layers=2, sliding_window=None))
  for i in range(2):
    keys = torch.zeros(1, 2, 13, 8)
    cache.update(keys, keys, i)
  row = window_observation(config.to_dict(), config, ["full_attention"] * 2, cache)
  assert row["status"] == "mismatch"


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
    assert result["selectors"]["use_sliding_window"]["status"] == "unknown"
  finally:
    handle.remove()
  assert cache_settings(raw, model, ["full_attention"] * 2)["use_cache"]["status"] == "verified"


@pytest.mark.parametrize("mixed", [True, False])
def test_logical_cache_retention_at_window_boundary(mixed):
  from cache_profiles import window_growth

  schedule = ["sliding_attention", "full_attention" if mixed else "sliding_attention"]
  raw = dict(
    tiny("qwen2"),
    use_sliding_window=True,
    sliding_window=16,
    max_position_embeddings=32,
    layer_types=schedule,
  )
  model = full_model(raw).eval()
  report = window_growth(raw, model, schedule)
  assert report["boundary"] == "verified"
  assert [p["cache_len"] for p in report["profiles"]] == [13, 14, 15, 16, 17]
  # Two heads * 8 channels * K and V * 4 bytes per element.
  assert [p["growth_bytes"] for p in report["profiles"]] == [256, 256] + [128 if mixed else 0] * 3
  for sample in report["profiles"]:
    assert sample["after"][0] == min(sample["cache_len"] + 1, 15) * 128
    assert sample["growth_bytes"] == sum(sample["after"]) - sum(sample["before"])

  def evict_early(module, args, output):
    if output.logits.shape[1] == 1 and output.cache.layers[0].get_seq_length() == 16:
      layer = output.cache.layers[0]
      layer.keys = layer.keys[:, :, 1:, :]
    return output

  handle = model.register_forward_hook(evict_early)
  try:
    with pytest.raises(ValueError, match="length 16, layer 0"):
      window_growth(raw, model, schedule)
  finally:
    handle.remove()
  if mixed:
    with pytest.raises(ValueError, match="layer 0"):
      window_growth(raw, model, schedule[::-1])
  assert window_growth(raw, model, schedule) == report


def test_window_beyond_context_never_earns_saturation_credit():
  from cache_profiles import window_growth

  raw = dict(
    tiny("qwen2"),
    use_sliding_window=True,
    sliding_window=64,
    max_position_embeddings=32,
    max_window_layers=0,
  )
  model = full_model(raw).eval()
  report = window_growth(raw, model, ["sliding_attention"] * 2)
  assert report["boundary"] == "untested"
  assert report["outside_limit"] == [62, 63, 64, 65]
  assert [p["cache_len"] for p in report["profiles"]] == [13, 30, 31]
  assert all(p["growth_bytes"] == 256 for p in report["profiles"])
