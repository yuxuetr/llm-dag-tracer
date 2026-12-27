"""Positive and single-change controls for offline decoder numerics."""

import pytest
import torch
from recurrent_numerics import NumericalConflict


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("prefix", [1, 6, 17])
def test_dense_decoder(family, prefix):
  from attention_numerics import check_decoder

  errors = check_decoder(family, prefix)
  assert set(errors) == {
    f"{stage}.{name}"
    for stage in ("prefill", "decode.1", "decode.2")
    for name in (
      "key_0",
      "value_0",
      "probabilities_0",
      "key_1",
      "value_1",
      "probabilities_1",
      "logits",
    )
  }
  assert max(errors.values()) < 1e-5


def test_shared_attention_scale_evades_prefix_check(monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture("qwen3", 6)
  model.model.layers[0].self_attn.scaling *= 2
  with torch.no_grad():
    whole = model(ids[:, :7], use_cache=True)
    first = model(ids[:, :6], use_cache=True)
    step = model(ids[:, 6:7], cache=first.cache, use_cache=True)
    torch.testing.assert_close(step.logits, whole.logits[:, -1:], atol=2e-6, rtol=2e-5)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(NumericalConflict, match="prefill.probabilities_0"):
    a.check_decoder("qwen3", 6)


def test_wrong_group_mapping(monkeypatch):
  from attention_numerics import check_decoder
  from transformers.models.llama import modeling_llama

  monkeypatch.setattr(modeling_llama, "repeat_kv", lambda x, n: x.repeat(1, n, 1, 1))
  with pytest.raises(NumericalConflict, match="prefill.probabilities_0"):
    check_decoder("llama", 6)


def test_missing_probabilities_are_unavailable(monkeypatch):
  import attention_numerics as a

  model, ids = a.fixture("qwen3", 6)

  def omit(module, args, result):
    result.attentions = None

  model.register_forward_hook(omit)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(ValueError, match="prefill.probabilities_0: missing") as info:
    a.check_decoder("qwen3", 6)
  assert not isinstance(info.value, NumericalConflict)


@pytest.mark.parametrize("prefix", [3, 4, 5, 9, 17])
def test_mixed_window(prefix):
  from attention_numerics import check_decoder

  errors = check_decoder("qwen3_window", prefix)
  assert len(errors) == 21
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize(
  "fault,field",
  [
    ("mask", "prefill.probabilities_0"),
    ("positions", "decode.1.key_0"),
    ("eviction", "decode.1.value_0"),
    ("window", "prefill.probabilities_0"),
  ],
)
def test_mixed_window_detects_one_change(monkeypatch, fault, field):
  import attention_numerics as a

  model, ids = a.fixture("qwen3_window", 9)

  def change(module, args, kwargs):
    if fault == "mask":
      kwargs["attention_mask"] = torch.ones_like(kwargs["attention_mask"])
    if fault == "positions" and kwargs["cache"] is not None:
      kwargs["position_ids"] = kwargs["position_ids"].flip(0)

  def observe(module, args, result):
    if fault == "eviction" and result.logits.size(1) == 1:
      layer = result.cache.layers[0]
      layer.values = layer.values.roll(1, 2)

  if fault == "window":

    def change_mask(module, args, kwargs):
      mask = kwargs["attention_mask"].clone()
      mask[..., -1, -5] = 0
      kwargs["attention_mask"] = mask

    model.model.layers[0].self_attn.register_forward_pre_hook(change_mask, with_kwargs=True)
  model.register_forward_pre_hook(change, with_kwargs=True)
  model.register_forward_hook(observe)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(NumericalConflict, match=field):
    a.check_decoder("qwen3_window", 9)


@pytest.mark.parametrize("case", ["mla_direct", "mla_direct_pairs", "mla_rank", "mla_rank_pairs"])
@pytest.mark.parametrize("prefix", [1, 7, 17])
def test_mla_cache_and_expansion(case, prefix):
  from attention_numerics import check_decoder

  errors = check_decoder(case, prefix)
  assert len(errors) == 33
  assert max(errors.values()) < 1e-5
  for stage in ("prefill", "decode.1", "decode.2"):
    for field in ("kv_latent", "k_rope", "expanded_key", "expanded_value", "probabilities"):
      assert all(f"{stage}.{field}_{i}" in errors for i in (0, 1))


@pytest.mark.parametrize(
  "fault,field",
  [
    ("layout", "k_rope"),
    ("query", "probabilities"),
    ("latent", "kv_latent"),
    ("expansion", "expanded_value"),
  ],
)
def test_mla_single_change(monkeypatch, fault, field):
  import attention_numerics as a
  from transformers.models.deepseek_v3 import modeling_deepseek_v3 as impl

  model, ids = a.fixture("mla_rank_pairs", 7)
  attn = model.model.layers[0].self_attn
  if fault == "layout":
    monkeypatch.setattr(impl, "apply_rotary_pos_emb_interleave", impl.apply_rotary_pos_emb)
  elif fault == "query":
    attn.q_b_proj.register_forward_hook(lambda m, args, y: y.roll(1, -1))
  elif fault == "latent":
    attn.kv_a_layernorm.register_forward_hook(lambda m, args, y: y.flip(-1))
  else:
    expand = impl.DeepseekV3Attention.expand_kv

    def swap(self, *args, **kwargs):
      k, v = expand(self, *args, **kwargs)
      return k, v.flip(1)

    monkeypatch.setattr(impl.DeepseekV3Attention, "expand_kv", swap)
  monkeypatch.setattr(a, "fixture", lambda *_: (model, ids))
  with pytest.raises(NumericalConflict, match=f"prefill.{field}_0"):
    a.check_decoder("mla_rank_pairs", 7)
