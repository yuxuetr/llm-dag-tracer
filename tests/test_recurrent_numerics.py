"""Independent numerical controls on tiny CPU models. No checkpoint access."""

import pytest
import torch


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("length", [1, 3, 4, 5])
def test_selective_mixer(family, length):
  from recurrent_numerics import check_mixer

  errors = check_mixer(family, length)
  assert len(errors) == 9
  assert all(0 <= e < 1e-5 for e in errors.values())


def test_skip_omission_can_pass_full_vs_cached(monkeypatch):
  from recurrent_numerics import check_mixer, tiny_model
  from transformers.models.mamba import modeling_mamba as impl

  scan = impl.mamba_scan_forward

  def no_skip(module, *args, **kwargs):
    saved = module.D.clone()
    try:
      module.D.zero_()
      return scan(module, *args, **kwargs)
    finally:
      module.D.copy_(saved)

  with torch.no_grad(), torch.random.fork_rng(devices=[]):
    torch.manual_seed(603)
    model = tiny_model("mamba")
    ids = torch.randint(1, 128, (2, 6))
    clean = model(ids, use_cache=True)
    monkeypatch.setattr(impl, "mamba_scan_forward", no_skip)
    full = model(ids, use_cache=True)
    prefix = model(ids[:, :-1], use_cache=True)
    step = model(ids[:, -1:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(step.logits, full.logits[:, -1:])
    assert (clean.logits - full.logits).abs().max() > 0.01
    for i in range(2):
      torch.testing.assert_close(full.cache.get_conv_state(i), step.cache.get_conv_state(i))
      torch.testing.assert_close(
        full.cache.get_recurrent_state(i), step.cache.get_recurrent_state(i)
      )
    with pytest.raises(ValueError, match="mamba.*prefill.*output"):
      check_mixer("mamba", 5)


@pytest.mark.parametrize("change", ["missing", "broadcast", "nonfinite", "value"])
def test_invalid_measurement(change):
  from recurrent_numerics import compare

  original = torch.ones(2, 1)
  changed = {
    "missing": None,
    "broadcast": original[0],
    "nonfinite": original * torch.inf,
    "value": -original,
  }[change]
  with pytest.raises(ValueError, match="decode.2.state"):
    compare("decode.2.state", changed, original.double())


@pytest.mark.parametrize("length", [1, 4, 9])
def test_zamba_interleaved_heads(length):
  from recurrent_numerics import check_mixer

  errors = check_mixer("zamba", length)
  assert len(errors) == 9 and max(errors.values()) < 1e-5


def test_zamba_decode_cannot_swap_head_projections(monkeypatch):
  from recurrent_numerics import check_mixer
  from transformers.models.zamba.modeling_zamba import ZambaMambaMixer

  forward = ZambaMambaMixer.forward

  def other_head(m, hidden, **kwargs):
    if hidden.size(1) == 1:
      m.x_proj_weight.copy_(m.x_proj_weight.flip(0))
    return forward(m, hidden, **kwargs)

  monkeypatch.setattr(ZambaMambaMixer, "forward", other_head)
  with pytest.raises(ValueError, match=r"zamba.5.decode.1.state"):
    check_mixer("zamba", 5)
