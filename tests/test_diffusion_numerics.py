"""Single-change controls for synthetic Diffusers denoising computations."""

import pytest
import torch

pytest.importorskip("diffusers")


@pytest.mark.parametrize("width,masked", [(8, False), (12, False), (12, True)])
def test_pixart(width, masked):
  from diffusion_numerics import measure

  row = measure(width, masked=masked)
  assert row["status"] == "verified", row
  assert row["sample_shape"] == [2, 8, 8, width]
  errors = row["max_absolute_errors"]
  assert len(errors) == 14
  assert max(errors.values()) < 1e-5
  assert {"block.0.self", "block.1.cross", "sample"} <= errors.keys()


@pytest.mark.parametrize(
  "fault,field",
  [
    ("patch", "patches"),
    ("time", "time"),
    ("gate", "modulation"),
    ("caption", "caption"),
    ("self", "block.0.self"),
    ("cross", "block.1.cross"),
    ("unmask", "block.0.cross"),
    ("ff", "block.1.ff"),
    ("residual", "block.0.output"),
    ("unpack", "sample"),
    ("invisible", None),
  ],
)
def test_conditioning_changes(monkeypatch, fault, field):
  import diffusion_numerics as d

  model, inputs = d.fixture(12, masked=True)
  first, second = model.transformer_blocks

  def swap(module, args, output):
    return output.flip(0)

  if fault == "patch":
    model.pos_embed.register_forward_hook(lambda module, args, y: y.roll(1, 1))
  elif fault == "time":
    model.adaln_single.register_forward_pre_hook(lambda module, args: (args[0].flip(0), *args[1:]))
  elif fault == "gate":
    model.adaln_single.register_forward_hook(lambda module, args, y: (y[0].roll(32, -1), y[1]))
  elif fault == "caption":
    model.caption_projection.register_forward_hook(swap)
  elif fault == "self":
    first.attn1.to_v.register_forward_hook(swap)
  elif fault in ("cross", "unmask", "invisible"):

    def change(module, args, kwargs):
      context = kwargs["encoder_hidden_states"]
      if fault == "cross":
        kwargs["encoder_hidden_states"] = context.flip(0)
      elif fault == "unmask":
        kwargs["attention_mask"] = None
      else:
        valid = inputs["encoder_attention_mask"].bool()
        kwargs["encoder_hidden_states"] = torch.where(valid[:, :, None], context, -context)

    layer = second if fault == "cross" else first
    layer.attn2.register_forward_pre_hook(change, with_kwargs=True)
  elif fault == "ff":
    second.ff.register_forward_hook(swap)
  elif fault == "residual":
    first.register_forward_hook(lambda module, args, y: y - args[0])
  else:

    def transpose(module, args, result):
      result.sample = result.sample.flip(-1)

    model.register_forward_hook(transpose)

  monkeypatch.setattr(d, "fixture", lambda *args, **kwargs: (model, inputs))
  row = d.measure(12, masked=True)
  if field is None:
    assert row["status"] == "verified"
  else:
    assert row["status"] == "conflict"
    assert row["reason"].startswith(field + ":")


def test_missing_cross_attention(monkeypatch):
  import diffusion_numerics as d

  model, inputs = d.fixture(12, masked=False)
  attn = model.get_submodule("transformer_blocks.0.attn2")
  monkeypatch.setattr(attn, "_call_impl", attn.forward)
  monkeypatch.setattr(d, "fixture", lambda *args, **kwargs: (model, inputs))
  row = d.measure(12)
  assert row["status"] == "unknown"
  assert "block.0.cross: missing" in row["reason"]


def test_missing_denoiser_layer(monkeypatch):
  import diffusion_numerics as d

  model, inputs = d.fixture(8, masked=False)
  model.transformer_blocks = model.transformer_blocks[:1]
  monkeypatch.setattr(d, "fixture", lambda *args, **kwargs: (model, inputs))
  row = d.measure(8)
  assert row["status"] == "conflict"
  assert "depth" in row["reason"]


@pytest.mark.parametrize("width", [8, 12])
def test_exported_pixart(width):
  from diffusion_numerics import measure

  row = measure(width, exported=True)
  assert row["status"] == "verified", row
  assert row["sample_shape"] == [2, 8, 8, width]
  assert set(row["max_absolute_errors"]) == {"sample"}
  assert row["max_absolute_errors"]["sample"] < 1e-5


def test_export_uses_live_timestep(monkeypatch):
  import diffusion_numerics as d

  replay = d.replay_program

  def crossed(prepared, inputs, *args, **kwargs):
    return replay(prepared, dict(inputs, timestep=inputs["timestep"].flip(0)), *args, **kwargs)

  monkeypatch.setattr(d, "replay_program", crossed)
  row = d.measure(12, exported=True)
  assert row["status"] == "conflict"
  assert row["reason"].startswith("sample:")


@pytest.mark.parametrize("fault", ["input", "output"])
def test_diffusion_port_names(monkeypatch, fault):
  import diffusion_numerics as d

  prepare = d.prepare_diffusers_config_dict

  def renamed(*args, **kwargs):
    prepared = prepare(*args, **kwargs)
    port = prepared.input_names if fault == "input" else prepared.output_names
    port[0] = "other"
    return prepared

  monkeypatch.setattr(d, "prepare_diffusers_config_dict", renamed)
  row = d.measure(8, exported=True)
  assert row["status"] == "conflict"
  assert fault in row["reason"]


def test_masked_export_is_unavailable():
  from diffusion_numerics import measure

  row = measure(12, masked=True, exported=True)
  assert row["status"] == "unknown"
  assert "mask" in row["reason"]


def test_token_replay_requires_vocabulary():
  from types import SimpleNamespace

  from recurrent_numerics import replay_program

  ids = torch.tensor([[1, 2]])
  prepared = SimpleNamespace(input_names=["input_ids"], example_inputs=(ids,))
  with pytest.raises(ValueError, match="vocabulary"):
    replay_program(prepared, {"input_ids": ids}, "prefill")
