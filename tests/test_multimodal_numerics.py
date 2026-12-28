"""Synthetic controls at the Qwen2.5-VL vision to language boundary."""

import pytest
import transformers


def test_mixed_media_numerics():
  from multimodal_numerics import measure

  result = measure((0.25, 0.25))
  assert result["status"] == "verified"
  assert result["next_positions"] == [12, 12]
  assert len(result["max_absolute_errors"]) == 35
  assert max(result["max_absolute_errors"].values()) < 1e-5


def test_video_timing_effect():
  from multimodal_numerics import measure

  result = measure((0.5, 1.25))
  assert result["expected_next_positions"] == [13, 16]
  if transformers.__version__ == "5.26.0":
    assert result["status"] == "conflict"
    assert result["next_positions"] == [12, 12]
    for stage in ("prefill", "decode.1", "decode.2"):
      for name in ("positions", "key", "logits"):
        assert f"{stage}.{name}" in result["conflicts"]
      assert f"{stage}.value" not in result["conflicts"]
    assert result["max_absolute_errors"]["decode.1.logits"] > 1e-5
  else:
    assert result["status"] == "verified"
    assert result["next_positions"] == [13, 16]


@pytest.mark.parametrize(
  "fault,field",
  [
    ("project", "image"),
    ("frames", "video"),
    ("scatter", "prefill.embeddings"),
    ("rotary", "prefill.key"),
    ("decode", "decode.1.positions"),
  ],
)
def test_media_single_change(monkeypatch, fault, field):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  parent = model.model
  if fault == "project":
    parent.visual.merger.mlp[1].register_forward_hook(lambda module, args, y: args[0])
  elif fault == "frames":

    def swap(module, args, result):
      if result.size(0) == 8:
        return result.roll(2, 0)

    parent.visual.merger.register_forward_hook(swap)
  elif fault == "scatter":

    def change(module, args, kwargs):
      if kwargs["inputs_embeds"].size(1) > 1:
        kwargs["inputs_embeds"] = kwargs["inputs_embeds"].flip(0)

    parent.language_model.register_forward_pre_hook(change, with_kwargs=True)
  elif fault == "rotary":
    parent.language_model.rotary_emb.register_forward_hook(lambda module, args, y: (y[0], -y[1]))
  else:

    def shift(module, args, kwargs):
      if kwargs["inputs_embeds"].size(1) == 1:
        kwargs["position_ids"] = kwargs["position_ids"] + 1

    parent.language_model.register_forward_pre_hook(shift, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "conflict"
  assert field in result["conflicts"]


def test_missing_video_is_unknown(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()

  def omit(module, args, result):
    result.video_outputs = None

  model.register_forward_hook(omit)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "unknown"
  assert "video" in result["reason"]


def test_missing_positions_are_unknown(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()

  def clear(module, args, kwargs):
    kwargs["position_ids"] = None

  model.model.language_model.register_forward_pre_hook(clear, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "unknown"
  assert "position" in result["reason"]


def test_only_correcting_video_positions_restores_numerics(monkeypatch):
  """Diagnostic replay only. The report always measures unmodified Transformers."""
  import multimodal_numerics as m

  seconds = (0.5, 1.25)
  model, inputs = m.fixture()
  expected = m.coordinates(seconds)

  def supply_positions(module, args, kwargs):
    cache = kwargs.get("cache")
    start = 0 if cache is None else cache.get_seq_length()
    length = kwargs["inputs_embeds"].size(1)
    kwargs["position_ids"] = expected[:, :, start : start + length]

  model.model.language_model.register_forward_pre_hook(supply_positions, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure(seconds)
  assert result["status"] == "verified"
  assert result["next_positions"] == [13, 16]
  assert max(result["max_absolute_errors"].values()) < 1e-5


@pytest.mark.parametrize(
  "fault,field",
  [
    ("channel", "patches"),
    ("patch", "patches"),
    ("packing", "block.0.input"),
    ("window", "block.0.cuts"),
    ("axes", "block.0.cos"),
    ("direction", "block.0.sin"),
  ],
)
def test_image_encoder_inputs(monkeypatch, fault, field):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  tower = model.model.visual

  def change(module, args, kwargs):
    if args[0].size(0) != 48:
      return
    if fault == "channel":
      return (args[0].flip(1),), kwargs
    if fault == "packing":
      return (args[0].roll(4, 0),), kwargs
    if fault == "window":
      kwargs["cu_seqlens"] = kwargs["cu_seqlens"][[0, 2, 3, 4]]
    elif fault in ("axes", "direction"):
      cos, sin = kwargs["position_embeddings"]
      kwargs["position_embeddings"] = (cos.roll(2, -1), sin) if fault == "axes" else (cos, -sin)

  if fault == "patch":
    tower.patch_embed.register_forward_hook(
      lambda module, args, y: y.roll(1, 0) if len(y) == 48 else y
    )
  else:
    target = {"channel": tower.patch_embed.proj, "packing": tower.blocks[0]}
    target.get(fault, tower.blocks[0].attn).register_forward_pre_hook(change, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "conflict"
  assert result["conflicts"][0] == f"image.{field}"
  assert not any(name.startswith("video") for name in result["conflicts"])


def test_missing_patch_capture(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  # Bypass the hook while keeping the actual projection and all downstream outputs.
  patch = type(model.model.visual.patch_embed)
  monkeypatch.setattr(patch, "__call__", patch.forward)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "unknown"
  assert "image.patches" in result["reason"]


@pytest.mark.parametrize(
  "fault,field",
  [
    ("qkv", "qkv"),
    ("scale", "attention"),
    ("shift", "attention"),
    ("gate", "mlp"),
    ("residual", "output"),
  ],
)
def test_visual_block_propagation(monkeypatch, fault, field):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionBlock

  block = model.model.visual.blocks[0]
  assert isinstance(block, Qwen2_5_VLVisionBlock)
  if fault == "scale":
    block.attn.scaling *= 2
  elif fault == "qkv":
    block.attn.qkv.register_forward_hook(lambda module, args, y: y.roll(32, -1))
  elif fault == "shift":
    block.attn.register_forward_hook(lambda module, args, y: y.roll(1, 0))
  elif fault == "gate":
    block.mlp.act_fn.register_forward_hook(lambda module, args, y: args[0])
  else:
    block.register_forward_hook(lambda module, args, y: y - args[0])
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "conflict"
  failures = result["conflicts"]
  assert failures[0] == f"image.block.0.{field}"
  assert f"video.block.0.{field}" in failures
  assert {"image", "video", "prefill.embeddings", "prefill.key", "prefill.value"} <= set(failures)
  assert all(f"{stage}.logits" in failures for stage in ("prefill", "decode.1", "decode.2"))
  assert not any(name.endswith(".positions") for name in failures)


def test_reported_hidden_state_is_not_the_reference(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()

  def change(module, args, out):
    if out.image_outputs is not None:
      out.image_outputs.last_hidden_state = out.image_outputs.last_hidden_state.roll(1, 0)

  model.register_forward_hook(change)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["conflicts"] == ["image.hidden"]


def test_missing_mlp_measurement(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  mlp = type(model.get_submodule("model.visual.blocks.0.mlp"))
  monkeypatch.setattr(mlp, "__call__", mlp.forward)
  monkeypatch.setattr(m, "fixture", lambda: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "unknown"
  assert "image.block.0.mlp" in result["reason"]
