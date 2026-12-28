"""Synthetic controls at the Qwen2.5-VL vision to language boundary."""

import pytest


def test_padded_video_continuation():
  from multimodal_numerics import LOCKED_SHA256, MODEL_SHA256, measure

  row = measure((0.25, 0.25), padded=True)
  assert row["left_padding"] == [0, 1]
  assert row["position_shapes"]["prefill"] == [3, 2, 17]
  assert row["expected_next_positions"] == [12, 11]
  control = row["explicit_position_control"]
  assert control["status"] == "verified"
  assert control["next_positions"] == [12, 11]
  assert control["cache_handoffs"] == {
    f"decode.{step}.past_{role}": True for step in (1, 2) for role in ("key", "value")
  }
  assert len(control["max_absolute_errors"]) == 35
  if MODEL_SHA256 == LOCKED_SHA256:
    assert row["status"] == "conflict"
    assert row["position_shapes"]["decode.1"] == [3, 2, 18]
    assert row["conflicts"] == ["decode.1.positions"]
    assert row["reason"] == "decode.1.positions: expected (3, 2, 1), got (3, 2, 18)"
    assert "decode.2" not in row["position_shapes"]
  else:
    assert row["status"] == "verified"
    assert row["next_positions"] == [12, 11]
    assert row["position_shapes"]["decode.2"] == [3, 2, 1]
    assert len(row["max_absolute_errors"]) == 35


@pytest.mark.parametrize("fault", ["missing", "repeat", "unmask"])
def test_padded_decoder_evidence(monkeypatch, fault):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  lengths = []

  def change(module, args, kwargs):
    mask = kwargs["attention_mask"]
    lengths.append(mask.size(1))
    assert mask[1, 0] == 0
    if mask.size(1) != 19:
      return
    if fault == "missing":
      kwargs["position_ids"] = None
    elif fault == "repeat":
      kwargs["position_ids"] = kwargs["position_ids"].expand(-1, -1, 19)
    else:
      kwargs["attention_mask"] = mask.clone().fill_(1)

  model.model.language_model.register_forward_pre_hook(change, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  row = m.measure((0.25, 0.25), padded=True)["explicit_position_control"]
  assert lengths[-3:] == [17, 18, 19]
  if fault == "missing":
    assert row["status"] == "unknown"
    assert "position" in row["reason"]
  else:
    assert row["status"] == "conflict"
    assert row["conflicts"] == ["decode.2." + ("logits" if fault == "unmask" else "positions")]


def test_mixed_media_numerics():
  from multimodal_numerics import measure

  result = measure((0.25, 0.25))
  assert result["status"] == "verified"
  assert result["next_positions"] == [12, 12]
  assert len(result["max_absolute_errors"]) == 35
  assert max(result["max_absolute_errors"].values()) < 1e-5


@pytest.mark.parametrize("seconds", [0.24999999, 0.2499999999, 0.25000003])
def test_video_timing_uses_supplied_precision(seconds):
  import torch
  from multimodal_numerics import measure

  result = measure((seconds, 0.25))
  assert result["status"] == "verified"
  assert result["effective_seconds_per_grid"] == [
    torch.tensor(seconds, dtype=torch.float32).item(),
    0.25,
  ]
  assert result["max_absolute_errors"]["prefill.positions"] == 0


@pytest.mark.parametrize("seconds", [1e-50, 1e20, 1e39, True, float("nan")])
def test_invalid_video_timing_is_unknown(seconds):
  from multimodal_numerics import measure

  result = measure((seconds, 0.25))
  assert result["status"] == "unknown"
  assert "time" in result["reason"]


def test_video_timing_effect():
  from multimodal_numerics import LOCKED_SHA256, MODEL_SHA256, measure

  result = measure((0.5, 1.25))
  assert result["expected_next_positions"] == [13, 16]
  if MODEL_SHA256 == LOCKED_SHA256:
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
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "conflict"
  assert field in result["conflicts"]


def test_missing_video_is_unknown(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()

  def omit(module, args, result):
    result.video_outputs = None

  model.register_forward_hook(omit)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "unknown"
  assert "video" in result["reason"]


def test_missing_positions_are_unknown(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()

  def clear(module, args, kwargs):
    kwargs["position_ids"] = None

  model.model.language_model.register_forward_pre_hook(clear, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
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
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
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
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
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
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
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
  from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionBlock

  model, inputs = m.fixture()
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
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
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
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["conflicts"] == ["image.hidden"]


def test_missing_mlp_measurement(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  mlp = type(model.get_submodule("model.visual.blocks.0.mlp"))
  monkeypatch.setattr(mlp, "__call__", mlp.forward)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  result = m.measure((0.25, 0.25))
  assert result["status"] == "unknown"
  assert "image.block.0.mlp" in result["reason"]


def test_two_frame_patches_with_mixed_attention():
  from multimodal_numerics import measure

  row = measure((0.25, 0.25), mixed=True)
  assert row["status"] == "verified"
  assert row["temporal_patch_size"] == 2
  assert row["fullatt_block_indexes"] == [1]
  assert row["next_positions"] == [12, 12]
  assert len(row["max_absolute_errors"]) == 51
  assert max(row["max_absolute_errors"].values()) < 1e-5


@pytest.mark.parametrize(
  "fault,first",
  [
    ("temporal", "video.patches"),
    ("join", "video.block.1.cuts"),
    ("local", "image.block.1.cuts"),
    ("global", "image.block.0.cuts"),
  ],
)
def test_mixed_attention_isolation(monkeypatch, fault, first):
  import multimodal_numerics as m

  model, inputs = m.fixture(mixed=True)
  tower = model.model.visual
  if fault == "temporal":
    tower.patch_embed.proj.register_forward_pre_hook(
      lambda module, args: (args[0].flip(2),) if len(args[0]) == 32 else None
    )
  elif fault == "join":

    def join_frames(module, args, kwargs):
      if len(args[0]) == 32:
        kwargs["cu_seqlens"] = kwargs["cu_seqlens"][::2]

    model.get_submodule("model.visual.blocks.1.attn").register_forward_pre_hook(
      join_frames, with_kwargs=True
    )
  else:
    tower.fullatt_block_indexes = [] if fault == "local" else [0, 1]
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  row = m.measure((0.25, 0.25), mixed=True)
  assert row["status"] == "conflict"
  assert row["conflicts"][0] == first
  if first.endswith("cuts"):
    assert first.replace("cuts", "attention") in row["conflicts"]
  other = "image" if first.startswith("video") else "video"
  assert f"{other}.block.1.output" in row["max_absolute_errors"]
  assert not any(key.startswith(other) for key in row["conflicts"])
  assert "decode.2.logits" in row["conflicts"]


def test_missing_second_attention(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture(mixed=True)
  block = model.get_submodule("model.visual.blocks.1")
  monkeypatch.setattr(block, "forward", lambda x, **kwargs: x)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  row = m.measure((0.25, 0.25), mixed=True)
  assert row["status"] == "unknown"
  assert "image.block.1.cuts" in row["reason"]


def test_temporal_declaration_must_match_kernel(monkeypatch):
  import multimodal_numerics as m

  model, inputs = m.fixture(mixed=True)
  model.model.visual.config.temporal_patch_size = 1
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  row = m.measure((0.25, 0.25), mixed=True)
  assert row["status"] == "conflict"
  assert "temporal" in row["reason"]


def test_explicit_video_positions():
  from multimodal_numerics import measure

  row = measure((0.5, 1.25))
  control = row["explicit_position_control"]
  assert control["status"] == "verified"
  assert control["config_sha256"] == row["config_sha256"]
  assert control["next_positions"] == [13, 16]
  assert len(control["max_absolute_errors"]) == 35
  assert control["max_absolute_errors"]["decode.2.logits"] < 1e-5


@pytest.mark.parametrize("missing", [False, True])
def test_position_control_failure_stays_separate(monkeypatch, missing):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  runs = []

  def corrupt(module, args, kwargs):
    runs.append(kwargs["input_ids"].clone())
    if kwargs.get("position_ids") is not None:
      if missing:
        raise RuntimeError("positions unavailable")
      kwargs["position_ids"].add_(1)

  model.register_forward_pre_hook(corrupt, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  row = m.measure((0.5, 1.25))
  assert row["status"] in ("verified", "conflict")
  assert row["expected_next_positions"] == [13, 16]
  assert runs[0].equal(runs[3])
  control = row["explicit_position_control"]
  if missing:
    assert control["status"] == "unknown"
    assert "positions unavailable" in control["reason"]
  else:
    assert control["status"] == "conflict"
    assert "prefill.positions" in control["conflicts"]
    assert "decode.2.key" in control["conflicts"]
    assert all(a.equal(b) for a, b in zip(runs[:3], runs[3:], strict=True))


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("role", ["key", "value"])
def test_video_cache_handoff_is_exact(monkeypatch, step, role):
  import multimodal_numerics as m
  import torch

  model, inputs = m.fixture()

  def change(module, args, kwargs):
    cache = kwargs.get("cache")
    if cache is not None and cache.get_seq_length() == 16 + step:
      # The masked position cannot influence logits. A one-bit change is below FP32 tolerance.
      plane = getattr(cache.layers[0], role + "s")
      plane[1, 0, 0, 0].view(torch.int32).bitwise_xor_(1)

  model.model.language_model.register_forward_pre_hook(change, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  row = m.measure((0.25, 0.25), padded=True)["explicit_position_control"]
  name = f"decode.{step}.past_{role}"
  assert row["status"] == "conflict"
  assert row["conflicts"] == [name]
  assert row["cache_handoffs"][name] is False


@pytest.mark.parametrize("fault", ["missing", "position_dtype", "rate"])
def test_video_handoff_evidence(monkeypatch, fault):
  import multimodal_numerics as m

  model, inputs = m.fixture()
  if fault == "rate":
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig

    assert isinstance(model.config.vision_config, Qwen2_5_VLVisionConfig)
    model.config.vision_config.tokens_per_second = 5

  def change(module, args, kwargs):
    if kwargs.get("cache") is None:
      return
    if fault == "missing":
      kwargs["cache"] = None
    if fault == "position_dtype":
      kwargs["position_ids"] = kwargs["position_ids"].float()

  model.model.language_model.register_forward_pre_hook(change, with_kwargs=True)
  monkeypatch.setattr(m, "fixture", lambda **kw: (model, inputs))
  row = m.measure((0.25, 0.25))
  if fault == "missing":
    assert row["status"] == "unknown"
    assert "decode.1: missing input cache" in row["reason"]
  else:
    assert row["status"] == "conflict"
    assert ("tokens_per_second" if fault == "rate" else "decode.1.positions") in row["reason"]


@pytest.mark.parametrize("media", ["visual", "audio"])
@pytest.mark.parametrize("fault", ["swap", "drop"])
def test_padded_media_token_ownership(monkeypatch, media, fault):
  import multimodal_numerics as m

  if media == "audio":
    fixture = m.audio_fixture()
    first, second = (0, 1), (1, 3)
    monkeypatch.setattr(m, "audio_fixture", lambda: fixture)
  else:
    fixture = m.fixture()
    first, second = (0, 2), (1, 9)
    monkeypatch.setattr(m, "fixture", lambda **kw: fixture)

  def corrupt(module, args, kwargs):
    tokens = kwargs["inputs_embeds"]
    if tokens.size(1) == 1:
      return
    changed = tokens.clone()
    if fault == "swap":
      changed[first], changed[second] = tokens[second], tokens[first]
    else:
      changed[second] = 0
    kwargs["inputs_embeds"] = changed

  fixture[0].model.language_model.register_forward_pre_hook(corrupt, with_kwargs=True)
  if media == "audio":
    result = m.measure_audio()
  else:
    result = m.measure((0.25, 0.25), padded=True)["explicit_position_control"]
  assert result["status"] == "conflict"
  assert result["conflicts"][0] == "prefill.embeddings"
  assert "decode.2.logits" in result["conflicts"]


def test_audio_to_cached_logits():
  from multimodal_numerics import measure_audio

  result = measure_audio()
  assert result["status"] == "verified", result
  assert result["audio_tokens"] == [4, 2]
  assert result["left_padding"] == [0, 2]
  assert set(result["max_absolute_errors"]) == {"encoder", "projection"} | {
    f"{stage}.{field}"
    for stage in ("prefill", "decode.1", "decode.2")
    for field in ("embeddings", "key", "value", "logits")
  }


@pytest.mark.parametrize("fault", ["mask", "project", "missing", "cache"])
def test_audio_boundaries(monkeypatch, fault):
  import multimodal_numerics as m

  fixture = m.audio_fixture()
  parent = fixture[0].model
  monkeypatch.setattr(m, "audio_fixture", lambda: fixture)

  def change(module, args, kwargs):
    if fault == "mask":
      kwargs["attention_mask"] = None
    elif kwargs["inputs_embeds"].size(1) == 1:
      kwargs["cache"].layers[0].values[1, :, 3] = 0

  if fault == "project":
    parent.multi_modal_projector.register_forward_hook(lambda mod, args, out: out.flip(1))
  elif fault == "missing":
    # Bypass the projector call with identical arithmetic.
    projector = type(parent.multi_modal_projector)
    monkeypatch.setattr(projector, "__call__", projector.forward)
  else:
    target = parent.audio_tower if fault == "mask" else parent.language_model
    target.register_forward_pre_hook(change, with_kwargs=True)
  row = m.measure_audio()
  if fault == "missing":
    assert row["status"] == "unknown"
    assert "projection" in row["reason"]
  else:
    assert row["status"] == "conflict"
    first = {"mask": "encoder", "project": "projection", "cache": "decode.1.value"}
    assert row["conflicts"][0] == first[fault]
