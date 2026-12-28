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


@pytest.mark.parametrize("exported", [False, True])
def test_pixart_size_profile(exported):
  from diffusion_numerics import measure

  row = measure(12, sized=True, exported=exported)
  assert row["status"] == "verified", row
  assert row["resolution"] == [[64, 96], [80, 48]]
  assert row["aspect_ratio"] == [[pytest.approx(2 / 3)], [pytest.approx(5 / 3)]]
  assert row["sample_shape"] == [2, 8, 8, 12]
  errors = row["max_absolute_errors"]
  assert len(errors) == (1 if exported else 17)
  if not exported:
    assert {"resolution", "aspect_ratio", "timestep", "time", "modulation"} <= errors.keys()
  assert errors["sample"] < 1e-5


@pytest.mark.parametrize("key,axis", [("resolution", 0), ("resolution", 1), ("aspect_ratio", 0)])
def test_exported_size_is_live(monkeypatch, key, axis):
  import diffusion_numerics as d

  replay = d.replay_program

  def changed(prepared, inputs, *args, **kwargs):
    swapped = inputs[key].flip(axis)
    assert not torch.equal(swapped, inputs[key])
    return replay(prepared, {**inputs, key: swapped}, *args, **kwargs)

  monkeypatch.setattr(d, "replay_program", changed)
  row = d.measure(12, sized=True, exported=True)
  assert row["status"] == "conflict"
  assert row["reason"].startswith("sample:")


@pytest.mark.parametrize("fault", ["resolution", "aspect_ratio", "timestep", "time", "missing"])
def test_size_embedding_controls(monkeypatch, fault):
  import diffusion_numerics as d

  model, inputs = d.fixture(12, sized=True, masked=False)
  emb = model.adaln_single.emb
  if fault == "missing":
    layer = emb.aspect_ratio_embedder
    monkeypatch.setattr(layer, "_call_impl", layer.forward)
  elif fault == "time":
    # Keep the three projections intact and reorder the combined features.
    emb.register_forward_hook(lambda module, args, y: y.roll(16, -1))
  else:
    layer = getattr(emb, fault + "_embedder")
    layer.register_forward_hook(lambda module, args, y: y.flip(0))

  monkeypatch.setattr(d, "fixture", lambda *args, **kwargs: (model, inputs))
  row = d.measure(12, sized=True)
  if fault == "missing":
    assert row["status"] == "unknown"
    assert "aspect_ratio: missing" in row["reason"]
  else:
    assert row["status"] == "conflict"
    assert row["reason"].startswith(fault + ":")


@pytest.mark.parametrize("key", ["resolution", "aspect_ratio"])
def test_missing_size_input(monkeypatch, key):
  import diffusion_numerics as d

  model, inputs = d.fixture(12, sized=True, masked=False)
  del inputs[key]
  monkeypatch.setattr(d, "fixture", lambda *args, **kwargs: (model, inputs))
  row = d.measure(12, sized=True)
  assert row["status"] == "unknown"
  assert key in row["reason"]


@pytest.mark.parametrize("fault", ["disabled", "batch", "dtype"])
def test_size_fixture_scope(monkeypatch, fault):
  import diffusion_numerics as d

  model, inputs = d.fixture(12, sized=fault != "disabled", masked=False)
  if fault == "batch":
    inputs["resolution"] = inputs["resolution"].reshape(1, 4)
  elif fault == "dtype":
    inputs["aspect_ratio"] = inputs["aspect_ratio"].long()
  monkeypatch.setattr(d, "fixture", lambda *args, **kwargs: (model, inputs))
  row = d.measure(12, sized=True)
  assert row["size_conditioning"] is True
  assert row["status"] == "conflict"


@pytest.mark.parametrize("guided", [False, True])
@pytest.mark.parametrize("exported", [False, True])
def test_flux_streams(guided, exported):
  from diffusion_numerics import measure_flux

  row = measure_flux(guided, exported=exported)
  assert row["status"] == "verified", row
  assert row["sample_shape"] == [2, 6, 16]
  errors = row["max_absolute_errors"]
  assert errors["sample"] < 1e-5
  if exported:
    assert set(errors) == {"sample"}
  else:
    assert {"cos", "sin", "time", "pool", "condition", "image", "text"} <= errors.keys()
    for i in (0, 1):
      assert {
        f"joint.{i}.{k}" for k in ("text", "image", "text_attn", "image_attn")
      } <= errors.keys()
      assert {f"single.{i}.{k}" for k in ("text", "image", "attn", "mlp")} <= errors.keys()
    assert ("guidance" in errors) == guided
    if guided:
      assert row["fp64_phase_sensitivity"]["guidance"]["above_tolerance"] > 0
  assert row["phase_dtype"] == ("float32" if guided else "float64")


@pytest.mark.parametrize(
  "field,site",
  [
    ("image", "x_embedder"),
    ("text", "context_embedder"),
    ("time", "time_text_embed.timestep_embedder"),
    ("pool", "time_text_embed.text_embedder"),
    ("guidance", "time_text_embed.guidance_embedder"),
    ("joint.0.image_attn", "transformer_blocks.0.attn.norm_added_k"),
    ("joint.1.text", "transformer_blocks.1.ff_context"),
    ("single.0.attn", "single_transformer_blocks.0.attn.norm_q"),
    ("single.1.mlp", "single_transformer_blocks.1.act_mlp"),
    ("sample", "norm_out"),
  ],
)
def test_flux_localizes_stream_change(monkeypatch, field, site):
  import diffusion_numerics as d

  model, inputs = d.flux_fixture(True)
  model.get_submodule(site).register_forward_hook(lambda module, args, y: y.flip(0))
  monkeypatch.setattr(d, "flux_fixture", lambda guided: (model, inputs))
  row = d.measure_flux(True)
  assert row["status"] == "conflict", row
  assert row["reason"].startswith(field + ":")


@pytest.mark.parametrize("fault", ["axis", "missing", "depth", "guidance"])
def test_flux_scope(monkeypatch, fault):
  import diffusion_numerics as d

  model, inputs = d.flux_fixture(True)
  if fault == "axis":
    model.pos_embed.register_forward_pre_hook(lambda m, args: (args[0][:, [0, 2, 1]],))
  elif fault == "missing":
    layer = model.single_transformer_blocks[1].attn
    monkeypatch.setattr(layer, "_call_impl", layer.forward)
  elif fault == "depth":
    model.single_transformer_blocks = model.single_transformer_blocks[:1]
  else:
    del inputs["guidance"]
  monkeypatch.setattr(d, "flux_fixture", lambda guided: (model, inputs))
  row = d.measure_flux(True)
  assert row["status"] == ("unknown" if fault in ("missing", "guidance") else "conflict")
  assert {"axis": "cos", "missing": "single.1.attn", "depth": "depth", "guidance": "guidance"}[
    fault
  ] in row["reason"]


@pytest.mark.parametrize(
  "key", ["guidance", "pooled_projections", "timestep", "img_ids", "txt_ids"]
)
def test_flux_export_reads_conditions(monkeypatch, key):
  import diffusion_numerics as d

  replay = d.replay_program

  def swapped(prepared, inputs, *args):
    return replay(prepared, {**inputs, key: inputs[key].flip(0)}, *args)

  monkeypatch.setattr(d, "replay_program", swapped)
  row = d.measure_flux(True, exported=True)
  assert row["status"] == "conflict", row
  assert row["reason"].startswith("sample:")


@pytest.mark.parametrize("fault", ["nonfinite", "shape", "dtype"])
def test_flux_input_contract(monkeypatch, fault):
  import json

  import diffusion_numerics as d

  model, inputs = d.flux_fixture(True)
  if fault == "nonfinite":
    inputs["guidance"][0] = torch.inf
  elif fault == "shape":
    inputs["guidance"] = inputs["guidance"][:1]
  else:
    inputs["guidance"] = inputs["guidance"].half()
  monkeypatch.setattr(d, "flux_fixture", lambda guided: (model, inputs))
  row = d.measure_flux(True)
  assert row["status"] == ("unknown" if fault == "nonfinite" else "conflict")
  assert "guidance" in row["reason"]
  json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("profile", ["text", "image", "paired"])
@pytest.mark.parametrize("exported", [False, True])
def test_wan_video(profile, exported):
  from diffusion_numerics import measure_wan

  row = measure_wan(profile, exported=exported)
  assert row["status"] == "verified", row
  assert row["sample_shape"] == row["latent_shape"] == [2, 4, 3, 4, 6]
  assert row["caption_shape"] == [2, 5 if profile == "text" else 512, 24]
  assert row["image_shape"] == {"text": None, "image": [2, 16, 20], "paired": [4, 7, 20]}[profile]
  errors = row["max_absolute_errors"]
  assert errors["sample"] < 1e-5
  if exported:
    assert set(errors) == {"sample"}
  else:
    assert {"cos", "sin", "patches", "time", "caption", "modulation", "projection"} <= errors.keys()
    for i in range(2):
      assert {
        f"block.{i}.{k}" for k in ("self", "text_k", "text_v", "cross", "ff", "output")
      } <= errors.keys()
      for role in ("image_k", "image_v"):
        assert (f"block.{i}." + role in errors) == (profile != "text")


@pytest.mark.parametrize(
  "field,site",
  [
    ("patches", "patch_embedding"),
    ("time", "condition_embedder.time_embedder"),
    ("modulation", "condition_embedder.time_proj"),
    ("caption", "condition_embedder.text_embedder"),
    ("image", "condition_embedder.image_embedder"),
    ("block.0.self", "blocks.0.attn1.norm_q"),
    ("block.1.text_k", "blocks.1.attn2.to_k"),
    ("block.0.text_v", "blocks.0.attn2.to_v"),
    ("block.0.image_k", "blocks.0.attn2.add_k_proj"),
    ("block.1.image_v", "blocks.1.attn2.add_v_proj"),
    ("block.0.cross", "blocks.0.attn2.norm_added_k"),
    ("block.1.ff", "blocks.1.ffn"),
    ("block.1.output", "blocks.1"),
    ("projection", "proj_out"),
  ],
)
def test_wan_intermediates(monkeypatch, field, site):
  import diffusion_numerics as d

  model, inputs = d.wan_fixture("paired")
  model.get_submodule(site).register_forward_hook(lambda m, args, y: y.flip(0))
  monkeypatch.setattr(d, "wan_fixture", lambda profile: (model, inputs))
  row = d.measure_wan("paired")
  assert row["status"] == "conflict", row
  assert row["reason"].startswith(field + ":")


@pytest.mark.parametrize(
  "fault,field",
  [
    ("axis", "cos"),
    ("frame", "sample"),
    ("pair", "image"),
    ("missing", "block.0.image_v"),
    ("length", "encoder_hidden_states"),
    ("absent", "encoder_hidden_states_image"),
  ],
)
def test_wan_layout(monkeypatch, fault, field):
  import diffusion_numerics as d

  model, inputs = d.wan_fixture("paired")
  if fault == "axis":
    model.rope.register_forward_hook(lambda m, args, out: tuple(t.roll(6, 1) for t in out))
  elif fault == "frame":

    def reverse(m, args, out):
      out.sample = out.sample.flip(2)

    model.register_forward_hook(reverse)
  elif fault == "pair":
    model.condition_embedder.image_embedder.register_forward_pre_hook(
      lambda m, args: (args[0][[1, 0, 2, 3]],)
    )
  elif fault == "missing":
    layer = model.blocks[0].attn2.add_v_proj
    monkeypatch.setattr(layer, "_call_impl", layer.forward)
  elif fault == "length":
    inputs["encoder_hidden_states"] = inputs["encoder_hidden_states"][:, :508]
  else:
    del inputs["encoder_hidden_states_image"]
  monkeypatch.setattr(d, "wan_fixture", lambda profile: (model, inputs))
  row = d.measure_wan("paired")
  assert row["status"] == ("unknown" if fault in ("missing", "absent") else "conflict"), row
  assert row["reason"].startswith(field + ":")


@pytest.mark.parametrize(
  "key,dim",
  [
    ("hidden_states", 2),
    ("timestep", 0),
    ("encoder_hidden_states", 0),
    ("encoder_hidden_states_image", 0),
  ],
)
def test_wan_export_live(monkeypatch, key, dim):
  import diffusion_numerics as d

  replay = d.replay_program

  def swapped(prepared, inputs, *args):
    return replay(prepared, {**inputs, key: inputs[key].flip(dim)}, *args)

  monkeypatch.setattr(d, "replay_program", swapped)
  row = d.measure_wan("paired", exported=True)
  assert row["status"] == "conflict", row
  assert row["reason"].startswith("sample:")


@pytest.mark.parametrize("fault", ["image", "positions", "added_kv", "depth"])
def test_wan_model_contract(monkeypatch, fault):
  import diffusion_numerics as d

  model, inputs = d.wan_fixture("paired")
  if fault == "image":
    model.condition_embedder.image_embedder = None
  elif fault == "positions":
    model.condition_embedder.image_embedder.pos_embed = None
  elif fault == "added_kv":
    model.blocks[1].attn2.add_k_proj = None
  else:
    model.blocks = model.blocks[:1]
  monkeypatch.setattr(d, "wan_fixture", lambda profile: (model, inputs))
  row = d.measure_wan("paired")
  assert row["status"] == "conflict"
  assert fault in row["reason"]


@pytest.mark.parametrize("kv,length", [(4, 8), (2, 11), (1, 17)])
@pytest.mark.parametrize("rotary,exported", [(False, False), (True, False), (False, True)])
def test_stable_audio(kv, length, rotary, exported):
  from diffusion_numerics import measure_audio

  row = measure_audio(kv, length, rotary=rotary, exported=exported)
  assert row["status"] == "verified", row
  assert row["latent_shape"] == row["sample_shape"] == [2, 8, length]
  assert row["context_shape"] == [2, 7, 24]
  assert row["global_shape"] == [2, 1, 48]
  assert row["cross_kv_heads"] == kv
  assert row["rotary_width"] == (8 if rotary else 0)
  errors = row["max_absolute_errors"]
  assert errors["sample"] < 1e-5
  if exported:
    assert set(errors) == {"sample"}
  else:
    assert {"fourier", "time", "global", "context", "latent", "projection"} <= errors.keys()
    assert ("cos" in errors and "sin" in errors) == rotary
    for i in range(2):
      assert {f"block.{i}.{k}" for k in ("self", "cross", "ff", "output")} <= errors.keys()


@pytest.mark.parametrize(
  "site,field",
  [
    ("time_proj", "fourier"),
    ("timestep_proj", "time"),
    ("global_proj", "global"),
    ("cross_attention_proj", "context"),
    ("preprocess_conv", "latent"),
    ("transformer_blocks.0.attn1.to_q", "block.0.self"),
    ("transformer_blocks.1.attn2.to_v", "block.1.cross"),
    ("transformer_blocks.0.ff.net.0.proj", "block.0.ff"),
    ("transformer_blocks.1", "block.1.output"),
    ("proj_out", "projection"),
    ("postprocess_conv", "sample"),
  ],
)
def test_audio_intermediates(monkeypatch, site, field):
  import diffusion_numerics as d

  model, inputs = d.audio_fixture(2, 11)
  model.get_submodule(site).register_forward_hook(lambda mod, args, y: y.flip(0))
  monkeypatch.setattr(d, "audio_fixture", lambda *args: (model, inputs))
  row = d.measure_audio(2, 11, rotary=True)
  assert row["status"] == "conflict", row
  assert row["reason"].startswith(field + ":")


@pytest.mark.parametrize(
  "fault,field",
  [
    ("rotary", "block.0.self"),
    ("prefix", "block.0.self"),
    ("groups", "block.1.cross"),
    ("drop", "block.1.ff"),
    ("depth", "depth"),
    ("declared", "heads"),
    ("timing", "duration"),
    ("absent", "global_hidden_states"),
    ("broadcast", "timestep"),
    ("nonfinite", "encoder_hidden_states"),
  ],
)
def test_audio_conditioning(monkeypatch, fault, field):
  import json

  import diffusion_numerics as d

  model, inputs = d.audio_fixture(2, 11)
  first, second = model.transformer_blocks
  if fault == "rotary":

    def drop_rope(mod, args, kwargs):
      kwargs["rotary_emb"] = None

    first.attn1.register_forward_pre_hook(drop_rope, with_kwargs=True)
  elif fault == "prefix":

    def move_prefix(mod, args, kwargs):
      kwargs["hidden_states"] = kwargs["hidden_states"].roll(1, 1)

    first.register_forward_pre_hook(move_prefix, with_kwargs=True)
  elif fault == "groups":
    second.attn2.to_k.register_forward_hook(lambda mod, args, out: out.roll(16, -1))
  elif fault == "drop":
    monkeypatch.setattr(second.ff, "_call_impl", second.ff.forward)
  elif fault == "depth":
    model.transformer_blocks = model.transformer_blocks[:1]
  elif fault == "declared":
    model.register_to_config(num_key_value_attention_heads=1)
  elif fault == "timing":
    inputs["global_hidden_states"] = inputs["global_hidden_states"].roll(24, -1)
  elif fault == "absent":
    del inputs["global_hidden_states"]
  elif fault == "broadcast":
    inputs["timestep"] = inputs["timestep"][:1]
  else:
    inputs["encoder_hidden_states"][0, 0, 0] = torch.nan
  monkeypatch.setattr(d, "audio_fixture", lambda *args: (model, inputs))
  row = d.measure_audio(2, 11, rotary=True)
  assert row["status"] == ("unknown" if fault in ("drop", "absent", "nonfinite") else "conflict"), (
    row
  )
  assert field in row["reason"]
  json.dumps(row, allow_nan=False)


@pytest.mark.parametrize(
  "key", ["hidden_states", "timestep", "encoder_hidden_states", "global_hidden_states"]
)
def test_audio_export_live(monkeypatch, key):
  import diffusion_numerics as d

  replay = d.replay_program

  def swapped(prepared, inputs, *args):
    return replay(prepared, {**inputs, key: inputs[key].flip(0)}, *args)

  monkeypatch.setattr(d, "replay_program", swapped)
  row = d.measure_audio(2, 11, exported=True)
  assert row["status"] == "conflict", row
  assert row["reason"].startswith("sample:")


def test_audio_no_rotary_export():
  from diffusion_numerics import measure_audio

  row = measure_audio(2, 11, rotary=True, exported=True)
  assert row["status"] == "unknown"
  assert "rotary" in row["reason"]


@pytest.mark.parametrize("width", [24, 32])
@pytest.mark.parametrize("exported", [False, True])
def test_audio_seconds(width, exported):
  import diffusion_numerics as d

  row = d.measure_duration(width, exported=exported)
  assert row["status"] == "verified", row
  assert row["text_width"] == width
  errors = row["max_absolute_errors"]
  assert set(errors) == {
    "text_hidden_states",
    "seconds_start_hidden_states",
    "seconds_end_hidden_states",
    "encoder_hidden_states",
    "global_hidden_states",
    "sample",
  }
  assert max(errors.values()) < 1e-5


@pytest.mark.parametrize(
  "field", ["text_hidden_states", "start_seconds", "end_seconds", "hidden_states", "timestep"]
)
def test_audio_seconds_live_export(monkeypatch, field):
  import diffusion_numerics as d

  replay = d.replay_program

  def swap(prepared, inputs, *args):
    if field in inputs:
      inputs = {**inputs, field: inputs[field].flip(0)}
    return replay(prepared, inputs, *args)

  monkeypatch.setattr(d, "replay_program", swap)
  row = d.measure_duration(32, exported=True)
  assert row["status"] == "conflict", row
  expected = {
    "start_seconds": "seconds_start_hidden_states",
    "end_seconds": "seconds_end_hidden_states",
    "text_hidden_states": field,
  }
  assert row["reason"].startswith(expected.get(field, "sample") + ":")


@pytest.mark.parametrize("fault", ["missing", "nan", "swap", "order"])
def test_audio_seconds_evidence(monkeypatch, fault):
  import diffusion_numerics as d

  project = d.duration_projection

  def changed(*args):
    values = dict(project(*args))
    key = "seconds_start_hidden_states"
    if fault == "missing":
      del values[key]
    elif fault == "nan":
      values[key].fill_(torch.nan)
    elif fault == "order":
      return dict(reversed(list(values.items())))
    else:
      values[key] = values["seconds_end_hidden_states"]
    return values

  monkeypatch.setattr(d, "duration_projection", changed)
  row = d.measure_duration(24)
  assert row["status"] == ("unknown" if fault in {"missing", "nan"} else "conflict"), row
  assert "seconds_start_hidden_states" in row["reason"] or "order" in row["reason"]


@pytest.mark.parametrize("guided", [True, False])
def test_flux_schedule(guided):
  import diffusion_numerics as d

  row = d.measure_flux_schedule(guided)
  assert row["status"] == "verified", row
  assert row["sigmas"] == [1.0, 0.75, 0.25, 0.0]
  assert len(row["max_absolute_errors"]) == 8
  assert max(row["max_absolute_errors"].values()) < 1e-5


@pytest.mark.parametrize(
  "fault,field",
  [
    ("order", "timesteps"),
    ("sigma", "sigmas"),
    ("stale", "step.2.latent"),
    ("model", "step.2.prediction"),
    ("nan", "step.2.latent"),
  ],
)
def test_flux_schedule_corruption(monkeypatch, fault, field):
  import diffusion_numerics as d
  from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
  )

  schedule = FlowMatchEulerDiscreteScheduler.set_timesteps
  advance = FlowMatchEulerDiscreteScheduler.step
  model, inputs = d.flux_fixture(True)

  def change_schedule(self, *args, **kwargs):
    schedule(self, *args, **kwargs)
    if fault == "order":
      self.timesteps = self.timesteps.flip(0)
    elif fault == "sigma":
      self.sigmas[-1] = 0.1

  def step(self, prediction, t, sample, **kwargs):
    (latent,) = advance(self, prediction, t, sample, **kwargs)
    if self.step_index == 2:
      if fault == "stale":
        return (sample,)
      if fault == "nan":
        latent[0, 0, 0] = torch.nan
    return (latent,)

  def change_prediction(module, args, kwargs, out):
    if kwargs["timestep"][0] == 0.75:
      return (out[0].flip(0),)

  monkeypatch.setattr(FlowMatchEulerDiscreteScheduler, "set_timesteps", change_schedule)
  monkeypatch.setattr(FlowMatchEulerDiscreteScheduler, "step", step)
  if fault == "model":
    model.register_forward_hook(change_prediction, with_kwargs=True)
    monkeypatch.setattr(d, "flux_fixture", lambda _: (model, inputs))
  row = d.measure_flux_schedule(True)
  assert row["status"] == ("unknown" if fault == "nan" else "conflict"), row
  assert row["reason"].startswith(field + ":")
