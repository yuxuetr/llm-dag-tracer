"""Independent CPU checks for seeded diffusion transformers, without a pipeline or checkpoint."""

import hashlib
import json
import math
from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from typing import Any

import torch
import transformers
from attention_numerics import attend
from recurrent_numerics import NumericalConflict, compare, project, replay_program, rms
from torch import Tensor
from torch.nn import functional as F

from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

CONFIG: dict[str, Any] = {
  "num_attention_heads": 4,
  "attention_head_dim": 8,
  "in_channels": 4,
  "out_channels": 8,
  "num_layers": 2,
  "caption_channels": 24,
  "cross_attention_dim": 32,
  "sample_size": 8,
  "patch_size": 2,
}
SIZE_CONFIG = dict(
  CONFIG, num_attention_heads=6, cross_attention_dim=48, use_additional_conditions=True
)


def fixture(width: int, *, masked: bool, sized: bool = False) -> tuple[Any, dict[str, Tensor]]:
  from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(618)
    model = PixArtTransformer2DModel(**(SIZE_CONFIG if sized else CONFIG)).eval().float()
    inputs = {
      "hidden_states": torch.randn(2, 4, 8, width),
      "encoder_hidden_states": torch.randn(2, 5, 24),
      "timestep": torch.tensor([7.0, 31.0]),
    }
    if sized:
      # Different prompts exercise per-row ordering, including the two resolution axes.
      pixels = torch.tensor([[64, width * 8], [80, 48]], dtype=torch.float32)
      inputs["resolution"] = pixels
      inputs["aspect_ratio"] = pixels[:, :1] / pixels[:, 1:]
    if masked:
      inputs["encoder_attention_mask"] = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]])
  return model, inputs


def gelu(x: Tensor) -> Tensor:
  return x * 0.5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def normalized(x: Tensor) -> Tensor:
  return rms(x - x.mean(-1, keepdim=True), 1e-6)


def attention(layer, queries: Tensor, context: Tensor, mask: Tensor | None = None) -> Tensor:
  def heads(linear, x):
    return project(linear, x).unflatten(-1, (-1, 8)).transpose(1, 2)

  q, k, v = heads(layer.to_q, queries), heads(layer.to_k, context), heads(layer.to_v, context)
  allowed = torch.tensor(True) if mask is None else mask[:, None, None, None, :].bool()
  out, _ = attend(q, k, v, allowed)
  return project(layer.to_out[0], out)


def scalar_embedding(embed, values: Tensor, *, fp32_phase: bool = False) -> Tensor:
  bands = embed.linear_1.in_features // 2
  if fp32_phase:
    # Large guidance values amplify FP32 frequency rounding before the sinusoid.
    exponents = torch.arange(bands, dtype=torch.float32) * (-math.log(10000) / bands)
    angles = (values.float()[..., None] * exponents.exp()).double()
  else:
    angles = values.double()[..., None] / 10000 ** (
      torch.arange(bands, dtype=torch.float64) / bands
    )
  features = torch.cat([angles.cos(), angles.sin()], -1)
  return project(embed.linear_2, F.silu(project(embed.linear_1, features)))


def reference(weights, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
  latent = inputs["hidden_states"].double()
  conv = weights.pos_embed.proj
  patches = latent.unfold(2, 2, 2).unfold(3, 2, 2)
  grid = torch.einsum("bcyxij,ocij->byxo", patches, conv.weight) + conv.bias
  batch, height, width, _ = grid.shape
  # The nominal 8x8 latent has four cells per axis. Width is encoded first.
  cells = torch.tensor(
    [(x * 4 / width, y * 4 / height) for y in range(height) for x in range(width)],
    dtype=torch.float64,
  )
  bands = grid.size(-1) // 4
  angle = cells[:, :, None] / 10000 ** (torch.arange(bands, dtype=torch.float64) / bands)
  x = grid.flatten(1, 2) + torch.cat([angle.sin(), angle.cos()], -1).flatten(1)

  expected = {"patches": x}
  emb = weights.adaln_single.emb
  time = scalar_embedding(emb.timestep_embedder, inputs["timestep"])
  if "resolution" in inputs:
    size = scalar_embedding(emb.resolution_embedder, inputs["resolution"])
    ratio = scalar_embedding(emb.aspect_ratio_embedder, inputs["aspect_ratio"][:, 0])
    expected.update(timestep=time, resolution=size.flatten(0, 1), aspect_ratio=ratio)
    time = time + torch.cat([size[:, 0], size[:, 1], ratio], dim=-1)
  mod = project(weights.adaln_single.linear, F.silu(time))

  caption = weights.caption_projection
  text = project(caption.linear_1, inputs["encoder_hidden_states"].double())
  text = project(caption.linear_2, gelu(text))
  expected.update(time=time, modulation=mod, caption=text)
  for i, block in enumerate(weights.transformer_blocks):
    key = f"block.{i}."
    factors = block.scale_shift_table + mod.reshape(batch, 6, -1)
    shift, scale, gate, ff_shift, ff_scale, ff_gate = factors.chunk(6, dim=1)
    query = normalized(x) * (1 + scale) + shift
    local = attention(block.attn1, query, query)
    x = x + gate * local
    cross = attention(block.attn2, x, text, inputs.get("encoder_attention_mask"))
    x = x + cross
    ff = block.ff.net
    hidden = normalized(x) * (1 + ff_scale) + ff_shift
    update = project(ff[2], gelu(project(ff[0].proj, hidden)))
    x = x + ff_gate * update
    expected[key + "self"] = local
    expected[key + "cross"] = cross
    expected[key + "ff"] = update
    expected[key + "output"] = x

  shift, scale = (weights.scale_shift_table + time[:, None]).chunk(2, dim=1)
  rows = project(weights.proj_out, normalized(x) * (1 + scale) + shift)
  expected["projection"] = rows
  # The output projection packs four neighbors, each with eight channels.
  channels = rows.reshape(batch, height, width, 4, 8).permute(0, 4, 3, 1, 2)
  expected["sample"] = F.pixel_shuffle(channels.flatten(1, 2), 2)
  return expected


@contextmanager
def observations():
  seen = {}
  with ExitStack() as stack:

    def observe(layer, *fields):
      def capture(module, args, output):
        for field, value in zip(
          fields, output if isinstance(output, tuple) else (output,), strict=True
        ):
          if value is None:
            raise ValueError(f"{field}: missing measurement")
          seen[field] = value.clone()

      stack.enter_context(layer.register_forward_hook(capture))

    yield seen, observe


def eager(model, inputs: dict[str, Tensor]):
  with observations() as (seen, observe):
    observe(model.pos_embed, "patches")
    observe(model.adaln_single, "modulation", "time")
    observe(model.caption_projection, "caption")
    for i, block in enumerate(model.transformer_blocks):
      observe(block.attn1, f"block.{i}.self")
      observe(block.attn2, f"block.{i}.cross")
      observe(block.ff, f"block.{i}.ff")
      observe(block, f"block.{i}.output")
    observe(model.proj_out, "projection")
    kwargs: dict[str, Any] = inputs.copy()
    if "resolution" in inputs:
      emb = model.adaln_single.emb
      observe(emb.timestep_embedder, "timestep")
      observe(emb.resolution_embedder, "resolution")
      observe(emb.aspect_ratio_embedder, "aspect_ratio")
      kwargs["added_cond_kwargs"] = {k: kwargs.pop(k) for k in ("resolution", "aspect_ratio")}
    seen["sample"] = model(**kwargs).sample
  return seen


def replay(model, inputs: dict[str, Tensor]) -> Tensor:
  if "encoder_attention_mask" in inputs:
    raise ValueError("PixArt export has no caption mask input")
  height, width = inputs["hidden_states"].shape[-2:]
  config = SIZE_CONFIG if "resolution" in inputs else CONFIG
  return replay_denoiser(model, inputs, config, height=height * 8, width=width * 8)


@torch.no_grad()
def measure(width: int, *, masked: bool = False, exported: bool = False, sized: bool = False):
  errors = {}
  row = {
    "family": "pixart",
    "seed": 618,
    "mode": "export" if exported else "eager",
    "latent_shape": [2, 4, 8, width],
    "masked": masked,
    "size_conditioning": sized,
    "max_absolute_errors": errors,
  }
  try:
    import diffusers

    row["diffusers"] = diffusers.__version__
    model, inputs = fixture(width, masked=masked, sized=sized)
    if model.use_additional_conditions != sized:
      raise NumericalConflict("unexpected PixArt size conditioning mode")
    if sized:
      for key, columns in (("resolution", 2), ("aspect_ratio", 1)):
        if key not in inputs:
          raise ValueError(f"{key}: missing input")
        value = inputs[key]
        if value.shape != (2, columns) or value.dtype != torch.float32:
          raise NumericalConflict(f"{key}: input shape or dtype mismatch")
        if not torch.isfinite(value).all():
          raise ValueError(f"{key}: non-finite input")
        row[key] = value.tolist()
    row["timesteps"] = inputs["timestep"].tolist()
    row["caption_shape"] = list(inputs["encoder_hidden_states"].shape)
    row["config_sha256"] = hashlib.sha256(model.to_json_string().encode()).hexdigest()
    if len(model.transformer_blocks) != CONFIG["num_layers"]:
      raise NumericalConflict("unexpected denoiser depth")
    expected = reference(deepcopy(model).double(), inputs)
    if exported:
      expected = {"sample": expected["sample"]}
      actual = {"sample": replay(model, inputs)}
    else:
      actual = eager(model, inputs)
    for name, target in expected.items():
      errors[name] = compare(name, actual.get(name), target)
    row.update(status="verified", sample_shape=list(actual["sample"].shape))
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (RuntimeError, ValueError, ImportError) as exc:
    row.update(status="unknown", reason=str(exc))
  return row


FLUX_CONFIG: dict[str, Any] = {
  "num_attention_heads": 2,
  "attention_head_dim": 16,
  "axes_dims_rope": (4, 6, 6),
  "num_layers": 2,
  "num_single_layers": 2,
  "in_channels": 16,
  "joint_attention_dim": 24,
  "pooled_projection_dim": 20,
}


def flux_fixture(guided: bool) -> tuple[Any, dict[str, Tensor]]:
  from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(624)
    model = FluxTransformer2DModel(**FLUX_CONFIG, guidance_embeds=guided).eval().float()
    inputs = {
      "hidden_states": torch.randn(2, 6, 16),
      "encoder_hidden_states": torch.randn(2, 5, 24),
      "pooled_projections": torch.randn(2, 20),
      "timestep": torch.tensor([0.125, 0.875] if guided else [1 / 128, 1 / 32]),
      "img_ids": torch.tensor([[0.0, y, x] for y in range(2) for x in range(3)]),
      "txt_ids": torch.zeros(5, 3),
    }
    if guided:
      inputs["guidance"] = torch.tensor([1.5, 3.5])
      # Nonconstant synthetic text positions make stale and permuted IDs observable.
      inputs["txt_ids"][:, 0] = torch.arange(5)
  return model, inputs


def axial_phase(ids: Tensor, widths: tuple[int, ...]) -> Tensor:
  angles = []
  for values, width in zip(ids.double().unbind(1), widths, strict=True):
    bands = torch.arange(0, width, 2, dtype=torch.float64) / width
    angles.append(values[:, None] / 10000**bands)
  angle = torch.cat(angles, -1)
  return torch.polar(torch.ones_like(angle), angle)


def rotated(x: Tensor, phase: Tensor) -> Tensor:
  pairs = torch.complex(x[..., ::2], x[..., 1::2])
  return torch.view_as_real(pairs * phase).flatten(-2)


def flux_attention(layer, image: Tensor, phase: Tensor, text: Tensor | None = None):
  def heads(linear, x, norm=None):
    y = project(linear, x).unflatten(-1, (2, 16)).transpose(1, 2)
    return y if norm is None else rms(y, 1e-6) * norm.weight

  q = heads(layer.to_q, image, layer.norm_q)
  k = heads(layer.to_k, image, layer.norm_k)
  v = heads(layer.to_v, image)
  if text is not None:
    q = torch.cat([heads(layer.add_q_proj, text, layer.norm_added_q), q], 2)
    k = torch.cat([heads(layer.add_k_proj, text, layer.norm_added_k), k], 2)
    v = torch.cat([heads(layer.add_v_proj, text), v], 2)
  return attend(rotated(q, phase), rotated(k, phase), v, torch.tensor(True))[0]


def flux_reference(weights, inputs: dict[str, Tensor], *, fp32_phase: bool):
  embed = weights.time_text_embed
  pooled = embed.text_embedder
  pool = project(
    pooled.linear_2, F.silu(project(pooled.linear_1, inputs["pooled_projections"].double()))
  )
  time = scalar_embedding(embed.timestep_embedder, inputs["timestep"] * 1000, fp32_phase=fp32_phase)
  expected = {"time": time, "pool": pool}
  if "guidance" in inputs:
    guidance = scalar_embedding(
      embed.guidance_embedder, inputs["guidance"] * 1000, fp32_phase=fp32_phase
    )
    expected["guidance"] = guidance
    time = time + guidance
  condition = time + pool
  image = project(weights.x_embedder, inputs["hidden_states"].double())
  text = project(weights.context_embedder, inputs["encoder_hidden_states"].double())
  phase = axial_phase(torch.cat([inputs["txt_ids"], inputs["img_ids"]]), (4, 6, 6))
  expected.update(
    condition=condition,
    image=image,
    text=text,
    cos=phase.real.repeat_interleave(2, -1),
    sin=phase.imag.repeat_interleave(2, -1),
  )

  activation = F.silu(condition)[:, None]

  def modulate(layer, x, count):
    shift, scale, *rest = project(layer.linear, activation).chunk(count, -1)
    return normalized(x) * (1 + scale) + shift, rest

  def residual(x, attention_update, factors, net):
    gate, shift, scale, ff_gate = factors
    x = x + gate * attention_update
    y = normalized(x) * (1 + scale) + shift
    return x + ff_gate * project(net[2], gelu(project(net[0].proj, y)))

  n = text.size(1)
  for i, block in enumerate(weights.transformer_blocks):
    a, image_factors = modulate(block.norm1, image, 6)
    b, text_factors = modulate(block.norm1_context, text, 6)
    joined = flux_attention(block.attn, a, phase, b)
    di = project(block.attn.to_out[0], joined[:, n:])
    dt = project(block.attn.to_add_out, joined[:, :n])
    image = residual(image, di, image_factors, block.ff.net)
    text = residual(text, dt, text_factors, block.ff_context.net)
    key = f"joint.{i}."
    expected[key + "image_attn"], expected[key + "text_attn"] = di, dt
    expected[key + "text"], expected[key + "image"] = text, image

  stream = torch.cat([text, image], 1)
  for i, block in enumerate(weights.single_transformer_blocks):
    x, (gate,) = modulate(block.norm, stream, 3)
    attention = flux_attention(block.attn, x, phase)
    mlp = gelu(project(block.proj_mlp, x))
    stream = stream + gate * project(block.proj_out, torch.cat([attention, mlp], -1))
    key = f"single.{i}."
    expected[key + "attn"], expected[key + "mlp"] = attention, mlp
    expected[key + "text"], expected[key + "image"] = stream[:, :n], stream[:, n:]

  # The final adaptive norm puts scale before shift.
  scale, shift = project(weights.norm_out.linear, activation).chunk(2, -1)
  expected["sample"] = project(weights.proj_out, normalized(stream[:, n:]) * (1 + scale) + shift)
  return expected


def flux_eager(model, inputs):
  with observations() as (seen, observe):
    embed = model.time_text_embed
    observe(embed.timestep_embedder, "time")
    observe(embed.text_embedder, "pool")
    if "guidance" in inputs:
      observe(embed.guidance_embedder, "guidance")
    observe(embed, "condition")
    observe(model.x_embedder, "image")
    observe(model.context_embedder, "text")
    observe(model.pos_embed, "cos", "sin")
    for i, block in enumerate(model.transformer_blocks):
      observe(block.attn, f"joint.{i}.image_attn", f"joint.{i}.text_attn")
      observe(block, f"joint.{i}.text", f"joint.{i}.image")
    for i, block in enumerate(model.single_transformer_blocks):
      observe(block.attn, f"single.{i}.attn")
      observe(block.act_mlp, f"single.{i}.mlp")
      observe(block, f"single.{i}.text", f"single.{i}.image")
    seen["sample"] = model(**inputs).sample
  return seen


def replay_denoiser(model, inputs, config, **dimensions):
  prepared = prepare_diffusers_config_dict(
    config.copy(),
    cls_name=type(model).__name__,
    batch_size=inputs["hidden_states"].size(0),
    seq_len=inputs["encoder_hidden_states"].size(1),
    fold_layers=False,
    dtype_override="float32",
    **dimensions,
  )
  name = type(model).__name__
  if prepared.output_names != ["sample"]:
    raise NumericalConflict(f"{name}.outputs: expected sample")
  live = prepared.wrapper.get_submodule("m")
  live.load_state_dict(deepcopy(model.state_dict()), assign=True)
  # Positional grids can be nonpersistent and remain on meta after assignment.
  for path, buffer in model.named_buffers():
    owner, _, key = path.rpartition(".")
    setattr(live.get_submodule(owner), key, buffer.clone())
  return replay_program(prepared, inputs, name)


def check_inputs(inputs, shapes, *, timestep_dtype=torch.float32):
  for name, shape in shapes.items():
    value = inputs.get(name)
    if value is None:
      raise ValueError(f"{name}: missing input")
    dtype = timestep_dtype if name == "timestep" else torch.float32
    if value.shape != shape or value.dtype != dtype:
      raise NumericalConflict(f"{name}: input shape or dtype mismatch")
    if not torch.isfinite(value).all():
      raise ValueError(f"{name}: non-finite input")
  if inputs.keys() != shapes.keys():
    raise NumericalConflict("unexpected input ports")


@torch.no_grad()
def measure_flux(guided: bool, *, exported: bool = False):
  errors = {}
  row = {
    "family": "flux",
    "seed": 624,
    "mode": "export" if exported else "eager",
    "guided": guided,
    "phase_dtype": "float32" if guided else "float64",
    "max_absolute_errors": errors,
  }
  try:
    import diffusers

    row["diffusers"] = diffusers.__version__
    model, inputs = flux_fixture(guided)
    if len(model.transformer_blocks) != 2 or len(model.single_transformer_blocks) != 2:
      raise NumericalConflict("unexpected FLUX stream depth")
    shapes: dict[str, tuple[int, ...]] = {
      "hidden_states": (2, 6, 16),
      "encoder_hidden_states": (2, 5, 24),
      "pooled_projections": (2, 20),
      "img_ids": (6, 3),
      "txt_ids": (5, 3),
      "timestep": (2,),
    }
    if guided:
      shapes["guidance"] = (2,)
    check_inputs(inputs, shapes)
    if guided != model.config.guidance_embeds:
      raise NumericalConflict("unexpected guidance mode")
    row.update(
      config_sha256=hashlib.sha256(model.to_json_string().encode()).hexdigest(),
      latent_shape=list(inputs["hidden_states"].shape),
      caption_shape=list(inputs["encoder_hidden_states"].shape),
      timesteps=inputs["timestep"].tolist(),
      img_ids=inputs["img_ids"].tolist(),
      txt_ids=inputs["txt_ids"].tolist(),
    )
    if guided:
      row["guidance"] = inputs["guidance"].tolist()
    frozen = deepcopy(model).double()
    expected = flux_reference(frozen, inputs, fp32_phase=guided)
    if exported:
      config = dict(FLUX_CONFIG, guidance_embeds=guided)
      actual = {"sample": replay_denoiser(model, inputs, config, height=32, width=48)}
      expected = {"sample": expected["sample"]}
    else:
      actual = flux_eager(model, inputs)
    for name, target in expected.items():
      errors[name] = compare(name, actual.get(name), target)
    if guided:
      ideal = flux_reference(frozen, inputs, fp32_phase=False)
      sensitivity = {}
      for name in ("sample",) if exported else ("time", "guidance", "condition", "sample"):
        delta = (actual[name].double() - ideal[name]).abs()
        sensitivity[name] = {
          "maximum": delta.max().item(),
          "above_tolerance": int((delta > 2e-6 + 2e-5 * ideal[name].abs()).sum()),
          "elements": delta.numel(),
        }
      row["fp64_phase_sensitivity"] = sensitivity
    row.update(status="verified", sample_shape=list(actual["sample"].shape))
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (RuntimeError, ValueError, ImportError, KeyError) as exc:
    row.update(status="unknown", reason=str(exc))
  return row


WAN_IMAGE: dict[str, Any] = {
  "num_attention_heads": 2,
  "attention_head_dim": 16,
  "num_layers": 2,
  "in_channels": 4,
  "out_channels": 4,
  "text_dim": 24,
  "freq_dim": 32,
  "ffn_dim": 64,
  "rope_max_seq_len": 16,
  "image_dim": 20,
  "added_kv_proj_dim": 32,
}


def wan_config(profile: str) -> dict:
  if profile not in ("text", "image", "paired"):
    raise ValueError(f"Unexpected Wan profile {profile}")
  cfg = WAN_IMAGE.copy()
  if profile == "text":
    del cfg["image_dim"], cfg["added_kv_proj_dim"]
  if profile == "paired":
    cfg["pos_embed_seq_len"] = 14
  return cfg


def wan_fixture(profile: str) -> tuple[Any, dict[str, Tensor]]:
  from diffusers.models.transformers.transformer_wan import WanTransformer3DModel

  with torch.random.fork_rng(devices=[]), torch.no_grad():
    torch.default_generator.manual_seed(626)
    model = WanTransformer3DModel(**wan_config(profile)).eval().float()
    inputs = {
      "hidden_states": torch.randn(2, 4, 3, 4, 6),
      "encoder_hidden_states": torch.randn(2, 5 if profile == "text" else 512, 24),
      "timestep": torch.tensor([7, 31]),
    }
    if profile == "image":
      inputs["encoder_hidden_states_image"] = torch.randn(2, 16, 20)
    if profile == "paired":
      # Default zeros would hide a dropped or reordered positional table.
      image = model.condition_embedder.image_embedder
      if image is None or image.pos_embed is None:
        raise NumericalConflict("missing Wan paired positions")
      image.pos_embed.normal_(std=0.2)
      inputs["encoder_hidden_states_image"] = torch.randn(4, 7, 20)
  return model, inputs


def wan_image(layer, features: Tensor) -> Tensor:
  def affine(norm, x):
    return rms(x - x.mean(-1, keepdim=True), 1e-5) * norm.weight + norm.bias

  x = features.double()
  if layer.pos_embed is not None:
    x = torch.cat([x[::2], x[1::2]], dim=1) + layer.pos_embed
  net = layer.ff.net
  x = project(net[0].proj, affine(layer.norm1, x))
  # The image projection uses exact GELU, unlike the text and block MLPs.
  x = x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
  return affine(layer.norm2, project(net[2], x))


def wan_attention(layer, x, context, *, phase=None, image=None):
  def heads(t, norm=None):
    # Wan normalizes the entire model width before splitting heads.
    if norm is not None:
      t = rms(t, 1e-6) * norm.weight
    return t.unflatten(-1, (2, 16)).transpose(1, 2)

  q = heads(project(layer.to_q, x), layer.norm_q)
  keys = project(layer.to_k, context)
  values = project(layer.to_v, context)
  k = heads(keys, layer.norm_k)
  if phase is not None:
    q, k = rotated(q, phase), rotated(k, phase)
  out, _ = attend(q, k, heads(values), torch.tensor(True))
  projections = {} if phase is not None else {"text_k": keys, "text_v": values}
  if image is not None:
    keys = project(layer.add_k_proj, image)
    values = project(layer.add_v_proj, image)
    projections.update(image_k=keys, image_v=values)
    # Each modality has its own softmax denominator.
    extra, _ = attend(q, heads(keys, layer.norm_added_k), heads(values), torch.tensor(True))
    out = out + extra
  return project(layer.to_out[0], out), projections


def wan_reference(weights, inputs: dict[str, Tensor]):
  latent = inputs["hidden_states"].double()
  conv = weights.patch_embedding
  patches = latent.unfold(3, 2, 2).unfold(4, 2, 2)
  grid = torch.einsum("bctyxij,ocij->btyxo", patches, conv.weight[:, :, 0]) + conv.bias
  batch, frames, height, width, _ = grid.shape
  x = grid.flatten(1, 3)
  coords = torch.cartesian_prod(torch.arange(frames), torch.arange(height), torch.arange(width))
  phase = axial_phase(coords, (8, 4, 4))
  expected = {
    "patches": grid.movedim(-1, 1),
    "cos": phase.real.repeat_interleave(2, -1)[None, :, None],
    "sin": phase.imag.repeat_interleave(2, -1)[None, :, None],
  }
  embed = weights.condition_embedder
  time = scalar_embedding(embed.time_embedder, inputs["timestep"])
  mod = project(embed.time_proj, F.silu(time))
  caption = embed.text_embedder
  text = project(caption.linear_1, inputs["encoder_hidden_states"].double())
  text = project(caption.linear_2, gelu(text))
  expected.update(time=time, modulation=mod, caption=text)
  image = None
  if "encoder_hidden_states_image" in inputs:
    image = wan_image(embed.image_embedder, inputs["encoder_hidden_states_image"])
    expected["image"] = image

  for i, block in enumerate(weights.blocks):
    key = f"block.{i}."
    factors = mod.reshape(batch, 6, -1) + block.scale_shift_table
    shift, scale, gate, ff_shift, ff_scale, ff_gate = factors.chunk(6, 1)
    query = normalized(x) * (1 + scale) + shift
    local, _ = wan_attention(block.attn1, query, query, phase=phase)
    x = x + gate * local
    query = normalized(x) * block.norm2.weight + block.norm2.bias
    cross, projections = wan_attention(block.attn2, query, text, image=image)
    x = x + cross
    ff = block.ffn.net
    update = project(ff[2], gelu(project(ff[0].proj, normalized(x) * (1 + ff_scale) + ff_shift)))
    x = x + ff_gate * update
    expected[key + "self"] = local
    expected.update({key + name: t for name, t in projections.items()})
    expected[key + "cross"] = cross
    expected[key + "ff"] = update
    expected[key + "output"] = x

  shift, scale = (time[:, None] + weights.scale_shift_table).chunk(2, 1)
  rows = project(weights.proj_out, normalized(x) * (1 + scale) + shift)
  expected["projection"] = rows
  # Rearrange each frame's four neighbors independently of the model's 3D permutation.
  pixels = rows.reshape(batch * frames, height, width, 4, 4).permute(0, 4, 3, 1, 2)
  decoded = F.pixel_shuffle(pixels.flatten(1, 2), 2)
  expected["sample"] = decoded.unflatten(0, (batch, frames)).transpose(1, 2)
  return expected


def wan_eager(model, inputs):
  with observations() as (seen, observe):
    observe(model.patch_embedding, "patches")
    observe(model.rope, "cos", "sin")
    embed = model.condition_embedder
    observe(embed.time_embedder, "time")
    observe(embed.time_proj, "modulation")
    observe(embed.text_embedder, "caption")
    if embed.image_embedder is not None:
      observe(embed.image_embedder, "image")
    for i, block in enumerate(model.blocks):
      key = f"block.{i}."
      observe(block.attn1, key + "self")
      observe(block.attn2.to_k, key + "text_k")
      observe(block.attn2.to_v, key + "text_v")
      if embed.image_embedder is not None:
        observe(block.attn2.add_k_proj, key + "image_k")
        observe(block.attn2.add_v_proj, key + "image_v")
      observe(block.attn2, key + "cross")
      observe(block.ffn, key + "ff")
      observe(block, key + "output")
    observe(model.proj_out, "projection")
    seen["sample"] = model(**inputs).sample
  return seen


@torch.no_grad()
def measure_wan(profile: str, *, exported: bool = False):
  errors = {}
  row = {
    "family": "wan",
    "profile": profile,
    "seed": 626,
    "mode": "export" if exported else "eager",
    "max_absolute_errors": errors,
  }
  try:
    import diffusers

    row["diffusers"] = diffusers.__version__
    model, inputs = wan_fixture(profile)
    if len(model.blocks) != 2:
      raise NumericalConflict("unexpected Wan depth")
    image = model.condition_embedder.image_embedder
    if (image is not None) != (profile != "text"):
      raise NumericalConflict("unexpected Wan image embedding")
    if image is not None and (image.pos_embed is not None) != (profile == "paired"):
      raise NumericalConflict("unexpected Wan paired positions")
    for i, block in enumerate(model.blocks):
      layer = block.attn2
      if any((p is not None) != (profile != "text") for p in (layer.add_k_proj, layer.add_v_proj)):
        raise NumericalConflict(f"block.{i}.added_kv: inconsistent Wan projections")
    shapes: dict[str, tuple[int, ...]] = {
      "hidden_states": (2, 4, 3, 4, 6),
      "encoder_hidden_states": (2, 5 if profile == "text" else 512, 24),
      "timestep": (2,),
    }
    if profile != "text":
      shapes["encoder_hidden_states_image"] = (2, 16, 20) if profile == "image" else (4, 7, 20)
    check_inputs(inputs, shapes, timestep_dtype=torch.long)
    row.update(
      config_sha256=hashlib.sha256(model.to_json_string().encode()).hexdigest(),
      latent_shape=list(inputs["hidden_states"].shape),
      caption_shape=list(inputs["encoder_hidden_states"].shape),
      image_shape=list(inputs["encoder_hidden_states_image"].shape) if profile != "text" else None,
      timesteps=inputs["timestep"].tolist(),
    )
    expected = wan_reference(deepcopy(model).double(), inputs)
    if exported:
      actual = {
        "sample": replay_denoiser(
          model, inputs, wan_config(profile), height=32, width=48, num_frames=9
        )
      }
      expected = {"sample": expected["sample"]}
    else:
      actual = wan_eager(model, inputs)
    for name, target in expected.items():
      errors[name] = compare(name, actual.get(name), target)
    row.update(status="verified", sample_shape=list(actual["sample"].shape))
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (RuntimeError, ValueError, ImportError, KeyError) as exc:
    row.update(status="unknown", reason=str(exc))
  return row


AUDIO_CONFIG: dict[str, Any] = {
  "sample_size": 17,
  "in_channels": 8,
  "out_channels": 8,
  "num_layers": 2,
  "num_attention_heads": 4,
  "attention_head_dim": 16,
  "cross_attention_dim": 32,
  "cross_attention_input_dim": 24,
  "global_states_input_dim": 48,
  "time_proj_dim": 16,
}


def audio_fixture(kv: int, length: int) -> tuple[Any, dict[str, Tensor]]:
  from diffusers.models.transformers.stable_audio_transformer import StableAudioDiTModel

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(629)
    model = StableAudioDiTModel(**AUDIO_CONFIG, num_key_value_attention_heads=kv).eval().float()
    # The pipeline appends start and end embeddings as tokens for cross-attention
    # and concatenates them along the feature axis for the global prefix.
    text = torch.randn(2, 5, 24)
    start, end = torch.randn(2, 2, 1, 24).unbind(0)
    inputs = {
      "hidden_states": torch.randn(2, 8, length),
      "timestep": torch.tensor([0.125, 0.875]),
      "encoder_hidden_states": torch.cat([text, start, end], 1),
      "global_hidden_states": torch.cat([start, end], 2),
    }
  return model, inputs


def audio_attention(layer, x, context, phase=None):
  def heads(linear, data):
    return project(linear, data).unflatten(-1, (-1, 16)).transpose(1, 2)

  def rotate(t):
    # Split-half pairs occupy only the first eight channels of each head.
    if phase is None:
      return t
    pairs = torch.complex(t[..., :4], t[..., 4:8]) * phase
    return torch.cat([pairs.real, pairs.imag, t[..., 8:]], -1)

  q = rotate(heads(layer.to_q, x))
  k = rotate(heads(layer.to_k, context))
  v = heads(layer.to_v, context)
  out, _ = attend(q, k, v, torch.tensor(True))
  return project(layer.to_out[0], out)


def audio_reference(weights, inputs: dict[str, Tensor], rotary: bool):
  def condition(layers, x):
    return project(layers[2], F.silu(project(layers[0], x)))

  def norm(layer, x):
    return rms(x - x.mean(-1, keepdim=True), 1e-5) * layer.weight + layer.bias

  angles = 2 * math.pi * torch.outer(inputs["timestep"].double(), weights.time_proj.weight)
  fourier = torch.cat([angles.cos(), angles.sin()], -1)
  time = condition(weights.timestep_proj, fourier)
  duration = condition(weights.global_proj, inputs["global_hidden_states"].double())
  context = condition(weights.cross_attention_proj, inputs["encoder_hidden_states"].double())
  # Both residual convolutions are pointwise channel maps.
  frames = inputs["hidden_states"].double().transpose(1, 2)
  latent = project(weights.proj_in, frames + frames @ weights.preprocess_conv.weight[:, :, 0].T)
  x = torch.cat([duration + time[:, None], latent], 1)
  expected = {
    "fourier": fourier,
    "time": time,
    "global": duration,
    "context": context,
    "latent": latent,
  }
  phase = None
  if rotary:
    phase = axial_phase(torch.arange(x.size(1))[:, None], (8,))
    expected.update(cos=phase.real.repeat(1, 2), sin=phase.imag.repeat(1, 2))

  for i, block in enumerate(weights.transformer_blocks):
    key = f"block.{i}."
    query = norm(block.norm1, x)
    local = audio_attention(block.attn1, query, query, phase)
    x = x + local
    cross = audio_attention(block.attn2, norm(block.norm2, x), context)
    x = x + cross
    net = block.ff.net
    value, gate = project(net[0].proj, norm(block.norm3, x)).chunk(2, -1)
    update = project(net[2], value * F.silu(gate))
    x = x + update
    expected[key + "self"] = local
    expected[key + "cross"] = cross
    expected[key + "ff"] = update
    expected[key + "output"] = x

  rows = project(weights.proj_out, x)
  expected["projection"] = rows
  frames = rows[:, 1:]
  expected["sample"] = (frames + frames @ weights.postprocess_conv.weight[:, :, 0].T).transpose(
    1, 2
  )
  return expected


def audio_eager(model, inputs, rotary: bool):
  from diffusers.models.embeddings import get_1d_rotary_pos_embed

  with observations() as (seen, observe):
    observe(model.time_proj, "fourier")
    observe(model.timestep_proj, "time")
    observe(model.global_proj, "global")
    observe(model.cross_attention_proj, "context")
    observe(model.proj_in, "latent")
    for i, block in enumerate(model.transformer_blocks):
      observe(block.attn1, f"block.{i}.self")
      observe(block.attn2, f"block.{i}.cross")
      observe(block.ff, f"block.{i}.ff")
      observe(block, f"block.{i}.output")
    observe(model.proj_out, "projection")
    embedding = None
    if rotary:
      embedding = get_1d_rotary_pos_embed(
        model.config.attention_head_dim // 2,
        inputs["hidden_states"].size(2) + 1,
        use_real=True,
        repeat_interleave_real=False,
      )
      seen["cos"], seen["sin"] = embedding
    (seen["sample"],) = model(**inputs, rotary_embedding=embedding, return_dict=False)
  return seen


@torch.no_grad()
def measure_audio(kv: int, length: int, *, rotary: bool = False, exported: bool = False):
  errors = {}
  row = {
    "family": "stable_audio",
    "seed": 629,
    "mode": "export" if exported else "eager",
    "cross_kv_heads": kv,
    "rotary_width": 8 if rotary else 0,
    "max_absolute_errors": errors,
  }
  try:
    import diffusers

    row["diffusers"] = diffusers.__version__
    if rotary and exported:
      raise ValueError("Stable Audio component export has no rotary input")
    model, inputs = audio_fixture(kv, length)
    if len(model.transformer_blocks) != 2:
      raise NumericalConflict("unexpected Stable Audio depth")
    config = dict(AUDIO_CONFIG, num_key_value_attention_heads=kv)
    for key, value in config.items():
      if model.config.get(key) != value:
        raise NumericalConflict(f"{key}: unexpected Stable Audio configuration")
    for i, block in enumerate(model.transformer_blocks):
      for layer, count in ((block.attn1, 4), (block.attn2, kv)):
        if layer.heads != 4 or any(p.out_features != count * 16 for p in (layer.to_k, layer.to_v)):
          raise NumericalConflict(f"block.{i}: inconsistent attention heads")
    check_inputs(
      inputs,
      {
        "hidden_states": (2, 8, length),
        "timestep": (2,),
        "encoder_hidden_states": (2, 7, 24),
        "global_hidden_states": (2, 1, 48),
      },
    )
    context = inputs["encoder_hidden_states"]
    duration = inputs["global_hidden_states"]
    if not torch.equal(context[:, -2:].flatten(1), duration[:, 0]):
      raise NumericalConflict("duration: inconsistent global and cross-attention inputs")
    row.update(
      config_sha256=hashlib.sha256(model.to_json_string().encode()).hexdigest(),
      latent_shape=list(inputs["hidden_states"].shape),
      context_shape=list(context.shape),
      global_shape=list(duration.shape),
      timesteps=inputs["timestep"].tolist(),
    )
    expected = audio_reference(deepcopy(model).double(), inputs, rotary)
    if exported:
      actual = {"sample": replay_denoiser(model, inputs, config, num_frames=length)}
      expected = {"sample": expected["sample"]}
    else:
      actual = audio_eager(model, inputs, rotary)
    for name, target in expected.items():
      errors[name] = compare(name, actual.get(name), target)
    row.update(status="verified", sample_shape=list(actual["sample"].shape))
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (RuntimeError, ValueError, ImportError, KeyError) as exc:
    row.update(status="unknown", reason=str(exc))
  return row


def duration_projection(model, raw, config, exported):
  if not exported:
    return model(**raw)
  prepared = prepare_diffusers_config_dict(
    config,
    cls_name="StableAudioProjectionModel",
    component="projection_model",
    batch_size=2,
    seq_len=5,
    dtype_override="float32",
  )
  prepared.wrapper.load_state_dict(deepcopy(model.state_dict()), assign=True)
  actual = replay_program(prepared, raw, "projection")
  if list(actual) != prepared.output_names:
    raise NumericalConflict("projection: exported output order")
  return actual


def duration_reference(model, raw, config):
  def seconds(branch, times):
    low, high = config["min_value"], config["max_value"]
    t = (times.double().clamp(low, high) - low) / (high - low)
    basis, linear = branch.time_positional_embedding
    angle = math.tau * torch.outer(t, basis.weights)
    # This embedding includes the normalized scalar, then sine before cosine.
    features = torch.cat([t[:, None], angle.sin(), angle.cos()], -1)
    return project(linear, features)[:, None]

  text = raw["text_hidden_states"].double()
  if config["text_encoder_dim"] != config["conditioning_dim"]:
    text = project(model.text_projection, text)
  return {
    "text_hidden_states": text,
    "seconds_start_hidden_states": seconds(model.start_number_conditioner, raw["start_seconds"]),
    "seconds_end_hidden_states": seconds(model.end_number_conditioner, raw["end_seconds"]),
  }


@torch.no_grad()
def measure_duration(width: int, *, exported: bool = False):
  errors = {}
  row = {
    "family": "stable_audio_duration",
    "seed": 633,
    "denoiser_seed": 629,
    "mode": "export" if exported else "eager",
    "text_width": width,
    "max_absolute_errors": errors,
  }
  try:
    import diffusers
    from diffusers.models.condition_embedders.condition_embedder_stable_audio import (
      StableAudioProjectionModel,
    )

    row["diffusers"] = diffusers.__version__
    cfg = {"text_encoder_dim": width, "conditioning_dim": 24, "min_value": 2, "max_value": 34}
    with torch.random.fork_rng(devices=[]):
      torch.default_generator.manual_seed(633)
      model = StableAudioProjectionModel(**cfg).eval()
      raw = {
        "text_hidden_states": torch.randn(2, 5, width),
        "start_seconds": torch.tensor([2.0, 8.5]),
        "end_seconds": torch.tensor([17.25, 34.0]),
      }
    denoiser, inputs = audio_fixture(2, 11)
    row.update(
      start_seconds=raw["start_seconds"].tolist(),
      end_seconds=raw["end_seconds"].tolist(),
      config_sha256=hashlib.sha256(model.to_json_string().encode()).hexdigest(),
      denoiser_config_sha256=hashlib.sha256(denoiser.to_json_string().encode()).hexdigest(),
    )
    expected = duration_reference(deepcopy(model).double(), raw, cfg)
    actual = duration_projection(model, raw, cfg, exported)
    for name, target in expected.items():
      errors[name] = compare(name, actual.get(name), target)
    if list(actual) != list(expected):
      raise NumericalConflict("projection: wrong output order")

    text, start, end = expected.values()
    times = torch.stack([start[:, 0], end[:, 0]], 1)
    reference_inputs = {
      **inputs,
      "encoder_hidden_states": torch.cat([text, times], 1),
      "global_hidden_states": times.reshape(2, 1, 48),
    }
    sample = audio_reference(deepcopy(denoiser).double(), reference_inputs, False)["sample"]
    text, start, end = actual.values()
    inputs["encoder_hidden_states"] = torch.cat([text, start, end], 1)
    inputs["global_hidden_states"] = torch.cat([start, end], 2)
    for name in ("encoder_hidden_states", "global_hidden_states"):
      errors[name] = compare(name, inputs[name], reference_inputs[name])
    if exported:
      config = dict(AUDIO_CONFIG, num_key_value_attention_heads=2)
      result = replay_denoiser(denoiser, inputs, config, num_frames=11)
    else:
      (result,) = denoiser(**inputs, return_dict=False)
    errors["sample"] = compare("sample", result, sample)
    row.update(status="verified", sample_shape=list(result.shape))
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (RuntimeError, ValueError, ImportError, KeyError) as exc:
    row.update(status="unknown", reason=str(exc))
  return row


@torch.no_grad()
def measure_flux_schedule(guided: bool):
  errors = {}
  row = {
    "family": "flux",
    "mode": "flow_match_euler",
    "guided": guided,
    "seed": 624,
    "phase_dtype": "float32",
    "max_absolute_errors": errors,
  }
  try:
    import diffusers
    from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
      FlowMatchEulerDiscreteScheduler,
    )

    model, inputs = flux_fixture(guided)
    weights = deepcopy(model).double()
    scheduler: Any = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    # Unequal intervals expose a stale index or a constant step size.
    levels = torch.tensor([1.0, 0.75, 0.25, 0.0], dtype=torch.float64)
    scheduler.set_timesteps(sigmas=levels[:-1].tolist(), device="cpu")
    row.update(
      diffusers=diffusers.__version__,
      config_sha256=hashlib.sha256(model.to_json_string().encode()).hexdigest(),
      scheduler_sha256=hashlib.sha256(scheduler.to_json_string().encode()).hexdigest(),
      sigmas=levels.tolist(),
    )
    errors["timesteps"] = compare("timesteps", scheduler.timesteps, levels[:-1] * 1000)
    errors["sigmas"] = compare("sigmas", scheduler.sigmas, levels)
    latent = inputs["hidden_states"]
    expected = latent.double()
    for i, t in enumerate(scheduler.timesteps):
      stage = f"step.{i + 1}."
      # Recompute the whole trajectory from the initial latent, never from the observed update.
      ref = {**inputs, "hidden_states": expected, "timestep": levels[i].float().expand(2)}
      velocity = flux_reference(weights, ref, fp32_phase=True)["sample"]
      expected = expected + (levels[i + 1] - levels[i]) * velocity
      inputs.update(hidden_states=latent, timestep=t.expand(2) / 1000)
      (prediction,) = model(**inputs, return_dict=False)
      errors[stage + "prediction"] = compare(stage + "prediction", prediction, velocity)
      (latent,) = scheduler.step(prediction, t, latent, return_dict=False)
      errors[stage + "latent"] = compare(stage + "latent", latent, expected)
    row.update(status="verified", sample_shape=list(latent.shape))
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (RuntimeError, ValueError, ImportError, KeyError) as exc:
    row.update(status="unknown", reason=str(exc))
  return row


if __name__ == "__main__":
  profiles = [
    measure(8),
    measure(12),
    measure(12, masked=True),
    measure(8, exported=True),
    measure(12, exported=True),
    measure(12, sized=True),
    measure(12, sized=True, exported=True),
    *(
      measure_flux(guided, exported=exported)
      for guided in (False, True)
      for exported in (False, True)
    ),
    *(
      measure_wan(profile, exported=exported)
      for profile in ("text", "image", "paired")
      for exported in (False, True)
    ),
    *(
      measure_audio(kv, length, rotary=rotary, exported=exported)
      for kv, length in ((4, 8), (2, 11), (1, 17))
      for rotary, exported in ((False, False), (True, False), (False, True))
    ),
    *(measure_duration(width, exported=run) for width in (24, 32) for run in (False, True)),
    *(measure_flux_schedule(guided) for guided in (False, True)),
  ]
  counts = Counter(row["status"] for row in profiles)
  report = {
    "scope": "synthetic_cpu_diffusion_transformers",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "profiles": profiles,
    "counts": counts,
  }
  print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
  raise SystemExit(int(counts["verified"] != len(profiles)))
