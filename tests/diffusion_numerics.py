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
