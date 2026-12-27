"""Offline, zero-weight probes of official generative model interfaces."""

import math
from typing import Any

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode


class _Edges(TorchDispatchMode):
  """Retain actual producers at component boundaries, excluding unrelated model internals."""

  def __init__(self):
    super().__init__()
    self.record = True
    self.ops = {}
    self.writes = []

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if self.record:
      if func is torch.ops.aten.copy_.default:
        self.writes.append(args)
      elif isinstance(out, torch.Tensor) and func not in (
        torch.ops.aten.index_fill_.int_Scalar,
        torch.ops.aten.index_put_.default,
      ):
        self.ops[out] = (func, args, kwargs or {})
      elif func is torch.ops.aten.unbind.int:
        for i, item in enumerate(out):
          self.ops[item] = (func, (args[0], *args[1:], i), kwargs or {})
    return out

  def source(self, out, op, stage, *tail):
    func, args, kw = self.ops.get(out, (None, (), {}))
    # Factory outputs may be detached before their first use under no_grad.
    if func is torch.ops.aten.detach.default and op in (
      torch.ops.aten.zeros.default,
      torch.ops.aten.empty_like.default,
      torch.ops.aten.ones.default,
      torch.ops.aten.new_zeros.default,
      torch.ops.aten.full.default,
      torch.ops.aten.arange.start,
      torch.ops.aten.zeros_like.default,
    ):
      func, args, kw = self.ops.get(args[0], (None, (), {}))
    if (
      func is not op
      or len(args) != 1 + len(tail)
      or kw.get("alpha", 1) != 1
      or any(
        a is not b if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor) else a != b
        for a, b in zip(args[1:], tail)
      )
    ):
      raise ValueError(f"{stage} expected {op}")
    return args[0]

  def pair(self, out, op, stage):
    func, args, kw = self.ops.get(out, (None, (), {}))
    if func is not op or len(args) != 2 or kw.get("alpha", 1) != 1:
      raise ValueError(f"{stage} expected {op}")
    return args


def _flux_update(edges, scheduler, i, time, result, prediction, sample):
  aten = torch.ops.aten
  stage = f"Euler step {i}"
  if (
    scheduler.step_index != i + 1
    or result.dtype != sample.dtype
    or prediction.shape != sample.shape
  ):
    raise ValueError(f"{stage} incompatible output")
  if edges.source(time, aten.unbind.int, "scheduler timestep", i) is not scheduler.timesteps:
    raise ValueError("scheduler timestep source")
  times = edges.source(scheduler.timesteps, aten.mul.Tensor, "scheduler timestep", 1000)
  cpu = edges.source(times, aten._to_copy.default, "scheduler sigmas")
  sigmas = edges.source(scheduler.sigmas, aten.cat.default, "scheduler sigmas")
  if len(sigmas) != 2 or sigmas[0] is not times:
    raise ValueError("scheduler sigma source")
  terminal = sigmas[1]
  if (
    cpu.is_meta
    or cpu.tolist() != [1.0, 0.375]
    or edges.source(terminal, aten.zeros.default, "scheduler terminal sigma") != [1]
  ):
    raise ValueError("scheduler sigmas")
  total = edges.source(result, aten._to_copy.default, stage)
  base, delta = edges.pair(total, aten.add.Tensor, stage)
  if total.dtype != torch.float32:
    raise ValueError(f"{stage} addition")
  if edges.source(base, aten._to_copy.default, stage) is not sample or base.dtype != torch.float32:
    raise ValueError(f"{stage} sample")
  dt = edges.source(delta, aten.mul.Tensor, stage, prediction)
  args = edges.pair(dt, aten.sub.Tensor, stage)
  for value, index in zip(args, (i + 1, i), strict=True):
    if edges.source(value, aten.select.int, stage, 0, index) is not scheduler.sigmas:
      raise ValueError(f"{stage} sigma source")


@torch.no_grad()
def flux_pipeline(files: dict, *, height: int, width: int) -> dict:
  """Probe FLUX.1-schnell with synthetic IDs, packed latents and a two-step schedule."""
  from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
  from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
  from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
  from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
  )
  from transformers import CLIPTextConfig, CLIPTextModel, T5Config, T5EncoderModel

  index = files["model_index.json"]
  if (
    index.get("_class_name") != "FluxPipeline"
    or min(height, width) < 32
    or height % 16
    or width % 16
  ):
    raise ValueError("expected FluxPipeline and dimensions divisible by 16, at least 32")
  for role, cls in (
    ("text_encoder", CLIPTextModel),
    ("text_encoder_2", T5EncoderModel),
    ("transformer", FluxTransformer2DModel),
    ("vae", AutoencoderKL),
    ("scheduler", FlowMatchEulerDiscreteScheduler),
  ):
    library = "transformers" if role.startswith("text_encoder") else "diffusers"
    if index.get(role) != [library, cls.__name__]:
      raise ValueError(f"unexpected FluxPipeline {role}")
  vae_cfg = files["vae/config.json"]
  cfg = files["transformer/config.json"]
  scale, shift = vae_cfg.get("scaling_factor"), vae_cfg.get("shift_factor")
  if (
    vae_cfg.get("_class_name") != "AutoencoderKL"
    or not all(type(x) in (int, float) and math.isfinite(x) for x in (scale, shift))
    or scale <= 0
    or vae_cfg.get("latent_channels") != 16
  ):
    raise ValueError("invalid FLUX VAE")
  if cfg.get("_class_name") != "FluxTransformer2DModel" or cfg.get("guidance_embeds"):
    raise ValueError("expected guidance-free FLUX transformer")
  with torch.device("meta"):
    clip = (
      CLIPTextModel(CLIPTextConfig.from_dict(files["text_encoder/config.json"])).eval().bfloat16()
    )
    t5 = T5EncoderModel(T5Config.from_dict(files["text_encoder_2/config.json"])).eval().bfloat16()
    tr: Any = FluxTransformer2DModel.from_config(cfg)
    vae: Any = AutoencoderKL.from_config(vae_cfg)
    ids = torch.zeros(1, 8, dtype=torch.long)
    pooled = clip(ids).pooler_output
    text = t5(ids).last_hidden_state
    latent = torch.empty(1, height * width // 256, 64, dtype=torch.bfloat16)
  if pooled is None or pooled.shape != (1, 768) or text.shape != (1, 8, 4096):
    raise ValueError("missing FLUX text features")
  scheduler: Any = FlowMatchEulerDiscreteScheduler()
  # Diffusers accepts precomputed embeddings without either tokenizer.
  prompt_inputs: dict[str, Any] = {"tokenizer": None, "tokenizer_2": None}
  pipe: Any = FluxPipeline(
    scheduler=scheduler,
    vae=vae.eval().bfloat16(),
    transformer=tr.eval().bfloat16(),
    text_encoder=clip,
    text_encoder_2=t5,
    **prompt_inputs,
  )
  pipe.set_progress_bar_config(disable=True)
  edges = _Edges()
  aten = torch.ops.aten
  seen = {}
  steps = 0
  current = latent

  def capture(layer, args):
    if layer in seen:
      raise ValueError("duplicate FLUX projection")
    seen[layer] = args[0]
    if layer is tr.time_text_embed:
      edges.record = False

  def predicted(_, args, out):
    edges.record = True
    seen[tr] = out[0]

  for layer in (
    tr.x_embedder,
    tr.time_text_embed,
    tr.time_text_embed.text_embedder,
    tr.context_embedder,
  ):
    layer.register_forward_pre_hook(capture)
  tr.register_forward_hook(predicted)
  step = scheduler.step

  def check_step(prediction, time, sample, **kwargs):
    nonlocal current, steps
    if seen.get(tr.x_embedder) is not current or sample is not current:
      raise ValueError("substituted FLUX sample")
    if seen.get(tr) is not prediction:
      raise ValueError("substituted FLUX prediction")
    if seen.get(tr.time_text_embed.text_embedder) is not pooled:
      raise ValueError("substituted pooled_projections")
    if seen.get(tr.context_embedder) is not text:
      raise ValueError("substituted encoder_hidden_states")
    t = edges.source(seen.get(tr.time_text_embed), aten.mul.Tensor, "timestep", 1000)
    t = edges.source(t, aten.div.Tensor, "timestep", 1000)
    t = edges.source(t, aten._to_copy.default, "timestep")
    if edges.source(t, aten.expand.default, "timestep", [1]) is not time:
      raise ValueError("wrong scheduler timestep")
    result = step(prediction, time, sample, **kwargs)
    _flux_update(edges, scheduler, steps, time, result[0], prediction, sample)
    current = result[0]
    steps += 1
    seen.clear()
    return result

  scheduler.step = check_step
  h, w = height // 8, width // 8

  def decoder(_, args):
    if steps != 2 or seen or args[0].shape != (1, 16, h, w):
      raise ValueError("VAE decoder input")
    x = edges.source(args[0], aten.add.Tensor, "VAE shift", shift)
    x = edges.source(x, aten.div.Tensor, "VAE scale", scale)
    x = edges.source(x, aten._unsafe_view.default, "VAE unpack", [1, 16, h, w])
    x = edges.source(x, aten.clone.default, "VAE unpack")
    x = edges.source(x, aten.permute.default, "VAE patches", [0, 3, 1, 4, 2, 5])
    if (
      edges.source(x, aten.view.default, "VAE patches", [1, h // 2, w // 2, 16, 2, 2])
      is not current
    ):
      raise ValueError("VAE stale sample")
    seen[vae] = args[0]
    edges.record = False

  def decoded(_, args, out):
    seen[vae.decoder] = out
    edges.record = True

  vae.decoder.register_forward_pre_hook(decoder)
  vae.decoder.register_forward_hook(decoded)
  with edges:
    image = pipe(
      prompt_embeds=text,
      pooled_prompt_embeds=pooled,
      height=height,
      width=width,
      latents=latent,
      sigmas=[1.0, 0.375],
      output_type="pt",
    ).images
  if vae not in seen or image.shape != (1, 3, height, width):
    raise ValueError("missing VAE decoder or wrong output")
  pixels = edges.source(image, aten.clamp.default, "VAE output", 0, 1)
  pixels = edges.source(pixels, aten.add.Tensor, "VAE output", 0.5)
  if edges.source(pixels, aten.mul.Tensor, "VAE output", 0.5) is not seen.get(vae.decoder):
    raise ValueError("substituted VAE decoder output")
  return {
    "scheduler": type(scheduler).__name__,
    "synthetic_sigmas": [1.0, 0.375, 0.0],
    "packed": list(latent.shape),
    "decoder_input": list(seen[vae].shape),
    "image": list(image.shape),
  }


def _wan_rotation(edges, rotated, projected, tables, writes, stage):
  """Verify the two interleaved writes for one Q or K rotation."""
  aten = torch.ops.aten
  source = edges.source(rotated, aten.empty_like.default, stage)
  shape = list(rotated.shape)
  if edges.source(source, aten.view.default, stage, shape) is not projected:
    raise ValueError(f"{stage} wrong projection")
  for parity, (dest, term) in enumerate(writes):
    if edges.source(dest, aten.slice.Tensor, stage, 3, parity, 2**63 - 1, 2) is not rotated:
      raise ValueError(f"{stage} rotary destination")
    parts = edges.pair(term, (aten.sub.Tensor, aten.add.Tensor)[parity], stage)
    for part, product in enumerate(parts):
      pair = edges.pair(product, aten.mul.Tensor, stage)
      halves = edges.source(pair[0], aten.unbind.int, stage, -1, part)
      if edges.source(halves, aten.view.default, stage, [*shape[:-1], 64, 2]) is not source:
        raise ValueError(f"{stage} rotary pairs")
      trig = parity ^ part
      if edges.source(pair[1], aten.slice.Tensor, stage, 3, trig, 2**63 - 1, 2) is not tables[trig]:
        raise ValueError(f"{stage} rotary table")


def _wan_attention(model, edges, grid, heads):
  from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

  tokens = math.prod(grid)
  # Materialize only deterministic position buffers. The official module still runs in forward.
  rope = model.rope
  cpu = WanRotaryPosEmbed(128, (1, 2, 2), rope.max_seq_len)
  rope.freqs_cos, rope.freqs_sin = cpu.freqs_cos, cpu.freqs_sin
  coordinates = torch.cartesian_prod(*(torch.arange(n) for n in grid))
  angles = []
  for axis, width in enumerate((44, 42, 42)):
    frequency = 10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
    angles.append(coordinates[:, axis, None] * frequency)
  phase = torch.cat(angles, dim=1).repeat_interleave(2, dim=1).view(1, tokens, 1, 128)
  tables = []

  def positions(_, args, out):
    if checks.count == len(model.blocks):
      tables.clear()
      checks.count = 0
      checks.cross_count = 0
    if tables or args[0].shape != (1, 16, grid[0], 8, 12) or len(out) != 2:
      raise ValueError("Wan rotary grid")
    for actual, expected in zip(out, (phase.cos(), phase.sin())):
      if (
        actual.is_meta
        or actual.shape != expected.shape
        or not torch.allclose(actual.float(), expected.float(), rtol=0, atol=5e-7)
      ):
        raise ValueError("Wan rotary coordinates")
      tables.append(actual.to("meta"))
    return tuple(tables)

  rope.register_forward_hook(positions)
  projected = {}

  class Attention(TorchFunctionMode):
    count = 0
    cross_count = 0
    context = None
    active = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
      kw = kwargs or {}
      if self.active is not None and func is torch.nn.functional.scaled_dot_product_attention:
        layer = self.active
        cross = layer.is_cross_attention
        stage = f"Wan cross-attention {self.cross_count}" if cross else f"Wan block {self.count}"
        if (
          len(edges.writes) != (0 if cross else 4)
          or kw.get("attn_mask") is not None
          or kw.get("is_causal")
          or kw.get("dropout_p")
          or kw.get("scale") not in (None, 128**-0.5)
        ):
          raise ValueError(f"{stage} global attention")
        for i, (name, owner) in enumerate(
          zip(("query", "key", "value"), (layer.norm_q, layer.norm_k, layer.to_v))
        ):
          # Only cross-attention K and V use the eight synthetic text positions.
          shape = [1, 8 if cross and i else tokens, heads, 128]
          x = edges.source(kw.get(name), torch.ops.aten.permute.default, stage, [0, 2, 1, 3])
          if list(x.shape) != shape or owner not in projected:
            raise ValueError(f"{stage} {name} geometry")
          if not cross and i < 2:
            _wan_rotation(
              edges, x, projected[owner], tables, edges.writes[2 * i : 2 * i + 2], stage
            )
          elif edges.source(x, torch.ops.aten.view.default, stage, shape) is not projected[owner]:
            raise ValueError(f"{stage} {name} source")
        if cross:
          self.cross_count += 1
        else:
          self.count += 1
      return func(*args, **kw)

  checks = Attention()

  def begin(layer, args):
    if layer.is_cross_attention:
      if (
        checks.context is None
        or args[1] is not checks.context
        or args[3] is not None
        or checks.cross_count + 1 != checks.count
        or layer is not model.blocks[checks.cross_count].attn2
      ):
        raise ValueError(f"Wan cross-attention {checks.cross_count} conditioning")
    elif (
      checks.count >= len(model.blocks)
      or layer is not model.blocks[checks.count].attn1
      or len(tables) != 2
      or args[3] is None
      or any(args[3][i] is not tables[i] for i in (0, 1))
    ):
      raise ValueError(f"Wan block {checks.count} rotary handoff")
    checks.active = layer
    edges.record = True
    edges.ops.clear()
    edges.writes.clear()
    projected.clear()
    projected[layer] = args[0]

  def projection(module, args, out):
    layer = checks.active
    if layer is None or module in projected:
      raise ValueError(f"Wan block {checks.count} unexpected projection")
    source = {layer.norm_q: layer.to_q, layer.norm_k: layer.to_k}.get(module, layer)
    if layer.is_cross_attention and module in (layer.to_k, layer.to_v):
      if args[0] is not checks.context:
        raise ValueError(f"Wan cross-attention {checks.cross_count} projection input")
    elif args[0] is not projected.get(source):
      raise ValueError(f"Wan block {checks.count} projection source")
    projected[module] = out

  def end(layer, args, out):
    if layer.is_cross_attention:
      if checks.cross_count != checks.count:
        raise ValueError(f"Wan cross-attention {checks.cross_count} missing SDPA")
    elif not checks.count or model.blocks[checks.count - 1].attn1 is not layer:
      raise ValueError(f"Wan block {checks.count} missing self-attention")
    checks.active = None
    edges.record = False

  for block in model.blocks:
    for attn in (block.attn1, block.attn2):
      attn.register_forward_pre_hook(begin)
      attn.register_forward_hook(end)
      for module in (attn.to_q, attn.to_k, attn.to_v, attn.norm_q, attn.norm_k):
        module.register_forward_hook(projection)
  return checks


def _wan_schedule(raw):
  from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

  required = {
    "_class_name": "UniPCMultistepScheduler",
    "flow_shift": 3.0,
    "use_flow_sigmas": True,
    "num_train_timesteps": 1000,
    "predict_x0": True,
    "prediction_type": "flow_prediction",
    "solver_type": "bh2",
    "solver_order": 2,
    "lower_order_final": True,
    "disable_corrector": [],
    "final_sigmas_type": "zero",
    "thresholding": False,
    "use_beta_sigmas": False,
    "use_karras_sigmas": False,
    "use_exponential_sigmas": False,
  }
  if not isinstance(raw, dict) or any(
    type(raw.get(k)) is not type(v) or raw[k] != v for k, v in required.items()
  ):
    raise ValueError("missing or incompatible Wan scheduler configuration")
  scheduler: Any = UniPCMultistepScheduler.from_config(raw)
  if any(scheduler.config.get(k) != v for k, v in raw.items() if not k.startswith("_")):
    raise ValueError("Wan scheduler configuration drift")
  return scheduler


def _wan_update(edges, scheduler, index, previous, history, sample, prediction, result):
  aten = torch.ops.aten
  oldest, recent = history
  # Warm up with one prediction and reduce order again at the terminal sigma.
  order = 1 if index in (0, len(scheduler.timesteps) - 1) else 2
  if scheduler.step_index != index + 1 or scheduler.this_order != order:
    raise ValueError("Wan scheduler order")
  earlier, current = scheduler.model_outputs
  stage = f"Wan history at step {index}"
  if earlier is not recent or current is None:
    raise ValueError(stage)
  original, scaled = edges.pair(current, aten.sub.Tensor, stage)
  if original is not sample:
    raise ValueError(f"Wan sample at step {index}")
  sigma = edges.source(scaled, aten.mul.Tensor, "Wan prediction", prediction)
  if edges.source(sigma, aten.select.int, "Wan sigma", 0, index) is not scheduler.sigmas:
    raise ValueError("Wan sigma source")

  # Both bh2 updates start with the scaled previous sample minus the scaled x0.
  def check_base(out, base, x0, role):
    start, adjustment = edges.pair(out, aten.sub.Tensor, role)
    x, y = edges.pair(start, aten.sub.Tensor, role)
    edges.source(x, aten.mul.Tensor, role, base)
    edges.source(y, aten.mul.Tensor, role, x0)
    return edges.pair(adjustment, aten.mul.Tensor, role)[1]

  def check_difference(residual, old, new, role):
    # Order two contracts a single normalized difference along the history axis.
    product = edges.source(residual, aten.view.default, role, list(sample.shape))
    weights, values = edges.pair(product, aten.mul.Tensor, role)
    values = edges.source(values, aten.permute.default, role, [0, 2, 3, 4, 5, 1])
    slopes = edges.source(values, aten.stack.default, role, 1)
    if len(slopes) != 1 or weights.numel() != 1:
      raise ValueError(f"{role} order")
    difference, ratio = edges.pair(slopes[0], aten.div.Tensor, role)
    if edges.source(difference, aten.sub.Tensor, role, new) is not old or ratio.ndim != 0:
      raise ValueError(f"{role} history")

  if index:
    # A skipped correction has the same base as the previous predictor.
    # Require the new difference of converted outputs in the residual too.
    role = "Wan corrector"
    terms = check_base(scheduler.last_sample, previous, recent, role)
    if index == 1:
      term = edges.source(terms, aten.add.Tensor, role, 0)
    else:
      residual, term = edges.pair(terms, aten.add.Tensor, role)
      check_difference(residual, oldest, recent, role)
    change = edges.pair(term, aten.mul.Tensor, role)[1]
    if edges.source(change, aten.sub.Tensor, role, recent) is not current:
      raise ValueError("Wan corrector history")
  elif scheduler.last_sample is not sample:
    raise ValueError("Wan first sample")
  adjustment = check_base(result, scheduler.last_sample, current, "Wan predictor")
  if order == 2:
    check_difference(adjustment, recent, current, "Wan predictor")
  elif type(adjustment) is not int or adjustment != 0:
    raise ValueError("Wan predictor order")
  return earlier, current


def _wan_vae_input(edges, latent, latest, stats):
  aten = torch.ops.aten
  scaled, mean = edges.pair(latent, aten.add.Tensor, "Wan VAE mean")
  sample, inverse = edges.pair(scaled, aten.div.Tensor, "Wan VAE scale")
  if edges.source(sample, aten._to_copy.default, "Wan VAE sample") is not latest:
    raise ValueError("Wan VAE stale sample")
  std = edges.source(inverse, aten.mul.Tensor, "Wan VAE scale", 1.0)
  std = edges.source(std, aten.reciprocal.default, "Wan VAE scale")
  for name, tensor in (("latents_mean", mean), ("latents_std", std)):
    view = edges.source(tensor, aten._to_copy.default, "Wan VAE statistics")
    source = edges.source(view, aten.view.default, "Wan VAE channels", [1, 16, 1, 1, 1])
    if source.is_meta or not torch.equal(source, stats[name]) or tensor.dtype != torch.bfloat16:
      raise ValueError(f"Wan VAE {name}")


def _wan_frames(edges, video, outputs):
  """Trace the returned batch back through the processor to each decoder chunk."""
  aten = torch.ops.aten
  stage = "Wan video"
  batch = edges.source(video, aten.stack.default, stage)
  if len(batch) != 1:
    raise ValueError("Wan video batch")
  x = edges.source(batch[0], aten.clamp.default, stage, 0, 1)
  x = edges.source(x, aten.add.Tensor, stage, 0.5)
  x = edges.source(x, aten.mul.Tensor, stage, 0.5)
  x = edges.source(x, aten.permute.default, stage, [1, 0, 2, 3])
  x = edges.source(x, aten.select.int, stage, 0, 0)
  x = edges.source(x, aten.clamp.default, stage, -1.0, 1.0)
  for i in range(len(outputs) - 1, 0, -1):
    parts = edges.source(x, aten.cat.default, stage, 2)
    if len(parts) != 2 or parts[1] is not outputs[i]:
      raise ValueError(f"Wan video chunk order at {i}")
    x = parts[0]
  if x is not outputs[0]:
    raise ValueError("Wan video first frame")


@torch.no_grad()
def wan_video(
  files: dict, *, frames: int, guidance_scale: float = 1.0, num_inference_steps: int = 3
) -> dict:
  """Check Wan 2.1 flow updates and VAE decode at 64 × 96 with synthetic conditioning."""
  from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
  from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
  from diffusers.pipelines.wan.pipeline_wan import WanPipeline

  if type(guidance_scale) not in (int, float) or not 1 <= guidance_scale < math.inf:
    raise ValueError("Wan guidance scale must be finite and at least one")
  if type(num_inference_steps) is not int or num_inference_steps < 1:
    raise ValueError("Wan inference steps must be a positive integer")
  index = files["model_index.json"]
  cfg = files["transformer/config.json"]
  vae_cfg = files["vae/config.json"]
  if (
    index.get("_class_name") != "WanPipeline"
    or type(frames) is not int
    or frames < 1
    or index.get("scheduler") != ["diffusers", "UniPCMultistepScheduler"]
    or index.get("transformer") != ["diffusers", "WanTransformer3DModel"]
    or index.get("vae") != ["diffusers", "AutoencoderKLWan"]
    or cfg.get("_class_name") != index["transformer"][1]
    or vae_cfg.get("_class_name") != index["vae"][1]
    or cfg.get("attention_head_dim") != 128
    or cfg.get("patch_size") != [1, 2, 2]
  ):
    raise ValueError("expected Wan 2.1 T2V geometry")
  if (
    vae_cfg.get("temperal_downsample") != [False, True, True]
    or vae_cfg.get("z_dim") != 16
    or vae_cfg.get("scale_factor_temporal", 4) != 4
    or vae_cfg.get("scale_factor_spatial", 8) != 8
  ):
    raise ValueError("Wan VAE compression")
  grid = [frames // 4 + 1, 4, 6]
  if max(grid) > cfg["rope_max_seq_len"]:
    raise ValueError("Wan rotary grid too large")
  scheduler = _wan_schedule(files.get("scheduler/scheduler_config.json"))
  stats = {}
  for name in ("latents_mean", "latents_std"):
    values = vae_cfg.get(name)
    if (
      not isinstance(values, list)
      or len(values) != 16
      or any(
        type(x) not in (float, int) or not math.isfinite(x) or (name == "latents_std" and x <= 0)
        for x in values
      )
    ):
      raise ValueError(f"Wan VAE {name}")
    stats[name] = torch.tensor(values)
  with torch.device("meta"):
    model: Any = WanTransformer3DModel.from_config(cfg)
    vae: Any = AutoencoderKLWan.from_config(vae_cfg)
    prompt = torch.empty(1, 8, 4096, dtype=torch.bfloat16)
    negative = torch.empty_like(prompt) if guidance_scale > 1 else None
    latent = torch.empty(1, 16, grid[0], 8, 12, dtype=torch.float32)
  components: dict[str, Any] = {
    "tokenizer": None,
    "text_encoder": None,
    "vae": vae.eval().bfloat16(),
    "transformer": model.eval().bfloat16(),
    "scheduler": scheduler,
  }
  pipe: Any = WanPipeline(**components)
  pipe.set_progress_bar_config(disable=True)
  edges = _Edges()
  edges.record = False
  attention = _wan_attention(model, edges, grid, cfg["num_attention_heads"])
  # UniPC starts one epsilon below one for finite log-SNR. The zero is a terminal
  # sigma only, never an extra denoising call.
  unshifted = [1 - i * (0.999 / num_inference_steps) for i in range(1, num_inference_steps)]
  sigmas = [1 - 1e-6, *[3 * x / (1 + 2 * x) for x in unshifted]]
  times = [int(1000 * x) for x in sigmas]
  expected = torch.tensor([*sigmas, 0.0])
  links = _Edges()
  aten = torch.ops.aten
  current = latent
  history = (None, None)
  branches = [prompt] if negative is None else [prompt, negative]
  predictions = []
  projection = None
  time = latent_view = clock = None
  orders = []
  calls = []
  step = scheduler.step

  def denoise(_, args, kw):
    nonlocal time, latent_view, clock
    i = len(orders)
    branch = len(predictions)
    if (
      i >= num_inference_steps
      or branch >= len(branches)
      or kw["encoder_hidden_states"] is not branches[branch]
    ):
      raise ValueError(f"Wan conditioning at step {i} branch {branch}")
    if branch and (kw["hidden_states"] is not latent_view or kw["timestep"] is not clock):
      raise ValueError("Wan guidance changed sample or time")
    latent_view, clock = kw["hidden_states"], kw["timestep"]
    attention.context = None
    if (
      links.source(latent_view, aten._to_copy.default, "Wan sample") is not current
      or latent_view.dtype != torch.bfloat16
    ):
      raise ValueError("Wan sample source")
    time = links.source(clock, aten.expand.default, "Wan timestep", [1])
    if links.source(time, aten.unbind.int, "Wan timestep", i) is not scheduler.timesteps:
      raise ValueError("Wan timestep index")
    raw_times = links.source(scheduler.timesteps, aten._to_copy.default, "Wan timestep")
    if (
      raw_times.is_meta
      or raw_times.long().tolist() != times
      or scheduler.timesteps.dtype != torch.int64
    ):
      raise ValueError("Wan timestep values")
    links.record = False

  def condition(_, args, out):
    if (
      attention.context is not None
      or args[0] is not branches[len(predictions)]
      or out.shape != (1, 8, cfg["num_attention_heads"] * 128)
    ):
      raise ValueError("Wan conditioning projection")
    attention.context = out

  def project(_, args, out):
    nonlocal projection
    if projection is not None or out.shape != (1, math.prod(grid), 64):
      raise ValueError("Wan prediction projection")
    projection = out
    links.record = True

  def predicted(_, args, out):
    nonlocal projection
    if attention.cross_count != len(model.blocks):
      raise ValueError("Wan cross-attention missing layer")
    # Flatten width, height and time only after exchanging the patch and channel axes.
    stage = f"Wan prediction at step {len(orders)} branch {len(predictions)}"
    t = grid[0]
    x = links.source(out[0], aten.view.default, stage, [1, 16, t, 8, 12])
    x = links.source(x, aten.view.default, stage, [1, 16, t, 1, 8, 12])
    x = links.source(x, aten._unsafe_view.default, stage, [1, 16, t, 1, 4, 2, 12])
    x = links.source(x, aten.clone.default, stage)
    x = links.source(x, aten.permute.default, stage, [0, 7, 1, 4, 2, 5, 3, 6])
    if (
      projection is None
      or links.source(x, aten.view.default, stage, [1, *grid, 1, 2, 2, -1]) is not projection
    ):
      raise ValueError(f"{stage} projection source")
    projection = None
    predictions.append(out[0])
    calls.append(attention.count)

  def update(model_output, timestep, sample, **kwargs):
    nonlocal current, history
    if sample is not current or timestep is not time:
      raise ValueError("Wan sample or timestep source")
    if len(predictions) != len(branches):
      raise ValueError("Wan guidance missing prediction")
    if negative is None:
      if model_output is not predictions[0]:
        raise ValueError("Wan prediction source")
    else:
      # Classifier-free guidance uses the negative prediction as its base.
      stage = f"Wan guidance at step {len(orders)}"
      positive, uncond = predictions
      base, scaled = links.pair(model_output, aten.add.Tensor, stage)
      delta = links.source(scaled, aten.mul.Tensor, stage, guidance_scale)
      if base is not uncond or links.source(delta, aten.sub.Tensor, stage, uncond) is not positive:
        raise ValueError(f"{stage} prediction source")
    predictions.clear()
    previous = scheduler.last_sample
    result = step(model_output, timestep, sample, **kwargs)
    if scheduler.sigmas.is_meta or not torch.equal(scheduler.sigmas, expected):
      raise ValueError("Wan sigma schedule")
    history = _wan_update(
      links, scheduler, len(orders), previous, history, sample, model_output, result[0]
    )
    current = result[0]
    orders.append(scheduler.this_order)
    return result

  def decoder_input(_, args):
    if len(orders) != num_inference_steps:
      raise ValueError("Wan VAE before final update")
    _wan_vae_input(links, args[0], current, stats)
    links.record = False

  model.register_forward_pre_hook(denoise, with_kwargs=True)
  model.proj_out.register_forward_hook(project)
  model.register_forward_hook(predicted)
  model.condition_embedder.text_embedder.register_forward_hook(condition)
  scheduler.step = update
  vae.post_quant_conv.register_forward_pre_hook(decoder_input)
  chunks = []
  outputs = []
  sequence = []

  def chunk(_, args, kwargs, out):
    i = len(chunks)
    n = 1 if i == 0 else 4
    x = args[0]
    if (
      len(sequence) != 1
      or len(outputs) != i + 1
      or outputs[-1] is not out
      or bool(kwargs.get("first_chunk")) != (i == 0)
      or out.shape != (1, 3, n, 64, 96)
      or x.shape != (1, 16, 1, 8, 12)
      or x.storage_offset() != sequence[0].storage_offset() + i * sequence[0].stride(2)
      or x.untyped_storage() is not sequence[0].untyped_storage()
    ):
      raise ValueError(f"Wan VAE chunk {i}")
    chunks.append(n)
    links.record = True

  vae.post_quant_conv.register_forward_hook(lambda m, args, out: sequence.append(out))
  vae.decoder.register_forward_pre_hook(lambda m, a: setattr(links, "record", False))
  vae.decoder.conv_out.register_forward_hook(lambda m, args, out: outputs.append(out))
  vae.decoder.register_forward_hook(chunk, with_kwargs=True)
  with links, edges, attention:
    video = pipe(
      prompt_embeds=prompt,
      negative_prompt_embeds=negative,
      latents=latent,
      height=64,
      width=96,
      num_frames=frames,
      guidance_scale=guidance_scale,
      num_inference_steps=num_inference_steps,
      output_type="pt",
    ).frames
  if calls != [cfg["num_layers"]] * (num_inference_steps * len(branches)):
    raise ValueError("incomplete Wan self-attention")
  if len(chunks) != grid[0] or video.shape != (1, sum(chunks), 3, 64, 96):
    raise ValueError("Wan VAE duration")
  _wan_frames(links, video, outputs)
  return {
    "grid": grid,
    "self_attention_layers": attention.count,
    "self_attention_calls": sum(calls),
    "cross_attention_calls": len(calls) * attention.cross_count,
    "guidance_scale": guidance_scale,
    "transformer_calls": len(calls),
    "sigmas": scheduler.sigmas.tolist(),
    "timesteps": times,
    "solver_orders": orders,
    "rotary_widths": [44, 42, 42],
    "decoded_chunks": chunks,
    "video": list(video.shape),
  }


def _xvla_conditioning(model, edges, images, mask, seen):
  aten = torch.ops.aten
  vlm = model.vlm
  text = vlm.get_input_embeddings()
  encoder = vlm.language_model.encoder

  def cameras(_, args):
    flat, indices = edges.pair(args[0], aten.index.Tensor, "view selection")
    if edges.source(flat, aten.view.default, "view order", [3, 3, 224, 224]) is not images:
      raise ValueError("wrong view source")
    if len(indices) != 1 or not torch.equal(indices[0], mask.flatten()):
      raise ValueError("camera mask")
    edges.record = False

  def context(_, args, kw):
    parts = edges.source(kw["inputs_embeds"], aten.cat.default, "primary view", 1)
    if len(parts) != 2 or parts[1] is not seen.get(text):
      raise ValueError("wrong primary context")
    views = edges.source(parts[0], aten.select.int, "primary view", 1, 0)
    if edges.source(views, aten.view.default, "view layout", [1, 3, 50, 1024]) is not seen.get(
      "scatter"
    ):
      raise ValueError("wrong view layout")
    seen["views"] = views
    # BART's SDPA shortcut reads the all-valid mask on the host.
    if edges.source(kw.pop("attention_mask", None), aten.ones.default, "language mask") != [1, 58]:
      raise ValueError("unexpected language mask")
    edges.record = False
    return args, kw

  def save(layer, args, out):
    if layer in seen:
      raise ValueError("repeated XVLA conditioning")
    seen[layer] = out[0] if layer is encoder else out
    edges.record = True

  def visual(layer, args):
    if layer is model.transformer.vlm_proj:
      if args[0] is not seen.get(encoder):
        raise ValueError("substituted language context")
    else:
      x = edges.source(args[0], aten.view.default, "auxiliary views", [1, -1, 1024])
      if edges.source(x, aten.slice.Tensor, "auxiliary views", 1, 1, 2**63 - 1) is not seen.get(
        "views"
      ):
        raise ValueError("wrong auxiliary view source")

  vlm.vision_tower.register_forward_pre_hook(cameras)
  encoder.register_forward_pre_hook(context, with_kwargs=True)
  for layer in (vlm.multi_modal_projector, text, encoder):
    layer.register_forward_hook(save)
  for layer in (model.transformer.vlm_proj, model.transformer.aux_visual_proj):
    layer.register_forward_pre_hook(visual)


def _xvla_update(edges, tokens, noise, proprio, previous, t, writes, stage):
  aten = torch.ops.aten
  action, state, time = edges.source(tokens, aten.cat.default, stage, -1)
  state = edges.source(state, aten.expand.default, stage, [1, 30, 20])
  state = edges.source(state, aten.unsqueeze.default, stage, 1)
  if len(writes) != 2 or writes[0] is not state or writes[1] is not action:
    raise ValueError(f"{stage} gripper preprocessing")
  if edges.source(state, aten.clone.default, stage) is not proprio:
    raise ValueError(f"{stage} proprioception")
  x = edges.source(action, aten.clone.default, stage)
  left, right = edges.pair(x, aten.add.Tensor, stage)
  x1, alpha = edges.pair(left, aten.mul.Tensor, stage)
  prior, beta = edges.pair(right, aten.mul.Tensor, stage)
  if x1 is not noise or edges.source(alpha, aten.view.default, stage, [-1, 1, 1]) is not t:
    raise ValueError(f"{stage} noise or time")
  complement = edges.source(beta, aten.view.default, stage, [-1, 1, 1])
  if edges.source(complement, aten.rsub.Scalar, stage, 1) is not t:
    raise ValueError(f"{stage} interpolation weight")
  if previous is None:
    if edges.source(prior, aten.zeros_like.default, stage) is not noise:
      raise ValueError("unexpected action initialization")
  elif prior is not previous:
    raise ValueError(f"{stage} stale prediction")
  time = edges.source(time, aten.expand.default, stage, [1, 30, 32])
  time = edges.source(time, aten.unsqueeze.default, stage, 1)
  cos, sin = edges.source(time, aten.cat.default, stage, -1)
  phase = edges.source(cos, aten.cos.default, stage)
  if edges.source(sin, aten.sin.default, stage) is not phase:
    raise ValueError(f"{stage} time embedding")
  clock, frequencies = edges.pair(phase, aten.mul.Tensor, stage)
  if edges.source(clock, aten.unsqueeze.default, stage, 1) is not t:
    raise ValueError(f"{stage} wrong time source")
  stage += " time frequency"
  freq = edges.source(frequencies, aten.unsqueeze.default, stage, 0)
  power = edges.source(freq, aten.exp.default, stage)
  numerator = edges.source(power, aten.div.Tensor, stage, 16)
  indices = edges.source(numerator, aten.mul.Tensor, stage, -math.log(100))
  if edges.source(indices, aten.arange.start, stage, 16) != 0:
    raise ValueError(stage)


@torch.no_grad()
def xvla_actions(config, *, views: tuple[bool, ...], steps: int) -> dict:
  """Trace the XVLA Base EE6D generation loop with explicit camera validity."""
  from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

  if len(views) != 3 or any(type(v) is not bool for v in views) or not views[0]:
    raise ValueError("expected three camera slots with a valid primary view")
  if (
    config.action_mode != "ee6d"
    or config.chunk_size != 30
    or config.num_image_views != 3
    or type(steps) is not int
    or steps < 1
  ):
    raise ValueError("expected XVLA Base EE6D and positive steps")
  mask = torch.tensor([views])
  with torch.device("meta"):
    policy: Any = XVLAPolicy(config).eval()
    ids = torch.zeros(1, 8, dtype=torch.long)
    images = torch.empty(1, 3, 3, 224, 224, dtype=config.dtype)
    domain = torch.zeros(1, dtype=torch.long)
    proprio = torch.empty(1, 20, dtype=config.dtype)
    noise = torch.empty(1, 30, 20, dtype=config.dtype)
  model: Any = policy.model
  tr = model.transformer
  edges = _Edges()
  seen = {}
  aten = torch.ops.aten
  _xvla_conditioning(model, edges, images, mask.clone(), seen)
  ports = {}
  times = []
  writes = []
  blocks = list(tr.blocks)
  previous = None
  calls = 0

  class Assignments(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      if edges.record and func is torch.Tensor.__setitem__:
        x, index, value = args
        if x.shape == (3, 50, 1024):
          if (
            "scatter" in seen
            or not torch.equal(index, mask.flatten())
            or value is not seen.get(model.vlm.multi_modal_projector)
            or edges.source(x, aten.new_zeros.default, "view scatter", [3, 50, 1024]) is not value
          ):
            raise ValueError("wrong view scatter")
          seen["scatter"] = x
        elif x.shape in ((1, 20), (1, 30, 20)):
          if index != (Ellipsis, (9, 19)):
            raise ValueError("wrong EE6D gripper channels")
          if isinstance(value, torch.Tensor):
            selected = edges.source(value, aten.sigmoid.default, "gripper postprocess")
            if x is not previous or selected is not seen.get("selected") or "post" in seen:
              raise ValueError("wrong gripper postprocess")
            seen["post"] = x
          elif value == 0:
            writes.append(x)
          else:
            raise ValueError("wrong gripper fill")
      out = func(*args, **(kwargs or {}))
      if (
        edges.record
        and func is torch.Tensor.__getitem__
        and args[0] is previous
        and args[1] == (Ellipsis, (9, 19))
      ):
        seen["selected"] = out
      return out

  def start(_, args, kw):
    i = len(times)
    time = (steps - i) / steps
    if edges.source(kw["t"], aten.full.default, f"step {i + 1} time", time) != [1]:
      raise ValueError(f"step {i + 1} time shape")
    times.append(time)
    ports["time"] = kw["t"]

  def projection(layer, args, out):
    stage = f"step {len(times)}"
    if layer in ports:
      raise ValueError(f"{stage} duplicate projection")
    if (
      layer in (tr.action_encoder, tr.action_decoder, tr.soft_prompt_hub) and args[-1] is not domain
    ):
      raise ValueError(f"{stage} domain")
    if layer is tr.action_encoder:
      _xvla_update(edges, args[0], noise, proprio, previous, ports["time"], writes, stage)
      writes.clear()
    if layer is tr.norm:
      if calls != len(times) * config.depth:
        raise ValueError(f"{stage} missing action block")
      source = edges.source(args[0], aten.slice.Tensor, "action segment", 1, 0, 30)
      if source is not ports.get("block"):
        raise ValueError(f"{stage} action segment source")
    if layer is tr.action_decoder and args[0] is not ports.get(tr.norm):
      raise ValueError(f"{stage} action head input")
    ports[layer] = out

  def block(layer, args, out):
    nonlocal calls
    index = calls % len(blocks)
    if layer is not blocks[index] or (index and args[0] is not ports.get("block")):
      raise ValueError("wrong action block order")
    if index == 0:
      body, prompts = edges.source(args[0], aten.cat.default, "action block", 1)
      if edges.source(prompts, aten.view.default, "soft prompts", [1, 32, 1024]) is not ports.get(
        tr.soft_prompt_hub
      ):
        raise ValueError("wrong soft prompts")
      merged, pos = edges.pair(body, aten.add.Tensor, "action positions")
      if edges.source(pos, aten.slice.Tensor, "action positions", 1, 0, 188) is not tr.pos_emb:
        raise ValueError("wrong action positions")
      parts = edges.source(merged, aten.cat.default, "action context", 1)
      expected = (tr.action_encoder, tr.vlm_proj, tr.aux_visual_proj)
      if len(parts) != 3 or any(x is not ports.get(m) for x, m in zip(parts, expected)):
        raise ValueError("wrong action context order")
    edges.record = layer is blocks[-1]
    ports["block"] = out
    calls += 1

  def finish(_, args, out):
    nonlocal previous
    if out is not ports.get(tr.action_decoder) or out.shape != (1, 30, 20):
      raise ValueError(f"step {len(times)} action head")
    previous = out
    ports.clear()
    edges.record = True

  tr.register_forward_pre_hook(start, with_kwargs=True)
  tr.register_forward_hook(finish)
  for layer in (
    tr.action_encoder,
    tr.vlm_proj,
    tr.aux_visual_proj,
    tr.soft_prompt_hub,
    tr.norm,
    tr.action_decoder,
  ):
    layer.register_forward_hook(projection)
  for layer in blocks:
    layer.register_forward_hook(block)
  with edges, Assignments():
    result = model.generate_actions(ids, images, mask, domain, proprio, steps=steps, noise=noise)
  if len(times) != steps or writes or seen.get("post") is not result or result is not previous:
    raise ValueError("missing EE6D postprocess or incomplete steps")
  return {
    "valid_views": [i for i, v in enumerate(views) if v],
    "primary_tokens": 58,
    "auxiliary_tokens": 100,
    "times": times,
    "block_calls": calls,
    "actions": list(result.shape),
  }
