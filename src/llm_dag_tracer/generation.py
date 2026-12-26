"""Offline, zero-weight probes of official generative model interfaces."""

import math
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _Edges(TorchDispatchMode):
  """Retain actual producers at component boundaries, excluding unrelated model internals."""

  def __init__(self):
    super().__init__()
    self.record = True
    self.ops = {}

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if self.record:
      if isinstance(out, torch.Tensor):
        self.ops[out] = (func, args, kwargs or {})
      elif func is torch.ops.aten.unbind.int:
        for i, item in enumerate(out):
          self.ops[item] = (func, (args[0], i), kwargs or {})
    return out

  def source(self, out, op, stage, *tail):
    func, args, kw = self.ops.get(out, (None, (), {}))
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
  if edges.ops.get(terminal, (None,))[0] is aten.detach.default:
    terminal = edges.source(terminal, aten.detach.default, "scheduler terminal sigma")
  if (
    cpu.is_meta
    or cpu.tolist() != [1.0, 0.375]
    or edges.source(terminal, aten.zeros.default, "scheduler terminal sigma") != [1]
  ):
    raise ValueError("scheduler sigmas")
  total = edges.source(result, aten._to_copy.default, stage)
  func, args, kw = edges.ops.get(total, (None, (), {}))
  if func is not aten.add.Tensor or kw.get("alpha", 1) != 1 or total.dtype != torch.float32:
    raise ValueError(f"{stage} addition")
  base, delta = args
  if edges.source(base, aten._to_copy.default, stage) is not sample or base.dtype != torch.float32:
    raise ValueError(f"{stage} sample")
  dt = edges.source(delta, aten.mul.Tensor, stage, prediction)
  func, args, kw = edges.ops.get(dt, (None, (), {}))
  if func is not aten.sub.Tensor or kw.get("alpha", 1) != 1:
    raise ValueError(f"{stage} sigma difference")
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
