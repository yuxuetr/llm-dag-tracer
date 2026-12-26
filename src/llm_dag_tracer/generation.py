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
      elif isinstance(out, torch.Tensor):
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
    op, parts, kw = edges.ops.get(term, (None, (), {}))
    if op is not (aten.sub.Tensor, aten.add.Tensor)[parity] or kw.get("alpha", 1) != 1:
      raise ValueError(f"{stage} rotary sign")
    for part, product in enumerate(parts):
      op, pair, _ = edges.ops.get(product, (None, (), {}))
      if op is not aten.mul.Tensor:
        raise ValueError(f"{stage} rotary product")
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
    active = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
      kw = kwargs or {}
      if self.active is not None and func is torch.nn.functional.scaled_dot_product_attention:
        stage = f"Wan block {self.count}"
        layer = self.active
        if (
          len(edges.writes) != 4
          or kw.get("attn_mask") is not None
          or kw.get("is_causal")
          or kw.get("dropout_p")
          or kw.get("scale") not in (None, 128**-0.5)
        ):
          raise ValueError(f"{stage} global self-attention")
        shape = [1, tokens, heads, 128]
        for i, (name, owner) in enumerate(
          zip(("query", "key", "value"), (layer.norm_q, layer.norm_k, layer.to_v))
        ):
          x = edges.source(kw.get(name), torch.ops.aten.permute.default, stage, [0, 2, 1, 3])
          if list(x.shape) != shape or owner not in projected:
            raise ValueError(f"{stage} {name} geometry")
          if i < 2:
            _wan_rotation(
              edges, x, projected[owner], tables, edges.writes[2 * i : 2 * i + 2], stage
            )
          elif edges.source(x, torch.ops.aten.view.default, stage, shape) is not projected[owner]:
            raise ValueError(f"{stage} value source")
        self.count += 1
      return func(*args, **kw)

  checks = Attention()

  def begin(layer, args):
    if (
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
    if args[0] is not projected.get(source):
      raise ValueError(f"Wan block {checks.count} projection source")
    projected[module] = out

  def end(layer, args, out):
    if not checks.count or model.blocks[checks.count - 1].attn1 is not layer:
      raise ValueError(f"Wan block {checks.count} missing self-attention")
    checks.active = None
    edges.record = False

  for block in model.blocks:
    attn = block.attn1
    attn.register_forward_pre_hook(begin)
    attn.register_forward_hook(end)
    for module in (attn.to_q, attn.to_k, attn.to_v, attn.norm_q, attn.norm_k):
      module.register_forward_hook(projection)
  return checks


@torch.no_grad()
def wan_video(files: dict, *, frames: int) -> dict:
  """Run one Wan 2.1 T2V step with synthetic conditioning at 64 × 96 pixels."""
  from diffusers.models.autoencoders.autoencoder_kl_wan import AutoencoderKLWan
  from diffusers.models.transformers.transformer_wan import WanTransformer3DModel
  from diffusers.pipelines.wan.pipeline_wan import WanPipeline
  from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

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
  with torch.device("meta"):
    model: Any = WanTransformer3DModel.from_config(cfg)
    vae: Any = AutoencoderKLWan.from_config(vae_cfg)
    prompt = torch.empty(1, 8, 4096, dtype=torch.bfloat16)
  components: dict[str, Any] = {
    "tokenizer": None,
    "text_encoder": None,
    "vae": vae.eval().bfloat16(),
    "transformer": model.eval().bfloat16(),
    "scheduler": UniPCMultistepScheduler(),
  }
  pipe: Any = WanPipeline(**components)
  pipe.set_progress_bar_config(disable=True)
  edges = _Edges()
  edges.record = False
  attention = _wan_attention(model, edges, grid, cfg["num_attention_heads"])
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

  vae.post_quant_conv.register_forward_hook(lambda m, args, out: sequence.append(out))
  vae.decoder.conv_out.register_forward_hook(lambda m, args, out: outputs.append(out))
  vae.decoder.register_forward_hook(chunk, with_kwargs=True)
  with edges, attention:
    video = pipe(
      prompt_embeds=prompt,
      height=64,
      width=96,
      num_frames=frames,
      guidance_scale=1.0,
      num_inference_steps=1,
      output_type="pt",
    ).frames
  if attention.count != cfg["num_layers"]:
    raise ValueError("incomplete Wan self-attention")
  if len(chunks) != grid[0] or video.shape != (1, sum(chunks), 3, 64, 96):
    raise ValueError("Wan VAE duration")
  return {
    "grid": grid,
    "self_attention_layers": attention.count,
    "rotary_widths": [44, 42, 42],
    "decoded_chunks": chunks,
    "video": list(video.shape),
  }
