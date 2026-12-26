"""Forced audio and speech stages for the official Qwen2.5-Omni meta model."""

import math
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as omni
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniThinkerConfig

from llm_dag_tracer.verify import _vision_windows


def _audio_inputs(thinker, frames, report, ids):
  cfg = thinker.config
  tower = thinker.model.audio_tower
  tokens = (frames + 1) // 4
  # Two sentinel frames beyond the feature mask must never enter the convolution.
  features = torch.arange(1, frames + 3, dtype=torch.float32).expand(
    1, tower.config.num_mel_bins, -1
  )
  mask = (features[:, 0] <= frames).long()
  expected_mask = (ids == cfg.audio_token_id).unsqueeze(-1)
  has_image = bool((ids == cfg.image_token_id).any())
  size = 2 * tower.n_window
  expected = [min(size, frames - i) for i in range(0, frames, size)]
  cuts = [0]
  for count in expected:
    cuts.append(cuts[-1] + (count + 1) // 2)

  def pack(_, args, kwargs):
    lengths = kwargs["feature_lens"]
    padded, chunks = omni.chunk_and_pad_features(args[0], lengths, tower.n_window)
    if lengths.tolist() != [frames] or chunks.tolist() != expected:
      raise ValueError("unexpected audio chunk lengths")
    for i, count in enumerate(expected):
      if (
        not torch.equal(padded[i, :, :count], features[0, :, i * size : i * size + count])
        or padded[i, :, count:].any()
      ):
        raise ValueError("unexpected audio frame order or padding")
    report["chunks"] = chunks.tolist()
    # Avoid data-dependent splits on meta. Keep gather indices concrete for the probe.
    kwargs.update(
      padded_feature=padded.to("meta"),
      chunk_lengths=chunks.to("meta"),
      valid_indices=omni.get_valid_indices(chunks),
      cu_seqlens=omni.get_audio_cu_seqlens(chunks),
    )
    return args, kwargs

  def attention(_, args, kwargs):
    if kwargs["cu_seqlens"].tolist() != cuts or args[0].size(0) != cuts[-1]:
      raise ValueError("unexpected audio attention boundaries")
    report["audio_layers"] += 1

  class AudioInsertion(TorchDispatchMode):
    projected = placeholder = base = merged = None
    pools = 0
    gathered = False

    def check(self):
      if (
        not self.gathered
        or report["audio_layers"] != tower.config.encoder_layers
        or self.pools != 2
        or self.merged is None
        or report.get("audio_features") != [tokens, cfg.text_config.hidden_size]
      ):
        raise ValueError("unexpected audio pooling, projection or Thinker input")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      if self.merged is not None:
        if not has_image and func is torch.ops.aten.masked_scatter.default:
          raise ValueError("unexpected second audio insertion")
        return out
      if func is torch.ops.aten.index_select.default and args[0].is_meta and self.projected is None:
        # For a single utterance only its last chunk can have unused positions.
        if self.gathered or args[1] != 0 or not torch.equal(args[2], torch.arange(cuts[-1])):
          raise ValueError("unexpected audio convolution gather")
        self.gathered = True
      if func is torch.ops.aten.index.Tensor and args[0].is_meta and self.projected is None:
        if self.pools >= 2 or not torch.equal(args[1][0], torch.arange(tokens) * 2 + self.pools):
          raise ValueError("unexpected audio pooling order")
        self.pools += 1
      if (
        func is torch.ops.aten._to_copy.default
        and not args[0].is_meta
        and args[0].dtype == torch.bool
        and torch.equal(args[0], expected_mask)
      ):
        self.placeholder = out
      if func is torch.ops.aten.masked_scatter.default:
        if args[1] is not self.placeholder or args[2] is not self.projected:
          raise ValueError("unexpected audio source or placeholder mask")
        self.base = args[0]
        self.merged = out
      return out

  insertion = AudioInsertion()

  def project(_, args, out):
    insertion.projected = out
    report["audio_features"] = list(out.shape)

  tower.register_forward_pre_hook(pack, with_kwargs=True)
  tower.proj.register_forward_hook(project)
  report["audio_layers"] = 0
  for layer in tower.layers:
    layer.register_forward_pre_hook(attention, with_kwargs=True)
  return {"input_features": features, "feature_attention_mask": mask}, insertion


def _audio_prompt(thinker, frames, report):
  cfg = thinker.config
  tokens = (frames + 1) // 4
  ids = torch.tensor(
    [[cfg.audio_start_token_id, *([cfg.audio_token_id] * tokens), cfg.audio_end_token_id, 7]]
  )
  inputs, insertion = _audio_inputs(thinker, frames, report, ids)
  with insertion:
    result = thinker(
      input_ids=ids,
      **inputs,
      position_ids=torch.arange(ids.size(1)).expand(3, 1, -1).to("meta"),
      output_hidden_states=True,
      use_cache=True,
    )
  insertion.check()
  if result.hidden_states[0] is not insertion.merged:
    raise ValueError("unexpected audio input at the Thinker")
  return ids, (ids == cfg.audio_token_id).unsqueeze(-1), result


def _check_step(report, name, output, model, length, step):
  shape = [1, 1 if step else length, model.vocab_size]
  head_dim = getattr(model, "head_dim", model.hidden_size // model.num_attention_heads)
  kv = (1, model.num_key_value_heads, length + step, head_dim)
  layers = output.cache.layers
  if (
    list(output.logits.shape) != shape
    or len(layers) != model.num_hidden_layers
    or any(
      t.shape != kv or t.dtype != torch.bfloat16
      for layer in layers
      for t in (layer.keys, layer.values)
    )
  ):
    raise ValueError(f"unexpected {name} logits or cache")
  report.setdefault(f"{name}_logits", []).append(list(output.logits.shape))


@torch.no_grad()
def joint_forward(config: dict, *, frames: int) -> dict:
  """Check one packed image, speech and text through two forced Thinker continuations."""
  raw = config.get("thinker_config")
  if (
    config.get("model_type") != "qwen2_5_omni"
    or not isinstance(raw, dict)
    or raw.get("model_type") != "qwen2_5_omni_thinker"
  ):
    raise ValueError("expected a Qwen2.5-Omni thinker_config")
  for child in ("audio", "vision", "text"):
    section = raw.get(f"{child}_config")
    family = child if child == "text" else f"{child}_encoder"
    if not isinstance(section, dict) or section.get("model_type") != f"qwen2_5_omni_{family}":
      raise ValueError(f"missing or invalid {child}_config")
  cfg: Any = Qwen2_5OmniThinkerConfig.from_dict(raw.copy())
  speech, vision, text = cfg.audio_config, cfg.vision_config, cfg.text_config
  if speech.output_dim != text.hidden_size or vision.out_hidden_size != text.hidden_size:
    raise ValueError("audio and image projection widths must match the text width")
  markers = (
    cfg.vision_start_token_id,
    cfg.image_token_id,
    cfg.vision_end_token_id,
    cfg.video_token_id,
    cfg.audio_start_token_id,
    cfg.audio_token_id,
    cfg.audio_end_token_id,
    7,
    8,
    9,
  )
  if len(set(markers)) != len(markers) or any(
    type(i) is not int or not 0 <= i < text.vocab_size for i in markers
  ):
    raise ValueError("ambiguous or out-of-range joint prompt markers")
  merge, patch, temporal = vision.spatial_merge_size, vision.patch_size, vision.temporal_patch_size
  if (
    type(frames) is not int
    or frames < 3
    or (frames + 1) // 4 + 23 > text.max_position_embeddings
    or any(
      type(n) is not int or n <= 0
      for n in (merge, patch, temporal, vision.window_size, speech.n_window)
    )
    or vision.window_size < patch * merge
  ):
    raise ValueError("invalid audio length, context or image grid")
  tokens = (frames + 1) // 4
  prompt = torch.tensor(
    [
      [
        cfg.vision_start_token_id,
        *([cfg.image_token_id] * 15),
        cfg.vision_end_token_id,
        7,
        cfg.audio_start_token_id,
        *([cfg.audio_token_id] * tokens),
        cfg.audio_end_token_id,
        7,
      ]
    ]
  )
  length = prompt.size(1)
  report: dict[str, Any] = {
    "image_span": [1, 16],
    "audio_span": [19, 19 + tokens],
    "next_positions": [],
    "cache_bytes": [],
  }
  # A 3 by 5 merged image occupies 15 physical slots but advances the longest axis by 5.
  expected = torch.arange(length).expand(4, 1, -1).clone()
  patches = torch.arange(15)
  expected[1:, 0, 1:16] = torch.stack((torch.ones_like(patches), 1 + patches // 5, 1 + patches % 5))
  expected[1:, 0, 16:] -= 10
  grid = torch.tensor([[1, 3 * merge, 5 * merge]])
  order, _, _ = _vision_windows([(1, 3, 5)], vision.window_size // (patch * merge), merge)
  inverse = torch.tensor(order).argsort()
  text._attn_implementation = "eager"
  with torch.device("meta"):
    thinker: Any = omni.Qwen2_5OmniThinkerForConditionalGeneration(cfg).eval().bfloat16()
    pixels = torch.empty(
      15 * merge**2, vision.in_channels * temporal * patch**2, dtype=torch.bfloat16
    )
  inputs, audio = _audio_inputs(thinker, frames, report, prompt)
  inputs.update(pixel_values=pixels, image_grid_thw=grid.clone())
  mask = (prompt == cfg.image_token_id).unsqueeze(-1)
  previous, appended = [], []

  class JointPath(TorchDispatchMode):
    projected = restored = part = image = slot = merged = None
    key = value = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      if func in (torch.ops.aten.view.default, torch.ops.aten.transpose.int):
        if args[0] is self.key:
          self.key = out
        elif args[0] is self.value:
          self.value = out
      # Follow the direct term of k*cos + rotate_half(k)*sin to its sum.
      elif func in (torch.ops.aten.mul.Tensor, torch.ops.aten.add.Tensor) and args[0] is self.key:
        self.key = out
      if func is torch.ops.aten.index.Tensor and args[0] is self.projected:
        if len(args[1]) != 1 or args[1][0] is None or not torch.equal(args[1][0], inverse):
          raise ValueError("unexpected image restoration order")
        self.restored = out
      elif func is torch.ops.aten.split_with_sizes.default and args[0] is self.restored:
        (self.part,) = out
      elif func is torch.ops.aten.cat.default:
        if len(args[0]) == 1 and args[0][0] is self.part:
          self.image = out
        # Keep references from before the in-place cache update, in layer and K/V order.
        index = len(appended)
        current = self.key if index % 2 == 0 else self.value
        if len(args) > 1 and args[1] == -2 and len(args[0]) == 2 and args[0][1] is current:
          if step and (index >= len(previous) or args[0][0] is not previous[index]):
            raise ValueError(f"unexpected Thinker cache prefix at step {step}, slot {index}")
          appended.append(out)
      elif (
        func is torch.ops.aten._to_copy.default
        and not args[0].is_meta
        and args[0].dtype == torch.bool
        and torch.equal(args[0], mask)
      ):
        self.slot = out
      elif func is torch.ops.aten.masked_scatter.default and out is not audio.merged:
        if (
          args[0] is not audio.merged
          or args[1] is not self.slot
          or args[2] is not self.image
          or self.merged is not None
        ):
          raise ValueError("unexpected joint image source or placeholder mask")
        self.merged = out
        report["image_features"] = list(args[2].shape)
      return out

  path = JointPath()
  embeddings, decodes = [], []

  def embed(_, args, out):
    if not torch.equal(args[0], ids):
      raise ValueError("unexpected Thinker text token")
    embeddings.append(out)

  def visual(_, args, kwargs):
    if audio.merged is None:
      raise ValueError("missing joint audio before image insertion")
    if step or args[0] is not pixels or not torch.equal(kwargs["grid_thw"], grid):
      raise ValueError("unexpected joint image input or grid")

  def project(_, args, out):
    path.projected = out

  def decoder(_, args, kwargs):
    if kwargs["position_ids"] is not positions or kwargs["attention_mask"] is not attention:
      raise ValueError("unexpected Thinker positions or mask")
    if kwargs["cache"] is not cache or len(embeddings) != step + 1:
      raise ValueError("unexpected Thinker cache or token count")
    if not step and (audio.base is not embeddings[0] or path.merged is None):
      raise ValueError("missing joint text, audio or image input")
    if kwargs["inputs_embeds"] is not (embeddings[-1] if step else path.merged):
      raise ValueError("unexpected Thinker image or text token source")
    decodes.append(step)

  tower = thinker.model.visual
  thinker.get_input_embeddings().register_forward_hook(embed)
  for layer in thinker.model.language_model.layers:
    layer.self_attn.k_proj.register_forward_hook(lambda _, args, out: setattr(path, "key", out))
    layer.self_attn.v_proj.register_forward_hook(lambda _, args, out: setattr(path, "value", out))
  tower.register_forward_pre_hook(visual, with_kwargs=True)
  tower.rotary_emb.register_forward_pre_hook(lambda _, a: (a[0], a[1].to(a[0].device)))
  tower.merger.mlp.register_forward_hook(project)
  thinker.model.language_model.register_forward_pre_hook(decoder, with_kwargs=True)
  cache = None
  with audio, path:
    for step, ids in enumerate((prompt, torch.tensor([[8]]), torch.tensor([[9]]))):
      attention = torch.ones(1, length + step, dtype=torch.long)
      pos = thinker._prepare_position_ids_for_generation(
        ids, dict(attention_mask=attention, cache=cache, **inputs)
      )[:, :, -ids.size(1) :]
      want = expected[1:2, :, -1:] + step if step else expected
      if pos.dtype != torch.long or not torch.equal(pos, want):
        raise ValueError(f"unexpected joint Thinker positions at step {step}")
      if step:
        report["next_positions"].append(pos.item())
      positions, attention = pos.to("meta"), attention.to("meta")
      out = thinker(
        input_ids=ids.clone(),
        position_ids=positions,
        attention_mask=attention,
        cache=cache,
        use_cache=True,
        **inputs,
      )
      if not step:
        audio.check()
        if report.get("image_features") != [15, text.hidden_size]:
          raise ValueError("unexpected joint image projection")
      _check_step(report, "thinker", out, text, length, step)
      states = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
      if (
        decodes != list(range(step + 1))
        or (step and out.cache is not cache)
        or len(appended) != len(states)
        or any(a is not b for a, b in zip(appended, states, strict=True))
      ):
        raise ValueError(f"unexpected Thinker cache ownership at step {step}")
      report["cache_bytes"].append(sum(t.nbytes for t in states))
      previous, appended, cache, inputs = states, [], out.cache, {}
  return report


def _speech_output(token2wav, codes, report):
  dit = token2wav.code2wav_dit_model
  vocoder = token2wav.code2wav_bigvgan_model
  duration = codes.size(1) * dit.config.repeats
  report["dit_times"] = []

  class SolverGrid(TorchDispatchMode):
    # The RK4 loop branches on its time points. Only its two endpoints need data.
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      if func is torch.ops.aten.linspace.default and args == (0, 1, 2):
        kwargs = {**(kwargs or {}), "device": torch.device("cpu")}
      return func(*args, **(kwargs or {}))

  def timestep(_, args, kwargs):
    if kwargs["quantized_code"] is not codes:
      raise ValueError("unexpected Token2Wav codes")
    report["dit_times"].append(float(kwargs["time_step"]))
    kwargs["time_step"] = kwargs["time_step"].to("meta")
    return args, kwargs

  def mel(_, args):
    report["mel"] = list(args[0].shape)

  class EndOfProbe(Exception):
    """Stop before the vocoder tries to materialize waveform samples on CPU."""

  def samples(_, args, out):
    report["vocoder_conv"] = list(out.shape)
    raise EndOfProbe

  dit.register_forward_pre_hook(timestep, with_kwargs=True)
  vocoder.register_forward_pre_hook(mel)
  vocoder.conv_post.register_forward_hook(samples)
  try:
    with SolverGrid():
      token2wav(
        codes,
        conditioning=torch.empty(1, dit.config.enc_emb_dim, device="meta"),
        reference_mel=torch.empty(1, 100, dit.config.mel_dim, device="meta"),
        num_steps=2,
      )
  except EndOfProbe:
    pass
  if (
    len(report["dit_times"]) != 4
    or any(not math.isclose(t, i / 3, abs_tol=1e-6) for i, t in enumerate(report["dit_times"]))
    or report.get("mel") != [1, dit.config.mel_dim, duration]
    or report.get("vocoder_conv") != [1, 1, duration * math.prod(vocoder.config.upsample_rates)]
  ):
    raise ValueError("unexpected Token2Wav integration or output geometry")


@torch.no_grad()
def speech_forward(config: dict, *, frames: int) -> dict:
  """Probe one synthetic utterance with forced text and codec IDs, without sampling."""
  if config.get("model_type") != "qwen2_5_omni" or config.get("enable_audio_output") is not True:
    raise ValueError("expected Qwen2.5-Omni with audio output enabled")
  for section, children in (
    (config, ("thinker", "talker", "token2wav")),
    (config.get("thinker_config"), ("audio", "text")),
    (config.get("token2wav_config"), ("dit", "bigvgan")),
  ):
    for child in children:
      raw = section.get(f"{child}_config") if isinstance(section, dict) else None
      family = "audio_encoder" if child == "audio" else child
      if not isinstance(raw, dict) or raw.get("model_type") != f"qwen2_5_omni_{family}":
        raise ValueError(f"missing or invalid {child}_config")
  cfg: Any = Qwen2_5OmniConfig.from_dict(config.copy())
  tc, sc = cfg.thinker_config, cfg.talker_config
  text = tc.text_config
  if (
    type(frames) is not int
    or frames < 3
    or type(tc.audio_config.n_window) is not int
    or tc.audio_config.n_window <= 0
    or (frames + 1) // 4 + 6 > min(text.max_position_embeddings, sc.max_position_embeddings)
  ):
    raise ValueError("invalid audio frame count or context")
  if tc.audio_config.output_dim != text.hidden_size or text.hidden_size != sc.embedding_size:
    raise ValueError("audio projection, text and Talker widths must agree")
  markers = (tc.audio_token_id, tc.audio_start_token_id, tc.audio_end_token_id)
  if markers != (sc.audio_token_id, sc.audio_start_token_id, sc.audio_end_token_id):
    raise ValueError("Thinker and Talker audio markers differ")
  words = (
    *markers,
    tc.image_token_id,
    tc.video_token_id,
    sc.tts_text_start_token_id,
    sc.tts_text_end_token_id,
    sc.tts_text_pad_token_id,
    7,
    8,
  )
  codec = (
    sc.tts_codec_start_token_id,
    sc.tts_codec_end_token_id,
    sc.tts_codec_mask_token_id,
    sc.tts_codec_pad_token_id,
    23,
    27,
  )
  for values, limit in ((words, text.vocab_size), (codec, sc.vocab_size)):
    if len(set(values)) != len(values) or any(
      type(v) is not int or not 0 <= v < limit for v in values
    ):
      raise ValueError("ambiguous or out-of-range audio text or codec IDs")
  if cfg.token2wav_config.dit_config.num_embeds <= 27:
    raise ValueError("forced codec ID exceeds DiT vocabulary")
  sc._attn_implementation = "eager"
  with torch.device("meta"):
    parent: Any = Qwen2_5OmniForConditionalGeneration(cfg).eval()
  thinker, talker = parent.thinker.bfloat16(), parent.talker.bfloat16()
  report: dict[str, Any] = {"automatic_generation": False, "bridge": []}

  ids, mask, prompt = _audio_prompt(thinker, frames, report)
  length = ids.size(1)
  _check_step(report, "thinker", prompt, text, length, 0)
  word = torch.tensor([[8]])
  reply = thinker(
    input_ids=word,
    position_ids=torch.full((3, 1, 1), length, device="meta"),
    cache=prompt.cache,
    use_cache=True,
    output_hidden_states=True,
  )
  _check_step(report, "thinker", reply, text, length, 1)

  # Reproduce the single-reply bridge from the official generate method.
  # Only the input embedding contribution is zeroed at audio placeholders.
  embed = thinker.get_input_embeddings()
  bos = torch.tensor([[talker.text_bos_token]])
  context = prompt.hidden_states[-1] + prompt.hidden_states[0].masked_fill(mask.to("meta"), 0)
  prefix = torch.cat((context, embed(bos), reply.hidden_states[-1] + reply.hidden_states[0]), dim=1)
  tail = embed(torch.tensor([[talker.text_eos_token, talker.text_pad_token]]))
  text_ids = torch.cat((ids, bos, word), dim=1)
  projected = None

  def bridge(_, args, out):
    nonlocal projected
    if not report["bridge"] and args[0] is not prefix:
      raise ValueError("unexpected Thinker to Talker bridge source")
    projected = out
    report["bridge"].append(list(out.shape))

  def decoder(_, args, kwargs):
    pos = kwargs["position_ids"]
    expected = (
      torch.arange(length + 2) if len(report["bridge"]) == 1 else torch.tensor([length + 2])
    )
    if kwargs["inputs_embeds"] is not projected or not torch.equal(pos, expected.expand(3, 1, -1)):
      raise ValueError("unexpected Talker bridge or positions")
    kwargs["position_ids"] = pos.to("meta")
    return args, kwargs

  talker.thinker_to_talker_proj.register_forward_hook(bridge)
  talker.model.register_forward_pre_hook(decoder, with_kwargs=True)
  start = talker(
    input_text_ids=text_ids,
    inputs_embeds=prefix,
    thinker_reply_part=tail,
    attention_mask=torch.ones_like(text_ids),
    audio_feature_lengths=torch.tensor([frames]),
    use_cache=True,
  )
  _check_step(report, "talker", start, sc, length + 2, 0)
  codes = torch.tensor([[23, 27]])
  step = talker(
    input_ids=codes[:, :1],
    cache=start.cache,
    attention_mask=torch.ones(1, length + 3, dtype=torch.long),
    thinker_reply_part=start.thinker_reply_part,
    use_cache=True,
  )
  _check_step(report, "talker", step, sc, length + 2, 1)
  if (
    start.thinker_reply_part is not tail
    or step.thinker_reply_part.shape != (1, 1, text.hidden_size)
    or report["bridge"] != [[1, n, sc.hidden_size] for n in (length + 2, 1)]
  ):
    raise ValueError("unexpected Talker bridge continuation")
  _speech_output(parent.token2wav, codes.to("meta"), report)
  return report
