"""Forced audio and speech stages for official Qwen Omni meta models."""

import math
from contextlib import ExitStack
from typing import Any

import torch
from torch.overrides import TorchFunctionMode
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


def _qwen3_speech_config(raw):
  from copy import deepcopy

  from transformers import Qwen3OmniMoeConfig

  if (
    raw.get("model_type") != "qwen3_omni_moe"
    or raw.get("architectures") != ["Qwen3OmniMoeForConditionalGeneration"]
    or raw.get("enable_audio_output") is not True
  ):
    raise ValueError("expected the Qwen3-Omni speech parent")
  # Fail before Transformers supplies defaults for missing generation branches.
  for path, fields in (
    ("thinker_config", "image_token_id audio_token_id"),
    ("thinker_config.text_config", "num_hidden_layers hidden_size vocab_size"),
    ("thinker_config.vision_config", "out_hidden_size spatial_merge_size depth"),
    (
      "thinker_config.audio_config",
      "output_dim n_window n_window_infer num_mel_bins encoder_layers conv_chunksize",
    ),
    ("talker_config", "accept_hidden_layer num_code_groups thinker_hidden_size speaker_id"),
    ("talker_config.text_config", "num_hidden_layers hidden_size vocab_size"),
    (
      "talker_config.code_predictor_config",
      "num_hidden_layers num_code_groups vocab_size hidden_size",
    ),
    ("code2wav_config", "num_quantizers codebook_size upsample_rates upsampling_ratios"),
  ):
    section = raw
    for part in path.split("."):
      section = section.get(part)
      if not section or not isinstance(section, dict):
        raise ValueError(f"missing {path}")
    for field in fields.split():
      if section.get(field) is None:
        raise ValueError(f"missing {path}.{field}")
  cfg: Any = Qwen3OmniMoeConfig.from_dict(deepcopy(raw))
  t, k, w = cfg.thinker_config, cfg.talker_config, cfg.code2wav_config
  cp = k.code_predictor_config
  if not (
    t.text_config.hidden_size
    == k.thinker_hidden_size
    == t.audio_config.output_dim
    == t.vision_config.out_hidden_size
    and k.text_config.hidden_size == cp.hidden_size
    and 0 < k.accept_hidden_layer < t.text_config.num_hidden_layers
    and t.vision_config.spatial_merge_size == k.spatial_merge_size == 2
    and t.audio_config.n_window == 50
    and t.audio_config.n_window_infer == 800
    and t.audio_token_id == k.audio_token_id
    and t.image_token_id == k.image_token_id
    and k.num_code_groups == cp.num_code_groups == w.num_quantizers == 16
    and cp.vocab_size == w.codebook_size == k.text_config.vocab_size - 1024
    and "ethan" in k.speaker_id
  ):
    raise ValueError("inconsistent Qwen3-Omni projection, layer, grid or code groups")
  return cfg


class _SpeechCache(TorchDispatchMode):
  """Bind each returned K/V to the append on that exact history tensor."""

  def __init__(self, name, cache, blocks):
    super().__init__()
    self.name = name
    self.cache = cache
    self.previous = (
      [t for layer in cache.layers for t in (layer.keys, layer.values)] if cache is not None else []
    )
    self.sources = {}
    self.appended = {}
    self.hooks = ExitStack()
    self.position_calls = None

    def capture(slot):
      def record(_, args, out):
        self.sources[out] = slot

      return record

    for i, block in enumerate(blocks):
      attn = block.self_attn
      self.hooks.enter_context(attn.k_norm.register_forward_hook(capture(2 * i)))
      self.hooks.enter_context(attn.v_proj.register_forward_hook(capture(2 * i + 1)))

  def bind_positions(self, decoder, positions):
    """Follow the checked CPU lanes after transfer to the meta decoder."""
    axes = positions[1:] if positions.size(0) == 4 else positions
    text = positions[0] if positions.size(0) == 4 else None
    self.position_calls = 0
    tables = None

    def same_lane(actual, wanted):
      if wanted is None or wanted is positions:
        return actual is wanted
      return (
        actual is not None
        and actual._base is positions
        and actual.shape == wanted.shape
        and actual.stride() == wanted.stride()
        and actual.storage_offset() == wanted.storage_offset()
      )

    def rotary(_, args, out):
      nonlocal tables
      if tables is not None or not same_lane(args[1], axes):
        raise ValueError(f"wrong {self.name} rotary positions")
      tables = out

    def attention(module, args, kwargs):
      i = self.position_calls
      if (
        tables is None
        or i is None
        or i >= len(decoder.layers)
        or module is not decoder.layers[i].self_attn
        or kwargs.get("position_embeddings") is not tables
        or not same_lane(kwargs.get("position_ids"), text)
      ):
        raise ValueError(f"wrong {self.name} attention positions at layer {i}")
      self.position_calls = i + 1

    self.hooks.enter_context(decoder.rotary_emb.register_forward_hook(rotary))
    for layer in decoder.layers:
      self.hooks.enter_context(
        layer.self_attn.register_forward_pre_hook(attention, with_kwargs=True)
      )

  def __exit__(self, *args):
    self.hooks.close()
    return super().__exit__(*args)

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    aten = torch.ops.aten
    # Follow the direct key term through rotation and the value through its head view.
    if (
      func in (aten.view.default, aten.transpose.int, aten.mul.Tensor, aten.add.Tensor)
      and args[0] in self.sources
    ):
      self.sources[out] = self.sources[args[0]]
    if func is aten.cat.default and args[1:] == (-2,) and len(args[0]) == 2:
      old, new = args[0]
      slot = self.sources.get(new)
      if slot is not None and (not self.previous or old is self.previous[slot]):
        self.appended[slot] = out
    return out

  def check(self, out, config, length, *, batch=1):
    if self.position_calls is not None and self.position_calls != config.num_hidden_layers:
      raise ValueError(f"missing {self.name} attention positions")
    if out.cache is None or (self.cache is not None and out.cache is not self.cache):
      raise ValueError(f"wrong {self.name} cache owner")
    states = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
    shape = (batch, config.num_key_value_heads, length, config.head_dim)
    if len(states) != config.num_hidden_layers * 2 or len(set(states)) != len(states):
      raise ValueError(f"wrong {self.name} cache layers")
    for i, t in enumerate(states):
      if (
        t is None or t.shape != shape or t.dtype != torch.bfloat16 or self.appended.get(i) is not t
      ):
        raise ValueError(f"wrong {self.name} cache at layer {i // 2}")


def _omni3_positions(model, ids, grid, cache, report, name, frames, thinker=None):
  count = ids.shape[1] if cache is None else cache.get_seq_length() + 1
  inputs = {"attention_mask": torch.ones(1, count, dtype=torch.long), "cache": cache}
  if cache is None:
    inputs.update(image_grid_thw=grid, audio_feature_lengths=torch.tensor([frames]))
  expected = torch.arange(count).expand(4, 1, -1).clone()
  patch = torch.arange(6)
  expected[1:, 0, 4:10] = 4 + torch.stack((torch.zeros_like(patch), patch // 3, patch % 3))
  expected[1:, 0, 10:] -= 3
  try:
    positions = model._prepare_position_ids_for_generation(ids, inputs)
  except AttributeError as exc:
    if (
      thinker is None
      or name != "talker"
      or cache is not None
      or exc.name != "audio_config"
      or exc.obj is not model.config
    ):
      raise
    # The released Talker lacks the audio_config read by the shared RoPE routine.
    # Do not change the config or count this as native generation.
    report["native_position_error"] = "talker_config.audio_config"
    positions = thinker._prepare_position_ids_for_generation(ids, inputs)
    model.rope_deltas = thinker.model.rope_deltas.clone()
  if cache is not None:
    positions = positions[:, :, -1:]
    expected = expected[:, :, -1:]
    if name == "thinker":
      expected = expected[1:2]
    report.setdefault(f"{name}_positions", []).append(int(positions[-1, 0, 0]))
  if not torch.equal(positions, expected):
    raise ValueError(f"wrong {name} speech positions")
  return positions.to("meta")


def _omni3_thinker(parent, ids, grid, report, chunks, rows):
  from transformers.vision_utils import get_vision_interpolation_indices_and_weights

  model = parent.thinker
  cfg = model.config
  tower = model.model.visual
  text = model.model.language_model
  vision = cfg.vision_config
  indices, weights = get_vision_interpolation_indices_and_weights(
    grid,
    tower.num_grid_per_side,
    mode=tower.interpolation_mode,
    align_corners=tower.interpolation_align_corners,
    spatial_merge_size=2,
  )
  tower.rotary_emb.register_forward_pre_hook(lambda _, a: (a[0], a[1].to("meta")))
  features = {}

  def save(key):
    def capture(_, args, out):
      features[key] = out

    return capture

  audio = model.model.audio_tower
  frames = sum(chunks)
  # BF16 cannot represent consecutive integers beyond 256. Use two exact digits
  # and a separate integer mask, including two extra sentinel frames.
  index = torch.arange(frames + 2)
  mel = (index % 256 + 1).bfloat16().expand(1, cfg.audio_config.num_mel_bins, -1).clone()
  mel[:, 1] = index // 256 + 1
  width = max(chunks)
  padded_rows = (width + 7) // 8
  window = padded_rows * (cfg.audio_config.n_window_infer // (2 * cfg.audio_config.n_window))
  boundaries = [*range(0, rows, window), rows]
  splits = [min(window, rows - i) for i in boundaries[:-1]]
  split_count = 0
  audio_layers = 0

  def convolution(_, args):
    x = args[0]
    if "audio_chunks" in report or x.shape != (len(chunks), 1, mel.size(1), width):
      raise ValueError("wrong audio chunk count or shape")
    for i, n in enumerate(chunks):
      start = i * width
      if not torch.equal(x[i, :, :, :n], mel[:, :, start : start + n]) or x[i, :, :, n:].any():
        raise ValueError(f"wrong audio frame order or padding in chunk {i}")
    report["audio_chunks"] = chunks
    return (x.to("meta"),)

  def encoder(module, args, out):
    nonlocal audio_layers, split_count
    if (
      audio_layers >= len(audio.layers)
      or module is not audio.layers[audio_layers]
      or args[0] is not features.get("encoded")
      or args[1].tolist() != boundaries
      or split_count != 3
    ):
      raise ValueError(f"wrong audio window or input at layer {audio_layers}")
    features["encoded"] = out[0]
    split_count = 0
    audio_layers += 1
    if audio_layers == len(audio.layers):
      report["audio_boundaries"] = args[1].tolist()

  model.get_input_embeddings().register_forward_hook(save("words"))
  audio.conv2d1.register_forward_pre_hook(convolution)
  for block in audio.layers:
    block.register_forward_hook(encoder)
  audio.proj2.register_forward_hook(save("audio"))
  tower.merger.register_forward_hook(save("image"))
  layer = parent.config.talker_config.accept_hidden_layer
  text.layers[layer].register_forward_pre_hook(lambda _, a: features.update(hidden=a[0]))
  spans = [(13, 13 + rows, "audio"), (4, 10, "image")]

  class Fusion(TorchFunctionMode):
    def __torch_function__(self, fn, types, args=(), kwargs=None):
      nonlocal split_count
      # DeepStack needs concrete indices for boolean indexing, including after the scatter.
      if fn is torch.Tensor.to and args[0].dtype == torch.bool and args[0].shape[:2] == ids.shape:
        return args[0]
      out = fn(*args, **(kwargs or {}))
      if fn is torch.index_select and "audio_chunks" in report and not audio_layers:
        # Only the last chunk can have padding in a single audio stream.
        if (
          args[0].size(0) != len(chunks) * padded_rows
          or args[1] != 0
          or not torch.equal(args[2], torch.arange(rows))
        ):
          raise ValueError("wrong audio gather order")
        features["encoded"] = out
      if fn is torch.split and "encoded" in features and audio_layers < len(audio.layers):
        # Observe the actual Q/K/V partitions, including changes inside attention.
        if (kwargs or {}).get("dim") != 2 or args[1] != splits or args[0].size(2) != rows:
          raise ValueError(f"wrong audio attention split at layer {audio_layers}")
        split_count += 1
      if (
        fn is torch.cat
        and len(args[0]) == 1
        and args[0][0]._base is features.get("image")
        and "image" in features
      ):
        features["rows"] = out
      if fn is torch.Tensor.masked_scatter:
        if not spans:
          raise ValueError("extra Thinker scatter")
        start, end, kind = spans.pop(0)
        source = features.get("rows" if kind == "image" else "audio")
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, start:end] = True
        if (
          source is None
          or args[0] is not features.get("words")
          or args[2] is not source
          or source.shape != (end - start, cfg.text_config.hidden_size)
          or not torch.equal(args[1], mask.unsqueeze(-1))
        ):
          raise ValueError(f"wrong {kind} scatter")
        features["words"] = out
      return out

  extra = {
    "pixel_values": torch.empty(
      24,
      vision.in_channels * vision.temporal_patch_size * vision.patch_size**2,
      device="meta",
      dtype=torch.bfloat16,
    ),
    "image_grid_thw": grid,
    "interp_indices": indices.to("meta"),
    "interp_weights": weights.to("meta"),
    "input_features": mel.clone(),
    "feature_attention_mask": (index < frames).long()[None],
  }
  history = []
  cache = None
  for i, token in enumerate((ids, torch.tensor([[11]]), torch.tensor([[12]]))):
    positions = _omni3_positions(model, token, grid, cache, report, "thinker", frames)
    features.clear()
    with Fusion(), _SpeechCache("Thinker", cache, text.layers) as state:
      state.bind_positions(text, positions)
      out = model(
        input_ids=token,
        position_ids=positions,
        cache=cache,
        use_cache=True,
        output_hidden_states=True,
        **extra,
      )
    extra.clear()
    if audio_layers != cfg.audio_config.encoder_layers or "audio_chunks" not in report:
      raise ValueError("missing audio chunks or encoder layers")
    if (
      spans
      or out.hidden_states is None
      or len(out.hidden_states) <= layer
      or out.hidden_states[0] is not features.get("words")
      or out.hidden_states[layer] is not features.get("hidden")
    ):
      raise ValueError("wrong Thinker hidden state or modality source")
    state.check(out, cfg.text_config, ids.size(1) + i)
    _check_step(report, "thinker", out, cfg.text_config, ids.size(1), i)
    history.append(out.hidden_states)
    cache = out.cache
  return tuple(torch.cat([h[i] for h in history], dim=1) for i in (0, layer))


def _omni3_bridge(parent, ids, embed, hidden):
  cfg = parent.config
  talker = parent.talker
  multimodal = (ids == cfg.thinker_config.image_token_id) | (
    ids == cfg.thinker_config.audio_token_id
  )
  projected = {}
  selected = {}
  written = []

  class UserRows(TorchFunctionMode):
    def __torch_function__(self, fn, types, args=(), kwargs=None):
      out = fn(*args, **(kwargs or {}))
      if fn is torch.Tensor.__getitem__ and isinstance(args[1], torch.Tensor):
        rows = args[1]
        kind = "hidden" if args[0]._base is hidden else "text"
        want = multimodal[:, :-3]
        if (kind == "text" and args[0]._base is not embed) or not torch.equal(
          rows, want if kind == "hidden" else ~want
        ):
          raise ValueError("wrong user projection rows")
        selected[kind] = out
      if fn is torch.Tensor.__setitem__:
        kind = "hidden" if not written else "text"
        mask = multimodal[:, :-3]
        if args[2] is not projected.get(kind) or not torch.equal(
          args[1], mask if not written else ~mask
        ):
          raise ValueError("wrong user projection assignment")
        written.append(args[0])
      return out

  def projection(module, args, out):
    kind = "hidden" if module is talker.hidden_projection else "text"
    if args[0] is not selected.get(kind):
      raise ValueError("wrong user projection source")
    projected[kind] = out

  with (
    UserRows(),
    talker.hidden_projection.register_forward_hook(projection),
    talker.text_projection.register_forward_hook(projection),
  ):
    user = parent._get_talker_user_parts(0, ids.size(1) - 3, multimodal, hidden, embed)
  if len(written) != 2 or any(x is not user for x in written):
    raise ValueError("missing user projection")
  special = torch.tensor([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]])
  bos, eos, pad = talker.text_projection(parent.thinker.get_input_embeddings()(special)).chunk(
    3, dim=1
  )

  class Assistant(TorchFunctionMode):
    text = tail = None

    def __torch_function__(self, fn, types, args=(), kwargs=None):
      result = fn(*args, **(kwargs or {}))
      if fn is torch.cat and len(args[0]) == 2 and self.text is not None:
        last, marker = args[0]
        if (
          last._base is self.text
          and last.storage_offset() == self.text[:, 4:].storage_offset()
          and marker._base is eos._base
          and marker.storage_offset() == eos.storage_offset()
        ):
          self.tail = result
      return result

  def assistant_text(_, args, out):
    if (
      args[0]._base is not embed
      or args[0].storage_offset() != embed[:, ids.size(1) - 3 :].storage_offset()
    ):
      raise ValueError("wrong assistant text projection")
    route.text = out

  with Assistant() as route, talker.text_projection.register_forward_hook(assistant_text):
    assistant, markers, tail = parent._get_talker_assistant_parts(
      ids.size(1) - 3, embed.size(1), cfg.talker_config.speaker_id["ethan"], embed, pad, bos, eos
    )
  width = cfg.talker_config.text_config.hidden_size
  if (
    assistant.shape != (1, 9, width)
    or markers.shape != (1, 9)
    or tail is not route.tail
    or tail.shape != (1, 2, width)
  ):
    raise ValueError("wrong assistant prefix or trailing text")
  return torch.cat((user, assistant), dim=1), tail, pad


def _omni3_codes(talker, out, tail, pad, index, report):
  from types import SimpleNamespace

  predictor = talker.code_predictor
  cfg = predictor.config
  past = out.hidden_states[0][-1]
  codes = torch.arange(1, 17).view(1, -1) + index * 16
  embeddings = []
  heads = []
  lengths = []

  def record_embedding(module, args, result):
    group = len(embeddings)
    owner = (
      talker.get_input_embeddings() if not group else predictor.get_input_embeddings()[group - 1]
    )
    if module is not owner or not torch.equal(args[0], codes[:, group : group + 1]):
      raise ValueError("wrong predictor code groups")
    embeddings.append(result)

  def record_head(module, args, result):
    heads.append((module, result))

  # Keep the real Talker preparation and all predictor forwards. Only token
  # selection is forced, since meta logits have no values to sample.
  def forced(inputs_embeds, max_new_tokens, **kwargs):
    if inputs_embeds is not path.seed or max_new_tokens != 15:
      raise ValueError("wrong predictor input")
    history = []
    cache = None
    for i in range(15):
      with _SpeechCache("predictor", cache, predictor.model.layers) as state:
        pred = predictor(
          inputs_embeds=inputs_embeds if not i else None,
          input_ids=codes[:, i : i + 1] if i else None,
          cache=cache,
          generation_steps=i,
          use_cache=True,
          output_hidden_states=True,
        )
      state.check(pred, cfg, i + 2)
      cache = pred.cache
      lengths.append(cache.get_seq_length())
      if (
        pred.generation_steps != i + 1
        or len(heads) != i + 1
        or heads[i][0] is not predictor.lm_head[i]
        or pred.logits is not heads[i][1]
        or pred.logits.shape != (1, 1 if i else 2, cfg.vocab_size)
        or pred.hidden_states[0] is not (embeddings[i] if i else inputs_embeds)
      ):
        raise ValueError(f"wrong predictor head or state at group {i + 1}")
      history.append(pred.hidden_states)
    return SimpleNamespace(sequences=codes[:, 1:], hidden_states=history)

  class Condition(TorchFunctionMode):
    seed = packed = summed = conditioned = None

    def __torch_function__(self, fn, types, args=(), kwargs=None):
      result = fn(*args, **(kwargs or {}))
      if fn is torch.cat and embeddings:
        parts = args[0]
        if len(parts) == 2 and parts[1] is embeddings[0]:
          first = parts[0]
          if first._base is not past or first.storage_offset() != past[:, -1:].storage_offset():
            raise ValueError("wrong predictor input history")
          self.seed = result
        elif len(parts) == 16 and all(x is y for x, y in zip(parts, embeddings, strict=True)):
          self.packed = result
      if (
        fn is torch.Tensor.sum
        and args[0] is self.packed
        and args[1:] == (1,)
        and (kwargs or {}).get("keepdim")
      ):
        self.summed = result
      if fn is torch.Tensor.add and args[0] is self.summed:
        text = args[1]
        if index < 2:
          if text._base is not tail or text.storage_offset() != tail[:, index].storage_offset():
            raise ValueError("wrong trailing text conditioning")
        elif text is not pad:
          raise ValueError("wrong padding conditioning")
        self.conditioned = result
      return result

  path = Condition()
  with ExitStack() as stack:
    for module in (talker.get_input_embeddings(), *predictor.get_input_embeddings()):
      stack.enter_context(module.register_forward_hook(record_embedding))
    for head in predictor.lm_head:
      stack.enter_context(head.register_forward_hook(record_head))
    predictor.generate = forced
    try:
      with path:
        inputs = talker.prepare_inputs_for_generation(
          codes[:, :1],
          cache=out.cache,
          hidden_states=out.hidden_states,
          generation_step=out.generation_step,
          trailing_text_hidden=tail,
          tts_pad_embed=pad,
          use_cache=True,
        )
    finally:
      del predictor.generate
  if (
    path.conditioned is None
    or inputs.get("inputs_embeds") is not path.conditioned
    or inputs.get("cache") is not out.cache
    or len(lengths) != 15
  ):
    raise ValueError("missing Talker conditioning or cache")
  if not torch.equal(inputs["residual_codes"], codes):
    raise ValueError("wrong Talker code groups")
  report.setdefault("predictor_lengths", []).append(lengths)
  return inputs, codes


def _omni3_wave(model, codes, report):
  cfg = model.config
  groups = cfg.num_quantizers
  offset = torch.arange(groups).reshape(1, -1, 1) * cfg.codebook_size
  if (
    model.code_offset.shape != offset.shape
    or model.code_embedding.num_embeddings != groups * cfg.codebook_size
  ):
    raise ValueError("wrong Code2Wav codebook layout")
  model.code_offset = offset
  stride = math.prod(cfg.upsampling_ratios) * math.prod(cfg.upsample_rates)
  if model.total_upsample != stride or codes.size(-1) != 3:
    raise ValueError("wrong Code2Wav waveform geometry")
  chunks = []

  def rows(_, args, out):
    if len(chunks) >= len(plan):
      raise ValueError("extra Code2Wav waveform chunk")
    start, end, _ = plan[len(chunks)]
    if not torch.equal(args[0], codes[..., start:end] + offset):
      raise ValueError("wrong Code2Wav codebook indices")
    path.embeddings = out

  def causal(_, args, kwargs):
    if path.reduced is None or kwargs["inputs_embeds"] is not path.reduced:
      raise ValueError("wrong Code2Wav codebook mean")
    # SDPA's packed-sequence detection would read an unknown scalar on meta.
    n = path.reduced.size(1)
    kwargs["attention_mask"] = torch.ones(1, 1, n, n, dtype=torch.bool).tril().to("meta")
    return args, kwargs

  class Wave(TorchFunctionMode):
    embeddings = reduced = final = clamped = joined = None

    def __torch_function__(self, fn, types, args=(), kwargs=None):
      result = fn(*args, **(kwargs or {}))
      if fn is torch.Tensor.mean and args[0] is self.embeddings and args[1:] == (1,):
        self.reduced = result
      if fn is torch.Tensor.clamp and args[0] is self.final and kwargs == {"min": -1, "max": 1}:
        self.clamped = result
      if fn is torch.cat and len(chunks) == len(plan) and len(args[0]) == len(plan):
        for part, (source, crop) in zip(args[0], chunks, strict=True):
          if (
            part._base is not source
            or part.storage_offset() != source.storage_offset() + crop
            or part.stride() != source.stride()
            or part.shape != source[..., crop:].shape
          ):
            raise ValueError("wrong waveform chunk order or context crop")
        self.joined = result
      return result

  def samples(_, args, out):
    start, end, context = plan[len(chunks)]
    length = (end - start) * math.prod(cfg.upsampling_ratios)
    for rate in cfg.upsample_rates:
      length = (length - 1) * rate
    if path.clamped is None or out is not path.clamped or out.shape != (1, 1, length):
      raise ValueError("wrong waveform source")
    chunks.append((out, context * stride))
    path.embeddings = path.reduced = path.clamped = path.final = None

  model.code_embedding.register_forward_hook(rows)
  model.pre_transformer.register_forward_pre_hook(causal, with_kwargs=True)
  model.decoder[-1].register_forward_hook(lambda _, a, o: setattr(path, "final", o))
  model.register_forward_hook(samples)
  report["codes"] = list(codes.shape)
  # Each tuple gives the code slice [start, end) and its repeated left context.
  for name, plan in (("waveform", [(0, 3, 0)]), ("chunked_waveform", [(0, 2, 0), (1, 3, 1)])):
    chunks.clear()
    with Wave() as path:
      wav = (
        model.chunked_decode(codes)
        if len(plan) == 1
        else model.chunked_decode(codes, chunk_size=2, left_context_size=1)
      )
    lengths = [out.size(-1) - crop for out, crop in chunks]
    if len(chunks) != len(plan) or wav is not path.joined or wav.shape != (1, 1, sum(lengths)):
      raise ValueError("wrong Code2Wav waveform")
    report[name] = list(wav.shape)
    if len(plan) > 1:
      report["chunk_samples"] = lengths


@torch.no_grad()
def qwen3_speech_forward(config: dict, *, frames: int = 101) -> dict:
  """Check forced Qwen3-Omni Instruct speech stages, recording any native position gap."""
  from transformers import Qwen3OmniMoeForConditionalGeneration

  cfg = _qwen3_speech_config(config)
  t = cfg.thinker_config
  audio = t.audio_config
  size = 2 * audio.n_window
  if (
    type(frames) is not int
    or type(audio.conv_chunksize) is not int
    or not 0 < frames <= min(256**2 - 2, size * audio.conv_chunksize)
    or audio.num_mel_bins < 2
  ):
    raise ValueError(
      "expected positive audio frames fitting one convolution batch and two BF16 lanes"
    )
  chunks = [min(size, frames - i) for i in range(0, frames, size)]
  rows = sum((n + 7) // 8 for n in chunks)
  ids = torch.tensor(
    [
      [
        cfg.im_start_token_id,
        cfg.user_token_id,
        7,
        t.vision_start_token_id,
        *[t.image_token_id] * 6,
        t.vision_end_token_id,
        8,
        t.audio_start_token_id,
        *[t.audio_token_id] * rows,
        t.audio_end_token_id,
        9,
        cfg.im_end_token_id,
        7,
        cfg.im_start_token_id,
        cfg.assistant_token_id,
        7,
      ]
    ]
  )
  grid = torch.tensor([[1, 4, 6]])
  with torch.device("meta"):
    parent: Any = Qwen3OmniMoeForConditionalGeneration(cfg).eval().bfloat16()
    parent.tie_weights()
  report: dict[str, Any] = {"native_position_error": None, "automatic_generation": False}
  embed, hidden = _omni3_thinker(parent, ids, grid, report, chunks, rows)
  prompt, tail, pad = _omni3_bridge(parent, ids, embed, hidden)
  talker = parent.talker
  talker_ids = torch.cat((ids[:, :-3], torch.full((1, 9), cfg.tts_pad_token_id)), dim=1)
  inputs = {"inputs_embeds": prompt}
  code_frames = []
  final = []
  talker.model.norm.register_forward_hook(lambda _, args, out: final.append(out))
  text = cfg.talker_config.text_config
  cache = None
  expected = None
  for i in range(4):
    token = talker_ids if i == 0 else talker_ids[:, -1:]
    positions = _omni3_positions(
      talker, token, grid, cache, report, "talker", frames, parent.thinker
    )
    with _SpeechCache("Talker", cache, talker.model.layers) as state:
      state.bind_positions(talker.model, positions)
      out = talker(**inputs, position_ids=positions, output_hidden_states=True)
    if (
      out.generation_step != i
      or len(final) != i + 1
      or out.hidden_states[0][-1] is not final[-1]
      or out.hidden_states[0][0] is not inputs["inputs_embeds"]
    ):
      raise ValueError("wrong Talker step or hidden state")
    state.check(out, text, prompt.size(1) + i)
    _check_step(report, "talker", out, text, prompt.size(1), i)
    cache = out.cache
    frame = out.hidden_states[1]
    if (expected is None and frame is not None) or (
      expected is not None and (frame is None or not torch.equal(frame, expected))
    ):
      raise ValueError("wrong returned code groups")
    if i:
      code_frames.append(frame)
    if i < 3:
      inputs, expected = _omni3_codes(talker, out, tail, pad, i, report)
  _omni3_wave(parent.code2wav, torch.stack(code_frames, dim=2), report)
  return report


def _media_rows(cfg):
  # Two image shapes have equal area. Both videos also have equal token counts.
  layouts = (((1, 2, 3), (1, 3, 2), (1, 1, 4)), ((2, 3, 2), (3, 2, 2)))
  grids = [torch.tensor([[t, 2 * h, 2 * w] for t, h, w in group]) for group in layouts]
  seconds = (0.5, 0.25)
  ids = torch.zeros(2, 31, dtype=torch.long)
  expected = torch.zeros(4, 2, 31)
  report = {
    "image_spans": [],
    "video_spans": [],
    "video_positions": [],
    "next_positions": [],
    "logits": [],
  }
  for row, sequence in enumerate((((0, 0), (1, 0), (0, 1)), ((1, 1), (0, 2)))):
    col = row * 10
    expected[0, row, col:] = torch.arange(31 - col)
    start = 0.0
    for kind, item in sequence:
      frames, height, width = layouts[kind][item]
      ids[row, col] = cfg.vision_start_token_id
      expected[1:, row, col] = start
      col += 1
      start += 1
      stamps = [start + f * seconds[row] * cfg.position_id_per_seconds for f in range(frames)]
      if kind:
        report["video_positions"].append(stamps)
      span = "video_spans" if kind else "image_spans"
      report[span].append([row, col, col + height * width * frames])
      for time in stamps:
        for y in range(height):
          for x in range(width):
            ids[row, col] = cfg.video_token_id if kind else cfg.image_token_id
            expected[1:, row, col] = torch.tensor([time, start + y, start + x])
            col += 1
      start = max(stamps[-1] + 1, start + height, start + width)
      ids[row, col] = cfg.vision_end_token_id
      expected[1:, row, col] = start
      col += 1
      start += 1
    ids[row, col] = 7 + row
    expected[1:, row, col] = start
    report["next_positions"].append(start + 1)
  return ids, grids, torch.tensor(seconds), expected, report


@torch.no_grad()
def qwen3_media_batch(config: dict) -> dict:
  """Check unequal packed images and video through Qwen3-Omni Thinker prefill and decode."""
  from transformers import Qwen3OmniMoeThinkerForConditionalGeneration
  from transformers.vision_utils import get_vision_interpolation_indices_and_weights

  cfg = _qwen3_speech_config(config).thinker_config
  vision, text = cfg.vision_config, cfg.text_config
  if config["thinker_config"].get(
    "position_id_per_seconds"
  ) != 13 or vision.deepstack_visual_indexes != [8, 16, 24]:
    raise ValueError("expected Instruct video clock and DeepStack levels")
  ids, grids, seconds, expected, report = _media_rows(cfg)
  mask = (ids != 0).long()
  text._attn_implementation = "eager"
  with torch.device("meta"):
    model: Any = Qwen3OmniMoeThinkerForConditionalGeneration(cfg).eval().bfloat16()
    model.tie_weights()
    pixels = [
      torch.empty(
        n,
        vision.in_channels * vision.temporal_patch_size * vision.patch_size**2,
        dtype=torch.bfloat16,
      )
      for n in (64, 96)
    ]
  media = {
    "image_grid_thw": grids[0].clone(),
    "video_grid_thw": grids[1].clone(),
    "video_second_per_grid": seconds,
  }
  prepare = model._prepare_position_ids_for_generation
  pos = prepare(ids, dict(attention_mask=mask, **media))
  if pos.shape != expected.shape or not torch.equal(pos[:, mask.bool()], expected[:, mask.bool()]):
    raise ValueError("wrong Qwen3-Omni batch positions")
  next_ids = torch.tensor(report["next_positions"]).view(2, 1)
  if model.model.rope_deltas is None or not torch.equal(
    model.model.rope_deltas, next_ids - mask.sum(1, keepdim=True)
  ):
    raise ValueError("wrong Qwen3-Omni row delta")
  tower = model.model.visual
  decoder = model.model.language_model
  sizes = ((6, 6, 4), (12, 12))
  masks = (ids == cfg.image_token_id, ids == cfg.video_token_id)
  visual = masks[0] | masks[1]
  sources = {}
  joined = {}
  stack = []
  views = []

  def vision_inputs(_, args, kwargs):
    i = len(views)
    if i > 1 or args[0] is not pixels[i] or not torch.equal(kwargs["grid_thw"], grids[i]):
      raise ValueError("wrong Qwen3-Omni media grid or pixels")
    views.append(i)
    indices, weights = get_vision_interpolation_indices_and_weights(
      grids[i],
      tower.num_grid_per_side,
      mode=tower.interpolation_mode,
      align_corners=tower.interpolation_align_corners,
      spatial_merge_size=2,
    )
    kwargs.update(interp_indices=indices.to("meta"), interp_weights=weights.to("meta"))
    return args, kwargs

  def project(level):
    def save(_, args, out):
      sources[out] = (views[-1], level)

    return save

  class Media(TorchFunctionMode):
    count = rotations = level = 0
    fused = residual = target = rows = combined = None

    def __torch_function__(self, fn, types, args=(), kwargs=None):
      if fn is torch.Tensor.to and args[0].dtype == torch.bool and args[0].shape[:2] == ids.shape:
        return args[0]
      out = fn(*args, **(kwargs or {}))
      if fn is torch.cat and args[0] and args[0][0]._base in sources:
        parts = args[0]
        root = parts[0]._base
        kind, level = sources[root]
        offset = 0
        if len(parts) != len(sizes[kind]):
          raise ValueError("wrong media split count")
        for part, n in zip(parts, sizes[kind], strict=True):
          if (
            part._base is not root
            or part.shape != (n, text.hidden_size)
            or part.storage_offset() != offset
            or not part.is_contiguous()
          ):
            raise ValueError("wrong media split order")
          offset += part.numel()
        joined[kind, level] = out
      elif fn is torch.Tensor.masked_scatter:
        i = self.count
        if (
          i >= 2
          or args[0] is not self.fused
          or args[2] is not joined.get((i, -1))
          or not torch.equal(args[1], masks[i].unsqueeze(-1))
        ):
          raise ValueError("wrong media scatter or split source")
        self.fused = out
        self.count += 1
      elif fn is torch.Tensor.__setitem__ and args[0].shape == (40, text.hidden_size):
        level, kind = divmod(len(stack), 2)
        if (
          args[2] is not joined.get((kind, level))
          or not torch.equal(args[1][0], masks[kind][visual])
          or kind
          and args[0] is not stack[-1]
        ):
          raise ValueError("wrong DeepStack assignment")
        stack.append(args[0])
      elif fn is torch.Tensor.clone and args[0] is self.residual:
        self.target = out
      elif fn is torch.Tensor.__getitem__ and args[0] is self.target:
        if not torch.equal(args[1][0], visual):
          raise ValueError("wrong DeepStack row selection")
        self.rows = out
      elif fn is torch.Tensor.add and args[0] is self.rows:
        if self.level >= 3 or args[1] is not stack[2 * self.level]:
          raise ValueError("wrong DeepStack residual source")
        self.combined = out
      elif fn is torch.Tensor.__setitem__ and args[0] is self.target:
        if args[2] is not self.combined or not torch.equal(args[1][0], visual):
          raise ValueError("wrong DeepStack residual placement")
        self.level += 1
      elif fn is torch.Tensor.expand and args[1:] == (3, -1, -1):
        actual = args[0]
        if actual is not positions and (
          actual._base is not positions
          or actual.storage_offset() != 62
          or actual.stride() != (62, 31, 1)
          or actual.shape != (3, 2, 31)
        ):
          raise ValueError("wrong rotary position lanes")
        self.rotations += 1
      return out

  path = Media()

  def next_input(_, args):
    if not step and (args[0] is not path.target or path.combined is None):
      raise ValueError("lost DeepStack residual at next layer")
    path.target = path.rows = path.combined = None

  def receive(_, args, kwargs):
    if (
      kwargs.get("position_ids") is not positions
      or kwargs.get("attention_mask") is not padding
      or kwargs.get("inputs_embeds") is not path.fused
      or path.count != 2
    ):
      raise ValueError("wrong batch decoder input")
    levels = kwargs.get("deepstack_visual_embeds")
    if step:
      if levels is not None or kwargs.get("visual_pos_masks") is not None:
        raise ValueError("unexpected DeepStack decode")
    elif (
      levels is None
      or len(levels) != 3
      or len(stack) != 6
      or any(levels[i] is not stack[2 * i] for i in range(3))
      or not torch.equal(kwargs["visual_pos_masks"], visual)
    ):
      raise ValueError("missing DeepStack placements")

  tower.register_forward_pre_hook(vision_inputs, with_kwargs=True)
  tower.rotary_emb.register_forward_pre_hook(lambda _, a: (a[0], a[1].to("meta")))
  tower.merger.register_forward_hook(project(-1))
  for index, module in enumerate(tower.deepstack_merger_list):
    module.register_forward_hook(project(index))
  model.get_input_embeddings().register_forward_hook(
    lambda _, args, out: setattr(path, "fused", out)
  )
  decoder.register_forward_pre_hook(receive, with_kwargs=True)
  for i in range(3):
    decoder.layers[i].register_forward_hook(lambda _, a, out: setattr(path, "residual", out))
    decoder.layers[i + 1].register_forward_pre_hook(next_input)
  cache = None
  inputs = dict(pixel_values=pixels[0], pixel_values_videos=pixels[1], **media)
  for step in (0, 1):
    if step:
      mask = torch.nn.functional.pad(mask, (0, 1), value=1)
      pos = prepare(ids[:, -1:], {"cache": cache, "attention_mask": mask})[:, :, -1:]
      if not torch.equal(pos, next_ids.unsqueeze(0)):
        raise ValueError("wrong fractional continuation")
      inputs.clear()
    positions, padding = pos.to("meta"), mask.to("meta")
    with path, _SpeechCache("Thinker", cache, decoder.layers) as state:
      out = model(
        input_ids=ids[:, -1:] if step else ids,
        position_ids=positions,
        attention_mask=padding,
        cache=cache,
        use_cache=True,
        **inputs,
      )
    state.check(out, text, 31 + step, batch=2)
    cache = out.cache
    if path.level != 3:
      raise ValueError("missing DeepStack residual")
    if path.rotations != step + 1 or out.logits.shape != (2, 1 if step else 31, text.vocab_size):
      raise ValueError("wrong rotary calls or batch logits")
    report["logits"].append(list(out.logits.shape))
  return report
