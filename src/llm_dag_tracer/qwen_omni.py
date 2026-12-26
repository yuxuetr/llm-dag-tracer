"""Forced audio and speech stages for the official Qwen2.5-Omni meta model."""

import math
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as omni


def _audio_prompt(thinker, frames, report):
  cfg = thinker.config
  tower = thinker.model.audio_tower
  tokens = (frames + 1) // 4
  ids = torch.tensor(
    [[cfg.audio_start_token_id, *([cfg.audio_token_id] * tokens), cfg.audio_end_token_id, 7]]
  )
  # Two sentinel frames beyond the feature mask must never enter the convolution.
  features = torch.arange(1, frames + 3, dtype=torch.float32).expand(
    1, tower.config.num_mel_bins, -1
  )
  mask = (features[:, 0] <= frames).long()
  expected_mask = (ids == cfg.audio_token_id).unsqueeze(-1)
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
    projected = placeholder = merged = None
    pools = 0
    gathered = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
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
        if (
          args[1] is not self.placeholder
          or args[2] is not self.projected
          or self.merged is not None
        ):
          raise ValueError("unexpected audio source or placeholder mask")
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
  with insertion:
    result = thinker(
      input_ids=ids,
      input_features=features,
      feature_attention_mask=mask,
      position_ids=torch.arange(ids.size(1)).expand(3, 1, -1).to("meta"),
      output_hidden_states=True,
      use_cache=True,
    )
  if (
    not insertion.gathered
    or report["audio_layers"] != tower.config.encoder_layers
    or insertion.pools != 2
    or result.hidden_states[0] is not insertion.merged
    or report.get("audio_features") != [tokens, cfg.text_config.hidden_size]
  ):
    raise ValueError("unexpected audio pooling, projection or Thinker input")
  return ids, expected_mask, result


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

  def check_step(name, output, model, length, step):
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

  ids, mask, prompt = _audio_prompt(thinker, frames, report)
  length = ids.size(1)
  check_step("thinker", prompt, text, length, 0)
  word = torch.tensor([[8]])
  reply = thinker(
    input_ids=word,
    position_ids=torch.full((3, 1, 1), length, device="meta"),
    cache=prompt.cache,
    use_cache=True,
    output_hidden_states=True,
  )
  check_step("thinker", reply, text, length, 1)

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
  check_step("talker", start, sc, length + 2, 0)
  codes = torch.tensor([[23, 27]])
  step = talker(
    input_ids=codes[:, :1],
    cache=start.cache,
    attention_mask=torch.ones(1, length + 3, dtype=torch.long),
    thinker_reply_part=start.thinker_reply_part,
    use_cache=True,
  )
  check_step("talker", step, sc, length + 2, 1)
  if (
    start.thinker_reply_part is not tail
    or step.thinker_reply_part.shape != (1, 1, text.hidden_size)
    or report["bridge"] != [[1, n, sc.hidden_size] for n in (length + 2, 1)]
  ):
    raise ValueError("unexpected Talker bridge continuation")
  _speech_output(parent.token2wav, codes.to("meta"), report)
  return report
