"""Tests for zero-weight audio model tracing, folding, and checkpoint auditing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from transformers import (
  EncodecConfig,
  HubertConfig,
  MimiConfig,
  MusicgenConfig,
  MusicgenDecoderConfig,
  Qwen2AudioConfig,
  Qwen2AudioEncoderConfig,
  Qwen2Config,
  T5Config,
  Wav2Vec2Config,
  WhisperConfig,
)
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
  Qwen2_5OmniAudioEncoderConfig,
  Qwen2_5OmniConfig,
  Qwen2_5OmniThinkerConfig,
)

from llm_dag_tracer import (
  extract_components,
  extract_graph,
  to_model_explorer_collection,
  to_model_explorer_node_data,
)
from llm_dag_tracer.cli import main as cli_main
from llm_dag_tracer.meta_loader import select_component_config
from llm_dag_tracer.verify import elementwise_flops, operator_work


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
  """Writes a minimal valid safetensors file with exact header offsets and zeroed payload."""
  header: dict[str, object] = {"__metadata__": {"format": "pt"}}
  cursor = 0
  for name, (dtype, shape, nbytes) in tensors.items():
    header[name] = {
      "dtype": dtype,
      "shape": shape,
      "data_offsets": [cursor, cursor + nbytes],
    }
    cursor += nbytes
  header_bytes = json.dumps(header).encode("utf-8")
  with path.open("wb") as fh:
    fh.write(struct.pack("<Q", len(header_bytes)))
    fh.write(header_bytes)
    fh.write(b"\x00" * cursor)


def _assert_all_static_shapes(ir) -> None:
  for node in ir.nodes:
    for t in (*node.inputs, *node.outputs):
      assert all(d >= 0 for d in t.shape), f"Dynamic dim in {node.label}: {t}"


def test_whisper_audio_encoder_folding_and_preprocessor_override(tmp_path: Path) -> None:
  cfg = WhisperConfig(
    encoder_layers=4,
    decoder_layers=2,
    d_model=64,
    encoder_attention_heads=4,
    decoder_attention_heads=4,
    encoder_ffn_dim=128,
    decoder_ffn_dim=128,
    num_mel_bins=80,
    max_source_positions=200,
    vocab_size=256,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=1,
  )
  cfg.save_pretrained(tmp_path)
  (tmp_path / "preprocessor_config.json").write_text(
    json.dumps(
      {
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 80,
        "sampling_rate": 16000,
        "nb_max_frames": 400,
      }
    ),
    encoding="utf-8",
  )

  folded = extract_graph(tmp_path, component="auto", fold_layers=True)
  unfolded = extract_graph(tmp_path, component="audio", fold_layers=False)

  assert folded.model.component == "audio"
  assert folded.trace.export_strategy == "export_non_strict"
  assert folded.layer_folding.folded is True
  assert folded.layer_folding.original_num_layers == 4
  assert folded.layer_folding.traced_num_layers == 1
  assert folded.inputs[0].name == "input_features"
  assert folded.inputs[0].shape == [1, 80, 400]
  assert folded.outputs[0].shape == [1, 200, 64]
  assert folded.summary.full_param_count == unfolded.summary.full_param_count
  assert folded.summary.full_flops == unfolded.summary.full_flops
  assert folded.summary.op_counts.get("nn.Conv1d", 0) >= 2
  assert folded.enrichment is not None
  assert folded.enrichment.preprocessor is not None
  assert folded.enrichment.preprocessor.sampling_rate == 16000
  assert folded.enrichment.preprocessor.feature_size == 80
  _assert_all_static_shapes(folded)


def test_qwen2_audio_subconfig_and_dtype_inheritance() -> None:
  root = Qwen2AudioConfig(
    audio_config=Qwen2AudioEncoderConfig(
      encoder_layers=3,
      d_model=64,
      encoder_attention_heads=4,
      encoder_ffn_dim=128,
      num_mel_bins=128,
      max_source_positions=100,
    ),
    text_config=Qwen2Config(
      vocab_size=256,
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=2,
      num_attention_heads=4,
      num_key_value_heads=2,
    ),
    dtype="bfloat16",
  )
  ir = extract_graph(root, component="audio", fold_layers=True)
  assert ir.model.component == "audio"
  assert ir.model.model_type == "qwen2_audio_encoder"
  assert ir.model.dtype == "bfloat16"
  assert ir.layer_folding.original_num_layers == 3
  assert ir.layer_folding.traced_num_layers == 1
  assert ir.inputs[0].shape == [1, 128, 200]
  assert ir.outputs[0].shape == [1, 50, 64]
  assert ir.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(ir)


def test_qwen2_5_omni_nested_audio_tower_static_export() -> None:
  audio_cfg = Qwen2_5OmniAudioEncoderConfig(
    encoder_layers=2,
    d_model=64,
    encoder_attention_heads=4,
    encoder_ffn_dim=128,
    num_mel_bins=64,
    max_source_positions=200,
    n_window=20,
    output_dim=64,
  )
  thinker_cfg = Qwen2_5OmniThinkerConfig(
    audio_config=audio_cfg.to_dict(),
    text_config={
      "vocab_size": 256,
      "hidden_size": 64,
      "intermediate_size": 128,
      "num_hidden_layers": 1,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
    },
  )
  root = Qwen2_5OmniConfig(thinker_config=thinker_cfg.to_dict())
  sub, resolved = select_component_config(root, "audio")
  assert resolved == "audio"
  assert sub.model_type == "qwen2_5_omni_audio_encoder"

  ir = extract_graph(root, component="audio", fold_layers=True)
  assert ir.trace.export_strategy == "export_non_strict"
  assert ir.layer_folding.original_num_layers == 2
  assert ir.layer_folding.traced_num_layers == 1
  assert ir.inputs[0].shape == [1, 64, 80]
  assert ir.summary.op_counts.get("nn.Conv1d", 0) >= 2
  assert ir.summary.full_flops > 0
  _assert_all_static_shapes(ir)


@pytest.mark.parametrize("frames", [19, 39, 40, 41, 43, 83])
def test_omni_partial_audio_export(tmp_path, frames):
  cfg = Qwen2_5OmniAudioEncoderConfig(
    encoder_layers=2,
    d_model=64,
    encoder_attention_heads=4,
    encoder_ffn_dim=128,
    num_mel_bins=64,
    max_source_positions=200,
    n_window=20,
    output_dim=96,
  )
  cfg.save_pretrained(tmp_path)
  (tmp_path / "preprocessor_config.json").write_text(json.dumps({"nb_max_frames": frames}))
  ir = extract_graph(tmp_path, component="audio", batch_size=2)
  assert ir.inputs[0].shape == [2, 64, frames]
  assert ir.outputs[0].shape == [2 * ((frames + 1) // 4), 96]
  _assert_all_static_shapes(ir)


@pytest.mark.parametrize(
  "key,value",
  [
    ("feature_size", 64),
    ("nb_max_frames", 1),
    ("nb_max_frames", 0),
    ("nb_max_frames", True),
    ("nb_max_frames", 203.0),
  ],
)
def test_omni_invalid_audio_metadata(key, value):
  from llm_dag_tracer.meta_loader import prepare_meta_model

  with pytest.raises(ValueError, match=key):
    prepare_meta_model(
      Qwen2_5OmniAudioEncoderConfig(), component="audio", preprocessor_config={key: value}
    )


@pytest.mark.parametrize(
  ("layer", "length", "name"), [(47, 0, "Thinker"), (19, 41, "Talker"), (4, 15, "predictor")]
)
def test_qwen3_omni_wrong_new_kv(monkeypatch, layer, length, name):
  from test_upstream import public_config
  from transformers.cache_utils import DynamicCache

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  update = DynamicCache.update

  def swapped(self, k, v, i, *args, **kwargs):
    if i == layer and self.get_seq_length(i) == length:
      k, v = v, k
    return update(self, k, v, i, *args, **kwargs)

  monkeypatch.setattr(DynamicCache, "update", swapped)
  with pytest.raises(ValueError, match=f"{name} cache at layer {layer}"):
    qwen3_speech_forward(public_config("qwen3-omni-30b-a3b-instruct"))


def test_qwen3_omni_batched_media():
  from test_upstream import public_config

  from llm_dag_tracer.qwen_omni import qwen3_media_batch

  result = qwen3_media_batch(public_config("qwen3-omni-30b-a3b-instruct"))
  assert result["image_spans"] == [[0, 1, 7], [0, 23, 29], [1, 25, 29]]
  assert result["video_spans"] == [[0, 9, 21], [1, 11, 23]]
  assert result["video_positions"] == [[6, 12.5], [1, 4.25, 7.5]]
  assert result["next_positions"] == [20.5, 16.5]
  assert result["logits"] == [[2, 31, 152064], [2, 1, 152064]]


@pytest.mark.parametrize(
  ("change", "reason"),
  [
    ("clock", "positions"),
    ("padding", "positions"),
    ("delta", "delta"),
    ("decode", "continuation"),
    ("image", "split"),
    ("video", "split"),
    ("depth", "DeepStack"),
    ("bypass", "DeepStack"),
    ("rows", "DeepStack"),
    ("output", "DeepStack"),
    ("missing", "DeepStack"),
    ("rotation", "rotary"),
    ("mask", "decoder"),
    ("scatter", "scatter"),
  ],
)
def test_qwen3_omni_batched_changes(change, reason, monkeypatch):
  from test_upstream import public_config
  from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as om

  from llm_dag_tracer.qwen_omni import qwen3_media_batch

  cls, name = om.Qwen3OmniMoeThinkerForConditionalGeneration, "_prepare_position_ids_for_generation"
  if change in ("image", "video", "missing", "depth"):
    cls = om.Qwen3OmniMoeThinkerModel
    name = "get_video_features" if change == "video" else "get_image_features"
  elif change in ("bypass", "rows", "output"):
    cls, name = om.Qwen3OmniMoeThinkerTextModel, "_deepstack_process"
  elif change == "rotation":
    cls, name = om.Qwen3OmniMoeThinkerTextRotaryEmbedding, "forward"
  elif change == "mask":
    name = "forward"
  elif change == "scatter":
    cls, name = om.Qwen3OmniMoeThinkerModel, "get_placeholder_mask"
  original = getattr(cls, name)

  def changed(self, *args, **kwargs):
    if change == "bypass":
      return args[0]
    if change == "rows":
      return original(self, args[0], args[1], args[2].flip(0))
    if change == "output":
      return original(self, *args, **kwargs).flip(0)
    if change == "mask":
      kwargs["attention_mask"] = kwargs["attention_mask"].flip(0)
    if change == "rotation":
      return original(self, args[0], args[1].flip(1), **kwargs)
    out = original(self, *args, **kwargs)
    if change in ("image", "video"):
      a, b, *rest = out.pooler_output
      out.pooler_output = (b, a, *rest)
    elif change == "depth":
      out.deepstack_features = out.deepstack_features[::-1]
    elif change == "missing":
      out.deepstack_features = out.deepstack_features[:-1]
    elif change == "clock":
      out[1:, 0] = out[1:, 0].floor()
    elif change == "padding":
      out[0, 1, 10:] += 10
    elif change == "delta":
      self.model.rope_deltas = self.model.rope_deltas.flip(0)
    elif change == "decode" and out.size(0) == 1:
      out = out.floor()
    elif change == "scatter":
      return out[0], out[1].flip(0), out[2]
    return out

  monkeypatch.setattr(cls, name, changed)
  with pytest.raises(ValueError, match=reason):
    qwen3_media_batch(public_config("qwen3-omni-30b-a3b-instruct"))


def test_qwen3_omni_forced_generation():
  from test_upstream import public_config

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  raw = public_config("qwen3-omni-30b-a3b-instruct")
  result = qwen3_speech_forward(raw)
  assert raw == public_config("qwen3-omni-30b-a3b-instruct")
  assert result["native_position_error"] == "talker_config.audio_config"
  assert result["automatic_generation"] is False
  assert result["thinker_logits"] == [[1, 34, 152064], [1, 1, 152064], [1, 1, 152064]]
  assert result["talker_logits"] == [[1, 40, 3072]] + [[1, 1, 3072]] * 3
  assert result["thinker_positions"] == [31, 32]
  assert result["talker_positions"] == [37, 38, 39]
  assert result["predictor_lengths"] == [list(range(2, 17))] * 3
  assert result["codes"] == [1, 16, 3]
  assert result["waveform"] == [1, 1, 5205]
  assert result["audio_chunks"] == [100, 1]
  assert result["chunk_samples"] == [3285, 1365]
  assert result["chunked_waveform"] == [1, 1, 4650]


@pytest.mark.parametrize(
  "frames,rows,cuts",
  [
    (1, 1, [0, 1]),
    (8, 1, [0, 1]),
    (9, 2, [0, 2]),
    (99, 13, [0, 13]),
    (100, 13, [0, 13]),
    (101, 14, [0, 14]),
    (200, 26, [0, 26]),
    (201, 27, [0, 27]),
    (799, 104, [0, 104]),
    (800, 104, [0, 104]),
    (801, 105, [0, 104, 105]),
    (1601, 209, [0, 104, 208, 209]),
  ],
)
def test_qwen3_omni_speech_windows(frames, rows, cuts):
  from test_upstream import public_config

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  result = qwen3_speech_forward(public_config("qwen3-omni-30b-a3b-instruct"), frames=frames)
  assert result["native_position_error"] == "talker_config.audio_config"
  assert result["automatic_generation"] is False
  assert result["audio_chunks"] == [min(frames - i, 100) for i in range(0, frames, 100)]
  assert result["audio_boundaries"] == cuts
  assert result["thinker_logits"][0] == [1, 20 + rows, 152064]
  assert result["thinker_positions"] == list(range(17 + rows, 19 + rows))
  assert result["talker_logits"][0] == [1, 26 + rows, 3072]
  assert result["talker_positions"] == list(range(23 + rows, 26 + rows))
  assert result["predictor_lengths"] == [list(range(2, 17))] * 3
  assert result["chunk_samples"] == [3285, 1365]


@pytest.mark.parametrize("frames", [0, -1, True, 1.25, 50001])
def test_qwen3_omni_speech_frame_scope(frames):
  from test_upstream import public_config

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  with pytest.raises(ValueError, match="frames"):
    qwen3_speech_forward(public_config("qwen3-omni-30b-a3b-instruct"), frames=frames)


@pytest.mark.parametrize("stage", ["Thinker", "Talker"])
@pytest.mark.parametrize("change", ["prompt", "decode", "tables", "text"])
def test_qwen3_omni_consumed_positions(monkeypatch, stage, change):
  from test_upstream import public_config
  from transformers import Qwen3OmniMoeForConditionalGeneration as Parent

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  init = Parent.__init__

  def altered(self, *args, **kwargs):
    init(self, *args, **kwargs)
    decoder = self.talker.model if stage == "Talker" else self.thinker.model.language_model

    def shifted(_, a):
      if (a[1].size(-1) == 1) == (change == "decode"):
        return a[0], a[1] + 1

    def replace(_, a, kw):
      if change == "tables":
        kw["position_embeddings"] = kw["position_embeddings"][::-1]
      elif kw["position_ids"] is not None:
        kw["position_ids"] = kw["position_ids"] + 1

    if change in ("prompt", "decode"):
      decoder.rotary_emb.register_forward_pre_hook(shifted)
    else:
      decoder.layers[-1].self_attn.register_forward_pre_hook(replace, with_kwargs=True)

  monkeypatch.setattr(Parent, "__init__", altered)
  with pytest.raises(ValueError, match=f"{stage}.*position"):
    qwen3_speech_forward(public_config("qwen3-omni-30b-a3b-instruct"))


@pytest.mark.parametrize("change", ["window", "late", "tail", "attention"])
def test_qwen3_omni_speech_late_chunk(monkeypatch, change):
  from test_upstream import public_config
  from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as om

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  name = "get_audio_cu_seqlens" if change == "window" else "chunk_and_pad_features"
  original = getattr(om, name)

  def altered(*a, **kw):
    result = original(*a, **kw)
    if change == "window":
      result[1] -= 1
    elif change == "late":
      result[0][7, :, 98:] = result[0][7, :, 98:].flip(-1)
    else:
      result[0][-1, :, 1] = 1
    return result

  if change == "attention":
    attention = om.Qwen3OmniMoeAudioAttention
    forward = attention.forward

    def shifted(self, *a, **kw):
      kw["cu_seqlens"] = kw["cu_seqlens"].clone()
      kw["cu_seqlens"][1] -= 1
      return forward(self, *a, **kw)

    monkeypatch.setattr(attention, "forward", shifted)
  else:
    monkeypatch.setattr(om, name, altered)
  with pytest.raises(ValueError, match="audio"):
    qwen3_speech_forward(public_config("qwen3-omni-30b-a3b-instruct"), frames=801)


@pytest.mark.parametrize(
  "change", ["frames", "indices", "boundary", "context", "crop", "order", "missing"]
)
def test_qwen3_omni_audio_continuity(monkeypatch, change):
  import torch
  from test_upstream import public_config
  from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as om

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  if change in ("frames", "indices", "boundary"):
    name = {
      "frames": "chunk_and_pad_features",
      "indices": "get_valid_indices",
      "boundary": "get_audio_cu_seqlens",
    }[change]
    original = getattr(om, name)

    def altered(*a, **kw):
      out = original(*a, **kw)
      if change == "frames":
        return out[0].flip(0), out[1]
      if change == "indices":
        return out.flip(0)
      return torch.tensor([0, 13, 14], dtype=out.dtype)

    monkeypatch.setattr(om, name, altered)
  else:
    wave = om.Qwen3OmniMoeCode2Wav
    decode = wave.chunked_decode

    def changed(self, codes, chunk_size=300, left_context_size=25):
      if chunk_size != 2:
        return decode(self, codes, chunk_size, left_context_size)
      first = self(codes[..., :2])
      if change == "missing":
        return first
      context = codes[..., :2] if change == "context" else codes[..., 1:]
      second = self(context)
      cut = int(self.total_upsample)
      tail = second[..., cut - 1 : -1] if change == "crop" else second[..., cut:]
      return torch.cat([tail, first] if change == "order" else [first, tail], dim=-1)

    monkeypatch.setattr(wave, "chunked_decode", changed)
  with pytest.raises(ValueError, match="audio|codebook|waveform"):
    qwen3_speech_forward(public_config("qwen3-omni-30b-a3b-instruct"))


@pytest.mark.parametrize(
  "field",
  [
    "code2wav_config",
    "talker_config.code_predictor_config",
    "thinker_config.audio_config",
    "thinker_config.audio_config.n_window_infer",
    "thinker_config.audio_config.conv_chunksize",
    "talker_config.accept_hidden_layer",
    "talker_config.num_code_groups",
    "thinker_config.vision_config.out_hidden_size",
  ],
)
def test_qwen3_omni_missing_declaration(field):
  from test_upstream import public_config

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  raw = public_config("qwen3-omni-30b-a3b-instruct")
  section = raw
  *path, name = field.split(".")
  for key in path:
    section = section[key]
  del section[name]
  with pytest.raises(ValueError, match=name):
    qwen3_speech_forward(raw)


@pytest.mark.parametrize(
  ("change", "reason"),
  [
    ("image", "scatter"),
    ("audio", "scatter"),
    ("layer", "Thinker hidden"),
    ("user", "projection"),
    ("cache", "Talker cache"),
    ("step", "Talker step"),
    ("tail", "conditioning"),
    ("codes", "code groups"),
    ("predictor", "predictor head"),
    ("past", "predictor input"),
    ("assistant", "trailing text"),
    ("mean", "codebook"),
    ("chunk", "waveform"),
    ("wave", "codebook"),
    ("samples", "waveform"),
  ],
)
def test_qwen3_omni_broken_generation(monkeypatch, change, reason):
  import torch
  from test_upstream import public_config
  from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as om

  from llm_dag_tracer.qwen_omni import qwen3_speech_forward

  cls = om.Qwen3OmniMoeTalkerForConditionalGeneration
  name = "forward"
  if change in ("image", "audio"):
    cls, name = om.Qwen3OmniMoeThinkerModel, "get_placeholder_mask"
  elif change == "layer":
    cls = om.Qwen3OmniMoeThinkerForConditionalGeneration
  elif change == "user":
    cls, name = om.Qwen3OmniMoeForConditionalGeneration, "_get_talker_user_parts"
  elif change == "assistant":
    cls, name = om.Qwen3OmniMoeForConditionalGeneration, "_get_talker_assistant_parts"
  elif change == "mean":
    cls, name = torch.Tensor, "mean"
  elif change == "chunk":
    cls, name = om.Qwen3OmniMoeCode2Wav, "chunked_decode"
  elif change in ("tail", "past"):
    name = "prepare_inputs_for_generation"
  elif change == "predictor":
    cls = om.Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration
  elif change in ("wave", "samples"):
    cls = om.Qwen3OmniMoeCode2Wav

  original = getattr(cls, name)

  def altered(self, *args, **kwargs):
    if change == "wave":
      args = (args[0].flip(1),)
    elif change == "user":
      args = (*args[:3], args[4], args[3])
    if change == "past":
      history, codes = kwargs["hidden_states"]
      kwargs["hidden_states"] = ((*history[:-1], history[-2]), codes)
    out = original(self, *args, **kwargs)
    if change in ("image", "audio"):
      masks = list(out)
      i = 0 if change == "image" else 2
      masks[i] = masks[i].roll(1, 1)
      return tuple(masks)
    if change == "layer":
      states = list(out.hidden_states)
      states[24] = states[23]
      out.hidden_states = tuple(states)
    if change == "cache" and out.generation_step == 1:
      layer = out.cache.layers[7]
      layer.keys, layer.values = layer.values, layer.keys
    if change == "step":
      out.generation_step += 1
    if change == "tail":
      out["inputs_embeds"] = out["inputs_embeds"].flip(-1)
    if change == "codes" and out.generation_step:
      out.hidden_states = (out.hidden_states[0], out.hidden_states[1].flip(1))
    if change == "predictor" and out.generation_steps == 9:
      out.logits = torch.zeros_like(out.logits)
    if change == "mean" and self.shape == (1, 16, 3, 1024):
      return out.flip(1)
    if change == "assistant":
      return out[0], out[1], out[2].flip(1)
    if change in ("samples", "chunk"):
      return out.flip(-1)
    return out

  monkeypatch.setattr(cls, name, altered)
  with pytest.raises(ValueError, match=reason):
    qwen3_speech_forward(public_config("qwen3-omni-30b-a3b-instruct"))


@pytest.mark.parametrize(
  "frames,chunks,tokens",
  [(199, [199], 50), (200, [200], 50), (201, [200, 1], 50), (203, [200, 3], 51)],
)
def test_omni_speech_stages(frames, chunks, tokens):
  from test_upstream import public_config

  from llm_dag_tracer.qwen_omni import speech_forward

  observed = speech_forward(public_config("qwen2-5-omni-7b"), frames=frames)
  assert observed["chunks"] == chunks
  assert observed["audio_features"] == [tokens, 3584]
  assert observed["audio_layers"] == 32
  assert observed["thinker_logits"] == [[1, tokens + 3, 152064], [1, 1, 152064]]
  assert observed["talker_logits"] == [[1, tokens + 5, 8448], [1, 1, 8448]]
  assert observed["bridge"] == [[1, tokens + 5, 896], [1, 1, 896]]
  assert observed["dit_times"] == pytest.approx([0, 1 / 3, 2 / 3, 1])
  assert observed["mel"] == [1, 80, 4]
  assert observed["vocoder_conv"] == [1, 1, 960]
  assert observed["automatic_generation"] is False


@pytest.mark.parametrize(
  "change",
  [
    "markers",
    "codec",
    "width",
    "missing",
    "nested",
    "valid",
    "lengths",
    "pool",
    "mask",
    "projection",
    "codes",
  ],
)
def test_omni_speech_rejects_broken_interfaces(change, monkeypatch):
  import torch
  from test_upstream import public_config
  from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as om

  from llm_dag_tracer.qwen_omni import speech_forward

  cfg = public_config("qwen2-5-omni-7b")
  talker = cfg["talker_config"]
  if change == "markers":
    talker["audio_token_index"] += 9
  elif change == "codec":
    talker["tts_codec_start_token_id"] = talker["tts_text_start_token_id"]
  elif change == "width":
    talker["embedding_size"] += 1
  elif change == "missing":
    del cfg["token2wav_config"]
  elif change == "nested":
    del cfg["thinker_config"]["audio_config"]
  elif change == "valid":
    valid = om.get_valid_indices

    def reordered(chunks, kwargs=None):
      # The encoder reuses the precomputed vector. Flip just once at consumption.
      indices = valid(chunks, kwargs=kwargs)
      return indices if kwargs is None else indices.flip(0)

    monkeypatch.setattr(om, "get_valid_indices", reordered)
  elif change == "lengths":
    lengths = om.get_audio_cu_seqlens

    def changed_lengths(*args, **kwargs):
      cu = lengths(*args, **kwargs)
      cu[1] = 2
      return cu

    monkeypatch.setattr(om, "get_audio_cu_seqlens", changed_lengths)
  elif change == "pool":
    pool = om.get_pool_indices
    monkeypatch.setattr(om, "get_pool_indices", lambda *a, **kw: pool(*a, **kw).flip(0))
  elif change == "mask":
    mask = om.Qwen2_5OmniThinkerModel.get_placeholder_mask

    def shifted(self, input_ids, *args, **kwargs):
      return mask(self, input_ids.roll(1, 1), *args, **kwargs)

    monkeypatch.setattr(om.Qwen2_5OmniThinkerModel, "get_placeholder_mask", shifted)
  elif change == "projection":
    original = om.Qwen2_5OmniTalkerForConditionalGeneration.forward

    def replaced(self, *args, **kwargs):
      kwargs["inputs_embeds"] = torch.empty_like(kwargs["inputs_embeds"])
      return original(self, *args, **kwargs)

    monkeypatch.setattr(om.Qwen2_5OmniTalkerForConditionalGeneration, "forward", replaced)
  else:
    sample = om.Qwen2_5OmniToken2WavDiTModel.sample

    def flipped(self, cond, mel, codes, **kwargs):
      return sample(self, cond, mel, codes.flip(1), **kwargs)

    monkeypatch.setattr(om.Qwen2_5OmniToken2WavDiTModel, "sample", flipped)
  with pytest.raises(ValueError, match="audio|codec|width|token2wav|pool|bridge|codes"):
    speech_forward(cfg, frames=203)


@pytest.mark.parametrize("frames, chunks, tokens", [(59, [59], 15), (203, [200, 3], 51)])
def test_omni_joint_thinker(frames, chunks, tokens):
  from test_upstream import public_config

  from llm_dag_tracer.qwen_omni import joint_forward

  result = joint_forward(public_config("qwen2-5-omni-7b"), frames=frames)
  length = tokens + 21
  assert result["chunks"] == chunks
  assert result["audio_layers"] == 32
  assert result["audio_features"] == [tokens, 3584]
  assert result["image_features"] == [15, 3584]
  assert result["image_span"] == [1, 16]
  assert result["audio_span"] == [19, 19 + tokens]
  assert result["next_positions"] == [length - 10, length - 9]
  assert result["thinker_logits"] == [[1, length, 152064], [1, 1, 152064], [1, 1, 152064]]
  assert result["cache_bytes"] == [57344 * (length + step) for step in range(3)]


@pytest.mark.parametrize("length", [0, 36, 37])
def test_omni_joint_rejects_new_kv_swap(monkeypatch, length):
  from test_upstream import public_config
  from transformers.cache_utils import DynamicCache

  from llm_dag_tracer.qwen_omni import joint_forward

  update = DynamicCache.update

  def swapped(self, k, v, layer, *args, **kwargs):
    if layer == 27 and self.get_seq_length(layer) == length:
      k, v = v, k
    return update(self, k, v, layer, *args, **kwargs)

  monkeypatch.setattr(DynamicCache, "update", swapped)
  with pytest.raises(ValueError, match="cache"):
    joint_forward(public_config("qwen2-5-omni-7b"), frames=59)


@pytest.mark.parametrize(
  "change, reason",
  [
    ("missing", "vision_config"),
    ("markers", "markers"),
    ("width", "width"),
    ("grid", "image input or grid"),
    ("mask", "placeholder mask"),
    ("replace", "image source"),
    ("axis", "positions at step 0"),
    ("position", "positions at step 2"),
    ("token", "text token"),
    ("cache", "cache prefix at step 2, slot 54"),
    ("input_features", "missing joint audio"),
    ("pixel_values", "missing joint .*image"),
  ],
)
def test_omni_joint_rejects_misrouted_inputs(monkeypatch, change, reason):
  from typing import Any

  from test_upstream import public_config
  from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as om

  from llm_dag_tracer.qwen_omni import joint_forward

  raw = public_config("qwen2-5-omni-7b")
  tc = raw["thinker_config"]
  parent = om.Qwen2_5OmniThinkerForConditionalGeneration
  model = om.Qwen2_5OmniThinkerModel
  if change == "missing":
    del tc["vision_config"]
  elif change == "markers":
    tc["image_token_index"] = tc["audio_token_index"]
  elif change == "width":
    tc["vision_config"]["out_hidden_size"] += 1
  elif change == "mask":
    mask = model.get_placeholder_mask

    def swapped(self, *args, **kwargs):
      _, video, audio = mask(self, *args, **kwargs)
      return audio, video, audio

    monkeypatch.setattr(model, "get_placeholder_mask", swapped)
  elif change in ("replace", "grid"):
    speech = model.get_audio_features
    image = model.get_image_features

    def stash(self, *args, **kwargs):
      result: Any = speech(self, *args, **kwargs)
      self.saved = result.last_hidden_state
      return result

    def altered(self, pixels, grid, **kwargs):
      if change == "grid":
        grid = grid[:, [0, 2, 1]]
      result: Any = image(self, pixels, grid, **kwargs)
      if change == "replace":
        assert self.saved.shape == result.pooler_output[0].shape
        result.pooler_output = (self.saved,)
      return result

    monkeypatch.setattr(model, "get_audio_features", stash)
    monkeypatch.setattr(model, "get_image_features", altered)
  elif change in ("axis", "position"):
    prepare = parent._prepare_position_ids_for_generation

    def wrong_position(self, ids, kwargs):
      pos = prepare(self, ids, kwargs)
      if change == "axis" and pos.size(0) == 4:
        pos = pos[[0, 1, 3, 2]]
      if change == "position" and pos.size(-1) == 38:
        pos[:, :, -1] -= 1
      return pos

    monkeypatch.setattr(parent, "_prepare_position_ids_for_generation", wrong_position)
  else:
    original = parent.forward

    def changed(self, *args, **kwargs):
      cache = kwargs.get("cache")
      if cache is None and change in ("pixel_values", "input_features"):
        del kwargs[change]
      if cache is not None and cache.get_seq_length() == 37:
        if change == "token":
          kwargs["input_ids"] = kwargs["input_ids"] - 1
        elif change == "cache":
          layer = cache.layers[-1]
          layer.keys, layer.values = layer.values, layer.keys
      return original(self, *args, **kwargs)

    monkeypatch.setattr(parent, "forward", changed)
  with pytest.raises(ValueError, match=reason):
    joint_forward(raw, frames=59)


def test_wav2vec2_and_hubert_waveform_tracing(tmp_path: Path) -> None:
  wv_dir = tmp_path / "wav2vec2"
  wv_cfg = Wav2Vec2Config(
    hidden_size=64,
    num_hidden_layers=3,
    num_attention_heads=4,
    intermediate_size=128,
  )
  wv_cfg.save_pretrained(wv_dir)
  (wv_dir / "preprocessor_config.json").write_text(
    json.dumps(
      {
        "feature_extractor_type": "Wav2Vec2FeatureExtractor",
        "sampling_rate": 8000,
        "feature_size": 1,
      }
    ),
    encoding="utf-8",
  )

  wv_ir = extract_graph(wv_dir, component="auto", fold_layers=True)
  assert wv_ir.model.component == "audio"
  assert wv_ir.inputs[0].name == "input_values"
  assert wv_ir.inputs[0].shape == [1, 8000]
  assert wv_ir.layer_folding.original_num_layers == 3
  assert wv_ir.layer_folding.traced_num_layers == 1
  assert wv_ir.summary.op_counts.get("nn.Conv1d", 0) >= 7
  assert wv_ir.summary.full_flops > 0
  assert wv_ir.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(wv_ir)

  hb_cfg = HubertConfig(
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=128,
  )
  hb_ir = extract_graph(hb_cfg, component="audio", fold_layers=True)
  assert hb_ir.inputs[0].shape == [1, 16000]
  assert hb_ir.layer_folding.original_num_layers == 2
  assert hb_ir.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(hb_ir)


def test_encodec_static_export_and_legacy_weight_norm_audit(tmp_path: Path) -> None:
  ecfg = EncodecConfig(
    hidden_size=32,
    num_filters=16,
    upsampling_ratios=[8, 5, 4, 2],
    num_residual_layers=1,
    sampling_rate=24000,
    audio_channels=1,
  )
  ecfg.save_pretrained(tmp_path)

  # First trace without safetensors to capture exact param FQNs, then emit legacy weight_g/weight_v keys.
  base_ir = extract_graph(tmp_path, component="auto", enrich=False)
  assert base_ir.model.component == "audio"
  assert base_ir.inputs[0].shape == [1, 1, 24000]
  assert base_ir.outputs[0].name == "audio_codes"
  assert base_ir.summary.op_counts.get("nn.Conv1d", 0) >= 1
  assert base_ir.summary.full_flops > 0
  assert base_ir.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(base_ir)

  fake_tensors: dict[str, tuple[str, list[int], int]] = {}
  for w in base_ir.weights:
    if w.kind != "param":
      continue
    key = w.fqn
    key = key.replace(".parametrizations.weight.original0", ".weight_g")
    key = key.replace(".parametrizations.weight.original1", ".weight_v")
    fake_tensors[key] = ("F32", list(w.shape), w.bytes)
  _write_fake_safetensors(tmp_path / "model.safetensors", fake_tensors)

  audited = extract_graph(tmp_path, component="audio", enrich=True)
  assert audited.enrichment is not None
  assert audited.enrichment.safetensors is not None
  assert audited.enrichment.safetensors.missing_traced_weights == []
  assert audited.enrichment.safetensors.matched_traced_weights == len(fake_tensors)


def test_mimi_codec_and_musicgen_audio_encoder_resolution() -> None:
  mcfg = MimiConfig(num_hidden_layers=2)
  mimi_ir = extract_graph(mcfg, component="auto", fold_layers=True)
  assert mimi_ir.model.component == "audio"
  assert mimi_ir.inputs[0].shape == [1, 1, 24000]
  assert mimi_ir.layer_folding.original_num_layers == 2
  assert mimi_ir.layer_folding.traced_num_layers == 1
  assert mimi_ir.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(mimi_ir)

  ecfg = EncodecConfig(
    hidden_size=32, num_filters=16, upsampling_ratios=[8, 5, 4, 2], num_residual_layers=1
  )
  mgcfg = MusicgenConfig(
    text_encoder=T5Config(
      vocab_size=128, d_model=64, d_kv=16, d_ff=128, num_layers=2, num_heads=4
    ).to_dict(),
    audio_encoder=ecfg.to_dict(),
    decoder=MusicgenDecoderConfig(
      vocab_size=64,
      hidden_size=64,
      num_hidden_layers=2,
      num_attention_heads=4,
      ffn_dim=128,
      num_codebooks=4,
      pad_token_id=0,
      bos_token_id=1,
    ).to_dict(),
  )
  mg_audio = extract_graph(mgcfg, component="audio")
  assert mg_audio.model.component == "audio"
  assert mg_audio.model.model_type == "encodec"
  assert mg_audio.inputs[0].shape == [1, 1, 24000]
  _assert_all_static_shapes(mg_audio)


def test_whisper_asymmetric_encoder_decoder_folding_and_cli_all(tmp_path: Path) -> None:
  cfg = WhisperConfig(
    encoder_layers=4,
    decoder_layers=6,
    d_model=64,
    encoder_attention_heads=4,
    decoder_attention_heads=8,
    encoder_ffn_dim=128,
    decoder_ffn_dim=192,
    num_mel_bins=80,
    max_source_positions=100,
    vocab_size=256,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=1,
  )
  model_dir = tmp_path / "whisper"
  out_dir = tmp_path / "out"
  cfg.save_pretrained(model_dir)

  irs = extract_components(model_dir, fold_layers=True, enrich=False)
  assert [ir.model.component for ir in irs] == ["encoder", "decoder"]
  enc_ir, dec_ir = irs

  enc_unfolded = extract_graph(model_dir, component="encoder", fold_layers=False, enrich=False)
  dec_unfolded = extract_graph(model_dir, component="decoder", fold_layers=False, enrich=False)

  assert enc_ir.layer_folding.original_num_layers == 4
  assert enc_ir.layer_folding.traced_num_layers == 1
  assert enc_ir.summary.full_param_count == enc_unfolded.summary.full_param_count
  assert enc_ir.summary.full_flops == enc_unfolded.summary.full_flops

  assert dec_ir.layer_folding.original_num_layers == 6
  assert dec_ir.layer_folding.traced_num_layers == 1
  assert dec_ir.model.num_hidden_layers == 6
  assert dec_ir.model.num_attention_heads == 8
  assert dec_ir.model.intermediate_size == 192
  assert dec_ir.inputs[0].shape == [1, 16]
  assert dec_ir.inputs[1].shape == [1, 100, 64]
  assert dec_ir.outputs[0].shape == [1, 16, 256]
  assert dec_ir.summary.full_param_count == dec_unfolded.summary.full_param_count
  assert dec_ir.summary.full_flops == dec_unfolded.summary.full_flops
  assert not any("model.encoder." in w.fqn for w in dec_ir.weights)
  _assert_all_static_shapes(enc_ir)
  _assert_all_static_shapes(dec_ir)

  rc = cli_main(
    [
      "extract",
      str(model_dir),
      "-o",
      str(out_dir),
      "--component",
      "all",
      "--with-node-data",
      "--with-elementwise-flops",
      "--with-operator-work",
      "--compact",
      "--no-enrich",
    ]
  )
  assert rc == 0
  assert (out_dir / "graph_ir_encoder.json").is_file()
  assert (out_dir / "graph_ir_decoder.json").is_file()
  me = json.loads((out_dir / "model_explorer.json").read_text(encoding="utf-8"))
  assert [g["id"] for g in me["graphs"]] == ["encoder_module", "decoder_module"]
  nd = json.loads((out_dir / "node_data_flops.json").read_text(encoding="utf-8"))
  assert sorted(nd.keys()) == ["decoder_module", "encoder_module"]
  raw = (out_dir / "elementwise_flops.json").read_text(encoding="utf-8")
  assert "\n" not in raw.strip()
  reports = json.loads(raw)
  assert [r["component"] for r in reports] == ["encoder", "decoder"]
  raw_work = (out_dir / "operator_work.json").read_text(encoding="utf-8")
  assert "\n" not in raw_work.strip()
  work = json.loads(raw_work)
  assert [r["component"] for r in work] == ["encoder", "decoder"]
  for report, unfolded in zip(work, (enc_unfolded, dec_unfolded), strict=True):
    baseline = operator_work(unfolded)
    assert report["counts"]["unknown"] == baseline["counts"]["unknown"] == 0
    assert report["expanded_subtotal"] == baseline["traced_subtotal"] > 0
    assert report["expanded_other"] == baseline["traced_other"]
    assert report["expanded_other"]["erf"] > 0
  for report, unfolded in zip(reports, (enc_unfolded, dec_unfolded), strict=True):
    baseline = elementwise_flops(unfolded)
    assert report["counts"]["unknown"] == baseline["counts"]["unknown"] == 0
    assert report["expanded_subtotal"] == baseline["traced_subtotal"] > 0


def test_encodec_and_mimi_encode_decode_exact_folding_parity() -> None:
  ecfg = EncodecConfig(
    hidden_size=32,
    num_filters=16,
    upsampling_ratios=[8, 5, 4, 2],
    num_residual_layers=1,
    sampling_rate=24000,
    audio_channels=1,
  )
  ec_irs = extract_components(ecfg)
  assert [ir.model.component for ir in ec_irs] == ["audio_encoder", "audio_decoder"]
  ec_enc, ec_dec = ec_irs
  assert ec_enc.outputs[0].shape == [1, 1, 2, 75]
  assert ec_dec.inputs[0].shape == [1, 1, 2, 75]
  assert ec_dec.inputs[1].shape == [1, 1]
  assert ec_dec.outputs[0].shape == [1, 1, 24000]
  assert ec_dec.summary.op_counts.get("nn.ConvTranspose1d", 0) >= 4
  assert ec_dec.summary.full_flops > 0
  _assert_all_static_shapes(ec_enc)
  _assert_all_static_shapes(ec_dec)
  # The LSTM refreshes its flat cache during export. The operator must still
  # read each original parameter in the framework's layer and gate order.
  for ir, prefix in ((ec_enc, "encoder.layers.13"), (ec_dec, "decoder.layers.1")):
    (lstm,) = [node for node in ir.nodes if node.op == "aten.lstm.input"]
    params = {w.id: w.fqn for w in ir.weights if w.kind == "param"}
    assert [params[t.weight_id] for t in lstm.inputs if t.weight_id] == [
      f"{prefix}.lstm.{field}_l{i}"
      for i in range(ecfg.num_lstm_layers)
      for field in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
    ]

  # Mimi mixes non-folded SEANet layers + RVQ quantizer layers with folded Transformer layers.
  mcfg = MimiConfig(num_hidden_layers=3)
  m_enc_f = extract_graph(mcfg, component="audio_encoder", fold_layers=True)
  m_enc_u = extract_graph(mcfg, component="audio_encoder", fold_layers=False)
  assert m_enc_f.summary.full_param_count == m_enc_u.summary.full_param_count
  assert m_enc_f.summary.full_flops == m_enc_u.summary.full_flops

  m_dec_f = extract_graph(mcfg, component="audio_decoder", fold_layers=True)
  m_dec_u = extract_graph(mcfg, component="audio_decoder", fold_layers=False)
  assert m_dec_f.summary.full_param_count == m_dec_u.summary.full_param_count
  assert m_dec_f.summary.full_flops == m_dec_u.summary.full_flops
  assert m_dec_f.summary.op_counts.get("nn.ConvTranspose1d", 0) >= 4
  _assert_all_static_shapes(m_enc_f)
  _assert_all_static_shapes(m_dec_f)
  # Mimi computes a transient _embed from two buffers per codebook.
  semantic = mcfg.num_semantic_quantizers
  for ir in (m_enc_f, m_dec_f):
    buffers = {w.id: w.fqn for w in ir.weights if w.kind == "buffer"}
    assert {
      (node.op, buffers[t.weight_id])
      for node in ir.nodes
      for t in node.inputs
      if t.weight_id in buffers and ".codebook." in buffers[t.weight_id]
    } == {
      (op, f"quantizer.{kind}_residual_vector_quantizer.layers.{i}.codebook.{field}")
      for kind, count in (("semantic", semantic), ("acoustic", mcfg.num_quantizers - semantic))
      for i in range(count)
      for op, field in (("aten.clamp.default", "cluster_usage"), ("aten.div.Tensor", "embed_sum"))
    }


def test_musicgen_all_subcomponents_and_t5_exact_folding() -> None:
  ecfg = EncodecConfig(
    hidden_size=32, num_filters=16, upsampling_ratios=[8, 5, 4, 2], num_residual_layers=1
  )
  mgcfg = MusicgenConfig(
    text_encoder=T5Config(
      vocab_size=128, d_model=48, d_kv=16, d_ff=96, num_layers=4, num_heads=3
    ).to_dict(),
    audio_encoder=ecfg.to_dict(),
    decoder=MusicgenDecoderConfig(
      vocab_size=64,
      hidden_size=64,
      num_hidden_layers=3,
      num_attention_heads=4,
      ffn_dim=128,
      num_codebooks=4,
      pad_token_id=0,
      bos_token_id=1,
    ).to_dict(),
  )
  irs = extract_components(mgcfg, fold_layers=True)
  assert [ir.model.component for ir in irs] == [
    "text_encoder",
    "decoder",
    "audio_encoder",
    "audio_decoder",
  ]
  t5_ir, dec_ir, enc_ir, adec_ir = irs

  # T5 block 0 holds relative_attention_bias, so 4 layers fold into 2 archetypes (1 + 3).
  assert t5_ir.layer_folding.original_num_layers == 4
  assert t5_ir.layer_folding.traced_num_layers == 2
  t5_unfolded = extract_graph(mgcfg, component="text_encoder", fold_layers=False)
  assert t5_ir.summary.full_param_count == t5_unfolded.summary.full_param_count
  assert t5_ir.summary.full_flops == t5_unfolded.summary.full_flops

  assert dec_ir.layer_folding.original_num_layers == 3
  assert dec_ir.layer_folding.traced_num_layers == 1
  assert dec_ir.inputs[0].shape == [4, 16]
  assert dec_ir.inputs[1].shape == [1, 16, 64]
  assert dec_ir.outputs[0].shape == [4, 16, 64]
  dec_unfolded = extract_graph(mgcfg, component="decoder", fold_layers=False)
  assert dec_ir.summary.full_param_count == dec_unfolded.summary.full_param_count
  assert dec_ir.summary.full_flops == dec_unfolded.summary.full_flops

  for ir in (t5_ir, dec_ir, enc_ir, adec_ir):
    assert ir.trace.export_strategy == "export_non_strict"
    _assert_all_static_shapes(ir)

  coll = to_model_explorer_collection(irs)
  assert len(coll["graphs"]) == 4
  nd = to_model_explorer_node_data(irs, metric="flops")
  assert len(nd) == 4


def test_audio_encoder_shared_input_signatures_and_folding_parity() -> None:
  """T69: shared AudioWrapper input signatures and folding archetypes keep exact 0-diff parity."""
  from transformers import AutoConfig

  cases: list[tuple[str, bool, int | None]] = [
    # (model_type, expect_folded, expect_traced_layers)
    ("audioflamingo3", True, 1),
    ("musicflamingo", True, 1),
    ("fun_asr_nano", True, 3),
    ("granite_speech", True, 2),
    ("granite_speech_plus", True, 2),
    ("omniasr", True, 1),
    ("vibevoice", False, None),
    ("nemo_speechlm", False, None),
  ]
  for mt, expect_folded, expect_traced in cases:
    cfg = AutoConfig.for_model(mt)
    ir_f = extract_graph(cfg, component="encoder", seq_len=8, fold_layers=True)
    assert ir_f.trace.export_strategy == "export_non_strict", mt
    _assert_all_static_shapes(ir_f)
    assert ir_f.layer_folding.folded is expect_folded, mt
    if expect_traced is not None:
      assert ir_f.layer_folding.traced_num_layers == expect_traced, mt
    if expect_folded:
      ir_u = extract_graph(cfg, component="encoder", seq_len=8, fold_layers=False)
      assert ir_f.summary.full_param_count == ir_u.summary.full_param_count, mt
      assert ir_f.summary.full_flops == ir_u.summary.full_flops > 0, mt


def test_whisper_decode_reuses_cross_attention_state():
  import torch
  from transformers import WhisperForConditionalGeneration

  cfg = WhisperConfig(
    encoder_layers=2,
    decoder_layers=3,
    d_model=64,
    encoder_attention_heads=4,
    decoder_attention_heads=8,
    encoder_ffn_dim=128,
    decoder_ffn_dim=192,
    max_source_positions=20,
    vocab_size=256,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=1,
  )
  with torch.device("meta"):
    model = WhisperForConditionalGeneration(cfg)
    model.tie_weights()
    for length, fold in ((5, True), (13, False)):
      past = model.get_decoder()(
        input_ids=torch.empty((2, length), dtype=torch.long),
        encoder_hidden_states=torch.empty((2, 20, 64)),
        use_cache=True,
      ).cache
      cross = past.cross_attention_cache.layers
      self_kv = past.self_attention_cache.layers
      ir = extract_graph(
        cfg,
        component="decoder",
        mode="decode",
        cache_len=length,
        batch_size=2,
        fold_layers=fold,
        enrich=False,
      )
      assert ir.inputs[0].shape == [2, 1] and ir.outputs[0].shape == [2, 1, 256]
      assert ir.outputs[1].shape == [2, 8, length + 1, 8]
      assert ir.summary.kv_cache is not None
      assert ir.summary.seq2seq_params is not None
      assert ir.summary.kv_cache.per_layer_elems_per_token == [
        (l.keys.numel() + l.values.numel()) // (2 * length) for l in self_kv
      ]
      assert (
        ir.summary.kv_cache.fixed_state_bytes
        == sum(l.keys.nbytes + l.values.nbytes for l in cross) // 2
      )
      assert ir.summary.seq2seq_params.unique == sum(p.numel() for p in model.parameters())
