"""Tests for zero-weight audio model tracing, folding, and checkpoint auditing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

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

from llm_dag_tracer import extract_graph
from llm_dag_tracer.meta_loader import select_component_config


def _write_fake_safetensors(
  path: Path, tensors: dict[str, tuple[str, list[int], int]]
) -> None:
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
    json.dumps({
      "feature_extractor_type": "WhisperFeatureExtractor",
      "feature_size": 80,
      "sampling_rate": 16000,
      "nb_max_frames": 400,
    }),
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
    json.dumps({
      "feature_extractor_type": "Wav2Vec2FeatureExtractor",
      "sampling_rate": 8000,
      "feature_size": 1,
    }),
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
