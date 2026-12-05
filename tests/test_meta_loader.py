"""Tests for zero-weight config loading, layer folding, and exact parameter accounting."""

import json
from pathlib import Path

from transformers import DeepseekV3Config, Gemma3TextConfig, Qwen2Config, SiglipVisionConfig

from llm_dag_tracer.meta_loader import plan_layer_folding, prepare_meta_model


def test_homogeneous_folding_preserves_width_and_exact_param_count() -> None:
  cfg = Qwen2Config(
    hidden_size=512,
    intermediate_size=1024,
    num_hidden_layers=6,
    num_attention_heads=8,
    num_key_value_heads=2,
    vocab_size=2048,
    dtype="bfloat16",
  )
  folded = prepare_meta_model(cfg, fold_layers=True)
  full = prepare_meta_model(cfg, fold_layers=False)

  assert folded.folding.folded is True
  assert folded.folding.original_num_layers == 6
  assert folded.folding.traced_num_layers == 1
  assert folded.folding.mappings[0].repeat_count == 6
  assert folded.metadata.hidden_size == 512
  assert folded.metadata.dtype == "bfloat16"
  assert folded.full_param_count == full.full_param_count
  assert folded.full_param_bytes == full.full_param_bytes
  assert folded.traced_param_count < full.traced_param_count


def test_hybrid_sliding_full_folding_preserves_exact_param_count() -> None:
  cfg = Gemma3TextConfig(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    vocab_size=1024,
    layer_types=[
      "sliding_attention",
      "sliding_attention",
      "full_attention",
      "sliding_attention",
      "sliding_attention",
      "full_attention",
    ],
    dtype="bfloat16",
  )
  folded = prepare_meta_model(cfg, fold_layers=True)
  full = prepare_meta_model(cfg, fold_layers=False)

  assert folded.folding.folded is True
  assert folded.folding.traced_num_layers == 2
  assert [m.archetype for m in folded.folding.mappings] == [
    "sliding_attention|dense",
    "full_attention|dense",
  ]
  assert [m.repeat_count for m in folded.folding.mappings] == [4, 2]
  assert folded.full_param_count == full.full_param_count


def test_moe_dense_hybrid_folding_preserves_exact_param_count() -> None:
  cfg = DeepseekV3Config(
    hidden_size=256,
    intermediate_size=512,
    moe_intermediate_size=128,
    num_hidden_layers=5,
    first_k_dense_replace=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    kv_lora_rank=64,
    q_lora_rank=96,
    qk_rope_head_dim=32,
    v_head_dim=64,
    qk_nope_head_dim=32,
    n_routed_experts=8,
    num_experts_per_tok=2,
    n_shared_experts=1,
    vocab_size=1024,
    dtype="bfloat16",
  )
  folded = prepare_meta_model(cfg, fold_layers=True)
  full = prepare_meta_model(cfg, fold_layers=False)

  assert folded.folding.folded is True
  assert folded.folding.traced_num_layers == 2
  assert [m.archetype for m in folded.folding.mappings] == [
    "full_attention|dense",
    "full_attention|moe",
  ]
  assert [m.repeat_count for m in folded.folding.mappings] == [2, 3]
  assert folded.full_param_count == full.full_param_count


def test_local_config_json_loading(tmp_path: Path) -> None:
  cfg_path = tmp_path / "config.json"
  cfg_path.write_text(
    json.dumps({
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 256,
      "intermediate_size": 512,
      "num_hidden_layers": 4,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 1024,
      "dtype": "bfloat16",
    }),
    encoding="utf-8",
  )
  prepared = prepare_meta_model(cfg_path, fold_layers=True)
  assert prepared.metadata.model_type == "qwen2"
  assert prepared.folding.traced_num_layers == 1
  assert prepared.folding.original_num_layers == 4


def test_vision_component_prepare() -> None:
  vc = SiglipVisionConfig(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=4,
    num_attention_heads=4,
    image_size=112,
    patch_size=14,
    dtype="float16",
  )
  traced_cfg, folding = plan_layer_folding(vc, fold_layers=True)
  assert traced_cfg.num_hidden_layers == 1
  assert folding.traced_num_layers == 1
  prepared = prepare_meta_model(vc, component="auto", fold_layers=True)
  assert prepared.metadata.dtype == "float16"
  assert prepared.metadata.component == "vision"
  assert prepared.input_names == ["pixel_values"]
  assert list(prepared.example_inputs[0].shape) == [1, 3, 112, 112]


def test_quantization_metadata_and_storage_estimate() -> None:
  cfg_fp8 = Qwen2Config(
    hidden_size=512,
    intermediate_size=1024,
    num_hidden_layers=4,
    num_attention_heads=8,
    num_key_value_heads=2,
    vocab_size=2048,
    dtype="bfloat16",
    quantization_config={
      "quant_method": "fp8",
      "fmt": "e4m3",
      "activation_scheme": "dynamic",
      "weight_block_size": [128, 128],
    },
  )
  prep_fp8 = prepare_meta_model(cfg_fp8, fold_layers=True)
  q = prep_fp8.metadata.quantization
  assert q is not None
  assert q.quant_method == "fp8"
  assert q.bits == 8
  assert q.fmt == "e4m3"
  assert q.activation_scheme == "dynamic"
  assert q.weight_block_size == [128, 128]
  assert prep_fp8.estimated_quantized_param_bytes is not None
  assert prep_fp8.estimated_quantized_param_bytes < prep_fp8.full_param_bytes
  # Embeddings/lm_head remain bfloat16 while transformer linear weights drop to 1 byte/param.
  assert prep_fp8.estimated_quantized_param_bytes > prep_fp8.full_param_bytes // 2

  cfg_awq = Qwen2Config(
    hidden_size=512,
    intermediate_size=1024,
    num_hidden_layers=4,
    num_attention_heads=8,
    num_key_value_heads=2,
    vocab_size=2048,
    dtype="float16",
    quantization_config={
      "quant_method": "awq",
      "bits": 4,
      "group_size": 128,
      "modules_to_not_convert": ["lm_head"],
    },
  )
  prep_awq = prepare_meta_model(cfg_awq, fold_layers=True)
  assert prep_awq.metadata.quantization is not None
  assert prep_awq.metadata.quantization.bits == 4
  assert prep_awq.metadata.quantization.group_size == 128
  assert prep_awq.estimated_quantized_param_bytes is not None
  assert prep_awq.estimated_quantized_param_bytes < prep_fp8.estimated_quantized_param_bytes
