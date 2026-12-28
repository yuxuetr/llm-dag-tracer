"""Tests for zero-weight config loading, layer folding, and exact parameter accounting."""

import json
from pathlib import Path

from transformers import DeepseekV3Config, Gemma3TextConfig, Qwen2Config, SiglipVisionConfig

from llm_dag_tracer.meta_loader import (
  BuiltinArchFamily,
  ComponentKind,
  plan_layer_folding,
  prepare_meta_model,
)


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
    n_group=2,
    topk_group=1,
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
    json.dumps(
      {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 1024,
        "dtype": "bfloat16",
      }
    ),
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
  common = {
    "hidden_size": 512,
    "intermediate_size": 1024,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "vocab_size": 2048,
  }
  cfg_fp8 = Qwen2Config.from_dict(
    dict(
      **common,
      dtype="bfloat16",
      quantization_config={
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
      },
    )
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

  cfg_awq = Qwen2Config.from_dict(
    dict(
      **common,
      dtype="float16",
      quantization_config={
        "quant_method": "awq",
        "bits": 4,
        "group_size": 128,
        "modules_to_not_convert": ["lm_head"],
      },
    )
  )
  prep_awq = prepare_meta_model(cfg_awq, fold_layers=True)
  assert prep_awq.metadata.quantization is not None
  assert prep_awq.metadata.quantization.bits == 4
  assert prep_awq.metadata.quantization.group_size == 128
  assert prep_awq.estimated_quantized_param_bytes is not None
  assert prep_awq.estimated_quantized_param_bytes < prep_fp8.estimated_quantized_param_bytes


def test_folding_readonly_properties_and_heterogeneous_configs() -> None:
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer.tracer import _export_program, trace_model

  def unique_params(cfg: object) -> int:
    with torch.device("meta"):
      mod = AutoModelForCausalLM.from_config(cfg)  # type: ignore[arg-type]
    seen: set[int] = set()
    total = 0
    for param in mod.parameters():
      pid = id(param)
      if pid not in seen:
        seen.add(pid)
        total += int(param.numel())
    return total

  # Homogeneous read-only @property `layer_types` (SSM/hybrid stacks) fold to 1 layer cleanly.
  for mt, overrides in (
    ("mamba", {"num_hidden_layers": 4, "hidden_size": 64, "state_size": 8, "vocab_size": 128}),
    (
      "mamba2",
      {
        "num_hidden_layers": 4,
        "hidden_size": 64,
        "num_heads": 4,
        "head_dim": 32,
        "state_size": 16,
        "n_groups": 1,
        "chunk_size": 16,
        "vocab_size": 128,
      },
    ),
    (
      "falcon_h1",
      {
        "num_hidden_layers": 4,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "mamba_d_ssm": 64,
        "mamba_n_heads": 4,
        "mamba_d_head": 16,
        "mamba_d_state": 16,
        "mamba_n_groups": 1,
        "mamba_chunk_size": 16,
        "vocab_size": 128,
      },
    ),
  ):
    cfg = AutoConfig.for_model(mt, **overrides)
    ir = trace_model(cfg, mode="prefill", seq_len=8, fold_layers=True, enrich=False)
    assert ir.trace.export_strategy == "export_non_strict"
    assert ir.layer_folding.folded is True
    assert ir.layer_folding.original_num_layers == 4
    assert ir.layer_folding.traced_num_layers == 1
    assert ir.summary.full_param_count == unique_params(cfg), f"param mismatch on {mt}"
    assert all(-1 not in t.shape for n in ir.nodes for t in n.outputs)

  # Hybrid read-only @property `layer_types` / `layers_block_type`:
  # - When shrunk layer count naturally matches the property period (`period=2, offset=1`),
  #   folding succeeds (`4 -> 2`) with exact parameter parity.
  # - When the property cannot represent the shrunk archetype list (`period=4, offset=2`),
  #   folding safely falls back to `folded=False` with exact parameter parity.
  jamba_common = {
    "num_hidden_layers": 4,
    "expert_layer_period": 2,
    "expert_layer_offset": 1,
    "num_experts": 2,
    "num_experts_per_tok": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "mamba_d_state": 8,
    "mamba_expand": 2,
    "mamba_dt_rank": 4,
    "vocab_size": 128,
  }
  jamba_foldable = AutoConfig.for_model(
    "jamba", attn_layer_period=2, attn_layer_offset=1, **jamba_common
  )
  jamba_f_ir = trace_model(
    jamba_foldable, mode="prefill", seq_len=8, fold_layers=True, enrich=False
  )
  assert jamba_f_ir.layer_folding.folded is True
  assert jamba_f_ir.layer_folding.traced_num_layers == 2
  assert jamba_f_ir.summary.full_param_count == unique_params(jamba_foldable)

  jamba_cfg = AutoConfig.for_model(
    "jamba", attn_layer_period=4, attn_layer_offset=2, **jamba_common
  )
  jamba_ir = trace_model(jamba_cfg, mode="prefill", seq_len=8, fold_layers=True, enrich=False)
  assert jamba_ir.layer_folding.folded is False
  assert jamba_ir.summary.full_param_count == unique_params(jamba_cfg)
  assert all(-1 not in t.shape for n in jamba_ir.nodes for t in n.outputs)

  rec_cfg = AutoConfig.for_model(
    "recurrent_gemma",
    num_hidden_layers=4,
    hidden_size=64,
    intermediate_size=128,
    lru_width=64,
    num_attention_heads=4,
    num_key_value_heads=4,
    vocab_size=128,
  )
  # A second export of this instance must start without a previous sequence.
  prep = prepare_meta_model(rec_cfg, seq_len=8)
  recurrent = [m for name, m in prep.wrapper.named_modules() if name.endswith(".rg_lru")]
  assert len(recurrent) == 3
  programs = []
  for _ in range(2):
    ep, strategy, _ = _export_program(prep)
    assert strategy == "export_non_strict"
    assert all(m.recurrent_states is None for m in recurrent)
    programs.append(ep.graph_module.code)
  assert programs[0] == programs[1]
  rec_ir = trace_model(rec_cfg, mode="prefill", seq_len=8, fold_layers=True, enrich=False)
  assert rec_ir.layer_folding.folded is False
  assert rec_ir.summary.full_param_count == unique_params(rec_cfg)
  assert all(-1 not in t.shape for n in rec_ir.nodes for t in n.outputs)

  # transformers v5 heterogeneous per-layer config (gemma4_text) avoids
  # AmbiguousGlobalPerLayerAttributeError and keeps exact unfolded param count.
  g4_cfg = AutoConfig.for_model(
    "gemma4_text",
    num_hidden_layers=4,
    layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    global_head_dim=32,
    vocab_size=128,
    hidden_size_per_layer_input=16,
    vocab_size_per_layer_input=128,
  )
  g4_ir = trace_model(g4_cfg, mode="prefill", seq_len=8, fold_layers=True, enrich=False)
  assert g4_ir.layer_folding.folded is False
  assert g4_ir.summary.full_param_count == unique_params(g4_cfg)

  # List-valued intermediate_size (e.g. gemma3n_text) normalizes to None in ModelMetadata.
  g3n_cfg = AutoConfig.for_model("gemma3n_text")
  assert isinstance(g3n_cfg.intermediate_size, list)
  prep_g3n = prepare_meta_model(g3n_cfg, fold_layers=True)
  assert prep_g3n.metadata.intermediate_size is None

  # RWKV divides by (num_hidden_layers - 1) inside _init_weights when folded to 1;
  # verify clean unfolded tracing with exact param count.
  rwkv_cfg = AutoConfig.for_model(
    "rwkv", num_hidden_layers=2, hidden_size=64, intermediate_size=128, vocab_size=128
  )
  rwkv_ir = trace_model(rwkv_cfg, mode="prefill", seq_len=8, fold_layers=False, enrich=False)
  assert rwkv_ir.summary.full_param_count == unique_params(rwkv_cfg)


def test_multifamily_routing_package_fallback_and_layer_folding_parity() -> None:
  """Covers package fallback, vision/masked-lm/audio auto-routing, head_dim backfill, and singular `layer` folding."""
  from transformers import AutoConfig

  from llm_dag_tracer import resolve_builtin_arch_config, trace_model
  from llm_dag_tracer.meta_loader import select_component_config

  def full_params(cfg) -> int:
    return prepare_meta_model(cfg, component="auto", fold_layers=False).full_param_count

  # 1. Singular `.layer.<idx>.` folding parity on MaskedLM (`BertForMaskedLM`) and Vision (`Dinov2`).
  bert_cfg, _ = resolve_builtin_arch_config("bert", family="masked-lm")
  assert bert_cfg.architectures == ["BertForMaskedLM"]
  bert_cfg.num_hidden_layers = 4
  bert_cfg.hidden_size = 64
  bert_cfg.intermediate_size = 128
  bert_cfg.num_attention_heads = 4
  bert_cfg.vocab_size = 128
  bert_ir = trace_model(bert_cfg, component="auto", seq_len=8, fold_layers=True, enrich=False)
  assert bert_ir.layer_folding.folded is True
  assert bert_ir.layer_folding.original_num_layers == 4
  assert bert_ir.layer_folding.traced_num_layers == 1
  assert bert_ir.summary.full_param_count == full_params(bert_cfg)

  dino_cfg, _ = resolve_builtin_arch_config("dinov2", family="vision")
  dino_cfg.num_hidden_layers = 4
  dino_cfg.hidden_size = 64
  dino_cfg.num_attention_heads = 4
  dino_cfg.image_size = 56
  dino_cfg.patch_size = 14
  dino_ir = trace_model(dino_cfg, component="auto", fold_layers=True, enrich=False)
  assert dino_ir.model.component == "vision"
  assert dino_ir.layer_folding.folded is True
  assert dino_ir.summary.full_param_count == full_params(dino_cfg)

  # 2. Standalone CNN (num_channels without image_size), hierarchical stage guard (convnext),
  #    *ForImageClassification auto-routing (siglip, beit), BackboneOutput (hgnet_v2), and
  #    package fallback (pp_lcnet).
  for mt, expect_folded in (
    ("resnet", False),
    ("convnext", False),
    ("hgnet_v2", False),
    ("pp_lcnet", False),
    ("beit", True),
    ("siglip", True),
  ):
    v_cfg, _ = resolve_builtin_arch_config(mt, family="vision")
    v_ir = trace_model(v_cfg, component="auto", fold_layers=True, enrich=False)
    assert v_ir.model.component == "vision", mt
    assert v_ir.layer_folding.folded is expect_folded, mt
    assert v_ir.summary.full_param_count == full_params(v_cfg), mt
    assert all(-1 not in t.shape for n in v_ir.nodes for t in n.outputs), mt

  # 3. Package fallback for nested sub-configs missing from AutoModel (blip, emu3).
  nested: tuple[tuple[str, BuiltinArchFamily], ...] = (("blip", "vlm"), ("emu3", "causal-lm"))
  for mt, fam in nested:
    p_cfg, _ = resolve_builtin_arch_config(mt, family=fam)
    p_ir = trace_model(p_cfg, component="auto", seq_len=8, fold_layers=True, enrich=False)
    assert p_ir.model.component == "text", mt
    assert p_ir.summary.full_param_count == full_params(p_cfg), mt

  # 4. Explicit `head_dim=None` backfill (transformers v5 ministral / hunyuan_v1_*).
  min_cfg = AutoConfig.for_model(
    "ministral",
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
  )
  assert min_cfg.__dict__.get("head_dim") is None
  min_ir = trace_model(min_cfg, component="auto", seq_len=8, fold_layers=True, enrich=False)
  assert min_ir.layer_folding.folded is True
  assert min_ir.summary.full_param_count == full_params(min_cfg)

  # 5. Audio `encoder_config` routing + `subsampling.layers` exclusion (canary),
  #    waveform encoder extraction (moonshine), and text CausalLM with audio_config (phi4_multimodal).
  canary_cfg, _ = resolve_builtin_arch_config("canary", family="speech")
  canary_cfg.encoder_config.num_hidden_layers = 4
  canary_ir = trace_model(canary_cfg, component="auto", fold_layers=True, enrich=False)
  assert canary_ir.model.component == "audio"
  assert canary_ir.layer_folding.folded is True
  assert canary_ir.summary.full_param_count == full_params(canary_cfg)

  moon_cfg, _ = resolve_builtin_arch_config("moonshine", family="speech")
  moon_cfg.encoder_num_hidden_layers = 2
  moon_cfg.decoder_num_hidden_layers = 2
  moon_ir = trace_model(moon_cfg, component="auto", fold_layers=True, enrich=False)
  moon_u = trace_model(moon_cfg, component="auto", fold_layers=False, enrich=False)
  assert moon_ir.model.component == "audio"
  assert moon_ir.layer_folding.folded is True
  assert moon_ir.layer_folding.traced_num_layers == 1
  assert moon_ir.summary.full_param_count == moon_u.summary.full_param_count
  assert moon_ir.summary.full_flops == moon_u.summary.full_flops > 0

  phi4_cfg, _ = resolve_builtin_arch_config("phi4_multimodal", family="causal-lm")
  _, phi4_comp = select_component_config(phi4_cfg, "auto")
  assert phi4_comp == "text"

  # 6. Dual-stack encoder-decoder (bart) stays unfolded when layer_attr is unspecified.
  bart_cfg, _ = resolve_builtin_arch_config("bart", family="masked-lm")
  bart_cfg.encoder_layers = 2
  bart_cfg.decoder_layers = 2
  bart_cfg.d_model = 64
  bart_cfg.encoder_ffn_dim = 128
  bart_cfg.decoder_ffn_dim = 128
  bart_cfg.encoder_attention_heads = 4
  bart_cfg.decoder_attention_heads = 4
  bart_cfg.vocab_size = 128
  bart_ir = trace_model(bart_cfg, component="auto", seq_len=8, fold_layers=True, enrich=False)
  assert bart_ir.layer_folding.folded is False
  assert bart_ir.summary.full_param_count == full_params(bart_cfg)


def test_v5_moe_folding_parity_and_seq2seq_encoder_routing() -> None:
  """Verifies transformers v5 mlp_layer_types/indexer_types/no_rope folding parity and encoder-decoder routing."""
  from llm_dag_tracer import resolve_builtin_arch_config, trace_model

  # 1. Exact folded vs unfolded parameter parity across v5 MoE & special layer stacks.
  parity_cases: tuple[tuple[BuiltinArchFamily, str, bool], ...] = (
    ("causal-lm", "deepseek_v32", True),
    ("causal-lm", "glm4_moe_lite", True),
    ("causal-lm", "afmoe", True),
    ("causal-lm", "ernie4_5_moe", True),
    ("vlm", "ernie4_5_vl_moe", True),
    ("causal-lm", "longcat_flash", True),
    ("causal-lm", "hy_v4", True),
    ("vlm", "mistral_large4", True),
    ("causal-lm", "kolibri1_1", False),
    ("causal-lm", "xlstm", True),
    ("causal-lm", "mllama", True),
    ("causal-lm", "git", True),
    ("causal-lm", "hrm_text", False),
    ("speech", "seamless_m4t", True),
    ("seq2seq", "umt5", True),
    ("masked-lm", "modernbert", True),
    ("masked-lm", "xlm", True),
    ("masked-lm", "reformer", True),
  )
  for fam, mt, expect_folded in parity_cases:
    cfg, _ = resolve_builtin_arch_config(mt, family=fam)
    pf = prepare_meta_model(cfg, component="auto", fold_layers=True)
    pu = prepare_meta_model(cfg, component="auto", fold_layers=False)
    assert pf.folding.folded is expect_folded, f"{fam}/{mt}: folded={pf.folding.folded}"
    assert pf.full_param_count == pu.full_param_count, (
      f"{fam}/{mt}: folded={pf.full_param_count} != unfolded={pu.full_param_count}"
    )

  # Confirm mlp_layer_types folding preserves both dense and sparse MoE layers in traced graph.
  glm_lite_cfg, _ = resolve_builtin_arch_config("glm4_moe_lite", family="causal-lm")
  glm_ir = trace_model(
    glm_lite_cfg, component="auto", granularity="aten", seq_len=8, fold_layers=True, enrich=False
  )
  assert glm_ir.layer_folding.traced_num_layers == 2
  assert "aten.topk.default" in glm_ir.summary.op_counts
  assert (
    glm_ir.summary.full_param_count
    == prepare_meta_model(glm_lite_cfg, component="auto", fold_layers=False).full_param_count
  )

  # 2. Seq2Seq `.get_encoder()` extraction and composite `(encoder, decoder)` auto-routing.
  enc_dec_cases: tuple[tuple[BuiltinArchFamily, str, str], ...] = (
    ("seq2seq", "m2m_100", "text"),
    ("seq2seq", "pegasus_x", "text"),
    ("seq2seq", "t5gemma", "text"),
    ("seq2seq", "t5gemma2", "text"),
    ("seq2seq", "fsmt", "text"),
    ("seq2seq", "encoder-decoder", "text"),
    ("vlm", "vision-encoder-decoder", "vision"),
    ("speech", "speech-encoder-decoder", "audio"),
  )
  for fam, mt, expect_comp in enc_dec_cases:
    cfg, _ = resolve_builtin_arch_config(mt, family=fam)
    ir = trace_model(cfg, component="auto", seq_len=8, fold_layers=True, enrich=False)
    assert ir.model.component == expect_comp, f"{fam}/{mt}: component={ir.model.component}"
    assert ir.trace.export_strategy == "export_non_strict", f"{fam}/{mt}"
    assert all(-1 not in t.shape for n in ir.nodes for t in n.outputs), f"{fam}/{mt}"
    assert (
      ir.summary.full_param_count
      == prepare_meta_model(cfg, component="auto", fold_layers=False).full_param_count
    ), f"{fam}/{mt} param parity"


def test_shared_looped_and_aligner_stacks_skip_folding() -> None:
  """Verifies cross-layer shared (ALBERT), looped (inkling2_loop), and aligner (evolla) stacks."""
  from llm_dag_tracer import resolve_builtin_arch_config, trace_model

  # 1. ALBERT shares 1 albert_layer_group across 12 forward passes; skipping folding preserves FLOPs.
  albert_cfg, _ = resolve_builtin_arch_config("albert", family="masked-lm")
  albert_cfg.num_hidden_layers = 4
  albert_cfg.hidden_size = 64
  albert_cfg.intermediate_size = 128
  albert_cfg.num_attention_heads = 4
  albert_cfg.embedding_size = 32
  albert_cfg.vocab_size = 128
  albert_f = trace_model(albert_cfg, component="auto", seq_len=8, fold_layers=True, enrich=False)
  albert_u = trace_model(albert_cfg, component="auto", seq_len=8, fold_layers=False, enrich=False)
  assert albert_f.layer_folding.folded is False
  assert albert_f.layer_folding.traced_num_layers == 4
  assert albert_f.summary.full_flops == albert_u.summary.full_flops
  assert albert_f.summary.full_param_count == albert_u.summary.full_param_count

  # 2. Looped inner span (`loop_num_passes > 1`) & periodic aligner (`aligner_num_add_layers > 0`).
  loop_cases: tuple[tuple[BuiltinArchFamily, str], ...] = (
    ("causal-lm", "inkling2_loop_text"),
    ("vlm", "inkling2_loop"),
    ("vlm", "evolla"),
  )
  for fam, mt in loop_cases:
    cfg, _ = resolve_builtin_arch_config(mt, family=fam)
    pf = prepare_meta_model(cfg, component="auto", fold_layers=True)
    pu = prepare_meta_model(cfg, component="auto", fold_layers=False)
    assert pf.folding.folded is False, mt
    assert pf.full_param_count == pu.full_param_count, mt
    if mt == "evolla":
      assert pf.metadata.resolved_class == "EvollaForProteinText2Text"


def test_siglip2_patchified_vision_wrapper() -> None:
  """Verifies NaFlex patchified vision tracing (`pixel_attention_mask` + `spatial_shapes`)."""
  from transformers import Siglip2Config, Siglip2VisionConfig

  from llm_dag_tracer import resolve_builtin_arch_config, trace_model

  tiny_vis = Siglip2VisionConfig(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_channels=3,
    patch_size=8,
    num_patches=16,
  )
  builtin_cfg, _ = resolve_builtin_arch_config("siglip2", family="vision")
  builtin_cfg.vision_config.num_hidden_layers = 3
  builtin_cfg.vision_config.hidden_size = 64
  builtin_cfg.vision_config.intermediate_size = 128
  builtin_cfg.vision_config.num_attention_heads = 4
  builtin_cfg.vision_config.num_patches = 16
  builtin_cfg.vision_config.patch_size = 8

  for cfg, comp in (
    (builtin_cfg, "auto"),
    (tiny_vis, "auto"),
    (Siglip2Config(vision_config=tiny_vis.to_dict()), "vision"),
  ):
    ir_f = trace_model(cfg, component=comp, fold_layers=True, enrich=False)
    ir_u = trace_model(cfg, component=comp, fold_layers=False, enrich=False)
    assert ir_f.model.component == "vision"
    assert ir_f.trace.export_strategy == "export_non_strict"
    assert ir_f.layer_folding.folded is True
    assert ir_f.layer_folding.traced_num_layers == 1
    assert ir_f.layer_folding.original_num_layers == 3
    assert [inp.name for inp in ir_f.inputs] == ["pixel_values", "pixel_attention_mask"]
    assert ir_f.inputs[0].shape == [1, 16, 3 * 8 * 8]
    assert ir_f.inputs[1].shape == [1, 16]
    assert all(-1 not in t.shape for n in ir_f.nodes for t in (*n.inputs, *n.outputs))
    assert ir_f.summary.full_param_count == ir_u.summary.full_param_count
    assert ir_f.summary.full_flops == ir_u.summary.full_flops > 0


def test_per_layer_decode_cache_and_vlm_vision_package_fallback() -> None:
  """Covers T56 shared clusters: heterogeneous `per_layer_config` decode + VLM vision fallback."""
  from llm_dag_tracer import resolve_builtin_arch_config, trace_model
  from llm_dag_tracer.meta_loader import _resolve_kv_head_dims

  # 1. Heterogeneous per-layer decode KV cache resolution (`_PerLayerConfigView` on gemma4_text).
  g4_cfg, _ = resolve_builtin_arch_config("gemma4_text", family="causal-lm")
  kv0 = _resolve_kv_head_dims(g4_cfg, layer_idx=0)
  kv5 = _resolve_kv_head_dims(g4_cfg, layer_idx=5)
  assert kv0[1] == 256 and kv5[1] > 0
  # Shrink layer list check via full default decode trace on a tiny 2-layer heterogeneous config
  # isn't needed since gemma4_text default decode checks both sliding & full head dims in <3s.
  g4_ir = trace_model(
    g4_cfg, mode="decode", component="auto", cache_len=16, fold_layers=True, enrich=False
  )
  assert g4_ir.trace.export_strategy == "export_non_strict"
  assert all(-1 not in t.shape for n in g4_ir.nodes for t in (*n.inputs, *n.outputs))

  # 2. VLM vision `modeling_*` + extended suffix fallback (e.g. Qwen2-VL, GOT-OCR2, Idefics2, Ovis2).
  for mt in ("qwen2_vl", "got_ocr2", "idefics2", "ovis2"):
    vlm_cfg, _ = resolve_builtin_arch_config(mt, family="vlm")
    ir = trace_model(vlm_cfg, component="vision", fold_layers=True, enrich=False)
    assert ir.model.component == "vision", mt
    assert ir.trace.export_strategy == "export_non_strict", mt
    assert ir.summary.full_flops > 0, mt


def test_init_params_on_meta_avoids_large_cpu_allocations() -> None:
  """Guards against Linux ENOMEM when constructing huge weights (e.g. 28 GiB DeepSeek-V3.2 MoE)."""
  import math

  import torch
  from torch.overrides import TorchFunctionMode

  from llm_dag_tracer import resolve_builtin_arch_config

  factory_ops = frozenset(
    {
      torch.empty,
      torch.zeros,
      torch.ones,
      torch.full,
      torch.randn,
      torch.rand,
      torch.randint,
      torch.normal,
    }
  )
  max_cpu_bytes = 0
  limit_bytes = 1 * 1024 * 1024  # 1 MiB

  class _CpuAllocGuard(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      nonlocal max_cpu_bytes
      kw = kwargs or {}
      out = func(*args, **kw)
      if func in factory_ops and isinstance(out, torch.Tensor) and out.device.type != "meta":
        nbytes = math.prod(out.shape) * out.element_size()
        max_cpu_bytes = max(max_cpu_bytes, nbytes)
        if nbytes > limit_bytes:
          raise MemoryError(
            f"Large non-meta allocation during init: {func.__name__}{tuple(out.shape)}"
          )
      return out

  cfg, _ = resolve_builtin_arch_config("deepseek_v32", family="causal-lm")
  with _CpuAllocGuard():
    prepared = prepare_meta_model(cfg, component="auto", fold_layers=True)
  assert max_cpu_bytes <= limit_bytes
  assert all(p.device.type == "meta" for p in prepared.wrapper.parameters())


def test_encoder_decode_rejected_after_component_selection() -> None:
  import pytest

  from llm_dag_tracer import resolve_builtin_arch_config

  cases: tuple[tuple[BuiltinArchFamily, str, ComponentKind], ...] = (
    ("seq2seq", "bart", "encoder"),
    ("seq2seq", "m2m_100", "encoder"),
    ("seq2seq", "pegasus_x", "encoder"),
    ("seq2seq", "t5gemma", "encoder"),
    ("seq2seq", "encoder-decoder", "encoder"),
    ("seq2seq", "t5", "auto"),
    ("speech", "whisper", "encoder"),
  )
  for family, name, component in cases:
    cfg, _ = resolve_builtin_arch_config(name, family=family)
    prompt = prepare_meta_model(cfg, component=component, seq_len=4)
    assert prompt.metadata.component in ("encoder", "text_encoder")
    with pytest.raises(ValueError, match=f"{prompt.metadata.component} does not support decode"):
      prepare_meta_model(cfg, component=component, mode="decode", seq_len=1, cache_len=3)

  whisper, _ = resolve_builtin_arch_config("whisper", family="speech")
  step = prepare_meta_model(whisper, component="auto", mode="decode", cache_len=3)
  assert step.metadata.component == "decoder"
  assert "past_cross_key_0" in step.input_names


def test_pegasus_x_staggered_blocks_belong_only_to_encoder() -> None:
  from transformers import PegasusXConfig

  cfg = PegasusXConfig(encoder_layers=4, decoder_layers=4, stagger_local_blocks=True)
  for folded in (True, False):
    for side in ("decoder", "encoder"):
      traced, plan = plan_layer_folding(cfg, layer_attr=side + "_layers", fold_layers=folded)
      assert traced.stagger_local_blocks
      expected = 2 if side == "encoder" else 1
      assert plan.traced_num_layers == (expected if folded else 4)
      assert [m.original_layer_indices for m in plan.mappings if ":staggered" in m.archetype] == (
        ([[1, 3]] if folded else [[1], [3]]) if side == "encoder" else []
      )


def test_no_prompt_fallback_for_cached_decode() -> None:
  import pytest
  from transformers import EncodecConfig, MusicgenConfig

  from llm_dag_tracer import resolve_builtin_arch_config

  cases: tuple[tuple[BuiltinArchFamily, tuple[str, ...]], ...] = (
    ("seq2seq", ("t5gemma", "encoder-decoder")),
    ("speech", ("moonshine", "cohere_asr", "pop2piano")),
  )
  for family, names in cases:
    for name in names:
      cfg, _ = resolve_builtin_arch_config(name, family=family)
      prompt = prepare_meta_model(cfg, component="decoder", seq_len=4)
      assert prompt.example_inputs[0].shape == (1, 4)
      with pytest.raises(ValueError, match=f"{name} does not support cached decode"):
        prepare_meta_model(cfg, component="decoder", mode="decode", seq_len=1, cache_len=3)

  for cfg in (MusicgenConfig(), EncodecConfig()):
    with pytest.raises(ValueError, match="does not support cached decode"):
      prepare_meta_model(cfg, component="decoder", mode="decode")
  with pytest.raises(ValueError, match="does not support cached decode"):
    prepare_meta_model(MusicgenConfig(), component="auto", mode="decode")


def test_generic_seq2seq_decoder_and_encoder_folding_parity() -> None:
  """Verifies generic is_encoder_decoder & composite (encoder, decoder) tracing and folding parity."""
  import pytest

  from llm_dag_tracer import (
    resolve_builtin_arch_config,
    trace_components,
    trace_model,
  )

  # 1. Exact folded vs unfolded param and FLOPs parity across flat & composite seq2seq models.
  cases: tuple[tuple[BuiltinArchFamily, str, ComponentKind], ...] = (
    ("seq2seq", "t5", "decoder"),
    ("seq2seq", "t5", "encoder"),
    ("seq2seq", "bart", "decoder"),
    ("seq2seq", "bart", "encoder"),
    ("seq2seq", "pegasus_x", "encoder"),
    ("seq2seq", "t5gemma", "decoder"),
    ("seq2seq", "t5gemma", "encoder"),
    ("seq2seq", "encoder-decoder", "decoder"),
    ("speech", "pop2piano", "decoder"),
    ("speech", "pop2piano", "encoder"),
    ("speech", "cohere_asr", "decoder"),
    ("speech", "moonshine", "decoder"),
  )
  for fam, mt, comp in cases:
    cfg, _ = resolve_builtin_arch_config(mt, family=fam)
    ir_f = trace_model(cfg, component=comp, seq_len=8, fold_layers=True, enrich=False)
    ir_u = trace_model(cfg, component=comp, seq_len=8, fold_layers=False, enrich=False)
    expected_comp = "decoder" if comp == "decoder" else "text_encoder"
    assert ir_f.model.component == expected_comp, (mt, comp)
    assert ir_f.trace.export_strategy == "export_non_strict", (mt, comp)
    assert ir_f.summary.full_param_count == ir_u.summary.full_param_count, (mt, comp)
    assert ir_f.summary.full_flops == ir_u.summary.full_flops > 0, (mt, comp)
    assert all(-1 not in t.shape for n in ir_f.nodes for t in (*n.inputs, *n.outputs)), (mt, comp)

  # 2. `--component all` emits both encoder and decoder graphs for generic seq2seq models.
  t5_cfg, _ = resolve_builtin_arch_config("t5", family="seq2seq")
  t5_irs = trace_components(t5_cfg, seq_len=8, fold_layers=True, enrich=False)
  assert [ir.model.component for ir in t5_irs] == ["text_encoder", "decoder"]

  # 3. Encoder-only checkpoints (e.g. T5EncoderModel) must not expose a decoder component.
  enc_only_cfg, _ = resolve_builtin_arch_config("t5", family="seq2seq")
  enc_only_cfg.architectures = ["T5EncoderModel"]
  with pytest.raises(ValueError, match="has no decoder component"):
    prepare_meta_model(enc_only_cfg, component="decoder")

  # 4. Non-seq2seq audio-LLM / VLM configs must still reject `--component decoder`.
  q2a_cfg, _ = resolve_builtin_arch_config("qwen2_audio", family="seq2seq")
  with pytest.raises(ValueError, match="has no decoder component"):
    prepare_meta_model(q2a_cfg, component="decoder")


def test_rwkv_block_ownership_across_all_twelve_layers() -> None:
  import torch
  from transformers import RwkvConfig, RwkvForCausalLM

  from llm_dag_tracer.meta_loader import classify_param_bucket

  cfg = RwkvConfig(
    hidden_size=768,
    intermediate_size=3072,
    num_hidden_layers=12,
    vocab_size=50277,
    attention_hidden_size=768,
    tie_word_embeddings=False,
    rescale_every=6,
  )
  with torch.device("meta"):
    full = RwkvForCausalLM(cfg)

  def count(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

  blocks = full.rwkv.blocks
  attention = sum(count(b.get_submodule("attention")) for b in blocks)
  ffn = sum(count(b.get_submodule("feed_forward")) for b in blocks)
  norms = sum(count(m) for m in full.modules() if isinstance(m, torch.nn.LayerNorm))
  assert (attention, ffn, norms) == (28_357_632, 63_719_424, 39_936)
  for rescale, fold in ((6, False), (6, True), (0, True)):
    cfg.rescale_every = rescale
    prepared = prepare_meta_model(cfg, fold_layers=fold)
    assert prepared.folding.folded == (fold and rescale == 0)
    groups = prepared.param_breakdown
    assert groups is not None
    assert groups.total() == prepared.full_param_count == count(full)
    assert groups.output_head == count(full.head)
    assert groups.embedding == count(full.rwkv.embeddings)
    assert (groups.attention_or_ssm, groups.dense_ffn, groups.norm) == (attention, ffn, norms)

  # Losing a module name must not make the backbone itself evidence for attention.
  assert classify_param_bucket("rwkv.blocks.11.key.weight") == "other"
  assert classify_param_bucket("rwkv.blocks.11.attention.key.weight") == "attention_or_ssm"
  assert classify_param_bucket("model.attention.mlp.fc1.weight") == "attention_or_ssm"


def test_lfm2_shortconv_ownership_requires_the_actual_mixer() -> None:
  from torch import nn
  from transformers import AutoConfig

  from llm_dag_tracer.meta_loader import compute_param_stats

  for family, bias in (("lfm2", False), ("lfm2_moe", True)):
    cfg = AutoConfig.for_model(
      family,
      hidden_size=32,
      intermediate_size=64,
      num_hidden_layers=6,
      num_attention_heads=4,
      num_key_value_heads=2,
      vocab_size=128,
      layer_types=["conv", "full_attention"] * 3,
      conv_L_cache=3,
      conv_bias=bias,
    )
    # Depthwise kernel, three input streams and one output. Q/K norms are separate.
    conv = 32 * (3 + 4 * 32 + 5 * int(bias))
    attention = 32 * (32 + 16 + 16 + 32)
    for fold in (False, True):
      prepared = prepare_meta_model(cfg, fold_layers=fold)
      assert prepared.folding.folded == fold
      groups = prepared.param_breakdown
      assert groups is not None
      assert groups.attention_or_ssm == 3 * (conv + attention)
      assert groups.other == 0
      assert groups.total() == prepared.full_param_count

  # The same suffixes on an unrelated module carry no sequence-mixing evidence.
  plain = nn.Module()
  plain.conv = nn.Module()
  plain.conv.in_proj = nn.Linear(32, 96)
  plain.conv.conv = nn.Conv1d(32, 32, 3, groups=32)
  plain.conv.out_proj = nn.Linear(32, 32)
  plain.linear = nn.Linear(32, 32)
  groups = compute_param_stats(plain, prepared.folding)[-1]
  assert groups.other == groups.total() == sum(p.numel() for p in plain.parameters())


def test_longformer_rwkv_zamba_and_bamba_folding_edge_cases() -> None:
  """Covers T65 real-HF folding bounds: attention_window, RWKV layer-0, Zamba tie_weights, Bamba."""
  from transformers import BambaConfig, LongformerConfig, RwkvConfig, ZambaConfig

  from llm_dag_tracer import trace_model

  # 1. Longformer with uniform & mixed list-valued attention_window: folding slices cleanly
  # (full torch.export still hits upstream `is_global_attn.any().item()` in modeling_longformer.py).
  for windows, expected_traced, expected_win in (
    ([32, 32, 32, 32], 1, [32]),
    ([32, 64, 32, 64], 2, [32, 64]),
  ):
    lf_cfg = LongformerConfig(
      architectures=["LongformerForMaskedLM"],
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=4,
      num_attention_heads=4,
      vocab_size=128,
      max_position_embeddings=256,
      attention_window=windows,
    )
    traced_lf, lf_fold = plan_layer_folding(lf_cfg, fold_layers=True)
    assert lf_fold.folded is True
    assert lf_fold.traced_num_layers == expected_traced
    assert traced_lf.attention_window == expected_win
    pf_lf = prepare_meta_model(lf_cfg, component="auto", fold_layers=True)
    pu_lf = prepare_meta_model(lf_cfg, component="auto", fold_layers=False)
    assert pf_lf.full_param_count == pu_lf.full_param_count

  # 2. RWKV isolates layer 0 (pre_ln) -> exact param/FLOPs parity and never shrinks to 1 layer.
  rwkv_cfg = RwkvConfig(num_hidden_layers=4, hidden_size=64, vocab_size=128)
  rw_f = trace_model(rwkv_cfg, seq_len=8, fold_layers=True, enrich=False)
  rw_u = trace_model(rwkv_cfg, seq_len=8, fold_layers=False, enrich=False)
  assert rw_f.layer_folding.folded is True
  assert rw_f.layer_folding.traced_num_layers == 2
  assert rw_f.summary.full_param_count == rw_u.summary.full_param_count
  assert rw_f.summary.full_flops == rw_u.summary.full_flops > 0

  # 3. Zamba shares one transformer across >1 hybrid blocks -> safely skips folding.
  z_cfg = ZambaConfig(
    num_hidden_layers=10,
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=4,
    attn_layer_period=4,
    attn_layer_offset=2,
    vocab_size=128,
  )
  z_f = trace_model(z_cfg, seq_len=8, fold_layers=True, enrich=False)
  assert z_f.layer_folding.folded is False
  assert z_f.layer_folding.traced_num_layers == 10
  assert z_f.summary.full_flops > 0
  # Each hybrid block owns one bias-free transformer-to-Mamba bridge.
  assert z_f.summary.param_breakdown is not None
  assert z_cfg.layers_block_type is not None
  assert z_f.summary.param_breakdown.other == z_cfg.layers_block_type.count("hybrid") * 64**2

  # 4. Bamba with hybrid attn_layer_indices remaps indices cleanly -> folds 6 -> 2 in decode.
  b_cfg = BambaConfig(
    num_hidden_layers=6,
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    mamba_n_heads=8,
    mamba_d_head=16,
    mamba_n_groups=1,
    mamba_expand=2,
    vocab_size=128,
    attn_layer_indices=[2, 5],
  )
  b_f = trace_model(b_cfg, mode="decode", cache_len=16, fold_layers=True, enrich=False)
  b_u = trace_model(b_cfg, mode="decode", cache_len=16, fold_layers=False, enrich=False)
  assert b_f.layer_folding.folded is True
  assert b_f.layer_folding.traced_num_layers == 2
  assert b_f.summary.full_param_count == b_u.summary.full_param_count
  assert b_f.summary.full_flops == b_u.summary.full_flops > 0


def test_vlm_vision_shared_wrappers_and_folding_parity() -> None:
  """T68: shared VLM vision wrapper gaps pass export_non_strict with exact folding parity."""
  from transformers import AutoConfig

  from llm_dag_tracer import trace_model

  cases: list[tuple[str, bool, bool]] = [
    # (model_type, expect_folded, expect_static)
    ("glm4v", True, True),
    ("llava_onevision1_5", True, True),
    ("cosmos3_edge", True, True),
    ("ovis2_5", True, True),
    ("muse_glimmer", True, True),
    ("inkling2", True, False),
    ("pix2struct", True, True),
    ("kosmos-2.5", True, True),
    ("molmo2", True, True),
    ("florence2", False, True),
    ("diffusion_gemma", True, False),
    ("t5gemma2", True, True),
    ("vision-encoder-decoder", True, True),
  ]
  for mt, expect_folded, expect_static in cases:
    cfg = AutoConfig.for_model(mt)
    ir_f = trace_model(
      cfg,
      mode="prefill",
      component="vision",
      granularity="module",
      seq_len=8,
      fold_layers=True,
      enrich=False,
    )
    assert ir_f.model.component == "vision", mt
    assert ir_f.trace.export_strategy == "export_non_strict", mt
    assert ir_f.layer_folding.folded is expect_folded, mt
    if expect_static:
      has_dyn = any(-1 in t.shape for n in ir_f.nodes for t in (*n.inputs, *n.outputs))
      assert not has_dyn, f"{mt} had unexpected dynamic dims"
    if expect_folded:
      ir_u = trace_model(
        cfg,
        mode="prefill",
        component="vision",
        granularity="module",
        seq_len=8,
        fold_layers=False,
        enrich=False,
      )
      assert ir_f.summary.full_param_count == ir_u.summary.full_param_count, mt
      assert ir_f.summary.full_flops == ir_u.summary.full_flops > 0, mt


def test_decode_wrapper_supports_base_model_output_without_logits() -> None:
  """T83: DecodeWrapper extracts last_hidden_state when VLM *TextModel omits logits."""
  from llm_dag_tracer import resolve_builtin_arch_config, trace_model

  for mt in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl"):
    cfg, _ = resolve_builtin_arch_config(mt, family="vlm")
    ir_f = trace_model(
      cfg,
      component="text",
      mode="decode",
      seq_len=1,
      cache_len=16,
      fold_layers=True,
      enrich=False,
    )
    ir_u = trace_model(
      cfg,
      component="text",
      mode="decode",
      seq_len=1,
      cache_len=16,
      fold_layers=False,
      enrich=False,
    )
    assert ir_f.model.component == "text", mt
    assert ir_f.trace.mode == "decode", mt
    assert ir_f.trace.export_strategy == "export_non_strict", mt
    assert all(-1 not in t.shape for n in ir_f.nodes for t in (*n.inputs, *n.outputs)), mt
    assert ir_f.summary.kv_cache is not None, mt
    assert ir_f.summary.kv_cache.total_elems_per_token > 0, mt
    assert ir_f.summary.full_param_count == ir_u.summary.full_param_count, mt
    assert ir_f.summary.full_flops == ir_u.summary.full_flops > 0, mt
    assert ir_f.outputs[0].shape[-1] == cfg.text_config.hidden_size, mt


def test_ple_layer_ids_folding_remapping_and_decode_cache() -> None:
  """T84: 1-based ple_layer_ids isolates unique archetypes, remaps ids, and binds PLE cache states."""
  from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

  from llm_dag_tracer import trace_model

  for ple_ids, expected_traced, expected_remapped in (
    ([2], 3, [2]),
    ([5], 3, [3]),
    ([2, 6], 4, [2, 4]),
  ):
    cfg = Qwen4MoeTextConfig(
      vocab_size=256,
      hidden_size=64,
      num_hidden_layers=8,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=16,
      linear_conv_kernel_dim=4,
      linear_key_head_dim=16,
      linear_value_head_dim=16,
      linear_num_key_heads=2,
      linear_num_value_heads=4,
      moe_intermediate_size=32,
      shared_expert_intermediate_size=32,
      num_experts=4,
      num_experts_per_tok=2,
      hc_count=2,
      hc_lowrank=16,
      ple_layer_ids=ple_ids,
      ple_embed_dim=32,
      ple_conv_kernel_size=4,
      ngram_size=3,
      heads_per_ngram=2,
      ngram_vocab_size_base=1024,
      make_ngram_vocab_size_divisible_by=16,
      eos_token_id=2,
      indexer_n_heads=2,
      indexer_kv_heads=1,
      indexer_head_dim=16,
      indexer_budget=16,
      indexer_compress_ratio=4,
    )
    traced_cfg, folding = plan_layer_folding(cfg, fold_layers=True)
    assert folding.folded is True, ple_ids
    assert folding.traced_num_layers == expected_traced, ple_ids
    assert traced_cfg.ple_layer_ids == expected_remapped, ple_ids

    for mode in ("prefill", "decode"):
      ir_f = trace_model(
        cfg,
        component="text",
        mode=mode,
        seq_len=8,
        cache_len=16,
        fold_layers=True,
        enrich=False,
      )
      ir_u = trace_model(
        cfg,
        component="text",
        mode=mode,
        seq_len=8,
        cache_len=16,
        fold_layers=False,
        enrich=False,
      )
      assert ir_f.trace.export_strategy == "export_non_strict", (ple_ids, mode)
      assert all(-1 not in t.shape for n in ir_f.nodes for t in (*n.inputs, *n.outputs)), (
        ple_ids,
        mode,
      )
      assert ir_f.summary.full_param_count == ir_u.summary.full_param_count, (ple_ids, mode)
      assert ir_f.summary.full_flops == ir_u.summary.full_flops > 0, (ple_ids, mode)
      # N-gram PLE embedding table must count under `embedding`, not `other`.
      assert ir_f.summary.param_breakdown is not None
      assert ir_f.summary.param_breakdown.embedding > cfg.vocab_size * cfg.hidden_size * 2, ple_ids
      tables = [w for w in ir_u.weights if w.fqn.endswith("ple_embedding.ngram_embedding.weight")]
      assert len(tables) == len(ple_ids)
      assert (
        ir_f.summary.sparse_ple_params
        == ir_u.summary.sparse_ple_params
        == sum(w.numel for w in tables)
      )
      if mode == "decode":
        assert ir_f.summary.kv_cache is not None
        assert ir_u.summary.kv_cache is not None
        assert ir_f.summary.kv_cache.cache_kind == "hybrid"
        assert (
          ir_f.summary.kv_cache.total_bytes_per_token == ir_u.summary.kv_cache.total_bytes_per_token
        )
        assert (
          ir_f.summary.kv_cache.fixed_state_bytes == ir_u.summary.kv_cache.fixed_state_bytes > 0
        )


def test_sharded_weight_audit_matches_split_ngram_embedding() -> None:
  """T84: `*.shard_*.weight` split embeddings audit as fused_or_packed with honest partial bytes."""
  from llm_dag_tracer.repo_probe import (
    _RawSafetensorsData,
    _RawTensorHeader,
    audit_safetensors_against_ir,
  )
  from llm_dag_tracer.schema import (
    GraphIR,
    GraphSummary,
    LayerFoldingInfo,
    ModelMetadata,
    TraceConfig,
    WeightSpec,
  )

  dummy_ir = GraphIR(
    model=ModelMetadata(
      model_id="tiny/qwen4", model_type="qwen4_moe_text", component="text", dtype="bfloat16"
    ),
    trace=TraceConfig(
      mode="prefill",
      granularity="module",
      batch_size=1,
      seq_len=4,
      export_strategy="export_non_strict",
    ),
    layer_folding=LayerFoldingInfo(folded=False, original_num_layers=2, traced_num_layers=2),
    summary=GraphSummary(
      num_nodes=0,
      num_ops=0,
      num_edges=0,
      traced_param_count=16,
      traced_param_bytes=32,
      full_param_count=16,
      full_param_bytes=32,
    ),
    weights=[
      WeightSpec(
        id="w0",
        fqn="model.layers.1.ple.ple_embedding.ngram_embedding.weight",
        kind="param",
        shape=[8, 2],
        dtype="bfloat16",
        numel=16,
        bytes=32,
      )
    ],
  )
  k0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
  k1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
  full_raw = _RawSafetensorsData(
    sharded=True,
    num_shards=2,
    parsed_shards=2,
    all_shards_parsed=True,
    weight_map={k0: "s0.safetensors", k1: "s1.safetensors"},
    tensors={
      k0: _RawTensorHeader(dtype="bfloat16", shape=[4, 2], nbytes=16, shard="s0.safetensors"),
      k1: _RawTensorHeader(dtype="bfloat16", shape=[4, 2], nbytes=16, shard="s1.safetensors"),
    },
    index_total_size=32,
    format_metadata={},
    files_loaded=["model.safetensors.index.json"],
  )
  audit_full = audit_safetensors_against_ir(full_raw, dummy_ir)
  assert audit_full.missing_traced_weights == []
  assert audit_full.fused_or_packed_traced_weights == 1
  assert dummy_ir.weights[0].checkpoint_status == "fused_or_packed"
  assert dummy_ir.weights[0].checkpoint_bytes == 32

  partial_raw = _RawSafetensorsData(
    sharded=True,
    num_shards=2,
    parsed_shards=1,
    all_shards_parsed=False,
    weight_map={k0: "s0.safetensors", k1: "s1.safetensors"},
    tensors={
      k0: _RawTensorHeader(dtype="bfloat16", shape=[4, 2], nbytes=16, shard="s0.safetensors"),
    },
    index_total_size=32,
    format_metadata={},
    files_loaded=["model.safetensors.index.json"],
  )
  audit_part = audit_safetensors_against_ir(partial_raw, dummy_ir)
  assert audit_part.missing_traced_weights == []
  assert audit_part.fused_or_packed_traced_weights == 1
  assert dummy_ir.weights[0].checkpoint_dtype == "bfloat16"
  assert dummy_ir.weights[0].checkpoint_bytes is None


def test_fold_parity_global_attn_indexes_layer0_and_last_layer() -> None:
  from transformers import (
    GotOcr2Config,
    GotOcr2VisionConfig,
    GPTNeoXJapaneseConfig,
    Inkling2TextConfig,
    PPFormulaNetConfig,
    PPFormulaNetVisionConfig,
    ZayaConfig,
  )

  from llm_dag_tracer import trace_model

  # 1. SAM-style `global_attn_indexes` (tuple/list) remapping on vision towers.
  got_cfg = GotOcr2Config(
    vision_config=GotOcr2VisionConfig(
      hidden_size=64,
      output_channels=32,
      num_hidden_layers=6,
      num_attention_heads=4,
      image_size=64,
      patch_size=16,
      window_size=2,
      global_attn_indexes=(2, 5),
      mlp_dim=128,
    )
  )
  assert isinstance(got_cfg.vision_config, GotOcr2VisionConfig)
  got_traced_cfg, got_fold = plan_layer_folding(got_cfg.vision_config, fold_layers=True)
  assert got_fold.folded is True
  assert got_fold.traced_num_layers == 2
  assert [m.repeat_count for m in got_fold.mappings] == [4, 2]
  assert got_traced_cfg.global_attn_indexes == (1,)
  got_f = trace_model(got_cfg, component="vision", fold_layers=True, enrich=False)
  got_u = trace_model(got_cfg, component="vision", fold_layers=False, enrich=False)
  assert got_f.summary.full_param_count == got_u.summary.full_param_count
  assert got_f.summary.full_flops == got_u.summary.full_flops > 0

  ppf_cfg = PPFormulaNetConfig(
    vision_config=PPFormulaNetVisionConfig(
      hidden_size=64,
      output_channels=32,
      num_hidden_layers=6,
      num_attention_heads=4,
      image_size=64,
      patch_size=16,
      window_size=2,
      global_attn_indexes=[1, 4],
      mlp_dim=128,
      post_conv_in_channels=32,
      post_conv_out_channels=64,
      post_conv_mid_channels=48,
      decoder_hidden_size=64,
    )
  )
  assert isinstance(ppf_cfg.vision_config, PPFormulaNetVisionConfig)
  ppf_traced_cfg, ppf_fold = plan_layer_folding(ppf_cfg.vision_config, fold_layers=True)
  assert ppf_fold.traced_num_layers == 2
  assert ppf_traced_cfg.global_attn_indexes == [1]
  ppf_f = trace_model(ppf_cfg, component="vision", fold_layers=True, enrich=False)
  ppf_u = trace_model(ppf_cfg, component="vision", fold_layers=False, enrich=False)
  assert ppf_f.summary.full_param_count == ppf_u.summary.full_param_count
  assert ppf_f.summary.full_flops == ppf_u.summary.full_flops > 0

  # 2. Last-layer-only attention.dense_bias (`gpt_neox_japanese`) across prefill & decode.
  neox_jp_cfg = GPTNeoXJapaneseConfig(
    vocab_size=256,
    hidden_size=64,
    num_hidden_layers=6,
    num_attention_heads=4,
    intermediate_multiple_size=2,
    max_position_embeddings=64,
  )
  for mode in ("prefill", "decode"):
    nf = trace_model(neox_jp_cfg, mode=mode, seq_len=8, cache_len=8, fold_layers=True, enrich=False)
    nu = trace_model(
      neox_jp_cfg, mode=mode, seq_len=8, cache_len=8, fold_layers=False, enrich=False
    )
    assert nf.layer_folding.folded is True
    assert nf.layer_folding.traced_num_layers == 2
    assert [m.repeat_count for m in nf.layer_folding.mappings] == [5, 1]
    assert nf.summary.full_param_count == nu.summary.full_param_count
    assert nf.summary.full_flops == nu.summary.full_flops > 0
    if mode == "decode":
      assert nf.summary.kv_cache is not None and nu.summary.kv_cache is not None
      assert nf.summary.kv_cache.total_bytes_per_token == nu.summary.kv_cache.total_bytes_per_token

  # 3. Layer-0 structural asymmetry: `zaya` omits router_states_scale (`use_eda`) on layer 0.
  for layer_types, sliding_window, exp_repeats in (
    (None, None, [1, 5]),
    (
      ["hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid_sliding", "hybrid"],
      16,
      [1, 3, 2],
    ),
  ):
    zaya_cfg = ZayaConfig(
      vocab_size=256,
      hidden_size=64,
      num_hidden_layers=6,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=16,
      moe_intermediate_size=32,
      num_experts=4,
      num_experts_per_tok=1,
      router_hidden_size=16,
      layer_types=layer_types,
      sliding_window=sliding_window,
      max_position_embeddings=64,
    )
    zf = trace_model(zaya_cfg, mode="prefill", seq_len=8, fold_layers=True, enrich=False)
    zu = trace_model(zaya_cfg, mode="prefill", seq_len=8, fold_layers=False, enrich=False)
    assert zf.layer_folding.folded is True
    assert [m.repeat_count for m in zf.layer_folding.mappings] == exp_repeats
    assert zf.summary.full_param_count == zu.summary.full_param_count
    assert zf.summary.full_flops == zu.summary.full_flops > 0

  # 4. Layer-0 structural asymmetry: `inkling2_text` omits `attention_input` on layer 0.
  ink_cfg = Inkling2TextConfig(
    vocab_size=128,
    unpadded_vocab_size=120,
    hidden_size=64,
    num_hidden_layers=12,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    swa_num_attention_heads=4,
    swa_num_key_value_heads=2,
    swa_head_dim=16,
    moe_intermediate_size=32,
    n_routed_experts=4,
    num_experts_per_tok=2,
    n_layers_per_attn_res_block=6,
    max_position_embeddings=64,
  )
  ink_f = trace_model(ink_cfg, mode="prefill", seq_len=8, fold_layers=True, enrich=False)
  ink_u = trace_model(ink_cfg, mode="prefill", seq_len=8, fold_layers=False, enrich=False)
  assert ink_f.layer_folding.folded is True
  assert [m.repeat_count for m in ink_f.layer_folding.mappings] == [1, 9, 2]
  assert ink_f.summary.full_param_count == ink_u.summary.full_param_count
  assert any(w.fqn.endswith("layers.1.attention_input.query") for w in ink_f.weights)
  # Growing `block_states` SDPA length across 6-layer blocks leaves an exact, tiny residual (-28,672).
  assert ink_f.summary.full_flops - ink_u.summary.full_flops == -28672
