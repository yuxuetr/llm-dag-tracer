#![cfg(feature = "pyo3")]

use std::collections::{BTreeMap, BTreeSet};

use llm_dag_tracer_rs::{
  CheckpointWeightStatus, ComponentKind, ExportStrategy, Granularity, RepoKind, SCHEMA_VERSION,
  TraceMode, TraceOptions, TracerError, extract_components_model_explorer_json,
  extract_from_config_json, extract_graph, extract_model_explorer_from_config_json,
  extract_model_explorer_json, graph_ir_json_schema,
};

fn schema_property_keys(obj: &serde_json::Value) -> BTreeSet<String> {
  obj
    .get("properties")
    .and_then(|v| v.as_object())
    .expect("schema object must contain properties")
    .keys()
    .cloned()
    .collect()
}

fn expected_set(items: &[&str]) -> BTreeSet<String> {
  items.iter().map(|s| (*s).to_owned()).collect()
}

#[test]
fn json_schema_matches_rust_contract_exactly() {
  let schema = graph_ir_json_schema().expect("fetch GraphIR JSON schema over PyO3");
  assert_eq!(
    schema["properties"]["schema_version"]["default"].as_u64(),
    Some(u64::from(SCHEMA_VERSION))
  );

  assert_eq!(
    schema_property_keys(&schema),
    expected_set(&[
      "schema_version",
      "model",
      "trace",
      "layer_folding",
      "summary",
      "enrichment",
      "inputs",
      "outputs",
      "weights",
      "nodes",
      "edges",
    ])
  );

  let defs = schema["$defs"]
    .as_object()
    .expect("GraphIR JSON schema must include $defs");
  let expected_defs: BTreeMap<&str, &[&str]> = BTreeMap::from([
    (
      "AdapterInfo",
      &[
        "peft_type",
        "base_model_name_or_path",
        "task_type",
        "r",
        "lora_alpha",
        "lora_dropout",
        "bias",
        "use_rslora",
        "use_dora",
        "target_modules",
        "exclude_modules",
        "modules_to_save",
        "rank_pattern",
        "alpha_pattern",
        "matched_traced_nodes",
        "matched_full_modules",
        "estimated_trainable_params",
        "estimated_trainable_bytes",
        "adapter_safetensors_bytes",
        "adapter_safetensors_tensors",
      ][..],
    ),
    (
      "BufferStats",
      &[
        "persistent_elements",
        "persistent_bytes",
        "non_persistent_elements",
        "non_persistent_bytes",
      ][..],
    ),
    (
      "Edge",
      &[
        "src_node", "src_port", "dst_node", "dst_port", "shape", "dtype", "name",
      ][..],
    ),
    (
      "ExtraLayerStat",
      &[
        "layer_index",
        "prefix",
        "tensor_count",
        "non_aux_param_count",
        "bytes",
        "dtype_breakdown",
      ][..],
    ),
    (
      "GenerationInfo",
      &[
        "do_sample",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "max_new_tokens",
        "max_length",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
      ][..],
    ),
    (
      "GraphSummary",
      &[
        "num_nodes",
        "num_ops",
        "num_edges",
        "traced_param_count",
        "traced_param_bytes",
        "full_param_count",
        "full_param_bytes",
        "active_param_count_excl_embedding",
        "active_param_count_incl_embedding",
        "sparse_ple_params",
        "param_breakdown",
        "buffers",
        "seq2seq_params",
        "kv_cache",
        "estimated_quantized_param_bytes",
        "actual_checkpoint_bytes",
        "traced_flops",
        "full_flops",
        "traced_activation_bytes",
        "full_activation_bytes",
        "op_counts",
      ][..],
    ),
    (
      "KvCacheSummary",
      &[
        "cache_kind",
        "total_elems_per_token",
        "total_bytes_per_token",
        "per_layer_elems_per_token",
        "fixed_state_bytes",
      ][..],
    ),
    (
      "LayerFoldingInfo",
      &[
        "folded",
        "original_num_layers",
        "traced_num_layers",
        "mappings",
      ][..],
    ),
    (
      "LayerGroupMapping",
      &[
        "traced_layer_idx",
        "archetype",
        "original_layer_indices",
        "repeat_count",
      ][..],
    ),
    (
      "ModelMetadata",
      &[
        "model_id",
        "model_type",
        "architectures",
        "component",
        "dtype",
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "intermediate_size",
        "num_experts",
        "num_experts_per_tok",
        "max_position_embeddings",
        "rope_theta",
        "rope_scaling",
        "resolved_class",
        "config_sha256",
        "source_revision",
        "activation",
        "norm_eps",
        "config_sources",
        "layer_types",
        "quantization",
      ][..],
    ),
    (
      "OpNode",
      &[
        "id",
        "kind",
        "op",
        "label",
        "namespace",
        "module_class",
        "fx_name",
        "source_file",
        "source_line",
        "inputs",
        "outputs",
        "attrs",
        "flops",
        "activation_bytes",
        "repeat_count",
      ][..],
    ),
    (
      "ParamBreakdown",
      &[
        "embedding",
        "attention_or_ssm",
        "dense_ffn",
        "moe_routed",
        "moe_shared",
        "router",
        "norm",
        "output_head",
        "other",
      ][..],
    ),
    (
      "PreprocessorInfo",
      &[
        "source_file",
        "processor_class",
        "image_processor_type",
        "feature_extractor_type",
        "size",
        "min_pixels",
        "max_pixels",
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "do_normalize",
        "image_mean",
        "image_std",
        "sampling_rate",
        "feature_size",
      ][..],
    ),
    (
      "QuantizationInfo",
      &[
        "quant_method",
        "bits",
        "fmt",
        "activation_scheme",
        "group_size",
        "weight_block_size",
        "modules_to_not_convert",
        "raw",
      ][..],
    ),
    (
      "RepoEnrichment",
      &[
        "repo_kind",
        "source",
        "files_loaded",
        "pipeline_class",
        "diffusers_components",
        "safetensors",
        "preprocessor",
        "video_preprocessor",
        "generation",
        "tokenizer",
        "adapter",
      ][..],
    ),
    (
      "SafetensorsAudit",
      &[
        "sharded",
        "num_shards",
        "parsed_shards",
        "all_shards_parsed",
        "total_tensors",
        "total_params",
        "total_bytes",
        "index_total_size",
        "index_size_mismatch_ratio",
        "dtype_breakdown",
        "matched_traced_weights",
        "fused_or_packed_traced_weights",
        "tied_traced_weights",
        "missing_traced_weights",
        "coverage",
        "header_sha256",
        "quant_aux_tensor_count",
        "quant_aux_elements",
        "quant_aux_bytes",
        "extra_layer_indices",
        "extra_layer_stats",
        "extra_key_prefixes",
        "sample_extra_keys",
        "checkpoint_prefix",
        "lm_head_tied",
        "format_metadata",
      ][..],
    ),
    (
      "SafetensorsDtypeStat",
      &["dtype", "tensor_count", "param_count", "bytes"][..],
    ),
    (
      "Seq2SeqParams",
      &[
        "encoder",
        "decoder",
        "shared",
        "shared_names",
        "parent_only",
        "unique",
      ][..],
    ),
    (
      "TensorSpec",
      &[
        "name",
        "shape",
        "dtype",
        "role",
        "weight_id",
        "source_node_id",
        "source_output_index",
      ][..],
    ),
    (
      "TokenizerInfo",
      &[
        "tokenizer_class",
        "model_max_length",
        "bos_token",
        "eos_token",
        "pad_token",
        "unk_token",
        "added_tokens_count",
        "special_tokens_count",
        "special_tokens",
        "has_chat_template",
      ][..],
    ),
    (
      "TraceConfig",
      &[
        "mode",
        "granularity",
        "batch_size",
        "seq_len",
        "cache_len",
        "fold_layers",
        "export_strategy",
        "tracer_version",
        "torch_version",
        "transformers_version",
        "warnings",
      ][..],
    ),
    (
      "WeightCoverage",
      &[
        "expected",
        "verified",
        "verified_params",
        "index_only",
        "unverified_layout",
        "missing",
        "shape_mismatches",
      ][..],
    ),
    (
      "WeightSpec",
      &[
        "id",
        "fqn",
        "kind",
        "shape",
        "dtype",
        "numel",
        "bytes",
        "checkpoint_dtype",
        "checkpoint_shape",
        "checkpoint_bytes",
        "checkpoint_status",
        "tied_aliases",
      ][..],
    ),
  ]);

  let actual_def_names: BTreeSet<String> = defs.keys().cloned().collect();
  let expected_def_names: BTreeSet<String> =
    expected_defs.keys().map(|k| (*k).to_owned()).collect();
  assert_eq!(actual_def_names, expected_def_names);

  for (name, fields) in expected_defs {
    assert_eq!(
      schema_property_keys(&defs[name]),
      expected_set(fields),
      "schema field mismatch in $defs.{name}"
    );
  }
}

#[test]
fn qwen2_prefill_and_decode_over_pyo3() {
  let config_json = r#"{
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 1024,
    "torch_dtype": "bfloat16"
  }"#;

  let prefill_opts = TraceOptions {
    mode: TraceMode::Prefill,
    seq_len: 16,
    granularity: Granularity::Module,
    ..TraceOptions::default()
  };
  let prefill = extract_from_config_json(config_json, Some("ffi/qwen2-mini"), &prefill_opts)
    .expect("trace Qwen2 prefill over PyO3");
  assert_eq!(prefill.schema_version, SCHEMA_VERSION);
  assert_eq!(prefill.model.model_id, "ffi/qwen2-mini");
  assert_eq!(prefill.model.model_type, "qwen2");
  assert_eq!(prefill.model.activation.as_deref(), Some("silu"));
  assert_eq!(prefill.model.norm_eps, Some(1e-6));
  assert_eq!(
    prefill.model.config_sources["dtype"],
    "declared:torch_dtype"
  );
  assert_eq!(prefill.model.config_sources["activation"], "default");
  assert_eq!(
    prefill.trace.export_strategy,
    ExportStrategy::ExportNonStrict
  );
  assert!(!prefill.has_dynamic_dims());
  assert!(prefill.layer_folding.folded);
  assert_eq!(prefill.layer_folding.original_num_layers, 4);
  assert_eq!(prefill.layer_folding.traced_num_layers, 1);
  assert!(prefill.summary.full_flops > prefill.summary.traced_flops);

  let q_proj = prefill
    .nodes
    .iter()
    .find(|n| n.label == "q_proj")
    .expect("q_proj node must exist");
  assert_eq!(q_proj.op, "nn.Linear");
  assert_eq!(q_proj.outputs[0].shape, vec![1, 16, 256]);
  assert_eq!(q_proj.flops, 2 * 16 * 256 * 256);

  let decode_opts = TraceOptions {
    mode: TraceMode::Decode,
    cache_len: 64,
    ..TraceOptions::default()
  };
  let decode = extract_from_config_json(config_json, Some("ffi/qwen2-mini"), &decode_opts)
    .expect("trace Qwen2 decode over PyO3");
  assert_eq!(decode.trace.mode, TraceMode::Decode);
  assert_eq!(decode.trace.seq_len, 1);
  assert_eq!(decode.trace.cache_len, 64);
  assert!(!decode.has_dynamic_dims());

  let past_k = decode
    .inputs
    .iter()
    .find(|t| t.name == "past_key_0")
    .expect("past_key_0 input");
  let present_k = decode
    .outputs
    .iter()
    .find(|t| t.name == "present_key_0")
    .expect("present_key_0 output");
  assert_eq!(past_k.shape, vec![1, 2, 64, 64]);
  assert_eq!(present_k.shape, vec![1, 2, 65, 64]);
}

#[test]
fn indexed_mla_cache_grows_by_one_per_sequence() {
  let config = r#"{
    "model_type": "deepseek_v32", "architectures": ["DeepseekV32ForCausalLM"],
    "vocab_size":64, "hidden_size":32, "num_attention_heads":4, "num_key_value_heads":4,
    "num_hidden_layers":2, "intermediate_size":64, "first_k_dense_replace":2,
    "kv_lora_rank":8, "q_lora_rank":16, "qk_nope_head_dim":4, "qk_rope_head_dim":4,
    "v_head_dim":8, "index_head_dim":8, "index_n_heads":2, "index_topk":3
  }"#;
  let opts = TraceOptions {
    mode: TraceMode::Decode,
    cache_len: 5,
    ..TraceOptions::default()
  };
  let ir = extract_from_config_json(config, Some("ffi/v32"), &opts).expect("indexed MLA decode");
  ir.validate_invariants().expect("valid indexed state");
  let cache = ir.summary.kv_cache.as_ref().expect("cache");
  assert_eq!(cache.per_layer_elems_per_token, [20, 20]);
  let mut wrong = ir.clone();
  let state = wrong
    .outputs
    .iter_mut()
    .find(|t| t.name == "present_indexer_0")
    .expect("indexer");
  assert_eq!(state.shape, [1, 6, 8]);
  state.shape[1] = 5;
  assert!(wrong.validate_invariants().is_err());
  let mut absent = ir;
  absent.inputs.retain(|t| t.name != "past_indexer_0");
  absent.outputs.retain(|t| t.name != "present_indexer_0");
  assert!(absent.validate_invariants().is_err());
}

#[test]
fn deepseek_v3_mla_decode_and_fp8_quantization_over_pyo3() {
  let config_json = r#"{
    "model_type": "deepseek_v3",
    "architectures": ["DeepseekV3ForCausalLM"],
    "hidden_size": 256,
    "intermediate_size": 512,
    "moe_intermediate_size": 128,
    "num_hidden_layers": 5,
    "first_k_dense_replace": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "kv_lora_rank": 64,
    "q_lora_rank": 96,
    "qk_rope_head_dim": 32,
    "v_head_dim": 64,
    "qk_nope_head_dim": 32,
    "n_routed_experts": 8,
    "n_group": 2,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "n_shared_experts": 1,
    "vocab_size": 1024,
    "torch_dtype": "bfloat16",
    "quantization_config": {
      "quant_method": "fp8",
      "fmt": "e4m3",
      "activation_scheme": "dynamic",
      "weight_block_size": [128, 128]
    }
  }"#;

  let opts = TraceOptions {
    mode: TraceMode::Decode,
    cache_len: 32,
    ..TraceOptions::default()
  };
  let ir = extract_from_config_json(config_json, Some("ffi/deepseek-v3-mini"), &opts)
    .expect("trace DeepSeek-V3 MLA decode over PyO3");
  let buffers = ir.summary.buffers.as_ref().expect("buffer counts");
  assert_eq!(buffers.persistent_elements, 3 * 8);
  assert_eq!(ir.trace.export_strategy, ExportStrategy::ExportNonStrict);
  assert!(!ir.has_dynamic_dims());
  assert_eq!(ir.layer_folding.traced_num_layers, 2);

  let quant = ir
    .model
    .quantization
    .as_ref()
    .expect("quantization metadata must be extracted");
  assert_eq!(quant.quant_method, "fp8");
  assert_eq!(quant.bits, Some(8));
  assert_eq!(quant.fmt.as_deref(), Some("e4m3"));
  assert_eq!(quant.weight_block_size, Some(vec![128, 128]));

  let est_bytes = ir
    .summary
    .estimated_quantized_param_bytes
    .expect("quantized byte estimate must be present");
  assert!(est_bytes > 0 && est_bytes < ir.summary.full_param_bytes);

  let past_latent = ir
    .inputs
    .iter()
    .find(|t| t.name == "past_kv_latent_0")
    .expect("past_kv_latent_0");
  let past_rope = ir
    .inputs
    .iter()
    .find(|t| t.name == "past_k_rope_0")
    .expect("past_k_rope_0");
  assert_eq!(past_latent.shape, vec![1, 1, 32, 64]);
  assert_eq!(past_rope.shape, vec![1, 1, 32, 32]);
  ir.validate_invariants().expect("valid MLA cache");
  let mut wrong = ir.clone();
  for input in &mut wrong.inputs {
    match input.name.as_str() {
      "past_kv_latent_0" => input.shape[3] = 32,
      "past_k_rope_0" => input.shape[3] = 64,
      _ => {}
    }
  }
  assert!(wrong.validate_invariants().is_err());
}

#[test]
fn qwen3_5_hybrid_linear_attention_decode_over_pyo3() {
  let config_json = r#"{
    "model_type": "qwen3_5_text",
    "architectures": ["Qwen3_5ForCausalLM"],
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "layer_types": [
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention"
    ],
    "vocab_size": 1024,
    "torch_dtype": "bfloat16"
  }"#;

  let opts = TraceOptions {
    mode: TraceMode::Decode,
    cache_len: 64,
    ..TraceOptions::default()
  };
  let ir = extract_from_config_json(config_json, Some("ffi/qwen35-mini"), &opts)
    .expect("trace Qwen3.5 hybrid decode over PyO3");
  assert_eq!(ir.trace.export_strategy, ExportStrategy::ExportNonStrict);
  assert!(!ir.has_dynamic_dims());
  assert_eq!(ir.layer_folding.traced_num_layers, 2);

  let repeat_counts: Vec<usize> = ir
    .layer_folding
    .mappings
    .iter()
    .map(|m| m.repeat_count)
    .collect();
  assert_eq!(repeat_counts, vec![6, 2]);

  let conv = ir
    .inputs
    .iter()
    .find(|t| t.name == "past_conv_0")
    .expect("past_conv_0");
  let rec = ir
    .inputs
    .iter()
    .find(|t| t.name == "past_recurrent_0")
    .expect("past_recurrent_0");
  let kv = ir
    .inputs
    .iter()
    .find(|t| t.name == "past_key_1")
    .expect("past_key_1");
  assert_eq!(conv.shape, vec![1, 256, 4]);
  assert_eq!(rec.shape, vec![1, 4, 32, 32]);
  assert_eq!(rec.dtype, "float32");
  assert_eq!(kv.shape, vec![1, 2, 64, 64]);
  ir.validate_invariants().expect("valid hybrid cache");
  for name in ["past_conv_0", "past_recurrent_0", "past_key_1"] {
    let mut wrong = ir.clone();
    let input = wrong.inputs.iter_mut().find(|t| t.name == name).unwrap();
    let last = input.shape.len() - 1;
    input.shape.swap(1, last);
    let error = wrong
      .validate_invariants()
      .expect_err("permuted cache axes");
    assert!(error.to_string().contains(name), "{error}");
  }
  let mut missing = ir.clone();
  missing.outputs.retain(|t| t.name != "present_recurrent_0");
  assert!(missing.validate_invariants().is_err());
}

#[test]
fn qwen2_5_vl_navit_vision_tower_over_pyo3() {
  let config_json = r#"{
    "model_type": "qwen2_5_vl",
    "torch_dtype": "bfloat16",
    "vision_config": {
      "depth": 8,
      "hidden_size": 256,
      "intermediate_size": 512,
      "num_heads": 4,
      "in_channels": 3,
      "patch_size": 14,
      "temporal_patch_size": 2,
      "spatial_merge_size": 2,
      "window_size": 112,
      "fullatt_block_indexes": [3, 7],
      "out_hidden_size": 512
    }
  }"#;

  let opts = TraceOptions {
    component: ComponentKind::Vision,
    ..TraceOptions::default()
  };
  let ir = extract_from_config_json(config_json, Some("ffi/qwen25vl-vision"), &opts)
    .expect("trace Qwen2.5-VL NaViT vision tower over PyO3");
  assert_eq!(ir.model.component, "vision");
  assert_eq!(ir.trace.export_strategy, ExportStrategy::ExportNonStrict);
  assert!(!ir.has_dynamic_dims());
  assert_eq!(ir.layer_folding.original_num_layers, 8);
  assert_eq!(ir.layer_folding.traced_num_layers, 2);
  assert_eq!(ir.inputs[0].shape, vec![256, 1176]);
  assert_eq!(ir.outputs[0].shape, vec![64, 512]);
  assert!(ir.nodes.iter().any(|n| n.op == "nn.Conv3d"));
}

#[test]
fn model_explorer_json_and_error_propagation_over_pyo3() {
  let valid_cfg = r#"{
    "model_type": "qwen2",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "torch_dtype": "bfloat16"
  }"#;
  let me = extract_model_explorer_from_config_json(
    valid_cfg,
    Some("ffi/qwen2-me"),
    &TraceOptions::default(),
  )
  .expect("extract Model Explorer JSON over PyO3");
  let graphs = me["graphs"].as_array().expect("graphs array");
  assert_eq!(graphs.len(), 1);
  let nodes = graphs[0]["nodes"].as_array().expect("nodes array");
  assert!(!nodes.is_empty());

  let bad_err = extract_from_config_json("{}", None, &TraceOptions::default())
    .expect_err("missing model_type must return TracerError::Python");
  assert!(matches!(bad_err, TracerError::Python(_)));
  assert!(bad_err.to_string().contains("model_type"));
}

#[test]
fn extract_graph_and_model_explorer_from_local_config_path() {
  let tmp_path = std::env::temp_dir().join(format!(
    "llm_dag_tracer_rs_test_{}.json",
    std::process::id()
  ));
  let cfg = r#"{
    "_name_or_path": "local/qwen2-path",
    "model_type": "qwen2",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "torch_dtype": "bfloat16"
  }"#;
  std::fs::write(&tmp_path, cfg).expect("write temp config.json");
  let path_str = tmp_path.to_str().expect("utf-8 temp path");

  let opts = TraceOptions::default();
  let ir = extract_graph(path_str, &opts).expect("extract_graph from local config path");
  assert_eq!(ir.model.model_type, "qwen2");
  assert!(!ir.has_dynamic_dims());

  let me = extract_model_explorer_json(path_str, &opts)
    .expect("extract_model_explorer_json from local config path");
  let _ = std::fs::remove_file(&tmp_path);
  assert_eq!(me["graphs"].as_array().map(Vec::len), Some(1));
}

#[test]
fn enriched_local_repo_dir_over_pyo3() {
  let repo_dir =
    std::env::temp_dir().join(format!("llm_dag_tracer_rs_enriched_{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&repo_dir);
  std::fs::create_dir_all(&repo_dir).expect("create temp repo dir");

  std::fs::write(
    repo_dir.join("config.json"),
    r#"{
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 512,
      "torch_dtype": "bfloat16"
    }"#,
  )
  .expect("write config.json");
  std::fs::write(
    repo_dir.join("generation_config.json"),
    r#"{"do_sample": true, "temperature": 0.6, "top_p": 0.95, "eos_token_id": [1, 2]}"#,
  )
  .expect("write generation_config.json");
  std::fs::write(
    repo_dir.join("tokenizer_config.json"),
    r#"{
      "tokenizer_class": "Qwen2TokenizerFast",
      "model_max_length": 1000000000000000019884624838656,
      "added_tokens_decoder": {
        "1": {"content": "<|im_start|>", "special": true},
        "2": {"content": "<|fim|>", "special": false}
      }
    }"#,
  )
  .expect("write tokenizer_config.json");
  std::fs::write(
    repo_dir.join("preprocessor_config.json"),
    r#"{"image_processor_type": "Qwen2VLImageProcessor", "min_pixels": 3136, "max_pixels": 12845056}"#,
  )
  .expect("write preprocessor_config.json");

  let header = br#"{"__metadata__":{"format":"pt"},"model.layers.0.self_attn.q_proj.weight":{"dtype":"F8_E4M3","shape":[128,128],"data_offsets":[0,16384]}}"#;
  let mut sf_bytes = (header.len() as u64).to_le_bytes().to_vec();
  sf_bytes.extend_from_slice(header);
  std::fs::write(repo_dir.join("model.safetensors"), sf_bytes).expect("write model.safetensors");

  let repo_str = repo_dir.to_str().expect("utf-8 repo dir");
  let ir = extract_graph(repo_str, &TraceOptions::default()).expect("trace enriched repo dir");
  let _ = std::fs::remove_dir_all(&repo_dir);

  assert_eq!(ir.summary.actual_checkpoint_bytes, Some(16384));
  let enr = ir.enrichment.as_ref().expect("enrichment must be present");
  assert_eq!(enr.repo_kind, RepoKind::Transformers);
  let sf = enr.safetensors.as_ref().expect("safetensors audit");
  assert_eq!(sf.total_bytes, 16384);
  assert_eq!(sf.matched_traced_weights, 1);
  let q_w = ir
    .weights
    .iter()
    .find(|w| w.fqn.ends_with("q_proj.weight"))
    .expect("q_proj weight");
  assert_eq!(q_w.checkpoint_dtype.as_deref(), Some("float8_e4m3fn"));
  assert_eq!(q_w.checkpoint_status, Some(CheckpointWeightStatus::Matched));

  let tok = enr.tokenizer.as_ref().expect("tokenizer info");
  assert_eq!(tok.model_max_length, None);
  assert_eq!(tok.added_tokens_count, 2);
  assert_eq!(tok.special_tokens_count, 1);
  let pre = enr.preprocessor.as_ref().expect("preprocessor info");
  assert_eq!(pre.min_pixels, Some(3136));
  let generation = enr.generation.as_ref().expect("generation info");
  assert_eq!(generation.eos_token_id, vec![1, 2]);
}

#[test]
fn peft_lora_adapter_repo_chaining_over_pyo3() {
  let root = std::env::temp_dir().join(format!("llm_dag_tracer_rs_lora_{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&root);
  let base_dir = root.join("base");
  let adapter_dir = root.join("adapter");
  std::fs::create_dir_all(&base_dir).expect("create base dir");
  std::fs::create_dir_all(&adapter_dir).expect("create adapter dir");

  std::fs::write(
    base_dir.join("config.json"),
    r#"{
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_hidden_layers": 4,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 512,
      "torch_dtype": "bfloat16"
    }"#,
  )
  .expect("write base config.json");
  std::fs::write(
    adapter_dir.join("adapter_config.json"),
    r#"{
      "peft_type": "LORA",
      "r": 8,
      "lora_alpha": 16,
      "target_modules": ["q_proj", "v_proj"]
    }"#,
  )
  .expect("write adapter_config.json");

  let opts = TraceOptions {
    base_model: Some(base_dir.to_string_lossy().into_owned()),
    ..TraceOptions::default()
  };
  let ir = extract_graph(adapter_dir.to_str().expect("utf-8 adapter path"), &opts)
    .expect("trace PEFT LoRA adapter repo over PyO3");
  let _ = std::fs::remove_dir_all(&root);

  let enr = ir.enrichment.as_ref().expect("enrichment present");
  assert_eq!(enr.repo_kind, RepoKind::PeftAdapter);
  let adapter = enr.adapter.as_ref().expect("adapter metadata present");
  assert_eq!(adapter.peft_type, "LORA");
  assert_eq!(adapter.r, Some(8));
  assert_eq!(adapter.matched_traced_nodes, 2);
  assert_eq!(adapter.matched_full_modules, 8);
  assert!(adapter.estimated_trainable_params > 0);
  let q_node = ir
    .nodes
    .iter()
    .find(|n| n.label == "q_proj")
    .expect("q_proj node");
  assert_eq!(q_node.attrs.get("lora_rank").map(String::as_str), Some("8"));
}

#[test]
fn whisper_audio_encoder_and_decoder_over_pyo3() {
  let config_json = r#"{
    "model_type": "whisper",
    "architectures": ["WhisperForConditionalGeneration"],
    "d_model": 64,
    "encoder_layers": 4,
    "decoder_layers": 6,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 8,
    "encoder_ffn_dim": 128,
    "decoder_ffn_dim": 192,
    "num_mel_bins": 80,
    "max_source_positions": 100,
    "vocab_size": 256,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "decoder_start_token_id": 1
  }"#;

  let enc_opts = TraceOptions {
    component: ComponentKind::Encoder,
    ..TraceOptions::default()
  };
  let enc = extract_from_config_json(config_json, Some("ffi/whisper-mini"), &enc_opts)
    .expect("trace Whisper encoder over PyO3");
  assert_eq!(enc.model.component, "encoder");
  assert_eq!(enc.layer_folding.original_num_layers, 4);
  assert_eq!(enc.layer_folding.traced_num_layers, 1);
  assert_eq!(enc.inputs[0].shape, vec![1, 80, 200]);
  assert!(!enc.has_dynamic_dims());
  assert!(enc.nodes.iter().any(|n| n.op == "nn.Conv1d"));

  let dec_opts = TraceOptions {
    component: ComponentKind::Decoder,
    ..TraceOptions::default()
  };
  let dec = extract_from_config_json(config_json, Some("ffi/whisper-mini"), &dec_opts)
    .expect("trace Whisper decoder over PyO3");
  assert_eq!(dec.model.component, "decoder");
  assert_eq!(dec.layer_folding.original_num_layers, 6);
  assert_eq!(dec.layer_folding.traced_num_layers, 1);
  assert_eq!(dec.model.num_attention_heads, Some(8));
  assert_eq!(dec.inputs[0].shape, vec![1, 16]);
  assert_eq!(dec.inputs[1].shape, vec![1, 100, 64]);
  assert_eq!(dec.outputs[0].shape, vec![1, 16, 256]);
  assert!(!dec.has_dynamic_dims());
}

#[test]
fn diffusers_flux_pipeline_and_multi_graph_collection_over_pyo3() {
  let root = std::env::temp_dir().join(format!("llm_dag_tracer_rs_flux_{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&root);
  std::fs::create_dir_all(root.join("transformer")).expect("create transformer dir");
  std::fs::create_dir_all(root.join("vae")).expect("create vae dir");

  std::fs::write(
    root.join("model_index.json"),
    r#"{
      "_class_name": "FluxPipeline",
      "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
      "transformer": ["diffusers", "FluxTransformer2DModel"],
      "vae": ["diffusers", "AutoencoderKL"]
    }"#,
  )
  .expect("write model_index.json");
  std::fs::write(
    root.join("transformer/config.json"),
    r#"{
      "patch_size": 1,
      "in_channels": 64,
      "out_channels": 64,
      "num_layers": 2,
      "num_single_layers": 3,
      "attention_head_dim": 16,
      "num_attention_heads": 4,
      "joint_attention_dim": 64,
      "pooled_projection_dim": 64,
      "guidance_embeds": true,
      "axes_dims_rope": [4, 6, 6]
    }"#,
  )
  .expect("write transformer config");
  std::fs::write(
    root.join("vae/config.json"),
    r#"{
      "in_channels": 3,
      "out_channels": 3,
      "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
      "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
      "block_out_channels": [16, 32],
      "layers_per_block": 1,
      "latent_channels": 4,
      "norm_num_groups": 8,
      "sample_size": 64
    }"#,
  )
  .expect("write vae config");

  let path_str = root.to_str().expect("utf-8 flux path");
  let opts = TraceOptions {
    component: ComponentKind::Transformer,
    seq_len: 8,
    height: Some(128),
    width: Some(128),
    ..TraceOptions::default()
  };
  let tx = extract_graph(path_str, &opts).expect("trace FluxTransformer2DModel over PyO3");
  assert_eq!(tx.model.component, "transformer");
  assert_eq!(tx.layer_folding.original_num_layers, 5);
  assert_eq!(tx.layer_folding.traced_num_layers, 2);
  assert_eq!(tx.inputs[0].shape, vec![1, 64, 64]);
  assert!(!tx.has_dynamic_dims());
  let enr = tx.enrichment.as_ref().expect("enrichment present");
  assert_eq!(enr.repo_kind, RepoKind::Diffusers);
  assert_eq!(enr.pipeline_class.as_deref(), Some("FluxPipeline"));

  let coll = extract_components_model_explorer_json(path_str, None, &opts)
    .expect("trace full Diffusers pipeline GraphCollection over PyO3");
  let _ = std::fs::remove_dir_all(&root);
  let graphs = coll["graphs"].as_array().expect("graphs array");
  assert_eq!(graphs.len(), 3);
}

#[test]
fn lerobot_act_policy_over_pyo3() {
  let root = std::env::temp_dir().join(format!("llm_dag_tracer_rs_lerobot_{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&root);
  std::fs::create_dir_all(&root).expect("create lerobot dir");

  std::fs::write(
    root.join("config.json"),
    r#"{
      "type": "act",
      "chunk_size": 10,
      "n_action_steps": 10,
      "n_obs_steps": 1,
      "vision_backbone": "resnet18",
      "pretrained_backbone_weights": null,
      "dim_model": 64,
      "n_heads": 4,
      "dim_feedforward": 128,
      "n_encoder_layers": 2,
      "n_decoder_layers": 2,
      "n_vae_encoder_layers": 1,
      "input_features": {
        "observation.images.top": {"type": "VISUAL", "shape": [3, 96, 96]},
        "observation.state": {"type": "STATE", "shape": [14]}
      },
      "output_features": {
        "action": {"type": "ACTION", "shape": [14]}
      }
    }"#,
  )
  .expect("write lerobot config.json");

  let ir = extract_graph(
    root.to_str().expect("utf-8 lerobot path"),
    &TraceOptions::default(),
  )
  .expect("trace LeRobot ACT policy over PyO3");
  let _ = std::fs::remove_dir_all(&root);

  assert_eq!(ir.model.model_type, "lerobot_act");
  assert_eq!(ir.model.component, "policy");
  assert_eq!(ir.inputs[0].shape, vec![1, 3, 96, 96]);
  assert_eq!(ir.outputs[0].shape, vec![1, 10, 14]);
  assert!(!ir.has_dynamic_dims());
  assert!(ir.summary.full_flops > 0);
  let enr = ir.enrichment.as_ref().expect("enrichment present");
  assert_eq!(enr.repo_kind, RepoKind::Lerobot);
  assert_eq!(enr.pipeline_class.as_deref(), Some("lerobot.act"));
}

#[test]
fn discover_components_and_extract_bundle_over_pyo3() {
  use llm_dag_tracer_rs::{
    BundleOptions, discover_components, extract_bundle_from_config_json, set_preferred_venv,
  };

  let missing_venv = std::env::temp_dir().join("llm_dag_tracer_missing_venv_probe_404");
  assert!(set_preferred_venv(&missing_venv).is_err());

  let root = std::env::temp_dir().join(format!("llm_dag_tracer_rs_bundle_{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&root);
  std::fs::create_dir_all(&root).expect("create bundle fixture dir");
  std::fs::write(
    root.join("model_index.json"),
    r#"{
      "_class_name": "FluxPipeline",
      "transformer": ["diffusers", "FluxTransformer2DModel"],
      "vae": ["diffusers", "AutoencoderKL"],
      "text_encoder": ["transformers", "CLIPTextModel"]
    }"#,
  )
  .expect("write model_index.json");

  let info = discover_components(root.to_str().expect("utf-8 root"), None, false, true)
    .expect("discover diffusers components over PyO3");
  let _ = std::fs::remove_dir_all(&root);
  assert_eq!(info.repo_kind, RepoKind::Diffusers);
  assert_eq!(info.pipeline_class.as_deref(), Some("FluxPipeline"));
  assert_eq!(
    info.components,
    vec!["text_encoder", "transformer", "vae_encoder", "vae_decoder"]
  );

  assert!(info.warnings.is_empty());
  std::fs::create_dir_all(&root).expect("create VLA fixture dir");
  std::fs::write(
    root.join("config.json"),
    r#"{"model_type":"custom_vla","text_config":{"model_type":"qwen2"},"vision_config":{}}"#,
  )
  .expect("write VLA fixture");
  let info = discover_components(root.to_str().expect("utf-8 root"), None, false, true)
    .expect("discover partial VLA components");
  let _ = std::fs::remove_dir_all(&root);
  assert_eq!(info.components, vec!["text"]);
  assert!(info.warnings.iter().any(|w| w.contains("vision_config")));

  let qwen_cfg = r#"{
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "torch_dtype": "bfloat16"
  }"#;
  let opts = BundleOptions {
    modes: vec![TraceMode::Prefill, TraceMode::Decode],
    component: "text".to_owned(),
    trace: TraceOptions {
      seq_len: 8,
      cache_len: 16,
      ..TraceOptions::default()
    },
    model_id: Some("ffi/qwen-bundle".to_owned()),
    include_ir: true,
    include_model_explorer: true,
    include_node_data: true,
    compact: true,
    redirect_stdout_to_stderr: true,
  };
  let bundle = extract_bundle_from_config_json(qwen_cfg, &opts).expect("extract bundle over PyO3");
  assert_eq!(bundle.irs.len(), 2);
  assert_eq!(bundle.irs_json.len(), 2);
  assert_eq!(bundle.irs[0].trace.mode, TraceMode::Prefill);
  assert_eq!(bundle.irs[1].trace.mode, TraceMode::Decode);
  assert_eq!(bundle.irs[0].model.model_id, "ffi/qwen-bundle");
  let me_val: serde_json::Value =
    serde_json::from_str(bundle.model_explorer_json.as_deref().expect("me json")).expect("json");
  assert_eq!(me_val["graphs"].as_array().expect("graphs").len(), 2);
  assert!(bundle.node_data_flops_json.is_some());
  assert!(bundle.node_data_activation_bytes_json.is_some());
}

#[test]
fn list_and_extract_builtin_architecture_over_pyo3() {
  use llm_dag_tracer_rs::{BundleOptions, extract_bundle_from_arch, list_builtin_architectures};

  let archs =
    list_builtin_architectures("causal-lm", true).expect("list causal-lm architectures over PyO3");
  assert!(archs.len() >= 200);
  assert!(
    archs
      .iter()
      .any(|a| a.model_type == "llama" && a.class_name == "LlamaForCausalLM")
  );

  let opts = BundleOptions {
    modes: vec![TraceMode::Prefill],
    trace: TraceOptions {
      granularity: Granularity::Aten,
      seq_len: 8,
      ..TraceOptions::default()
    },
    include_model_explorer: false,
    compact: true,
    redirect_stdout_to_stderr: true,
    ..BundleOptions::default()
  };
  let bundle =
    extract_bundle_from_arch("LlamaForCausalLM", &opts).expect("extract LlamaForCausalLM arch");
  assert_eq!(bundle.irs.len(), 1);
  let ir = &bundle.irs[0];
  assert_eq!(ir.model.model_type, "llama");
  assert_eq!(ir.trace.granularity, Granularity::Aten);
  assert!(!ir.has_dynamic_dims());
  assert!(ir.layer_folding.folded);
  assert!(!ir.summary.op_counts.contains_key("nn.Linear"));
}
