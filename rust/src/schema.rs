//! Strongly-typed pure-Rust representation of `llm-dag-tracer` `GraphIR` (schema v1).
//!
//! Every struct enforces `#[serde(deny_unknown_fields)]` so any unannounced field
//! addition or rename on the Python side surfaces immediately as a contract error.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::TracerError;

/// Current `GraphIR` JSON contract version produced by `llm_dag_tracer`.
pub const SCHEMA_VERSION: u32 = 1;

/// Semantic role of a tensor at an operator input or output port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorRole {
  Activation,
  Weight,
  Buffer,
  Constant,
}

/// Storage category of a lifted parameter, buffer, or constant tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightKind {
  Param,
  Buffer,
  Constant,
}

/// Kind of node in the traced computation DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
  Input,
  Op,
  Output,
}

/// Operator collapse granularity used during FX extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Granularity {
  Module,
  Aten,
}

impl Granularity {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Module => "module",
      Self::Aten => "aten",
    }
  }
}

/// Inference phase traced by `llm_dag_tracer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceMode {
  Prefill,
  Decode,
}

impl TraceMode {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Prefill => "prefill",
      Self::Decode => "decode",
    }
  }
}

/// Sub-model component selector for multimodal and Diffusers checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentKind {
  Text,
  Vision,
  Audio,
  Encoder,
  Decoder,
  TextEncoder,
  TextEncoder2,
  TextEncoder3,
  AudioEncoder,
  AudioDecoder,
  Transformer,
  Unet,
  Vae,
  VaeEncoder,
  VaeDecoder,
  Controlnet,
  ProjectionModel,
  ActionExpert,
  Auto,
}

impl ComponentKind {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Text => "text",
      Self::Vision => "vision",
      Self::Audio => "audio",
      Self::Encoder => "encoder",
      Self::Decoder => "decoder",
      Self::TextEncoder => "text_encoder",
      Self::TextEncoder2 => "text_encoder_2",
      Self::TextEncoder3 => "text_encoder_3",
      Self::AudioEncoder => "audio_encoder",
      Self::AudioDecoder => "audio_decoder",
      Self::Transformer => "transformer",
      Self::Unet => "unet",
      Self::Vae => "vae",
      Self::VaeEncoder => "vae_encoder",
      Self::VaeDecoder => "vae_decoder",
      Self::Controlnet => "controlnet",
      Self::ProjectionModel => "projection_model",
      Self::ActionExpert => "action_expert",
      Self::Auto => "auto",
    }
  }
}

/// Export strategy used by PyTorch FX capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportStrategy {
  ExportNonStrict,
  ExportStrict,
  DraftExport,
}

impl ExportStrategy {
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::ExportNonStrict => "export_non_strict",
      Self::ExportStrict => "export_strict",
      Self::DraftExport => "draft_export",
    }
  }
}

/// High-level classification of a Hugging Face repository or local model directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepoKind {
  Transformers,
  PeftAdapter,
  Diffusers,
  Lerobot,
  Gguf,
  Unknown,
}

impl RepoKind {
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::Transformers => "transformers",
      Self::PeftAdapter => "peft_adapter",
      Self::Diffusers => "diffusers",
      Self::Lerobot => "lerobot",
      Self::Gguf => "gguf",
      Self::Unknown => "unknown",
    }
  }
}

/// Cross-check status of a traced weight tensor against safetensors checkpoint headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointWeightStatus {
  Matched,
  FusedOrPacked,
  Tied,
  Missing,
  ShapeMismatch,
}

/// Kind of per-token or fixed-size state cache present in a decode-mode graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheKind {
  StandardKv,
  MlaCompressed,
  LinearState,
  Hybrid,
}

impl KvCacheKind {
  pub fn as_str(self) -> &'static str {
    match self {
      Self::StandardKv => "standard_kv",
      Self::MlaCompressed => "mla_compressed",
      Self::LinearState => "linear_state",
      Self::Hybrid => "hybrid",
    }
  }
}

fn default_tensor_role() -> TensorRole {
  TensorRole::Activation
}

fn default_component() -> String {
  "text".to_owned()
}

fn default_dtype() -> String {
  "bfloat16".to_owned()
}

fn default_trace_mode() -> TraceMode {
  TraceMode::Prefill
}

fn default_granularity() -> Granularity {
  Granularity::Module
}

fn default_batch_size() -> usize {
  1
}

fn default_seq_len() -> usize {
  16
}

fn default_fold_layers() -> bool {
  true
}

fn default_export_strategy() -> ExportStrategy {
  ExportStrategy::ExportNonStrict
}

fn default_schema_version() -> u32 {
  SCHEMA_VERSION
}

/// Exact tensor specification for an operator input/output or graph boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSpec {
  pub name: String,
  pub shape: Vec<i64>,
  pub dtype: String,
  #[serde(default = "default_tensor_role")]
  pub role: TensorRole,
  #[serde(default)]
  pub weight_id: Option<String>,
  #[serde(default)]
  pub source_node_id: Option<String>,
  #[serde(default)]
  pub source_output_index: Option<usize>,
}

/// Parameter, buffer, or constant tensor referenced by the traced graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightSpec {
  pub id: String,
  pub fqn: String,
  pub kind: WeightKind,
  pub shape: Vec<i64>,
  pub dtype: String,
  pub numel: u64,
  pub bytes: u64,
  #[serde(default)]
  pub checkpoint_dtype: Option<String>,
  #[serde(default)]
  pub checkpoint_shape: Option<Vec<i64>>,
  #[serde(default)]
  pub checkpoint_bytes: Option<u64>,
  #[serde(default)]
  pub checkpoint_status: Option<CheckpointWeightStatus>,
  #[serde(default)]
  pub tied_aliases: Option<Vec<String>>,
}

/// Single node in the DAG (graph input, operator/collapsed leaf module, or output).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpNode {
  pub id: String,
  pub kind: NodeKind,
  pub op: String,
  pub label: String,
  #[serde(default)]
  pub namespace: String,
  #[serde(default)]
  pub module_class: Option<String>,
  #[serde(default)]
  pub fx_name: String,
  #[serde(default)]
  pub source_file: String,
  #[serde(default)]
  pub source_line: u32,
  #[serde(default)]
  pub inputs: Vec<TensorSpec>,
  #[serde(default)]
  pub outputs: Vec<TensorSpec>,
  #[serde(default)]
  pub attrs: BTreeMap<String, String>,
  #[serde(default)]
  pub flops: u64,
  #[serde(default)]
  pub activation_bytes: u64,
  #[serde(default)]
  pub repeat_count: Option<usize>,
}

/// Directed dataflow edge connecting a producer output port to a consumer input port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edge {
  pub src_node: String,
  pub src_port: usize,
  pub dst_node: String,
  pub dst_port: usize,
  pub shape: Vec<i64>,
  pub dtype: String,
  #[serde(default)]
  pub name: String,
}

/// Maps a single traced representative layer back to all matching layers in the full model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerGroupMapping {
  pub traced_layer_idx: usize,
  pub archetype: String,
  pub original_layer_indices: Vec<usize>,
  pub repeat_count: usize,
}

impl LayerGroupMapping {
  pub(crate) fn stack_and_kind(&self) -> (&str, &str) {
    let (prefix, kind) = self
      .archetype
      .split_once('|')
      .unwrap_or((&self.archetype, ""));
    if !kind.is_empty()
      && crate::FOLDABLE_LAYER_TOKENS.contains(&prefix.rsplit('/').next().unwrap_or_default())
    {
      (prefix, kind)
    } else {
      ("", prefix)
    }
  }
}

/// Describes whether repeated Transformer layers were folded during tracing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerFoldingInfo {
  pub folded: bool,
  pub original_num_layers: usize,
  pub traced_num_layers: usize,
  #[serde(default)]
  pub mappings: Vec<LayerGroupMapping>,
}

/// Structured summary of Hugging Face `quantization_config`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantizationInfo {
  pub quant_method: String,
  #[serde(default)]
  pub bits: Option<u32>,
  #[serde(default)]
  pub fmt: Option<String>,
  #[serde(default)]
  pub activation_scheme: Option<String>,
  #[serde(default)]
  pub group_size: Option<i64>,
  #[serde(default)]
  pub weight_block_size: Option<Vec<i64>>,
  #[serde(default)]
  pub modules_to_not_convert: Vec<String>,
  #[serde(default)]
  pub raw: BTreeMap<String, serde_json::Value>,
}

/// Architecture summary extracted from Hugging Face `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelMetadata {
  pub model_id: String,
  pub model_type: String,
  #[serde(default)]
  pub architectures: Vec<String>,
  #[serde(default = "default_component")]
  pub component: String,
  #[serde(default = "default_dtype")]
  pub dtype: String,
  #[serde(default)]
  pub vocab_size: Option<usize>,
  #[serde(default)]
  pub hidden_size: Option<usize>,
  #[serde(default)]
  pub num_hidden_layers: Option<usize>,
  #[serde(default)]
  pub num_attention_heads: Option<usize>,
  #[serde(default)]
  pub num_key_value_heads: Option<usize>,
  #[serde(default)]
  pub head_dim: Option<usize>,
  #[serde(default)]
  pub intermediate_size: Option<usize>,
  #[serde(default)]
  pub num_experts: Option<usize>,
  #[serde(default)]
  pub num_experts_per_tok: Option<usize>,
  #[serde(default)]
  pub max_position_embeddings: Option<usize>,
  #[serde(default)]
  pub rope_theta: Option<f64>,
  #[serde(default)]
  pub rope_scaling: Option<BTreeMap<String, serde_json::Value>>,
  #[serde(default)]
  pub resolved_class: Option<String>,
  #[serde(default)]
  pub config_sha256: Option<String>,
  #[serde(default)]
  pub source_revision: Option<String>,
  #[serde(default)]
  pub activation: Option<String>,
  #[serde(default)]
  pub norm_eps: Option<f64>,
  #[serde(default)]
  pub config_sources: BTreeMap<String, String>,
  #[serde(default)]
  pub layer_types: Vec<String>,
  #[serde(default)]
  pub quantization: Option<QuantizationInfo>,
}

/// Exact tracing parameters and strategy used to capture the DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceConfig {
  #[serde(default = "default_trace_mode")]
  pub mode: TraceMode,
  #[serde(default = "default_granularity")]
  pub granularity: Granularity,
  #[serde(default = "default_batch_size")]
  pub batch_size: usize,
  #[serde(default = "default_seq_len")]
  pub seq_len: usize,
  #[serde(default)]
  pub cache_len: usize,
  #[serde(default = "default_fold_layers")]
  pub fold_layers: bool,
  #[serde(default = "default_export_strategy")]
  pub export_strategy: ExportStrategy,
  #[serde(default)]
  pub tracer_version: Option<String>,
  #[serde(default)]
  pub torch_version: Option<String>,
  #[serde(default)]
  pub transformers_version: Option<String>,
  #[serde(default)]
  pub warnings: Vec<String>,
}

/// Exact tensor, element, and byte totals grouped by safetensors storage dtype.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafetensorsDtypeStat {
  pub dtype: String,
  pub tensor_count: usize,
  pub param_count: u64,
  pub bytes: u64,
}

/// Per-extra-layer tensor, parameter, byte, and dtype totals for non-auxiliary weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtraLayerStat {
  pub layer_index: usize,
  pub prefix: String,
  pub tensor_count: usize,
  #[serde(default)]
  pub non_aux_param_count: u64,
  #[serde(default)]
  pub bytes: u64,
  #[serde(default)]
  pub dtype_breakdown: Vec<SafetensorsDtypeStat>,
}

/// Checkpoint evidence across original layer positions, including folded repeats.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightCoverage {
  pub expected: usize,
  pub verified: usize,
  pub verified_params: u64,
  pub index_only: usize,
  pub unverified_layout: usize,
  pub missing: Vec<String>,
  pub shape_mismatches: Vec<String>,
}

/// Zero-weight safetensors header audit cross-checked against traced GraphIR weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SafetensorsAudit {
  pub sharded: bool,
  pub num_shards: usize,
  pub parsed_shards: usize,
  pub all_shards_parsed: bool,
  pub total_tensors: usize,
  pub total_params: u64,
  pub total_bytes: u64,
  #[serde(default)]
  pub index_total_size: Option<u64>,
  #[serde(default)]
  pub index_size_mismatch_ratio: Option<f64>,
  #[serde(default)]
  pub dtype_breakdown: Vec<SafetensorsDtypeStat>,
  #[serde(default)]
  pub matched_traced_weights: usize,
  #[serde(default)]
  pub fused_or_packed_traced_weights: usize,
  #[serde(default)]
  pub tied_traced_weights: usize,
  #[serde(default)]
  pub missing_traced_weights: Vec<String>,
  #[serde(default)]
  pub coverage: Option<WeightCoverage>,
  #[serde(default)]
  pub header_sha256: Option<String>,
  #[serde(default)]
  pub quant_aux_tensor_count: usize,
  #[serde(default)]
  pub quant_aux_elements: Option<u64>,
  #[serde(default)]
  pub quant_aux_bytes: Option<u64>,
  #[serde(default)]
  pub extra_layer_indices: Vec<usize>,
  #[serde(default)]
  pub extra_layer_stats: Vec<ExtraLayerStat>,
  #[serde(default)]
  pub extra_key_prefixes: BTreeMap<String, usize>,
  #[serde(default)]
  pub sample_extra_keys: Vec<String>,
  #[serde(default)]
  pub checkpoint_prefix: String,
  #[serde(default)]
  pub lm_head_tied: Option<bool>,
  #[serde(default)]
  pub format_metadata: BTreeMap<String, String>,
}

/// Summary of vision/audio/video preprocessing metadata from `preprocessor_config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreprocessorInfo {
  pub source_file: String,
  #[serde(default)]
  pub processor_class: Option<String>,
  #[serde(default)]
  pub image_processor_type: Option<String>,
  #[serde(default)]
  pub feature_extractor_type: Option<String>,
  #[serde(default)]
  pub size: BTreeMap<String, u64>,
  #[serde(default)]
  pub min_pixels: Option<u64>,
  #[serde(default)]
  pub max_pixels: Option<u64>,
  #[serde(default)]
  pub patch_size: Option<u64>,
  #[serde(default)]
  pub temporal_patch_size: Option<u64>,
  #[serde(default)]
  pub merge_size: Option<u64>,
  #[serde(default)]
  pub do_normalize: Option<bool>,
  #[serde(default)]
  pub image_mean: Vec<f64>,
  #[serde(default)]
  pub image_std: Vec<f64>,
  #[serde(default)]
  pub sampling_rate: Option<u64>,
  #[serde(default)]
  pub feature_size: Option<u64>,
}

/// Default decoding and sampling parameters from `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationInfo {
  #[serde(default)]
  pub do_sample: Option<bool>,
  #[serde(default)]
  pub temperature: Option<f64>,
  #[serde(default)]
  pub top_p: Option<f64>,
  #[serde(default)]
  pub top_k: Option<i64>,
  #[serde(default)]
  pub repetition_penalty: Option<f64>,
  #[serde(default)]
  pub max_new_tokens: Option<u64>,
  #[serde(default)]
  pub max_length: Option<u64>,
  #[serde(default)]
  pub bos_token_id: Vec<i64>,
  #[serde(default)]
  pub eos_token_id: Vec<i64>,
  #[serde(default)]
  pub pad_token_id: Option<i64>,
}

/// Lightweight tokenizer summary from `tokenizer_config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizerInfo {
  #[serde(default)]
  pub tokenizer_class: Option<String>,
  #[serde(default)]
  pub model_max_length: Option<u64>,
  #[serde(default)]
  pub bos_token: Option<String>,
  #[serde(default)]
  pub eos_token: Option<String>,
  #[serde(default)]
  pub pad_token: Option<String>,
  #[serde(default)]
  pub unk_token: Option<String>,
  #[serde(default)]
  pub added_tokens_count: usize,
  #[serde(default)]
  pub special_tokens_count: usize,
  #[serde(default)]
  pub special_tokens: Vec<String>,
  #[serde(default)]
  pub has_chat_template: bool,
}

/// PEFT adapter metadata parsed from `adapter_config.json` (LoRA / DoRA / etc.).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterInfo {
  pub peft_type: String,
  #[serde(default)]
  pub base_model_name_or_path: Option<String>,
  #[serde(default)]
  pub task_type: Option<String>,
  #[serde(default)]
  pub r: Option<u64>,
  #[serde(default)]
  pub lora_alpha: Option<f64>,
  #[serde(default)]
  pub lora_dropout: Option<f64>,
  #[serde(default)]
  pub bias: Option<String>,
  #[serde(default)]
  pub use_rslora: bool,
  #[serde(default)]
  pub use_dora: bool,
  #[serde(default)]
  pub target_modules: Vec<String>,
  #[serde(default)]
  pub exclude_modules: Vec<String>,
  #[serde(default)]
  pub modules_to_save: Vec<String>,
  #[serde(default)]
  pub rank_pattern: BTreeMap<String, u64>,
  #[serde(default)]
  pub alpha_pattern: BTreeMap<String, f64>,
  #[serde(default)]
  pub matched_traced_nodes: usize,
  #[serde(default)]
  pub matched_full_modules: usize,
  #[serde(default)]
  pub estimated_trainable_params: u64,
  #[serde(default)]
  pub estimated_trainable_bytes: u64,
  #[serde(default)]
  pub adapter_safetensors_bytes: Option<u64>,
  #[serde(default)]
  pub adapter_safetensors_tensors: Option<usize>,
}

/// Auxiliary repository metadata collected without downloading weight payloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoEnrichment {
  pub repo_kind: RepoKind,
  pub source: String,
  #[serde(default)]
  pub files_loaded: Vec<String>,
  #[serde(default)]
  pub pipeline_class: Option<String>,
  #[serde(default)]
  pub diffusers_components: BTreeMap<String, String>,
  #[serde(default)]
  pub safetensors: Option<SafetensorsAudit>,
  #[serde(default)]
  pub preprocessor: Option<PreprocessorInfo>,
  #[serde(default)]
  pub video_preprocessor: Option<PreprocessorInfo>,
  #[serde(default)]
  pub generation: Option<GenerationInfo>,
  #[serde(default)]
  pub tokenizer: Option<TokenizerInfo>,
  #[serde(default)]
  pub adapter: Option<AdapterInfo>,
}

/// Exact functional breakdown of `full_param_count` (`total() == full_param_count`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParamBreakdown {
  #[serde(default)]
  pub embedding: u64,
  #[serde(default)]
  pub attention_or_ssm: u64,
  #[serde(default)]
  pub dense_ffn: u64,
  #[serde(default)]
  pub moe_routed: u64,
  #[serde(default)]
  pub moe_shared: u64,
  #[serde(default)]
  pub router: u64,
  #[serde(default)]
  pub norm: u64,
  #[serde(default)]
  pub output_head: u64,
  #[serde(default)]
  pub other: u64,
}

impl ParamBreakdown {
  /// Returns the exact sum across all functional parameter buckets (saturating on overflow).
  pub fn total(&self) -> u64 {
    self
      .embedding
      .saturating_add(self.attention_or_ssm)
      .saturating_add(self.dense_ffn)
      .saturating_add(self.moe_routed)
      .saturating_add(self.moe_shared)
      .saturating_add(self.router)
      .saturating_add(self.norm)
      .saturating_add(self.output_head)
      .saturating_add(self.other)
  }
}

/// Per-sequence (`batch_size=1`) decode cache geometry derived from traced `past_*` inputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KvCacheSummary {
  pub cache_kind: KvCacheKind,
  #[serde(default)]
  pub total_elems_per_token: u64,
  #[serde(default)]
  pub total_bytes_per_token: u64,
  #[serde(default)]
  pub per_layer_elems_per_token: Vec<u64>,
  #[serde(default)]
  pub fixed_state_bytes: u64,
}

/// Registered buffers in the same full component scope as the parameter counts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferStats {
  pub persistent_elements: u64,
  pub persistent_bytes: u64,
  pub non_persistent_elements: u64,
  pub non_persistent_bytes: u64,
}

/// Unique full parent parameters for a supported encoder-decoder model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seq2SeqParams {
  pub encoder: u64,
  pub decoder: u64,
  pub shared: u64,
  pub shared_names: Vec<String>,
  pub parent_only: u64,
  pub unique: u64,
}

/// Aggregate graph, parameter, and operator statistics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphSummary {
  pub num_nodes: usize,
  pub num_ops: usize,
  pub num_edges: usize,
  pub traced_param_count: u64,
  pub traced_param_bytes: u64,
  pub full_param_count: u64,
  pub full_param_bytes: u64,
  #[serde(default)]
  pub active_param_count_excl_embedding: Option<u64>,
  #[serde(default)]
  pub active_param_count_incl_embedding: Option<u64>,
  #[serde(default)]
  pub sparse_ple_params: Option<u64>,
  #[serde(default)]
  pub param_breakdown: Option<ParamBreakdown>,
  #[serde(default)]
  pub buffers: Option<BufferStats>,
  #[serde(default)]
  pub seq2seq_params: Option<Seq2SeqParams>,
  #[serde(default)]
  pub kv_cache: Option<KvCacheSummary>,
  #[serde(default)]
  pub estimated_quantized_param_bytes: Option<u64>,
  #[serde(default)]
  pub actual_checkpoint_bytes: Option<u64>,
  #[serde(default)]
  pub traced_flops: u64,
  #[serde(default)]
  pub full_flops: u64,
  #[serde(default)]
  pub traced_activation_bytes: u64,
  #[serde(default)]
  pub full_activation_bytes: u64,
  #[serde(default)]
  pub op_counts: BTreeMap<String, usize>,
}

/// Top-level architecture DAG and shape IR produced by `llm-dag-tracer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphIr {
  #[serde(default = "default_schema_version")]
  pub schema_version: u32,
  pub model: ModelMetadata,
  pub trace: TraceConfig,
  pub layer_folding: LayerFoldingInfo,
  pub summary: GraphSummary,
  #[serde(default)]
  pub enrichment: Option<RepoEnrichment>,
  #[serde(default)]
  pub inputs: Vec<TensorSpec>,
  #[serde(default)]
  pub outputs: Vec<TensorSpec>,
  #[serde(default)]
  pub weights: Vec<WeightSpec>,
  #[serde(default)]
  pub nodes: Vec<OpNode>,
  #[serde(default)]
  pub edges: Vec<Edge>,
}

impl GraphIr {
  /// Reports header coverage for this component independently of graph validity.
  pub fn weight_coverage_status(&self) -> &'static str {
    let Some(sf) = self
      .enrichment
      .as_ref()
      .and_then(|e| e.safetensors.as_ref())
    else {
      return "absent";
    };
    let Some(c) = &sf.coverage else {
      return "legacy";
    };
    if !c.shape_mismatches.is_empty() {
      return "shape_mismatch";
    }
    if !c.missing.is_empty() || !sf.missing_traced_weights.is_empty() {
      return "missing";
    }
    if c.index_only != 0 {
      return "index_only";
    }
    if !sf.all_shards_parsed || sf.parsed_shards != sf.num_shards || sf.num_shards == 0 {
      return "incomplete_shards";
    }
    if c.unverified_layout != 0 {
      return "unverified_layout";
    }
    let mut params = self
      .weights
      .iter()
      .filter(|w| w.kind == WeightKind::Param)
      .peekable();
    if c.expected == 0
      || c.expected != c.verified
      || c.verified_params != self.summary.full_param_count
      || c.verified_params > sf.total_params
      || params.peek().is_none()
      || !params.all(|w| {
        w.checkpoint_shape.as_ref() == Some(&w.shape)
          && match w.checkpoint_status {
            Some(CheckpointWeightStatus::Matched) => true,
            Some(CheckpointWeightStatus::Tied) => {
              w.tied_aliases.as_ref().is_some_and(|a| !a.is_empty())
            }
            _ => false,
          }
      })
    {
      return "incomplete_scope";
    }
    "complete"
  }

  /// Deserializes a `GraphIR` JSON string and verifies `schema_version == SCHEMA_VERSION`.
  pub fn from_json_str(json: &str) -> Result<Self, TracerError> {
    let ir: Self = serde_json::from_str(json)?;
    if ir.schema_version != SCHEMA_VERSION {
      return Err(TracerError::UnsupportedSchemaVersion {
        expected: SCHEMA_VERSION,
        found: ir.schema_version,
      });
    }
    Ok(ir)
  }

  /// Serializes this `GraphIr` back to compact JSON.
  pub fn to_json_string(&self) -> Result<String, TracerError> {
    Ok(serde_json::to_string(self)?)
  }

  fn indexer_group_size(&self, suffix: &str) -> Result<usize, TracerError> {
    if self.model.model_type == "deepseek_v32" {
      return Ok(1);
    }
    let name = format!("past_compression_tail_{suffix}");
    if self.model.model_type == "qwen4_moe_text"
      && let Some(tail) = self.inputs.iter().find(|t| t.name == name)
      && let [batch, group, dim] = tail.shape.as_slice()
      && usize::try_from(*batch) == Ok(self.trace.batch_size)
      && *dim > 0
      && let Ok(group) = usize::try_from(*group)
      && group > 0
    {
      return Ok(group);
    }
    Err(TracerError::IntegrityViolation(format!(
      "invalid or missing {name}"
    )))
  }

  fn validate_decode_states(&self) -> Result<(), TracerError> {
    let mut present = HashMap::new();
    for output in &self.outputs {
      if let Some(slot) = output.name.strip_prefix("present_")
        && present.insert(slot, output).is_some()
      {
        return Err(TracerError::IntegrityViolation(format!(
          "duplicate {}",
          output.name
        )));
      }
    }
    if self.model.model_type == "deepseek_v32" {
      for i in 0..self.layer_folding.traced_num_layers {
        if !present.contains_key(format!("indexer_{i}").as_str()) {
          return Err(TracerError::IntegrityViolation(format!(
            "missing present_indexer_{i}"
          )));
        }
      }
    }
    if self.model.model_type == "qwen4_moe_text" {
      for (i, kind) in self.model.layer_types.iter().enumerate() {
        if kind != "indexed_attention" {
          continue;
        }
        let owner = self
          .layer_folding
          .mappings
          .iter()
          .find(|m| m.original_layer_indices.contains(&i))
          .map_or(i, |m| m.traced_layer_idx);
        for role in ["indexer", "compression_tail", "key", "value"] {
          let name = format!("{role}_{owner}");
          if !present.contains_key(name.as_str()) {
            return Err(TracerError::IntegrityViolation(format!(
              "missing present_{name}"
            )));
          }
        }
      }
    }
    // Older input-only graphs have no present states to compare.
    if present.is_empty() {
      return Ok(());
    }
    for input in &self.inputs {
      let Some(slot) = input.name.strip_prefix("past_") else {
        continue;
      };
      let fixed = slot.starts_with("conv_")
        || slot.starts_with("recurrent_")
        || (self.model.model_type == "qwen4_moe_text" && slot.starts_with("compression_tail_"));
      let mla = slot.starts_with("kv_latent_") || slot.starts_with("k_rope_");
      let indexer = slot.starts_with("indexer_");
      if !fixed && !mla && !indexer && !slot.starts_with("key_") && !slot.starts_with("value_") {
        continue;
      }
      let output = present.remove(slot).ok_or_else(|| {
        TracerError::IntegrityViolation(format!("missing present state for {}", input.name))
      })?;
      // A sliding window can saturate. Only the token axis may change.
      let axes_match = if fixed {
        input.shape == output.shape
      } else if let Some(suffix) = slot.strip_prefix("indexer_") {
        let group = self.indexer_group_size(suffix)?;
        matches!((input.shape.as_slice(), output.shape.as_slice()),
            ([b, t, w], [ob, ot, ow]) if b == ob && w == ow && *w > 0
              && usize::try_from(*b) == Ok(self.trace.batch_size)
              && usize::try_from(*t) == Ok(self.trace.cache_len.div_ceil(group))
              && (self.trace.cache_len / group).checked_add(1).is_some_and(|n| usize::try_from(*ot) == Ok(n)))
      } else {
        matches!((input.shape.as_slice(), output.shape.as_slice()),
          ([b, h, t, w], [ob, oh, ot, ow]) if b == ob && h == oh && w == ow
            && (!mla || (*h == 1 && t.checked_add(1) == Some(*ot))))
      };
      if !axes_match || input.dtype != output.dtype {
        return Err(TracerError::IntegrityViolation(format!(
          "cache state mismatch between {} and {}",
          input.name, output.name
        )));
      }
    }
    if let Some(slot) = present.keys().min() {
      return Err(TracerError::IntegrityViolation(format!(
        "missing past_{slot}"
      )));
    }
    Ok(())
  }

  /// Verifies structural DAG, port, tensor-shape, weight-reference, and summary invariants.
  pub fn validate_invariants(&self) -> Result<(), TracerError> {
    if self.schema_version != SCHEMA_VERSION {
      return Err(TracerError::UnsupportedSchemaVersion {
        expected: SCHEMA_VERSION,
        found: self.schema_version,
      });
    }

    let mut node_idx_by_id: HashMap<&str, usize> = HashMap::with_capacity(self.nodes.len());
    let mut op_count = 0usize;
    let mut computed_op_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut traced_flops_sum = 0u64;
    let mut scaled_flops_sum = 0u64;
    let mut traced_act_bytes_sum = 0u64;
    let mut scaled_act_bytes_sum = 0u64;
    let mut all_ops_have_repeat = false;

    for (idx, node) in self.nodes.iter().enumerate() {
      if node_idx_by_id.insert(node.id.as_str(), idx).is_some() {
        return Err(TracerError::IntegrityViolation(format!(
          "duplicate node id '{}'",
          node.id
        )));
      }
      if node.kind == NodeKind::Op {
        if op_count == 0 {
          all_ops_have_repeat = true;
        }
        op_count += 1;
        *computed_op_counts.entry(node.op.as_str()).or_insert(0) += 1;
        traced_flops_sum = traced_flops_sum.saturating_add(node.flops);
        traced_act_bytes_sum = traced_act_bytes_sum.saturating_add(node.activation_bytes);
        match node.repeat_count {
          Some(0) => {
            return Err(TracerError::IntegrityViolation(format!(
              "op node '{}' has repeat_count == 0",
              node.id
            )));
          }
          Some(rep) => {
            let rep_u64 = rep as u64;
            scaled_flops_sum = scaled_flops_sum.saturating_add(node.flops.saturating_mul(rep_u64));
            scaled_act_bytes_sum =
              scaled_act_bytes_sum.saturating_add(node.activation_bytes.saturating_mul(rep_u64));
          }
          None => {
            all_ops_have_repeat = false;
          }
        }
      }
    }

    if self.summary.num_nodes != self.nodes.len() {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.num_nodes ({}) != nodes.len() ({})",
        self.summary.num_nodes,
        self.nodes.len()
      )));
    }
    if self.summary.num_ops != op_count {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.num_ops ({}) != op node count ({})",
        self.summary.num_ops, op_count
      )));
    }
    if self.summary.num_edges != self.edges.len() {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.num_edges ({}) != edges.len() ({})",
        self.summary.num_edges,
        self.edges.len()
      )));
    }
    if let Some(pb) = &self.summary.param_breakdown
      && pb.total() != self.summary.full_param_count
    {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.param_breakdown.total() ({}) != summary.full_param_count ({})",
        pb.total(),
        self.summary.full_param_count
      )));
    }
    if let Some(ple) = self.summary.sparse_ple_params {
      let mut names = HashSet::new();
      let tables = self.weights.iter().filter(|w| {
        w.kind == WeightKind::Param
          && w.fqn.ends_with(".ple_embedding.ngram_embedding.weight")
          && names.insert(&w.fqn)
      });
      let total: u128 = tables.map(|w| u128::from(w.numel)).sum();
      if ple == 0
        || total != u128::from(ple)
        || ple
          > self
            .summary
            .param_breakdown
            .as_ref()
            .map_or(self.summary.full_param_count, |p| p.embedding)
      {
        return Err(TracerError::IntegrityViolation(
          "summary.sparse_ple_params must match the PLE tables within embedding".to_owned(),
        ));
      }
    }
    if let (Some(pb), Some(excl), Some(incl)) = (
      &self.summary.param_breakdown,
      self.summary.active_param_count_excl_embedding,
      self.summary.active_param_count_incl_embedding,
    ) {
      let inactive = match (self.model.num_experts, self.model.num_experts_per_tok) {
        _ if pb.moe_routed == 0 => 0,
        (Some(n), Some(k)) if k > 0 && k <= n && pb.moe_routed.is_multiple_of(n as u64) => {
          pb.moe_routed / n as u64 * (n - k) as u64
        }
        _ => {
          return Err(TracerError::IntegrityViolation(
            "active_param_count requires valid uniform expert routing".to_owned(),
          ));
        }
      };
      if self.summary.full_param_count.checked_sub(inactive) != Some(incl)
        || incl.checked_sub(pb.embedding) != Some(excl)
      {
        return Err(TracerError::IntegrityViolation(
          "active_param_count disagrees with param_breakdown and expert routing".to_owned(),
        ));
      }
    }
    if let Some(p) = &self.summary.seq2seq_params {
      let components = u128::from(p.encoder) + u128::from(p.decoder) + u128::from(p.parent_only);
      if self.model.component != "decoder"
        || p.decoder != self.summary.full_param_count
        || p.shared > p.encoder.min(p.decoder)
        || (p.shared == 0) != p.shared_names.is_empty()
        || components != u128::from(p.unique) + u128::from(p.shared)
      {
        return Err(TracerError::IntegrityViolation(
          "summary.seq2seq_params must count shared parameters once in the parent".to_owned(),
        ));
      }
    }
    if let Some(excl) = self.summary.active_param_count_excl_embedding
      && excl > self.summary.full_param_count
    {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.active_param_count_excl_embedding ({excl}) > summary.full_param_count ({})",
        self.summary.full_param_count
      )));
    }
    if let Some(incl) = self.summary.active_param_count_incl_embedding
      && incl > self.summary.full_param_count
    {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.active_param_count_incl_embedding ({incl}) > summary.full_param_count ({})",
        self.summary.full_param_count
      )));
    }
    if let (Some(excl), Some(incl)) = (
      self.summary.active_param_count_excl_embedding,
      self.summary.active_param_count_incl_embedding,
    ) && excl > incl
    {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.active_param_count_excl_embedding ({excl}) > summary.active_param_count_incl_embedding ({incl})"
      )));
    }

    if traced_flops_sum != self.summary.traced_flops {
      return Err(TracerError::IntegrityViolation(format!(
        "sum(node.flops) ({traced_flops_sum}) != summary.traced_flops ({})",
        self.summary.traced_flops
      )));
    }
    if all_ops_have_repeat && scaled_flops_sum != self.summary.full_flops {
      return Err(TracerError::IntegrityViolation(format!(
        "sum(node.flops * node.repeat_count) ({scaled_flops_sum}) != summary.full_flops ({})",
        self.summary.full_flops
      )));
    }
    if traced_act_bytes_sum != self.summary.traced_activation_bytes {
      return Err(TracerError::IntegrityViolation(format!(
        "sum(node.activation_bytes) ({traced_act_bytes_sum}) != summary.traced_activation_bytes ({})",
        self.summary.traced_activation_bytes
      )));
    }
    if all_ops_have_repeat && scaled_act_bytes_sum != self.summary.full_activation_bytes {
      return Err(TracerError::IntegrityViolation(format!(
        "sum(node.activation_bytes * node.repeat_count) ({scaled_act_bytes_sum}) != summary.full_activation_bytes ({})",
        self.summary.full_activation_bytes
      )));
    }
    let op_counts_match = self.summary.op_counts.len() == computed_op_counts.len()
      && self
        .summary
        .op_counts
        .iter()
        .all(|(op, &cnt)| computed_op_counts.get(op.as_str()).copied() == Some(cnt));
    if !op_counts_match {
      return Err(TracerError::IntegrityViolation(format!(
        "summary.op_counts ({:?}) != traced op counts ({:?})",
        self.summary.op_counts, computed_op_counts
      )));
    }

    if self.trace.mode == TraceMode::Decode && self.summary.kv_cache.is_some() {
      self.validate_decode_states()?;
    }
    if let Some(kv) = &self.summary.kv_cache
      && !kv.per_layer_elems_per_token.is_empty()
    {
      let per_layer_sum = kv
        .per_layer_elems_per_token
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add);
      if per_layer_sum != kv.total_elems_per_token {
        return Err(TracerError::IntegrityViolation(format!(
          "summary.kv_cache per_layer_elems_per_token sum ({per_layer_sum}) != total_elems_per_token ({})",
          kv.total_elems_per_token
        )));
      }
      // A sum alone cannot detect a hybrid schedule shifted by one layer.
      let mut traced = HashMap::<usize, u64>::new();
      for input in &self.inputs {
        let Some((kind, suffix)) = input.name.rsplit_once('_') else {
          continue;
        };
        if !matches!(
          kind,
          "past_key" | "past_value" | "past_kv_latent" | "past_k_rope" | "past_indexer"
        ) {
          continue;
        }
        let (heads, width) = match (kind, input.shape.as_slice()) {
          ("past_indexer", [_, _, width]) => {
            let group = self.indexer_group_size(suffix)? as i64;
            if width % group != 0 {
              return Err(TracerError::IntegrityViolation(format!(
                "fractional indexer rate for {}",
                input.name
              )));
            }
            (1, width / group)
          }
          (_, [_, heads, _, width]) if kind != "past_indexer" => (*heads, *width),
          _ => (0, 0),
        };
        let Ok(index) = suffix.parse::<usize>() else {
          return Err(TracerError::IntegrityViolation(format!(
            "invalid cache input {}",
            input.name
          )));
        };
        if heads <= 0 || width <= 0 {
          return Err(TracerError::IntegrityViolation(format!(
            "invalid cache dimensions for {}",
            input.name
          )));
        }
        let count = traced.entry(index).or_default();
        *count = count.saturating_add((heads as u64).saturating_mul(width as u64));
      }
      if !traced.is_empty() {
        let folding = &self.layer_folding;
        let mut expected = vec![0; kv.per_layer_elems_per_token.len()];
        for (index, count) in traced {
          let mapping = folding
            .mappings
            .iter()
            .find(|m| folding.folded && m.traced_layer_idx == index);
          let origins = mapping.map_or(std::slice::from_ref(&index), |m| {
            m.original_layer_indices.as_slice()
          });
          for &original in origins {
            let item = expected.get_mut(original).ok_or_else(|| {
              TracerError::IntegrityViolation(format!("missing kv_cache layer {original}"))
            })?;
            *item = count;
          }
        }
        if expected != kv.per_layer_elems_per_token
          || (folding.original_num_layers != 0 && expected.len() != folding.original_num_layers)
        {
          return Err(TracerError::IntegrityViolation(
            "kv_cache layer order or geometry disagrees with decode inputs".to_owned(),
          ));
        }
      }
    }

    let folding = &self.layer_folding;
    let mut stacks: HashMap<&str, (Vec<usize>, Vec<usize>)> = HashMap::new();
    for mapping in &folding.mappings {
      if mapping.repeat_count == 0 {
        return Err(TracerError::IntegrityViolation(format!(
          "layer_folding mapping '{}' has repeat_count == 0",
          mapping.archetype
        )));
      }
      if mapping.original_layer_indices.len() != mapping.repeat_count {
        return Err(TracerError::IntegrityViolation(format!(
          "layer_folding mapping '{}' original_layer_indices.len() ({}) != repeat_count ({})",
          mapping.archetype,
          mapping.original_layer_indices.len(),
          mapping.repeat_count
        )));
      }
      // Named stacks have independent index spaces. Attention kinds within
      // a single Transformer stack share one, even when they alternate.
      let (stack, _) = mapping.stack_and_kind();
      let (original, traced) = stacks.entry(stack).or_default();
      original.extend_from_slice(&mapping.original_layer_indices);
      traced.push(mapping.traced_layer_idx);
    }
    // Legacy graphs may omit mappings. Policy mappings describe whole
    // submodules and can retain several traced blocks per mapping.
    if !stacks.is_empty() && self.model.component != "policy" {
      let mut total = 0;
      for (original, traced) in stacks.values_mut() {
        total += original.len();
        for indices in [original, traced] {
          indices.sort_unstable();
          if indices.iter().copied().ne(0..indices.len()) {
            return Err(TracerError::IntegrityViolation(
              "layer_folding indices must cover each layer exactly once per stack".to_owned(),
            ));
          }
        }
      }
      if total != folding.original_num_layers || folding.mappings.len() != folding.traced_num_layers
      {
        return Err(TracerError::IntegrityViolation(
          "layer_folding mappings disagree with original or traced layer count".to_owned(),
        ));
      }
    }

    let mut weight_ids: HashSet<&str> = HashSet::with_capacity(self.weights.len());
    for weight in &self.weights {
      if matches!(
        weight.checkpoint_status,
        Some(CheckpointWeightStatus::Matched | CheckpointWeightStatus::Tied)
      ) && let Some(shape) = &weight.checkpoint_shape
        && *shape != weight.shape
      {
        return Err(TracerError::IntegrityViolation(format!(
          "checkpoint_shape {shape:?} disagrees with {} {:?}",
          weight.fqn, weight.shape
        )));
      }
      if weight.checkpoint_status == Some(CheckpointWeightStatus::Tied)
        && let Some(aliases) = &weight.tied_aliases
        && !aliases.iter().any(|n| !n.is_empty() && n != &weight.fqn)
      {
        return Err(TracerError::IntegrityViolation(format!(
          "{} has no shared parameter alias",
          weight.fqn
        )));
      }
      if !weight_ids.insert(weight.id.as_str()) {
        return Err(TracerError::IntegrityViolation(format!(
          "duplicate weight id '{}'",
          weight.id
        )));
      }
      if !weight.shape.iter().any(|&d| d < 0) {
        let mut prod = 1u64;
        for &dim in &weight.shape {
          prod = prod.saturating_mul(dim as u64);
        }
        if prod != weight.numel {
          return Err(TracerError::IntegrityViolation(format!(
            "weight '{}' ({}) numel ({}) != prod(shape {:?}) ({prod})",
            weight.id, weight.fqn, weight.numel, weight.shape
          )));
        }
      }
    }

    for node in &self.nodes {
      for input in &node.inputs {
        if let Some(wid) = &input.weight_id
          && !weight_ids.contains(wid.as_str())
        {
          return Err(TracerError::IntegrityViolation(format!(
            "node '{}' references unknown weight_id '{}'",
            node.id, wid
          )));
        }
      }
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); self.nodes.len()];
    let mut in_degree: Vec<usize> = vec![0usize; self.nodes.len()];

    for edge in &self.edges {
      let &src_idx = node_idx_by_id.get(edge.src_node.as_str()).ok_or_else(|| {
        TracerError::IntegrityViolation(format!(
          "edge references missing src_node '{}'",
          edge.src_node
        ))
      })?;
      let &dst_idx = node_idx_by_id.get(edge.dst_node.as_str()).ok_or_else(|| {
        TracerError::IntegrityViolation(format!(
          "edge references missing dst_node '{}'",
          edge.dst_node
        ))
      })?;
      let src = &self.nodes[src_idx];
      let dst = &self.nodes[dst_idx];

      let src_tensor = src.outputs.get(edge.src_port).ok_or_else(|| {
        TracerError::IntegrityViolation(format!(
          "edge src_port {} out of bounds for node '{}' (outputs={})",
          edge.src_port,
          edge.src_node,
          src.outputs.len()
        ))
      })?;
      let dst_tensor = dst.inputs.get(edge.dst_port).ok_or_else(|| {
        TracerError::IntegrityViolation(format!(
          "edge dst_port {} out of bounds for node '{}' (inputs={})",
          edge.dst_port,
          edge.dst_node,
          dst.inputs.len()
        ))
      })?;

      if src_tensor.shape != edge.shape || src_tensor.dtype != edge.dtype {
        return Err(TracerError::IntegrityViolation(format!(
          "edge {}[{}] -> {}[{}] shape/dtype mismatch with producer",
          edge.src_node, edge.src_port, edge.dst_node, edge.dst_port
        )));
      }
      if dst_tensor.shape != edge.shape || dst_tensor.dtype != edge.dtype {
        return Err(TracerError::IntegrityViolation(format!(
          "edge {}[{}] -> {}[{}] shape/dtype mismatch with consumer",
          edge.src_node, edge.src_port, edge.dst_node, edge.dst_port
        )));
      }

      adj[src_idx].push(dst_idx);
      in_degree[dst_idx] = in_degree[dst_idx].saturating_add(1);
    }

    // Verify DAG acyclicity via Kahn's topological sort (O(V + E), non-recursive).
    let mut queue: VecDeque<usize> = in_degree
      .iter()
      .enumerate()
      .filter_map(|(idx, &deg)| (deg == 0).then_some(idx))
      .collect();
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
      visited += 1;
      for &v in &adj[u] {
        in_degree[v] = in_degree[v].saturating_sub(1);
        if in_degree[v] == 0 {
          queue.push_back(v);
        }
      }
    }
    if visited != self.nodes.len() {
      return Err(TracerError::IntegrityViolation(format!(
        "graph contains a cycle (visited {visited}/{} nodes; not a DAG)",
        self.nodes.len()
      )));
    }

    let checkpoint = self
      .enrichment
      .as_ref()
      .and_then(|e| e.safetensors.as_ref());
    if let Some(sf) = checkpoint {
      if let Some(c) = &sf.coverage {
        let accounted = c.verified as u128
          + c.index_only as u128
          + c.unverified_layout as u128
          + c.missing.len() as u128
          + c.shape_mismatches.len() as u128;
        if accounted != c.expected as u128
          || c.expected
            < self
              .weights
              .iter()
              .filter(|w| w.kind == WeightKind::Param)
              .count()
        {
          return Err(TracerError::IntegrityViolation(
            "safetensors.coverage does not account for all expected weights".to_owned(),
          ));
        }
      }
      let storage_valid = match (sf.quant_aux_elements, sf.quant_aux_bytes) {
        (None, None) => true,
        (Some(elements), Some(bytes)) => {
          sf.all_shards_parsed
            && elements <= sf.total_params
            && bytes <= sf.total_bytes
            && (sf.quant_aux_tensor_count > 0 || (elements == 0 && bytes == 0))
        }
        _ => false,
      };
      if !storage_valid || sf.quant_aux_tensor_count > sf.total_tensors {
        return Err(TracerError::IntegrityViolation(
          "quantization auxiliary counts require complete headers and must fit checkpoint totals"
            .to_owned(),
        ));
      }
    }
    if let Some(sf) = checkpoint
      && sf.all_shards_parsed
      && !sf.dtype_breakdown.is_empty()
    {
      let dt_bytes_sum = sf
        .dtype_breakdown
        .iter()
        .map(|d| d.bytes)
        .fold(0u64, u64::saturating_add);
      if dt_bytes_sum != sf.total_bytes {
        return Err(TracerError::IntegrityViolation(format!(
          "enrichment.safetensors.dtype_breakdown bytes sum ({dt_bytes_sum}) != total_bytes ({})",
          sf.total_bytes
        )));
      }
      let dt_tensors_sum = sf
        .dtype_breakdown
        .iter()
        .map(|d| d.tensor_count)
        .fold(0usize, usize::saturating_add);
      if dt_tensors_sum != sf.total_tensors {
        return Err(TracerError::IntegrityViolation(format!(
          "enrichment.safetensors.dtype_breakdown tensor_count sum ({dt_tensors_sum}) != total_tensors ({})",
          sf.total_tensors
        )));
      }
    }

    Ok(())
  }

  /// Returns `true` if any traced node output contains a dynamic (`-1`) dimension.
  pub fn has_dynamic_dims(&self) -> bool {
    self
      .nodes
      .iter()
      .flat_map(|n| n.outputs.iter())
      .any(|t| t.shape.iter().any(|&d| d < 0))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn sample_ir() -> GraphIr {
    let input_tensor = TensorSpec {
      name: "input_ids".to_owned(),
      shape: vec![1, 16],
      dtype: "int64".to_owned(),
      role: TensorRole::Activation,
      weight_id: None,
      source_node_id: None,
      source_output_index: None,
    };
    let embed_weight = WeightSpec {
      id: "w_0".to_owned(),
      fqn: "model.embed_tokens.weight".to_owned(),
      kind: WeightKind::Param,
      shape: vec![1024, 64],
      dtype: "bfloat16".to_owned(),
      numel: 65536,
      bytes: 131072,
      checkpoint_dtype: None,
      checkpoint_shape: None,
      checkpoint_bytes: None,
      checkpoint_status: None,
      tied_aliases: None,
    };
    let hidden_tensor = TensorSpec {
      name: "embed".to_owned(),
      shape: vec![1, 16, 64],
      dtype: "bfloat16".to_owned(),
      role: TensorRole::Activation,
      weight_id: None,
      source_node_id: None,
      source_output_index: None,
    };

    GraphIr {
      schema_version: SCHEMA_VERSION,
      model: ModelMetadata {
        model_id: "unit/test-model".to_owned(),
        model_type: "qwen2".to_owned(),
        architectures: vec!["Qwen2ForCausalLM".to_owned()],
        component: "text".to_owned(),
        dtype: "bfloat16".to_owned(),
        vocab_size: Some(1024),
        hidden_size: Some(64),
        num_hidden_layers: Some(2),
        num_attention_heads: Some(4),
        num_key_value_heads: Some(2),
        head_dim: Some(16),
        intermediate_size: Some(128),
        num_experts: None,
        num_experts_per_tok: None,
        max_position_embeddings: None,
        rope_theta: None,
        rope_scaling: None,
        layer_types: vec!["full_attention".to_owned(); 2],
        resolved_class: None,
        config_sha256: None,
        source_revision: None,
        activation: None,
        norm_eps: None,
        config_sources: Default::default(),
        quantization: None,
      },
      trace: TraceConfig {
        mode: TraceMode::Prefill,
        granularity: Granularity::Module,
        batch_size: 1,
        seq_len: 16,
        cache_len: 0,
        fold_layers: true,
        export_strategy: ExportStrategy::ExportNonStrict,
        tracer_version: Some("0.13.0".to_owned()),
        torch_version: Some("2.15.0".to_owned()),
        transformers_version: Some("5.26.0".to_owned()),
        warnings: vec![],
      },
      layer_folding: LayerFoldingInfo {
        folded: true,
        original_num_layers: 2,
        traced_num_layers: 1,
        mappings: vec![LayerGroupMapping {
          traced_layer_idx: 0,
          archetype: "full_attention".to_owned(),
          original_layer_indices: vec![0, 1],
          repeat_count: 2,
        }],
      },
      summary: GraphSummary {
        num_nodes: 3,
        num_ops: 1,
        num_edges: 2,
        traced_param_count: 65536,
        traced_param_bytes: 131072,
        full_param_count: 65536,
        full_param_bytes: 131072,
        buffers: None,
        seq2seq_params: None,
        active_param_count_excl_embedding: None,
        active_param_count_incl_embedding: None,
        sparse_ple_params: None,
        param_breakdown: None,
        kv_cache: None,
        estimated_quantized_param_bytes: None,
        actual_checkpoint_bytes: None,
        traced_flops: 0,
        full_flops: 0,
        traced_activation_bytes: 2048,
        full_activation_bytes: 2048,
        op_counts: BTreeMap::from([("nn.Embedding".to_owned(), 1)]),
      },
      enrichment: None,
      inputs: vec![input_tensor.clone()],
      outputs: vec![hidden_tensor.clone()],
      weights: vec![embed_weight],
      nodes: vec![
        OpNode {
          id: "input_0".to_owned(),
          kind: NodeKind::Input,
          op: "Placeholder".to_owned(),
          label: "input_ids".to_owned(),
          namespace: String::new(),
          module_class: None,
          fx_name: "input_ids".to_owned(),
          source_file: String::new(),
          source_line: 0,
          inputs: vec![],
          outputs: vec![input_tensor.clone()],
          attrs: BTreeMap::new(),
          flops: 0,
          activation_bytes: 0,
          repeat_count: None,
        },
        OpNode {
          id: "op_0".to_owned(),
          kind: NodeKind::Op,
          op: "nn.Embedding".to_owned(),
          label: "embed_tokens".to_owned(),
          namespace: "model/embed_tokens".to_owned(),
          module_class: Some("Embedding".to_owned()),
          fx_name: "embedding".to_owned(),
          source_file: "modeling_qwen2.py".to_owned(),
          source_line: 100,
          inputs: vec![
            TensorSpec {
              source_node_id: Some("input_0".to_owned()),
              source_output_index: Some(0),
              ..input_tensor.clone()
            },
            TensorSpec {
              name: "model.embed_tokens.weight".to_owned(),
              shape: vec![1024, 64],
              dtype: "bfloat16".to_owned(),
              role: TensorRole::Weight,
              weight_id: Some("w_0".to_owned()),
              source_node_id: None,
              source_output_index: None,
            },
          ],
          outputs: vec![hidden_tensor.clone()],
          attrs: BTreeMap::new(),
          flops: 0,
          activation_bytes: 2048,
          repeat_count: Some(1),
        },
        OpNode {
          id: "output_0".to_owned(),
          kind: NodeKind::Output,
          op: "Output".to_owned(),
          label: "logits".to_owned(),
          namespace: String::new(),
          module_class: None,
          fx_name: "output".to_owned(),
          source_file: String::new(),
          source_line: 0,
          inputs: vec![TensorSpec {
            source_node_id: Some("op_0".to_owned()),
            source_output_index: Some(0),
            ..hidden_tensor.clone()
          }],
          outputs: vec![hidden_tensor.clone()],
          attrs: BTreeMap::new(),
          flops: 0,
          activation_bytes: 0,
          repeat_count: None,
        },
      ],
      edges: vec![
        Edge {
          src_node: "input_0".to_owned(),
          src_port: 0,
          dst_node: "op_0".to_owned(),
          dst_port: 0,
          shape: vec![1, 16],
          dtype: "int64".to_owned(),
          name: "input_ids".to_owned(),
        },
        Edge {
          src_node: "op_0".to_owned(),
          src_port: 0,
          dst_node: "output_0".to_owned(),
          dst_port: 0,
          shape: vec![1, 16, 64],
          dtype: "bfloat16".to_owned(),
          name: "logits".to_owned(),
        },
      ],
    }
  }

  #[test]
  fn round_trip_and_invariants_pass() {
    let ir = sample_ir();
    ir.validate_invariants().expect("sample IR must be valid");
    assert!(!ir.has_dynamic_dims());

    let encoded = ir.to_json_string().expect("serialize GraphIr");
    let decoded = GraphIr::from_json_str(&encoded).expect("deserialize GraphIr");
    assert_eq!(decoded, ir);
  }

  #[test]
  fn deny_unknown_fields_rejects_schema_drift() {
    let encoded = sample_ir().to_json_string().expect("serialize");
    let mut raw: serde_json::Value = serde_json::from_str(&encoded).expect("parse value");
    raw["unexpected_future_field"] = serde_json::json!(42);
    let mutated = serde_json::to_string(&raw).expect("re-encode");

    let err = GraphIr::from_json_str(&mutated).expect_err("unknown field must fail");
    assert!(matches!(err, TracerError::Json(_)));
    assert!(err.to_string().contains("unknown field"));
  }

  #[test]
  fn rejects_unsupported_schema_version() {
    let mut ir = sample_ir();
    ir.schema_version = 99;
    let encoded = ir.to_json_string().expect("serialize");

    let err = GraphIr::from_json_str(&encoded).expect_err("wrong version must fail");
    assert!(matches!(
      err,
      TracerError::UnsupportedSchemaVersion {
        expected: 1,
        found: 99
      }
    ));
  }

  #[test]
  fn validate_invariants_catches_dangling_edge_and_weight() {
    let mut bad_edge = sample_ir();
    bad_edge.edges[0].dst_port = 9;
    let err = bad_edge
      .validate_invariants()
      .expect_err("out-of-bounds dst_port must fail");
    assert!(matches!(err, TracerError::IntegrityViolation(_)));

    let mut bad_weight = sample_ir();
    bad_weight.nodes[1].inputs[1].weight_id = Some("w_missing".to_owned());
    let err = bad_weight
      .validate_invariants()
      .expect_err("missing weight_id must fail");
    assert!(matches!(err, TracerError::IntegrityViolation(_)));
  }

  #[test]
  fn deserializes_legacy_v1_json_without_v013_fields_and_checks_breakdown_sum() {
    let encoded = sample_ir().to_json_string().expect("serialize");
    let mut raw: serde_json::Value = serde_json::from_str(&encoded).expect("parse value");
    let model_obj = raw["model"].as_object_mut().expect("model object");
    model_obj.remove("max_position_embeddings");
    model_obj.remove("rope_theta");
    model_obj.remove("rope_scaling");
    let sum_obj = raw["summary"].as_object_mut().expect("summary object");
    sum_obj.remove("active_param_count_excl_embedding");
    sum_obj.remove("active_param_count_incl_embedding");
    sum_obj.remove("sparse_ple_params");
    sum_obj.remove("param_breakdown");
    sum_obj.remove("buffers");
    sum_obj.remove("seq2seq_params");
    sum_obj.remove("kv_cache");
    let trace_obj = raw["trace"].as_object_mut().expect("trace object");
    trace_obj.remove("tracer_version");
    trace_obj.remove("torch_version");
    trace_obj.remove("transformers_version");
    if let Some(nodes) = raw["nodes"].as_array_mut() {
      for n in nodes {
        if let Some(obj) = n.as_object_mut() {
          obj.remove("repeat_count");
        }
      }
    }
    raw["enrichment"] = serde_json::json!({
      "repo_kind": "transformers",
      "source": "legacy/repo",
      "safetensors": {
        "sharded": false,
        "num_shards": 1,
        "parsed_shards": 1,
        "all_shards_parsed": true,
        "total_tensors": 1,
        "total_params": 65536,
        "total_bytes": 131072
      }
    });
    let legacy = serde_json::to_string(&raw).expect("re-encode legacy json");
    let decoded = GraphIr::from_json_str(&legacy).expect("legacy v1 json must parse");
    decoded
      .validate_invariants()
      .expect("legacy v1 invariants pass");
    assert_eq!(decoded.model.max_position_embeddings, None);
    assert_eq!(decoded.model.rope_theta, None);
    assert_eq!(decoded.model.rope_scaling, None);
    assert_eq!(decoded.summary.active_param_count_excl_embedding, None);
    assert_eq!(decoded.summary.active_param_count_incl_embedding, None);
    assert_eq!(decoded.summary.sparse_ple_params, None);
    assert_eq!(decoded.summary.param_breakdown, None);
    assert_eq!(decoded.summary.buffers, None);
    assert_eq!(decoded.summary.seq2seq_params, None);
    assert_eq!(decoded.summary.kv_cache, None);
    let sf = decoded
      .enrichment
      .expect("enrichment")
      .safetensors
      .expect("safetensors");
    assert_eq!(sf.index_size_mismatch_ratio, None);
    assert!(sf.extra_layer_stats.is_empty());

    let mut bad_pb = sample_ir();
    bad_pb.summary.param_breakdown = Some(ParamBreakdown {
      embedding: 100,
      ..ParamBreakdown::default()
    });
    let err = bad_pb
      .validate_invariants()
      .expect_err("non-conserving param_breakdown must fail");
    assert!(matches!(err, TracerError::IntegrityViolation(_)));
    assert!(err.to_string().contains("param_breakdown"));

    let mut bad_zero_rep = sample_ir();
    bad_zero_rep.nodes[1].repeat_count = Some(0);
    let err = bad_zero_rep
      .validate_invariants()
      .expect_err("repeat_count=0 must fail");
    assert!(err.to_string().contains("repeat_count"));

    let mut bad_flops = sample_ir();
    bad_flops.nodes[1].flops = 100;
    bad_flops.nodes[1].repeat_count = Some(2);
    bad_flops.summary.traced_flops = 100;
    bad_flops.summary.full_flops = 100;
    let err = bad_flops
      .validate_invariants()
      .expect_err("non-conserving full_flops must fail");
    assert!(err.to_string().contains("full_flops"));
  }

  #[test]
  fn grouped_cache_checks_capacity_and_tail_at_boundary() {
    let mut ir = sample_ir();
    ir.trace.mode = TraceMode::Decode;
    ir.trace.cache_len = 12;
    ir.model.model_type = "qwen4_moe_text".to_owned();
    ir.model.layer_types = vec!["linear_attention".into(), "indexed_attention".into()];
    ir.layer_folding.folded = false;
    ir.layer_folding.traced_num_layers = 2;
    ir.layer_folding.mappings.clear();
    let mut tensor = ir.inputs[0].clone();
    tensor.dtype = "bfloat16".into();
    for (slot, mut shape) in [
      ("key_1", vec![1, 2, 12, 256]),
      ("value_1", vec![1, 2, 12, 256]),
      ("compression_tail_1", vec![1, 4, 256]),
      ("indexer_1", vec![1, 3, 128]),
    ] {
      tensor.name = format!("past_{slot}");
      tensor.shape = shape.clone();
      ir.inputs.push(tensor.clone());
      if shape.len() == 4 {
        shape[2] += 1;
      } else if slot == "indexer_1" {
        shape[1] += 1;
      }
      tensor.name = format!("present_{slot}");
      tensor.shape = shape;
      ir.outputs.push(tensor.clone());
    }
    ir.summary.kv_cache = Some(KvCacheSummary {
      cache_kind: KvCacheKind::Hybrid,
      total_elems_per_token: 1056,
      total_bytes_per_token: 2112,
      fixed_state_bytes: 2048,
      per_layer_elems_per_token: vec![0, 1056],
    });
    ir.validate_invariants().expect("grouped cache");
    let mut wrong = ir.clone();
    wrong.outputs.last_mut().unwrap().shape[1] = 3;
    assert!(wrong.validate_invariants().is_err());
    ir.inputs.truncate(ir.inputs.len() - 2);
    ir.outputs.truncate(ir.outputs.len() - 2);
    assert!(ir.validate_decode_states().is_err());
  }

  #[test]
  fn hybrid_cache_layer_permutation_preserves_total_but_must_fail() {
    let mut ir = sample_ir();
    ir.trace.mode = TraceMode::Decode;
    ir.layer_folding.folded = false;
    ir.layer_folding.traced_num_layers = 2;
    ir.layer_folding.mappings.clear();
    ir.model.layer_types[0] = "linear_attention".to_owned();
    let mut tensor = ir.inputs[0].clone();
    tensor.dtype = "bfloat16".to_owned();
    tensor.shape = vec![1, 2, 16, 16];
    for name in ["past_key_1", "past_value_1"] {
      tensor.name = name.to_owned();
      ir.inputs.push(tensor.clone());
    }
    ir.summary.kv_cache = Some(KvCacheSummary {
      cache_kind: KvCacheKind::Hybrid,
      total_elems_per_token: 64,
      total_bytes_per_token: 128,
      fixed_state_bytes: 0,
      per_layer_elems_per_token: vec![0, 64],
    });
    ir.validate_invariants().expect("ordered KV inputs");
    ir.summary
      .kv_cache
      .as_mut()
      .expect("kv")
      .per_layer_elems_per_token
      .swap(0, 1);
    assert!(ir.validate_invariants().is_err());
  }

  #[test]
  fn direct_checkpoint_match_must_preserve_axis_order() {
    let mut ir = sample_ir();
    ir.weights[0].checkpoint_status = Some(CheckpointWeightStatus::Matched);
    ir.weights[0].checkpoint_shape = Some(vec![1024, 64]);
    ir.validate_invariants().expect("same shape");
    ir.weights[0].checkpoint_shape = Some(vec![64, 1024]);
    assert!(ir.validate_invariants().is_err());
    ir.weights[0].checkpoint_shape = Some(vec![1024, 64]);
    ir.weights[0].checkpoint_status = Some(CheckpointWeightStatus::Tied);
    ir.weights[0].tied_aliases = Some(Vec::new());
    assert!(ir.validate_invariants().is_err());
    ir.weights[0].tied_aliases = Some(vec!["lm_head.weight".to_owned()]);
    ir.validate_invariants().expect("proven reverse tie");
  }

  #[test]
  fn active_counts_require_consistent_routing_and_ple_evidence() {
    let mut ir = sample_ir();
    ir.model.num_experts = Some(4);
    ir.model.num_experts_per_tok = Some(2);
    ir.summary.param_breakdown = Some(ParamBreakdown {
      embedding: 1024,
      moe_routed: 64000,
      moe_shared: 512,
      ..ParamBreakdown::default()
    });
    ir.summary.active_param_count_excl_embedding = Some(32512);
    ir.summary.active_param_count_incl_embedding = Some(33536);
    ir.validate_invariants().expect("two active and one shared");
    ir.summary.sparse_ple_params = Some(512);
    assert!(ir.validate_invariants().is_err());
    ir.summary.sparse_ple_params = None;
    ir.summary.active_param_count_incl_embedding = Some(33537);
    assert!(ir.validate_invariants().is_err());
    ir.summary.active_param_count_incl_embedding = Some(33536);
    ir.model.num_experts_per_tok = None;
    assert!(ir.validate_invariants().is_err());
    ir.summary.active_param_count_excl_embedding = None;
    ir.summary.active_param_count_incl_embedding = None;
    ir.validate_invariants().expect("unknown routing");
  }

  #[test]
  fn seq2seq_parent_count_excludes_shared_parameters_once() {
    let mut ir = sample_ir();
    ir.model.component = "decoder".to_owned();
    let decoder = ir.summary.full_param_count;
    ir.summary.seq2seq_params = Some(Seq2SeqParams {
      encoder: 128,
      decoder,
      shared: 64,
      shared_names: vec!["encoder.embedding".into(), "decoder.embedding".into()],
      parent_only: 16,
      unique: decoder + 80,
    });
    ir.validate_invariants().expect("one shared embedding");
    let counts = ir.summary.seq2seq_params.as_mut().expect("parent");
    counts.unique += counts.shared;
    assert!(ir.validate_invariants().is_err());
  }

  #[test]
  fn folding_covers_each_original_and_traced_index_once_per_stack() {
    let mut ir = sample_ir();
    for bad in [vec![0, 0], vec![1, 2], vec![0, 2]] {
      ir.layer_folding.mappings[0].original_layer_indices = bad;
      assert!(ir.validate_invariants().is_err());
    }
    let group = |idx, name: &str, indices: Vec<usize>| LayerGroupMapping {
      traced_layer_idx: idx,
      archetype: name.to_owned(),
      repeat_count: indices.len(),
      original_layer_indices: indices,
    };
    ir.layer_folding = LayerFoldingInfo {
      folded: true,
      original_num_layers: 4,
      traced_num_layers: 2,
      mappings: vec![
        group(0, "sliding_attention|dense", vec![0, 2]),
        group(1, "full_attention|dense", vec![1, 3]),
      ],
    };
    ir.validate_invariants().expect("alternating layers");
    ir.layer_folding.mappings[1].original_layer_indices = vec![1, 2];
    assert!(ir.validate_invariants().is_err());
    ir.layer_folding.mappings[1].original_layer_indices = vec![1, 3];
    ir.layer_folding.mappings[1].traced_layer_idx = 0;
    assert!(ir.validate_invariants().is_err());
    ir.layer_folding.mappings = vec![
      group(0, "transformer_blocks|joint_attention", vec![0, 1]),
      group(0, "single_transformer_blocks|single_attention", vec![0, 1]),
    ];
    ir.validate_invariants()
      .expect("two separately indexed stacks");
    ir.layer_folding.mappings.pop();
    assert!(ir.validate_invariants().is_err());
  }

  #[test]
  fn validate_invariants_enforces_dag_conservation_and_audit_rules() {
    // 1. Cycle rejection (op_0 <-> op_1 with valid tensor port contracts).
    let mut cyclic = sample_ir();
    let act = TensorSpec {
      name: "h".to_owned(),
      shape: vec![1, 16, 64],
      dtype: "bfloat16".to_owned(),
      role: TensorRole::Activation,
      weight_id: None,
      source_node_id: None,
      source_output_index: None,
    };
    cyclic.nodes[1].inputs.push(act.clone());
    cyclic.nodes.push(OpNode {
      id: "op_1".to_owned(),
      kind: NodeKind::Op,
      op: "nn.Linear".to_owned(),
      label: "loop_proj".to_owned(),
      namespace: String::new(),
      module_class: Some("Linear".to_owned()),
      fx_name: "loop_proj".to_owned(),
      source_file: String::new(),
      source_line: 0,
      inputs: vec![act.clone()],
      outputs: vec![act.clone()],
      attrs: BTreeMap::new(),
      flops: 0,
      activation_bytes: 0,
      repeat_count: Some(1),
    });
    cyclic.edges.push(Edge {
      src_node: "op_0".to_owned(),
      src_port: 0,
      dst_node: "op_1".to_owned(),
      dst_port: 0,
      shape: vec![1, 16, 64],
      dtype: "bfloat16".to_owned(),
      name: "fwd".to_owned(),
    });
    cyclic.edges.push(Edge {
      src_node: "op_1".to_owned(),
      src_port: 0,
      dst_node: "op_0".to_owned(),
      dst_port: 2,
      shape: vec![1, 16, 64],
      dtype: "bfloat16".to_owned(),
      name: "back".to_owned(),
    });
    cyclic.summary.num_nodes = cyclic.nodes.len();
    cyclic.summary.num_ops = 2;
    cyclic.summary.num_edges = cyclic.edges.len();
    cyclic.summary.op_counts.insert("nn.Linear".to_owned(), 1);
    let err = cyclic
      .validate_invariants()
      .expect_err("cyclic graph must fail");
    assert!(err.to_string().contains("cycle"), "got: {err}");

    // 2. traced_flops conservation.
    let mut bad_traced_flops = sample_ir();
    bad_traced_flops.nodes[1].flops = 500;
    bad_traced_flops.summary.full_flops = 500;
    bad_traced_flops.summary.traced_flops = 400;
    let err = bad_traced_flops
      .validate_invariants()
      .expect_err("traced_flops mismatch must fail");
    assert!(err.to_string().contains("traced_flops"), "got: {err}");

    // 3. traced_activation_bytes & full_activation_bytes conservation.
    let mut bad_traced_act = sample_ir();
    bad_traced_act.summary.traced_activation_bytes = 1024;
    let err = bad_traced_act
      .validate_invariants()
      .expect_err("traced_activation_bytes mismatch must fail");
    assert!(
      err.to_string().contains("traced_activation_bytes"),
      "got: {err}"
    );

    let mut bad_full_act = sample_ir();
    bad_full_act.nodes[1].repeat_count = Some(2);
    bad_full_act.summary.full_activation_bytes = 2048;
    let err = bad_full_act
      .validate_invariants()
      .expect_err("full_activation_bytes mismatch must fail");
    assert!(
      err.to_string().contains("full_activation_bytes"),
      "got: {err}"
    );

    // 4. op_counts conservation.
    let mut bad_ops = sample_ir();
    bad_ops.summary.op_counts = BTreeMap::from([("nn.Linear".to_owned(), 1)]);
    let err = bad_ops
      .validate_invariants()
      .expect_err("op_counts mismatch must fail");
    assert!(err.to_string().contains("op_counts"), "got: {err}");

    // 5. Duplicate weight id & static WeightSpec.numel == prod(shape).
    let mut dup_w = sample_ir();
    let cloned_w = dup_w.weights[0].clone();
    dup_w.weights.push(cloned_w);
    let err = dup_w
      .validate_invariants()
      .expect_err("duplicate weight id must fail");
    assert!(err.to_string().contains("duplicate weight"), "got: {err}");

    let mut bad_numel = sample_ir();
    bad_numel.weights[0].numel = 100;
    let err = bad_numel
      .validate_invariants()
      .expect_err("static weight numel mismatch must fail");
    assert!(err.to_string().contains("numel"), "got: {err}");

    let mut dyn_weight = sample_ir();
    dyn_weight.weights[0].shape = vec![-1, 64];
    dyn_weight.weights[0].numel = 0;
    dyn_weight
      .validate_invariants()
      .expect("dynamic weight shape skips static product check");

    // 6. active_param_count ordering.
    let mut bad_active_order = sample_ir();
    bad_active_order.summary.active_param_count_excl_embedding = Some(40_000);
    bad_active_order.summary.active_param_count_incl_embedding = Some(30_000);
    let err = bad_active_order
      .validate_invariants()
      .expect_err("excl > incl must fail");
    assert!(err.to_string().contains("active_param_count"), "got: {err}");

    let mut bad_active_bound = sample_ir();
    bad_active_bound.summary.active_param_count_incl_embedding = Some(100_000);
    let err = bad_active_bound
      .validate_invariants()
      .expect_err("incl > full_param_count must fail");
    assert!(err.to_string().contains("active_param_count"), "got: {err}");

    let mut good_active = sample_ir();
    good_active.summary.active_param_count_excl_embedding = Some(10_000);
    good_active.summary.active_param_count_incl_embedding = Some(65_536);
    good_active
      .validate_invariants()
      .expect("valid active param counts pass");

    // 7. kv_cache per-layer sum conservation.
    let mut bad_kv = sample_ir();
    bad_kv.summary.kv_cache = Some(KvCacheSummary {
      cache_kind: KvCacheKind::StandardKv,
      total_elems_per_token: 200,
      total_bytes_per_token: 400,
      per_layer_elems_per_token: vec![128, 128],
      fixed_state_bytes: 0,
    });
    let err = bad_kv
      .validate_invariants()
      .expect_err("kv_cache per-layer sum mismatch must fail");
    assert!(err.to_string().contains("kv_cache"), "got: {err}");

    // 8. layer_folding mapping repeat_count & original_layer_indices length.
    let mut bad_fold_zero = sample_ir();
    bad_fold_zero.layer_folding.mappings[0].repeat_count = 0;
    let err = bad_fold_zero
      .validate_invariants()
      .expect_err("repeat_count == 0 in mapping must fail");
    assert!(err.to_string().contains("layer_folding"), "got: {err}");

    let mut bad_fold_len = sample_ir();
    bad_fold_len.layer_folding.mappings[0].repeat_count = 3;
    let err = bad_fold_len
      .validate_invariants()
      .expect_err("original_layer_indices len mismatch must fail");
    assert!(err.to_string().contains("layer_folding"), "got: {err}");

    // 9. safetensors.dtype_breakdown conservation when all_shards_parsed == true.
    let make_enr = |all_parsed: bool, dt_bytes: u64, dt_tensors: usize| RepoEnrichment {
      repo_kind: RepoKind::Transformers,
      source: "unit/test".to_owned(),
      files_loaded: vec!["model.safetensors".to_owned()],
      pipeline_class: None,
      diffusers_components: BTreeMap::new(),
      safetensors: Some(SafetensorsAudit {
        sharded: !all_parsed,
        num_shards: if all_parsed { 1 } else { 4 },
        parsed_shards: 1,
        all_shards_parsed: all_parsed,
        total_tensors: 2,
        total_params: 65536,
        total_bytes: 131072,
        index_total_size: None,
        index_size_mismatch_ratio: None,
        dtype_breakdown: vec![SafetensorsDtypeStat {
          dtype: "bfloat16".to_owned(),
          tensor_count: dt_tensors,
          param_count: 65536,
          bytes: dt_bytes,
        }],
        matched_traced_weights: 1,
        fused_or_packed_traced_weights: 0,
        tied_traced_weights: 0,
        missing_traced_weights: vec![],
        coverage: None,
        header_sha256: None,
        quant_aux_tensor_count: 0,
        quant_aux_elements: None,
        quant_aux_bytes: None,
        extra_layer_indices: vec![],
        extra_layer_stats: vec![],
        extra_key_prefixes: BTreeMap::new(),
        sample_extra_keys: vec![],
        checkpoint_prefix: String::new(),
        lm_head_tied: None,
        format_metadata: BTreeMap::new(),
      }),
      preprocessor: None,
      video_preprocessor: None,
      generation: None,
      tokenizer: None,
      adapter: None,
    };

    for (parsed, elements, bytes, valid) in [
      (true, 1, 4, true),
      (false, 1, 4, false),
      (true, 65537, 4, false),
      (true, 1, 131073, false),
    ] {
      let mut ir = sample_ir();
      let mut enrichment = make_enr(parsed, 131072, 2);
      let sf = enrichment.safetensors.as_mut().expect("checkpoint");
      sf.quant_aux_tensor_count = 1;
      sf.quant_aux_elements = Some(elements);
      sf.quant_aux_bytes = Some(bytes);
      ir.enrichment = Some(enrichment);
      assert_eq!(ir.validate_invariants().is_ok(), valid);
    }

    let mut bad_sf_bytes = sample_ir();
    bad_sf_bytes.enrichment = Some(make_enr(true, 999, 2));
    let err = bad_sf_bytes
      .validate_invariants()
      .expect_err("all_shards_parsed dtype_breakdown bytes mismatch must fail");
    assert!(err.to_string().contains("dtype_breakdown"), "got: {err}");

    let mut bad_sf_tensors = sample_ir();
    bad_sf_tensors.enrichment = Some(make_enr(true, 131072, 1));
    let err = bad_sf_tensors
      .validate_invariants()
      .expect_err("all_shards_parsed dtype_breakdown tensor_count mismatch must fail");
    assert!(err.to_string().contains("dtype_breakdown"), "got: {err}");

    let mut partial_sf = sample_ir();
    partial_sf.enrichment = Some(make_enr(false, 65536, 1));
    partial_sf
      .validate_invariants()
      .expect("partial-shard safetensors allows subset dtype_breakdown");

    let mut good_sf = sample_ir();
    good_sf.enrichment = Some(make_enr(true, 131072, 2));
    good_sf
      .validate_invariants()
      .expect("conserving all_shards_parsed dtype_breakdown passes");
  }
}
