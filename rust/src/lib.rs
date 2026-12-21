//! Strongly-typed Rust `GraphIR` contract and optional PyO3 FFI bridge for `llm-dag-tracer`.
//!
//! - With default features (`pyo3`), callers can invoke the Python zero-weight meta tracer
//!   in-process and receive strictly-validated [`GraphIr`] values.
//! - With `default-features = false`, this crate compiles as pure Rust (including `wasm32`)
//!   with zero Python dependency so downstream viewers or auditors can deserialize `graph_ir.json`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

pub mod atlas;
pub mod diff;
pub mod evidence;
pub mod schema;

#[cfg(feature = "pyo3")]
pub mod ffi;

pub use atlas::{
  AtlasGraphDigest, AtlasKvCacheBrief, AtlasOpCount, AtlasPreprocessorDigest,
  AtlasSafetensorsDigest, AtlasSummary, AtlasSummaryOptions, AtlasTopFlopsOp, AtlasWeightAudit,
  AtlasWeightSample, FOLDABLE_LAYER_TOKENS, NON_FOLDED_PARENT_MARKERS, aggregate_top_flops_ops,
  build_atlas_summary, normalize_folded_namespace, redact_source_file,
};
pub use diff::{
  DiffReport, DiffSideHeader, DirectoryDiffReport, DirectoryGraphEntry, DtypeBytesDelta,
  FieldChange, KeyedGraphDiff, NumericDelta, OpChangeStatus, OpCountDelta, diff_graph_sets,
  diff_graphs, graph_pair_key,
};
pub use schema::{
  AdapterInfo, BufferStats, CheckpointWeightStatus, ComponentKind, Edge, ExportStrategy,
  ExtraLayerStat, GenerationInfo, Granularity, GraphIr, GraphSummary, KvCacheKind, KvCacheSummary,
  LayerFoldingInfo, LayerGroupMapping, ModelMetadata, NodeKind, OpNode, ParamBreakdown,
  PreprocessorInfo, QuantizationInfo, RepoEnrichment, RepoKind, SCHEMA_VERSION, SafetensorsAudit,
  SafetensorsDtypeStat, Seq2SeqParams, TensorRole, TensorSpec, TokenizerInfo, TraceConfig,
  TraceMode, WeightCoverage, WeightKind, WeightSpec,
};

#[cfg(feature = "pyo3")]
pub use ffi::{
  discover_components, ensure_venv_site_packages, extract_bundle, extract_bundle_from_arch,
  extract_bundle_from_config_json, extract_components_model_explorer_json,
  extract_from_config_json, extract_from_config_json_raw, extract_graph,
  extract_model_explorer_from_config_json, extract_model_explorer_json, graph_ir_json_schema,
  list_builtin_architectures, probe_repository_report, set_preferred_venv,
};

/// Built-in `transformers` architecture registry entry returned by [`list_builtin_architectures`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuiltinArchitecture {
  pub model_type: String,
  pub class_name: String,
  pub config_class: Option<String>,
  pub families: Vec<String>,
}

/// Lightweight repository classification and traceable sub-component listing
/// returned by [`discover_components`] (without running `torch.export`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentDiscovery {
  pub source: String,
  pub repo_kind: RepoKind,
  pub pipeline_class: Option<String>,
  pub lerobot_policy_type: Option<String>,
  pub base_model: Option<String>,
  pub components: Vec<String>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub warnings: Vec<String>,
}

/// Lightweight `config.json` summary surfaced by [`RepoProbeReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeConfigSummary {
  #[serde(default)]
  pub model_type: Option<String>,
  #[serde(default)]
  pub architectures: Vec<String>,
  #[serde(default)]
  pub dtype: Option<String>,
  #[serde(default)]
  pub hidden_size: Option<usize>,
  #[serde(default)]
  pub num_hidden_layers: Option<usize>,
  #[serde(default)]
  pub vocab_size: Option<usize>,
  #[serde(default)]
  pub max_position_embeddings: Option<usize>,
  #[serde(default)]
  pub quantization: Option<QuantizationInfo>,
}

/// Standalone zero-weight safetensors header summary for one checkpoint root/subdir.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProbeSafetensorsSummary {
  pub subdir: String,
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
  pub quant_aux_tensor_count: usize,
  #[serde(default)]
  pub quant_aux_elements: Option<u64>,
  #[serde(default)]
  pub quant_aux_bytes: Option<u64>,
  #[serde(default)]
  pub dtype_breakdown: Vec<SafetensorsDtypeStat>,
  #[serde(default)]
  pub format_metadata: BTreeMap<String, String>,
}

/// Comprehensive zero-weight repository inspection report returned by `probe_repository_report`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoProbeReport {
  pub source: String,
  pub hub: String,
  #[serde(default)]
  pub revision: Option<String>,
  pub repo_kind: RepoKind,
  #[serde(default)]
  pub pipeline_class: Option<String>,
  #[serde(default)]
  pub lerobot_policy_type: Option<String>,
  #[serde(default)]
  pub is_jax_only: bool,
  #[serde(default)]
  pub missing_model_type_keys: Vec<String>,
  pub file_count: usize,
  #[serde(default)]
  pub gguf_files: Vec<String>,
  #[serde(default)]
  pub diffusers_components: BTreeMap<String, String>,
  #[serde(default)]
  pub traceable_components: Vec<String>,
  #[serde(default)]
  pub base_model: Option<String>,
  #[serde(default)]
  pub config_summary: Option<ProbeConfigSummary>,
  #[serde(default)]
  pub safetensors: Vec<ProbeSafetensorsSummary>,
  #[serde(default)]
  pub preprocessor: Option<PreprocessorInfo>,
  #[serde(default)]
  pub video_preprocessor: Option<PreprocessorInfo>,
  #[serde(default)]
  pub tokenizer: Option<TokenizerInfo>,
  #[serde(default)]
  pub generation: Option<GenerationInfo>,
  #[serde(default)]
  pub adapter: Option<AdapterInfo>,
  #[serde(default)]
  pub files_loaded: Vec<String>,
  #[serde(default)]
  pub warnings: Vec<String>,
}

/// Options controlling a single-pass multi-mode / multi-format extraction bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleOptions {
  pub modes: Vec<TraceMode>,
  pub component: String,
  pub trace: TraceOptions,
  pub model_id: Option<String>,
  pub include_ir: bool,
  pub include_model_explorer: bool,
  pub include_node_data: bool,
  pub compact: bool,
  pub redirect_stdout_to_stderr: bool,
}

impl Default for BundleOptions {
  fn default() -> Self {
    Self {
      modes: vec![TraceMode::Prefill],
      component: "text".to_owned(),
      trace: TraceOptions::default(),
      model_id: None,
      include_ir: true,
      include_model_explorer: true,
      include_node_data: false,
      compact: false,
      redirect_stdout_to_stderr: false,
    }
  }
}

/// Validated single-pass extraction output pairing deserialized [`GraphIr`] values
/// with serialized JSON strings ready for file or stdout output.
#[derive(Debug, Clone)]
pub struct ExtractedBundle {
  pub irs: Vec<GraphIr>,
  pub irs_json: Vec<String>,
  pub model_explorer_json: Option<String>,
  pub node_data_flops_json: Option<String>,
  pub node_data_activation_bytes_json: Option<String>,
}

/// Tracing parameters passed across the PyO3 boundary to `llm_dag_tracer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceOptions {
  pub mode: TraceMode,
  pub component: ComponentKind,
  pub granularity: Granularity,
  pub batch_size: usize,
  pub seq_len: usize,
  pub cache_len: usize,
  pub fold_layers: bool,
  pub dtype: Option<String>,
  pub attn_implementation: String,
  pub trust_remote_code: bool,
  pub enrich: bool,
  pub all_shards: bool,
  pub base_model: Option<String>,
  pub height: Option<usize>,
  pub width: Option<usize>,
  pub num_frames: Option<usize>,
}

impl Default for TraceOptions {
  fn default() -> Self {
    Self {
      mode: TraceMode::Prefill,
      component: ComponentKind::Text,
      granularity: Granularity::Module,
      batch_size: 1,
      seq_len: 16,
      cache_len: 128,
      fold_layers: true,
      dtype: None,
      attn_implementation: "sdpa".to_owned(),
      trust_remote_code: false,
      enrich: true,
      all_shards: false,
      base_model: None,
      height: None,
      width: None,
      num_frames: None,
    }
  }
}

/// Errors produced by `GraphIR` deserialization, validation, or PyO3 invocation.
#[derive(Debug, thiserror::Error)]
pub enum TracerError {
  #[error("Model Evidence validation failed at {0}")]
  Evidence(String),

  #[error("JSON serialization/deserialization failed: {0}")]
  Json(#[from] serde_json::Error),

  #[error("unsupported GraphIR schema_version: expected {expected}, found {found}")]
  UnsupportedSchemaVersion { expected: u32, found: u32 },

  #[error("GraphIR integrity violation: {0}")]
  IntegrityViolation(String),

  #[cfg(feature = "pyo3")]
  #[error("Python virtualenv site-packages not found under '{0}'")]
  VenvNotFound(String),

  #[cfg(feature = "pyo3")]
  #[error("Python tracer call failed: {0}")]
  Python(String),
}
