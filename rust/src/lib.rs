//! Strongly-typed Rust `GraphIR` contract and optional PyO3 FFI bridge for `llm-dag-tracer`.
//!
//! - With default features (`pyo3`), callers can invoke the Python zero-weight meta tracer
//!   in-process and receive strictly-validated [`GraphIr`] values.
//! - With `default-features = false`, this crate compiles as pure Rust (including `wasm32`)
//!   with zero Python dependency so downstream viewers or auditors can deserialize `graph_ir.json`.

pub mod schema;

#[cfg(feature = "pyo3")]
pub mod ffi;

pub use schema::{
  AdapterInfo, CheckpointWeightStatus, ComponentKind, Edge, ExportStrategy, GenerationInfo,
  Granularity, GraphIr, GraphSummary, LayerFoldingInfo, LayerGroupMapping, ModelMetadata, NodeKind,
  OpNode, PreprocessorInfo, QuantizationInfo, RepoEnrichment, RepoKind, SCHEMA_VERSION,
  SafetensorsAudit, SafetensorsDtypeStat, TensorRole, TensorSpec, TokenizerInfo, TraceConfig,
  TraceMode, WeightKind, WeightSpec,
};

#[cfg(feature = "pyo3")]
pub use ffi::{
  ensure_venv_site_packages, extract_components_model_explorer_json, extract_from_config_json,
  extract_from_config_json_raw, extract_graph, extract_model_explorer_from_config_json,
  extract_model_explorer_json, graph_ir_json_schema,
};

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
