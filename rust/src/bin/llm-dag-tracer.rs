//! Native Rust CLI for `llm-dag-tracer` (Scheme A: embedded CPython via PyO3).
//!
//! Pure-Rust commands (`validate`, `inspect`) never initialize CPython or PyTorch,
//! completing in milliseconds. Tracing commands (`extract`, `components`, `schema`)
//! lazily initialize the linked CPython interpreter against the configured virtualenv.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::Serialize;

use llm_dag_tracer_rs::{
  BundleOptions, CheckpointWeightStatus, ExportStrategy, ExtraLayerStat, GenerationInfo,
  Granularity, GraphIr, GraphSummary, KvCacheKind, NodeKind, ParamBreakdown, PreprocessorInfo,
  QuantizationInfo, RepoKind, RepoProbeReport, SCHEMA_VERSION, SafetensorsAudit,
  SafetensorsDtypeStat, TokenizerInfo, TraceMode, TraceOptions, discover_components,
  extract_bundle, extract_bundle_from_arch, extract_bundle_from_config_json, graph_ir_json_schema,
  list_builtin_architectures, probe_repository_report, set_preferred_venv,
};

#[derive(Debug, Parser)]
#[command(
  name = "llm-dag-tracer",
  version,
  about = "Zero-weight Hugging Face multi-modality architecture DAG & per-op shape extractor."
)]
struct Cli {
  /// Override Python virtualenv directory containing `llm_dag_tracer` and `torch`
  /// (also respects `LLM_DAG_TRACER_VENV` and `VIRTUAL_ENV`).
  #[arg(long, global = true, value_name = "DIR")]
  venv: Option<PathBuf>,

  #[command(subcommand)]
  command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
  /// Trace a Hugging Face repo ID, local directory, or raw config.json into GraphIR / Model Explorer JSON.
  Extract(Box<ExtractArgs>),
  /// List traceable sub-components for a repository without running `torch.export`.
  Components(ComponentsArgs),
  /// Inspect repository kind, components, quantization, safetensors bytes/dtypes, and auxiliary metadata with zero weight downloads.
  Probe(ProbeArgs),
  /// List built-in `transformers` architectures available for `extract --arch`.
  Archs(ArchsArgs),
  /// Export the versioned GraphIR JSON Schema (for serde / TypeScript codegen & validation).
  Schema(SchemaArgs),
  /// Validate GraphIR JSON file(s) (or `-` for stdin) in pure Rust without starting Python.
  Validate(ValidateArgs),
  /// Print a human or JSON summary of GraphIR JSON file(s) (or `-` for stdin) without starting Python.
  Inspect(InspectArgs),
  /// Compare two GraphIR JSON files (architecture, params, FLOPs, ops, KV cache, checkpoints) in pure Rust.
  Diff(DiffArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliMode {
  Prefill,
  Decode,
  Both,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliGranularity {
  Module,
  Aten,
}

impl From<CliGranularity> for Granularity {
  fn from(value: CliGranularity) -> Self {
    match value {
      CliGranularity::Module => Self::Module,
      CliGranularity::Aten => Self::Aten,
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliAttnImpl {
  Sdpa,
  Eager,
}

impl CliAttnImpl {
  fn as_str(self) -> &'static str {
    match self {
      Self::Sdpa => "sdpa",
      Self::Eager => "eager",
    }
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
  Both,
  Ir,
  #[value(name = "model-explorer")]
  ModelExplorer,
}

#[derive(Debug, Args)]
struct ExtractArgs {
  /// Hugging Face repo ID (e.g. Qwen/Qwen2.5-7B-Instruct), local dir, or config.json path.
  #[arg(
    required_unless_present_any = ["from_config", "arch"],
    conflicts_with_all = ["from_config", "arch"]
  )]
  model: Option<String>,

  /// Read raw inline `config.json` from a file path or `-` (stdin) instead of a repo ID.
  #[arg(long, value_name = "PATH|-", conflicts_with_all = ["model", "arch"])]
  from_config: Option<String>,

  /// Trace a built-in `transformers` architecture directly using its default config
  /// (accepts `model_type` like `llama` or class name like `LlamaForCausalLM`).
  #[arg(long, value_name = "NAME", conflicts_with_all = ["model", "from_config"])]
  arch: Option<String>,

  /// Model identifier label to attach when using `--from-config` or `--arch`.
  #[arg(long)]
  model_id: Option<String>,

  /// Output directory for generated JSON files (ignored with `--stdout`).
  #[arg(short = 'o', long, default_value = "out")]
  out_dir: PathBuf,

  /// Execution mode to trace.
  #[arg(long, value_enum, default_value_t = CliMode::Prefill)]
  mode: CliMode,

  /// Sub-model component to trace (e.g. auto, text, vision, audio, encoder, decoder,
  /// transformer, unet, vae, vae_encoder, vae_decoder, text_encoder_2, or `all`).
  #[arg(long, default_value = "auto")]
  component: String,

  /// Operator granularity: collapse leaf modules or emit raw ATen ops.
  #[arg(long, value_enum, default_value_t = CliGranularity::Module)]
  granularity: CliGranularity,

  /// Batch size for symbolic tracing.
  #[arg(long, default_value_t = 1)]
  batch_size: usize,

  /// Sequence length for prefill mode.
  #[arg(long, default_value_t = 16)]
  seq_len: usize,

  /// Past KV cache length for decode mode.
  #[arg(long, default_value_t = 128)]
  cache_len: usize,

  /// Trace all layers without representative-layer folding.
  #[arg(long)]
  no_fold_layers: bool,

  /// Override model dtype (e.g. bfloat16, float16, float32).
  #[arg(long)]
  dtype: Option<String>,

  /// Attention implementation for tracing.
  #[arg(long, value_enum, default_value_t = CliAttnImpl::Sdpa)]
  attn_impl: CliAttnImpl,

  /// Allow custom modeling code from Hugging Face repos.
  #[arg(long)]
  trust_remote_code: bool,

  /// Which JSON outputs to emit.
  #[arg(long, value_enum, default_value_t = OutputFormat::Both)]
  format: OutputFormat,

  /// Write minified JSON without indentation.
  #[arg(long)]
  compact: bool,

  /// Also export Model Explorer NodeData heatmap overlays (FLOPs and activation bytes).
  #[arg(long)]
  with_node_data: bool,

  /// Skip zero-weight auxiliary repo probing (safetensors headers, preprocessor/tokenizer/generation configs).
  #[arg(long)]
  no_enrich: bool,

  /// When falling back to per-shard HTTP Range reads, parse all shards instead of only representative shards.
  #[arg(long)]
  all_shards: bool,

  /// Override base model repo ID or local dir when tracing a PEFT/LoRA adapter repo.
  #[arg(long)]
  base_model: Option<String>,

  /// Target image/video pixel height for Diffusers latent sizing.
  #[arg(long)]
  height: Option<usize>,

  /// Target image/video pixel width for Diffusers latent sizing.
  #[arg(long)]
  width: Option<usize>,

  /// Target video frame count or audio diffusion latent length.
  #[arg(long)]
  num_frames: Option<usize>,

  /// Emit raw JSON directly to stdout without writing files (requires `--format ir` or `--format model-explorer`).
  #[arg(long)]
  stdout: bool,

  /// Emit a machine-readable JSON manifest (metrics + written file paths) to stdout.
  #[arg(long)]
  json_summary: bool,

  /// Suppress human-readable summary lines.
  #[arg(short = 'q', long)]
  quiet: bool,
}

#[derive(Debug, Args)]
struct ComponentsArgs {
  /// Hugging Face repo ID or local model directory.
  model: String,

  /// Override base model repo ID or local dir for a PEFT/LoRA adapter repo.
  #[arg(long)]
  base_model: Option<String>,

  /// Allow custom modeling code when inspecting config.json.
  #[arg(long)]
  trust_remote_code: bool,

  /// Output full discovery metadata (`repo_kind`, `pipeline_class`, `components`) as JSON.
  #[arg(long)]
  json: bool,

  /// Write minified JSON (with `--json`).
  #[arg(long, requires = "json")]
  compact: bool,
}

#[derive(Debug, Args)]
struct ProbeArgs {
  /// Hugging Face repo ID, ModelScope URL / `modelscope:owner/repo`, or local directory.
  model: String,

  /// Explicit base model repo ID or local path when probing a PEFT adapter repo.
  #[arg(long)]
  base_model: Option<String>,

  /// Range-read every safetensors shard header even when a remote repo has > 8 shards.
  #[arg(long)]
  all_shards: bool,

  /// Allow executing custom model config code from a repository.
  #[arg(long)]
  trust_remote_code: bool,

  /// Output the structured probe report as JSON.
  #[arg(long)]
  json: bool,

  /// Write minified JSON (with `--json`).
  #[arg(long, requires = "json")]
  compact: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliArchFamily {
  #[value(name = "causal-lm")]
  CausalLm,
  Seq2seq,
  #[value(name = "masked-lm")]
  MaskedLm,
  Vlm,
  Speech,
  Vision,
  All,
}

impl CliArchFamily {
  fn as_str(self) -> &'static str {
    match self {
      Self::CausalLm => "causal-lm",
      Self::Seq2seq => "seq2seq",
      Self::MaskedLm => "masked-lm",
      Self::Vlm => "vlm",
      Self::Speech => "speech",
      Self::Vision => "vision",
      Self::All => "all",
    }
  }
}

#[derive(Debug, Args)]
struct ArchsArgs {
  /// Filter by AutoModel architecture family.
  #[arg(long, value_enum, default_value_t = CliArchFamily::All)]
  family: CliArchFamily,

  /// Case-insensitive substring filter on `model_type` or `class_name`.
  #[arg(long, value_name = "SUBSTR")]
  filter: Option<String>,

  /// Output matching architectures as a JSON array.
  #[arg(long)]
  json: bool,

  /// Write minified JSON (with `--json`).
  #[arg(long, requires = "json")]
  compact: bool,
}

#[derive(Debug, Args)]
struct SchemaArgs {
  /// Optional file path to write the JSON Schema (prints to stdout if omitted).
  #[arg(short = 'o', long)]
  output: Option<PathBuf>,

  /// Write minified JSON without indentation.
  #[arg(long)]
  compact: bool,
}

#[derive(Debug, Args)]
struct ValidateArgs {
  /// Path(s) to `graph_ir.json`, or `-` to read a single GraphIR from stdin.
  #[arg(required = true)]
  paths: Vec<String>,

  /// Fail if any traced node output contains a dynamic (`-1`) dimension.
  #[arg(long)]
  strict_static: bool,

  /// Fail if `trace.export_strategy` fell back to `draft_export`.
  #[arg(long)]
  strict_export: bool,

  /// Fail if safetensors audit reported any `missing_traced_weights`.
  #[arg(long)]
  strict_weights: bool,

  /// Fail if `trace.warnings` is non-empty.
  #[arg(long)]
  strict_warnings: bool,

  /// Emit structured validation result as JSON to stdout (object for 1 path, array for >1).
  #[arg(long)]
  json: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum WeightFilter {
  All,
  Missing,
  Packed,
  Tied,
}

#[derive(Debug, Args)]
struct InspectArgs {
  /// Path(s) to `graph_ir.json`, or `-` to read a single GraphIR from stdin.
  #[arg(required = true)]
  paths: Vec<String>,

  /// Emit structured metrics summary as JSON to stdout (object for 1 path, array for >1).
  #[arg(long, conflicts_with = "atlas_summary")]
  json: bool,

  /// Emit a compact multi-graph L3 verification digest JSON (e.g. `dag_trace.summary.json`).
  #[arg(long, conflicts_with = "json")]
  atlas_summary: bool,

  /// Print the 9-bucket functional `param_breakdown` table (human mode).
  #[arg(long, conflicts_with_all = ["json", "atlas_summary"])]
  breakdown: bool,

  /// Print operator frequency table sorted by count (human mode, capped by `--limit`).
  #[arg(long, conflicts_with_all = ["json", "atlas_summary"])]
  ops: bool,

  /// Print Top-N FLOPs operators aggregated across folded layers (human mode, capped by `--limit`).
  #[arg(long, conflicts_with_all = ["json", "atlas_summary"])]
  top_flops: bool,

  /// Print traced weights filtered by checkpoint audit status (human mode, capped by `--limit`).
  #[arg(
    long,
    value_enum,
    num_args = 0..=1,
    default_missing_value = "all",
    conflicts_with_all = ["json", "atlas_summary"]
  )]
  weights: Option<WeightFilter>,

  /// Maximum rows printed by `--ops`, `--top-flops`, and `--weights` (default: 15).
  #[arg(long, default_value_t = 15)]
  limit: usize,

  /// Maximum aggregated Top-FLOPs operator rows per graph (with `--atlas-summary`).
  #[arg(long, default_value_t = 12, requires = "atlas_summary")]
  top_ops: usize,

  /// Maximum representative weight rows per graph (with `--atlas-summary`).
  #[arg(long, default_value_t = 16, requires = "atlas_summary")]
  sample_weights: usize,

  /// Optional reproducible CLI command recorded in `--atlas-summary` provenance.
  #[arg(long, requires = "atlas_summary")]
  cli_command: Option<String>,

  /// Optional file path to write JSON output (with `--json` or `--atlas-summary`).
  #[arg(short = 'o', long)]
  output: Option<PathBuf>,

  /// Write minified JSON (with `--json` or `--atlas-summary`).
  #[arg(long)]
  compact: bool,
}

#[derive(Debug, Args)]
struct DiffArgs {
  /// Left (baseline) `graph_ir.json` path (or `-` for stdin).
  left: String,

  /// Right (candidate) `graph_ir.json` path (or `-` for stdin).
  right: String,

  /// Emit structured diff report as JSON to stdout.
  #[arg(long)]
  json: bool,

  /// Write minified JSON (with `--json`).
  #[arg(long, requires = "json")]
  compact: bool,

  /// Exit with code 1 when any architectural, numeric, operator, or checkpoint drift is detected.
  #[arg(long)]
  fail_on_drift: bool,
}

enum CliError {
  Usage(String),
  Runtime(String),
  /// Exit with code 1 without emitting an extra stderr message (already reported via `--json`).
  SilentFailure,
  BrokenPipe,
}

impl From<llm_dag_tracer_rs::TracerError> for CliError {
  fn from(err: llm_dag_tracer_rs::TracerError) -> Self {
    Self::Runtime(err.to_string())
  }
}

impl From<serde_json::Error> for CliError {
  fn from(err: serde_json::Error) -> Self {
    Self::Runtime(format!("JSON error: {err}"))
  }
}

#[derive(Debug, Serialize)]
struct SafetensorsBrief {
  sharded: bool,
  num_shards: usize,
  parsed_shards: usize,
  total_tensors: usize,
  total_bytes: u64,
  index_total_size: Option<u64>,
  index_size_mismatch_ratio: Option<f64>,
  matched_traced_weights: usize,
  fused_or_packed_traced_weights: usize,
  tied_traced_weights: usize,
  missing_traced_weights_count: usize,
  extra_layer_stats: Vec<ExtraLayerStat>,
  checkpoint_prefix: String,
}

#[derive(Debug, Serialize)]
struct AdapterBrief {
  peft_type: String,
  base_model_name_or_path: Option<String>,
  r: Option<u64>,
  lora_alpha: Option<f64>,
  matched_traced_nodes: usize,
  matched_full_modules: usize,
  estimated_trainable_params: u64,
  adapter_safetensors_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
struct GraphBrief {
  schema_version: u32,
  model_id: String,
  model_type: String,
  architectures: Vec<String>,
  component: String,
  dtype: String,
  max_position_embeddings: Option<usize>,
  rope_theta: Option<f64>,
  rope_scaling: Option<BTreeMap<String, serde_json::Value>>,
  mode: TraceMode,
  granularity: Granularity,
  export_strategy: ExportStrategy,
  folded: bool,
  original_num_layers: usize,
  traced_num_layers: usize,
  weights_count: usize,
  has_dynamic_dims: bool,
  summary: GraphSummary,
  repo_kind: Option<RepoKind>,
  pipeline_class: Option<String>,
  safetensors: Option<SafetensorsBrief>,
  adapter: Option<AdapterBrief>,
  warnings: Vec<String>,
}

impl GraphBrief {
  fn from_ir(ir: &GraphIr) -> Self {
    let repo_kind = ir.enrichment.as_ref().map(|e| e.repo_kind);
    let pipeline_class = ir
      .enrichment
      .as_ref()
      .and_then(|e| e.pipeline_class.clone());
    let safetensors = ir
      .enrichment
      .as_ref()
      .and_then(|e| e.safetensors.as_ref())
      .map(|s| SafetensorsBrief {
        sharded: s.sharded,
        num_shards: s.num_shards,
        parsed_shards: s.parsed_shards,
        total_tensors: s.total_tensors,
        total_bytes: s.total_bytes,
        index_total_size: s.index_total_size,
        index_size_mismatch_ratio: s.index_size_mismatch_ratio,
        matched_traced_weights: s.matched_traced_weights,
        fused_or_packed_traced_weights: s.fused_or_packed_traced_weights,
        tied_traced_weights: s.tied_traced_weights,
        missing_traced_weights_count: s.missing_traced_weights.len(),
        extra_layer_stats: s.extra_layer_stats.clone(),
        checkpoint_prefix: s.checkpoint_prefix.clone(),
      });
    let adapter = ir
      .enrichment
      .as_ref()
      .and_then(|e| e.adapter.as_ref())
      .map(|a| AdapterBrief {
        peft_type: a.peft_type.clone(),
        base_model_name_or_path: a.base_model_name_or_path.clone(),
        r: a.r,
        lora_alpha: a.lora_alpha,
        matched_traced_nodes: a.matched_traced_nodes,
        matched_full_modules: a.matched_full_modules,
        estimated_trainable_params: a.estimated_trainable_params,
        adapter_safetensors_bytes: a.adapter_safetensors_bytes,
      });
    Self {
      schema_version: ir.schema_version,
      model_id: ir.model.model_id.clone(),
      model_type: ir.model.model_type.clone(),
      architectures: ir.model.architectures.clone(),
      component: ir.model.component.clone(),
      dtype: ir.model.dtype.clone(),
      max_position_embeddings: ir.model.max_position_embeddings,
      rope_theta: ir.model.rope_theta,
      rope_scaling: ir.model.rope_scaling.clone(),
      mode: ir.trace.mode,
      granularity: ir.trace.granularity,
      export_strategy: ir.trace.export_strategy,
      folded: ir.layer_folding.folded,
      original_num_layers: ir.layer_folding.original_num_layers,
      traced_num_layers: ir.layer_folding.traced_num_layers,
      weights_count: ir.weights.len(),
      has_dynamic_dims: ir.has_dynamic_dims(),
      summary: ir.summary.clone(),
      repo_kind,
      pipeline_class,
      safetensors,
      adapter,
      warnings: ir.trace.warnings.clone(),
    }
  }
}

#[derive(Debug, Serialize)]
struct WrittenFiles {
  ir: Vec<String>,
  model_explorer: Option<String>,
  node_data_flops: Option<String>,
  node_data_activation_bytes: Option<String>,
}

#[derive(Debug, Serialize)]
struct ExtractManifest {
  graphs: Vec<GraphBrief>,
  files: WrittenFiles,
}

#[derive(Debug, Serialize)]
struct ValidationReport {
  valid: bool,
  path: String,
  schema_version: Option<u32>,
  model_id: Option<String>,
  component: Option<String>,
  mode: Option<TraceMode>,
  export_strategy: Option<ExportStrategy>,
  num_ops: Option<usize>,
  num_edges: Option<usize>,
  weights_count: Option<usize>,
  has_dynamic_dims: Option<bool>,
  missing_traced_weights_count: Option<usize>,
  warnings_count: Option<usize>,
  error: Option<String>,
}

impl ValidationReport {
  fn failed(path: String, error: String) -> Self {
    Self {
      valid: false,
      path,
      schema_version: None,
      model_id: None,
      component: None,
      mode: None,
      export_strategy: None,
      num_ops: None,
      num_edges: None,
      weights_count: None,
      has_dynamic_dims: None,
      missing_traced_weights_count: None,
      warnings_count: None,
      error: Some(error),
    }
  }
}

fn write_stdout_line(text: &str) -> Result<(), CliError> {
  let mut out = io::stdout().lock();
  let res = writeln!(out, "{text}").and_then(|()| out.flush());
  match res {
    Ok(()) => Ok(()),
    Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Err(CliError::BrokenPipe),
    Err(err) => Err(CliError::Runtime(format!(
      "failed writing to stdout: {err}"
    ))),
  }
}

fn write_json_file(path: &Path, content: &str) -> Result<(), CliError> {
  if let Some(parent) = path.parent()
    && !parent.as_os_str().is_empty()
  {
    fs::create_dir_all(parent).map_err(|err| {
      CliError::Runtime(format!(
        "failed creating directory '{}': {err}",
        parent.display()
      ))
    })?;
  }
  let mut file = fs::File::create(path)
    .map_err(|err| CliError::Runtime(format!("failed creating '{}': {err}", path.display())))?;
  file
    .write_all(content.as_bytes())
    .and_then(|()| {
      if content.ends_with('\n') {
        Ok(())
      } else {
        file.write_all(b"\n")
      }
    })
    .map_err(|err| CliError::Runtime(format!("failed writing '{}': {err}", path.display())))
}

fn read_text_or_stdin(path: &str) -> Result<String, CliError> {
  if path == "-" {
    let mut buf = String::new();
    io::stdin()
      .read_to_string(&mut buf)
      .map_err(|err| CliError::Runtime(format!("failed reading stdin: {err}")))?;
    return Ok(buf);
  }
  fs::read_to_string(path)
    .map_err(|err| CliError::Runtime(format!("failed reading '{path}': {err}")))
}

fn format_count(count: u64) -> String {
  if count >= 1_000_000_000 {
    format!("{:.2}B", count as f64 / 1_000_000_000.0)
  } else if count >= 1_000_000 {
    format!("{:.2}M", count as f64 / 1_000_000.0)
  } else if count >= 1_000 {
    format!("{:.2}K", count as f64 / 1_000.0)
  } else {
    count.to_string()
  }
}

fn format_bytes(nbytes: u64) -> String {
  const KIB: f64 = 1024.0;
  const MIB: f64 = 1024.0 * 1024.0;
  const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
  let val = nbytes as f64;
  if val >= GIB {
    format!("{:.2} GiB", val / GIB)
  } else if val >= MIB {
    format!("{:.2} MiB", val / MIB)
  } else if val >= KIB {
    format!("{:.2} KiB", val / KIB)
  } else {
    format!("{nbytes} B")
  }
}

fn format_flops(flops: u64) -> String {
  if flops >= 1_000_000_000_000 {
    format!("{:.2} TFLOPs", flops as f64 / 1_000_000_000_000.0)
  } else if flops >= 1_000_000_000 {
    format!("{:.2} GFLOPs", flops as f64 / 1_000_000_000.0)
  } else if flops >= 1_000_000 {
    format!("{:.2} MFLOPs", flops as f64 / 1_000_000.0)
  } else if flops >= 1_000 {
    format!("{:.2} KFLOPs", flops as f64 / 1_000.0)
  } else {
    format!("{flops} FLOPs")
  }
}

fn format_theta(theta: f64) -> String {
  if theta.is_finite() && theta.fract() == 0.0 {
    format!("{theta:.0}")
  } else {
    format!("{theta}")
  }
}

fn format_rope_scaling_brief(rs: &BTreeMap<String, serde_json::Value>) -> String {
  if !rs.is_empty() && rs.values().all(serde_json::Value::is_object) {
    let keys: Vec<&str> = rs.keys().map(String::as_str).collect();
    return format!("per-layer({})", keys.join(","));
  }
  let mut parts = Vec::new();
  if let Some(rt) = rs.get("rope_type").and_then(serde_json::Value::as_str) {
    parts.push(rt.to_owned());
  }
  if let Some(factor) = rs.get("factor") {
    parts.push(format!("factor={factor}"));
  }
  if let Some(prf) = rs.get("partial_rotary_factor") {
    parts.push(format!("partial={prf}"));
  }
  if parts.is_empty() {
    "custom".to_owned()
  } else {
    parts.join(" ")
  }
}

fn export_strategy_label(strategy: ExportStrategy) -> &'static str {
  match strategy {
    ExportStrategy::ExportNonStrict => "export_non_strict",
    ExportStrategy::ExportStrict => "export_strict",
    ExportStrategy::DraftExport => "draft_export",
  }
}

fn write_ir_summary<W: Write>(w: &mut W, ir: &GraphIr) -> io::Result<()> {
  let m = &ir.model;
  let s = &ir.summary;
  let f = &ir.layer_folding;
  writeln!(
    w,
    "[{}/{}] {} ({}, {}, {})",
    ir.trace.mode.as_str(),
    ir.trace.granularity.as_str(),
    m.model_id,
    m.model_type,
    m.component,
    m.dtype
  )?;
  writeln!(
    w,
    "  layers: {} traced / {} total (folded={})",
    f.traced_num_layers, f.original_num_layers, f.folded
  )?;
  if let (Some(act_excl), Some(act_incl)) = (
    s.active_param_count_excl_embedding,
    s.active_param_count_incl_embedding,
  ) && act_incl < s.full_param_count
  {
    writeln!(
      w,
      "  params: {} ({}) full | {} traced | active {} excl-emb / {} incl-emb",
      format_count(s.full_param_count),
      format_bytes(s.full_param_bytes),
      format_count(s.traced_param_count),
      format_count(act_excl),
      format_count(act_incl)
    )?;
  } else {
    writeln!(
      w,
      "  params: {} ({}) full | {} traced",
      format_count(s.full_param_count),
      format_bytes(s.full_param_bytes),
      format_count(s.traced_param_count)
    )?;
  }
  let mut ctx_parts = Vec::new();
  if let Some(max_pos) = m.max_position_embeddings {
    ctx_parts.push(format!("max_pos={max_pos}"));
  }
  if let Some(theta) = m.rope_theta {
    ctx_parts.push(format!("rope_theta={}", format_theta(theta)));
  }
  if let Some(rs) = &m.rope_scaling {
    ctx_parts.push(format!("rope={}", format_rope_scaling_brief(rs)));
  }
  if !ctx_parts.is_empty() {
    writeln!(w, "  ctx   : {}", ctx_parts.join(" | "))?;
  }
  if let Some(kv) = &s.kv_cache {
    if kv.fixed_state_bytes > 0 {
      writeln!(
        w,
        "  kv    : {} | {} elems/tok ({}/tok) | fixed {}",
        kv.cache_kind.as_str(),
        kv.total_elems_per_token,
        format_bytes(kv.total_bytes_per_token),
        format_bytes(kv.fixed_state_bytes)
      )?;
    } else {
      writeln!(
        w,
        "  kv    : {} | {} elems/tok ({}/tok)",
        kv.cache_kind.as_str(),
        kv.total_elems_per_token,
        format_bytes(kv.total_bytes_per_token)
      )?;
    }
  }
  if let Some(q) = &m.quantization {
    let mut details = Vec::new();
    if let Some(fmt) = &q.fmt {
      details.push(fmt.clone());
    }
    if let Some(bits) = q.bits {
      details.push(format!("{bits}-bit"));
    }
    if let Some(gs) = q.group_size {
      details.push(format!("group={gs}"));
    }
    if let Some(block) = &q.weight_block_size {
      let joined = block
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
      details.push(format!("block=[{joined}]"));
    }
    if let Some(act) = &q.activation_scheme {
      details.push(format!("act={act}"));
    }
    let desc = if details.is_empty() {
      q.quant_method.clone()
    } else {
      format!("{} ({})", q.quant_method, details.join(", "))
    };
    if let Some(est) = s.estimated_quantized_param_bytes {
      writeln!(w, "  quant : {desc} | est. {}", format_bytes(est))?;
    } else {
      writeln!(w, "  quant : {desc}")?;
    }
  }
  writeln!(
    w,
    "  graph : {} ops, {} nodes, {} edges, {} weights [{}]",
    s.num_ops,
    s.num_nodes,
    s.num_edges,
    ir.weights.len(),
    export_strategy_label(ir.trace.export_strategy)
  )?;
  if s.full_flops > 0 {
    writeln!(
      w,
      "  flops : {} full | {} traced | act {} traced",
      format_flops(s.full_flops),
      format_flops(s.traced_flops),
      format_bytes(s.traced_activation_bytes)
    )?;
  }
  if !f.mappings.is_empty() {
    let arch_desc = f
      .mappings
      .iter()
      .map(|mp| format!("{} x{}", mp.archetype, mp.repeat_count))
      .collect::<Vec<_>>()
      .join(", ");
    writeln!(w, "  blocks: {arch_desc}")?;
  }
  if let Some(enr) = &ir.enrichment {
    if let Some(pipe) = &enr.pipeline_class {
      writeln!(
        w,
        "  pipe  : {} ({} pipeline entries)",
        pipe,
        enr.diffusers_components.len()
      )?;
    }
    if let Some(sf) = &enr.safetensors {
      let shard_label = if sf.sharded {
        format!("{}/{} shards", sf.parsed_shards, sf.num_shards)
      } else {
        "single-file".to_owned()
      };
      let mismatch_note = sf
        .index_size_mismatch_ratio
        .map(|r| format!(" [index mismatch {r:.3}x]"))
        .unwrap_or_default();
      writeln!(
        w,
        "  ckpt  : {} ({}, {} tensors | matched={} packed={} tied={} missing={}){mismatch_note}",
        format_bytes(sf.total_bytes),
        shard_label,
        sf.total_tensors,
        sf.matched_traced_weights,
        sf.fused_or_packed_traced_weights,
        sf.tied_traced_weights,
        sf.missing_traced_weights.len()
      )?;
      if !sf.extra_layer_stats.is_empty() {
        let extra = sf
          .extra_layer_stats
          .iter()
          .take(6)
          .map(|el| {
            if el.non_aux_param_count > 0 || el.bytes > 0 {
              format!(
                "{} ({} tensors, {} params, {})",
                el.prefix,
                el.tensor_count,
                format_count(el.non_aux_param_count),
                format_bytes(el.bytes)
              )
            } else {
              format!("{} ({} tensors)", el.prefix, el.tensor_count)
            }
          })
          .collect::<Vec<_>>()
          .join(", ");
        writeln!(w, "  extra : {extra}")?;
      } else if !sf.extra_key_prefixes.is_empty() {
        let extra = sf
          .extra_key_prefixes
          .iter()
          .take(6)
          .map(|(k, v)| format!("{k} ({v} tensors)"))
          .collect::<Vec<_>>()
          .join(", ");
        writeln!(w, "  extra : {extra}")?;
      }
    }
    if let Some(pre) = &enr.preprocessor {
      writeln!(w, "  prep  : {}", format_preprocessor_summary(pre))?;
    }
    if let Some(vpre) = &enr.video_preprocessor {
      writeln!(w, "  vprep : {}", format_preprocessor_summary(vpre))?;
    }
    if let Some(tok) = &enr.tokenizer {
      let mut parts = Vec::new();
      if let Some(cls) = &tok.tokenizer_class {
        parts.push(cls.clone());
      }
      if let Some(max_len) = tok.model_max_length {
        parts.push(format!("max_len={max_len}"));
      }
      if tok.added_tokens_count > 0 {
        parts.push(format!("added={}", tok.added_tokens_count));
      }
      if tok.has_chat_template {
        parts.push("chat_template".to_owned());
      }
      if !parts.is_empty() {
        writeln!(w, "  tok   : {}", parts.join(", "))?;
      }
    }
    if let Some(gen_cfg) = &enr.generation {
      let gen_str = format_generation_summary(gen_cfg);
      if !gen_str.is_empty() {
        writeln!(w, "  gen   : {gen_str}")?;
      }
    }
    if let Some(ad) = &enr.adapter {
      let mut parts = vec![ad.peft_type.clone()];
      if let Some(r) = ad.r {
        parts.push(format!("r={r}"));
      }
      if let Some(alpha) = ad.lora_alpha {
        parts.push(format!("alpha={alpha}"));
      }
      parts.push(format!(
        "matched={}/{} (+{} params)",
        ad.matched_traced_nodes,
        ad.matched_full_modules,
        format_count(ad.estimated_trainable_params)
      ));
      if let Some(bytes) = ad.adapter_safetensors_bytes {
        parts.push(format_bytes(bytes));
      }
      writeln!(w, "  lora  : {}", parts.join(", "))?;
    }
  }
  Ok(())
}

fn format_preprocessor_summary(pre: &PreprocessorInfo) -> String {
  let mut parts: Vec<String> = Vec::new();
  if let Some(kind) = pre
    .image_processor_type
    .as_deref()
    .or(pre.feature_extractor_type.as_deref())
    .or(pre.processor_class.as_deref())
  {
    parts.push(kind.to_owned());
  }
  if pre.min_pixels.is_some() || pre.max_pixels.is_some() {
    let min_s = pre
      .min_pixels
      .map_or_else(|| "?".to_owned(), |v| v.to_string());
    let max_s = pre
      .max_pixels
      .map_or_else(|| "?".to_owned(), |v| v.to_string());
    parts.push(format!("pixels={min_s}..{max_s}"));
  } else if !pre.size.is_empty() {
    let size_str = pre
      .size
      .values()
      .map(u64::to_string)
      .collect::<Vec<_>>()
      .join("x");
    parts.push(format!("size={size_str}"));
  }
  if let Some(patch) = pre.patch_size {
    parts.push(format!("patch={patch}"));
  }
  if let Some(merge) = pre.merge_size {
    parts.push(format!("merge={merge}"));
  }
  if let Some(sr) = pre.sampling_rate {
    parts.push(format!("sr={sr}Hz"));
  }
  if let Some(feats) = pre.feature_size {
    parts.push(format!("feats={feats}"));
  }
  if parts.is_empty() {
    pre.source_file.clone()
  } else {
    parts.join(", ")
  }
}

fn format_generation_summary(gen_cfg: &GenerationInfo) -> String {
  let mut parts: Vec<String> = Vec::new();
  if let Some(do_sample) = gen_cfg.do_sample {
    parts.push(format!("sample={do_sample}"));
  }
  if let Some(temp) = gen_cfg.temperature {
    parts.push(format!("temp={temp}"));
  }
  if let Some(top_p) = gen_cfg.top_p {
    parts.push(format!("top_p={top_p}"));
  }
  if let Some(top_k) = gen_cfg.top_k {
    parts.push(format!("top_k={top_k}"));
  }
  if !gen_cfg.eos_token_id.is_empty() {
    let eos = gen_cfg
      .eos_token_id
      .iter()
      .map(i64::to_string)
      .collect::<Vec<_>>()
      .join(", ");
    parts.push(format!("eos=[{eos}]"));
  }
  parts.join(", ")
}

fn ir_output_filename(ir: &GraphIr, is_all: bool, multi_mode: bool) -> String {
  let mode = ir.trace.mode.as_str();
  if is_all && multi_mode {
    format!("graph_ir_{}_{mode}.json", ir.model.component)
  } else if is_all {
    format!("graph_ir_{}.json", ir.model.component)
  } else if multi_mode {
    format!("graph_ir_{mode}.json")
  } else {
    "graph_ir.json".to_owned()
  }
}

fn format_json_array(items: &[String], compact: bool) -> String {
  if compact {
    format!("[{}]", items.join(","))
  } else {
    let indented = items
      .iter()
      .map(|item| {
        item
          .lines()
          .map(|line| format!("  {line}"))
          .collect::<Vec<_>>()
          .join("\n")
      })
      .collect::<Vec<_>>()
      .join(",\n");
    format!("[\n{indented}\n]")
  }
}

fn apply_venv(venv: Option<&Path>) -> Result<(), CliError> {
  if let Some(dir) = venv {
    set_preferred_venv(dir)?;
  }
  Ok(())
}

fn run_extract(venv: Option<&Path>, args: ExtractArgs) -> Result<(), CliError> {
  if args.stdout {
    if args.format == OutputFormat::Both {
      return Err(CliError::Usage(
        "--stdout requires --format ir or --format model-explorer (cannot stream both to stdout)"
          .to_owned(),
      ));
    }
    if args.with_node_data {
      return Err(CliError::Usage(
        "--stdout cannot be combined with --with-node-data (write to --out-dir instead)".to_owned(),
      ));
    }
    if args.json_summary {
      return Err(CliError::Usage(
        "--stdout cannot be combined with --json-summary".to_owned(),
      ));
    }
  }

  let modes = match args.mode {
    CliMode::Prefill => vec![TraceMode::Prefill],
    CliMode::Decode => vec![TraceMode::Decode],
    CliMode::Both => vec![TraceMode::Prefill, TraceMode::Decode],
  };

  let include_ir = matches!(args.format, OutputFormat::Both | OutputFormat::Ir);
  let include_model_explorer = matches!(
    args.format,
    OutputFormat::Both | OutputFormat::ModelExplorer
  );
  let machine_stdout = args.stdout || args.json_summary;

  let bundle_opts = BundleOptions {
    modes: modes.clone(),
    component: args.component.clone(),
    trace: TraceOptions {
      mode: modes[0],
      granularity: args.granularity.into(),
      batch_size: args.batch_size,
      seq_len: args.seq_len,
      cache_len: args.cache_len,
      fold_layers: !args.no_fold_layers,
      dtype: args.dtype.clone(),
      attn_implementation: args.attn_impl.as_str().to_owned(),
      trust_remote_code: args.trust_remote_code,
      enrich: !args.no_enrich,
      all_shards: args.all_shards,
      base_model: args.base_model.clone(),
      height: args.height,
      width: args.width,
      num_frames: args.num_frames,
      ..TraceOptions::default()
    },
    model_id: args.model_id.clone(),
    include_ir,
    include_model_explorer,
    include_node_data: args.with_node_data,
    compact: args.compact,
    redirect_stdout_to_stderr: machine_stdout,
  };

  if args.model_id.is_some() && args.from_config.is_none() && args.arch.is_none() {
    return Err(CliError::Usage(
      "--model-id requires --from-config or --arch".to_owned(),
    ));
  }

  apply_venv(venv)?;

  let bundle = if let Some(cfg_path) = &args.from_config {
    let raw_cfg = read_text_or_stdin(cfg_path)?;
    extract_bundle_from_config_json(&raw_cfg, &bundle_opts)?
  } else if let Some(arch_name) = &args.arch {
    extract_bundle_from_arch(arch_name, &bundle_opts)?
  } else if let Some(model) = &args.model {
    extract_bundle(model, &bundle_opts)?
  } else {
    return Err(CliError::Usage(
      "one of <MODEL>, --from-config <PATH|->, or --arch <NAME> is required".to_owned(),
    ));
  };

  let print_human_to_stderr = machine_stdout;
  if !args.quiet && !args.json_summary {
    for ir in &bundle.irs {
      let mut buf = Vec::new();
      if write_ir_summary(&mut buf, ir).is_ok() {
        let text = String::from_utf8_lossy(&buf);
        if print_human_to_stderr {
          let _ = io::stderr().lock().write_all(text.as_bytes());
        } else {
          let mut out = io::stdout().lock();
          if let Err(err) = out.write_all(text.as_bytes()) {
            if err.kind() == io::ErrorKind::BrokenPipe {
              return Err(CliError::BrokenPipe);
            }
            return Err(CliError::Runtime(format!(
              "failed writing to stdout: {err}"
            )));
          }
        }
      }
    }
  }

  for ir in &bundle.irs {
    for warn in &ir.trace.warnings {
      let _ = writeln!(io::stderr().lock(), "  warning: {warn}");
    }
  }

  if args.stdout {
    match args.format {
      OutputFormat::Ir => {
        if bundle.irs_json.len() == 1 {
          write_stdout_line(&bundle.irs_json[0])?;
        } else {
          write_stdout_line(&format_json_array(&bundle.irs_json, args.compact))?;
        }
      }
      OutputFormat::ModelExplorer => {
        let me = bundle.model_explorer_json.as_deref().ok_or_else(|| {
          CliError::Runtime("missing model_explorer_json in extracted bundle".to_owned())
        })?;
        write_stdout_line(me)?;
      }
      OutputFormat::Both => {
        // Rejected above before invoking Python.
        return Err(CliError::Usage(
          "--stdout requires --format ir or --format model-explorer".to_owned(),
        ));
      }
    }
    return Ok(());
  }

  fs::create_dir_all(&args.out_dir).map_err(|err| {
    CliError::Runtime(format!(
      "failed creating output directory '{}': {err}",
      args.out_dir.display()
    ))
  })?;

  let is_all = args.component == "all";
  let multi_mode = modes.len() > 1;
  let mut written = WrittenFiles {
    ir: Vec::new(),
    model_explorer: None,
    node_data_flops: None,
    node_data_activation_bytes: None,
  };

  if include_ir {
    for (ir, raw_ir) in bundle.irs.iter().zip(bundle.irs_json.iter()) {
      let path = args
        .out_dir
        .join(ir_output_filename(ir, is_all, multi_mode));
      write_json_file(&path, raw_ir)?;
      let display = path.display().to_string();
      if !args.quiet && !args.json_summary {
        write_stdout_line(&format!("  wrote : {display}"))?;
      }
      written.ir.push(display);
    }
  }

  if include_model_explorer {
    let me = bundle.model_explorer_json.as_deref().ok_or_else(|| {
      CliError::Runtime("missing model_explorer_json in extracted bundle".to_owned())
    })?;
    let path = args.out_dir.join("model_explorer.json");
    write_json_file(&path, me)?;
    let display = path.display().to_string();
    if !args.quiet && !args.json_summary {
      write_stdout_line(&format!("  wrote : {display}"))?;
    }
    written.model_explorer = Some(display);
  }

  if args.with_node_data {
    let flops = bundle.node_data_flops_json.as_deref().ok_or_else(|| {
      CliError::Runtime("missing node_data_flops_json in extracted bundle".to_owned())
    })?;
    let flops_path = args.out_dir.join("node_data_flops.json");
    write_json_file(&flops_path, flops)?;
    let flops_display = flops_path.display().to_string();

    let act = bundle
      .node_data_activation_bytes_json
      .as_deref()
      .ok_or_else(|| {
        CliError::Runtime("missing node_data_activation_bytes_json in extracted bundle".to_owned())
      })?;
    let act_path = args.out_dir.join("node_data_activation_bytes.json");
    write_json_file(&act_path, act)?;
    let act_display = act_path.display().to_string();

    if !args.quiet && !args.json_summary {
      write_stdout_line(&format!("  wrote : {flops_display}"))?;
      write_stdout_line(&format!("  wrote : {act_display}"))?;
    }
    written.node_data_flops = Some(flops_display);
    written.node_data_activation_bytes = Some(act_display);
  }

  if args.json_summary {
    let manifest = ExtractManifest {
      graphs: bundle.irs.iter().map(GraphBrief::from_ir).collect(),
      files: written,
    };
    let text = if args.compact {
      serde_json::to_string(&manifest)?
    } else {
      serde_json::to_string_pretty(&manifest)?
    };
    write_stdout_line(&text)?;
  }

  Ok(())
}

fn run_components(venv: Option<&Path>, args: ComponentsArgs) -> Result<(), CliError> {
  apply_venv(venv)?;
  let info = discover_components(
    &args.model,
    args.base_model.as_deref(),
    args.trust_remote_code,
    args.json,
  )?;
  if args.json {
    let text = if args.compact {
      serde_json::to_string(&info)?
    } else {
      serde_json::to_string_pretty(&info)?
    };
    write_stdout_line(&text)?;
  } else {
    for comp in &info.components {
      write_stdout_line(comp)?;
    }
  }
  Ok(())
}

fn run_archs(venv: Option<&Path>, args: ArchsArgs) -> Result<(), CliError> {
  apply_venv(venv)?;
  let mut entries = list_builtin_architectures(args.family.as_str(), args.json)?;
  if let Some(needle) = &args.filter {
    let low = needle.to_lowercase();
    entries.retain(|item| {
      item.model_type.to_lowercase().contains(&low) || item.class_name.to_lowercase().contains(&low)
    });
  }
  if args.json {
    let text = if args.compact {
      serde_json::to_string(&entries)?
    } else {
      serde_json::to_string_pretty(&entries)?
    };
    write_stdout_line(&text)?;
  } else {
    for item in &entries {
      write_stdout_line(&format!(
        "{:<32} {:<44} [{}]",
        item.model_type,
        item.class_name,
        item.families.join(",")
      ))?;
    }
  }
  Ok(())
}

fn run_schema(venv: Option<&Path>, args: SchemaArgs) -> Result<(), CliError> {
  apply_venv(venv)?;
  let schema = graph_ir_json_schema()?;
  let text = if args.compact {
    serde_json::to_string(&schema)?
  } else {
    serde_json::to_string_pretty(&schema)?
  };
  if let Some(out_path) = args.output {
    write_json_file(&out_path, &text)?;
  } else {
    write_stdout_line(&text)?;
  }
  Ok(())
}

fn validate_single_path(
  path: &str,
  args: &ValidateArgs,
) -> Result<(ValidationReport, Option<String>), CliError> {
  let raw = match read_text_or_stdin(path) {
    Ok(text) => text,
    Err(CliError::Runtime(msg)) => {
      return Ok((ValidationReport::failed(path.to_owned(), msg), None));
    }
    Err(other) => return Err(other),
  };

  let parsed = GraphIr::from_json_str(&raw).and_then(|ir| {
    ir.validate_invariants()?;
    Ok(ir)
  });

  match parsed {
    Ok(ir) => {
      let has_dyn = ir.has_dynamic_dims();
      let missing_weights = ir
        .enrichment
        .as_ref()
        .and_then(|e| e.safetensors.as_ref())
        .map(|s| s.missing_traced_weights.len());
      let warnings_count = ir.trace.warnings.len();

      let mut strict_errors = Vec::new();
      if args.strict_static && has_dyn {
        strict_errors
          .push("GraphIR contains dynamic (-1) output dimensions (--strict-static)".to_owned());
      }
      if args.strict_export && ir.trace.export_strategy == ExportStrategy::DraftExport {
        strict_errors
          .push("GraphIR used draft_export fallback strategy (--strict-export)".to_owned());
      }
      if args.strict_weights
        && let Some(miss) = missing_weights
        && miss > 0
      {
        strict_errors.push(format!(
          "safetensors audit reported {miss} missing_traced_weights (--strict-weights)"
        ));
      }
      if args.strict_warnings && warnings_count > 0 {
        strict_errors.push(format!(
          "GraphIR contains {warnings_count} trace warning(s) (--strict-warnings)"
        ));
      }

      let strict_err = (!strict_errors.is_empty()).then(|| strict_errors.join("; "));
      let valid = strict_err.is_none();
      let ok_line = valid.then(|| {
        format!(
          "OK: {} ({}, {}, {} ops, {} edges, {} weights, dynamic_dims={})",
          ir.model.model_id,
          ir.model.component,
          ir.trace.mode.as_str(),
          ir.summary.num_ops,
          ir.summary.num_edges,
          ir.weights.len(),
          has_dyn
        )
      });
      let report = ValidationReport {
        valid,
        path: path.to_owned(),
        schema_version: Some(ir.schema_version),
        model_id: Some(ir.model.model_id),
        component: Some(ir.model.component),
        mode: Some(ir.trace.mode),
        export_strategy: Some(ir.trace.export_strategy),
        num_ops: Some(ir.summary.num_ops),
        num_edges: Some(ir.summary.num_edges),
        weights_count: Some(ir.weights.len()),
        has_dynamic_dims: Some(has_dyn),
        missing_traced_weights_count: missing_weights,
        warnings_count: Some(warnings_count),
        error: strict_err,
      };
      Ok((report, ok_line))
    }
    Err(err) => Ok((
      ValidationReport::failed(path.to_owned(), err.to_string()),
      None,
    )),
  }
}

fn run_validate(args: ValidateArgs) -> Result<(), CliError> {
  if args.paths.len() > 1 && args.paths.iter().any(|p| p == "-") {
    return Err(CliError::Usage(
      "stdin ('-') can only be used when validating a single path".to_owned(),
    ));
  }

  let mut reports = Vec::with_capacity(args.paths.len());
  let mut ok_lines = Vec::with_capacity(args.paths.len());
  for path in &args.paths {
    let (report, ok_line) = validate_single_path(path, &args)?;
    reports.push(report);
    ok_lines.push(ok_line);
  }

  let all_valid = reports.iter().all(|r| r.valid);

  if args.json {
    let text = if reports.len() == 1 {
      serde_json::to_string_pretty(&reports[0])?
    } else {
      serde_json::to_string_pretty(&reports)?
    };
    write_stdout_line(&text)?;
    return if all_valid {
      Ok(())
    } else {
      Err(CliError::SilentFailure)
    };
  }

  if reports.len() == 1 {
    if let Some(line) = &ok_lines[0] {
      write_stdout_line(line)?;
      return Ok(());
    }
    let msg = reports[0]
      .error
      .clone()
      .unwrap_or_else(|| "validation failed".to_owned());
    return Err(CliError::Runtime(msg));
  }

  for (report, ok_line) in reports.iter().zip(ok_lines.iter()) {
    if let Some(line) = ok_line {
      write_stdout_line(line)?;
    } else {
      let msg = report.error.as_deref().unwrap_or("validation failed");
      let _ = writeln!(io::stderr().lock(), "FAIL: {}: {msg}", report.path);
    }
  }
  if all_valid {
    Ok(())
  } else {
    Err(CliError::SilentFailure)
  }
}

const FOLDABLE_LAYER_TOKENS: &[&str] = &[
  "layers",
  "layer",
  "h",
  "blocks",
  "block",
  "transformer_blocks",
  "single_transformer_blocks",
  "decoder_layers",
  "encoder_layers",
  "enc_layers",
  "dec_layers",
  "resblocks",
  "stages",
  "double_blocks",
  "single_blocks",
  "attentions",
  "ffns",
  "layer_norm1",
  "layer_norm2",
];

const NON_FOLDED_PARENT_MARKERS: &[&str] = &[
  "seanet",
  "quantizer",
  "feature_extractor",
  "conv_layers",
  "subsampling",
  "adapter",
];

#[derive(Debug, Serialize)]
struct AtlasOpCount {
  op: String,
  count: usize,
}

#[derive(Debug, Serialize)]
struct AtlasTopFlopsOp {
  label: String,
  op: String,
  namespace: String,
  repeat_count: usize,
  traced_flops: u64,
  full_flops: u64,
  share_pct: f64,
  #[serde(skip_serializing_if = "String::is_empty")]
  source_file: String,
  #[serde(skip_serializing_if = "is_zero_u32")]
  source_line: u32,
}

#[derive(Debug, Serialize)]
struct AtlasWeightSample {
  fqn: String,
  shape: Vec<i64>,
  dtype: String,
  numel: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  checkpoint_dtype: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  checkpoint_status: Option<CheckpointWeightStatus>,
}

#[derive(Debug, Serialize)]
struct AtlasWeightAudit {
  matched: usize,
  fused_or_packed: usize,
  tied: usize,
  missing: usize,
  sample_weights: Vec<AtlasWeightSample>,
}

#[derive(Debug, Serialize)]
struct AtlasKvCacheBrief {
  cache_kind: KvCacheKind,
  total_elems_per_token: u64,
  total_bytes_per_token: u64,
  fixed_state_bytes: u64,
}

#[derive(Debug, Serialize)]
struct AtlasSafetensorsDigest {
  sharded: bool,
  num_shards: usize,
  parsed_shards: usize,
  all_shards_parsed: bool,
  total_tensors: usize,
  total_params: u64,
  total_bytes: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  index_total_size: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  index_size_mismatch_ratio: Option<f64>,
  quant_aux_tensor_count: usize,
  dtype_breakdown: Vec<SafetensorsDtypeStat>,
  #[serde(skip_serializing_if = "Vec::is_empty")]
  extra_layer_stats: Vec<ExtraLayerStat>,
}

#[derive(Debug, Serialize)]
struct AtlasPreprocessorDigest {
  source_file: String,
  #[serde(skip_serializing_if = "Option::is_none")]
  processor_class: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  image_processor_type: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  feature_extractor_type: Option<String>,
  #[serde(skip_serializing_if = "BTreeMap::is_empty")]
  size: BTreeMap<String, u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  min_pixels: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  max_pixels: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  patch_size: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  temporal_patch_size: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  merge_size: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  sampling_rate: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  feature_size: Option<u64>,
}

#[derive(Debug, Serialize)]
struct AtlasGraphDigest {
  component: String,
  mode: TraceMode,
  granularity: Granularity,
  dtype: String,
  batch_size: usize,
  seq_len: usize,
  cache_len: usize,
  export_strategy: ExportStrategy,
  has_dynamic_dims: bool,
  folded: bool,
  original_num_layers: usize,
  traced_num_layers: usize,
  num_ops: usize,
  num_edges: usize,
  weights_count: usize,
  full_param_count: u64,
  #[serde(skip_serializing_if = "Option::is_none")]
  active_param_count_excl_embedding: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  active_param_count_incl_embedding: Option<u64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  param_breakdown: Option<ParamBreakdown>,
  #[serde(skip_serializing_if = "Option::is_none")]
  max_position_embeddings: Option<usize>,
  #[serde(skip_serializing_if = "Option::is_none")]
  rope_theta: Option<f64>,
  #[serde(skip_serializing_if = "Option::is_none")]
  rope_scaling: Option<BTreeMap<String, serde_json::Value>>,
  #[serde(skip_serializing_if = "Option::is_none")]
  kv_cache: Option<AtlasKvCacheBrief>,
  traced_flops: u64,
  full_flops: u64,
  traced_activation_bytes: u64,
  full_activation_bytes: u64,
  op_counts: Vec<AtlasOpCount>,
  top_flops_ops: Vec<AtlasTopFlopsOp>,
  #[serde(skip_serializing_if = "Option::is_none")]
  weight_audit: Option<AtlasWeightAudit>,
}

#[derive(Debug, Serialize)]
struct AtlasSummary {
  schema_version: u32,
  model_id: String,
  model_type: String,
  #[serde(skip_serializing_if = "Vec::is_empty")]
  architectures: Vec<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  repo_kind: Option<RepoKind>,
  #[serde(skip_serializing_if = "Option::is_none")]
  pipeline_class: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  tracer_version: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  torch_version: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  transformers_version: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  cli_command: Option<String>,
  #[serde(skip_serializing_if = "Option::is_none")]
  tokenizer: Option<TokenizerInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  generation: Option<GenerationInfo>,
  #[serde(skip_serializing_if = "Option::is_none")]
  preprocessor: Option<AtlasPreprocessorDigest>,
  #[serde(skip_serializing_if = "Option::is_none")]
  safetensors: Option<AtlasSafetensorsDigest>,
  graphs: Vec<AtlasGraphDigest>,
}

fn is_zero_u32(val: &u32) -> bool {
  *val == 0
}

fn redact_source_file(raw: &str) -> String {
  let trimmed = raw.trim();
  if trimmed.is_empty() {
    return String::new();
  }
  let norm = trimmed.replace('\\', "/");
  for marker in ["/site-packages/", "/dist-packages/"] {
    if let Some((_, tail)) = norm.rsplit_once(marker)
      && !tail.is_empty()
    {
      return tail.to_owned();
    }
  }
  for pkg in ["/transformers/", "/diffusers/", "/lerobot/", "/torch/"] {
    if let Some((_, tail)) = norm.rsplit_once(pkg)
      && !tail.is_empty()
    {
      let prefix = pkg.trim_start_matches('/');
      return format!("{prefix}{tail}");
    }
  }
  let looks_abs = norm.starts_with('/')
    || (norm.len() >= 3 && norm.as_bytes()[1] == b':' && norm.as_bytes()[2] == b'/');
  if looks_abs {
    norm
      .rsplit('/')
      .find(|seg| !seg.is_empty())
      .unwrap_or(&norm)
      .to_owned()
  } else {
    norm
  }
}

fn normalize_folded_namespace(namespace: &str) -> String {
  if namespace.is_empty() {
    return String::new();
  }
  let parts: Vec<&str> = namespace.split('/').collect();
  let mut out: Vec<String> = Vec::with_capacity(parts.len());
  let mut saw_layers = false;
  for (pos, seg) in parts.iter().enumerate() {
    if let Some((token, suffix)) = seg.rsplit_once('.')
      && FOLDABLE_LAYER_TOKENS.contains(&token)
      && !suffix.is_empty()
      && suffix.bytes().all(|b| b.is_ascii_digit())
    {
      let parent_low = if pos > 0 {
        parts[pos - 1].to_ascii_lowercase()
      } else {
        String::new()
      };
      let is_nested_sub = (token == "block" || token == "layer") && saw_layers;
      let is_non_folded = NON_FOLDED_PARENT_MARKERS
        .iter()
        .any(|m| parent_low.contains(m));
      if is_non_folded && token == "layers" {
        saw_layers = true;
      }
      if !is_nested_sub && !is_non_folded {
        if token == "layers" {
          saw_layers = true;
        }
        out.push(format!("{token}.*"));
        continue;
      }
    }
    out.push((*seg).to_owned());
  }
  out.join("/")
}

fn aggregate_top_flops_ops(ir: &GraphIr, limit: usize) -> Vec<AtlasTopFlopsOp> {
  if limit == 0 || ir.summary.full_flops == 0 {
    return Vec::new();
  }
  type GroupKey = (String, String, String, String, u32);
  let mut grouped: BTreeMap<GroupKey, (usize, u64, u64)> = BTreeMap::new();
  for node in &ir.nodes {
    if node.kind != NodeKind::Op || node.flops == 0 {
      continue;
    }
    let rep = node.repeat_count.unwrap_or(1);
    let norm_ns = normalize_folded_namespace(&node.namespace);
    let src_file = redact_source_file(&node.source_file);
    let key = (
      norm_ns,
      node.label.clone(),
      node.op.clone(),
      src_file,
      node.source_line,
    );
    let entry = grouped.entry(key).or_insert((0, 0, 0));
    entry.0 = entry.0.saturating_add(rep);
    entry.1 = entry.1.saturating_add(node.flops);
    entry.2 = entry
      .2
      .saturating_add(node.flops.saturating_mul(rep as u64));
  }
  let total = ir.summary.full_flops as f64;
  let mut rows: Vec<AtlasTopFlopsOp> = grouped
    .into_iter()
    .map(
      |(
        (namespace, label, op, source_file, source_line),
        (repeat_count, traced_flops, full_flops),
      )| {
        let share_pct = ((full_flops as f64) * 10_000.0 / total).round() / 100.0;
        AtlasTopFlopsOp {
          label,
          op,
          namespace,
          repeat_count,
          traced_flops,
          full_flops,
          share_pct,
          source_file,
          source_line,
        }
      },
    )
    .collect();
  rows.sort_by(|a, b| {
    b.full_flops
      .cmp(&a.full_flops)
      .then_with(|| a.namespace.cmp(&b.namespace))
      .then_with(|| a.op.cmp(&b.op))
  });
  rows.truncate(limit);
  rows
}

fn weight_status_rank(status: Option<CheckpointWeightStatus>) -> u8 {
  match status {
    Some(CheckpointWeightStatus::Missing) => 0,
    Some(CheckpointWeightStatus::FusedOrPacked) => 1,
    Some(CheckpointWeightStatus::Tied) => 2,
    Some(CheckpointWeightStatus::Matched) => 3,
    None => 4,
  }
}

fn build_weight_audit(ir: &GraphIr, sample_limit: usize) -> Option<AtlasWeightAudit> {
  let sf = ir
    .enrichment
    .as_ref()
    .and_then(|e| e.safetensors.as_ref())?;
  let mut candidates: Vec<&llm_dag_tracer_rs::WeightSpec> = ir.weights.iter().collect();
  candidates.sort_by(|a, b| {
    weight_status_rank(a.checkpoint_status)
      .cmp(&weight_status_rank(b.checkpoint_status))
      .then_with(|| b.numel.cmp(&a.numel))
      .then_with(|| a.fqn.cmp(&b.fqn))
  });
  let sample_weights = candidates
    .into_iter()
    .take(sample_limit)
    .map(|w| AtlasWeightSample {
      fqn: w.fqn.clone(),
      shape: w.shape.clone(),
      dtype: w.dtype.clone(),
      numel: w.numel,
      checkpoint_dtype: w.checkpoint_dtype.clone(),
      checkpoint_status: w.checkpoint_status,
    })
    .collect();
  Some(AtlasWeightAudit {
    matched: sf.matched_traced_weights,
    fused_or_packed: sf.fused_or_packed_traced_weights,
    tied: sf.tied_traced_weights,
    missing: sf.missing_traced_weights.len(),
    sample_weights,
  })
}

fn build_safetensors_digest(sf: &SafetensorsAudit) -> AtlasSafetensorsDigest {
  AtlasSafetensorsDigest {
    sharded: sf.sharded,
    num_shards: sf.num_shards,
    parsed_shards: sf.parsed_shards,
    all_shards_parsed: sf.all_shards_parsed,
    total_tensors: sf.total_tensors,
    total_params: sf.total_params,
    total_bytes: sf.total_bytes,
    index_total_size: sf.index_total_size,
    index_size_mismatch_ratio: sf.index_size_mismatch_ratio,
    quant_aux_tensor_count: sf.quant_aux_tensor_count,
    dtype_breakdown: sf.dtype_breakdown.clone(),
    extra_layer_stats: sf.extra_layer_stats.clone(),
  }
}

fn build_preprocessor_digest(pre: &PreprocessorInfo) -> AtlasPreprocessorDigest {
  AtlasPreprocessorDigest {
    source_file: pre.source_file.clone(),
    processor_class: pre.processor_class.clone(),
    image_processor_type: pre.image_processor_type.clone(),
    feature_extractor_type: pre.feature_extractor_type.clone(),
    size: pre.size.clone(),
    min_pixels: pre.min_pixels,
    max_pixels: pre.max_pixels,
    patch_size: pre.patch_size,
    temporal_patch_size: pre.temporal_patch_size,
    merge_size: pre.merge_size,
    sampling_rate: pre.sampling_rate,
    feature_size: pre.feature_size,
  }
}

fn build_atlas_summary(
  irs: &[GraphIr],
  top_ops: usize,
  sample_weights: usize,
  cli_command: Option<String>,
) -> Result<AtlasSummary, CliError> {
  let first = irs
    .first()
    .ok_or_else(|| CliError::Usage("at least one GraphIR path is required".to_owned()))?;
  let repo_kind = irs
    .iter()
    .find_map(|ir| ir.enrichment.as_ref().map(|e| e.repo_kind));
  let pipeline_class = irs.iter().find_map(|ir| {
    ir.enrichment
      .as_ref()
      .and_then(|e| e.pipeline_class.clone())
  });
  let tracer_version = irs
    .iter()
    .find_map(|ir| ir.trace.tracer_version.clone())
    .or_else(|| Some(env!("CARGO_PKG_VERSION").to_owned()));
  let torch_version = irs.iter().find_map(|ir| ir.trace.torch_version.clone());
  let transformers_version = irs
    .iter()
    .find_map(|ir| ir.trace.transformers_version.clone());
  let tokenizer = irs
    .iter()
    .find_map(|ir| ir.enrichment.as_ref().and_then(|e| e.tokenizer.clone()))
    .map(|mut tok| {
      tok.special_tokens.truncate(16);
      tok
    });
  let generation = irs
    .iter()
    .find_map(|ir| ir.enrichment.as_ref().and_then(|e| e.generation.clone()));
  let preprocessor = irs
    .iter()
    .find_map(|ir| {
      ir.enrichment
        .as_ref()
        .and_then(|e| e.preprocessor.as_ref().or(e.video_preprocessor.as_ref()))
    })
    .map(build_preprocessor_digest);
  let safetensors = irs
    .iter()
    .find_map(|ir| ir.enrichment.as_ref().and_then(|e| e.safetensors.as_ref()))
    .map(build_safetensors_digest);

  let graphs = irs
    .iter()
    .map(|ir| {
      let mut op_counts: Vec<AtlasOpCount> = ir
        .summary
        .op_counts
        .iter()
        .map(|(op, &count)| AtlasOpCount {
          op: op.clone(),
          count,
        })
        .collect();
      op_counts.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.op.cmp(&b.op)));
      let kv_cache = ir.summary.kv_cache.as_ref().map(|kv| AtlasKvCacheBrief {
        cache_kind: kv.cache_kind,
        total_elems_per_token: kv.total_elems_per_token,
        total_bytes_per_token: kv.total_bytes_per_token,
        fixed_state_bytes: kv.fixed_state_bytes,
      });
      AtlasGraphDigest {
        component: ir.model.component.clone(),
        mode: ir.trace.mode,
        granularity: ir.trace.granularity,
        dtype: ir.model.dtype.clone(),
        batch_size: ir.trace.batch_size,
        seq_len: ir.trace.seq_len,
        cache_len: ir.trace.cache_len,
        export_strategy: ir.trace.export_strategy,
        has_dynamic_dims: ir.has_dynamic_dims(),
        folded: ir.layer_folding.folded,
        original_num_layers: ir.layer_folding.original_num_layers,
        traced_num_layers: ir.layer_folding.traced_num_layers,
        num_ops: ir.summary.num_ops,
        num_edges: ir.summary.num_edges,
        weights_count: ir.weights.len(),
        full_param_count: ir.summary.full_param_count,
        active_param_count_excl_embedding: ir.summary.active_param_count_excl_embedding,
        active_param_count_incl_embedding: ir.summary.active_param_count_incl_embedding,
        param_breakdown: ir.summary.param_breakdown.clone(),
        max_position_embeddings: ir.model.max_position_embeddings,
        rope_theta: ir.model.rope_theta,
        rope_scaling: ir.model.rope_scaling.clone(),
        kv_cache,
        traced_flops: ir.summary.traced_flops,
        full_flops: ir.summary.full_flops,
        traced_activation_bytes: ir.summary.traced_activation_bytes,
        full_activation_bytes: ir.summary.full_activation_bytes,
        op_counts,
        top_flops_ops: aggregate_top_flops_ops(ir, top_ops),
        weight_audit: build_weight_audit(ir, sample_weights),
      }
    })
    .collect();

  Ok(AtlasSummary {
    schema_version: SCHEMA_VERSION,
    model_id: first.model.model_id.clone(),
    model_type: first.model.model_type.clone(),
    architectures: first.model.architectures.clone(),
    repo_kind,
    pipeline_class,
    tracer_version,
    torch_version,
    transformers_version,
    cli_command,
    tokenizer,
    generation,
    preprocessor,
    safetensors,
    graphs,
  })
}

fn weight_status_label(status: Option<CheckpointWeightStatus>) -> &'static str {
  match status {
    Some(CheckpointWeightStatus::Matched) => "matched",
    Some(CheckpointWeightStatus::FusedOrPacked) => "packed",
    Some(CheckpointWeightStatus::Tied) => "tied",
    Some(CheckpointWeightStatus::Missing) => "missing",
    None => "-",
  }
}

fn write_inspect_details<W: Write>(w: &mut W, ir: &GraphIr, args: &InspectArgs) -> io::Result<()> {
  if args.breakdown {
    writeln!(w, "  param_breakdown:")?;
    if let Some(pb) = &ir.summary.param_breakdown {
      let total = pb.total().max(1) as f64;
      let mut buckets = [
        ("embedding", pb.embedding),
        ("attention_or_ssm", pb.attention_or_ssm),
        ("dense_ffn", pb.dense_ffn),
        ("moe_routed", pb.moe_routed),
        ("moe_shared", pb.moe_shared),
        ("router", pb.router),
        ("norm", pb.norm),
        ("output_head", pb.output_head),
        ("other", pb.other),
      ];
      buckets.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
      for (name, count) in buckets {
        if count == 0 {
          continue;
        }
        let pct = (count as f64) * 100.0 / total;
        writeln!(
          w,
          "    {:<18} {:>10} ({:>6.2}%) [{}]",
          name,
          format_count(count),
          pct,
          count
        )?;
      }
      writeln!(
        w,
        "    {:<18} {:>10} (100.00%) [{}]",
        "total",
        format_count(pb.total()),
        pb.total()
      )?;
    } else {
      writeln!(w, "    (unavailable)")?;
    }
  }

  if args.ops {
    let mut rows: Vec<(&str, usize)> = ir
      .summary
      .op_counts
      .iter()
      .map(|(op, &cnt)| (op.as_str(), cnt))
      .collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    writeln!(
      w,
      "  op_counts ({} unique, {} total ops):",
      rows.len(),
      ir.summary.num_ops
    )?;
    for (op, cnt) in rows.iter().take(args.limit) {
      writeln!(w, "    {:<42} {:>6}", op, cnt)?;
    }
    if rows.len() > args.limit {
      writeln!(w, "    ... (+{} more ops)", rows.len() - args.limit)?;
    }
  }

  if args.top_flops {
    let top = aggregate_top_flops_ops(ir, args.limit);
    writeln!(
      w,
      "  top_flops (full {}):",
      format_flops(ir.summary.full_flops)
    )?;
    if top.is_empty() {
      writeln!(w, "    (no FLOPs recorded)")?;
    } else {
      for (idx, row) in top.iter().enumerate() {
        let loc = if row.source_file.is_empty() {
          String::new()
        } else if row.source_line > 0 {
          format!(" [{}:{}]", row.source_file, row.source_line)
        } else {
          format!(" [{}]", row.source_file)
        };
        let ns = if row.namespace.is_empty() {
          String::new()
        } else {
          format!(" @ {}", row.namespace)
        };
        writeln!(
          w,
          "    {:>2}. {:>12} ({:>5.2}%) x{:<3} {} ({}){ns}{loc}",
          idx + 1,
          format_flops(row.full_flops),
          row.share_pct,
          row.repeat_count,
          row.label,
          row.op
        )?;
      }
    }
  }

  if let Some(filter) = args.weights {
    let filter_name = match filter {
      WeightFilter::All => "all",
      WeightFilter::Missing => "missing",
      WeightFilter::Packed => "packed",
      WeightFilter::Tied => "tied",
    };
    let filtered: Vec<_> = ir
      .weights
      .iter()
      .filter(|wt| match filter {
        WeightFilter::All => true,
        WeightFilter::Missing => wt.checkpoint_status == Some(CheckpointWeightStatus::Missing),
        WeightFilter::Packed => wt.checkpoint_status == Some(CheckpointWeightStatus::FusedOrPacked),
        WeightFilter::Tied => wt.checkpoint_status == Some(CheckpointWeightStatus::Tied),
      })
      .collect();
    writeln!(
      w,
      "  weights [{filter_name}] ({} / {} traced):",
      filtered.len(),
      ir.weights.len()
    )?;
    if filtered.is_empty() {
      writeln!(w, "    (none)")?;
    } else {
      for wt in filtered.iter().take(args.limit) {
        let shp = wt
          .shape
          .iter()
          .map(i64::to_string)
          .collect::<Vec<_>>()
          .join("x");
        let ckpt_dt = wt
          .checkpoint_dtype
          .as_deref()
          .map(|dt| format!(" ckpt:{dt}"))
          .unwrap_or_default();
        writeln!(
          w,
          "    {:<56} {}[{}] [{}]{ckpt_dt}",
          wt.fqn,
          wt.dtype,
          shp,
          weight_status_label(wt.checkpoint_status)
        )?;
      }
      if filtered.len() > args.limit {
        writeln!(w, "    ... (+{} more weights)", filtered.len() - args.limit)?;
      }
    }
  }
  Ok(())
}

fn run_inspect(args: InspectArgs) -> Result<(), CliError> {
  if args.paths.len() > 1 && args.paths.iter().any(|p| p == "-") {
    return Err(CliError::Usage(
      "stdin ('-') cannot be combined with multiple GraphIR paths".to_owned(),
    ));
  }
  if !args.json && !args.atlas_summary && (args.output.is_some() || args.compact) {
    return Err(CliError::Usage(
      "--output and --compact require --json or --atlas-summary".to_owned(),
    ));
  }

  let mut irs = Vec::with_capacity(args.paths.len());
  for path in &args.paths {
    let raw = read_text_or_stdin(path)?;
    let ir = GraphIr::from_json_str(&raw)?;
    ir.validate_invariants()?;
    irs.push(ir);
  }

  if args.atlas_summary {
    let summary = build_atlas_summary(&irs, args.top_ops, args.sample_weights, args.cli_command)?;
    let text = if args.compact {
      serde_json::to_string(&summary)?
    } else {
      serde_json::to_string_pretty(&summary)?
    };
    if let Some(out_path) = args.output {
      write_json_file(&out_path, &text)
    } else {
      write_stdout_line(&text)
    }
  } else if args.json {
    let text = if irs.len() == 1 {
      let brief = GraphBrief::from_ir(&irs[0]);
      if args.compact {
        serde_json::to_string(&brief)?
      } else {
        serde_json::to_string_pretty(&brief)?
      }
    } else {
      let briefs: Vec<GraphBrief> = irs.iter().map(GraphBrief::from_ir).collect();
      if args.compact {
        serde_json::to_string(&briefs)?
      } else {
        serde_json::to_string_pretty(&briefs)?
      }
    };
    if let Some(out_path) = args.output {
      write_json_file(&out_path, &text)
    } else {
      write_stdout_line(&text)
    }
  } else {
    let mut buf = Vec::new();
    for (idx, ir) in irs.iter().enumerate() {
      if idx > 0 {
        writeln!(&mut buf)
          .map_err(|err| CliError::Runtime(format!("failed formatting summary: {err}")))?;
      }
      write_ir_summary(&mut buf, ir)
        .map_err(|err| CliError::Runtime(format!("failed formatting summary: {err}")))?;
      write_inspect_details(&mut buf, ir, &args)
        .map_err(|err| CliError::Runtime(format!("failed formatting details: {err}")))?;
    }
    let mut out = io::stdout().lock();
    match out.write_all(&buf).and_then(|()| out.flush()) {
      Ok(()) => Ok(()),
      Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Err(CliError::BrokenPipe),
      Err(err) => Err(CliError::Runtime(format!(
        "failed writing to stdout: {err}"
      ))),
    }
  }
}

#[derive(Debug, Serialize)]
struct DiffSideHeader {
  path: String,
  model_id: String,
  model_type: String,
  component: String,
  mode: TraceMode,
  granularity: Granularity,
  dtype: String,
  export_strategy: ExportStrategy,
  folded: bool,
  original_num_layers: usize,
  traced_num_layers: usize,
}

impl DiffSideHeader {
  fn from_ir(path: &str, ir: &GraphIr) -> Self {
    Self {
      path: path.to_owned(),
      model_id: ir.model.model_id.clone(),
      model_type: ir.model.model_type.clone(),
      component: ir.model.component.clone(),
      mode: ir.trace.mode,
      granularity: ir.trace.granularity,
      dtype: ir.model.dtype.clone(),
      export_strategy: ir.trace.export_strategy,
      folded: ir.layer_folding.folded,
      original_num_layers: ir.layer_folding.original_num_layers,
      traced_num_layers: ir.layer_folding.traced_num_layers,
    }
  }
}

#[derive(Debug, Serialize)]
struct FieldChange {
  field: String,
  left: String,
  right: String,
}

#[derive(Debug, Serialize)]
struct NumericDelta {
  metric: String,
  left: i128,
  right: i128,
  delta: i128,
  #[serde(skip_serializing_if = "Option::is_none")]
  pct: Option<f64>,
}

#[derive(Debug, Serialize)]
struct OpCountDelta {
  op: String,
  left: usize,
  right: usize,
  delta: isize,
  status: &'static str,
}

#[derive(Debug, Serialize)]
struct DtypeBytesDelta {
  dtype: String,
  left_bytes: u64,
  right_bytes: u64,
  delta_bytes: i128,
  left_tensors: usize,
  right_tensors: usize,
  delta_tensors: isize,
}

#[derive(Debug, Serialize)]
struct DiffReport {
  identical: bool,
  left: DiffSideHeader,
  right: DiffSideHeader,
  metadata_changes: Vec<FieldChange>,
  metrics: Vec<NumericDelta>,
  param_breakdown_changes: Vec<NumericDelta>,
  kv_cache_changes: Vec<FieldChange>,
  op_changes: Vec<OpCountDelta>,
  safetensors_changes: Vec<FieldChange>,
  safetensors_dtype_changes: Vec<DtypeBytesDelta>,
}

fn push_field_change(out: &mut Vec<FieldChange>, field: &str, left: String, right: String) {
  if left != right {
    out.push(FieldChange {
      field: field.to_owned(),
      left,
      right,
    });
  }
}

fn opt_display<T: std::fmt::Display>(val: Option<T>) -> String {
  val.map_or_else(|| "none".to_owned(), |v| v.to_string())
}

fn make_numeric_delta(metric: &str, left: u64, right: u64) -> NumericDelta {
  let l = i128::from(left);
  let r = i128::from(right);
  let delta = r - l;
  let pct = if l == 0 {
    None
  } else {
    Some(((delta as f64) * 100.0 / (l as f64) * 100.0).round() / 100.0)
  };
  NumericDelta {
    metric: metric.to_owned(),
    left: l,
    right: r,
    delta,
    pct,
  }
}

fn build_diff_report(
  left_path: &str,
  left: &GraphIr,
  right_path: &str,
  right: &GraphIr,
) -> DiffReport {
  let mut metadata_changes = Vec::new();
  push_field_change(
    &mut metadata_changes,
    "model_type",
    left.model.model_type.clone(),
    right.model.model_type.clone(),
  );
  push_field_change(
    &mut metadata_changes,
    "component",
    left.model.component.clone(),
    right.model.component.clone(),
  );
  push_field_change(
    &mut metadata_changes,
    "mode",
    left.trace.mode.as_str().to_owned(),
    right.trace.mode.as_str().to_owned(),
  );
  push_field_change(
    &mut metadata_changes,
    "granularity",
    left.trace.granularity.as_str().to_owned(),
    right.trace.granularity.as_str().to_owned(),
  );
  push_field_change(
    &mut metadata_changes,
    "dtype",
    left.model.dtype.clone(),
    right.model.dtype.clone(),
  );
  push_field_change(
    &mut metadata_changes,
    "export_strategy",
    export_strategy_label(left.trace.export_strategy).to_owned(),
    export_strategy_label(right.trace.export_strategy).to_owned(),
  );
  push_field_change(
    &mut metadata_changes,
    "folded",
    left.layer_folding.folded.to_string(),
    right.layer_folding.folded.to_string(),
  );
  push_field_change(
    &mut metadata_changes,
    "original_num_layers",
    left.layer_folding.original_num_layers.to_string(),
    right.layer_folding.original_num_layers.to_string(),
  );
  push_field_change(
    &mut metadata_changes,
    "traced_num_layers",
    left.layer_folding.traced_num_layers.to_string(),
    right.layer_folding.traced_num_layers.to_string(),
  );
  push_field_change(
    &mut metadata_changes,
    "max_position_embeddings",
    opt_display(left.model.max_position_embeddings),
    opt_display(right.model.max_position_embeddings),
  );
  push_field_change(
    &mut metadata_changes,
    "rope_theta",
    opt_display(left.model.rope_theta),
    opt_display(right.model.rope_theta),
  );
  push_field_change(
    &mut metadata_changes,
    "num_experts",
    opt_display(left.model.num_experts),
    opt_display(right.model.num_experts),
  );
  push_field_change(
    &mut metadata_changes,
    "num_experts_per_tok",
    opt_display(left.model.num_experts_per_tok),
    opt_display(right.model.num_experts_per_tok),
  );

  let mut metrics = vec![
    make_numeric_delta(
      "num_ops",
      left.summary.num_ops as u64,
      right.summary.num_ops as u64,
    ),
    make_numeric_delta(
      "num_nodes",
      left.summary.num_nodes as u64,
      right.summary.num_nodes as u64,
    ),
    make_numeric_delta(
      "num_edges",
      left.summary.num_edges as u64,
      right.summary.num_edges as u64,
    ),
    make_numeric_delta(
      "weights_count",
      left.weights.len() as u64,
      right.weights.len() as u64,
    ),
    make_numeric_delta(
      "full_param_count",
      left.summary.full_param_count,
      right.summary.full_param_count,
    ),
    make_numeric_delta(
      "full_param_bytes",
      left.summary.full_param_bytes,
      right.summary.full_param_bytes,
    ),
    make_numeric_delta(
      "traced_param_count",
      left.summary.traced_param_count,
      right.summary.traced_param_count,
    ),
  ];
  if left.summary.active_param_count_excl_embedding.is_some()
    || right.summary.active_param_count_excl_embedding.is_some()
  {
    metrics.push(make_numeric_delta(
      "active_param_count_excl_embedding",
      left.summary.active_param_count_excl_embedding.unwrap_or(0),
      right.summary.active_param_count_excl_embedding.unwrap_or(0),
    ));
  }
  if left.summary.active_param_count_incl_embedding.is_some()
    || right.summary.active_param_count_incl_embedding.is_some()
  {
    metrics.push(make_numeric_delta(
      "active_param_count_incl_embedding",
      left.summary.active_param_count_incl_embedding.unwrap_or(0),
      right.summary.active_param_count_incl_embedding.unwrap_or(0),
    ));
  }
  metrics.push(make_numeric_delta(
    "full_flops",
    left.summary.full_flops,
    right.summary.full_flops,
  ));
  metrics.push(make_numeric_delta(
    "traced_flops",
    left.summary.traced_flops,
    right.summary.traced_flops,
  ));
  metrics.push(make_numeric_delta(
    "full_activation_bytes",
    left.summary.full_activation_bytes,
    right.summary.full_activation_bytes,
  ));
  metrics.push(make_numeric_delta(
    "traced_activation_bytes",
    left.summary.traced_activation_bytes,
    right.summary.traced_activation_bytes,
  ));

  let mut param_breakdown_changes = Vec::new();
  if left.summary.param_breakdown.is_some() || right.summary.param_breakdown.is_some() {
    let lp = left.summary.param_breakdown.clone().unwrap_or_default();
    let rp = right.summary.param_breakdown.clone().unwrap_or_default();
    for (name, lv, rv) in [
      ("embedding", lp.embedding, rp.embedding),
      ("attention_or_ssm", lp.attention_or_ssm, rp.attention_or_ssm),
      ("dense_ffn", lp.dense_ffn, rp.dense_ffn),
      ("moe_routed", lp.moe_routed, rp.moe_routed),
      ("moe_shared", lp.moe_shared, rp.moe_shared),
      ("router", lp.router, rp.router),
      ("norm", lp.norm, rp.norm),
      ("output_head", lp.output_head, rp.output_head),
      ("other", lp.other, rp.other),
    ] {
      if lv != rv {
        param_breakdown_changes.push(make_numeric_delta(name, lv, rv));
      }
    }
  }

  let mut kv_cache_changes = Vec::new();
  if left.summary.kv_cache.is_some() || right.summary.kv_cache.is_some() {
    let lk = left.summary.kv_cache.as_ref();
    let rk = right.summary.kv_cache.as_ref();
    push_field_change(
      &mut kv_cache_changes,
      "cache_kind",
      opt_display(lk.map(|k| k.cache_kind.as_str())),
      opt_display(rk.map(|k| k.cache_kind.as_str())),
    );
    push_field_change(
      &mut kv_cache_changes,
      "total_elems_per_token",
      opt_display(lk.map(|k| k.total_elems_per_token)),
      opt_display(rk.map(|k| k.total_elems_per_token)),
    );
    push_field_change(
      &mut kv_cache_changes,
      "total_bytes_per_token",
      opt_display(lk.map(|k| k.total_bytes_per_token)),
      opt_display(rk.map(|k| k.total_bytes_per_token)),
    );
    push_field_change(
      &mut kv_cache_changes,
      "fixed_state_bytes",
      opt_display(lk.map(|k| k.fixed_state_bytes)),
      opt_display(rk.map(|k| k.fixed_state_bytes)),
    );
  }

  let all_ops: BTreeSet<&str> = left
    .summary
    .op_counts
    .keys()
    .chain(right.summary.op_counts.keys())
    .map(String::as_str)
    .collect();
  let mut op_changes = Vec::new();
  for op in all_ops {
    let lc = left.summary.op_counts.get(op).copied().unwrap_or(0);
    let rc = right.summary.op_counts.get(op).copied().unwrap_or(0);
    if lc != rc {
      let status = if lc == 0 {
        "added"
      } else if rc == 0 {
        "removed"
      } else {
        "changed"
      };
      op_changes.push(OpCountDelta {
        op: op.to_owned(),
        left: lc,
        right: rc,
        delta: (rc as isize) - (lc as isize),
        status,
      });
    }
  }

  let mut safetensors_changes = Vec::new();
  let mut safetensors_dtype_changes = Vec::new();
  let lsf = left
    .enrichment
    .as_ref()
    .and_then(|e| e.safetensors.as_ref());
  let rsf = right
    .enrichment
    .as_ref()
    .and_then(|e| e.safetensors.as_ref());
  if lsf.is_some() || rsf.is_some() {
    push_field_change(
      &mut safetensors_changes,
      "total_bytes",
      opt_display(lsf.map(|s| s.total_bytes)),
      opt_display(rsf.map(|s| s.total_bytes)),
    );
    push_field_change(
      &mut safetensors_changes,
      "total_tensors",
      opt_display(lsf.map(|s| s.total_tensors)),
      opt_display(rsf.map(|s| s.total_tensors)),
    );
    push_field_change(
      &mut safetensors_changes,
      "total_params",
      opt_display(lsf.map(|s| s.total_params)),
      opt_display(rsf.map(|s| s.total_params)),
    );
    push_field_change(
      &mut safetensors_changes,
      "matched_traced_weights",
      opt_display(lsf.map(|s| s.matched_traced_weights)),
      opt_display(rsf.map(|s| s.matched_traced_weights)),
    );
    push_field_change(
      &mut safetensors_changes,
      "fused_or_packed_traced_weights",
      opt_display(lsf.map(|s| s.fused_or_packed_traced_weights)),
      opt_display(rsf.map(|s| s.fused_or_packed_traced_weights)),
    );
    push_field_change(
      &mut safetensors_changes,
      "tied_traced_weights",
      opt_display(lsf.map(|s| s.tied_traced_weights)),
      opt_display(rsf.map(|s| s.tied_traced_weights)),
    );
    push_field_change(
      &mut safetensors_changes,
      "missing_traced_weights_count",
      opt_display(lsf.map(|s| s.missing_traced_weights.len())),
      opt_display(rsf.map(|s| s.missing_traced_weights.len())),
    );
    push_field_change(
      &mut safetensors_changes,
      "index_size_mismatch_ratio",
      opt_display(lsf.and_then(|s| s.index_size_mismatch_ratio)),
      opt_display(rsf.and_then(|s| s.index_size_mismatch_ratio)),
    );

    let l_dt: BTreeMap<&str, &SafetensorsDtypeStat> = lsf
      .map(|s| {
        s.dtype_breakdown
          .iter()
          .map(|d| (d.dtype.as_str(), d))
          .collect()
      })
      .unwrap_or_default();
    let r_dt: BTreeMap<&str, &SafetensorsDtypeStat> = rsf
      .map(|s| {
        s.dtype_breakdown
          .iter()
          .map(|d| (d.dtype.as_str(), d))
          .collect()
      })
      .unwrap_or_default();
    let all_dtypes: BTreeSet<&str> = l_dt.keys().chain(r_dt.keys()).copied().collect();
    for dt in all_dtypes {
      let lb = l_dt.get(dt).map_or(0, |d| d.bytes);
      let rb = r_dt.get(dt).map_or(0, |d| d.bytes);
      let lt = l_dt.get(dt).map_or(0, |d| d.tensor_count);
      let rt = r_dt.get(dt).map_or(0, |d| d.tensor_count);
      if lb != rb || lt != rt {
        safetensors_dtype_changes.push(DtypeBytesDelta {
          dtype: dt.to_owned(),
          left_bytes: lb,
          right_bytes: rb,
          delta_bytes: i128::from(rb) - i128::from(lb),
          left_tensors: lt,
          right_tensors: rt,
          delta_tensors: (rt as isize) - (lt as isize),
        });
      }
    }
  }

  let metrics_changed = metrics.iter().any(|m| m.delta != 0);
  let identical = metadata_changes.is_empty()
    && !metrics_changed
    && param_breakdown_changes.is_empty()
    && kv_cache_changes.is_empty()
    && op_changes.is_empty()
    && safetensors_changes.is_empty()
    && safetensors_dtype_changes.is_empty();

  DiffReport {
    identical,
    left: DiffSideHeader::from_ir(left_path, left),
    right: DiffSideHeader::from_ir(right_path, right),
    metadata_changes,
    metrics,
    param_breakdown_changes,
    kv_cache_changes,
    op_changes,
    safetensors_changes,
    safetensors_dtype_changes,
  }
}

fn format_signed_delta(delta: i128, pct: Option<f64>) -> String {
  let sign = if delta > 0 { "+" } else { "" };
  match pct {
    Some(p) => format!("{sign}{delta} ({sign}{p:.2}%)"),
    None => format!("{sign}{delta}"),
  }
}

fn write_diff_report<W: Write>(w: &mut W, report: &DiffReport) -> io::Result<()> {
  writeln!(
    w,
    "Diff: {} ({}/{}) -> {} ({}/{})",
    report.left.model_id,
    report.left.component,
    report.left.mode.as_str(),
    report.right.model_id,
    report.right.component,
    report.right.mode.as_str()
  )?;
  if report.identical {
    writeln!(w, "Status: IDENTICAL (no architectural or metric drift)")?;
    return Ok(());
  }
  writeln!(w, "Status: DRIFT DETECTED")?;

  if !report.metadata_changes.is_empty() {
    writeln!(w, "  metadata :")?;
    for ch in &report.metadata_changes {
      writeln!(w, "    {:<28} {} -> {}", ch.field, ch.left, ch.right)?;
    }
  }

  let changed_metrics: Vec<&NumericDelta> =
    report.metrics.iter().filter(|m| m.delta != 0).collect();
  if !changed_metrics.is_empty() {
    writeln!(w, "  metrics  :")?;
    for m in changed_metrics {
      writeln!(
        w,
        "    {:<34} {} -> {} [{}]",
        m.metric,
        m.left,
        m.right,
        format_signed_delta(m.delta, m.pct)
      )?;
    }
  }

  if !report.param_breakdown_changes.is_empty() {
    writeln!(w, "  breakdown:")?;
    for m in &report.param_breakdown_changes {
      writeln!(
        w,
        "    {:<20} {} -> {} [{}]",
        m.metric,
        m.left,
        m.right,
        format_signed_delta(m.delta, m.pct)
      )?;
    }
  }

  if !report.kv_cache_changes.is_empty() {
    writeln!(w, "  kv_cache :")?;
    for ch in &report.kv_cache_changes {
      writeln!(w, "    {:<28} {} -> {}", ch.field, ch.left, ch.right)?;
    }
  }

  if !report.op_changes.is_empty() {
    writeln!(w, "  ops      :")?;
    for ch in &report.op_changes {
      let marker = match ch.status {
        "added" => "+",
        "removed" => "-",
        _ => "~",
      };
      let sign = if ch.delta > 0 { "+" } else { "" };
      writeln!(
        w,
        "    {marker} {:<40} {} -> {} ({sign}{})",
        ch.op, ch.left, ch.right, ch.delta
      )?;
    }
  }

  if !report.safetensors_changes.is_empty() || !report.safetensors_dtype_changes.is_empty() {
    writeln!(w, "  ckpt     :")?;
    for ch in &report.safetensors_changes {
      writeln!(w, "    {:<32} {} -> {}", ch.field, ch.left, ch.right)?;
    }
    for dt in &report.safetensors_dtype_changes {
      let b_sign = if dt.delta_bytes > 0 { "+" } else { "" };
      let t_sign = if dt.delta_tensors > 0 { "+" } else { "" };
      writeln!(
        w,
        "    dtype:{:<16} {} -> {} ({b_sign}{} B, tensors {} -> {} [{t_sign}{}])",
        dt.dtype,
        format_bytes(dt.left_bytes),
        format_bytes(dt.right_bytes),
        dt.delta_bytes,
        dt.left_tensors,
        dt.right_tensors,
        dt.delta_tensors
      )?;
    }
  }
  Ok(())
}

fn run_diff(args: DiffArgs) -> Result<(), CliError> {
  if args.left == "-" && args.right == "-" {
    return Err(CliError::Usage(
      "stdin ('-') can only be used for one side of `diff`".to_owned(),
    ));
  }
  let left_raw = read_text_or_stdin(&args.left)?;
  let right_raw = read_text_or_stdin(&args.right)?;
  let left_ir = GraphIr::from_json_str(&left_raw)?;
  left_ir.validate_invariants()?;
  let right_ir = GraphIr::from_json_str(&right_raw)?;
  right_ir.validate_invariants()?;

  let report = build_diff_report(&args.left, &left_ir, &args.right, &right_ir);
  if args.json {
    let text = if args.compact {
      serde_json::to_string(&report)?
    } else {
      serde_json::to_string_pretty(&report)?
    };
    write_stdout_line(&text)?;
  } else {
    let mut buf = Vec::new();
    write_diff_report(&mut buf, &report)
      .map_err(|err| CliError::Runtime(format!("failed formatting diff: {err}")))?;
    let mut out = io::stdout().lock();
    match out.write_all(&buf).and_then(|()| out.flush()) {
      Ok(()) => {}
      Err(err) if err.kind() == io::ErrorKind::BrokenPipe => return Err(CliError::BrokenPipe),
      Err(err) => {
        return Err(CliError::Runtime(format!(
          "failed writing to stdout: {err}"
        )));
      }
    }
  }

  if args.fail_on_drift && !report.identical {
    Err(CliError::SilentFailure)
  } else {
    Ok(())
  }
}

fn format_quantization_summary(q: &QuantizationInfo) -> String {
  let mut details = Vec::new();
  if let Some(fmt) = &q.fmt {
    details.push(fmt.clone());
  }
  if let Some(bits) = q.bits {
    details.push(format!("{bits}-bit"));
  }
  if let Some(gs) = q.group_size {
    details.push(format!("group={gs}"));
  }
  if let Some(block) = &q.weight_block_size {
    let joined = block
      .iter()
      .map(i64::to_string)
      .collect::<Vec<_>>()
      .join(", ");
    details.push(format!("block=[{joined}]"));
  }
  if let Some(act) = &q.activation_scheme {
    details.push(format!("act={act}"));
  }
  if details.is_empty() {
    q.quant_method.clone()
  } else {
    format!("{} ({})", q.quant_method, details.join(", "))
  }
}

fn format_tokenizer_summary(tok: &TokenizerInfo) -> String {
  let mut parts = Vec::new();
  if let Some(cls) = &tok.tokenizer_class {
    parts.push(cls.clone());
  }
  if let Some(max_len) = tok.model_max_length {
    parts.push(format!("max_len={max_len}"));
  }
  if tok.added_tokens_count > 0 {
    parts.push(format!("added={}", tok.added_tokens_count));
  }
  if tok.has_chat_template {
    parts.push("chat_template".to_owned());
  }
  parts.join(", ")
}

fn write_probe_report<W: Write>(w: &mut W, rep: &RepoProbeReport) -> io::Result<()> {
  let rev_note = rep
    .revision
    .as_deref()
    .map(|r| format!("@{r}"))
    .unwrap_or_default();
  writeln!(
    w,
    "[probe] {}{rev_note} (hub={}, kind={}, files={})",
    rep.source,
    rep.hub,
    rep.repo_kind.as_str(),
    rep.file_count
  )?;
  if let Some(pipe) = &rep.pipeline_class {
    if !rep.diffusers_components.is_empty() {
      writeln!(
        w,
        "  pipe  : {} ({} entries)",
        pipe,
        rep.diffusers_components.len()
      )?;
    } else {
      writeln!(w, "  pipe  : {pipe}")?;
    }
  }
  if let Some(pol) = &rep.lerobot_policy_type {
    writeln!(w, "  policy: {pol}")?;
  }
  if let Some(base) = &rep.base_model {
    writeln!(w, "  base  : {base}")?;
  }
  if !rep.traceable_components.is_empty() {
    writeln!(w, "  comps : {}", rep.traceable_components.join(", "))?;
  }
  if let Some(cfg) = &rep.config_summary {
    let mut parts = Vec::new();
    if let Some(mt) = &cfg.model_type {
      parts.push(format!("model_type={mt}"));
    }
    if !cfg.architectures.is_empty() {
      parts.push(format!("arch={}", cfg.architectures.join("|")));
    }
    if let Some(dt) = &cfg.dtype {
      parts.push(format!("dtype={dt}"));
    }
    if let Some(l) = cfg.num_hidden_layers {
      parts.push(format!("L={l}"));
    }
    if let Some(h) = cfg.hidden_size {
      parts.push(format!("H={h}"));
    }
    if let Some(v) = cfg.vocab_size {
      parts.push(format!("V={v}"));
    }
    if let Some(ctx) = cfg.max_position_embeddings {
      parts.push(format!("ctx={ctx}"));
    }
    if !parts.is_empty() {
      writeln!(w, "  config: {}", parts.join(", "))?;
    }
    if let Some(q) = &cfg.quantization {
      writeln!(w, "  quant : {}", format_quantization_summary(q))?;
    }
  }
  for sf in &rep.safetensors {
    let label = if sf.subdir.is_empty() {
      "root".to_owned()
    } else {
      sf.subdir.clone()
    };
    let shard_desc = if sf.sharded {
      format!("{}/{} shards", sf.parsed_shards, sf.num_shards)
    } else {
      "single-file".to_owned()
    };
    let dt_str = sf
      .dtype_breakdown
      .iter()
      .take(4)
      .map(|d| format!("{}:{}", d.dtype, format_bytes(d.bytes)))
      .collect::<Vec<_>>()
      .join(", ");
    let dt_part = if dt_str.is_empty() {
      String::new()
    } else {
      format!(" | {dt_str}")
    };
    let mismatch = sf
      .index_size_mismatch_ratio
      .map(|r| format!(" [index mismatch {r:.3}x]"))
      .unwrap_or_default();
    writeln!(
      w,
      "  ckpt  : {label}: {} ({shard_desc}, {} tensors){dt_part}{mismatch}",
      format_bytes(sf.total_bytes),
      sf.total_tensors
    )?;
  }
  if let Some(pre) = &rep.preprocessor {
    writeln!(w, "  prep  : {}", format_preprocessor_summary(pre))?;
  }
  if let Some(vpre) = &rep.video_preprocessor {
    writeln!(w, "  vprep : {}", format_preprocessor_summary(vpre))?;
  }
  if let Some(tok) = &rep.tokenizer {
    let tok_str = format_tokenizer_summary(tok);
    if !tok_str.is_empty() {
      writeln!(w, "  tok   : {tok_str}")?;
    }
  }
  if let Some(gen_cfg) = &rep.generation {
    let gen_str = format_generation_summary(gen_cfg);
    if !gen_str.is_empty() {
      writeln!(w, "  gen   : {gen_str}")?;
    }
  }
  if let Some(ad) = &rep.adapter {
    let mut parts = vec![ad.peft_type.clone()];
    if let Some(r) = ad.r {
      parts.push(format!("r={r}"));
    }
    if let Some(alpha) = ad.lora_alpha {
      parts.push(format!("alpha={alpha}"));
    }
    if let Some(bytes) = ad.adapter_safetensors_bytes {
      parts.push(format_bytes(bytes));
    }
    writeln!(w, "  lora  : {}", parts.join(", "))?;
  }
  if !rep.gguf_files.is_empty() {
    let preview: Vec<&str> = rep.gguf_files.iter().take(6).map(String::as_str).collect();
    let suffix = if rep.gguf_files.len() > 6 {
      format!(" (+{} more)", rep.gguf_files.len() - 6)
    } else {
      String::new()
    };
    writeln!(w, "  gguf  : {}{suffix}", preview.join(", "))?;
  }
  if rep.is_jax_only {
    writeln!(
      w,
      "  note  : JAX/Flax/Orbax-only repository (no PyTorch weights)"
    )?;
  }
  if !rep.missing_model_type_keys.is_empty() {
    writeln!(
      w,
      "  note  : config.json lacks 'model_type' (keys: {}); use trace_nn_module() for custom PyTorch code",
      rep.missing_model_type_keys.join(", ")
    )?;
  }
  for warn in &rep.warnings {
    writeln!(w, "  warn  : {warn}")?;
  }
  Ok(())
}

fn run_probe(venv: Option<&Path>, args: ProbeArgs) -> Result<(), CliError> {
  apply_venv(venv)?;
  let report = probe_repository_report(
    &args.model,
    args.base_model.as_deref(),
    args.all_shards,
    args.trust_remote_code,
    args.json,
  )?;
  if args.json {
    let text = if args.compact {
      serde_json::to_string(&report)?
    } else {
      serde_json::to_string_pretty(&report)?
    };
    write_stdout_line(&text)
  } else {
    let mut buf = Vec::new();
    write_probe_report(&mut buf, &report)
      .map_err(|err| CliError::Runtime(format!("failed formatting probe report: {err}")))?;
    let mut out = io::stdout().lock();
    match out.write_all(&buf).and_then(|()| out.flush()) {
      Ok(()) => Ok(()),
      Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Err(CliError::BrokenPipe),
      Err(err) => Err(CliError::Runtime(format!(
        "failed writing to stdout: {err}"
      ))),
    }
  }
}

fn dispatch(cli: Cli) -> Result<(), CliError> {
  match cli.command {
    Command::Extract(args) => run_extract(cli.venv.as_deref(), *args),
    Command::Components(args) => run_components(cli.venv.as_deref(), args),
    Command::Probe(args) => run_probe(cli.venv.as_deref(), args),
    Command::Archs(args) => run_archs(cli.venv.as_deref(), args),
    Command::Schema(args) => run_schema(cli.venv.as_deref(), args),
    Command::Validate(args) => run_validate(args),
    Command::Inspect(args) => run_inspect(args),
    Command::Diff(args) => run_diff(args),
  }
}

fn main() -> ExitCode {
  let cli = Cli::parse();
  match dispatch(cli) {
    Ok(()) => ExitCode::SUCCESS,
    Err(CliError::BrokenPipe) => ExitCode::SUCCESS,
    Err(CliError::SilentFailure) => ExitCode::from(1),
    Err(CliError::Runtime(msg)) => {
      let _ = writeln!(io::stderr().lock(), "error: {msg}");
      ExitCode::from(1)
    }
    Err(CliError::Usage(msg)) => {
      let _ = writeln!(io::stderr().lock(), "error: {msg}");
      ExitCode::from(2)
    }
  }
}
