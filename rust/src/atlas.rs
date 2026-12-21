//! Pure-Rust multi-graph L3 verification digest (`AtlasSummary`) and folded Top-N FLOPs
//! aggregation helpers.
//!
//! Compiles with `--no-default-features` (including `wasm32`) and has zero Python or filesystem
//! dependencies so downstream viewers and web bundles can build or deserialize digests directly.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::TracerError;
use crate::schema::{
  BufferStats, CheckpointWeightStatus, ExportStrategy, ExtraLayerStat, GenerationInfo, Granularity,
  GraphIr, KvCacheKind, NodeKind, ParamBreakdown, PreprocessorInfo, RepoKind, SCHEMA_VERSION,
  SafetensorsAudit, SafetensorsDtypeStat, Seq2SeqParams, TokenizerInfo, TraceMode, WeightCoverage,
  WeightSpec,
};

/// Namespace segment prefixes recognized as representative folded transformer/block layer stacks.
///
/// Kept synchronized with Python `schema.FOLDABLE_LAYER_TOKENS`.
pub const FOLDABLE_LAYER_TOKENS: &[&str] = &[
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

/// Parent namespace markers whose child layer indices are never folded (e.g. SEANet, adapters).
///
/// Kept synchronized with Python `schema.NON_FOLDED_PARENT_MARKERS`.
pub const NON_FOLDED_PARENT_MARKERS: &[&str] = &[
  "seanet",
  "quantizer",
  "feature_extractor",
  "conv_layers",
  "subsampling",
  "adapter",
];

/// Operator occurrence count entry sorted descending by `count` in [`AtlasGraphDigest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasOpCount {
  pub op: String,
  pub count: usize,
}

/// Aggregated Top-N FLOPs operator entry rolled up across folded layer archetypes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasTopFlopsOp {
  pub label: String,
  pub op: String,
  pub namespace: String,
  pub repeat_count: usize,
  pub traced_flops: u64,
  pub full_flops: u64,
  pub share_pct: f64,
  #[serde(default, skip_serializing_if = "String::is_empty")]
  pub source_file: String,
  #[serde(default, skip_serializing_if = "is_zero_u32")]
  pub source_line: u32,
}

/// Compact representative weight entry surfaced inside [`AtlasWeightAudit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasWeightSample {
  pub fqn: String,
  pub shape: Vec<i64>,
  pub dtype: String,
  pub numel: u64,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub checkpoint_dtype: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub checkpoint_status: Option<CheckpointWeightStatus>,
}

/// Checkpoint-vs-graph weight audit counts and prioritized representative samples.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasWeightAudit {
  #[serde(default)]
  pub coverage: Option<WeightCoverage>,
  pub matched: usize,
  pub fused_or_packed: usize,
  pub tied: usize,
  pub missing: usize,
  #[serde(default)]
  pub sample_weights: Vec<AtlasWeightSample>,
}

/// Compact decode-mode KV/state cache geometry digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasKvCacheBrief {
  pub cache_kind: KvCacheKind,
  pub total_elems_per_token: u64,
  pub total_bytes_per_token: u64,
  pub fixed_state_bytes: u64,
}

/// Compact safetensors checkpoint storage and dtype breakdown digest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasSafetensorsDigest {
  pub sharded: bool,
  pub num_shards: usize,
  pub parsed_shards: usize,
  pub all_shards_parsed: bool,
  pub total_tensors: usize,
  pub total_params: u64,
  pub total_bytes: u64,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub index_total_size: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub index_size_mismatch_ratio: Option<f64>,
  #[serde(default)]
  pub quant_aux_tensor_count: usize,
  #[serde(default)]
  pub quant_aux_elements: Option<u64>,
  #[serde(default)]
  pub quant_aux_bytes: Option<u64>,
  #[serde(default)]
  pub dtype_breakdown: Vec<SafetensorsDtypeStat>,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub extra_layer_stats: Vec<ExtraLayerStat>,
}

/// Compact vision/audio/video preprocessor metadata digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasPreprocessorDigest {
  pub source_file: String,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub processor_class: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub image_processor_type: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub feature_extractor_type: Option<String>,
  #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
  pub size: BTreeMap<String, u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub min_pixels: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub max_pixels: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub patch_size: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub temporal_patch_size: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub merge_size: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub sampling_rate: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub feature_size: Option<u64>,
}

/// Per-graph verification digest entry inside [`AtlasSummary`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasGraphDigest {
  #[serde(default)]
  pub config_sha256: Option<String>,
  #[serde(default)]
  pub source_revision: Option<String>,
  #[serde(default)]
  pub header_sha256: Option<String>,
  #[serde(default)]
  pub weight_coverage: String,
  #[serde(default)]
  pub warning_count: usize,
  pub component: String,
  pub mode: TraceMode,
  pub granularity: Granularity,
  pub dtype: String,
  pub batch_size: usize,
  pub seq_len: usize,
  pub cache_len: usize,
  pub export_strategy: ExportStrategy,
  pub has_dynamic_dims: bool,
  pub folded: bool,
  pub original_num_layers: usize,
  pub traced_num_layers: usize,
  pub num_ops: usize,
  pub num_edges: usize,
  pub weights_count: usize,
  pub full_param_count: u64,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub active_param_count_excl_embedding: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub active_param_count_incl_embedding: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub sparse_ple_params: Option<u64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub param_breakdown: Option<ParamBreakdown>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub buffers: Option<BufferStats>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub seq2seq_params: Option<Seq2SeqParams>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub max_position_embeddings: Option<usize>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub rope_theta: Option<f64>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub rope_scaling: Option<BTreeMap<String, serde_json::Value>>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub kv_cache: Option<AtlasKvCacheBrief>,
  pub traced_flops: u64,
  pub full_flops: u64,
  pub traced_activation_bytes: u64,
  pub full_activation_bytes: u64,
  #[serde(default)]
  pub op_counts: Vec<AtlasOpCount>,
  #[serde(default)]
  pub top_flops_ops: Vec<AtlasTopFlopsOp>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub weight_audit: Option<AtlasWeightAudit>,
}

/// Compact multi-graph L3 verification digest (e.g. `dag_trace.summary.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasSummary {
  pub schema_version: u32,
  pub model_id: String,
  pub model_type: String,
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub architectures: Vec<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub repo_kind: Option<RepoKind>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub pipeline_class: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub tracer_version: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub torch_version: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub transformers_version: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub cli_command: Option<String>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub tokenizer: Option<TokenizerInfo>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub generation: Option<GenerationInfo>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub preprocessor: Option<AtlasPreprocessorDigest>,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub safetensors: Option<AtlasSafetensorsDigest>,
  #[serde(default)]
  pub graphs: Vec<AtlasGraphDigest>,
}

/// Configuration options for [`build_atlas_summary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtlasSummaryOptions {
  /// Maximum aggregated Top-FLOPs operator rows included per graph (default: `12`).
  pub top_ops: usize,
  /// Maximum representative weight rows included per graph (default: `16`).
  pub sample_weights: usize,
  /// Optional reproducible CLI command string recorded in digest provenance.
  pub cli_command: Option<String>,
}

impl Default for AtlasSummaryOptions {
  fn default() -> Self {
    Self {
      top_ops: 12,
      sample_weights: 16,
      cli_command: None,
    }
  }
}

fn is_zero_u32(val: &u32) -> bool {
  *val == 0
}

/// Strip local machine path prefixes from Python FX stack-trace file paths while preserving
/// package-relative module paths (`transformers/...`, `diffusers/...`, `torch/...`).
pub fn redact_source_file(raw: &str) -> String {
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

/// Replace numeric indices on foldable layer stack segments with `.*` (e.g. `layers.0` ->
/// `layers.*`) while preserving non-folded sub-stacks such as SEANet, quantizers, and adapters.
pub fn normalize_folded_namespace(namespace: &str) -> String {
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

/// Aggregate operator FLOPs across folded layer archetypes and return the Top-`limit` rows sorted
/// by descending `full_flops` (with deterministic namespace and op tie-breaking).
pub fn aggregate_top_flops_ops(ir: &GraphIr, limit: usize) -> Vec<AtlasTopFlopsOp> {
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
    Some(CheckpointWeightStatus::Missing | CheckpointWeightStatus::ShapeMismatch) => 0,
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
  let mut candidates: Vec<&WeightSpec> = ir.weights.iter().collect();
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
    coverage: sf.coverage.clone(),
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
    quant_aux_elements: sf.quant_aux_elements,
    quant_aux_bytes: sf.quant_aux_bytes,
    dtype_breakdown: sf.dtype_breakdown.clone(),
    extra_layer_stats: sf.extra_layer_stats.clone(),
  }
}

fn build_preprocessor_digest(pre: &PreprocessorInfo) -> AtlasPreprocessorDigest {
  AtlasPreprocessorDigest {
    source_file: redact_source_file(&pre.source_file),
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

pub(crate) fn public_identifier(value: &str) -> bool {
  !value.is_empty()
    && !value.starts_with('.')
    && !value.starts_with('/')
    && !value.contains("..")
    && !value.contains("hf_")
    && !value.contains("sk-")
    && value.matches('/').count() <= 1
    && value
      .bytes()
      .all(|b| b.is_ascii_alphanumeric() || b"._-/+".contains(&b))
}

// Omit free-form shell commands unless all tokens describe a portable extraction.
fn portable_command(raw: &str) -> bool {
  let mut words = raw.split_whitespace();
  if words.next() != Some("llm-dag-tracer")
    || words.next() != Some("extract")
    || !words.next().is_some_and(public_identifier)
  {
    return false;
  }
  while let Some(flag) = words.next() {
    match flag {
      "--no-enrich" | "--all-shards" | "--no-fold" | "--compact" | "--quiet" => (),
      "--mode" | "--component" | "--seq-len" | "--cache-len" | "--batch-size" | "--dtype"
      | "--granularity" | "--format" => {
        if !words
          .next()
          .is_some_and(|v| public_identifier(v) && !v.contains('/'))
        {
          return false;
        }
      }
      _ => return false,
    }
  }
  true
}

pub(crate) fn check_graph_set(irs: &[GraphIr]) -> Result<(), TracerError> {
  for (i, ir) in irs.iter().enumerate() {
    let m = &ir.model;
    let t = &ir.trace;
    let sf = ir.enrichment.as_ref().and_then(|e| e.safetensors.as_ref());
    for digest in [
      m.config_sha256.as_ref(),
      m.config_sources.get("raw_config_sha256"),
      sf.and_then(|s| s.header_sha256.as_ref()),
    ]
    .into_iter()
    .flatten()
    {
      if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(TracerError::IntegrityViolation(
          "invalid source digest in atlas".to_owned(),
        ));
      }
    }
    for prev in &irs[..i] {
      let p = &prev.model;
      let u = &prev.trace;
      let same_component = p.component == m.component;
      if same_component && t.mode == u.mode {
        return Err(TracerError::IntegrityViolation(
          "duplicate component/mode in atlas".to_owned(),
        ));
      }
      if m.model_id != p.model_id
        || m.config_sha256 != p.config_sha256
        || m.config_sources.get("raw_config_sha256") != p.config_sources.get("raw_config_sha256")
        || m.source_revision != p.source_revision
        || t.tracer_version != u.tracer_version
        || t.transformers_version != u.transformers_version
        || t.torch_version != u.torch_version
        || (same_component
          && (m.model_type != p.model_type
            || m.resolved_class != p.resolved_class
            || m.dtype != p.dtype
            || m.architectures != p.architectures
            || ir.summary.full_param_count != prev.summary.full_param_count))
      {
        return Err(TracerError::IntegrityViolation(
          "conflicting model, revision or framework version in atlas".to_owned(),
        ));
      }
      if t.batch_size != u.batch_size
        || t.granularity != u.granularity
        || t.fold_layers != u.fold_layers
        || (t.mode == u.mode && (t.seq_len, t.cache_len) != (u.seq_len, u.cache_len))
      {
        return Err(TracerError::IntegrityViolation(
          "conflicting trace inputs in atlas".to_owned(),
        ));
      }
      if let (Some(a), Some(b)) = (&ir.enrichment, &prev.enrichment) {
        if a.source != b.source || a.repo_kind != b.repo_kind {
          return Err(TracerError::IntegrityViolation(
            "conflicting repository sources in atlas".to_owned(),
          ));
        }
        if same_component
          && let (Some(x), Some(y)) = (&a.safetensors, &b.safetensors)
          && x.all_shards_parsed
          && y.all_shards_parsed
          && x.header_sha256 != y.header_sha256
        {
          return Err(TracerError::IntegrityViolation(
            "conflicting checkpoint headers in atlas".to_owned(),
          ));
        }
      }
    }
  }
  Ok(())
}

/// Build a compact multi-graph [`AtlasSummary`] from one or more validated [`GraphIr`] values.
///
/// Rejects empty, duplicated or conflicting graph sets.
pub fn build_atlas_summary(
  irs: &[GraphIr],
  options: &AtlasSummaryOptions,
) -> Result<AtlasSummary, TracerError> {
  let first = irs.first().ok_or_else(|| {
    TracerError::IntegrityViolation("at least one GraphIr is required".to_owned())
  })?;
  check_graph_set(irs)?;
  let repo_kind = irs
    .iter()
    .find_map(|ir| ir.enrichment.as_ref().map(|e| e.repo_kind));
  let pipeline_class = irs.iter().find_map(|ir| {
    ir.enrichment
      .as_ref()
      .and_then(|e| e.pipeline_class.clone())
  });
  let tracer_version = first.trace.tracer_version.clone();
  let torch_version = first.trace.torch_version.clone();
  let transformers_version = first.trace.transformers_version.clone();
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
        config_sha256: ir.model.config_sha256.clone(),
        source_revision: ir
          .model
          .source_revision
          .clone()
          .filter(|s| public_identifier(s)),
        header_sha256: ir
          .enrichment
          .as_ref()
          .and_then(|e| e.safetensors.as_ref())
          .and_then(|sf| sf.header_sha256.clone()),
        weight_coverage: ir.weight_coverage_status().to_owned(),
        warning_count: ir.trace.warnings.len(),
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
        sparse_ple_params: ir.summary.sparse_ple_params,
        param_breakdown: ir.summary.param_breakdown.clone(),
        buffers: ir.summary.buffers.clone(),
        seq2seq_params: ir.summary.seq2seq_params.clone(),
        max_position_embeddings: ir.model.max_position_embeddings,
        rope_theta: ir.model.rope_theta,
        rope_scaling: ir.model.rope_scaling.clone(),
        kv_cache,
        traced_flops: ir.summary.traced_flops,
        full_flops: ir.summary.full_flops,
        traced_activation_bytes: ir.summary.traced_activation_bytes,
        full_activation_bytes: ir.summary.full_activation_bytes,
        op_counts,
        top_flops_ops: aggregate_top_flops_ops(ir, options.top_ops),
        weight_audit: build_weight_audit(ir, options.sample_weights),
      }
    })
    .collect();

  Ok(AtlasSummary {
    schema_version: SCHEMA_VERSION,
    model_id: if public_identifier(&first.model.model_id) {
      first.model.model_id.clone()
    } else {
      "local-model".into()
    },
    model_type: first.model.model_type.clone(),
    architectures: first.model.architectures.clone(),
    repo_kind,
    pipeline_class,
    tracer_version,
    torch_version,
    transformers_version,
    cli_command: options.cli_command.clone().filter(|s| portable_command(s)),
    tokenizer,
    generation,
    preprocessor,
    safetensors,
    graphs,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::schema::{
    Edge, GraphSummary, LayerFoldingInfo, ModelMetadata, OpNode, RepoEnrichment, TensorRole,
    TensorSpec, TraceConfig, WeightKind,
  };

  fn sample_ir() -> GraphIr {
    let mut op_counts = BTreeMap::new();
    op_counts.insert("nn.Linear".to_owned(), 2);
    GraphIr {
      schema_version: SCHEMA_VERSION,
      model: ModelMetadata {
        model_id: "demo/tiny-llm".to_owned(),
        model_type: "llama".to_owned(),
        architectures: vec!["LlamaForCausalLM".to_owned()],
        component: "text".to_owned(),
        dtype: "bfloat16".to_owned(),
        hidden_size: Some(64),
        num_hidden_layers: Some(4),
        num_attention_heads: Some(4),
        num_key_value_heads: Some(2),
        head_dim: Some(16),
        intermediate_size: Some(128),
        vocab_size: Some(1024),
        max_position_embeddings: Some(4096),
        rope_theta: Some(10000.0),
        rope_scaling: None,
        layer_types: vec![],
        num_experts: None,
        num_experts_per_tok: None,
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
        warnings: vec![],
        tracer_version: Some("0.18.0".to_owned()),
        torch_version: Some("2.15.0".to_owned()),
        transformers_version: Some("5.26.0".to_owned()),
      },
      layer_folding: LayerFoldingInfo {
        folded: true,
        original_num_layers: 4,
        traced_num_layers: 2,
        mappings: vec![],
      },
      inputs: vec![TensorSpec {
        name: "input_ids".to_owned(),
        shape: vec![1, 16],
        dtype: "int64".to_owned(),
        role: TensorRole::Activation,
        weight_id: None,
        source_node_id: None,
        source_output_index: None,
      }],
      outputs: vec![TensorSpec {
        name: "logits".to_owned(),
        shape: vec![1, 16, 1024],
        dtype: "bfloat16".to_owned(),
        role: TensorRole::Activation,
        weight_id: None,
        source_node_id: Some("op_1".to_owned()),
        source_output_index: Some(0),
      }],
      weights: vec![
        WeightSpec {
          id: "w_0".to_owned(),
          fqn: "model.layers.0.self_attn.q_proj.weight".to_owned(),
          kind: WeightKind::Param,
          shape: vec![64, 64],
          dtype: "bfloat16".to_owned(),
          numel: 4096,
          bytes: 8192,
          checkpoint_dtype: Some("BF16".to_owned()),
          checkpoint_shape: Some(vec![64, 64]),
          checkpoint_bytes: Some(8192),
          checkpoint_status: Some(CheckpointWeightStatus::Matched),
          tied_aliases: None,
        },
        WeightSpec {
          id: "w_1".to_owned(),
          fqn: "model.layers.1.self_attn.q_proj.weight".to_owned(),
          kind: WeightKind::Param,
          shape: vec![64, 64],
          dtype: "bfloat16".to_owned(),
          numel: 4096,
          bytes: 8192,
          checkpoint_dtype: None,
          checkpoint_shape: None,
          checkpoint_bytes: None,
          checkpoint_status: Some(CheckpointWeightStatus::Missing),
          tied_aliases: None,
        },
      ],
      nodes: vec![
        OpNode {
          id: "in_0".to_owned(),
          kind: NodeKind::Input,
          op: "input".to_owned(),
          label: "input_ids".to_owned(),
          namespace: String::new(),
          module_class: None,
          fx_name: "input_ids".to_owned(),
          source_file: String::new(),
          source_line: 0,
          inputs: vec![],
          outputs: vec![TensorSpec {
            name: "input_ids".to_owned(),
            shape: vec![1, 16],
            dtype: "int64".to_owned(),
            role: TensorRole::Activation,
            weight_id: None,
            source_node_id: None,
            source_output_index: None,
          }],
          attrs: BTreeMap::new(),
          flops: 0,
          activation_bytes: 0,
          repeat_count: None,
        },
        OpNode {
          id: "op_0".to_owned(),
          kind: NodeKind::Op,
          op: "nn.Linear".to_owned(),
          label: "q_proj".to_owned(),
          namespace: "model/layers.0/self_attn".to_owned(),
          module_class: Some("Linear".to_owned()),
          fx_name: "q_proj_0".to_owned(),
          source_file: "/Users/dev/venv/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py"
            .to_owned(),
          source_line: 210,
          inputs: vec![TensorSpec {
            name: "input_ids".to_owned(),
            shape: vec![1, 16],
            dtype: "int64".to_owned(),
            role: TensorRole::Activation,
            weight_id: None,
            source_node_id: Some("in_0".to_owned()),
            source_output_index: Some(0),
          }],
          outputs: vec![TensorSpec {
            name: "hidden".to_owned(),
            shape: vec![1, 16, 64],
            dtype: "bfloat16".to_owned(),
            role: TensorRole::Activation,
            weight_id: None,
            source_node_id: None,
            source_output_index: None,
          }],
          attrs: BTreeMap::new(),
          flops: 1000,
          activation_bytes: 2048,
          repeat_count: Some(1),
        },
        OpNode {
          id: "op_1".to_owned(),
          kind: NodeKind::Op,
          op: "nn.Linear".to_owned(),
          label: "q_proj".to_owned(),
          namespace: "model/layers.1/self_attn".to_owned(),
          module_class: Some("Linear".to_owned()),
          fx_name: "q_proj_1".to_owned(),
          source_file: "/Users/dev/venv/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py"
            .to_owned(),
          source_line: 210,
          inputs: vec![TensorSpec {
            name: "input_ids".to_owned(),
            shape: vec![1, 16],
            dtype: "int64".to_owned(),
            role: TensorRole::Activation,
            weight_id: None,
            source_node_id: Some("in_0".to_owned()),
            source_output_index: Some(0),
          }],
          outputs: vec![TensorSpec {
            name: "hidden".to_owned(),
            shape: vec![1, 16, 64],
            dtype: "bfloat16".to_owned(),
            role: TensorRole::Activation,
            weight_id: None,
            source_node_id: None,
            source_output_index: None,
          }],
          attrs: BTreeMap::new(),
          flops: 1000,
          activation_bytes: 2048,
          repeat_count: Some(3),
        },
      ],
      edges: vec![Edge {
        src_node: "in_0".to_owned(),
        src_port: 0,
        dst_node: "op_0".to_owned(),
        dst_port: 0,
        shape: vec![1, 16],
        dtype: "int64".to_owned(),
        name: "input_ids".to_owned(),
      }],
      summary: GraphSummary {
        num_nodes: 3,
        num_ops: 2,
        num_edges: 1,
        traced_param_count: 8192,
        traced_param_bytes: 16384,
        full_param_count: 16384,
        full_param_bytes: 32768,
        buffers: None,
        seq2seq_params: None,
        active_param_count_excl_embedding: None,
        active_param_count_incl_embedding: None,
        sparse_ple_params: None,
        param_breakdown: None,
        kv_cache: None,
        estimated_quantized_param_bytes: None,
        actual_checkpoint_bytes: Some(8192),
        traced_flops: 2000,
        full_flops: 4000,
        traced_activation_bytes: 4096,
        full_activation_bytes: 8192,
        op_counts,
      },
      enrichment: Some(RepoEnrichment {
        repo_kind: RepoKind::Transformers,
        source: "demo/tiny-llm".to_owned(),
        pipeline_class: None,
        diffusers_components: BTreeMap::new(),
        safetensors: Some(SafetensorsAudit {
          sharded: false,
          num_shards: 1,
          parsed_shards: 1,
          all_shards_parsed: true,
          total_tensors: 1,
          total_params: 4096,
          total_bytes: 8192,
          index_total_size: None,
          index_size_mismatch_ratio: None,
          quant_aux_tensor_count: 0,
          quant_aux_elements: None,
          quant_aux_bytes: None,
          dtype_breakdown: vec![SafetensorsDtypeStat {
            dtype: "BF16".to_owned(),
            tensor_count: 1,
            param_count: 4096,
            bytes: 8192,
          }],
          format_metadata: BTreeMap::new(),
          matched_traced_weights: 1,
          fused_or_packed_traced_weights: 0,
          tied_traced_weights: 0,
          missing_traced_weights: vec!["model.layers.1.self_attn.q_proj.weight".to_owned()],
          coverage: None,
          header_sha256: None,
          extra_layer_indices: vec![],
          extra_layer_stats: vec![],
          extra_key_prefixes: BTreeMap::new(),
          sample_extra_keys: vec![],
          checkpoint_prefix: String::new(),
          lm_head_tied: None,
        }),
        preprocessor: None,
        video_preprocessor: None,
        generation: None,
        tokenizer: None,
        adapter: None,
        files_loaded: vec!["model.safetensors".to_owned()],
      }),
    }
  }

  #[test]
  fn redact_source_file_strips_local_prefixes_and_preserves_package_relpaths() {
    assert_eq!(
      redact_source_file(
        "/Users/dev/.venv/lib/python3.12/site-packages/transformers/models/qwen2/modeling_qwen2.py"
      ),
      "transformers/models/qwen2/modeling_qwen2.py"
    );
    assert_eq!(
      redact_source_file("C:\\work\\site-packages\\diffusers\\models\\flux.py"),
      "diffusers/models/flux.py"
    );
    assert_eq!(
      redact_source_file("/home/user/custom_repo/modeling_custom.py"),
      "modeling_custom.py"
    );
    assert_eq!(redact_source_file("relative/path.py"), "relative/path.py");
    assert_eq!(redact_source_file("   "), "");
  }

  #[test]
  fn normalize_folded_namespace_folds_layers_and_respects_non_folded_parents() {
    assert_eq!(
      normalize_folded_namespace("model/layers.0/self_attn/q_proj"),
      "model/layers.*/self_attn/q_proj"
    );
    assert_eq!(
      normalize_folded_namespace("model/seanet/layers.2/conv"),
      "model/seanet/layers.2/conv"
    );
    assert_eq!(
      normalize_folded_namespace("model/layers.0/block.1/mlp"),
      "model/layers.*/block.1/mlp"
    );
    assert_eq!(
      normalize_folded_namespace("transformer/single_transformer_blocks.3/proj_out"),
      "transformer/single_transformer_blocks.*/proj_out"
    );
  }

  #[test]
  fn aggregate_top_flops_ops_combines_folded_layers_and_redacts_source() {
    let ir = sample_ir();
    let top = aggregate_top_flops_ops(&ir, 10);
    assert_eq!(top.len(), 1);
    assert_eq!(top[0].namespace, "model/layers.*/self_attn");
    assert_eq!(top[0].repeat_count, 4);
    assert_eq!(top[0].traced_flops, 2000);
    assert_eq!(top[0].full_flops, 4000);
    assert_eq!(top[0].share_pct, 100.0);
    assert_eq!(
      top[0].source_file,
      "transformers/models/llama/modeling_llama.py"
    );
    assert_eq!(top[0].source_line, 210);
  }

  #[test]
  fn atlas_refuses_mixed_sources_and_duplicate_or_conflicting_inputs() {
    let opts = AtlasSummaryOptions::default();
    let mut a = sample_ir();
    a.model.model_id = "Qwen/Qwen3-8B".into();
    let mut b = a.clone();
    b.trace.mode = TraceMode::Decode;
    b.trace.seq_len = 1;
    b.trace.cache_len = 16;
    let build = |other| build_atlas_summary(&[a.clone(), other], &opts);
    assert!(build(b.clone()).is_ok());
    assert!(build(a.clone()).is_err());
    let mut other = b.clone();
    other.model.model_id = "Qwen/Qwen3-30B-A3B".into();
    assert!(build(other).is_err());
    let mut other = b.clone();
    other.trace.batch_size = 2;
    assert!(build(other).is_err());
    let mut other = b.clone();
    other.trace.transformers_version = Some("different".into());
    assert!(build(other).is_err());
    let mut vision = a.clone();
    vision.model.component = "vision".into();
    vision.model.model_type = "qwen3_vision".into();
    assert!(build(vision.clone()).is_ok());
    vision.trace.seq_len += 1;
    assert!(build(vision).is_err());
    a.model.source_revision = Some("a".repeat(40));
    b.model.source_revision = Some("b".repeat(40));
    assert!(build_atlas_summary(&[a.clone(), b.clone()], &opts).is_err());
    b.model.source_revision = a.model.source_revision.clone();
    let mut other = b.clone();
    let sf = other
      .enrichment
      .as_mut()
      .expect("enriched")
      .safetensors
      .as_mut()
      .expect("headers");
    sf.header_sha256 = Some("e".repeat(64));
    assert!(build_atlas_summary(&[a.clone(), other], &opts).is_err());
    a.model.config_sha256 = Some("a".repeat(64));
    b.model.config_sha256 = Some("b".repeat(64));
    assert!(build_atlas_summary(&[a, b], &opts).is_err());
  }

  #[test]
  fn atlas_omits_private_paths_credentials_and_unknown_versions() {
    let mut ir = sample_ir();
    ir.model.model_id = "/Users/alice/private/input".into();
    ir.trace.tracer_version = None;
    ir.trace.warnings = vec!["hf_secretValue".into()];
    let opts = AtlasSummaryOptions {
      cli_command: Some("llm-dag-tracer extract /Users/alice/input --token hf_secretValue".into()),
      ..Default::default()
    };
    let digest = build_atlas_summary(&[ir], &opts).expect("summary");
    let text = serde_json::to_string(&digest).expect("json");
    assert!(!text.contains("alice") && !text.contains("hf_secretValue"));
    assert!(digest.tracer_version.is_none());
    assert_eq!(digest.graphs[0].warning_count, 1);
    assert!(!portable_command(
      "llm-dag-tracer extract org/model --token hf_secretValue"
    ));
  }

  #[test]
  fn build_atlas_summary_round_trips_json_and_rejects_empty_slice() {
    let err = build_atlas_summary(&[], &AtlasSummaryOptions::default())
      .expect_err("empty slice must error");
    assert!(err.to_string().contains("at least one GraphIr"));

    let ir = sample_ir();
    ir.validate_invariants().expect("valid sample ir");
    let opts = AtlasSummaryOptions {
      top_ops: 8,
      sample_weights: 4,
      cli_command: Some("llm-dag-tracer extract demo/tiny-llm".to_owned()),
    };
    let summary = build_atlas_summary(&[ir], &opts).expect("atlas summary");
    assert_eq!(summary.schema_version, SCHEMA_VERSION);
    assert_eq!(summary.graphs.len(), 1);
    let audit = summary.graphs[0]
      .weight_audit
      .as_ref()
      .expect("weight audit");
    assert_eq!(audit.matched, 1);
    assert_eq!(audit.missing, 1);
    assert_eq!(
      audit.sample_weights[0].checkpoint_status,
      Some(CheckpointWeightStatus::Missing),
      "missing weights must sort first in sample_weights"
    );

    let json = serde_json::to_string(&summary).expect("serialize atlas summary");
    let decoded: AtlasSummary = serde_json::from_str(&json).expect("deserialize atlas summary");
    assert_eq!(decoded, summary);
  }
}
