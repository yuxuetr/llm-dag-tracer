//! Pure-Rust single-graph and multi-graph set diff engine for `GraphIR` artifacts.
//!
//! Compiles with `--no-default-features` (including `wasm32`) and has zero Python or filesystem
//! dependencies so downstream CI gates, viewers, and browsers can compare architectures directly.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::TracerError;
use crate::schema::{ExportStrategy, Granularity, GraphIr, SafetensorsDtypeStat, TraceMode};

/// Canonical pairing key (`"{component}:{mode}"`) used to align multi-graph sets.
pub fn graph_pair_key(ir: &GraphIr) -> String {
  format!("{}:{}", ir.model.component, ir.trace.mode.as_str())
}

/// Identifying header for one side of a [`DiffReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffSideHeader {
  pub path: String,
  pub model_id: String,
  pub model_type: String,
  pub component: String,
  pub mode: TraceMode,
  pub granularity: Granularity,
  pub dtype: String,
  pub export_strategy: ExportStrategy,
  pub folded: bool,
  pub original_num_layers: usize,
  pub traced_num_layers: usize,
}

impl DiffSideHeader {
  pub fn from_ir(path: &str, ir: &GraphIr) -> Self {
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

/// Stringified before/after change for a metadata, KV-cache, or checkpoint scalar field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldChange {
  pub field: String,
  pub left: String,
  pub right: String,
}

/// Signed numeric delta and optional percentage change for a summary metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericDelta {
  pub metric: String,
  pub left: i128,
  pub right: i128,
  pub delta: i128,
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub pct: Option<f64>,
}

/// Classification of an operator frequency change between two graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpChangeStatus {
  Added,
  Removed,
  Changed,
}

impl OpChangeStatus {
  pub const fn as_str(self) -> &'static str {
    match self {
      Self::Added => "added",
      Self::Removed => "removed",
      Self::Changed => "changed",
    }
  }
}

/// Per-operator count change between left and right graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpCountDelta {
  pub op: String,
  pub left: usize,
  pub right: usize,
  pub delta: isize,
  pub status: OpChangeStatus,
}

/// Per-dtype safetensors byte and tensor-count delta between two checkpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DtypeBytesDelta {
  pub dtype: String,
  pub left_bytes: u64,
  pub right_bytes: u64,
  pub delta_bytes: i128,
  pub left_tensors: usize,
  pub right_tensors: usize,
  pub delta_tensors: isize,
}

/// Structured comparison report for two [`GraphIr`] values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiffReport {
  pub identical: bool,
  pub left: DiffSideHeader,
  pub right: DiffSideHeader,
  #[serde(default)]
  pub metadata_changes: Vec<FieldChange>,
  #[serde(default)]
  pub metrics: Vec<NumericDelta>,
  #[serde(default)]
  pub param_breakdown_changes: Vec<NumericDelta>,
  #[serde(default)]
  pub kv_cache_changes: Vec<FieldChange>,
  #[serde(default)]
  pub op_changes: Vec<OpCountDelta>,
  #[serde(default)]
  pub wiring_changes: Vec<FieldChange>,
  #[serde(default)]
  pub safetensors_changes: Vec<FieldChange>,
  #[serde(default)]
  pub safetensors_dtype_changes: Vec<DtypeBytesDelta>,
}

/// Unmatched graph entry present on only one side of a [`DirectoryDiffReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryGraphEntry {
  pub key: String,
  pub path: String,
  pub model_id: String,
  pub component: String,
  pub mode: TraceMode,
}

/// Per-key paired diff result inside a [`DirectoryDiffReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyedGraphDiff {
  pub key: String,
  pub report: DiffReport,
}

/// Multi-graph set comparison report aligning graphs by canonical `"{component}:{mode}"` key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectoryDiffReport {
  pub identical: bool,
  pub left_dir: String,
  pub right_dir: String,
  pub matched_count: usize,
  pub drifted_count: usize,
  #[serde(default)]
  pub left_only: Vec<DirectoryGraphEntry>,
  #[serde(default)]
  pub right_only: Vec<DirectoryGraphEntry>,
  #[serde(default)]
  pub diffs: Vec<KeyedGraphDiff>,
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

/// Match connections by endpoint roles and port numbers. Node and weight IDs
/// are local references and can change between otherwise equivalent exports.
fn wiring_counts(ir: &GraphIr) -> BTreeMap<String, usize> {
  let weights: HashMap<_, _> = ir
    .weights
    .iter()
    .map(|w| (w.id.as_str(), w.fqn.as_str()))
    .collect();
  let mut roles = HashMap::new();
  let mut counts = BTreeMap::new();
  for node in &ir.nodes {
    let mut role = format!(
      "{:?} {:?} {:?} {:?}",
      node.kind, node.namespace, node.op, node.label
    );
    for (port, input) in node.inputs.iter().enumerate() {
      if let Some(fqn) = input.weight_id.as_deref().and_then(|id| weights.get(id)) {
        role.push_str(&format!(" [{port}]={fqn:?}"));
      }
    }
    // Include bindings even for a node without incoming activation edges.
    if node.inputs.iter().any(|t| t.weight_id.is_some()) {
      *counts.entry(role.clone()).or_default() += 1;
    }
    roles.insert(node.id.as_str(), role);
  }
  for edge in &ir.edges {
    if let (Some(src), Some(dst)) = (
      roles.get(edge.src_node.as_str()),
      roles.get(edge.dst_node.as_str()),
    ) {
      let key = format!("{src}[{}] -> {dst}[{}]", edge.src_port, edge.dst_port);
      *counts.entry(key).or_default() += 1;
    }
  }
  counts
}

/// Compare two validated [`GraphIr`] values across metadata, numeric metrics, 9-bucket parameter
/// breakdown, KV-cache geometry, operator counts, and safetensors checkpoint headers.
pub fn diff_graphs(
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
    left.trace.export_strategy.as_str().to_owned(),
    right.trace.export_strategy.as_str().to_owned(),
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
  if left.summary.sparse_ple_params.is_some() || right.summary.sparse_ple_params.is_some() {
    metrics.push(make_numeric_delta(
      "sparse_ple_params",
      left.summary.sparse_ple_params.unwrap_or(0),
      right.summary.sparse_ple_params.unwrap_or(0),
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
        OpChangeStatus::Added
      } else if rc == 0 {
        OpChangeStatus::Removed
      } else {
        OpChangeStatus::Changed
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

  let mut wiring_changes = Vec::new();
  let mut right_wiring = wiring_counts(right);
  for (field, count) in wiring_counts(left) {
    let other = right_wiring.remove(&field).unwrap_or_default();
    if count != other {
      wiring_changes.push(FieldChange {
        field,
        left: count.to_string(),
        right: other.to_string(),
      });
    }
  }
  for (field, count) in right_wiring {
    wiring_changes.push(FieldChange {
      field,
      left: "0".to_owned(),
      right: count.to_string(),
    });
  }
  let metrics_changed = metrics.iter().any(|m| m.delta != 0);
  let identical = metadata_changes.is_empty()
    && !metrics_changed
    && param_breakdown_changes.is_empty()
    && kv_cache_changes.is_empty()
    && op_changes.is_empty()
    && wiring_changes.is_empty()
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
    wiring_changes,
    safetensors_changes,
    safetensors_dtype_changes,
  }
}

fn index_graph_entries<'a>(
  side_label: &str,
  entries: &'a [(String, GraphIr)],
) -> Result<BTreeMap<String, (&'a str, &'a GraphIr)>, TracerError> {
  let mut indexed: BTreeMap<String, (&'a str, &'a GraphIr)> = BTreeMap::new();
  for (path, ir) in entries {
    let key = graph_pair_key(ir);
    if let Some((prev_path, _)) = indexed.insert(key.clone(), (path.as_str(), ir)) {
      return Err(TracerError::IntegrityViolation(format!(
        "duplicate graph key '{key}' in '{side_label}' (both '{prev_path}' and '{path}')"
      )));
    }
  }
  Ok(indexed)
}

/// Compare two multi-graph collections (e.g. two output directories) by pairing entries on
/// canonical `"{component}:{mode}"` keys.
///
/// Returns [`TracerError::IntegrityViolation`] if either side contains duplicate
/// `"{component}:{mode}"` keys rather than silently mis-pairing graphs.
pub fn diff_graph_sets(
  left_dir: &str,
  left_entries: &[(String, GraphIr)],
  right_dir: &str,
  right_entries: &[(String, GraphIr)],
) -> Result<DirectoryDiffReport, TracerError> {
  let left_map = index_graph_entries(left_dir, left_entries)?;
  let right_map = index_graph_entries(right_dir, right_entries)?;

  let all_keys: BTreeSet<String> = left_map.keys().chain(right_map.keys()).cloned().collect();

  let mut matched_count = 0usize;
  let mut drifted_count = 0usize;
  let mut left_only = Vec::new();
  let mut right_only = Vec::new();
  let mut diffs = Vec::new();

  for key in all_keys {
    match (left_map.get(&key), right_map.get(&key)) {
      (Some((lp, lir)), Some((rp, rir))) => {
        matched_count += 1;
        let report = diff_graphs(lp, lir, rp, rir);
        if !report.identical {
          drifted_count += 1;
        }
        diffs.push(KeyedGraphDiff { key, report });
      }
      (Some((lp, lir)), None) => {
        left_only.push(DirectoryGraphEntry {
          key,
          path: (*lp).to_owned(),
          model_id: lir.model.model_id.clone(),
          component: lir.model.component.clone(),
          mode: lir.trace.mode,
        });
      }
      (None, Some((rp, rir))) => {
        right_only.push(DirectoryGraphEntry {
          key,
          path: (*rp).to_owned(),
          model_id: rir.model.model_id.clone(),
          component: rir.model.component.clone(),
          mode: rir.trace.mode,
        });
      }
      (None, None) => {
        // Key came from union of `left_map.keys()` and `right_map.keys()`, so at least one side
        // must contain it.
        unreachable!("union key must exist in left_map or right_map");
      }
    }
  }

  let identical = drifted_count == 0 && left_only.is_empty() && right_only.is_empty();
  Ok(DirectoryDiffReport {
    identical,
    left_dir: left_dir.to_owned(),
    right_dir: right_dir.to_owned(),
    matched_count,
    drifted_count,
    left_only,
    right_only,
    diffs,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::schema::{
    GraphSummary, LayerFoldingInfo, ModelMetadata, ParamBreakdown, RepoEnrichment, RepoKind,
    SCHEMA_VERSION, SafetensorsAudit, TraceConfig,
  };

  fn minimal_ir(
    component: &str,
    mode: TraceMode,
    ops: &[(&str, usize)],
    full_flops: u64,
  ) -> GraphIr {
    let op_counts: BTreeMap<String, usize> =
      ops.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect();
    let num_ops: usize = ops.iter().map(|(_, v)| *v).sum();
    GraphIr {
      schema_version: SCHEMA_VERSION,
      model: ModelMetadata {
        model_id: "demo/tiny".to_owned(),
        model_type: "llama".to_owned(),
        architectures: vec!["LlamaForCausalLM".to_owned()],
        component: component.to_owned(),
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
        max_position_embeddings: Some(4096),
        rope_theta: Some(10000.0),
        rope_scaling: None,
        layer_types: vec![],
        resolved_class: None,
        config_sha256: None,
        source_revision: None,
        activation: None,
        norm_eps: None,
        config_sources: Default::default(),
        quantization: None,
      },
      trace: TraceConfig {
        mode,
        granularity: Granularity::Module,
        batch_size: 1,
        seq_len: 16,
        cache_len: if mode == TraceMode::Decode { 128 } else { 0 },
        fold_layers: true,
        export_strategy: ExportStrategy::ExportNonStrict,
        tracer_version: Some("0.18.0".to_owned()),
        torch_version: None,
        transformers_version: None,
        warnings: vec![],
      },
      layer_folding: LayerFoldingInfo {
        folded: true,
        original_num_layers: 2,
        traced_num_layers: 1,
        mappings: vec![],
      },
      inputs: vec![],
      outputs: vec![],
      weights: vec![],
      nodes: vec![],
      edges: vec![],
      summary: GraphSummary {
        num_nodes: num_ops,
        num_ops,
        num_edges: 0,
        traced_param_count: 1000,
        traced_param_bytes: 2000,
        full_param_count: 2000,
        full_param_bytes: 4000,
        buffers: None,
        seq2seq_params: None,
        active_param_count_excl_embedding: None,
        active_param_count_incl_embedding: None,
        sparse_ple_params: None,
        param_breakdown: Some(ParamBreakdown {
          embedding: 500,
          attention_or_ssm: 700,
          dense_ffn: 800,
          ..ParamBreakdown::default()
        }),
        kv_cache: None,
        estimated_quantized_param_bytes: None,
        actual_checkpoint_bytes: Some(4000),
        traced_flops: full_flops / 2,
        full_flops,
        traced_activation_bytes: 0,
        full_activation_bytes: 0,
        op_counts,
      },
      enrichment: Some(RepoEnrichment {
        repo_kind: RepoKind::Transformers,
        source: "demo/tiny".to_owned(),
        files_loaded: vec![],
        pipeline_class: None,
        diffusers_components: BTreeMap::new(),
        safetensors: Some(SafetensorsAudit {
          sharded: false,
          num_shards: 1,
          parsed_shards: 1,
          all_shards_parsed: true,
          total_tensors: 2,
          total_params: 2000,
          total_bytes: 4000,
          index_total_size: None,
          index_size_mismatch_ratio: None,
          dtype_breakdown: vec![SafetensorsDtypeStat {
            dtype: "BF16".to_owned(),
            tensor_count: 2,
            param_count: 2000,
            bytes: 4000,
          }],
          matched_traced_weights: 2,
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
      }),
    }
  }

  #[test]
  fn diff_graphs_identical_and_json_round_trip() {
    let ir = minimal_ir("text", TraceMode::Prefill, &[("nn.Linear", 4)], 10_000);
    let report = diff_graphs("left.json", &ir, "right.json", &ir);
    assert!(report.identical);
    assert!(report.metadata_changes.is_empty());
    assert!(report.op_changes.is_empty());
    assert!(report.param_breakdown_changes.is_empty());

    let encoded = serde_json::to_string(&report).expect("serialize DiffReport");
    let decoded: DiffReport = serde_json::from_str(&encoded).expect("deserialize DiffReport");
    assert_eq!(decoded, report);
  }

  #[test]
  fn diff_graphs_detects_metadata_metrics_ops_and_safetensors_drift() {
    let left = minimal_ir(
      "text",
      TraceMode::Prefill,
      &[("nn.Linear", 4), ("aten.silu", 2)],
      10_000,
    );
    let mut right = minimal_ir(
      "text",
      TraceMode::Prefill,
      &[("nn.Linear", 6), ("aten.gelu", 1)],
      15_000,
    );
    right.model.dtype = "float16".to_owned();
    if let Some(pb) = right.summary.param_breakdown.as_mut() {
      pb.dense_ffn = 900;
    }
    if let Some(sf) = right
      .enrichment
      .as_mut()
      .and_then(|e| e.safetensors.as_mut())
    {
      sf.total_bytes = 2000;
      sf.dtype_breakdown = vec![SafetensorsDtypeStat {
        dtype: "F8_E4M3".to_owned(),
        tensor_count: 2,
        param_count: 2000,
        bytes: 2000,
      }];
    }

    let report = diff_graphs("a.json", &left, "b.json", &right);
    assert!(!report.identical);
    assert!(
      report
        .metadata_changes
        .iter()
        .any(|c| c.field == "dtype" && c.left == "bfloat16" && c.right == "float16")
    );
    assert!(
      report
        .metrics
        .iter()
        .any(|m| m.metric == "full_flops" && m.delta == 5000 && m.pct == Some(50.0))
    );
    assert_eq!(report.param_breakdown_changes.len(), 1);
    assert_eq!(report.param_breakdown_changes[0].metric, "dense_ffn");

    let by_op: BTreeMap<&str, OpChangeStatus> = report
      .op_changes
      .iter()
      .map(|c| (c.op.as_str(), c.status))
      .collect();
    assert_eq!(by_op.get("aten.gelu"), Some(&OpChangeStatus::Added));
    assert_eq!(by_op.get("aten.silu"), Some(&OpChangeStatus::Removed));
    assert_eq!(by_op.get("nn.Linear"), Some(&OpChangeStatus::Changed));
    assert_eq!(report.safetensors_dtype_changes.len(), 2);

    let json_val: serde_json::Value = serde_json::to_value(&report).expect("DiffReport to value");
    assert_eq!(json_val["op_changes"][0]["status"], "added");
    let decoded: DiffReport = serde_json::from_value(json_val).expect("DiffReport from value");
    assert_eq!(decoded, report);
  }

  #[test]
  fn diff_graph_sets_pairs_by_component_and_mode_detecting_drift_and_unmatched() {
    let prefill = minimal_ir("text", TraceMode::Prefill, &[("nn.Linear", 4)], 10_000);
    let decode = minimal_ir("text", TraceMode::Decode, &[("nn.Linear", 4)], 2_000);
    let vision = minimal_ir("vision", TraceMode::Prefill, &[("nn.Conv2d", 2)], 5_000);
    let audio = minimal_ir("audio", TraceMode::Prefill, &[("nn.Conv1d", 2)], 3_000);

    let same = diff_graph_sets(
      "dir_a",
      &[
        ("dir_a/graph_ir_prefill.json".to_owned(), prefill.clone()),
        ("dir_a/graph_ir_decode.json".to_owned(), decode.clone()),
      ],
      "dir_b",
      &[
        ("dir_b/graph_ir_decode.json".to_owned(), decode.clone()),
        ("dir_b/graph_ir_prefill.json".to_owned(), prefill.clone()),
      ],
    )
    .expect("identical set diff");
    assert!(same.identical);
    assert_eq!(same.matched_count, 2);
    assert_eq!(same.drifted_count, 0);
    assert!(same.left_only.is_empty());
    assert!(same.right_only.is_empty());

    let decode_drifted = minimal_ir("text", TraceMode::Decode, &[("nn.Linear", 5)], 2_500);
    let drifted = diff_graph_sets(
      "dir_a",
      &[
        ("dir_a/p.json".to_owned(), prefill.clone()),
        ("dir_a/d.json".to_owned(), decode),
        ("dir_a/v.json".to_owned(), vision),
      ],
      "dir_b",
      &[
        ("dir_b/p.json".to_owned(), prefill),
        ("dir_b/d.json".to_owned(), decode_drifted),
        ("dir_b/a.json".to_owned(), audio),
      ],
    )
    .expect("drifted set diff");
    assert!(!drifted.identical);
    assert_eq!(drifted.matched_count, 2);
    assert_eq!(drifted.drifted_count, 1);
    assert_eq!(drifted.left_only.len(), 1);
    assert_eq!(drifted.left_only[0].key, "vision:prefill");
    assert_eq!(drifted.right_only.len(), 1);
    assert_eq!(drifted.right_only[0].key, "audio:prefill");

    let encoded = serde_json::to_string(&drifted).expect("serialize DirectoryDiffReport");
    let decoded: DirectoryDiffReport =
      serde_json::from_str(&encoded).expect("deserialize DirectoryDiffReport");
    assert_eq!(decoded, drifted);
  }

  #[test]
  fn diff_graph_sets_rejects_duplicate_component_mode_keys() {
    let ir = minimal_ir("text", TraceMode::Prefill, &[("nn.Linear", 4)], 10_000);
    let err = diff_graph_sets(
      "dir_a",
      &[
        ("dir_a/graph_ir.json".to_owned(), ir.clone()),
        ("dir_a/graph_ir_copy.json".to_owned(), ir.clone()),
      ],
      "dir_b",
      &[("dir_b/graph_ir.json".to_owned(), ir)],
    )
    .expect_err("duplicate key must fail");
    let msg = err.to_string();
    assert!(msg.contains("duplicate graph key 'text:prefill'"));
    assert!(msg.contains("dir_a"));
  }
}
