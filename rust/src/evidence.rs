//! Portable, offline evidence projected from one compatible GraphIR set.
use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::atlas::{check_graph_set, public_identifier};
use crate::{GraphIr, TracerError};

/// The wire contract, also available without Python or filesystem access.
pub const SCHEMA: &str = include_str!("../schema/model-evidence-v1.json");

fn invalid(reason: &str) -> TracerError {
  TracerError::IntegrityViolation(reason.to_owned())
}

fn token(value: &str) -> bool {
  public_identifier(value) && !value.contains('/')
}

fn repository(value: &str) -> bool {
  value
    .split_once('/')
    .is_some_and(|(owner, name)| token(owner) && token(name))
}

fn known(kind: &str, locator: &str) -> Value {
  json!({"state":"known","sources":[{"kind":kind,"locator":locator}]})
}

fn unknown(reason: &str) -> Value {
  json!({"state":"unknown","reason":reason})
}

/// Validate before filtering any private metadata. Keep the original JSON beside
/// each typed graph so a missing legacy counter stays distinct from a real zero.
pub fn export_evidence(inputs: &[Value]) -> Result<Value, TracerError> {
  let graphs = inputs
    .iter()
    .map(GraphIr::deserialize)
    .collect::<Result<Vec<_>, _>>()?;
  let first = graphs
    .first()
    .ok_or_else(|| invalid("empty evidence input"))?;
  let mut groups = BTreeMap::<&str, Vec<(&GraphIr, &Value)>>::new();
  let mut origin = None;
  for (ir, raw) in graphs.iter().zip(inputs) {
    ir.validate_invariants()?;
    if !token(&ir.model.component) || !token(&ir.model.model_type) {
      return Err(invalid("invalid component or model type"));
    }
    if let Some(value) = ir
      .model
      .config_sources
      .get("config_sha256")
      .map(String::as_str)
      && matches!(value, "declared" | "effective")
      && origin.replace(value).is_some_and(|old| old != value)
    {
      return Err(invalid("conflicting config digest origins"));
    }
    groups
      .entry(&ir.model.component)
      .or_default()
      .push((ir, raw));
  }
  check_graph_set(&graphs)?;
  let m = &first.model;
  let t = &first.trace;
  let id = repository(&m.model_id).then_some(&m.model_id);
  let mut identity = json!({"model_id":id, "config_sha256":m.config_sha256});
  let mut evidence = json!({"/identity":known("graph","model"),"/provenance":known("graph","trace"),
    "/provenance/graph_ir_version":known("graph","schema_version")});
  let mut diagnostics = Vec::new();
  if id.is_none() {
    evidence["/identity/model_id"] = unknown("no_portable_id");
  }
  if m.config_sha256.is_none() {
    evidence["/identity/config_sha256"] = unknown("missing_digest");
  } else if let Some(value) = origin {
    identity["config_origin"] = json!(value);
  }
  if let Some(source) = graphs
    .iter()
    .find_map(|g| g.enrichment.as_ref())
    .map(|e| &e.source)
    && repository(source)
  {
    identity["source"] = json!(source);
    evidence["/identity/source"] = known("graph", "enrichment.source");
  }
  if let Some(rev) = m.source_revision.as_deref().filter(|s| token(s)) {
    identity["source_revision"] = json!(rev);
  }
  if id.is_none() || identity["source_revision"].is_null() || m.config_sha256.is_none() {
    diagnostics
      .push(json!({"code":"weak_identity","pointer":"/identity","reason":"incomplete_origin"}));
  }
  let mut provenance = json!({"graph_ir_version":first.schema_version});
  for (key, value) in [
    ("torch_version", &t.torch_version),
    ("tracer_version", &t.tracer_version),
    ("transformers_version", &t.transformers_version),
  ] {
    if let Some(v) = value.as_deref().filter(|s| token(s)) {
      provenance[key] = json!(v);
    }
  }
  let mut components = Vec::new();
  for (i, (id, mut group)) in groups.into_iter().enumerate() {
    group.sort_by_key(|(ir, _)| ir.trace.mode.as_str());
    let path = format!("/components/{i}");
    let mut component = json!({"id":id,"model_type":group[0].0.model.model_type});
    evidence[&path] = known("graph", "model");
    let mut traces = Vec::new();
    for (j, (ir, _)) in group.iter().enumerate() {
      let tp = format!("{path}/traces/{j}");
      evidence[&tp] = known("graph", "trace");
      traces.push(json!({"mode":ir.trace.mode}));
    }
    component["traces"] = Value::Array(traces);
    components.push(component);
  }
  Ok(
    json!({"schema":"model-evidence","schema_version":"1.0.0","identity":identity,
    "provenance":provenance,"components":components,"evidence":evidence,"diagnostics":diagnostics}),
  )
}
