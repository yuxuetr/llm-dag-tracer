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

type Group<'a> = [(&'a GraphIr, &'a Value)];

fn config_source(ir: &GraphIr, key: &str) -> Value {
  let tag = ir
    .model
    .config_sources
    .get(key)
    .map(String::as_str)
    .unwrap_or_default();
  let (kind, locator) = match tag {
    "config" => ("effective_config", key),
    "default" => ("framework_default", key),
    "fallback" | "override" | "derived" | "inferred" => (tag, key),
    _ => match tag.strip_prefix("declared:").filter(|k| token(k)) {
      Some(k) => ("config", k),
      None => ("graph", key),
    },
  };
  json!({"kind":kind,"locator":locator,"component":ir.model.component,"mode":ir.trace.mode})
}

// Resolve only observations in the same component and field scope. Preserve both
// observations on disagreement, regardless of which mode sorted first.
fn field(group: &Group<'_>, key: &str, pointer: &str, evidence: &mut Value) -> Value {
  let mut values = Vec::new();
  let mut sources = Vec::new();
  for (ir, raw) in group {
    let v = &raw["model"][key];
    if v.is_null() || v.as_str().is_some_and(|s| !token(s)) {
      continue;
    }
    values.push(v);
    sources.push(config_source(ir, key));
  }
  let Some(first) = values.first().copied() else {
    evidence[pointer] = unknown("unavailable_metadata");
    return Value::Null;
  };
  if values.iter().any(|v| *v != first) {
    for (source, v) in sources.iter_mut().zip(values) {
      source["value"] = v.clone();
    }
    evidence[pointer] =
      json!({"state":"conflict","sources":sources,"reason":"different_observations"});
    return Value::Null;
  }
  if key == "resolved_class" {
    sources.push(json!({"kind":"framework_model","locator":"model.resolved_class"}));
  }
  evidence[pointer] = json!({"state":"known","sources":sources});
  first.clone()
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
    component["resolved_class"] = field(
      &group,
      "resolved_class",
      &format!("{path}/resolved_class"),
      &mut evidence,
    );
    for key in ["hidden_size", "head_dim"] {
      component["architecture"][key] = field(
        &group,
        key,
        &format!("{path}/architecture/{key}"),
        &mut evidence,
      );
    }
    let mut traces = Vec::new();
    for (j, &(ir, raw)) in group.iter().enumerate() {
      let tp = format!("{path}/traces/{j}");
      evidence[&tp] = known("graph", "trace");
      let mut trace = json!({"mode":ir.trace.mode});
      trace["dtype"] = field(&[(ir, raw)], "dtype", &format!("{tp}/dtype"), &mut evidence);
      trace["cache_len"] = raw["trace"]["cache_len"].clone();
      if trace["cache_len"].is_null() {
        evidence[format!("{tp}/cache_len")] = unknown("missing_trace_setting");
      }
      traces.push(trace);
    }
    component["traces"] = Value::Array(traces);
    components.push(component);
  }
  if let Some(entries) = evidence.as_object() {
    for (pointer, entry) in entries {
      if entry["state"] == "conflict" {
        diagnostics.push(json!({"code":"conflict","pointer":pointer,"reason":entry["reason"]}));
      }
    }
  }
  Ok(
    json!({"schema":"model-evidence","schema_version":"1.0.0","identity":identity,
    "provenance":provenance,"components":components,"evidence":evidence,"diagnostics":diagnostics}),
  )
}
