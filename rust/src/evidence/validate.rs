//! Standalone checks that do not assume access to the producer's graph.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use jsonschema::JSONSchema;
use serde::Deserialize;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use crate::TracerError;

static CONTRACT: LazyLock<Result<(JSONSchema, Value), String>> = LazyLock::new(|| {
  let schema: Value = serde_json::from_str(super::SCHEMA).map_err(|e| e.to_string())?;
  let validator = JSONSchema::compile(&schema).map_err(|e| e.to_string())?;
  Ok((validator, schema))
});

type Check = Result<(), TracerError>;

/// Read a GraphIR or evidence document before projection or validation.
/// A regular Value parser silently keeps only the last copy of a member.
pub fn read_json(text: &str) -> Result<Value, TracerError> {
  let mut parser = serde_json::Deserializer::from_str(text);
  let value = UniqueJson::deserialize(&mut parser)?.0;
  parser.end()?;
  Ok(value)
}

struct UniqueJson(Value);
impl<'de> Deserialize<'de> for UniqueJson {
  fn deserialize<D: de::Deserializer<'de>>(parser: D) -> Result<Self, D::Error> {
    parser.deserialize_any(JsonVisitor).map(Self)
  }
}
struct JsonVisitor;
impl<'de> Visitor<'de> for JsonVisitor {
  type Value = Value;
  fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str("JSON with unique keys")
  }
  fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
    let mut out = serde_json::Map::new();
    while let Some(key) = map.next_key::<String>()? {
      if out.contains_key(&key) {
        return Err(de::Error::custom("duplicate JSON member"));
      }
      out.insert(key, map.next_value::<UniqueJson>()?.0);
    }
    Ok(Value::Object(out))
  }
  fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Value, S::Error> {
    let mut out = Vec::new();
    while let Some(v) = seq.next_element::<UniqueJson>()? {
      out.push(v.0);
    }
    Ok(Value::Array(out))
  }
  fn visit_unit<E>(self) -> Result<Value, E> {
    Ok(Value::Null)
  }
  fn visit_str<E>(self, s: &str) -> Result<Value, E> {
    Ok(s.into())
  }
  fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
    Ok(v.into())
  }
  fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
    Ok(v.into())
  }
  fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
    Ok(v.into())
  }
  fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
    Ok(v.into())
  }
}

fn fail(path: &str, reason: &str) -> Check {
  Err(TracerError::Evidence(format!("{path}: {reason}")))
}

fn array(v: &Value) -> &[Value] {
  v.as_array().map_or(&[], Vec::as_slice)
}
fn count(v: &Value) -> u128 {
  u128::from(v.as_u64().unwrap_or_default())
}

fn observations(
  value: &Value,
  path: &str,
  map: &Value,
  inherited: bool,
  schema: &Value,
  rule: &Value,
) -> Check {
  // Walk only the vocabulary this reader knows. Nullable v1 fields put the
  // value schema first and all references are local.
  let rule = rule["anyOf"].get(0).unwrap_or(rule);
  let rule = rule["$ref"]
    .as_str()
    .and_then(|r| r.strip_prefix('#'))
    .and_then(|p| schema.pointer(p))
    .unwrap_or(rule);
  // Draft 7 considers 1.0 integral. On this wire a rounded f64 cannot certify
  // an exact count, particularly for measurements above 2^53.
  if value.is_f64() && rule["type"] == "integer" {
    return fail(path, "expected exact integer encoding");
  }
  let state = map[path]["state"].as_str();
  if let Some(state) = state {
    if (state == "known") == value.is_null() {
      return fail(path, "observation state disagrees with value");
    }
    let sources = array(&map[path]["sources"]);
    if state == "conflict" && sources.iter().all(|s| s["value"] == sources[0]["value"]) {
      return fail(path, "conflict requires distinct values");
    }
  } else if value.is_null() {
    return fail(path, "null measurement needs a reason");
  }
  let covered = inherited || state.is_some();
  match value {
    Value::Object(obj) if !obj.is_empty() => {
      for (key, v) in obj {
        if let Some(child) = rule["properties"].get(key) {
          observations(v, &format!("{path}/{key}"), map, covered, schema, child)?;
        }
      }
    }
    Value::Array(a) if !a.is_empty() => {
      for (i, v) in a.iter().enumerate() {
        observations(
          v,
          &format!("{path}/{i}"),
          map,
          covered,
          schema,
          &rule["items"],
        )?;
      }
    }
    _ if !covered => return fail(path, "no evidence source"),
    _ => (),
  }
  Ok(())
}

fn weights(w: &Value, params: &Value, path: &str) -> Check {
  let status = &w["status"];
  let c = &w["coverage"];
  if status == "absent" {
    if [
      "coverage",
      "header_sha256",
      "num_shards",
      "parsed_shards",
      "total_params",
      "total_bytes",
      "total_tensors",
      "dtype_breakdown",
      "quant_aux_tensor_count",
      "lm_head_tied",
    ]
    .iter()
    .any(|&k| !w[k].is_null())
    {
      return fail(path, "absent checkpoint has storage claims");
    }
    return Ok(());
  }
  if count(&w["parsed_shards"]) > count(&w["num_shards"])
    || (w["all_shards_parsed"] == true && w["parsed_shards"] != w["num_shards"])
  {
    return fail(&format!("{path}/parsed_shards"), "invalid shard count");
  }
  if !array(&w["dtype_breakdown"]).is_empty() && w["all_shards_parsed"] == true {
    for (key, total) in [("bytes", "total_bytes"), ("tensor_count", "total_tensors")] {
      if array(&w["dtype_breakdown"])
        .iter()
        .map(|row| count(&row[key]))
        .sum::<u128>()
        != count(&w[total])
      {
        return fail(&format!("{path}/{total}"), "storage sum mismatch");
      }
    }
  }
  if w["quant_aux_bytes"].is_null() != w["quant_aux_elements"].is_null()
    || count(&w["quant_aux_bytes"]) > count(&w["total_bytes"])
    || count(&w["quant_aux_elements"]) > count(&w["total_params"])
    || count(&w["quant_aux_tensor_count"]) > count(&w["total_tensors"])
  {
    return fail(path, "invalid quantization auxiliary storage");
  }
  if c.is_null() {
    return if status == "legacy" {
      Ok(())
    } else {
      fail(&format!("{path}/coverage"), "missing inventory")
    };
  }
  let missing = array(&c["missing"]).len();
  let mismatches = array(&c["shape_mismatches"]).len();
  let accounted = count(&c["verified"])
    + count(&c["index_only"])
    + count(&c["unverified_layout"])
    + (missing + mismatches) as u128;
  if accounted != count(&c["expected"]) {
    return fail(
      &format!("{path}/coverage/verified"),
      "tensor counts do not balance",
    );
  }
  if status == "complete"
    && (c["verified_params"] != params["unique"]
      || count(&c["verified_params"]) > count(&w["total_params"]))
  {
    return fail(
      &format!("{path}/coverage/verified_params"),
      "component parameter count mismatch",
    );
  }
  let supported = match status.as_str() {
    Some("complete") => {
      w["all_shards_parsed"] == true
        && count(&w["num_shards"]) > 0
        && count(&c["verified"]) > 0
        && c["verified"] == c["expected"]
        && params["unique"].is_u64()
    }
    Some("shape_mismatch") => mismatches > 0,
    Some("index_only") => count(&c["index_only"]) > 0,
    Some("incomplete_shards") => w["all_shards_parsed"] != true || count(&w["num_shards"]) == 0,
    Some("unverified_layout") => count(&c["unverified_layout"]) > 0,
    // GraphIR may also flag missing traced aliases outside the expanded inventory.
    Some("missing" | "incomplete_scope") => true,
    _ => false,
  };
  if !supported {
    return fail(&format!("{path}/status"), "unsupported checkpoint claim");
  }
  Ok(())
}

fn component(c: &Value, path: &str, buckets: &[Value]) -> Check {
  let mut stacks = BTreeMap::new();
  for (i, l) in array(&c["layers"]).iter().enumerate() {
    let next = stacks.entry(l["stack"].as_str()).or_insert(0u64);
    if l["index"] != *next {
      return fail(
        &format!("{path}/layers/{i}/index"),
        "expected contiguous original indices",
      );
    }
    *next += 1;
  }
  let n = array(&c["layers"]).len();
  if stacks.len() == 1
    && let Some(depth) = c["architecture"]["num_hidden_layers"].as_u64()
    && depth != n as u64
  {
    return fail(
      &format!("{path}/architecture/num_hidden_layers"),
      "stack length mismatch",
    );
  }
  let p = &c["parameters"];
  let buffers = &p["buffers"];
  if count(&buffers["router_bias_elements"]) > count(&buffers["persistent_elements"]) {
    return fail(
      &format!("{path}/parameters/buffers/router_bias_elements"),
      "router bias exceeds persistent buffers",
    );
  }
  let unique = count(&p["unique"]);
  // Only the required v1 buckets partition the inventory. Optional subtotals can overlap.
  if let Some(b) = p["breakdown"].as_object()
    && buckets
      .iter()
      .filter_map(Value::as_str)
      .map(|key| count(&b[key]))
      .sum::<u128>()
      != unique
  {
    return fail(
      &format!("{path}/parameters/breakdown"),
      "parameter sum mismatch",
    );
  }
  let incl = &p["active_incl_embedding"];
  let excl = &p["active_excl_embedding"];
  if count(incl) > unique
    || count(excl) > unique
    || (!incl.is_null()
      && !excl.is_null()
      && (count(excl) > count(incl)
        || (!p["breakdown"].is_null()
          && count(excl) + count(&p["breakdown"]["embedding"]) != count(incl))))
  {
    return fail(
      &format!("{path}/parameters/active_incl_embedding"),
      "inconsistent active counts",
    );
  }
  if count(&p["sparse_ple_params"]) > unique
    || (!p["breakdown"].is_null()
      && count(&p["sparse_ple_params"]) > count(&p["breakdown"]["embedding"]))
  {
    return fail(
      &format!("{path}/parameters/sparse_ple_params"),
      "PLE exceeds embedding scope",
    );
  }
  let mut modes = BTreeSet::new();
  for (j, t) in array(&c["traces"]).iter().enumerate() {
    let tp = format!("{path}/traces/{j}");
    if !modes.insert(t["mode"].as_str()) {
      return fail(&format!("{tp}/mode"), "duplicate mode");
    }
    if matches!(c["pooling"].as_str(), Some("lasttoken" | "cls_token")) {
      if t["mode"] != "prefill" {
        return fail(&format!("{tp}/mode"), "sentence pooling requires prefill");
      }
      let output = &t["outputs"][0];
      let dims = array(&output["shape"]);
      if output["name"] != "sentence_embedding"
        || dims.len() != 2
        || (c["architecture"]["hidden_size"].is_u64()
          && dims[1].is_u64()
          && dims[1] != c["architecture"]["hidden_size"])
      {
        return fail(&format!("{tp}/outputs"), "incompatible pooled embedding");
      }
    }
    let compute = &t["compute"];
    if compute["coverage"] == "complete"
      && (!compute["traced_flops"].is_u64() || !compute["full_flops"].is_u64())
    {
      return fail(&format!("{tp}/compute/coverage"), "missing FLOP counts");
    }
    // Each measured op contributes at least once, even under partial coverage.
    for (traced, full) in [
      ("traced_flops", "full_flops"),
      ("traced_activation_bytes", "full_activation_bytes"),
    ] {
      if let (Some(a), Some(b)) = (compute[traced].as_u64(), compute[full].as_u64())
        && b < a
      {
        return fail(
          &format!("{tp}/compute/{full}"),
          "expanded count below traced count",
        );
      }
    }
    let k = &t["cache"];
    if !k.is_null() {
      if t["mode"] != "decode" {
        return fail(&format!("{tp}/mode"), "cache requires decode");
      }
      let layers = array(&k["per_layer_elems_per_token"]);
      if !layers.is_empty() {
        if n != 0 && layers.len() != n {
          return fail(
            &format!("{tp}/cache/per_layer_elems_per_token"),
            "wrong layer count",
          );
        }
        if let Some(total) = k["total_elems_per_token"].as_u64()
          && u128::from(total) != layers.iter().map(count).sum::<u128>()
        {
          return fail(
            &format!("{tp}/cache/total_elems_per_token"),
            "cache sum mismatch",
          );
        }
      }
    }
    if !t["weights"].is_null() {
      weights(&t["weights"], p, &format!("{tp}/weights"))?;
    }
  }
  Ok(())
}

/// Check the versioned schema and internal consistency, without loading a model.
pub fn validate_evidence(doc: &Value) -> Check {
  let (schema, shape) = CONTRACT
    .as_ref()
    .map_err(|e| TracerError::Evidence(e.clone()))?;
  if let Err(mut errors) = schema.validate(doc)
    && let Some(e) = errors.next()
  {
    return fail(&e.instance_path.to_string(), "schema violation");
  }
  let evidence = &doc["evidence"];
  if let Some(map) = evidence.as_object() {
    for path in map.keys() {
      for source in array(&map[path]["sources"]) {
        if let Some(id) = source["component"].as_str()
          && !array(&doc["components"]).iter().any(|c| {
            c["id"] == id
              && (source["mode"].is_null()
                || array(&c["traces"])
                  .iter()
                  .any(|t| t["mode"] == source["mode"]))
          })
        {
          return fail(path, "source component or mode was not traced");
        }
      }
      if ![
        "/identity",
        "/provenance",
        "/components",
        "/parent_parameters",
      ]
      .iter()
      .any(|root| path == root || path.starts_with(&format!("{root}/")))
        || doc.pointer(path).is_none()
      {
        return fail(path, "invalid evidence target");
      }
    }
  }
  for d in array(&doc["diagnostics"]) {
    if let Some(path) = d["pointer"].as_str()
      && doc.pointer(path).is_none()
    {
      return fail(path, "unknown diagnostic target");
    }
  }
  for key in ["identity", "provenance", "components", "parent_parameters"] {
    if let Some(v) = doc.get(key) {
      observations(
        v,
        &format!("/{key}"),
        evidence,
        false,
        shape,
        &shape["properties"][key],
      )?;
    }
  }
  let parent = &doc["parent_parameters"];
  if !parent.is_null() {
    let (e, d, s) = (
      count(&parent["encoder"]),
      count(&parent["decoder"]),
      count(&parent["shared"]),
    );
    if s > e.min(d) || e + d + count(&parent["parent_only"]) != count(&parent["unique"]) + s {
      return fail(
        "/parent_parameters/unique",
        "shared parameters must be counted once",
      );
    }
  }
  let mut ids = BTreeSet::new();
  let buckets = array(&shape["definitions"]["breakdown"]["required"]);
  for (i, c) in array(&doc["components"]).iter().enumerate() {
    let path = format!("/components/{i}");
    let id = c["id"].as_str().unwrap_or_default();
    if !ids.insert(id) {
      return fail(&format!("{path}/id"), "duplicate component");
    }
    // BART and T5 use text_encoder for the component but encoder for the parent bucket.
    let role = if id == "text_encoder" { "encoder" } else { id };
    if matches!(role, "encoder" | "decoder")
      && !parent.is_null()
      && !c["parameters"].is_null()
      && parent[role] != c["parameters"]["unique"]
    {
      return fail(
        &format!("{path}/parameters/unique"),
        "parent inventory mismatch",
      );
    }
    component(c, &path, buckets)?;
  }
  Ok(())
}
