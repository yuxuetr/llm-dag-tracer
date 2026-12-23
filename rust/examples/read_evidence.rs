//! Read the text decode profile of a local v1 report without Python.
use std::{env, error::Error, fs};

use llm_dag_tracer_rs::evidence::{read_json, validate_evidence};
use serde_json::{Value, json};

fn read_decode(doc: &Value) -> Result<Value, Box<dyn Error>> {
  validate_evidence(doc)?;
  let (index, text) = doc["components"]
    .as_array()
    .ok_or("missing components")?
    .iter()
    .enumerate()
    .find(|(_, c)| c["id"] == "text")
    .ok_or("missing text")?;
  let decode = text["traces"]
    .as_array()
    .ok_or("missing traces")?
    .iter()
    .find(|t| t["mode"] == "decode")
    .ok_or("missing decode")?;
  let mut pointer = format!("/components/{index}/architecture/hidden_size");
  while doc["evidence"].get(&pointer).is_none() {
    pointer.truncate(pointer.rfind('/').ok_or("missing source")?);
  }
  let entry = &doc["evidence"][&pointer];
  let width = &text["architecture"]["hidden_size"];
  if width.is_null() || entry["state"] != "known" {
    return Err("width unavailable".into());
  }
  let identity = &doc["identity"];
  let warnings: Vec<_> = doc["diagnostics"]
    .as_array()
    .ok_or("missing diagnostics")?
    .iter()
    .filter(|d| d["code"] == "weak_identity")
    .map(|d| &d["reason"])
    .collect();
  let compute = &decode["compute"];
  Ok(json!({
    "model_id": identity["model_id"],
    "source_revision": identity["source_revision"],
    "config_sha256": identity["config_sha256"],
    "config_origin": identity["config_origin"],
    "weak_identity": warnings,
    "component": text["id"],
    "hidden_size": width,
    "width_evidence": pointer,
    "origin": entry["sources"][0]["locator"],
    "unique": text["parameters"]["unique"],
    "per_layer": decode["cache"]["per_layer_elems_per_token"],
    "weights": decode["weights"]["status"],
    "full_flops": compute["full_flops"],
    "flops_per_mac": compute["flops_per_mac"],
    "compute_coverage": compute["coverage"],
  }))
}

fn main() -> Result<(), Box<dyn Error>> {
  let mut paths = env::args_os().skip(1);
  let path = paths.next().ok_or("expected a report path")?;
  if path == "--validate-only" {
    let mut count = 0;
    for report in paths {
      validate_evidence(&read_json(&fs::read_to_string(report)?)?)?;
      count += 1;
    }
    if count == 0 {
      return Err("expected at least one report".into());
    }
    println!("validated {count} reports");
    return Ok(());
  }
  if paths.next().is_some() {
    return Err("use --validate-only to read multiple reports".into());
  }
  let doc = read_json(&fs::read_to_string(path)?)?;
  println!("{}", read_decode(&doc)?);
  Ok(())
}

#[test]
fn public_report_preserves_large_integers() {
  let mut doc: Value =
    serde_json::from_str(include_str!("../../examples/qwen3-8b.evidence.json")).unwrap();
  doc["components"][0]["traces"][0]["compute"]["full_flops"] = json!(9_007_199_254_740_993u64);
  let result = read_decode(&doc).unwrap();
  assert_eq!(result["full_flops"], 9_007_199_254_740_993u64);
  assert_eq!(result["unique"], 8_190_735_360u64);
  assert_eq!(result["per_layer"], json!(vec![2048; 36]));
  assert_eq!(result["compute_coverage"], "partial");
  assert_eq!(result["model_id"], "Qwen/Qwen3-8B");
  assert_eq!(result["weak_identity"], json!(["incomplete_origin"]));
  assert_eq!(
    result["width_evidence"],
    "/components/0/architecture/hidden_size"
  );
  assert_eq!(result["flops_per_mac"], Value::Null);
  doc["schema_version"] = json!("1.1.0");
  assert_eq!(read_decode(&doc).unwrap(), result);
  doc["schema_version"] = json!("2.0.0");
  assert!(read_decode(&doc).is_err());
}

#[test]
fn optional_inventory_and_required_width_are_distinct() {
  let mut doc: Value =
    serde_json::from_str(include_str!("../../examples/qwen3-8b.evidence.json")).unwrap();
  doc["components"][0]
    .as_object_mut()
    .unwrap()
    .remove("parameters");
  doc["evidence"]
    .as_object_mut()
    .unwrap()
    .retain(|k, _| !k.starts_with("/components/0/parameters"));
  let profile = read_decode(&doc).unwrap();
  assert_eq!(profile.get("unique"), Some(&Value::Null));
  doc["components"][0]["architecture"]
    .as_object_mut()
    .unwrap()
    .remove("hidden_size");
  doc["evidence"]
    .as_object_mut()
    .unwrap()
    .remove("/components/0/architecture/hidden_size");
  validate_evidence(&doc).unwrap();
  assert!(read_decode(&doc).is_err());
}
