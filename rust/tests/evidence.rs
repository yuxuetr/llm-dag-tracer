//! Offline conformance examples shared with the native CLI and other readers.
use std::fs;

use jsonschema::JSONSchema;
use serde_json::{Value, json};

fn read(path: &str) -> Value {
  serde_json::from_str(&fs::read_to_string(path).expect(path)).unwrap()
}

fn schema() -> JSONSchema {
  JSONSchema::compile(&read("schema/model-evidence-v1.json")).unwrap()
}

fn example(name: &str) -> Value {
  read(&format!("tests/fixtures/evidence/{name}.json"))
}

fn assert_valid(schema: &JSONSchema, doc: &Value) {
  if let Err(mut errors) = schema.validate(doc) {
    let e = errors.next().unwrap();
    panic!("{}: {e}", e.instance_path);
  }
}

#[test]
fn portable_schema_examples_and_failures() {
  let schema = schema();
  for name in ["minimal", "multi", "incomplete"] {
    assert_valid(&schema, &example(name));
  }
  for case in example("invalid").as_array().unwrap() {
    let mut doc = example(case["base"].as_str().unwrap());
    let pointer = case["pointer"].as_str().unwrap();
    if let Some(value) = case.get("value") {
      *doc.pointer_mut(pointer).unwrap() = value.clone();
    } else {
      let (parent, key) = pointer.rsplit_once('/').unwrap();
      doc
        .pointer_mut(parent)
        .unwrap()
        .as_object_mut()
        .unwrap()
        .remove(key)
        .unwrap();
    }
    assert!(!schema.is_valid(&doc), "{case}");
  }
}

#[test]
fn v1_optional_additions_and_exact_counts() {
  let schema = schema();
  let mut doc = example("minimal");
  doc["schema_version"] = json!("1.10.2");
  let c = &mut doc["components"][0];
  c["future_optional"] = json!({"label": "example"});
  c["parameters"] = json!({"unique": u64::MAX});
  assert_valid(&schema, &doc);
  let roundtrip: Value = serde_json::from_str(&doc.to_string()).unwrap();
  assert_eq!(
    roundtrip["components"][0]["parameters"]["unique"].as_u64(),
    Some(u64::MAX)
  );
  doc["components"][0]["parameters"]["unique"] =
    serde_json::from_str("18446744073709551616").unwrap();
  assert!(!schema.is_valid(&doc));
}
