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

use llm_dag_tracer_rs::evidence::export_evidence;

fn graph(component: &str, mode: &str) -> Value {
  json!({
    "schema_version": 1,
    "model": {"model_id":"Qwen/Qwen3-8B","model_type":"qwen3","component":component,
      "config_sha256":"fd4b10f2795e3d106d9452f6b36aba1bc573c1a3a846f8968ae209cd0e191ce9",
      "config_sources":{"config_sha256":"declared"},"source_revision":"b968826d9c46dd6066d109eabc6255188de91218"},
    "trace":{"mode":mode,"seq_len":if mode=="prefill"{8}else{1},"batch_size":1,
      "tracer_version":"0.18.0","torch_version":"2.15.0","transformers_version":"5.26.0"},
    "summary":{"num_nodes":0,"num_ops":0,"num_edges":0,"traced_param_count":0,
       "traced_param_bytes":0,"full_param_count":8190735360u64,"full_param_bytes":16381470720u64},
    "layer_folding":{"folded":false,"original_num_layers":0,"traced_num_layers":0}
  })
}

#[test]
fn identity_is_stable_across_modes_and_components() {
  let mut graphs = [
    graph("vision", "prefill"),
    graph("text", "prefill"),
    graph("text", "decode"),
  ];
  graphs[0]["enrichment"] = json!({"source":"Qwen/Qwen3-8B","repo_kind":"transformers"});
  let doc = export_evidence(&graphs).unwrap();
  assert_valid(&schema(), &doc);
  graphs.reverse();
  assert_eq!(
    doc.to_string(),
    export_evidence(&graphs).unwrap().to_string()
  );
  let id = &doc["identity"];
  assert_eq!(id["model_id"], "Qwen/Qwen3-8B");
  assert_eq!(id["source"], "Qwen/Qwen3-8B");
  assert_eq!(id["config_sha256"], graphs[0]["model"]["config_sha256"]);
  assert_eq!(id["config_origin"], "declared");
  assert!(id.get("raw_config_sha256").is_none() && id.get("header_sha256").is_none());
  assert_eq!(doc["components"][0]["id"], "text");
  assert_eq!(doc["components"][0]["traces"][0]["mode"], "decode");
  assert_eq!(doc["provenance"]["transformers_version"], "5.26.0");
  assert!(doc["provenance"].get("framework_commit").is_none());
  assert!(export_evidence(&[]).is_err());
  assert!(export_evidence(&[graphs[0].clone(), graphs[0].clone()]).is_err());
}

#[test]
fn refuse_incompatible_or_invalid_inputs() {
  let a = graph("text", "prefill");
  for (key, value) in [
    ("/model/model_id", json!("Qwen/Qwen3-30B-A3B")),
    ("/model/source_revision", json!("main")),
    ("/model/config_sha256", json!("a".repeat(64))),
    ("/model/config_sources/config_sha256", json!("effective")),
    ("/trace/tracer_version", json!("v2")),
    ("/trace/torch_version", json!("2.13.0")),
    ("/trace/transformers_version", json!("5.28.0")),
    ("/trace/batch_size", json!(2)),
    ("/summary/full_param_count", json!(100)),
    ("/summary/num_ops", json!(1)),
    ("/schema_version", json!(2)),
  ] {
    let mut b = graph("text", "decode");
    *b.pointer_mut(key).unwrap() = value;
    assert!(export_evidence(&[a.clone(), b]).is_err(), "{key}");
  }
  let mut b = graph("vision", "prefill");
  b["trace"]["seq_len"] = json!(2);
  assert!(export_evidence(&[a, b]).is_err());
}

#[test]
fn complete_header_digests_must_agree_within_a_component() {
  let mut a = graph("text", "prefill");
  let mut b = graph("text", "decode");
  for g in [&mut a, &mut b] {
    g["enrichment"] = json!({"source":"Qwen/Qwen3-8B","repo_kind":"transformers","safetensors":{
      "sharded":false,"num_shards":1,"parsed_shards":1,"all_shards_parsed":true,
      "total_tensors":1,"total_params":42,"total_bytes":84,"header_sha256":"b".repeat(64)
    }});
  }
  assert!(export_evidence(&[a.clone(), b.clone()]).is_ok());
  b["enrichment"]["safetensors"]["header_sha256"] = json!("c".repeat(64));
  assert!(export_evidence(&[a, b]).is_err());
}

#[test]
fn aliases_sources_and_zero_are_preserved() {
  let mut g = graph("text", "prefill");
  g["model"]["model_type"] = json!("gpt2");
  g["model"]["hidden_size"] = json!(768);
  g["model"]["head_dim"] = json!(64);
  g["model"]["dtype"] = json!("float32");
  g["model"]["resolved_class"] = json!("GPT2LMHeadModel");
  g["trace"]["cache_len"] = json!(0);
  for (origin, kind, key) in [
    ("declared:n_embd", "config", "n_embd"),
    (
      "declared:vision_config.hidden_size",
      "config",
      "vision_config.hidden_size",
    ),
    ("default", "framework_default", "hidden_size"),
    ("config", "effective_config", "hidden_size"),
  ] {
    g["model"]["config_sources"] = json!({"hidden_size":origin,"head_dim":"derived","dtype":"override","resolved_class":"inferred"});
    let doc = export_evidence(&[g.clone()]).unwrap();
    assert_valid(&schema(), &doc);
    let e = &doc["evidence"];
    for k in e.as_object().unwrap().keys() {
      assert!(doc.pointer(k).is_some(), "{k}");
    }
    let src = &e["/components/0/architecture/hidden_size"]["sources"][0];
    assert_eq!(src["locator"], key);
    assert_eq!(src["kind"], kind);
    assert_eq!(
      e["/components/0/architecture/head_dim"]["sources"][0]["kind"],
      "derived"
    );
    assert_eq!(
      e["/components/0/resolved_class"]["sources"][0]["kind"],
      "inferred"
    );
    assert_eq!(
      e["/components/0/traces/0/dtype"]["sources"][0]["kind"],
      "override"
    );
    assert_eq!(doc["components"][0]["traces"][0]["cache_len"], 0);
  }
  g["trace"].as_object_mut().unwrap().remove("cache_len");
  g["model"]["config_sources"]["dtype"] = json!("fallback");
  let doc = export_evidence(&[g]).unwrap();
  assert_eq!(
    doc["evidence"]["/components/0/traces/0/cache_len"]["state"],
    "unknown"
  );
  assert_eq!(
    doc["evidence"]["/components/0/traces/0/dtype"]["sources"][0]["kind"],
    "fallback"
  );
}

#[test]
fn conflicting_widths_survive_without_private_metadata() {
  let mut a = graph("vision", "prefill");
  a["model"]["model_id"] = json!("/Users/private/model");
  a["model"]["source_revision"] = json!("hf_private");
  a["model"]["hidden_size"] = json!(768);
  a["model"]["config_sources"]["hidden_size"] = json!("declared:vision_config.hidden_size");
  a["model"]["resolved_class"] = json!("sk-private");
  a["trace"]["warnings"] = json!(["/Users/private bearer secret"]);
  a["trace"]["torch_version"] = json!("2.15+hf_private");
  let mut b = a.clone();
  b["trace"]["mode"] = json!("decode");
  b["model"]["hidden_size"] = json!(512);
  b["model"]["config_sources"]["hidden_size"] = json!("declared:/tmp/private/key");
  let doc = export_evidence(&[a, b]).unwrap();
  assert_valid(&schema(), &doc);
  assert!(!doc.to_string().contains("private"));
  assert!(!doc.to_string().contains("secret"));
  let p = "/components/0/architecture/hidden_size";
  assert!(doc.pointer(p).unwrap().is_null());
  let entry = &doc["evidence"][p];
  assert_eq!(entry["state"], "conflict");
  assert_eq!(entry["sources"][0]["value"], 512);
  assert_eq!(entry["sources"][1]["value"], 768);
  assert_eq!(entry["sources"][1]["mode"], "prefill");
  assert!(
    doc["diagnostics"]
      .as_array()
      .unwrap()
      .iter()
      .any(|d| d["pointer"] == p)
  );
}

#[cfg(feature = "pyo3")]
use llm_dag_tracer_rs::{ComponentKind, TraceOptions, extract_from_config_json_raw};

#[cfg(feature = "pyo3")]
fn upstream(config: &str, opts: TraceOptions) -> Value {
  let raw = extract_from_config_json_raw(
    config,
    None,
    &TraceOptions {
      enrich: false,
      ..opts
    },
  )
  .unwrap();
  serde_json::from_str(&raw).unwrap()
}

#[cfg(feature = "pyo3")]
#[test]
fn task_outputs_and_asymmetric_stacks() {
  let config = include_str!("../../examples/configs/whisper_mini.json");
  let graphs = [ComponentKind::Encoder, ComponentKind::Decoder].map(|component| {
    upstream(
      config,
      TraceOptions {
        component,
        ..Default::default()
      },
    )
  });
  let doc = export_evidence(&graphs).unwrap();
  assert_valid(&schema(), &doc);
  for (index, layers, heads, ffn) in [(0, 6, 8, 192), (1, 4, 4, 128)] {
    let a = &doc["components"][index]["architecture"];
    assert_eq!(a["num_hidden_layers"], layers);
    assert_eq!(a["num_attention_heads"], heads);
    assert_eq!(a["intermediate_size"], ffn);
  }
  let raw = upstream(
    include_str!("../../tests/fixtures/upstream/roberta-large-mnli.json"),
    TraceOptions::default(),
  );
  let doc = export_evidence(&[raw]).unwrap();
  assert_valid(&schema(), &doc);
  let c = &doc["components"][0];
  assert_eq!(c["resolved_class"], "RobertaForSequenceClassification");
  assert_eq!(c["traces"][0]["outputs"][0]["name"], "logits");
  assert_eq!(c["traces"][0]["outputs"][0]["shape"], json!([1, 3]));
}

#[test]
fn declared_head_and_selected_backbone_stay_separate() {
  let mut g = graph("text", "prefill");
  g["model"]["architectures"] = json!(["Qwen3ForCausalLM"]);
  g["model"]["resolved_class"] = json!("Qwen3Model");
  g["model"]["config_sources"] = json!({"resolved_class":"declared:modules.json","sentence_embedding":"1_Pooling/config.json:lasttoken"});
  g["model"]["rope_scaling"] = json!({"rope_type":"linear","factor":2.0,"other":"/tmp/private"});
  g["outputs"] = json!([{"name":"sentence_embedding","shape":[2,4096],"dtype":"bfloat16"}]);
  let doc = export_evidence(&[g]).unwrap();
  assert_valid(&schema(), &doc);
  let c = &doc["components"][0];
  assert_eq!(c["architectures"][0], "Qwen3ForCausalLM");
  assert_eq!(c["resolved_class"], "Qwen3Model");
  assert_eq!(c["pooling"], "lasttoken");
  assert_eq!(c["architecture"]["rope_scaling"]["factor"], 2.0);
  assert!(!doc.to_string().contains("private"));
  let doc = export_evidence(&[graph("vision", "prefill")]).unwrap();
  assert!(
    doc["diagnostics"]
      .as_array()
      .unwrap()
      .iter()
      .any(|d| d["code"] == "component_scope")
  );
}
