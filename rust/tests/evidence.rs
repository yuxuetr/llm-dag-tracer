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
fn adjacent_rotary_bases_survive_native_json_and_disagree_across_modes() {
  // StarCoder2 3B and the adjacent binary64 value previously emitted by the CLI.
  let parsed = |mode, theta: f64| {
    let mut g = graph("text", mode);
    g["model"]["rope_theta"] = json!(theta);
    serde_json::from_slice::<Value>(&serde_json::to_vec(&g).unwrap()).unwrap()
  };
  let theta = 999_999.442_035_881_3_f64;
  let prefill = parsed("prefill", theta);
  let doc = export_evidence(std::slice::from_ref(&prefill)).unwrap();
  let reread: Value = serde_json::from_slice(&serde_json::to_vec(&doc).unwrap()).unwrap();
  let path = "/components/0/architecture/rope_theta";
  assert_eq!(reread.pointer(path).unwrap().as_f64(), Some(theta));
  let decode = parsed("decode", f64::from_bits(theta.to_bits() - 1));
  let mixed = export_evidence(&[prefill, decode]).unwrap();
  assert_eq!(mixed["evidence"][path]["state"], "conflict");
  assert!(mixed.pointer(path).unwrap().is_null());
}

#[test]
fn exact_config_bytes_survive_export_and_cannot_be_mixed() {
  let mut a = graph("text", "prefill");
  let mut b = graph("text", "decode");
  let raw = json!("f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30");
  a["model"]["config_sources"]["raw_config_sha256"] = raw.clone();
  let doc = export_evidence(&[a.clone()]).unwrap();
  assert_eq!(doc["identity"]["raw_config_sha256"], raw);
  assert_valid(&schema(), &doc);
  assert!(export_evidence(&[a.clone(), b.clone()]).is_err());
  b["model"]["config_sources"]["raw_config_sha256"] = json!("0".repeat(64));
  assert!(export_evidence(&[a.clone(), b]).is_err());
  a["model"]["config_sources"]["raw_config_sha256"] = json!("invalid");
  assert!(export_evidence(&[a]).is_err());
}

#[test]
fn distinguish_immutable_mutable_and_conflicting_origins() {
  let mut g = graph("text", "prefill");
  let reasons = |g: &Value| {
    let doc = export_evidence(std::slice::from_ref(g)).unwrap();
    doc["diagnostics"]
      .as_array()
      .unwrap()
      .iter()
      .filter(|d| d["code"] == "weak_identity")
      .map(|d| d["reason"].clone())
      .collect::<Vec<_>>()
  };
  assert!(reasons(&g).is_empty());
  let revision = g["model"]["source_revision"].take();
  assert_eq!(reasons(&g), [json!("incomplete_origin")]);
  for rev in ["main", "b968826d", &"A".repeat(40), &"z".repeat(40)] {
    g["model"]["source_revision"] = json!(rev);
    assert_eq!(reasons(&g), [json!("mutable_revision")]);
  }
  g["model"]["source_revision"] = revision;
  g["enrichment"] = json!({"source":"other/model","repo_kind":"transformers"});
  assert_eq!(reasons(&g), [json!("conflicting_repository")]);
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
  let mut vision = a.clone();
  vision["model"]["component"] = json!("vision");
  vision["enrichment"]["safetensors"]["header_sha256"] = json!("c".repeat(64));
  let mixed = export_evidence(&[vision.clone(), a.clone(), b.clone()]).unwrap();
  let components = mixed["components"].as_array().unwrap();
  for component in components {
    let expected = if component["id"] == "vision" {
      "c"
    } else {
      "b"
    };
    for trace in component["traces"].as_array().unwrap() {
      assert_eq!(trace["weights"]["header_sha256"], expected.repeat(64));
    }
  }
  vision["model"]["source_revision"] = json!("e".repeat(40));
  assert!(export_evidence(&[a.clone(), vision]).is_err());
  b["enrichment"]["safetensors"]["header_sha256"] = json!("c".repeat(64));
  assert!(export_evidence(&[a, b]).is_err());
}

#[test]
fn parameter_identity_is_distinct_from_missing_aliases() {
  let mut g = graph("text", "prefill");
  let path = "/components/0/parameters/tie_word_embeddings";
  let absent = export_evidence(&[g.clone()]).unwrap();
  assert!(absent.pointer(path).is_none());
  g["model"]["config_sources"]["tie_word_embeddings"] = json!("distinct_parameters");
  let doc = export_evidence(&[g.clone()]).unwrap();
  assert_eq!(doc.pointer(path), Some(&json!(false)));
  assert_eq!(
    doc["evidence"][path]["sources"][0]["kind"],
    "framework_model"
  );
  let mut other = g.clone();
  other["trace"]["mode"] = json!("decode");
  other["model"]["config_sources"]["tie_word_embeddings"] = json!("shared_parameter");
  assert_eq!(
    export_evidence(&[other.clone()]).unwrap().pointer(path),
    Some(&json!(true))
  );
  assert!(export_evidence(&[g, other]).is_err());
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
fn expert_geometry_needs_all_official_projections() {
  for (family, width, shared, count) in [
    ("qwen3_moe", 32, 0, 0),
    ("deepseek_v2", 32, 64, 2),
    ("deepseek_v3", 32, 64, 2),
  ] {
    let config = json!({
      "model_type":family,"hidden_size":64,"intermediate_size":128,"vocab_size":128,
      "num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":4,
      "moe_intermediate_size":32,"num_experts_per_tok":2,"num_experts":4,
      "n_routed_experts":4,"n_shared_experts":2,"first_k_dense_replace":1,
      "kv_lora_rank":16,"q_lora_rank":16,"qk_nope_head_dim":8,
      "qk_rope_head_dim":8,"v_head_dim":8,"n_group":1,"topk_group":1
    });
    let mut g = upstream(&config.to_string(), TraceOptions::default());
    let doc = export_evidence(&[g.clone()]).unwrap();
    let arch = &doc["components"][0]["architecture"];
    assert_eq!(arch["intermediate_size"], 128);
    assert_eq!(arch["moe_intermediate_size"], width, "{family}");
    assert_eq!(arch["shared_intermediate_size"], shared);
    assert_eq!(arch["num_shared_experts"], count);
    for w in g["weights"].as_array_mut().unwrap() {
      if w["fqn"].as_str().unwrap().ends_with("experts.gate_up_proj") {
        w["fqn"] = json!("opaque.pack");
      }
    }
    let opaque = export_evidence(&[g]).unwrap();
    assert!(opaque["components"][0]["architecture"]["moe_intermediate_size"].is_null());
  }
}

#[cfg(feature = "pyo3")]
#[test]
fn expert_geometry_matches_additional_official_blocks() {
  for (family, width, shared, count) in [
    ("qwen2_moe", 32, 96, 1),
    ("dots1", 32, 64, 2),
    ("deepseek_v32", 32, 64, 2),
    ("lfm2_moe", 32, 0, 0),
    ("olmoe", 128, 0, 0),
    ("phimoe", 128, 0, 0),
    ("granitemoe", 128, 0, 0),
    ("granitemoehybrid", 128, 96, 1),
  ] {
    let mut config = json!({
      "model_type":family,"hidden_size":64,"intermediate_size":128,"vocab_size":128,
      "num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":4,
      "moe_intermediate_size":32,"num_experts_per_tok":2,"num_experts":4,
      "n_routed_experts":4,"num_local_experts":4,"n_shared_experts":2,
      "first_k_dense_replace":1,"num_dense_layers":1,"shared_intermediate_size":96,
      "shared_expert_intermediate_size":96,"kv_lora_rank":16,"q_lora_rank":16,
      "qk_nope_head_dim":8,"qk_rope_head_dim":8,"v_head_dim":8,"n_group":1,"topk_group":1,
      "index_topk":4,"index_head_dim":16,"index_n_heads":2,"bos_token_id":1,"eos_token_id":2
    });
    if matches!(family, "lfm2_moe" | "granitemoehybrid") {
      config["layer_types"] = json!(vec!["full_attention"; 3]);
    }
    let mut g = upstream(&config.to_string(), TraceOptions::default());
    let doc = export_evidence(std::slice::from_ref(&g)).unwrap();
    let arch = &doc["components"][0]["architecture"];
    assert_eq!(arch["moe_intermediate_size"], width, "{family}");
    assert_eq!(arch["shared_intermediate_size"], shared, "{family}");
    assert_eq!(arch["num_shared_experts"], count, "{family}");
    let suffix = match family {
      "granitemoehybrid" => "shared_mlp.input_linear.weight",
      "qwen2_moe" => "shared_expert_gate.weight",
      "dots1" | "deepseek_v32" => "shared_experts.down_proj.weight",
      "granitemoe" | "phimoe" => "router.weight",
      _ => "experts.down_proj",
    };
    let w = g["weights"]
      .as_array_mut()
      .unwrap()
      .iter_mut()
      .find(|w| w["fqn"].as_str().unwrap().ends_with(suffix))
      .unwrap();
    if w["shape"][0] == w["shape"][1] {
      w["fqn"] = json!("opaque.shared");
    } else {
      w["shape"].as_array_mut().unwrap().swap(0, 1);
    }
    let bad = export_evidence(&[g]).unwrap();
    assert!(
      bad["components"][0]["architecture"]["moe_intermediate_size"].is_null(),
      "{family}"
    );
  }
}

#[cfg(feature = "pyo3")]
#[test]
fn qwen4_expert_geometry_needs_the_entire_gated_bank() {
  let config = json!({
    "model_type":"qwen4_moe_text","hidden_size":64,"vocab_size":128,
    "num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,
    "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32,
    "shared_expert_intermediate_size":96,"intermediate_size":999,
    "head_dim":16,"linear_key_head_dim":16,"linear_value_head_dim":16,
    "linear_num_key_heads":2,"linear_num_value_heads":4
  });
  let g = upstream(&config.to_string(), TraceOptions::default());
  let doc = export_evidence(std::slice::from_ref(&g)).unwrap();
  let arch = &doc["components"][0]["architecture"];
  assert_eq!(arch["moe_intermediate_size"], 32);
  assert_eq!(arch["shared_intermediate_size"], 96);
  assert_eq!(arch["num_shared_experts"], 1);
  assert!(arch["intermediate_size"].is_null());
  for suffix in [
    "shared_expert_gate.weight",
    "experts.down_proj",
    "shared_expert.up_proj.weight",
  ] {
    let mut broken = g.clone();
    let w = broken["weights"]
      .as_array_mut()
      .unwrap()
      .iter_mut()
      .find(|w| w["fqn"].as_str().unwrap().ends_with(suffix))
      .unwrap();
    w["fqn"] = json!("opaque.weight");
    let bad = export_evidence(&[broken]).unwrap();
    assert!(bad["components"][0]["architecture"]["shared_intermediate_size"].is_null());
  }
  let mut broken = g;
  let counts = &mut broken["summary"]["param_breakdown"];
  counts["router"] = json!(0);
  counts["other"] = json!(counts["other"].as_u64().unwrap() + 3 * 4 * 64);
  let bad = export_evidence(&[broken]).unwrap();
  assert!(bad["components"][0]["architecture"]["moe_intermediate_size"].is_null());
}

#[cfg(feature = "pyo3")]
#[test]
fn nemotron_h_expert_geometry_checks_ungated_banks_and_latent_maps() {
  for (latent, bias) in [(None, false), (Some(16), true)] {
    let config = json!({
      "model_type":"nemotron_h","hidden_size":64,"intermediate_size":48,"vocab_size":128,
      "hybrid_override_pattern":"M-*EE","num_attention_heads":4,"num_key_value_heads":2,
      "head_dim":16,"mamba_num_heads":8,"mamba_head_dim":16,
      "n_routed_experts":4,"num_experts_per_tok":2,"n_group":2,"topk_group":1,
      "moe_intermediate_size":32,"moe_shared_expert_intermediate_size":24,
      "moe_latent_size":latent,"mlp_bias":bias
    });
    let g = upstream(&config.to_string(), TraceOptions::default());
    let doc = export_evidence(std::slice::from_ref(&g)).unwrap();
    let arch = &doc["components"][0]["architecture"];
    assert_eq!(arch["moe_intermediate_size"], 32);
    assert_eq!(arch["shared_intermediate_size"], 24);
    assert_eq!(arch["num_shared_experts"], 1);
    assert_eq!(
      doc["components"][0]["parameters"]["buffers"]["router_bias_elements"],
      8
    );
    for suffix in [
      "experts.up_proj",
      "experts.down_proj",
      "mixer.gate.weight",
      "mixer.up_proj.weight",
      "shared_experts.down_proj.weight",
      if bias {
        "fc1_latent_proj.bias"
      } else {
        "shared_experts.up_proj.weight"
      },
      if bias {
        "fc2_latent_proj.weight"
      } else {
        "mixer.down_proj.weight"
      },
    ] {
      let mut broken = g.clone();
      let weight = broken["weights"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|w| w["fqn"].as_str().unwrap().ends_with(suffix))
        .unwrap();
      weight["fqn"] = json!("opaque.projection");
      let bad = export_evidence(&[broken]).unwrap();
      assert!(
        bad["components"][0]["architecture"]["moe_intermediate_size"].is_null(),
        "{suffix}"
      );
    }
    for key in ["router", "dense_ffn", "moe_shared", "moe_routed"] {
      let mut broken = g.clone();
      // Isolate the shape comparison from the separate active-count consistency check.
      broken["summary"]["active_param_count_excl_embedding"] = Value::Null;
      broken["summary"]["active_param_count_incl_embedding"] = Value::Null;
      let counts = &mut broken["summary"]["param_breakdown"];
      counts["other"] = counts[key].take();
      counts[key] = json!(0);
      let bad = export_evidence(&[broken]).unwrap();
      assert!(
        bad["components"][0]["architecture"]["shared_intermediate_size"].is_null(),
        "{key}"
      );
    }
  }
}

#[cfg(feature = "pyo3")]
#[test]
fn granite_expert_geometry_survives_disabled_routing() {
  let cfg = json!({
    "model_type":"granitemoehybrid","hidden_size":32,"vocab_size":128,
    "num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,
    "layer_types":["mamba","attention","mamba"],"mamba_n_heads":4,
    "mamba_d_state":8,"mamba_chunk_size":8,"position_embedding_type":"nope",
    "num_local_experts":0,"num_experts_per_tok":0,"intermediate_size":48,
    "shared_intermediate_size":80
  })
  .to_string();
  let a = upstream(&cfg, TraceOptions::default());
  let b = upstream(
    &cfg,
    TraceOptions {
      mode: llm_dag_tracer_rs::TraceMode::Decode,
      ..Default::default()
    },
  );
  let doc = export_evidence(&[a.clone(), b.clone()]).unwrap();
  let arch = &doc["components"][0]["architecture"];
  assert_eq!(arch["shared_intermediate_size"], 80);
  assert_eq!(arch["num_shared_experts"], 1);
  assert!(arch.get("moe_intermediate_size").is_none());
  let absent = |graphs: &[Value]| {
    let bad = export_evidence(graphs).unwrap();
    let arch = &bad["components"][0]["architecture"];
    assert!(arch.get("shared_intermediate_size").is_none());
    assert!(arch.get("num_shared_experts").is_none());
  };
  for key in ["moe_routed", "router"] {
    let mut missing = a.clone();
    missing["summary"]["param_breakdown"]
      .as_object_mut()
      .unwrap()
      .remove(key);
    absent(&[missing]);
  }
  let mut changed = a.clone();
  let counts = &mut changed["summary"]["param_breakdown"];
  counts["moe_shared"] = json!(3 * 3 * 32 * 80 - 1);
  counts["other"] = json!(counts["other"].as_u64().unwrap() + 1);
  absent(&[changed]);
  for name in ["input_linear", "output_linear"] {
    let mut broken = b.clone();
    let w = broken["weights"]
      .as_array_mut()
      .unwrap()
      .iter_mut()
      .find(|w| w["fqn"] == format!("model.layers.1.shared_mlp.{name}.weight"))
      .unwrap();
    w["shape"].as_array_mut().unwrap().swap(0, 1);
    absent(&[a.clone(), broken]);
  }
  let mut missing = a.clone();
  let input = missing["weights"]
    .as_array_mut()
    .unwrap()
    .iter_mut()
    .find(|w| w["fqn"] == "model.layers.0.shared_mlp.input_linear.weight")
    .unwrap();
  input["fqn"] = json!("opaque.weight");
  absent(&[missing]);
  let mut unexpected = a;
  unexpected["weights"][0]["fqn"] = json!("model.layers.0.block_sparse_moe.router.weight");
  absent(&[unexpected]);
}

#[cfg(feature = "pyo3")]
#[test]
fn expert_geometry_requires_both_modes_and_explicit_inventory() {
  let config = r#"{"model_type":"qwen3_moe","hidden_size":64,"intermediate_size":128,
    "vocab_size":128,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
    "moe_intermediate_size":32,"num_experts_per_tok":2,"num_experts":4}"#;
  let a = upstream(
    config,
    TraceOptions {
      fold_layers: false,
      ..Default::default()
    },
  );
  let b = upstream(
    config,
    TraceOptions {
      mode: llm_dag_tracer_rs::TraceMode::Decode,
      fold_layers: false,
      ..Default::default()
    },
  );
  let path = "/components/0/architecture/moe_intermediate_size";
  let both = export_evidence(&[a.clone(), b.clone()]).unwrap();
  assert_eq!(both.pointer(path), Some(&json!(32)));
  let mut dense: Value = serde_json::from_str(config).unwrap();
  dense["mlp_only_layers"] = json!([0, 1]);
  let g = upstream(&dense.to_string(), TraceOptions::default());
  assert!(export_evidence(&[g]).unwrap().pointer(path).is_none());
  let mut missing = a.clone();
  missing["summary"]["param_breakdown"]
    .as_object_mut()
    .unwrap()
    .remove("moe_shared");
  assert!(export_evidence(&[missing]).unwrap().pointer(path).is_none());
  let mut broken = b;
  let router = broken["weights"]
    .as_array_mut()
    .unwrap()
    .iter_mut()
    .find(|w| w["fqn"] == "model.layers.1.mlp.gate.weight")
    .unwrap();
  router["fqn"] = json!("unobserved");
  assert!(
    export_evidence(&[a, broken])
      .unwrap()
      .pointer(path)
      .is_none()
  );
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
fn longrope_scales_follow_the_original_config() {
  let mut g = graph("text", "prefill");
  g["model"]["rope_scaling"] =
    json!({"rope_type":"longrope","short_mscale":1.25,"long_mscale":1.5});
  let doc = export_evidence(&[g]).unwrap();
  assert_valid(&schema(), &doc);
  let rope = &doc["components"][0]["architecture"]["rope_scaling"];
  assert_eq!(rope["short_mscale"], 1.25);
  assert_eq!(rope["long_mscale"], 1.5);
}

#[test]
fn declared_head_and_selected_backbone_stay_separate() {
  let mut g = graph("text", "prefill");
  g["model"]["architectures"] = json!(["Qwen3ForCausalLM"]);
  g["model"]["resolved_class"] = json!("Qwen3Model");
  g["model"]["config_sources"] = json!({"resolved_class":"declared:modules.json","sentence_embedding":"1_Pooling/config.json:lasttoken"});
  g["model"]["rope_scaling"] =
    json!({"rope_type":"linear","factor":2.0,"mrope_interleaved":true,"other":"/tmp/private"});
  g["outputs"] = json!([{"name":"sentence_embedding","shape":[2,4096],"dtype":"bfloat16"}]);
  let doc = export_evidence(&[g]).unwrap();
  assert_valid(&schema(), &doc);
  let c = &doc["components"][0];
  assert_eq!(c["architectures"][0], "Qwen3ForCausalLM");
  assert_eq!(c["resolved_class"], "Qwen3Model");
  assert_eq!(c["pooling"], "lasttoken");
  llm_dag_tracer_rs::evidence::validate_evidence(&doc).unwrap();
  for (pointer, value) in [
    ("/components/0/traces/0/outputs/0/name", json!("logits")),
    (
      "/components/0/traces/0/outputs/0/shape",
      json!([2, 8, 4096]),
    ),
    ("/components/0/traces/0/mode", json!("decode")),
  ] {
    let mut bad = doc.clone();
    *bad.pointer_mut(pointer).unwrap() = value;
    assert!(
      llm_dag_tracer_rs::evidence::validate_evidence(&bad).is_err(),
      "{pointer}"
    );
  }
  assert_eq!(c["architecture"]["rope_scaling"]["mrope_interleaved"], true);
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

fn alternating() -> Value {
  let mut g = graph("text", "decode");
  g["layer_folding"] = json!({"folded":true,"original_num_layers":4,"traced_num_layers":2,
    "mappings":[{"traced_layer_idx":0,"archetype":"linear_attention|dense","repeat_count":2,"original_layer_indices":[0,2]},
    {"traced_layer_idx":1,"archetype":"full_attention|dense","repeat_count":2,"original_layer_indices":[1,3]}]});
  g
}

#[test]
fn ordered_layers_and_independent_stacks() {
  let mut g = alternating();
  let doc = export_evidence(&[g.clone()]).unwrap();
  let layers = doc["components"][0]["layers"].as_array().unwrap();
  for (i, l) in layers.iter().enumerate() {
    assert_eq!(l["index"], i);
    assert_eq!(l["representative"], i % 2);
    assert_eq!(l["type"], ["linear_attention", "full_attention"][i % 2]);
  }
  for indices in [json!([0, 0]), json!([0, 4])] {
    g["layer_folding"]["mappings"][0]["original_layer_indices"] = indices;
    assert!(export_evidence(&[g.clone()]).is_err());
  }
  for (i, name) in [
    "transformer_blocks|joint_attention",
    "single_transformer_blocks|single_attention",
  ]
  .iter()
  .enumerate()
  {
    g["layer_folding"]["mappings"][i] = json!({"archetype":name,"traced_layer_idx":0,"original_layer_indices":[0,1],"repeat_count":2});
  }
  let doc = export_evidence(&[g.clone()]).unwrap();
  let layers = &doc["components"][0]["layers"];
  assert_eq!(layers[0]["stack"], "single_transformer_blocks");
  assert_eq!(layers[2]["index"], 0);
  g["layer_folding"] = json!({"folded":false,"original_num_layers":2,"traced_num_layers":2});
  let doc = export_evidence(&[g]).unwrap();
  assert_eq!(
    doc["evidence"]["/components/0/layers/0/type"]["state"],
    "unknown"
  );
}

#[cfg(feature = "pyo3")]
#[test]
fn gqa_and_shared_layers_match_unfolded_order() {
  for config in [
    include_str!("../../examples/configs/qwen2_mini.json"),
    r#"{"model_type":"albert","architectures":["AlbertForMaskedLM"],"num_hidden_layers":4,"hidden_size":64,"num_attention_heads":4,"embedding_size":32,"intermediate_size":128,"vocab_size":128}"#,
  ] {
    let docs = [true, false].map(|fold_layers| {
      let raw = upstream(
        config,
        TraceOptions {
          fold_layers,
          ..Default::default()
        },
      );
      let doc = export_evidence(&[raw]).unwrap();
      assert_valid(&schema(), &doc);
      doc["components"][0]["layers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| json!([l["index"], l["type"]]))
        .collect::<Vec<_>>()
    });
    assert_eq!(docs[0], docs[1]);
    assert_eq!(
      docs[0].len(),
      serde_json::from_str::<Value>(config).unwrap()["num_hidden_layers"]
        .as_u64()
        .unwrap() as usize
    );
  }
}

#[test]
fn decode_cache_needs_ordered_source_evidence() {
  let mut g = alternating();
  g["inputs"] = json!([{"name":"past_key_1","shape":[1,2,13,16],"dtype":"bfloat16"},
    {"name":"past_value_1","shape":[1,2,13,16],"dtype":"bfloat16"}]);
  g["summary"]["kv_cache"] = json!({"cache_kind":"hybrid","total_elems_per_token":128,
    "total_bytes_per_token":256,"fixed_state_bytes":5632,"per_layer_elems_per_token":[0,64,0,64]});
  let doc = export_evidence(&[g.clone()]).unwrap();
  assert_valid(&schema(), &doc);
  assert_eq!(
    doc["components"][0]["traces"][0]["cache"],
    g["summary"]["kv_cache"]
  );
  g["summary"]["kv_cache"]["per_layer_elems_per_token"] = json!([64, 0, 0, 64]);
  assert!(export_evidence(&[g]).is_err());
  let doc = export_evidence(&[graph("text", "prefill")]).unwrap();
  assert!(doc["components"][0]["traces"][0].get("cache").is_none());
}

#[cfg(feature = "pyo3")]
#[test]
fn upstream_decode_cache_geometry() {
  for (cfg, widths, fixed) in [
    (
      include_str!("../../tests/fixtures/upstream/qwen3-8b.json"),
      vec![2048; 36],
      0,
    ),
    (
      r#"{"model_type":"deepseek_v3","architectures":["DeepseekV3ForCausalLM"],"torch_dtype":"bfloat16"}"#,
      vec![576; 61],
      0,
    ),
    (
      r#"{"model_type":"qwen3_5_text","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
      "num_attention_heads":4,"vocab_size":128,"dtype":"bfloat16","num_key_value_heads":2,"head_dim":16,
      "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,"linear_value_head_dim":16,
      "linear_conv_kernel_dim":4,"layer_types":["linear_attention","full_attention","linear_attention","full_attention"]}"#,
      vec![0, 64, 0, 64],
      5632,
    ),
  ] {
    for cache_len in [5, 13] {
      let raw = upstream(
        cfg,
        TraceOptions {
          cache_len,
          mode: llm_dag_tracer_rs::TraceMode::Decode,
          ..Default::default()
        },
      );
      let doc = export_evidence(&[raw]).unwrap();
      assert_valid(&schema(), &doc);
      let cache = &doc["components"][0]["traces"][0]["cache"];
      let total = widths.iter().sum::<i32>();
      assert_eq!(cache["per_layer_elems_per_token"], json!(widths));
      assert_eq!(cache["fixed_state_bytes"], fixed);
      assert_eq!(cache["total_elems_per_token"], total);
      assert_eq!(cache["total_bytes_per_token"], total * 2);
    }
  }
}

#[cfg(feature = "pyo3")]
#[test]
fn parent_parameters_count_shared_weights_once() {
  for (cfg, unique, shared) in [
    (
      include_str!("../../tests/fixtures/upstream/bart-base.json"),
      139420416,
      38603520,
    ),
    (
      include_str!("../../tests/fixtures/upstream/t5-small.json"),
      60506624,
      16449536,
    ),
  ] {
    let mut graphs = [ComponentKind::Encoder, ComponentKind::Decoder].map(|component| {
      upstream(
        cfg,
        TraceOptions {
          component,
          ..Default::default()
        },
      )
    });
    let doc = export_evidence(&graphs).unwrap();
    assert_valid(&schema(), &doc);
    let p = &doc["parent_parameters"];
    assert_eq!(p["unique"], unique);
    assert_eq!(p["shared"], shared);
    assert_eq!(doc["components"][1]["parameters"]["unique"], p["encoder"]);
    graphs[1]["summary"]["seq2seq_params"]["unique"] = json!(unique + shared);
    assert!(export_evidence(&graphs).is_err());
  }
}

#[test]
fn modes_share_one_inventory_and_missing_routing_stays_unknown() {
  let mut g = graph("text", "prefill");
  g["summary"]["buffers"] = json!({"persistent_elements":32,"persistent_bytes":64,"non_persistent_elements":0,"non_persistent_bytes":0});
  let mut d = g.clone();
  d["trace"]["mode"] = json!("decode");
  let doc = export_evidence(&[g.clone(), d.clone()]).unwrap();
  assert_valid(&schema(), &doc);
  let p = &doc["components"][0]["parameters"];
  assert_eq!(p["unique"], 8190735360u64);
  assert_eq!(p["buffers"]["persistent_bytes"], 64);
  assert_eq!(
    doc["evidence"]["/components/0/parameters/active_incl_embedding"]["state"],
    "unknown"
  );
  assert!(doc.get("parent_parameters").is_none());
  d["summary"]["buffers"]["persistent_bytes"] = json!(128);
  assert!(export_evidence(&[d, g]).is_err());
}

#[test]
fn flops_coverage_distinguishes_views_from_unmeasured_ops() {
  let mut g = graph("text", "prefill");
  let a = json!({"name":"a","shape":[2,3],"dtype":"float32"});
  let b = json!({"name":"b","shape":[3,4],"dtype":"float32"});
  let x = json!({"name":"product","shape":[2,4],"dtype":"float32"});
  let y = json!({"name":"y","shape":[8],"dtype":"float32"});
  g["inputs"] = json!([a, b]);
  g["outputs"] = json!([y]);
  g["nodes"] = json!([
    {"id":"mm","kind":"op","op":"aten.mm.default","label":"mm","repeat_count":1,
     "inputs":[a,b],"outputs":[x],"flops":48},
    {"id":"flat","kind":"op","op":"aten.view.default","label":"view","repeat_count":1,
     "inputs":[x],"outputs":[y],"flops":0}
  ]);
  g["edges"] = json!([{"src_node":"mm","src_port":0,"dst_node":"flat","dst_port":0,
    "shape":[2,4],"dtype":"float32"}]);
  for (field, count) in [
    ("num_ops", 2),
    ("num_nodes", 2),
    ("num_edges", 1),
    ("traced_flops", 48),
    ("full_flops", 48),
  ] {
    g["summary"][field] = json!(count);
  }
  let coverage = |graph: &Value| {
    let mut adjusted = graph.clone();
    for op in graph["nodes"].as_array().unwrap() {
      adjusted["summary"]["op_counts"][op["op"].as_str().unwrap()] = json!(1);
    }
    let doc = export_evidence(&[adjusted]).unwrap();
    doc["components"][0]["traces"][0]["compute"]["coverage"].clone()
  };
  assert_eq!(coverage(&g), "complete");
  for key in ["flops", "repeat_count", "outputs"] {
    let mut bad = g.clone();
    bad["nodes"][1].as_object_mut().unwrap().remove(key);
    assert_eq!(coverage(&bad), "partial", "{key}");
  }
  for op in [
    "aten.mul.Tensor",
    "aten.sum.dim_IntList",
    "aten.view.fake",
    "fused",
  ] {
    let mut bad = g.clone();
    bad["nodes"][1]["op"] = json!(op);
    assert_eq!(coverage(&bad), "partial", "{op}");
  }
  for path in [
    "/inputs/0",
    "/outputs/0",
    "/nodes/0/inputs/0",
    "/nodes/1/outputs/0",
  ] {
    let mut bad = g.clone();
    bad.pointer_mut(path).unwrap()["shape"][0] = json!(-1);
    assert_eq!(coverage(&bad), "partial", "{path}");
  }
  g["nodes"].as_array_mut().unwrap().pop();
  g["edges"] = json!([]);
  g["summary"]["num_nodes"] = json!(1);
  g["summary"]["num_ops"] = json!(1);
  g["summary"]["num_edges"] = json!(0);
  g["outputs"] = json!([x]);
  assert_eq!(coverage(&g), "complete");
  // Keeping the summary and node in agreement cannot prove the operation.
  let check = |op: &str, lhs: &[i64], rhs: &[i64], out: &[i64], cost: u64, expected: &str| {
    let mut case = g.clone();
    case["nodes"][0]["op"] = json!(op);
    case["nodes"][0]["flops"] = json!(cost);
    case["nodes"][0]["inputs"][0]["shape"] = json!(lhs);
    case["nodes"][0]["inputs"][1]["shape"] = json!(rhs);
    case["nodes"][0]["outputs"][0]["shape"] = json!(out);
    case["inputs"] = case["nodes"][0]["inputs"].clone();
    case["outputs"] = case["nodes"][0]["outputs"].clone();
    case["summary"]["traced_flops"] = json!(cost);
    case["summary"]["full_flops"] = json!(cost);
    assert_eq!(coverage(&case), expected, "{op} {cost}");
  };
  let mm = "aten.mm.default";
  check("opaque", &[2, 3], &[3, 4], &[2, 4], 48, "partial");
  check(mm, &[2, 3], &[3, 4], &[2, 4], 49, "partial");
  check(mm, &[2, 3], &[5, 4], &[2, 4], 48, "partial");
  check(mm, &[2, 3], &[3, 4], &[4, 2], 48, "partial");
  check(mm, &[i64::MAX, 3], &[3, 4], &[i64::MAX, 4], 48, "partial");
  check("aten.bmm.default", &[2, 3], &[3, 4], &[2, 4], 48, "partial");
  check(
    "aten.bmm.default",
    &[2, 2, 3],
    &[2, 3, 4],
    &[2, 2, 4],
    96,
    "complete",
  );
  check(
    "aten.matmul.default",
    &[2, 3],
    &[3, 4],
    &[2, 4],
    48,
    "complete",
  );
  check("nn.Linear", &[2, 3], &[4, 3], &[2, 4], 48, "complete");
  check(
    "aten.linear.default",
    &[2, 3],
    &[3, 4],
    &[2, 4],
    48,
    "partial",
  );
  let mut overflow = g.clone();
  overflow["nodes"][0]["repeat_count"] = json!(u64::MAX);
  overflow["summary"]["full_flops"] = json!(u64::MAX);
  assert_eq!(coverage(&overflow), "partial");
  let mut mixed = g.clone();
  mixed["nodes"][0]["inputs"][0]["dtype"] = json!("int32");
  assert_eq!(coverage(&mixed), "partial");
  g["nodes"][0]["inputs"][0]["shape"][0] = json!(-1);
  assert_eq!(coverage(&g), "partial");
}

#[test]
fn expanded_compute_preserves_measured_work_with_or_without_folding() {
  let mut doc = example("minimal");
  for (key, full) in [
    ("traced_flops", "full_flops"),
    ("traced_activation_bytes", "full_activation_bytes"),
  ] {
    for folded in [true, false] {
      let trace = &mut doc["components"][0]["traces"][0];
      trace["folded"] = json!(folded);
      trace["compute"] = json!({"coverage":"partial", key:u64::MAX});
      validate_evidence(&doc).unwrap();
      doc["components"][0]["traces"][0]["compute"][full] = json!(u64::MAX);
      validate_evidence(&doc).unwrap();
      doc["components"][0]["traces"][0]["compute"][full] = json!(u64::MAX - 1);
      reject_at(&doc, &format!("/components/0/traces/0/compute/{full}"));
    }
  }
}

#[test]
fn measured_zero_and_unmeasured_compute_are_distinct() {
  let mut g = graph("text", "prefill");
  let p = "/components/0/traces/0/compute";
  let legacy = export_evidence(&[g.clone()]).unwrap();
  assert_eq!(
    legacy["evidence"][format!("{p}/full_flops")]["state"],
    "unknown"
  );
  g["summary"]["full_flops"] = json!(0);
  let zero = export_evidence(&[g.clone()]).unwrap();
  assert_eq!(zero.pointer(p).unwrap()["full_flops"], 0);
  assert_eq!(zero.pointer(p).unwrap()["coverage"], "unknown");
  g["nodes"] = json!([{"id":"matmul","kind":"op","op":"aten.mm.default","label":"mm","repeat_count":2,"flops":48,"activation_bytes":32}]);
  let s = &mut g["summary"];
  s["num_ops"] = json!(1);
  s["num_nodes"] = json!(1);
  s["op_counts"] = json!({"aten.mm.default":1});
  for (key, n) in [
    ("traced_flops", 48),
    ("full_flops", 96),
    ("traced_activation_bytes", 32),
    ("full_activation_bytes", 64),
  ] {
    s[key] = json!(n);
  }
  let d = export_evidence(&[g]).unwrap();
  assert_valid(&schema(), &d);
  let c = d.pointer(p).unwrap();
  assert_eq!(d["schema_version"], "1.1.0");
  assert_eq!(c["flops_per_mac"], 2);
  assert_eq!(c["traced_flops"], 2 * 2 * 3 * 4);
  assert_eq!(c["full_flops"], 2 * 2 * 3 * 4 * 2);
  assert_eq!(c["full_activation_bytes"], 64);
  for (key, value) in [
    ("architecture/moe_intermediate_size", json!(0)),
    ("architecture/shared_intermediate_size", json!(-1)),
    ("architecture/num_shared_experts", json!(1.5)),
    ("parameters/tie_word_embeddings", json!(0)),
    ("traces/0/compute/flops_per_mac", json!(0)),
  ] {
    let (parent, name) = key.rsplit_once('/').unwrap();
    let mut bad = d.clone();
    bad.pointer_mut(&format!("/components/0/{parent}")).unwrap()[name] = value;
    assert!(
      llm_dag_tracer_rs::evidence::validate_evidence(&bad).is_err(),
      "{key}"
    );
  }
}

#[cfg(feature = "pyo3")]
#[test]
fn bloom_compute_has_execution_context() {
  let g = upstream(
    r#"{"model_type":"bloom","architectures":["BloomForCausalLM"],"hidden_size":64,"n_layer":2,"n_head":4,"vocab_size":256,"dtype":"float32"}"#,
    TraceOptions {
      seq_len: 8,
      granularity: llm_dag_tracer_rs::Granularity::Aten,
      ..Default::default()
    },
  );
  let doc = export_evidence(&[g]).unwrap();
  assert_valid(&schema(), &doc);
  let trace = &doc["components"][0]["traces"][0];
  assert_eq!(trace["seq_len"], 8);
  assert_eq!(trace["granularity"], "aten");
  assert_eq!(trace["compute"]["full_flops"], 1867776);
  assert_eq!(trace["compute"]["coverage"], "partial");
}

fn checkpoint_graph() -> Value {
  let mut g = graph("text", "prefill");
  g["summary"]["full_param_count"] = json!(12);
  g["summary"]["full_param_bytes"] = json!(24);
  g["weights"] = json!([{"id":"w","kind":"param","fqn":"model.layers.0.k_proj.weight","shape":[2,3],
    "dtype":"bfloat16","numel":6,"bytes":12,"checkpoint_shape":[2,3],"checkpoint_status":"matched"}]);
  g["enrichment"] = json!({"source":"Qwen/Qwen3-8B","repo_kind":"transformers","safetensors":{
    "header_sha256":"b".repeat(64),"sharded":false,"num_shards":1,"parsed_shards":1,"all_shards_parsed":true,
    "quant_aux_tensor_count":1,"quant_aux_elements":1,"quant_aux_bytes":4,
    "total_tensors":3,"total_params":13,"total_bytes":28,
    "dtype_breakdown":[{"dtype":"BF16","tensor_count":2,"param_count":12,"bytes":24},{"dtype":"F32","tensor_count":1,"param_count":1,"bytes":4}],
    "coverage":{"expected":2,"verified":2,"verified_params":12,"missing":[],"index_only":0,"unverified_layout":0,"shape_mismatches":[]}
  }});
  g
}

#[test]
fn checkpoint_status_and_storage_are_scoped() {
  let schema = schema();
  let project = |g: Value| {
    let doc = export_evidence(&[g]).unwrap();
    assert_valid(&schema, &doc);
    doc["components"][0]["traces"][0]["weights"].clone()
  };
  assert_eq!(
    project(graph("text", "prefill")),
    json!({"status":"absent"})
  );
  let mut g = checkpoint_graph();
  let w = project(g.clone());
  assert_eq!(w["status"], "complete");
  assert_eq!(w["total_params"], 13);
  assert_eq!(w["coverage"]["verified_params"], 12);
  assert_eq!(w["quant_aux_bytes"], 4);
  assert_eq!(w["dtype_breakdown"][0]["bytes"], 24);
  g["enrichment"]["safetensors"]["coverage"] = Value::Null;
  assert_eq!(project(g)["status"], "legacy");
  for (field, status) in [
    ("missing", "missing"),
    ("shape_mismatches", "shape_mismatch"),
    ("index_only", "index_only"),
    ("unverified_layout", "unverified_layout"),
  ] {
    for idx in [0, 35] {
      let mut g = checkpoint_graph();
      let c = &mut g["enrichment"]["safetensors"]["coverage"];
      c["verified"] = json!(1);
      c["verified_params"] = json!(6);
      c[field] = if c[field].is_array() {
        json!([format!("model.layers.{idx}.k_proj.weight")])
      } else {
        json!(1)
      };
      assert_eq!(project(g)["status"], status);
    }
  }
  let mut g = checkpoint_graph();
  g["weights"][0]["checkpoint_shape"] = json!([3, 2]);
  assert!(export_evidence(&[g]).is_err());
  let mut g = checkpoint_graph();
  let sf = &mut g["enrichment"]["safetensors"];
  sf["num_shards"] = json!(2);
  sf["all_shards_parsed"] = json!(false);
  sf["quant_aux_bytes"] = Value::Null;
  sf["quant_aux_elements"] = Value::Null;
  assert_eq!(project(g)["status"], "incomplete_shards");
}

use llm_dag_tracer_rs::evidence::validate_evidence;

fn reject_at(doc: &Value, path: &str) {
  let err = validate_evidence(doc).unwrap_err().to_string();
  assert!(err.contains(path), "expected {path}, got {err}");
}

#[test]
fn standalone_evidence_checks_states_pointers_and_keys() {
  for name in ["minimal", "multi", "incomplete"] {
    validate_evidence(&example(name)).unwrap();
  }
  let mut d = example("multi");
  d["components"][1]["id"] = json!("decoder");
  reject_at(&d, "/components/1/id");
  let mut d = example("minimal");
  d["components"][0]["traces"] = json!([{"mode":"decode"},{"mode":"decode"}]);
  reject_at(&d, "/components/0/traces/1/mode");
  let mut d = example("incomplete");
  let p = "/components/0/architecture/hidden_size";
  d["evidence"][p] = json!({"state":"conflict","reason":"different_observations","sources":[
    {"kind":"config","locator":"n_embd","value":768},{"kind":"graph","locator":"model.hidden_size","value":512}]});
  validate_evidence(&d).unwrap();
  d["evidence"][p]["sources"][1]["value"] = json!(768);
  reject_at(&d, p);
  d["evidence"][p] = json!({"state":"known","sources":[{"kind":"graph","locator":"model"}]});
  reject_at(&d, p);
  *d.pointer_mut(p).unwrap() = json!(768);
  d["evidence"]["/missing"] = d["evidence"][p].clone();
  reject_at(&d, "/missing");
  let mut d = example("minimal");
  d["evidence"].as_object_mut().unwrap().remove("/identity");
  reject_at(&d, "/identity");
}

#[test]
fn standalone_conservation_and_coverage() {
  let mut g = alternating();
  g["summary"]["kv_cache"] = json!({"cache_kind":"hybrid","total_elems_per_token":128,"total_bytes_per_token":256,"per_layer_elems_per_token":[0,64,0,64],"fixed_state_bytes":5632});
  let doc = export_evidence(&[g]).unwrap();
  validate_evidence(&doc).unwrap();
  for (p, v) in [
    ("/components/0/layers/1/index", json!(0)),
    (
      "/components/0/traces/0/cache/total_elems_per_token",
      json!(127),
    ),
    (
      "/components/0/traces/0/cache/per_layer_elems_per_token",
      json!([64, 64]),
    ),
    ("/components/0/traces/0/mode", json!("prefill")),
  ] {
    let mut d = doc.clone();
    *d.pointer_mut(p).unwrap() = v;
    reject_at(&d, p);
  }
  let doc = export_evidence(&[checkpoint_graph()]).unwrap();
  validate_evidence(&doc).unwrap();
  for field in ["verified", "verified_params"] {
    let mut d = doc.clone();
    let p = format!("/components/0/traces/0/weights/coverage/{field}");
    *d.pointer_mut(&p).unwrap() = json!(0);
    reject_at(&d, &p);
  }
  let mut d = example("multi");
  d["parent_parameters"] = json!({"encoder":10,"decoder":15,"shared":4,"shared_names":["emb"],"unique":21,"parent_only":0});
  d["evidence"]["/parent_parameters"] = d["evidence"]["/identity"].clone();
  validate_evidence(&d).unwrap();
  d["parent_parameters"]["unique"] = json!(25);
  reject_at(&d, "/parent_parameters/unique");
}

#[test]
fn source_and_cache_claims_require_their_scope() {
  let mut d = example("minimal");
  d["evidence"]["/components/0"]["sources"][0]["component"] = json!("other");
  reject_at(&d, "/components/0");
  let mut d = example("minimal");
  d["components"][0]["traces"][0]["weights"] =
    json!({"status":"absent","verified":2,"total_params":12});
  reject_at(&d, "/components/0/traces/0/weights");
  let mut d = example("minimal");
  d["components"][0]["traces"][0]["compute"] = json!({"coverage":"complete"});
  reject_at(&d, "/components/0/traces/0/compute");
}

#[cfg(feature = "cli")]
#[test]
fn native_cli_exports_validates_and_protects_output() {
  use std::process::Command;
  let temp = std::env::temp_dir().join(format!("evidence-{}", std::process::id()));
  fs::create_dir_all(&temp).unwrap();
  let run = |args: &[&str]| {
    Command::new(env!("CARGO_BIN_EXE_llm-dag-tracer"))
      .arg("evidence")
      .args(args)
      .current_dir(&temp)
      .output()
      .unwrap()
  };
  let schema = run(&["schema"]);
  assert!(schema.status.success(), "{:?}", schema.stderr);
  assert_eq!(
    schema.stdout,
    include_bytes!("../schema/model-evidence-v1.json")
  );
  assert!(schema.stderr.is_empty());
  let g = graph("text", "prefill");
  fs::write(temp.join("graph_ir.json"), g.to_string()).unwrap();
  let output = run(&["export", "graph_ir.json"]);
  assert!(output.status.success());
  assert!(output.stderr.is_empty());
  assert_eq!(
    serde_json::from_slice::<Value>(&output.stdout).unwrap(),
    export_evidence(&[g]).unwrap()
  );
  fs::write(
    temp.join("graph_ir_decode.json"),
    graph("text", "decode").to_string(),
  )
  .unwrap();
  let output = run(&["export", ".", "-o", "report.json"]);
  assert!(output.status.success() && output.stdout.is_empty());
  let valid = run(&["validate", "report.json"]);
  assert!(valid.status.success() && valid.stderr.is_empty());
  let report = fs::read(temp.join("report.json")).unwrap();
  assert_eq!(
    serde_json::from_slice::<Value>(&report).unwrap()["components"][0]["traces"]
      .as_array()
      .unwrap()
      .len(),
    2
  );
  fs::write(temp.join("graph_ir_bad.json"), "{}").unwrap();
  for (args, code) in [
    (vec!["export", ".", "-o", "report.json"], 1),
    (vec!["export", ".", "-o", "partial.json"], 1),
    (vec!["validate", "graph_ir.json"], 1),
    (vec!["validate", "missing.json"], 2),
    (vec!["export"], 2),
    (vec!["schema", "-o", "graph_ir.json/file"], 2),
  ] {
    let out = run(&args);
    assert_eq!(out.status.code(), Some(code), "{args:?}");
    assert!(out.stdout.is_empty() && !out.stderr.is_empty());
  }
  assert!(!temp.join("partial.json").exists());
  assert_eq!(fs::read(temp.join("report.json")).unwrap(), report);
  fs::remove_dir_all(temp).unwrap();
}

#[cfg(feature = "cli")]
#[test]
fn reject_ambiguous_wire_values() {
  use std::io::Write;
  use std::process::{Command, Stdio};
  let good = include_str!("fixtures/evidence/minimal.json");
  for bad in [
    good.replacen('{', r#"{"schema_version":"2.0.0","#, 1),
    good.replace(
      r#""mode": "prefill""#,
      r#""mode":"decode","m\u006fde":"prefill""#,
    ),
    good.replace(
      r#""mode": "prefill""#,
      r#""mode":"decode","seq_len":9007199254740993.0"#,
    ),
  ] {
    assert_ne!(good, bad);
    let mut proc = Command::new(env!("CARGO_BIN_EXE_llm-dag-tracer"))
      .args(["evidence", "validate", "-"])
      .stdin(Stdio::piped())
      .stdout(Stdio::piped())
      .stderr(Stdio::piped())
      .spawn()
      .unwrap();
    proc
      .stdin
      .take()
      .unwrap()
      .write_all(bad.as_bytes())
      .unwrap();
    let output = proc.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(1), "{bad}");
    assert!(output.stdout.is_empty());
  }
}

fn report_with_future_subtotal() -> Value {
  let mut d = example("minimal");
  d["schema_version"] = json!("1.2.0");
  d["components"][0]["parameters"] = json!({
    "unique": 200,
    "breakdown": {
      "embedding": 50, "attention_or_ssm": 50, "dense_ffn": 100, "moe_routed": 0,
      "moe_shared": 0, "norm": 0, "other": 0, "output_head": 0, "router": 0,
      "future_subtotal": 100
    }
  });
  d
}

#[test]
fn minor_extension_data_does_not_change_v1_counts() {
  let mut d = report_with_future_subtotal();
  d["components"][0]["future_metric"] = json!({"ratio":0.75,"estimate":null});
  validate_evidence(&d).unwrap();
}

#[test]
fn minor_extension_cannot_balance_a_missing_parameter_count() {
  let mut d = report_with_future_subtotal();
  d["components"][0]["parameters"]["breakdown"]["dense_ffn"] = json!(0);
  reject_at(&d, "/components/0/parameters/breakdown");
}

#[test]
fn parent_role_and_nested_component_diagnostics_follow_graphir_ids() {
  let mut doc = example("multi");
  doc["components"][1]["id"] = json!("text_encoder");
  doc["components"][1]["parameters"] = json!({"unique":12});
  doc["parent_parameters"] = json!({"encoder":10,"decoder":15,"shared":4,"shared_names":["emb"],"unique":21,"parent_only":0});
  doc["evidence"]["/parent_parameters"] = doc["evidence"]["/identity"].clone();
  reject_at(&doc, "/components/1/parameters/unique");
  for (family, source) in [
    ("qwen2_5_vl_text", "config"),
    (
      "qwen2_5_omni_text",
      "declared:thinker_config.text_config.hidden_size",
    ),
  ] {
    let mut g = graph("text", "prefill");
    g["model"]["model_type"] = json!(family);
    g["model"]["config_sources"]["hidden_size"] = json!(source);
    let d = export_evidence(&[g]).unwrap();
    assert!(
      d["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|x| x["code"] == "component_scope")
    );
  }
}

#[test]
fn count_only_named_router_buffers() {
  let mut g = graph("text", "prefill");
  g["model"]["model_type"] = json!("deepseek_v3");
  g["model"]["num_experts"] = json!(256);
  g["layer_folding"] = json!({"folded":true,"original_num_layers":61,"traced_num_layers":2,
    "mappings":[{"traced_layer_idx":0,"archetype":"full_attention|dense","repeat_count":3,"original_layer_indices":[0,1,2]},
    {"traced_layer_idx":1,"archetype":"full_attention|moe","repeat_count":58,"original_layer_indices":(3..61).collect::<Vec<_>>()}]});
  g["summary"]["buffers"] = json!({"persistent_elements":14853,"persistent_bytes":59412,"non_persistent_elements":0,"non_persistent_bytes":0});
  g["weights"] = json!([{"id":"w0","fqn":"model.layers.1.mlp.gate.e_score_correction_bias","kind":"buffer","shape":[256],"dtype":"float32","numel":256,"bytes":1024}]);
  let mut doc = export_evidence(&[g.clone()]).unwrap();
  let key = "/components/0/parameters/buffers/router_bias_elements";
  assert_eq!(doc.pointer(key), Some(&json!(14848)));
  *doc.pointer_mut(key).unwrap() = json!(15000);
  assert!(llm_dag_tracer_rs::evidence::validate_evidence(&doc).is_err());
  g["weights"][0]["shape"] = json!([16, 16]);
  assert!(export_evidence(&[g.clone()]).is_err());
  g["weights"][0]["fqn"] = json!("aux.bias");
  assert!(export_evidence(&[g]).unwrap().pointer(key).is_none());
}
