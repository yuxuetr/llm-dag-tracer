#![cfg(feature = "cli")]

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use llm_dag_tracer_rs::{ComponentDiscovery, GraphIr, RepoKind, TraceMode};

const MINI_QWEN_CONFIG: &str = r#"{
  "model_type": "qwen2",
  "architectures": ["Qwen2ForCausalLM"],
  "hidden_size": 128,
  "intermediate_size": 256,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "vocab_size": 512,
  "torch_dtype": "bfloat16"
}"#;

/// Constructs a Command running the compiled `llm-dag-tracer` binary from outside the
/// repository with all Python/dynamic-loader env vars stripped to prove standalone
/// `build.rs` rpath & compile-time virtualenv resolution.
fn isolated_cli_cmd() -> Command {
  let mut cmd = Command::new(env!("CARGO_BIN_EXE_llm-dag-tracer"));
  cmd.current_dir(std::env::temp_dir());
  for var in [
    "VIRTUAL_ENV",
    "LLM_DAG_TRACER_VENV",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
  ] {
    cmd.env_remove(var);
  }
  cmd
}

fn temp_test_dir(tag: &str) -> PathBuf {
  let dir = std::env::temp_dir().join(format!("llm_dag_tracer_cli_{tag}_{}", std::process::id()));
  let _ = std::fs::remove_dir_all(&dir);
  std::fs::create_dir_all(&dir).expect("create temp test dir");
  dir
}

#[test]
fn cli_extract_stdin_stdout_validate_and_inspect_without_env() {
  let mut child = isolated_cli_cmd()
    .args([
      "extract",
      "--from-config",
      "-",
      "--model-id",
      "pipe/qwen-mini",
      "--format",
      "ir",
      "--stdout",
      "--compact",
      "--seq-len",
      "8",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn llm-dag-tracer extract");
  child
    .stdin
    .as_mut()
    .expect("stdin pipe")
    .write_all(MINI_QWEN_CONFIG.as_bytes())
    .expect("write config to stdin");
  let out = child.wait_with_output().expect("wait for extract");
  assert!(
    out.status.success(),
    "extract failed (status={:?}): stderr={}",
    out.status.code(),
    String::from_utf8_lossy(&out.stderr)
  );

  let ir_stdout = String::from_utf8(out.stdout).expect("utf-8 stdout");
  let stderr_text = String::from_utf8_lossy(&out.stderr);
  assert!(
    stderr_text.contains("[prefill/module] pipe/qwen-mini"),
    "expected human summary on stderr when --stdout is set, got: {stderr_text}"
  );

  let ir = GraphIr::from_json_str(&ir_stdout).expect("strict GraphIr parse from stdout");
  ir.validate_invariants().expect("GraphIr invariants");
  assert_eq!(ir.model.model_id, "pipe/qwen-mini");
  assert_eq!(ir.trace.mode, TraceMode::Prefill);
  assert!(!ir.has_dynamic_dims());

  // Validate piped JSON in pure Rust — even with a bogus --venv (proves zero Python init).
  let mut val_child = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/llm_dag_tracer_bogus_venv_should_not_be_used",
      "validate",
      "-",
      "--strict-static",
      "--json",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn validate");
  val_child
    .stdin
    .as_mut()
    .expect("validate stdin")
    .write_all(ir_stdout.as_bytes())
    .expect("write IR to validate stdin");
  let val_out = val_child.wait_with_output().expect("wait validate");
  assert!(val_out.status.success());
  let val_json: serde_json::Value =
    serde_json::from_slice(&val_out.stdout).expect("parse validate json");
  assert_eq!(val_json["valid"], true);
  assert_eq!(val_json["has_dynamic_dims"], false);
  assert_eq!(val_json["model_id"], "pipe/qwen-mini");

  // Unknown field must fail strict validation with exit code 1.
  let mut bad_child = isolated_cli_cmd()
    .args(["validate", "-", "--json"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn bad validate");
  bad_child
    .stdin
    .as_mut()
    .expect("bad stdin")
    .write_all(br#"{"schema_version": 1, "unexpected_field": 42}"#)
    .expect("write bad json");
  let bad_out = bad_child.wait_with_output().expect("wait bad validate");
  assert_eq!(bad_out.status.code(), Some(1));
  let bad_json: serde_json::Value =
    serde_json::from_slice(&bad_out.stdout).expect("parse bad validate json");
  assert_eq!(bad_json["valid"], false);
  assert!(bad_json["error"].as_str().is_some_and(|s| !s.is_empty()));

  // Dynamic dim (-1) must be rejected under --strict-static.
  let mut dyn_ir = ir.clone();
  dyn_ir.nodes[0].outputs[0].shape[0] = -1;
  let src_id = dyn_ir.nodes[0].id.clone();
  for edge in &mut dyn_ir.edges {
    if edge.src_node == src_id && edge.src_port == 0 {
      edge.shape[0] = -1;
      for node in &mut dyn_ir.nodes {
        if node.id == edge.dst_node {
          node.inputs[edge.dst_port].shape[0] = -1;
        }
      }
    }
  }
  let dyn_raw = serde_json::to_string(&dyn_ir).expect("serialize dyn ir");
  let mut dyn_child = isolated_cli_cmd()
    .args(["validate", "-", "--strict-static"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn dyn validate");
  dyn_child
    .stdin
    .as_mut()
    .expect("dyn stdin")
    .write_all(dyn_raw.as_bytes())
    .expect("write dyn ir");
  let dyn_out = dyn_child.wait_with_output().expect("wait dyn validate");
  assert_eq!(dyn_out.status.code(), Some(1));
  assert!(
    String::from_utf8_lossy(&dyn_out.stderr).contains("dynamic (-1)"),
    "stderr: {}",
    String::from_utf8_lossy(&dyn_out.stderr)
  );

  // Inspect JSON and human summary in pure Rust.
  let mut insp_child = isolated_cli_cmd()
    .args(["inspect", "-", "--json", "--compact"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn inspect");
  insp_child
    .stdin
    .as_mut()
    .expect("inspect stdin")
    .write_all(ir_stdout.as_bytes())
    .expect("write ir to inspect");
  let insp_out = insp_child.wait_with_output().expect("wait inspect");
  assert!(insp_out.status.success());
  let insp_json: serde_json::Value =
    serde_json::from_slice(&insp_out.stdout).expect("parse inspect json");
  assert_eq!(insp_json["model_id"], "pipe/qwen-mini");
  assert_eq!(insp_json["summary"]["num_ops"], ir.summary.num_ops);
  assert_eq!(
    insp_json["summary"]["full_param_count"],
    ir.summary.full_param_count
  );
}

#[test]
fn cli_extract_dir_json_summary_node_data_and_multi_mode_stdout() {
  let root = temp_test_dir("dir_bundle");
  let repo_dir = root.join("repo");
  let out_dir = root.join("out");
  std::fs::create_dir_all(&repo_dir).expect("create repo dir");
  let cfg_path = repo_dir.join("config.json");
  std::fs::write(&cfg_path, MINI_QWEN_CONFIG).expect("write config.json");

  // Write a tiny valid single-file safetensors header (zero-weight body).
  let header = br#"{"__metadata__":{"format":"pt"},"model.embed_tokens.weight":{"dtype":"BF16","shape":[512,128],"data_offsets":[0,131072]}}"#;
  let mut sf_bytes = Vec::with_capacity(8 + header.len());
  sf_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
  sf_bytes.extend_from_slice(header);
  std::fs::write(repo_dir.join("model.safetensors"), sf_bytes).expect("write safetensors");

  let out = isolated_cli_cmd()
    .args([
      "extract",
      repo_dir.to_str().expect("utf-8 repo"),
      "-o",
      out_dir.to_str().expect("utf-8 out"),
      "--mode",
      "both",
      "--with-node-data",
      "--json-summary",
      "--compact",
      "--seq-len",
      "8",
      "--cache-len",
      "16",
    ])
    .output()
    .expect("run extract to dir");
  assert!(
    out.status.success(),
    "extract failed: stderr={}",
    String::from_utf8_lossy(&out.stderr)
  );

  let manifest: serde_json::Value =
    serde_json::from_slice(&out.stdout).expect("parse manifest stdout json");
  assert_eq!(manifest["graphs"].as_array().expect("graphs").len(), 2);
  assert_eq!(manifest["graphs"][0]["mode"], "prefill");
  assert_eq!(manifest["graphs"][1]["mode"], "decode");
  assert_eq!(
    manifest["graphs"][0]["safetensors"]["total_bytes"],
    131072u64
  );
  assert_eq!(
    manifest["files"]["ir"].as_array().expect("ir files").len(),
    2
  );
  assert!(out_dir.join("graph_ir_prefill.json").is_file());
  assert!(out_dir.join("graph_ir_decode.json").is_file());
  assert!(out_dir.join("model_explorer.json").is_file());
  assert!(out_dir.join("node_data_flops.json").is_file());
  assert!(out_dir.join("node_data_activation_bytes.json").is_file());

  // Multi-mode --stdout --format ir returns a 2-element JSON array.
  let multi_out = isolated_cli_cmd()
    .args([
      "extract",
      "--from-config",
      cfg_path.to_str().expect("utf-8 cfg"),
      "--mode",
      "both",
      "--format",
      "ir",
      "--stdout",
      "--compact",
      "--quiet",
      "--seq-len",
      "8",
      "--cache-len",
      "16",
    ])
    .output()
    .expect("run multi-mode stdout");
  assert!(multi_out.status.success());
  let irs: Vec<GraphIr> = serde_json::from_slice(&multi_out.stdout).expect("parse IR array");
  assert_eq!(irs.len(), 2);
  assert_eq!(irs[0].trace.mode, TraceMode::Prefill);
  assert_eq!(irs[1].trace.mode, TraceMode::Decode);

  // --format model-explorer --stdout --quiet emits pure GraphCollection JSON.
  let me_out = isolated_cli_cmd()
    .args([
      "extract",
      "--from-config",
      cfg_path.to_str().expect("utf-8 cfg"),
      "--format",
      "model-explorer",
      "--stdout",
      "--compact",
      "--quiet",
      "--seq-len",
      "8",
    ])
    .output()
    .expect("run me stdout");
  assert!(me_out.status.success());
  let me_val: serde_json::Value =
    serde_json::from_slice(&me_out.stdout).expect("parse model explorer json");
  assert_eq!(me_val["graphs"].as_array().expect("graphs").len(), 1);

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_components_schema_and_exit_codes() {
  let root = temp_test_dir("components");
  std::fs::write(
    root.join("model_index.json"),
    r#"{
      "_class_name": "FluxPipeline",
      "transformer": ["diffusers", "FluxTransformer2DModel"],
      "vae": ["diffusers", "AutoencoderKL"],
      "text_encoder": ["transformers", "CLIPTextModel"]
    }"#,
  )
  .expect("write model_index.json");

  let plain = isolated_cli_cmd()
    .args(["components", root.to_str().expect("utf-8 root")])
    .output()
    .expect("run components plain");
  assert!(
    plain.status.success(),
    "components failed: {}",
    String::from_utf8_lossy(&plain.stderr)
  );
  let lines: Vec<&str> = std::str::from_utf8(&plain.stdout)
    .expect("utf-8")
    .lines()
    .collect();
  assert_eq!(
    lines,
    vec!["text_encoder", "transformer", "vae_encoder", "vae_decoder"]
  );

  let json_out = isolated_cli_cmd()
    .args([
      "components",
      root.to_str().expect("utf-8 root"),
      "--json",
      "--compact",
    ])
    .output()
    .expect("run components json");
  assert!(json_out.status.success());
  let info: ComponentDiscovery =
    serde_json::from_slice(&json_out.stdout).expect("parse ComponentDiscovery");
  assert_eq!(info.repo_kind, RepoKind::Diffusers);
  assert_eq!(info.pipeline_class.as_deref(), Some("FluxPipeline"));
  assert_eq!(info.components.len(), 4);

  // Explicit nonexistent --venv must fail with exit code 1 (no silent fallback).
  let bad_venv = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/llm_dag_tracer_definitely_missing_venv_404",
      "components",
      root.to_str().expect("utf-8 root"),
    ])
    .output()
    .expect("run components bad venv");
  assert_eq!(bad_venv.status.code(), Some(1));

  // Schema export.
  let schema_out = isolated_cli_cmd()
    .args(["schema", "--compact"])
    .output()
    .expect("run schema");
  assert!(schema_out.status.success());
  let schema_val: serde_json::Value =
    serde_json::from_slice(&schema_out.stdout).expect("parse schema json");
  assert_eq!(schema_val["title"], "GraphIR");

  // Usage conflicts return exit code 2 without invoking Python.
  for bad_args in [
    &["extract", "foo", "--stdout", "--format", "both"][..],
    &[
      "extract",
      "foo",
      "--stdout",
      "--format",
      "ir",
      "--with-node-data",
    ][..],
    &[
      "extract",
      "foo",
      "--stdout",
      "--format",
      "ir",
      "--json-summary",
    ][..],
  ] {
    let res = isolated_cli_cmd()
      .args(bad_args)
      .output()
      .expect("run conflicting extract");
    assert_eq!(
      res.status.code(),
      Some(2),
      "expected exit 2 for {:?}, got {:?}, stderr={}",
      bad_args,
      res.status.code(),
      String::from_utf8_lossy(&res.stderr)
    );
  }

  let _ = std::fs::remove_dir_all(&root);
}
