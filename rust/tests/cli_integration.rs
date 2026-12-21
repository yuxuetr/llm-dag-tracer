#![cfg(feature = "cli")]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use llm_dag_tracer_rs::{ComponentDiscovery, ExportStrategy, GraphIr, RepoKind, TraceMode};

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
  // On macOS, Mach-O embeds libpython's absolute install name via LC_LOAD_DYLIB, which can mask a
  // broken build.rs rpath that only fails at load time on Linux ELF; verify LC_RPATH explicitly.
  #[cfg(target_os = "macos")]
  {
    let otool = Command::new("otool")
      .args(["-l", env!("CARGO_BIN_EXE_llm-dag-tracer")])
      .output()
      .expect("run otool -l on compiled cli binary");
    assert!(otool.status.success(), "otool -l failed");
    let load_cmds = String::from_utf8_lossy(&otool.stdout);
    assert!(
      load_cmds.contains("cmd LC_RPATH"),
      "expected build.rs to embed LC_RPATH in llm-dag-tracer binary"
    );
  }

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
  check_qwen_wiring_diff(&ir);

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

fn write_stub_safetensors(path: &Path, header_json: &str) {
  let raw = header_json.as_bytes();
  let mut buf = Vec::with_capacity(8 + raw.len());
  buf.extend_from_slice(&(raw.len() as u64).to_le_bytes());
  buf.extend_from_slice(raw);
  std::fs::write(path, buf).expect("write stub safetensors");
}

fn run_extract_from_stdin(config_json: &str, extra_args: &[&str]) -> GraphIr {
  let mut args = vec![
    "extract",
    "--from-config",
    "-",
    "--format",
    "ir",
    "--stdout",
    "--compact",
    "--quiet",
  ];
  args.extend_from_slice(extra_args);
  let mut child = isolated_cli_cmd()
    .args(&args)
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn extract stdin");
  child
    .stdin
    .as_mut()
    .expect("stdin pipe")
    .write_all(config_json.as_bytes())
    .expect("write config json");
  let out = child.wait_with_output().expect("wait extract stdin");
  assert!(
    out.status.success(),
    "extract {:?} failed (code={:?}): {}",
    args,
    out.status.code(),
    String::from_utf8_lossy(&out.stderr)
  );
  let ir = GraphIr::from_json_str(std::str::from_utf8(&out.stdout).expect("utf-8 stdout"))
    .expect("parse GraphIr from stdout");
  ir.validate_invariants().expect("GraphIr invariants");
  ir
}

fn assert_validate_strict_static(path: &Path) {
  let out = isolated_cli_cmd()
    .args([
      "validate",
      path.to_str().expect("utf-8 path"),
      "--strict-static",
      "--json",
    ])
    .output()
    .expect("run validate");
  assert!(
    out.status.success(),
    "validate {} failed: stdout={} stderr={}",
    path.display(),
    String::from_utf8_lossy(&out.stdout),
    String::from_utf8_lossy(&out.stderr)
  );
  let val: serde_json::Value = serde_json::from_slice(&out.stdout).expect("validate json");
  assert_eq!(val["valid"], true);
  assert_eq!(val["has_dynamic_dims"], false);
}

#[test]
fn cli_extract_multimodality_offline_matrix() {
  let root = temp_test_dir("multimodality_matrix");

  // 1a. LLM MoE + MLA + FP8 quantization (DeepSeek-V3 decode).
  let ds_cfg = r#"{
    "model_type": "deepseek_v3",
    "architectures": ["DeepseekV3ForCausalLM"],
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 5,
    "first_k_dense_replace": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "kv_lora_rank": 32,
    "q_lora_rank": 48,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "qk_nope_head_dim": 16,
    "n_routed_experts": 4,
    "n_group": 2,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "n_shared_experts": 1,
    "vocab_size": 512,
    "torch_dtype": "bfloat16",
    "quantization_config": {
      "quant_method": "fp8",
      "fmt": "e4m3",
      "activation_scheme": "dynamic",
      "weight_block_size": [128, 128]
    }
  }"#;
  let ds_ir = run_extract_from_stdin(
    ds_cfg,
    &[
      "--model-id",
      "matrix/deepseek-v3-fp8",
      "--mode",
      "decode",
      "--cache-len",
      "16",
    ],
  );
  assert_eq!(ds_ir.trace.export_strategy, ExportStrategy::ExportNonStrict);
  assert!(!ds_ir.has_dynamic_dims());
  assert_eq!(ds_ir.layer_folding.original_num_layers, 5);
  assert_eq!(ds_ir.layer_folding.traced_num_layers, 2);
  let quant = ds_ir.model.quantization.as_ref().expect("fp8 quantization");
  assert_eq!(quant.quant_method, "fp8");
  assert!(
    ds_ir
      .summary
      .estimated_quantized_param_bytes
      .is_some_and(|b| b > 0 && b < ds_ir.summary.full_param_bytes)
  );
  assert!(ds_ir.inputs.iter().any(|t| t.name == "past_kv_latent_0"));
  assert!(ds_ir.inputs.iter().any(|t| t.name == "past_k_rope_0"));

  // 1b. LLM sparse MoE (Qwen3-MoE prefill).
  let moe_cfg = r#"{
    "model_type": "qwen3_moe",
    "architectures": ["Qwen3MoeForCausalLM"],
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "vocab_size": 512,
    "torch_dtype": "bfloat16"
  }"#;
  let moe_ir = run_extract_from_stdin(
    moe_cfg,
    &["--model-id", "matrix/qwen3-moe", "--seq-len", "8"],
  );
  assert_eq!(moe_ir.model.model_type, "qwen3_moe");
  assert_eq!(moe_ir.model.num_experts, Some(4));
  assert_eq!(moe_ir.layer_folding.original_num_layers, 3);
  assert_eq!(moe_ir.layer_folding.traced_num_layers, 1);
  assert!(!moe_ir.has_dynamic_dims());
  assert!(moe_ir.summary.full_flops > moe_ir.summary.traced_flops);

  // 2. VLM NaViT vision tower (Qwen2.5-VL).
  let navit_cfg = r#"{
    "model_type": "qwen2_5_vl",
    "torch_dtype": "bfloat16",
    "vision_config": {
      "depth": 8,
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_heads": 4,
      "in_channels": 3,
      "patch_size": 14,
      "temporal_patch_size": 2,
      "spatial_merge_size": 2,
      "window_size": 112,
      "fullatt_block_indexes": [3, 7],
      "out_hidden_size": 256
    }
  }"#;
  let vis_ir = run_extract_from_stdin(
    navit_cfg,
    &[
      "--model-id",
      "matrix/qwen25vl-vision",
      "--component",
      "vision",
    ],
  );
  assert_eq!(vis_ir.model.component, "vision");
  assert_eq!(vis_ir.layer_folding.original_num_layers, 8);
  assert_eq!(vis_ir.layer_folding.traced_num_layers, 2);
  assert_eq!(vis_ir.inputs[0].shape, vec![256, 1176]);
  assert_eq!(vis_ir.outputs[0].shape, vec![64, 256]);
  assert!(vis_ir.nodes.iter().any(|n| n.op == "nn.Conv3d"));
  assert!(!vis_ir.has_dynamic_dims());

  // 3. PEFT/LoRA adapter repo with --base-model and adapter_model.safetensors stub.
  let lora_base = root.join("lora_base");
  let lora_adapter = root.join("lora_adapter");
  std::fs::create_dir_all(&lora_base).expect("create lora_base");
  std::fs::create_dir_all(&lora_adapter).expect("create lora_adapter");
  std::fs::write(
    lora_base.join("config.json"),
    r#"{
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_hidden_layers": 4,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 512,
      "torch_dtype": "bfloat16"
    }"#,
  )
  .expect("write lora base config");
  std::fs::write(
    lora_adapter.join("adapter_config.json"),
    r#"{
      "peft_type": "LORA",
      "r": 8,
      "lora_alpha": 16,
      "target_modules": ["q_proj", "v_proj"]
    }"#,
  )
  .expect("write adapter_config.json");
  write_stub_safetensors(
    &lora_adapter.join("adapter_model.safetensors"),
    r#"{"__metadata__":{"format":"pt"},"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":{"dtype":"BF16","shape":[8,128],"data_offsets":[0,2048]},"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":{"dtype":"BF16","shape":[128,8],"data_offsets":[2048,4096]}}"#,
  );
  let lora_out = isolated_cli_cmd()
    .args([
      "extract",
      lora_adapter.to_str().expect("utf-8 adapter"),
      "--base-model",
      lora_base.to_str().expect("utf-8 base"),
      "--format",
      "ir",
      "--stdout",
      "--compact",
      "--quiet",
      "--seq-len",
      "8",
    ])
    .output()
    .expect("run lora extract");
  assert!(
    lora_out.status.success(),
    "lora extract failed: {}",
    String::from_utf8_lossy(&lora_out.stderr)
  );
  let lora_ir = GraphIr::from_json_str(std::str::from_utf8(&lora_out.stdout).expect("utf-8"))
    .expect("parse lora GraphIr");
  lora_ir.validate_invariants().expect("lora invariants");
  let lora_enr = lora_ir.enrichment.as_ref().expect("lora enrichment");
  assert_eq!(lora_enr.repo_kind, RepoKind::PeftAdapter);
  let adapter = lora_enr.adapter.as_ref().expect("adapter info");
  assert_eq!(adapter.r, Some(8));
  assert_eq!(adapter.matched_traced_nodes, 2);
  assert_eq!(adapter.matched_full_modules, 8);
  assert_eq!(
    adapter.estimated_trainable_params,
    4 * 8 * ((128 + 128) + (128 + 64))
  );
  assert_eq!(adapter.adapter_safetensors_bytes, Some(4096));

  // 4. Audio Whisper --component all.
  let whisper_repo = root.join("whisper_repo");
  let whisper_out_dir = root.join("whisper_out");
  std::fs::create_dir_all(&whisper_repo).expect("create whisper repo");
  std::fs::write(
    whisper_repo.join("config.json"),
    r#"{
      "model_type": "whisper",
      "architectures": ["WhisperForConditionalGeneration"],
      "d_model": 64,
      "encoder_layers": 4,
      "decoder_layers": 6,
      "encoder_attention_heads": 4,
      "decoder_attention_heads": 8,
      "encoder_ffn_dim": 128,
      "decoder_ffn_dim": 192,
      "num_mel_bins": 80,
      "max_source_positions": 50,
      "vocab_size": 256,
      "pad_token_id": 0,
      "bos_token_id": 1,
      "eos_token_id": 2,
      "decoder_start_token_id": 1
    }"#,
  )
  .expect("write whisper config");
  let whisper_res = isolated_cli_cmd()
    .args([
      "extract",
      whisper_repo.to_str().expect("utf-8 whisper"),
      "-o",
      whisper_out_dir.to_str().expect("utf-8 whisper out"),
      "--component",
      "all",
      "--json-summary",
      "--compact",
      "--seq-len",
      "8",
    ])
    .output()
    .expect("run whisper extract");
  assert!(
    whisper_res.status.success(),
    "whisper extract failed: {}",
    String::from_utf8_lossy(&whisper_res.stderr)
  );
  let whisper_manifest: serde_json::Value =
    serde_json::from_slice(&whisper_res.stdout).expect("whisper manifest json");
  let whisper_graphs = whisper_manifest["graphs"]
    .as_array()
    .expect("whisper graphs");
  assert_eq!(whisper_graphs.len(), 2);
  assert_eq!(whisper_graphs[0]["component"], "encoder");
  assert_eq!(whisper_graphs[1]["component"], "decoder");
  assert_validate_strict_static(&whisper_out_dir.join("graph_ir_encoder.json"));
  assert_validate_strict_static(&whisper_out_dir.join("graph_ir_decoder.json"));
  assert!(whisper_out_dir.join("model_explorer.json").is_file());

  // 5. Diffusers FLUX --component all --height 128 --width 128 + subdir safetensors stubs.
  let flux_repo = root.join("flux_repo");
  let flux_out_dir = root.join("flux_out");
  std::fs::create_dir_all(flux_repo.join("transformer")).expect("create flux transformer");
  std::fs::create_dir_all(flux_repo.join("vae")).expect("create flux vae");
  std::fs::write(
    flux_repo.join("model_index.json"),
    r#"{
      "_class_name": "FluxPipeline",
      "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
      "transformer": ["diffusers", "FluxTransformer2DModel"],
      "vae": ["diffusers", "AutoencoderKL"]
    }"#,
  )
  .expect("write flux model_index");
  std::fs::write(
    flux_repo.join("transformer/config.json"),
    r#"{
      "patch_size": 1,
      "in_channels": 64,
      "out_channels": 64,
      "num_layers": 2,
      "num_single_layers": 3,
      "attention_head_dim": 16,
      "num_attention_heads": 4,
      "joint_attention_dim": 64,
      "pooled_projection_dim": 64,
      "guidance_embeds": true,
      "axes_dims_rope": [4, 6, 6]
    }"#,
  )
  .expect("write flux transformer config");
  write_stub_safetensors(
    &flux_repo.join("transformer/diffusion_pytorch_model.safetensors"),
    r#"{"__metadata__":{"format":"pt"},"x_embedder.weight":{"dtype":"BF16","shape":[64,64],"data_offsets":[0,8192]}}"#,
  );
  std::fs::write(
    flux_repo.join("vae/config.json"),
    r#"{
      "in_channels": 3,
      "out_channels": 3,
      "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
      "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
      "block_out_channels": [16, 32],
      "layers_per_block": 1,
      "latent_channels": 4,
      "norm_num_groups": 8,
      "sample_size": 64
    }"#,
  )
  .expect("write flux vae config");
  write_stub_safetensors(
    &flux_repo.join("vae/diffusion_pytorch_model.safetensors"),
    r#"{"__metadata__":{"format":"pt"},"encoder.conv_in.weight":{"dtype":"F32","shape":[16,3,3,3],"data_offsets":[0,1728]}}"#,
  );
  let flux_res = isolated_cli_cmd()
    .args([
      "extract",
      flux_repo.to_str().expect("utf-8 flux"),
      "-o",
      flux_out_dir.to_str().expect("utf-8 flux out"),
      "--component",
      "all",
      "--height",
      "128",
      "--width",
      "128",
      "--seq-len",
      "8",
      "--json-summary",
      "--compact",
    ])
    .output()
    .expect("run flux extract");
  assert!(
    flux_res.status.success(),
    "flux extract failed: {}",
    String::from_utf8_lossy(&flux_res.stderr)
  );
  let flux_manifest: serde_json::Value =
    serde_json::from_slice(&flux_res.stdout).expect("flux manifest json");
  let flux_graphs = flux_manifest["graphs"].as_array().expect("flux graphs");
  assert_eq!(flux_graphs.len(), 3);
  assert_eq!(flux_graphs[0]["component"], "transformer");
  assert_eq!(flux_graphs[0]["pipeline_class"], "FluxPipeline");
  assert_eq!(flux_graphs[0]["safetensors"]["total_bytes"], 8192u64);
  assert_eq!(
    flux_graphs[0]["safetensors"]["matched_traced_weights"],
    1u64
  );
  assert_eq!(flux_graphs[1]["component"], "vae_encoder");
  assert_eq!(flux_graphs[1]["safetensors"]["total_bytes"], 1728u64);
  assert_eq!(flux_graphs[2]["component"], "vae_decoder");
  assert_eq!(flux_graphs[2]["safetensors"]["total_bytes"], 1728u64);
  assert_validate_strict_static(&flux_out_dir.join("graph_ir_transformer.json"));
  assert_validate_strict_static(&flux_out_dir.join("graph_ir_vae_encoder.json"));
  assert_validate_strict_static(&flux_out_dir.join("graph_ir_vae_decoder.json"));

  // 6. LeRobot ACT policy.
  let act_repo = root.join("lerobot_act");
  std::fs::create_dir_all(&act_repo).expect("create lerobot dir");
  std::fs::write(
    act_repo.join("config.json"),
    r#"{
      "type": "act",
      "chunk_size": 10,
      "n_action_steps": 10,
      "n_obs_steps": 1,
      "vision_backbone": "resnet18",
      "pretrained_backbone_weights": null,
      "dim_model": 64,
      "n_heads": 4,
      "dim_feedforward": 128,
      "n_encoder_layers": 2,
      "n_decoder_layers": 2,
      "n_vae_encoder_layers": 1,
      "input_features": {
        "observation.images.top": {"type": "VISUAL", "shape": [3, 96, 96]},
        "observation.state": {"type": "STATE", "shape": [14]}
      },
      "output_features": {
        "action": {"type": "ACTION", "shape": [14]}
      }
    }"#,
  )
  .expect("write act config");
  let act_out = isolated_cli_cmd()
    .args([
      "extract",
      act_repo.to_str().expect("utf-8 act"),
      "--format",
      "ir",
      "--stdout",
      "--compact",
      "--quiet",
    ])
    .output()
    .expect("run act extract");
  assert!(
    act_out.status.success(),
    "act extract failed: {}",
    String::from_utf8_lossy(&act_out.stderr)
  );
  let act_ir = GraphIr::from_json_str(std::str::from_utf8(&act_out.stdout).expect("utf-8"))
    .expect("parse act GraphIr");
  act_ir.validate_invariants().expect("act invariants");
  assert_eq!(act_ir.model.model_type, "lerobot_act");
  assert_eq!(act_ir.model.component, "policy");
  assert_eq!(act_ir.inputs[0].shape, vec![1, 3, 96, 96]);
  assert_eq!(act_ir.outputs[0].shape, vec![1, 10, 14]);
  assert!(!act_ir.has_dynamic_dims());
  assert!(act_ir.summary.full_flops > 0);
  assert_eq!(
    act_ir.enrichment.as_ref().map(|e| e.repo_kind),
    Some(RepoKind::Lerobot)
  );

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_rejects_unsupported_gguf_and_jax_repos() {
  let root = temp_test_dir("unsupported_repos");

  let gguf_dir = root.join("gguf_only");
  std::fs::create_dir_all(&gguf_dir).expect("create gguf dir");
  std::fs::write(gguf_dir.join("model-q4_k_m.gguf"), b"GGUF").expect("write stub gguf");

  for sub in ["extract", "components"] {
    let mut args = vec![sub, gguf_dir.to_str().expect("utf-8 gguf")];
    if sub == "extract" {
      args.extend(["--format", "ir", "--stdout"]);
    }
    let res = isolated_cli_cmd().args(&args).output().expect("run gguf");
    assert_eq!(res.status.code(), Some(1), "expected exit 1 for gguf {sub}");
    let stderr = String::from_utf8_lossy(&res.stderr).to_lowercase();
    assert!(
      stderr.contains("gguf"),
      "expected actionable gguf diagnostic for {sub}, got: {stderr}"
    );
  }

  let jax_dir = root.join("jax_octo");
  std::fs::create_dir_all(&jax_dir).expect("create jax dir");
  std::fs::write(jax_dir.join("flax_model.msgpack"), b"").expect("write stub msgpack");
  std::fs::write(
    jax_dir.join("config.json"),
    r#"{"model": {"observation_tokenizers": {}, "heads": {}}}"#,
  )
  .expect("write stub octo config");

  for sub in ["extract", "components"] {
    let mut args = vec![sub, jax_dir.to_str().expect("utf-8 jax")];
    if sub == "extract" {
      args.extend(["--format", "ir", "--stdout"]);
    }
    let res = isolated_cli_cmd().args(&args).output().expect("run jax");
    assert_eq!(res.status.code(), Some(1), "expected exit 1 for jax {sub}");
    let stderr = String::from_utf8_lossy(&res.stderr).to_lowercase();
    assert!(
      stderr.contains("jax") || stderr.contains("flax") || stderr.contains("orbax"),
      "expected actionable JAX diagnostic for {sub}, got: {stderr}"
    );
  }

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_archs_discovery_extract_by_arch_and_auto_map() {
  use llm_dag_tracer_rs::BuiltinArchitecture;

  let list_out = isolated_cli_cmd()
    .args(["archs", "--family", "causal-lm", "--json", "--compact"])
    .output()
    .expect("run archs --json");
  assert!(
    list_out.status.success(),
    "archs failed: {}",
    String::from_utf8_lossy(&list_out.stderr)
  );
  let entries: Vec<BuiltinArchitecture> =
    serde_json::from_slice(&list_out.stdout).expect("parse BuiltinArchitecture vec");
  assert!(entries.len() >= 200);
  assert!(
    entries
      .iter()
      .any(|a| a.model_type == "llama" && a.class_name == "LlamaForCausalLM")
  );

  let filtered = isolated_cli_cmd()
    .args(["archs", "--filter", "LlamaForCausalLM"])
    .output()
    .expect("run archs --filter");
  assert!(filtered.status.success());
  let filtered_text = String::from_utf8_lossy(&filtered.stdout);
  assert!(filtered_text.contains("LlamaForCausalLM"));

  // Trace built-in LlamaForCausalLM directly in ATen granularity (prefill + decode).
  let arch_out = isolated_cli_cmd()
    .args([
      "extract",
      "--arch",
      "LlamaForCausalLM",
      "--model-id",
      "builtin/llama-aten",
      "--granularity",
      "aten",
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
    .expect("run extract --arch");
  assert!(
    arch_out.status.success(),
    "extract --arch failed: {}",
    String::from_utf8_lossy(&arch_out.stderr)
  );
  let irs: Vec<GraphIr> = serde_json::from_slice(&arch_out.stdout).expect("parse arch IR array");
  assert_eq!(irs.len(), 2);
  assert_eq!(irs[0].model.model_id, "builtin/llama-aten");
  assert_eq!(irs[0].model.model_type, "llama");
  assert_eq!(irs[0].trace.mode, TraceMode::Prefill);
  assert_eq!(irs[1].trace.mode, TraceMode::Decode);
  assert!(!irs[0].has_dynamic_dims());
  assert!(!irs[1].has_dynamic_dims());
  assert!(!irs[0].summary.op_counts.contains_key("nn.Linear"));

  // Unknown architecture -> exit 1 with suggestions.
  let bad_arch = isolated_cli_cmd()
    .args([
      "extract",
      "--arch",
      "LlamaForCausalL",
      "--format",
      "ir",
      "--stdout",
    ])
    .output()
    .expect("run unknown arch");
  assert_eq!(bad_arch.status.code(), Some(1));
  assert!(String::from_utf8_lossy(&bad_arch.stderr).contains("Did you mean"));

  // Conflicting arguments -> exit 2.
  for bad_args in [
    &["extract", "foo", "--arch", "llama"][..],
    &["extract", "--from-config", "-", "--arch", "llama"][..],
    &["extract", "foo", "--model-id", "bar"][..],
  ] {
    let res = isolated_cli_cmd()
      .args(bad_args)
      .output()
      .expect("run conflict");
    assert_eq!(
      res.status.code(),
      Some(2),
      "expected exit 2 for {bad_args:?}"
    );
  }

  // Offline mock auto_map modeling_*.py repo: rejected without --trust-remote-code, accepted with it.
  let root = temp_test_dir("auto_map_cli");
  std::fs::write(
    root.join("configuration_cli_mock.py"),
    concat!(
      "from transformers import PretrainedConfig\n",
      "class CliMockConfig(PretrainedConfig):\n",
      "  model_type = 'cli_mock_decoder'\n",
      "  def __init__(self, vocab_size=64, hidden_size=16, num_hidden_layers=3, **kwargs):\n",
      "    super().__init__(**kwargs)\n",
      "    self.vocab_size = vocab_size\n",
      "    self.hidden_size = hidden_size\n",
      "    self.num_hidden_layers = num_hidden_layers\n",
    ),
  )
  .expect("write configuration_cli_mock.py");
  std::fs::write(
    root.join("modeling_cli_mock.py"),
    concat!(
      "from torch import nn\n",
      "from transformers import PreTrainedModel\n",
      "from transformers.modeling_outputs import CausalLMOutputWithPast\n",
      "from .configuration_cli_mock import CliMockConfig\n",
      "class CliMockLayer(nn.Module):\n",
      "  def __init__(self, h):\n",
      "    super().__init__()\n",
      "    self.proj = nn.Linear(h, h, bias=False)\n",
      "  def forward(self, x):\n",
      "    return x + self.proj(x)\n",
      "class CliMockModel(nn.Module):\n",
      "  def __init__(self, cfg):\n",
      "    super().__init__()\n",
      "    self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)\n",
      "    self.layers = nn.ModuleList([CliMockLayer(cfg.hidden_size) for _ in range(cfg.num_hidden_layers)])\n",
      "  def forward(self, input_ids):\n",
      "    h = self.embed_tokens(input_ids)\n",
      "    for layer in self.layers:\n",
      "      h = layer(h)\n",
      "    return h\n",
      "class CliMockForCausalLM(PreTrainedModel):\n",
      "  config_class = CliMockConfig\n",
      "  def __init__(self, config):\n",
      "    super().__init__(config)\n",
      "    self.model = CliMockModel(config)\n",
      "    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n",
      "  def forward(self, input_ids, **kwargs):\n",
      "    return CausalLMOutputWithPast(logits=self.lm_head(self.model(input_ids)))\n",
    ),
  )
  .expect("write modeling_cli_mock.py");
  std::fs::write(
    root.join("config.json"),
    r#"{
      "model_type": "cli_mock_decoder",
      "architectures": ["CliMockForCausalLM"],
      "vocab_size": 64,
      "hidden_size": 16,
      "num_hidden_layers": 3,
      "torch_dtype": "float32",
      "auto_map": {
        "AutoConfig": "configuration_cli_mock.CliMockConfig",
        "AutoModelForCausalLM": "modeling_cli_mock.CliMockForCausalLM"
      }
    }"#,
  )
  .expect("write mock auto_map config.json");

  let root_str = root.to_str().expect("utf-8 root");
  let denied = isolated_cli_cmd()
    .args(["extract", root_str, "--format", "ir", "--stdout"])
    .output()
    .expect("run auto_map without trust");
  assert_eq!(denied.status.code(), Some(1));

  let allowed = isolated_cli_cmd()
    .args([
      "extract",
      root_str,
      "--trust-remote-code",
      "--format",
      "ir",
      "--stdout",
      "--compact",
      "--quiet",
      "--seq-len",
      "4",
    ])
    .output()
    .expect("run auto_map with trust");
  assert!(
    allowed.status.success(),
    "auto_map with --trust-remote-code failed: {}",
    String::from_utf8_lossy(&allowed.stderr)
  );
  let mock_ir = GraphIr::from_json_str(std::str::from_utf8(&allowed.stdout).expect("utf-8"))
    .expect("parse mock auto_map GraphIr");
  mock_ir.validate_invariants().expect("mock invariants");
  assert_eq!(mock_ir.model.model_type, "cli_mock_decoder");
  assert_eq!(mock_ir.layer_folding.original_num_layers, 3);
  assert_eq!(mock_ir.layer_folding.traced_num_layers, 1);
  assert_eq!(
    mock_ir.summary.full_param_count,
    64 * 16 + 3 * (16 * 16) + 16 * 64
  );

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_validate_strict_export_and_inspect_v013_summaries() {
  let root = temp_test_dir("v013_strict_export");
  let repo_dir = root.join("repo");
  std::fs::create_dir_all(&repo_dir).expect("create repo dir");
  let cfg = r#"{
    "model_type": "qwen3_moe",
    "architectures": ["Qwen3MoeForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "decoder_sparse_step": 1,
    "max_position_embeddings": 32768,
    "rope_scaling": {"type": "yarn", "factor": 4.0, "mscale": 1.0, "original_max_position_embeddings": 8192},
    "vocab_size": 128,
    "dtype": "bfloat16"
  }"#;
  std::fs::write(repo_dir.join("config.json"), cfg).expect("write config.json");

  // Sharded stub safetensors with an extra layer `model.layers.2` and 2x inflated index total_size.
  let s0 =
    r#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[128,64],"data_offsets":[0,16384]}}"#;
  let s1 = r#"{"model.layers.2.self_attn.q_proj.weight":{"dtype":"F8_E4M3","shape":[64,64],"data_offsets":[0,4096]}}"#;
  write_stub_safetensors(&repo_dir.join("model-00001-of-00002.safetensors"), s0);
  write_stub_safetensors(&repo_dir.join("model-00002-of-00002.safetensors"), s1);
  std::fs::write(
    repo_dir.join("model.safetensors.index.json"),
    r#"{
      "metadata": {"total_size": 40960},
      "weight_map": {
        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "model.layers.2.self_attn.q_proj.weight": "model-00002-of-00002.safetensors"
      }
    }"#,
  )
  .expect("write index.json");

  let ir_out = isolated_cli_cmd()
    .args([
      "extract",
      repo_dir.to_str().expect("utf-8 repo"),
      "--mode",
      "decode",
      "--cache-len",
      "16",
      "--all-shards",
      "--format",
      "ir",
      "--stdout",
      "--compact",
      "--quiet",
    ])
    .output()
    .expect("extract qwen3_moe decode");
  assert!(
    ir_out.status.success(),
    "extract failed: stderr={}",
    String::from_utf8_lossy(&ir_out.stderr)
  );
  let ir_raw = String::from_utf8(ir_out.stdout).expect("utf-8 ir");
  let ir = GraphIr::from_json_str(&ir_raw).expect("parse GraphIr");
  ir.validate_invariants().expect("invariants pass");

  // 1. --strict-export passes on export_non_strict.
  let mut ok_child = isolated_cli_cmd()
    .args([
      "validate",
      "-",
      "--strict-export",
      "--strict-static",
      "--json",
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn validate ok");
  ok_child
    .stdin
    .as_mut()
    .expect("stdin")
    .write_all(ir_raw.as_bytes())
    .expect("write ir");
  let ok_out = ok_child.wait_with_output().expect("wait validate ok");
  assert!(ok_out.status.success());
  let ok_json: serde_json::Value =
    serde_json::from_slice(&ok_out.stdout).expect("parse validate ok json");
  assert_eq!(ok_json["valid"], true);
  assert_eq!(ok_json["export_strategy"], "export_non_strict");

  // 2. Reverse validation: draft_export MUST fail with exit code 1 under --strict-export.
  let mut draft_ir = ir.clone();
  draft_ir.trace.export_strategy = ExportStrategy::DraftExport;
  let draft_raw = serde_json::to_string(&draft_ir).expect("serialize draft ir");

  let mut draft_json_child = isolated_cli_cmd()
    .args(["validate", "-", "--strict-export", "--json"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn draft validate json");
  draft_json_child
    .stdin
    .as_mut()
    .expect("stdin")
    .write_all(draft_raw.as_bytes())
    .expect("write draft ir");
  let draft_json_out = draft_json_child
    .wait_with_output()
    .expect("wait draft validate json");
  assert_eq!(draft_json_out.status.code(), Some(1));
  let dj: serde_json::Value =
    serde_json::from_slice(&draft_json_out.stdout).expect("parse draft json");
  assert_eq!(dj["valid"], false);
  assert_eq!(dj["export_strategy"], "draft_export");
  assert!(
    dj["error"]
      .as_str()
      .is_some_and(|s| s.contains("draft_export"))
  );

  let mut draft_human_child = isolated_cli_cmd()
    .args(["validate", "-", "--strict-export"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn draft validate human");
  draft_human_child
    .stdin
    .as_mut()
    .expect("stdin")
    .write_all(draft_raw.as_bytes())
    .expect("write draft ir");
  let draft_human_out = draft_human_child
    .wait_with_output()
    .expect("wait draft validate human");
  assert_eq!(draft_human_out.status.code(), Some(1));
  assert!(String::from_utf8_lossy(&draft_human_out.stderr).contains("draft_export"));

  // Without --strict-export, draft_export still passes structural validation.
  let mut draft_lax_child = isolated_cli_cmd()
    .args(["validate", "-"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn draft validate lax");
  draft_lax_child
    .stdin
    .as_mut()
    .expect("stdin")
    .write_all(draft_raw.as_bytes())
    .expect("write draft ir");
  assert!(
    draft_lax_child
      .wait_with_output()
      .expect("wait draft lax")
      .status
      .success()
  );

  // 3. inspect --json & human output surface v0.13 summary fields.
  let mut insp_json_child = isolated_cli_cmd()
    .args(["inspect", "-", "--json", "--compact"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn inspect json");
  insp_json_child
    .stdin
    .as_mut()
    .expect("stdin")
    .write_all(ir_raw.as_bytes())
    .expect("write ir");
  let insp_json_out = insp_json_child
    .wait_with_output()
    .expect("wait inspect json");
  assert!(insp_json_out.status.success());
  let ij: serde_json::Value =
    serde_json::from_slice(&insp_json_out.stdout).expect("parse inspect json");
  assert_eq!(ij["max_position_embeddings"], 32768);
  assert_eq!(ij["rope_scaling"]["rope_type"], "yarn");
  assert!(
    ij["summary"]["active_param_count_excl_embedding"]
      .as_u64()
      .is_some()
  );
  assert!(
    ij["summary"]["active_param_count_incl_embedding"]
      .as_u64()
      .expect("active_incl")
      < ij["summary"]["full_param_count"].as_u64().expect("full")
  );
  assert!(
    ij["summary"]["param_breakdown"]["moe_routed"]
      .as_u64()
      .expect("moe")
      > 0
  );
  assert_eq!(ij["summary"]["kv_cache"]["cache_kind"], "standard_kv");
  assert_eq!(ij["summary"]["kv_cache"]["total_elems_per_token"], 128);
  assert_eq!(ij["safetensors"]["index_total_size"], 40960);
  assert_eq!(ij["safetensors"]["index_size_mismatch_ratio"], 2.0);
  assert_eq!(ij["safetensors"]["extra_layer_stats"][0]["layer_index"], 2);
  assert_eq!(
    ij["safetensors"]["extra_layer_stats"][0]["non_aux_param_count"],
    4096
  );

  let mut insp_human_child = isolated_cli_cmd()
    .args(["inspect", "-"])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .expect("spawn inspect human");
  insp_human_child
    .stdin
    .as_mut()
    .expect("stdin")
    .write_all(ir_raw.as_bytes())
    .expect("write ir");
  let insp_human_out = insp_human_child
    .wait_with_output()
    .expect("wait inspect human");
  assert!(insp_human_out.status.success());
  let human = String::from_utf8_lossy(&insp_human_out.stdout);
  assert!(
    human.contains("text component"),
    "missing parameter scope: {human}"
  );
  assert!(human.contains("active "), "missing active line: {human}");
  assert!(
    human.contains("ctx   : max_pos=32768"),
    "missing ctx line: {human}"
  );
  assert!(
    human.contains("kv    : standard_kv"),
    "missing kv line: {human}"
  );
  assert!(
    human.contains("[index mismatch 2.000x]"),
    "missing mismatch note: {human}"
  );
  assert!(
    human.contains("model.layers.2 (1 tensors, 4.10K params"),
    "missing extra stat: {human}"
  );

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_inspect_atlas_summary_aggregates_multi_ir_and_redacts_paths() {
  let root = temp_test_dir("atlas_summary");
  let model_dir = root.join("moe_repo");
  let out_dir = root.join("out");
  std::fs::create_dir_all(&model_dir).expect("mkdir model");

  let cfg = serde_json::json!({
    "model_type": "qwen3_moe",
    "architectures": ["Qwen3MoeForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 128,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "decoder_sparse_step": 2,
    "vocab_size": 256,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": false
  });
  std::fs::write(
    model_dir.join("config.json"),
    serde_json::to_vec_pretty(&cfg).expect("cfg json"),
  )
  .expect("write config");
  std::fs::write(
    model_dir.join("tokenizer_config.json"),
    r#"{"tokenizer_class":"Qwen2TokenizerFast","model_max_length":32768,"eos_token":"<|im_end|>","chat_template":"{{ messages }}"}"#,
  )
  .expect("write tokenizer_config");
  std::fs::write(
    model_dir.join("generation_config.json"),
    r#"{"do_sample":true,"temperature":0.6,"top_p":0.95,"eos_token_id":[151645]}"#,
  )
  .expect("write generation_config");

  let ext = isolated_cli_cmd()
    .args([
      "extract",
      model_dir.to_str().expect("model path"),
      "--mode",
      "both",
      "--seq-len",
      "8",
      "--cache-len",
      "16",
      "--format",
      "ir",
      "--compact",
      "-o",
      out_dir.to_str().expect("out path"),
      "--json-summary",
    ])
    .output()
    .expect("run extract");
  assert!(
    ext.status.success(),
    "extract failed: {}",
    String::from_utf8_lossy(&ext.stderr)
  );
  let manifest: serde_json::Value =
    serde_json::from_slice(&ext.stdout).expect("parse extract manifest");
  let ir_files: Vec<String> = manifest["files"]["ir"]
    .as_array()
    .expect("ir array")
    .iter()
    .map(|v| v.as_str().expect("ir path").to_owned())
    .collect();
  assert_eq!(ir_files.len(), 2);

  // Inject an absolute local path in one op node to verify redaction.
  let mut prefill_val: serde_json::Value =
    serde_json::from_str(&std::fs::read_to_string(&ir_files[0]).expect("read prefill ir"))
      .expect("parse prefill ir");
  assert!(prefill_val["trace"]["tracer_version"].as_str().is_some());
  assert!(prefill_val["trace"]["torch_version"].as_str().is_some());
  assert!(
    prefill_val["trace"]["transformers_version"]
      .as_str()
      .is_some()
  );
  let mut saw_repeat = false;
  for node in prefill_val["nodes"].as_array_mut().expect("nodes") {
    if node["kind"] == "op" {
      assert!(node["repeat_count"].as_u64().is_some_and(|r| r >= 1));
      saw_repeat = true;
      if node["flops"].as_u64().unwrap_or(0) > 0 {
        node["source_file"] = serde_json::json!(
          "/Users/alice/proj/.venv/lib/python3.12/site-packages/transformers/models/qwen3_moe/modeling_qwen3_moe.py"
        );
      }
    }
  }
  assert!(saw_repeat);
  std::fs::write(
    &ir_files[0],
    serde_json::to_vec(&prefill_val).expect("rewrite prefill"),
  )
  .expect("write prefill");

  let digest_path = root.join("dag_trace.summary.json");
  let insp = isolated_cli_cmd()
    .args([
      "inspect",
      &ir_files[0],
      &ir_files[1],
      "--atlas-summary",
      "--top-ops",
      "8",
      "--sample-weights",
      "6",
      "--cli-command",
      "llm-dag-tracer extract Qwen/mock --mode both",
      "-o",
      digest_path.to_str().expect("digest path"),
    ])
    .output()
    .expect("run inspect --atlas-summary");
  assert!(
    insp.status.success(),
    "inspect --atlas-summary failed: {}",
    String::from_utf8_lossy(&insp.stderr)
  );
  let raw_digest = std::fs::read_to_string(&digest_path).expect("read digest");
  assert!(!raw_digest.contains("/Users/alice"));
  assert!(!raw_digest.contains("site-packages"));
  let digest: serde_json::Value = serde_json::from_str(&raw_digest).expect("parse digest");
  assert_eq!(digest["schema_version"], 1);
  assert_eq!(
    digest["cli_command"],
    "llm-dag-tracer extract Qwen/mock --mode both"
  );
  assert!(digest["tracer_version"].as_str().is_some());
  assert!(digest["torch_version"].as_str().is_some());
  assert!(digest["transformers_version"].as_str().is_some());
  assert_eq!(digest["tokenizer"]["tokenizer_class"], "Qwen2TokenizerFast");
  assert_eq!(digest["tokenizer"]["has_chat_template"], true);
  assert_eq!(digest["generation"]["temperature"], 0.6);

  let graphs = digest["graphs"].as_array().expect("graphs");
  assert_eq!(graphs.len(), 2);
  let prefill_top = graphs[0]["top_flops_ops"].as_array().expect("top ops");
  assert!(!prefill_top.is_empty() && prefill_top.len() <= 8);
  assert_eq!(
    prefill_top[0]["source_file"],
    "transformers/models/qwen3_moe/modeling_qwen3_moe.py"
  );
  // Heterogeneous dense+MoE attention projections (2 + 2 = 4 layers) merge cleanly.
  assert!(
    prefill_top.iter().any(|row| {
      row["namespace"]
        .as_str()
        .is_some_and(|s| s.contains("layers.*"))
        && row["repeat_count"].as_u64() == Some(4)
    }),
    "expected folded heterogeneous layers.* repeat_count=4 aggregation: {prefill_top:?}"
  );
  let decode_kv = &graphs[1]["kv_cache"];
  assert_eq!(decode_kv["cache_kind"], "standard_kv");

  // Multi-path --json emits a JSON array of GraphBrief entries.
  let multi_json = isolated_cli_cmd()
    .args(["inspect", &ir_files[0], &ir_files[1], "--json", "--compact"])
    .output()
    .expect("run multi-path inspect json");
  assert!(
    multi_json.status.success(),
    "multi-path inspect --json failed: {}",
    String::from_utf8_lossy(&multi_json.stderr)
  );
  let briefs: Vec<serde_json::Value> =
    serde_json::from_slice(&multi_json.stdout).expect("parse multi-path briefs array");
  assert_eq!(briefs.len(), 2);
  assert_eq!(briefs[0]["mode"], "prefill");
  assert_eq!(briefs[1]["mode"], "decode");

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_inspect_summary_includes_prep_gen_and_folding_token_parity() {
  let root = temp_test_dir("prep_gen_parity");
  let ir_path = root.join("graph_ir.json");
  let digest_path = root.join("atlas.json");

  let ir_json = serde_json::json!({
    "schema_version": 1,
    "model": {
      "model_id": "test/vlm-audio-parity",
      "model_type": "qwen2_vl",
      "architectures": ["Qwen2VLForConditionalGeneration"],
      "component": "vision",
      "dtype": "bfloat16",
      "hidden_size": 64,
      "num_hidden_layers": 2
    },
    "trace": {
      "mode": "prefill",
      "granularity": "module",
      "batch_size": 1,
      "seq_len": 4,
      "cache_len": 0,
      "fold_layers": true,
      "export_strategy": "export_non_strict",
      "warnings": []
    },
    "layer_folding": {
      "folded": true,
      "original_num_layers": 2,
      "traced_num_layers": 1,
      "mappings": [
        {
          "traced_layer_idx": 0,
          "archetype": "attentions|default",
          "original_layer_indices": [0, 1],
          "repeat_count": 2
        }
      ]
    },
    "summary": {
      "num_nodes": 4,
      "num_ops": 2,
      "num_edges": 3,
      "traced_param_count": 100,
      "traced_param_bytes": 200,
      "full_param_count": 200,
      "full_param_bytes": 400,
      "traced_flops": 3000,
      "full_flops": 5000,
      "traced_activation_bytes": 64,
      "full_activation_bytes": 96,
      "op_counts": {"nn.Linear": 2}
    },
    "inputs": [{"name": "x", "shape": [1, 4, 8], "dtype": "bfloat16"}],
    "outputs": [{"name": "y", "shape": [1, 4, 8], "dtype": "bfloat16"}],
    "weights": [],
    "nodes": [
      {
        "id": "input_0",
        "kind": "input",
        "op": "Placeholder",
        "label": "x",
        "outputs": [{"name": "x", "shape": [1, 4, 8], "dtype": "bfloat16"}]
      },
      {
        "id": "op_0",
        "kind": "op",
        "op": "nn.Linear",
        "label": "proj",
        "namespace": "model/attentions.0/q_proj",
        "flops": 2000,
        "activation_bytes": 32,
        "repeat_count": 2,
        "inputs": [{"name": "x", "shape": [1, 4, 8], "dtype": "bfloat16", "source_node_id": "input_0", "source_output_index": 0}],
        "outputs": [{"name": "h", "shape": [1, 4, 8], "dtype": "bfloat16"}]
      },
      {
        "id": "op_1",
        "kind": "op",
        "op": "nn.Linear",
        "label": "conv_proj",
        "namespace": "model/feature_extractor/layers.0/conv",
        "flops": 1000,
        "activation_bytes": 32,
        "repeat_count": 1,
        "inputs": [{"name": "h", "shape": [1, 4, 8], "dtype": "bfloat16", "source_node_id": "op_0", "source_output_index": 0}],
        "outputs": [{"name": "y", "shape": [1, 4, 8], "dtype": "bfloat16"}]
      },
      {
        "id": "output_0",
        "kind": "output",
        "op": "Output",
        "label": "y",
        "inputs": [{"name": "y", "shape": [1, 4, 8], "dtype": "bfloat16", "source_node_id": "op_1", "source_output_index": 0}],
        "outputs": [{"name": "y", "shape": [1, 4, 8], "dtype": "bfloat16"}]
      }
    ],
    "edges": [
      {"src_node": "input_0", "src_port": 0, "dst_node": "op_0", "dst_port": 0, "shape": [1, 4, 8], "dtype": "bfloat16"},
      {"src_node": "op_0", "src_port": 0, "dst_node": "op_1", "dst_port": 0, "shape": [1, 4, 8], "dtype": "bfloat16"},
      {"src_node": "op_1", "src_port": 0, "dst_node": "output_0", "dst_port": 0, "shape": [1, 4, 8], "dtype": "bfloat16"}
    ],
    "enrichment": {
      "repo_kind": "transformers",
      "source": "test/vlm-audio-parity",
      "preprocessor": {
        "source_file": "preprocessor_config.json",
        "image_processor_type": "Qwen2VLImageProcessor",
        "min_pixels": 3136,
        "max_pixels": 12845056,
        "patch_size": 14,
        "merge_size": 2
      },
      "video_preprocessor": {
        "source_file": "video_preprocessor_config.json",
        "image_processor_type": "Qwen2VLVideoProcessor",
        "patch_size": 14
      },
      "generation": {
        "do_sample": true,
        "temperature": 0.6,
        "top_p": 0.95,
        "eos_token_id": [151645]
      }
    }
  });
  std::fs::write(
    &ir_path,
    serde_json::to_vec_pretty(&ir_json).expect("serialize ir"),
  )
  .expect("write ir");

  // 1. Human inspect summary must include prep, vprep, and gen lines matching cli.py.
  let out = isolated_cli_cmd()
    .args(["inspect", ir_path.to_str().expect("ir path")])
    .output()
    .expect("run inspect");
  assert!(
    out.status.success(),
    "inspect failed: {}",
    String::from_utf8_lossy(&out.stderr)
  );
  let stdout = String::from_utf8_lossy(&out.stdout);
  assert!(
    stdout.contains("  prep  : Qwen2VLImageProcessor, pixels=3136..12845056, patch=14, merge=2"),
    "expected prep line in inspect output, got:\n{stdout}"
  );
  assert!(
    stdout.contains("  vprep : Qwen2VLVideoProcessor, patch=14"),
    "expected vprep line in inspect output, got:\n{stdout}"
  );
  assert!(
    stdout.contains("  gen   : sample=true, temp=0.6, top_p=0.95, eos=[151645]"),
    "expected gen line in inspect output, got:\n{stdout}"
  );

  // 2. Atlas summary namespace folding must fold attentions.0 -> attentions.* while preserving
  //    non-folded feature_extractor/layers.0.
  let atlas = isolated_cli_cmd()
    .args([
      "inspect",
      ir_path.to_str().expect("ir path"),
      "--atlas-summary",
      "-o",
      digest_path.to_str().expect("digest path"),
    ])
    .output()
    .expect("run atlas inspect");
  assert!(
    atlas.status.success(),
    "atlas inspect failed: {}",
    String::from_utf8_lossy(&atlas.stderr)
  );
  let digest: serde_json::Value =
    serde_json::from_str(&std::fs::read_to_string(&digest_path).expect("read atlas"))
      .expect("parse atlas");
  let top_ops = digest["graphs"][0]["top_flops_ops"]
    .as_array()
    .expect("top ops");
  assert!(
    top_ops
      .iter()
      .any(|row| row["namespace"] == "model/attentions.*/q_proj"),
    "expected attentions.0 to normalize to attentions.*: {top_ops:?}"
  );
  assert!(
    top_ops
      .iter()
      .any(|row| row["namespace"] == "model/feature_extractor/layers.0/conv"),
    "expected feature_extractor/layers.0 to remain unfolded: {top_ops:?}"
  );

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_validate_multi_file_and_strict_weights_warnings() {
  let root = temp_test_dir("validate_multi_strict");
  let clean_path = root.join("clean.json");
  let miss_w_path = root.join("missing_weights.json");
  let warn_path = root.join("with_warning.json");

  let base_ir = serde_json::json!({
    "schema_version": 1,
    "model": {
      "model_id": "test/strict-validate",
      "model_type": "qwen2",
      "component": "text",
      "dtype": "bfloat16"
    },
    "trace": {
      "mode": "prefill",
      "granularity": "module",
      "batch_size": 1,
      "seq_len": 4,
      "cache_len": 0,
      "fold_layers": false,
      "export_strategy": "export_non_strict",
      "warnings": []
    },
    "layer_folding": {
      "folded": false,
      "original_num_layers": 1,
      "traced_num_layers": 1,
      "mappings": []
    },
    "summary": {
      "num_nodes": 3,
      "num_ops": 1,
      "num_edges": 2,
      "traced_param_count": 16,
      "traced_param_bytes": 32,
      "full_param_count": 16,
      "full_param_bytes": 32,
      "traced_flops": 128,
      "full_flops": 128,
      "traced_activation_bytes": 32,
      "full_activation_bytes": 32,
      "op_counts": {"nn.Linear": 1}
    },
    "inputs": [{"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16"}],
    "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}],
    "weights": [
      {
        "id": "w_0",
        "fqn": "proj.weight",
        "kind": "param",
        "shape": [4, 4],
        "dtype": "bfloat16",
        "numel": 16,
        "bytes": 32
      }
    ],
    "nodes": [
      {
        "id": "input_0",
        "kind": "input",
        "op": "Placeholder",
        "label": "x",
        "outputs": [{"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16"}]
      },
      {
        "id": "op_0",
        "kind": "op",
        "op": "nn.Linear",
        "label": "proj",
        "flops": 128,
        "activation_bytes": 32,
        "repeat_count": 1,
        "inputs": [
          {"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16", "source_node_id": "input_0", "source_output_index": 0},
          {"name": "proj.weight", "shape": [4, 4], "dtype": "bfloat16", "role": "weight", "weight_id": "w_0"}
        ],
        "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}]
      },
      {
        "id": "output_0",
        "kind": "output",
        "op": "Output",
        "label": "y",
        "inputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16", "source_node_id": "op_0", "source_output_index": 0}],
        "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}]
      }
    ],
    "edges": [
      {"src_node": "input_0", "src_port": 0, "dst_node": "op_0", "dst_port": 0, "shape": [1, 4, 4], "dtype": "bfloat16"},
      {"src_node": "op_0", "src_port": 0, "dst_node": "output_0", "dst_port": 0, "shape": [1, 4, 4], "dtype": "bfloat16"}
    ],
    "enrichment": {
      "repo_kind": "transformers",
      "source": "test/strict-validate",
      "safetensors": {
        "sharded": false,
        "num_shards": 1,
        "parsed_shards": 1,
        "all_shards_parsed": true,
        "total_tensors": 1,
        "total_params": 16,
        "total_bytes": 32,
        "matched_traced_weights": 1,
        "missing_traced_weights": []
      }
    }
  });
  std::fs::write(
    &clean_path,
    serde_json::to_vec_pretty(&base_ir).expect("serialize clean"),
  )
  .expect("write clean");

  let mut miss_ir = base_ir.clone();
  miss_ir["enrichment"]["safetensors"]["matched_traced_weights"] = serde_json::json!(0);
  miss_ir["enrichment"]["safetensors"]["missing_traced_weights"] =
    serde_json::json!(["proj.weight"]);
  std::fs::write(
    &miss_w_path,
    serde_json::to_vec_pretty(&miss_ir).expect("serialize miss"),
  )
  .expect("write miss");

  let mut warn_ir = base_ir;
  warn_ir["trace"]["warnings"] = serde_json::json!(["synthetic trace warning"]);
  std::fs::write(
    &warn_path,
    serde_json::to_vec_pretty(&warn_ir).expect("serialize warn"),
  )
  .expect("write warn");

  // 1. Single path remains a JSON object and reports missing_traced_weights_count & warnings_count.
  let ok_single = isolated_cli_cmd()
    .args([
      "validate",
      clean_path.to_str().expect("clean path"),
      "--strict-static",
      "--strict-export",
      "--strict-weights",
      "--strict-warnings",
      "--json",
    ])
    .output()
    .expect("run single strict validate");
  assert!(
    ok_single.status.success(),
    "clean strict validate failed: {}",
    String::from_utf8_lossy(&ok_single.stderr)
  );
  let single_json: serde_json::Value =
    serde_json::from_slice(&ok_single.stdout).expect("parse single json");
  assert!(single_json.is_object());
  assert_eq!(single_json["valid"], true);
  assert_eq!(single_json["missing_traced_weights_count"], 0);
  assert_eq!(single_json["warnings_count"], 0);

  // 2. --strict-weights rejects missing_traced_weights > 0 with exit 1.
  let fail_w = isolated_cli_cmd()
    .args([
      "validate",
      miss_w_path.to_str().expect("miss path"),
      "--strict-weights",
      "--json",
    ])
    .output()
    .expect("run strict-weights");
  assert_eq!(fail_w.status.code(), Some(1));
  let fail_w_json: serde_json::Value =
    serde_json::from_slice(&fail_w.stdout).expect("parse fail_w json");
  assert_eq!(fail_w_json["valid"], false);
  assert_eq!(fail_w_json["missing_traced_weights_count"], 1);
  assert!(
    fail_w_json["error"]
      .as_str()
      .is_some_and(|s| s.contains("--strict-weights"))
  );

  // 3. --strict-warnings rejects trace.warnings non-empty with exit 1.
  let fail_warn = isolated_cli_cmd()
    .args([
      "validate",
      warn_path.to_str().expect("warn path"),
      "--strict-warnings",
      "--json",
    ])
    .output()
    .expect("run strict-warnings");
  assert_eq!(fail_warn.status.code(), Some(1));
  let fail_warn_json: serde_json::Value =
    serde_json::from_slice(&fail_warn.stdout).expect("parse fail_warn json");
  assert_eq!(fail_warn_json["valid"], false);
  assert_eq!(fail_warn_json["warnings_count"], 1);
  assert!(
    fail_warn_json["error"]
      .as_str()
      .is_some_and(|s| s.contains("--strict-warnings"))
  );

  // 4. Multi-file --json emits a JSON array validating every path; exits 1 if any fails.
  let multi_fail = isolated_cli_cmd()
    .args([
      "validate",
      clean_path.to_str().expect("clean path"),
      miss_w_path.to_str().expect("miss path"),
      warn_path.to_str().expect("warn path"),
      "--strict-weights",
      "--strict-warnings",
      "--json",
    ])
    .output()
    .expect("run multi validate");
  assert_eq!(multi_fail.status.code(), Some(1));
  let multi_arr: Vec<serde_json::Value> =
    serde_json::from_slice(&multi_fail.stdout).expect("parse multi array");
  assert_eq!(multi_arr.len(), 3);
  assert_eq!(multi_arr[0]["valid"], true);
  assert_eq!(multi_arr[1]["valid"], false);
  assert_eq!(multi_arr[2]["valid"], false);

  // 5. Multi-file all-passing returns exit 0 in human mode too.
  let multi_ok = isolated_cli_cmd()
    .args([
      "validate",
      clean_path.to_str().expect("clean path"),
      clean_path.to_str().expect("clean path"),
      "--strict-weights",
      "--strict-warnings",
    ])
    .output()
    .expect("run multi ok validate");
  assert!(multi_ok.status.success());
  let ok_lines: Vec<&str> = std::str::from_utf8(&multi_ok.stdout)
    .expect("utf8")
    .lines()
    .collect();
  assert_eq!(ok_lines.len(), 2);

  // 6. Stdin '-' combined with multiple paths is a usage error (exit 2).
  let bad_stdin = isolated_cli_cmd()
    .args(["validate", "-", clean_path.to_str().expect("clean path")])
    .output()
    .expect("run multi stdin");
  assert_eq!(bad_stdin.status.code(), Some(2));

  let _ = std::fs::remove_dir_all(&root);
}

fn check_qwen_wiring_diff(ir: &GraphIr) {
  let root = temp_test_dir("wiring");
  let left = root.join("left.json");
  let right = root.join("right.json");
  std::fs::write(&left, ir.to_json_string().expect("json")).expect("original");
  let compare = |other: &GraphIr, code: i32| {
    std::fs::write(&right, other.to_json_string().expect("json")).expect("mutation");
    let out = isolated_cli_cmd()
      .arg("diff")
      .arg(&left)
      .arg(&right)
      .args(["--fail-on-drift", "--json"])
      .output()
      .expect("diff");
    assert_eq!(
      out.status.code(),
      Some(code),
      "{}",
      String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).expect("report");
    assert_eq!(report["identical"], code == 0);
    if code == 1 {
      assert!(
        report["wiring_changes"]
          .as_array()
          .is_some_and(|v| !v.is_empty())
      );
      assert_eq!(report["op_changes"], serde_json::json!([]));
    }
  };
  let mut renamed = ir.clone();
  for node in &mut renamed.nodes {
    node.id.insert_str(0, "new_");
    for input in &mut node.inputs {
      if let Some(id) = input.source_node_id.as_mut() {
        id.insert_str(0, "new_");
      }
    }
  }
  for edge in &mut renamed.edges {
    edge.src_node.insert_str(0, "new_");
    edge.dst_node.insert_str(0, "new_");
  }
  renamed.edges.reverse();
  compare(&renamed, 0);
  let projection = |label| {
    ir.nodes
      .iter()
      .find(|n| n.label == label)
      .expect("projection")
      .id
      .clone()
  };
  let gate = projection("gate_proj");
  let up = projection("up_proj");
  let mut rewired = ir.clone();
  for edge in &mut rewired.edges {
    if edge.src_node == gate || edge.src_node == up {
      edge.src_node = if edge.src_node == gate {
        up.clone()
      } else {
        gate.clone()
      };
      let dst = rewired
        .nodes
        .iter_mut()
        .find(|n| n.id == edge.dst_node)
        .expect("consumer");
      dst.inputs[edge.dst_port].source_node_id = Some(edge.src_node.clone());
    }
  }
  compare(&rewired, 1);
  rewired.edges[0].src_node = "dangling".to_owned();
  assert!(rewired.validate_invariants().is_err());
  let mut weight = ir.clone();
  weight
    .weights
    .iter_mut()
    .find(|w| w.fqn.ends_with("gate_proj.weight"))
    .expect("gate")
    .fqn = "other.weight".to_owned();
  compare(&weight, 1);
  let mut ports = ir.clone();
  let mul = ir
    .edges
    .iter()
    .find(|e| e.src_node == up)
    .expect("mul")
    .dst_node
    .clone();
  for e in ports.edges.iter_mut().filter(|e| e.dst_node == mul) {
    e.dst_port = 1 - e.dst_port;
  }
  ports
    .nodes
    .iter_mut()
    .find(|n| n.id == mul)
    .expect("mul")
    .inputs
    .swap(0, 1);
  compare(&ports, 1);
}

#[test]
fn cli_diff_identical_and_drifted_graphs() {
  let root = temp_test_dir("diff_subcommand");
  let left_path = root.join("left.json");
  let right_path = root.join("right.json");

  let left_ir = serde_json::json!({
    "schema_version": 1,
    "model": {
      "model_id": "test/model-v1",
      "model_type": "qwen2",
      "component": "text",
      "dtype": "bfloat16",
      "max_position_embeddings": 32768
    },
    "trace": {
      "mode": "decode",
      "granularity": "module",
      "batch_size": 1,
      "seq_len": 1,
      "cache_len": 16,
      "fold_layers": true,
      "export_strategy": "export_non_strict",
      "warnings": []
    },
    "layer_folding": {
      "folded": true,
      "original_num_layers": 2,
      "traced_num_layers": 1,
      "mappings": [
        {
          "traced_layer_idx": 0,
          "archetype": "full_attention",
          "original_layer_indices": [0, 1],
          "repeat_count": 2
        }
      ]
    },
    "summary": {
      "num_nodes": 3,
      "num_ops": 1,
      "num_edges": 2,
      "traced_param_count": 16,
      "traced_param_bytes": 32,
      "full_param_count": 32,
      "full_param_bytes": 64,
      "active_param_count_excl_embedding": 32,
      "active_param_count_incl_embedding": 32,
      "param_breakdown": {
        "embedding": 0,
        "attention_or_ssm": 0,
        "dense_ffn": 32,
        "moe_routed": 0,
        "moe_shared": 0,
        "router": 0,
        "norm": 0,
        "output_head": 0,
        "other": 0
      },
      "kv_cache": {
        "cache_kind": "standard_kv",
        "total_elems_per_token": 256,
        "total_bytes_per_token": 512,
        "per_layer_elems_per_token": [128, 128],
        "fixed_state_bytes": 0
      },
      "traced_flops": 128,
      "full_flops": 256,
      "traced_activation_bytes": 32,
      "full_activation_bytes": 64,
      "op_counts": {"nn.Linear": 1}
    },
    "inputs": [{"name": "x", "shape": [1, 1, 4], "dtype": "bfloat16"}],
    "outputs": [{"name": "y", "shape": [1, 1, 4], "dtype": "bfloat16"}],
    "weights": [
      {"id": "w_0", "fqn": "layers.0.proj.weight", "kind": "param", "shape": [4, 4], "dtype": "bfloat16", "numel": 16, "bytes": 32}
    ],
    "nodes": [
      {"id": "input_0", "kind": "input", "op": "Placeholder", "label": "x", "outputs": [{"name": "x", "shape": [1, 1, 4], "dtype": "bfloat16"}]},
      {
        "id": "op_0", "kind": "op", "op": "nn.Linear", "label": "proj", "flops": 128, "activation_bytes": 32, "repeat_count": 2,
        "inputs": [
          {"name": "x", "shape": [1, 1, 4], "dtype": "bfloat16", "source_node_id": "input_0", "source_output_index": 0},
          {"name": "layers.0.proj.weight", "shape": [4, 4], "dtype": "bfloat16", "role": "weight", "weight_id": "w_0"}
        ],
        "outputs": [{"name": "y", "shape": [1, 1, 4], "dtype": "bfloat16"}]
      },
      {"id": "output_0", "kind": "output", "op": "Output", "label": "y", "inputs": [{"name": "y", "shape": [1, 1, 4], "dtype": "bfloat16", "source_node_id": "op_0", "source_output_index": 0}], "outputs": [{"name": "y", "shape": [1, 1, 4], "dtype": "bfloat16"}]}
    ],
    "edges": [
      {"src_node": "input_0", "src_port": 0, "dst_node": "op_0", "dst_port": 0, "shape": [1, 1, 4], "dtype": "bfloat16"},
      {"src_node": "op_0", "src_port": 0, "dst_node": "output_0", "dst_port": 0, "shape": [1, 1, 4], "dtype": "bfloat16"}
    ],
    "enrichment": {
      "repo_kind": "transformers",
      "source": "test/model-v1",
      "safetensors": {
        "sharded": false, "num_shards": 1, "parsed_shards": 1, "all_shards_parsed": true,
        "total_tensors": 1, "total_params": 16, "total_bytes": 32,
        "dtype_breakdown": [{"dtype": "bfloat16", "tensor_count": 1, "param_count": 16, "bytes": 32}],
        "matched_traced_weights": 1, "missing_traced_weights": []
      }
    }
  });
  std::fs::write(
    &left_path,
    serde_json::to_vec_pretty(&left_ir).expect("serialize left"),
  )
  .expect("write left");

  // 1. Identical files with --fail-on-drift exit 0 in pure Rust (bogus --venv proves zero Python).
  let same = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_diff_pure_rust",
      "diff",
      left_path.to_str().expect("left"),
      left_path.to_str().expect("left"),
      "--json",
      "--compact",
      "--fail-on-drift",
    ])
    .output()
    .expect("run identical diff");
  assert!(
    same.status.success(),
    "identical diff failed: {}",
    String::from_utf8_lossy(&same.stderr)
  );
  let same_json: serde_json::Value =
    serde_json::from_slice(&same.stdout).expect("parse identical diff");
  assert_eq!(same_json["identical"], true);
  assert!(
    same_json["op_changes"]
      .as_array()
      .is_some_and(Vec::is_empty)
  );

  // 2. Drifted graph (extra op, changed params/FLOPs/KV/FP8 dtype) reports exact deltas & exits 1 under --fail-on-drift.
  let mut right_ir = left_ir;
  right_ir["model"]["model_id"] = serde_json::json!("test/model-v2");
  right_ir["model"]["max_position_embeddings"] = serde_json::json!(131072);
  right_ir["summary"]["num_nodes"] = serde_json::json!(4);
  right_ir["summary"]["num_ops"] = serde_json::json!(2);
  right_ir["summary"]["num_edges"] = serde_json::json!(3);
  right_ir["summary"]["full_param_count"] = serde_json::json!(64);
  right_ir["summary"]["full_param_bytes"] = serde_json::json!(128);
  right_ir["summary"]["active_param_count_excl_embedding"] = serde_json::json!(64);
  right_ir["summary"]["active_param_count_incl_embedding"] = serde_json::json!(64);
  right_ir["summary"]["param_breakdown"]["dense_ffn"] = serde_json::json!(64);
  right_ir["summary"]["kv_cache"]["total_elems_per_token"] = serde_json::json!(512);
  right_ir["summary"]["kv_cache"]["total_bytes_per_token"] = serde_json::json!(1024);
  right_ir["summary"]["kv_cache"]["per_layer_elems_per_token"] = serde_json::json!([256, 256]);
  right_ir["summary"]["traced_flops"] = serde_json::json!(256);
  right_ir["summary"]["full_flops"] = serde_json::json!(512);
  right_ir["summary"]["traced_activation_bytes"] = serde_json::json!(64);
  right_ir["summary"]["full_activation_bytes"] = serde_json::json!(128);
  right_ir["summary"]["op_counts"] = serde_json::json!({"nn.Linear": 1, "aten.silu.default": 1});
  right_ir["nodes"] = serde_json::json!([
    {"id": "input_0", "kind": "input", "op": "Placeholder", "label": "x", "outputs": [{"name": "x", "shape": [1, 1, 4], "dtype": "bfloat16"}]},
    {
      "id": "op_0", "kind": "op", "op": "nn.Linear", "label": "proj", "flops": 256, "activation_bytes": 32, "repeat_count": 2,
      "inputs": [
        {"name": "x", "shape": [1, 1, 4], "dtype": "bfloat16", "source_node_id": "input_0", "source_output_index": 0},
        {"name": "layers.0.proj.weight", "shape": [4, 4], "dtype": "bfloat16", "role": "weight", "weight_id": "w_0"}
      ],
      "outputs": [{"name": "h", "shape": [1, 1, 4], "dtype": "bfloat16"}]
    },
    {
      "id": "op_1", "kind": "op", "op": "aten.silu.default", "label": "silu", "flops": 0, "activation_bytes": 32, "repeat_count": 2,
      "inputs": [{"name": "h", "shape": [1, 1, 4], "dtype": "bfloat16", "source_node_id": "op_0", "source_output_index": 0}],
      "outputs": [{"name": "y", "shape": [1, 1, 4], "dtype": "bfloat16"}]
    },
    {"id": "output_0", "kind": "output", "op": "Output", "label": "y", "inputs": [{"name": "y", "shape": [1, 1, 4], "dtype": "bfloat16", "source_node_id": "op_1", "source_output_index": 0}], "outputs": [{"name": "y", "shape": [1, 1, 4], "dtype": "bfloat16"}]}
  ]);
  right_ir["edges"] = serde_json::json!([
    {"src_node": "input_0", "src_port": 0, "dst_node": "op_0", "dst_port": 0, "shape": [1, 1, 4], "dtype": "bfloat16"},
    {"src_node": "op_0", "src_port": 0, "dst_node": "op_1", "dst_port": 0, "shape": [1, 1, 4], "dtype": "bfloat16"},
    {"src_node": "op_1", "src_port": 0, "dst_node": "output_0", "dst_port": 0, "shape": [1, 1, 4], "dtype": "bfloat16"}
  ]);
  right_ir["enrichment"]["safetensors"]["total_bytes"] = serde_json::json!(16);
  right_ir["enrichment"]["safetensors"]["dtype_breakdown"] = serde_json::json!([{"dtype": "float8_e4m3fn", "tensor_count": 1, "param_count": 16, "bytes": 16}]);
  std::fs::write(
    &right_path,
    serde_json::to_vec_pretty(&right_ir).expect("serialize right"),
  )
  .expect("write right");

  let drifted = isolated_cli_cmd()
    .args([
      "diff",
      left_path.to_str().expect("left"),
      right_path.to_str().expect("right"),
      "--json",
      "--fail-on-drift",
    ])
    .output()
    .expect("run drifted diff");
  assert_eq!(drifted.status.code(), Some(1));
  let diff_json: serde_json::Value =
    serde_json::from_slice(&drifted.stdout).expect("parse drifted diff");
  assert_eq!(diff_json["identical"], false);
  assert!(
    diff_json["metadata_changes"]
      .as_array()
      .is_some_and(|arr| arr.iter().any(|c| c["field"] == "max_position_embeddings"))
  );
  assert!(
    diff_json["param_breakdown_changes"]
      .as_array()
      .is_some_and(|arr| arr
        .iter()
        .any(|c| c["metric"] == "dense_ffn" && c["delta"] == 32))
  );
  assert!(diff_json["op_changes"].as_array().is_some_and(|arr| {
    arr
      .iter()
      .any(|c| c["op"] == "aten.silu.default" && c["status"] == "added")
  }));
  assert!(
    diff_json["kv_cache_changes"]
      .as_array()
      .is_some_and(|arr| !arr.is_empty())
  );
  assert!(
    diff_json["safetensors_dtype_changes"]
      .as_array()
      .is_some_and(|arr| arr.iter().any(|c| c["dtype"] == "float8_e4m3fn"))
  );

  // 3. Human mode without --fail-on-drift exits 0 and prints readable sections.
  let human = isolated_cli_cmd()
    .args([
      "diff",
      left_path.to_str().expect("left"),
      right_path.to_str().expect("right"),
    ])
    .output()
    .expect("run human diff");
  assert!(human.status.success());
  let human_out = String::from_utf8_lossy(&human.stdout);
  assert!(human_out.contains("DRIFT DETECTED"), "got:\n{human_out}");
  assert!(human_out.contains("aten.silu.default"), "got:\n{human_out}");
  assert!(human_out.contains("dense_ffn"), "got:\n{human_out}");

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_probe_json_and_human_reports() {
  let root = temp_test_dir("probe_subcommand");
  let tf_dir = root.join("tf_repo");
  let gguf_dir = root.join("gguf_repo");
  let sf_dir = root.join("sf_only");
  std::fs::create_dir_all(&tf_dir).expect("create tf dir");
  std::fs::create_dir_all(&gguf_dir).expect("create gguf dir");
  std::fs::create_dir_all(&sf_dir).expect("create sf dir");

  std::fs::write(
    tf_dir.join("config.json"),
    r#"{
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 512,
      "max_position_embeddings": 32768,
      "torch_dtype": "bfloat16",
      "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}
    }"#,
  )
  .expect("write config.json");
  std::fs::write(
    tf_dir.join("tokenizer_config.json"),
    r#"{"tokenizer_class": "Qwen2TokenizerFast", "model_max_length": 32768}"#,
  )
  .expect("write tokenizer_config.json");
  std::fs::write(
    tf_dir.join("generation_config.json"),
    r#"{"do_sample": true, "temperature": 0.6, "eos_token_id": [151645]}"#,
  )
  .expect("write generation_config.json");
  let header = br#"{"__metadata__":{"format":"pt"},"model.embed_tokens.weight":{"dtype":"BF16","shape":[512,128],"data_offsets":[0,131072]}}"#;
  let mut sf_bytes = Vec::with_capacity(8 + header.len());
  sf_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
  sf_bytes.extend_from_slice(header);
  std::fs::write(tf_dir.join("model.safetensors"), &sf_bytes).expect("write sf");
  std::fs::write(sf_dir.join("weights.safetensors"), &sf_bytes).expect("write standalone sf");
  std::fs::write(gguf_dir.join("tiny-q4.gguf"), b"GGUF").expect("write gguf");

  // 1. JSON mode deserializes strictly into RepoProbeReport.
  let out = isolated_cli_cmd()
    .args(["probe", tf_dir.to_str().expect("tf"), "--json", "--compact"])
    .output()
    .expect("run probe json");
  assert!(
    out.status.success(),
    "probe json failed: {}",
    String::from_utf8_lossy(&out.stderr)
  );
  let rep: llm_dag_tracer_rs::RepoProbeReport =
    serde_json::from_slice(&out.stdout).expect("strict RepoProbeReport parse");
  assert_eq!(rep.hub, "local");
  assert_eq!(rep.repo_kind, RepoKind::Transformers);
  assert_eq!(rep.traceable_components, vec!["auto".to_owned()]);
  let cfg = rep.config_summary.expect("config_summary");
  assert_eq!(cfg.model_type.as_deref(), Some("qwen2"));
  assert_eq!(cfg.max_position_embeddings, Some(32768));
  assert_eq!(
    cfg.quantization.as_ref().map(|q| q.quant_method.as_str()),
    Some("fp8")
  );
  assert_eq!(rep.safetensors.len(), 1);
  assert_eq!(rep.safetensors[0].total_bytes, 131072);

  // 2. Human mode renders concise readable summary.
  let human = isolated_cli_cmd()
    .args(["probe", tf_dir.to_str().expect("tf")])
    .output()
    .expect("run probe human");
  assert!(human.status.success());
  let human_out = String::from_utf8_lossy(&human.stdout);
  assert!(human_out.contains("[probe]"), "got:\n{human_out}");
  assert!(human_out.contains("  quant : fp8"), "got:\n{human_out}");
  assert!(human_out.contains("  ckpt  : root:"), "got:\n{human_out}");
  assert!(
    human_out.contains("  tok   : Qwen2TokenizerFast"),
    "got:\n{human_out}"
  );
  assert!(
    human_out.contains("  gen   : sample=true"),
    "got:\n{human_out}"
  );

  // 3. GGUF & standalone .safetensors directories succeed with exit 0 (non-fatal).
  let gguf_out = isolated_cli_cmd()
    .args(["probe", gguf_dir.to_str().expect("gguf"), "--json"])
    .output()
    .expect("run probe gguf");
  assert!(gguf_out.status.success());
  let gguf_rep: llm_dag_tracer_rs::RepoProbeReport =
    serde_json::from_slice(&gguf_out.stdout).expect("parse gguf probe");
  assert_eq!(gguf_rep.repo_kind, RepoKind::Gguf);
  assert_eq!(gguf_rep.gguf_files, vec!["tiny-q4.gguf".to_owned()]);

  let sf_out = isolated_cli_cmd()
    .args(["probe", sf_dir.to_str().expect("sf"), "--json"])
    .output()
    .expect("run probe sf");
  assert!(sf_out.status.success());
  let sf_rep: llm_dag_tracer_rs::RepoProbeReport =
    serde_json::from_slice(&sf_out.stdout).expect("parse sf probe");
  assert_eq!(sf_rep.repo_kind, RepoKind::Unknown);
  assert_eq!(sf_rep.safetensors.len(), 1);
  assert_eq!(sf_rep.safetensors[0].total_bytes, 131072);

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_inspect_terminal_views_and_multi_file_human() {
  let root = temp_test_dir("inspect_views");
  let ir1_path = root.join("ir1.json");
  let ir2_path = root.join("ir2.json");

  let ir1 = serde_json::json!({
    "schema_version": 1,
    "model": {
      "model_id": "test/inspect-views",
      "model_type": "qwen2",
      "component": "text",
      "dtype": "bfloat16"
    },
    "trace": {
      "mode": "prefill",
      "granularity": "module",
      "batch_size": 1,
      "seq_len": 4,
      "cache_len": 0,
      "fold_layers": true,
      "export_strategy": "export_non_strict",
      "warnings": []
    },
    "layer_folding": {
      "folded": true,
      "original_num_layers": 2,
      "traced_num_layers": 1,
      "mappings": [
        {
          "traced_layer_idx": 0,
          "archetype": "full_attention",
          "original_layer_indices": [0, 1],
          "repeat_count": 2
        }
      ]
    },
    "summary": {
      "num_nodes": 4,
      "num_ops": 2,
      "num_edges": 3,
      "traced_param_count": 48,
      "traced_param_bytes": 96,
      "full_param_count": 80,
      "full_param_bytes": 160,
      "param_breakdown": {
        "embedding": 16,
        "attention_or_ssm": 32,
        "dense_ffn": 32,
        "moe_routed": 0,
        "moe_shared": 0,
        "router": 0,
        "norm": 0,
        "output_head": 0,
        "other": 0
      },
      "traced_flops": 300,
      "full_flops": 600,
      "traced_activation_bytes": 64,
      "full_activation_bytes": 128,
      "op_counts": {"nn.Linear": 1, "aten.silu.default": 1}
    },
    "inputs": [{"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16"}],
    "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}],
    "weights": [
      {"id": "w_0", "fqn": "model.embed_tokens.weight", "kind": "param", "shape": [4, 4], "dtype": "bfloat16", "numel": 16, "bytes": 32, "checkpoint_dtype": "bfloat16", "checkpoint_status": "matched"},
      {"id": "w_1", "fqn": "model.layers.0.mlp.experts.gate_up_proj", "kind": "param", "shape": [4, 4], "dtype": "bfloat16", "numel": 16, "bytes": 32, "checkpoint_dtype": "float8_e4m3fn", "checkpoint_status": "fused_or_packed"},
      {"id": "w_2", "fqn": "lm_head.weight", "kind": "param", "shape": [4, 4], "dtype": "bfloat16", "numel": 16, "bytes": 32, "checkpoint_status": "tied"},
      {"id": "w_3", "fqn": "model.missing_proj.weight", "kind": "param", "shape": [4, 4], "dtype": "bfloat16", "numel": 16, "bytes": 32, "checkpoint_status": "missing"}
    ],
    "nodes": [
      {"id": "input_0", "kind": "input", "op": "Placeholder", "label": "x", "outputs": [{"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16"}]},
      {
        "id": "op_0", "kind": "op", "op": "nn.Linear", "label": "q_proj", "namespace": "model/layers.0/self_attn",
        "source_file": "transformers/models/qwen2/modeling_qwen2.py", "source_line": 42,
        "flops": 300, "activation_bytes": 32, "repeat_count": 2,
        "inputs": [
          {"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16", "source_node_id": "input_0", "source_output_index": 0},
          {"name": "model.embed_tokens.weight", "shape": [4, 4], "dtype": "bfloat16", "role": "weight", "weight_id": "w_0"}
        ],
        "outputs": [{"name": "h", "shape": [1, 4, 4], "dtype": "bfloat16"}]
      },
      {
        "id": "op_1", "kind": "op", "op": "aten.silu.default", "label": "act_fn", "namespace": "model/layers.0/mlp",
        "flops": 0, "activation_bytes": 32, "repeat_count": 2,
        "inputs": [{"name": "h", "shape": [1, 4, 4], "dtype": "bfloat16", "source_node_id": "op_0", "source_output_index": 0}],
        "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}]
      },
      {"id": "output_0", "kind": "output", "op": "Output", "label": "y", "inputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16", "source_node_id": "op_1", "source_output_index": 0}], "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}]}
    ],
    "edges": [
      {"src_node": "input_0", "src_port": 0, "dst_node": "op_0", "dst_port": 0, "shape": [1, 4, 4], "dtype": "bfloat16"},
      {"src_node": "op_0", "src_port": 0, "dst_node": "op_1", "dst_port": 0, "shape": [1, 4, 4], "dtype": "bfloat16"},
      {"src_node": "op_1", "src_port": 0, "dst_node": "output_0", "dst_port": 0, "shape": [1, 4, 4], "dtype": "bfloat16"}
    ]
  });
  let mut ir2 = ir1.clone();
  ir2["trace"]["mode"] = serde_json::json!("decode");
  std::fs::write(&ir1_path, serde_json::to_vec_pretty(&ir1).expect("ser ir1")).expect("write ir1");
  std::fs::write(&ir2_path, serde_json::to_vec_pretty(&ir2).expect("ser ir2")).expect("write ir2");

  // 1. All 4 terminal detail tables render cleanly in pure Rust (bogus --venv proves zero Python).
  let views = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_inspect_views",
      "inspect",
      ir1_path.to_str().expect("ir1"),
      "--breakdown",
      "--ops",
      "--top-flops",
      "--weights",
      "missing",
      "--limit",
      "10",
    ])
    .output()
    .expect("run inspect views");
  assert!(
    views.status.success(),
    "inspect views failed: {}",
    String::from_utf8_lossy(&views.stderr)
  );
  let out = String::from_utf8_lossy(&views.stdout);
  assert!(out.contains("param_breakdown"), "got:\n{out}");
  assert!(out.contains("attention_or_ssm"), "got:\n{out}");
  assert!(out.contains("op_counts"), "got:\n{out}");
  assert!(out.contains("aten.silu.default"), "got:\n{out}");
  assert!(out.contains("top_flops"), "got:\n{out}");
  assert!(out.contains("q_proj"), "got:\n{out}");
  assert!(out.contains("model.missing_proj.weight"), "got:\n{out}");
  assert!(
    !out.contains("model.embed_tokens.weight"),
    "missing filter leaked matched weight:\n{out}"
  );

  // 2. --weights packed and --weights tied filter accurately.
  let packed = isolated_cli_cmd()
    .args([
      "inspect",
      ir1_path.to_str().expect("ir1"),
      "--weights",
      "packed",
    ])
    .output()
    .expect("run inspect packed");
  assert!(packed.status.success());
  let packed_out = String::from_utf8_lossy(&packed.stdout);
  assert!(
    packed_out.contains("experts.gate_up_proj"),
    "got:\n{packed_out}"
  );
  assert!(!packed_out.contains("lm_head.weight"), "got:\n{packed_out}");

  let tied = isolated_cli_cmd()
    .args([
      "inspect",
      ir1_path.to_str().expect("ir1"),
      "--weights",
      "tied",
    ])
    .output()
    .expect("run inspect tied");
  assert!(tied.status.success());
  let tied_out = String::from_utf8_lossy(&tied.stdout);
  assert!(tied_out.contains("lm_head.weight"), "got:\n{tied_out}");
  assert!(
    !tied_out.contains("experts.gate_up_proj"),
    "got:\n{tied_out}"
  );

  // 3. Multi-file human mode renders both summaries cleanly.
  let multi_human = isolated_cli_cmd()
    .args([
      "inspect",
      ir1_path.to_str().expect("ir1"),
      ir2_path.to_str().expect("ir2"),
    ])
    .output()
    .expect("run multi human inspect");
  assert!(multi_human.status.success());
  let mh_out = String::from_utf8_lossy(&multi_human.stdout);
  assert!(mh_out.contains("[prefill/module]"), "got:\n{mh_out}");
  assert!(mh_out.contains("[decode/module]"), "got:\n{mh_out}");

  let _ = std::fs::remove_dir_all(&root);
}

fn synthetic_valid_graph_ir(
  model_id: &str,
  component: &str,
  mode: &str,
  flops: u64,
  missing_weights: &[&str],
) -> serde_json::Value {
  serde_json::json!({
    "schema_version": 1,
    "model": {
      "model_id": model_id,
      "model_type": "qwen2",
      "component": component,
      "dtype": "bfloat16"
    },
    "trace": {
      "mode": mode,
      "granularity": "module",
      "batch_size": 1,
      "seq_len": 4,
      "cache_len": if mode == "decode" { 16 } else { 0 },
      "fold_layers": true,
      "export_strategy": "export_non_strict",
      "warnings": []
    },
    "layer_folding": {
      "folded": true,
      "original_num_layers": 2,
      "traced_num_layers": 1,
      "mappings": [
        {
          "traced_layer_idx": 0,
          "archetype": "full_attention",
          "original_layer_indices": [0, 1],
          "repeat_count": 2
        }
      ]
    },
    "summary": {
      "num_nodes": 3,
      "num_ops": 1,
      "num_edges": 2,
      "traced_param_count": 16,
      "traced_param_bytes": 32,
      "full_param_count": 32,
      "full_param_bytes": 64,
      "traced_flops": flops,
      "full_flops": flops * 2,
      "traced_activation_bytes": 32,
      "full_activation_bytes": 64,
      "op_counts": {"nn.Linear": 1}
    },
    "inputs": [{"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16"}],
    "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}],
    "weights": [
      {
        "id": "w_0",
        "fqn": "model.layers.0.proj.weight",
        "kind": "param",
        "shape": [4, 4],
        "dtype": "bfloat16",
        "numel": 16,
        "bytes": 32,
        "checkpoint_dtype": "BF16",
        "checkpoint_status": if missing_weights.is_empty() { "matched" } else { "missing" }
      }
    ],
    "nodes": [
      {"id": "input_0", "kind": "input", "op": "Placeholder", "label": "x", "outputs": [{"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16"}]},
      {
        "id": "op_0", "kind": "op", "op": "nn.Linear", "label": "proj", "namespace": "model/layers.0",
        "flops": flops, "activation_bytes": 32, "repeat_count": 2,
        "inputs": [
          {"name": "x", "shape": [1, 4, 4], "dtype": "bfloat16", "source_node_id": "input_0", "source_output_index": 0},
          {"name": "model.layers.0.proj.weight", "shape": [4, 4], "dtype": "bfloat16", "role": "weight", "weight_id": "w_0"}
        ],
        "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}]
      },
      {"id": "output_0", "kind": "output", "op": "Output", "label": "y", "inputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16", "source_node_id": "op_0", "source_output_index": 0}], "outputs": [{"name": "y", "shape": [1, 4, 4], "dtype": "bfloat16"}]}
    ],
    "edges": [
      {"src_node": "input_0", "src_port": 0, "dst_node": "op_0", "dst_port": 0, "shape": [1, 4, 4], "dtype": "bfloat16"},
      {"src_node": "op_0", "src_port": 0, "dst_node": "output_0", "dst_port": 0, "shape": [1, 4, 4], "dtype": "bfloat16"}
    ],
    "enrichment": {
      "repo_kind": "transformers",
      "source": model_id,
      "safetensors": {
        "sharded": false,
        "num_shards": 1,
        "parsed_shards": 1,
        "all_shards_parsed": true,
        "total_tensors": 1,
        "total_params": 16,
        "total_bytes": 32,
        "dtype_breakdown": [{"dtype": "BF16", "tensor_count": 1, "param_count": 16, "bytes": 32}],
        "matched_traced_weights": if missing_weights.is_empty() { 1 } else { 0 },
        "fused_or_packed_traced_weights": 0,
        "tied_traced_weights": 0,
        "missing_traced_weights": missing_weights
      }
    }
  })
}

#[test]
fn cli_full_weight_gate_requires_original_shapes_and_complete_headers() {
  use serde_json::json;

  let path = temp_test_dir("weight_gate").join("graph_ir.json");
  let check = |ir: &serde_json::Value, status: &str| {
    std::fs::write(&path, serde_json::to_vec(ir).expect("json")).expect("write");
    let output = isolated_cli_cmd()
      .arg("validate")
      .arg(&path)
      .args(["--require-full-weights", "--json"])
      .output()
      .expect("validate");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("report");
    assert_eq!(report["weight_coverage"], status, "{report}");
    assert_eq!(output.status.code(), Some(i32::from(status != "complete")));
  };
  let mut ir = synthetic_valid_graph_ir("demo/m", "text", "prefill", 128, &[]);
  check(&ir, "legacy");
  let sf = &mut ir["enrichment"]["safetensors"];
  sf["total_params"] = json!(32);
  sf["total_tensors"] = json!(2);
  sf["total_bytes"] = json!(64);
  sf["dtype_breakdown"] = json!([{"dtype":"BF16","tensor_count":2,"param_count":32,"bytes":64}]);
  sf["coverage"] = json!({
    "expected":2, "verified":2, "verified_params":32, "index_only":0,
    "unverified_layout":0, "missing":[], "shape_mismatches":[]
  });
  ir["weights"][0]["checkpoint_shape"] = json!([4, 4]);
  check(&ir, "complete");
  ir["enrichment"]["safetensors"]["all_shards_parsed"] = json!(false);
  check(&ir, "incomplete_shards");
  let c = &mut ir["enrichment"]["safetensors"]["coverage"];
  c["verified"] = json!(1);
  c["verified_params"] = json!(16);
  c["index_only"] = json!(1);
  check(&ir, "index_only");
  let c = &mut ir["enrichment"]["safetensors"]["coverage"];
  c["index_only"] = json!(0);
  c["missing"] = json!(["model.layers.1.proj.weight"]);
  check(&ir, "missing");
  ir["enrichment"] = json!(null);
  check(&ir, "absent");
}

#[test]
fn cli_diff_directories_and_error_cases() {
  let root = temp_test_dir("dir_diff");
  let left_dir = root.join("left");
  let right_dir = root.join("right");
  let empty_dir = root.join("empty");
  let dup_dir = root.join("dup");
  for d in [&left_dir, &right_dir, &empty_dir, &dup_dir] {
    std::fs::create_dir_all(d).expect("mkdir");
  }

  let prefill = synthetic_valid_graph_ir("demo/m", "text", "prefill", 128, &[]);
  let decode = synthetic_valid_graph_ir("demo/m", "text", "decode", 64, &[]);
  std::fs::write(
    left_dir.join("graph_ir_prefill.json"),
    serde_json::to_vec(&prefill).expect("ser"),
  )
  .expect("write left prefill");
  std::fs::write(
    left_dir.join("graph_ir_decode.json"),
    serde_json::to_vec(&decode).expect("ser"),
  )
  .expect("write left decode");
  // Non-IR companion files must be ignored by directory scan.
  std::fs::write(left_dir.join("model_explorer.json"), r#"{"graphs":[]}"#).expect("write noise");
  std::fs::write(left_dir.join("node_data_flops.json"), r#"{"results":{}}"#).expect("write noise");

  std::fs::write(
    right_dir.join("graph_ir_text_prefill.json"),
    serde_json::to_vec(&prefill).expect("ser"),
  )
  .expect("write right prefill");
  std::fs::write(
    right_dir.join("graph_ir_text_decode.json"),
    serde_json::to_vec(&decode).expect("ser"),
  )
  .expect("write right decode");
  std::fs::write(right_dir.join("model_explorer.json"), r#"{"graphs":[]}"#).expect("write noise");

  // 1. Identical directories (even with different filenames) pair by {component}:{mode} in pure Rust.
  let same = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_diff",
      "diff",
      left_dir.to_str().expect("left"),
      right_dir.to_str().expect("right"),
      "--json",
      "--fail-on-drift",
    ])
    .output()
    .expect("run identical dir diff");
  assert!(
    same.status.success(),
    "identical dir diff failed: {}",
    String::from_utf8_lossy(&same.stderr)
  );
  let same_rep: llm_dag_tracer_rs::DirectoryDiffReport =
    serde_json::from_slice(&same.stdout).expect("parse DirectoryDiffReport");
  assert!(same_rep.identical);
  assert_eq!(same_rep.matched_count, 2);
  assert_eq!(same_rep.drifted_count, 0);
  assert!(same_rep.left_only.is_empty());
  assert!(same_rep.right_only.is_empty());

  // 2. Drift decode + add left_only (vision:prefill) & right_only (audio:prefill).
  let decode_v2 = synthetic_valid_graph_ir("demo/m-v2", "text", "decode", 96, &[]);
  let vision = synthetic_valid_graph_ir("demo/m", "vision", "prefill", 256, &[]);
  let audio = synthetic_valid_graph_ir("demo/m-v2", "audio", "prefill", 160, &[]);
  std::fs::write(
    right_dir.join("graph_ir_text_decode.json"),
    serde_json::to_vec(&decode_v2).expect("ser"),
  )
  .expect("write drifted decode");
  std::fs::write(
    left_dir.join("graph_ir_vision.json"),
    serde_json::to_vec(&vision).expect("ser"),
  )
  .expect("write vision");
  std::fs::write(
    right_dir.join("graph_ir_audio.json"),
    serde_json::to_vec(&audio).expect("ser"),
  )
  .expect("write audio");

  let drifted = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_diff",
      "diff",
      left_dir.to_str().expect("left"),
      right_dir.to_str().expect("right"),
      "--json",
      "--compact",
      "--fail-on-drift",
    ])
    .output()
    .expect("run drifted dir diff");
  assert_eq!(drifted.status.code(), Some(1));
  let dr: llm_dag_tracer_rs::DirectoryDiffReport =
    serde_json::from_slice(&drifted.stdout).expect("parse drifted DirectoryDiffReport");
  assert!(!dr.identical);
  assert_eq!(dr.matched_count, 2);
  assert_eq!(dr.drifted_count, 1);
  assert_eq!(dr.left_only.len(), 1);
  assert_eq!(dr.left_only[0].key, "vision:prefill");
  assert_eq!(dr.right_only.len(), 1);
  assert_eq!(dr.right_only[0].key, "audio:prefill");

  // 3. Human output exits 0 without --fail-on-drift and prints clear sections.
  let human = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_diff",
      "diff",
      left_dir.to_str().expect("left"),
      right_dir.to_str().expect("right"),
    ])
    .output()
    .expect("run human dir diff");
  assert!(human.status.success());
  let hs = String::from_utf8_lossy(&human.stdout);
  assert!(hs.contains("DRIFT DETECTED"), "got:\n{hs}");
  assert!(hs.contains("vision:prefill"), "got:\n{hs}");
  assert!(hs.contains("audio:prefill"), "got:\n{hs}");
  assert!(hs.contains("=== [text:decode] ==="), "got:\n{hs}");
  assert!(hs.contains("identical : text:prefill"), "got:\n{hs}");

  // 4. Mixed file-vs-directory -> exit code 2 (Usage).
  let mixed = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_diff",
      "diff",
      left_dir.to_str().expect("left"),
      right_dir
        .join("graph_ir_text_prefill.json")
        .to_str()
        .expect("file"),
    ])
    .output()
    .expect("run mixed diff");
  assert_eq!(mixed.status.code(), Some(2));
  assert!(
    String::from_utf8_lossy(&mixed.stderr).contains("cannot diff a directory against a file")
  );

  // 5. Empty directory -> exit code 1.
  let empty = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_diff",
      "diff",
      empty_dir.to_str().expect("empty"),
      right_dir.to_str().expect("right"),
    ])
    .output()
    .expect("run empty dir diff");
  assert_eq!(empty.status.code(), Some(1));
  assert!(String::from_utf8_lossy(&empty.stderr).contains("no graph_ir*.json files found"));

  // 6. Duplicate {component}:{mode} in one directory -> explicit error exit code 1.
  std::fs::write(
    dup_dir.join("graph_ir_a.json"),
    serde_json::to_vec(&prefill).expect("ser"),
  )
  .expect("write dup a");
  std::fs::write(
    dup_dir.join("graph_ir_b.json"),
    serde_json::to_vec(&prefill).expect("ser"),
  )
  .expect("write dup b");
  let dup = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_diff",
      "diff",
      dup_dir.to_str().expect("dup"),
      right_dir.to_str().expect("right"),
    ])
    .output()
    .expect("run dup dir diff");
  assert_eq!(dup.status.code(), Some(1));
  assert!(String::from_utf8_lossy(&dup.stderr).contains("duplicate graph key 'text:prefill'"));

  let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_validate_and_inspect_expand_directories() {
  let root = temp_test_dir("dir_expand");
  let out_dir = root.join("bundle");
  let empty_dir = root.join("empty");
  std::fs::create_dir_all(&out_dir).expect("mkdir out");
  std::fs::create_dir_all(&empty_dir).expect("mkdir empty");

  let prefill = synthetic_valid_graph_ir("demo/bundle", "text", "prefill", 128, &[]);
  let decode = synthetic_valid_graph_ir("demo/bundle", "text", "decode", 64, &[]);
  std::fs::write(
    out_dir.join("graph_ir_prefill.json"),
    serde_json::to_vec(&prefill).expect("ser"),
  )
  .expect("write prefill");
  std::fs::write(
    out_dir.join("graph_ir_decode.json"),
    serde_json::to_vec(&decode).expect("ser"),
  )
  .expect("write decode");
  std::fs::write(out_dir.join("model_explorer.json"), r#"{"graphs":[]}"#).expect("write me");

  // 1. validate expands directory into sorted graph_ir*.json files in pure Rust.
  let val = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_expand",
      "validate",
      out_dir.to_str().expect("out"),
      "--strict-static",
      "--strict-export",
      "--strict-weights",
      "--strict-warnings",
      "--json",
    ])
    .output()
    .expect("run validate dir");
  assert!(
    val.status.success(),
    "validate dir failed: {}",
    String::from_utf8_lossy(&val.stderr)
  );
  let val_arr: Vec<serde_json::Value> =
    serde_json::from_slice(&val.stdout).expect("parse validate array");
  assert_eq!(val_arr.len(), 2);
  assert!(val_arr.iter().all(|r| r["valid"] == true));

  // 2. inspect --atlas-summary on a directory emits valid AtlasSummary across all graphs.
  let atlas = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_expand",
      "inspect",
      out_dir.to_str().expect("out"),
      "--atlas-summary",
      "--compact",
    ])
    .output()
    .expect("run inspect dir atlas");
  assert!(
    atlas.status.success(),
    "inspect dir atlas failed: {}",
    String::from_utf8_lossy(&atlas.stderr)
  );
  let summary: llm_dag_tracer_rs::AtlasSummary =
    serde_json::from_slice(&atlas.stdout).expect("parse AtlasSummary");
  assert_eq!(summary.graphs.len(), 2);

  // 3. inspect human & --json on directory cover both graphs.
  let insp_json = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_expand",
      "inspect",
      out_dir.to_str().expect("out"),
      "--json",
    ])
    .output()
    .expect("run inspect dir json");
  assert!(insp_json.status.success());
  let briefs: Vec<serde_json::Value> =
    serde_json::from_slice(&insp_json.stdout).expect("parse inspect array");
  assert_eq!(briefs.len(), 2);

  // 4. Reverse validation: missing weight in one graph causes validate <dir> --strict-weights to fail.
  let broken_decode = synthetic_valid_graph_ir(
    "demo/bundle",
    "text",
    "decode",
    64,
    &["model.layers.0.proj.weight"],
  );
  std::fs::write(
    out_dir.join("graph_ir_decode.json"),
    serde_json::to_vec(&broken_decode).expect("ser"),
  )
  .expect("write broken decode");
  let val_fail = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_expand",
      "validate",
      out_dir.to_str().expect("out"),
      "--strict-weights",
      "--json",
    ])
    .output()
    .expect("run validate dir fail");
  assert_eq!(val_fail.status.code(), Some(1));

  // 5. Empty directory fails cleanly.
  let empty_val = isolated_cli_cmd()
    .args([
      "--venv",
      "/tmp/bogus_venv_dir_expand",
      "validate",
      empty_dir.to_str().expect("empty"),
    ])
    .output()
    .expect("run validate empty dir");
  assert_eq!(empty_val.status.code(), Some(1));
  assert!(String::from_utf8_lossy(&empty_val.stderr).contains("no graph_ir*.json files found"));

  let _ = std::fs::remove_dir_all(&root);
}
