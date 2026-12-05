//! Build script embedding Unix `libpython` rpath and the compile-time virtualenv path
//! when compiling with the `pyo3` feature so CLI binaries execute directly from any directory.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_build_venv() -> Option<PathBuf> {
  for var in ["LLM_DAG_TRACER_VENV", "VIRTUAL_ENV"] {
    if let Some(val) = env::var_os(var) {
      let path = PathBuf::from(val);
      if path.is_dir() {
        return Some(path.canonicalize().unwrap_or(path));
      }
    }
  }
  let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR")?);
  let repo_venv = manifest_dir.parent()?.join(".venv");
  if repo_venv.is_dir() {
    return Some(repo_venv.canonicalize().unwrap_or(repo_venv));
  }
  None
}

fn candidate_pythons(build_venv: Option<&Path>) -> Vec<PathBuf> {
  let mut out = Vec::new();
  if let Some(py) = env::var_os("PYO3_PYTHON") {
    out.push(PathBuf::from(py));
  }
  if let Some(venv) = env::var_os("VIRTUAL_ENV") {
    let base = PathBuf::from(venv);
    out.push(base.join("bin/python3"));
    out.push(base.join("bin/python"));
  }
  out.push(PathBuf::from("python3"));
  out.push(PathBuf::from("python"));
  if let Some(venv) = build_venv {
    out.push(venv.join("bin/python3"));
    out.push(venv.join("bin/python"));
  }
  out
}

fn query_python_lib_dir(python: &Path) -> Option<PathBuf> {
  let output = Command::new(python)
    .args([
      "-c",
      "import os, sys, sysconfig\n\
       cands = [sysconfig.get_config_var('LIBDIR'), os.path.join(sys.base_prefix, 'lib')]\n\
       for c in cands:\n\
         if c and os.path.isdir(c):\n\
           print(os.path.realpath(c))\n\
           break\n",
    ])
    .output()
    .ok()?;
  if !output.status.success() {
    return None;
  }
  let raw = String::from_utf8(output.stdout).ok()?;
  let trimmed = raw.trim();
  if trimmed.is_empty() {
    return None;
  }
  let dir = PathBuf::from(trimmed);
  dir.is_dir().then_some(dir)
}

fn main() {
  println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
  println!("cargo:rerun-if-env-changed=VIRTUAL_ENV");
  println!("cargo:rerun-if-env-changed=LLM_DAG_TRACER_VENV");

  // Keep pure-Rust / wasm32 (`--no-default-features`) builds completely Python-free.
  if env::var_os("CARGO_FEATURE_PYO3").is_none() {
    return;
  }

  let build_venv = detect_build_venv();
  if let Some(ref venv) = build_venv {
    let cfg = venv.join("pyvenv.cfg");
    if cfg.is_file() {
      println!("cargo:rerun-if-changed={}", cfg.display());
    }
    println!(
      "cargo:rustc-env=LLM_DAG_TRACER_BUILD_VENV={}",
      venv.display()
    );
  }

  let is_unix = env::var("CARGO_CFG_TARGET_FAMILY")
    .map(|f| f == "unix")
    .unwrap_or(false);
  if !is_unix {
    return;
  }

  for py in candidate_pythons(build_venv.as_deref()) {
    if let Some(lib_dir) = query_python_lib_dir(&py) {
      let arg = format!("-Wl,-rpath,{}", lib_dir.display());
      println!("cargo:rustc-link-arg-bins={arg}");
      println!("cargo:rustc-link-arg-tests={arg}");
      break;
    }
  }
}
