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

const QUERY_PYTHON_LIB_DIR_SCRIPT: &str = concat!(
  "import glob, os, sys, sysconfig\n",
  "names = [n for n in (sysconfig.get_config_var('INSTSONAME'), sysconfig.get_config_var('LDLIBRARY')) if n]\n",
  "ver = f'{sys.version_info.major}.{sys.version_info.minor}'\n",
  "cands = [\n",
  "  os.path.join(sys.base_prefix, 'lib'),\n",
  "  sysconfig.get_config_var('LIBDIR'),\n",
  "  sysconfig.get_config_var('LIBPL'),\n",
  "  os.path.join(sys.prefix, 'lib'),\n",
  "]\n",
  "def has_libpython(d):\n",
  "  return (\n",
  "    any(os.path.isfile(os.path.join(d, n)) for n in names)\n",
  "    or bool(glob.glob(os.path.join(d, f'libpython{ver}*.so*')))\n",
  "    or bool(glob.glob(os.path.join(d, f'libpython{ver}*.dylib')))\n",
  "  )\n",
  "for c in cands:\n",
  "  if c and os.path.isdir(c) and has_libpython(c):\n",
  "    print(os.path.realpath(c))\n",
  "    raise SystemExit(0)\n",
  "for c in cands:\n",
  "  if c and os.path.isdir(c):\n",
  "    print(os.path.realpath(c))\n",
  "    raise SystemExit(0)\n",
);

fn query_python_lib_dir(python: &Path) -> Option<PathBuf> {
  let output = Command::new(python)
    .args(["-c", QUERY_PYTHON_LIB_DIR_SCRIPT])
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

  let mut embedded_rpath = false;
  for py in candidate_pythons(build_venv.as_deref()) {
    if let Some(lib_dir) = query_python_lib_dir(&py) {
      let arg = format!("-Wl,-rpath,{}", lib_dir.display());
      println!("cargo:rustc-link-arg-bins={arg}");
      println!("cargo:rustc-link-arg-tests={arg}");
      embedded_rpath = true;
      break;
    }
  }
  if !embedded_rpath {
    println!(
      "cargo:warning=Could not locate libpython directory for rpath embedding; set PYO3_PYTHON if running from an isolated environment."
    );
  }
}
