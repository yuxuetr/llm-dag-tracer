//! Embedded CPython (PyO3) bridge to the Python `llm_dag_tracer` package.

use std::collections::HashSet;
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::schema::GraphIr;
use crate::{
  BundleOptions, ComponentDiscovery, ExtractedBundle, RepoProbeReport, TraceOptions, TracerError,
};

static PYTHON_INIT: OnceLock<Result<(), String>> = OnceLock::new();
// Explicit caller override (e.g. CLI `--venv`) checked before env vars and build-time `.venv`.
static PREFERRED_VENV: Mutex<Option<PathBuf>> = Mutex::new(None);
// Serialize PyTorch meta-tracing across Rust threads before acquiring the GIL so
// concurrent callers never interleave `torch.export` global FakeTensorMode stacks.
static TRACE_LOCK: Mutex<()> = Mutex::new(());

unsafe fn status_message(st: pyo3::ffi::PyStatus) -> String {
  if st.err_msg.is_null() {
    return format!("exitcode={}", st.exitcode);
  }
  // SAFETY: CPython sets `err_msg` to a valid NUL-terminated C string when non-null.
  unsafe { CStr::from_ptr(st.err_msg) }
    .to_string_lossy()
    .into_owned()
}

fn find_venv_python_executable() -> Option<PathBuf> {
  let mut seen = HashSet::new();
  for candidate in candidate_venv_dirs() {
    if !seen.insert(candidate.clone()) {
      continue;
    }
    for rel in ["bin/python3", "bin/python", "Scripts/python.exe"] {
      let exe = candidate.join(rel);
      if exe.is_file() {
        return Some(exe);
      }
    }
  }
  None
}

/// Initializes the embedded CPython runtime once using `PyConfig`.
///
/// Standalone Python builds (such as `uv`'s `python-build-standalone`) bake `/install`
/// as their compiled-in prefix. Pointing `PyConfig.executable` at a virtualenv's Python
/// lets CPython's `getpath` locate `pyvenv.cfg`, resolve `base_prefix` cleanly, and
/// activate the virtualenv's `site-packages` without mutating process env vars.
fn ensure_python_initialized() -> Result<(), TracerError> {
  let result = PYTHON_INIT.get_or_init(|| {
    // SAFETY: Guarded by `OnceLock` so CPython initialization executes at most once.
    unsafe {
      if pyo3::ffi::Py_IsInitialized() != 0 {
        return Ok(());
      }

      let mut config: pyo3::ffi::PyConfig = std::mem::zeroed();
      pyo3::ffi::PyConfig_InitPythonConfig(&mut config);
      config.install_signal_handlers = 0;

      if std::env::var_os("PYTHONHOME").is_none()
        && let Some(exe) = find_venv_python_executable()
        && let Ok(c_exe) = CString::new(exe.as_os_str().as_encoded_bytes())
      {
        let st =
          pyo3::ffi::PyConfig_SetBytesString(&mut config, &mut config.executable, c_exe.as_ptr());
        if pyo3::ffi::PyStatus_Exception(st) != 0 {
          let msg = status_message(st);
          pyo3::ffi::PyConfig_Clear(&mut config);
          return Err(format!("PyConfig_SetBytesString(executable) failed: {msg}"));
        }
      }

      let st = pyo3::ffi::Py_InitializeFromConfig(&config);
      pyo3::ffi::PyConfig_Clear(&mut config);
      if pyo3::ffi::PyStatus_Exception(st) != 0 {
        return Err(format!(
          "Py_InitializeFromConfig failed: {}",
          status_message(st)
        ));
      }

      // Release the GIL acquired by `Py_InitializeFromConfig` so any thread can call
      // `Python::attach`, matching PyO3's `Python::initialize()` contract.
      pyo3::ffi::PyEval_SaveThread();
      Ok(())
    }
  });

  match result {
    Ok(()) => Ok(()),
    Err(msg) => Err(TracerError::Python(msg.clone())),
  }
}

fn with_python<F, R>(f: F) -> Result<R, TracerError>
where
  F: for<'py> FnOnce(Python<'py>) -> Result<R, TracerError>,
{
  ensure_python_initialized()?;
  let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
  Python::attach(f)
}

/// Temporarily routes Python `sys.stdout` to `sys.stderr` so upstream library logs
/// cannot corrupt machine-readable JSON written to process stdout.
fn with_optional_stdout_redirect<'py, F, R>(
  py: Python<'py>,
  redirect: bool,
  f: F,
) -> Result<R, TracerError>
where
  F: FnOnce(Python<'py>) -> Result<R, TracerError>,
{
  if !redirect {
    return f(py);
  }
  let sys = py.import("sys").map_err(|e| map_py_err(py, e))?;
  let orig_stdout = sys.getattr("stdout").map_err(|e| map_py_err(py, e))?;
  let stderr = sys.getattr("stderr").map_err(|e| map_py_err(py, e))?;
  sys
    .setattr("stdout", stderr)
    .map_err(|e| map_py_err(py, e))?;
  let outcome = f(py);
  let _ = sys.setattr("stdout", orig_stdout);
  outcome
}

fn map_py_err(py: Python<'_>, err: PyErr) -> TracerError {
  let ty = err
    .get_type(py)
    .qualname()
    .map(|name| name.to_string())
    .unwrap_or_else(|_| "PyErr".to_owned());
  let msg = err.value(py).to_string();
  if msg.is_empty() {
    TracerError::Python(ty)
  } else {
    TracerError::Python(format!("{ty}: {msg}"))
  }
}

fn interpreter_minor_tag(py: Python<'_>) -> Option<String> {
  let sys = py.import("sys").ok()?;
  let info = sys.getattr("version_info").ok()?;
  let major: u32 = info.getattr("major").ok()?.extract().ok()?;
  let minor: u32 = info.getattr("minor").ok()?.extract().ok()?;
  Some(format!("python{major}.{minor}"))
}

fn find_site_packages(venv_dir: &Path, preferred_python_dir: Option<&str>) -> Option<PathBuf> {
  if venv_dir.file_name().is_some_and(|n| n == "site-packages") && venv_dir.is_dir() {
    return Some(venv_dir.to_path_buf());
  }

  let lib_dir = venv_dir.join("lib");
  if let Some(py_dir) = preferred_python_dir {
    let exact = lib_dir.join(py_dir).join("site-packages");
    if exact.is_dir() {
      return Some(exact);
    }
  }

  if let Ok(entries) = std::fs::read_dir(&lib_dir) {
    let mut dirs: Vec<PathBuf> = entries
      .filter_map(Result::ok)
      .map(|entry| entry.path())
      .filter(|path| {
        path
          .file_name()
          .and_then(|n| n.to_str())
          .is_some_and(|name| name.starts_with("python"))
      })
      .map(|path| path.join("site-packages"))
      .filter(|path| path.is_dir())
      .collect();
    dirs.sort();
    if let Some(found) = dirs.pop() {
      return Some(found);
    }
  }

  let win_site = venv_dir.join("Lib").join("site-packages");
  if win_site.is_dir() {
    return Some(win_site);
  }

  None
}

fn add_site_packages(py: Python<'_>, site_packages: &Path) -> Result<(), TracerError> {
  let site = py.import("site").map_err(|e| map_py_err(py, e))?;
  let path_str = site_packages.to_string_lossy();
  site
    .call_method1("addsitedir", (path_str.as_ref(),))
    .map_err(|e| map_py_err(py, e))?;
  Ok(())
}

fn candidate_venv_dirs() -> Vec<PathBuf> {
  if let Some(explicit) = PREFERRED_VENV
    .lock()
    .unwrap_or_else(|e| e.into_inner())
    .clone()
  {
    // Do not silently fall back when the caller explicitly requested a virtualenv.
    return vec![explicit];
  }
  let mut candidates = Vec::new();
  if let Some(path) = std::env::var_os("LLM_DAG_TRACER_VENV") {
    candidates.push(PathBuf::from(path));
  }
  if let Some(path) = std::env::var_os("VIRTUAL_ENV") {
    candidates.push(PathBuf::from(path));
  }
  if let Some(build_venv) = option_env!("LLM_DAG_TRACER_BUILD_VENV")
    && !build_venv.is_empty()
  {
    candidates.push(PathBuf::from(build_venv));
  }
  if let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent() {
    candidates.push(repo_root.join(".venv"));
  }
  if let Ok(cwd) = std::env::current_dir() {
    candidates.push(cwd.join(".venv"));
    if let Some(parent) = cwd.parent() {
      candidates.push(parent.join(".venv"));
    }
  }
  candidates
}

fn import_tracer<'py>(py: Python<'py>) -> Result<Bound<'py, PyModule>, TracerError> {
  if let Ok(module) = py.import("llm_dag_tracer") {
    return Ok(module);
  }

  let preferred_py = interpreter_minor_tag(py);
  let mut seen = HashSet::new();
  for candidate in candidate_venv_dirs() {
    if !seen.insert(candidate.clone()) {
      continue;
    }
    if let Some(site_packages) = find_site_packages(&candidate, preferred_py.as_deref()) {
      add_site_packages(py, &site_packages)?;
      if let Ok(module) = py.import("llm_dag_tracer") {
        return Ok(module);
      }
    }
  }

  py.import("llm_dag_tracer").map_err(|err| {
    let base = map_py_err(py, err);
    TracerError::Python(format!(
      "{base} (set VIRTUAL_ENV or LLM_DAG_TRACER_VENV, or call ensure_venv_site_packages)"
    ))
  })
}

fn build_common_kwargs<'py>(
  py: Python<'py>,
  options: &TraceOptions,
  include_trust_remote_code: bool,
) -> Result<Bound<'py, PyDict>, TracerError> {
  let kwargs = PyDict::new(py);
  let set_err = |err: PyErr| map_py_err(py, err);

  kwargs
    .set_item("mode", options.mode.as_str())
    .map_err(set_err)?;
  kwargs
    .set_item("component", options.component.as_str())
    .map_err(set_err)?;
  kwargs
    .set_item("granularity", options.granularity.as_str())
    .map_err(set_err)?;
  kwargs
    .set_item("batch_size", options.batch_size)
    .map_err(set_err)?;
  kwargs
    .set_item("seq_len", options.seq_len)
    .map_err(set_err)?;
  kwargs
    .set_item("cache_len", options.cache_len)
    .map_err(set_err)?;
  kwargs
    .set_item("fold_layers", options.fold_layers)
    .map_err(set_err)?;
  if let Some(dtype) = &options.dtype {
    kwargs.set_item("dtype", dtype.as_str()).map_err(set_err)?;
  }
  kwargs
    .set_item("attn_implementation", options.attn_implementation.as_str())
    .map_err(set_err)?;
  if include_trust_remote_code {
    kwargs
      .set_item("trust_remote_code", options.trust_remote_code)
      .map_err(set_err)?;
    kwargs.set_item("enrich", options.enrich).map_err(set_err)?;
    kwargs
      .set_item("all_shards", options.all_shards)
      .map_err(set_err)?;
    if let Some(base_model) = &options.base_model {
      kwargs
        .set_item("base_model", base_model.as_str())
        .map_err(set_err)?;
    }
    if let Some(height) = options.height {
      kwargs.set_item("height", height).map_err(set_err)?;
    }
    if let Some(width) = options.width {
      kwargs.set_item("width", width).map_err(set_err)?;
    }
    if let Some(num_frames) = options.num_frames {
      kwargs.set_item("num_frames", num_frames).map_err(set_err)?;
    }
  }
  Ok(kwargs)
}

/// Pins the preferred Python virtualenv directory *before* CPython initializes so
/// `PyConfig.executable` resolves its `pyvenv.cfg` cleanly. If CPython is already
/// initialized, registers its `site-packages` immediately.
pub fn set_preferred_venv(venv_dir: &Path) -> Result<(), TracerError> {
  if find_site_packages(venv_dir, None).is_none() {
    return Err(TracerError::VenvNotFound(venv_dir.display().to_string()));
  }
  let resolved = venv_dir
    .canonicalize()
    .unwrap_or_else(|_| venv_dir.to_path_buf());
  {
    let mut slot = PREFERRED_VENV.lock().unwrap_or_else(|e| e.into_inner());
    *slot = Some(resolved.clone());
  }
  // SAFETY: `Py_IsInitialized` is thread-safe to inspect before deciding whether to attach.
  if unsafe { pyo3::ffi::Py_IsInitialized() } != 0 {
    ensure_venv_site_packages(&resolved)?;
  }
  Ok(())
}

/// Explicitly registers a virtualenv's `site-packages` (including editable `.pth` files)
/// with the embedded CPython interpreter.
pub fn ensure_venv_site_packages(venv_dir: &Path) -> Result<(), TracerError> {
  with_python(|py| {
    let preferred_py = interpreter_minor_tag(py);
    let site_packages = find_site_packages(venv_dir, preferred_py.as_deref())
      .ok_or_else(|| TracerError::VenvNotFound(venv_dir.display().to_string()))?;
    add_site_packages(py, &site_packages)
  })
}

/// Calls `llm_dag_tracer.extract_from_config_json` and returns raw `GraphIR` JSON text.
pub fn extract_from_config_json_raw(
  config_json: &str,
  model_id: Option<&str>,
  options: &TraceOptions,
) -> Result<String, TracerError> {
  with_python(|py| {
    let tracer = import_tracer(py)?;
    let kwargs = build_common_kwargs(py, options, false)?;
    if let Some(id) = model_id {
      kwargs
        .set_item("model_id", id)
        .map_err(|e| map_py_err(py, e))?;
    }
    kwargs
      .set_item("output_format", "ir")
      .map_err(|e| map_py_err(py, e))?;

    let func = tracer
      .getattr("extract_from_config_json")
      .map_err(|e| map_py_err(py, e))?;
    let json_str: String = func
      .call((config_json,), Some(&kwargs))
      .map_err(|e| map_py_err(py, e))?
      .extract()
      .map_err(|e| map_py_err(py, e))?;
    Ok(json_str)
  })
}

/// Calls `llm_dag_tracer.extract_from_config_json` and deserializes into a strictly
/// validated [`GraphIr`].
pub fn extract_from_config_json(
  config_json: &str,
  model_id: Option<&str>,
  options: &TraceOptions,
) -> Result<GraphIr, TracerError> {
  let raw = extract_from_config_json_raw(config_json, model_id, options)?;
  let ir = GraphIr::from_json_str(&raw)?;
  ir.validate_invariants()?;
  Ok(ir)
}

/// Calls `llm_dag_tracer.extract_from_config_json(..., output_format="model_explorer")`
/// and parses the resulting Google AI Edge Model Explorer `GraphCollection` JSON.
pub fn extract_model_explorer_from_config_json(
  config_json: &str,
  model_id: Option<&str>,
  options: &TraceOptions,
) -> Result<serde_json::Value, TracerError> {
  let raw = with_python(|py| {
    let tracer = import_tracer(py)?;
    let kwargs = build_common_kwargs(py, options, false)?;
    if let Some(id) = model_id {
      kwargs
        .set_item("model_id", id)
        .map_err(|e| map_py_err(py, e))?;
    }
    kwargs
      .set_item("output_format", "model_explorer")
      .map_err(|e| map_py_err(py, e))?;

    let func = tracer
      .getattr("extract_from_config_json")
      .map_err(|e| map_py_err(py, e))?;
    let json_str: String = func
      .call((config_json,), Some(&kwargs))
      .map_err(|e| map_py_err(py, e))?
      .extract()
      .map_err(|e| map_py_err(py, e))?;
    Ok::<String, TracerError>(json_str)
  })?;
  Ok(serde_json::from_str(&raw)?)
}

/// Calls `llm_dag_tracer.extract_graph_json` for a Hugging Face repo ID or local path
/// and returns a strictly validated [`GraphIr`].
pub fn extract_graph(model_source: &str, options: &TraceOptions) -> Result<GraphIr, TracerError> {
  let raw = with_python(|py| {
    let tracer = import_tracer(py)?;
    let kwargs = build_common_kwargs(py, options, true)?;
    let func = tracer
      .getattr("extract_graph_json")
      .map_err(|e| map_py_err(py, e))?;
    let json_str: String = func
      .call((model_source,), Some(&kwargs))
      .map_err(|e| map_py_err(py, e))?
      .extract()
      .map_err(|e| map_py_err(py, e))?;
    Ok::<String, TracerError>(json_str)
  })?;
  let ir = GraphIr::from_json_str(&raw)?;
  ir.validate_invariants()?;
  Ok(ir)
}

/// Calls `llm_dag_tracer.extract_model_explorer_json` for a Hugging Face repo ID or local path.
pub fn extract_model_explorer_json(
  model_source: &str,
  options: &TraceOptions,
) -> Result<serde_json::Value, TracerError> {
  let raw = with_python(|py| {
    let tracer = import_tracer(py)?;
    let kwargs = build_common_kwargs(py, options, true)?;
    let func = tracer
      .getattr("extract_model_explorer_json")
      .map_err(|e| map_py_err(py, e))?;
    let json_str: String = func
      .call((model_source,), Some(&kwargs))
      .map_err(|e| map_py_err(py, e))?
      .extract()
      .map_err(|e| map_py_err(py, e))?;
    Ok::<String, TracerError>(json_str)
  })?;
  Ok(serde_json::from_str(&raw)?)
}

/// Calls `llm_dag_tracer.extract_components_model_explorer_json` to export all (or selected)
/// sub-components of a composite or Diffusers pipeline repo as one GraphCollection JSON.
pub fn extract_components_model_explorer_json(
  model_source: &str,
  components: Option<&[&str]>,
  options: &TraceOptions,
) -> Result<serde_json::Value, TracerError> {
  let raw = with_python(|py| {
    let tracer = import_tracer(py)?;
    let kwargs = build_common_kwargs(py, options, true)?;
    let _ = kwargs.del_item("component");
    if let Some(comps) = components {
      let list: Vec<&str> = comps.to_vec();
      kwargs
        .set_item("components", list)
        .map_err(|e| map_py_err(py, e))?;
    }
    let func = tracer
      .getattr("extract_components_model_explorer_json")
      .map_err(|e| map_py_err(py, e))?;
    let json_str: String = func
      .call((model_source,), Some(&kwargs))
      .map_err(|e| map_py_err(py, e))?
      .extract()
      .map_err(|e| map_py_err(py, e))?;
    Ok::<String, TracerError>(json_str)
  })?;
  Ok(serde_json::from_str(&raw)?)
}

/// Discovers repository classification and traceable sub-component names without
/// invoking `torch.export`.
pub fn discover_components(
  model_source: &str,
  base_model: Option<&str>,
  trust_remote_code: bool,
  redirect_stdout_to_stderr: bool,
) -> Result<ComponentDiscovery, TracerError> {
  let raw = with_python(|py| {
    with_optional_stdout_redirect(py, redirect_stdout_to_stderr, |py| {
      let tracer = import_tracer(py)?;
      let kwargs = PyDict::new(py);
      let set_err = |err: PyErr| map_py_err(py, err);
      if let Some(base) = base_model {
        kwargs.set_item("base_model", base).map_err(set_err)?;
      }
      kwargs
        .set_item("trust_remote_code", trust_remote_code)
        .map_err(set_err)?;
      let func = tracer
        .getattr("discover_components_json")
        .map_err(set_err)?;
      let json_str: String = func
        .call((model_source,), Some(&kwargs))
        .map_err(set_err)?
        .extract()
        .map_err(set_err)?;
      Ok(json_str)
    })
  })?;
  Ok(serde_json::from_str(&raw)?)
}

/// Runs a zero-weight repository inspection (repo kind, components, config quantization,
/// safetensors disk bytes/dtypes, and auxiliary metadata) without invoking `torch.export`.
pub fn probe_repository_report(
  model_source: &str,
  base_model: Option<&str>,
  all_shards: bool,
  trust_remote_code: bool,
  redirect_stdout_to_stderr: bool,
) -> Result<RepoProbeReport, TracerError> {
  let raw = with_python(|py| {
    with_optional_stdout_redirect(py, redirect_stdout_to_stderr, |py| {
      let tracer = import_tracer(py)?;
      let kwargs = PyDict::new(py);
      let set_err = |err: PyErr| map_py_err(py, err);
      if let Some(base) = base_model {
        kwargs.set_item("base_model", base).map_err(set_err)?;
      }
      kwargs.set_item("all_shards", all_shards).map_err(set_err)?;
      kwargs
        .set_item("trust_remote_code", trust_remote_code)
        .map_err(set_err)?;
      let func = tracer
        .getattr("probe_repository_report_json")
        .map_err(set_err)?;
      let json_str: String = func
        .call((model_source,), Some(&kwargs))
        .map_err(set_err)?
        .extract()
        .map_err(set_err)?;
      Ok(json_str)
    })
  })?;
  Ok(serde_json::from_str(&raw)?)
}

/// Lists built-in `transformers` architectures for a given family
/// (`causal-lm`, `seq2seq`, `masked-lm`, `vlm`, `speech`, `vision`, or `all`).
pub fn list_builtin_architectures(
  family: &str,
  redirect_stdout_to_stderr: bool,
) -> Result<Vec<crate::BuiltinArchitecture>, TracerError> {
  let raw = with_python(|py| {
    with_optional_stdout_redirect(py, redirect_stdout_to_stderr, |py| {
      let tracer = import_tracer(py)?;
      let kwargs = PyDict::new(py);
      let set_err = |err: PyErr| map_py_err(py, err);
      kwargs.set_item("family", family).map_err(set_err)?;
      let func = tracer
        .getattr("list_builtin_architectures_json")
        .map_err(set_err)?;
      let json_str: String = func
        .call((), Some(&kwargs))
        .map_err(set_err)?
        .extract()
        .map_err(set_err)?;
      Ok(json_str)
    })
  })?;
  Ok(serde_json::from_str(&raw)?)
}

fn run_extract_bundle(
  model_source: Option<&str>,
  config_json: Option<&str>,
  arch: Option<&str>,
  options: &BundleOptions,
) -> Result<ExtractedBundle, TracerError> {
  let (irs_json, model_explorer_json, node_data_flops_json, node_data_activation_bytes_json) =
    with_python(|py| {
      with_optional_stdout_redirect(py, options.redirect_stdout_to_stderr, |py| {
        let tracer = import_tracer(py)?;
        let kwargs = build_common_kwargs(py, &options.trace, true)?;
        let set_err = |err: PyErr| map_py_err(py, err);
        let _ = kwargs.del_item("mode");
        let mode_strs: Vec<&str> = options.modes.iter().map(|m| m.as_str()).collect();
        kwargs.set_item("modes", mode_strs).map_err(set_err)?;
        kwargs
          .set_item("component", options.component.as_str())
          .map_err(set_err)?;
        if let Some(src) = model_source {
          kwargs.set_item("model_source", src).map_err(set_err)?;
        }
        if let Some(cfg) = config_json {
          kwargs.set_item("config_json", cfg).map_err(set_err)?;
        }
        if let Some(arch_name) = arch {
          kwargs.set_item("arch", arch_name).map_err(set_err)?;
        }
        if let Some(id) = &options.model_id {
          kwargs.set_item("model_id", id.as_str()).map_err(set_err)?;
        }
        kwargs
          .set_item("include_model_explorer", options.include_model_explorer)
          .map_err(set_err)?;
        kwargs
          .set_item("include_node_data", options.include_node_data)
          .map_err(set_err)?;
        let indent: Option<usize> = if options.compact { None } else { Some(2) };
        let ir_indent: Option<usize> = if options.include_ir { indent } else { None };
        kwargs.set_item("ir_indent", ir_indent).map_err(set_err)?;
        kwargs.set_item("indent", indent).map_err(set_err)?;

        let func = tracer.getattr("extract_bundle").map_err(set_err)?;
        let out = func.call((), Some(&kwargs)).map_err(set_err)?;
        let dict = out.cast::<PyDict>().map_err(|e| {
          TracerError::Python(format!("extract_bundle returned non-dict payload: {e}"))
        })?;
        let get_field = |key: &str| {
          dict
            .get_item(key)
            .map_err(set_err)?
            .ok_or_else(|| TracerError::Python(format!("extract_bundle missing field '{key}'")))
        };
        let irs_json: Vec<String> = get_field("irs_json")?.extract().map_err(set_err)?;
        let me_json: Option<String> = get_field("model_explorer_json")?
          .extract()
          .map_err(set_err)?;
        let flops_json: Option<String> = get_field("node_data_flops_json")?
          .extract()
          .map_err(set_err)?;
        let act_json: Option<String> = get_field("node_data_activation_bytes_json")?
          .extract()
          .map_err(set_err)?;
        Ok((irs_json, me_json, flops_json, act_json))
      })
    })?;

  let mut irs = Vec::with_capacity(irs_json.len());
  for raw in &irs_json {
    let ir = GraphIr::from_json_str(raw)?;
    ir.validate_invariants()?;
    irs.push(ir);
  }

  Ok(ExtractedBundle {
    irs,
    irs_json,
    model_explorer_json,
    node_data_flops_json,
    node_data_activation_bytes_json,
  })
}

/// Traces a Hugging Face repo ID or local path in a single pass, returning validated
/// [`GraphIr`] values alongside serialized JSON outputs.
pub fn extract_bundle(
  model_source: &str,
  options: &BundleOptions,
) -> Result<ExtractedBundle, TracerError> {
  run_extract_bundle(Some(model_source), None, None, options)
}

/// Traces raw inline `config.json` text in a single pass, returning validated
/// [`GraphIr`] values alongside serialized JSON outputs.
pub fn extract_bundle_from_config_json(
  config_json: &str,
  options: &BundleOptions,
) -> Result<ExtractedBundle, TracerError> {
  run_extract_bundle(None, Some(config_json), None, options)
}

/// Traces a built-in `transformers` architecture (by `model_type` or class name, e.g.
/// `llama` or `LlamaForCausalLM`) using its default config in a single pass.
pub fn extract_bundle_from_arch(
  arch: &str,
  options: &BundleOptions,
) -> Result<ExtractedBundle, TracerError> {
  run_extract_bundle(None, None, Some(arch), options)
}

/// Calls `llm_dag_tracer.graph_ir_json_schema` and parses the JSON Schema document.
pub fn graph_ir_json_schema() -> Result<serde_json::Value, TracerError> {
  let raw = with_python(|py| {
    with_optional_stdout_redirect(py, true, |py| {
      let tracer = import_tracer(py)?;
      let func = tracer
        .getattr("graph_ir_json_schema")
        .map_err(|e| map_py_err(py, e))?;
      let json_str: String = func
        .call0()
        .map_err(|e| map_py_err(py, e))?
        .extract()
        .map_err(|e| map_py_err(py, e))?;
      Ok(json_str)
    })
  })?;
  Ok(serde_json::from_str(&raw)?)
}
