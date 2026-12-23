#!/usr/bin/env python3
"""Run versioned live Hugging Face zero-weight golden calibration via the Rust CLI binary."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = REPO_ROOT / "calibration" / "hf_matrix.json"
STRIPPED_ENV_VARS = frozenset(
  {
    "VIRTUAL_ENV",
    "LLM_DAG_TRACER_VENV",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
  }
)
BASELINE_FIELDS = (
  "export_strategy",
  "has_dynamic_dims",
  "folded",
  "original_num_layers",
  "traced_num_layers",
  "num_ops",
  "full_param_count",
  "active_param_count_excl_embedding",
  "active_param_count_incl_embedding",
  "full_flops",
  "max_position_embeddings",
  "rope_theta",
  "kv_cache_kind",
  "kv_cache_elems_per_token",
  "kv_cache_bytes_per_token",
  "kv_cache_fixed_state_bytes",
  "safetensors_total_bytes",
  "index_size_mismatch_ratio",
  "extra_layer_count",
  "missing_traced_weights_count",
  "repo_kind",
  "pipeline_class",
  "adapter_trainable_params",
)


def find_rust_binary(explicit: str | None) -> Path:
  if explicit:
    path = Path(explicit).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
      raise FileNotFoundError(f"Rust CLI binary not executable: {path}")
    return path
  candidates: list[Path] = [Path.home() / ".cargo" / "bin" / "llm-dag-tracer"]
  cargo_target_dir = os.environ.get("CARGO_TARGET_DIR")
  if cargo_target_dir:
    base = Path(cargo_target_dir).expanduser()
    candidates.extend([base / "release" / "llm-dag-tracer", base / "debug" / "llm-dag-tracer"])
  home_target = Path.home() / ".target"
  candidates.extend(
    [
      home_target / "release" / "llm-dag-tracer",
      home_target / "debug" / "llm-dag-tracer",
      REPO_ROOT / "rust" / "target" / "release" / "llm-dag-tracer",
      REPO_ROOT / "rust" / "target" / "debug" / "llm-dag-tracer",
    ]
  )
  for cand in candidates:
    if cand.is_file() and os.access(cand, os.X_OK):
      return cand
  on_path = shutil.which("llm-dag-tracer")
  if on_path:
    resolved = Path(on_path).resolve()
    if ".venv" not in resolved.parts:
      return resolved
  raise FileNotFoundError(
    "Compiled Rust `llm-dag-tracer` binary not found. "
    "Install with `uv run -- cargo install --path rust --features cli` or pass --binary."
  )


def isolated_env() -> dict[str, str]:
  return {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV_VARS}


def has_hf_auth() -> bool:
  """Returns True when any HF auth token env var or local cached token file is present."""
  for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_READ_TOKEN"):
    val = os.environ.get(var)
    if val and val.strip():
      return True
  return (Path.home() / ".cache" / "huggingface" / "token").is_file()


_TRANSIENT_NETWORK_MARKERS: tuple[str, ...] = (
  "429",
  "too many requests",
  "500 internal server error",
  "502 bad gateway",
  "503 service unavailable",
  "504 gateway timeout",
  "bad gateway",
  "service unavailable",
  "gateway timeout",
  "timed out",
  "readtimeout",
  "connecttimeout",
  "connection reset",
  "connectionreseterror",
  "connection aborted",
  "remotedisconnected",
  "temporary failure in name resolution",
  "name or service not known",
  "broken pipe",
  "eof occurred in violation of protocol",
  "chunkedencodingerror",
  "proxyerror",
  "sslerror",
)


def is_gated_access_denied(stderr: str) -> bool:
  low = stderr.lower()
  if "not in the authorized list" in low:
    return True
  return "restricted" in low and ("403" in low or "ask for access" in low or "gated" in low)


def is_transient_network_error(stderr: str) -> bool:
  """Returns True only for transient Hub/HTTP/socket errors safe to retry."""
  if not stderr or is_gated_access_denied(stderr):
    return False
  low = stderr.lower()
  return any(marker in low for marker in _TRANSIENT_NETWORK_MARKERS)


def run_cli(
  binary: Path,
  args: list[str],
  *,
  cwd: Path,
  timeout: float,
) -> subprocess.CompletedProcess[str]:
  return subprocess.run(
    [str(binary), *args],
    cwd=cwd,
    env=isolated_env(),
    capture_output=True,
    text=True,
    timeout=timeout,
    check=False,
  )


def _opt_int(val: Any) -> int | None:
  return int(val) if val is not None else None


def _opt_float(val: Any) -> float | None:
  return float(val) if val is not None else None


def _values_equal(expected: Any, actual: Any) -> bool:
  if isinstance(expected, bool) or isinstance(actual, bool):
    return type(expected) is type(actual) and expected == actual
  if isinstance(expected, float) or isinstance(actual, float):
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
      return math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-9)
    return False
  return expected == actual


def build_validate_args(
  ir_path: str | Path, *, allow_draft: bool, strict_weights: bool = True
) -> list[str]:
  args = ["validate", str(ir_path), "--strict-static"]
  if not allow_draft:
    args.append("--strict-export")
  if strict_weights:
    args.append("--strict-weights")
  args.append("--json")
  return args


def compare_baseline(
  baseline: dict[str, dict[str, Any]],
  actual_graphs: dict[str, dict[str, Any]],
) -> list[str]:
  if set(actual_graphs.keys()) != set(baseline.keys()):
    return [
      f"graph keys mismatch: expected {sorted(baseline.keys())}, got {sorted(actual_graphs.keys())}"
    ]
  errors: list[str] = []
  for key in sorted(baseline.keys()):
    exp = baseline[key]
    got = actual_graphs[key]
    for field in BASELINE_FIELDS:
      if field in exp and not _values_equal(exp.get(field), got.get(field)):
        errors.append(f"{key}.{field}: expected {exp.get(field)!r}, got {got.get(field)!r}")
  return errors


def extract_graph_metrics(graph: dict[str, Any]) -> dict[str, Any]:
  summary = graph["summary"]
  kv = summary.get("kv_cache")
  sf = graph.get("safetensors")
  adapter = graph.get("adapter")
  extra_layers = sf.get("extra_layer_stats") if sf is not None else None
  metrics: dict[str, Any] = {
    "export_strategy": graph["export_strategy"],
    "has_dynamic_dims": bool(graph["has_dynamic_dims"]),
    "folded": bool(graph["folded"]),
    "original_num_layers": int(graph["original_num_layers"]),
    "traced_num_layers": int(graph["traced_num_layers"]),
    "num_ops": int(summary["num_ops"]),
    "full_param_count": int(summary["full_param_count"]),
    "active_param_count_excl_embedding": _opt_int(summary.get("active_param_count_excl_embedding")),
    "active_param_count_incl_embedding": _opt_int(summary.get("active_param_count_incl_embedding")),
    "full_flops": int(summary["full_flops"]),
    "max_position_embeddings": _opt_int(graph.get("max_position_embeddings")),
    "rope_theta": _opt_float(graph.get("rope_theta")),
    "kv_cache_kind": kv.get("cache_kind") if kv is not None else None,
    "kv_cache_elems_per_token": _opt_int(kv.get("total_elems_per_token"))
    if kv is not None
    else None,
    "kv_cache_bytes_per_token": _opt_int(kv.get("total_bytes_per_token"))
    if kv is not None
    else None,
    "kv_cache_fixed_state_bytes": _opt_int(kv.get("fixed_state_bytes")) if kv is not None else None,
    "safetensors_total_bytes": int(sf["total_bytes"]) if sf is not None else None,
    "index_size_mismatch_ratio": (
      _opt_float(sf.get("index_size_mismatch_ratio")) if sf is not None else None
    ),
    "extra_layer_count": len(extra_layers)
    if isinstance(extra_layers, list)
    else (0 if sf is not None else None),
    "missing_traced_weights_count": (
      int(sf["missing_traced_weights_count"]) if sf is not None else None
    ),
    "repo_kind": graph.get("repo_kind"),
    "pipeline_class": graph.get("pipeline_class"),
    "adapter_trainable_params": (
      int(adapter["estimated_trainable_params"]) if adapter is not None else None
    ),
  }
  return metrics


def select_cases(
  cases: list[dict[str, Any]],
  *,
  suite: str,
  modalities: set[str] | None,
  case_ids: set[str] | None,
) -> list[dict[str, Any]]:
  selected: list[dict[str, Any]] = []
  for case in cases:
    case_suite = case["suite"]
    if suite == "smoke" and case_suite != "smoke":
      continue
    if suite == "full" and case_suite not in ("smoke", "full"):
      continue
    if suite == "gated" and case_suite != "gated":
      continue
    if suite == "modelscope" and case_suite != "modelscope":
      continue
    if modalities and case["modality"] not in modalities:
      continue
    if case_ids and case["id"] not in case_ids:
      continue
    selected.append(case)
  return selected


def _run_extract_with_retries(
  binary: Path,
  cmd_args: list[str],
  *,
  cwd: Path,
  timeout: float,
  retries: int,
  retry_backoff_s: float,
  allow_stderr_retry: bool = True,
) -> tuple[subprocess.CompletedProcess[str] | None, int, str | None]:
  max_attempts = max(1, 1 + retries)
  for attempt in range(1, max_attempts + 1):
    try:
      res = run_cli(binary, cmd_args, cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired:
      if attempt < max_attempts:
        if retry_backoff_s > 0:
          time.sleep(retry_backoff_s * attempt)
        continue
      return None, attempt, f"timed out after {timeout}s"
    if (
      res.returncode != 0
      and allow_stderr_retry
      and attempt < max_attempts
      and is_transient_network_error(res.stderr)
    ):
      if retry_backoff_s > 0:
        time.sleep(retry_backoff_s * attempt)
      continue
    return res, attempt, None
  return None, max_attempts, "unreachable retry exhaustion"


def report_repo(repo: str) -> str:
  """Only public repository identifiers belong in persisted reports."""
  if re.fullmatch(r"(?:modelscope:)?[\w.-]+/[\w.-]+(?:@[\w.-]+)?", repo) and "hf_" not in repo:
    return repo
  return "local-model"


def run_case(
  binary: Path,
  case: dict[str, Any],
  *,
  update_baseline: bool,
  timeout: float,
  retries: int = 1,
  retry_backoff_s: float = 1.0,
) -> dict[str, Any]:
  case_id = case["id"]
  repo = case["repo"]
  started = time.monotonic()

  with tempfile.TemporaryDirectory(prefix=f"cal_{case_id}_") as tmp_raw:
    tmp_dir = Path(tmp_raw)
    if case.get("negative"):
      expect_exit = int(case.get("expect_exit", 1))
      extra_args = list(case.get("args", []))
      cmd_args = ["extract", repo, "--format", "ir", "--stdout", *extra_args]
      res, attempts, timeout_err = _run_extract_with_retries(
        binary,
        cmd_args,
        cwd=tmp_dir,
        timeout=timeout,
        retries=retries,
        retry_backoff_s=retry_backoff_s,
      )
      if res is None:
        return {
          "id": case_id,
          "repo": report_repo(repo),
          "modality": case["modality"],
          "suite": case["suite"],
          "status": "FAIL",
          "elapsed_s": round(time.monotonic() - started, 2),
          "attempts": attempts,
          "errors": [timeout_err or f"timed out after {timeout}s"],
        }
      errors: list[str] = []
      if res.returncode != expect_exit:
        errors.append(f"expected exit {expect_exit}, got {res.returncode}")
      stderr_low = res.stderr.lower()
      for needle in case.get("expect_stderr_contains", []):
        if needle.lower() not in stderr_low:
          errors.append(f"stderr missing expected substring {needle!r}")
      row: dict[str, Any] = {
        "id": case_id,
        "repo": report_repo(repo),
        "modality": case["modality"],
        "suite": case["suite"],
        "status": "PASS" if not errors else "FAIL",
        "negative": True,
        "exit_code": res.returncode,
        "elapsed_s": round(time.monotonic() - started, 2),
        "errors": errors,
      }
      if attempts > 1:
        row["attempts"] = attempts
      return row

    out_dir = tmp_dir / "out"
    cmd_args = [
      "extract",
      repo,
      "-o",
      str(out_dir),
      "--format",
      "ir",
      "--json-summary",
      "--compact",
      *case.get("args", []),
    ]
    res, attempts, timeout_err = _run_extract_with_retries(
      binary,
      cmd_args,
      cwd=tmp_dir,
      timeout=timeout,
      retries=retries,
      retry_backoff_s=retry_backoff_s,
    )
    if res is None:
      return {
        "id": case_id,
        "repo": report_repo(repo),
        "modality": case["modality"],
        "suite": case["suite"],
        "status": "FAIL",
        "elapsed_s": round(time.monotonic() - started, 2),
        "attempts": attempts,
        "errors": [timeout_err or f"timed out after {timeout}s"],
      }

    if res.returncode != 0:
      if (
        case["suite"] == "gated" and not case.get("baseline") and is_gated_access_denied(res.stderr)
      ):
        return {
          "id": case_id,
          "repo": report_repo(repo),
          "modality": case["modality"],
          "suite": case["suite"],
          "status": "SKIP",
          "elapsed_s": round(time.monotonic() - started, 2),
          "errors": ["gated repo access not granted for current HF token"],
        }
      fail_row: dict[str, Any] = {
        "id": case_id,
        "repo": report_repo(repo),
        "modality": case["modality"],
        "suite": case["suite"],
        "status": "FAIL",
        "elapsed_s": round(time.monotonic() - started, 2),
        "errors": [f"extract exited {res.returncode}"],
      }
      if attempts > 1:
        fail_row["attempts"] = attempts
      return fail_row

    errors = []
    try:
      manifest = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
      return {
        "id": case_id,
        "repo": report_repo(repo),
        "modality": case["modality"],
        "suite": case["suite"],
        "status": "FAIL",
        "elapsed_s": round(time.monotonic() - started, 2),
        "errors": [f"invalid --json-summary JSON: {exc}"],
      }

    max_missing = int(case.get("max_missing_weights", 0))
    allow_draft = bool(case.get("allow_draft_export", False))
    ir_files = manifest.get("files", {}).get("ir", [])
    if not ir_files:
      errors.append("no IR files reported in manifest.files.ir")
    graphs = manifest.get("graphs", [])
    if len(graphs) != len(ir_files):
      errors.append("manifest graph/file count mismatch")
    if len({g.get("model_id") for g in graphs}) > 1:
      errors.append("mixed model IDs in manifest")
    validated = set()
    for ir_path in ir_files:
      val = run_cli(
        binary,
        build_validate_args(ir_path, allow_draft=allow_draft, strict_weights=(max_missing == 0)),
        cwd=tmp_dir,
        timeout=30.0,
      )
      if val.returncode != 0:
        errors.append(f"validate failed on {Path(ir_path).name} with exit {val.returncode}")
        continue
      val_json = json.loads(val.stdout)
      validated.add((val_json.get("model_id"), val_json.get("component"), val_json.get("mode")))
      if not val_json.get("valid") or val_json.get("has_dynamic_dims"):
        errors.append(f"validate reported invalid/dynamic on {Path(ir_path).name}")

    actual_graphs: dict[str, dict[str, Any]] = {}
    for graph in graphs:
      key = f"{graph['component']}:{graph['mode']}"
      if key in actual_graphs:
        errors.append(f"duplicate component/mode: {key}")
        continue
      if (graph.get("model_id"), graph["component"], graph["mode"]) not in validated:
        errors.append(f"{key}: manifest does not match validated IR")
      metrics = extract_graph_metrics(graph)
      actual_graphs[key] = metrics
      if metrics["has_dynamic_dims"]:
        errors.append(f"{key}: has_dynamic_dims is True")
      if not allow_draft and metrics["export_strategy"] != "export_non_strict":
        errors.append(f"{key}: unexpected export_strategy={metrics['export_strategy']}")
      if metrics["num_ops"] <= 0:
        errors.append(f"{key}: num_ops must be > 0")
      if metrics["full_param_count"] <= 0:
        errors.append(f"{key}: full_param_count must be > 0")
      miss = metrics["missing_traced_weights_count"]
      if miss is not None and miss > max_missing:
        errors.append(f"{key}: missing_traced_weights_count={miss} > max_missing={max_missing}")

    if not actual_graphs:
      errors.append("manifest.graphs is empty")

    # Use the same pure-Rust identity check for calibration and exported digests.
    evidence = {}
    if not errors:
      inspected = run_cli(
        binary,
        ["inspect", *ir_files, "--atlas-summary", "--compact"],
        cwd=tmp_dir,
        timeout=30.0,
      )
      if inspected.returncode != 0:
        errors.append("atlas rejected conflicting graph sources or inputs")
      else:
        atlas = json.loads(inspected.stdout)
        if {f"{g['component']}:{g['mode']}" for g in atlas["graphs"]} != set(actual_graphs):
          errors.append("atlas and manifest have different graph keys")
        evidence = {
          k: atlas.get(k) for k in ("tracer_version", "transformers_version", "torch_version")
        }
        evidence["graphs"] = {
          f"{g['component']}:{g['mode']}": {
            k: g.get(k)
            for k in (
              "config_sha256",
              "source_revision",
              "header_sha256",
              "weight_coverage",
              "warning_count",
            )
          }
          for g in atlas["graphs"]
        }

    baseline = case.get("baseline")
    if update_baseline:
      if not errors:
        case["baseline"] = actual_graphs
    else:
      if not baseline:
        errors.append("missing recorded baseline (run with --update-baseline to capture)")
      else:
        errors.extend(compare_baseline(baseline, actual_graphs))

    row_out: dict[str, Any] = {
      "id": case_id,
      "repo": report_repo(repo),
      "modality": case["modality"],
      "suite": case["suite"],
      "status": "PASS" if not errors else "FAIL",
      "elapsed_s": round(time.monotonic() - started, 2),
      "graphs": actual_graphs,
      "evidence": evidence,
      "errors": errors,
    }
    if attempts > 1:
      row_out["attempts"] = attempts
    return row_out


def _fmt_count(n: int | None) -> str:
  if n is None:
    return "-"
  if n >= 1_000_000_000:
    return f"{n / 1_000_000_000:.2f}B"
  if n >= 1_000_000:
    return f"{n / 1_000_000:.2f}M"
  if n >= 1_000:
    return f"{n / 1_000:.1f}K"
  return str(n)


def _fmt_bytes(n: int | None) -> str:
  if n is None:
    return "-"
  gib = 1024**3
  mib = 1024**2
  if n >= gib:
    return f"{n / gib:.2f} GiB"
  if n >= mib:
    return f"{n / mib:.2f} MiB"
  return f"{n} B"


def render_markdown(results: list[dict[str, Any]], meta: dict[str, Any]) -> str:
  lines = [
    "# Live HF Zero-Weight Calibration Report",
    "",
    f"- Suite: `{meta['suite']}`",
    f"- Binary: `{meta['binary']}` (`{meta['binary_version']}`)",
    f"- Total: `{meta['passed']}/{meta['total']}` passed (`{meta['failed']}` failed, `{meta['skipped']}` skipped) in `{meta['elapsed_s']:.1f}s`",
    "",
    "| Case | Modality | Suite | Status | Graphs | Params (max) | Checkpoint (max) | Missing | Time |",
    "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
  ]
  for row in results:
    if row.get("negative"):
      lines.append(
        f"| `{row['id']}` | {row['modality']} | {row['suite']} | **{row['status']}** | neg (exit={row.get('exit_code', '-')}) | - | - | - | {row['elapsed_s']:.1f}s |"
      )
      continue
    graphs = row.get("graphs") or {}
    if not graphs:
      lines.append(
        f"| `{row['id']}` | {row['modality']} | {row['suite']} | **{row['status']}** | 0 | - | - | - | {row['elapsed_s']:.1f}s |"
      )
      continue
    max_params = max(g["full_param_count"] for g in graphs.values())
    sf_bytes = [
      g["safetensors_total_bytes"]
      for g in graphs.values()
      if g["safetensors_total_bytes"] is not None
    ]
    miss_vals = [
      g["missing_traced_weights_count"]
      for g in graphs.values()
      if g["missing_traced_weights_count"] is not None
    ]
    lines.append(
      f"| `{row['id']}` | {row['modality']} | {row['suite']} | **{row['status']}** | {len(graphs)} | {_fmt_count(max_params)} | {_fmt_bytes(max(sf_bytes) if sf_bytes else None)} | {max(miss_vals) if miss_vals else '-'} | {row['elapsed_s']:.1f}s |"
    )
  failures = [r for r in results if r["status"] == "FAIL"]
  if failures:
    lines.extend(["", "## Failures", ""])
    for fail in failures:
      lines.append(f"- **`{fail['id']}`** (`{fail['repo']}`):")
      for err in fail["errors"]:
        lines.append(f"  - {err}")
  return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Run live Hugging Face zero-weight golden calibration via the Rust CLI binary."
  )
  parser.add_argument(
    "--matrix",
    type=Path,
    default=DEFAULT_MATRIX,
    help=f"Path to calibration matrix JSON (default: {DEFAULT_MATRIX}).",
  )
  parser.add_argument(
    "--binary",
    default=None,
    help="Path to compiled Rust llm-dag-tracer binary (auto-detected if omitted).",
  )
  parser.add_argument(
    "--suite",
    choices=("smoke", "full", "gated", "modelscope", "all"),
    default="smoke",
    help="Which calibration suite to execute (default: smoke; full includes smoke+full).",
  )
  parser.add_argument(
    "--modality",
    action="append",
    default=None,
    help="Filter by modality (repeatable or comma-separated).",
  )
  parser.add_argument(
    "--case",
    action="append",
    default=None,
    help="Filter by specific case id (repeatable or comma-separated).",
  )
  parser.add_argument(
    "--update-baseline",
    action="store_true",
    help="Capture passing metrics back into the matrix JSON file.",
  )
  parser.add_argument(
    "--timeout",
    type=float,
    default=120.0,
    help="Per-case CLI timeout in seconds (default: 120).",
  )
  parser.add_argument(
    "--retries",
    type=int,
    default=1,
    help="Retries on transient network/timeout errors per case (default: 1; 0 disables retries).",
  )
  parser.add_argument(
    "--report-md",
    type=Path,
    default=None,
    help="Optional path to write Markdown report.",
  )
  parser.add_argument(
    "--report-json",
    type=Path,
    default=None,
    help="Optional path to write JSON report.",
  )
  return parser.parse_args(argv)


def _expand_csv(values: list[str] | None) -> set[str] | None:
  if not values:
    return None
  out: set[str] = set()
  for raw in values:
    for item in raw.split(","):
      token = item.strip()
      if token:
        out.add(token)
  return out or None


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  binary = find_rust_binary(args.binary)
  ver_proc = run_cli(binary, ["--version"], cwd=Path(tempfile.gettempdir()), timeout=10.0)
  binary_version = ver_proc.stdout.strip() or "unknown"

  matrix = json.loads(args.matrix.read_text(encoding="utf-8"))
  cases: list[dict[str, Any]] = matrix["cases"]
  selected = select_cases(
    cases,
    suite=args.suite,
    modalities=_expand_csv(args.modality),
    case_ids=_expand_csv(args.case),
  )
  if not selected:
    print("No calibration cases matched filters.", file=sys.stderr)
    return 2

  has_hf_token = has_hf_auth()
  results: list[dict[str, Any]] = []
  t0 = time.monotonic()

  for idx, case in enumerate(selected, start=1):
    if case["suite"] == "gated" and not has_hf_token:
      row = {
        "id": case["id"],
        "repo": report_repo(case["repo"]),
        "modality": case["modality"],
        "suite": case["suite"],
        "status": "SKIP",
        "elapsed_s": 0.0,
        "errors": ["HF token not set (HF_TOKEN / HUGGINGFACE_HUB_READ_TOKEN)"],
      }
      results.append(row)
      print(f"[{idx:02d}/{len(selected):02d}] SKIP {case['id']} ({row['repo']}) — HF token unset")
      continue

    row = run_case(
      binary,
      case,
      update_baseline=args.update_baseline,
      timeout=args.timeout,
      retries=max(0, args.retries),
    )
    results.append(row)
    tag = row["status"]
    detail = ""
    if row["errors"]:
      detail = f" — {'; '.join(row['errors'][:2])}"
    elif row.get("graphs"):
      detail = f" — {len(row['graphs'])} graph(s)"
    elif row.get("negative"):
      detail = f" — expected exit {row.get('exit_code')}"
    print(
      f"[{idx:02d}/{len(selected):02d}] {tag:4s} {case['id']:26s} ({row['elapsed_s']:5.1f}s){detail}",
      flush=True,
    )

  elapsed = time.monotonic() - t0
  passed = sum(1 for r in results if r["status"] == "PASS")
  failed = sum(1 for r in results if r["status"] == "FAIL")
  skipped = sum(1 for r in results if r["status"] == "SKIP")
  meta = {
    "suite": args.suite,
    "binary": binary.name,
    "binary_version": binary_version,
    "total": len(results),
    "passed": passed,
    "failed": failed,
    "skipped": skipped,
    "elapsed_s": round(elapsed, 2),
    "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
  }

  if args.update_baseline and passed > 0:
    matrix["updated_at"] = meta["generated_at"]
    matrix["binary_version"] = binary_version
    args.matrix.write_text(
      json.dumps(matrix, indent=2, ensure_ascii=False) + "\n",
      encoding="utf-8",
    )
    print(f"Updated baselines in {args.matrix}")

  if args.report_md is not None:
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(render_markdown(results, meta), encoding="utf-8")
  if args.report_json is not None:
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
      json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False) + "\n",
      encoding="utf-8",
    )

  print(f"\nSummary: {passed}/{len(results)} PASS, {failed} FAIL, {skipped} SKIP in {elapsed:.1f}s")
  return 1 if failed > 0 else 0


if __name__ == "__main__":
  raise SystemExit(main())
