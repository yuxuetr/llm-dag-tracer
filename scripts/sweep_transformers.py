#!/usr/bin/env python3
"""Offline sweep across built-in `transformers` architectures reporting compatibility and op counts."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import io
import json
import re
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

from llm_dag_tracer import list_builtin_architectures, resolve_builtin_arch_config, trace_model

_WORKER_RESULT_PREFIX = "__SWEEP_RESULT__"

_CONFIG_FIELD_PATTERNS = (
  "not nonetype",
  "nonetype",
  "must be set",
  "must be int",
  "must be a",
  "missing 1 required",
  "cannot be none",
  "is required",
  "should be greater than",
  "must be divisible",
)
_QUOTE_RE = re.compile(r"'[^']*'")


class _CaseTimeout(TimeoutError):
  pass


@contextlib.contextmanager
def _time_limit(seconds: int):
  if seconds <= 0 or not hasattr(signal, "SIGALRM"):
    yield
    return

  def _handler(_signum: int, _frame: Any) -> None:
    raise _CaseTimeout(f"timed out after {seconds}s")

  prev = signal.signal(signal.SIGALRM, _handler)
  signal.alarm(seconds)
  try:
    yield
  finally:
    signal.alarm(0)
    signal.signal(signal.SIGALRM, prev)


def _classify_failure(exc: Exception) -> str:
  msg = str(exc).lower()
  if isinstance(exc, (TypeError, ValueError)) and any(p in msg for p in _CONFIG_FIELD_PATTERNS):
    return "NEED_CONFIG_FIELD"
  if isinstance(exc, AssertionError) and ("config" in msg or "padding_idx" in msg):
    return "NEED_CONFIG_FIELD"
  return "UNSUPPORTED_OP"


def _signature(exc: Exception) -> str:
  first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
  # Collapse single-quoted class/type names slightly only in summary grouping if very specific.
  short = first_line[:140]
  return f"{type(exc).__name__}: {short}"


def _normalized_cluster_key(exc: Exception) -> str:
  first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
  norm = _QUOTE_RE.sub("'<X>'", first_line)[:120]
  return f"{type(exc).__name__}: {norm}"


_ALL_FAMILIES: tuple[str, ...] = (
  "causal-lm",
  "vlm",
  "seq2seq",
  "speech",
  "masked-lm",
  "vision",
)


def render_markdown(report: dict[str, Any]) -> str:
  s = report["summary"]
  lines = [
    f"# Built-In `transformers` Architecture Sweep (`{s['family']}`)",
    "",
    f"- Mode / Component / Granularity: `{s['mode']}` / `{s['component']}` / `{s['granularity']}` (`fold_layers={s['fold_layers']}`, `seq_len={s['seq_len']}`)",
    f"- Versions: `transformers {s['transformers_version']}`, `torch {s['torch_version']}`",
    f"- Total unique `model_type`s: **{s['total']}** (`{s['elapsed_s']:.1f}s`)",
    f"- `PASS`: **{s['pass']}** (`{100.0 * s['pass'] / max(1, s['total']):.1f}%`, `export_non_strict={s['export_non_strict']}`, `draft_export={s['draft_export']}`, `dynamic_dims={s['dynamic_dims']}`)",
    f"- `NEED_CONFIG_FIELD`: **{s['need_config_field']}**",
    f"- `UNSUPPORTED_OP`: **{s['unsupported_op']}**",
  ]
  if s.get("crashes", 0) > 0:
    lines.append(f"- `CRASH`: **{s['crashes']}**")
  fp = s.get("fold_parity")
  if isinstance(fp, dict):
    lines.append(
      f"- Fold parity (`fold` vs `unfold`): checked=**{fp['checked']}**, "
      f"ok=**{fp['ok']}**, mismatches=**{fp['mismatches']}**, "
      f"errors=**{fp['errors']}**, skipped=**{fp['skipped']}**"
    )
  lines.extend(
    [
      "",
      "## Failure Clusters (count desc)",
      "",
      "| Count | Status | Pattern | Sample `model_type`s |",
      "| ---: | --- | --- | --- |",
    ]
  )
  for cl in report["failure_clusters"]:
    samples = ", ".join(f"`{m}`" for m in cl["models"][:8])
    extra = f" (+{len(cl['models']) - 8})" if len(cl["models"]) > 8 else ""
    pat = cl["pattern"].replace("|", "\\|")
    lines.append(f"| {cl['count']} | `{cl['status']}` | `{pat}` | {samples}{extra} |")

  lines.extend(
    [
      "",
      f"## Top Base Operators (`{s['granularity']}` granularity, across {s['pass']} PASS archs)",
      "",
      "| Operator | Archs Using | Total Nodes |",
      "| --- | ---: | ---: |",
    ]
  )
  for op in report["op_distribution"][:40]:
    lines.append(f"| `{op['op']}` | {op['arch_count']} | {op['total_nodes']} |")

  lines.extend(
    [
      "",
      "## Failed Architectures",
      "",
      "| `model_type` | `class_name` | Status | Error |",
      "| --- | --- | --- | --- |",
    ]
  )
  for row in report["results"]:
    if row["status"] == "PASS":
      continue
    err = (row.get("error") or "").replace("|", "\\|")
    lines.append(f"| `{row['model_type']}` | `{row['class_name']}` | `{row['status']}` | `{err}` |")

  parity_issues = [
    row for row in report["results"] if row.get("fold_parity_status") in ("MISMATCH", "ERROR")
  ]
  if parity_issues:
    lines.extend(
      [
        "",
        "## Fold Parity Issues",
        "",
        "| `model_type` | `class_name` | Layers | Status | `param_diff` | `flops_diff` | Detail |",
        "| --- | --- | :---: | --- | ---: | ---: | --- |",
      ]
    )
    for row in parity_issues:
      layers = f"{row.get('traced_num_layers', '?')}/{row.get('original_num_layers', '?')}"
      p_status = row["fold_parity_status"]
      if p_status == "MISMATCH":
        p_diff = f"{int(row.get('param_diff', 0)):+d}"
        f_diff = f"{int(row.get('flops_diff', 0)):+d}"
        detail = "-"
      else:
        p_diff = "-"
        f_diff = "-"
        detail = f"`{(row.get('fold_parity_error') or '').replace('|', chr(92) + '|')}`"
      lines.append(
        f"| `{row['model_type']}` | `{row['class_name']}` | {layers} | "
        f"`{p_status}` | {p_diff} | {f_diff} | {detail} |"
      )

  return "\n".join(lines) + "\n"


def render_multi_family_markdown(bundle: dict[str, Any]) -> str:
  meta = bundle["meta"]
  lines = [
    "# Built-In `transformers` Multi-Family Architecture Sweep",
    "",
    f"- Mode / Component / Granularity: `{meta['mode']}` / `{meta['component']}` / `{meta['granularity']}` (`fold_layers={meta['fold_layers']}`, `seq_len={meta['seq_len']}`)",
    f"- Versions: `transformers {meta['transformers_version']}`, `torch {meta['torch_version']}`",
    f"- Total sweep wall time: `{meta['elapsed_s']:.1f}s`",
    "",
    "## Family Summary",
    "",
    "| Family | Total | PASS | Pass Rate | `non_strict` | `draft` | `dyn` | `NEED_CONFIG_FIELD` | `UNSUPPORTED_OP` | Unique Ops | Time |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ]
  for fam, rep in bundle["families"].items():
    s = rep["summary"]
    pct = 100.0 * s["pass"] / max(1, s["total"])
    lines.append(
      f"| `{fam}` | {s['total']} | **{s['pass']}** | {pct:.1f}% | {s['export_non_strict']} | "
      f"{s['draft_export']} | {s['dynamic_dims']} | {s['need_config_field']} | "
      f"{s['unsupported_op']} | {s['unique_ops']} | {s['elapsed_s']:.1f}s |"
    )

  uniq = bundle["unique_model_types"]
  u_pct = 100.0 * uniq["pass"] / max(1, uniq["total"])
  lines.extend(
    [
      "",
      f"- Deduplicated across all 6 families: **{uniq['pass']}/{uniq['total']} ({u_pct:.1f}%)** unique `model_type`s pass in at least one family.",
      "",
      f"## Top Base Operators Across All Families (`{meta['granularity']}` granularity)",
      "",
      "| Operator | Unique Archs | Total Nodes |",
      "| --- | ---: | ---: |",
    ]
  )
  for op in bundle["op_distribution"][:40]:
    lines.append(f"| `{op['op']}` | {op['arch_count']} | {op['total_nodes']} |")

  lines.extend(
    [
      "",
      "## Per-Family Remaining Failure Clusters",
      "",
    ]
  )
  for fam, rep in bundle["families"].items():
    s = rep["summary"]
    fail_n = s["total"] - s["pass"]
    lines.append(f"### `{fam}` ({s['pass']}/{s['total']} PASS, {fail_n} failed)")
    lines.append("")
    if not rep["failure_clusters"]:
      lines.append("All architectures passed.")
      lines.append("")
      continue
    lines.append("| Count | Status | Pattern | Sample `model_type`s |")
    lines.append("| ---: | --- | --- | --- |")
    for cl in rep["failure_clusters"]:
      samples = ", ".join(f"`{m}`" for m in cl["models"][:8])
      extra = f" (+{len(cl['models']) - 8})" if len(cl["models"]) > 8 else ""
      pat = cl["pattern"].replace("|", "\\|")
      lines.append(f"| {cl['count']} | `{cl['status']}` | `{pat}` | {samples}{extra} |")
    lines.append("")

  return "\n".join(lines) + "\n"


def _trace_single_entry(
  mt: str,
  cls_name: str,
  entry_family: str,
  *,
  mode: str,
  component: str,
  granularity: str,
  seq_len: int,
  cache_len: int,
  fold_layers: bool,
  timeout: int,
  check_fold_parity: bool = False,
  parity_max_layers: int = 0,
) -> tuple[dict[str, Any], str | None]:
  one_t0 = time.monotonic()
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
      with (
        _time_limit(timeout),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
      ):
        cfg, _ = resolve_builtin_arch_config(mt, family=entry_family)  # type: ignore[arg-type]
        ir = trace_model(
          cfg,
          mode=mode,  # type: ignore[arg-type]
          component=component,
          granularity=granularity,  # type: ignore[arg-type]
          seq_len=seq_len,
          cache_len=cache_len,
          fold_layers=fold_layers,
          enrich=False,
        )
      has_dyn = any(-1 in t.shape for n in ir.nodes for t in n.outputs)
      row: dict[str, Any] = {
        "model_type": mt,
        "class_name": cls_name,
        "component": ir.model.component,
        "status": "PASS",
        "export_strategy": ir.trace.export_strategy,
        "has_dynamic_dims": has_dyn,
        "folded": ir.layer_folding.folded,
        "original_num_layers": ir.layer_folding.original_num_layers,
        "traced_num_layers": ir.layer_folding.traced_num_layers,
        "num_ops": ir.summary.num_ops,
        "full_param_count": ir.summary.full_param_count,
        "full_flops": ir.summary.full_flops,
        "op_counts": dict(ir.summary.op_counts),
      }
      if check_fold_parity and ir.layer_folding.folded:
        if parity_max_layers > 0 and ir.layer_folding.original_num_layers > parity_max_layers:
          row["fold_parity_status"] = "SKIPPED"
        else:
          try:
            with (
              _time_limit(timeout),
              contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(io.StringIO()),
            ):
              cfg_unfolded, _ = resolve_builtin_arch_config(mt, family=entry_family)  # type: ignore[arg-type]
              unfolded = trace_model(
                cfg_unfolded,
                mode=mode,  # type: ignore[arg-type]
                component=component,
                granularity=granularity,  # type: ignore[arg-type]
                seq_len=seq_len,
                cache_len=cache_len,
                fold_layers=False,
                enrich=False,
              )
            p_diff = ir.summary.full_param_count - unfolded.summary.full_param_count
            f_diff = ir.summary.full_flops - unfolded.summary.full_flops
            row["param_diff"] = p_diff
            row["flops_diff"] = f_diff
            row["fold_parity_status"] = "OK" if (p_diff == 0 and f_diff == 0) else "MISMATCH"
          except Exception as pexc:  # noqa: BLE001
            row["fold_parity_status"] = "ERROR"
            row["fold_parity_error"] = _signature(pexc)
      row["elapsed_s"] = round(time.monotonic() - one_t0, 3)
      return row, None
    except Exception as exc:  # noqa: BLE001
      status = _classify_failure(exc)
      row = {
        "model_type": mt,
        "class_name": cls_name,
        "status": status,
        "error": _signature(exc),
        "elapsed_s": round(time.monotonic() - one_t0, 3),
      }
      return row, _normalized_cluster_key(exc)


def _parse_worker_subprocess_result(
  mt: str,
  cls_name: str,
  *,
  returncode: int,
  stdout: str,
  elapsed_s: float,
) -> tuple[dict[str, Any], str | None]:
  if returncode != 0:
    msg = f"SubprocessCrash: worker exited with code {returncode}"
    return (
      {
        "model_type": mt,
        "class_name": cls_name,
        "status": "UNSUPPORTED_OP",
        "crashed": True,
        "error": msg,
        "elapsed_s": round(elapsed_s, 3),
      },
      msg,
    )
  for line in reversed(stdout.splitlines()):
    if line.startswith(_WORKER_RESULT_PREFIX):
      payload = json.loads(line[len(_WORKER_RESULT_PREFIX) :])
      return payload["row"], payload.get("cluster")
  msg = "SubprocessCrash: worker emitted no result JSON"
  return (
    {
      "model_type": mt,
      "class_name": cls_name,
      "status": "UNSUPPORTED_OP",
      "crashed": True,
      "error": msg,
      "elapsed_s": round(elapsed_s, 3),
    },
    msg,
  )


def _trace_single_entry_subprocess(
  mt: str,
  cls_name: str,
  entry_family: str,
  *,
  mode: str,
  component: str,
  granularity: str,
  seq_len: int,
  cache_len: int,
  fold_layers: bool,
  timeout: int,
  check_fold_parity: bool,
  parity_max_layers: int,
) -> tuple[dict[str, Any], str | None]:
  spec = {
    "mt": mt,
    "cls_name": cls_name,
    "entry_family": entry_family,
    "mode": mode,
    "component": component,
    "granularity": granularity,
    "seq_len": seq_len,
    "cache_len": cache_len,
    "fold_layers": fold_layers,
    "timeout": timeout,
    "check_fold_parity": check_fold_parity,
    "parity_max_layers": parity_max_layers,
  }
  # Allow generous wall headroom for interpreter startup + optional unfolded parity trace.
  proc_timeout: float | None = None
  if timeout > 0:
    proc_timeout = float(timeout * (2 if check_fold_parity else 1) + 20)
  t0 = time.monotonic()
  try:
    proc = subprocess.run(
      [sys.executable, str(Path(__file__).resolve()), "--_worker-spec", json.dumps(spec)],
      capture_output=True,
      text=True,
      timeout=proc_timeout,
      check=False,
    )
  except subprocess.TimeoutExpired:
    cluster = "TimeoutExpired: subprocess timed out"
    return (
      {
        "model_type": mt,
        "class_name": cls_name,
        "status": "UNSUPPORTED_OP",
        "error": f"{cluster} after {proc_timeout:.0f}s",
        "elapsed_s": round(time.monotonic() - t0, 3),
      },
      cluster,
    )
  return _parse_worker_subprocess_result(
    mt,
    cls_name,
    returncode=proc.returncode,
    stdout=proc.stdout,
    elapsed_s=time.monotonic() - t0,
  )


def _sweep_family(
  family: str,
  *,
  mode: str,
  component: str,
  granularity: str,
  seq_len: int,
  cache_len: int,
  fold_layers: bool,
  timeout: int,
  limit: int,
  transformers_version: str,
  torch_version: str,
  use_subprocess: bool = False,
  workers: int = 1,
  check_fold_parity: bool = False,
  parity_max_layers: int = 0,
) -> dict[str, Any]:
  raw_entries = list_builtin_architectures(family=family)  # type: ignore[arg-type]
  seen_mt: set[str] = set()
  entries: list[dict[str, Any]] = []
  for item in raw_entries:
    mt = item["model_type"]
    if mt in seen_mt:
      continue
    seen_mt.add(mt)
    entries.append(item)
  if limit > 0:
    entries = entries[:limit]

  results: list[dict[str, Any]] = []
  op_total_nodes: dict[str, int] = collections.Counter()
  op_arch_count: dict[str, int] = collections.Counter()
  cluster_models: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
  counts = collections.Counter()
  strategies = collections.Counter()
  dyn_count = 0
  crash_count = 0
  parity_counts = collections.Counter()

  t0 = time.monotonic()

  def _run_item(entry: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    mt = entry["model_type"]
    cls_name = entry["class_name"]
    entry_family = family if family != "all" else entry["families"][0]
    runner = _trace_single_entry_subprocess if use_subprocess else _trace_single_entry
    return runner(
      mt,
      cls_name,
      entry_family,
      mode=mode,
      component=component,
      granularity=granularity,
      seq_len=seq_len,
      cache_len=cache_len,
      fold_layers=fold_layers,
      timeout=timeout,
      check_fold_parity=check_fold_parity,
      parity_max_layers=parity_max_layers,
    )

  if use_subprocess and workers > 1 and len(entries) > 1:
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
      outcomes = list(pool.map(_run_item, entries))
  else:
    outcomes = [_run_item(entry) for entry in entries]

  for row, cluster_key in outcomes:
    results.append(row)
    status = row["status"]
    counts[status] += 1
    if status == "PASS":
      if row.get("has_dynamic_dims"):
        dyn_count += 1
      strategies[row["export_strategy"]] += 1
      for op_name, cnt in row.get("op_counts", {}).items():
        op_total_nodes[op_name] += cnt
        op_arch_count[op_name] += 1
      p_status = row.get("fold_parity_status")
      if p_status in ("OK", "MISMATCH", "ERROR", "SKIPPED"):
        parity_counts[p_status] += 1
    else:
      if row.get("crashed"):
        crash_count += 1
      if cluster_key is not None:
        cluster_models[(status, cluster_key)].append(row["model_type"])

  elapsed = time.monotonic() - t0
  clusters = [
    {"status": st, "pattern": pat, "count": len(mods), "models": mods}
    for (st, pat), mods in sorted(cluster_models.items(), key=lambda kv: (-len(kv[1]), kv[0]))
  ]
  op_dist = [
    {"op": op_name, "arch_count": op_arch_count[op_name], "total_nodes": total}
    for op_name, total in sorted(
      op_total_nodes.items(), key=lambda kv: (-op_arch_count[kv[0]], -kv[1], kv[0])
    )
  ]
  summary: dict[str, Any] = {
    "family": family,
    "mode": mode,
    "component": component,
    "granularity": granularity,
    "fold_layers": fold_layers,
    "seq_len": seq_len,
    "transformers_version": transformers_version,
    "torch_version": torch_version,
    "total": len(entries),
    "pass": counts["PASS"],
    "export_non_strict": strategies["export_non_strict"],
    "draft_export": strategies["draft_export"],
    "dynamic_dims": dyn_count,
    "need_config_field": counts["NEED_CONFIG_FIELD"],
    "unsupported_op": counts["UNSUPPORTED_OP"],
    "crashes": crash_count,
    "unique_ops": len(op_dist),
    "elapsed_s": round(elapsed, 2),
  }
  if check_fold_parity:
    summary["fold_parity"] = {
      "checked": parity_counts["OK"] + parity_counts["MISMATCH"],
      "ok": parity_counts["OK"],
      "mismatches": parity_counts["MISMATCH"],
      "errors": parity_counts["ERROR"],
      "skipped": parity_counts["SKIPPED"],
    }
  return {
    "summary": summary,
    "failure_clusters": clusters,
    "op_distribution": op_dist,
    "results": results,
  }


_LOCAL_PATH_RE = re.compile(r"/(?:Users|home)/[^'\s]+")


def _md_esc(text: str) -> str:
  cleaned = text.replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()
  return _LOCAL_PATH_RE.sub("<local-path>", cleaned)


def _md_code_span(text: str) -> str:
  cleaned = _md_esc(text)
  if "`" not in cleaned:
    return f"`{cleaned}`"
  fence = "``"
  while fence in cleaned:
    fence += "`"
  if cleaned.startswith("`") or cleaned.endswith("`"):
    return f"{fence} {cleaned} {fence}"
  return f"{fence}{cleaned}{fence}"


def _fmt_params(n: int | None) -> str:
  if not isinstance(n, int) or n <= 0:
    return "-"
  if n >= 1_000_000_000:
    return f"{n / 1_000_000_000:.2f}B"
  if n >= 1_000_000:
    return f"{n / 1_000_000:.1f}M"
  if n >= 1_000:
    return f"{n / 1_000:.1f}K"
  return str(n)


def _fmt_flops(n: int | None) -> str:
  if not isinstance(n, int) or n < 0:
    return "-"
  if n == 0:
    return "0"
  if n >= 1_000_000_000_000:
    return f"{n / 1_000_000_000_000:.2f}T"
  if n >= 1_000_000_000:
    return f"{n / 1_000_000_000:.2f}G"
  if n >= 1_000_000:
    return f"{n / 1_000_000:.1f}M"
  if n >= 1_000:
    return f"{n / 1_000:.1f}K"
  return str(n)


def _classify_op(op: str) -> str:
  if op in {
    "aten.linear.default",
    "aten.matmul.default",
    "aten.mm.default",
    "aten.bmm.default",
    "aten.addmm.default",
    "aten.baddbmm.default",
    "aten.einsum.default",
    "aten.lstm.input",
    "torch._ops.transformers.grouped_mm_fallback.default",
  }:
    return "MatMul / Linear / MoE"
  if "scaled_dot_product_attention" in op or "scaled_dot_product_flash_attention" in op:
    return "Attention (SDPA)"
  if any(
    k in op
    for k in ("conv1d", "conv2d", "conv3d", "convolution", "pool", "upsample", "im2col", "col2im")
  ):
    return "Conv / Pool / Upsample"
  if any(
    k in op
    for k in (
      "layer_norm",
      "batch_norm",
      "group_norm",
      "rms_norm",
      "linalg_vector_norm",
      "_weight_norm",
    )
  ):
    return "Normalization"
  if any(
    k in op
    for k in (
      "silu",
      "gelu",
      "relu",
      "sigmoid",
      "tanh",
      "softplus",
      "glu",
      "hardtanh",
      "hardswish",
      "hardsigmoid",
      "dropout",
      "softmax",
      "logsumexp",
    )
  ):
    return "Activation / Softmax / Dropout"
  if any(
    k in op
    for k in (
      "embedding",
      "index",
      "gather",
      "scatter",
      "topk",
      "sort",
      "searchsorted",
      "histc",
      "where",
      "masked_fill",
    )
  ):
    return "Embedding / Index / Scatter / TopK"
  if any(k in op for k in ("view_as_complex", "view_as_real", "polar", "fft_", "real.default")):
    return "Complex / FFT"
  if any(
    k in op
    for k in (
      "view",
      "reshape",
      "transpose",
      "permute",
      "unsqueeze",
      "squeeze",
      "expand",
      "repeat",
      "contiguous",
      "slice",
      "select",
      "chunk",
      "split",
      "cat",
      "concat",
      "stack",
      "unbind",
      "flatten",
      "unflatten",
      "pad",
      "roll",
      "flip",
      "unfold",
      "numpy_T",
      "atleast_2d",
      "aten.t.default",
      "tril",
      "triu",
    )
  ):
    return "Shape / Slice / Concat / Pad"
  if any(
    k in op
    for k in (
      "add.",
      "add_.",
      "sub.",
      "sub_.",
      "rsub.",
      "mul.",
      "mul_.",
      "multiply",
      "div.",
      "div_.",
      "floor_divide",
      "remainder",
      "fmod",
      "neg.",
      "abs.",
      "abs_.",
      "pow.",
      "square",
      "sqrt",
      "rsqrt",
      "reciprocal",
      "exp.",
      "expm1",
      "log.",
      "log1p",
      "cos.",
      "sin.",
      "acos",
      "clamp",
      "floor.",
      "ceil.",
      "round.",
      "copysign",
      "sign.",
      "diff.",
    )
  ):
    return "Elementwise / Trig / RoPE"
  if any(
    k in op
    for k in (
      "mean.",
      "sum.",
      "prod.",
      "cumsum",
      "cummax",
      "max.",
      "maximum",
      "amax",
      "min.",
      "minimum",
      "amin",
      "std.",
      "var.",
      "all.dim",
      "all.default",
      "any.dim",
      "_is_all_true",
    )
  ):
    return "Reduction / Cumsum / Extrema"
  if any(
    k in op
    for k in (
      "__and__",
      "__or__",
      "__xor__",
      "bitwise_",
      "logical_",
      ".eq.",
      ".ne.",
      ".lt.",
      ".le.",
      ".gt.",
      ".ge.",
    )
  ):
    return "Compare / Logic / Bitwise"
  if any(
    k in op
    for k in (
      "arange",
      "linspace",
      "zeros",
      "ones",
      "empty",
      "full",
      "eye",
      "scalar_tensor",
      "uniform_",
      "normal_",
      "bernoulli",
      "aten.to.",
      "type_as",
      "copy_",
      "detach_",
      "clone",
      "lift_fresh",
    )
  ):
    return "Creation / Cast / Copy"
  if op.startswith("torch."):
    return "Higher-Order / Functorch"
  return "Other"


def _format_lerobot_policies_md() -> str:
  from llm_dag_tracer.lerobot_loader import SUPPORTED_LEROBOT_POLICIES

  return "、".join(f"`{p}`" for p in sorted(SUPPORTED_LEROBOT_POLICIES))


def _has_analytic_flops(op: str) -> str:
  if op.startswith(
    (
      "aten.linear.",
      "aten.addmm.",
      "aten.baddbmm.",
      "aten.mm.",
      "aten.bmm.",
      "aten.matmul.",
      "aten.einsum.",
      "aten.lstm.input",
      "aten.conv1d.",
      "aten.conv2d.",
      "aten.conv3d.",
      "aten.convolution.",
      "aten.conv_transpose1d.",
      "aten.conv_transpose2d.",
      "aten.conv_transpose3d.",
    )
  ):
    return "Yes"
  if "scaled_dot_product_attention" in op or "scaled_dot_product_flash_attention" in op:
    return "Yes"
  return "No (0)"


def _count_unescaped_pipes(line: str) -> int:
  count = 0
  escaped = False
  for ch in line:
    if escaped:
      escaped = False
      continue
    if ch == "\\":
      escaped = True
      continue
    if ch == "|":
      count += 1
  return count


def _assert_uniform_markdown_tables(content: str) -> None:
  expected: int | None = None
  for lineno, line in enumerate(content.splitlines(), 1):
    if line.startswith("|") and line.endswith("|"):
      cols = _count_unescaped_pipes(line)
      if expected is None:
        expected = cols
      elif cols != expected:
        raise ValueError(
          f"Non-uniform Markdown table column count at line {lineno}: got {cols}, expected {expected}"
        )
    else:
      expected = None


def render_inventory_markdown(bundle: dict[str, Any]) -> str:
  """Renders a sanitized, repo-relative operator & architecture inventory from an all-families bundle."""
  meta = bundle["meta"]
  families = bundle["families"]
  op_dist = bundle["op_distribution"]

  by_mt: dict[str, list[tuple[str, dict[str, Any]]]] = {}
  raw_total = raw_pass = raw_fail = 0
  for fam in _ALL_FAMILIES:
    for r in families[fam]["results"]:
      raw_total += 1
      if r["status"] == "PASS":
        raw_pass += 1
      else:
        raw_fail += 1
      by_mt.setdefault(r["model_type"], []).append((fam, r))

  pass_mts = sorted(
    mt for mt, items in by_mt.items() if any(r["status"] == "PASS" for _, r in items)
  )
  fail_mts = sorted(
    mt for mt, items in by_mt.items() if all(r["status"] != "PASS" for _, r in items)
  )
  partial_mts = sorted(
    mt
    for mt, items in by_mt.items()
    if any(r["status"] == "PASS" for _, r in items) and any(r["status"] != "PASS" for _, r in items)
  )

  op_families: dict[str, list[str]] = {}
  for fam in _ALL_FAMILIES:
    for row in families[fam]["op_distribution"]:
      op_families.setdefault(row["op"], []).append(fam)

  partial_note = (
    f"（其中 `{len(partial_mts)}` 个在部分家族通过、另一家族未通过："
    + "、".join(f"`{m}`" for m in partial_mts)
    + "）"
    if partial_mts
    else ""
  )
  total_draft = sum(int(families[f]["summary"]["draft_export"]) for f in _ALL_FAMILIES)
  lines: list[str] = [
    "# `llm-dag-tracer` 基础算子与架构全量清单",
    "",
    (
      f"- **扫描配置**：`mode={meta['mode']}` / `component={meta['component']}` / "
      f"`granularity={meta['granularity']}` / `fold_layers={meta['fold_layers']}` / "
      f"`seq_len={meta['seq_len']}`"
    ),
    (
      f"- **依赖版本**：`transformers {meta['transformers_version']}`、`torch {meta['torch_version']}`"
      f"（总耗时 `{meta['elapsed_s']:.1f}s`）"
    ),
    (
      f"- **内置 `transformers` 6 家族汇总**：去重 **`{len(pass_mts)} / {len(by_mt)}` "
      f"({len(pass_mts) * 100 / max(1, len(by_mt)):.1f}%)** 唯一 `model_type` 通过"
      f"{partial_note}，**`{len(fail_mts)}`** 个在所有所属家族均未通过；"
      f"原始 `(family, model_type)` 条目 `{raw_pass} PASS + {raw_fail} FAIL = {raw_total}`，"
      f"`{total_draft}` 次 `draft_export`。"
    ),
    (
      f"- **实测唯一基础算子**：**`{len(op_dist)}`** 个 ATen / PyTorch 高阶算子"
      "（不含 `diffusers` 3D VAE / 音频 Codec 动态导出的 `conv3d`、`conv_transpose1d..3d`）。"
    ),
    (
      "- **数据来源**：`scripts/sweep_transformers.py --all-families --granularity aten --mode prefill`、"
      "[transformers_sweep.md](transformers_sweep.md)、[causal_lm_sweep.md](causal_lm_sweep.md)、"
      "[multimode_sweep.md](multimode_sweep.md)、"
      "[tracer.py](../src/llm_dag_tracer/tracer.py)、"
      "[meta_loader.py](../src/llm_dag_tracer/meta_loader.py)、"
      "[diffusers_loader.py](../src/llm_dag_tracer/diffusers_loader.py)、"
      "[lerobot_loader.py](../src/llm_dag_tracer/lerobot_loader.py)"
    ),
    "",
    "## 1. 家族总览",
    "",
    "| 家族 | 总数 | PASS | 通过率 | `non_strict` | `draft` | `dyn` | `NEED_CONFIG_FIELD` | `UNSUPPORTED_OP` | 唯一算子 | 耗时 |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
  ]
  for fam in _ALL_FAMILIES:
    s = families[fam]["summary"]
    rate = s["pass"] * 100 / max(1, s["total"])
    lines.append(
      f"| `{fam}` | {s['total']} | **{s['pass']}** | {rate:.1f}% | "
      f"{s['export_non_strict']} | {s['draft_export']} | {s['dynamic_dims']} | "
      f"{s['need_config_field']} | {s['unsupported_op']} | {s['unique_ops']} | {s['elapsed_s']:.1f}s |"
    )

  lines.extend(
    [
      "",
      "## 2. 显式算子规则与非 `transformers` 模态架构",
      "",
      (
        "- **叶子模块折叠（`--granularity module`，[tracer.py](../src/llm_dag_tracer/tracer.py)）**："
        "`nn.Linear`、`nn.Embedding`、`nn.Conv1d`（含 `ParametrizedConv1d`）、`nn.Conv2d`、`nn.Conv3d`、"
        "`nn.ConvTranspose1d`（含 `ParametrizedConvTranspose1d`）、`nn.ConvTranspose2d`、`nn.ConvTranspose3d`。"
      ),
      (
        "- **透传消除与高阶子图内联（[tracer.py](../src/llm_dag_tracer/tracer.py)）**："
        "`aten.detach.default`、`aten.alias.default`、`aten.lift_fresh_copy.default`、`aten.clone.default`；"
        "递归展开 `torch.ops.higher_order.wrap_with_set_grad_enabled` 纯推理子图。"
      ),
      (
        "- **解析 FLOPs（`2 * MACs`，[tracer.py](../src/llm_dag_tracer/tracer.py)）**："
        "`nn.Linear` / `aten.linear.*`、`aten.addmm.*`、`aten.baddbmm.*`、`aten.mm.*`、`aten.bmm.*`、"
        "`aten.matmul.*`、`aten.einsum.*`（双操作数收缩）、`aten.lstm.input`、"
        "`scaled_dot_product_attention` / `scaled_dot_product_flash_attention`、"
        "`Conv1d..3d` / `aten.convolution.*`、`ConvTranspose1d..3d`。"
      ),
      (
        "- **神经音频 Codec（[meta_loader.py](../src/llm_dag_tracer/meta_loader.py)）**："
        "`dac`、`encodec`、`mimi`（含 `mimi_encoder`、`mimi_decoder`）、`xcodec`、`xcodec2`。"
      ),
      (
        "- **`diffusers` 显式支持类（[diffusers_loader.py](../src/llm_dag_tracer/diffusers_loader.py)）**："
        "`UNet2DConditionModel`、`ControlNetModel`、`SD3Transformer2DModel`、`FluxTransformer2DModel`、`Flux2Transformer2DModel`、"
        "`SanaTransformer2DModel`、`PixArtTransformer2DModel`（含旧别名 `Transformer2DModel`）、`QwenImageTransformer2DModel`、"
        "`WanTransformer3DModel`、`CogVideoXTransformer3DModel`、`HunyuanVideoTransformer3DModel`、`LTXVideoTransformer3DModel`、"
        "`StableAudioDiTModel`、`StableAudioProjectionModel`；2D VAE（`Autoencoder*`、`ConsistencyDecoderVAE`、`AsymmetricAutoencoderKL`、`TinyAutoencoderKL`）；"
        "3D 视频 VAE（`AutoencoderKLWan`、`AutoencoderKLCogVideoX`、`AutoencoderKLHunyuanVideo`、`AutoencoderKLLTXVideo`、`AutoencoderKLMochi`、`AutoencoderKLAllegro`、`AutoencoderKLCosmos`）；"
        "1D 音频 VAE（`AutoencoderOobleck`）；内嵌 `transformers` 文本编码器。"
      ),
      (
        "- **`lerobot` 策略（[lerobot_loader.py](../src/llm_dag_tracer/lerobot_loader.py)）**："
        + _format_lerobot_policies_md()
        + "。"
      ),
      "- **扩展路径**：`auto_map` 自定义 `modeling_*.py`（`--trust-remote-code`）、自定义 VLA 零代码内联子配置回退（`OpenVLA` / `SpatialVLA`）、PEFT/LoRA/DoRA 适配器挂载。",
      "",
      f"## 3. 全量通过的 `model_type` 名单（共 {len(pass_mts)} 个，去重）",
      "",
      "> 说明：若同一 `model_type` 在多个家族中均通过，默认展示其按 "
      "`causal-lm → vlm → seq2seq → speech → masked-lm → vision` 顺序的首个通过条目指标，并在「通过家族」列列出全部通过家族。"
      + (
        "带 `*` 标记的 "
        + "、".join(f"`{m}`" for m in partial_mts)
        + " 在另一家族失败（详见第 4 节附表）。"
        if partial_mts
        else ""
      ),
      "",
      "| # | `model_type` | 代表类名 | 通过家族 | 组件 | 层折叠 (`traced/orig`) | ATen 节点 | 全量参数 | 全量 FLOPs | 动态维 |",
      "| ---: | --- | --- | --- | --- | :---: | ---: | ---: | ---: | :---: |",
    ]
  )
  for idx, mt in enumerate(pass_mts, 1):
    items = by_mt[mt]
    pass_items = [(f, r) for f, r in items if r["status"] == "PASS"]
    fail_items = [(f, r) for f, r in items if r["status"] != "PASS"]
    _, rep = pass_items[0]
    fams_str = ", ".join(f"`{f}`" for f, _ in pass_items)
    mt_label = f"`{mt}`*" if fail_items else f"`{mt}`"
    orig_l = rep.get("original_num_layers")
    tr_l = rep.get("traced_num_layers")
    if rep.get("folded"):
      fold_str = f"Y ({tr_l}/{orig_l})"
    else:
      fold_str = f"N ({tr_l}/{orig_l})" if orig_l else "N"
    dyn_str = "Y" if rep.get("has_dynamic_dims") else "N"
    lines.append(
      f"| {idx} | {mt_label} | `{_md_esc(rep['class_name'])}` | {fams_str} | `{rep['component']}` | "
      f"{fold_str} | {rep['num_ops']} | {_fmt_params(rep.get('full_param_count'))} | "
      f"{_fmt_flops(rep.get('full_flops'))} | {dyn_str} |"
    )

  lines.extend(
    [
      "",
      f"## 4. 未通过的 `model_type` 及原因（共 {len(fail_mts)} 个去重项）",
      "",
      "| # | `model_type` | 所属家族 | 类名 | 状态 | 错误信息 |",
      "| ---: | --- | --- | --- | --- | --- |",
    ]
  )
  for idx, mt in enumerate(fail_mts, 1):
    items = by_mt[mt]
    fams_str = ", ".join(f"`{f}`" for f, _ in items)
    cls_str = ", ".join(f"`{_md_esc(c)}`" for c in dict.fromkeys(r["class_name"] for _, r in items))
    status_str = ", ".join(f"`{s}`" for s in dict.fromkeys(r["status"] for _, r in items))
    unique_errs = list(dict.fromkeys(r.get("error", "").strip() for _, r in items))
    err_joined = " ; ".join(
      (f"[{f}] {r.get('error', '').strip()}" for f, r in items)
      if len(unique_errs) > 1
      else unique_errs
    )
    lines.append(
      f"| {idx} | `{mt}` | {fams_str} | {cls_str} | {status_str} | {_md_code_span(err_joined)} |"
    )

  lines.extend(
    [
      "",
      f"### 4.1 跨家族部分失败附表（{len(partial_mts)} 个，已计入 {len(pass_mts)} 通过）",
      "",
      "| `model_type` | 通过家族 | 失败家族 | 失败类名 | 状态 | 错误信息 |",
      "| --- | --- | --- | --- | --- | --- |",
    ]
  )
  for mt in partial_mts:
    items = by_mt[mt]
    ok_fams = ", ".join(f"`{f}`" for f, r in items if r["status"] == "PASS")
    for f, r in items:
      if r["status"] != "PASS":
        lines.append(
          f"| `{mt}` | {ok_fams} | `{f}` | `{_md_esc(r['class_name'])}` | "
          f"`{r['status']}` | {_md_code_span(r.get('error', ''))} |"
        )

  cat_counts: dict[str, int] = {}
  cat_nodes: dict[str, int] = {}
  for row in op_dist:
    c = _classify_op(row["op"])
    cat_counts[c] = cat_counts.get(c, 0) + 1
    cat_nodes[c] = cat_nodes.get(c, 0) + int(row["total_nodes"])

  lines.extend(
    [
      "",
      f"## 5. 全量 {len(op_dist)} 个 ATen 基础算子逐条频次表",
      "",
      "### 5.1 类别汇总",
      "",
      "| 类别 | 唯一算子数 | 总节点数 |",
      "| --- | ---: | ---: |",
    ]
  )
  for cat, cnt in sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0])):
    lines.append(f"| {cat} | {cnt} | {cat_nodes[cat]:,} |")
  lines.extend(
    [
      f"| **合计** | **{sum(cat_counts.values())}** | **{sum(cat_nodes.values()):,}** |",
      "",
      "### 5.2 逐条明细（按覆盖唯一架构数降序）",
      "",
      "| # | 算子 | 类别 | 解析 FLOPs | 覆盖唯一架构 | 总节点数 | 出现家族 |",
      "| ---: | --- | --- | :---: | ---: | ---: | --- |",
    ]
  )
  for idx, row in enumerate(op_dist, 1):
    op = row["op"]
    fams = ", ".join(f"`{f}`" for f in op_families.get(op, []))
    lines.append(
      f"| {idx} | `{_md_esc(op)}` | {_classify_op(op)} | {_has_analytic_flops(op)} | "
      f"{row['arch_count']} | {row['total_nodes']:,} | {fams} |"
    )
  lines.append("")

  content = "\n".join(lines)
  _assert_uniform_markdown_tables(content)
  return content


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Sweep built-in transformers architectures on meta device."
  )
  parser.add_argument(
    "--family",
    choices=("causal-lm", "seq2seq", "masked-lm", "vlm", "speech", "vision", "all"),
    default="causal-lm",
  )
  parser.add_argument(
    "--all-families",
    action="store_true",
    help="Sweep each of the 6 families independently and emit a unified summary report.",
  )
  parser.add_argument("--component", default="auto", help="Component selector (default: auto).")
  parser.add_argument("--mode", choices=("prefill", "decode"), default="prefill")
  parser.add_argument("--granularity", choices=("aten", "module"), default="aten")
  parser.add_argument("--seq-len", type=int, default=8)
  parser.add_argument("--cache-len", type=int, default=16)
  parser.add_argument("--no-fold-layers", action="store_true")
  parser.add_argument(
    "--subprocess",
    action="store_true",
    help="Isolate each architecture in a fresh child Python process (guards against in-process torch.export crashes).",
  )
  parser.add_argument(
    "--workers",
    type=int,
    default=4,
    help="Max concurrent child processes when --subprocess is enabled (default: 4).",
  )
  parser.add_argument(
    "--check-fold-parity",
    action="store_true",
    help="For each folded PASS architecture, also trace with fold_layers=False and report param/FLOPs diffs.",
  )
  parser.add_argument(
    "--parity-max-layers",
    type=int,
    default=0,
    help="Skip unfolded parity checks when original_num_layers exceeds N (0 = no cap).",
  )
  parser.add_argument("--timeout", type=int, default=20, help="Per-arch SIGALRM timeout (s).")
  parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of archs.")
  parser.add_argument("--_worker-spec", default=None, help=argparse.SUPPRESS)
  parser.add_argument("--report-json", type=Path, default=None)
  parser.add_argument("--report-md", type=Path, default=None)
  parser.add_argument(
    "--causal-lm-md",
    type=Path,
    default=None,
    help="When --all-families is set, also write the standalone causal-lm markdown snapshot here.",
  )
  parser.add_argument(
    "--inventory-md",
    type=Path,
    default=None,
    help="When --all-families (or --from-json) is set, write the full sanitized operator/architecture inventory here.",
  )
  parser.add_argument(
    "--from-json",
    type=Path,
    default=None,
    help="Render --report-md / --causal-lm-md / --inventory-md directly from an existing all-families JSON bundle.",
  )
  return parser.parse_args(argv)


def _format_parity_suffix(summary: dict[str, Any]) -> str:
  parts: list[str] = []
  if summary.get("crashes", 0) > 0:
    parts.append(f"crashes={summary['crashes']}")
  fp = summary.get("fold_parity")
  if isinstance(fp, dict):
    parts.append(
      f"parity={fp['ok']}/{fp['checked']}(mismatch={fp['mismatches']},err={fp['errors']},skip={fp['skipped']})"
    )
  return (" | " + " | ".join(parts)) if parts else ""


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  if args._worker_spec is not None:
    spec = json.loads(args._worker_spec)
    row, cluster = _trace_single_entry(
      spec["mt"],
      spec["cls_name"],
      spec["entry_family"],
      mode=spec["mode"],
      component=spec["component"],
      granularity=spec["granularity"],
      seq_len=spec["seq_len"],
      cache_len=spec["cache_len"],
      fold_layers=spec["fold_layers"],
      timeout=spec["timeout"],
      check_fold_parity=spec["check_fold_parity"],
      parity_max_layers=spec["parity_max_layers"],
    )
    print(_WORKER_RESULT_PREFIX + json.dumps({"row": row, "cluster": cluster}, ensure_ascii=False))
    return 0

  if args.workers < 1:
    raise SystemExit("--workers must be >= 1")
  if args.from_json is not None:
    bundle = json.loads(args.from_json.read_text(encoding="utf-8"))
    if args.report_md is not None:
      args.report_md.parent.mkdir(parents=True, exist_ok=True)
      args.report_md.write_text(render_multi_family_markdown(bundle), encoding="utf-8")
    if args.causal_lm_md is not None and "causal-lm" in bundle.get("families", {}):
      args.causal_lm_md.parent.mkdir(parents=True, exist_ok=True)
      args.causal_lm_md.write_text(
        render_markdown(bundle["families"]["causal-lm"]), encoding="utf-8"
      )
    if args.inventory_md is not None:
      args.inventory_md.parent.mkdir(parents=True, exist_ok=True)
      args.inventory_md.write_text(render_inventory_markdown(bundle), encoding="utf-8")
    return 0

  import torch
  import transformers

  fold_layers = not args.no_fold_layers

  if args.all_families:
    t0 = time.monotonic()
    families_out: dict[str, dict[str, Any]] = {}
    all_mts: set[str] = set()
    passed_mts: set[str] = set()
    uniq_op_archs: dict[str, set[str]] = collections.defaultdict(set)
    uniq_op_nodes: dict[str, int] = collections.Counter()
    counted_mt_ops: set[str] = set()

    for fam in _ALL_FAMILIES:
      rep = _sweep_family(
        fam,
        mode=args.mode,
        component=args.component,
        granularity=args.granularity,
        seq_len=args.seq_len,
        cache_len=args.cache_len,
        fold_layers=fold_layers,
        timeout=args.timeout,
        limit=args.limit,
        transformers_version=transformers.__version__,
        torch_version=torch.__version__,
        use_subprocess=args.subprocess,
        workers=args.workers,
        check_fold_parity=args.check_fold_parity,
        parity_max_layers=args.parity_max_layers,
      )
      families_out[fam] = rep
      s = rep["summary"]
      print(
        f"Sweep [{fam:9s} {s['mode']}/{s['component']}/{s['granularity']}]: "
        f"PASS={s['pass']:3d}/{s['total']:<3d} ({100.0 * s['pass'] / max(1, s['total']):5.1f}%) "
        f"(non_strict={s['export_non_strict']}, draft={s['draft_export']}, dyn={s['dynamic_dims']}) | "
        f"NEED_CFG={s['need_config_field']} | UNSUP={s['unsupported_op']} | "
        f"ops={s['unique_ops']}{_format_parity_suffix(s)} in {s['elapsed_s']:.1f}s"
      )
      for row in rep["results"]:
        mt = row["model_type"]
        all_mts.add(mt)
        if row["status"] == "PASS":
          passed_mts.add(mt)
          if mt not in counted_mt_ops:
            counted_mt_ops.add(mt)
            for op_name, cnt in row.get("op_counts", {}).items():
              uniq_op_archs[op_name].add(mt)
              uniq_op_nodes[op_name] += cnt

    op_dist = [
      {"op": op_name, "arch_count": len(uniq_op_archs[op_name]), "total_nodes": total}
      for op_name, total in sorted(
        uniq_op_nodes.items(), key=lambda kv: (-len(uniq_op_archs[kv[0]]), -kv[1], kv[0])
      )
    ]
    bundle = {
      "meta": {
        "mode": args.mode,
        "component": args.component,
        "granularity": args.granularity,
        "fold_layers": fold_layers,
        "seq_len": args.seq_len,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "elapsed_s": round(time.monotonic() - t0, 2),
      },
      "unique_model_types": {
        "total": len(all_mts),
        "pass": len(passed_mts),
      },
      "op_distribution": op_dist,
      "families": families_out,
    }
    if args.report_json is not None:
      args.report_json.parent.mkdir(parents=True, exist_ok=True)
      args.report_json.write_text(
        json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
      )
    if args.report_md is not None:
      args.report_md.parent.mkdir(parents=True, exist_ok=True)
      args.report_md.write_text(render_multi_family_markdown(bundle), encoding="utf-8")
    if args.causal_lm_md is not None and "causal-lm" in families_out:
      args.causal_lm_md.parent.mkdir(parents=True, exist_ok=True)
      args.causal_lm_md.write_text(render_markdown(families_out["causal-lm"]), encoding="utf-8")
    if args.inventory_md is not None:
      args.inventory_md.parent.mkdir(parents=True, exist_ok=True)
      args.inventory_md.write_text(render_inventory_markdown(bundle), encoding="utf-8")

    print(
      f"\nDeduplicated total: {len(passed_mts)}/{len(all_mts)} "
      f"({100.0 * len(passed_mts) / max(1, len(all_mts)):.1f}%) unique model_types PASS "
      f"| unique_ops={len(op_dist)} in {bundle['meta']['elapsed_s']:.1f}s"
    )
    return 0

  report = _sweep_family(
    args.family,
    mode=args.mode,
    component=args.component,
    granularity=args.granularity,
    seq_len=args.seq_len,
    cache_len=args.cache_len,
    fold_layers=fold_layers,
    timeout=args.timeout,
    limit=args.limit,
    transformers_version=transformers.__version__,
    torch_version=torch.__version__,
    use_subprocess=args.subprocess,
    workers=args.workers,
    check_fold_parity=args.check_fold_parity,
    parity_max_layers=args.parity_max_layers,
  )

  if args.report_json is not None:
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(
      json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
  if args.report_md is not None:
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(render_markdown(report), encoding="utf-8")

  s = report["summary"]
  print(
    f"Sweep [{s['family']} {s['mode']}/{s['component']}/{s['granularity']}]: "
    f"PASS={s['pass']}/{s['total']} "
    f"(non_strict={s['export_non_strict']}, draft={s['draft_export']}, dyn={s['dynamic_dims']}) | "
    f"NEED_CONFIG_FIELD={s['need_config_field']} | UNSUPPORTED_OP={s['unsupported_op']} | "
    f"unique_ops={s['unique_ops']}{_format_parity_suffix(s)} in {s['elapsed_s']:.1f}s"
  )
  print("\nTop failure clusters:")
  for cl in report["failure_clusters"][:20]:
    sample = ", ".join(cl["models"][:6])
    print(f"  {cl['count']:3d}x [{cl['status']:17s}] {cl['pattern']}  ({sample})")
  print("\nTop 15 base ops (by arch coverage):")
  for op in report["op_distribution"][:15]:
    print(f"  {op['arch_count']:3d}/{s['pass']} archs ({op['total_nodes']:6d} nodes)  {op['op']}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
