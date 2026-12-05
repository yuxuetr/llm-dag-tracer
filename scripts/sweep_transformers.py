#!/usr/bin/env python3
"""Offline sweep across built-in `transformers` architectures reporting compatibility and op counts."""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import re
import signal
import time
import warnings
from pathlib import Path
from typing import Any

from llm_dag_tracer import list_builtin_architectures, resolve_builtin_arch_config, trace_model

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


def render_markdown(report: dict[str, Any]) -> str:
  s = report["summary"]
  lines = [
    f"# Built-In `transformers` Architecture Sweep (`{s['family']}`)",
    "",
    f"- Mode / Granularity: `{s['mode']}` / `{s['granularity']}` (`fold_layers={s['fold_layers']}`, `seq_len={s['seq_len']}`)",
    f"- Versions: `transformers {s['transformers_version']}`, `torch {s['torch_version']}`",
    f"- Total unique `model_type`s: **{s['total']}** (`{s['elapsed_s']:.1f}s`)",
    f"- `PASS`: **{s['pass']}** (`export_non_strict={s['export_non_strict']}`, `draft_export={s['draft_export']}`, `dynamic_dims={s['dynamic_dims']}`)",
    f"- `NEED_CONFIG_FIELD`: **{s['need_config_field']}**",
    f"- `UNSUPPORTED_OP`: **{s['unsupported_op']}**",
    "",
    "## Failure Clusters (count desc)",
    "",
    "| Count | Status | Pattern | Sample `model_type`s |",
    "| ---: | --- | --- | --- |",
  ]
  for cl in report["failure_clusters"]:
    samples = ", ".join(f"`{m}`" for m in cl["models"][:8])
    extra = f" (+{len(cl['models']) - 8})" if len(cl["models"]) > 8 else ""
    pat = cl["pattern"].replace("|", "\\|")
    lines.append(f"| {cl['count']} | `{cl['status']}` | `{pat}` | {samples}{extra} |")

  lines.extend([
    "",
    f"## Top Base Operators (`{s['granularity']}` granularity, across {s['pass']} PASS archs)",
    "",
    "| Operator | Archs Using | Total Nodes |",
    "| --- | ---: | ---: |",
  ])
  for op in report["op_distribution"][:40]:
    lines.append(f"| `{op['op']}` | {op['arch_count']} | {op['total_nodes']} |")

  lines.extend([
    "",
    "## Failed Architectures",
    "",
    "| `model_type` | `class_name` | Status | Error |",
    "| --- | --- | --- | --- |",
  ])
  for row in report["results"]:
    if row["status"] == "PASS":
      continue
    err = (row.get("error") or "").replace("|", "\\|")
    lines.append(f"| `{row['model_type']}` | `{row['class_name']}` | `{row['status']}` | `{err}` |")

  return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Sweep built-in transformers architectures on meta device."
  )
  parser.add_argument(
    "--family",
    choices=("causal-lm", "seq2seq", "masked-lm", "vlm", "speech", "vision", "all"),
    default="causal-lm",
  )
  parser.add_argument("--mode", choices=("prefill", "decode"), default="prefill")
  parser.add_argument("--granularity", choices=("aten", "module"), default="aten")
  parser.add_argument("--seq-len", type=int, default=8)
  parser.add_argument("--cache-len", type=int, default=16)
  parser.add_argument("--no-fold-layers", action="store_true")
  parser.add_argument("--timeout", type=int, default=20, help="Per-arch SIGALRM timeout (s).")
  parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of archs.")
  parser.add_argument("--report-json", type=Path, default=None)
  parser.add_argument("--report-md", type=Path, default=None)
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  import torch
  import transformers

  args = parse_args(argv)
  raw_entries = list_builtin_architectures(family=args.family)
  seen_mt: set[str] = set()
  entries: list[dict[str, Any]] = []
  for item in raw_entries:
    mt = item["model_type"]
    if mt in seen_mt:
      continue
    seen_mt.add(mt)
    entries.append(item)
  if args.limit > 0:
    entries = entries[: args.limit]

  fold_layers = not args.no_fold_layers
  results: list[dict[str, Any]] = []
  op_total_nodes: dict[str, int] = collections.Counter()
  op_arch_count: dict[str, int] = collections.Counter()
  cluster_models: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
  counts = collections.Counter()
  strategies = collections.Counter()
  dyn_count = 0

  t0 = time.monotonic()
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for entry in entries:
      mt = entry["model_type"]
      cls_name = entry["class_name"]
      one_t0 = time.monotonic()
      try:
        with (
          _time_limit(args.timeout),
          contextlib.redirect_stdout(io.StringIO()),
          contextlib.redirect_stderr(io.StringIO()),
        ):
          cfg, _ = resolve_builtin_arch_config(mt)
          ir = trace_model(
            cfg,
            mode=args.mode,
            granularity=args.granularity,
            seq_len=args.seq_len,
            cache_len=args.cache_len,
            fold_layers=fold_layers,
            enrich=False,
          )
        has_dyn = any(-1 in t.shape for n in ir.nodes for t in n.outputs)
        if has_dyn:
          dyn_count += 1
        counts["PASS"] += 1
        strategies[ir.trace.export_strategy] += 1
        for op_name, cnt in ir.summary.op_counts.items():
          op_total_nodes[op_name] += cnt
          op_arch_count[op_name] += 1
        results.append({
          "model_type": mt,
          "class_name": cls_name,
          "status": "PASS",
          "export_strategy": ir.trace.export_strategy,
          "has_dynamic_dims": has_dyn,
          "folded": ir.layer_folding.folded,
          "original_num_layers": ir.layer_folding.original_num_layers,
          "traced_num_layers": ir.layer_folding.traced_num_layers,
          "num_ops": ir.summary.num_ops,
          "full_param_count": ir.summary.full_param_count,
          "full_flops": ir.summary.full_flops,
          "elapsed_s": round(time.monotonic() - one_t0, 3),
        })
      except Exception as exc:  # noqa: BLE001
        status = _classify_failure(exc)
        counts[status] += 1
        cluster_models[(status, _normalized_cluster_key(exc))].append(mt)
        results.append({
          "model_type": mt,
          "class_name": cls_name,
          "status": status,
          "error": _signature(exc),
          "elapsed_s": round(time.monotonic() - one_t0, 3),
        })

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
  report = {
    "summary": {
      "family": args.family,
      "mode": args.mode,
      "granularity": args.granularity,
      "fold_layers": fold_layers,
      "seq_len": args.seq_len,
      "transformers_version": transformers.__version__,
      "torch_version": torch.__version__,
      "total": len(entries),
      "pass": counts["PASS"],
      "export_non_strict": strategies["export_non_strict"],
      "draft_export": strategies["draft_export"],
      "dynamic_dims": dyn_count,
      "need_config_field": counts["NEED_CONFIG_FIELD"],
      "unsupported_op": counts["UNSUPPORTED_OP"],
      "unique_ops": len(op_dist),
      "elapsed_s": round(elapsed, 2),
    },
    "failure_clusters": clusters,
    "op_distribution": op_dist,
    "results": results,
  }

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
    f"Sweep [{s['family']} {s['mode']}/{s['granularity']}]: "
    f"PASS={s['pass']}/{s['total']} "
    f"(non_strict={s['export_non_strict']}, draft={s['draft_export']}, dyn={s['dynamic_dims']}) | "
    f"NEED_CONFIG_FIELD={s['need_config_field']} | UNSUPPORTED_OP={s['unsupported_op']} | "
    f"unique_ops={s['unique_ops']} in {s['elapsed_s']:.1f}s"
  )
  print("\nTop failure clusters:")
  for cl in clusters[:20]:
    sample = ", ".join(cl["models"][:6])
    print(f"  {cl['count']:3d}x [{cl['status']:17s}] {cl['pattern']}  ({sample})")
  print("\nTop 15 base ops (by arch coverage):")
  for op in op_dist[:15]:
    print(f"  {op['arch_count']:3d}/{s['pass']} archs ({op['total_nodes']:6d} nodes)  {op['op']}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
