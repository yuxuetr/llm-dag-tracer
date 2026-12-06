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
  lines.extend([
    "",
    f"- Deduplicated across all 6 families: **{uniq['pass']}/{uniq['total']} ({u_pct:.1f}%)** unique `model_type`s pass in at least one family.",
    "",
    f"## Top Base Operators Across All Families (`{meta['granularity']}` granularity)",
    "",
    "| Operator | Unique Archs | Total Nodes |",
    "| --- | ---: | ---: |",
  ])
  for op in bundle["op_distribution"][:40]:
    lines.append(f"| `{op['op']}` | {op['arch_count']} | {op['total_nodes']} |")

  lines.extend([
    "",
    "## Per-Family Remaining Failure Clusters",
    "",
  ])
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

  t0 = time.monotonic()
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for entry in entries:
      mt = entry["model_type"]
      cls_name = entry["class_name"]
      entry_family = family if family != "all" else entry["families"][0]
      one_t0 = time.monotonic()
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
  return {
    "summary": {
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
      "unique_ops": len(op_dist),
      "elapsed_s": round(elapsed, 2),
    },
    "failure_clusters": clusters,
    "op_distribution": op_dist,
    "results": results,
  }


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
  parser.add_argument("--timeout", type=int, default=20, help="Per-arch SIGALRM timeout (s).")
  parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of archs.")
  parser.add_argument("--report-json", type=Path, default=None)
  parser.add_argument("--report-md", type=Path, default=None)
  parser.add_argument(
    "--causal-lm-md",
    type=Path,
    default=None,
    help="When --all-families is set, also write the standalone causal-lm markdown snapshot here.",
  )
  return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
  import torch
  import transformers

  args = parse_args(argv)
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
      )
      families_out[fam] = rep
      s = rep["summary"]
      print(
        f"Sweep [{fam:9s} {s['mode']}/{s['component']}/{s['granularity']}]: "
        f"PASS={s['pass']:3d}/{s['total']:<3d} ({100.0 * s['pass'] / max(1, s['total']):5.1f}%) "
        f"(non_strict={s['export_non_strict']}, draft={s['draft_export']}, dyn={s['dynamic_dims']}) | "
        f"NEED_CFG={s['need_config_field']} | UNSUP={s['unsupported_op']} | "
        f"ops={s['unique_ops']} in {s['elapsed_s']:.1f}s"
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
    f"unique_ops={s['unique_ops']} in {s['elapsed_s']:.1f}s"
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
