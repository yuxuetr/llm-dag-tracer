"""Measure the Python config comparator on the original replay and the offline expansion."""

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from generative_cohort import load_pins
from huggingface_hub.constants import HF_HUB_CACHE
from test_upstream import SOURCES, public_config

from llm_dag_tracer.verify import _config_scope, bind_source, compare_config

FIELDS = (
  "hidden_size",
  "intermediate_size",
  "num_hidden_layers",
  "num_attention_heads",
  "num_key_value_heads",
  "head_dim",
  "num_experts",
  "num_experts_per_tok",
  "vocab_size",
)
SEMANTIC_FIELDS = (
  "activation",
  "norm_eps",
  "max_position_embeddings",
  "rope_theta",
  "layer_types",
  "moe_intermediate_size",
  "num_shared_experts",
  "shared_intermediate_size",
)


def measure(config: dict, doc: dict, index: int) -> dict[str, dict[str, str]]:
  """Score fields independently, preserving misses on the unchanged input."""
  component = doc["components"][index]["id"]
  rows = {r["field"]: r for r in compare_config(config, doc, component)}
  results = {}
  values = {}
  for key in FIELDS + SEMANTIC_FIELDS:
    row = rows.get(key)
    status = row["status"] if row and row["expected"] is not None else "undeclared"
    results[key] = {"unchanged": status}
    if row and status == "match":
      values[key] = row["expected"]

  def probe(case: str, edits: dict) -> None:
    changed = deepcopy(doc)
    item = changed["components"][index]
    for key, value in edits.items():
      pointer = rows[key]["pointer"]
      if key == "layer_types":
        pointer += "/0/type"
        if value is None:
          value_list = [None] + [layer["type"] for layer in item["layers"][1:]]
        else:
          value_list = value
        for layer, kind in zip(item["layers"], value_list, strict=True):
          layer["type"] = kind
      else:
        item["architecture"][key] = value
      if value is None:
        changed["evidence"][pointer] = {
          "state": "unknown",
          "reason": "unavailable_metadata",
        }
    after = {r["field"]: r for r in compare_config(config, changed, component)}
    for key in edits:
      results[key][case] = after[key]["status"]
    if any(r != after[k] for k, r in rows.items() if k not in edits):
      raise ValueError(f"unrelated result changed for {component} {case} {edits}")

  inactive = [
    k for k in ("num_experts", "num_experts_per_tok") if results[k]["unchanged"] == "not_applicable"
  ]
  if inactive:
    missing = deepcopy(doc)
    del missing["components"][index]["parameters"]["breakdown"]["router"]
    after = {r["field"]: r for r in compare_config(config, missing, component)}
    for key in inactive:
      probe("unexpected", {key: 1})
      results[key]["missing_router"] = after[key]["status"]

  for key, value in values.items():
    if key == "layer_types":
      probe("changed", {key: ["wrong", *value[1:]]})
      results[key]["reordered"] = "inapplicable"
      for i, kind in enumerate(value):
        if kind != value[0]:
          swapped = value.copy()
          swapped[0], swapped[i] = swapped[i], swapped[0]
          probe("reordered", {key: swapped})
          break
    elif key == "activation":
      probe("changed", {key: "gelu" if value == "silu" else "silu"})
    else:
      probe("changed", {key: value + 1})
    probe("absent", {key: None})
  if "rope_theta" in values:
    # Add a second, contradictory declaration in the same tower. Leave
    # the observation and the first declaration intact.
    conflict = deepcopy(config)
    scope, _ = _config_scope(conflict, component)
    if scope.get("rope_theta") is not None:
      if scope.get("rope_parameters") is None:
        scope["rope_parameters"] = {}
      scope = scope["rope_parameters"]
    scope["rope_theta"] = values["rope_theta"] + 1
    after = compare_config(conflict, doc, component)
    results["rope_theta"]["conflicting"] = next(
      r["status"] for r in after if r["field"] == "rope_theta"
    )
  q, kv, width = "num_attention_heads", "num_key_value_heads", "head_dim"
  for case, partner in (("swapped", kv), ("equal_size", width)):
    for field in (q, partner):
      if field in values:
        results[field][case] = "inapplicable"
  if q in values and kv in values and values[q] != values[kv]:
    probe("swapped", {q: values[kv], kv: values[q]})
  if q in values and width in values and values[width] % 2 == 0:
    probe("equal_size", {q: 2 * values[q], width: values[width] // 2})
  return results


def score(original: Path | None, extra: Path) -> dict:
  """Score the second expansion alone when no original cohort is supplied."""
  counts = Counter()
  semantic_counts = Counter()
  groups = defaultdict(Counter)
  issues, unavailable = [], []

  def collect(name: str, config: dict, doc: dict) -> None:
    family = config["model_type"]
    dense = (
      family == "granitemoehybrid"
      and config.get("num_local_experts") == config.get("num_experts_per_tok") == 0
    ) or (
      family == "nemotron_h"
      and bool(config.get("hybrid_override_pattern"))
      and "E" not in config["hybrid_override_pattern"]
      and config.get("layers_block_type") is None
      and config.get("layer_types") is None
    )
    for index, component in enumerate(doc["components"]):
      for field, trials in measure(config, doc, index).items():
        for case, status in trials.items():
          label = f"{case}.{status}"
          tally = semantic_counts if field in SEMANTIC_FIELDS else counts
          tally[label] += 1
          groups[f"{family}/{field}"][label] += 1
          expected = {
            "unchanged": "match",
            "absent": "unknown",
            "conflicting": "conflict",
            "missing_router": "unknown",
          }.get(case, "mismatch")
          if dense and case == "unchanged" and field in ("num_experts", "num_experts_per_tok"):
            expected = "not_applicable"
          if status not in (expected, "inapplicable", "undeclared"):
            issues.append([name, component["id"], field, case, status])

  if original is not None:
    for name in SOURCES:
      doc = json.loads((original / f"{name}.json").read_bytes())
      collect(name, public_config(name), doc)
  for pin in load_pins(expansion=original is None):
    name = pin["repo"].replace("/", "--")
    path = extra / f"{name}.json"
    if not path.is_file():
      unavailable.append(pin["repo"])
      continue
    doc = json.loads(path.read_bytes())
    root = Path(HF_HUB_CACHE) / f"models--{name}" / "snapshots" / pin["revision"]
    lock = {"model_id": pin["repo"], "revision": pin["revision"], "raw_sha256": pin["sha256"]}
    config, identity = bind_source((root / "config.json").read_bytes(), doc, lock)
    if identity != "captured":
      raise ValueError(f"missing snapshot identity for {name}")
    if [c["id"] for c in doc["components"]] != ["text"]:
      raise ValueError(f"expected one text component for {name}")
    collect(name, config, doc)
  return {
    "counts": counts,
    "semantic_counts": semantic_counts,
    "by_family_field": groups,
    "issues": issues,
    "unavailable": unavailable,
  }


def passed(report: dict, *, expansion: bool = False) -> bool:
  """Do not let missing samples or fewer eligible fields improve the score."""
  if expansion:
    remaining = {"microsoft/Phi-3.5-MoE-instruct", "apple/OpenELM-270M"}
  else:
    remaining = {
      "NX-AI/xLSTM-7b",
      "baidu/Unlimited-SVG",
      "deepseek-ai/DeepSeek-OCR",
      "deepseek-ai/DeepSeek-V4.1-Flash",
      "meta-llama/Llama-3.1-8B-Instruct",
    }
  if not set(report["unavailable"]) <= remaining:
    return False
  dimensions, semantics = (379, 220) if expansion else (298, 162)
  minimum = {
    "unchanged.match": dimensions,
    "changed.mismatch": dimensions,
    "absent.unknown": dimensions,
    "swapped.mismatch": 78 if expansion else 32,
    "equal_size.mismatch": 98 if expansion else 84,
  }
  if expansion:
    minimum["unchanged.not_applicable"] = 4
    minimum["unexpected.mismatch"] = 4
    minimum["missing_router.unknown"] = 4
  semantic = {
    "unchanged.match": semantics,
    "changed.mismatch": semantics,
    "absent.unknown": semantics,
    "conflicting.conflict": 46 if expansion else 23,
    "reordered.mismatch": 8 if expansion else 5,
  }
  return (
    not report["issues"]
    and all(report["counts"].get(key, 0) >= limit for key, limit in minimum.items())
    and all(report["semantic_counts"].get(key, 0) >= limit for key, limit in semantic.items())
  )


if __name__ == "__main__":
  if len(sys.argv) != 3:
    raise SystemExit("expected ORIGINAL_REPORTS FIRST_REPORTS or --expansion SECOND_REPORTS")
  expansion = sys.argv[1] == "--expansion"
  report = score(None if expansion else Path(sys.argv[1]), Path(sys.argv[2]))
  print(json.dumps(report, sort_keys=True))
  raise SystemExit(int(not passed(report, expansion=expansion)))
