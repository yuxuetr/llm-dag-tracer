"""Replay the original T773 configuration review list from pinned sources."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import attention_fields
import cache_profiles
import config_inventory
from position_fields import position_fields
from router_fields import router_fields

from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import _same_value

IDENTITY = ("row", "repo", "revision", "sha256", "architecture", "report_sha256", "provenance")
CONTROLS = {
  "cache": {"use_sliding_window", "max_window_layers"},
  "positions": {
    "no_rope_layers",
    "no_rope_layer_interval",
    "partial_rotary_factor",
    "original_max_position_embeddings",
    "attn_rotary_emb",
  },
  "routers": {
    "output_router_logits",
    "first_k_dense_replace",
    "num_dense_layers",
    "decoder_sparse_step",
    "mlp_only_layers",
    "moe_layer_freq",
  },
}


def checklist() -> dict:
  # Freeze only the input pointers. Values come from the pinned config bytes.
  path = Path(__file__).parent / "fixtures/t773-config-review.json"
  return read_json_unique(path.read_bytes())


def reconcile(base: dict, pointers: list[str], reports: dict) -> list[dict]:
  repo = base["repo"]
  if len(set(pointers)) != len(pointers) or reports.keys() != CONTROLS.keys():
    raise ValueError(f"{repo}: duplicate pointer or missing review")
  for name, keys in CONTROLS.items():
    row = reports[name]
    if any(not _same_value(base[k], row.get(k), "") for k in IDENTITY):
      raise ValueError(f"{repo}: different {name} source")
    expected = {p[1:] for p in pointers if p[1:].split("/")[0] in keys}
    if expected != row["selectors"].keys():
      raise ValueError(f"{repo}: wrong {name} selectors {expected ^ row['selectors'].keys()}")

  result = []
  for path in pointers:
    raw = base["raw"].get(path)
    if not raw or raw["coverage"] != "uncovered":
      raise ValueError(f"{repo}: changed review input {path}")
    item = {
      "source": path,
      "type": raw["type"],
      "value": raw["value"],
      "scope": "unresolved",
      "audit": None,
    }
    for name, report in reports.items():
      if path[1:] not in report["selectors"]:
        continue
      check = report["selectors"][path[1:]]
      if (
        item["audit"] is not None
        or check.get("source") != path
        or check.get("status") != "verified"
        or check.get("scope") not in ("inference", "inactive", "stored_only", "overridden")
        or any(
          k not in check or not _same_value(raw["value"], check[k], "")
          for k in ("expected", "observed")
        )
      ):
        raise ValueError(f"{repo}: unproven {name} selector {path}")
      item.update(scope=check["scope"], audit=name)
    result.append(item)
  return result


def review(matrix: dict, cache: Path, graphs: Path) -> dict:
  work = checklist()
  inventory = config_inventory.audit(matrix, cache)
  # Recompute from pinned inputs so an old supplemental verdict cannot supply credit.
  runs = {
    "cache": cache_profiles.audit(matrix, cache),
    "positions": attention_fields.audit(matrix, cache, graphs, inspect=position_fields),
    "routers": attention_fields.audit(matrix, cache, graphs, inspect=router_fields),
  }
  cases = []
  counts = Counter()
  for base, *rows in zip(inventory["cases"], *(r["cases"] for r in runs.values()), strict=True):
    paths = work.pop(base["repo"], [])
    items = reconcile(base, paths, dict(zip(runs, rows, strict=True)))
    if items:
      counts.update(item["scope"] for item in items)
      cases.append({**{k: base[k] for k in IDENTITY}, "items": items})
  if work or len(cases) != 60 or counts.total() != 291:
    raise ValueError("incomplete T773 review")
  return {
    "transformers_version": inventory["transformers_version"],
    "counts": dict(counts),
    "cases": cases,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  parser.add_argument("expansion_cache", type=Path)
  parser.add_argument("graphs", type=Path)
  args = parser.parse_args()
  original = args.matrix.read_bytes()
  result = review(read_json_unique(original), args.expansion_cache, args.graphs)
  result["matrix_sha256"] = hashlib.sha256(original).hexdigest()
  print(json.dumps(result, allow_nan=False, sort_keys=True))
  raise SystemExit(int("unresolved" in result["counts"]))
