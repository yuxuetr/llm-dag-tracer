"""Replay the P436 causal archive and require independent rejection of each edit."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from checkpoint_cohort import batch_reports, check_capture
from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE

from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import evaluate, verify_sources


def check_report(binary: Path, path: Path, pin: dict, cache: Path) -> Counter:
  counts = Counter()
  active = ("active_incl_embedding", "active_excl_embedding")
  raw = (
    cache / f"models--{path.stem}" / "snapshots" / pin["revision"] / "config.json"
  ).read_bytes()
  lock = {"model_id": pin["repo"], "revision": pin["revision"], "raw_sha256": pin["sha256"]}
  data = path.read_bytes()
  check_capture(pin, read_json_unique(data))

  def check(case, *fields, changes=None):
    doc = read_json_unique(data)
    (item,) = doc["components"]
    params = item["parameters"]
    groups = params["breakdown"]
    (prompt,) = (t for t in item["traces"] if t["mode"] == "prefill")
    if case == "class":
      item["resolved_class"] = "BertForSequenceClassification"
    elif case == "unique":
      params["unique"] += 1024
      groups["dense_ffn"] += 1024
      for key in active:
        params[key] += 1024
    elif case == "ownership":
      groups["attention_or_ssm"] -= 1
      groups["dense_ffn"] += 1
    elif case == "active":
      if not groups["moe_routed"]:
        return
      for key in active:
        params[key] += 1
    elif case == "history":
      prompt["cache_len"] = 127
    elif case == "folded":
      prompt["folded"] = not prompt["folded"]
    elif changes:
      for i, owner in changes.items():
        item["layers"][i]["representative"] = owner
    elif case == "hidden":
      item["architecture"]["hidden_size"] += 1
    elif case == "logits":
      (head,) = (out for out in prompt["outputs"] if out["name"] == "logits")
      head["shape"][-1] += 1
    payload = json.dumps(doc, allow_nan=False).encode() if fields else data
    subprocess.run(
      [binary, "evidence", "validate", "-"],
      input=payload,
      check=True,
      stdout=subprocess.DEVNULL,
    )
    result = evaluate(
      verify_sources(raw, doc, "text", lock),
      strict=True,
      identity="captured",
      modes=("prefill", "decode"),
    )
    # Strict mode also rejects unknowns. A lost observation cannot stand in for a detected edit.
    mismatches = {row["field"] for row in result["rows"] if row["status"] == "mismatch"}
    if result["passed"] != (not fields) or not mismatches.issuperset(fields):
      raise ValueError(f"{path.stem} {case}: {result['failures']}")
    if changes:
      (row,) = [r for r in result["rows"] if r["field"] == "representative"]
      if row["indices"] != sorted(changes):
        raise ValueError(f"{path.stem} {case}: wrong original layer")
    counts[case] += 1

  check("original")
  check("class", "resolved_class")
  check("unique", "unique")
  check("ownership", "attention_or_ssm", "dense_ffn")
  check("active", *active)
  check("history", "cache_len")
  check("folded", "folded")
  groups = {}
  for layer in read_json_unique(data)["components"][0]["layers"]:
    if "representative" in layer:
      owners = groups.setdefault(layer["type"], {})
      owners.setdefault(layer["representative"], []).append(layer["index"])
  for owners in groups.values():
    if len(owners) > 1:
      first, second = owners
      check("representative", "representative", changes={owners[second][-1]: first})
      if min(map(len, owners.values())) > 1:
        swap = {owners[first][-1]: second, owners[second][-1]: first}
        check("swap", "representative", changes=swap)
  check("hidden", "hidden_size")
  check("logits", "prefill_output")
  check("restored")
  return counts


def replay(binary: Path, first: Path, second: Path, expansion_cache: Path) -> Counter:
  counts = Counter()
  for directory, cache, expansion in (
    (first, Path(HF_HUB_CACHE), False),
    (second, expansion_cache, True),
  ):
    for path, pin in batch_reports(directory, expansion).items():
      counts.update(check_report(binary, path, pin, cache))
  if counts["active"] != 18:
    raise ValueError(f"expected 18 routed reports, got {counts['active']}")
  if counts["representative"] != 8:
    raise ValueError(f"expected eight representative edits, got {counts['representative']}")
  if counts["swap"] != 5:
    raise ValueError(f"expected five representative swaps, got {counts['swap']}")
  return counts


if __name__ == "__main__":
  if not HF_HUB_OFFLINE or len(sys.argv) != 5:
    raise SystemExit(
      "set HF_HUB_OFFLINE=1 and provide CLI, first reports, second reports and expansion cache"
    )
  print(json.dumps(replay(*map(Path, sys.argv[1:])), sort_keys=True))
