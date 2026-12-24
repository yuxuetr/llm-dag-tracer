"""Audit the original public captures without changing the strict cohort."""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from evidence_mutations import unavailable_pins
from generative_cohort import load_pins

from llm_dag_tracer.schema import read_json_unique


def batch_reports(directory: Path, expansion: bool) -> dict[Path, dict]:
  excluded = unavailable_pins(expansion)
  expected = {
    directory / (pin["repo"].replace("/", "--") + ".json"): pin
    for pin in load_pins(expansion=expansion)
    if pin["repo"] not in excluded
  }
  actual = set(directory.glob("*.json"))
  if actual != expected.keys() or len(expected) != (54 if expansion else 15):
    raise ValueError(
      f"wrong report set in {directory}: missing {sorted(expected.keys() - actual)}, "
      f"extra {sorted(actual - expected.keys())}"
    )
  return expected


def check_capture(pin: dict, doc: dict) -> dict[str, str]:
  repo = pin["repo"]
  identity = doc["identity"]
  if (
    identity.get("model_id") != repo
    or identity.get("source", repo) != repo
    or identity.get("source_revision") != pin["revision"]
    or identity.get("raw_config_sha256") != pin["sha256"]
    or identity.get("config_origin") != "declared"
  ):
    raise ValueError(f"wrong capture identity for {repo}")
  (item,) = doc["components"]
  if (
    item["id"] != "text"
    or item["model_type"] != pin["family"]
    or item["resolved_class"] != pin["architecture"]
  ):
    raise ValueError(f"wrong component or task for {repo}")
  traces = item["traces"]
  profiles = [(t["mode"], t["batch_size"], t["seq_len"], t["cache_len"]) for t in traces]
  if sorted(profiles) != [("decode", 1, 1, 13), ("prefill", 1, 8, 0)]:
    raise ValueError(f"wrong trace profiles for {repo}")
  return {t["mode"]: t["weights"]["status"] for t in traces}


def validated(binary: Path, path: Path) -> dict:
  raw = path.read_bytes()
  subprocess.run(
    [binary, "evidence", "validate", "-"], input=raw, check=True, stdout=subprocess.DEVNULL
  )
  return read_json_unique(raw)


def audit(binary: Path, first: Path, second: Path) -> dict:
  rows = {}
  counts = {"prefill": Counter(), "decode": Counter()}
  excluded = {}
  for expansion, directory in ((False, first), (True, second)):
    for pin in load_pins(expansion=expansion):
      if pin["repo"] in unavailable_pins(expansion):
        excluded[pin["repo"]] = "gated" if pin.get("skip") else "unresolved"
    for path, pin in batch_reports(directory, expansion).items():
      doc = validated(binary, path)
      states = check_capture(pin, doc)
      for mode, status in states.items():
        counts[mode][status] += 1
      rows[pin["repo"]] = {"identity": doc["identity"], "native": states}
  return {
    "public": len(rows) + sum(v == "unresolved" for v in excluded.values()),
    "captured": len(rows),
    "native": counts,
    "excluded": excluded,
    "rows": rows,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("binary", type=Path)
  parser.add_argument("first", type=Path)
  parser.add_argument("second", type=Path)
  args = parser.parse_args()
  print(json.dumps(audit(args.binary, args.first, args.second), sort_keys=True))
