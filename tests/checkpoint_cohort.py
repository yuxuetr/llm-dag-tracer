"""Audit the original public captures without changing the strict cohort."""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from evidence_mutations import unavailable_pins
from generative_cohort import check_inventory, load_pins
from test_sharded_headers import BAMBA, QWEN, full_inventory, unpack_pair

from llm_dag_tracer import verify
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


def compare_replay(captured: dict, archived: dict) -> None:
  """The local replay may add storage observations, never change the executed model."""
  if archived["identity"].get("source_revision") is not None:
    raise ValueError("expected an archived replay")
  for key in ("model_id", "raw_config_sha256", "config_sha256"):
    if archived["identity"].get(key) != captured["identity"][key]:
      raise ValueError(f"different {key} in archived replay")
  if captured["provenance"] != archived["provenance"]:
    raise ValueError("different framework or tracer versions")

  def execution(doc: dict) -> dict:
    (item,) = doc["components"]
    traces = [{k: v for k, v in t.items() if k != "weights"} for t in item["traces"]]
    return dict(item, traces=traces)

  if execution(captured) != execution(archived):
    raise ValueError("different component observations")
  first, second = (t["weights"] for t in archived["components"][0]["traces"])
  if first != second or not first.get("all_shards_parsed") or not first.get("header_sha256"):
    raise ValueError("missing or different archived weight evidence across modes")


def pair_checkpoint(doc: dict, archived: dict) -> dict:
  import torch
  import transformers

  repo = doc["identity"]["model_id"]
  compare_replay(doc, archived)
  provenance = archived["provenance"]
  if (
    provenance["transformers_version"] != transformers.__version__
    or provenance["torch_version"] != torch.__version__
  ):
    raise ValueError(f"{repo}: different inventory environment")
  with TemporaryDirectory() as tmp:
    raw, index, lock = unpack_pair(Path(tmp), repo)
    model, tensors = full_inventory(index, repo)
    check_inventory(model, doc["components"][0])
    lock["header"]["tensors"] = tensors
    captured = verify.verify_sources(raw, doc, "text", lock)
    result = verify.verify_sources(raw, archived, "text", lock, index)
    for report, origin in ((captured, "captured"), (result, "archived")):
      checked = verify.evaluate(report, strict=True, modes=("prefill", "decode"))
      if report["identity"] != origin or not checked["passed"]:
        raise ValueError(f"{repo}: invalid {origin} evidence {checked['failures']}")
    inventory = result["checkpoint"]
    if (
      inventory["status"] != "matched_inventory"
      or inventory["header_sha256"] != result["native_header_sha256"]
    ):
      raise ValueError(f"{repo}: unverified archived inventory")
    traces = archived["components"][0]["traces"]
    weights = traces[0]["weights"]
    if (
      not weights.get("dtype_breakdown")
      or weights["num_shards"] != inventory["shards"]
      or weights["total_bytes"] != read_json_unique(index.read_bytes())["metadata"]["total_size"]
    ):
      raise ValueError(f"{repo}: inconsistent index or shard counts")
    return {
      "identity": result["identity"],
      "index_sha256": lock["header"]["sha256"],
      "trace_dtype": {t["mode"]: t["dtype"] for t in traces},
      "layout": result["traces"],
      "coverage": weights["coverage"],
      "inventory": inventory,
    }


def audit(binary: Path, first: Path, second: Path, paired: Path | None = None) -> dict:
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
      if paired is not None and pin["repo"] in (QWEN, BAMBA):
        name = pin["repo"].split("/")[-1].lower()
        archived = validated(binary, paired / f"{name}.json")
        rows[pin["repo"]]["archive"] = pair_checkpoint(doc, archived)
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
  parser.add_argument("--paired", type=Path, help="Offline --paired-header output directory")
  args = parser.parse_args()
  if not __debug__:
    raise SystemExit("archive fixtures require enabled assertions")
  print(json.dumps(audit(args.binary, args.first, args.second, args.paired), sort_keys=True))
