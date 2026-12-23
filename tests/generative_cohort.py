"""Optional local Hub replay. Report all locked candidates, including excluded cases."""

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from llm_dag_tracer import trace_model
from llm_dag_tracer.verify import evaluate, verify_sources


def load_pins(pins: list[dict] | None = None, *, expansion: bool = False) -> list[dict]:
  if pins is None:
    filename = "generative-expansion.json" if expansion else "generative-pins.json"
    path = Path(__file__).parent / "fixtures" / filename
    pins = json.loads(path.read_bytes())
  if not isinstance(pins, list) or not pins:
    raise ValueError("expected a nonempty list of snapshots")
  repos = set()
  digests = set()
  for pin in pins:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", pin["repo"]):
      raise ValueError("invalid repository")
    if not re.fullmatch("[0-9a-f]{40}", pin["revision"]):
      raise ValueError("invalid revision")
    if not re.fullmatch("[0-9a-f]{64}", pin["sha256"]):
      raise ValueError("invalid digest")
    # Report filenames contain the repository but omit the revision.
    if pin["repo"] in repos:
      raise ValueError("duplicate repository")
    if pin["sha256"] in digests:
      raise ValueError("duplicate digest")
    repos.add(pin["repo"])
    digests.add(pin["sha256"])
  return pins


def replay(pin: dict, raw: bytes, binary: Path, report: Path) -> None:
  if not HF_HUB_OFFLINE:
    raise RuntimeError("set HF_HUB_OFFLINE=1")
  repo = pin["repo"]
  lock = {"model_id": repo, "revision": pin["revision"], "raw_sha256": pin["sha256"]}
  with TemporaryDirectory() as temp:
    graphs = []
    for mode in ("prefill", "decode"):
      graph = trace_model(repo, mode=mode, seq_len=8, cache_len=13, enrich=False)
      if graph.model.resolved_class != pin["architecture"]:
        raise ValueError("task class mismatch")
      path = Path(temp) / f"graph_ir_{mode}.json"
      path.write_text(graph.model_dump_json())
      graphs.append(path)
    data = subprocess.check_output([binary, "evidence", "export", *graphs])
  subprocess.run(
    [binary, "evidence", "validate", "-"], input=data, check=True, stdout=subprocess.DEVNULL
  )
  verified = verify_sources(raw, json.loads(data), "text", lock)
  result = evaluate(verified, strict=True, identity="captured", modes=("prefill", "decode"))
  if not result["passed"]:
    raise ValueError(f"strict verification failed {result['failures']}")
  report.write_bytes(data)


def batch(pins: list[dict], cache: Path, binary: Path, reports: Path) -> list[dict]:
  reports.mkdir(parents=True, exist_ok=False)
  rows = []
  for pin in pins:
    name = pin["repo"].replace("/", "--")
    row = {**pin, "status": "failed", "stage": "snapshot"}
    rows.append(row)
    if pin.get("skip"):
      row["stage"] = "access"
      row["status"] = "skipped"
      continue
    directory = cache / f"models--{name}" / "snapshots" / pin["revision"]
    try:
      raw = (directory / "config.json").read_bytes()
    except FileNotFoundError:
      row["status"] = "missing"
      continue
    try:
      if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("wrong raw config digest")
      config = json.loads(raw)
      if config["model_type"] != pin["family"] or config["architectures"][0] != pin["architecture"]:
        raise ValueError("declaration mismatch")
      if pin["family"] not in CONFIG_MAPPING:
        row["stage"] = "mapping"
        row["status"] = "unsupported"
        continue
      # Isolate upstream rejection of the exact snapshot before running the tracer.
      row["stage"] = "official_config"
      AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
      row["stage"] = "replay"
      replay(pin, raw, binary, reports / f"{name}.json")
      row["status"] = "passed"
    except Exception as error:  # noqa: BLE001
      # Keep each independent failure in the denominator and fail the batch at the end.
      message = " ".join(str(error).split())[:240]
      row["error"] = f"{type(error).__name__} {message}"
  return rows


if __name__ == "__main__":
  if not HF_HUB_OFFLINE:
    raise SystemExit("set HF_HUB_OFFLINE=1")
  if len(sys.argv) < 3 or sys.argv[3:] not in ([], ["--expansion"]):
    raise SystemExit("expected binary, output directory and optional --expansion")
  pins = load_pins(expansion=bool(sys.argv[3:]))
  rows = batch(pins, Path(HF_HUB_CACHE), Path(sys.argv[1]), Path(sys.argv[2]))
  counts = Counter(row["status"] for row in rows)
  by_family = {}
  for row in rows:
    by_family.setdefault(row["family"], Counter())[row["status"]] += 1
  print(
    json.dumps(
      {"total": len(rows), "counts": counts, "by_family": by_family, "rows": rows}, sort_keys=True
    )
  )
  raise SystemExit(int(counts["passed"] != len(rows)))
