"""Read a validated text decode report using only the Python standard library."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def read_decode(report: dict) -> dict:
  version = report.get("schema_version")
  if (
    report.get("schema") != "model-evidence"
    or not isinstance(version, str)
    or not re.fullmatch(r"1\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", version)
  ):
    raise ValueError("Unsupported report")
  selected = next(((i, c) for i, c in enumerate(report["components"]) if c["id"] == "text"), None)
  if selected is None:
    raise ValueError("missing text")
  index, text = selected
  decode = next((t for t in text["traces"] if t["mode"] == "decode"), None)
  if decode is None:
    raise ValueError("missing decode")
  pointer = f"/components/{index}/architecture/hidden_size"
  while pointer and pointer not in report["evidence"]:
    pointer = pointer.rpartition("/")[0]
  entry = report["evidence"].get(pointer)
  width = text.get("architecture", {}).get("hidden_size")
  if width is None or not entry or entry["state"] != "known":
    raise ValueError("width unavailable")
  identity = report["identity"]
  compute = decode.get("compute", {})
  return {
    "model_id": identity["model_id"],
    "source_revision": identity.get("source_revision"),
    "config_sha256": identity["config_sha256"],
    "config_origin": identity.get("config_origin"),
    "weak_identity": [d["reason"] for d in report["diagnostics"] if d["code"] == "weak_identity"],
    "component": text["id"],
    "hidden_size": width,
    "width_evidence": pointer,
    "origin": entry["sources"][0]["locator"],
    "unique": text.get("parameters", {}).get("unique"),
    "per_layer": decode.get("cache", {}).get("per_layer_elems_per_token"),
    "weights": decode.get("weights", {}).get("status"),
    "full_flops": compute.get("full_flops"),
    "flops_per_mac": compute.get("flops_per_mac"),
    "compute_coverage": compute.get("coverage"),
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "report", type=Path, help="Local report, already validated if --tracer is omitted"
  )
  parser.add_argument("--tracer", help="Validate the input bytes with this native CLI first")
  args = parser.parse_args()
  try:
    data = args.report.read_bytes()
    if args.tracer is not None:
      check = subprocess.run(
        [args.tracer, "evidence", "validate", "-"],
        check=False,
        input=data,
        stdout=subprocess.DEVNULL,
      )
      if check.returncode:
        sys.exit(check.returncode)
    print(json.dumps(read_decode(json.loads(data.decode("utf-8")))))
  except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
    sys.exit(str(error))
