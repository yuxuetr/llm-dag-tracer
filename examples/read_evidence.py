"""Read a validated text decode report using only the Python standard library."""

import json
import sys
from pathlib import Path


def read_decode(report: dict) -> dict:
  if report["schema"] != "model-evidence" or report["schema_version"].split(".")[0] != "1":
    raise ValueError("Unsupported report")
  index, text = next((i, c) for i, c in enumerate(report["components"]) if c["id"] == "text")
  decode = next(t for t in text["traces"] if t["mode"] == "decode")
  pointer = f"/components/{index}/architecture/hidden_size"
  while pointer and pointer not in report["evidence"]:
    pointer = pointer.rpartition("/")[0]
  entry = report["evidence"][pointer]
  if entry["state"] != "known":
    raise ValueError(entry["reason"])
  return {
    "component": text["id"],
    "hidden_size": text["architecture"]["hidden_size"],
    "origin": entry["sources"][0]["locator"],
    "unique": text["parameters"]["unique"],
    "per_layer": decode["cache"]["per_layer_elems_per_token"],
    "weights": decode["weights"]["status"],
    "full_flops": decode["compute"]["full_flops"],
  }


if __name__ == "__main__":
  print(json.dumps(read_decode(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))))
