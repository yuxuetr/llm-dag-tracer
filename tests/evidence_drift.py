"""Compare validated cohorts, retaining even expected measurement drift."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def coverage_delta(name: str, before: dict, after: dict) -> list[list]:
  """Identify lost observations by component ID, independent of array positions."""
  other = {c["id"]: c for c in after["components"]}
  lost = []
  for component in before["components"]:
    key = component["id"]
    if key not in other:
      lost.append([name, key, "component"])
      continue
    target = other[key]
    for field, value in sorted(component.get("architecture", {}).items()):
      if value is not None and target.get("architecture", {}).get(field) is None:
        lost.append([name, key, "field", field])
    modes = {t["mode"] for t in target["traces"]}
    for mode in sorted({t["mode"] for t in component["traces"]} - modes):
      lost.append([name, key, "mode", mode])
  return lost


def compare(locked: Path, candidate: Path) -> dict:
  files = sorted({p.name for root in (locked, candidate) for p in root.glob("*.json")})
  if not files:
    raise ValueError("empty cohort")
  result = {"measurements": [], "unexpected": [], "lost": [], "gained": []}
  versions = [set(), set()]

  def diff(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
      for key in sorted(a.keys() | b.keys()):
        if key not in a or key not in b:
          result["unexpected"].append([name, path + "/" + key, "added" if key in b else "removed"])
        else:
          diff(a[key], b[key], path + "/" + key)
      return
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
      for i, (x, y) in enumerate(zip(a, b, strict=True)):
        diff(x, y, f"{path}/{i}")
      return
    if (type(a) is type(b) and a == b) or path == "/provenance/transformers_version":
      return
    measurement = re.fullmatch(
      r"/components/\d+/(traces/\d+/compute/(full|traced)_activation_bytes|parameters/buffers/non_persistent_(bytes|elements))",
      path,
    )
    key = "measurements" if measurement and type(a) is type(b) is int else "unexpected"
    result[key].append([name, path, a, b])

  for name in files:
    paths = [locked / name, candidate / name]
    if not all(p.is_file() for p in paths):
      result["unexpected"].append(
        [name, "missing candidate" if paths[0].is_file() else "missing baseline"]
      )
      continue
    docs = [json.loads(p.read_bytes()) for p in paths]
    for i, doc in enumerate(docs):
      versions[i].add(doc["provenance"]["transformers_version"])
    before, after = docs
    result["lost"].extend(coverage_delta(name, before, after))
    result["gained"].extend(coverage_delta(name, after, before))
    diff(before, after, "")
  return {**result, "versions": [sorted(v) for v in versions], "reports": len(files)}


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("locked", type=Path)
  parser.add_argument("candidate", type=Path)
  parser.add_argument("--transformers-commit", required=True)
  args = parser.parse_args()
  if not re.fullmatch("[0-9a-f]{40}", args.transformers_commit):
    parser.error("supply the full Transformers commit")
  report = compare(args.locked, args.candidate)
  report["transformers_commit"] = args.transformers_commit
  report["lock_sha256"] = hashlib.sha256(
    (Path(__file__).resolve().parents[1] / "uv.lock").read_bytes()
  ).hexdigest()
  print(json.dumps(report, sort_keys=True))
  raise SystemExit(int(bool(report["unexpected"] or report["lost"])))
