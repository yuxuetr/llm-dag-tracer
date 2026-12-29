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


def _canonical(value, name=""):
  """Only collections of independent observations have unordered membership."""
  if isinstance(value, dict):
    return {k: _canonical(v, k) for k, v in value.items()}
  if isinstance(value, list):
    items = [_canonical(v) for v in value]
    if name in {"comparisons", "sources", "profiles", "direct_cached_calls"}:
      items.sort(key=_encoded)
    return items
  return value


def _encoded(value):
  return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _matrix_index(data: dict) -> dict:
  records = {}

  def put(identity, row, omit=()):
    key = _encoded(identity)
    if key in records:
      raise ValueError(f"duplicate matrix key {key}")
    records[key] = {k: _encoded(_canonical(v, k)) for k, v in row.items() if k not in omit}

  if data["version"] != 1 or not data["cases"]:
    raise ValueError("expected a nonempty v1 matrix")
  put({"kind": "build"}, data, ("cases", "numerics"))
  for case in data["cases"]:
    release = {k: case[k] for k in ("cohort", "name", "repo")}
    put(release, case, ("cells",))
    for row in case["cells"]:
      key = {k: row[k] for k in ("component", "group", "field", "profile")}
      put({**release, **key}, row)
  if "numerics" in data:
    probes = data["numerics"]
    put({"kind": "numerics"}, probes, ("suites",))
    for suite in probes["suites"]:
      put({"suite": suite["suite"], "variant": suite["variant"]}, suite)
  return records


def matrix_delta(before: dict, after: dict) -> dict:
  """Match releases first, so revision and build changes stay explicit."""
  a, b = _matrix_index(before), _matrix_index(after)
  changes = []
  for key in sorted(a.keys() | b.keys()):
    identity = json.loads(key)
    if key not in a or key not in b:
      changes.append({**identity, "change": "removed" if key in a else "added"})
      continue
    left, right = a[key], b[key]
    changed = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
    if changed:
      item = {**identity, "change": "changed", "attributes": changed}
      for name in ("revision", "status", "excluded"):
        if name in changed:
          item[name] = [json.loads(doc.get(name, "null")) for doc in (left, right)]
      changes.append(item)
  return {
    "versions": [before["transformers_version"], after["transformers_version"]],
    "changes": changes,
  }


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
