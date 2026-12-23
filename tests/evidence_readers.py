"""Compare native validation and two independent decode readers without third-party packages."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def check_readers(binary: Path, reader: Path, reports: Path, extra: Path | None = None) -> None:
  examples = Path(__file__).resolve().parents[1] / "examples"
  legacy = examples / "qwen3-8b.evidence.json"
  python = [sys.executable, "-I", "-S", examples / "read_evidence.py", "--tracer", binary]
  subprocess.run([reader, "--validate-only", *sorted(reports.rglob("*.json"))], check=True)

  def profile(path: Path, *, valid: bool = True, available: bool = True) -> dict:
    native = subprocess.run(
      [binary, "evidence", "validate", path], check=False, capture_output=True
    )
    assert native.returncode == (0 if valid else 1), (path, native.stderr)
    results = []
    for command in (python, [reader]):
      run = subprocess.run([*command, path], check=False, capture_output=True)
      if valid and available:
        assert run.returncode == 0, (path, command, run.stderr)
        results.append(json.loads(run.stdout))
      else:
        assert run.returncode == 1 and not run.stdout, (path, command, run.stderr)
        assert b"Traceback" not in run.stderr and b"panicked" not in run.stderr
    if not results:
      return {}
    assert results[0] == results[1], (path, results)
    return results[0]

  current = reports / "qwen3-8b.json"
  assert json.loads(legacy.read_bytes())["schema_version"] == "1.0.0"
  assert json.loads(current.read_bytes())["schema_version"] == "1.1.0"
  old, new = profile(legacy), profile(current)
  assert old["flops_per_mac"] is None and new["flops_per_mac"] == 2
  assert old["per_layer"] == [2048] * 36 and old["compute_coverage"] == "partial"
  assert old["model_id"] == "Qwen/Qwen3-8B"
  assert old["width_evidence"] == "/components/0/architecture/hidden_size"
  for result in (old, new):
    assert result["hidden_size"] == 4096 and result["unique"] == 8_190_735_360
    assert result["weak_identity"] == ["incomplete_origin"] and result["source_revision"] is None
  assert profile(reports / "qwen2-5-vl-72b.json")["hidden_size"] == 8192
  profile(reports / "bert-large-uncased.json", available=False)
  if extra is not None:
    paths = sorted(extra.glob("*.json"))
    assert paths, "empty captured decode cohort"
    for path in paths:
      captured = profile(path)
      assert captured["source_revision"] and not captured["weak_identity"], path
      assert captured["model_id"].replace("/", "--") == path.stem, path
    print(f"Compared {len(paths)} captured decode profiles")

  with TemporaryDirectory() as tmp:
    path = Path(tmp) / "report.json"
    doc = json.loads(legacy.read_bytes())
    for version in ("2.0.0", "1.01.0", "1.1", "1.1.0-rc.1", "1.1.0\n", 1):
      path.write_text(json.dumps(dict(doc, schema_version=version)))
      profile(path, valid=False)
    # A generic JSON parser would silently discard the escaped duplicate.
    path.write_bytes(rb'{"schema_\u0076ersion":"2.0.0",' + legacy.read_bytes().lstrip()[1:])
    profile(path, valid=False)

    doc["schema_version"] = "1.12.5"
    component = doc["components"][0]
    compute = component["traces"][0]["compute"]
    compute["full_flops"] = compute["traced_flops"] - 1
    path.write_text(json.dumps(doc))
    profile(path, valid=False)
    component["parameters"]["breakdown"]["future_subtotal"] = 100
    compute["full_flops"] = 2**64 - 1
    path.write_text(json.dumps(doc))
    assert profile(path) == dict(old, full_flops=2**64 - 1)
    component["parameters"]["breakdown"]["dense_ffn"] -= 100
    path.write_text(json.dumps(doc))
    profile(path, valid=False)

    del component["parameters"]
    evidence = doc["evidence"]
    for key in list(evidence):
      if key.startswith("/components/0/parameters"):
        del evidence[key]
    parent = "/components/0/architecture"
    width = parent + "/hidden_size"
    evidence[parent] = evidence.pop(width)
    path.write_text(json.dumps(doc))
    assert profile(path) == dict(old, full_flops=2**64 - 1, unique=None, width_evidence=parent)
    component["architecture"]["hidden_size"] = None
    evidence[width] = {
      "state": "conflict",
      "reason": "different_widths",
      "sources": [
        {"kind": "config", "locator": "hidden_size", "value": 4096},
        {"kind": "graph", "locator": "model.hidden_size", "value": 2048},
      ],
    }
    path.write_text(json.dumps(doc))
    profile(path, available=False)


if __name__ == "__main__":
  if not __debug__:
    raise SystemExit("reader checks require enabled assertions")
  if len(sys.argv) not in (4, 5):
    raise SystemExit("expected CLI, Rust reader, original reports and optional captured reports")
  check_readers(*map(Path, sys.argv[1:]))
  print("Python and Rust decode profiles agree")
