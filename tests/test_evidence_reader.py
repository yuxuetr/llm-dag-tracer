"""Run the standalone consumer without the installed tracer or third-party packages."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def read(tmp_path, edit, error=None):
  doc = json.loads((EXAMPLES / "qwen3-8b.evidence.json").read_bytes())
  edit(doc, doc["components"][0]["traces"][0])
  path = tmp_path / "report.json"
  path.write_text(json.dumps(doc))
  result = subprocess.run(
    [sys.executable, "-I", "-S", EXAMPLES / "read_evidence.py", path],
    cwd=tmp_path,
    check=False,
    capture_output=True,
    text=True,
  )
  if error:
    assert result.returncode == 1 and error in result.stderr
    assert not result.stdout and "Traceback" not in result.stderr
    return {}
  assert result.returncode == 0, result.stderr
  return json.loads(result.stdout)


@pytest.mark.parametrize("version", ["1.0.0", "1.1.0", "1.12.5"])
def test_decode_profile(tmp_path, version):
  def edit(doc, trace):
    doc.update(schema_version=version, optional_extension=True)
    trace["compute"]["full_flops"] = 2**53 + 1

  result = read(tmp_path, edit)
  assert result["compute_coverage"] == "partial"
  assert result["full_flops"] == 2**53 + 1
  assert result["per_layer"] == [2048] * 36
  assert result["hidden_size"] == 4096 and result["origin"] == "hidden_size"


@pytest.mark.parametrize("version", ["2.0.0", "1", "1.01.0", "1.1.x", None])
def test_unsupported_version(tmp_path, version):
  read(tmp_path, lambda doc, _: doc.update(schema_version=version), "Unsupported report")


def test_missing_decode_and_optional_measurements(tmp_path):
  read(tmp_path, lambda _, trace: trace.update(mode="prefill"), "missing decode")
  read(tmp_path, lambda doc, _: doc["components"].clear(), "missing text")

  def omit(_, trace):
    trace.pop("cache")
    trace["compute"].pop("full_flops")

  result = read(tmp_path, omit)
  assert result["per_layer"] is None and result["full_flops"] is None
  assert result["compute_coverage"] == "partial"


def test_width_uses_the_most_specific_evidence(tmp_path):
  def with_parent(doc, _):
    entries = doc["evidence"]
    path = "/components/0/architecture"
    entries[path] = entries.pop(path + "/hidden_size")

  assert read(tmp_path, with_parent)["origin"] == "hidden_size"

  def unknown(doc, trace):
    with_parent(doc, trace)
    doc["evidence"]["/components/0/architecture/hidden_size"] = {
      "state": "unknown",
      "reason": "missing",
    }

  read(tmp_path, unknown, "width unavailable")
