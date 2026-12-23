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
  assert result["width_evidence"] == "/components/0/architecture/hidden_size"
  assert result["model_id"] == "Qwen/Qwen3-8B" and result["source_revision"] is None
  assert result["config_origin"] == "declared" and result["config_sha256"].startswith("fd4b10f2")
  assert result["weak_identity"] == ["incomplete_origin"]
  assert result["flops_per_mac"] is None


def test_explicit_convention_and_mutable_revision(tmp_path):
  def edit(doc, trace):
    doc["schema_version"] = "1.1.0"
    doc["identity"]["source_revision"] = "main"
    doc["diagnostics"][0]["reason"] = "mutable_revision"
    doc["diagnostics"].append({"code": "other", "pointer": "/identity", "reason": "unrelated"})
    trace["compute"].update(flops_per_mac=2, full_flops=0)

  result = read(tmp_path, edit)
  assert result["source_revision"] == "main" and result["weak_identity"] == ["mutable_revision"]
  assert result["flops_per_mac"] == 2 and result["full_flops"] == 0


@pytest.mark.parametrize("version", ["2.0.0", "1", "1.01.0", "1.1.x", None])
def test_unsupported_version(tmp_path, version):
  read(tmp_path, lambda doc, _: doc.update(schema_version=version), "Unsupported report")


def test_missing_decode_and_optional_measurements(tmp_path):
  read(tmp_path, lambda _, trace: trace.update(mode="prefill"), "missing decode")
  read(tmp_path, lambda doc, _: doc["components"].clear(), "missing text")

  def omit(doc, trace):
    doc["components"][0].pop("parameters")
    trace.pop("cache")
    trace["compute"].pop("full_flops")
    for key in list(doc["evidence"]):
      if key.startswith(("/components/0/parameters", "/components/0/traces/0/cache")):
        del doc["evidence"][key]

  result = read(tmp_path, omit)
  assert result["unique"] is None
  assert result["per_layer"] is None and result["full_flops"] is None
  assert result["compute_coverage"] == "partial"


def test_width_uses_the_most_specific_evidence(tmp_path):
  def with_parent(doc, _):
    entries = doc["evidence"]
    path = "/components/0/architecture"
    entries[path] = entries.pop(path + "/hidden_size")

  result = read(tmp_path, with_parent)
  assert result["origin"] == "hidden_size"
  assert result["width_evidence"] == "/components/0/architecture"

  def omitted(doc, trace):
    with_parent(doc, trace)
    del doc["components"][0]["architecture"]["hidden_size"]

  read(tmp_path, omitted, "width unavailable")

  def unknown(doc, trace):
    with_parent(doc, trace)
    doc["components"][0]["architecture"]["hidden_size"] = None
    doc["evidence"]["/components/0/architecture/hidden_size"] = {
      "state": "unknown",
      "reason": "missing",
    }

  read(tmp_path, unknown, "width unavailable")
