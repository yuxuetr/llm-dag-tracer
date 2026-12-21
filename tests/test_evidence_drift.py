import json

import pytest
from evidence_drift import compare


def test_drift_separates_observations_from_architecture(tmp_path):
  left = tmp_path / "left"
  right = tmp_path / "right"
  left.mkdir()
  right.mkdir()
  original = {
    "provenance": {"transformers_version": "1"},
    "components": [
      {
        "id": "text",
        "parameters": {"unique": 4, "buffers": {"non_persistent_bytes": 16}},
        "traces": [{"mode": "prefill", "compute": {"full_activation_bytes": 32, "full_flops": 64}}],
      }
    ],
  }
  (left / "test.json").write_text(json.dumps(original))
  assert compare(left, right)["unexpected"]
  (right / "test.json").write_text(json.dumps(original))
  same = compare(left, right)
  assert not (same["lost"] or same["gained"] or same["measurements"] or same["unexpected"])
  original["provenance"]["transformers_version"] = "2"
  c = original["components"][0]
  c["parameters"]["buffers"]["non_persistent_bytes"] = 0
  c["traces"][0]["compute"]["full_activation_bytes"] = 40
  (right / "test.json").write_text(json.dumps(original))
  result = compare(left, right)
  assert not result["unexpected"] and len(result["measurements"]) == 2
  assert not result["lost"] and not result["gained"]
  c["parameters"]["unique"] = 5
  c["traces"][0]["compute"]["full_flops"] = 65
  (right / "test.json").write_text(json.dumps(original))
  assert len(compare(left, right)["unexpected"]) == 2


@pytest.mark.parametrize(
  "kind,before,after",
  [
    ("field", ["text", "field", "head_dim"], ["text", "field", "norm_eps"]),
    ("mode", ["text", "mode", "decode"], ["text", "mode", "prefill"]),
    ("component", ["text", "component"], ["vision", "component"]),
  ],
)
def test_drift_localizes_losses_even_when_totals_match(tmp_path, kind, before, after):
  left, right = tmp_path / "left", tmp_path / "right"
  left.mkdir()
  right.mkdir()
  component = {
    "id": "text",
    "architecture": {"head_dim": 128, "norm_eps": None},
    "traces": [{"mode": "decode"}],
  }
  doc = {"provenance": {"transformers_version": "1"}, "components": [component]}
  (left / "test.json").write_text(json.dumps(doc))
  if kind == "field":
    component["architecture"].update(head_dim=None, norm_eps=1e-6)
  elif kind == "mode":
    component["traces"][0]["mode"] = "prefill"
  else:
    component["id"] = "vision"
  (right / "test.json").write_text(json.dumps(doc))
  result = compare(left, right)
  assert result["unexpected"] and not result["measurements"]
  assert result["lost"] == [["test.json", *before]]
  assert result["gained"] == [["test.json", *after]]
