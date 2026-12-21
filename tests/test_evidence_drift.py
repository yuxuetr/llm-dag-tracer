import json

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
        "parameters": {"unique": 4, "buffers": {"non_persistent_bytes": 16}},
        "traces": [{"compute": {"full_activation_bytes": 32, "full_flops": 64}}],
      }
    ],
  }
  (left / "test.json").write_text(json.dumps(original))
  assert compare(left, right)["unexpected"]
  original["provenance"]["transformers_version"] = "2"
  c = original["components"][0]
  c["parameters"]["buffers"]["non_persistent_bytes"] = 0
  c["traces"][0]["compute"]["full_activation_bytes"] = 40
  (right / "test.json").write_text(json.dumps(original))
  result = compare(left, right)
  assert not result["unexpected"] and len(result["measurements"]) == 2
  c["parameters"]["unique"] = 5
  c["traces"][0]["compute"]["full_flops"] = 65
  (right / "test.json").write_text(json.dumps(original))
  assert len(compare(left, right)["unexpected"]) == 2
