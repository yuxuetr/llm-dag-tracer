import hashlib
import json
from copy import deepcopy

import pytest
import verification_matrix as matrix
from generative_cohort import load_pins


def test_planned_before_reports(tmp_path):
  pins = load_pins() + load_pins(expansion=True)
  results = [dict(pin, status="passed", stage="report") for pin in pins if not pin.get("skip")]
  results[0].update(status="unsupported", stage="mapping")
  cases = matrix.public_cases(pins, results)
  assert len(cases) == 76
  assert sum(c.get("excluded") == "gated" for c in cases) == 1
  assert cases[0]["native"] == {"status": "unsupported", "stage": "mapping"}
  assert cases[1]["native"]["status"] == "passed"
  assert matrix.read_capture(cases[1], tmp_path, tmp_path / "missing") is None
  assert cases[1]["report"] == "missing"
  assert cases[1]["components"] == ["text"]
  assert matrix.public_cases(pins, results[1:])[0]["native"]["status"] == "missing"
  assert matrix.public_cases(pins, results[::-1]) == matrix.public_cases(pins, results)
  for rows in (
    results + results[:1],
    [dict(results[0], revision="0" * 40)],
    [dict(results[0], status="skipped")],
  ):
    with pytest.raises(ValueError):
      matrix.public_cases(pins, rows)
  with pytest.raises(ValueError):
    matrix.public_cases(pins + pins[:1], results)


def test_reference_binding():
  from llm_dag_tracer.verify import bind_config

  cases = matrix.references()
  assert len(cases) == 27
  assert sum(len(c["components"]) for c in cases) == 29
  for case in cases:
    raw = matrix.reference_input(case)
    cfg = json.loads(raw)

    data = {k: v for k, v in cfg.items() if k not in ("_name_or_path", "_commit_hash")}
    sha = hashlib.sha256(
      json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    identity = {"model_id": None, "config_origin": "declared", "config_sha256": sha}
    doc: dict = {"identity": identity, "components": [{"id": c} for c in case["components"]]}
    assert bind_config(raw, doc) == cfg
    matrix.check_reference(case, doc)
    wrong = deepcopy(doc)
    wrong["identity"]["source_revision"] = "0" * 40
    with pytest.raises(ValueError):
      matrix.check_reference(case, wrong)
    with pytest.raises(ValueError):
      matrix.check_reference(case, dict(doc, components=[]))
    matrix.check_reference(case, doc)
