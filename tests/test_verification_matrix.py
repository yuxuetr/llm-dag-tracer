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


def test_cell_decisions():
  from llm_dag_tracer.verify import _row

  path = "/components/0/traces/0/cache/fixed_state_bytes"
  root = path.rsplit("/", 1)[0]
  proof = {"state": "known", "sources": [{"kind": "graph", "locator": "cache"}]}
  doc = {"evidence": {root: proof}}

  def compare(observed, expected, mode="decode", extra=()):
    row = _row(doc, "fixed_state_bytes", path, observed, expected, "GraphIR", "bytes")
    return matrix.cell(doc, "text", "cache", [row, *extra], profile={"mode": mode})

  zero = compare(0, 0)
  assert zero["status"] == "verified"
  assert zero["comparisons"][0]["evidence"] == proof
  assert compare(False, 0)["status"] == "mismatch"
  assert compare(False, False)["status"] == "verified"
  assert compare(None, 0)["status"] == "unknown"
  assert compare(0, None)["status"] == "unknown"
  other = compare(1, 0, "prefill")
  assert other["status"] == "mismatch" and zero["profile"] != other["profile"]
  assert compare(0, 0, extra=compare(0, 1)["comparisons"])["status"] == "mismatch"
  for state in ("unknown", "conflict", "unsupported", "not_applicable"):
    doc["evidence"][path] = {"state": state, "reason": "child"}
    assert compare(0, 0)["status"] == ("unknown" if state == "not_applicable" else state)
  doc["evidence"].pop(path)
  assert compare(0, 0) == zero
  assert compare(0, 0, extra=zero["comparisons"]) == zero
  with pytest.raises(ValueError):
    compare(0, 0, extra=[dict(zero["comparisons"][0], unit="tokens")])


def test_cell_keeps_alias_conflicts():
  from llm_dag_tracer.verify import compare_config

  doc = {
    "components": [{"id": "text", "model_type": "gpt2", "architecture": {"hidden_size": 12}}],
    "evidence": {},
  }
  rows = compare_config({"model_type": "gpt2", "n_embd": 12, "hidden_size": 13}, doc, "text")
  conflict = matrix.cell(
    doc, "text", "architecture", [r for r in rows if r["field"] == "hidden_size"]
  )
  assert conflict["status"] == "conflict"
  assert len(conflict["comparisons"][0]["declarations"]) == 2


def test_configuration_matrix():
  from pathlib import Path

  import transformers
  from test_upstream import public_config

  doc = json.loads((Path(__file__).parents[1] / "examples/qwen3-8b.evidence.json").read_bytes())
  doc["provenance"]["transformers_version"] = transformers.__version__
  cfg = public_config("qwen3-8b")

  def fields():
    return {c["field"]: c for c in matrix.architecture(cfg, doc, 0)}

  before = fields()
  assert len(before) == 18 and before["hidden_size"]["status"] == "verified"
  assert before["num_experts"]["status"] == "not_applicable"
  arch = doc["components"][0]["architecture"]
  width = arch["hidden_size"]
  for bad, expected in ((width + 1, "mismatch"), (None, "unknown")):
    arch["hidden_size"] = bad
    after = fields()
    assert after["hidden_size"]["status"] == expected
    assert [key for key in before if before[key] != after[key]] == ["hidden_size"]
  arch["hidden_size"] = width
  assert fields() == before
  gaps = list(matrix.missing_architecture("text"))
  assert len(gaps) == 18 and {c["status"] for c in gaps} == {"unknown"}


def test_context_cannot_come_from_tokenizer():
  from test_upstream import public_config

  path = "/components/0/architecture/max_position_embeddings"
  arch = {"max_position_embeddings": 2048}
  doc = {
    "components": [{"id": "text", "model_type": "bloom", "architecture": arch}],
    "evidence": {
      path: {"state": "known", "sources": [{"kind": "config", "locator": "model_max_length"}]}
    },
  }
  with pytest.raises(ValueError, match="context"):
    list(matrix.architecture(public_config("bloom-560m"), doc, 0))
