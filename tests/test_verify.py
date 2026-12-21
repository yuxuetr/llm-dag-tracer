"""Compare portable measurements to independent public declarations."""

import json
from pathlib import Path

import pytest

from llm_dag_tracer import verify


@pytest.fixture
def pair():
  root = Path(__file__).parent
  return (
    json.loads((root / "fixtures/upstream/qwen3-8b.json").read_bytes()),
    json.loads((root.parent / "examples/qwen3-8b.evidence.json").read_bytes()),
  )


def fields(pair, component="text"):
  config, doc = pair
  return {r["field"]: r for r in verify.compare_config(config, doc, component)}


@pytest.mark.parametrize(
  "field,wrong",
  [
    ("vocab_size", 151937),
    ("max_position_embeddings", 40961),
    ("activation", "relu"),
    ("norm_eps", 2e-6),
  ],
)
def test_declared_field_mutation(pair, field, wrong):
  before = fields(pair)
  assert before[field]["status"] == "match"
  pair[1]["components"][0]["architecture"][field] = wrong
  after = fields(pair)
  assert [key for key in after if before[key] != after[key]] == [field]
  assert after[field]["status"] == "mismatch"
  assert after[field]["pointer"] == f"/components/0/architecture/{field}"


def test_unknown_conflict_and_missing_component(pair):
  config, doc = pair
  del config["rms_norm_eps"]
  assert fields(pair)["norm_eps"]["status"] == "unknown"
  entry = doc["evidence"]["/components/0/architecture/activation"]
  entry["state"] = "conflict"
  assert fields(pair)["activation"]["status"] == "conflict"
  with pytest.raises(ValueError, match="component"):
    fields(pair, "audio")
