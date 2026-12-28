"""Offline replay against independent source locks, including missing observations."""

import hashlib
import json
from pathlib import Path

import pytest
from test_upstream import FIXTURES
from test_verify import text_prefill

from llm_dag_tracer.verify import evaluate, verify_sources


@pytest.fixture
def archive():
  cfg = json.loads((FIXTURES / "qwen3-8b.json").read_bytes())
  root = Path(__file__).parents[1]
  doc = json.loads((root / "examples/qwen3-8b.evidence.json").read_bytes())
  return cfg, doc


def replay(cfg, doc, **opts):
  raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
  digest = hashlib.sha256(raw).hexdigest()
  lock = {"model_id": "test/fixture", "revision": "a" * 40, "raw_sha256": digest}
  doc["identity"].update(
    model_id=lock["model_id"], source_revision=lock["revision"], config_sha256=digest
  )
  report = verify_sources(raw, doc, "text", lock, **opts)
  return evaluate(report, strict=True, identity="captured")


def field(result, name):
  (row,) = [r for r in result["rows"] if r["field"] == name]
  return row


@pytest.mark.parametrize("nested", [False, True])
def test_class_comes_from_local_mapping_and_selected_declaration(archive, nested):
  scope, doc = archive
  cfg = {"architectures": ["ParentModel"], "text_config": scope} if nested else scope
  item = doc["components"][0]
  original = item["resolved_class"]
  assert replay(cfg, doc)["passed"]
  for replacement in ("BertForSequenceClassification", "LlamaForCausalLM", "Qwen3Model", None):
    item["resolved_class"] = replacement
    result = replay(cfg, doc)
    assert result["failures"] == ["field:resolved_class"]
    row = field(result, "resolved_class")
    assert row["expected"] == original
    assert row["status"] == ("unknown" if replacement is None else "mismatch")
  item.update(resolved_class=original, architectures=[original])
  assert replay(cfg, doc)["passed"]
  doc["evidence"]["/components/0/resolved_class"] = {"state": "unknown"}
  assert replay(cfg, doc)["failures"] == ["field:resolved_class"]


def test_wrong_or_ambiguous_declaration_does_not_certify_itself(archive):
  cfg, doc = archive
  for names in (["OtherForCausalLM"], ["Qwen3ForCausalLM", "Qwen3Model"]):
    cfg["architectures"] = names
    doc["components"][0]["architectures"] = names
    doc["components"][0]["resolved_class"] = names[0]
    result = replay(cfg, doc)
    assert "field:resolved_class" in result["failures"]
    assert field(result, "resolved_class")["status"] == "unsupported"


@pytest.mark.parametrize("pooled", [False, True])
def test_base_and_pooled_selections_use_the_correct_local_class(archive, pooled):
  cfg, doc = archive
  item = doc["components"][0]
  item["resolved_class"] = "Qwen3Model"
  if pooled:
    item["pooling"] = "lasttoken"
    item["traces"] = [text_prefill("sentence_embedding", [2, 4096])]
  else:
    cfg["architectures"] = ["Qwen3Model"]
    item["architectures"] = cfg["architectures"]
    item["traces"] = [text_prefill("last_hidden_state", [2, 8, 4096])]
  assert replay(cfg, doc)["passed"]
  item["resolved_class"] = "LlamaModel"
  assert replay(cfg, doc)["failures"] == ["field:resolved_class"]
