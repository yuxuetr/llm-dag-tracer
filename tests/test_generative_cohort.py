"""Keep unsupported and unavailable inputs visible during the offline replay."""

import hashlib
import json

import pytest
from generative_cohort import batch, load_pins
from test_upstream import SOURCES, SPEECH_CONFIGS, T5_VARIANTS


def test_locked_batch_excludes_previous_snapshots():
  pins = load_pins()
  previous = SOURCES | T5_VARIANTS | SPEECH_CONFIGS
  assert len(pins) == 20
  assert {p["repo"] for p in pins}.isdisjoint({r for r, _, _ in previous.values()})
  assert len({p["sha256"] for p in pins}) == len(pins)
  with pytest.raises(ValueError, match="duplicate"):
    load_pins([*pins, pins[0]])
  with pytest.raises(ValueError, match="revision"):
    load_pins([{**pins[0], "revision": "main"}])


def test_expansion_adds_56_distinct_public_causal_configs():
  previous = list((SOURCES | T5_VARIANTS | SPEECH_CONFIGS).values())
  previous.extend((p["repo"], p["revision"], p["sha256"]) for p in load_pins())
  extra = load_pins(expansion=True)
  assert len(extra) == 56
  assert {p["repo"] for p in extra}.isdisjoint(r for r, _, _ in previous)
  assert {p["sha256"] for p in extra}.isdisjoint(d for _, _, d in previous)
  assert all(not p.get("skip") and p["architecture"].endswith("ForCausalLM") for p in extra)
  assert len({p["family"] for p in extra}) == 28
  with pytest.raises(ValueError, match="duplicate digest"):
    load_pins([extra[0], dict(extra[1], sha256=extra[0]["sha256"])])
  with pytest.raises(ValueError, match="duplicate repo"):
    load_pins([extra[0], dict(extra[1], repo=extra[0]["repo"])])


def test_batch_preserves_failures(tmp_path):
  raw = json.dumps({"model_type": "unknown_family", "architectures": ["TestForCausalLM"]}).encode()
  pin = {
    "repo": "sample/model",
    "revision": "a" * 40,
    "sha256": hashlib.sha256(raw).hexdigest(),
    "architecture": "TestForCausalLM",
    "family": "unknown_family",
  }
  file = tmp_path / "models--sample--model" / "snapshots" / pin["revision"] / "config.json"
  file.parent.mkdir(parents=True)
  file.write_bytes(raw)
  pins = [pin, dict(pin, repo="sample/missing"), dict(pin, skip="gated")]
  rows = batch(pins, tmp_path, tmp_path / "unused", tmp_path / "reports")
  assert [r["status"] for r in rows] == ["unsupported", "missing", "skipped"]
  assert [r["stage"] for r in rows] == ["mapping", "snapshot", "access"]
  file.write_bytes(raw + b" ")
  row = batch([pin], tmp_path, tmp_path / "unused", tmp_path / "retry")[0]
  assert (row["status"], row["stage"]) == ("failed", "snapshot")


def test_batch_isolates_official_rejection_from_trace_failure(tmp_path, monkeypatch):
  import generative_cohort

  valid = {"model_type": "xlstm", "architectures": ["xLSTMForCausalLM"]}
  pins = []
  for name, config in (("bad", dict(valid, chunkwise_kernel="invalid")), ("ok", valid)):
    raw = json.dumps(config).encode()
    directory = tmp_path / f"models--sample--{name}" / "snapshots" / ("b" * 40)
    directory.mkdir(parents=True)
    (directory / "config.json").write_bytes(raw)
    pins.append(
      {
        "repo": f"sample/{name}",
        "revision": directory.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "family": "xlstm",
        "architecture": "xLSTMForCausalLM",
      }
    )

  def fail_trace(*args, **kwargs):
    raise ValueError("trace failure")

  monkeypatch.setattr(generative_cohort, "HF_HUB_OFFLINE", True)
  monkeypatch.setattr(generative_cohort, "trace_model", fail_trace)
  rejected, failed = batch(pins, tmp_path, tmp_path / "unused", tmp_path / "reports")
  assert rejected["status"] == failed["status"] == "failed"
  assert rejected["stage"] == "official_config" and "chunkwise_kernel" in rejected["error"]
  assert failed["stage"] == "replay" and "trace failure" in failed["error"]


def test_mutations_retain_false_alarms_and_inapplicable_fields():
  from evidence_mutations import measure

  dims = {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}
  doc = {
    "components": [{"id": "text", "architecture": dims.copy()}],
    "evidence": {"/components/0/architecture": {"state": "known", "sources": [{}]}},
  }
  fields = measure(dims, doc, 0)
  assert fields["num_attention_heads"] == {
    "unchanged": "match",
    "absent": "unknown",
    "changed": "mismatch",
    "swapped": "mismatch",
    "equal_size": "mismatch",
  }
  assert fields["hidden_size"] == {"unchanged": "undeclared"}
  doc["components"][0]["architecture"]["head_dim"] = 12
  measured = measure(dims, doc, 0)
  assert measured["head_dim"] == {"unchanged": "mismatch"}
  assert measured["num_attention_heads"]["equal_size"] == "inapplicable"
  dims["num_key_value_heads"] = 4
  assert measure(dims, doc, 0)["num_attention_heads"]["swapped"] == "inapplicable"


def test_semantic_changes_preserve_nested_inputs_and_detect_conflicts():
  from copy import deepcopy

  from evidence_mutations import measure

  text = {
    "model_type": "deepseek_v2",
    "rope_parameters": {"rope_theta": 10000},
    "hidden_act": "silu",
    "layer_types": ["full_attention", "sliding_attention"],
    "moe_intermediate_size": 24,
    "n_shared_experts": 2,
  }
  config = {"thinker_config": {"text_config": text}}
  doc = {
    "components": [
      {
        "id": "text",
        "layers": [{"stack": "text", "type": k} for k in text["layer_types"]],
        "architecture": {
          "rope_theta": 10000,
          "rope_scaling": {"rope_theta": 10000},
          "activation": "silu",
          "moe_intermediate_size": 24,
          "num_shared_experts": 2,
          "shared_intermediate_size": 48,
        },
      }
    ],
    "evidence": {"/components/0": {"state": "known", "sources": [{}]}},
  }
  original = deepcopy((config, doc))
  fields = measure(config, doc, 0)
  assert (config, doc) == original
  baseline = {"unchanged": "match", "changed": "mismatch", "absent": "unknown"}
  for key in (
    "activation",
    "moe_intermediate_size",
    "num_shared_experts",
    "shared_intermediate_size",
  ):
    assert fields[key] == baseline
  assert fields["rope_theta"] == {**baseline, "conflicting": "conflict"}
  assert fields["layer_types"] == {**baseline, "reordered": "mismatch"}
  assert fields["norm_eps"] == {"unchanged": "undeclared"}
  text["rope_theta"] = 20000
  assert measure(config, doc, 0)["rope_theta"] == {"unchanged": "conflict"}


def test_mutation_gate_rejects_lost_coverage():
  from evidence_mutations import passed

  counts = {
    "unchanged.match": 298,
    "changed.mismatch": 298,
    "absent.unknown": 298,
    "swapped.mismatch": 32,
    "equal_size.mismatch": 84,
  }
  semantic = {
    "unchanged.match": 156,
    "changed.mismatch": 156,
    "absent.unknown": 156,
    "conflicting.conflict": 23,
    "reordered.mismatch": 3,
  }
  report = {
    "counts": counts,
    "semantic_counts": semantic,
    "issues": [],
    "unavailable": ["unavailable"] * 5,
  }
  assert passed(report)
  assert not passed({**report, "issues": [["unexpected"]]})
  assert not passed({**report, "unavailable": ["unavailable"] * 6})
  for key, limit in counts.items():
    assert not passed({**report, "counts": {**counts, key: limit - 1}})
  for key, limit in semantic.items():
    assert not passed({**report, "semantic_counts": {**semantic, key: limit - 1}})
