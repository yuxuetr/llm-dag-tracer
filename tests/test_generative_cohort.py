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
    "unchanged.match": 160,
    "changed.mismatch": 160,
    "absent.unknown": 160,
    "conflicting.conflict": 23,
    "reordered.mismatch": 3,
  }
  report = {
    "counts": counts,
    "semantic_counts": semantic,
    "issues": [],
    "unavailable": ["NX-AI/xLSTM-7b", "meta-llama/Llama-3.1-8B-Instruct"],
  }
  assert passed(report)
  assert not passed({**report, "issues": [["unexpected"]]})
  assert not passed({**report, "unavailable": ["LiquidAI/LFM2-8B-A1B"]})
  for key, limit in counts.items():
    assert not passed({**report, "counts": {**counts, key: limit - 1}})
  for key, limit in semantic.items():
    assert not passed({**report, "semantic_counts": {**semantic, key: limit - 1}})


def test_expansion_gate_rejects_lost_measurements_and_displaced_pins():
  from evidence_mutations import passed

  report = {
    "counts": {
      "unchanged.match": 377,
      "changed.mismatch": 377,
      "absent.unknown": 377,
      "swapped.mismatch": 78,
      "equal_size.mismatch": 98,
      "unchanged.not_applicable": 2,
    },
    "semantic_counts": {
      "unchanged.match": 215,
      "changed.mismatch": 215,
      "absent.unknown": 215,
      "conflicting.conflict": 46,
      "reordered.mismatch": 4,
    },
    "issues": [],
    "unavailable": ["microsoft/Phi-3.5-MoE-instruct", "apple/OpenELM-270M"],
  }
  assert passed(report, expansion=True)
  assert not passed({**report, "issues": [["unexpected"]]}, expansion=True)
  assert not passed({**report, "unavailable": ["bigcode/starcoder2-3b"]}, expansion=True)
  for group in ("counts", "semantic_counts"):
    for key, limit in report[group].items():
      lower = {**report[group], key: limit - 1}
      assert not passed({**report, group: lower}, expansion=True)


def test_expansion_scoring_binds_snapshot_and_requires_text_only(tmp_path, monkeypatch):
  import evidence_mutations as mutations

  raw = b'{"model_type":"starcoder2","norm_epsilon":0.00001}'
  digest = hashlib.sha256(raw).hexdigest()
  rev = "a" * 40
  pin = {"repo": "test/model", "revision": rev, "sha256": digest}
  monkeypatch.setattr(mutations, "load_pins", lambda *, expansion: [pin] if expansion else [])
  monkeypatch.setattr(mutations, "HF_HUB_CACHE", tmp_path)
  root = tmp_path / "models--test--model" / "snapshots" / rev
  root.mkdir(parents=True)
  (root / "config.json").write_bytes(raw)
  assert mutations.score(None, tmp_path)["unavailable"] == [pin["repo"]]
  normalized = json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")).encode()
  doc = {
    "identity": {
      "model_id": pin["repo"],
      "source_revision": rev,
      "config_origin": "declared",
      "config_sha256": hashlib.sha256(normalized).hexdigest(),
    },
    "components": [{"id": "text", "architecture": {"norm_eps": 1e-5}}],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }
  path = tmp_path / "test--model.json"
  path.write_text(json.dumps(doc))
  report = mutations.score(None, tmp_path)
  assert not report["issues"] and not report["unavailable"]
  assert report["semantic_counts"]["changed.mismatch"] == 1
  doc["components"] *= 2
  path.write_text(json.dumps(doc))
  with pytest.raises(ValueError, match="text"):
    mutations.score(None, tmp_path)
  doc["components"].pop()
  doc["identity"]["source_revision"] = "f" * 40
  path.write_text(json.dumps(doc))
  with pytest.raises(ValueError, match="revision"):
    mutations.score(None, tmp_path)
