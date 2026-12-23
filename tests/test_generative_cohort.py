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
  file.write_bytes(raw + b" ")
  assert batch([pin], tmp_path, tmp_path / "unused", tmp_path / "retry")[0]["status"] == "failed"
