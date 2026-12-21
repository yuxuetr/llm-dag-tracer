"""Config input parity, scope and validation against upstream Transformers."""

import copy
import json
from pathlib import Path

import pytest
import torch
import transformers as tf

from llm_dag_tracer import discover_components
from llm_dag_tracer.meta_loader import load_config, load_config_json, prepare_meta_model


def test_config_inputs_preserve_caller_and_match_upstream(tmp_path: Path) -> None:
  data = {
    "model_type": "qwen3",
    "torch_dtype": "bfloat16",
    "rope_scaling": {"type": "linear", "factor": 2.0},
    "auto_map": {"AutoConfig": "unused.CustomConfig"},
    "architectures": ["Qwen3ForCausalLM"],
  }
  raw = json.dumps(data)
  path = tmp_path / "config.json"
  path.write_text(raw)
  expected = tf.Qwen3Config.from_dict(json.loads(raw))
  original = expected.to_dict()
  for cfg, _ in (
    load_config_json(raw, model_id="test/qwen"),
    load_config(data),
    load_config(path),
    load_config(tmp_path),
    load_config(expected),
  ):
    assert type(cfg) is tf.Qwen3Config
    assert cfg.dtype == torch.bfloat16
    actual = cfg.to_dict()
    actual["_name_or_path"] = original["_name_or_path"]
    assert actual == original
    cfg.architectures.clear()
  assert json.loads(raw) == data
  assert expected.to_dict() == original
  assert load_config_json(raw, model_id="test/qwen")[0].name_or_path == "test/qwen"


@pytest.mark.parametrize(
  "bad",
  [None, [], "text", {}, {"model_type": " "}, {"model_type": 42}, {"model_type": "missing_arch"}],
)
def test_invalid_config_input_fails_consistently(bad: object, tmp_path: Path) -> None:
  raw = json.dumps(bad)
  path = tmp_path / "config.json"
  path.write_text(raw)
  error, field = (ValueError, "model_type") if isinstance(bad, dict) else (TypeError, "root")
  with pytest.raises(error, match=field):
    load_config_json(raw)
  for obj in [path, tmp_path] + ([bad] if isinstance(bad, dict) else []):
    with pytest.raises(error, match=field):
      load_config(obj)


def test_inline_components_partial_discovery_without_remote_code(tmp_path: Path) -> None:
  data = {
    "model_type": "custom_vla",
    "auto_map": {"AutoConfig": "remote.VLAConfig"},
    "text_config": {"model_type": "qwen2", "num_hidden_layers": 2},
    "vision_config": {"model_type": "unsupported_vision"},
    "audio_config": {},
    "torch_dtype": "bfloat16",
  }
  original = copy.deepcopy(data)
  raw = json.dumps(data)
  path = tmp_path / "config.json"
  path.write_text(raw)
  (tmp_path / "remote.py").write_text("raise AssertionError('executed remote config')")
  for obj in [data, path, tmp_path, load_config_json(raw)[0]]:
    info = discover_components(obj)
    assert info["components"] == ["text"]
    assert "vision_config" in info["warnings"][0]
    assert "audio_config" in info["warnings"][0]
    prepared = prepare_meta_model(obj)
    assert prepared.metadata.dtype == "bfloat16"
    assert info["warnings"][0] in prepared.warnings
  assert original == data


def test_invalid_builtin_cannot_be_downgraded_to_inline_fallback() -> None:
  data = {
    "model_type": "qwen3",
    "num_labels": 1,
    "problem_type": "single_label_classification",
    "text_config": {"model_type": "qwen2"},
  }
  with pytest.raises(ValueError, match="num_labels"):
    load_config(data)
