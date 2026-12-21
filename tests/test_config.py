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


def test_effective_gpt2_aliases_defaults_and_overrides(tmp_path: Path) -> None:
  from llm_dag_tracer import extract_from_config_json

  data = {
    "model_type": "gpt2",
    "n_embd": 64,
    "n_head": 4,
    "n_layer": 2,
    "n_positions": 128,
    "n_inner": None,
    "vocab_size": 128,
    "torch_dtype": "bfloat16",
    "activation_function": "relu",
    "layer_norm_epsilon": 2e-5,
  }
  cfg = tf.GPT2Config.from_dict(data.copy())
  raw = json.dumps(data)
  (tmp_path / "config.json").write_text(raw)
  for source in (data, tmp_path, tmp_path / "config.json"):
    prep = prepare_meta_model(source)
    m = prep.metadata
    assert (m.hidden_size, m.num_hidden_layers) == (cfg.n_embd, cfg.n_layer)
    assert (m.head_dim, m.num_attention_heads) == (16, cfg.n_head)
    assert m.max_position_embeddings == cfg.n_positions
    assert m.intermediate_size == prep.wrapper.m.transformer.h[0].mlp.c_fc.weight.shape[1] == 256
    assert (m.norm_eps, m.activation) == (cfg.layer_norm_epsilon, cfg.activation_function)
    assert m.dtype == "bfloat16"
    assert m.config_sources["hidden_size"] == "declared:n_embd"
    assert m.config_sources["head_dim"] == "derived"
    assert m.config_sources["intermediate_size"] == "derived"
    assert m.config_sources["dtype"] == "declared:torch_dtype"
  assert prepare_meta_model(cfg).metadata.config_sources["hidden_size"] == "config"
  traced = json.loads(extract_from_config_json(raw, dtype="float16", seq_len=4))["model"]
  assert traced["dtype"] == "float16"
  assert traced["config_sources"]["dtype"] == "override"
  assert traced["config_sources"]["num_attention_heads"] == "declared:n_head"
  data["n_inner"] = 192
  assert prepare_meta_model(data).metadata.intermediate_size == 192


def test_t5_head_dimension_and_default_sources() -> None:
  data = {
    "model_type": "t5",
    "d_model": 64,
    "num_heads": 4,
    "num_layers": 2,
    "vocab_size": 128,
    "d_kv": 12,
    "d_ff": 192,
  }
  m = prepare_meta_model(data, component="encoder").metadata
  assert m.head_dim == 12
  assert m.config_sources["head_dim"] == "declared:d_kv"
  assert m.norm_eps == tf.T5Config().layer_norm_epsilon
  assert m.config_sources["norm_eps"] == "default"
  assert m.activation == "relu"
  assert m.dtype == "float32"
  assert m.config_sources["dtype"] == "fallback"


def test_explicit_rope_dtype_precedence_and_quantization() -> None:
  data = {
    "model_type": "qwen3",
    "num_hidden_layers": 2,
    "hidden_size": 128,
    "head_dim": 32,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "dtype": "float16",
    "torch_dtype": "bfloat16",
    "rope_scaling": {"type": "linear", "factor": 2.0},
    "rope_theta": 500000,
    "quantization_config": {"quant_method": "awq", "bits": 4},
  }
  m = prepare_meta_model(data).metadata
  assert m.dtype == "float16" and m.config_sources["dtype"] == "declared:dtype"
  assert m.rope_scaling["rope_type"] == "linear" and m.rope_theta == 500000
  assert m.config_sources["rope_theta"] == "declared:rope_theta"
  assert m.config_sources["quantization"] == "declared:quantization_config"
  assert m.quantization.bits == 4
  assert m.config_sources["max_position_embeddings"] == "default"
  assert m.config_sources["activation"] == "default"
  data["max_position_embeddings"] = m.max_position_embeddings
  data["dtype"] = None
  m = prepare_meta_model(data).metadata
  assert m.config_sources["max_position_embeddings"] == "declared:max_position_embeddings"
  assert m.config_sources["dtype"] == "declared:torch_dtype"


@pytest.mark.parametrize(
  "field",
  [
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "num_hidden_layers",
    "head_dim",
    "max_position_embeddings",
    "vocab_size",
  ],
)
def test_nonpositive_dimensions_are_not_defaults(field: str) -> None:
  with pytest.raises(ValueError, match=field):
    load_config({"model_type": "qwen3", field: 0})
  cfg = tf.Qwen3Config()
  setattr(cfg, field, -1)
  with pytest.raises(ValueError, match=field):
    prepare_meta_model(cfg)


def test_invalid_dtype_override_is_not_silently_float32() -> None:
  with pytest.raises(ValueError, match="dtype"):
    prepare_meta_model(tf.GPT2Config(), dtype_override="floaat16")


@pytest.mark.parametrize("field", ["n_embd", "n_inner", "n_layer", "n_head", "n_positions"])
def test_gpt2_alias_error_names_declared_field(field: str) -> None:
  with pytest.raises(ValueError, match=field):
    load_config_json(json.dumps({"model_type": "gpt2", field: 0}))


def test_null_and_nested_rope_sources() -> None:
  data = {
    "model_type": "qwen3",
    "num_hidden_layers": 1,
    "rope_parameters": {"rope_type": "default", "rope_theta": 25000.0},
    "torch_dtype": None,
  }
  m = prepare_meta_model(data).metadata
  assert m.rope_theta == 25000.0
  assert m.config_sources["rope_theta"] == "declared:rope_parameters.rope_theta"
  assert m.config_sources["dtype"] == "fallback"
