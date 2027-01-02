"""Config input parity, scope and validation against upstream Transformers."""

import copy
import json
from pathlib import Path
from typing import Literal

import pytest
import torch
import transformers as tf

from llm_dag_tracer import discover_components
from llm_dag_tracer.meta_loader import load_config, load_config_json, prepare_meta_model


@pytest.mark.parametrize(
  "options",
  [
    {"no_rope_layers": [1]},
    {"no_rope_layers": [1, 0, 0]},
    {"no_rope_layers": [1, 2]},
    {"no_rope_layer_interval": 0},
  ],
)
def test_smollm3_invalid_rotary_schedule(options):
  data = {"model_type": "smollm3", "num_hidden_layers": 2, **options}
  with pytest.raises(ValueError, match="no_rope_layer"):
    load_config_json(json.dumps(data))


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
    assert cfg.architectures is not None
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


@pytest.mark.parametrize("key", ["language_config", "llm_config"])
def test_inline_text_aliases_preserve_declarations(key):
  text = {
    "model_type": "bert",
    "architectures": ["BertForSequenceClassification"],
    "hidden_size": 16,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_labels": 3,
  }
  data = {"model_type": "custom_vla", key: text, "hidden_size": 77}
  assert discover_components(data)["components"] == ["text"]
  prepared = prepare_meta_model(data)
  assert prepared.wrapper.get_parameter("m.classifier.weight").shape == (3, 16)
  assert prepared.metadata.config_sources["hidden_size"] == f"declared:{key}.hidden_size"
  primary = prepare_meta_model({**data, "text_config": {**text, "hidden_size": 32}})
  assert primary.metadata.hidden_size == 32
  assert primary.metadata.config_sources["hidden_size"] == "declared:text_config.hidden_size"
  with pytest.raises(ValueError, match="no recognized inline components"):
    load_config({**data, "text_config": {"model_type": "unsupported_text"}})
  text["id2label"] = {"0": "score"}
  with pytest.raises(ValueError, match="id2label"):
    load_config_json(json.dumps(data))


def test_nested_text_alias_checked_before_framework_normalization():
  from transformers.models.auto.configuration_auto import CONFIG_MAPPING

  from llm_dag_tracer.meta_loader import build_model_metadata, select_component_config

  for family, key in (("nemotron_h_omni", "llm_config"), ("unlimited_ocr", "language_config")):
    raw = {"model_type": family, key: {"hidden_size": 640}}
    if family not in CONFIG_MAPPING:
      # Without the parent class there is no declared inline model type.
      with pytest.raises(ValueError, match="no recognized inline components"):
        load_config(raw)
      continue
    if family == "nemotron_h_omni":
      raw[key]["model_type"] = "bert"
    root, _ = load_config(raw)
    text, component = select_component_config(root)
    meta = build_model_metadata("sample", text, component, torch.float32, root, raw_config=raw)
    assert meta.hidden_size == 640
    assert meta.config_sources["hidden_size"] == f"declared:{key}.hidden_size"
    raw[key]["hidden_size"] = True
    with pytest.raises(ValueError, match=rf"{key}\.hidden_size"):
      load_config(raw)


def test_invalid_builtin_cannot_be_downgraded_to_inline_fallback() -> None:
  data = {
    "model_type": "qwen3",
    "num_labels": 1,
    "problem_type": "single_label_classification",
    "text_config": {"model_type": "qwen2"},
  }
  with pytest.raises(ValueError, match="num_labels"):
    load_config(data)


@pytest.mark.parametrize(
  "labels",
  [
    {"num_labels": True},
    {"num_labels": None, "id2label": {"0": "score"}},
    {"num_labels": 0},
    {"num_labels": 2, "id2label": {"0": "score"}},
    {"_num_labels": 2, "id2label": {"0": "score"}},
    {"id2label": {"0": "A", "2": "B"}},
    {"id2label": {"0": "A", "1": "B", "01": "C"}},
    {"id2label": {"0": "A", "1": "B"}, "label2id": {"A": 1, "B": 0}},
    {"id2label": {"0": "A"}, "label2id": {"A": False}},
  ],
)
def test_classifier_rejects_ambiguous_label_declarations(labels, tmp_path):
  data = {"model_type": "roberta", "architectures": ["RobertaForSequenceClassification"], **labels}
  raw = json.dumps(data)
  local = tmp_path / "config.json"
  local.write_text(raw)
  with pytest.raises(ValueError, match="label"):
    load_config_json(raw)
  for source in (local, data):
    with pytest.raises(ValueError, match="label"):
      load_config(source)


def test_classifier_preserves_legacy_and_integer_label_maps():
  raw = (Path(__file__).parent / "fixtures/upstream/roberta-large-mnli.json").read_text()
  data = json.loads(raw)
  data["id2label"] = {int(i): v for i, v in data["id2label"].items()}
  assert load_config(data)[0].id2label == load_config_json(raw)[0].id2label == data["id2label"]
  data["id2label"][1] = "other"
  # A label permutation at the same width is still inconsistent with the original inverse.
  with pytest.raises(ValueError, match="label"):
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
    weight = prep.wrapper.get_parameter("m.transformer.h.0.mlp.c_fc.weight")
    assert m.intermediate_size == weight.shape[1] == 256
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


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
def test_t5_actual_projections_override_unrelated_keys(family: str) -> None:
  raw = {
    "model_type": family,
    "d_model": 64,
    "num_heads": 4,
    "num_layers": 2,
    "d_kv": 12,
    "d_ff": 128,
    "vocab_size": 128,
    "feed_forward_proj": "gated-gelu",
    "intermediate_size": 99,
    "hidden_act": "relu",
  }
  p = prepare_meta_model(raw, component="text_encoder")
  weights = dict(p.wrapper.named_parameters())
  assert next(t.shape for k, t in weights.items() if k.endswith(".q.weight")) == (48, 64)
  assert next(t.shape for k, t in weights.items() if k.endswith(".wi_0.weight")) == (128, 64)
  m = p.metadata
  assert (m.head_dim, m.intermediate_size, m.activation) == (12, 128, "gelu_new")
  assert m.config_sources["intermediate_size"] == "declared:d_ff"
  assert m.config_sources["activation"] == "declared:feed_forward_proj"
  for key in ("d_kv", "d_ff", "feed_forward_proj"):
    del raw[key]
  m = prepare_meta_model(raw, component="decoder").metadata
  assert m.head_dim == 64 and m.intermediate_size != 99
  for field in ("head_dim", "intermediate_size", "activation"):
    assert m.config_sources[field] == "default"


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
  assert m.rope_scaling is not None
  assert m.rope_scaling["rope_type"] == "linear" and m.rope_theta == 500000
  assert m.config_sources["rope_theta"] == "declared:rope_theta"
  assert m.config_sources["quantization"] == "declared:quantization_config"
  assert m.quantization is not None and m.quantization.bits == 4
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


@pytest.mark.parametrize(
  "key,value",
  [("hidden_size", True), ("num_attention_heads", 0), ("rms_norm_eps", False)],
)
def test_validate_declared_tower_before_dispatch(key, value):
  data = {"model_type": "qwen2_5_vl", "text_config": {key: value}}
  with pytest.raises(ValueError, match=rf"text_config\.{key}"):
    load_config(data)


def test_tower_without_model_type_uses_official_dimension_aliases():
  data = {"model_type": "qwen2_5_vl", "vision_config": {"num_heads": False}}
  with pytest.raises(ValueError, match=r"vision_config\.num_heads"):
    load_config(data)


def test_valid_per_stage_head_counts():
  config, _ = load_config({"model_type": "segformer", "num_attention_heads": [1, 2, 5, 8]})
  assert list(config.num_attention_heads) == [1, 2, 5, 8]


def test_invalid_dtype_override_is_not_silently_float32() -> None:
  with pytest.raises(ValueError, match="dtype"):
    prepare_meta_model(tf.GPT2Config(), dtype_override="floaat16")


@pytest.mark.parametrize("field", ["n_embd", "n_inner", "n_layer", "n_head", "n_positions"])
def test_gpt2_alias_error_names_declared_field(field: str) -> None:
  with pytest.raises(ValueError, match=field):
    load_config_json(json.dumps({"model_type": "gpt2", field: 0}))


@pytest.mark.parametrize(
  "family,first,second",
  [
    ("bloom", "hidden_size", "n_embed"),
    ("gpt2", "hidden_size", "n_embd"),
    ("gpt2", "num_attention_heads", "n_head"),
    ("gpt2", "max_position_embeddings", "n_positions"),
    ("bart", "num_hidden_layers", "encoder_layers"),
    ("whisper", "num_attention_heads", "num_key_value_heads"),
  ],
)
def test_dimension_alias_conflicts_precede_framework_overrides(family, first, second, tmp_path):
  for a, b in ((first, second), (second, first)):
    raw = {"model_type": family, a: 64, b: 96}
    local = tmp_path / "config.json"
    local.write_text(json.dumps(raw))
    for source in (raw, local):
      with pytest.raises(ValueError, match="Conflicting") as caught:
        load_config(source)
      assert first in str(caught.value) and second in str(caught.value)
  equal = {"model_type": family, first: 64, second: 64}
  cfg, _ = load_config_json(json.dumps(equal))
  assert getattr(cfg, first) == 64


@pytest.mark.parametrize(
  "family,tower,fields",
  [
    ("qwen2_5_vl", "vision_config", {"num_heads": 8, "num_attention_heads": 4}),
    ("qwen2_audio", "audio_config", {"encoder_layers": 3, "num_hidden_layers": 1}),
  ],
)
def test_nested_dimension_aliases_use_the_official_child(family, tower, fields):
  with pytest.raises(ValueError, match="Conflicting") as caught:
    load_config_json(json.dumps({"model_type": family, tower: fields}))
  assert all(f"{tower}.{key}" in str(caught.value) for key in fields)


def test_dimension_aliases_are_class_local_and_allow_missing_values():
  with pytest.raises(ValueError, match="n_embed"):
    load_config({"model_type": "bloom", "n_embed": 0})
  for raw, key in [
    ({"n_embed": 96}, "n_embed"),
    ({"hidden_size": 96, "n_embed": None}, "hidden_size"),
  ]:
    m = prepare_meta_model({"model_type": "bloom", **raw}).metadata
    assert m.hidden_size == 96
    assert m.config_sources["hidden_size"] == f"declared:{key}"
  # GPT-2's width alias is unrelated to BERT's actual width.
  cfg, _ = load_config({"model_type": "bert", "hidden_size": 64, "n_embd": 96})
  assert cfg.hidden_size == 64


@pytest.mark.parametrize("bad", [0, -1, True, 4.5, "32", [32], None])
def test_distilbert_invalid_hidden_dim_before_dispatch(bad, tmp_path):
  data = {"model_type": "distilbert", "hidden_dim": bad}
  path = tmp_path / "config.json"
  path.write_text(json.dumps(data))
  for source in (data, path):
    with pytest.raises(ValueError, match="hidden_dim"):
      load_config(source)
  with pytest.raises(ValueError, match="hidden_dim"):
    load_config_json(path.read_text())
  nested = {"model_type": "encoder-decoder", "encoder": data, "decoder": {"model_type": "bert"}}
  with pytest.raises(ValueError, match=r"encoder\.hidden_dim"):
    load_config(nested)


@pytest.mark.parametrize("fold", [True, False])
def test_distilbert_invalid_effective_hidden_dim(fold):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.DistilBertConfig()
  cfg.hidden_dim = 0
  with pytest.raises(ValueError, match="hidden_dim"):
    plan_layer_folding(cfg, fold_layers=fold)
  with pytest.raises(ValueError, match="hidden_dim"):
    prepare_meta_model(cfg, fold_layers=fold)


def test_distilbert_hidden_dim_is_the_only_ffn_source():
  raw = json.loads(
    (Path(__file__).parent / "fixtures/upstream/distilbert-base-uncased.json").read_bytes()
  )
  raw["intermediate_size"] = 96
  for width, source in [(128, "declared:hidden_dim"), (None, "default")]:
    if width is None:
      del raw["hidden_dim"]
    else:
      raw["hidden_dim"] = width
    prep = prepare_meta_model(raw)
    weight = prep.wrapper.get_parameter("m.distilbert.transformer.layer.0.ffn.lin1.weight")
    assert weight.is_meta and weight.shape == (width or 3072, 768)
    assert prep.metadata.intermediate_size == weight.shape[0]
    assert prep.metadata.config_sources["intermediate_size"] == source
  cfg, _ = load_config({"model_type": "bert", "hidden_dim": 0})
  assert cfg.intermediate_size == 3072


def test_bert_head_width_cannot_come_from_foreign_ffn_or_attention_keys():
  raw = {
    "model_type": "bert",
    "architectures": ["BertModel"],
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 1,
    "d_kv": 7,
    "d_ff": 0,
    "n_inner": 0,
  }
  prep = prepare_meta_model(raw)
  assert prep.metadata.head_dim == 16
  assert prep.metadata.config_sources["head_dim"] == "derived"
  assert prep.wrapper.get_parameter("m.encoder.layer.0.attention.self.query.weight").shape == (
    64,
    64,
  )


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


@pytest.mark.parametrize(
  "family,key,value",
  [
    ("bart", "decoder_layers", 0),
    ("whisper", "decoder_layers", 0),
    ("t5", "num_decoder_layers", 0),
    ("bart", "decoder_attention_heads", -1),
    ("bart", "decoder_ffn_dim", 0),
    ("whisper", "encoder_ffn_dim", 0),
    ("whisper", "max_target_positions", -1),
    ("whisper", "max_source_positions", 0),
  ],
)
def test_invalid_stack_dimensions_fail_before_folding(family, key, value, tmp_path):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  raw = {"model_type": family, key: value}
  local = tmp_path / "config.json"
  local.write_text(json.dumps(raw))
  with pytest.raises(ValueError, match=key):
    load_config_json(local.read_text())
  for source in (raw, local):
    with pytest.raises(ValueError, match=key):
      load_config(source)
  cfg, _ = load_config({"model_type": family})
  setattr(cfg, key, value)
  with pytest.raises(ValueError, match=key):
    prepare_meta_model(cfg, component="decoder")
  with pytest.raises(ValueError, match=key):
    plan_layer_folding(cfg, fold_layers=False)


@pytest.mark.parametrize("value", [0, False, 12.5, "24", [24]])
def test_invalid_audio_stack_dimension_keeps_source_path(value):
  data = {"model_type": "qwen2_audio", "audio_config": {"encoder_ffn_dim": value}}
  with pytest.raises(ValueError, match=r"audio_config\.encoder_ffn_dim"):
    load_config(data)


def test_invalid_composite_decoder_dimension_names_the_child():
  raw = {
    "model_type": "encoder-decoder",
    "encoder": {"model_type": "bert"},
    "decoder": {"model_type": "bart", "decoder_layers": 0},
  }
  with pytest.raises(ValueError, match=r"decoder\.decoder_layers"):
    load_config(raw)


@pytest.mark.parametrize(
  "cls", [tf.T5EncoderModel, tf.MT5EncoderModel, tf.UMT5EncoderModel, tf.LongT5EncoderModel]
)
def test_t5_encoder_uses_the_config_specific_class(cls):
  from llm_dag_tracer import trace_model

  cfg = cls.config_class(d_model=64, d_kv=16, d_ff=128, num_layers=3, num_heads=4, vocab_size=128)
  with torch.device("meta"), torch.no_grad():
    reference = cls(cfg).eval()
    count = sum(p.numel() for p in reference.encoder.parameters())
  for fold in (False, True):
    graph = trace_model(cfg, component="text_encoder", seq_len=8, fold_layers=fold, enrich=False)
    assert graph.model.resolved_class == cls.__name__
    assert graph.summary.full_param_count == count
    assert graph.outputs[0].shape == [1, 8, 64]


def test_invalid_codec_and_decoder_capabilities_fail_at_selection():
  from llm_dag_tracer.meta_loader import (
    AudioWrapper,
    Seq2SeqDecoderWrapper,
    _build_codec_decoder_wrapper_and_inputs,
  )

  model = torch.nn.Identity()
  with pytest.raises(TypeError, match="encode"):
    AudioWrapper(model, input_kwarg="input_values", call_method="encode")
  with pytest.raises(TypeError, match="decode"):
    _build_codec_decoder_wrapper_and_inputs(
      model, tf.EncodecConfig(), batch_size=1, target_dtype=torch.float32
    )

  class InvalidDecoder(torch.nn.Module):
    def get_decoder(self):
      return None

  with pytest.raises(TypeError, match="decoder"):
    Seq2SeqDecoderWrapper(InvalidDecoder())


def test_codec_decoder_requires_an_audio_tensor():
  from llm_dag_tracer.meta_loader import AudioCodecDecoderWrapper

  class Codec(torch.nn.Module):
    def decode(self, audio_codes):
      return (audio_codes,)

  wrapper = AudioCodecDecoderWrapper(Codec())
  codes = torch.empty((1, 2, 8), device="meta")
  assert wrapper(codes) is codes
  with pytest.raises(TypeError, match="audio tensor"):
    wrapper(None)


def test_t5_decoder_depth_follows_explicit_or_nullable_setting():
  raw = {"model_type": "t5", "num_layers": 3, "d_model": 64, "num_heads": 4}
  for depth in (None, 2):
    prep = prepare_meta_model({**raw, "num_decoder_layers": depth}, component="decoder")
    expected = 3 if depth is None else depth
    assert prep.metadata.num_hidden_layers == prep.folding.original_num_layers == expected
    origin = "default" if depth is None else "declared:num_decoder_layers"
    assert prep.metadata.config_sources["num_hidden_layers"] == origin


@pytest.mark.parametrize("bad", [0, -1, False, 1.5, None, [80], "80"])
def test_fixed_speech_mel_dimension(bad):
  for family in ("whisper", "qwen2_audio_encoder"):
    raw = {"model_type": family, "num_mel_bins": bad}
    with pytest.raises(ValueError, match="num_mel_bins"):
      load_config_json(json.dumps(raw))
  with pytest.raises(ValueError, match=r"audio_config\.num_mel_bins"):
    load_config({"model_type": "qwen2_audio", "audio_config": {"num_mel_bins": bad}})


def test_fixed_speech_effective_mel_dimension():
  cfg = tf.WhisperConfig(num_mel_bins=0)
  with pytest.raises(ValueError, match="num_mel_bins"):
    prepare_meta_model(cfg, component="audio")


@pytest.mark.parametrize("component", ["encoder", "decoder", "audio"])
@pytest.mark.parametrize(
  "key,value",
  [("feature_size", 80), ("feature_size", 128.0), ("nb_max_frames", 911), ("nb_max_frames", 0)],
)
def test_fixed_speech_preprocessor_must_match(component, key, value):
  cfg = tf.Qwen2AudioConfig() if component == "audio" else tf.WhisperConfig(num_mel_bins=128)
  with pytest.raises(ValueError, match=key):
    prepare_meta_model(cfg, component=component, preprocessor_config={key: value})


def test_asymmetric_whisper_scope_follows_actual_projections() -> None:
  data = {
    "model_type": "whisper",
    "d_model": 64,
    "encoder_layers": 2,
    "decoder_layers": 3,
    "encoder_ffn_dim": 128,
    "decoder_ffn_dim": 192,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 8,
    "max_source_positions": 48,
    "max_target_positions": 96,
  }
  stacks: list[tuple[Literal["encoder", "decoder"], int, int, int]] = [
    ("encoder", 4, 2, 48),
    ("decoder", 8, 3, 96),
  ]
  for side, heads, count, limit in stacks:
    prep = prepare_meta_model(data, component=side)
    m = prep.metadata
    stack = "m" if side == "encoder" else "m.model.decoder"
    first = prep.wrapper.get_submodule(f"{stack}.layers.0")
    assert m.num_attention_heads == m.num_key_value_heads == heads
    assert m.head_dim is not None
    assert m.head_dim * heads == first.get_parameter("self_attn.q_proj.weight").shape[0] == 64
    assert (
      m.intermediate_size == first.get_parameter("fc1.weight").shape[0] == data[f"{side}_ffn_dim"]
    )
    assert m.num_hidden_layers == count
    assert m.max_position_embeddings == limit
    assert m.config_sources["num_attention_heads"] == f"declared:{side}_attention_heads"
    assert m.config_sources["intermediate_size"] == f"declared:{side}_ffn_dim"
    assert m.config_sources["num_hidden_layers"] == f"declared:{side}_layers"


def test_nested_vision_audio_and_gqa_scopes() -> None:
  cfg = {
    "model_type": "qwen2_5_vl",
    "torch_dtype": "bfloat16",
    "vision_config": {"depth": 2, "hidden_size": 64, "num_heads": 4, "fullatt_block_indexes": [1]},
    "text_config": {
      "num_hidden_layers": 3,
      "hidden_size": 128,
      "num_attention_heads": 8,
      "num_key_value_heads": 2,
    },
  }
  vis = prepare_meta_model(cfg, component="vision")
  txt = prepare_meta_model(cfg, component="text")
  assert vis.metadata.num_hidden_layers == 2 and txt.metadata.num_hidden_layers == 3
  assert vis.metadata.hidden_size is not None
  assert (
    vis.wrapper.get_parameter("m.blocks.0.attn.qkv.weight").shape[0] == 3 * vis.metadata.hidden_size
  )
  assert vis.metadata.config_sources["num_hidden_layers"] == "declared:vision_config.depth"
  attn = txt.wrapper.get_submodule("m.layers.0.self_attn")
  m = txt.metadata
  assert (
    m.head_dim is not None
    and m.num_key_value_heads is not None
    and m.num_attention_heads is not None
  )
  assert attn.get_parameter("k_proj.weight").shape[0] == m.num_key_value_heads * m.head_dim == 32
  assert attn.get_parameter("q_proj.weight").shape[0] == m.num_attention_heads * m.head_dim == 128
  assert txt.metadata.config_sources["dtype"] == "declared:torch_dtype"
  audio = prepare_meta_model(
    {
      "model_type": "qwen2_audio",
      "audio_config": {
        "encoder_layers": 2,
        "d_model": 96,
        "encoder_attention_heads": 3,
        "max_source_positions": 80,
      },
    },
    component="audio",
  )
  query = audio.wrapper.get_parameter("m.layers.0.self_attn.q_proj.weight")
  assert audio.metadata.hidden_size == query.shape[0] == 96
  assert audio.metadata.max_position_embeddings == 80
  assert audio.metadata.config_sources["hidden_size"] == "declared:audio_config.d_model"


@pytest.mark.parametrize(
  "key,value",
  [
    ("n_group", 0),
    ("n_group", 3),
    ("n_group", 8),
    ("topk_group", 0),
    ("topk_group", 3),
    ("num_experts_per_tok", 5),
    ("n_shared_experts", 0),
    ("moe_intermediate_size", 0),
    ("kv_lora_rank", 0),
    ("q_lora_rank", 0),
    ("qk_nope_head_dim", -1),
    ("qk_rope_head_dim", 7),
    ("v_head_dim", 0),
  ],
)
def test_deepseek_group_capacity_and_mla_dimensions(key, value):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.DeepseekV3Config(n_routed_experts=8, n_group=2, topk_group=1, num_experts_per_tok=4)
  setattr(cfg, key, value)
  for fold in (False, True):
    with pytest.raises(ValueError, match=key):
      plan_layer_folding(cfg, fold)


def test_deepseek_group_limit_matches_router_selection():
  from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter

  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.DeepseekV3Config(
    hidden_size=8, n_routed_experts=8, n_group=2, topk_group=1, num_experts_per_tok=4
  )
  router = DeepseekV3TopkRouter(cfg)
  with torch.no_grad():
    router.weight.copy_(torch.eye(8))
    _, _, indices = router(torch.arange(8.0)[None])
  assert set(indices.flatten().tolist()) == {4, 5, 6, 7}
  plan_layer_folding(cfg)
  cfg.first_k_dense_replace = cfg.num_hidden_layers
  cfg.n_group = 8
  assert all(m.archetype.endswith("|dense") for m in plan_layer_folding(cfg)[1].mappings)


@pytest.mark.parametrize(
  "key,value",
  [
    ("topk_method", "unknown"),
    ("n_group", None),
    ("n_group", 3),
    ("topk_group", 0),
    ("topk_group", 3),
    ("num_experts_per_tok", None),
    ("num_experts_per_tok", 5),
    ("qk_rope_head_dim", 7),
  ],
)
def test_deepseek_v2_router_rejects_impossible_selection(key, value):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.DeepseekV2Config(
    topk_method="group_limited_greedy",
    n_routed_experts=8,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=4,
  )
  setattr(cfg, key, value)
  for fold in (False, True):
    with pytest.raises(ValueError, match=key):
      plan_layer_folding(cfg, fold)


@pytest.mark.parametrize("version,top_k", [(2, 1), (2, 3), (3, 1), (3, 2)])
def test_deepseek_active_parameters_follow_official_blocks(version, top_k):
  from llm_dag_tracer import trace_model

  config = json.loads((Path(__file__).parent / "fixtures/configs/deepseek_v2.json").read_bytes())
  del config["model_type"], config["architectures"]
  # A foreign sparse schedule cannot turn DeepSeek's even-indexed MoE layers dense.
  config.update(decoder_sparse_step=2, num_experts_per_tok=top_k, n_shared_experts=2)
  with torch.device("meta"):
    if version == 2:
      cfg = tf.DeepseekV2Config(**config)
      reference = tf.DeepseekV2ForCausalLM(cfg)
    else:
      cfg = tf.DeepseekV3Config(**config)
      reference = tf.DeepseekV3ForCausalLM(cfg)
  params = dict(reference.named_parameters())
  full = sum(p.numel() for p in params.values())
  routed = [p for k, p in params.items() if ".mlp.experts." in k]
  shared = sum(p.numel() for k, p in params.items() if ".mlp.shared_experts." in k)
  dense = sum(p.numel() for k, p in params.items() if ".layers.0.mlp." in k)
  assert len(routed) == 6 and all(p.shape[0] == 4 for p in routed)
  assert dense == 98_304 and shared == 147_456
  active = full - sum(p[top_k:].numel() for p in routed)
  for fold in (True, False):
    graph = trace_model(cfg, seq_len=4, fold_layers=fold, enrich=False)
    stats = graph.summary
    assert stats.full_param_count == full
    breakdown = stats.param_breakdown
    assert breakdown is not None and breakdown.total() == full
    assert breakdown.dense_ffn == dense and breakdown.moe_shared == shared
    assert breakdown.moe_routed == sum(p.numel() for p in routed)
    assert stats.active_param_count_incl_embedding == active
    assert (
      stats.active_param_count_excl_embedding
      == active - params["model.embed_tokens.weight"].numel()
    )


@pytest.mark.parametrize(
  "family,expected",
  [
    ("dots1", [2, 3]),
    ("lfm2_moe", [1, 2, 3]),
    ("olmoe", [0, 1, 2, 3]),
    ("mixtral", [0, 1, 2, 3]),
    ("granitemoe", [0, 1, 2, 3]),
    ("granitemoehybrid", [0, 1, 2, 3]),
    ("deepseek_v32", [0, 3]),
  ],
)
def test_expert_schedule_follows_official_layers(family, expected):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  # Only V3.2 reads the list. Dots1 and LFM2 each use a different prefix.
  raw = {
    "hidden_size": 64,
    "vocab_size": 128,
    "eos_token_id": 2,
    "bos_token_id": 1,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 2,
    "num_dense_layers": 1,
    "decoder_sparse_step": 3,
    "mlp_layer_types": ["sparse", "dense", "dense", "sparse"],
    "n_group": 1,
    "topk_group": 1,
  }
  if family in ("dots1", "deepseek_v32"):
    raw.update(n_routed_experts=4, n_shared_experts=2)
  elif family in ("olmoe", "lfm2_moe"):
    raw.update(num_experts=4)
  else:
    raw.update(num_local_experts=4)
  if family in ("granitemoehybrid", "lfm2_moe"):
    raw.update(layer_types=["full_attention"] * 4)
  cfg = tf.AutoConfig.for_model(family, **raw)

  def routed(model):
    return [
      i
      for i, layer in enumerate(model.model.layers)
      if any(".experts." in k for k, _ in layer.named_parameters())
    ]

  with torch.device("meta"):
    full = tf.AutoModelForCausalLM.from_config(cfg)
    assert routed(full) == expected
    for fold in (False, True):
      reduced, plan = plan_layer_folding(cfg, fold)
      reps = tf.AutoModelForCausalLM.from_config(reduced)
      sparse = routed(reps)
      expanded = []
      for m in plan.mappings:
        is_expert = m.traced_layer_idx in sparse
        assert m.archetype.endswith(("|moe", "|sparse")) == is_expert
        if is_expert:
          expanded.extend(m.original_layer_indices)
      assert sorted(expanded) == expected
      counts = [sum(w.numel() for w in layer.parameters()) for layer in reps.model.layers]
      assert sum(counts[m.traced_layer_idx] * m.repeat_count for m in plan.mappings) == sum(
        p.numel() for p in full.model.layers.parameters()
      )


@pytest.mark.parametrize("family", ["bloom", "mamba", "falcon_mamba"])
@pytest.mark.parametrize(
  "key", ["n_positions", "seq_length", "max_sequence_length", "max_source_positions"]
)
def test_context_limit_requires_an_explicit_declaration(family, key):
  from llm_dag_tracer.meta_loader import build_model_metadata

  raw = {"model_type": family, key: 7}
  field = "max_position_embeddings"
  for explicit in (None, 19):
    if explicit is not None:
      raw[field] = explicit
    cfg, _ = load_config(raw)
    md = build_model_metadata("local", cfg, "text", torch.float32, raw_config=raw)
    assert md.max_position_embeddings == explicit
    assert md.config_sources.get(field) == (None if explicit is None else f"declared:{field}")


def test_rwkv_unrelated_sequence_length_cannot_claim_default_provenance():
  from llm_dag_tracer import trace_model

  raw = {
    "model_type": "rwkv",
    "num_hidden_layers": 2,
    "hidden_size": 32,
    "vocab_size": 64,
    "seq_length": 7,
  }
  for extra, limit, source in [
    ({}, 1024, "default"),
    ({"context_length": 19}, 19, "declared:context_length"),
    ({"max_position_embeddings": 17}, 17, "declared:max_position_embeddings"),
  ]:
    model = trace_model({**raw, **extra}, seq_len=4, enrich=False).model
    assert model.max_position_embeddings == limit
    assert model.config_sources["max_position_embeddings"] == source


@pytest.mark.parametrize("experts", [1, 4])
def test_qwen4_uses_a_gated_expert_block_at_every_position(experts):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  raw = json.loads((Path(__file__).parent / "fixtures/upstream/qwen4-35b-a3b.json").read_bytes())
  text = raw["text_config"]
  text.update(num_experts=experts, num_experts_per_tok=1, shared_expert_intermediate_size=96)
  if experts > 1:
    text.update(mlp_layer_types=["dense"] * 40, mlp_only_layers=[0], decoder_sparse_step=3)
  cfg = tf.Qwen4MoeTextConfig.from_dict(text)
  with torch.device("meta"):
    model = tf.Qwen4MoeForCausalLM(cfg)
    for i in range(40):
      prefix = f"model.layers.{i}.mlp."
      assert model.get_parameter(prefix + "experts.down_proj").shape == (experts, 2048, 512)
      assert model.get_parameter(prefix + "shared_expert.down_proj.weight").shape == (2048, 96)
  for fold in (False, True):
    _, plan = plan_layer_folding(cfg, fold)
    assert sum(m.repeat_count for m in plan.mappings if m.archetype.endswith("|moe")) == 40


@pytest.mark.parametrize("family", ["dots1", "deepseek_v32", "lfm2_moe"])
def test_expert_schedule_validation_precedes_folding(family):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.AutoConfig.for_model(family, num_hidden_layers=4)
  invalid: list[tuple[str, object]] = [("moe_intermediate_size", 0)]
  if family != "lfm2_moe":
    cfg.n_shared_experts = 2
    cfg.n_routed_experts, cfg.n_group, cfg.topk_group, cfg.num_experts_per_tok = 8, 2, 1, 4
    invalid.extend([("n_group", 8), ("num_experts_per_tok", 5), ("n_shared_experts", 0)])
  if family == "deepseek_v32":
    invalid.extend([("mlp_layer_types", ["sparse"]), ("mlp_layer_types", ["bogus"] * 4)])
  else:
    invalid.append(("num_dense_layers" if family == "lfm2_moe" else "first_k_dense_replace", -1))
  for fold in (False, True):
    plan_layer_folding(cfg, fold)
    for key, bad in invalid:
      broken = copy.deepcopy(cfg)
      setattr(broken, key, bad)
      with pytest.raises(ValueError, match=key):
        plan_layer_folding(broken, fold)


@pytest.mark.parametrize("experts,top_k", [(0, 0), (4, 2)])
def test_granite_hybrid_routing_matches_full_meta_parameters(experts, top_k):
  from llm_dag_tracer import trace_model

  data = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 48,
    "shared_intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_hidden_layers": 3,
    "layer_types": ["mamba", "attention", "mamba"],
    "mamba_n_heads": 4,
    "mamba_d_state": 8,
    "mamba_chunk_size": 8,
    "num_local_experts": experts,
    "num_experts_per_tok": top_k,
    "tie_word_embeddings": True,
    "position_embedding_type": "nope",
  }
  with torch.device("meta"):
    model = tf.GraniteMoeHybridForCausalLM(tf.GraniteMoeHybridConfig(**copy.deepcopy(data)))
  params = dict(model.named_parameters())
  full = sum(p.numel() for p in params.values())
  banks = [p for k, p in params.items() if ".block_sparse_moe.experts." in k]
  assert len(banks) == (6 if experts else 0)
  shared = sum(p.numel() for k, p in params.items() if ".shared_mlp." in k)
  assert shared == 3 * 3 * 32 * 64
  active = full - sum(p[top_k:].numel() for p in banks)
  for mode in ("prefill", "decode"):
    graph = trace_model(
      {"model_type": "granitemoehybrid", **data}, mode=mode, seq_len=4, cache_len=5, enrich=False
    )
    assert graph.model.num_experts == (experts or None)
    assert graph.model.num_experts_per_tok == (top_k or None)
    assert graph.model.intermediate_size == (48 if experts else 64)
    key = "intermediate_size" if experts else "shared_intermediate_size"
    assert graph.model.config_sources["intermediate_size"] == "declared:" + key
    stats = graph.summary
    assert stats.full_param_count == full
    assert stats.active_param_count_incl_embedding == active
    assert stats.active_param_count_excl_embedding == active - 128 * 32
    counts = stats.param_breakdown
    assert counts is not None and counts.total() == full
    assert counts.moe_shared == shared
    assert counts.moe_routed == sum(p.numel() for p in banks)
    assert counts.router == 3 * experts * 32


@pytest.mark.parametrize(
  "experts,top_k", [(0, 1), (4, 0), (0, None), (None, 0), (False, 0), (0, 0.0), (-1, 0)]
)
def test_granite_requires_exact_disabled_routing_pair(experts, top_k):
  from llm_dag_tracer.verify import compare_config

  cfg = {
    "model_type": "granitemoehybrid",
    "num_local_experts": experts,
    "num_experts_per_tok": top_k,
  }
  doc = {"components": [{"id": "text"}], "evidence": {}}
  with pytest.raises(ValueError, match="experts"):
    load_config(cfg)
  with pytest.raises(ValueError, match="experts"):
    compare_config(cfg, doc, "text")


@pytest.mark.parametrize("mode", ["roep", "RoPE", "", False, 1, [], {}])
def test_granite_hybrid_rejects_unknown_positions_before_fallback(mode):
  from llm_dag_tracer.verify import compare_config

  cfg = {"model_type": "granitemoehybrid", "position_embedding_type": mode}
  doc = {"components": [{"id": "text"}], "evidence": {}}
  for data, prefix in ((cfg, ""), ({"model_type": "llama", "text_config": cfg}, "text_config.")):
    with pytest.raises(ValueError, match=prefix + "position_embedding_type"):
      load_config(data)
    with pytest.raises(ValueError, match=prefix + "position_embedding_type"):
      compare_config(data, doc, "text")


def test_granite_hybrid_position_typo_in_a_constructed_config():
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.GraniteMoeHybridConfig(position_embedding_type="roep")
  with pytest.raises(ValueError, match="position_embedding_type"):
    load_config(cfg)
  with pytest.raises(ValueError, match="position_embedding_type"):
    plan_layer_folding(cfg, True)


def test_granite_hybrid_position_modes_are_family_specific():
  from llm_dag_tracer.verify import compare_config

  doc = {"components": [{"id": "text"}], "evidence": {}}
  for options in ({}, *({"position_embedding_type": val} for val in (None, "nope", "rope"))):
    raw = {"model_type": "granitemoehybrid", **options}
    assert load_config(raw)[0].position_embedding_type == options.get("position_embedding_type")
    compare_config(raw, doc, "text")
  bert, _ = load_config({"model_type": "bert", "position_embedding_type": "absolute"})
  assert bert.position_embedding_type == "absolute"


@pytest.mark.parametrize("family", ["bamba", "nemotron_h", "zamba"])
def test_hybrid_generation_count_is_checked_before_slicing(family):
  from llm_dag_tracer.meta_loader import plan_layer_folding
  from llm_dag_tracer.verify import compare_config

  doc = {"components": [{"id": "text"}], "evidence": {}}
  raw = {"model_type": family}
  assert load_config(raw)[0].num_logits_to_keep == 1
  for count in (0, 1, 2, 17, None):
    cfg = dict(raw, num_logits_to_keep=count)
    if count is None and family != "bamba":
      with pytest.raises(ValueError, match="num_logits_to_keep"):
        compare_config(cfg, doc, "text")
      continue
    assert load_config(cfg)[0].num_logits_to_keep == count
    compare_config(cfg, doc, "text")

  for count in (-1, False, 2.0, "2"):
    cfg = dict(raw, num_logits_to_keep=count)
    for data, prefix in ((cfg, ""), ({"model_type": "llama", "text_config": cfg}, "text_config.")):
      with pytest.raises(ValueError, match=prefix + "num_logits_to_keep"):
        load_config(data)
      with pytest.raises(ValueError, match=prefix + "num_logits_to_keep"):
        compare_config(data, doc, "text")
  model_config = tf.AutoConfig.for_model(family, num_logits_to_keep=-1)
  for check in (load_config, plan_layer_folding):
    with pytest.raises(ValueError, match="num_logits_to_keep"):
      check(model_config)
  assert load_config({"model_type": "llama", "num_logits_to_keep": -1})[0].num_logits_to_keep == -1


def test_granite_shared_mlp_width_is_always_positive():
  for n, k in [(0, 0), (4, 2)]:
    raw = {
      "model_type": "granitemoehybrid",
      "num_local_experts": n,
      "num_experts_per_tok": k,
      "shared_intermediate_size": 0,
    }
    with pytest.raises(ValueError, match="shared_intermediate_size"):
      load_config(raw)


def test_deepseek_v2_group_max_allows_one_expert_per_group():
  from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2TopkRouter

  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.DeepseekV2Config(
    hidden_size=8,
    num_attention_heads=2,
    n_routed_experts=8,
    num_experts_per_tok=2,
    n_group=8,
    topk_group=2,
    topk_method="group_limited_greedy",
  )
  plan_layer_folding(cfg)
  router = DeepseekV2TopkRouter(cfg)
  with torch.no_grad():
    router.weight.copy_(torch.eye(8))
    _, scores, indices = router(torch.arange(8.0)[None])
  assert set(indices.flatten().tolist()) == {6, 7}
  assert bool((scores > 0).all())
  cfg.num_experts_per_tok = 3
  with torch.no_grad():
    _, scores, _ = DeepseekV2TopkRouter(cfg)(torch.arange(8.0)[None])
  assert int(scores.count_nonzero()) == 2
  with pytest.raises(ValueError, match="capacity"):
    plan_layer_folding(cfg)
  cfg.topk_method = "greedy"
  cfg.n_group = None
  plan_layer_folding(cfg)
  cfg.num_experts_per_tok = 9
  with pytest.raises(ValueError, match="num_experts_per_tok"):
    plan_layer_folding(cfg)


def test_mla_uses_full_query_width_and_preserves_compressed_cache() -> None:
  prep = prepare_meta_model(tf.DeepseekV3Config(), mode="decode", cache_len=4)
  query = prep.wrapper.get_parameter("m.model.layers.0.self_attn.q_b_proj.weight")
  assert prep.metadata.head_dim == 192
  assert prep.metadata.config_sources["head_dim"] == "derived"
  assert prep.metadata.num_attention_heads is not None
  assert query.shape[0] == prep.metadata.num_attention_heads * prep.metadata.head_dim
  slots = dict(zip(prep.input_names, prep.example_inputs, strict=True))
  assert slots["past_kv_latent_0"].shape[-1] == 512
  assert slots["past_k_rope_0"].shape[-1] == 64


@pytest.mark.parametrize("kind", ["kv", "conv", "recurrent"])
def test_decode_rejects_incompatible_cache_slots(kind):
  from llm_dag_tracer.meta_loader import DecodeWrapper, _DecodeCacheSlot

  cfg = tf.MambaConfig(num_hidden_layers=1) if kind == "kv" else tf.Qwen2Config(num_hidden_layers=1)
  wrapper = DecodeWrapper(torch.nn.Identity(), cfg, [_DecodeCacheSlot(0, kind)], cache_len=2)
  ids = torch.empty((1, 1), dtype=torch.long, device="meta")
  states = [torch.empty((1, 1, 2, 8), device="meta")] * (2 if kind == "kv" else 1)
  with pytest.raises(ValueError, match=rf"layer 0.*{kind}"):
    wrapper(ids, ids.new_empty((1, 3)), ids, *states)


def test_decode_legacy_cache_requires_complete_kv_pairs():
  from types import SimpleNamespace

  from llm_dag_tracer.meta_loader import DecodeWrapper, _DecodeCacheSlot

  class LegacyModel(torch.nn.Module):
    incomplete = False

    def forward(self, input_ids, past_key_values, **kwargs):
      layer = past_key_values.layers[0]
      pair = (
        torch.cat([layer.keys, layer.keys[:, :, :1]], dim=2),
        None if self.incomplete else torch.cat([layer.values, layer.values[:, :, :1]], dim=2),
      )
      return SimpleNamespace(logits=input_ids, past_key_values=(pair,))

  cfg = tf.Qwen2Config(num_hidden_layers=1)
  model = LegacyModel()
  wrapper = DecodeWrapper(model, cfg, [_DecodeCacheSlot(0, "kv")], cache_len=2)
  ids = torch.empty((1, 1), dtype=torch.long, device="meta")
  mask = ids.new_empty((1, 3))
  k, v = (torch.empty((1, 1, 2, 8), device="meta") for _ in range(2))
  logits, key, value = wrapper(ids, mask, ids, k, v)
  assert logits is ids and key.shape == value.shape == (1, 1, 3, 8)
  with pytest.raises(ValueError, match="cache.*tensors"):
    wrapper(ids, mask, ids, k)
  with pytest.raises(ValueError, match="cache.*tensors"):
    wrapper(ids, mask, ids, k, v, v)
  model.incomplete = True
  with pytest.raises(TypeError, match="legacy cache"):
    wrapper(ids, mask, ids, k, v)


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("change", ["shift", "stale", "long", "dtype", "width", "heads", "batch"])
def test_decode_rejects_invalid_cache_step(legacy, change):
  from types import SimpleNamespace

  from llm_dag_tracer.meta_loader import DecodeWrapper, _DecodeCacheSlot

  class Model(torch.nn.Module):
    def forward(self, input_ids, cache, **kwargs):
      layer = cache.layers[0]
      layer.keys = layer.keys.new_empty((2, 1, 3, 8))
      layer.values = layer.values.new_empty((2, 1, 3, 4))
      if change == "dtype":
        layer.keys = layer.keys.bfloat16()
      elif change != "shift":
        dims = {
          "stale": (2, 1, 2, 4),
          "long": (2, 1, 4, 4),
          "width": (2, 1, 3, 8),
          "heads": (2, 2, 3, 4),
          "batch": (1, 1, 3, 4),
        }
        layer.values = layer.values.new_empty(dims[change])
      return SimpleNamespace(
        logits=input_ids, cache=((layer.keys, layer.values),) if legacy else cache
      )

  cfg = tf.Qwen2Config(num_hidden_layers=1)
  wrapper = DecodeWrapper(Model(), cfg, [_DecodeCacheSlot(0, "kv")], cache_len=2)
  ids = torch.empty((2, 1), dtype=torch.long, device="meta")
  k = torch.empty((2, 1, 1 if change == "shift" else 2, 8), device="meta")
  v = torch.empty((2, 1, 2, 4), device="meta")
  with pytest.raises(ValueError, match="cache.*layer 0"):
    wrapper(ids, ids.new_empty((2, 3)), ids, k, v)


def test_whisper_decode_requires_both_self_and_cross_cache():
  path = Path(__file__).parent.parent / "examples/configs/whisper_mini.json"
  prep = prepare_meta_model(path, component="decoder", mode="decode")
  with pytest.raises(ValueError, match="Whisper.*cache"):
    prep.wrapper(*prep.example_inputs[:-1])


@pytest.mark.parametrize(
  "family,first,second",
  [
    ("qwen3_moe", "num_experts", "num_local_experts"),
    ("mixtral", "num_local_experts", "num_experts"),
    ("deepseek_v3", "n_routed_experts", "num_local_experts"),
    ("deepseek_v32", "n_routed_experts", "num_experts"),
    ("deepseek_v32", "num_local_experts", "num_experts"),
    ("kimi_linear", "num_experts_per_tok", "num_experts_per_token"),
  ],
)
def test_routing_aliases_checked_before_normalization(family, first, second, tmp_path):
  data = {"model_type": family, first: 8, second: 16}
  path = tmp_path / "config.json"
  path.write_text(json.dumps(data))
  for source in (data, path, tmp_path):
    with pytest.raises(ValueError, match=rf"Conflicting.*({first}.*{second}|{second}.*{first})"):
      load_config(source)
  data[second] = 8
  assert getattr(load_config(data)[0], first) == 8


@pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v32"])
def test_deepseek_local_expert_alias(family):
  raw = {"model_type": family, "num_local_experts": 64}
  assert tf.CONFIG_MAPPING[family].from_dict(raw).n_routed_experts == 64
  assert (
    prepare_meta_model(raw).metadata.config_sources["num_experts"] == "declared:num_local_experts"
  )
  both = dict(raw, n_routed_experts=64)
  assert (
    prepare_meta_model(both).metadata.config_sources["num_experts"] == "declared:n_routed_experts"
  )
  for key in ("num_local_experts", "n_routed_experts"):
    with pytest.raises(ValueError, match=key):
      load_config_json(json.dumps({**both, key: None}))


def test_deepseek_v32_legacy_expert_source():
  raw = {"model_type": "deepseek_v32", "num_experts": 64}
  prep = prepare_meta_model(raw)
  router = prep.wrapper.get_parameter("m.model.layers.1.mlp.gate.weight")
  assert prep.metadata.num_experts == router.size(0) == 64
  assert prep.metadata.config_sources["num_experts"] == "declared:num_experts"
  # The legacy value remains on the object after a later change to the live router.
  cfg, _ = load_config(raw)
  cfg.n_routed_experts = 128
  assert prepare_meta_model(cfg).metadata.num_experts == 128
  for bad in (True, 0, -1, 64.0, [64]):
    with pytest.raises(ValueError, match="num_experts"):
      load_config_json(json.dumps({**raw, "num_experts": bad}))
  for value in (None, 64):
    data = {**raw, "num_experts": value, "n_routed_experts": 64}
    assert (
      prepare_meta_model(data).metadata.config_sources["num_experts"] == "declared:n_routed_experts"
    )


def test_expert_sources_follow_the_official_router():
  raw = {"model_type": "deepseek_v3", "n_routed_experts": 256, "num_experts": 8}
  prep = prepare_meta_model(raw)
  router = prep.wrapper.get_parameter("m.model.layers.1.mlp.gate.weight")
  assert prep.metadata.num_experts == router.shape[0] == 256
  assert prep.metadata.config_sources["num_experts"] == "declared:n_routed_experts"
  assert prep.metadata.config_sources["num_experts_per_tok"] == "default"
  cfg = tf.DeepseekV3Config.from_dict(raw)
  assert prepare_meta_model(cfg).metadata.config_sources["num_experts"] == "config"
  dense = prepare_meta_model({"model_type": "qwen3", "num_experts": 4, "router_topk": 2})
  assert dense.metadata.num_experts is None and dense.metadata.num_experts_per_tok is None
  assert all(m.archetype.endswith("|dense") for m in dense.folding.mappings)


def test_nested_expert_sources_and_invalid_declarations():
  text = {"num_experts": 16, "num_experts_per_tok": 2, "router_topk": 1}
  raw = {"model_type": "qwen3_5_moe", "text_config": text}
  meta = prepare_meta_model(raw).metadata
  for key in ("num_experts", "num_experts_per_tok"):
    assert getattr(meta, key) == text[key]
    assert meta.config_sources[key] == f"declared:text_config.{key}"
    for bad in (True, 0, -1, 2.5):
      with pytest.raises(ValueError, match=rf"text_config\.{key}"):
        load_config_json(json.dumps({**raw, "text_config": {**text, key: bad}}))


@pytest.mark.parametrize("kv_heads", [1, 2, 8, None])
def test_attention_groups_follow_the_projection_shapes(kv_heads):
  cfg = {
    "model_type": "qwen3",
    "hidden_size": 96,
    "num_attention_heads": 8,
    "num_key_value_heads": kv_heads,
    "head_dim": 16,
  }
  prep = prepare_meta_model(cfg)
  attn = prep.wrapper.get_submodule("m.model.layers.0.self_attn")
  q, k = (attn.get_parameter(f"{kind}_proj.weight") for kind in ("q", "k"))
  assert q.shape == (128, 96)
  assert k.shape == ((kv_heads or 8) * 16, 96)
  assert attn.num_key_value_groups == q.shape[0] // k.shape[0]


@pytest.mark.parametrize(
  "family",
  [
    "qwen3",
    "qwen3_moe",
    "llama",
    "granite",
    "granitemoe",
    "olmo",
    "olmo2",
    "olmoe",
    "olmo3",
    "dots1",
    "qwen2_moe",
    "smollm3",
    "starcoder2",
    "phi",
    "phi3",
    "nemotron",
    "mistral",
    "mixtral",
  ],
)
def test_invalid_attention_groups_fail_before_folding(family):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  raw = {"model_type": family, "num_attention_heads": 8, "num_key_value_heads": 3}
  with pytest.raises(ValueError, match="num_key_value_heads"):
    load_config(raw)
  cfg = tf.AutoConfig.for_model(family)
  cfg.num_key_value_heads = cfg.num_attention_heads + 1
  for fold in (False, True):
    with pytest.raises(ValueError, match="num_key_value_heads"):
      plan_layer_folding(cfg, fold)


def test_packed_falcon_groups_follow_native_kv_field():
  from llm_dag_tracer.meta_loader import plan_layer_folding

  raw = {"model_type": "falcon", "hidden_size": 32, "num_attention_heads": 4, "num_kv_heads": 3}
  with pytest.raises(ValueError, match="num_kv_heads"):
    load_config(dict(raw, new_decoder_architecture=True))
  # Legacy multi-query ignores num_kv_heads and stores one key and value.
  cfg, _ = load_config(dict(raw, new_decoder_architecture=False, multi_query=True))
  assert cfg.num_key_value_heads == 1
  plan_layer_folding(cfg)


@pytest.mark.parametrize(
  "key,value",
  [
    ("full_attention_interval", 0),
    ("full_attention_interval", True),
    ("linear_num_key_heads", 3),
    ("linear_num_value_heads", 7),
    ("linear_value_head_dim", 0),
    ("linear_key_head_dim", -1),
    ("linear_conv_kernel_dim", 0),
  ],
)
def test_nested_linear_attention_groups(key, value):
  text = {"linear_num_key_heads": 2, "linear_num_value_heads": 8, key: value}
  with pytest.raises(ValueError, match=rf"text_config\.{key}"):
    load_config({"model_type": "qwen3_5_moe", "text_config": text})


@pytest.mark.parametrize(
  "family,active,inactive",
  [
    ("lfm2", {"full_attn_idxs": [3]}, {"full_attn_idxs": []}),
    ("lfm2_moe", {"layer_types": ["conv", "full_attention"] * 2}, {"layer_types": ["conv"] * 4}),
    ("bamba", {"attn_layer_indices": [1]}, {"attn_layer_indices": []}),
    (
      "granitemoehybrid",
      {"layer_types": ["mamba", "attention"] * 2},
      {"layer_types": ["mamba"] * 4},
    ),
    ("nemotron_h", {"hybrid_override_pattern": "M-*M"}, {"hybrid_override_pattern": "M-MM"}),
    ("zamba", {}, {"layers_block_type": ["linear_attention"] * 4}),
  ],
)
def test_resolved_hybrid_heads_before_folding(family, active, inactive):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  raw = {"model_type": family, "num_hidden_layers": 4, "num_attention_heads": 8}
  with pytest.raises(ValueError, match="num_key_value_heads"):
    load_config(dict(raw, num_key_value_heads=3, **active))
  cfg, _ = load_config(dict(raw, num_key_value_heads=2, **active))
  other, _ = load_config(dict(raw, num_key_value_heads=3, **inactive))
  for fold in (True, False):
    plan_layer_folding(other, fold)
    cfg.num_key_value_heads = 2
    plan_layer_folding(cfg, fold)
    cfg.num_key_value_heads = 3
    with pytest.raises(ValueError, match="num_key_value_heads"):
      plan_layer_folding(cfg, fold)


def test_hybrid_group_validation_follows_the_active_schedule():
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.Qwen3NextConfig(num_hidden_layers=4, linear_num_key_heads=3, linear_num_value_heads=8)
  for fold in (False, True):
    with pytest.raises(ValueError, match="linear_num_key_heads"):
      plan_layer_folding(cfg, fold)
  cfg.layer_types = ["full_attention"] * 4
  plan_layer_folding(cfg)
  cfg.layer_types = ["linear_attention"] * 4
  cfg.linear_num_key_heads = 2
  cfg.num_key_value_heads = 3
  plan_layer_folding(cfg)
  cfg.layer_types[1] = "full_attention"
  with pytest.raises(ValueError, match="num_key_value_heads"):
    plan_layer_folding(cfg)
  cfg.layer_types[1] = "sliding_attention"
  with pytest.raises(ValueError, match="layer_types"):
    plan_layer_folding(cfg)


@pytest.mark.parametrize(
  "key,bad",
  [
    ("decoder_sparse_step", 0),
    ("decoder_sparse_step", -2),
    ("moe_intermediate_size", 0),
    ("shared_expert_intermediate_size", -1),
    ("mlp_only_layers", [-1]),
    ("mlp_only_layers", [4]),
    ("mlp_only_layers", [True]),
  ],
)
def test_invalid_sparse_schedule_before_folding(key, bad):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  raw = {"model_type": "qwen3_next", "num_hidden_layers": 4, key: bad}
  with pytest.raises(ValueError, match=key):
    load_config(raw)
  cfg = tf.Qwen3NextConfig(num_hidden_layers=4)
  if key == "mlp_only_layers":
    assert cfg.mlp_only_layers is not None
    cfg.mlp_only_layers[:] = bad
  else:
    setattr(cfg, key, bad)
  for fold in (True, False):
    with pytest.raises(ValueError, match=key):
      plan_layer_folding(cfg, fold)


def test_invalid_schedules_and_expert_counts_fail_before_folding() -> None:
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.Qwen3Config(num_hidden_layers=2)
  cfg.layer_types = ["full_attention"]
  with pytest.raises(ValueError, match="layer_types"):
    plan_layer_folding(cfg)
  for k in [0, -1, 5]:
    moe = tf.Qwen3MoeConfig(num_experts=4, num_experts_per_tok=k, num_hidden_layers=2)
    with pytest.raises(ValueError, match="num_experts_per_tok"):
      plan_layer_folding(moe, fold_layers=False)
  moe.num_experts_per_tok = 4
  assert plan_layer_folding(moe)[1].folded


def test_hybrid_schedule_with_explicit_head_dim_and_invalid_routing() -> None:
  data = {
    "model_type": "gemma3_text",
    "hidden_size": 64,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
  }
  prep = prepare_meta_model(data)
  attn = prep.wrapper.get_submodule("m.model.layers.0.self_attn")
  assert prep.metadata.layer_types == data["layer_types"]
  assert prep.metadata.head_dim == 32 and attn.get_parameter("q_proj.weight").shape[0] == 128
  assert attn.get_parameter("k_proj.weight").shape[0] == 64
  assert [m.original_layer_indices for m in prep.folding.mappings] == [[0, 1], [2]]
  with pytest.raises(ValueError, match="num_experts"):
    prepare_meta_model(tf.Qwen3MoeConfig(num_experts=0, num_experts_per_tok=2))


@pytest.mark.parametrize("family", ["mistral", "mixtral", "starcoder2", "phi3", "qwen2"])
@pytest.mark.parametrize("window", [None, 3])
def test_uniform_window_matches_cpu_mask(family, window):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  options: dict = {"use_sliding_window": False} if family == "qwen2" else {}
  if family == "mixtral":
    options.update(num_local_experts=4, num_experts_per_tok=2)
  cfg = tf.AutoConfig.for_model(
    family,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    vocab_size=64,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    sliding_window=window,
    **options,
  )
  model = tf.AutoModel.from_config(cfg, attn_implementation="eager").eval()
  masks = []

  def record(module, args, kwargs):
    masks.append(kwargs["attention_mask"])

  model.layers[0].self_attn.register_forward_pre_hook(record, with_kwargs=True)
  with torch.no_grad():
    model(torch.tensor([[1, 2, 3, 4, 5, 6]]), use_cache=False)
  (mask,) = masks
  visible = torch.nonzero(mask[0, 0, -1] == 0).flatten().tolist()
  assert visible == ([3, 4, 5] if window and family != "qwen2" else [0, 1, 2, 3, 4, 5])
  expected = "sliding_attention" if len(visible) == 3 else "full_attention"
  for fold in (False, True):
    _, plan = plan_layer_folding(cfg, fold_layers=fold)
    assert {group.archetype.split("|")[0] for group in plan.mappings} == {expected}


@pytest.mark.parametrize("window", [0, -1, True, 1.5])
def test_uniform_window_rejects_invalid_limits(window):
  from huggingface_hub.errors import StrictDataclassFieldValidationError

  from llm_dag_tracer.meta_loader import plan_layer_folding

  with pytest.raises((ValueError, StrictDataclassFieldValidationError), match="sliding_window"):
    cfg = tf.Starcoder2Config(sliding_window=window)
    plan_layer_folding(cfg)


def test_rwkv_recurrent_attention_preserves_first_layer_group():
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.RwkvConfig(num_hidden_layers=4, hidden_size=32, vocab_size=64)
  _, plan = plan_layer_folding(cfg)
  assert [m.archetype for m in plan.mappings] == [
    "linear_attention_layer0|dense",
    "linear_attention|dense",
  ]
  assert [m.original_layer_indices for m in plan.mappings] == [[0], [1, 2, 3]]


@pytest.mark.parametrize("family", ["rwkv", "starcoder2", "phi3", "mixtral", "llama", "qwen3_moe"])
def test_unconsumed_layer_types_cannot_override_official_attention(family):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = tf.AutoConfig.for_model(family, num_hidden_layers=2)
  cfg.layer_types = ["full_attention", "sliding_attention"]
  with pytest.raises(ValueError, match="layer_types"):
    plan_layer_folding(cfg)


def test_rwkv_decode_requires_matching_state_width_and_preserves_folding():
  from llm_dag_tracer import trace_model

  cfg = tf.RwkvConfig(num_hidden_layers=4, hidden_size=32, vocab_size=64, rescale_every=0)
  graph = trace_model(cfg, mode="decode", cache_len=7, dtype="bfloat16", enrich=False)
  assert graph.layer_folding.traced_num_layers == 2
  assert graph.summary.kv_cache is not None
  assert graph.summary.kv_cache.fixed_state_bytes == 4 * 32 * (2 * 2 + 3 * 4)
  cfg.attention_hidden_size = 16
  with pytest.raises(ValueError, match="attention_hidden_size"):
    prepare_meta_model(cfg, mode="decode")


def test_decode_sliding_cache_replacement_and_stale_pair():
  from types import SimpleNamespace

  from llm_dag_tracer.meta_loader import DecodeWrapper, _DecodeCacheSlot

  cfg = tf.Qwen3Config(
    num_hidden_layers=1,
    sliding_window=4,
    use_sliding_window=True,
    layer_types=["sliding_attention"],
  )

  class Model(torch.nn.Module):
    stale = False

    def forward(self, input_ids, cache, **kwargs):
      if self.stale:
        return SimpleNamespace(logits=input_ids)
      other = tf.DynamicCache(config=cfg)
      layer = cache.layers[0]
      other.update(layer.keys + 1, layer.values + 2, 0)
      return SimpleNamespace(logits=input_ids, cache=other)

  model = Model()
  wrapper = DecodeWrapper(model, cfg, [_DecodeCacheSlot(0, "kv")], cache_len=9)
  ids = torch.ones((1, 1), dtype=torch.long)
  mask = ids.new_ones((1, 10))
  k, v = (torch.zeros((1, 1, 3, 4)) for _ in range(2))
  _, key, value = wrapper(ids, mask, ids, k, v)
  assert torch.equal(key, k + 1) and torch.equal(value, v + 2)
  model.stale = True
  with pytest.raises(ValueError, match="cache.*layer 0"):
    wrapper(ids, mask, ids, k, v)


@pytest.mark.parametrize("change", ["dtype", "shape"])
def test_decode_rejects_broken_recurrent_state(change):
  from types import SimpleNamespace

  from llm_dag_tracer.meta_loader import DecodeWrapper, _DecodeCacheSlot

  class Model(torch.nn.Module):
    def forward(self, input_ids, cache, **kwargs):
      state = cache.layers[0].recurrent_states
      state[0] = state[0].bfloat16() if change == "dtype" else state[0][:, :-1]
      return SimpleNamespace(logits=input_ids, cache=cache)

  cfg = tf.MambaConfig(num_hidden_layers=1)
  wrapper = DecodeWrapper(Model(), cfg, [_DecodeCacheSlot(0, "recurrent")], cache_len=5)
  ids = torch.ones((1, 1), dtype=torch.long)
  with pytest.raises(ValueError, match="recurrent.*layer 0"):
    wrapper(ids, ids, ids, torch.zeros(1, 16, 4))


@pytest.mark.parametrize(
  "key, value",
  [
    ("attn_layer_period", 0),
    ("attn_layer_period", -1),
    ("attn_layer_period", True),
    ("attn_layer_offset", -1),
    ("attn_layer_offset", 6),
    ("attn_layer_offset", 2.0),
  ],
)
def test_zamba_checks_only_derived_attention_schedules(key, value):
  from llm_dag_tracer.verify import compare_config

  raw = {"model_type": "zamba", "num_hidden_layers": 8, key: value}
  doc = {"components": [{"id": "text"}], "evidence": {}}
  with pytest.raises(ValueError, match=key):
    load_config(raw)
  with pytest.raises(ValueError, match=key):
    compare_config(raw, doc, "text")


def test_zamba_only_native_block_list_bypasses_period_arithmetic():
  from llm_dag_tracer.verify import compare_config

  doc = {"components": [{"id": "text"}], "evidence": {}}
  raw = {"model_type": "zamba", "num_hidden_layers": 8, "attn_layer_period": 0}
  explicit = ["linear_attention"] * 7 + ["hybrid"]
  cfg = dict(raw, layers_block_type=explicit)
  assert load_config(cfg)[0].layer_types == explicit
  compare_config(cfg, doc, "text")
  alias = dict(raw, layer_types=explicit)
  with pytest.raises(ValueError, match="attn_layer_period"):
    load_config(alias)
  with pytest.raises(ValueError, match="attn_layer_period"):
    compare_config(alias, doc, "text")
  assert load_config(dict(alias, attn_layer_period=6))[0].layer_types == explicit
  assert load_config({"model_type": "zamba", "num_hidden_layers": 8})[0].layer_types[7] == "hybrid"


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("norms", [None, 1, 2, 3])
def test_falcon_layout_matches_official_forward(modern, parallel, norms):
  from llm_dag_tracer.meta_loader import plan_layer_folding
  from llm_dag_tracer.verify import compare_config

  raw = {
    "model_type": "falcon",
    "num_hidden_layers": 1,
    "hidden_size": 32,
    "vocab_size": 64,
    "num_attention_heads": 4,
    "num_kv_heads": 2,
    "new_decoder_architecture": modern,
    "parallel_attn": parallel,
    "num_ln_in_parallel_attn": norms,
  }
  cfg = tf.FalconConfig.from_dict(raw)
  doc = {"components": [{"id": "text"}], "evidence": {}}
  with torch.device("meta"):
    model = tf.FalconForCausalLM(copy.deepcopy(cfg)).eval()
    ids = torch.ones((1, 8), dtype=torch.long)
    if modern and (not parallel or norms == 3) or not modern and parallel and norms == 2:
      with pytest.raises(
        (AttributeError, UnboundLocalError), match="ln_attn|input_layernorm|mlp_layernorm_out"
      ):
        model(input_ids=ids)
    else:
      assert model(input_ids=ids).logits.shape == (1, 8, 64)
      plan_layer_folding(load_config(raw)[0])
      compare_config(raw, doc, "text")
      return
  for data, prefix in ((raw, ""), ({"model_type": "llama", "text_config": raw}, "text_config.")):
    with pytest.raises(ValueError, match=prefix + "(num_ln_in_)?parallel_attn"):
      load_config(data)
    with pytest.raises(ValueError, match=prefix + "(num_ln_in_)?parallel_attn"):
      compare_config(data, doc, "text")
  for check in (load_config, plan_layer_folding):
    with pytest.raises(ValueError, match="parallel_attn"):
      check(cfg)


@pytest.mark.parametrize(
  "key,value",
  [
    ("new_decoder_architecture", 1),
    ("parallel_attn", "false"),
    ("alibi", 0),
    ("num_ln_in_parallel_attn", True),
    ("num_ln_in_parallel_attn", 1.0),
    ("num_ln_in_parallel_attn", 0),
    ("parallel_attn", None),
  ],
)
def test_falcon_native_layout_types_and_defaults(key, value):
  from llm_dag_tracer.verify import compare_config

  raw = {"model_type": "falcon", "new_decoder_architecture": True}
  assert load_config(raw)[0].parallel_attn is True
  assert (
    load_config(dict(raw, new_decoder_architecture=None, parallel_attn=None, alibi=None))[0].alibi
    is None
  )
  raw[key] = value
  with pytest.raises(ValueError, match=key):
    load_config(raw)
  with pytest.raises(ValueError, match=key):
    compare_config(raw, {"components": [{"id": "text"}]}, "text")
  assert load_config(dict(raw, model_type="llama"))[0].model_type == "llama"


@pytest.mark.parametrize("family", ["olmo", "olmoe"])
@pytest.mark.parametrize(
  "limit", [-1.0, float("-inf"), float("inf"), float("nan"), False, 1, "1.0"]
)
def test_olmo_clip_qkv_rejects_invalid_limits_before_export(family, limit):
  from llm_dag_tracer.meta_loader import plan_layer_folding
  from llm_dag_tracer.verify import compare_config

  raw = {"model_type": family, "clip_qkv": limit}
  doc = {"components": [{"id": "text"}], "evidence": {}}
  for data, prefix in ((raw, ""), ({"model_type": "llama", "text_config": raw}, "text_config.")):
    with pytest.raises(ValueError, match=prefix + "clip_qkv"):
      load_config(data)
    with pytest.raises(ValueError, match=prefix + "clip_qkv"):
      compare_config(data, doc, "text")
  cfg = tf.AutoConfig.for_model(family)
  # A prebuilt object can bypass the framework's constructor type checks.
  vars(cfg)["clip_qkv"] = limit
  for check in (load_config, plan_layer_folding):
    with pytest.raises(ValueError, match="clip_qkv"):
      check(cfg)


@pytest.mark.parametrize("family", ["olmo", "olmoe"])
def test_olmo_clip_qkv_preserves_null_zero_and_positive_limits(family):
  from llm_dag_tracer.meta_loader import plan_layer_folding
  from llm_dag_tracer.verify import compare_config

  assert load_config({"model_type": family})[0].clip_qkv is None
  for limit in (None, 0.0, 1.5):
    raw = {"model_type": family, "clip_qkv": limit}
    cfg, _ = load_config(raw)
    folded, _ = plan_layer_folding(cfg)
    assert cfg.clip_qkv == folded.clip_qkv == limit
    compare_config(raw, {"components": [{"id": "text"}], "evidence": {}}, "text")
  assert load_config({"model_type": "llama", "clip_qkv": -1.0})[0].clip_qkv == -1.0


@pytest.mark.parametrize("dtype,size", [("float32", 4), ("bfloat16", 2)])
@pytest.mark.parametrize("past", [2, 5, 7])
def test_recurrent_gemma_history_and_accumulator(dtype, size, past):
  from llm_dag_tracer import trace_model

  cfg = tf.AutoConfig.for_model(
    "recurrent_gemma",
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    attention_window_size=6,
    vocab_size=128,
  )
  graph = trace_model(cfg, mode="decode", batch_size=2, cache_len=past, dtype=dtype, enrich=False)
  cache = graph.summary.kv_cache
  assert cache is not None and cache.cache_kind == "hybrid"
  assert cache.per_layer_elems_per_token == [0, 0, 64, 0]
  assert cache.fixed_state_bytes == 3 * 64 * (3 * size + 4)
  for prefix, specs, length in (
    ("past_", graph.inputs, past),
    ("present_", graph.outputs, past + 1),
  ):
    actual = {
      x.name.removeprefix(prefix): (x.shape, x.dtype) for x in specs if x.name.startswith(prefix)
    }
    assert actual == {
      **{f"conv_{i}": ([2, 64, 3], dtype) for i in (0, 1, 3)},
      **{f"recurrent_{i}": ([2, 64], "float32") for i in (0, 1, 3)},
      **{f"{role}_2": ([2, 2, min(length, 5), 16], dtype) for role in ("key", "value")},
    }


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_recurrent_gemma_state_is_restored_even_on_failure(mode):
  cfg = tf.AutoConfig.for_model(
    "recurrent_gemma",
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    vocab_size=128,
  )
  prep = prepare_meta_model(cfg, mode=mode, seq_len=4, cache_len=4)
  with torch.random.fork_rng(devices=[]):
    prep.wrapper.m = tf.AutoModelForCausalLM.from_config(cfg).eval()
  inputs = tuple(torch.ones_like(t, device="cpu") for t in prep.example_inputs)
  layers = prep.wrapper.get_submodule("m.model.layers")
  block = layers.get_submodule("0.temporal_block")
  conv = torch.zeros(1, 64, 3)
  state = torch.zeros(1, 64)
  block.conv1d_state = conv
  lru = block.get_submodule("rg_lru")
  lru.recurrent_states = state

  def fail(*args):
    assert lru.recurrent_states is not state
    raise RuntimeError("after first block")

  with block.register_forward_hook(fail), pytest.raises(RuntimeError, match="after first block"):
    prep.wrapper(*inputs)
  assert block.conv1d_state is conv and lru.recurrent_states is state
  prep.wrapper(*inputs)
  assert block.conv1d_state is conv and lru.recurrent_states is state
  other = layers.get_submodule("3.temporal_block")
  assert other.conv1d_state is None and other.get_submodule("rg_lru").recurrent_states is None
  if mode == "decode":
    saved = []

    def remember(*args):
      saved.append(lru.recurrent_states)

    def stale(*args):
      lru.recurrent_states = saved.pop()

    with (
      block.register_forward_pre_hook(remember),
      block.register_forward_hook(stale),
      pytest.raises(ValueError, match="layer 0 did not update"),
    ):
      prep.wrapper(*inputs)
    assert block.conv1d_state is conv and lru.recurrent_states is state


def test_recurrent_gemma_decode_positions_cannot_broadcast():
  from recurrent_numerics import tiny_model

  with torch.no_grad(), torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(820)
    model = tiny_model("recurrent_gemma")
    prep = prepare_meta_model(
      model.config, mode="decode", batch_size=2, cache_len=4, fold_layers=False
    )
    prep.wrapper.m = model
    ids, mask, _, *states = [torch.ones_like(t, device="cpu") for t in prep.example_inputs]
    positions = torch.tensor([[4], [0]])
    actual = prep.wrapper(ids, mask, positions, *states)
    common = prep.wrapper(ids, mask, positions[:1].expand_as(positions), *states)
    assert torch.equal(actual[2][0], common[2][0])
    assert not torch.equal(actual[2][1], common[2][1])
    for bad in (positions[:1], positions.T, positions.float(), positions.int(), None):
      with pytest.raises(ValueError, match="position_ids"):
        prep.wrapper(ids, mask, bad, *states)
