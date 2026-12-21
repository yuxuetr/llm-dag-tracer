"""Independent, full-depth references from public config.json files and upstream classes."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
import transformers as tf

FIXTURES = Path(__file__).parent / "fixtures" / "upstream"

# https://huggingface.co/{repo}/resolve/{revision}/config.json
SOURCES = {
  "roberta-large-mnli": (
    "FacebookAI/roberta-large-mnli",
    "2a8f12d27941090092df78e4ba6f0928eb5eac98",
    "8257a87d5b4677a17c727ffcd4d1bbc9f0dd4b6ec4e0e2a5af30f94a5e253464",
  ),
  "electra-base-discriminator": (
    "google/electra-base-discriminator",
    "1ae76a97c7e84a4e640876a07453fccd636f0667",
    "0a2f56f315dfa0c24d29126fc645031dedb65789c8ac73df486404501c4cdabb",
  ),
  "qwen3-embedding-8b": (
    "Qwen/Qwen3-Embedding-8B",
    "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af",
    "dcccf7c7890c8debc4af8dace8d6acd8dd50bd56d50d4d8b60529381ba3de3d7",
  ),
  "qwen3-8b": (
    "Qwen/Qwen3-8B",
    "b968826d9c46dd6066d109eabc6255188de91218",
    "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
  ),
}

# The embedding case covers the backbone only. Pooling is a separate pipeline stage.
REFERENCES = [
  (
    "roberta-large-mnli",
    tf.RobertaForSequenceClassification,
    "logits",
    (1, 3),
    355_362_819,
    "classifier.out_proj.weight",
    (3, 1024),
  ),
  (
    "electra-base-discriminator",
    tf.ElectraForPreTraining,
    "logits",
    (1, 8),
    109_483_009,
    "discriminator_predictions.dense_prediction.weight",
    (1, 768),
  ),
  (
    "qwen3-embedding-8b",
    tf.Qwen3Model,
    "last_hidden_state",
    (1, 8, 4096),
    7_567_295_488,
    "layers.35.self_attn.k_proj.weight",
    (1024, 4096),
  ),
  (
    "qwen3-8b",
    tf.Qwen3ForCausalLM,
    "logits",
    (1, 8, 151936),
    8_190_735_360,
    "lm_head.weight",
    (151936, 4096),
  ),
]


def public_config(name: str) -> dict:
  repo, revision, digest = SOURCES[name]
  raw = (FIXTURES / f"{name}.json").read_bytes()
  assert hashlib.sha256(raw).hexdigest() == digest, f"{repo}@{revision}"
  return json.loads(raw)


@pytest.mark.parametrize("name,cls,role,shape,count,key,weight_shape", REFERENCES)
def test_full_model_reference(
  name: str,
  cls: type[tf.PreTrainedModel],
  role: str,
  shape: tuple[int, ...],
  count: int,
  key: str,
  weight_shape: tuple[int, ...],
) -> None:
  cfg = cls.config_class.from_dict(public_config(name))
  with torch.device("meta"), torch.no_grad():
    model = cls(cfg).eval()
    model.tie_weights()
    assert all(p.is_meta for p in model.parameters())
    # Unpadded inputs avoid value-dependent padding checks in the attention mask.
    output = model(input_ids=torch.ones((1, 8), dtype=torch.long))
    assert tuple(output[role].shape) == shape
    assert sum(p.numel() for p in model.parameters()) == count
    assert tuple(model.get_parameter(key).shape) == weight_shape


def test_same_family_lm_head_changes_the_reference() -> None:
  cfg = tf.RobertaConfig.from_dict(public_config("roberta-large-mnli"))
  with torch.device("meta"), torch.no_grad():
    model = tf.RobertaForMaskedLM(cfg).eval()
    model.tie_weights()
    logits = model(input_ids=torch.ones((1, 8), dtype=torch.long)).logits
    assert tuple(logits.shape) == (1, 8, 50265)
    assert sum(p.numel() for p in model.parameters()) == 355_412_057


@pytest.mark.parametrize(
  "name,cls,role,shape,count,key,weight_shape",
  [case for case in REFERENCES if case[0] != "qwen3-embedding-8b"],
)
def test_declared_task_matches_reference(
  name: str,
  cls: type[tf.PreTrainedModel],
  role: str,
  shape: tuple[int, ...],
  count: int,
  key: str,
  weight_shape: tuple[int, ...],
) -> None:
  from llm_dag_tracer import trace_model

  ir = trace_model(public_config(name), seq_len=8, enrich=False)
  assert tuple(ir.outputs[0].shape) == shape
  assert ir.outputs[0].name == role
  assert ir.summary.full_param_count == count
  assert ir.model.resolved_class == cls.__name__
  assert any(w.fqn.endswith(key) and tuple(w.shape) == weight_shape for w in ir.weights)


@pytest.mark.parametrize(
  "cls,outputs",
  [
    (tf.BertModel, {"last_hidden_state": [1, 8, 32]}),
    (tf.BertForMaskedLM, {"logits": [1, 8, 128]}),
    (tf.BertForPreTraining, {"prediction_logits": [1, 8, 128], "seq_relationship_logits": [1, 2]}),
  ],
)
def test_bert_task_selection(cls: type[tf.PreTrainedModel], outputs: dict) -> None:
  from llm_dag_tracer import trace_model

  cfg = tf.BertConfig(
    architectures=[cls.__name__],
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    vocab_size=128,
  )
  with torch.device("meta"):
    model = cls(cfg)
    model.tie_weights()
  ir = trace_model(cfg, seq_len=8, enrich=False)
  assert {o.name: o.shape for o in ir.outputs} == outputs
  assert ir.summary.full_param_count == sum(p.numel() for p in model.parameters())
  assert ir.model.resolved_class == cls.__name__


def test_ambiguous_unmapped_and_non_generative_heads() -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  data = public_config("roberta-large-mnli")
  with pytest.raises(ValueError, match="decode"):
    prepare_meta_model(data, mode="decode")
  data["architectures"].append("RobertaForMaskedLM")
  with pytest.raises(ValueError, match="Ambiguous"):
    prepare_meta_model(data)
  data["architectures"] = ["BertForSequenceClassification"]
  with pytest.raises(ValueError, match="BertForSequenceClassification"):
    prepare_meta_model(data)
  data.pop("architectures")
  assert any("architectures" in msg for msg in prepare_meta_model(data).warnings)


def test_encoder_only_backbone_rejects_decode() -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  with pytest.raises(ValueError, match="decode"):
    prepare_meta_model(tf.BertConfig(architectures=["BertModel"]), mode="decode")
