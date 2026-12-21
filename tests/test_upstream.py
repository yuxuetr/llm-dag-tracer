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
