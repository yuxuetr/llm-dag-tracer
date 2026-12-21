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
  "bge-m3": (
    "BAAI/bge-m3",
    "5617a9f61b028005a4858fdac845db406aefb181",
    "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa",
  ),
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


def write_sentence_repo(root: Path, name: str, mode: str) -> None:
  """Pinned public backbone config, minimal declarative pipeline, no executable files."""
  data = public_config(name)
  (root / "config.json").write_text(json.dumps(data))
  modules = [
    {"idx": i, "path": f"{i}_{kind}" if i else "", "type": f"sentence_transformers.models.{kind}"}
    for i, kind in enumerate(("Transformer", "Pooling", "Normalize"))
  ]
  (root / "modules.json").write_text(json.dumps(modules))
  (root / "1_Pooling").mkdir()
  (root / "1_Pooling/config.json").write_text(
    json.dumps(
      {
        "word_embedding_dimension": data["hidden_size"],
        "pooling_mode_lasttoken": mode == "lasttoken",
        "pooling_mode_cls_token": mode == "cls_token",
        "pooling_mode_mean_tokens": False,
      }
    )
  )


@pytest.mark.parametrize(
  "name,mode,cls,width",
  [
    ("qwen3-embedding-8b", "lasttoken", tf.Qwen3Model, 4096),
    ("bge-m3", "cls_token", tf.XLMRobertaModel, 1024),
  ],
)
def test_sentence_pipeline_and_config_only_scope(
  tmp_path: Path,
  name: str,
  mode: str,
  cls: type[tf.PreTrainedModel],
  width: int,
) -> None:
  from llm_dag_tracer import trace_model

  write_sentence_repo(tmp_path, name, mode)
  with torch.device("meta"):
    model = cls(cls.config_class.from_dict(public_config(name)))
    model.tie_weights()
  ir = trace_model(tmp_path, seq_len=8, batch_size=2)
  assert ir.model.resolved_class == cls.__name__
  assert ir.summary.full_param_count == sum(p.numel() for p in model.parameters())
  assert [(o.name, o.shape) for o in ir.outputs] == [("sentence_embedding", [2, width])]
  assert mode in ir.model.config_sources["sentence_embedding"]
  assert {"modules.json", "1_Pooling/config.json"} <= set(ir.enrichment.files_loaded)
  assert any("checkpoint" in warning.lower() for warning in ir.trace.warnings)
  assert not any(w.fqn.endswith("lm_head.weight") for w in ir.weights)
  assert any("linalg_vector_norm" in node.op for node in ir.nodes)
  with pytest.raises(ValueError, match="decode"):
    trace_model(tmp_path, mode="decode")

  raw = trace_model(public_config(name), seq_len=8, enrich=False)
  assert raw.model.config_sources["resolved_class"] == "declared:architectures"
  assert "sentence_embedding" not in raw.model.config_sources
  if mode == "lasttoken":
    assert raw.outputs[0].name == "logits" and raw.outputs[0].shape == [1, 8, 151665]
    assert raw.summary.full_param_count == 8_188_515_328
  else:
    assert raw.outputs[0].name == "last_hidden_state" and raw.outputs[0].shape == [1, 8, width]


def test_embedding_conflicts_and_incomplete_evidence(tmp_path: Path) -> None:
  from llm_dag_tracer import trace_model

  write_sentence_repo(tmp_path, "qwen3-embedding-8b", "lasttoken")
  index = tmp_path / "model.safetensors.index.json"
  index.write_text(json.dumps({"weight_map": {"lm_head.weight": "absent.safetensors"}}))
  ir = trace_model(tmp_path, seq_len=8)
  assert any("lm_head.weight" in warning for warning in ir.trace.warnings)
  ignored = trace_model(tmp_path, seq_len=8, enrich=False)
  assert ignored.outputs[0].name == "logits"
  assert any("modules.json" in msg for msg in ignored.trace.warnings)
  pooling = tmp_path / "1_Pooling/config.json"
  data = json.loads(pooling.read_text())
  pooling.write_text(json.dumps({**data, "word_embedding_dimension": 4095}))
  with pytest.raises(ValueError, match="word_embedding_dimension"):
    trace_model(tmp_path)
  pooling.write_text(json.dumps({**data, "pooling_mode_mean_tokens": True}))
  ir = trace_model(tmp_path)
  assert ir.outputs[0].name != "sentence_embedding"
  assert any("pooling" in msg.lower() for msg in ir.trace.warnings)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_last_token_pooling_with_left_right_and_empty_padding(dtype: torch.dtype) -> None:
  from llm_dag_tracer.meta_loader import _pool_sentence
  from llm_dag_tracer.repo_probe import SentencePooling

  states = torch.tensor([[[3, 4], [0, 2], [2, 0]]] * 3, dtype=dtype)
  mask = torch.tensor([[1, 1, 0], [0, 1, 1], [0, 0, 0]])
  assert torch.equal(
    _pool_sentence(states, mask, SentencePooling("cls_token", 2, False)), states[:, 0]
  )
  result = _pool_sentence(states, mask, SentencePooling("lasttoken", 2, True))
  assert torch.equal(result, torch.tensor([[0, 1], [1, 0], [0, 0]], dtype=dtype))


def test_embedding_header_evidence_from_full_upstream_backbone(tmp_path: Path) -> None:
  from llm_dag_tracer import trace_model

  name = "qwen3-embedding-8b"
  write_sentence_repo(tmp_path, name, "lasttoken")
  with torch.device("meta"):
    backbone = tf.Qwen3Model(tf.Qwen3Config.from_dict(public_config(name)))
  header = {}
  offset = 0
  for key, param in backbone.named_parameters():
    end = offset + 2 * param.numel()
    header[key] = {"dtype": "BF16", "shape": list(param.shape), "data_offsets": [offset, end]}
    offset = end
  # Only the prefix and JSON header are needed for an offline shape inventory.
  raw = json.dumps(header).encode()
  (tmp_path / "model.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw)
  ir = trace_model(tmp_path, seq_len=8)
  assert ir.summary.full_param_count == ir.enrichment.safetensors.total_params == 7_567_295_488
  assert not ir.enrichment.safetensors.missing_traced_weights
  assert not ir.trace.warnings


def test_malformed_pooling_does_not_override_config(tmp_path: Path) -> None:
  from llm_dag_tracer import trace_model

  write_sentence_repo(tmp_path, "qwen3-embedding-8b", "lasttoken")
  path = tmp_path / "1_Pooling/config.json"
  data = json.loads(path.read_text())
  data["pooling_mode_mean_tokens"] = "true"
  path.write_text(json.dumps(data))
  ir = trace_model(tmp_path, seq_len=8)
  assert ir.outputs[0].name == "logits"
  assert any("pooling" in msg.lower() for msg in ir.trace.warnings)
