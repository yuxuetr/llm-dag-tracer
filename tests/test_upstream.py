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
  "qwen4-35b-a3b": (
    "Qwen/Qwen4-35B-A3B",
    "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
  ),
  "qwen2-5-omni-7b": (
    "Qwen/Qwen2.5-Omni-7B",
    "ae9e1690543ffd5c0221dc27f79834d0294cba00",
    "f85f5a078951471e32d6ce5dd169acf619e3480c83daf195e5016ef3eb89b1a9",
  ),
  "qwen2-5-vl-72b": (
    "Qwen/Qwen2.5-VL-72B-Instruct",
    "89c86200743eec961a297729e7990e8f2ddbc4c5",
    "3e912dd38a24ccec2c2b148ed391b13efbb9204c242feb69c32da8b50b0b7a45",
  ),
  "bart-base": (
    "facebook/bart-base",
    "aadd2ab0ae0c8268c7c9693540e9904811f36177",
    "c4022c931216afcb778991477332e5312aca8be478027ee3a8bf34b7004c44e2",
  ),
  "t5-small": (
    "google-t5/t5-small",
    "df1b051c49625cf57a3d0d8d3863ed4d13564fe4",
    "530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1",
  ),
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


def test_deepseek_router_buffers_are_not_parameters_or_scales() -> None:
  from llm_dag_tracer import trace_model

  cfg = tf.DeepseekV3Config()
  with torch.device("meta"):
    model = tf.DeepseekV3ForCausalLM(cfg)
    model.tie_weights()
  params = dict(model.named_parameters())
  buffers = dict(model.named_buffers())
  state = model.state_dict()
  persistent = {k: b for k, b in buffers.items() if k in state}
  assert all(k.endswith("gate.e_score_correction_bias") for k in persistent)
  assert len(persistent) == 58
  assert sum(b.numel() for b in persistent.values()) == 58 * 256
  ir = trace_model(cfg, seq_len=8, enrich=False)
  summary = ir.summary
  assert summary.full_param_count == sum(p.numel() for p in params.values()) == 671_026_404_352
  assert summary.full_param_bytes == sum(p.nbytes for p in params.values())
  assert summary.param_breakdown.total() == summary.full_param_count
  # Read the upstream module tree directly, including the two low-rank attention norms.
  layers = model.model.layers

  def size(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

  low_rank_norms = sum(
    size(layer.self_attn.q_a_layernorm) + size(layer.self_attn.kv_a_layernorm) for layer in layers
  )
  experts = [layer.mlp for layer in layers[cfg.first_k_dense_replace :]]
  assert summary.param_breakdown.model_dump() == {
    "embedding": size(model.model.embed_tokens),
    "attention_or_ssm": sum(size(layer.self_attn) for layer in layers) - low_rank_norms,
    "dense_ffn": sum(size(layer.mlp) for layer in layers[: cfg.first_k_dense_replace]),
    "moe_routed": sum(size(mlp.experts) for mlp in experts),
    "moe_shared": sum(size(mlp.shared_experts) for mlp in experts),
    "router": sum(size(mlp.gate) for mlp in experts),
    "norm": size(model.model.norm)
    + low_rank_norms
    + sum(size(layer.input_layernorm) + size(layer.post_attention_layernorm) for layer in layers),
    "output_head": size(model.lm_head),
    "other": 0,
  }
  assert summary.buffers.persistent_elements == 14_848
  assert summary.buffers.persistent_bytes == sum(b.nbytes for b in persistent.values())
  assert summary.buffers.non_persistent_elements == sum(
    b.numel() for n, b in buffers.items() if n not in state
  )
  assert summary.buffers.non_persistent_bytes == sum(
    b.nbytes for n, b in buffers.items() if n not in state
  )


@pytest.mark.parametrize("tied", [True, False])
def test_equal_shape_parameters_and_buffers_use_object_identity(tied: bool) -> None:
  from llm_dag_tracer import trace_nn_module

  class SharedModel(torch.nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.lm_head = torch.nn.Linear(8, 8, bias=False)
      self.embed_tokens = torch.nn.Embedding(8, 8)
      if tied:
        self.lm_head.weight = self.embed_tokens.weight
      bias = torch.zeros(8)
      self.register_buffer("scratch", bias, persistent=False)
      self.register_buffer("bias", bias if tied else torch.zeros(8))
      self.register_buffer("duplicate", self.bias)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
      return self.lm_head(self.embed_tokens(ids)) + self.bias + self.scratch

  with torch.device("meta"):
    model = SharedModel()
    ids = torch.ones(1, 2, dtype=torch.long)
  assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr() == 0
  ir = trace_nn_module(model, (ids,), model_id="identity", model_type="synthetic")
  assert (
    ir.summary.full_param_count
    == sum(p.numel() for p in model.parameters())
    == (64 if tied else 128)
  )
  assert ir.summary.param_breakdown.embedding == 64
  assert ir.summary.param_breakdown.output_head == (0 if tied else 64)
  assert ir.summary.active_param_count_excl_embedding == (0 if tied else 64)
  assert ir.summary.active_param_count_incl_embedding == (64 if tied else 128)
  assert ir.summary.buffers.persistent_elements == 8
  assert ir.summary.buffers.non_persistent_elements == (0 if tied else 8)


def test_qwen4_active_experts_and_sparse_lookup_scope() -> None:
  from llm_dag_tracer import trace_model

  data = public_config("qwen4-35b-a3b")
  with torch.device("meta"):
    model = tf.Qwen4MoeForCausalLM(tf.Qwen4MoeConfig.from_dict(data).text_config)
  layers = model.model.layers
  lookup = layers[1].ple.ple_embedding.ngram_embedding.weight
  assert tuple(lookup.shape) == (160_003_584, 128)
  assert sum(layer.ple is not None for layer in layers) == 1
  assert model.lm_head.weight is not model.model.embed_tokens.weight
  assert model.lm_head.weight.numel() == model.model.embed_tokens.weight.numel() == 508_559_360
  inactive = shared = 0
  for layer in layers:
    mlp = layer.mlp
    assert mlp.gate.top_k == 8
    for p in mlp.experts.parameters():
      assert p.shape[0] == 256
      inactive += p[mlp.gate.top_k :].numel()
    shared += sum(p.numel() for p in mlp.shared_expert.parameters())
    shared += mlp.shared_expert_gate.weight.numel()

  ir = trace_model(data, component="text", seq_len=8, enrich=False)
  s = ir.summary
  assert s.full_param_count == sum(p.numel() for p in model.parameters()) == 55_518_065_792
  assert s.param_breakdown.moe_shared == shared == 125_911_040
  assert s.param_breakdown.embedding == lookup.numel() + model.model.embed_tokens.weight.numel()
  assert s.active_param_count_incl_embedding == s.full_param_count - inactive == 24_312_444_032
  assert s.active_param_count_excl_embedding == 3_323_425_920
  assert s.sparse_ple_params == lookup.numel() == 20_480_458_752
  assert s.active_param_count_incl_embedding - s.sparse_ple_params == 3_831_985_280


def test_uneven_expert_inventory_has_unknown_activity() -> None:
  from llm_dag_tracer.schema import ParamBreakdown
  from llm_dag_tracer.tracer import _compute_active_param_counts

  assert _compute_active_param_counts(9, ParamBreakdown(moe_routed=9), 4, 2) == (None, None)
  assert _compute_active_param_counts(8, ParamBreakdown(moe_routed=8), 4, 2) == (4, 4)


def test_unfolded_auxiliary_buffers_are_counted_once() -> None:
  from llm_dag_tracer.meta_loader import (
    compute_buffer_stats,
    compute_param_stats,
    plan_layer_folding,
  )

  _, folding = plan_layer_folding(tf.Qwen3Config(num_hidden_layers=3))
  with torch.device("meta"):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.BatchNorm1d(2)])
    model.aux = torch.nn.Module()
    model.aux.layers = torch.nn.ModuleList([torch.nn.BatchNorm1d(2) for _ in range(3)])
  assert compute_param_stats(model, folding)[2] == 6 * 4
  stats = compute_buffer_stats(model, folding)
  assert stats.persistent_elements == 6 * 5
  assert stats.persistent_bytes == 6 * (4 * 4 + 8)


@pytest.mark.parametrize(
  "cls,overrides,groups",
  [
    (tf.Qwen2ForCausalLM, {"num_key_value_heads": 2}, [[0, 1, 2, 3, 4, 5]]),
    (
      tf.Qwen3MoeForCausalLM,
      {
        "num_key_value_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "mlp_only_layers": [0, 2, 5],
      },
      [[0, 2, 5], [1, 3, 4]],
    ),
    (
      tf.Gemma3ForCausalLM,
      {
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": ["sliding_attention", "full_attention"] * 3,
      },
      [[0, 2, 4], [1, 3, 5]],
    ),
    (
      tf.AlbertForMaskedLM,
      {"num_hidden_groups": 2, "embedding_size": 32},
      [[0], [1], [2], [3], [4], [5]],
    ),
    (tf.EsmForMaskedLM, {"pad_token_id": 1, "mask_token_id": 32}, [[0, 1, 2, 3, 4, 5]]),
  ],
)
def test_folded_inventory_matches_every_upstream_layer(
  cls: type[tf.PreTrainedModel], overrides: dict, groups: list[list[int]]
) -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  cfg = cls.config_class(
    architectures=[cls.__name__],
    hidden_size=64,
    intermediate_size=128,
    vocab_size=128,
    num_attention_heads=4,
    num_hidden_layers=6,
    **overrides,
  )
  with torch.device("meta"):
    upstream = cls(cfg)
    upstream.tie_weights()
  expected = {n: (p.shape, p.dtype) for n, p in upstream.named_parameters()}
  for fold in (False, True):
    prepared = prepare_meta_model(cfg, fold_layers=fold)
    mappings = prepared.folding.mappings
    indices = groups if fold else [[i] for i in range(6)]
    assert prepared.folding.folded == (len(indices) < 6)
    assert [m.traced_layer_idx for m in mappings] == list(range(len(indices)))
    assert [m.original_layer_indices for m in mappings] == indices
    assert [m.repeat_count for m in mappings] == list(map(len, indices))
    assert sorted(i for m in mappings for i in m.original_layer_indices) == list(range(6))

    # Expand names using each upstream class's own module path, independent of tracer lookups.
    actual = {}
    for name, param in prepared.wrapper.m.named_parameters():
      parts = name.split(".")
      if parts[:2] == ["model", "layers"] or parts[:3] == ["esm", "encoder", "layer"]:
        pos = 2 if parts[0] == "model" else 3
        for original in indices[int(parts[pos])]:
          parts[pos] = str(original)
          actual[".".join(parts)] = (param.shape, param.dtype)
      else:
        actual[name] = (param.shape, param.dtype)
    assert actual == expected
    assert prepared.full_param_count == sum(p.numel() for p in upstream.parameters())
    assert prepared.full_param_bytes == sum(p.nbytes for p in upstream.parameters())


@pytest.mark.parametrize(
  "name,cls,unique,shared,output,width",
  [
    ("bart-base", tf.BartModel, 139_420_416, 38_603_520, "last_hidden_state", 768),
    ("t5-small", tf.T5ForConditionalGeneration, 60_506_624, 16_449_536, "logits", 32_128),
  ],
)
def test_shared_seq2seq_inventory(name, cls, unique, shared, output, width) -> None:
  from llm_dag_tracer import to_model_explorer_collection, trace_components

  raw = public_config(name)
  with torch.device("meta"):
    model = cls(cls.config_class.from_dict(raw.copy()))
    model.tie_weights()
  assert model.get_encoder().embed_tokens.weight is model.get_decoder().embed_tokens.weight
  assert sum(p.numel() for p in model.parameters()) == unique
  enc_count = sum(p.numel() for p in model.get_encoder().parameters())
  dec_count = sum(p.numel() for p in model.get_decoder().parameters())
  names = sorted(
    n
    for n, p in model.named_parameters(remove_duplicate=False)
    if p is model.get_encoder().embed_tokens.weight
  )
  for fold in (True, False):
    enc, dec = trace_components(raw, seq_len=8, fold_layers=fold, enrich=False)
    assert dec.model.resolved_class == cls.__name__
    assert {o.name: o.shape for o in dec.outputs} == {output: [1, 8, width]}
    assert enc.summary.full_param_count == enc_count
    assert dec.summary.full_param_count == dec_count
    assert enc.summary.seq2seq_params is None
    counts = dec.summary.seq2seq_params
    assert counts.encoder == enc_count
    assert counts.decoder == dec_count
    assert counts.shared == shared
    assert counts.shared_names == names
    assert counts.parent_only == 0
    assert counts.unique == unique == enc_count + dec_count - shared
    attributes = to_model_explorer_collection([enc, dec])["graphs"]
    assert "parent_unique_params" not in attributes[0]["groupNodeAttributes"][""]
    assert attributes[1]["groupNodeAttributes"][""]["parent_unique_params"] == str(unique)


def test_untied_seq2seq_parent_keeps_unused_and_equal_shape_weights() -> None:
  from llm_dag_tracer import extract_bundle

  raw = public_config("bart-base")
  raw.update(tie_word_embeddings=False, architectures=["BartForConditionalGeneration"])
  with torch.device("meta"):
    model = tf.BartForConditionalGeneration(tf.BartConfig.from_dict(raw.copy()))
    model.tie_weights()
  weights = [
    model.model.shared.weight,
    model.get_encoder().embed_tokens.weight,
    model.get_decoder().embed_tokens.weight,
    model.lm_head.weight,
  ]
  assert len({id(w) for w in weights}) == 4
  assert len({w.shape for w in weights}) == 1
  unique = sum(p.numel() for p in model.parameters())
  bundle = extract_bundle(
    raw,
    modes=("prefill", "decode"),
    component="decoder",
    seq_len=8,
    enrich=False,
    include_model_explorer=False,
  )
  summaries = [json.loads(ir)["summary"] for ir in bundle["irs_json"]]
  assert len(summaries) == 2
  for summary in summaries:
    counts = summary["seq2seq_params"]
    assert counts["shared"] == 0 and counts["shared_names"] == []
    assert counts["parent_only"] == model.model.shared.weight.numel()
    assert counts["decoder"] == summary["full_param_count"]
    assert counts["unique"] == unique == 255_230_976
    assert summary["param_breakdown"]["output_head"] == model.lm_head.weight.numel()


def test_untied_t5_encoder_excludes_parent_only_embedding() -> None:
  from llm_dag_tracer import trace_components

  cfg = tf.T5Config.from_dict(public_config("t5-small"))
  # T5's config constructor interprets a raw false as a decoder scaling flag.
  cfg.tie_word_embeddings = False
  with torch.device("meta"):
    parent = tf.T5ForConditionalGeneration(cfg)
    parent.tie_weights()
  enc, dec = trace_components(cfg, seq_len=8, enrich=False)
  counts = dec.summary.seq2seq_params
  assert counts.shared == 0
  assert counts.parent_only == parent.shared.weight.numel()
  assert counts.encoder == sum(p.numel() for p in parent.get_encoder().parameters())
  assert enc.summary.full_param_count == counts.encoder
  assert counts.unique == sum(p.numel() for p in parent.parameters())


def test_bart_unsupported_decoder_declaration_fails() -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = public_config("bart-base")
  raw["architectures"] = ["BartForSequenceClassification"]
  with pytest.raises(ValueError, match="BartForSequenceClassification"):
    prepare_meta_model(raw, component="decoder")


# Shape-only reproductions of the Gemma 3 27B and Llama 4 Scout configurations.
# All four references use full-depth parent modules, including unexecuted branches.
@pytest.mark.parametrize(
  "cls,source,paths,excluded,total",
  [
    (
      tf.Gemma3ForConditionalGeneration,
      {
        "model_type": "gemma3",
        "text_config": {
          "hidden_size": 5376,
          "intermediate_size": 21504,
          "head_dim": 128,
          "num_hidden_layers": 62,
          "num_attention_heads": 32,
          "num_key_value_heads": 16,
        },
        "vision_config": {
          "hidden_size": 1152,
          "intermediate_size": 4304,
          "image_size": 896,
          "num_hidden_layers": 27,
          "num_attention_heads": 16,
          "patch_size": 14,
          "vision_use_head": False,
        },
      },
      {"text": ("model.", "model.language_model."), "vision": ("", "model.vision_tower.")},
      {"model.multi_modal_projector": 6_194_304},
      27_432_406_640,
    ),
    (
      tf.Llama4ForConditionalGeneration,
      {
        "model_type": "llama4",
        "text_config": {
          "vocab_size": 202048,
          "hidden_size": 5120,
          "num_hidden_layers": 48,
          "intermediate_size": 8192,
          "intermediate_size_mlp": 16384,
          "num_local_experts": 16,
        },
        "vision_config": {"hidden_size": 1408, "vision_output_dim": 4096, "image_size": 336},
      },
      {"text": ("", "language_model."), "vision": ("", "vision_model.")},
      {"multi_modal_projector": 20_971_520},
      108_641_793_536,
    ),
    (
      tf.Qwen2_5_VLForConditionalGeneration,
      "qwen2-5-vl-72b",
      {"text": ("", "model.language_model."), "vision": ("", "model.visual.")},
      {"lm_head": 1_245_708_288},
      73_410_777_344,
    ),
    (
      tf.Qwen2_5OmniForConditionalGeneration,
      "qwen2-5-omni-7b",
      {
        "text": ("", "thinker.model.language_model."),
        "vision": ("", "thinker.model.visual."),
        "audio": ("", "thinker.model.audio_tower."),
      },
      {"thinker.lm_head": 544_997_376, "talker": 1_351_360_256, "token2wav": 449_051_264},
      10_732_225_408,
    ),
  ],
)
def test_multimodal_parent_inventory(cls, source, paths, excluded, total) -> None:
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = public_config(source) if isinstance(source, str) else source
  with torch.device("meta"):
    parent = cls(cls.config_class.from_dict(raw.copy()))
    parent.tie_weights()
  expected = {name: p.shape for name, p in parent.named_parameters()}
  assert sum(shape.numel() for shape in expected.values()) == total
  for prefix, count in excluded.items():
    untraced = {n: p.shape for n, p in parent.named_parameters() if n.startswith(prefix + ".")}
    assert sum(s.numel() for s in untraced.values()) == count
    for key in untraced:
      del expected[key]
  actual = {}
  for component, (local, root) in paths.items():
    full = prepare_meta_model(raw, component=component, fold_layers=False)
    folded = prepare_meta_model(raw, component=component, fold_layers=True)
    tensors = {}
    for name, p in full.wrapper.m.named_parameters():
      assert name.startswith(local)
      tensors[root + name.removeprefix(local)] = p.shape
    assert actual.keys().isdisjoint(tensors)
    actual.update(tensors)
    assert (
      full.full_param_count == folded.full_param_count == sum(s.numel() for s in tensors.values())
    )
  assert actual == expected
  assert sum(s.numel() for s in actual.values()) + sum(excluded.values()) == total
