"""Compare portable measurements to independent public declarations."""

import json
from pathlib import Path

import pytest

from llm_dag_tracer import verify


@pytest.fixture
def pair():
  root = Path(__file__).parent
  return (
    json.loads((root / "fixtures/upstream/qwen3-8b.json").read_bytes()),
    json.loads((root.parent / "examples/qwen3-8b.evidence.json").read_bytes()),
  )


def fields(pair, component="text"):
  config, doc = pair
  return {r["field"]: r for r in verify.compare_config(config, doc, component)}


@pytest.mark.parametrize(
  "field,wrong",
  [
    ("vocab_size", 151937),
    ("max_position_embeddings", 40961),
    ("activation", "relu"),
    ("norm_eps", 2e-6),
  ],
)
def test_declared_field_mutation(pair, field, wrong):
  before = fields(pair)
  assert before[field]["status"] == "match"
  pair[1]["components"][0]["architecture"][field] = wrong
  after = fields(pair)
  assert [key for key in after if before[key] != after[key]] == [field]
  assert after[field]["status"] == "mismatch"
  assert after[field]["pointer"] == f"/components/0/architecture/{field}"


def test_framework_schedule_requires_full_depth_and_known_labels(pair):
  import torch
  import transformers as tf
  from evidence_mutations import measure_framework

  cfg, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  with torch.device("meta"):
    model = tf.Qwen3Model(tf.Qwen3Config.from_dict(cfg))
  layers = doc["components"][0]["layers"]

  def schedule():
    return next(
      r for r in verify.compare_framework_fields(model, doc, "text") if r["field"] == "layer_types"
    )

  assert fields(pair)["layer_types"]["status"] == "unknown"
  assert schedule()["status"] == "match"
  entry = doc["evidence"]["/components/0/layers/0/type"]
  entry["state"] = "conflict"
  assert schedule()["status"] == "conflict"
  entry["state"] = "unknown"
  assert schedule()["status"] == "unknown"
  entry["state"] = "known"
  for layer in layers:
    layer["stack"] = "other"
  assert schedule()["status"] == "mismatch"
  for layer in layers:
    layer["stack"] = "layers"
  assert list(measure_framework(cfg, doc, 0, ["layer_types"])) == [
    ("layer_types", "unchanged", "match"),
    ("layer_types", "changed", "mismatch"),
    ("layer_types", "absent", "unknown"),
  ]
  layers[-1]["type"] = "sliding_attention"
  layers[0]["type"] = None
  assert schedule()["indices"] == [35]
  layers[-1]["type"] = "full_attention"
  assert schedule()["status"] == "unknown"
  layers[0]["type"] = "full_attention"
  layers[-1]["index"] = 0
  assert schedule()["status"] == "mismatch"
  layers[-1]["index"] = 35
  model.layers[-1].self_attn = torch.nn.Identity()
  assert schedule()["status"] == "unknown"


@pytest.mark.parametrize(
  "name,family,depth,total",
  [
    ("qwen2-5-vl-72b", "qwen2_5_vl_text", 80, 58_133_053_440),
    ("qwen2-5-omni-7b", "qwen2_5_omni_text", 28, 5_703_204_864),
  ],
)
def test_qwen_multimodal_framework_fields(pair, name, family, depth, total):
  import transformers as tf
  from evidence_mutations import measure_framework
  from test_upstream import public_config

  raw = public_config(name)
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item["model_type"] = family
  item["parameters"]["breakdown"]["dense_ffn"] = total
  item["layers"] = [dict(item["layers"][0], index=i) for i in range(depth)]
  targets = ["layer_types", *verify._INACTIVE_EXPERT_FIELDS]
  assert list(measure_framework(raw, doc, 0, targets)) == [
    (field, case, status)
    for field in targets
    for case, status in (
      ("unchanged", "match" if field == "layer_types" else "not_applicable"),
      ("changed", "mismatch"),
      ("absent", "unknown"),
    )
  ]
  model = verify._qwen_vl_parent(raw).model.language_model
  if "thinker_config" in raw:
    raw["thinker_config"].pop("text_config")
  else:
    raw.pop("num_hidden_layers")
  with pytest.raises(ValueError, match="explicit text"):
    list(measure_framework(raw, doc, 0, targets))
  final = model.layers[-1].self_attn
  for field, wrong in (
    ("layer_idx", 0),
    ("layer_type", "sliding_attention"),
    ("sliding_window", 32),
    ("is_causal", False),
  ):
    before = getattr(final, field)
    setattr(final, field, wrong)
    with pytest.raises(ValueError, match="layer"):
      verify.compare_framework_fields(model, doc, "text")
    setattr(final, field, before)
  item["model_type"] = "qwen2_5_omni_talker"
  with pytest.raises(ValueError, match="matching full meta"):
    verify.compare_framework_fields(model, doc, "text")
  item["model_type"] = family
  model.get_submodule(f"layers.{depth - 1}.mlp").add_module(
    "gate_proj", model.get_submodule("layers.0.mlp.gate_proj")
  )
  with pytest.raises(ValueError, match="shared dense"):
    verify.compare_framework_fields(model, doc, "text")


@pytest.mark.parametrize(
  "family,value,target",
  [
    ("bloom", "bloom_gelu", "h.1.mlp.gelu_impl"),
    ("falcon", "gelu", "h.1.mlp.act"),
    ("falcon", "silu", "h.1.mlp.act"),
    ("lfm2", "silu", "layers.1.feed_forward"),
    ("lfm2_moe", "silu", "layers.1.feed_forward.experts"),
    ("rwkv", "relu2", "blocks.1.feed_forward"),
  ],
)
def test_framework_ffn_activation(pair, family, value, target):
  import torch
  import transformers as tf

  from llm_dag_tracer.meta_loader import build_model_metadata, load_config

  raw: dict = {
    "model_type": family,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "vocab_size": 64,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_act": "tanh",
    "activation_function": "relu",
  }
  if family in ("lfm2", "lfm2_moe"):
    raw.update(num_key_value_heads=2, layer_types=["conv", "full_attention"])
  if family == "lfm2_moe":
    raw.update(num_dense_layers=1, num_experts=4, num_experts_per_tok=2)
  explicit = family == "falcon" and value == "silu"
  if explicit:
    raw["activation"] = value
  cfg, _ = load_config(raw)
  md = build_model_metadata("local", cfg, "text", torch.float32, raw_config=raw)
  assert md.activation == value
  tag = "declared:activation" if explicit else "default" if family == "falcon" else "derived"
  assert md.config_sources["activation"] == tag
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item["model_type"] = family
  item["architecture"]["activation"] = value
  row = fields((raw, doc))["activation"]
  assert row["expected"] == (value if explicit else None)
  assert row["source"] == ("/activation" if explicit else None)
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)

  def status():
    rows = verify.compare_framework_fields(model, doc, "text")
    return next(r["status"] for r in rows if r["field"] == "activation")

  params = dict(model.named_parameters())
  assert status() == "match"
  item["architecture"]["activation"] = "tanh"
  assert status() == "mismatch"
  item["architecture"]["activation"] = None
  assert status() == "unknown"
  item["architecture"]["activation"] = value
  doc["evidence"]["/components/0/architecture/activation"] = {"state": "conflict"}
  assert status() == "conflict"
  assert dict(model.named_parameters()) == params
  last = model.get_submodule(target)
  if family in ("falcon", "bloom", "lfm2_moe"):
    # The right activation can remain registered while its caller bypasses it.
    caller = last if family == "lfm2_moe" else model.get_submodule("h.1.mlp")
    forward = caller.forward
    caller.forward = lambda x, *_: x
    with pytest.raises(ValueError, match="activation.*1"):
      status()
    caller.forward = forward
  if family == "lfm2_moe":
    last.act_fn = torch.nn.functional.relu
  elif family == "rwkv":
    last.forward = lambda x: (torch.relu(x) / 2, None)
  else:
    last.forward = torch.relu
  with pytest.raises(ValueError, match="activation.*1"):
    status()


@pytest.mark.parametrize(
  "name,component,site",
  [
    ("bart-base", "text_encoder", "encoder.layernorm_embedding"),
    ("bart-base", "decoder", "decoder.layers.5.encoder_attn_layer_norm"),
    ("opt-125m", "text", "decoder.final_layer_norm"),
    ("opt-350m", "text", "decoder.layers.23.final_layer_norm"),
    ("distilbert-base-uncased", "text", "transformer.layer.5.output_layer_norm"),
    ("olmo", "text", "norm"),
  ],
)
def test_framework_norm_epsilon(pair, name, component, site):
  import torch
  import transformers as tf
  from test_upstream import public_config

  from llm_dag_tracer.meta_loader import build_model_metadata, load_config

  raw = (
    {
      "model_type": "olmo",
      "hidden_size": 32,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
    }
    if name == "olmo"
    else public_config(name)
  )
  raw.update(norm_eps=0.03125, rms_norm_eps=0.01)
  cfg, _ = load_config(raw)
  md = build_model_metadata("local", cfg, component, torch.float32, raw_config=raw)
  value = 1e-12 if cfg.model_type == "distilbert" else 1e-5
  assert md.norm_eps == value
  assert md.config_sources["norm_eps"] == "derived"
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item.update(id=component, model_type=cfg.model_type)
  item["architecture"]["norm_eps"] = value
  assert fields((raw, doc), component)["norm_eps"]["expected"] is None
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)

  def status():
    rows = verify.compare_framework_fields(model, doc, component)
    return next(r["status"] for r in rows if r["field"] == "norm_eps")

  assert status() == "match"
  item["architecture"]["norm_eps"] = 1e-6
  assert status() == "mismatch"
  item["architecture"]["norm_eps"] = None
  assert status() == "unknown"
  item["architecture"]["norm_eps"] = value
  norm = model.get_submodule(site)
  if name == "olmo":
    norm.forward = lambda x: torch.nn.functional.layer_norm(x, (32,), eps=1e-6)
  else:
    norm.eps = 1e-6
  with pytest.raises(ValueError, match="norm"):
    status()
  model.set_submodule(site, torch.nn.Identity())
  with pytest.raises(ValueError, match="norm"):
    status()


@pytest.mark.parametrize(
  "name,component,embeddings",
  [
    ("bart-base", "text_encoder", 39_391_488),
    ("bart-base", "decoder", 39_391_488),
    ("bert-large-uncased", "text", 31_780_864),
    ("bge-m3", "text", 264_393_728),
    ("bloom-560m", "text", 256_901_120),
    ("distilbert-base-uncased", "text", 23_834_112),
    ("electra-base-discriminator", "text", 23_835_648),
    ("gpt-neo-125m", "text", 40_170_240),
    ("gpt2-xl", "text", 82_049_600),
    ("opt-350m", "text", 27_838_464),
    ("roberta-large-mnli", "text", 51_998_720),
    ("t5-small", "decoder", 16_449_536),
    ("t5-small", "text_encoder", 16_449_536),
  ],
)
def test_nonrotary_position_evidence(pair, name, component, embeddings):
  import torch
  import transformers as tf
  from test_upstream import public_config

  from llm_dag_tracer.meta_loader import build_model_metadata, load_config

  raw = {**public_config(name), "rope_theta": 88888}
  cfg, _ = load_config(raw)
  family = cfg.model_type
  md = build_model_metadata("local", cfg, component, torch.float32, raw_config=raw)
  assert md.rope_theta is None and "rope_theta" not in md.config_sources
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item.update(id=component, model_type=family)
  item["architecture"]["rope_theta"] = None
  assert fields((raw, doc), component)["rope_theta"]["expected"] is None
  counts = item["parameters"]["breakdown"]
  counts["embedding"] = embeddings
  if family == "t5":
    counts["attention_or_ssm"] = 12_583_168 if component == "decoder" else 6_291_712
  template = item["layers"][0]
  item["layers"] = [
    dict(template, index=i, type="full_attention") for i in range(cfg.num_hidden_layers)
  ]
  if family == "gpt_neo":
    for layer in item["layers"][1::2]:
      layer["type"] = "sliding_attention"
  if family == "t5":
    item["layers"][0]["type"] = "relative_bias_attention"
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)

  def check():
    return {r["field"]: r for r in verify.compare_framework_fields(model, doc, component)}

  rows = check()
  assert rows["layer_types"]["status"] == "match"
  assert rows["rope_theta"]["status"] == "not_applicable"
  item["architecture"]["rope_theta"] = 10000
  assert check()["rope_theta"]["status"] == "mismatch"
  item["architecture"]["rope_theta"] = None
  del counts["embedding"]
  assert check()["rope_theta"]["status"] == "unknown"
  counts["embedding"] = embeddings + 1
  assert check()["rope_theta"]["status"] == "mismatch"
  counts["embedding"] = embeddings
  doc["evidence"]["/components/0/parameters/breakdown/embedding"] = {"state": "conflict"}
  assert check()["rope_theta"]["status"] == "conflict"
  if family == "bloom":
    model.build_alibi_tensor = lambda mask, heads, dtype: torch.zeros(heads, 1, mask.size(1))
  elif family in ("bart", "opt"):
    tower = model.decoder if family == "opt" or component == "decoder" else model.encoder
    tower.embed_positions.offset = 0
  elif family == "t5":
    tower = model.decoder if component == "decoder" else model.encoder
    tower.block[-1].layer[0].SelfAttention.has_relative_attention_bias = True
  elif family == "gpt_neo":
    model.h[-1].attn.attention.attention_type = "global"
  elif family == "gpt2":
    model.wpe = model.wte
  elif family == "distilbert":
    model.transformer.layer[-1].attention.is_causal = True
  else:
    model.encoder.layer[-1].attention.self.layer_idx = 0
  with pytest.raises(ValueError, match="position|bias|attention|ALiBi"):
    check()


def test_gptj_fixed_rotary_base_uses_original_frequency_table(pair):
  import torch
  import transformers as tf
  from test_upstream import public_config

  from llm_dag_tracer.meta_loader import build_model_metadata, load_config

  raw = {**public_config("gpt-j-6b"), "rope_theta": 88888}
  cfg, _ = load_config(raw)
  md = build_model_metadata("local", cfg, "text", torch.float32, raw_config=raw)
  assert md.rope_theta == 10000 and md.config_sources["rope_theta"] == "derived"
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item["model_type"] = "gptj"
  assert fields((raw, doc))["rope_theta"]["expected"] is None
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)

  def check():
    rows = verify.compare_framework_fields(model, doc, "text")
    return next(r["status"] for r in rows if r["field"] == "rope_theta")

  for value, status in ((10000, "match"), (88888, "mismatch"), (None, "unknown")):
    item["architecture"]["rope_theta"] = value
    assert check() == status
  forward = model.rotary_emb.forward
  model.rotary_emb.forward = lambda x, ids: tuple(reversed(forward(x, ids)))
  with pytest.raises(ValueError, match="rotary"):
    check()
  model.rotary_emb.forward = forward
  model.h[-1].attn.rotary_dim = 32
  with pytest.raises(ValueError, match="rotary"):
    check()
  model.h[-1].attn.rotary_dim = 64
  model.rotary_emb.embed_positions = model.rotary_emb.embed_positions[:, :32]
  with pytest.raises(ValueError, match="rotary"):
    check()


def test_framework_fields_require_full_matching_modules(pair):
  import torch
  import transformers as tf

  _, doc = pair
  item = doc["components"][0]
  item["model_type"] = "falcon"
  item["architecture"].update(
    num_key_value_heads=1, max_position_embeddings=2048, rope_theta=10000, intermediate_size=128
  )
  doc["provenance"]["transformers_version"] = tf.__version__
  cfg = tf.FalconConfig(
    hidden_size=32,
    num_attention_heads=4,
    num_hidden_layers=2,
    vocab_size=64,
    multi_query=True,
    new_decoder_architecture=False,
  )
  with torch.device("meta"):
    model = tf.FalconModel(cfg)

  def check():
    return {r["field"]: r for r in verify.compare_framework_fields(model, doc, "text")}

  rows = check()
  assert rows.pop("layer_types")["indices"] == list(range(2, 36))
  assert rows.pop("activation")["expected"] == "gelu"
  for field in verify._INACTIVE_EXPERT_FIELDS:
    assert rows.pop(field)["status"] == "mismatch"
  assert set(rows) == {
    "num_key_value_heads",
    "max_position_embeddings",
    "rope_theta",
    "intermediate_size",
  }
  for name, row in rows.items():
    assert row["status"] == "match" and row["source"].startswith("framework_model:")
    arch = item["architecture"]
    value = arch[name]
    arch[name] = value + 1
    assert check()[name]["status"] == "mismatch"
    arch[name] = None
    assert check()[name]["status"] == "unknown"
    arch[name] = value
  packed = model.get_submodule("h.1.self_attention.query_key_value")
  packed.register_parameter("weight", torch.nn.Parameter(torch.empty(64, 32, device="meta")))
  with pytest.raises(ValueError, match="KV"):
    check()
  doc["provenance"]["transformers_version"] = "0.0"
  with pytest.raises(ValueError, match="version"):
    check()


def test_framework_fields_exclude_inactive_rope(pair):
  import torch
  import transformers as tf

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  doc["components"][0]["model_type"] = "falcon"
  with torch.device("meta"):
    model = tf.FalconModel(
      tf.FalconConfig(
        hidden_size=32, num_attention_heads=4, num_hidden_layers=2, vocab_size=64, alibi=True
      )
    )
  rows = verify.compare_framework_fields(model, doc, "text")
  assert "rope_theta" not in {r["field"] for r in rows}


def test_framework_fields_verify_absent_shared_experts(pair):
  import torch
  import transformers as tf

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item["model_type"] = "qwen3_moe"
  item["layers"] = item["layers"][:2]
  with torch.device("meta"):
    model = tf.Qwen3MoeModel(
      tf.Qwen3MoeConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
      )
    )
  for name in ("num_shared_experts", "shared_intermediate_size"):
    item["architecture"][name] = 0
    doc["evidence"]["/components/0/architecture/" + name] = {
      "state": "known",
      "sources": [{"kind": "derived"}],
    }
  rows = verify.compare_framework_fields(model, doc, "text")
  assert {r["field"]: r["status"] for r in rows} == {
    "num_shared_experts": "match",
    "shared_intermediate_size": "match",
    "layer_types": "match",
  }
  model.get_submodule("layers.1.mlp").add_module("shared_expert", torch.nn.Identity())
  with pytest.raises(ValueError, match="shared"):
    verify.compare_framework_fields(model, doc, "text")


@pytest.mark.parametrize(
  "name,depth,hidden,width",
  [
    ("bert-large-uncased", 24, 1024, 4096),
    ("roberta-large-mnli", 24, 1024, 4096),
    ("bge-m3", 24, 1024, 4096),
    ("electra-base-discriminator", 12, 768, 3072),
    ("distilbert-base-uncased", 6, 768, 3072),
  ],
)
def test_dense_encoder_inventory(pair, name, depth, hidden, width):
  import torch
  import transformers as tf
  from test_upstream import public_config
  from transformers.models.auto.configuration_auto import CONFIG_MAPPING

  raw = public_config(name)
  family = raw["model_type"]
  cfg = CONFIG_MAPPING[family].from_dict(raw)
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item["model_type"] = family
  counts = item["parameters"]["breakdown"]
  counts["dense_ffn"] = depth * (2 * hidden * width + hidden + width)

  def statuses():
    rows = verify.compare_framework_fields(model, doc, "text")
    return [r["status"] for r in rows if r["field"] in verify._INACTIVE_EXPERT_FIELDS]

  assert statuses() == ["not_applicable"] * 5
  for role in ("dense_ffn", "router", "moe_shared", "moe_routed"):
    old = counts.pop(role)
    assert statuses() == ["unknown"] * 5
    counts[role] = old + 1
    assert statuses() == ["mismatch"] * 5
    counts[role] = old
  path = "/components/0/parameters/breakdown/dense_ffn"
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "config"}]}
  assert statuses() == ["unknown"] * 5
  doc["evidence"][path] = {"state": "conflict"}
  assert statuses() == ["conflict"] * 5
  del doc["evidence"][path]

  distil = family == "distilbert"
  layers = model.transformer.layer if distil else model.encoder.layer
  last = layers[-1]
  last.router = torch.nn.Identity()
  with pytest.raises(ValueError, match="expert branch"):
    statuses()
  del last.router
  down = "ffn.lin2" if distil else "output.dense"
  module = last.get_submodule(down)
  bias = module.bias
  model.extra_bias = bias
  with pytest.raises(ValueError, match="shared dense encoder"):
    statuses()
  del model.extra_bias
  module.out_features += 1
  with pytest.raises(ValueError, match="dense width"):
    statuses()
  module.out_features -= 1
  module.bias = None
  with pytest.raises(ValueError, match="dense projections"):
    statuses()
  module.bias = bias
  module.weight = layers[0].get_submodule(down).weight
  with pytest.raises(ValueError, match="shared dense"):
    statuses()


@pytest.mark.parametrize(
  "family,options,stack,down,width,bias",
  [
    ("bloom", {}, "h", "dense_4h_to_h", 128, True),
    ("falcon", {"ffn_hidden_size": 48}, "h", "dense_4h_to_h", 48, False),
    ("gpt_neox", {"intermediate_size": 48}, "layers", "dense_4h_to_h", 48, True),
    ("gpt_neo", {"attention_types": [[["global", "local"], 1]]}, "h", "c_proj", 128, True),
    ("gptj", {"n_inner": 48, "rotary_dim": 8}, "h", "fc_out", 48, True),
  ],
)
def test_dense_two_projection_ownership(pair, family, options, stack, down, width, bias):
  import torch
  import transformers as tf

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  cfg = tf.AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_hidden_layers=2,
    vocab_size=64,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)
  item = doc["components"][0]
  item["model_type"] = family
  counts = item["parameters"]["breakdown"]
  counts["dense_ffn"] = 2 * (2 * 32 * width + (32 + width if bias else 0))

  def statuses():
    return [
      r["status"]
      for r in verify.compare_framework_fields(model, doc, "text")
      if r["field"] in verify._INACTIVE_EXPERT_FIELDS
    ]

  assert statuses() == ["not_applicable"] * 5
  counts["dense_ffn"] -= 1
  assert statuses() == ["mismatch"] * 5
  del counts["dense_ffn"]
  assert statuses() == ["unknown"] * 5
  last = model.get_submodule(f"{stack}.1.mlp")
  last.add_module(down, model.get_submodule(f"{stack}.0.mlp.{down}"))
  with pytest.raises(ValueError, match="shared dense"):
    statuses()


@pytest.mark.parametrize(
  "family,options,layer,attention",
  [
    ("gpt2", {"n_inner": 48}, "h", "attn"),
    ("gptj", {"n_inner": 48, "rotary_dim": 8}, "h", "attn"),
    ("gpt_neox", {"intermediate_size": 48}, "layers", "attention"),
    ("opt", {"ffn_dim": 48}, "decoder.layers", "self_attn"),
    ("opt", {"ffn_dim": 48, "enable_bias": False}, "decoder.layers", "self_attn"),
  ],
)
def test_legacy_decoder_framework_fields(pair, family, options, layer, attention):
  import torch
  import transformers as tf

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item["model_type"] = family
  item["layers"] = item["layers"][:2]
  bias = options.get("enable_bias", True)
  counts = item["parameters"]["breakdown"]
  counts["dense_ffn"] = 2 * (2 * 32 * 48 + (32 + 48 if bias else 0))
  config = tf.AutoConfig.for_model(
    family,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    vocab_size=64,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  with torch.device("meta"):
    model = tf.AutoModel.from_config(config)

  def check():
    return {r["field"]: r["status"] for r in verify.compare_framework_fields(model, doc, "text")}

  rows = check()
  assert rows.get("layer_types") == "match"
  assert all(rows[field] == "not_applicable" for field in verify._INACTIVE_EXPERT_FIELDS)
  last = model.get_submodule(f"{layer}.1.{attention}")
  for field, bad in (("layer_idx", 0), ("is_causal", False)):
    before = getattr(last, field)
    setattr(last, field, bad)
    with pytest.raises(ValueError, match="layer 1"):
      check()
    setattr(last, field, before)
  if family == "gpt2":
    up = model.get_submodule("h.1.mlp.c_fc")
    assert tuple(up.weight.shape) == (32, 48)
    up.register_parameter("weight", torch.nn.Parameter(up.weight.T))
    with pytest.raises(ValueError, match="dense"):
      check()
  if family == "opt":
    model.get_submodule("decoder.layers.1").add_module(
      "fc1", model.get_submodule("decoder.layers.0.fc1")
    )
    with pytest.raises(ValueError, match="shared dense"):
      check()


@pytest.mark.parametrize("family", ["bart", "t5", "t5-gated"])
@pytest.mark.parametrize("component", ["text_encoder", "decoder"])
def test_seq2seq_framework_fields(pair, family, component):
  import torch
  import transformers as tf

  decoder = component == "decoder"
  depth = 3 if decoder else 2
  bart = family == "bart"
  width = 72 if bart and decoder else 48
  if bart:
    cfg = tf.BartConfig(
      d_model=32,
      encoder_layers=2,
      decoder_layers=3,
      encoder_attention_heads=4,
      decoder_attention_heads=4,
      encoder_ffn_dim=48,
      decoder_ffn_dim=72,
      vocab_size=64,
    )
    per_layer = 2 * 32 * width + 32 + width
  else:
    gated = family == "t5-gated"
    cfg = tf.T5Config(
      d_model=32,
      d_ff=width,
      d_kv=8,
      num_heads=4,
      num_layers=2,
      num_decoder_layers=3,
      feed_forward_proj="gated-gelu" if gated else "relu",
      vocab_size=64,
    )
    per_layer = (3 if gated else 2) * 32 * width
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item.update(id=component, model_type=cfg.model_type, layers=item["layers"][:depth])
  if not bart:
    item["layers"][0]["type"] = "relative_bias_attention"
  item["parameters"]["breakdown"]["dense_ffn"] = depth * per_layer

  def check():
    return {r["field"]: r for r in verify.compare_framework_fields(model, doc, component)}

  rows = check()
  assert rows["layer_types"]["status"] == "match"
  assert all(rows[field]["status"] == "not_applicable" for field in verify._INACTIVE_EXPERT_FIELDS)
  item["layers"][-1]["type"] = "sliding_attention"
  assert check()["layer_types"]["indices"] == [depth - 1]
  item["layers"][-1]["type"] = "full_attention"
  tower = model.decoder if decoder else model.encoder
  layers = tower.layers if bart else tower.block
  final = layers[-1]
  attn = final.self_attn if bart else final.layer[0].SelfAttention
  attn.is_causal = not decoder
  with pytest.raises(ValueError, match="attention"):
    check()
  attn.is_causal = decoder
  if decoder:
    cross = final.encoder_attn if bart else final.layer[1].EncDecAttention
    cross.is_causal = True
    with pytest.raises(ValueError, match="attention"):
      check()
    cross.is_causal = False
  if not bart:
    first = layers[0].layer[0].SelfAttention
    bias = first.relative_attention_bias
    del first.relative_attention_bias
    with pytest.raises(ValueError, match="bias"):
      check()
    first.relative_attention_bias = bias
    other = model.encoder if decoder else model.decoder
    proj = final.layer[-1].DenseReluDense
    original = proj.wo
    proj.wo = other.block[0].layer[-1].DenseReluDense.wo
    with pytest.raises(ValueError, match="shared"):
      check()
    proj.wo = original
    del final.layer[-1].DenseReluDense.wo
  else:
    del final.fc2
  with pytest.raises(ValueError, match="dense"):
    check()


_RECURRENT_INACTIVE = (
  "num_attention_heads",
  "num_key_value_heads",
  "head_dim",
  "rope_theta",
  "num_experts",
  "num_experts_per_tok",
  "moe_intermediate_size",
  "num_shared_experts",
  "shared_intermediate_size",
)


def recurrent_pair(pair, cfg, ssm, ffn, norm):
  import torch
  import transformers as tf

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item.update(model_type=cfg.model_type, layers=item["layers"][: cfg.num_hidden_layers])
  for layer in item["layers"]:
    layer["type"] = "linear_attention"
  item["architecture"].update(dict.fromkeys(_RECURRENT_INACTIVE))
  item["parameters"]["breakdown"].update(attention_or_ssm=ssm, dense_ffn=ffn, norm=norm)
  with torch.device("meta"):
    return tf.AutoModel.from_config(cfg), doc


def check_recurrent_evidence(model, doc):
  from evidence_mutations import measure_framework

  def check():
    rows = {r["field"]: r for r in verify.compare_framework_fields(model, doc, "text")}
    assert rows.pop("layer_types")["status"] == "match"
    if model.config.model_type == "rwkv":
      assert rows.pop("activation")["expected"] == "relu2"
    assert rows.keys() == set(_RECURRENT_INACTIVE)
    return {k: r["status"] for k, r in rows.items()}

  assert check() == dict.fromkeys(_RECURRENT_INACTIVE, "not_applicable")
  assert set(measure_framework(model.config.to_dict(), doc, 0, list(_RECURRENT_INACTIVE))) == {
    (field, case, status)
    for field in _RECURRENT_INACTIVE
    for case, status in (
      ("unchanged", "not_applicable"),
      ("changed", "mismatch"),
      ("absent", "unknown"),
    )
  }
  counts = doc["components"][0]["parameters"]["breakdown"]
  for key in ("attention_or_ssm", "dense_ffn", "norm", "router", "moe_routed", "moe_shared"):
    value = counts.pop(key)
    assert check() == dict.fromkeys(_RECURRENT_INACTIVE, "unknown")
    counts[key] = value + 1
    assert check() == dict.fromkeys(_RECURRENT_INACTIVE, "mismatch")
    counts[key] = value
  path = "/components/0/parameters/breakdown/attention_or_ssm"
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "config"}]}
  assert check() == dict.fromkeys(_RECURRENT_INACTIVE, "unknown")
  doc["evidence"][path] = {"state": "conflict"}
  assert check() == dict.fromkeys(_RECURRENT_INACTIVE, "conflict")
  del doc["evidence"][path]
  doc["evidence"]["/components/0/architecture/head_dim"] = {"state": "conflict"}
  assert check()["head_dim"] == "conflict"


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("bias", [True, False])
def test_mamba_framework_inventory(pair, family, bias):
  from transformers import AutoConfig

  cfg = AutoConfig.for_model(
    family,
    vocab_size=64,
    hidden_size=32,
    num_hidden_layers=3,
    state_size=8,
    conv_kernel=5,
    time_step_rank=3,
    expand=2,
    use_bias=bias,
    use_conv_bias=not bias,
  )
  # Per channel: three hidden widths, two ranks, three states, convolution, D and dt bias.
  ssm = 64 * (3 * 32 + 2 * 3 + 3 * 8 + 5 + 2) + (160 if bias else 64)
  check_recurrent_evidence(*recurrent_pair(pair, cfg, 3 * ssm, 0, 4 * 32))


@pytest.mark.parametrize(
  "fault",
  ["index", "alias", "state", "rank", "groups", "bias", "router", "rotary", "norm", "buffer"],
)
def test_mamba_framework_bad_owner(pair, fault):
  import torch
  from transformers import FalconMambaConfig

  cfg = FalconMambaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=3)
  model, doc = recurrent_pair(pair, cfg, 1, 0, 128)
  mixer = model.layers[-1].mixer
  with torch.device("meta"):
    if fault == "index":
      mixer.layer_idx = 0
    elif fault == "alias":
      mixer.dt_proj = model.layers[0].mixer.dt_proj
    elif fault == "state":
      mixer.A_log = torch.nn.Parameter(mixer.A_log.T)
    elif fault == "rank":
      mixer.time_step_rank += 1
    elif fault == "groups":
      mixer.conv1d.groups = 1
    elif fault == "bias":
      mixer.dt_proj.bias = None
    elif fault == "router":
      model.layers[1].router = torch.nn.Identity()
    elif fault == "rotary":
      model.rotary_emb = torch.nn.Identity()
    elif fault == "norm":
      model.norm_f.weight = model.layers[1].norm.weight
    else:
      mixer.dt_layernorm.weight = torch.empty(8)
  with pytest.raises(ValueError, match="recurrent|Mamba"):
    verify.compare_framework_fields(model, doc, "text")


def test_falcon_mamba_framework_explicit_width(pair):
  from transformers import FalconMambaConfig

  # The release has an explicit width of 2h alongside expand=16.
  raw = {"vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 3, "expand": 16}
  for width in (64, 512):
    cfg = FalconMambaConfig.from_dict({**raw, "intermediate_size": width} if width == 64 else raw)
    ssm = 3 * width * (3 * 32 + 2 * 2 + 3 * 16 + 4 + 3)
    model, doc = recurrent_pair(pair, cfg, ssm, 0, 128)
    assert model.layers[-1].mixer.in_proj.weight.shape == (2 * width, 32)
    rows = verify.compare_framework_fields(model, doc, "text")
    assert sum(r["status"] == "not_applicable" for r in rows) == 9
    cfg.intermediate_size += 1
    with pytest.raises(ValueError, match="Mamba"):
      verify.compare_framework_fields(model, doc, "text")


@pytest.mark.parametrize("width,ffn", [(32, 128), (24, 48)])
def test_rwkv_framework_inventory(pair, width, ffn):
  from transformers import RwkvConfig

  cfg = RwkvConfig(
    hidden_size=32,
    vocab_size=64,
    num_hidden_layers=3,
    attention_hidden_size=width,
    intermediate_size=ffn,
  )
  model, doc = recurrent_pair(
    pair,
    cfg,
    3 * (4 * 32 * width + 2 * width + 3 * 32),
    3 * (2 * 32 * ffn + 32 * 32 + 2 * 32),
    16 * 32,
  )
  doc["components"][0]["layers"][0]["type"] = "linear_attention_layer0"
  check_recurrent_evidence(model, doc)


@pytest.mark.parametrize(
  "fault",
  [
    "index",
    "time",
    "shift",
    "shared",
    "norm",
    "extra",
    "width",
    "projection",
    "depth",
  ],
)
def test_rwkv_framework_bad_owner(pair, fault):
  import torch
  from transformers import RwkvConfig

  cfg = RwkvConfig(hidden_size=32, vocab_size=64, num_hidden_layers=3, intermediate_size=48)
  model, doc = recurrent_pair(pair, cfg, 1, 1, 512)
  last = model.blocks[-1]
  with torch.device("meta"):
    if fault == "index":
      last.attention.layer_id = 0
    elif fault == "time":
      last.attention.time_first = torch.nn.Parameter(torch.empty(1, 32))
    elif fault == "shift":
      last.feed_forward.time_shift = torch.nn.ZeroPad2d((0, 0, -1, 1))
    elif fault == "shared":
      last.feed_forward.receptance = last.attention.receptance
    elif fault == "norm":
      del model.blocks[0].pre_ln
    elif fault == "extra":
      last.router = torch.nn.Identity()
    elif fault == "width":
      last.attention.attention_hidden_size += 1
    elif fault == "projection":
      last.feed_forward.key.weight = torch.nn.Parameter(last.feed_forward.key.weight.T)
    else:
      del model.blocks[-1]
  with pytest.raises(ValueError, match="recurrent|RWKV"):
    verify.compare_framework_fields(model, doc, "text")


def zamba_framework_pair(pair):
  import torch
  import transformers as tf
  from test_generative_cohort import zamba_config

  cfg = zamba_config()
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)
  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item.update(model_type="zamba", layers=item["layers"][:6])
  for row, kind in zip(item["layers"], cfg.layer_types, strict=True):
    row["type"] = kind
  item["parameters"]["breakdown"]["dense_ffn"] = 3 * 64 * 128
  item["parameters"]["aliases"] = [
    [f"model.layers.{i}.shared_transf.{name}" for i in (5, 2)]
    for name, _ in model.layers[2].shared_transf.named_parameters()
  ]
  return model, doc


def test_zamba_framework_shared_inventory(pair):
  from evidence_mutations import measure_framework

  model, doc = zamba_framework_pair(pair)
  params = doc["components"][0]["parameters"]
  fields: list[str] = list(verify._INACTIVE_EXPERT_FIELDS)

  def check(status):
    rows = verify.compare_framework_fields(model, doc, "text")
    assert {r["field"]: r["status"] for r in rows} == dict.fromkeys(fields, status)

  check("not_applicable")
  assert list(measure_framework(model.config.to_dict(), doc, 0, fields)) == [
    (field, case, status)
    for field in fields
    for case, status in (
      ("unchanged", "not_applicable"),
      ("changed", "mismatch"),
      ("absent", "unknown"),
    )
  ]
  counts = params["breakdown"]
  counts["dense_ffn"] *= 2
  check("mismatch")
  counts["dense_ffn"] //= 2
  groups = params["aliases"]
  groups.append(["model.embed_tokens.weight", "lm_head.weight"])
  check("not_applicable")
  path = "/components/0/parameters/aliases"
  doc["evidence"][path] = {"state": "conflict"}
  check("conflict")
  del doc["evidence"][path]
  for group in groups[:-1]:
    alias = group.pop()
    check("mismatch")
    group.append(alias)
  del params["aliases"]
  check("unknown")


@pytest.mark.parametrize(
  "fault", ["untie", "alias", "width", "bridge", "extra", "router", "index", "schedule", "missing"]
)
def test_zamba_framework_bad_owner(pair, fault):
  import torch

  model, doc = zamba_framework_pair(pair)
  first, last = model.layers[2], model.layers[5]
  mlp = last.shared_transf.feed_forward
  with torch.device("meta"):
    if fault == "untie":
      mlp.gate_proj.weight = torch.nn.Parameter(mlp.gate_proj.weight.clone())
    elif fault == "alias":
      for layer in (first, last):
        layer.shared_transf.feed_forward.up_proj.weight = mlp.gate_proj.weight
    elif fault == "width":
      model.config.intermediate_size += 1
    elif fault == "bridge":
      last.linear.weight = first.linear.weight
    elif fault == "extra":
      model.layers[1].feed_forward = torch.nn.Linear(64, 128)
    elif fault == "router":
      mlp.router = torch.nn.Identity()
    elif fault == "index":
      last.mamba_decoder.layer_idx = 2
    elif fault == "schedule":
      model.config.layer_types[1] = "hybrid"
    else:
      del mlp.down_proj
  with pytest.raises(ValueError, match="Zamba"):
    verify.compare_framework_fields(model, doc, "text")


def test_dense_framework_fields_require_positive_ffn_evidence(pair):
  import torch
  import transformers as tf
  from evidence_mutations import measure_framework

  cfg, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  with torch.device("meta"):
    model = tf.Qwen3Model(tf.Qwen3Config.from_dict(cfg))
  item = doc["components"][0]
  counts = item["parameters"]["breakdown"]
  expert_fields = [
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
    "num_shared_experts",
    "shared_intermediate_size",
  ]

  def check():
    rows = {r["field"]: r["status"] for r in verify.compare_framework_fields(model, doc, "text")}
    assert rows.pop("layer_types") == "match"
    return rows

  assert check() == dict.fromkeys(expert_fields, "not_applicable")
  assert set(measure_framework(cfg, doc, 0, expert_fields)) == {
    (field, case, status)
    for field in expert_fields
    for case, status in (
      ("unchanged", "not_applicable"),
      ("changed", "mismatch"),
      ("absent", "unknown"),
    )
  }
  for key in ("dense_ffn", "router", "moe_routed", "moe_shared"):
    value = counts.pop(key)
    assert check() == dict.fromkeys(expert_fields, "unknown")
    counts[key] = value + 1
    assert check() == dict.fromkeys(expert_fields, "mismatch")
    counts[key] = value
  pointer = "/components/0/parameters/breakdown/router"
  doc["evidence"][pointer] = {"state": "known", "sources": [{"kind": "config"}]}
  assert check() == dict.fromkeys(expert_fields, "unknown")
  doc["evidence"][pointer] = {"state": "conflict"}
  assert check() == dict.fromkeys(expert_fields, "conflict")
  del doc["evidence"][pointer]
  doc["evidence"]["/components/0/architecture/num_experts"] = {"state": "conflict"}
  assert check()["num_experts"] == "conflict"


@pytest.mark.parametrize(
  "fault", ["last_projection", "alias", "shared", "router", "depth", "extra"]
)
def test_dense_framework_rejects_incomplete_or_routed_blocks(pair, fault):
  import torch
  import transformers as tf

  cfg, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  with torch.device("meta"):
    model = tf.Qwen3Model(tf.Qwen3Config.from_dict(cfg))
    last = model.get_submodule(f"layers.{cfg['num_hidden_layers'] - 1}")
    mlp = last.get_submodule("mlp")
    if fault == "last_projection":
      mlp.add_module("up_proj", torch.nn.Linear(cfg["hidden_size"], cfg["intermediate_size"] + 1))
    elif fault == "alias":
      mlp.add_module("gate_proj", model.get_submodule("layers.0.mlp.gate_proj"))
    elif fault == "shared":
      mlp.add_module("shared_expert", torch.nn.Identity())
    elif fault == "router":
      last.add_module("router", torch.nn.Linear(cfg["hidden_size"], 4))
    elif fault == "extra":
      mlp.get_submodule("up_proj").register_parameter("extra", torch.nn.Parameter(torch.empty(2)))
    else:
      del model.layers[-1]
  with pytest.raises(ValueError, match="dense"):
    verify.compare_framework_fields(model, doc, "text")


def test_unknown_conflict_and_missing_component(pair):
  config, doc = pair
  del config["rms_norm_eps"]
  assert fields(pair)["norm_eps"]["status"] == "unknown"
  entry = doc["evidence"]["/components/0/architecture/activation"]
  entry["state"] = "conflict"
  assert fields(pair)["activation"]["status"] == "conflict"
  with pytest.raises(ValueError, match="component"):
    fields(pair, "audio")


def test_config_comparison_inherits_evidence_only_for_present_values(pair):
  cfg, doc = pair
  entries = doc["evidence"]
  arch = doc["components"][0]["architecture"]
  path = "/components/0/architecture"
  entries[path] = entries.pop(path + "/hidden_size")
  assert fields(pair)["hidden_size"]["status"] == "match"
  del entries[path]
  entries["/components"] = entries.pop("/components/0")
  arch["hidden_size"] += 1
  assert fields(pair)["hidden_size"]["status"] == "mismatch"
  del arch["hidden_size"]
  row = fields(pair)["hidden_size"]
  assert row["status"] == "unknown" and row["reason"] == "missing_observation"
  assert row["expected"] == cfg["hidden_size"] and row["observed"] is None


@pytest.mark.parametrize("state", ["unknown", "unsupported", "not_applicable", "conflict"])
def test_specific_width_state_overrides_inherited_source(pair, state):
  cfg, doc = pair
  path = "/components/0/architecture/hidden_size"
  entry = {"state": state, "reason": "width_unresolved"}
  if state == "conflict":
    entry["sources"] = [
      {"kind": "config", "locator": "hidden_size", "value": 4096},
      {"kind": "graph", "locator": "model.hidden_size", "value": 2048},
    ]
  doc["components"][0]["architecture"]["hidden_size"] = None
  doc["evidence"][path] = entry
  row = fields(pair)["hidden_size"]
  assert row["status"] == state and row["reason"] == "width_unresolved"
  result = verify.verify_sources(json.dumps(cfg).encode(), doc, "text")
  assert verify.evaluate(result)["passed"] == (state != "conflict")
  assert "field:hidden_size" in verify.evaluate(result, strict=True)["failures"]


@pytest.mark.parametrize("name,count", [("mamba-130m-hf", 9), ("qwen3-8b", 5)])
def test_framework_missing_architecture_preserves_schedule(pair, name, count):
  import torch
  import transformers as tf
  from test_upstream import public_config
  from transformers.models.auto.configuration_auto import CONFIG_MAPPING

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  cfg = public_config(name)
  with torch.device("meta"):
    model = tf.AutoModel.from_config(CONFIG_MAPPING[cfg["model_type"]].from_dict(cfg))
  item = doc["components"][0]
  if name == "mamba-130m-hf":
    item.update(model_type="mamba", layers=item["layers"][:24])
    for layer in item["layers"]:
      layer["type"] = "linear_attention"
    item["parameters"]["breakdown"].update(attention_or_ssm=90_501_120, dense_ffn=0, norm=19_200)
  del item["architecture"]
  doc["evidence"] = {
    k: v for k, v in doc["evidence"].items() if not k.startswith("/components/0/architecture")
  }
  rows = {r["field"]: r for r in verify.compare_framework_fields(model, doc, "text")}
  assert rows.pop("layer_types")["status"] == "match"
  assert len(rows) == count
  assert all(r["status"] == "unknown" and r["observed"] is None for r in rows.values())


def test_missing_architecture_preserves_independent_declarations(pair):
  cfg, doc = pair
  del doc["components"][0]["architecture"]
  for path in list(doc["evidence"]):
    if path.startswith("/components/0/architecture/"):
      del doc["evidence"][path]
  rows = fields(pair)
  assert rows["model_type"]["status"] == "match"
  for field in ("hidden_size", "num_hidden_layers", "rope_theta"):
    assert rows[field]["status"] == "unknown" and rows[field]["observed"] is None
    assert rows[field]["expected"] == cfg[field]
  result = verify.verify_sources(json.dumps(cfg).encode(), doc, "text")
  assert verify.evaluate(result)["passed"]
  assert verify.evaluate(result, strict=True)["failures"] == [
    "field:hidden_size",
    "field:num_hidden_layers",
  ]
  cfg["rope_parameters"] = {"factor": 2}
  scaling = fields(pair)["rope_scaling"]
  assert scaling["status"] == "unknown" and scaling["observed"] is None


def test_empty_projected_rope_group_cannot_certify_a_setting(pair):
  cfg, doc = pair
  cfg["rope_parameters"] = {"full_attention": {"future_setting": 1}}
  doc["components"][0]["architecture"]["rope_scaling"] = {"factor": 2}
  del doc["evidence"]["/components/0/architecture/rope_scaling"]
  assert fields(pair)["rope_scaling"]["status"] == "unknown"
  cfg["rope_parameters"]["factor"] = 2
  row = fields(pair)["rope_scaling"]
  assert row["status"] == "match" and row["expected"] == {"factor": 2}


def test_component_scopes_and_alias_conflicts(pair):
  cfg, doc = pair
  text: dict = dict(cfg, hidden_size=4096)
  nested = {
    "model_type": "composite",
    "hidden_size": 1,
    "thinker_config": {"text_config": text, "vision_config": {"hidden_size": 5}},
  }
  result = fields((nested, doc))
  assert result["hidden_size"]["source"] == "/thinker_config/text_config/hidden_size"
  assert result["model_type"]["status"] == result["architectures"]["status"] == "match"
  text["n_embd"] = 20
  assert fields((nested, doc))["hidden_size"]["status"] == "match"
  text["model_type"] = "gpt2"
  assert fields((nested, doc))["hidden_size"]["status"] == "conflict"
  del text["hidden_size"]
  assert fields((nested, doc))["hidden_size"]["status"] == "mismatch"
  doc["components"][0]["id"] = "vision"
  vision = fields((nested, doc), "vision")
  assert vision["hidden_size"]["expected"] == 5
  assert vision["vocab_size"]["status"] == "unknown"


@pytest.mark.parametrize("declared", [None, 128])
def test_zamba_head_width_uses_the_official_projection(pair, declared):
  import torch
  from transformers import ZambaConfig
  from transformers.models.zamba.modeling_zamba import ZambaAttention

  _, doc = pair
  raw: dict = {"model_type": "zamba", "hidden_size": 3712, "num_attention_heads": 16}
  if declared is not None:
    raw["attention_head_dim"] = declared
  with torch.device("meta"):
    projection = ZambaAttention(ZambaConfig(**raw), 0).q_proj
  expected = projection.out_features // 16
  assert expected == (declared or 464)
  architecture = doc["components"][0]["architecture"]
  architecture["head_dim"] = expected
  row = fields((raw, doc))["head_dim"]
  assert row["status"] == "match"
  assert row["source"] == (
    "/attention_head_dim" if declared else "derived:2*hidden_size/num_attention_heads"
  )
  architecture["head_dim"] = 232
  assert fields((raw, doc))["head_dim"]["status"] == "mismatch"
  if declared:
    raw["head_dim"] = 232
    assert fields((raw, doc))["head_dim"]["status"] == "conflict"


@pytest.mark.parametrize("family", ["bert", "qwen3"])
def test_foreign_dimension_names_cannot_change_declarations(pair, family):
  _, doc = pair
  raw = {"model_type": family, "hidden_size": 4096, "num_attention_heads": 32}
  baseline = fields((raw, doc))
  assert baseline["head_dim"]["expected"] == 128
  extra = {
    "n_embd": 96,
    "n_embed": 12,
    "dim": 4,
    "n_head": 16,
    "n_layer": 2,
    "depth": 4,
    "num_kv_heads": 3,
    "d_kv": 16,
    "n_inner": 8,
    "d_ff": 16,
    "n_positions": 256,
  }
  assert fields(({**raw, **extra}, doc)) == baseline
  missing = fields(({"model_type": family, **extra}, doc))
  for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "head_dim"):
    assert missing[key]["status"] == "unknown" and missing[key]["source"] is None


@pytest.mark.parametrize(
  "family,key", [("gpt2", "n_embd"), ("bloom", "n_embed"), ("distilbert", "dim"), ("t5", "d_model")]
)
def test_real_width_aliases_control_derivations(pair, family, key):
  _, doc = pair
  raw = {
    "model_type": family,
    key: 4096,
    "num_attention_heads": 32,
    "n_embed" if family != "bloom" else "dim": 7,
  }
  result = fields((raw, doc))
  assert result["hidden_size"]["source"] == f"/{key}"
  assert result["hidden_size"]["status"] == "match"
  # T5 defaults d_kv to 64 independently of d_model and num_heads.
  assert result["head_dim"]["status"] == ("unknown" if family == "t5" else "match")
  raw["hidden_size"] = 512
  result = fields((raw, doc))
  assert result["hidden_size"]["status"] == "conflict"
  assert result["hidden_size"]["declarations"] == {"hidden_size": 512, key: 4096}
  assert result["head_dim"]["status"] == "unknown"


@pytest.mark.parametrize("family,component", [("qwen2_5_vl", "vision"), ("qwen2_audio", "text")])
def test_class_metadata_resolves_aliases_of_untyped_child(pair, family, component):
  _, doc = pair
  doc["components"][0]["id"] = component
  child = {"hidden_size": 4096, "n_embd": 7, "depth": 6, "num_heads": 32}
  raw = {"model_type": family, f"{component}_config": child}
  result = fields((raw, doc), component)
  assert result["hidden_size"]["status"] == "match"
  assert result["num_hidden_layers"]["source"] == (
    "/vision_config/depth" if component == "vision" else None
  )
  assert result["num_attention_heads"]["source"] == (
    "/vision_config/num_heads" if component == "vision" else None
  )


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
def test_t5_projection_declarations_are_scoped(pair, family):
  _, doc = pair
  item = doc["components"][0]
  item["id"] = "text_encoder"
  item["architecture"].update(activation="gelu_new", intermediate_size=128, head_dim=12)
  raw = {
    "model_type": family,
    "d_model": 64,
    "num_heads": 4,
    "d_kv": 12,
    "d_ff": 128,
    "hidden_act": "relu",
    "intermediate_size": 99,
    "feed_forward_proj": "gated-gelu",
  }

  def read():
    return fields(({"text_encoder": raw}, doc), "text_encoder")

  rows = read()
  for field, key in [
    ("activation", "feed_forward_proj"),
    ("head_dim", "d_kv"),
    ("intermediate_size", "d_ff"),
  ]:
    assert rows[field]["status"] == "match"
    assert rows[field]["source"] == f"/text_encoder/{key}"
  assert rows["activation"]["declared"] == "gated-gelu"
  raw["dense_act_fn"] = "gelu_new"
  assert read()["activation"]["status"] == "match"
  raw["dense_act_fn"] = "relu"
  assert read()["activation"]["status"] == "conflict"
  del raw["dense_act_fn"]
  for proj, expected in [("gated-silu", "silu"), ("relu", "relu"), ("gelu", "gelu")]:
    raw["feed_forward_proj"] = proj
    assert read()["activation"]["expected"] == expected
  for invalid in ("gated-", "bad-relu", "gated-x-y", False):
    raw["feed_forward_proj"] = invalid
    with pytest.raises(ValueError, match="feed_forward_proj"):
      read()
  for key in ("feed_forward_proj", "d_kv", "d_ff"):
    del raw[key]
  rows = read()
  for field in ("activation", "intermediate_size", "head_dim"):
    assert rows[field]["status"] == "unknown" and rows[field]["source"] is None


def test_longt5_legacy_position_limit(pair):
  _, doc = pair
  for family in ("t5", "longt5", "bert"):
    row = fields(({"model_type": family, "n_positions": 4096}, doc))["max_position_embeddings"]
    assert row["expected"] == (None if family == "bert" else 4096)


def test_distilbert_null_ffn_is_not_an_omitted_declaration(pair):
  with pytest.raises(ValueError, match="hidden_dim"):
    fields(({"model_type": "distilbert", "hidden_dim": None}, pair[1]))


@pytest.mark.parametrize(
  "family,key,options",
  [
    ("bloom", None, {}),
    ("gptj", "n_inner", {"rotary_dim": 8}),
    ("gpt_neo", "intermediate_size", {"attention_types": [[["global", "local"], 1]]}),
    ("falcon", "ffn_hidden_size", {}),
  ],
)
def test_effective_ffn_width_uses_the_consumed_key(pair, family, key, options):
  import torch
  import transformers as tf

  from llm_dag_tracer.meta_loader import build_model_metadata, load_config

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  item = doc["components"][0]
  item["model_type"] = family
  raw: dict = dict(
    model_type=family,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    vocab_size=128,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  raw["ffn_dim"] = 99
  if key != "intermediate_size":
    raw["intermediate_size"] = 77
  for inner in (None, 48) if key else (None,):
    if key:
      raw[key] = inner
    cfg, _ = load_config(raw)
    metadata = build_model_metadata("tiny", cfg, "text", torch.float32, raw_config=raw)
    with torch.device("meta"):
      model = tf.AutoModel.from_config(cfg)
    width = inner or 128
    assert metadata.intermediate_size == width
    tag = f"declared:{key}" if inner else ("default" if family == "falcon" else "derived")
    assert metadata.config_sources["intermediate_size"] == tag
    item["architecture"]["intermediate_size"] = width
    row = fields((raw, doc))["intermediate_size"]
    assert row["expected"] == inner
    assert row["source"] == (f"/{key}" if inner else None)

    def status(model=model):
      rows = verify.compare_framework_fields(model, doc, "text")
      return next(r["status"] for r in rows if r["field"] == "intermediate_size")

    assert status() == "match"
    item["architecture"]["intermediate_size"] = width + 1
    assert status() == "mismatch"
    item["architecture"]["intermediate_size"] = None
    assert status() == "unknown"
    projection = verify._DENSE_PROJECTIONS[family][-1]
    model.h[-1].mlp.get_submodule(projection).in_features += 1
    with pytest.raises(ValueError, match="wrong dense width"):
      status()
  if key:
    with pytest.raises(ValueError, match=key):
      load_config({**raw, key: 0})


def test_qwen4_dense_width_requires_all_sparse_blocks(pair):
  import torch
  import transformers as tf
  from test_upstream import public_config

  _, doc = pair
  doc["provenance"]["transformers_version"] = tf.__version__
  cfg = tf.Qwen4MoeConfig.from_dict(public_config("qwen4-35b-a3b")).text_config
  assert isinstance(cfg, tf.Qwen4MoeTextConfig)
  with torch.device("meta"):
    model = tf.AutoModel.from_config(cfg)
  item = doc["components"][0]
  item["model_type"] = cfg.model_type
  item["architecture"]["intermediate_size"] = None
  counts = item["parameters"]["breakdown"]
  counts.update(dense_ffn=0, moe_routed=32_212_254_720, moe_shared=125_911_040, router=20_971_520)

  def status():
    rows = verify.compare_framework_fields(model, doc, "text")
    return next(r["status"] for r in rows if r["field"] == "intermediate_size")

  assert status() == "not_applicable"
  item["architecture"]["intermediate_size"] = 512
  assert status() == "mismatch"
  item["architecture"]["intermediate_size"] = None
  for key in ("dense_ffn", "moe_routed", "moe_shared", "router"):
    total = counts.pop(key)
    assert status() == "unknown"
    counts[key] = total + 1
    assert status() == "mismatch"
    counts[key] = total
    path = f"/components/0/parameters/breakdown/{key}"
    doc["evidence"][path] = {"state": "conflict"}
    assert status() == "conflict"
    del doc["evidence"][path]
  assert status() == "not_applicable"
  model.layers[-1].mlp.shared_expert = model.layers[0].mlp.shared_expert
  with pytest.raises(ValueError, match="Qwen4"):
    status()


def test_gpt2_ffn_uses_n_inner_even_with_an_unrelated_intermediate_size(pair):
  _, doc = pair
  raw = {"model_type": "gpt2", "n_embd": 64, "intermediate_size": 8}
  assert fields((raw, doc))["intermediate_size"]["expected"] == 256
  raw["n_inner"] = 128
  assert fields((raw, doc))["intermediate_size"]["source"] == "/n_inner"


@pytest.mark.parametrize("key", ["text_config", "language_config", "llm_config"])
@pytest.mark.parametrize("wrapper", ["thinker_config", "vlm_config"])
def test_text_scope_follows_loader_lookup_order(pair, key, wrapper):
  text, doc = pair
  parent = {
    "hidden_size": 77,
    wrapper: {key: text, "vision_config": {"hidden_size": 21}},
  }
  width = fields((parent, doc))["hidden_size"]
  assert width["status"] == "match"
  assert width["source"] == f"/{wrapper}/{key}/hidden_size"
  parent[key] = {"hidden_size": 123}
  width = fields((parent, doc))["hidden_size"]
  assert width["expected"] == 123
  assert width["source"] == f"/{key}/hidden_size"
  parent[wrapper]["text_config"] = text
  if key != "text_config":
    assert fields((parent, doc))["hidden_size"]["source"] == f"/{wrapper}/text_config/hidden_size"


@pytest.mark.parametrize("component,depth,limit", [("text_encoder", 4, 1500), ("decoder", 36, 448)])
def test_asymmetric_stacks(pair, component, depth, limit):
  _, doc = pair
  doc["components"][0]["id"] = component
  cfg = {
    "d_model": 4096,
    "encoder_layers": 4,
    "decoder_layers": 36,
    "num_hidden_layers": 4,
    "max_source_positions": 1500,
    "max_target_positions": 448,
  }
  result = fields((cfg, doc), component)
  assert result["num_hidden_layers"]["expected"] == depth
  assert result["max_position_embeddings"]["expected"] == limit
  assert result["hidden_size"]["status"] == "match"


@pytest.mark.parametrize("component", ["audio", "audio_encoder", "encoder"])
def test_audio_stack_uses_local_declarations_and_paths(pair, component):
  _, doc = pair
  item = doc["components"][0]
  item["id"] = component
  item["architecture"].update(
    hidden_size=64,
    num_hidden_layers=3,
    num_attention_heads=4,
    head_dim=16,
    intermediate_size=92,
    max_position_embeddings=40,
  )
  audio = {
    "model_type": "qwen2_audio_encoder",
    "d_model": 64,
    "encoder_layers": 3,
    "encoder_attention_heads": 4,
    "encoder_ffn_dim": 92,
    "max_source_positions": 40,
  }
  cfg = {
    "encoder_layers": 7,
    "audio_encoder": {"d_model": 120},
    "thinker_config": {"audio_config": audio, "text_config": {"hidden_size": 42}},
  }
  rows = fields((cfg, doc), component)
  for name, key in [
    ("hidden_size", "d_model"),
    ("num_hidden_layers", "encoder_layers"),
    ("num_attention_heads", "encoder_attention_heads"),
    ("intermediate_size", "encoder_ffn_dim"),
    ("max_position_embeddings", "max_source_positions"),
  ]:
    assert rows[name]["status"] == "match"
    assert rows[name]["source"] == f"/thinker_config/audio_config/{key}"
  assert rows["head_dim"]["status"] == "match"
  assert rows["num_key_value_heads"]["status"] == "unknown"
  item["architecture"]["intermediate_size"] += 1
  changed = fields((cfg, doc), component)
  assert [k for k in rows if rows[k] != changed[k]] == ["intermediate_size"]
  assert changed["intermediate_size"]["status"] == "mismatch"
  audio["num_attention_heads"] = 8
  conflict = fields((cfg, doc), component)
  assert conflict["num_attention_heads"]["status"] == "conflict"
  assert conflict["head_dim"]["status"] == "unknown"
  del cfg["thinker_config"]
  assert fields((cfg, doc), component)["hidden_size"]["source"] == "/audio_encoder/d_model"


@pytest.mark.parametrize("family", ["bart", "whisper"])
def test_encoder_aliases_do_not_establish_decoder_dimensions(pair, family):
  _, doc = pair
  doc["components"][0]["id"] = "decoder"
  raw = {
    "model_type": family,
    "d_model": 4096,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "max_position_embeddings": 40960,
  }
  rows = fields((raw, doc), "decoder")
  for key in ("num_hidden_layers", "num_attention_heads", "head_dim"):
    assert rows[key]["status"] == "unknown"
    assert rows[key]["source"] is None
  limit = rows["max_position_embeddings"]
  assert limit["expected"] == (40960 if family == "bart" else None)
  raw.update(decoder_layers=2, decoder_attention_heads=8)
  rows = fields((raw, doc), "decoder")
  assert rows["num_hidden_layers"]["source"] == "/decoder_layers"
  assert rows["num_attention_heads"]["expected"] == 8
  assert rows["head_dim"]["expected"] == 512


@pytest.mark.parametrize("nested", [True, False])
def test_speech_observations_follow_each_named_input(nested):
  scope = {"num_mel_bins": 128, "max_source_positions": 1500}
  raw = (
    {"model_type": "qwen2_audio", "num_mel_bins": 80, "audio_config": scope}
    if nested
    else {"model_type": "whisper", **scope}
  )
  traces = [
    {"inputs": [{"name": "mask", "shape": [1, 3000]}, {"name": "input_features", "shape": shape}]}
    for shape in ([1, 128, 3000], [1, 80, 3000])
  ]
  item = {"id": "audio", "traces": traces}
  doc = {
    "components": [item],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }
  rows = verify.compare_config(raw, doc, "audio")
  bins = [r for r in rows if r["field"] == "num_mel_bins"]
  assert [r["status"] for r in bins] == ["match", "mismatch"]
  assert bins[1]["pointer"] == "/components/0/traces/1/inputs/1/shape/1"
  assert bins[1]["source"] == ("/audio_config" if nested else "") + "/num_mel_bins"
  frames = [r for r in rows if r["field"] == "input_frames"]
  assert [r["status"] for r in frames] == ["match", "match"]
  assert frames[0]["expected"] == 3000
  item["id"] = "decoder"
  assert "num_mel_bins" not in fields((raw, doc), "decoder")


@pytest.mark.parametrize(
  "shape,state",
  [([1, 128, 2999], "mismatch"), ([128, 3000], "mismatch"), ([1, 128, -1], "unknown")],
)
def test_speech_frame_observation_requires_rank_and_static_length(shape, state):
  cfg = {"model_type": "whisper", "max_source_positions": 1500}
  inputs = [{"name": "input_features", "shape": shape}]
  doc = {
    "components": [{"id": "encoder", "traces": [{"inputs": inputs}]}],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }
  rows = fields((cfg, doc), "encoder")
  assert rows["input_frames"]["status"] == state
  assert rows["num_mel_bins"]["reason"] == "missing_declaration"
  inputs.append(inputs[0])
  assert fields((cfg, doc), "encoder")["input_frames"]["status"] == "mismatch"
  inputs.clear()
  assert fields((cfg, doc), "encoder")["input_frames"]["status"] == "unknown"
  cfg["num_mel_bins"] = False
  with pytest.raises(ValueError, match="num_mel_bins"):
    fields((cfg, doc), "encoder")


def speech_report(component, trace):
  return {
    "components": [{"id": component, "traces": [trace]}],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }


def strict_speech(rows):
  result = {
    "rows": list(rows.values()),
    "traces": {"prefill": "absent"},
    "conflicts": [],
    "checkpoint": {"status": "absent"},
  }
  return verify.evaluate(result, strict=True, fields=("hidden_size",))["failures"]


@pytest.mark.parametrize("qwen", [False, True])
def test_fixed_speech_ports_match_odd_length_official_encoder(qwen):
  import torch
  from transformers import Qwen2AudioEncoder, Qwen2AudioEncoderConfig, WhisperConfig
  from transformers.models.whisper.modeling_whisper import WhisperEncoder

  scope = {
    "model_type": "qwen2_audio_encoder" if qwen else "whisper",
    "max_source_positions": 11,
    "num_mel_bins": 8,
    "d_model": 16,
    "encoder_attention_heads": 2,
    "encoder_layers": 2,
  }
  with torch.device("meta"), torch.no_grad():
    model = (
      Qwen2AudioEncoder(Qwen2AudioEncoderConfig.from_dict(scope.copy()))
      if qwen
      else WhisperEncoder(WhisperConfig.from_dict(scope.copy()))
    )
    features = torch.empty(2, 8, 22)
    output = model.eval()(features).last_hidden_state
  assert list(output.shape) == [2, 5 if qwen else 11, 16]
  cfg = {"model_type": "qwen2_audio", "audio_config": scope} if qwen else scope
  component = "audio" if qwen else "encoder"
  trace = {
    "mode": "prefill",
    "batch_size": 2,
    "seq_len": 8,
    "dtype": "float32",
    "inputs": [{"name": "input_features", "shape": list(features.shape), "dtype": "float32"}],
    "outputs": [{"name": "last_hidden_state", "shape": list(output.shape), "dtype": "float32"}],
  }
  doc = speech_report(component, trace)
  doc["components"][0]["architecture"] = {"hidden_size": 16}

  def check():
    return fields((cfg, doc), component)

  assert strict_speech(check()) == []
  for side, field in (("inputs", "speech_input"), ("outputs", "speech_output")):
    port = trace[side][0]
    b, t, h = port["shape"]
    for change, state in (
      ({"name": "logits"}, "mismatch"),
      ({"dtype": "int64"}, "mismatch"),
      ({"shape": [b * t, h]}, "mismatch"),
      ({"shape": [b + 1, t, h]}, "mismatch"),
      ({"shape": [b, t + 1, h]}, "mismatch"),
      ({"shape": [b, -1, h + 1]}, "mismatch"),
      ({"shape": [b, -1, h]}, "unknown"),
    ):
      trace[side] = [{**port, **change}]
      rows = check()
      assert rows[field]["status"] == state
      assert f"field:{field}" in strict_speech(rows)
    trace[side] = [port, port]
    assert check()[field]["status"] == "mismatch"
    trace[side] = []
    assert check()[field]["status"] == "unknown"
    trace[side] = [port]
  trace["mode"] = "decode"
  assert check()["speech_input"]["status"] == "mismatch"
  trace["mode"] = "prefill"
  trace["dtype"] = trace["outputs"][0]["dtype"] = "int64"
  assert check()["speech_output"]["status"] == "mismatch"
  trace["dtype"] = trace["outputs"][0]["dtype"] = "float32"
  doc["evidence"].clear()
  assert check()["speech_output"]["status"] == "unknown"
  doc["evidence"]["/components/0"] = {"state": "known", "sources": [{"kind": "graph"}]}
  scope.pop("max_source_positions")
  assert check()["speech_output"]["status"] == "unknown"


@pytest.fixture
def whisper_decoder_report():
  cfg = json.loads((Path(__file__).parents[1] / "examples/configs/whisper_mini.json").read_text())
  trace = {
    "mode": "prefill",
    "batch_size": 2,
    "seq_len": 3,
    "dtype": "float16",
    "inputs": [
      {"name": "decoder_input_ids", "shape": [2, 3], "dtype": "int64"},
      {"name": "encoder_hidden_states", "shape": [2, 50, 64], "dtype": "float16"},
    ],
    "outputs": [{"name": "logits", "shape": [2, 3, 256], "dtype": "float16"}],
  }
  doc = speech_report("decoder", trace)
  doc["components"][0].update(
    architecture={"hidden_size": 64}, resolved_class="WhisperForConditionalGeneration"
  )
  return cfg, doc, trace


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_whisper_decoder_requires_memory_tokens_and_logits(whisper_decoder_report, mode):
  cfg, doc, trace = whisper_decoder_report
  ids, memory = trace["inputs"]
  logits = trace["outputs"][0]
  trace["mode"] = mode
  if mode == "decode":
    ids["shape"][1] = logits["shape"][1] = trace["seq_len"] = 1

  def check():
    rows = fields((cfg, doc), "decoder")
    return {k: rows[k] for k in ("hidden_size", "speech_input", "speech_output")}

  assert strict_speech(check()) == []
  for tensor, change, field in (
    (ids, {"name": "input_ids"}, "speech_input"),
    (ids, {"dtype": "float16"}, "speech_input"),
    (ids, {"shape": [1, trace["seq_len"]]}, "speech_input"),
    (memory, {"shape": [2, 64, 50]}, "speech_input"),
    (memory, {"dtype": "float32"}, "speech_input"),
    (logits, {"name": "last_hidden_state"}, "speech_output"),
    (logits, {"shape": [2, trace["seq_len"], 64]}, "speech_output"),
    (logits, {"dtype": "int64"}, "speech_output"),
  ):
    original = tensor.copy()
    tensor.update(change)
    assert check()[field]["status"] == "mismatch"
    assert strict_speech(check()) == ["field:" + field]
    tensor.update(original)
  memory["shape"][1] = -1
  assert check()["speech_input"]["status"] == "unknown"
  assert strict_speech(check()) == ["field:speech_input"]
  memory["shape"][1] = 50
  trace["seq_len"] = None
  assert check()["speech_output"]["status"] == "unknown"
  trace["seq_len"] = 2
  assert strict_speech(check()) == ["field:speech_input", "field:speech_output"]
  if mode == "decode":
    ids["shape"][1] = logits["shape"][1] = 2
    assert check()["speech_input"]["status"] == "mismatch"


@pytest.mark.parametrize(
  "component", ["text_encoder", "encoder", "audio_encoder", "vision", "audio_decoder"]
)
def test_archived_decode_requires_autoregressive_component(component):
  cfg = {"model_type": "bart", "d_model": 32}
  trace = text_prefill("last_hidden_state", [2, 8, 32])
  trace["dtype"] = "float32"
  doc = speech_report(component, trace)
  doc["components"][0]["architecture"] = {"hidden_size": 32}

  def check():
    return fields((cfg, doc), component)

  assert strict_speech(check()) == []
  trace.update(mode="decode", seq_len=1, cache_len=3)
  assert "field:trace_mode" in strict_speech(check())
  assert check()["trace_mode"]["status"] == "mismatch"
  doc["evidence"].clear()
  assert "field:trace_mode" in strict_speech(check())


@pytest.mark.parametrize("length", [1, 4])
def test_archived_decode_requires_verifiable_cache(length):
  cfg = {"model_type": "moonshine", "hidden_size": 32}
  trace = {
    "mode": "prefill",
    "seq_len": length,
    "batch_size": 2,
    "inputs": [{"name": "decoder_input_ids", "shape": [2, length], "dtype": "int64"}],
    "outputs": [{"name": "logits", "shape": [2, length, 128], "dtype": "float32"}],
  }
  doc = speech_report("decoder", trace)
  doc["components"][0]["architecture"] = {"hidden_size": 32}

  def check():
    return fields((cfg, doc), "decoder")

  assert strict_speech(check()) == []
  trace.update(mode="decode", seq_len=1, cache_len=3)
  assert "field:cache_storage" in strict_speech(check())
  assert check()["cache_storage"]["status"] == "unknown"
  if length > 1:
    assert check()["decoder_input"]["status"] == "mismatch"
    assert check()["decoder_output"]["status"] == "mismatch"
  trace["cache"] = {"cache_kind": "standard_kv"}
  assert check()["cache_storage"]["status"] == "unsupported"
  assert "field:cache_storage" in strict_speech(check())


@pytest.mark.parametrize(
  "family,cls",
  [
    ("bart", "BartModel"),
    ("bart", "BartForConditionalGeneration"),
    ("m2m_100", "M2M100Model"),
    ("m2m_100", "M2M100ForConditionalGeneration"),
    ("marian", "MarianModel"),
    ("marian", "MarianMTModel"),
    ("pegasus_x", "PegasusXModel"),
    ("pegasus_x", "PegasusXForConditionalGeneration"),
  ],
)
@pytest.mark.parametrize("mode,folded", [("prefill", False), ("decode", True), ("decode", False)])
def test_bart_decoder_evidence(family, cls, mode, folded):
  cfg = {
    "model_type": family,
    "architectures": [cls],
    "d_model": 64,
    "decoder_attention_heads": 4,
    "decoder_layers": 3,
    "vocab_size": 128,
    "max_position_embeddings": 8,
  }
  decode = mode == "decode"
  n = 1 if decode else 5
  base = cls in ("BartModel", "MarianModel", "M2M100Model", "PegasusXModel")
  if family == "marian":
    cfg.update(share_encoder_decoder_embeddings=False, decoder_vocab_size=128, vocab_size=160)
  trace = {
    "mode": mode,
    "batch_size": 2,
    "seq_len": n,
    "folded": folded,
    "dtype": "float16",
    "inputs": [
      {"name": "decoder_input_ids", "shape": [2, n], "dtype": "int64"},
      {"name": "encoder_hidden_states", "shape": [2, 5, 64], "dtype": "float16"},
    ],
    "outputs": [
      {
        "name": "last_hidden_state" if base else "logits",
        "shape": [2, n, 64 if base else 128],
        "dtype": "float16",
      }
    ],
  }
  doc = speech_report("decoder", trace)
  item = doc["components"][0]
  layers = [
    {
      "index": i,
      "stack": "layers",
      "type": "full_attention",
      "representative": 0 if folded else None,
    }
    for i in range(3)
  ]
  item.update(architecture={"hidden_size": 64}, resolved_class=cls, layers=layers)
  if decode:
    cache = {
      "cache_kind": "standard_kv",
      "per_layer_elems_per_token": [128] * 3,
      "total_elems_per_token": 384,
      "total_bytes_per_token": 768,
      "fixed_state_bytes": 3840,
    }
    trace.update(cache=cache, cache_len=7)
    for i in range(1 if folded else 3):
      for kind in ("key", "value", "cross_key", "cross_value"):
        trace["inputs"].append(
          {
            "name": f"past_{kind}_{i}",
            "shape": [2, 4, 5 if "cross" in kind else 7, 16],
            "dtype": "float16",
          }
        )
        if "cross" not in kind:
          trace["outputs"].append(
            {"name": f"present_{kind}_{i}", "shape": [2, 4, 8, 16], "dtype": "float16"}
          )

  def check():
    return fields((cfg, doc), "decoder")

  def fault(obj, key, value, field, status="mismatch"):
    saved = obj[key]
    obj[key] = value
    rows = check()
    assert rows[field]["status"] == status
    assert "field:" + field in strict_speech(rows)
    obj[key] = saved

  assert strict_speech(check()) == []
  fault(trace["inputs"][0], "dtype", "float16", "decoder_input")
  fault(trace["inputs"][1], "shape", [2, 6, 64], "decoder_input")
  fault(trace["outputs"][0], "shape", [2, n, 65], "decoder_output")
  fault(trace["outputs"][0], "name", "logits" if base else "last_hidden_state", "decoder_output")
  fault(item, "resolved_class", None, "decoder_output", "unknown")
  if family in ("bart", "marian"):
    fault(cfg, "max_position_embeddings", 4, "decoder_input")
  else:
    cfg["max_position_embeddings"] = 4
    assert strict_speech(check()) == []
  if family == "marian" and not base:
    fault(cfg, "decoder_vocab_size", 160, "decoder_output")
  if decode:
    cache = trace["cache"]
    fault(cache, "fixed_state_bytes", 3841, "cache_storage")
    fault(cache, "total_bytes_per_token", 767, "cache_storage")
    fault(cache, "per_layer_elems_per_token", [127, 129, 128], "cache_storage")
    fault(layers[-1], "index", 0, "cache_storage")
    fault(trace, "cache", None, "cache_storage", "unknown")
    fault(trace["inputs"][1], "shape", [2, -1, 64], "cache_storage", "unknown")
    fault(trace["inputs"][-1], "shape", [2, 4, 7, 16], "decoder_input")
    fault(trace["outputs"][1], "shape", [2, 4, 9, 16], "decoder_output")
    fault(trace, "outputs", trace["outputs"][:-1], "decoder_output", "unknown")
    fault(trace, "seq_len", 2, "decoder_input")
  assert strict_speech(check()) == []


@pytest.mark.parametrize("family", ["t5", "mt5", "longt5", "umt5"])
def test_t5_component_evidence(family):
  from llm_dag_tracer import trace_model

  cfg = {
    "model_type": family,
    "d_model": 32,
    "d_kv": 8,
    "num_heads": 2,
    "num_layers": 1,
    "num_decoder_layers": 4,
    "d_ff": 64,
    "vocab_size": 128,
    "decoder_start_token_id": 0,
  }
  trace = text_prefill("last_hidden_state", [2, 8, 32])
  trace["dtype"] = "float32"
  doc = speech_report("text_encoder", trace)
  doc["components"][0]["architecture"] = {"hidden_size": 32}

  def encoder():
    return fields((cfg, doc), "text_encoder")

  assert strict_speech(encoder()) == []
  trace["inputs"][1]["shape"] = [2, 7]
  assert "field:encoder_input" in strict_speech(encoder())
  trace["inputs"][1]["shape"] = [2, 8]
  trace["outputs"][0]["shape"] = [2, 8, 128]
  assert "field:encoder_output" in strict_speech(encoder())

  graph = trace_model(
    cfg,
    component="decoder",
    mode="decode",
    batch_size=2,
    seq_len=5,
    cache_len=3,
    fold_layers=True,
    enrich=False,
  )
  cache = graph.summary.kv_cache
  assert cache and cache.fixed_state_bytes == 2560 and cache.total_bytes_per_token == 512

  def ports(specs):
    return [{"name": t.name, "shape": t.shape, "dtype": t.dtype} for t in specs]

  step = {
    "mode": "decode",
    "batch_size": 2,
    "seq_len": 1,
    "cache_len": 3,
    "folded": True,
    "inputs": ports(graph.inputs),
    "outputs": ports(graph.outputs),
    "dtype": "float32",
    "cache": cache.model_dump(),
  }
  evidence = speech_report("decoder", step)
  first_bias = family != "umt5"
  layers = [
    {
      "index": i,
      "stack": "layers",
      "representative": int(first_bias and i > 0),
      "type": "relative_bias_attention" if i == 0 and first_bias else "full_attention",
    }
    for i in range(4)
  ]
  evidence["components"][0].update(
    architecture={"hidden_size": 32}, layers=layers, resolved_class=graph.model.resolved_class
  )

  def decoder():
    return fields((cfg, evidence), "decoder")

  assert strict_speech(decoder()) == []
  assert decoder()["cache_storage"]["status"] == "match"
  layers[-1]["representative"] = int(not first_bias)
  assert "field:cache_storage" in strict_speech(decoder())
  layers[-1]["representative"] = int(first_bias)
  step["inputs"][2]["shape"][-1] = 16
  assert "field:decoder_input" in strict_speech(decoder())
  step["inputs"][2]["shape"][-1] = 8
  step["outputs"][1]["shape"][2] = 3
  assert "field:decoder_output" in strict_speech(decoder())
  step["outputs"][1]["shape"][2] = 4
  del cfg["d_kv"]
  assert decoder()["cache_storage"]["status"] == "unknown"
  assert "field:cache_storage" in strict_speech(decoder())


def test_whisper_decoder_memory_requires_its_own_source_extent(whisper_decoder_report):
  cfg, doc, _ = whisper_decoder_report
  del cfg["max_source_positions"]
  rows = fields((cfg, doc), "decoder")
  assert rows["speech_input"]["status"] == "unknown"
  assert rows["speech_output"]["status"] == "match"
  cfg["max_source_positions"] = False
  with pytest.raises(ValueError, match="max_source_positions"):
    fields((cfg, doc), "decoder")
  cfg["model_type"] = "bart"
  assert "speech_input" not in fields((cfg, doc), "decoder")


@pytest.mark.parametrize("folded", [False, True])
def test_whisper_cache_matches_full_official_state(whisper_decoder_report, folded):
  import torch
  from transformers import WhisperConfig, WhisperForConditionalGeneration

  cfg, doc, trace = whisper_decoder_report
  with torch.device("meta"), torch.no_grad():
    model = WhisperForConditionalGeneration(WhisperConfig.from_dict(cfg.copy())).eval().half()
    states = model.get_encoder()(torch.empty(2, 80, 100, dtype=torch.float16)).last_hidden_state
    past = model.get_decoder()(
      input_ids=torch.empty(2, 5, dtype=torch.long), encoder_hidden_states=states, use_cache=True
    ).cache
    self_kv = past.self_attention_cache.layers
    cross = past.cross_attention_cache.layers
    assert len(self_kv) == len(cross) == 6
    per_layer = [(l.keys.numel() + l.values.numel()) // 10 for l in self_kv]
    cache = {
      "cache_kind": "standard_kv",
      "per_layer_elems_per_token": per_layer,
      "total_elems_per_token": sum(per_layer),
      "total_bytes_per_token": sum(l.keys.nbytes + l.values.nbytes for l in self_kv) // 10,
      "fixed_state_bytes": sum(l.keys.nbytes + l.values.nbytes for l in cross) // 2,
    }
    trace.update(mode="decode", cache=cache, cache_len=5, folded=folded, seq_len=1)
    trace["inputs"][0]["shape"][1] = trace["outputs"][0]["shape"][1] = 1
    layers = [{"index": i, "type": "full_attention", "stack": "layers"} for i in range(6)]
    doc["components"][0]["layers"] = layers
    if folded:
      for layer in layers:
        layer["representative"] = 0
    for i in range(1 if folded else 6):
      for name, tensor in (
        ("key", self_kv[i].keys),
        ("value", self_kv[i].values),
        ("cross_key", cross[i].keys),
        ("cross_value", cross[i].values),
      ):
        port = {"name": f"past_{name}_{i}", "shape": list(tensor.shape), "dtype": "float16"}
        trace["inputs"].append(port)
        if not name.startswith("cross"):
          trace["outputs"].append({**port, "name": f"present_{name}_{i}", "shape": [2, 8, 6, 8]})

  def check():
    return fields((cfg, doc), "decoder")

  assert check()["whisper_cache"]["status"] == "match"
  assert strict_speech(check()) == []
  for obj, key, value, field in (
    (cache, "cache_kind", "mla_compressed", "whisper_cache"),
    (cache, "fixed_state_bytes", 0, "whisper_cache"),
    (cache, "total_bytes_per_token", 3072, "whisper_cache"),
    (cache, "total_elems_per_token", 512, "whisper_cache"),
    (cache, "per_layer_elems_per_token", [127, 129, 128, 128, 128, 128], "whisper_cache"),
    (layers[-1], "index", 4, "whisper_cache"),
    (layers[-1], "type", "mamba", "whisper_cache"),
    (trace["inputs"][-1], "name", "past_cross_key_0", "speech_input"),
    (trace["inputs"][-2], "shape", [2, 8, 5, 8], "speech_input"),
    (trace["inputs"][2], "shape", [2, 4, 5, 16], "speech_input"),
    (trace["outputs"][-1], "shape", [2, 8, 5, 8], "speech_output"),
    (trace["outputs"][1], "dtype", "bfloat16", "speech_output"),
  ):
    original = obj[key]
    obj[key] = value
    assert check()[field]["status"] == "mismatch", key
    assert "field:" + field in strict_speech(check())
    obj[key] = original
  if folded:
    layers[-1]["representative"] = 2
    assert check()["whisper_cache"]["status"] == "mismatch"
    del layers[-1]["representative"]
    assert check()["whisper_cache"]["status"] == "unknown"
    layers[-1]["representative"] = 0
  else:
    layers[-1]["representative"] = 1
    assert check()["whisper_cache"]["status"] == "mismatch"
    del layers[-1]["representative"]
  trace["outputs"].pop()
  assert check()["speech_output"]["status"] == "unknown"
  assert "field:speech_output" in strict_speech(check())
  for key in tuple(cache):
    value = cache.pop(key)
    assert check()["whisper_cache"]["status"] == "unknown"
    cache[key] = value
  cache["fixed_state_bytes"] = None
  cache["total_elems_per_token"] = 0
  assert check()["whisper_cache"]["status"] == "mismatch"
  del trace["cache"]
  assert check()["whisper_cache"]["status"] == "unknown"
  assert "field:whisper_cache" in strict_speech(check())


def test_speech_strict_fields_require_observations():
  cfg = {"model_type": "whisper", "num_mel_bins": 128}
  trace = {"mode": "prefill"}
  doc = {
    "components": [{"id": "encoder", "traces": [trace]}],
    "evidence": {"/components/0/traces/0/inputs": {"state": "unsupported", "reason": "absent"}},
  }
  row = fields((cfg, doc), "encoder")["num_mel_bins"]
  assert row["status"] == "unsupported"
  report = {
    "rows": [row],
    "conflicts": [],
    "traces": {"prefill": "absent"},
    "checkpoint": {"status": "absent"},
  }
  assert verify.evaluate(report)["passed"]
  strict = verify.evaluate(report, strict=True, fields=("num_mel_bins",))
  assert strict["failures"] == ["field:num_mel_bins"]


def test_attention_and_ffn_widths(pair):
  cfg, doc = pair
  for key in ("head_dim", "num_attention_heads", "num_key_value_heads", "intermediate_size"):
    assert fields(pair)[key]["status"] == "match"
    assert fields((dict(cfg, **{key: cfg[key] + 1}), doc))[key]["status"] == "mismatch"
  mla = {"qk_rope_head_dim": 64, "qk_nope_head_dim": 128, "head_dim": 64}
  assert fields((mla, doc))["head_dim"]["expected"] == 192
  gpt = {"model_type": "gpt2", "n_embd": 4096, "n_head": 32, "n_inner": None}
  result = fields((gpt, doc))
  assert result["head_dim"]["status"] == "match"
  assert result["intermediate_size"]["expected"] == 16384
  assert result["head_dim"]["source"].startswith("derived:")
  assert (
    fields(({"num_attention_heads": 10, "hidden_size": 4096}, doc))["head_dim"]["expected"] is None
  )


def test_distilbert_metadata():
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = json.loads(
    (Path(__file__).parent / "fixtures/upstream/distilbert-base-uncased.json").read_bytes()
  )
  model = prepare_meta_model(raw).metadata
  assert model.intermediate_size == raw["hidden_dim"]
  assert model.activation == raw["activation"]
  assert model.config_sources["intermediate_size"] == "declared:hidden_dim"


@pytest.mark.parametrize("value", [4.5, True, "32", -1])
def test_reject_invalid_dimension(pair, value):
  from llm_dag_tracer.meta_loader import load_config

  cfg, _ = pair
  cfg["num_attention_heads"] = value
  with pytest.raises(ValueError, match="num_attention_heads"):
    fields(pair)
  with pytest.raises((ValueError, TypeError), match="num_attention_heads"):
    load_config(cfg)


@pytest.mark.parametrize(
  "key,value",
  [
    ("rms_norm_eps", True),
    ("layer_norm_epsilon", -1.0),
    ("norm_eps", float("inf")),
    ("tie_word_embeddings", 1),
    ("rope_theta", "10000"),
    ("rope_scaling", {"type": "linear", "factor": True}),
    ("rope_parameters", {"full_attention": {"rope_theta": 0}}),
    ("rope_parameters", {"mrope_section": [16, False, 24]}),
    ("rope_parameters", {"mrope_interleaved": 1}),
    ("rope_parameters", {"long_factor": [True]}),
    ("rope_parameters", {"long_mscale": False}),
    ("rope_scaling", {"short_mscale": float("inf")}),
  ],
)
def test_invalid_declarations_are_not_framework_defaults(pair, key, value):
  from llm_dag_tracer.meta_loader import load_config

  cfg, _ = pair
  cfg[key] = value
  for check in (lambda: fields(pair), lambda: load_config(cfg)):
    with pytest.raises(ValueError, match=key):
      check()


def test_nested_rope_comparison_separates_booleans_from_numbers(pair):
  cfg, doc = pair
  path = "/components/0/architecture/rope_scaling"
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "config"}]}
  cfg["rope_parameters"] = {
    "full_attention": {"factor": 1, "mrope_interleaved": True, "short_factor": [1, 2]}
  }
  actual = {"factor": 1.0, "mrope_interleaved": True, "short_factor": [1.0, 2.0]}
  arch = doc["components"][0]["architecture"]
  arch["rope_scaling"] = {"full_attention": actual}
  assert fields(pair)["rope_scaling"]["status"] == "match"
  for key, wrong in [("factor", True), ("mrope_interleaved", 1), ("short_factor", [True, 2])]:
    arch["rope_scaling"]["full_attention"] = {**actual, key: wrong}
    assert fields(pair)["rope_scaling"]["status"] == "mismatch"


def test_qwen_vl_legacy_mrope_keeps_its_original_selector():
  from copy import deepcopy

  from test_upstream import public_config
  from transformers import Qwen2_5_VLConfig

  cfg = public_config("qwen2-5-vl-72b")
  text = Qwen2_5_VLConfig.from_dict(deepcopy(cfg)).to_dict()["text_config"]
  params = text["rope_parameters"]
  assert params["type"] == "mrope" and params["rope_type"] == "default"
  item = {"id": "text", "model_type": "qwen2_5_vl_text", "architecture": {"rope_scaling": params}}
  doc = {
    "components": [item],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "config"}]}},
  }

  def scaling(**edits):
    return fields(({**cfg, **edits}, doc))["rope_scaling"]

  good = scaling()
  assert good["status"] == "match" and good["expected"] == cfg["rope_scaling"]
  assert scaling(model_type="llama")["status"] == "mismatch"
  params["rope_type"] = "linear"
  assert scaling()["status"] == "mismatch"
  params["rope_type"] = "default"
  params["mrope_section"] = [24, 16, 24]
  assert scaling()["status"] == "mismatch"


def test_olmo3_flat_yarn_belongs_to_full_attention_only():
  from copy import deepcopy

  from transformers import Olmo3Config

  yarn = {
    "rope_type": "yarn",
    "factor": 8.0,
    "beta_fast": 32,
    "beta_slow": 1,
    "original_max_position_embeddings": 8192,
    "attention_factor": 1.2079441541679836,
  }
  cfg = {
    "model_type": "olmo3",
    "rope_scaling": yarn,
    "rope_theta": 500000,
    "max_position_embeddings": 65536,
  }
  tables = Olmo3Config.from_dict(deepcopy(cfg)).to_dict()["rope_parameters"]
  assert isinstance(tables, dict)
  assert tables["full_attention"] == dict(yarn, rope_theta=500000)
  assert tables["sliding_attention"]["rope_type"] == "default"
  arch = {"rope_scaling": tables, "rope_theta": 500000}
  path = "/components/0/architecture/rope_scaling"
  doc = {
    "components": [{"id": "text", "model_type": "olmo3", "architecture": arch}],
    "evidence": {path: {"state": "known", "sources": [{"kind": "config"}]}},
  }

  def scaling(**edit):
    return fields(({**cfg, **edit}, doc))["rope_scaling"]

  good = scaling()
  assert good["status"] == "match"
  assert good["source"] == "/rope_scaling" and good["pointer"] == path + "/full_attention"
  assert good["expected"] == good["observed"] == yarn
  assert scaling(model_type="olmo2")["status"] == "unknown"
  full = tables["full_attention"]
  for key, value in yarn.items():
    del full[key]
    assert scaling()["status"] == "unknown"
    full[key] = "default" if key == "rope_type" else value + 1
    assert scaling()["status"] == "mismatch"
    full[key] = value
  tables["full_attention"], tables["sliding_attention"] = tables["sliding_attention"], full
  assert scaling()["status"] == "mismatch"
  tables["sliding_attention"], tables["full_attention"] = tables["full_attention"], full
  assert scaling(rope_parameters={"full_attention": {"factor": 4}})["status"] == "conflict"
  assert scaling(rope_parameters={"full_attention": {"type": "linear"}})["status"] == "conflict"
  assert scaling(rope_scaling={**yarn, "type": "linear"})["status"] == "conflict"
  full["type"] = "linear"
  assert scaling()["status"] == "mismatch"
  del full["type"]
  tables["full_attention"] = "yarn"
  assert scaling()["status"] == "mismatch"
  tables["full_attention"] = full
  assert scaling(rope_parameters={"sliding_attention": {"factor": 4}})["status"] == "match"
  doc["evidence"][path + "/full_attention"] = {"state": "unknown", "reason": "missing"}
  assert scaling()["status"] == "unknown"
  del doc["evidence"][path + "/full_attention"]
  assert scaling() == good


def test_longrope_scale_swap_and_omission(pair):
  cfg, doc = pair
  path = "/components/0/architecture/rope_scaling"
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "config"}]}
  cfg["rope_scaling"] = {"type": "longrope", "short_mscale": 1.25, "long_mscale": 1.5}
  rope = dict(cfg["rope_scaling"])
  doc["components"][0]["architecture"]["rope_scaling"] = rope
  assert fields(pair)["rope_scaling"]["status"] == "match"
  rope.update(short_mscale=1.5, long_mscale=1.25)
  assert fields(pair)["rope_scaling"]["status"] == "mismatch"
  del rope["long_mscale"]
  assert fields(pair)["rope_scaling"]["status"] == "mismatch"
  rope["short_mscale"] = 1.25
  assert fields(pair)["rope_scaling"]["status"] == "unknown"


def test_rope_settings(pair):
  cfg, doc = pair
  assert fields(pair)["rope_theta"]["status"] == "match"
  assert fields(pair)["rope_scaling"]["status"] == "unknown"
  path = "/components/0/architecture/rope_scaling"
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "config"}]}
  settings = {
    "full_attention": {"rope_theta": 1000000, "partial_rotary_factor": 0.25},
    "sliding_attention": {"factor": 2.0},
  }
  cfg["rope_parameters"] = settings
  arch = doc["components"][0]["architecture"]
  arch["rope_scaling"] = {
    **settings,
    "full_attention": dict(settings["full_attention"], rope_type="default"),
  }
  assert fields(pair)["rope_scaling"]["status"] == "match"
  arch["rope_scaling"]["full_attention"]["partial_rotary_factor"] = 0.5
  assert fields(pair)["rope_scaling"]["status"] == "mismatch"
  del arch["rope_scaling"]["sliding_attention"]
  assert fields(pair)["rope_scaling"]["status"] == "mismatch"
  del arch["rope_scaling"]["full_attention"]["partial_rotary_factor"]
  assert fields(pair)["rope_scaling"]["status"] == "unknown"
  cfg["rope_theta"] = 2000
  assert fields(pair)["rope_theta"]["status"] == "conflict"


def test_router_declarations_are_local_to_the_selected_class(pair):
  cfg, doc = pair
  cfg.update(num_experts=8, router_topk=4)
  for key in ("num_experts", "num_experts_per_tok"):
    assert fields(pair)[key]["expected"] is None
  cfg.update(model_type="deepseek_v3", n_routed_experts=256)
  row = fields(pair)["num_experts"]
  assert row["expected"] == 256 and row["source"] == "/n_routed_experts"
  assert row["status"] == "unknown"
  cfg["num_local_experts"] = 128
  assert fields(pair)["num_experts"]["status"] == "conflict"
  legacy = {"model_type": "deepseek_v32", "num_experts": 128}
  row = fields((legacy, doc))["num_experts"]
  assert row["source"] == "/num_experts" and row["expected"] == 128
  legacy["n_routed_experts"] = 256
  conflict = fields((legacy, doc))["num_experts"]
  assert conflict["status"] == "conflict"
  assert conflict["declarations"] == {"n_routed_experts": 256, "num_experts": 128}
  nested = {"model_type": "qwen3_5_moe", "text_config": {"num_experts": 16, "router_topk": 2}}
  rows = fields((nested, doc))
  assert rows["num_experts"]["source"] == "/text_config/num_experts"
  assert rows["num_experts_per_tok"]["source"] is None


@pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v32"])
def test_null_deepseek_expert_declaration(pair, family):
  _, doc = pair
  raw = {"model_type": family, "n_routed_experts": 64, "num_local_experts": 64}
  assert fields((raw, doc))["num_experts"]["source"] == "/n_routed_experts"
  for key in ("num_local_experts", "n_routed_experts"):
    with pytest.raises(ValueError, match=key):
      fields(({**raw, key: None}, doc))


@pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v32"])
def test_declared_deepseek_group_capacity(pair, family):
  from llm_dag_tracer.meta_loader import load_config_json

  _, doc = pair
  raw = {
    "model_type": family,
    "num_hidden_layers": 4,
    "first_k_dense_replace": 2,
    "n_group": 2,
    "topk_group": 1,
    "num_experts_per_tok": 4,
    "num_experts" if family == "deepseek_v32" else "num_local_experts": 8,
  }

  def check(data):
    load_config_json(json.dumps(data))
    assert fields((data, doc))["num_experts"]["expected"] == 8

  check(raw)
  for key, value in (
    ("n_group", 3),
    ("n_group", 8),
    ("n_group", True),
    ("topk_group", 0),
    ("topk_group", 1.0),
    ("topk_group", 3),
    ("topk_group", None),
    ("num_experts_per_tok", 5),
  ):
    edited = {**raw, key: value}
    with pytest.raises(ValueError, match=key):
      fields((edited, doc))
    with pytest.raises(ValueError, match=key):
      load_config_json(json.dumps(edited))
  check(dict(raw, first_k_dense_replace=4, n_group=3))
  if family == "deepseek_v32":
    check(dict(raw, mlp_layer_types=["dense"] * 4, n_group=3))
    with pytest.raises(ValueError, match="n_group"):
      check(dict(raw, first_k_dense_replace=4, mlp_layer_types=["sparse"] * 4, n_group=3))
  else:
    with pytest.raises(ValueError, match="n_group"):
      check(dict(raw, mlp_layer_types=["dense"] * 4, n_group=3))
  # Without the selected group count the raw input cannot establish capacity.
  del raw["topk_group"]
  check(dict(raw, num_experts_per_tok=5))
  conflict = dict(raw, n_routed_experts=7)
  assert fields((conflict, doc))["num_experts"]["status"] == "conflict"


def test_sparse_and_hybrid_mutations(pair):
  config, doc = pair
  config["model_type"] = "qwen3_moe"
  c = doc["components"][0]
  for key, n in (("num_experts", 32), ("num_experts_per_tok", 4)):
    config[key] = n
    c["architecture"][key] = n
    doc["evidence"][f"/components/0/architecture/{key}"] = {
      "state": "known",
      "sources": [{"kind": "config"}],
    }
    assert fields(pair)[key]["status"] == "match"
    c["architecture"][key] += 1
    assert fields(pair)[key]["status"] == "mismatch"
    c["architecture"][key] -= 1
  assert fields(pair)["layer_types"]["status"] == "unknown"
  c["layers"][0]["type"] = "linear_attention"
  config["layer_types"] = [layer["type"] for layer in c["layers"]]
  assert fields(pair)["layer_types"]["status"] == "match"
  config["layer_types"][:2] = config["layer_types"][:2][::-1]
  row = fields(pair)["layer_types"]
  assert row["status"] == "mismatch" and row["indices"] == [0, 1]
  config["num_experts_per_tok"] = 33
  with pytest.raises(ValueError, match="num_experts_per_tok"):
    fields(pair)


def test_expert_width_and_shared_count_are_not_dense_width(pair):
  cfg, doc = pair
  cfg.update(model_type="deepseek_v2", moe_intermediate_size=1408, n_shared_experts=2)
  arch = doc["components"][0]["architecture"]
  for key, n in {
    "moe_intermediate_size": 1408,
    "shared_intermediate_size": 2816,
    "num_shared_experts": 2,
  }.items():
    assert fields(pair)[key]["status"] == "unknown"
    arch[key] = n
    doc["evidence"][f"/components/0/architecture/{key}"] = {
      "state": "known",
      "sources": [{"kind": "derived"}],
    }
    assert fields(pair)[key]["status"] == "match"
    arch[key] = cfg["intermediate_size"] if key != "num_shared_experts" else 1
    assert fields(pair)[key]["status"] == "mismatch"
    arch[key] = n
  cfg["n_shared_experts"] = 1
  assert fields(pair)["num_shared_experts"]["status"] == "mismatch"
  assert fields(pair)["shared_intermediate_size"]["status"] == "mismatch"
  cfg["n_shared_experts"] = True
  with pytest.raises(ValueError, match="n_shared_experts"):
    fields(pair)


@pytest.mark.parametrize(
  "family,routed,shared",
  [
    ("deepseek_v32", "moe_intermediate_size", "n_shared_experts"),
    ("dots1", "moe_intermediate_size", "n_shared_experts"),
    ("qwen2_moe", "moe_intermediate_size", "shared_expert_intermediate_size"),
    ("qwen4_moe_text", "moe_intermediate_size", "shared_expert_intermediate_size"),
    ("lfm2_moe", "moe_intermediate_size", None),
    ("olmoe", "intermediate_size", None),
    ("granitemoe", "intermediate_size", None),
    ("granitemoehybrid", "intermediate_size", "shared_intermediate_size"),
  ],
)
def test_expert_width_uses_only_consumed_declarations(pair, family, routed, shared):
  _, doc = pair
  raw = {
    "model_type": family,
    "intermediate_size": 128,
    "moe_intermediate_size": 48,
    "n_shared_experts": 3,
    "shared_expert_intermediate_size": 160,
    "shared_intermediate_size": 96,
  }
  expected = {"moe_intermediate_size": raw[routed]}
  if shared == "n_shared_experts":
    expected.update(num_shared_experts=3, shared_intermediate_size=144)
  elif shared:
    expected["shared_intermediate_size"] = raw[shared]
  arch = doc["components"][0]["architecture"]
  for key, value in expected.items():
    assert fields((raw, doc))[key]["status"] == "unknown"
    arch[key] = value
    row = fields((raw, doc))[key]
    assert row["status"] == "match"
    if key == "moe_intermediate_size":
      assert row["source"] == "/" + routed
    arch[key] += 1
    assert fields((raw, doc))[key]["status"] == "mismatch"
    arch[key] = value
  if not shared:
    assert "shared_intermediate_size" not in fields((raw, doc))
  for key in (routed, shared):
    if key:
      with pytest.raises(ValueError, match=key):
        fields(({**raw, key: True}, doc))
      omitted = raw.copy()
      del omitted[key]
      field = "moe_intermediate_size" if key == routed else "shared_intermediate_size"
      assert fields((omitted, doc))[field]["status"] == "unknown"


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_moe"])
def test_qwen35_legacy_vision_type_is_scoped_to_the_official_parent(pair, family):
  from llm_dag_tracer.meta_loader import load_config

  cfg = {"model_type": family, "vision_config": {"model_type": family}}
  root, _ = load_config(cfg)
  _, doc = pair
  item = doc["components"][0]
  item.update(id="vision", model_type=root.vision_config.model_type)
  row = fields((cfg, doc), "vision")["model_type"]
  assert row["status"] == "match"
  assert row["expected"] == family + "_vision"
  assert row["declared"] == cfg["vision_config"]["model_type"] == family
  assert row["source"] == "/vision_config/model_type"
  cfg["model_type"] = "other"
  assert fields((cfg, doc), "vision")["model_type"]["status"] == "mismatch"
  cfg["model_type"] = family
  item["model_type"] = family + "_text"
  assert fields((cfg, doc), "vision")["model_type"]["status"] == "mismatch"


@pytest.mark.parametrize("declared", [True, False])
def test_starcoder2_uses_official_mlp_and_norm_fields(pair, declared):
  import torch
  from transformers import Starcoder2Config, Starcoder2ForCausalLM
  from transformers.activations import ACT2FN

  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = {
    "model_type": "starcoder2",
    "num_hidden_layers": 2,
    "bos_token_id": 0,
    "eos_token_id": 0,
    "activation_function": "gelu",
    "layer_norm_epsilon": 1e-3,
  }
  if declared:
    raw.update(hidden_act="silu", norm_epsilon=2e-5)
  with torch.device("meta"):
    cfg = Starcoder2Config.from_dict(raw.copy())
    reference = Starcoder2ForCausalLM(cfg)
  act = reference.get_submodule("model.layers.0.mlp.act")
  norm = reference.get_submodule("model.layers.0.input_layernorm")
  assert isinstance(norm, torch.nn.LayerNorm)
  metadata = prepare_meta_model(raw).metadata
  assert metadata.activation == cfg.hidden_act
  assert type(act) is type(ACT2FN[metadata.activation])
  assert metadata.norm_eps == norm.eps == reference.model.norm.eps
  _, doc = pair
  arch = doc["components"][0]["architecture"]
  arch.update(activation=metadata.activation, norm_eps=metadata.norm_eps)
  for field, native, extra in (
    ("activation", "hidden_act", "activation_function"),
    ("norm_eps", "norm_epsilon", "layer_norm_epsilon"),
  ):
    origin = "declared:" + native if declared else "default"
    assert metadata.config_sources[field] == origin
    row = fields((raw, doc))[field]
    assert row["status"] == ("match" if declared else "unknown")
    assert row["source"] == ("/" + native if declared else None)
    assert row["unused_declarations"] == {extra: raw[extra]}
    original = arch[field]
    arch[field] = raw[extra]
    assert fields((raw, doc))[field]["status"] == ("mismatch" if declared else "unknown")
    arch[field] = None
    assert fields((raw, doc))[field]["status"] == "unknown"
    arch[field] = original
  if declared:
    other = {**raw, "model_type": "qwen3"}
    assert fields((other, doc))["activation"]["status"] == "conflict"


@pytest.mark.parametrize("invalid", [0, -1.0, True, "1e-5", float("inf")])
def test_starcoder2_norm_epsilon_requires_positive_finite_number(pair, invalid):
  from llm_dag_tracer.meta_loader import load_config

  raw = {"model_type": "starcoder2", "norm_epsilon": invalid}
  with pytest.raises(ValueError, match="norm_epsilon"):
    load_config(raw)
  with pytest.raises(ValueError, match="norm_epsilon"):
    fields((raw, pair[1]))


def test_granite_disabled_router_requires_inventory_and_rejects_positive_counts(pair):
  _, doc = pair
  raw = {
    "model_type": "granitemoehybrid",
    "num_local_experts": 0,
    "num_experts_per_tok": 0,
    "intermediate_size": 512,
    "shared_intermediate_size": 1024,
  }
  item = doc["components"][0]
  item.update(model_type=raw["model_type"])
  arch = item["architecture"]
  arch["intermediate_size"] = 1024
  result = fields((raw, doc))
  assert result["intermediate_size"]["status"] == "match"
  assert "moe_intermediate_size" not in result
  assert result["shared_intermediate_size"]["status"] == "unknown"
  arch["shared_intermediate_size"] = 1024
  assert fields((raw, doc))["shared_intermediate_size"]["status"] == "match"
  arch["shared_intermediate_size"] = 512
  changed = fields((raw, doc))
  assert changed["shared_intermediate_size"]["status"] == "mismatch"
  assert changed["intermediate_size"] == result["intermediate_size"]
  del arch["shared_intermediate_size"]
  assert result["intermediate_size"]["source"] == "/shared_intermediate_size"
  assert (
    fields(({**raw, "shared_intermediate_size": 512}, doc))["intermediate_size"]["status"]
    == "mismatch"
  )
  with pytest.raises(ValueError, match="shared_intermediate_size"):
    fields(({**raw, "shared_intermediate_size": 0}, doc))
  for key in ("num_experts", "num_experts_per_tok"):
    assert result[key]["status"] == "not_applicable" and result[key]["expected"] == 0
    arch[key] = 2
    assert fields((raw, doc))[key]["status"] == "mismatch"
    arch[key] = None
  breakdown = item["parameters"]["breakdown"]
  for key in ("router", "moe_routed"):
    breakdown[key] = 8
    assert fields((raw, doc))["num_experts"]["status"] == "mismatch"
    breakdown[key] = 0
  path = "/components/0/parameters/breakdown/router"
  doc["evidence"][path] = {"state": "unknown", "reason": "missing_inventory"}
  assert fields((raw, doc))["num_experts"]["status"] == "unknown"
  del doc["evidence"][path]
  del item["parameters"]["breakdown"]
  assert fields((raw, doc))["num_experts"]["status"] == "unknown"
  with pytest.raises(ValueError, match="experts"):
    fields(({**raw, "model_type": "mixtral"}, doc))


def test_granite_schedule_preserves_legacy_declarations_and_block_order(pair):
  import torch
  from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

  names = ["mamba", "attention", "full_attention", "linear_attention"]
  raw = {"model_type": "granitemoehybrid", "layer_types": names.copy()}
  with torch.device("meta"):
    config = GraniteMoeHybridConfig(num_hidden_layers=len(names), layer_types=names.copy())
    model = GraniteMoeHybridForCausalLM(config)
  observed = [
    "linear_attention" if layer.mamba is not None else "full_attention"
    for layer in model.model.layers
  ]
  assert observed == ["linear_attention", "full_attention", "full_attention", "linear_attention"]
  _, doc = pair
  layers = [{"type": kind, "stack": "layers", "index": i} for i, kind in enumerate(observed)]
  doc["components"][0].update(model_type=raw["model_type"], layers=layers)
  row = fields((raw, doc))["layer_types"]
  assert row["status"] == "match" and row["expected"] == observed
  assert row["declared"] == raw["layer_types"] == names
  assert row["source"] == "/layer_types"
  other = {**raw, "model_type": "qwen3"}
  assert fields((other, doc))["layer_types"]["status"] == "mismatch"
  layers[0]["type"], layers[1]["type"] = observed[1], observed[0]
  assert fields((raw, doc))["layer_types"]["indices"] == [0, 1]
  layers[0]["type"], layers[1]["type"] = None, observed[1]
  assert fields((raw, doc))["layer_types"]["status"] == "unknown"


@pytest.mark.parametrize("explicit", [True, False])
def test_qwen4_expert_widths_use_the_text_config(pair, explicit):
  _, doc = pair
  cfg = json.loads((Path(__file__).parent / "fixtures/upstream/qwen4-35b-a3b.json").read_bytes())
  text = cfg["text_config"]
  if not explicit:
    del text["model_type"]
  text.update(shared_expert_intermediate_size=96, intermediate_size=128)
  cfg["vision_config"]["moe_intermediate_size"] = 999
  arch = doc["components"][0]["architecture"]
  arch.update(moe_intermediate_size=512, shared_intermediate_size=96)
  result = fields((cfg, doc))
  assert result["moe_intermediate_size"]["source"] == "/text_config/moe_intermediate_size"
  assert (
    result["shared_intermediate_size"]["source"] == "/text_config/shared_expert_intermediate_size"
  )
  assert result["intermediate_size"]["expected"] is None
  assert "num_shared_experts" not in result
  for key in ("moe_intermediate_size", "shared_intermediate_size"):
    assert result[key]["status"] == "match"
  del text["moe_intermediate_size"]
  assert fields((cfg, doc))["moe_intermediate_size"]["status"] == "unknown"


def test_rwkv_position_alias_is_scoped_to_the_single_forward_config(pair):
  from llm_dag_tracer.meta_loader import load_config

  _, doc = pair
  key = "max_position_embeddings"
  raw = {"model_type": "rwkv", "context_length": 768}
  cfg, _ = load_config(raw)
  arch = doc["components"][0]["architecture"]
  arch[key] = cfg.max_position_embeddings
  row = fields((raw, doc))[key]
  assert row["status"] == "match" and row["source"] == "/context_length"
  assert row["expected"] == 768
  assert fields(({**raw, key: 768}, doc))[key]["status"] == "match"
  assert fields(({**raw, key: 512}, doc))[key]["status"] == "conflict"
  with pytest.raises(ValueError, match="Conflicting dimensions"):
    load_config({**raw, key: 512})
  assert fields(({"model_type": "rwkv", "seq_length": 768}, doc))[key]["expected"] is None
  assert fields(({**raw, "model_type": "qwen3"}, doc))[key]["expected"] is None
  arch[key] = 1024
  assert fields((raw, doc))[key]["status"] == "mismatch"
  del arch[key]
  assert fields((raw, doc))[key]["status"] == "unknown"


@pytest.mark.parametrize("key", ["context_length", "max_position_embeddings"])
@pytest.mark.parametrize("value", [0, True, None, [1024], -1])
def test_rwkv_rejects_invalid_forward_limits(pair, key, value):
  from llm_dag_tracer.meta_loader import load_config

  data = {"model_type": "rwkv", "context_length": 1024, key: value}
  with pytest.raises(ValueError, match=key):
    load_config(data)
  with pytest.raises(ValueError, match=key):
    fields((data, pair[1]))


def test_qwen4_declaration_and_effective_schedule(pair):
  from transformers import AutoConfig

  cfg = json.loads((Path(__file__).parent / "fixtures/upstream/qwen4-35b-a3b.json").read_bytes())
  actual = AutoConfig.for_model(
    "qwen4_moe", **{k: v for k, v in cfg.items() if k != "model_type"}
  ).text_config
  _, doc = pair
  layers = [
    {"type": kind, "stack": "layers", "index": i} for i, kind in enumerate(actual.layer_types)
  ]
  doc["components"][0]["layers"] = layers
  row = fields((cfg, doc))["layer_types"]
  assert row["status"] == "match"
  assert row["declared"][3] == "full_attention"
  assert row["expected"][3] == "indexed_attention"
  layers[3]["type"] = "full_attention"
  assert fields((cfg, doc))["layer_types"]["indices"] == [3]


def test_prefill_replay_has_no_decode_obligations(pair):
  from evidence_conformance import check_declarations

  raw, doc = pair
  doc["components"][0]["traces"][0] = text_prefill("logits", [1, 8, raw["vocab_size"]])
  counts = check_declarations(raw, doc)
  assert counts["mutations"] == counts["match"] == 16
  assert "decode_output" not in fields(pair)


def test_declaration_replay_rejects_wrong_or_lost_field(pair):
  from evidence_conformance import check_declarations

  raw, doc = pair
  counts = check_declarations(raw, doc)
  assert counts["mutations"] == counts["match"] == 20
  assert counts["loss_mutations"] == 18
  assert counts["loss_ineligible"] == 2
  assert counts["unknown"] == 4
  doc["components"][0]["architecture"]["vocab_size"] += 1
  with pytest.raises(AssertionError, match="vocab_size"):
    check_declarations(raw, doc)
  doc["components"][0]["architecture"]["vocab_size"] = None
  with pytest.raises(AssertionError, match="vocab_size"):
    check_declarations(raw, doc)


@pytest.mark.parametrize("drop", [True, False])
def test_replay_requires_declared_field_even_if_comparison_loses_it(pair, monkeypatch, drop):
  import evidence_conformance

  def broken_compare(*args):
    rows = verify.compare_config(*args)
    target = next(r for r in rows if r["field"] == "norm_eps")
    if drop:
      rows.remove(target)
    else:
      target.update(status="unknown", expected=None, reason="missing_declaration")
    return rows

  monkeypatch.setattr(evidence_conformance, "compare_config", broken_compare)
  with pytest.raises(AssertionError, match="norm_eps"):
    evidence_conformance.check_declarations(*pair)


def test_bind_config(pair, tmp_path):
  import hashlib

  from llm_dag_tracer.meta_loader import load_config, load_config_json

  cfg, doc = pair
  raw = json.dumps(cfg).encode()
  digest = hashlib.sha256(raw).hexdigest()
  assert verify.bind_config(raw, doc, digest) == cfg
  assert verify.bind_config(raw + b" ", doc) == cfg
  with pytest.raises(ValueError, match="raw"):
    verify.bind_config(raw + b" ", doc, digest)
  with pytest.raises(ValueError, match="normalized"):
    verify.bind_config(json.dumps(dict(cfg, hidden_size=1)).encode(), doc)
  doc["identity"]["config_origin"] = "effective"
  with pytest.raises(ValueError, match="declared"):
    verify.bind_config(raw, doc)
  duplicate = r'{"model_type":"qwen3","nested":{"a":1,"\u0061":2}}'
  path = tmp_path / "config.json"
  path.write_text(duplicate)
  for call in (
    lambda: verify.bind_config(duplicate.encode(), doc),
    lambda: load_config(path),
    lambda: load_config_json(duplicate),
  ):
    with pytest.raises(ValueError, match="duplicate"):
      call()


def test_revision_binding(pair):
  from test_upstream import SOURCES

  _, doc = pair
  raw = (Path(__file__).parent / "fixtures/upstream/qwen3-8b.json").read_bytes()
  repo, revision, digest = SOURCES["qwen3-8b"]
  lock = {"model_id": repo, "revision": revision, "raw_sha256": digest}
  assert verify.bind_source(raw, doc)[1] == "missing"
  assert verify.bind_source(raw, doc, lock)[1] == "archived"
  assert "source_revision" not in doc["identity"]
  for key, value in [("model_id", "other/model"), ("raw_sha256", None), ("revision", "main")]:
    with pytest.raises(ValueError):
      verify.bind_source(raw, doc, {**lock, key: value})
  doc["identity"]["source_revision"] = revision
  assert verify.bind_source(raw, doc, lock)[1] == "captured"
  doc["identity"]["source"] = "other/model"
  for pin in (lock, None):
    with pytest.raises(ValueError, match="repository"):
      verify.bind_source(raw, doc, pin)
  doc["identity"]["source"] = repo
  assert verify.bind_source(raw, doc, lock)[1] == "captured"
  with pytest.raises(ValueError, match="revision"):
    verify.bind_source(raw, doc, dict(lock, revision=int("1" * 40)))
  with pytest.raises(ValueError, match="revision"):
    verify.bind_source(raw, doc, dict(lock, revision="a" * 40))
  doc["identity"]["source_revision"] = "main"
  assert verify.bind_source(raw, doc)[1] == "mutable"
  with pytest.raises(ValueError):
    verify.bind_source(raw, doc, lock)


def test_header_comparison():
  raw = {
    "a": {"shape": [2, 3], "dtype": "BF16", "data_offsets": [0, 12]},
    "b": {"shape": [2], "dtype": "F32", "data_offsets": [12, 20]},
  }
  specs = {"a": ([2, 3], "bfloat16"), "b": ([2], "float32")}

  def check():
    return verify.compare_header(json.dumps(raw).encode(), specs)

  assert check()["matched"] == 2
  raw["a"]["shape"] = [3, 2]
  assert check()["issues"] == {"a": ["shape"]}
  raw["a"]["dtype"] = "F16"
  assert check()["issues"] == {"a": ["shape", "dtype"]}
  del raw["b"]
  assert check()["issues"]["b"] == ["missing"]
  raw["c"] = {"shape": [], "dtype": "F32", "data_offsets": [12, 16]}
  assert check()["issues"]["c"] == ["unexpected"]


def test_dtype_mismatches_group_only_comparable_names():
  header = {
    "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
    "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]},
    "c": {"dtype": "BF16", "shape": [2], "data_offsets": [12, 16]},
    "d": {"dtype": "F32", "shape": [1], "data_offsets": [16, 20]},
    "extra": {"dtype": "BF16", "shape": [2], "data_offsets": [20, 24]},
  }
  expected = {
    "a": ([2], "BF16"),
    "b": ([1], "torch.bfloat16"),
    "c": ([3], "F16"),
    "d": ([1], "float32"),
    "missing": ([1], "F16"),
  }
  result = verify.compare_header(json.dumps(header).encode(), expected)
  assert result["dtype_mismatches"] == [
    {"expected": "bfloat16", "stored": "float32", "tensor_count": 2, "storage_bytes": 12},
    {"expected": "float16", "stored": "bfloat16", "tensor_count": 1, "storage_bytes": 4},
  ]
  assert result["issues"]["c"] == ["shape", "dtype"]
  assert result["matched"] == 1 and result["storage_bytes"] == 24
  assert result["unique_params"] is None
  assert result["storage_bytes_by_role"] is None


def test_storage_accounting():
  raw = {
    "embed": {"shape": [2, 3], "dtype": "BF16", "data_offsets": [0, 12]},
    "lm_head": {"shape": [2, 3], "dtype": "BF16", "data_offsets": [12, 24]},
    "bias": {"shape": [2], "dtype": "F32", "data_offsets": [24, 32]},
    "a.weight_scale_inv": {"shape": [1], "dtype": "F32", "data_offsets": [32, 36]},
  }
  specs = {
    "embed": ([2, 3], "BF16"),
    "lm_head": ([2, 3], "BF16"),
    "bias": ([2], "F32"),
    "a.weight_scale_inv": ([1], "F32"),
  }

  def check():
    return verify.compare_header(
      json.dumps(raw).encode(), specs, aliases={"lm_head": "embed"}, buffers={"bias"}
    )

  result = check()
  assert result["storage_bytes"] == 36 and result["unique_params"] == 6
  assert "dtype_mismatches" not in result
  assert result["buffer_bytes"] == 8 and result["quant_aux_bytes"] == 4
  assert result["storage_bytes_by_role"] == {
    "parameters": 12,
    "stored_aliases": 12,
    "buffers": 8,
    "quant_aux": 4,
    "mtp_parameters": 0,
  }
  untied = verify.compare_header(json.dumps(raw).encode(), specs, buffers={"bias"})
  assert untied["storage_bytes_by_role"] == dict(
    result["storage_bytes_by_role"], parameters=24, stored_aliases=0
  )
  raw["a.weight_scale_inv"]["data_offsets"][1] = 35
  assert check()["issues"] == {"a.weight_scale_inv": ["bytes"]}
  del raw["a.weight_scale_inv"]
  assert check()["unique_params"] is None
  assert check()["quant_aux_bytes"] is None
  assert check()["storage_bytes_by_role"] is None
  with pytest.raises(ValueError, match="alias"):
    verify.compare_header(json.dumps(raw).encode(), specs, aliases={"lm_head": "bias"})


@pytest.mark.parametrize("family", ["deepseek_v3", "deepseek_v32"])
def test_deepseek_fp8_scope(pair, family):
  import hashlib
  import math

  import torch
  from test_sharded_headers import deepseek_release
  from transformers import AutoConfig, AutoModelForCausalLM

  indexed = family == "deepseek_v32"
  task = "DeepseekV32ForCausalLM" if indexed else "DeepseekV3ForCausalLM"
  quant = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
  }
  cfg = {
    "architectures": [task],
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_hidden_layers": 2,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "intermediate_size": 256,
    "vocab_size": 256,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "num_nextn_predict_layers": 1,
    "q_lora_rank": 32,
    "kv_lora_rank": 128,
    "qk_rope_head_dim": 8,
    "qk_nope_head_dim": 16,
    "v_head_dim": 16,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "dtype": "bfloat16",
    "n_group": 1,
    "topk_group": 1,
  }
  if indexed:
    quant.update(scale_fmt="ue8m0")
    cfg.update(index_n_heads=2, index_head_dim=16, index_topk=8)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(family, **cfg))
  tensors = deepseek_release(model)
  buffers = [k for k in tensors if k.endswith("correction_bias")]
  cfg.update(model_type=family, quantization_config=quant)
  _, doc = pair
  item = doc["components"][0]
  item.update(model_type=family, resolved_class=task)
  unique = sum(p.numel() for p in model.parameters())
  item["parameters"]["unique"] = unique
  doc["identity"]["model_id"] = doc["identity"]["source"] = "test/fp8"

  def check(data, *, changes=None, owners=buffers, aliases=None):
    raw = json.dumps({**cfg, **(changes or {})}, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    doc["identity"].update(raw_config_sha256=digest, config_sha256=digest)
    rows = {}
    offset = 0
    for name, (shape, dtype) in data.items():
      end = offset + math.prod(shape) * {"F8_E4M3": 1, "BF16": 2, "F32": 4}[dtype]
      rows[name] = {"shape": shape, "dtype": dtype, "data_offsets": [offset, end]}
      offset = end
    header = json.dumps(rows).encode()
    spec = {
      "component": "text",
      "sha256": hashlib.sha256(header).hexdigest(),
      "tensors": data,
      "buffers": owners,
      "aliases": aliases,
    }
    lock = {"model_id": "test/fp8", "revision": "a" * 40, "raw_sha256": digest, "header": spec}
    return verify.verify_sources(raw, doc, "text", lock, header)["checkpoint"]

  result = check(tensors)
  assert result["status"] == "matched_inventory" and result["unique_params"] == unique
  assert check(tensors, changes={"num_local_experts": 4}) == result
  count = cfg.pop("n_routed_experts")
  assert check(tensors, changes={"num_local_experts": count}) == result
  if indexed:
    assert check(tensors, changes={"num_experts": count}) == result
    with pytest.raises(ValueError, match="num_experts"):
      check(tensors, changes={"num_local_experts": count, "num_experts": 2})
  else:
    with pytest.raises(ValueError, match="n_routed_experts"):
      check(tensors, changes={"num_experts": count})
  with pytest.raises(ValueError, match="n_routed_experts"):
    check(tensors, changes={"num_experts": None})
  cfg["n_routed_experts"] = count
  if indexed:
    from llm_dag_tracer.deepseek_fp8 import verify_storage

    for schedule in (None, ["dense", "sparse"]):
      assert check(tensors, changes={"mlp_layer_types": schedule, "num_experts": 4}) == result
    with pytest.raises(ValueError, match=r"mlp_layer_types\[0\]"):
      check(tensors, changes={"mlp_layer_types": ["sparse", "dense"]})
    # Direct header checks also accept raw input without constructing a config.
    for schedule in (["dense"], ["dense", "sparse", "sparse"], "dense", ["dense", "unknown"]):
      with pytest.raises(ValueError, match="mlp_layer_types"):
        verify_storage(dict(cfg, mlp_layer_types=schedule), tensors)
    with pytest.raises(ValueError, match="num_experts"):
      check(tensors, changes={"num_experts": 2})
  else:
    # V3 ignores both extras and dispatches by first_k_dense_replace.
    assert (
      check(tensors, changes={"mlp_layer_types": ["sparse", "dense"], "num_experts": 2}) == result
    )
  with pytest.raises(ValueError, match="num_local_experts"):
    check(tensors, changes={"num_local_experts": 2})
  assert result["buffer_bytes"] == 32 and result["mtp"]["buffer_bytes"] == 16
  sizes = result["storage_bytes_by_role"]
  assert sum(sizes.values()) == result["storage_bytes"]
  assert sizes["buffers"] == 32 and sizes["quant_aux"] == result["quant_aux_bytes"]
  for predictor, role in ((True, "mtp_parameters"), (False, "parameters")):
    assert sizes[role] == sum(
      math.prod(shape) * {"F8_E4M3": 1, "BF16": 2, "F32": 4}[dtype]
      for name, (shape, dtype) in tensors.items()
      if name.startswith("model.layers.2.") == predictor
      and not name.endswith(("correction_bias", "_inv"))
    )
  native = {
    "all_shards_parsed": True,
    "quant_aux_tensor_count": sum(k.endswith("_scale_inv") for k in tensors),
    "quant_aux_bytes": result["quant_aux_bytes"],
    "quant_aux_elements": result["quant_aux_bytes"] // 4,
  }
  trace = item["traces"][0]
  original = trace["weights"]
  trace["weights"] = native
  assert check(tensors)["status"] == "matched_inventory"
  for field in ("quant_aux_tensor_count", "quant_aux_bytes", "quant_aux_elements"):
    trace["weights"] = {**native, field: native[field] + 1}
    with pytest.raises(ValueError, match=field):
      check(tensors)
  trace["weights"] = original
  assert result["mtp"]["elements"] == sum(
    math.prod(v[0])
    for k, v in tensors.items()
    if k.startswith("model.layers.2.") and not k.endswith(("correction_bias", "_inv"))
  )
  scale = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv"
  assert tensors[scale] == [[2, 1], "F32"]
  # Mutate the lock and header together. Merely comparing the two cannot catch these.
  keys = [
    scale,
    "model.layers.1.mlp.experts.3.gate_proj.weight",
    "model.layers.2.eh_proj.weight",
    "model.layers.2.mlp.experts.3.down_proj.weight_scale_inv",
    "model.layers.2.shared_head.head.weight",
  ]
  if indexed:
    keys.extend(
      ["model.layers.0.self_attn.indexer.wk.weight", "model.layers.2.self_attn.indexer.k_norm.bias"]
    )
  for key in keys:
    shape, dtype = tensors[key]
    for bad in (
      None,
      [[shape[0] + 1, *shape[1:]], dtype],
      [shape, "BF16" if dtype != "BF16" else "F32"],
    ):
      changed = tensors.copy()
      if bad is None:
        del changed[key]
      else:
        changed[key] = bad
      with pytest.raises(ValueError, match=key):
        check(changed)
  with pytest.raises(ValueError, match="extra"):
    check({**tensors, "extra.weight_scale_inv": tensors[scale]})
  with pytest.raises(ValueError, match="ownership"):
    check(tensors, owners=buffers[:-1])
  with pytest.raises(ValueError, match="ownership"):
    check(tensors, aliases={"model.layers.2.embed_tokens.weight": "model.embed_tokens.weight"})
  for change in (
    {"num_nextn_predict_layers": True},
    {"num_nextn_predict_layers": 0},
    {"moe_layer_freq": 2},
    {"num_experts_per_tok": 5},
    {"n_shared_experts": 2},
    {"quantization_config": dict(quant, weight_block_size=[64, 128])},
    {"quantization_config": dict(quant, fmt="e5m2")},
    {"quantization_config": None},
  ):
    with pytest.raises(ValueError):
      check(tensors, changes=change)


def test_qwen3_next_mtp_scope(pair):
  import hashlib
  import math

  import torch
  from test_generative_cohort import qwen3_next_config
  from test_sharded_headers import qwen_next_release
  from transformers import AutoModelForCausalLM

  cfg = qwen3_next_config()
  cfg.attention_bias = False
  cfg.dtype = torch.bfloat16
  cfg.architectures = ["Qwen3NextForCausalLM"]
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  unique = sum(p.numel() for p in model.parameters())
  tensors = qwen_next_release(model)
  mtp = {k: v for k, v in tensors.items() if k.startswith("mtp.")}
  extra = sum(math.prod(v[0]) for v in mtp.values())
  _, doc = pair
  item = doc["components"][0]
  item.update(model_type=cfg.model_type, resolved_class=cfg.architectures[0])
  item["parameters"]["unique"] = unique
  doc["identity"]["model_id"] = doc["identity"]["source"] = "test/qwen-next"

  def check(data, *, changes=None, **options):
    config = {**cfg.to_dict(), **(changes or {})}
    config.pop("_name_or_path", None)
    config.pop("_commit_hash", None)
    raw = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    doc["identity"].update(raw_config_sha256=digest, config_sha256=digest)
    rows = {}
    offset = 0
    for name, (shape, dtype) in data.items():
      end = offset + math.prod(shape) * (2 if dtype == "BF16" else 4)
      rows[name] = {"shape": shape, "dtype": dtype, "data_offsets": [offset, end]}
      offset = end
    header = json.dumps(rows).encode()
    spec = dict(
      component="text", sha256=hashlib.sha256(header).hexdigest(), tensors=data, **options
    )
    lock = {
      "model_id": "test/qwen-next",
      "revision": "a" * 40,
      "raw_sha256": digest,
      "header": spec,
    }
    return verify.verify_sources(raw, doc, "text", lock, header)["checkpoint"]

  base = {k: v for k, v in tensors.items() if k not in mtp}
  assert check(base)["status"] == "matched_inventory"
  assert check(base)["storage_bytes_by_role"]["mtp_parameters"] == 0
  result = check(tensors)
  assert result["status"] == "matched_inventory"
  assert result["matched"] == len(tensors) and result["unique_params"] == unique
  assert result["mtp"] == {"tensors": len(mtp), "elements": extra, "storage_bytes": 2 * extra}
  assert result["storage_bytes"] == 2 * (unique + extra)
  assert result["storage_bytes_by_role"] == {
    "parameters": 2 * unique,
    "stored_aliases": 0,
    "buffers": 0,
    "quant_aux": 0,
    "mtp_parameters": 2 * extra,
  }
  assert result["buffer_bytes"] == result["quant_aux_bytes"] == 0
  item["parameters"]["unique"] += extra
  assert check(tensors)["status"] == "conflict"
  item["parameters"]["unique"] = unique
  # Even when lock and header agree, the predictor must have exactly the declared geometry.
  last = "mtp.layers.0.mlp.experts.3.down_proj.weight"
  for key in (last, "mtp.layers.0.self_attn.q_proj.weight", "mtp.fc.weight"):
    shape, dtype = tensors[key]
    for bad in (None, [shape[::-1], dtype], [shape, "F32"]):
      changed = tensors.copy()
      if bad is None:
        del changed[key]
      else:
        changed[key] = bad
      with pytest.raises(ValueError, match=key):
        check(changed)
  with pytest.raises(ValueError, match="mtp.extra"):
    check({**tensors, "mtp.extra": tensors[last]})
  with pytest.raises(ValueError, match="MTP"):
    check(tensors, buffers=[last])
  with pytest.raises(ValueError, match="MTP"):
    check(tensors, aliases={last: last.replace("mtp.", "model.")})
  for value in (True, 0, 2):
    with pytest.raises(ValueError, match="MTP"):
      check(tensors, changes={"num_nextn_predict_layers": value})
  with pytest.raises(ValueError, match="MTP"):
    check(base, changes={"num_nextn_predict_layers": 1})
  with pytest.raises(ValueError, match="num_experts_per_tok"):
    check(tensors, changes={"num_experts_per_tok": 5})
  for changes in ({"decoder_sparse_step": 2}, {"num_key_value_heads": 3}):
    with pytest.raises(ValueError, match="MTP"):
      check(tensors, changes=changes)
  item["resolved_class"] = "Qwen3ForCausalLM"
  with pytest.raises(ValueError, match="MTP"):
    check(tensors)


def test_source_combination(pair):
  import hashlib

  cfg, doc = pair
  raw = json.dumps(cfg).encode()
  header = b'{"w":{"shape":[2],"dtype":"F32","data_offsets":[0,8]}}'
  spec = {
    "component": "text",
    "sha256": hashlib.sha256(header).hexdigest(),
    "tensors": {"w": [[2], "F32"]},
  }
  lock = {
    "model_id": "Qwen/Qwen3-8B",
    "revision": "a" * 40,
    "raw_sha256": hashlib.sha256(raw).hexdigest(),
    "header": spec,
  }

  def check():
    return verify.verify_sources(raw, doc, "text", lock, header)

  assert verify.verify_sources(raw, doc, "text")["checkpoint"]["status"] == "absent"
  result = check()
  assert result["checkpoint"]["status"] == "conflict"
  assert result["checkpoint"]["unique_params"] == 2
  doc["components"][0]["parameters"]["unique"] = 2
  assert check()["checkpoint"]["status"] == "matched_inventory"
  spec["tensors"]["w"][1] = "BF16"
  assert check()["checkpoint"]["issues"] == {"w": ["dtype"]}
  with pytest.raises(ValueError, match="header"):
    verify.verify_sources(raw, doc, "text", lock, header + b" ")
  spec["component"] = "vision"
  with pytest.raises(ValueError, match="component"):
    check()


@pytest.mark.parametrize(
  "declarations", [{}, {"torch_dtype": "bfloat16"}, {"dtype": "float16", "torch_dtype": "bfloat16"}]
)
def test_storage_mismatch_preserves_declarations_and_mode_overrides(pair, declarations):
  import hashlib

  cfg, doc = pair
  cfg.pop("torch_dtype")
  cfg.update(declarations)
  raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
  digest = hashlib.sha256(raw).hexdigest()
  doc["identity"].update(raw_config_sha256=digest, config_sha256=digest)
  item = doc["components"][0]
  item["parameters"]["unique"] = 2
  item["traces"][0]["dtype"] = "float32"
  item["traces"][0]["cache"]["total_bytes_per_token"] = 294912
  for tensor in item["traces"][0]["inputs"] + item["traces"][0]["outputs"]:
    if tensor["name"].startswith(("past_", "present_")):
      tensor["dtype"] = "float32"
  add_causal_prompt(pair).update(dtype="bfloat16", folded=item["traces"][0]["folded"])
  header = b'{"w":{"shape":[2],"dtype":"F32","data_offsets":[0,8]}}'
  lock = {
    "model_id": doc["identity"]["model_id"],
    "revision": "a" * 40,
    "raw_sha256": digest,
    "header": {
      "component": "text",
      "sha256": hashlib.sha256(header).hexdigest(),
      "tensors": {"w": [[2], "BF16"]},
    },
  }
  result = verify.verify_sources(raw, doc, "text", lock, header)
  storage = result["checkpoint"]
  assert storage["declared_dtypes"] == {"/" + k: v for k, v in declarations.items()}
  assert storage["trace_dtypes"] == {"decode": "float32", "prefill": "bfloat16"}
  assert storage["status"] == "mismatch" and storage["unique_params"] is None
  assert verify.evaluate(result, strict=True, checkpoint="inventory")["failures"] == [
    "checkpoint",
    "checkpoint:inventory",
    "field:tie_word_embeddings",
    "field:unique",
  ]


def test_header_scope_and_graph_inventory_are_bound_per_mode(pair):
  import hashlib

  cfg, doc = pair
  raw = json.dumps(cfg).encode()
  revision = "a" * 40
  doc["identity"]["source_revision"] = revision
  header = b'{"w":{"shape":[2],"dtype":"F32","data_offsets":[0,8]}}'
  inventory = hashlib.sha256(b'["w","float32",[2],8]\n').hexdigest()
  spec = {
    "component": "text",
    "sha256": hashlib.sha256(header).hexdigest(),
    "tensors": {"w": [[2], "F32"]},
    "revision": revision,
  }
  lock = {
    "model_id": doc["identity"]["model_id"],
    "revision": revision,
    "raw_sha256": hashlib.sha256(raw).hexdigest(),
    "header": spec,
  }
  text = doc["components"][0]
  text["parameters"]["unique"] = 2
  weights = {"status": "legacy", "header_sha256": inventory, "all_shards_parsed": True}
  text["traces"] = [{"mode": m, "weights": weights.copy()} for m in ("prefill", "decode")]
  vision_header = b'{"v":{"shape":[2],"dtype":"BF16","data_offsets":[0,4]}}'
  vision_inventory = hashlib.sha256(b'["v","bfloat16",[2],4]\n').hexdigest()
  vision_spec = {
    "component": "vision",
    "sha256": hashlib.sha256(vision_header).hexdigest(),
    "tensors": {"v": [[2], "BF16"]},
  }
  doc["components"].append(
    dict(
      text,
      id="vision",
      traces=[{"mode": "prefill", "weights": dict(weights, header_sha256=vision_inventory)}],
    )
  )

  def check(**changes):
    return verify.verify_sources(raw, doc, "text", {**lock, "header": {**spec, **changes}}, header)

  assert check()["checkpoint"]["status"] == "matched_inventory"
  vision = verify.verify_sources(raw, doc, "vision", dict(lock, header=vision_spec), vision_header)
  assert vision["checkpoint"]["status"] == "matched_inventory"
  assert vision["checkpoint"]["header_sha256"] == vision_inventory
  for key, value in [("revision", "b" * 40), ("model_id", "other/repo"), ("component", "vision")]:
    with pytest.raises(ValueError, match=key):
      check(**{key: value})
  for trace in text["traces"]:
    trace["weights"]["header_sha256"] = vision_inventory
    with pytest.raises(ValueError, match=trace["mode"]):
      check()
    trace["weights"]["header_sha256"] = inventory
  assert verify.verify_sources(raw, doc, "text", lock)["checkpoint"]["status"] == "absent"


@pytest.mark.parametrize(
  "field",
  [
    "total_bytes",
    "total_params",
    "total_tensors",
    "dtype_breakdown",
    "num_shards",
    "parsed_shards",
  ],
)
def test_pinned_storage_claims_require_more_than_a_matching_digest(pair, field):
  import hashlib

  cfg, doc = pair
  raw = json.dumps(cfg).encode()
  header = b'{"w":{"shape":[2],"dtype":"F16","data_offsets":[0,4]}}'
  lock = {
    "model_id": doc["identity"]["model_id"],
    "revision": "a" * 40,
    "raw_sha256": hashlib.sha256(raw).hexdigest(),
    "header": {
      "component": "text",
      "sha256": hashlib.sha256(header).hexdigest(),
      "tensors": {"w": [[2], "F16"]},
    },
  }
  item = doc["components"][0]
  item["parameters"]["unique"] = 2
  stats = [{"dtype": "float16", "tensor_count": 1, "param_count": 2, "bytes": 4}]
  weights = {
    "status": "complete",
    "all_shards_parsed": True,
    "header_sha256": hashlib.sha256(b'["w","float16",[2],4]\n').hexdigest(),
    "total_params": 2,
    "total_bytes": 4,
    "total_tensors": 1,
    "num_shards": 1,
    "parsed_shards": 1,
    "dtype_breakdown": stats,
  }
  item["traces"] = [{"mode": m, "weights": weights.copy()} for m in ("prefill", "decode")]
  assert (
    verify.verify_sources(raw, doc, "text", lock, header)["checkpoint"]["status"]
    == "matched_inventory"
  )
  bad = item["traces"][1]["weights"]
  bad[field] = [dict(stats[0], dtype="bfloat16")] if field == "dtype_breakdown" else 42
  with pytest.raises(ValueError, match=f"text/decode.*{field}"):
    verify.verify_sources(raw, doc, "text", lock, header)
  bad.update(all_shards_parsed=False, status="incomplete_shards")
  assert verify.verify_sources(raw, doc, "text", lock, header)["native_header_sha256"] is None


def test_pinned_shards_require_exact_membership_and_one_revision(pair, tmp_path):
  import hashlib

  cfg, doc = pair
  raw = json.dumps(cfg).encode()
  revision = "f" * 40
  index = tmp_path / "model.safetensors.index.json"
  parts = ["a.safetensors", "b.safetensors"]
  spec = {"component": "text", "shards": {}, "tensors": {"a": [[2], "F32"], "b": [[2], "F32"]}}
  lock = {
    "model_id": doc["identity"]["model_id"],
    "revision": revision,
    "raw_sha256": hashlib.sha256(raw).hexdigest(),
    "header": spec,
  }
  doc["components"][0]["parameters"]["unique"] = 4

  def write_index(weight_map, **metadata):
    data = json.dumps({"weight_map": weight_map, "metadata": metadata}).encode()
    index.write_bytes(data)
    spec["sha256"] = hashlib.sha256(data).hexdigest()

  def write_shard(part, key, shape=None):
    data = json.dumps(
      {key: {"shape": shape or [2], "dtype": "F32", "data_offsets": [0, 8]}}
    ).encode()
    (tmp_path / part).write_bytes(len(data).to_bytes(8, "little") + data)
    spec["shards"][part] = {"revision": revision, "sha256": hashlib.sha256(data).hexdigest()}

  def check():
    return verify.verify_sources(raw, doc, "text", lock, index)["checkpoint"]

  write_index(dict(zip("ab", parts, strict=True)))
  for part, key in zip(parts, "ab", strict=True):
    write_shard(part, key)
  assert check()["status"] == "matched_inventory"
  assert check()["storage_bytes"] == 16
  assert "index_bytes_per_element" not in check()
  mapping = dict(zip("ab", parts, strict=True))
  for total in (0, 7, 8, 9, 15, 17):
    write_index(mapping, total_size=total)
    report = verify.verify_sources(raw, doc, "text", lock, index)
    result = report["checkpoint"]
    assert result["status"] == "conflict"
    assert result["index_total_size"] == total and result["storage_bytes"] == 16
    assert result.get("index_bytes_per_element") == (2 if total == 8 else None)
    assert result["unique_params"] == 4 and not result["issues"]
    assert verify.evaluate(report, strict=True, checkpoint="inventory")["failures"] == [
      "checkpoint",
      "checkpoint:inventory",
      "field:tie_word_embeddings",
      "field:unique",
    ]
  write_index(mapping, total_size=8)
  write_shard(parts[1], "b", [1, 2])
  result = check()
  assert result["issues"] == {"b": ["shape"]} and result["index_total_size"] == 8
  assert "index_bytes_per_element" not in result
  assert result["status"] == "mismatch" and result["unique_params"] is None
  write_shard(parts[1], "b")
  for bad in (16.5, True, -1, None, "16.0"):
    write_index(mapping, total_size=bad)
    with pytest.raises(ValueError, match="total_size"):
      check()
  for total in (16, "16"):
    write_index(mapping, total_size=total)
    assert check()["status"] == "matched_inventory"
    assert "index_bytes_per_element" not in check()
  trace = doc["components"][0]["traces"][0]
  original = trace["weights"]
  trace["weights"] = {"all_shards_parsed": True, "num_shards": 2, "parsed_shards": 2}
  assert check()["status"] == "matched_inventory"
  trace["weights"].update(num_shards=1, parsed_shards=1)
  with pytest.raises(ValueError, match="num_shards"):
    check()
  trace["weights"] = original
  index.write_bytes(index.read_bytes() + b" ")
  with pytest.raises(ValueError, match="index digest"):
    check()
  write_index(dict(zip("ab", reversed(parts), strict=True)))
  with pytest.raises(ValueError, match="indexed shard"):
    check()
  write_index(dict(zip("ab", parts, strict=True)))
  write_shard(parts[1], "a")
  with pytest.raises(ValueError, match="indexed shard"):
    check()
  write_shard(parts[1], "b", [1, 2])
  assert check()["issues"] == {"b": ["shape"]}
  write_shard(parts[1], "b")
  spec["shards"][parts[1]]["revision"] = "a" * 40
  with pytest.raises(ValueError, match="revision"):
    check()
  write_shard(parts[1], "b")
  spec["shards"][parts[1]]["sha256"] = "a" * 64
  with pytest.raises(ValueError, match="shard digest"):
    check()
  del spec["shards"][parts[1]]
  with pytest.raises(ValueError, match="shard set"):
    check()
  write_shard(parts[1], "b")
  del spec["tensors"]["b"]
  assert check()["issues"] == {"b": ["unexpected"]}
  (tmp_path / parts[1]).unlink()
  with pytest.raises(ValueError, match="missing shard"):
    check()


def test_indexed_mlp_partition_without_headers():
  import hashlib

  import torch
  import transformers as tf

  cfg = {
    "model_type": "deepseek_v32",
    "num_hidden_layers": 4,
    "first_k_dense_replace": 2,
    "mlp_layer_types": ["dense", "dense", "sparse", "sparse"],
  }
  layers = [
    {"stack": "layers", "index": i, "representative": i // 2, "type": "indexed_attention"}
    for i in range(4)
  ]
  trace = {"mode": "prefill", "folded": True, "cache_len": 0, "inputs": [], "outputs": []}
  item = {"id": "text", "model_type": "deepseek_v32", "layers": layers, "traces": [trace]}
  doc = {
    "components": [item],
    "provenance": {"transformers_version": tf.__version__},
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }

  def check():
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    doc["identity"] = {
      "config_origin": "declared",
      "config_sha256": hashlib.sha256(raw).hexdigest(),
    }
    report = verify.verify_sources(raw, doc, "text")
    row = next(r for r in report["rows"] if r["field"] == "mlp_partition")
    failures = verify.evaluate(report, strict=True, fields=("mlp_partition",))["failures"]
    assert ("field:mlp_partition" in failures) == (row["status"] != "match")
    with torch.device("meta"):
      model = tf.AutoModelForCausalLM.from_config(tf.DeepseekV32Config.from_dict(cfg))
    rows = {r["field"]: r for r in verify.compare_framework_fields(model, doc, "text")}
    assert rows["layer_types"]["status"] == "match"
    other = rows["mlp_partition"]
    assert other["status"] == row["status"] and other.get("indices") == row.get("indices")
    return row

  assert check()["status"] == "match"
  cfg["mlp_layer_types"] = ["dense", "sparse", "dense", "sparse"]
  assert check()["indices"] == [1, 2]
  layers[1]["representative"], layers[2]["representative"] = 1, 0
  assert check()["status"] == "match"
  source = "/components/0/layers/1/representative"
  doc["evidence"][source] = {"state": "unknown"}
  assert check()["status"] == "unknown"
  doc["evidence"][source] = {"state": "conflict"}
  assert check()["status"] == "conflict"
  del doc["evidence"][source]
  trace["folded"] = False
  assert check()["reason"] == "inconsistent_layer_folding"
  del trace["folded"]
  assert check()["status"] == "unknown"
  trace["folded"] = True
  item["traces"] = []
  assert check()["status"] == "unknown"
  item["traces"] = [trace]
  doc["evidence"]["/components/0/traces/0/folded"] = {"state": "unknown"}
  assert check()["status"] == "unknown"
  doc["evidence"]["/components/0/traces/0/folded"] = {"state": "conflict"}
  assert check()["status"] == "conflict"
  del doc["evidence"]["/components/0/traces/0/folded"]
  assert check()["status"] == "match"
  del layers[1]["representative"]
  assert check()["status"] == "unknown"
  layers[1]["representative"] = True
  assert check()["indices"] == [1]
  del cfg["mlp_layer_types"]
  layers[1]["representative"] = 1
  assert check()["indices"] == [1, 2]
  for layer in layers:
    del layer["representative"]
  trace["folded"] = False
  assert check()["status"] == "unknown"
  trace["folded"] = True
  assert check()["status"] == "unknown"
  del trace["folded"]
  assert check()["status"] == "unknown"
  for invalid in (["sparse"], ["dense"] * 3 + ["other"]):
    with pytest.raises(ValueError, match="mlp_layer_types"):
      fields((dict(cfg, mlp_layer_types=invalid), doc))
  assert "mlp_partition" not in fields((dict(cfg, model_type="deepseek_v3"), doc))


@pytest.mark.parametrize("folded", [True, False])
def test_indexed_cache_report_requires_the_original_history(folded):
  import hashlib

  cfg = {
    "model_type": "deepseek_v32",
    "num_hidden_layers": 2,
    "hidden_size": 32,
    "kv_lora_rank": 8,
    "qk_rope_head_dim": 4,
    "index_head_dim": 8,
  }
  raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
  cache = {
    "cache_kind": "mla_compressed",
    "total_bytes_per_token": 80,
    "total_elems_per_token": 40,
    "per_layer_elems_per_token": [20, 20],
    "fixed_state_bytes": 0,
  }
  trace = {
    "mode": "decode",
    "cache_len": 5,
    "batch_size": 2,
    "seq_len": 1,
    "dtype": "bfloat16",
    "folded": folded,
    "cache": cache,
  }
  layers = [{"index": i, "type": "indexed_attention"} for i in range(2)]
  if folded:
    for layer in layers:
      layer["representative"] = 0
  for key, prefix, length in (("inputs", "past", 5), ("outputs", "present", 6)):
    trace[key] = [
      {"name": f"{prefix}_{kind}_{i}", "shape": shape, "dtype": "bfloat16"}
      for i in range(1 if folded else 2)
      for kind, shape in (
        ("kv_latent", [2, 1, length, 8]),
        ("k_rope", [2, 1, length, 4]),
        ("indexer", [2, length, 8]),
      )
    ]
  item = {
    "id": "text",
    "model_type": "deepseek_v32",
    "layers": layers,
    "traces": [trace],
    "architecture": {"num_hidden_layers": 2, "hidden_size": 32},
  }
  doc = {
    "identity": {"config_origin": "declared", "config_sha256": hashlib.sha256(raw).hexdigest()},
    "components": [item],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }

  def check(strict=True):
    result = verify.verify_sources(raw, doc, "text")
    return verify.evaluate(result, strict=strict, modes=(trace["mode"],))

  assert check()["passed"]
  layers[0]["index"] = False
  assert check()["failures"] == ["field:indexed_cache"]
  layers[0]["index"] = 0
  if folded:
    layers[0]["representative"] = False
    assert check()["failures"] == ["field:indexed_cache"]
    layers[0]["representative"] = 0
  trace["seq_len"] = 2
  assert check()["failures"] == ["field:indexed_cache"]
  trace["seq_len"] = 1
  key = "/components/0/traces/0/inputs"
  doc["evidence"][key] = {"state": "unknown", "reason": "unavailable_metadata"}
  assert check()["failures"] == ["field:indexed_cache"]
  assert check(False)["passed"]
  del doc["evidence"][key]
  trace["inputs"].append(trace["inputs"][-1])
  assert check()["failures"] == ["field:indexed_cache"]
  trace["inputs"].pop()
  past = trace["inputs"].pop()
  assert check()["failures"] == ["field:indexed_cache"]
  trace["inputs"].append(past)
  state = trace["outputs"][-1]
  for key, value in (("shape", [2, 8, 6]), ("name", "present_indexer_42"), ("dtype", "float16")):
    original = state[key]
    state[key] = value
    assert check()["failures"] == ["field:indexed_cache"]
    state[key] = original
  for key, value in (
    ("total_bytes_per_token", 48),
    ("per_layer_elems_per_token", [19, 21]),
    ("total_elems_per_token", 24),
    ("fixed_state_bytes", 8),
    ("fixed_state_bytes", False),
    ("per_layer_elems_per_token", [20, 20.0]),
  ):
    original = cache[key]
    cache[key] = value
    assert check()["failures"] == ["field:indexed_cache"]
    cache[key] = original
  assert check()["passed"]
  del trace["cache"]
  assert check()["failures"] == ["field:indexed_cache"]
  assert check(False)["passed"]
  trace["mode"] = "prefill"
  assert check()["failures"] == ["field:cache_len", "field:prefill_state"]
  trace["cache_len"] = 0
  assert check()["failures"] == ["field:prefill_state"]
  trace.update(inputs=[], outputs=[])
  assert check()["passed"]


@pytest.mark.parametrize(
  "key,edit",
  [
    ("outputs", {"shape": [1, 14, 151936]}),
    ("outputs", {"shape": [2, 1, 151936]}),
    ("outputs", {"shape": [1, 1, 151935]}),
    ("outputs", {"dtype": "int64"}),
    ("outputs", {"name": "last_hidden_state"}),
    ("inputs", {"shape": [1, 14]}),
    ("inputs", {"dtype": "float32"}),
  ],
)
def test_decode_output_contract(pair, key, edit):
  cfg, doc = pair
  raw = json.dumps(cfg).encode()
  item = doc["components"][0]
  trace = item["traces"][0]

  def check(strict=True):
    return verify.evaluate(verify.verify_sources(raw, doc, "text"), strict=strict)

  trace["outputs"][0]["dtype"] = "float32"  # A reduced-precision model can promote logits.
  assert check()["passed"]
  tensor = trace[key][0]
  trace[key][0] = {**tensor, **edit}
  assert not check()["passed"]
  trace[key][0] = tensor
  trace[key].append(tensor.copy())
  assert not check()["passed"]
  trace[key].pop()
  trace[key].pop(0)
  assert not check()["passed"]
  assert check(False)["passed"]


def add_causal_prompt(pair):
  cfg, doc = pair
  trace = text_prefill("logits", [2, 7, cfg["vocab_size"]], seq_len=7)
  doc["components"][0]["traces"].append(trace)
  doc["evidence"]["/components/0/traces/1"] = doc["evidence"]["/components/0/traces/0"].copy()
  return trace


@pytest.mark.parametrize(
  "field,side,index,change",
  [
    ("prefill_input", "inputs", 0, {"shape": [7, 2]}),
    ("prefill_input", "inputs", 0, {"dtype": "int32"}),
    ("prefill_mask", "inputs", 1, {"shape": [2, 1]}),
    ("prefill_mask", "inputs", 1, {"name": "position_ids"}),
    ("prefill_mask", "inputs", 1, {"dtype": "bool"}),
    ("prefill_output", "outputs", 0, {"shape": [2, 1, 151936]}),
    ("prefill_output", "outputs", 0, {"shape": [2, -1, 151935]}),
    ("prefill_output", "outputs", 0, {"name": "last_hidden_state"}),
    ("prefill_output", "outputs", 0, {"dtype": "int64"}),
  ],
)
def test_causal_prefill_rejects_only_the_changed_port(pair, field, side, index, change):
  cfg, doc = pair
  trace = add_causal_prompt(pair)

  def check(strict):
    return verify.evaluate(
      verify.verify_sources(json.dumps(cfg).encode(), doc, "text"), strict=strict
    )

  assert check(True)["passed"]
  tensor = trace[side][index]
  trace[side][index] = {**tensor, **change}
  assert check(False)["failures"] == ["field:" + field]
  trace[side][index] = tensor
  tensor["shape"][1] = -1
  assert check(False)["passed"]
  assert check(True)["failures"] == ["field:" + field]
  assert fields(pair)[field]["status"] == "unknown"


def test_causal_prefill_binds_nested_vocabulary_and_order(pair):
  cfg, doc = pair
  trace = add_causal_prompt(pair)
  nested = ({"vocab_size": 17, "text_config": cfg}, doc)
  row = fields(nested)["prefill_output"]
  assert row["status"] == "match" and row["source"] == "/text_config/vocab_size"
  del cfg["vocab_size"]
  assert fields(nested)["prefill_output"]["status"] == "unknown"
  trace["outputs"][0]["shape"][0] = 1
  assert fields(nested)["prefill_output"]["status"] == "mismatch"
  trace["inputs"].reverse()
  assert fields(nested)["prefill_input"]["status"] == "mismatch"
  trace["inputs"].reverse()
  mask = trace["inputs"].pop()
  assert fields(nested)["prefill_mask"]["status"] == "unknown"
  trace["inputs"].extend([mask, mask])
  assert fields(nested)["prefill_mask"]["status"] == "mismatch"
  trace["inputs"].pop()
  trace["outputs"].append({"name": "hidden", "shape": [2, 7, 4096], "dtype": "float32"})
  trace["outputs"][0]["shape"][0] = 2
  assert fields(nested)["prefill_output"]["status"] == "mismatch"
  doc["evidence"]["/components/0/traces/1/inputs"] = {"state": "unknown"}
  assert fields(nested)["prefill_input"]["status"] == "unknown"


def test_causal_prefill_distinguishes_gpt2_and_pooled_backbones(pair):
  cfg, doc = pair
  add_causal_prompt(pair)
  item = doc["components"][0]
  cfg["architectures"] = ["GPT2LMHeadModel"]
  item["resolved_class"] = "GPT2LMHeadModel"
  assert fields(pair)["prefill_output"]["status"] == "match"
  item.update(resolved_class="GPT2Model", pooling="lasttoken")
  assert "prefill_output" not in fields(pair)
  assert "decode_output" in fields(pair)
  item["resolved_class"] = "GPT2LMHeadModel"
  assert "prefill_output" in fields(pair)


@pytest.mark.parametrize(
  "suffix,field",
  [
    ("1/outputs/0/shape/2", "prefill_output"),
    ("1/inputs/1/name", "prefill_mask"),
    ("0/inputs/2/dtype", "decode_position"),
    ("0/outputs/0/shape", "decode_output"),
    ("0/inputs/3/dtype", "cache_input"),
    ("0/outputs/1/shape/3", "cache_output"),
    ("0/outputs/2/name", "cache_output"),
    ("0/cache/per_layer_elems_per_token/35", "cache_storage"),
    ("0/cache/total_bytes_per_token", "cache_storage"),
  ],
)
def test_causal_descendant_proof(pair, suffix, field):
  cfg, doc = pair
  add_causal_prompt(pair)
  key = "/components/0/traces/" + suffix
  raw = json.dumps(cfg).encode()

  def check():
    return verify.evaluate(verify.verify_sources(raw, doc, "text"), strict=True)

  clean = check()
  assert clean["passed"]
  for evidence in ({"state": "unknown"}, {"state": "known", "sources": []}):
    doc["evidence"][key] = evidence
    assert check()["failures"] == ["field:" + field]
    assert fields(pair)[field]["status"] == "unknown"
  trace = doc["components"][0]["traces"][0]
  if field == "cache_storage":
    trace["cache"]["fixed_state_bytes"] += 1
    assert fields(pair)[field]["status"] == "mismatch"
    trace["cache"]["fixed_state_bytes"] -= 1
  if field == "cache_output":
    trace["outputs"][2]["shape"][0] += 1
    assert fields(pair)[field]["status"] == "mismatch"
    trace["outputs"][2]["shape"][0] -= 1
  del doc["evidence"][key]
  assert check() == clean


@pytest.mark.parametrize(
  "mode,key",
  [
    ("prefill", "mode"),
    ("prefill", "batch_size"),
    ("prefill", "seq_len"),
    ("decode", "mode"),
    ("decode", "batch_size"),
    ("decode", "seq_len"),
    ("decode", "cache_len"),
    ("decode", "dtype"),
    ("decode", "folded"),
  ],
)
def test_causal_request_evidence(pair, mode, key):
  cfg, doc = pair
  add_causal_prompt(pair)
  raw = json.dumps(cfg).encode()

  def check():
    return verify.verify_sources(raw, doc, "text")

  clean = check()
  assert verify.evaluate(clean, strict=True)["passed"]
  i = int(mode == "prefill")
  trace = doc["components"][0]["traces"][i]
  path = f"/components/0/traces/{i}/{key}"
  original = doc["evidence"].get(path)
  # Exercise a direct in-memory override first. The wire reader requires a null value.
  doc["evidence"][path] = {"state": "unknown", "reason": "unavailable_metadata"}
  rows = check()
  assert verify.evaluate(rows)["passed"]
  required = set()
  if key in ("mode", "batch_size", "seq_len"):
    required.update(mode + "_" + role for role in ("input", "mask", "output"))
    if not i:
      required.add("decode_position")
  if key == "cache_len":
    required.update(("decode_mask", "decode_history"))
  if not i and key != "seq_len":
    required.update(("cache_input", "cache_output"))
  if not i and key in ("mode", "dtype"):
    required.add("cache_storage")
  failures = {"field:" + k for k in required}
  assert set(verify.evaluate(rows, strict=True)["failures"]) == failures
  assert all(row["status"] == "unknown" for row in rows["rows"] if row["field"] in required)
  if key not in ("mode", "folded"):
    value = trace[key]
    trace[key] = None
    assert set(verify.evaluate(check(), strict=True)["failures"]) == failures
    trace[key] = value
  trace["outputs"][0]["shape"][-1] += 1
  assert verify.evaluate(check())["failures"] == ["field:" + mode + "_output"]
  trace["outputs"][0]["shape"][-1] -= 1
  if original is None:
    del doc["evidence"][path]
  else:
    doc["evidence"][path] = original
  assert check() == clean


def test_decode_output_requires_one_step_and_known_evidence(pair):
  cfg, doc = pair
  trace = doc["components"][0]["traces"][0]
  trace["seq_len"] = 14
  trace["inputs"][0]["shape"][1] = 14
  trace["outputs"][0]["shape"][1] = 14
  assert fields(pair)["decode_output"]["status"] == "mismatch"
  trace["seq_len"] = trace["inputs"][0]["shape"][1] = trace["outputs"][0]["shape"][1] = 1
  doc["evidence"]["/components/0/traces/0/outputs"] = {"state": "unknown"}
  assert fields(pair)["decode_output"]["status"] == "unknown"
  assert not verify.evaluate(
    verify.verify_sources(json.dumps(cfg).encode(), doc, "text"), strict=True
  )["passed"]


@pytest.mark.parametrize(
  "index,role,edit",
  [
    (1, "mask", {"shape": [1, 13]}),
    (1, "mask", {"shape": [2, -1]}),
    (1, "mask", {"dtype": "float32"}),
    (1, "mask", {"name": "other_mask"}),
    (2, "position", {"shape": [1, 14]}),
    (2, "position", {"shape": [1]}),
    (2, "position", {"dtype": "int32"}),
    (2, "position", {"name": "other_position"}),
  ],
)
def test_decode_context_contract(pair, index, role, edit):
  cfg, doc = pair
  add_causal_prompt(pair)
  trace = doc["components"][0]["traces"][0]
  ports = trace["inputs"]

  def check(strict=True):
    return verify.evaluate(
      verify.verify_sources(json.dumps(cfg).encode(), doc, "text"), strict=strict
    )

  field = "decode_" + role
  assert check()["passed"]
  original = ports[index]
  ports[index] = {**original, **edit}
  assert check(False)["failures"] == ["field:" + field]
  ports.pop(index)
  assert check(False)["passed"]
  assert check()["failures"] == ["field:" + field]
  ports.insert(index, original)
  ports.append(original.copy())
  assert fields(pair)[field]["status"] == "mismatch"
  ports.pop()
  ports[index]["shape"][1] = -1
  assert check(False)["passed"]
  assert check()["failures"] == ["field:" + field]


@pytest.mark.parametrize(
  "side,index,edit",
  [
    ("inputs", 3, {"shape": [1, 9, 13, 128]}),
    ("inputs", 4, {"shape": [1, 8, 12, 128]}),
    ("inputs", 4, {"dtype": "int64"}),
    ("inputs", 3, {"name": "past_key_999"}),
    ("outputs", 1, {"shape": [1, 8, -1, 129]}),
    ("outputs", 2, {"shape": [1, 8, 15, 128]}),
    ("outputs", 1, {"dtype": "float16"}),
    ("outputs", 2, {"shape": [2, 8, 14, 128]}),
    ("outputs", 2, {"shape": [8, 14, 128]}),
  ],
)
def test_cache_port_replay_is_independent_of_reported_kind(pair, side, index, edit):
  cfg, doc = pair
  trace = doc["components"][0]["traces"][0]
  ports = trace[side]
  field = "cache_" + side[:-1]

  def check(strict=True):
    result = verify.verify_sources(json.dumps(cfg).encode(), doc, "text")
    return verify.evaluate(result, strict=strict, fields=("hidden_size",))

  assert check()["passed"]
  original = ports[index]
  ports[index] = {**original, **edit}
  assert check(False)["failures"] == ["field:" + field]
  trace["cache"]["cache_kind"] = "hybrid"
  assert fields(pair)[field]["status"] == "mismatch"
  trace["cache"]["cache_kind"] = "standard_kv"
  ports.pop(index)
  assert check(False)["passed"]
  assert check()["failures"] == ["field:" + field]
  ports.insert(index, original)
  original["shape"][2] = -1
  assert check(False)["passed"]
  assert check()["failures"] == ["field:" + field]


@pytest.mark.parametrize(
  "key,bad",
  [
    ("cache_kind", "hybrid"),
    ("per_layer_elems_per_token", [2047, 2049] + [2048] * 34),
    ("total_elems_per_token", 73727),
    ("total_bytes_per_token", 294912),
    ("fixed_state_bytes", 1),
    ("fixed_state_bytes", False),
    ("per_layer_elems_per_token", [2048.0] * 36),
  ],
)
def test_cache_storage_recounts_every_original_layer(pair, key, bad):
  cfg, doc = pair
  trace = doc["components"][0]["traces"][0]
  cache = trace["cache"]

  def check(strict=True):
    result = verify.verify_sources(json.dumps(cfg).encode(), doc, "text")
    return verify.evaluate(result, strict=strict, fields=("vocab_size",))

  assert check()["passed"]
  trace["batch_size"] = 2
  for tensor in trace["inputs"] + trace["outputs"]:
    tensor["shape"][0] = 2
  assert check()["passed"]
  cache[key] = bad
  assert check(False)["failures"] == ["field:cache_storage"]
  assert fields(pair)["cache_storage"]["measurement"] == key
  cache[key] = None
  assert check(False)["passed"]
  assert check()["failures"] == ["field:cache_storage"]
  cache["fixed_state_bytes"] = 10
  assert check(False)["failures"] == ["field:cache_storage"]
  trace["cache"] = None
  assert check(False)["passed"]
  assert check()["failures"] == ["field:cache_storage"]


def test_cache_storage_requires_independent_geometry(pair):
  cfg, doc = pair
  trace = doc["components"][0]["traces"][0]
  del cfg["num_key_value_heads"]
  assert fields(pair)["cache_storage"]["status"] == "unknown"
  cfg["num_key_value_heads"] = 8
  trace["dtype"] = "float32"
  row = fields(pair)["cache_storage"]
  assert row["status"] == "mismatch"
  assert row["expected"]["total_bytes_per_token"] == 294912
  trace["cache"]["total_bytes_per_token"] = 294912
  assert fields(pair)["cache_storage"]["status"] == "match"
  trace["dtype"] = None
  assert fields(pair)["cache_storage"]["status"] == "unknown"


@pytest.mark.parametrize("history", [4, 5, 6, 13])
def test_cache_window_uses_source_schedule_per_owner(pair, history):
  cfg, doc = pair
  cfg.update(use_sliding_window=True, sliding_window=6, max_window_layers=18)
  item = doc["components"][0]
  trace = item["traces"][0]
  trace["cache_len"] = history
  trace["inputs"][1]["shape"][1] = history + 1
  for layer in item["layers"][18:]:
    layer.update(type="sliding_attention", representative=1)
  for side, length in (("inputs", history), ("outputs", history + 1)):
    tensors = trace[side]
    for p in tensors[-2:]:
      p["shape"][2] = length
    tensors.extend(
      [
        {**p, "name": p["name"][:-1] + "1", "shape": [1, 8, min(5, length), 128]}
        for p in tensors[-2:]
      ]
    )
  checks = ("cache_input", "cache_output", "decode_mask", "cache_storage")
  assert all(fields(pair)[f]["status"] == "match" for f in checks)
  trace["outputs"][-1]["shape"][2] += 1
  assert fields(pair)["cache_output"]["status"] == "mismatch"
  trace["outputs"][-1]["shape"][2] -= 1
  # A self-consistent wrong label and untrimmed tensors must still fail.
  for layer in item["layers"][18:]:
    layer["type"] = "full_attention"
  for side, length in (("inputs", history), ("outputs", history + 1)):
    for p in trace[side][-2:]:
      p["shape"][2] = length
  assert fields(pair)["cache_input"]["status"] == "mismatch"
  assert fields(pair)["cache_output"]["status"] == "mismatch"


@pytest.mark.parametrize(
  "family,edit,field",
  [
    ("qwen3_moe", {"use_sliding_window": 0}, "use_sliding_window"),
    ("qwen3_moe", {"use_sliding_window": "false"}, "use_sliding_window"),
    ("smollm3", {"no_rope_layers": [1]}, "no_rope_layers"),
    ("smollm3", {"no_rope_layers": [1] * 35 + [2]}, "no_rope_layers"),
    ("smollm3", {"no_rope_layers": [1] * 35 + [True]}, "no_rope_layers"),
    ("smollm3", {"no_rope_layer_interval": -1}, "no_rope_layer_interval"),
    (
      "smollm3",
      {"layer_types": ["sliding_attention"] * 36, "sliding_window": 8},
      "use_sliding_window",
    ),
  ],
)
def test_schedule_inputs_precede_cache_comparisons(pair, family, edit, field):
  from llm_dag_tracer.meta_loader import load_config, plan_layer_folding

  cfg, doc = pair
  cfg.update(model_type=family, layer_types=["full_attention"] * 36)
  clean = fields(pair)
  assert clean["cache_output"]["status"] == "match"
  broken = dict(cfg, **edit)
  with pytest.raises(ValueError, match=field):
    fields((broken, doc))
  with pytest.raises(ValueError, match=f"/text_config/{field}"):
    fields(({"text_config": broken}, doc))
  with pytest.raises(ValueError, match=field):
    plan_layer_folding(load_config(broken)[0])
  assert fields(pair) == clean


def test_explicit_rotation_flags_take_precedence_over_fallback(pair):
  cfg, _ = pair
  cfg.update(model_type="smollm3", no_rope_layers=[1, 0] * 18, no_rope_layer_interval=0)
  assert fields(pair)["cache_output"]["status"] == "match"
  cfg.update(no_rope_layers=None, no_rope_layer_interval=4)
  assert fields(pair)["cache_output"]["status"] == "match"


def test_cache_window_respects_disabled_and_default_windows(pair):
  cfg, doc = pair
  cfg["sliding_window"] = 5
  item = doc["components"][0]
  trace = item["traces"][0]
  assert fields(pair)["cache_output"]["status"] == "match"
  for layer in item["layers"]:
    layer["type"] = "sliding_attention"
  for side in ("inputs", "outputs"):
    for tensor in trace[side][-2:]:
      tensor["shape"][2] = 4
  assert fields(pair)["cache_input"]["status"] == "mismatch"
  cfg["model_type"] = "mistral"
  assert fields(pair)["cache_output"]["status"] == "match"
  del cfg["sliding_window"]
  trace["cache_len"] = 4098
  for side in ("inputs", "outputs"):
    for tensor in trace[side][-2:]:
      tensor["shape"][2] = 4095
  assert fields(pair)["cache_output"]["status"] == "match"
  cfg["sliding_window"] = 0
  with pytest.raises(ValueError, match="sliding_window"):
    fields(pair)


@pytest.mark.parametrize(
  "family", ["deepseek_v2", "deepseek_v3", "falcon_mamba", "qwen3_next", "lfm2", "rwkv"]
)
def test_specialized_decode_layouts(pair, family):
  _, doc = pair
  cfg = {
    "model_type": family,
    "num_hidden_layers": 2,
    "hidden_size": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
  }
  item = doc["components"][0]
  trace = item["traces"][0]
  trace.update(folded=False, batch_size=2, cache_len=5)
  schedule = ["full_attention"] * 2
  rates, fixed, kind = [0, 0], 0, "linear_state"
  if family.startswith("deepseek"):
    cfg.update(kv_lora_rank=8, qk_rope_head_dim=2)
    rates, kind = [10, 10], "mla_compressed"
  elif family == "rwkv":
    schedule = ["linear_attention_layer0", "linear_attention"]
    fixed = 2 * 16 * (2 * 2 + 3 * 4)
  elif family == "falcon_mamba":
    cfg.update(intermediate_size=32, expand=16, conv_kernel=3, state_size=8)
    schedule = ["linear_attention"] * 2
    fixed = 2 * 32 * (3 * 2 + 8 * 4)
  else:
    rates, kind = [0, 16], "hybrid"
    if family == "qwen3_next":
      cfg.update(
        full_attention_interval=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=3,
        linear_value_head_dim=5,
        linear_conv_kernel_dim=4,
      )
      schedule[0] = "linear_attention"
      fixed = 32 * 4 * 2 + 4 * 3 * 5 * 4
    else:
      cfg.update(full_attn_idxs=[1], conv_L_cache=3)
      schedule[0] = "conv"
      fixed = 16 * 3 * 2
  item["layers"] = [{"stack": "layers", "index": i, "type": k} for i, k in enumerate(schedule)]
  trace["cache"] = {
    "cache_kind": kind,
    "fixed_state_bytes": fixed,
    "per_layer_elems_per_token": rates,
    "total_elems_per_token": sum(rates),
    "total_bytes_per_token": 2 * sum(rates),
  }
  for side, prefix, length in (("inputs", "past", 5), ("outputs", "present", 6)):
    slots = trace[side]
    del slots[-2:]

    def add(name, axes, dtype="bfloat16", slots=slots, prefix=prefix):
      slots.append({"name": f"{prefix}_{name}", "shape": [2, *axes], "dtype": dtype})

    for i, label in enumerate(schedule):
      if kind == "mla_compressed":
        add(f"kv_latent_{i}", [1, length, 8])
        add(f"k_rope_{i}", [1, length, 2])
      elif label == "full_attention":
        add(f"key_{i}", [2, length, 4])
        add(f"value_{i}", [2, length, 4])
      elif family == "rwkv":
        for j in range(5):
          add(f"recurrent_{i}_{j}", [16], "bfloat16" if j < 2 else "float32")
      elif family == "qwen3_next":
        add("conv_0", [32, 4])
        add("recurrent_0", [4, 3, 5], "float32")
      elif family == "lfm2":
        add("conv_0", [16, 3])
      else:
        add(f"conv_{i}", [32, 3])
        add(f"recurrent_{i}", [32, 8], "float32")

  def check():
    return fields((cfg, doc))

  for field in ("cache_input", "cache_output", "cache_storage"):
    assert check()[field]["status"] == "match"
  if family in ("lfm2", "qwen3_next"):
    item["layers"][0]["index"] = False
    rows = check()
    assert rows["layer_types"]["status"] == rows["cache_input"]["status"] == "mismatch"
    item["layers"][0]["index"] = 0
    trace["cache"]["per_layer_elems_per_token"] = [False, 16]
    assert check()["cache_storage"]["status"] == "mismatch"
    trace["cache"]["per_layer_elems_per_token"] = rates
    # The layer declaration owns label errors. A lost label must still fail strict replay.
    item["layers"][0]["type"] = None
    rows = check()
    assert rows["layer_types"]["status"] == "unknown"
    assert rows["cache_input"]["status"] == "match"
    result = {
      "rows": list(rows.values()),
      "conflicts": [],
      "checkpoint": {"status": "absent"},
      "traces": {"decode": "absent"},
    }
    assert "field:layer_types" in verify.evaluate(result, strict=True)["failures"]
    item["layers"][0]["type"] = schedule[0]
  trace["inputs"][-1]["shape"][-1] += 1
  trace["outputs"][-1]["shape"][1] = -1
  trace["cache"]["fixed_state_bytes"] += 1
  rows = check()
  assert rows["cache_input"]["status"] == "mismatch"
  assert rows["cache_output"]["status"] == "unknown"
  assert rows["cache_storage"]["status"] == "mismatch"
  trace["outputs"][-1]["dtype"] = "int64"
  assert check()["cache_output"]["status"] == "mismatch"
  if family == "qwen3_next":
    del cfg["linear_key_head_dim"]
    assert check()["cache_input"]["status"] != "match"


def test_cache_port_layout_and_evidence(pair):
  _, doc = pair
  item = doc["components"][0]
  trace = item["traces"][0]
  ports = trace["inputs"]
  ports[-2:] = reversed(ports[-2:])
  assert fields(pair)["cache_input"]["status"] == "mismatch"
  ports[-2:] = reversed(ports[-2:])
  ports.append(ports[-1])
  assert fields(pair)["cache_input"]["status"] == "mismatch"
  ports.pop()
  layer = item["layers"][-1]
  layer["representative"] = 2
  assert fields(pair)["cache_output"]["status"] == "mismatch"
  layer["representative"] = None
  assert fields(pair)["cache_output"]["status"] == "unknown"
  layer["representative"] = 0
  trace["folded"] = False
  assert fields(pair)["cache_input"]["status"] == "mismatch"
  trace["folded"] = True
  doc["evidence"]["/components/0/traces/0/inputs"] = {"state": "unknown"}
  assert fields(pair)["cache_input"]["status"] == "unknown"
  assert fields(pair)["cache_output"]["status"] == "match"


@pytest.mark.parametrize("family,heads", [("phi", 32), ("falcon", 1), ("qwen3", 8)])
def test_unfolded_standard_cache_uses_original_config(pair, family, heads):
  cfg, doc = pair
  cfg.update(model_type=family, num_hidden_layers=2)
  if family != "qwen3":
    del cfg["num_key_value_heads"]
  if family == "falcon":
    cfg.update(multi_query=True, new_decoder_architecture=False)
  item = doc["components"][0]
  item["layers"] = [{"stack": "layers", "index": i, "type": "full_attention"} for i in range(2)]
  trace = item["traces"][0]
  trace.update(folded=False, cache_len=0, batch_size=2)
  for side, length in (("inputs", 0), ("outputs", 1)):
    slots = trace[side]
    for p in slots[-2:]:
      p["shape"] = [2, heads, length, 128]
    slots.extend([{**p, "name": p["name"][:-1] + "1"} for p in slots[-2:]])
    field = "cache_" + side[:-1]
    assert fields(pair)[field]["status"] == "match"
    slots[-1]["shape"] = [2, heads + 1, length, 128]
    assert fields(pair)[field]["status"] == "mismatch"


def test_decode_context_history_order_and_rwkv(pair):
  cfg, doc = pair
  trace = doc["components"][0]["traces"][0]
  ports = trace["inputs"]
  trace["cache_len"] = 0
  ports[1]["shape"][1] = 1
  assert fields(pair)["decode_mask"]["status"] == "match"
  ports[1], ports[2] = ports[2], ports[1]
  assert fields(pair)["decode_position"]["status"] == "mismatch"
  ports[1], ports[2] = ports[2], ports[1]
  del trace["cache_len"]
  assert fields(pair)["decode_mask"]["status"] == "unknown"
  assert fields(pair)["decode_position"]["status"] == "match"
  cfg["model_type"] = "rwkv"
  assert fields(pair)["decode_input"]["status"] == "mismatch"
  ports[1:] = [{"name": "past_recurrent_0_0", "shape": [1, 4096], "dtype": "float32"}]
  rows = fields(pair)
  assert rows["decode_input"]["status"] == "match"
  assert not {"decode_position", "decode_mask"} & rows.keys()


def test_required_trace_and_fields(pair):
  cfg, doc = pair
  raw = json.dumps(cfg).encode()

  def run(strict):
    result = verify.verify_sources(raw, doc, "text")
    return verify.evaluate(result, strict=strict, fields=("vocab_size",), modes=("decode",))

  assert run(True)["passed"]
  doc["components"][0]["traces"][0] = text_prefill("logits", [1, 8, cfg["vocab_size"]])
  assert run(False)["passed"]
  assert run(True)["failures"] == ["mode:decode"]
  doc["components"][0]["architecture"]["vocab_size"] = None
  assert set(run(True)["failures"]) == {"field:vocab_size", "mode:decode"}
  doc["components"][0]["architecture"]["vocab_size"] = 7
  assert not run(False)["passed"]


def test_complete_modes_require_consistent_checkpoint_identity(pair):
  cfg, doc = pair
  doc["identity"]["source_revision"] = "a" * 40
  traces = doc["components"][0]["traces"]
  weights = {"status": "complete", "header_sha256": "b" * 64, "all_shards_parsed": True}
  traces[0]["weights"] = weights.copy()
  add_causal_prompt(pair)["weights"] = weights.copy()

  def check():
    report = verify.verify_sources(json.dumps(cfg).encode(), doc, "text")
    return verify.evaluate(report, strict=True, identity="captured", checkpoint="complete")

  assert check()["passed"]
  traces[1]["weights"]["header_sha256"] = "c" * 64
  with pytest.raises(ValueError, match="header inventory"):
    check()
  del traces[1]["weights"]["header_sha256"]
  assert check()["failures"] == ["checkpoint:complete"]
  traces[1]["weights"]["status"] = "absent"
  assert check()["failures"] == ["checkpoint:complete"]


def test_strict_identity_and_checkpoint_requirements(pair):
  cfg, doc = pair

  def result():
    return verify.verify_sources(json.dumps(cfg).encode(), doc, "text")

  def check(**opts):
    return verify.evaluate(result(), strict=True, **opts)

  assert check()["passed"]
  assert not check(identity="pinned")["passed"]
  assert not check(checkpoint="complete")["passed"]
  doc["identity"]["source_revision"] = "e" * 40
  assert check(identity="captured")["passed"]
  doc["components"][0]["traces"][0]["weights"]["status"] = "complete"
  assert check(checkpoint="complete")["passed"]
  assert not check(checkpoint="inventory")["passed"]
  doc["evidence"]["/components/0/resolved_class"] = {"state": "conflict"}
  assert not check()["passed"]
  del doc["evidence"]["/components/0/resolved_class"]
  assert not verify.evaluate(dict(result(), traces={}), strict=True)["passed"]
  assert not verify.evaluate(dict(result(), rows=[]), strict=True)["passed"]
  with pytest.raises(ValueError):
    verify.evaluate(result(), strict=True, identity="bogus")


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5", "bart"])
def test_t5_decoder_raw_false_still_requires_observed_sharing(pair, family):
  import hashlib

  _, doc = pair
  raw = json.dumps(
    {"model_type": family, "tie_word_embeddings": False}, sort_keys=True, separators=(",", ":")
  ).encode()
  doc["identity"]["config_sha256"] = hashlib.sha256(raw).hexdigest()
  item = doc["components"][0]
  item["id"] = "decoder"
  path = "/components/0/parameters/tie_word_embeddings"
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "framework_model"}]}
  expected = family != "bart"
  for observation, status in [(expected, "match"), (not expected, "mismatch"), (None, "unknown")]:
    item["parameters"]["tie_word_embeddings"] = observation
    row = verify.verify_sources(raw, doc, "decoder")["rows"][-1]
    assert row["expected"] is expected and row["status"] == status
    if expected:
      assert row["declared"] is False and row["source"] == "/tie_word_embeddings"


@pytest.mark.parametrize("family", ["lfm2", "lfm2_moe"])
@pytest.mark.parametrize("tied", [True, False])
def test_lfm2_tie_alias(pair, family, tied):
  import hashlib

  from llm_dag_tracer.meta_loader import load_config

  _, doc = pair
  path = "/components/0/parameters/tie_word_embeddings"
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "framework_model"}]}

  def row(cfg, observed):
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    doc["identity"]["config_sha256"] = hashlib.sha256(raw).hexdigest()
    doc["components"][0]["parameters"]["tie_word_embeddings"] = observed
    return verify.verify_sources(raw, doc, "text")["rows"][-1]

  cfg = {"model_type": family, "tie_embedding": tied}
  assert load_config(cfg)[0].tie_word_embeddings is tied
  for value, status in ((tied, "match"), (not tied, "mismatch"), (None, "unknown")):
    result = row(cfg, value)
    assert result["status"] == status and result["source"] == "/tie_embedding"
  assert row(dict(cfg, tie_word_embeddings=tied), tied)["status"] == "match"
  nested = {"model_type": "lfm2_vl", "text_config": cfg, "tie_embedding": not tied}
  assert row(nested, tied)["source"] == "/text_config/tie_embedding"
  assert row(dict(cfg, model_type="llama"), tied)["status"] == "unknown"
  for bad in (
    dict(cfg, tie_word_embeddings=not tied),
    dict(cfg, tie_embedding=int(tied)),
    dict(cfg, tie_embedding=None),
    dict(cfg, tie_embedding="false"),
  ):
    with pytest.raises(ValueError, match="tie_embedding"):
      load_config(bad)
    with pytest.raises(ValueError, match="tie_embedding"):
      row(bad, tied)


def test_tying_requires_a_measured_pair_even_when_declared(pair):
  cfg, doc = pair
  params = doc["components"][0]["parameters"]
  path = "/components/0/parameters/tie_word_embeddings"

  def check():
    result = verify.verify_sources(json.dumps(cfg).encode(), doc, "text")
    return verify.evaluate(result, strict=True, fields=("tie_word_embeddings",))

  assert check()["failures"] == ["field:tie_word_embeddings"]
  params["tie_word_embeddings"] = False
  doc["evidence"][path] = {"state": "known", "sources": [{"kind": "framework_model"}]}
  assert check()["passed"]
  params["tie_word_embeddings"] = True
  assert check()["failures"] == ["field:tie_word_embeddings"]


@pytest.fixture(scope="module")
def arithmetic_graph():
  import torch
  from torch.utils.flop_counter import FlopCounterMode

  from llm_dag_tracer import trace_nn_module

  class Arithmetic(torch.nn.Module):
    def forward(self, x, y, mask):
      s = x + y
      return s * mask, s + 1.5, 2 * x, mask * mask, torch.add(s, x, alpha=2), s @ s.mT

  args = (
    torch.ones(2, 1),
    torch.ones(1, 3, dtype=torch.bfloat16),
    torch.ones(2, 1, dtype=torch.int64),
  )
  module = Arithmetic()
  with FlopCounterMode(display=False) as counter:
    module(*args)
  graph = trace_nn_module(module, tuple(t.to("meta") for t in args), model_id="arithmetic")
  assert graph.summary.full_flops == counter.get_total_flops() == 2 * 2 * 2 * 3
  return graph


def test_elementwise_flops_preserves_mac_measurements(arithmetic_graph):
  graph = arithmetic_graph
  before = graph.model_dump_json()
  result = verify.elementwise_flops(graph)
  assert graph.model_dump_json() == before
  assert result["counts"] == {"counted": 4, "non_floating": 1, "unknown": 1, "already_counted": 0}
  assert result["traced_subtotal"] == result["expanded_subtotal"] == 6 + 6 + 6 + 2
  rows = result["rows"]
  assert [row["traced_flops"] for row in rows] == [6, 6, 6, 2, 0, None]
  assert rows[-1]["reason"] == "unsupported_attributes"
  assert [row["node_id"] for row in rows] == [
    n.id for n in graph.nodes if n.op in ("aten.add.Tensor", "aten.mul.Tensor")
  ]
  assert all(row["op"] in ("aten.add.Tensor", "aten.mul.Tensor") for row in rows)


def test_elementwise_flops_handles_repeats_scalars_and_empty_tensors(arithmetic_graph):
  graph = arithmetic_graph.model_copy(deep=True)
  add = next(n for n in graph.nodes if n.op == "aten.add.Tensor")
  graph.nodes = [add]
  add.repeat_count = 4
  add.attrs["alpha"] = "1.0"
  result = verify.elementwise_flops(graph)
  assert result["traced_subtotal"] == 6 and result["expanded_subtotal"] == 24
  assert result["rows"][0]["expanded_flops"] == 24
  add.inputs[0].shape = [0, 1]
  add.outputs[0].shape = [0, 3]
  row = verify.elementwise_flops(graph)["rows"][0]
  assert row["status"] == "counted" and row["expanded_flops"] == 0
  for tensor in (*add.inputs, *add.outputs):
    tensor.shape = []
  assert verify.elementwise_flops(graph)["expanded_subtotal"] == 4
  add.flops = 1
  result = verify.elementwise_flops(graph)
  assert result["counts"]["already_counted"] == 1 and result["traced_subtotal"] == 0


def test_elementwise_flops_fails_closed_on_incomplete_evidence(arithmetic_graph):
  from llm_dag_tracer import GraphIR

  raw = arithmetic_graph.model_dump()
  add = next(n for n in raw["nodes"] if n["op"] == "aten.add.Tensor")
  x, y = add["inputs"]
  (out,) = add["outputs"]
  candidates = [
    {k: v for k, v in add.items() if k != "flops"},
    {k: v for k, v in add.items() if k != "attrs"},
    dict(add, flops=-1),
    dict(add, repeat_count=None),
    dict(add, repeat_count=0),
    dict(add, inputs=[]),
    dict(add, inputs=[x]),
    dict(add, inputs=[x, y, y]),
    dict(add, inputs=[dict(x, shape=[-1, 1]), y]),
    dict(add, inputs=[dict(x, shape=[2, 2]), y]),
    dict(add, inputs=[dict(x, dtype="complex64"), y]),
    dict(add, inputs=[dict(x, dtype="unknown"), y]),
    dict(add, outputs=[]),
    dict(add, outputs=[out, out]),
    dict(add, outputs=[dict(out, shape=[-1, 3])]),
    dict(add, outputs=[dict(out, shape=[3, 2])]),
    dict(add, outputs=[dict(out, dtype="bfloat16")]),
    dict(add, attrs={"arg_1": "2"}),
  ]
  for literal in ("...", "NaN", "1e400", "true", "[1]", "null"):
    candidates.append(dict(add, inputs=[x], outputs=[x], attrs={"arg_1": literal}))
  for candidate in candidates:
    graph = GraphIR.model_validate(dict(raw, nodes=[candidate]))
    result = verify.elementwise_flops(graph)
    assert result["counts"]["unknown"] == 1, candidate
    assert result["traced_subtotal"] == result["expanded_subtotal"] == 0
    (row,) = result["rows"]
    assert row["reason"] and row["traced_flops"] is None and row["expanded_flops"] is None


def test_flops_requires_same_task_and_execution_contract():
  settings = {
    "mode": "prefill",
    "batch_size": 1,
    "seq_len": 8,
    "cache_len": 0,
    "dtype": "bfloat16",
    "granularity": "aten",
    "inputs": [{"name": "input_ids", "shape": [1, 8], "dtype": "int64"}],
    "outputs": [{"name": "logits", "shape": [1, 8, 32], "dtype": "bfloat16"}],
  }
  compute = {"full_flops": 512, "coverage": "complete", "flops_per_mac": 2}
  trace = {**settings, "compute": compute}
  item = {"id": "text", "resolved_class": "Qwen3ForCausalLM", "traces": [trace]}
  ref = dict(settings, **compute, component="text", resolved_class="Qwen3ForCausalLM")
  assert verify.compare_flops(ref, item, "prefill")["status"] == "match"
  assert verify.compare_flops(dict(ref, full_flops=513), item, "prefill")["status"] == "mismatch"
  for total in (0, 2**64 - 1, -1, 2**64):
    compute["full_flops"] = total
    expected = "match" if 0 <= total < 2**64 else "unknown"
    assert verify.compare_flops(dict(ref, full_flops=total), item, "prefill")["status"] == expected
    if expected == "unknown":
      assert verify.compare_flops(ref, item, "prefill")["status"] == "unknown"
  compute["full_flops"] = 512
  assert verify.compare_flops(dict(ref, full_flops=-1), item, "prefill")["status"] == "unknown"
  for key, value in {
    "component": "decoder",
    "resolved_class": "Qwen3Model",
    "mode": "decode",
    "seq_len": 7,
    "batch_size": 2,
    "cache_len": 16,
    "dtype": "float32",
    "granularity": "module",
    "inputs": [dict(settings["inputs"][0], shape=[1, 7])],
    "outputs": [dict(settings["outputs"][0], name="last_hidden_state")],
    "coverage": "partial",
    "flops_per_mac": 1,
  }.items():
    result = verify.compare_flops({**ref, key: value}, item, "prefill")
    assert result["status"] == "scope_mismatch" and key in result["conditions"]
  compute["coverage"] = "partial"
  assert verify.compare_flops(ref, item, "prefill")["status"] == "scope_mismatch"
  compute["coverage"] = "complete"
  bad = dict(ref, inputs=[dict(settings["inputs"][0], shape=[True, 8])])
  assert verify.compare_flops(bad, item, "prefill")["status"] == "unknown"
  item["pooling"] = "lasttoken"
  assert verify.compare_flops(ref, item, "prefill")["status"] == "unknown"
  assert (
    verify.compare_flops(dict(ref, pooling="cls_token"), item, "prefill")["status"]
    == "scope_mismatch"
  )
  del item["pooling"]
  del compute["flops_per_mac"]
  assert verify.compare_flops(ref, item, "prefill")["status"] == "unknown"


def test_distinct_coverage(pair):
  cfg, doc = pair
  result = verify.verify_sources(json.dumps(cfg).encode(), doc, "text")
  planned = {result["model_id"], "not/run"}
  counts = verify.coverage([result], planned)
  assert counts["models"] == {"compared": 1, "planned": 2}
  assert counts["fields"]["applicable"] == 26
  assert any(row["field"] == "decode_history" for row in result["rows"])
  assert counts["fields"]["compared"] < counts["fields"]["applicable"]
  assert counts["sources"] == {"config": 1, "pinned": 0, "captured": 0, "checkpoint": 0}
  result["rows"] *= 100
  assert verify.coverage([result, result], planned) == counts
  with pytest.raises(ValueError):
    verify.coverage([result], {"other/model"})


@pytest.mark.parametrize("aliases", [["w"], "w", 0])
def test_invalid_alias_map_is_input_error(aliases):
  with pytest.raises(TypeError, match="alias"):
    verify.compare_header(b"{}", {"w": ([1], "F32")}, aliases=aliases)
  with pytest.raises(ValueError, match="invalid JSON number"):
    verify.read_json_unique(b'{"norm_eps":1e999}')


def test_vl_cache_checks_each_logical_layer():
  from test_upstream import public_config

  cfg = public_config("qwen2-5-vl-72b")
  cache = {"per_layer_elems_per_token": [2048] * 80, "fixed_state_bytes": 0}
  trace = {"mode": "decode", "cache": cache}
  doc = {"components": [{"id": "text", "traces": [trace]}]}

  def check():
    return verify.qwen_vl_inventory(cfg, doc)["text_cache"]

  assert check()["status"] == "match"
  cache["per_layer_elems_per_token"][47] += 1
  assert check() == {"status": "mismatch", "indices": [47], "fixed_state": "match"}
  cache["per_layer_elems_per_token"][47] -= 1
  cache["fixed_state_bytes"] = 1
  assert check()["status"] == "mismatch"
  trace["mode"] = "prefill"
  assert check()["status"] == "unknown"


def test_qwen_audio_projector_and_head_have_distinct_scopes():
  from test_upstream import public_config

  cfg = public_config("qwen2-audio-7b")
  size = 639_107_072
  roles = {"embedding": size, "output_head": size}
  text = {"unique": 7_754_878_976, "breakdown": roles, "tie_word_embeddings": False}
  audio = {"unique": 636_968_960}
  doc = {"components": [{"id": "text", "parameters": text}, {"id": "audio", "parameters": audio}]}
  result = verify.qwen_audio_inventory(cfg, doc)
  assert result["status"] == result["role_status"] == "match"
  assert result["parent"] == 8_397_094_912
  assert result["projector"] == result["parent_only"] == 5_246_976
  assert result["parent"] == result["text"] + result["audio"] + result["projector"]
  assert result["output_head"] == result["token_embedding"] == size
  assert result["projection_widths"] == {"audio": "unknown"}
  roles.update(embedding=size + 1, output_head=size - 1)
  bad = verify.qwen_audio_inventory(cfg, doc)
  assert bad["status"] == bad["role_status"] == "mismatch"
  assert bad["differences"] == {"text.embedding": 1, "text.output_head": -1}
  roles.update(embedding=size, output_head=size)
  del text["tie_word_embeddings"]
  assert verify.qwen_audio_inventory(cfg, doc)["role_status"] == "unknown"
  doc["components"].pop()
  assert verify.qwen_audio_inventory(cfg, doc)["status"] == "unknown"


def test_qwen_audio_missing_counts_do_not_prove_agreement():
  from test_upstream import public_config

  cfg = public_config("qwen2-audio-7b")
  roles = {"embedding": None, "output_head": 639_107_072}
  text = {"unique": 7_754_878_976, "breakdown": roles, "tie_word_embeddings": False}
  audio: dict = {"unique": None}
  doc = {"components": [{"id": "text", "parameters": text}, {"id": "audio", "parameters": audio}]}
  result = verify.qwen_audio_inventory(cfg, doc)
  assert result["status"] == result["role_status"] == "unknown"
  audio["unique"] = 636_968_960
  assert verify.qwen_audio_inventory(cfg, doc)["status"] == "match"
  del audio["unique"]
  audio["buffers"] = {}
  assert verify.qwen_audio_inventory(cfg, doc)["status"] == "unknown"


def test_qwen_audio_text_sharing_does_not_override_parent_identity():
  from test_upstream import public_config

  from llm_dag_tracer.meta_loader import prepare_meta_model

  cfg = public_config("qwen2-audio-7b")
  cfg["text_config"]["tie_word_embeddings"] = True
  traced = prepare_meta_model(cfg, component="text")
  assert traced.param_breakdown is not None and traced.param_breakdown.output_head == 0
  params = {
    "unique": traced.full_param_count,
    "breakdown": traced.param_breakdown.model_dump(),
    "tie_word_embeddings": True,
  }
  result = verify.qwen_audio_inventory(cfg, {"components": [{"id": "text", "parameters": params}]})
  assert result["tie_word_embeddings"] is False
  assert result["status"] == result["role_status"] == "mismatch"
  assert result["differences"] == {
    "text.tie_word_embeddings": "different_identity",
    "text.unique": -639_107_072,
    "text.output_head": -639_107_072,
  }


def test_pairwise_sharing_in_a_three_tower_parent():
  import torch

  class Parent(torch.nn.Module):
    def get_input_embeddings(self):
      return self.text

    def get_output_embeddings(self):
      return self.text

  parent = Parent()
  parent.text = torch.nn.Embedding(5, 4, device="meta")
  parent.vision = torch.nn.Linear(3, 4, bias=False, device="meta")
  parent.audio = torch.nn.Sequential(parent.vision)
  towers = dict(parent.named_children())
  result = verify._parent_inventory(parent, towers, {"components": []}, head_component=None)
  assert result["shared"] == 12
  assert result["parent"] == 32 and result["parent_only"] == 0


def test_omni_thinker_excludes_generation_branches_and_counts_shared_head_once():
  from test_upstream import public_config

  cfg = public_config("qwen2-5-omni-7b")
  text = {"unique": 7_070_619_136, "breakdown": {"embedding": 544_997_376, "output_head": 0}}
  audio = {"unique": 639_647_232}
  vision = {"unique": 676_550_144}
  doc = {
    "components": [
      {"id": "text", "parameters": text},
      {"id": "audio", "parameters": audio},
      {"id": "vision", "parameters": vision},
    ]
  }
  result = verify.qwen_vl_inventory(cfg, doc)
  assert result["scope"] == "thinker"
  assert result["parent"] == 8_931_813_888
  assert result["status"] == result["role_status"] == "match"
  assert result["untraced_lm_head"] == result["parent_only"] == 544_997_376
  assert result["projector"] == 44_574_464 and result["audio_projector"] == 4_591_104
  assert result["projection_widths"] == {"audio": "unknown", "vision": "unknown"}
  thinker = cfg["thinker_config"]
  thinker["text_config"]["tie_word_embeddings"] = True
  assert not verify.qwen_vl_inventory(cfg, doc)["tie_word_embeddings"]
  thinker["tie_word_embeddings"] = True
  tied = verify.qwen_vl_inventory(cfg, doc)
  assert tied["tie_word_embeddings"] and tied["parent"] == 8_386_816_512
  assert tied["parent_only"] == tied["untraced_lm_head"] == 0
  audio["unique"] -= 4_591_104
  vision["unique"] += 4_591_104
  bad = verify.qwen_vl_inventory(cfg, doc)
  assert bad["status"] == "mismatch"
  assert bad["differences"] == {"audio.unique": -4_591_104, "vision.unique": 4_591_104}


@pytest.mark.parametrize(
  "name,tower,width",
  [("qwen2-5-vl-72b", "vision", 8192), ("qwen2-5-omni-7b", "audio", 3584)],
)
def test_tower_output_requires_projection_evidence(name, tower, width):
  from test_upstream import public_config

  cfg = public_config(name)
  output = {
    "name": "pooler_output" if tower == "vision" else "last_hidden_state",
    "shape": [64, width],
  }
  trace = {"mode": "prefill", "outputs": [output]}
  pointer = "/components/0/traces/0/outputs"
  doc = {
    "components": [{"id": tower, "traces": [trace]}],
    "evidence": {pointer: {"state": "known", "sources": [{"kind": "graph"}]}},
  }

  def check():
    return verify.qwen_vl_inventory(cfg, doc)["projection_widths"][tower]

  assert check() == "match"
  output["shape"] = [width, 64]
  assert check() == "mismatch"
  output["shape"] = [64, width]
  doc["evidence"].clear()
  assert check() == "unknown"
  if tower == "audio":
    cfg["thinker_config"]["audio_config"]["output_dim"] = width // 2
    assert check() == "mismatch"


def test_qwen_vl_merger_is_in_vision_count():
  from test_upstream import public_config

  cfg = public_config("qwen2-5-vl-72b")
  components = [
    {"id": "text", "parameters": {"unique": 71_460_495_360}},
    {"id": "vision", "parameters": {"unique": 704_573_696}},
  ]
  doc = {"components": components}
  result = verify.qwen_vl_inventory(cfg, doc)
  assert result["parent"] == 73_410_777_344
  assert result["breakdown_status"] == {"text": "unknown", "vision": "unknown"}
  assert result["untraced_lm_head"] == 1_245_708_288
  assert result["projector"] > 0 and result["status"] == "match"
  assert result["tie_word_embeddings"] is False
  assert result["buffers"]["non_persistent_elements"] == 168
  assert result["buffer_status"] == "unknown"
  assert result["role_status"] == "unknown"
  text = components[0]["parameters"]
  size = 1_245_708_288
  assert result["token_embedding"] == size
  text["breakdown"] = {"embedding": size, "output_head": 0}
  assert verify.qwen_vl_inventory(cfg, doc)["role_status"] == "match"
  text["breakdown"] = {"embedding": 0, "output_head": size}
  swapped = verify.qwen_vl_inventory(cfg, doc)
  assert swapped["role_status"] == swapped["status"] == "mismatch"
  assert swapped["differences"] == {"text.embedding": -size, "text.output_head": size}
  text["breakdown"] = {"embedding": size, "output_head": 0}
  text["tie_word_embeddings"] = False
  assert verify.qwen_vl_inventory(cfg, doc)["role_status"] == "mismatch"
  del text["tie_word_embeddings"]
  components[1]["parameters"]["unique"] += result["projector"]
  bad = verify.qwen_vl_inventory(cfg, doc)
  assert bad["differences"] == {"vision.unique": result["projector"]}
  components[1]["parameters"]["unique"] -= 2 * result["projector"]
  assert verify.qwen_vl_inventory(cfg, doc)["status"] == "mismatch"
  components.pop()
  assert verify.qwen_vl_inventory(cfg, doc)["status"] == "unknown"


def test_qwen_vision_roles_require_unique_and_complete_ownership():
  import torch
  from test_upstream import public_config

  vision = verify._qwen_vl_parent(public_config("qwen2-5-vl-72b")).model.visual
  roles = verify._qwen_tower_roles("vision", vision)
  assert roles["dense_ffn"] == 32 * 13_279_232 + 68_170_752
  assert roles["norm"] == (32 * 2 + 1) * 1280
  assert sum(roles.values()) == 704_573_696
  vision.merger.mlp.register_parameter("shared", vision.get_parameter("blocks.0.attn.qkv.weight"))
  with pytest.raises(ValueError, match="ambiguous"):
    verify._qwen_tower_roles("vision", vision)
  del vision.merger.mlp.shared
  vision.register_parameter("unknown_weight", torch.nn.Parameter(torch.empty(1, device="meta")))
  with pytest.raises(ValueError, match="unassigned"):
    verify._qwen_tower_roles("vision", vision)


@pytest.mark.parametrize("tied", [True, False])
def test_whisper_parent_and_head_inventory(tied):
  from llm_dag_tracer import trace_components

  root = Path(__file__).parent.parent
  cfg = json.loads((root / "examples/configs/whisper_mini.json").read_bytes())
  cfg["tie_word_embeddings"] = tied
  encoder, decoder = trace_components(cfg, seq_len=8, enrich=False)
  assert decoder.summary.seq2seq_params is not None
  components = []
  for g in (encoder, decoder):
    assert g.summary.param_breakdown is not None and g.summary.buffers is not None
    components.append(
      {
        "id": g.model.component,
        "parameters": {
          "unique": g.summary.full_param_count,
          "breakdown": g.summary.param_breakdown.model_dump(),
          "buffers": g.summary.buffers.model_dump(),
        },
      }
    )
  doc = {"parent_parameters": decoder.summary.seq2seq_params.model_dump(), "components": components}
  result = verify.whisper_inventory(cfg, doc)
  assert result["status"] == result["buffer_status"] == "match"
  assert result["tie_word_embeddings"] is tied
  assert result["parent"] == (560_128 if tied else 576_512)
  assert result["output_head"] == (0 if tied else 16_384)
  params = doc["components"][1]["parameters"]
  assert result["token_embedding"] == 16_384
  assert result["role_status"] == "unknown"
  params["tie_word_embeddings"] = tied
  assert verify.whisper_inventory(cfg, doc)["role_status"] == "match"
  params["tie_word_embeddings"] = not tied
  wrong = verify.whisper_inventory(cfg, doc)
  assert wrong["role_status"] == wrong["status"] == "mismatch"
  params["tie_word_embeddings"] = tied
  breakdown = params["breakdown"]
  assert breakdown["embedding"] == result["token_embedding"] + 448 * 64
  breakdown["embedding"] -= 64
  breakdown["output_head"] += 64
  wrong = verify.whisper_inventory(cfg, doc)
  assert wrong["differences"] == {"decoder.embedding": -64, "decoder.output_head": 64}
  breakdown["embedding"] += 64
  breakdown["output_head"] -= 64
  params["buffers"]["persistent_elements"] += 1
  bad = verify.whisper_inventory(cfg, doc)
  assert bad["status"] == bad["buffer_status"] == "mismatch"
  assert bad["differences"] == {"decoder.buffers.persistent_elements": 1}
  params["buffers"]["persistent_elements"] -= 1
  params["buffers"]["persistent_bytes"] = None
  partial = verify.whisper_inventory(cfg, doc)
  assert partial["buffer_status"] == "unknown" and partial["status"] == "match"
  params["breakdown"]["output_head"] = None
  partial = verify.whisper_inventory(cfg, doc)
  assert partial["role_status"] == partial["status"] == "unknown"
  params["breakdown"]["output_head"] = result["output_head"]
  doc["parent_parameters"]["shared"] = None
  assert verify.whisper_inventory(cfg, doc)["status"] == "unknown"
  doc["parent_parameters"]["shared"] = False
  assert verify.whisper_inventory(cfg, doc)["status"] == "mismatch"
  doc["parent_parameters"]["shared"] = result["shared"]
  params["breakdown"]["output_head"] = 16_384 if tied else 0
  bad = verify.whisper_inventory(cfg, doc)
  assert bad["differences"] == {"decoder.output_head": 16_384 if tied else -16_384}
  assert bad["status"] == "mismatch"


def text_prefill(role, shape, seq_len=8):
  return {
    "mode": "prefill",
    "cache_len": 0,
    "batch_size": shape[0],
    "seq_len": seq_len,
    "inputs": [
      {"name": name, "shape": [shape[0], seq_len], "dtype": "int64"}
      for name in ("input_ids", "attention_mask")
    ],
    "outputs": [{"name": role, "shape": shape, "dtype": "float32"}],
  }


@pytest.mark.parametrize(
  "task,cls,role,shape",
  [
    ("encoder", "BertModel", "last_hidden_state", [1, 8, 4096]),
    ("masked_lm", "BertForMaskedLM", "logits", [1, 8, 151936]),
    ("classifier", "BertForSequenceClassification", "logits", [1, 3]),
    ("reranker", "XLMRobertaForSequenceClassification", "logits", [1, 1]),
    ("embedding", "XLMRobertaModel", "sentence_embedding", [1, 4096]),
  ],
)
def test_task_shape_and_role(pair, task, cls, role, shape):
  cfg, doc = pair
  cfg["id2label"] = {str(i): str(i) for i in range(shape[-1] if task == "classifier" else 1)}
  c = doc["components"][0]
  c["resolved_class"] = cls
  if task == "embedding":
    c["pooling"] = "cls_token"
  trace = text_prefill(role, shape)
  c["traces"] = [trace]
  out = trace["outputs"][0]
  assert verify.task_status(cfg, c, task) == "match"
  nested = {"vlm_config": {"language_config": cfg}}
  assert verify.task_status(nested, c, task) == "match"
  assert verify.task_status({**cfg, "text_config": {}}, c, task) == "unknown"
  assert verify.task_status(cfg, {**c, "id": "vision"}, task) == "mismatch"
  trace["inputs"][1]["shape"][1] += 1
  assert verify.task_status(cfg, c, task) == "mismatch"
  trace["inputs"][1]["shape"][1] -= 1
  out["name"] = "wrong"
  assert verify.task_status(cfg, c, task) == "mismatch"
  out["name"] = role
  out["shape"] = [1, 2, 3, 4]
  assert verify.task_status(cfg, c, task) == "mismatch"
  c["traces"] = []
  assert verify.task_status(cfg, c, task) == "unknown"


@pytest.mark.parametrize(
  "name,encoder,other",
  [("bart-base", "BartEncoder", "T5EncoderModel"), ("t5-small", "T5EncoderModel", "BartEncoder")],
)
def test_seq2seq_encoder_class_is_component_specific(name, encoder, other):
  from test_upstream import public_config

  cfg = public_config(name)
  item = {
    "id": "text_encoder",
    "traces": [text_prefill("last_hidden_state", [1, 8, cfg["d_model"]])],
  }
  for cls in (encoder, other, cfg["architectures"][0], "T5Model"):
    item["resolved_class"] = cls
    expected = "match" if cls == encoder else "mismatch"
    assert verify.task_status(cfg, item, "encoder") == expected
    # Even a mistaken lock agreeing with a wrong report cannot certify a parent.
    pin = {"name": "encoder", "resolved_class": cls}
    assert verify.task_status(cfg, item, "encoder", pin=pin) == expected


@pytest.mark.parametrize("task", ["encoder", "embedding"])
def test_task_width_ignores_foreign_aliases(task):
  role, shape = (
    ("last_hidden_state", [1, 8, 64]) if task == "encoder" else ("sentence_embedding", [1, 64])
  )
  item = {
    "id": "text",
    "resolved_class": "BertModel",
    "traces": [text_prefill(role, shape)],
    "pooling": "cls_token",
  }
  raw = {"model_type": "bert", "n_embd": 96, "hidden_size": 64}
  assert verify.task_status(raw, item, task) == "match"
  assert verify.task_status(dict(raw, model_type="gpt2"), item, task) == "mismatch"
  del raw["hidden_size"]
  raw["n_embd"] = 64
  assert verify.task_status({"text_config": raw}, item, task) == "unknown"


@pytest.mark.parametrize(
  "family,cls",
  [
    ("mt5", "MT5EncoderModel"),
    ("longt5", "LongT5EncoderModel"),
    ("umt5", "UMT5EncoderModel"),
  ],
)
def test_t5_variants_require_their_own_encoder(family, cls):
  item = {
    "id": "text_encoder",
    "resolved_class": cls,
    "traces": [text_prefill("last_hidden_state", [1, 8, 64])],
  }
  raw = {"model_type": family, "d_model": 64}
  assert verify.task_status(raw, item, "encoder") == "match"
  item["resolved_class"] = "T5EncoderModel"
  assert verify.task_status(raw, item, "encoder") == "mismatch"


def test_text_encoder_uses_its_own_declared_width():
  item = {
    "id": "text_encoder",
    "resolved_class": "T5EncoderModel",
    "traces": [text_prefill("last_hidden_state", [1, 8, 64])],
  }
  cfg = {"hidden_size": 96, "text_encoder": {"d_model": 64}}
  assert verify.task_status(cfg, item, "encoder") == "match"
  cfg["text_encoder"]["hidden_size"] = 96
  assert verify.task_status(cfg, item, "encoder") == "mismatch"


def test_nested_labels_do_not_leak_between_heads():
  item = {
    "id": "text",
    "resolved_class": "BertForSequenceClassification",
    "traces": [text_prefill("logits", [1, 1])],
  }
  child: dict[str, int | dict[str, str]] = {"num_labels": 3}
  parent = {"num_labels": 1, "thinker_config": {"llm_config": child}}
  assert verify.task_status(parent, item, "reranker") == "mismatch"
  child["id2label"] = {"0": "score"}
  with pytest.raises(ValueError, match="thinker_config/llm_config/id2label"):
    verify.task_status(parent, item, "classifier")
  del child["num_labels"]
  parent["num_labels"] = 3
  assert verify.task_status(parent, item, "reranker") == "match"


def test_classifier_and_reranker_respect_original_labels():
  config = {"id2label": {"0": "A", "1": "B"}, "label2id": {"A": "0", "B": "1"}}
  trace = text_prefill("logits", [1, 1])
  output = trace["outputs"][0]
  item = {"resolved_class": "RobertaForSequenceClassification", "traces": [trace]}
  assert verify.task_status({"num_labels": 1}, item, "reranker") == "match"
  assert verify.task_status(config, item, "reranker") == "mismatch"
  assert verify.task_status(config, item, "classifier") == "mismatch"
  assert verify.task_status({}, item, "classifier") == "unknown"
  output["shape"][-1] = 2
  assert verify.task_status(config, item, "classifier") == "match"
  for bad in (
    {"num_labels": True},
    {"num_labels": None},
    {"num_labels": 1},
    {"label2id": {"A": 1, "B": 0}},
  ):
    with pytest.raises(ValueError, match="label"):
      verify.task_status({**config, **bad}, item, "classifier")


@pytest.mark.parametrize(
  "fields,official,declared",
  [
    ({"_num_labels": 3}, 2, None),
    ({"label2id": {"score": 0}}, 2, None),
    ({"id2label": {"0": "score"}}, 1, 1),
    ({"num_labels": 3}, 3, 3),
  ],
)
def test_classifier_width_tracks_the_official_meta_head(fields, official, declared):
  import torch
  from transformers import RobertaConfig, RobertaForSequenceClassification

  from llm_dag_tracer.meta_loader import load_config

  cls = RobertaForSequenceClassification
  raw = {"model_type": "roberta", "architectures": [cls.__name__], **fields}
  with torch.device("meta"):
    config, _ = load_config(raw)
    assert isinstance(config, RobertaConfig)
    model = cls(config)
  assert model.classifier.out_proj.weight.shape[0] == official
  for width in (1, 2, 3):
    item = {"resolved_class": cls.__name__, "traces": [text_prefill("logits", [1, width])]}
    expected = "unknown" if declared is None else "match" if width == declared else "mismatch"
    assert verify.task_status(raw, item, "classifier") == expected
    assert verify.task_status(raw, item, "reranker") == (expected if width == 1 else "mismatch")


def test_locked_task_cannot_be_replaced_or_silently_skipped(pair):
  from test_upstream import FIXTURES, SOURCES

  raw = (FIXTURES / "qwen3-8b.json").read_bytes()
  repo, revision, digest = SOURCES["qwen3-8b"]
  spec = {"name": "embedding", "resolved_class": "Qwen3Model", "pooling": "lasttoken"}
  lock = {"model_id": repo, "revision": revision, "raw_sha256": digest, "task": spec}
  _, doc = pair
  c = doc["components"][0]
  c.update(resolved_class="Qwen3Model", pooling="lasttoken")
  trace = text_prefill("sentence_embedding", [2, 4096])
  output = trace["outputs"][0]
  c["traces"] = [trace]

  def result(task=None):
    return verify.verify_sources(raw, doc, "text", lock, task=task)

  assert result()["task"] == {"requested": "embedding", "status": "match"}
  inputs = trace.pop("inputs")
  assert result()["task"]["status"] == "unknown"
  assert verify.evaluate(result(), strict=True)["failures"] == ["task:embedding"]
  assert verify.evaluate(verify.verify_sources(raw, doc, "text"), strict=True)["passed"]
  trace["inputs"] = inputs
  assert result("encoder")["task"]["status"] == "mismatch"
  c["resolved_class"] = "XLMRobertaModel"
  assert result()["task"]["status"] == "mismatch"
  c["resolved_class"] = "Qwen3Model"
  output["shape"][0] = 1
  assert result()["task"]["status"] == "mismatch"
  output["shape"][0] = 2
  c["pooling"] = "cls_token"
  assert "task:embedding" in verify.evaluate(result(), strict=True)["failures"]
  del c["pooling"]
  assert result()["task"]["status"] == "unknown"
  del spec["pooling"]
  with pytest.raises(ValueError, match="task"):
    result()


def test_task_checks_sequence_length_and_output_count():
  trace = text_prefill("logits", [2, 8, 30522])
  item = {"resolved_class": "BertForMaskedLM", "traces": [trace]}

  def status():
    return verify.task_status({"vocab_size": 30522}, item, "masked_lm")

  assert status() == "match"
  trace["seq_len"] = 9
  assert status() == "mismatch"
  trace["seq_len"] = 8
  trace["outputs"][0]["shape"][1] = 9
  assert status() == "mismatch"
  trace["outputs"][0]["shape"][1] = 8
  trace["outputs"].append({"name": "extra", "shape": [2, 2]})
  assert status() == "mismatch"


def test_task_checks_inputs_even_without_output_token_axis():
  trace = text_prefill("logits", [2, 3], seq_len=13)
  item = {"resolved_class": "RobertaForSequenceClassification", "traces": [trace]}

  def status():
    return verify.task_status({"num_labels": 3}, item, "classifier")

  assert status() == "match"
  for field in ("inputs", "outputs", "batch_size", "seq_len"):
    saved = trace.pop(field)
    assert status() == "unknown"
    trace[field] = saved
  ids, mask = trace["inputs"]
  for inputs in ([ids], [mask], []):
    trace["inputs"] = inputs
    assert status() == "unknown"
  for inputs in (
    [ids, ids],
    [ids, mask, mask],
    [ids, dict(mask, name="pixel_values")],
    [dict(ids, shape=[1, 13]), mask],
    [ids, dict(mask, shape=[2, 12])],
    [dict(ids, dtype="float32"), mask],
    [ids, dict(mask, dtype="float32")],
  ):
    trace["inputs"] = inputs
    assert status() == "mismatch"
  trace["inputs"] = [ids, dict(mask, shape=[2, -1])]
  assert status() == "unknown"
  trace["inputs"] = [dict(ids, shape=[1, 13]), dict(mask, shape=[2, -1])]
  assert status() == "mismatch"
  trace["inputs"] = [ids, mask]
  trace["outputs"][0]["dtype"] = "int64"
  assert status() == "mismatch"


@pytest.mark.parametrize("fold", [True, False])
@pytest.mark.parametrize(
  "key,adjust,width,expected",
  [
    ("block_ff_dim", True, 6656, 4608),
    ("block_ff_dim", True, 12288, 8192),
    ("intermediate_size", False, 10752, 10752),
    ("intermediate_size", True, 385, 256),
  ],
)
def test_lfm2_effective_width(pair, fold, key, adjust, width, expected):
  import torch
  from transformers import Lfm2Config, Lfm2ForCausalLM

  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = {
    "model_type": "lfm2",
    "hidden_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 32,
    key: width,
    "block_auto_adjust_ff_dim": adjust,
    "block_ffn_dim_multiplier": 1.0,
    "block_multiple_of": 256,
    "full_attn_idxs": [1],
  }
  with torch.device("meta"):
    reference = Lfm2ForCausalLM(Lfm2Config.from_dict(raw.copy()))
  for i in range(3):
    ffn = reference.get_submodule(f"model.layers.{i}.feed_forward")
    for name in ("w1", "w3"):
      assert ffn.get_parameter(f"{name}.weight").shape == (expected, 32)
    assert ffn.get_parameter("w2.weight").shape == (32, expected)
  meta = prepare_meta_model(raw, fold_layers=fold).metadata
  assert meta.intermediate_size == expected
  assert meta.config_sources["intermediate_size"] == ("derived" if adjust else f"declared:{key}")
  _, doc = pair
  arch = doc["components"][0]["architecture"]
  arch["intermediate_size"] = expected
  row = fields((raw, doc))["intermediate_size"]
  assert row["status"] == "match" and key in row["source"]
  if adjust:
    assert row["declared"] == width
    for name in ("block_multiple_of", "block_ffn_dim_multiplier", "block_auto_adjust_ff_dim"):
      partial = raw.copy()
      del partial[name]
      assert fields((partial, doc))["intermediate_size"]["status"] == "unknown"
  arch["intermediate_size"] = expected + 1
  assert fields((raw, doc))["intermediate_size"]["status"] == "mismatch"
  arch["intermediate_size"] = None
  assert fields((raw, doc))["intermediate_size"]["status"] == "unknown"


def test_lfm2_width_aliases_and_scale_order(pair):
  from llm_dag_tracer.meta_loader import load_config, prepare_meta_model

  raw = {
    "model_type": "lfm2",
    "block_ff_dim": 50,
    "block_auto_adjust_ff_dim": True,
    "block_ffn_dim_multiplier": 0.5,
    "block_multiple_of": 8,
  }
  _, doc = pair
  arch = doc["components"][0]["architecture"]
  arch["intermediate_size"] = 16
  assert prepare_meta_model(raw).metadata.intermediate_size == 16
  assert fields(({**raw, "intermediate_size": 50}, doc))["intermediate_size"]["status"] == "match"
  conflict = {**raw, "intermediate_size": 51}
  with pytest.raises(ValueError, match="block_ff_dim"):
    load_config(conflict)
  assert fields((conflict, doc))["intermediate_size"]["status"] == "conflict"
  direct = {**raw, "block_auto_adjust_ff_dim": False}
  assert (
    prepare_meta_model(direct).metadata.config_sources["intermediate_size"]
    == "declared:block_ff_dim"
  )
  moe = {**raw, "model_type": "lfm2_moe", "intermediate_size": 16}
  assert fields((moe, doc))["intermediate_size"]["status"] == "match"


@pytest.mark.parametrize(
  "key,bad",
  [
    ("block_ff_dim", True),
    ("block_ff_dim", None),
    ("block_auto_adjust_ff_dim", 1),
    ("block_multiple_of", 0),
    ("block_multiple_of", 4.5),
    ("block_ffn_dim_multiplier", -0.5),
    ("block_ffn_dim_multiplier", float("inf")),
    ("block_ffn_dim_multiplier", True),
  ],
)
def test_lfm2_rejects_invalid_width_controls(pair, key, bad):
  from llm_dag_tracer.meta_loader import load_config

  raw = {"model_type": "lfm2", key: bad}
  with pytest.raises(ValueError, match=key):
    load_config(raw)
  with pytest.raises(ValueError, match=key):
    fields((raw, pair[1]))


@pytest.mark.parametrize("pattern", ["M-*-", "M-E*"])
@pytest.mark.parametrize("fold", [True, False])
def test_nemotron_h_consumed_fields(pair, pattern, fold):
  import torch
  from transformers import NemotronHConfig, NemotronHForCausalLM
  from transformers.activations import ACT2FN

  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = {
    "model_type": "nemotron_h",
    "hybrid_override_pattern": pattern,
    "mlp_hidden_act": "relu2",
    "hidden_act": "gelu",
    "mamba_hidden_act": "silu",
    "layer_norm_epsilon": 3e-5,
    "rms_norm_eps": 1e-3,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
  }
  with torch.device("meta"):
    model = NemotronHForCausalLM(NemotronHConfig.from_dict(raw.copy()))
  meta = prepare_meta_model(raw, fold_layers=fold).metadata
  mixer = model.get_submodule("model.layers.1.mixer")
  assert meta.activation == "relu2"
  assert type(mixer.act_fn) is type(ACT2FN[meta.activation])
  assert model.get_submodule("model.layers.0.mixer").activation == "silu"
  assert meta.norm_eps == model.get_submodule("model.norm_f").variance_epsilon == 3e-5
  assert meta.config_sources["activation"] == "declared:mlp_hidden_act"
  assert meta.config_sources["norm_eps"] == "declared:layer_norm_epsilon"
  routed = any(name.endswith(".experts") for name, _ in model.named_modules())
  assert routed == ("E" in pattern)
  assert (meta.num_experts, meta.num_experts_per_tok) == ((4, 2) if routed else (None, None))
  item = pair[1]["components"][0]
  arch = item["architecture"]
  for field in ("activation", "norm_eps", "num_experts", "num_experts_per_tok"):
    arch[field] = getattr(meta, field)
    if routed:
      pair[1]["evidence"][f"/components/0/architecture/{field}"] = {
        "state": "known",
        "sources": [{"kind": "framework_model"}],
      }
  result = fields((raw, pair[1]))
  for field, key, extra in (
    ("activation", "mlp_hidden_act", "hidden_act"),
    ("norm_eps", "layer_norm_epsilon", "rms_norm_eps"),
  ):
    assert result[field]["status"] == "match"
    assert result[field]["source"] == "/" + key
    assert result[field]["unused_declarations"] == {extra: raw[extra]}
    arch[field] = raw[extra]
    assert fields((raw, pair[1]))[field]["status"] == "mismatch"
    del raw[key]
    assert fields((raw, pair[1]))[field]["status"] == "unknown"
  for field in ("num_experts", "num_experts_per_tok"):
    assert result[field]["status"] == ("match" if routed else "not_applicable")
    if not routed:
      assert field not in meta.config_sources
      arch[field] = 2
      assert fields((raw, pair[1]))[field]["status"] == "mismatch"
      arch[field] = None


def test_nemotron_h_dense_schedule_requires_zero_router_evidence(pair):
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = {"model_type": "nemotron_h", "layers_block_type": ["mlp", "full_attention"]}
  meta = prepare_meta_model({**raw, "hidden_act": "gelu", "rms_norm_eps": 1e-2}).metadata
  assert meta.activation == "relu2" and meta.norm_eps == 1e-5
  assert meta.config_sources["activation"] == meta.config_sources["norm_eps"] == "default"
  item = pair[1]["components"][0]
  result = fields((raw, pair[1]))
  assert result["num_experts"]["status"] == "not_applicable"
  assert result["num_experts_per_tok"]["status"] == "not_applicable"
  assert fields(({"model_type": "nemotron_h"}, pair[1]))["num_experts"]["status"] == "unknown"
  for field in ("router", "moe_routed"):
    counts = item["parameters"]["breakdown"]
    counts[field] = 1
    assert fields((raw, pair[1]))["num_experts"]["status"] == "mismatch"
    del counts[field]
    assert fields((raw, pair[1]))["num_experts"]["status"] == "unknown"
    counts[field] = 0
  no_ffn = {**raw, "layers_block_type": ["full_attention"], "mlp_hidden_act": "silu"}
  assert prepare_meta_model(no_ffn).metadata.activation is None
  assert fields((no_ffn, pair[1]))["activation"]["expected"] is None


@pytest.mark.parametrize(
  "family,key,value",
  [
    ("lfm2", "full_attn_idxs", [0, 3]),
    ("bamba", "attn_layer_indices", [1, 3]),
    ("zamba", "layers_block_type", ["mamba", "mamba", "hybrid", "mamba"]),
    ("qwen3_next", "full_attention_interval", 2),
    ("nemotron_h", "hybrid_override_pattern", "M*-E"),
    ("nemotron_h", "layers_block_type", ["mamba", "attention", "mlp", "moe"]),
  ],
)
def test_alternate_hybrid_schedules(pair, family, key, value):
  from copy import deepcopy

  from transformers import AutoConfig

  raw = {"model_type": family, "num_hidden_layers": 4, key: value}
  cfg = AutoConfig.for_model(family, num_hidden_layers=4, **{key: deepcopy(value)})
  expected = cfg.layer_types
  _, doc = pair
  layers = [{"stack": "layers", "index": i, "type": kind} for i, kind in enumerate(expected)]
  doc["components"][0]["layers"] = layers
  config = {"text_config": raw}
  row = fields((config, doc))["layer_types"]
  assert row["status"] == "match" and row["expected"] == expected
  assert row["declared"] == value and row["source"] == f"/text_config/{key}"
  other = next(i for i, kind in enumerate(expected) if kind != expected[0])
  layers[0]["type"], layers[other]["type"] = expected[other], expected[0]
  assert fields((config, doc))["layer_types"]["indices"] == [0, other]
  layers[other]["type"], layers[0]["type"] = expected[other], None
  assert fields((config, doc))["layer_types"]["status"] == "unknown"
  layers[0]["type"] = expected[0]
  assert fields(({**raw, "model_type": "qwen3"}, doc))["layer_types"]["status"] == "unknown"
  if key in ("attn_layer_indices", "full_attn_idxs", "full_attention_interval"):
    del raw["num_hidden_layers"]
    assert fields((config, doc))["layer_types"]["status"] == "unknown"


@pytest.mark.parametrize(
  "family,key,bad",
  [
    ("lfm2", "full_attn_idxs", [True]),
    ("lfm2", "full_attn_idxs", [-1]),
    ("bamba", "attn_layer_indices", [3]),
    ("bamba", "attn_layer_indices", [0, 0]),
    ("qwen3_next", "full_attention_interval", 0),
    ("qwen3_next", "full_attention_interval", True),
    ("nemotron_h", "hybrid_override_pattern", "M?*"),
    ("nemotron_h", "hybrid_override_pattern", ""),
  ],
)
def test_invalid_hybrid_schedule(pair, family, key, bad):
  from llm_dag_tracer.meta_loader import load_config

  raw = {"model_type": family, "num_hidden_layers": 3, key: bad}
  with pytest.raises(ValueError, match=key):
    fields((raw, pair[1]))
  with pytest.raises(ValueError, match=key):
    load_config(raw)


@pytest.mark.parametrize(
  "family,key,ignored",
  [
    ("lfm2", "full_attn_idxs", [0]),
    ("qwen3_next", "full_attention_interval", 1),
    ("nemotron_h", "hybrid_override_pattern", "E"),
  ],
)
def test_hybrid_explicit_schedule_precedes_generator(pair, family, key, ignored):
  from llm_dag_tracer.meta_loader import load_config

  explicit = ["conv" if family == "lfm2" else "linear_attention"]
  raw = {"model_type": family, "num_hidden_layers": 1, key: ignored, "layer_types": explicit}
  cfg, _ = load_config(raw)
  assert cfg.layer_types == explicit
  assert fields((raw, pair[1]))["layer_types"]["expected"] == explicit


@pytest.mark.parametrize(
  "name,linear,full,values",
  [("qwen3.5-2b", 18, 6, 16), ("qwen3.5-35b-a3b", 30, 10, 32)],
)
def test_qwen35_joint_cache_and_image_insertion(name, linear, full, values):
  from test_upstream import public_config

  from llm_dag_tracer import trace_model

  raw = public_config(name)
  result = verify.qwen35_forward(raw)
  assert raw == public_config(name)
  fixed = linear * ((32 + values) * 128 * 4 * 2 + values * 128 * 128 * 4)
  growth = full * 2 * 2 * 256 * 2
  assert result["resolved_class"] == raw["architectures"][0]
  assert result["image_features"] == [6, 2048]
  assert result["rope_delta"] == -3
  assert result["next_position"] == 6
  assert result["logits"] == [[1, 9, 248320], [1, 1, 248320]]
  assert result["linear_attention"] == linear
  assert result["full_attention"] == full
  assert result["cache_bytes"] == [fixed + n * growth for n in (9, 10)]
  graph = trace_model(raw, component="text", mode="decode", cache_len=9, enrich=False)
  assert graph.outputs[0].shape == result["logits"][1]
  assert graph.summary.kv_cache is not None
  assert graph.summary.kv_cache.fixed_state_bytes == fixed
  assert graph.summary.kv_cache.total_bytes_per_token == growth


@pytest.mark.parametrize(
  "change",
  [
    "image",
    "mask",
    "fusion",
    "positions",
    "scale",
    "key",
    "recurrent",
    "owner",
    "declaration",
    "schedule",
  ],
)
def test_qwen35_joint_rejects_substitutions(monkeypatch, change):
  from typing import Any

  from test_upstream import public_config
  from transformers.cache_utils import DynamicCache
  from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5Model,
    Qwen3_5TextModel,
  )

  raw = public_config("qwen3.5-2b")
  if change == "declaration":
    raw.pop("architectures")
  elif change == "schedule":
    raw["text_config"].pop("layer_types")
  elif change == "scale":
    init = Qwen3_5Attention.__init__

    def wrong_scale(module, *args, **kwargs):
      init(module, *args, **kwargs)
      if module.layer_idx == 23:
        module.scaling = 0.0

    monkeypatch.setattr(Qwen3_5Attention, "__init__", wrong_scale)
  elif change == "fusion":
    forward = Qwen3_5TextModel.forward

    def bypass(*args, **kwargs):
      kwargs["inputs_embeds"] = kwargs["inputs_embeds"].flip(1)
      return forward(*args, **kwargs)

    monkeypatch.setattr(Qwen3_5TextModel, "forward", bypass)
  elif change == "key":
    append = DynamicCache.update

    def swap(cache, key_states, value_states, layer_idx, *args, **kwargs):
      pair = append(cache, key_states, value_states, layer_idx, *args, **kwargs)
      if layer_idx == 3 and key_states.shape[2] == 1:
        layer = cache.layers[layer_idx]
        layer.keys, layer.values = layer.values, layer.keys
      return pair

    monkeypatch.setattr(DynamicCache, "update", swap)
  elif change == "image":
    original = Qwen3_5Model.get_image_features

    def image(*args, **kwargs):
      out: Any = original(*args, **kwargs)
      out.pooler_output = (out.pooler_output[0].flip(0),)
      return out

    monkeypatch.setattr(Qwen3_5Model, "get_image_features", image)
  elif change == "mask":
    masks = Qwen3_5Model.get_placeholder_mask

    def mask(*args, **kwargs):
      image_mask, video_mask = masks(*args, **kwargs)
      return image_mask.roll(1, 1), video_mask

    monkeypatch.setattr(Qwen3_5Model, "get_placeholder_mask", mask)
  elif change == "positions":
    rope = Qwen3_5Model.get_rope_index

    def positions(*args, **kwargs):
      ids, delta = rope(*args, **kwargs)
      return ids.flip(0), delta

    monkeypatch.setattr(Qwen3_5Model, "get_rope_index", positions)
  else:
    update = DynamicCache.update_recurrent_state

    def stale(cache, recurrent_states, layer_idx, **kwargs):
      if layer_idx == 0 and cache.layers[0].recurrent_states.get(0) is not None:
        if change == "recurrent":
          return cache.layers[0].recurrent_states[0]
        layer_idx = 1
      return update(cache, recurrent_states, layer_idx, **kwargs)

    monkeypatch.setattr(DynamicCache, "update_recurrent_state", stale)
  with pytest.raises(ValueError, match=change):
    verify.qwen35_forward(raw)


@pytest.mark.parametrize("height,width", [(112, 112), (224, 224), (112, 224)])
def test_qwen_vl_full_forward_geometry(height, width):
  from test_upstream import public_config

  from llm_dag_tracer import trace_model

  raw = public_config("qwen2-5-vl-72b")
  result = verify.qwen_vl_forward(raw, height=height, width=width)
  patches = (height // 14) * (width // 14)
  images = patches // 4
  length = images + 3
  assert result["patch_embeddings"] == [patches, 1280]
  assert result["projector_input"] == [images, 5120]
  assert result["image_features"] == [images, 8192]
  assert result["image_tokens"] == images
  assert result["rope_delta"] == max(height, width) // 28 - images
  assert result["decoder_inputs"] == [[1, length, 8192], [1, 1, 8192]]
  assert result["logits"] == [[1, length, 152064], [1, 1, 152064]]
  assert result["cache_bytes"] == [n * 80 * 2 * 8 * 128 * 2 for n in (length, length + 1)]
  graph = trace_model(raw, component="text", mode="decode", cache_len=length, enrich=False)
  assert graph.outputs[0].shape == result["decoder_inputs"][1]
  assert graph.summary.kv_cache is not None
  assert (
    graph.summary.kv_cache.total_bytes_per_token
    == result["cache_bytes"][1] - result["cache_bytes"][0]
  )


@pytest.mark.parametrize("side", [0, 14, 113, True])
def test_qwen_vl_rejects_incomplete_image_grids(side):
  from test_upstream import public_config

  with pytest.raises(ValueError, match="grid"):
    verify.qwen_vl_forward(public_config("qwen2-5-vl-72b"), height=side, width=112)


@pytest.mark.parametrize("pin", ["qwen2-5-vl-72b", "qwen2-5-omni-7b"])
@pytest.mark.parametrize(
  "height,width,padding,windows",
  [(84, 140, 0, [48, 12]), (140, 84, 3, [48, 12]), (140, 168, 2, [64, 32, 16, 8])],
)
def test_qwen_padded_image_windows(pin, height, width, padding, windows):
  from test_upstream import public_config

  report = verify.qwen_vl_forward(
    public_config(pin), height=height, width=width, left_padding=padding
  )
  images = height * width // 28**2
  physical = padding + images + 3
  assert report["window_patch_counts"] == windows
  assert report["image_span"] == [padding + 1, padding + images + 1]
  assert report["next_position"] == max(height, width) // 28 + 3
  assert report["rope_delta"] == report["next_position"] - images - 3
  assert report["logits"] == [[1, physical, 152064], [1, 1, 152064]]
  per_token = 327680 if "vl" in pin else 28 * 2 * 4 * 128 * 2
  assert report["cache_bytes"] == [physical * per_token, (physical + 1) * per_token]


@pytest.mark.parametrize("padding", [-1, True, 1.5, 1000000])
def test_qwen_image_invalid_padding(padding):
  from test_upstream import public_config

  with pytest.raises(ValueError, match="padding|context"):
    verify.qwen_vl_forward(
      public_config("qwen2-5-vl-72b"), height=112, width=112, left_padding=padding
    )


@pytest.mark.parametrize("omni", [False, True])
@pytest.mark.parametrize(
  "change", ["patches", "positions", "windows", "lengths", "inverse", "decode"]
)
def test_qwen_image_rejects_wrong_order(monkeypatch, omni, change):
  from typing import Any

  import torch
  from test_upstream import public_config
  from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as thinker
  from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as vl
  from transformers.vision_utils import get_vision_position_ids, get_vision_window_index

  module = thinker if omni else vl
  parent = thinker.Qwen2_5OmniThinkerModel if omni else vl.Qwen2_5_VLModel
  if change == "decode":
    forward = parent.forward

    def dropped(self, *args, **kwargs):
      if kwargs.get("cache") is not None:
        kwargs["attention_mask"] = None
      return forward(self, *args, **kwargs)

    monkeypatch.setattr(parent, "forward", dropped)
  elif change == "positions":
    original = parent.get_rope_index

    def swapped(self, *args, **kwargs):
      pos, delta = original(self, *args, **kwargs)
      return pos[[0, 2, 1]], delta

    monkeypatch.setattr(parent, "get_rope_index", swapped)
  elif change == "patches":
    monkeypatch.setattr(
      module, "get_vision_position_ids", lambda *a, **k: get_vision_position_ids(*a, **k).flip(0)
    )
  elif change == "inverse":
    extract = parent.get_image_features

    def reordered(self, *args, **kwargs):
      result: Any = extract(self, *args, **kwargs)
      result.pooler_output = tuple(
        x[torch.arange(len(x) - 1, -1, -1)] for x in result.pooler_output
      )
      return result

    monkeypatch.setattr(parent, "get_image_features", reordered)
  else:

    def altered(*args, **kwargs):
      order, lengths = get_vision_window_index(*args, **kwargs)
      if change == "windows":
        return order.flip(0), lengths
      return order, torch.tensor([0, 12, 60], dtype=lengths.dtype)

    monkeypatch.setattr(module, "get_vision_window_index", altered)
  config = public_config("qwen2-5-omni-7b" if omni else "qwen2-5-vl-72b")
  with pytest.raises(ValueError, match="position|window|image source"):
    verify.qwen_vl_forward(
      config, height=84, width=140, left_padding=2 if change == "decode" else 0
    )


@pytest.mark.parametrize("tied", [False, True])
def test_qwen_vl_parent_head_and_partial_children(tied):
  from test_upstream import public_config

  raw = public_config("qwen2-5-vl-72b")
  raw["tie_word_embeddings"] = tied
  result = verify.qwen_vl_forward(raw, height=112, width=112)
  head = 0 if tied else 1_245_708_288
  assert result["tie_word_embeddings"] is tied
  assert result["head_only"] == head
  assert result["parent_unique"] == 72_165_069_056 + head
  assert result["logits"] == [[1, 19, 152064], [1, 1, 152064]]
  children = [
    {"id": "text", "parameters": {"unique": 71_460_495_360}},
    {"id": "vision", "parameters": {"unique": 704_573_696}},
  ]
  inventory = verify.qwen_vl_inventory(raw, {"components": children})
  assert inventory["parent"] == result["parent_unique"]
  assert inventory["untraced_lm_head"] == head
  assert inventory["status"] == "match"
  partial = verify.qwen_vl_inventory(raw, {"components": children[:1]})
  assert partial["status"] == partial["projection_widths"]["vision"] == "unknown"
  assert partial["parent"] == result["parent_unique"]
  children[0]["parameters"]["unique"] += 1
  assert verify.qwen_vl_inventory(raw, {"components": children[:1]})["status"] == "mismatch"


@pytest.mark.parametrize("change", ["vision_config", "projector", "markers", "vocabulary"])
def test_qwen_vl_parent_invalid_interfaces(change):
  from test_upstream import public_config

  raw = public_config("qwen2-5-vl-72b")
  if change == "vision_config":
    del raw["vision_config"]
  elif change == "projector":
    raw["vision_config"]["out_hidden_size"] //= 2
  elif change == "markers":
    raw["image_token_id"] = raw["vision_end_token_id"]
  else:
    raw["vocab_size"] = raw["image_token_id"]
  with pytest.raises(ValueError, match=change):
    verify.qwen_vl_forward(raw, height=112, width=112)


@pytest.mark.parametrize("width,tied", [(112, False), (224, False), (112, True)])
def test_omni_image_forward(width, tied):
  from test_upstream import public_config

  raw = public_config("qwen2-5-omni-7b")
  if tied:
    raw["thinker_config"]["tie_word_embeddings"] = True
  result = verify.qwen_vl_forward(raw, height=112, width=width)
  images = 4 * (width // 28)
  length = images + 3
  assert result["scope"] == "thinker"
  assert result["resolved_class"] == "Qwen2_5OmniThinkerForConditionalGeneration"
  assert result["patch_embeddings"] == [images * 4, 1280]
  assert result["projector_input"] == [images, 5120]
  assert result["image_features"] == [images, 3584]
  assert result["image_span"] == [1, 1 + images]
  assert result["decoder_inputs"] == [[1, length, 3584], [1, 1, 3584]]
  assert result["logits"] == [[1, length, 152064], [1, 1, 152064]]
  assert result["cache_bytes"] == [n * 28 * 2 * 4 * 128 * 2 for n in (length, length + 1)]
  assert result["tie_word_embeddings"] is tied
  assert result["head_only"] == (0 if tied else 544_997_376)
  assert result["parent_unique"] == 8_386_816_512 + result["head_only"]
  partial = verify.qwen_vl_inventory(
    raw, {"components": [{"id": "text", "parameters": {"unique": 7_070_619_136}}]}
  )
  assert partial["parent"] == result["parent_unique"]
  assert partial["status"] == partial["projection_widths"]["vision"] == "unknown"


@pytest.mark.parametrize("field", ["vision_config", "text_config", "audio_config"])
def test_omni_image_requires_declared_children(field):
  from test_upstream import public_config

  raw = public_config("qwen2-5-omni-7b")
  del raw["thinker_config"][field]
  with pytest.raises(ValueError, match=field):
    verify.qwen_vl_forward(raw, height=112, width=112)


@pytest.fixture
def qwen_vl_preprocessor():
  import hashlib

  pytest.importorskip("torchvision")
  path = Path(__file__).parent / "fixtures/upstream/qwen2-5-vl-72b/preprocessor_config.json"
  raw = path.read_bytes()
  assert (
    hashlib.sha256(raw).hexdigest()
    == "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0"
  )
  return json.loads(raw)


def test_qwen_vl_batch_raw(qwen_vl_preprocessor):
  import torch
  from test_upstream import public_config

  cfg = public_config("qwen2-5-vl-72b")
  packed = verify.qwen_vl_batch(cfg)
  state = torch.get_rng_state()
  actual = verify.qwen_vl_batch(cfg, preprocessor=qwen_vl_preprocessor)
  assert torch.equal(torch.get_rng_state(), state)
  assert actual == packed


def test_qwen_vl_batch_raw_marker_ids(qwen_vl_preprocessor):
  from test_upstream import public_config

  cfg = public_config("qwen2-5-vl-72b")
  cfg["video_token_id"], cfg["image_token_id"] = cfg["image_token_id"], cfg["video_token_id"]
  with pytest.raises(ValueError, match="Qwen2.5-VL.*input_ids"):
    verify.qwen_vl_batch(cfg, preprocessor=qwen_vl_preprocessor)


@pytest.mark.parametrize(
  "field",
  [
    "merge_size",
    "temporal_patch_size",
    "patch_size",
    "image_std",
    "processor_class",
    "image_processor_type",
    "min_pixels",
    "max_pixels",
  ],
)
def test_qwen_vl_batch_raw_settings(qwen_vl_preprocessor, field):
  from test_upstream import public_config

  if field == "image_std":
    qwen_vl_preprocessor[field][0] = 0
  elif field in ("min_pixels", "max_pixels"):
    del qwen_vl_preprocessor[field]
  else:
    qwen_vl_preprocessor[field] = 1
  with pytest.raises(ValueError, match="Qwen2.5-VL preprocessor"):
    verify.qwen_vl_batch(public_config("qwen2-5-vl-72b"), preprocessor=qwen_vl_preprocessor)


@pytest.mark.parametrize(
  "change,field",
  [
    ("images", "pixel_values"),
    ("resize", "pixel_values"),
    ("inplace", "pixel_values_videos"),
    ("frames", "pixel_values_videos"),
    ("repeat", "pixel_values_videos"),
    ("missing", "video_grid_thw"),
    ("grid", "image_grid_thw"),
    ("time", "second_per_grid_ts"),
    ("marker", "input_ids"),
    ("padding", "attention_mask"),
    ("modality", "mm_token_type_ids"),
  ],
)
def test_qwen_vl_batch_raw_handoff(qwen_vl_preprocessor, monkeypatch, change, field):
  from test_upstream import public_config
  from transformers import Qwen2_5_VLProcessor

  call = Qwen2_5_VLProcessor.__call__

  def altered(*args, **kwargs):
    if change == "inplace":
      kwargs["videos"][0][0].zero_()
      return call(*args, **kwargs)
    batch = call(*args, **kwargs)
    data = batch[field]
    if change == "images":
      data[:120] = data[:120].roll(60, 0)
    elif change == "resize":
      data[68, 47] += 0.01
    elif change == "frames":
      data[:24] = data[:24].view(24, 3, 2, 14, 14).flip(2).flatten(1)
    elif change == "repeat":
      data[48:72] = data[24:48]
    elif change == "missing":
      del batch[field]
    elif change == "padding":
      data[1, 23] = 1
    elif change in ("marker", "modality"):
      data[0, 1] = data[0, 35]
    else:
      batch[field] = data.flip(0)
    return batch

  monkeypatch.setattr(Qwen2_5_VLProcessor, "__call__", altered)
  with pytest.raises(ValueError, match="Qwen2.5-VL.*" + field):
    verify.qwen_vl_batch(public_config("qwen2-5-vl-72b"), preprocessor=qwen_vl_preprocessor)


def test_qwen_vl_batched_media():
  from test_upstream import public_config

  result = verify.qwen_vl_batch(public_config("qwen2-5-vl-72b"))
  assert result["image_spans"] == [[0, 1, 16], [0, 18, 33], [1, 25, 33]]
  assert result["video_spans"] == [[0, 35, 53], [1, 35, 53]]
  assert result["video_positions"] == [[15, 16, 17], [7, 9]]
  assert result["next_positions"] == [20, 12]
  assert result["logits"] == [[2, 55, 152064], [2, 1, 152064]]
  assert result["cache_bytes"] == [2 * length * 327680 for length in (55, 56)]


@pytest.mark.parametrize(
  "change",
  ["axes", "missing", "frames", "patch", "rotary", "block", "merge", "prefill", "decode", "layer"],
)
def test_qwen_vl_batch_live_rows(monkeypatch, change):
  from test_upstream import public_config
  from transformers import Qwen2_5_VLForConditionalGeneration as Parent
  from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as vl

  if change in ("axes", "missing"):
    from transformers.vision_utils import get_vision_position_ids

    def positions(*args, **kwargs):
      ids = get_vision_position_ids(*args, **kwargs)
      return ids.flip(1) if change == "axes" else ids[:-1]

    monkeypatch.setattr(vl, "get_vision_position_ids", positions)
  else:
    init = Parent.__init__

    def altered(self, *args, **kwargs):
      init(self, *args, **kwargs)
      tower, text = self.model.visual, self.model.language_model

      def reorder(_, a):
        x, *rest = a
        if change == "frames":
          # Exchange the first two six-token frames of the first video.
          if x.shape[0] == 144:
            x = x.view(6, 24, -1)[[1, 0, 2, 3, 4, 5]].reshape_as(x)
        elif change in ("prefill", "decode"):
          if (x.shape[1] == 1) == (change == "decode"):
            rest[0] = rest[0].flip(1)
        else:
          x = x.flip(0)
        return (x, *rest)

      if change == "rotary":

        def swap(_, a, kw):
          kw["position_embeddings"] = kw["position_embeddings"][::-1]
          return a, kw

        tower.blocks[1].register_forward_pre_hook(swap, with_kwargs=True)
      else:
        target = {
          "frames": tower.patch_embed,
          "patch": tower.patch_embed.proj,
          "block": tower.blocks[1],
          "merge": tower.merger.mlp,
          "prefill": text.rotary_emb,
          "decode": text.rotary_emb,
          "layer": text.layers[0],
        }[change]
        target.register_forward_pre_hook(reorder)

    monkeypatch.setattr(Parent, "__init__", altered)
  raw = public_config("qwen2-5-vl-72b")
  raw["num_hidden_layers"] = 2
  raw["vision_config"].update(depth=2, fullatt_block_indexes=[1])
  with pytest.raises(ValueError, match="Qwen2.5-VL.*(position|patch|block|merge|decoder)"):
    verify.qwen_vl_batch(raw)


def test_qwen_vl_batched_video_time_dominates_space():
  from multimodal_numerics import LOCKED_SHA256, MODEL_SHA256
  from test_upstream import public_config

  raw = public_config("qwen2-5-vl-72b")
  if MODEL_SHA256 == LOCKED_SHA256:
    with pytest.raises(ValueError, match="positions.*row 0.*21.*18"):
      verify.qwen_vl_batch(raw, seconds_per_grid=(1.25, 0.5))
  else:
    result = verify.qwen_vl_batch(raw, seconds_per_grid=(1.25, 0.5))
    assert result["video_positions"] == [[15, 17, 20], [7, 8]]
    assert result["next_positions"] == [23, 12]


@pytest.mark.parametrize(
  "seconds,expected",
  [(0.49999997, [15, 15, 16]), (0.499999999, [15, 16, 17]), (0.50000006, [15, 16, 17])],
)
def test_qwen_vl_batch_fp32_video_boundary(seconds, expected):
  from test_upstream import public_config

  result = verify.qwen_vl_batch(public_config("qwen2-5-vl-72b"), seconds_per_grid=(seconds, 1.0))
  assert result["video_positions"] == [expected, [7, 9]]
  assert result["next_positions"] == [20, 12]


def test_qwen_vl_batch_raw_fp32_boundary(qwen_vl_preprocessor):
  from test_upstream import public_config

  raw = public_config("qwen2-5-vl-72b")
  times = (0.499999999, 0.999999999)
  packed = verify.qwen_vl_batch(raw, seconds_per_grid=times)
  assert packed["video_positions"] == [[15, 16, 17], [7, 9]]
  assert (
    verify.qwen_vl_batch(raw, seconds_per_grid=times, preprocessor=qwen_vl_preprocessor) == packed
  )


@pytest.mark.parametrize(
  "seconds",
  [(0.0, 1), (True, 1), (1, float("nan")), (1, 1e8), (1e-50, 1), (1, 1e39), (10**400, 1)],
)
def test_qwen_vl_batch_rejects_invalid_time(seconds):
  from test_upstream import public_config

  with pytest.raises(ValueError, match="time|context"):
    verify.qwen_vl_batch(public_config("qwen2-5-vl-72b"), seconds_per_grid=seconds)


@pytest.mark.parametrize("change", ["windows", "frames", "restore", "text"])
def test_qwen_vl_batch_rejects_mixed_windows(monkeypatch, change):
  from typing import Any

  from test_upstream import public_config
  from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as vl

  if change == "text":
    parent = vl.Qwen2_5_VLForConditionalGeneration
    prepare = parent._prepare_position_ids_for_generation

    def shifted(self, *args, **kwargs):
      pos = prepare(self, *args, **kwargs)
      pos[0, 1, 24] += 1
      return pos

    monkeypatch.setattr(parent, "_prepare_position_ids_for_generation", shifted)
  elif change == "restore":
    tower = vl.Qwen2_5_VisionTransformerPretrainedModel
    forward = tower.forward

    def swapped(self, *args, **kwargs):
      result: Any = forward(self, *args, **kwargs)
      result.pooler_output = result.pooler_output.flip(0)
      return result

    monkeypatch.setattr(tower, "forward", swapped)
  else:
    name = "get_vision_window_index" if change == "windows" else "get_vision_attention_seqlens"
    original = getattr(vl, name)

    def altered(grid, *args, **kwargs):
      indices, lengths = original(grid, *args, **kwargs)
      if grid[0, 0] > 1:
        if change == "windows":
          return indices.flip(0), lengths
        indices[1] -= 4
      return indices, lengths

    monkeypatch.setattr(vl, name, altered)
  with pytest.raises(ValueError, match="window|owner|position"):
    verify.qwen_vl_batch(public_config("qwen2-5-vl-72b"))


@pytest.mark.parametrize("change", ["image", "video", "mask", "timing", "features", "decode"])
def test_qwen_vl_batch_rejects_wrong_owner(monkeypatch, change):
  from typing import Any

  import torch
  from test_upstream import public_config
  from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel as Model

  name = {
    "image": "get_image_features",
    "video": "get_video_features",
    "features": "get_image_features",
    "mask": "get_placeholder_mask",
    "timing": "get_rope_index",
    "decode": "forward",
  }[change]
  original = getattr(Model, name)

  def altered(self, *args, **kwargs):
    if change == "decode" and kwargs.get("cache") is not None:
      kwargs["position_ids"] = None
    result: Any = original(self, *args, **kwargs)
    if change == "mask":
      return result[0], result[1].roll(1, 1)
    if change == "timing":
      result[0][0, 0, 41:47] += 1
    if change in ("image", "video", "features"):
      first, second, *rest = result.pooler_output
      assert first.shape == second.shape
      result.pooler_output = (
        (torch.empty_like(first), second, *rest) if change == "features" else (second, first, *rest)
      )
    return result

  monkeypatch.setattr(Model, name, altered)
  with pytest.raises(ValueError, match="owner|position|mask|decoder"):
    verify.qwen_vl_batch(public_config("qwen2-5-vl-72b"))


@pytest.mark.parametrize("change", ["features", "mask"])
def test_omni_image_rejects_unrelated_features(monkeypatch, change):
  from typing import Any

  import torch
  from test_upstream import public_config
  from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerModel

  name = "get_image_features" if change == "features" else "get_placeholder_mask"
  original = getattr(Qwen2_5OmniThinkerModel, name)

  def replace(self, *args, **kwargs):
    output: Any = original(self, *args, **kwargs)
    if change == "mask":
      return torch.roll(output[0], 1, dims=1), *output[1:]
    output.pooler_output = tuple(torch.empty_like(x) for x in output.pooler_output)
    return output

  monkeypatch.setattr(Qwen2_5OmniThinkerModel, name, replace)
  with pytest.raises(ValueError, match="image source"):
    verify.qwen_vl_forward(public_config("qwen2-5-omni-7b"), height=112, width=112)


@pytest.mark.parametrize("family", ["granitemoehybrid", "nemotron_h"])
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("latent", [None, 16])
def test_hybrid_expert_inventory(family, routed, latent):
  import torch
  import transformers as tf
  from evidence_mutations import measure_framework
  from generative_cohort import check_inventory

  from llm_dag_tracer.meta_loader import prepare_meta_model
  from llm_dag_tracer.tracer import _compute_active_param_counts

  granite = family == "granitemoehybrid"
  bias = latent is not None
  raw = {
    "model_type": family,
    "hidden_size": 64,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
  }
  if granite:
    raw.update(
      num_hidden_layers=4,
      layer_types=["mamba", "attention"] * 2,
      mamba_n_heads=4,
      shared_intermediate_size=24,
      num_local_experts=4 if routed else 0,
      num_experts_per_tok=2 if routed else 0,
      position_embedding_type="rope" if bias else "nope",
      rope_theta=88888,
      attention_bias=bias,
    )
  else:
    raw.update(
      hybrid_override_pattern="M-*" + ("EE" if routed else "--"),
      head_dim=16,
      mamba_num_heads=8,
      mamba_head_dim=16,
      n_routed_experts=4,
      num_experts_per_tok=2,
      moe_intermediate_size=32,
      moe_shared_expert_intermediate_size=24,
      moe_latent_size=latent,
      mlp_bias=bias,
    )
  cfg = tf.AutoConfig.for_model(**raw)
  with torch.device("meta"):
    causal = tf.AutoModelForCausalLM.from_config(cfg)
    model = causal.base_model
  prepared = prepare_meta_model(raw, fold_layers=not bias)
  assert prepared.param_breakdown is not None
  if granite:
    assert (model.rotary_emb is not None) == bias
    assert prepared.metadata.rope_theta == (88888 if bias else None)
  counts = prepared.param_breakdown.model_dump()
  assert prepared.param_breakdown.total() == prepared.full_param_count
  if granite:
    assert counts["dense_ffn"] == 0
    assert counts["moe_shared"] == 4 * 3 * 64 * 24
    assert counts["moe_routed"] == (4 * 3 * 64 * 48 * 4 if routed else 0)
    assert counts["router"] == (4 * 4 * 64 if routed else 0)
  else:
    dense = (1 if routed else 3) * (2 * 64 * 48 + bias * (64 + 48))
    if routed and latent:
      dense += 2 * (2 * 64 * latent + bias * (64 + latent))
    assert counts["router"] == (2 * 4 * 64 if routed else 0)
    assert counts["dense_ffn"] == dense
    assert counts["moe_shared"] == (2 * (2 * 64 * 24 + bias * (64 + 24)) if routed else 0)
    assert counts["moe_routed"] == (2 * 2 * (latent or 64) * 32 * 4 if routed else 0)
  active = prepared.full_param_count - counts["moe_routed"] // 2
  assert _compute_active_param_counts(
    prepared.full_param_count,
    prepared.param_breakdown,
    prepared.metadata.num_experts,
    prepared.metadata.num_experts_per_tok,
  ) == (active - counts["embedding"], active)
  arch = {"hidden_size": 64, "intermediate_size": 24 if granite and not routed else 48}
  if granite or routed:
    arch.update(num_shared_experts=1, shared_intermediate_size=24)
  if routed:
    arch.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=48 if granite else 32)
  doc = {
    "components": [
      {
        "id": "text",
        "model_type": family,
        "architecture": arch,
        "parameters": {"breakdown": counts},
      }
    ],
    "provenance": {"transformers_version": tf.__version__},
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "framework_model"}]}},
  }
  assert prepared.buffers is not None
  item = doc["components"][0]
  item["resolved_class"] = type(causal).__name__
  item["parameters"].update(
    unique=prepared.full_param_count,
    buffers=prepared.buffers.model_dump(),
    tie_word_embeddings=cfg.tie_word_embeddings,
    active_incl_embedding=active,
    active_excl_embedding=active - counts["embedding"],
  )
  check_inventory(causal, item)

  def check():
    return {r["field"]: r["status"] for r in verify.compare_framework_fields(model, doc, "text")}

  fields: list[str] = list(verify._INACTIVE_EXPERT_FIELDS)
  if not granite or not bias:
    fields.append("rope_theta")
  baseline = {k: "match" if k in arch else "not_applicable" for k in fields}
  assert check() == baseline
  if granite:
    raw_base = {r["field"]: r for r in verify.compare_config(raw, doc, "text")}["rope_theta"]
    assert raw_base["expected"] == (88888 if bias else None)
  if routed and not granite:
    declared = {r["field"]: r for r in verify.compare_config(raw, doc, "text")}
    for key, path in (
      ("moe_intermediate_size", "/moe_intermediate_size"),
      ("shared_intermediate_size", "/moe_shared_expert_intermediate_size"),
    ):
      assert declared[key]["status"] == "match"
      assert declared[key]["source"] == path
    # Only the effective bank can impose grouping constraints, never a dense schedule.
    for override in (
      {"n_group": 4},
      {"n_group": 2, "topk_group": 3},
      {"n_group": 2, "num_experts_per_tok": 3},
      {"moe_latent_size": 0},
    ):
      with pytest.raises(ValueError, match="group|moe_latent_size"):
        prepare_meta_model({**raw, **override})
  assert set(measure_framework(raw, doc, 0, fields)) == {
    (field, case, status)
    for field in fields
    for case, status in (
      ("unchanged", baseline[field]),
      ("changed", "mismatch"),
      ("absent", "unknown"),
    )
  }
  for role in ("dense_ffn", "moe_shared", "router", "moe_routed", "attention_or_ssm"):
    if role == "attention_or_ssm" and granite and bias:
      continue
    affected = ["rope_theta"] if role == "attention_or_ssm" else verify._INACTIVE_EXPERT_FIELDS
    pointer = "/components/0/parameters/breakdown/" + role
    value = counts.pop(role)
    assert check() == {**baseline, **dict.fromkeys(affected, "unknown")}
    counts[role] = value + 1
    assert check() == {**baseline, **dict.fromkeys(affected, "mismatch")}
    counts[role] = value
    doc["evidence"][pointer] = {"state": "conflict"}
    assert check() == {**baseline, **dict.fromkeys(affected, "conflict")}
    del doc["evidence"][pointer]
  last = model.layers[-1]
  if granite:
    if not bias:
      model.rotary_emb = torch.nn.Identity()
      with pytest.raises(ValueError, match="rotary"):
        check()
      model.rotary_emb = None
    last.has_experts = not routed
    with pytest.raises(ValueError, match="layer 3"):
      check()
    last.has_experts = routed
    last.shared_mlp.input_linear = model.layers[0].shared_mlp.input_linear
  else:
    last.block_type = "mlp" if routed else "moe"
    with pytest.raises(ValueError, match="layer 4"):
      check()
    last.block_type = cfg.layer_types[-1]
    if routed:
      last.mixer.gate.e_score_correction_bias = torch.empty(3, device="meta")
      with pytest.raises(ValueError, match="layer 4"):
        check()
      last.mixer.gate.e_score_correction_bias = torch.empty(4, device="meta")
      last.mixer.gate.top_k = 1
      with pytest.raises(ValueError, match="layer 4"):
        check()
      last.mixer.gate.top_k = 2
      last.mixer.experts.up_proj = torch.nn.Parameter(last.mixer.experts.up_proj.transpose(1, 2))
    else:
      last.mixer.up_proj = model.layers[1].mixer.up_proj
  with pytest.raises(ValueError, match="layer"):
    check()


def test_nemotron_h_ignores_unused_rotary_settings():
  import torch
  from transformers import NemotronHConfig, NemotronHModel

  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = {
    "model_type": "nemotron_h",
    "hybrid_override_pattern": "*-",
    "hidden_size": 32,
    "head_dim": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 48,
    "vocab_size": 64,
    "rope_theta": 88888,
  }
  cfg = NemotronHConfig.from_dict(raw.copy())
  cfg._attn_implementation = "eager"
  attention = NemotronHModel(cfg).eval().get_submodule("layers.0.mixer")
  x = torch.randn(1, 3, 32)
  mask = torch.full((3, 3), -torch.inf).triu(1)[None, None]
  with torch.no_grad():
    q, k, v = [
      attention.get_submodule(p)(x).view(1, 3, -1, 8).transpose(1, 2)
      for p in ("q_proj", "k_proj", "v_proj")
    ]
    ref = torch.nn.functional.scaled_dot_product_attention(
      q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask
    )
    actual, _ = attention(x, attention_mask=mask, position_ids=torch.tensor([[0, 3, 11]]))
    expected = attention.get_submodule("o_proj")(ref.transpose(1, 2).reshape(1, 3, 32))
    torch.testing.assert_close(actual, expected)
  meta = prepare_meta_model(raw).metadata
  assert meta.rope_theta is None and "rope_theta" not in meta.config_sources
  doc = {
    "components": [{"id": "text", "architecture": {"rope_theta": 88888}}],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "config"}]}},
  }
  assert fields((raw, doc))["rope_theta"]["status"] == "unknown"


@pytest.mark.parametrize(
  "drop", ["num_hidden_layers", "hidden_size", "num_attention_heads", "vocab_size"]
)
def test_gemma_sparse_trace(pair, drop):
  cfg, doc, trace = gemma_cache(pair, heads=10)
  cfg.update(architectures=["RecurrentGemmaForCausalLM"], vocab_size=128)
  trace["outputs"].insert(0, {"name": "logits", "shape": [2, 1, 128], "dtype": "float32"})
  del cfg[drop]

  def check():
    return fields((cfg, doc))

  clean = check()
  incomplete = drop != "vocab_size"
  assert clean["decode_output"]["status"] == ("match" if incomplete else "unknown")
  for key in ("cache_input", "cache_output", "cache_storage"):
    assert clean[key]["status"] == ("unknown" if incomplete else "match")
  for side, index, field, axis in (
    ("outputs", 0, "decode_output", 1),
    ("inputs", 4, "cache_input", 2),
    ("outputs", 1, "cache_output", 2),
  ):
    axes = trace[side][index]["shape"]
    axes[axis] += 1
    assert check()[field]["status"] == "mismatch"
    axes[axis] -= 1
  partial = drop in ("hidden_size", "num_attention_heads")
  expected = clean["cache_storage"]["expected"]
  assert expected["per_layer_elems_per_token"] == [0, 0, None if partial else 64, 0]
  if incomplete:
    assert expected["total_elems_per_token"] is None
  rates = trace["cache"]["per_layer_elems_per_token"]
  rates[2] += 1
  assert check()["cache_storage"]["status"] == ("unknown" if partial else "mismatch")
  for bad in (1, False, 0.0):
    rates[0] = bad
    row = check()["cache_storage"]
    assert row["status"] == "mismatch" and row["layer"] == 0
  rates[0] = 0
  rates[2] -= 1
  assert check() == clean


@pytest.mark.parametrize("block", ["recurrent", "attention"])
def test_gemma_sparse_uniform_rates(pair, block):
  cfg, doc, trace = gemma_cache(pair)
  cfg["block_types"] = [block]
  del cfg["num_hidden_layers"]
  rate = 64 if block == "attention" else 0
  for layer in doc["components"][0]["layers"]:
    layer["type"] = "sliding_attention" if rate else "linear_attention"
  cache = trace["cache"]
  cache.update(
    cache_kind="standard_kv" if rate else "linear_state",
    total_elems_per_token=4 * rate,
    total_bytes_per_token=4 * rate * 4,
    fixed_state_bytes=0 if rate else 4 * 64 * 16,
    per_layer_elems_per_token=[rate] * 4,
  )
  assert fields((cfg, doc))["cache_storage"]["status"] == "unknown"
  cache["per_layer_elems_per_token"][3] += 1
  row = fields((cfg, doc))["cache_storage"]
  assert row["status"] == "mismatch" and row["layer"] == 3


@pytest.mark.parametrize("drop", ["hidden_size", "num_hidden_layers", "num_attention_heads", None])
@pytest.mark.parametrize("dtype,size", [("float32", 4), ("bfloat16", 2)])
def test_gemma_sparse_independent_cache(pair, drop, dtype, size):
  cfg, doc, trace = gemma_cache(pair, dtype, size, heads=10, lru=120, kernel=2)
  if drop:
    del cfg[drop]

  def check():
    return fields((cfg, doc))

  clean = check()
  cache = trace["cache"]
  expected = clean["cache_storage"]["expected"]
  # Three recurrent owners each retain one convolution projection and an FP32 state.
  assert cache["fixed_state_bytes"] == 3 * 120 * (size + 4)
  no_depth = drop == "num_hidden_layers"
  assert expected["fixed_state_bytes"] == (None if no_depth else cache["fixed_state_bytes"])
  unknown_dim = drop in ("hidden_size", "num_attention_heads")
  assert expected["per_layer_elems_per_token"] == [0, 0, None if unknown_dim else 64, 0]
  assert expected["total_bytes_per_token"] == (None if drop else 64 * size)
  for name in ("cache_input", "cache_output", "cache_storage"):
    assert clean[name]["status"] == ("unknown" if drop else "match")
  cache["fixed_state_bytes"] += 1
  assert check()["cache_storage"]["status"] == ("unknown" if no_depth else "mismatch")
  cache["fixed_state_bytes"] -= 1
  for side, index, axis in (
    ("inputs", 0, 1),
    ("outputs", 6, 2),
    ("inputs", 4, 1),
    ("outputs", 5, 3),
  ):
    port = trace[side][index]
    port["shape"][axis] += 1
    row = check()["cache_" + side[:-1]]
    if axis == 3 and unknown_dim:
      assert row["status"] == "unknown"
    else:
      assert row["status"] == "mismatch" and row["tensor"] == port["name"]
    port["shape"][axis] -= 1
  assert check() == clean


def gemma_cache(pair, dtype="float32", size=4, heads=4, *, lru=None, kernel=4):
  _, doc = pair
  width = 16 * heads
  cfg = {
    "model_type": "recurrent_gemma",
    "num_hidden_layers": 4,
    "hidden_size": width,
    "num_attention_heads": heads,
    "num_key_value_heads": 2,
    "attention_window_size": 6,
    "block_types": ["recurrent", "recurrent", "attention"],
  }
  if lru is not None:
    cfg.update(lru_width=lru)
    width = lru
  if kernel != 4:
    cfg.update(conv1d_width=kernel)
  item = doc["components"][0]
  item["layers"] = [
    {"index": i, "stack": "layers", "type": "sliding_attention" if i == 2 else "linear_attention"}
    for i in range(4)
  ]
  trace = item["traces"][0]
  trace.update(
    folded=False,
    dtype=dtype,
    cache_len=7,
    batch_size=2,
    cache={
      "cache_kind": "hybrid",
      "per_layer_elems_per_token": [0, 0, 64, 0],
      "total_elems_per_token": 64,
      "total_bytes_per_token": 64 * size,
      "fixed_state_bytes": 3 * width * ((kernel - 1) * size + 4),
    },
  )
  for side, prefix in (("inputs", "past_"), ("outputs", "present_")):
    trace[side] = []
    for i in range(4):
      if i == 2:
        for role in ("key", "value"):
          trace[side].append({"name": prefix + role + "_2", "shape": [2, 2, 5, 16], "dtype": dtype})
      else:
        trace[side].extend(
          [
            {"name": prefix + f"conv_{i}", "shape": [2, width, kernel - 1], "dtype": dtype},
            {"name": prefix + f"recurrent_{i}", "shape": [2, width], "dtype": "float32"},
          ]
        )

  return cfg, doc, trace


@pytest.mark.parametrize("dtype,size", [("float32", 4), ("bfloat16", 2)])
def test_recurrent_gemma_cache_uses_temporal_owners(pair, dtype, size):
  cfg, doc, trace = gemma_cache(pair, dtype, size)

  def result(**settings):
    return fields(({**cfg, **settings}, doc))

  clean = result()
  assert clean["layer_types"]["status"] == "match"
  for name in ("cache_input", "cache_output", "cache_storage"):
    assert clean[name]["status"] == "match"
    assert result(lru_width=None, conv1d_width=4)[name]["status"] == "match"
    assert result(lru_width=32)[name]["status"] == "mismatch"
  assert result(block_types=["attention", "recurrent"])["layer_types"]["status"] == "mismatch"
  assert result(attention_window_size=8)["cache_input"]["status"] == "mismatch"
  for side in ("inputs", "outputs"):
    ports = trace[side]
    field = "cache_" + side[:-1]
    for index, edit in [
      (0, {"shape": [2, 64, 3.0]}),
      (1, {"dtype": "float16"}),
      (4, {"shape": [2, 2, 6, 16]}),
    ]:
      original = ports[index]
      ports[index] = {**original, **edit}
      assert result()[field]["status"] == "mismatch"
      ports[index] = original
    missing = ports.pop(1)
    assert result()[field]["status"] == "unknown"
    ports[0]["shape"][-1] = 4
    assert result()[field]["status"] == "mismatch"
    ports[0]["shape"][-1] = 3
    ports.insert(1, missing)
  del cfg["block_types"]
  assert result()["layer_types"]["status"] == "unknown"
  assert result()["cache_input"]["status"] == "match"
  trace["cache"]["fixed_state_bytes"] += 1
  assert result()["cache_storage"]["status"] == "mismatch"


@pytest.mark.parametrize(
  "key,bad",
  [
    ("block_types", []),
    ("block_types", ["unknown"]),
    ("lru_width", False),
    ("conv1d_width", 0),
    ("attention_window_size", 6.0),
    ("sliding_window", 7),
  ],
)
def test_recurrent_gemma_raw_cache_dimensions(pair, key, bad):
  from llm_dag_tracer.meta_loader import load_config_json

  cfg = {"model_type": "recurrent_gemma", "attention_window_size": 6, key: bad}
  with pytest.raises(ValueError, match=key):
    fields((cfg, pair[1]))
  with pytest.raises(ValueError, match=key):
    load_config_json(json.dumps(cfg))


@pytest.mark.parametrize(
  "edit,key",
  [
    ({"lru_width": 63}, "lru_width"),
    ({"hidden_size": 63, "lru_width": None}, "lru_width"),
    ({"num_key_value_heads": 3}, "num_key_value_heads"),
    ({"num_attention_heads": 0}, "num_attention_heads"),
    ({"num_hidden_layers": 301}, "block_types"),
  ],
)
def test_recurrent_gemma_invalid_groups(pair, edit, key):
  import transformers as tf

  from llm_dag_tracer.meta_loader import load_config, load_config_json, prepare_meta_model

  raw = {"model_type": "recurrent_gemma", "hidden_size": 64, "num_attention_heads": 4, **edit}
  with pytest.raises(ValueError, match=key):
    fields((raw, pair[1]))
  with pytest.raises(ValueError, match=key):
    load_config_json(json.dumps(raw))
  if key not in ("num_attention_heads", "block_types"):
    cfg = tf.RecurrentGemmaConfig.from_dict(raw)
    with pytest.raises(ValueError, match=key):
      load_config(cfg)
    with pytest.raises(ValueError, match=key):
      prepare_meta_model(cfg)


def test_recurrent_gemma_groups_only_for_active_blocks():
  import torch
  import transformers as tf

  from llm_dag_tracer.meta_loader import load_config_json

  raw = {
    "model_type": "recurrent_gemma",
    "hidden_size": 64,
    "lru_width": 48,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 128,
    "vocab_size": 128,
    "num_hidden_layers": 3,
  }
  with torch.no_grad(), torch.random.fork_rng(devices=[]):
    for changes in (
      {},
      {"num_hidden_layers": 2, "num_key_value_heads": 3},
      {"num_hidden_layers": 1, "block_types": ["attention", "recurrent"], "lru_width": 63},
    ):
      data = {**raw, **changes}
      cfg, _ = load_config_json(json.dumps(data))
      fields((data, {"components": [{"id": "text"}], "evidence": {}}))
      model = tf.AutoModelForCausalLM.from_config(cfg).eval()
      assert model(torch.ones((2, 4), dtype=torch.long), use_cache=False).logits.shape == (
        2,
        4,
        128,
      )


def test_causal_port_axes_must_be_integers(pair):
  trace = pair[1]["components"][0]["traces"][0]
  position = trace["inputs"][2]
  assert fields(pair)["decode_position"]["status"] == "match"
  for bad in (True, 1.0, 0, -1):
    trace["batch_size"] = position["shape"][0] = bad
    assert fields(pair)["decode_position"]["status"] == "mismatch"
  trace["batch_size"] = 1
  position["shape"][0] = -1.0
  assert fields(pair)["decode_position"]["status"] == "mismatch"
  position["shape"][0] = -1
  assert fields(pair)["decode_position"]["status"] == "unknown"
  position["shape"][0] = 1
  trace["seq_len"] = True
  assert fields(pair)["decode_position"]["status"] == "mismatch"
  trace["seq_len"] = 1
  trace["inputs"].pop(2)
  assert fields(pair)["decode_position"]["status"] == "unknown"


@pytest.fixture
def gemma_fields():
  import transformers as tf
  from evidence_mutations import framework_model

  raw = {
    "model_type": "recurrent_gemma",
    "architectures": ["RecurrentGemmaForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 129,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "vocab_size": 128,
  }
  arch = dict(
    raw,
    activation="gelu_pytorch_tanh",
    norm_eps=1e-6,
    num_key_value_heads=4,
    head_dim=16,
    rope_theta=10000.0,
    rope_scaling={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
  )
  pattern = ["linear_attention", "linear_attention", "sliding_attention", "linear_attention"]
  # Each gate/up projection actually has floor(129 / 2) rows. All three have biases.
  counts = {"dense_ffn": 4 * (3 * 64**2 + 3 * 64), "moe_routed": 0, "router": 0, "moe_shared": 0}
  item = {
    "id": "text",
    "model_type": raw["model_type"],
    "architecture": arch,
    "layers": [{"index": i, "type": kind, "stack": "layers"} for i, kind in enumerate(pattern)],
    "parameters": {"breakdown": counts},
  }
  doc = {
    "components": [item],
    "provenance": {"transformers_version": tf.__version__},
    "evidence": {
      "/components/0": {
        "state": "known",
        "sources": [{"kind": "framework_model", "locator": "layers"}],
      }
    },
  }
  return raw, doc, framework_model(raw, "text")


def test_gemma_framework_dense_fields(gemma_fields):
  from evidence_mutations import measure_framework
  from verification_matrix import architecture

  raw, doc, _ = gemma_fields
  active = [
    "hidden_size",
    "intermediate_size",
    "vocab_size",
    "num_hidden_layers",
    "activation",
    "norm_eps",
    "layer_types",
  ]
  assert list(measure_framework(raw, doc, 0, active + list(verify._INACTIVE_EXPERT_FIELDS))) == [
    (field, case, status)
    for field in (*active, *verify._INACTIVE_EXPERT_FIELDS)
    for case, status in (
      ("unchanged", "match" if field in active else "not_applicable"),
      ("changed", "mismatch"),
      ("absent", "unknown"),
    )
  ]
  cells = {c["field"]: c for c in architecture(raw, doc, 0)}
  for field in ("activation", "norm_eps", "layer_types"):
    assert (
      cells[field]["status"] == "verified" and cells[field]["declaration"]["status"] == "unknown"
    )
  assert cells["max_position_embeddings"]["status"] == "unknown"
  doc["components"][0]["parameters"]["breakdown"]["dense_ffn"] -= 1
  cells = {c["field"]: c for c in architecture(raw, doc, 0)}
  assert all(cells[field]["status"] == "mismatch" for field in verify._INACTIVE_EXPERT_FIELDS)


def test_gemma_framework_owner_faults(gemma_fields):
  import torch

  _, doc, model = gemma_fields
  last = model.layers[-1]
  for owner, name, value in (
    (last.mlp_block, "gate_proj", model.layers[0].mlp_block.gate_proj),
    (last.mlp_block.down_proj, "bias", None),
    (last.mlp_block, "up_proj", torch.nn.Linear(64, 65, device="meta")),
    (last.mlp_block, "act_fn", torch.nn.ReLU()),
    (last.temporal_block, "act_fn", torch.nn.ReLU()),
    (last.temporal_pre_norm, "eps", 0.05),
    (model.final_norm, "eps", 0.05),
    (last, "channel_pre_norm", last.temporal_pre_norm),
  ):
    prior = getattr(owner, name)
    setattr(owner, name, value)
    with pytest.raises(ValueError, match="dense|activation|norm"):
      verify.compare_framework_fields(model, doc, "text")
    setattr(owner, name, prior)
    assert verify.compare_framework_fields(model, doc, "text")


def test_gemma_framework_attention_fields(gemma_fields):
  import torch
  from evidence_mutations import framework_model, measure_framework

  raw, doc, _ = gemma_fields
  raw["block_types"] = ["attention", "recurrent"]
  model = framework_model(raw, "text")
  names = ["num_attention_heads", "num_key_value_heads", "head_dim", "rope_theta"]
  assert list(measure_framework(raw, doc, 0, names)) == [
    (field, case, status)
    for field in names
    for case, status in (("unchanged", "match"), ("changed", "mismatch"), ("absent", "unknown"))
  ]
  attn = model.get_submodule("layers.2.temporal_block")
  for module, attr, value in (
    (attn, "layer_idx", 0),
    (attn, "num_key_value_heads", 1),
    (attn, "k_proj", torch.nn.Linear(64, 32, device="meta")),
    (attn, "v_proj", model.get_submodule("layers.0.temporal_block.v_proj")),
    (attn.rotary_emb, "inv_freq", torch.ones(3, device="meta")),
    (attn.rotary_emb, "rope_type", "linear"),
    (attn, "rotary_emb", model.get_submodule("layers.0.temporal_block.rotary_emb")),
  ):
    prior = getattr(module, attr)
    setattr(module, attr, value)
    with pytest.raises(ValueError, match="layer 2"):
      verify.compare_framework_fields(model, doc, "text")
    setattr(module, attr, prior)
    assert verify.compare_framework_fields(model, doc, "text")
  pure = framework_model(dict(raw, block_types=["recurrent"]), "text")
  assert not set(names).intersection(
    r["field"] for r in verify.compare_framework_fields(pure, doc, "text")
  )
