import pytest
from transformers import AutoConfig

from llm_dag_tracer import trace_model
from llm_dag_tracer.causal_inventory import full_model


def paired(raw):
  cfg = AutoConfig.for_model(**raw)
  graphs = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  return raw, full_model(raw).eval(), graphs


@pytest.fixture(scope="module")
def liquid():
  return paired(
    {
      "model_type": "lfm2",
      "architectures": ["Lfm2ForCausalLM"],
      "hidden_size": 32,
      "num_hidden_layers": 3,
      "layer_types": ["conv", "full_attention", "conv"],
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 64,
      "max_position_embeddings": 128,
      "block_ff_dim": 50,
      "intermediate_size": 50,
      "block_auto_adjust_ff_dim": False,
      "block_ffn_dim_multiplier": 0.5,
      "block_multiple_of": 8,
      "norm_eps": 1e-5,
      "block_norm_eps": 1e-5,
      "block_dim": 32,
      "block_use_swiglu": True,
      "conv_dim": 32,
      "conv_dim_out": 32,
      "num_heads": 4,
      "use_pos_enc": True,
      "theta": 10000.0,
      "rope_theta": 10000.0,
      "tie_embedding": True,
    }
  )


def test_lfm2_equal_values_are_not_equivalent_controls(liquid):
  from decoder_fields import decoder_fields

  raw, model, graphs = liquid
  before = model.config.to_dict()
  result = decoder_fields(raw, model, graphs)
  items = result["selectors"]
  assert len(items) == 13
  assert items["block_auto_adjust_ff_dim"]["effective"] == 50
  assert items["block_auto_adjust_ff_dim"]["control_effective"] == 16
  assert items["tie_embedding"]["scope"] == "inference"
  assert items["tie_embedding"]["control_effective"] is False
  assert items["intermediate_size"]["scope"] == "overridden"
  assert items["intermediate_size"]["control_effective"] == 50
  assert items["intermediate_size"]["block_control"] != 50
  for key in ("block_multiple_of", "block_ffn_dim_multiplier"):
    assert items[key]["scope"] == "inactive"
    assert items[key]["effective"] == items[key]["control_effective"] == 50
    assert items[key]["enabled_control"] != 16
  for key in ("num_heads", "block_use_swiglu", "theta", "conv_dim_out", "use_pos_enc"):
    assert items[key]["scope"] == "stored_only"
    assert items[key]["effective"] == items[key]["control_effective"] == raw[key]
  assert model.config.to_dict() == before

  adjusted = dict(raw, block_auto_adjust_ff_dim=True, tie_embedding=False, conv_dim_out=64)
  controls = decoder_fields(*paired(adjusted))["selectors"]
  assert controls["block_auto_adjust_ff_dim"]["effective"] == 16
  assert controls["tie_embedding"]["control_effective"] is True
  assert controls["conv_dim_out"]["effective"] == 32
  assert "block_multiple_of" not in controls and "block_ffn_dim_multiplier" not in controls


def test_lfm2_rejects_wrong_or_missing_observations(liquid, monkeypatch):
  from decoder_fields import decoder_fields

  raw, model, graphs = liquid
  for key, value in (("num_heads", 8), ("tie_embedding", 1), ("block_ff_dim", 52)):
    with pytest.raises(ValueError, match=key):
      decoder_fields(dict(raw, **{key: value}), model, graphs)
  with pytest.raises(ValueError, match="decode"):
    decoder_fields(raw, model, graphs[:1])
  with monkeypatch.context() as patch:
    patch.setattr(model.model.layers[-1].feed_forward.w2, "in_features", 16)
    with pytest.raises(ValueError, match="width|projection"):
      decoder_fields(raw, model, graphs)
  with monkeypatch.context() as patch:
    patch.setattr(graphs[-1].model, "intermediate_size", 16)
    with pytest.raises(ValueError, match="width"):
      decoder_fields(raw, model, graphs)
  assert decoder_fields(raw, model, graphs)["selectors"]["tie_embedding"]["effective"] is True


@pytest.fixture(scope="module")
def star():
  return paired(
    {
      "model_type": "starcoder2",
      "architectures": ["Starcoder2ForCausalLM"],
      "vocab_size": 64,
      "hidden_size": 32,
      "intermediate_size": 64,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "max_position_embeddings": 128,
      "sliding_window": 64,
      "hidden_act": "gelu_pytorch_tanh",
      "activation_function": "gelu",
      "mlp_type": "default",
      "norm_type": "layer_norm",
      "norm_epsilon": 1e-5,
      "layer_norm_epsilon": 1e-5,
      "attention_softmax_in_fp32": True,
      "scale_attention_softmax_in_fp32": True,
      "scale_attn_weights": True,
      "dtype": "bfloat16",
    }
  )


def test_star_controls_are_scoped_to_observable_operations(star):
  from decoder_fields import decoder_fields

  raw, model, graphs = star
  before = model.config.to_dict()
  items = decoder_fields(*star)["selectors"]
  assert len(items) == 7
  assert all(r["scope"] == "stored_only" and r["control"] != raw[k] for k, r in items.items())
  assert items["activation_function"]["effective"] == "gelu_pytorch_tanh"
  assert items["layer_norm_epsilon"]["effective"] == 1e-5
  assert items["scale_attn_weights"]["effective"] == 8**-0.5
  assert items["attention_softmax_in_fp32"]["effective"] == {
    "eager": "float32",
    "sdpa": "unknown",
  }
  assert items["scale_attention_softmax_in_fp32"]["effective"] == {
    "eager_scores": graphs[0].model.dtype,
    "eager_softmax": "float32",
    "sdpa": "unknown",
  }
  assert model.config.to_dict() == before


def test_star_controls_reject_wrong_layers_and_missing_softmax(star, monkeypatch):
  from copy import deepcopy

  import torch
  from decoder_fields import decoder_fields

  raw, model, graphs = star
  with pytest.raises(ValueError, match="attention_softmax_in_fp32"):
    decoder_fields(dict(raw, attention_softmax_in_fp32=1), model, graphs)
  for owner, key, bad, error in (
    ("mlp", "act", torch.nn.GELU(), "activation"),
    ("input_layernorm", "eps", 0.02, "LayerNorm"),
    ("self_attn", "scaling", 1.0, "scal"),
  ):
    broken = deepcopy(model)
    setattr(getattr(broken.model.layers[-1], owner), key, bad)
    with pytest.raises(ValueError, match=error):
      decoder_fields(raw, broken, graphs)

  # Preserve shapes and values while bypassing the observed functional call.
  with monkeypatch.context() as patch:
    patch.setattr(torch.nn.functional, "softmax", lambda x, dim, dtype: x.softmax(dim, dtype=dtype))
    with pytest.raises(ValueError, match="eager"):
      decoder_fields(*star)
  assert decoder_fields(*star)["selectors"]["norm_type"]["effective"] == "LayerNorm"


@pytest.fixture(scope="module")
def mamba():
  return paired(
    {
      "model_type": "mamba",
      "architectures": ["MambaForCausalLM"],
      "vocab_size": 120,
      "hidden_size": 32,
      "num_hidden_layers": 2,
      "state_size": 8,
      "layer_norm_epsilon": 1e-5,
      "rms_norm": True,
      "fused_add_norm": True,
      "pad_vocab_size_multiple": 8,
      "ssm_cfg": {},
    }
  )


def test_mamba_retained_inputs_do_not_establish_padding_or_fusion(mamba):
  from decoder_fields import decoder_fields

  raw, model, graphs = mamba
  before = model.config.to_dict()
  rows = decoder_fields(*mamba)["selectors"]
  assert len(rows) == 4
  for key, (control, effective) in {
    "rms_norm": (False, "MambaRMSNorm"),
    "fused_add_norm": (False, "separate_add"),
    "pad_vocab_size_multiple": (16, 120),
    "ssm_cfg": ({"d_state": 16}, 8),
  }.items():
    item = rows[key]
    assert item["scope"] == "stored_only" and item["control"] == control
    assert item["effective"] == item["control_effective"] == effective
  assert model.config.to_dict() == before and raw["ssm_cfg"] == {}
  missing = {k: v for k, v in raw.items() if k not in ("ssm_cfg", "rms_norm", "fused_add_norm")}
  assert set(decoder_fields(missing, full_model(missing), graphs)["selectors"]) == {
    "pad_vocab_size_multiple"
  }


def test_mamba_controls_require_typed_inputs_and_intact_paths(mamba, monkeypatch):
  from decoder_fields import decoder_fields

  raw, model, graphs = mamba
  for key, bad in (
    ("ssm_cfg", {"d_state": 8}),
    ("rms_norm", 1),
    ("fused_add_norm", "true"),
    ("pad_vocab_size_multiple", 0),
  ):
    changed = dict(raw, **{key: bad})
    with pytest.raises(ValueError, match=key):
      decoder_fields(changed, full_model(changed), graphs)
  layer = model.backbone.layers[-1]
  for module, key, bad, error in (
    (layer, "residual_in_fp32", False, "block"),
    (layer.mixer, "ssm_state_size", 2, "Mamba"),
    (model.backbone.norm_f, "variance_epsilon", 0.1, "norm|backbone"),
  ):
    with monkeypatch.context() as patch:
      patch.setattr(module, key, bad)
      with pytest.raises(ValueError, match=error):
        decoder_fields(*mamba)
  for graph in graphs:
    add = next(
      n for n in graph.nodes if n.op == "aten.add.Tensor" and n.namespace == "backbone/layers.0"
    )
    with monkeypatch.context() as patch:
      patch.setattr(add, "op", "aten.sub.Tensor")
      with pytest.raises(ValueError, match="residual"):
        decoder_fields(*mamba)
  with pytest.raises(ValueError, match="vocab_size"):
    decoder_fields(dict(raw, vocab_size=128), model, graphs)


@pytest.fixture(scope="module")
def granite():
  return paired(
    {
      "model_type": "granitemoehybrid",
      "architectures": ["GraniteMoeHybridForCausalLM"],
      "vocab_size": 128,
      "hidden_size": 32,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "num_hidden_layers": 3,
      "layer_types": ["mamba", "attention", "mamba"],
      "intermediate_size": 48,
      "shared_intermediate_size": 64,
      "mamba_n_heads": 4,
      "mamba_d_state": 8,
      "mamba_chunk_size": 8,
      "num_local_experts": 0,
      "num_experts_per_tok": 0,
      "normalization_function": "rmsnorm",
      "position_embedding_type": "nope",
      "max_position_embeddings": 128,
      "rope_theta": 10000,
    }
  )


def test_granite_separates_position_selection_from_inactive_base(granite):
  from decoder_fields import decoder_fields

  raw, model, _ = granite
  before = model.config.to_dict()
  rows = decoder_fields(*granite)["selectors"]
  assert len(rows) == 4
  position = rows["position_embedding_type"]
  assert position["scope"] == "inference" and position["control"] == "rope"
  assert position["effective"] == [] and position["control_effective"] == [1]
  theta = rows["rope_theta"]
  assert (
    theta["scope"] == "inactive" and theta["effective"] == theta["control_effective"] == "disabled"
  )
  assert (theta["enabled"], theta["enabled_control"]) == (10000, 20000)
  norm = rows["normalization_function"]
  assert norm["scope"] == "stored_only" and norm["effective"] == "GraniteMoeHybridRMSNorm"
  size = rows["intermediate_size"]
  assert size["scope"] == "inactive" and size["effective"] == size["control_effective"] == 64
  assert (size["enabled"], size["enabled_control"], size["shared_control"]) == (48, 96, 128)
  assert model.config.to_dict() == before and raw["layer_types"][0] == "mamba"
  routed = dict(raw, num_local_experts=4, num_experts_per_tok=2)
  assert len(decoder_fields(*paired(routed))["selectors"]) == 3


def test_granite_rejects_stale_controls_and_broken_owners(granite):
  from copy import deepcopy

  from decoder_fields import decoder_fields

  raw, model, graphs = granite
  for key, bad in (
    ("rope_theta", 20000),
    ("position_embedding_type", "rope"),
    ("normalization_function", "other"),
    ("intermediate_size", 12),
  ):
    with pytest.raises(ValueError, match=key):
      decoder_fields(dict(raw, **{key: bad}), model, graphs)
  layer = model.model.layers[-1]
  for site, key, bad, error in (
    ("model.layers.2.input_layernorm", "variance_epsilon", 0.25, "normalization"),
    ("model.layers.2.shared_mlp", "output_linear", layer.shared_mlp.input_linear, "projection"),
    ("model", "rotary_emb", layer.input_layernorm, "rotary"),
  ):
    broken = deepcopy(model)
    setattr(broken.get_submodule(site), key, bad)
    with pytest.raises(ValueError, match=error):
      decoder_fields(raw, broken, graphs)
  stale = deepcopy(graphs)
  stale[1].model.intermediate_size = 48
  with pytest.raises(ValueError, match="width"):
    decoder_fields(raw, model, stale)


@pytest.fixture(scope="module", params=["bamba", "nemotron_h", "zamba"])
def hybrid(request):
  from recurrent_numerics import tiny_config

  cfg = tiny_config(request.param)
  raw = cfg.to_dict()
  raw["num_hidden_layers"] = cfg.num_hidden_layers
  # Isolate generation checks from the supplemental mixer and schedule controls.
  for key in (
    "use_mamba_kernels",
    "mamba_hidden_act",
    "hidden_mamba_act",
    "attn_layer_period",
    "attn_layer_offset",
  ):
    raw.pop(key, None)
  graphs = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  raw["architectures"] = [graphs[0].model.resolved_class]
  return raw, full_model(raw).eval(), graphs


def test_generation_head_is_distinct_from_forward(hybrid):
  from decoder_fields import decoder_fields

  raw, model, graphs = hybrid
  before = model.config.to_dict()
  item = decoder_fields(raw, model, graphs)["selectors"]["num_logits_to_keep"]
  assert item["scope"] == "generation"
  assert item["caller"] == 5 and item["control"] == 2
  assert item["effective"] == [1, 1] and item["control_effective"] == [2, 1]
  assert item["forward"] == [8, 1] and item["cache_lengths"] == [8, 13, 14]
  assert model.config.to_dict() == before
  assert not model.lm_head._forward_hooks
  for count in (0, 12):
    data = dict(raw, num_logits_to_keep=count)
    assert decoder_fields(data, full_model(data), graphs)["selectors"]["num_logits_to_keep"][
      "effective"
    ] == [8, 1]


def test_generation_head_rejects_wrong_requests_and_dropped_history(hybrid, monkeypatch):
  from decoder_fields import decoder_fields

  raw, model, graphs = hybrid
  with pytest.raises(ValueError, match="num_logits_to_keep"):
    decoder_fields(dict(raw, num_logits_to_keep=True), model, graphs)
  with monkeypatch.context() as patch:
    patch.setattr(graphs[1].trace, "cache_len", 12)
    with pytest.raises(ValueError, match="request"):
      decoder_fields(raw, model, graphs)
  with monkeypatch.context() as patch:
    patch.setattr(graphs[0].outputs[0], "shape", [1, 1, 128])
    with pytest.raises(ValueError, match="projection"):
      decoder_fields(raw, model, graphs)

  prepare = type(model).prepare_inputs_for_generation
  with (
    model.lm_head.register_forward_hook(lambda _, args, out: out[:, :0]),
    pytest.raises(ValueError, match="generation head"),
  ):
    decoder_fields(raw, model, graphs)
  for field, value in (("cache", None), ("logits_to_keep", True)):

    def changed(self, *args, field=field, value=value, **kwargs):
      result = prepare(self, *args, **kwargs)
      if kwargs.get("cache") is not None:
        result[field] = value
      return result

    with monkeypatch.context() as patch:
      patch.setattr(type(model), "prepare_inputs_for_generation", changed)
      with pytest.raises(ValueError, match="generation"):
        decoder_fields(raw, model, graphs)
  if raw["model_type"] == "bamba":
    nullable = dict(raw, num_logits_to_keep=None)
    with pytest.raises(ValueError, match="generation"):
      decoder_fields(nullable, full_model(nullable), graphs)


def test_zamba_schedule_uses_explicit_owners_even_when_the_defaults_disagree(monkeypatch):
  from decoder_fields import decoder_fields
  from recurrent_numerics import tiny_config

  data = tiny_config("zamba").to_dict()
  for key in ("hidden_mamba_act", "use_mamba_kernels", "num_logits_to_keep"):
    data.pop(key, None)
  data.update(
    architectures=["ZambaForCausalLM"],
    num_hidden_layers=10,
    layers_block_type=["hybrid" if i in (2, 6) else "mamba" for i in range(10)],
  )
  raw, model, graphs = paired(data)
  fields = decoder_fields(raw, model, graphs)["selectors"]
  for key, enabled in (("attn_layer_period", [2, 5, 9]), ("attn_layer_offset", [2, 3, 6, 9])):
    assert fields[key]["scope"] == "overridden"
    assert fields[key]["effective"] == fields[key]["control_effective"] == [2, 6]
    assert fields[key]["enabled"] == [2, 5, 8]
    assert fields[key]["enabled_control"] == enabled
    with pytest.raises(ValueError, match=key):
      decoder_fields(dict(raw, **{key: True}), model, graphs)
  with pytest.raises(ValueError, match="schedule"):
    decoder_fields(dict(raw, layers_block_type=raw["layers_block_type"][::-1]), model, graphs)
  with monkeypatch.context() as patch:
    patch.setattr(graphs[-1].model, "layer_types", model.config.layer_types[::-1])
    with pytest.raises(ValueError, match="schedule"):
      decoder_fields(raw, model, graphs)


def test_hybrid_mixer_rejects_changed_convolution_activations(hybrid, monkeypatch):
  from llm_dag_tracer import verify

  raw, model, graphs = hybrid
  layers = model.model.layers
  nemotron = raw["model_type"] == "nemotron_h"
  i = max(i for i, t in enumerate(model.config.layer_types) if t in ("linear_attention", "hybrid"))
  layer = layers[i]
  mixer = layer.mixer if nemotron else getattr(layer, "mamba_decoder", layer).mamba
  for graph in graphs:
    verify.recurrent_geometry(model, graph)
    kernel = next(n for n in reversed(graph.nodes) if n.op == "aten.conv1d.default")
    sliced = next(n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == kernel.id)
    active = next(n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == sliced.id)
    assert active.op == "aten.silu.default"
    for obj, key, change in (
      (active, "op", "aten.relu.default"),
      (sliced, "attrs", dict(sliced.attrs, arg_2="1")),
      (mixer, "activation", "relu"),
      (mixer, "activation", None),
    ):
      with monkeypatch.context() as patch:
        patch.setattr(obj, key, change)
        with pytest.raises(ValueError, match="convolution"):
          verify.recurrent_geometry(model, graph)
    verify.recurrent_geometry(model, graph)


def test_hybrid_mixer_settings_are_distinct_from_device_dispatch(hybrid, monkeypatch):
  from decoder_fields import decoder_fields

  data, _, graphs = hybrid
  raw: dict = dict(data, use_mamba_kernels=True)
  family = raw["model_type"]
  if family == "nemotron_h":
    raw.update(mamba_hidden_act="silu", num_query_groups=4, rms_norm_eps=raw["layer_norm_epsilon"])
  elif family == "zamba":
    raw["hidden_mamba_act"] = "silu"
  model = full_model(raw).eval()
  rows = decoder_fields(raw, model, graphs)["selectors"]
  kernels = rows["use_mamba_kernels"]
  assert kernels["scope"] == "stored_only" and kernels["control"] is False
  assert kernels["effective"] == kernels["control_effective"] == "aten.conv1d.default"
  if family != "bamba":
    activation = rows["hidden_mamba_act" if family == "zamba" else "mamba_hidden_act"]
    assert activation["scope"] == "inference"
    assert (activation["effective"], activation["control_effective"]) == ("silu", "relu")
  if family == "nemotron_h":
    for key, canonical in (
      ("num_query_groups", "num_key_value_heads"),
      ("rms_norm_eps", "layer_norm_epsilon"),
    ):
      assert rows[key]["consumer"] == canonical and rows[key]["scope"] == "stored_only"
      assert rows[key]["effective"] == rows[key]["control_effective"] == raw[canonical]
    with monkeypatch.context() as patch:
      patch.setattr(model.model.layers[-1].norm, "variance_epsilon", 0.125)
      with pytest.raises(ValueError, match="norm"):
        decoder_fields(raw, model, graphs)
  with pytest.raises(ValueError, match="use_mamba_kernels"):
    decoder_fields(dict(raw, use_mamba_kernels=1), model, graphs)


@pytest.fixture(scope="module")
def falcon():
  return paired(
    {
      "model_type": "falcon",
      "architectures": ["FalconForCausalLM"],
      "num_hidden_layers": 3,
      "hidden_size": 32,
      "num_attention_heads": 4,
      "num_kv_heads": 2,
      "vocab_size": 64,
      "new_decoder_architecture": True,
      "parallel_attn": True,
      "apply_residual_connection_post_layernorm": False,
      "alibi": False,
    }
  )


def test_falcon_four_controls_bind_original_layers_and_paths(falcon):
  from config_inventory import typed
  from config_review import supported_scope
  from decoder_fields import decoder_fields

  raw, model, graphs = falcon
  before = model.config.to_dict()
  row = decoder_fields(raw, model, graphs)
  row["architecture"] = "FalconForCausalLM"
  inputs = {"/" + k: typed(v) for k, v in raw.items()}
  selectors = row["selectors"]
  assert len(selectors) == 4
  arch = selectors["new_decoder_architecture"]
  assert arch["effective"] == {"qkv_rows": 64, "kv_heads": 2}
  assert arch["control_effective"] == {"qkv_rows": 48, "kv_heads": 1}
  assert selectors["parallel_attn"]["legacy"] == ["parallel", "serial"]
  assert selectors["alibi"]["control_effective"] == "alibi"
  residual = "apply_residual_connection_post_layernorm"
  assert selectors[residual]["scope"] == "stored_only"
  for key, item in selectors.items():
    if key != residual:
      assert item["scope"] == "inference"
    assert supported_scope("decoders", key, row, item, inputs)
    for field in ("control", "control_effective", "effective", "scope", "legacy", "cache_lengths"):
      if field in item:
        assert not supported_scope(
          "decoders", key, row, {k: v for k, v in item.items() if k != field}, inputs
        )
  assert not supported_scope(
    "decoders", "new_decoder_architecture", row, arch, {**inputs, "/num_kv_heads": typed(True)}
  )
  assert model.config.to_dict() == before


def test_falcon_rejects_stale_projection_residual_and_missing_mask(falcon, monkeypatch):
  from decoder_fields import decoder_fields

  raw, model, graphs = falcon
  with monkeypatch.context() as patch:
    patch.setattr(model.transformer.h[-1].self_attention, "num_kv_heads", 1)
    with pytest.raises(ValueError, match="layer 2"):
      decoder_fields(raw, model, graphs)
  for op, port in (("aten.add_.Tensor", 1), ("aten.scaled_dot_product_attention.default", 3)):
    graph = graphs[1].model_copy(deep=True)
    node = next(n for n in graph.nodes if n.op == op)
    node.inputs[port].source_node_id = "missing"
    with pytest.raises(ValueError, match="decode|attention|mask"):
      decoder_fields(raw, model, [graphs[0], graph])
  for key in ("parallel_attn", "alibi", "apply_residual_connection_post_layernorm"):
    with pytest.raises(ValueError, match=key):
      decoder_fields({k: v for k, v in raw.items() if k != key}, model, graphs)


@pytest.mark.parametrize("parallel", [False, True])
def test_legacy_falcon_residual_layout_cannot_be_relabelled(falcon, parallel):
  from llm_dag_tracer.semantics import _Paths

  raw, model, graphs = paired(
    dict(falcon[0], new_decoder_architecture=False, parallel_attn=parallel)
  )
  for graph in graphs:
    paths = _Paths(graph)
    paths.dense_variant(model.config)
    other = type(model.config).from_dict(dict(raw, parallel_attn=not parallel))
    with pytest.raises((KeyError, ValueError)):
      paths.dense_variant(other)


def test_falcon_alibi_requires_scaled_position_bias(falcon):
  from decoder_fields import falcon_profile

  raw, model, graphs = paired(dict(falcon[0], alibi=True))
  falcon_profile(raw, model, graphs)
  for op, key, value in (
    ("aten.div.Tensor", "arg_1", "1.0"),
    ("aten.cumsum.default", "arg_1", "0"),
  ):
    graph = graphs[1].model_copy(deep=True)
    next(n for n in graph.nodes if n.op == op).attrs[key] = value
    with pytest.raises(ValueError, match="decode"):
      falcon_profile(raw, model, [graphs[0], graph])


@pytest.mark.parametrize(
  "family,arch",
  [("olmo", "OlmoForCausalLM"), ("olmoe", "OlmoeForCausalLM"), ("phi", "PhiForCausalLM")],
)
def test_null_attention_evidence_separates_raw_and_resolved(family, arch, monkeypatch):
  from config_inventory import typed
  from config_review import supported_scope
  from decoder_fields import decoder_fields

  phi = family == "phi"
  key = "num_key_value_heads" if phi else "clip_qkv"
  options: dict = {"num_experts": 4, "num_experts_per_tok": 2} if family == "olmoe" else {}
  if not phi:
    options.update(clip_qkv=None)
  raw, model, graphs = paired(
    dict(
      model_type=family,
      architectures=[arch],
      num_hidden_layers=2,
      hidden_size=32,
      num_attention_heads=4,
      num_key_value_heads=None if phi else 4,
      intermediate_size=64,
      vocab_size=64,
      **options,
    )
  )
  original = model.config.to_dict()
  inputs = {"/" + k: typed(v) for k, v in raw.items()}
  row = dict(decoder_fields(raw, model, graphs), architecture=arch)
  item = row["selectors"][key]
  assert item["expected"] is None and item["scope"] == "inference"
  assert item["omitted"] == item["effective"]
  if phi:
    assert item["observed"] == 4 and item["control"] == 2
    assert item["effective"] == {"kv_heads": 4, "kv_rows": 32, "cache_lengths": [8, 13, 14]}
    assert item["control_effective"] == {"kv_heads": 2, "kv_rows": 16, "cache_lengths": [8, 13, 14]}
  else:
    assert item["observed"] is None and item["control"] == 1.0
    assert item["effective"] == []
    assert item["control_effective"] == [-1.0, 1.0]
    assert item["zero_limits"] == [-0.0, 0.0]
  assert supported_scope("decoders", key, row, item, inputs)
  for field in (
    "control",
    "control_effective",
    "expected",
    "observed",
    "omitted",
    "effective",
    "zero_limits",
  ):
    if field in item:
      assert not supported_scope(
        "decoders", key, row, {k: v for k, v in item.items() if k != field}, inputs
      )
  assert not supported_scope("decoders", key, row, dict(item, control=True), inputs)
  assert not supported_scope("decoders", key, row, dict(item, observed=False), inputs)
  assert model.config.to_dict() == original
  assert not decoder_fields({k: v for k, v in raw.items() if k != key}, model, graphs)["selectors"]
  with monkeypatch.context() as patch:
    patch.setattr(model.config, key, item["control"])
    with pytest.raises(ValueError, match=key):
      decoder_fields(raw, model, graphs)
  with monkeypatch.context() as patch:
    patch.setattr(model.model.layers[-1].self_attn, "layer_idx", 0)
    with pytest.raises(ValueError, match="owner"):
      decoder_fields(raw, model, graphs)
  with monkeypatch.context() as patch:
    patch.setattr(graphs[-1].trace, "cache_len", 12)
    with pytest.raises(ValueError, match="decode"):
      decoder_fields(raw, model, graphs)


@pytest.mark.parametrize(
  "family,arch,extras",
  [
    ("qwen2", "Qwen2ForCausalLM", {"use_mrope": False}),
    (
      "llama",
      "LlamaForCausalLM",
      {"is_llama_config": True, "rope_interleaved": False, "activation": "swiglu"},
    ),
    (
      "phi3",
      "Phi3ForCausalLM",
      {"full_attn_mod": 1, "interpolate_factor": 1, "lm_head_bias": False},
    ),
    ("nemotron", "NemotronForCausalLM", {"kv_channels": 8}),
  ],
)
def test_retained_attention_extras_require_live_consumers(family, arch, extras, monkeypatch):
  import torch
  from config_inventory import leaves, typed
  from config_review import supported_scope
  from decoder_fields import decoder_fields

  raw: dict = dict(
    model_type=family,
    architectures=[arch],
    num_hidden_layers=2,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    hidden_act="relu2" if family == "nemotron" else "silu",
    max_position_embeddings=32,
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    **extras,
  )
  if family == "phi3":
    raw.update(
      sliding_window=64,
      original_max_position_embeddings=16,
      rope_parameters={
        "rope_type": "longrope",
        "partial_rotary_factor": 0.5,
        "original_max_position_embeddings": 16,
        "factor": 2.0,
        "short_factor": [1.0, 1.5],
        "long_factor": [2.0, 3.0],
      },
    )
  raw, model, graphs = paired(raw)
  inputs = {pointer: typed(v) for pointer, v in leaves(raw)}
  row = dict(decoder_fields(raw, model, graphs), architecture=arch)
  assert row["selectors"].keys() == extras.keys()
  expected = {
    "use_mrope": "split_half",
    "rope_interleaved": "split_half",
    "activation": "silu",
    "is_llama_config": "LlamaForCausalLM",
    "kv_channels": 8,
    "full_attn_mod": {"mask": "sliding_attention", "window": 64},
    "interpolate_factor": {"rope_type": "longrope", "boundaries": [16, 32]},
    "lm_head_bias": False,
  }
  for key, item in row["selectors"].items():
    assert item["scope"] == "stored_only"
    assert item["effective"] == item["control_effective"] == expected[key]
    assert supported_scope("decoders", key, row, item, inputs)
    for edit in (
      {"consumer": "other"},
      {"scope": "inference"},
      {"effective": "other", "control_effective": "other"},
      {"control": raw[key]},
    ):
      assert not supported_scope("decoders", key, row, dict(item, **edit), inputs)
  assert not decoder_fields({k: v for k, v in raw.items() if k not in extras}, model, graphs)[
    "selectors"
  ]
  with monkeypatch.context() as patch:
    last = model.model.layers[-1]
    if family == "llama":
      # Keep the same folding groups so the activation probe sees the substitution.
      for layer in model.model.layers:
        patch.setattr(layer.mlp, "act_fn", torch.nn.ReLU())
    elif family == "phi3":
      patch.setattr(model.lm_head, "bias", torch.nn.Parameter(torch.empty(64, device="meta")))
    else:
      patch.setattr(last.self_attn, "head_dim", 4)
    with pytest.raises(ValueError, match="activation|projection|head_dim|bias|width"):
      decoder_fields(raw, model, graphs)
  graph = graphs[1].model_copy(deep=True)
  call = next(
    node for node in graph.nodes if node.op == "aten.scaled_dot_product_attention.default"
  )
  call.inputs[3].source_node_id = "missing"
  with pytest.raises(ValueError, match="mask"):
    decoder_fields(raw, model, [graphs[0], graph])
