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
