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
