import pytest
from transformers import Phi3Config

from llm_dag_tracer import trace_model, verify
from llm_dag_tracer.causal_inventory import full_model


@pytest.fixture(scope="module")
def partial():
  cfg = Phi3Config(
    architectures=["Phi3ForCausalLM"],
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=1,
    intermediate_size=64,
    max_position_embeddings=32,
    original_max_position_embeddings=16,
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    rope_parameters={
      "rope_type": "longrope",
      "partial_rotary_factor": 0.5,
      "original_max_position_embeddings": 16,
      "factor": 2.0,
      "short_factor": [1.0, 1.5],
      "long_factor": [2.0, 3.0],
    },
  )
  raw = cfg.to_dict()
  return (
    raw,
    full_model(raw).eval(),
    [
      trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
      trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
    ],
  )


def test_transition_and_continuation(partial, monkeypatch):
  from position_fields import position_fields

  raw, model, pair = partial
  clean = position_fields(raw, model, pair)
  grid = clean["grids"][0]
  assert grid["layers"] == [0] and grid["width"] == grid["unrotated"] == 4
  assert grid["probes"][0]["positions"] == [14, 15, 16, 17]
  assert grid["probes"][0]["changes"] == [16]
  assert grid["probes"][1]["changes"] == []
  assert clean["rebuild_at_lengths"] == [17]
  assert clean["checks"]["max_position_embeddings"]["observed"] == 32
  with pytest.raises(ValueError, match="prefill and decode"):
    position_fields(raw, model, pair[:1])
  with pytest.raises(ValueError, match="context"):
    position_fields(dict(raw, max_position_embeddings=14), model, pair)
  with pytest.raises(ValueError, match="original_max_position_embeddings"):
    position_fields(dict(raw, original_max_position_embeddings=15), model, pair)
  with pytest.raises(ValueError, match="long_factor"):
    position_fields(
      dict(raw, rope_parameters=dict(raw["rope_parameters"], long_factor=[3.0, 2.0])), model, pair
    )
  prepare = model.prepare_inputs_for_generation
  with monkeypatch.context() as patch:

    def reuse(ids, **kwargs):
      prepared = prepare(ids, **kwargs)
      prepared.update(cache=kwargs["cache"], input_ids=ids[:, -1:])
      return prepared

    patch.setattr(model, "prepare_inputs_for_generation", reuse)
    with pytest.raises(ValueError, match="cache rebuild"):
      position_fields(raw, model, pair)
  cls = type(model.model.rotary_emb)
  original = cls.forward

  def shifted(self, x, position_ids):
    return original(self, x, position_ids + (position_ids == 16).long())

  with monkeypatch.context() as patch:
    patch.setattr(cls, "forward", shifted)
    for graph in pair:
      assert verify.attention_geometry(model, graph) == "gqa"
    with pytest.raises(ValueError, match="rotation.*16"):
      position_fields(raw, model, pair)
  assert position_fields(raw, model, pair) == clean


def test_each_rotary_flag_requires_the_original_module_and_both_owners(monkeypatch):
  from position_fields import position_fields
  from test_cache_profiles import tiny

  raw: dict = dict(
    tiny("smollm3"),
    num_hidden_layers=4,
    no_rope_layer_interval=3,
    no_rope_layers=[1, 0, 1, 0],
    max_position_embeddings=32,
  )
  model = full_model(raw).eval()
  pair = [
    trace_model(model.config, mode="prefill", seq_len=8, enrich=False),
    trace_model(model.config, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  last = model.model.layers[-1]
  with monkeypatch.context() as patch:
    patch.setattr(last.self_attn, "use_rope", False)
    with pytest.raises(ValueError, match="layer 3.*rotary"):
      verify.framework_layer_type(last, 3)
    with pytest.raises(ValueError, match="layer 3.*rotary"):
      verify.attention_geometry(model, pair[1])
  with monkeypatch.context() as patch:
    patch.delattr(last.self_attn, "use_rope")
    with pytest.raises(ValueError, match="layer 3.*rotary"):
      verify.attention_geometry(model, pair[0])

  clean = position_fields(raw, model, pair)
  selectors = clean["selectors"]
  assert selectors["no_rope_layer_interval"]["scope"] == "overridden"
  assert clean["unrotated_layers"] == [1, 3]
  for i, flag in enumerate(raw["no_rope_layers"]):
    row = selectors[f"no_rope_layers/{i}"]
    assert row["source"] == f"/no_rope_layers/{i}"
    assert row["observed"] == row["expected"] == flag
    assert row["owners"] == {"prefill": i % 2, "decode": i % 2}
    assert row["status"] == "verified"
    changed = list(raw["no_rope_layers"])
    changed[i] = 1 - flag
    with pytest.raises(ValueError, match=f"no_rope_layers/{i}"):
      position_fields(dict(raw, no_rope_layers=changed), model, pair)
  with pytest.raises(ValueError, match="no_rope_layer_interval"):
    position_fields(dict(raw, no_rope_layer_interval=2), model, pair)
  with monkeypatch.context() as patch:
    patch.setattr(pair[1].layer_folding.mappings[1], "original_layer_indices", [1, 2])
    with pytest.raises(ValueError, match="mapping"):
      position_fields(raw, model, pair)
  assert position_fields(raw, model, pair) == clean
  derived = dict(raw, no_rope_layers=None, no_rope_layer_interval=2)
  fallback = position_fields(derived, full_model(derived).eval(), pair)
  assert list(fallback["selectors"]) == ["no_rope_layer_interval"]
  assert fallback["selectors"]["no_rope_layer_interval"]["scope"] == "inference"
  assert fallback["unrotated_layers"] == clean["unrotated_layers"]


def test_default_phi_grid_has_a_separate_generation_boundary():
  from position_fields import position_fields

  cfg = Phi3Config(
    architectures=["Phi3ForCausalLM"],
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=1,
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    original_max_position_embeddings=16,
    max_position_embeddings=16,
    rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.5},
  )
  raw = dict(cfg.to_dict(), partial_rotary_factor=0.5, rope_parameters=None)
  model = full_model(raw).eval()
  pair = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  result = position_fields(raw, model, pair)
  assert result["rebuild_at_lengths"] == [17]
  assert result["grids"][0]["probes"][0]["changes"] == []
  assert result["selectors"]["original_max_position_embeddings"]["observed"] == 16
  assert result["selectors"]["partial_rotary_factor"]["width"] == 4
  with pytest.raises(ValueError, match="partial_rotary_factor"):
    position_fields(dict(raw, partial_rotary_factor=0.501), model, pair)


def test_unknown_context_never_uses_generation_or_tokenizer():
  from position_fields import position_fields
  from test_verification_matrix import recurrent_capture

  from llm_dag_tracer import GraphIR

  raw, _, graphs = recurrent_capture("mamba")
  raw.update(model_max_length=int(1e30), max_length=128)
  model = full_model(raw).eval()
  pair = [GraphIR.model_validate_json(graphs[mode]) for mode in ("prefill", "decode")]
  result = position_fields(raw, model, pair)
  assert not result["grids"]
  assert result["checks"]["max_position_embeddings"]["status"] == "unknown"
  pair[1].model.max_position_embeddings = pair[1].trace.cache_len + 1
  with pytest.raises(ValueError, match="context"):
    position_fields(raw, model, pair)


def test_dynamic_grid_keeps_old_keys():
  from position_fields import position_fields
  from transformers import Qwen3Config

  cfg = Qwen3Config(
    architectures=["Qwen3ForCausalLM"],
    hidden_size=32,
    num_hidden_layers=2,
    vocab_size=64,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=16,
    rope_parameters={"rope_type": "dynamic", "factor": 2.0},
  )
  raw = cfg.to_dict()
  pair = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  grid = position_fields(raw, full_model(raw).eval(), pair)["grids"][0]
  assert grid["probes"] == [
    {"boundary": 16, "positions": [14, 15, 16, 17], "changes": [16, 17], "cache_layer": 0}
  ]
  assert grid["attention_scale"] == 1.0
