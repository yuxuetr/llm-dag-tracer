import pytest
from recurrent_numerics import tiny_config

from llm_dag_tracer import trace_model, verify
from llm_dag_tracer.causal_inventory import full_model


@pytest.fixture(
  scope="module",
  params=["bamba", "granitemoehybrid", "nemotron_h", "qwen3_next", "falcon_mamba", "rwkv", "zamba"],
)
def states(request):
  cfg = tiny_config(request.param)
  raw = cfg.to_dict()
  if request.param == "falcon_mamba":
    raw["expand"] = 16
  graphs = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  raw["architectures"] = [graphs[0].model.resolved_class]
  return raw, full_model(raw).eval(), graphs


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba", "nemotron_h", "zamba"])
def test_time_step_bias_is_initialized_without_touching_the_reference(family, monkeypatch):
  import torch
  from recurrent_fields import time_step_fields

  cfg = tiny_config(family)
  raw = cfg.to_dict()
  raw["architectures"] = [
    {
      "mamba": "MambaForCausalLM",
      "falcon_mamba": "FalconMambaForCausalLM",
      "zamba": "ZambaForCausalLM",
      "nemotron_h": "NemotronHForCausalLM",
    }[family]
  ]
  model = full_model(raw).eval()
  layer = (model.backbone if hasattr(model, "backbone") else model.model).layers[0]
  mixer = layer.mamba if family == "zamba" else layer.mixer
  before = model.config.to_dict()
  rng = torch.get_rng_state()
  clean = time_step_fields(raw, model, mixer)
  assert set(clean) == {"time_step_min", "time_step_max", "time_step_floor"}
  assert all(r["scope"] == "initialization" and r["status"] == "verified" for r in clean.values())
  assert clean["time_step_floor"]["clamped"] == 0
  assert clean["time_step_floor"]["control_clamped"] > 0
  assert torch.equal(rng, torch.get_rng_state())
  assert model.config.to_dict() == before
  assert all(p.is_meta for p in model.parameters())
  for key in clean:
    with pytest.raises(ValueError, match=key):
      time_step_fields({k: v for k, v in raw.items() if k != key}, model, mixer)
    with pytest.raises(ValueError, match=key):
      time_step_fields(dict(raw, **{key: True}), model, mixer)
    with pytest.raises(ValueError, match=key):
      time_step_fields(dict(raw, **{key: raw[key] * 1.1}), model, mixer)

  # This change leaves the pinned run untouched and breaks only the clamp control.
  init = type(model)._init_weights

  def ignore_floor(self, module):
    self.config.time_step_floor = raw["time_step_floor"]
    init(self, module)

  with monkeypatch.context() as patch:
    patch.setattr(type(model), "_init_weights", ignore_floor)
    with pytest.raises(ValueError, match="time_step_floor"):
      time_step_fields(raw, model, mixer)
  assert torch.equal(rng, torch.get_rng_state())
  assert model.config.to_dict() == before
  assert time_step_fields(raw, model, mixer) == clean


def test_mamba_legacy_width_and_depth_are_not_dependencies():
  from recurrent_fields import recurrent_fields

  cfg = tiny_config("mamba")
  raw = dict(
    cfg.to_dict(),
    architectures=["MambaForCausalLM"],
    n_layer=2,
    d_model=48,
    d_inner=16,
    dt_rank="auto",
  )
  graphs = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  model = full_model(raw).eval()
  fields = recurrent_fields(raw, model, graphs)["selectors"]
  assert fields["expand"]["scope"] == "overridden"
  for key, live in (("d_model", 32), ("n_layer", 2), ("dt_rank", 2), ("d_inner", 64)):
    assert fields[key]["scope"] == "stored_only"
    assert fields[key]["effective"] == live
    assert fields[key]["matches_effective"] == (key in ("n_layer", "dt_rank"))
    changed = recurrent_fields(dict(raw, **{key: 3}), model, graphs)["selectors"]
    assert changed[key]["status"] == "mismatch"
    assert changed["expand"] == fields["expand"]
  changed = recurrent_fields(dict(raw, intermediate_size=65), model, graphs)
  assert changed["selectors"]["expand"]["status"] != "verified"
  for value in (True, None, "32", 0):
    with pytest.raises(ValueError, match="d_model"):
      recurrent_fields(dict(raw, d_model=value), model, graphs)
  implicit = {k: v for k, v in raw.items() if k != "intermediate_size"}
  active = recurrent_fields(implicit, full_model(implicit).eval(), graphs)["selectors"]["expand"]
  assert active["scope"] == "inference" and active["status"] == "verified"
  assert recurrent_fields(raw, model, graphs)["selectors"] == fields


def check_bound_scan_chunk(states, monkeypatch):
  raw, model, (prefill, decode) = states
  assert verify.recurrent_geometry(model, prefill) is None
  assert verify.recurrent_geometry(model, decode) == "grouped_state"
  layer = model.model.layers[0]
  mixer = layer.mixer if raw["model_type"] == "nemotron_h" else layer.mamba
  with monkeypatch.context() as patch:
    patch.setattr(mixer, "chunk_size", 9)
    with pytest.raises(ValueError, match="chunk"):
      verify.recurrent_geometry(model, prefill)
  node = next(
    n for n in prefill.nodes if n.op == "aten.cumsum.default" and n.attrs["arg_1"] == "-1"
  )
  with monkeypatch.context() as patch:
    patch.setattr(node.outputs[0], "shape", [1, 8, 2, 4])
    with pytest.raises(ValueError, match="recurrent arithmetic"):
      verify.recurrent_geometry(model, prefill)
  assert verify.recurrent_geometry(model, prefill) is None


def test_fixed_state_fields(states, monkeypatch):
  from recurrent_fields import recurrent_fields

  raw, model, graphs = states
  clean = recurrent_fields(raw, model, graphs)
  checks = clean["checks"]
  assert all(v["status"] == "verified" for v in checks.values())
  family = raw["model_type"]
  if family in ("bamba", "granitemoehybrid", "nemotron_h"):
    check_bound_scan_chunk(states, monkeypatch)
    chunk = "chunk_size" if family == "nemotron_h" else "mamba_chunk_size"
    assert clean["selectors"][chunk] == checks[chunk]
    assert checks[chunk]["scope"] == "prefill"
  field, changed, size = {
    "bamba": ("mamba_chunk_size", 4, 2 * (160 * 4 + 8 * 16 * 8) * 4),
    "granitemoehybrid": ("mamba_conv_bias", 1, 2 * (160 * 4 + 8 * 16 * 8) * 4),
    "nemotron_h": ("n_groups", 1, (160 * 4 + 8 * 16 * 8) * 4),
    "qwen3_next": ("linear_num_key_heads", 1, 2 * (96 * 4 + 4 * 16 * 8) * 4),
    "falcon_mamba": ("time_step_rank", 3, 2 * 64 * (4 + 8) * 4),
    "rwkv": ("rescale_every", 1, 3 * 5 * 32 * 4),
    "zamba": ("mamba_dt_rank", 3, 6 * 128 * (4 + 8) * 4),
  }[family]
  assert checks["fixed_state_bytes"]["expected"] == size
  if family == "falcon_mamba":
    assert clean["selectors"]["expand"]["effective"] == 64
    assert clean["selectors"]["expand"]["matches_effective"] is False
    assert checks["expand"]["scope"] == "overridden"
    assert checks["expand"]["observed"] == 16
    assert checks["intermediate_size"]["observed"] == 64
    assert "time_step_scale" in clean["initialization"]
    assert "time_step_scale" not in checks
  edited = recurrent_fields(dict(raw, **{field: changed}), model, graphs)
  assert edited["checks"][field]["status"] == "mismatch"
  missing = {k: v for k, v in raw.items() if k != field}
  assert recurrent_fields(missing, model, graphs)["checks"][field]["status"] == "unknown"
  if family == "qwen3_next":
    assert clean["owners"] == [0, 2]
    assert checks["chunk_size"]["observed"] == 64
    shifted = dict(raw, layer_types=raw["layer_types"][::-1])
    assert recurrent_fields(shifted, model, graphs)["checks"]["layer_types"]["status"] == "mismatch"
    with pytest.raises(ValueError, match="full_attention_interval"):
      recurrent_fields(dict(raw, layer_types=None, full_attention_interval=False), model, graphs)
    state = next(t for t in graphs[1].outputs if t.name == "present_recurrent_0")
    with monkeypatch.context() as patch:
      patch.setattr(state, "shape", [1, 4, 8, 16])
      with pytest.raises(ValueError, match="present_recurrent"):
        recurrent_fields(raw, model, graphs)
  with pytest.raises(ValueError, match="prefill and decode"):
    recurrent_fields(raw, model, graphs[:1])
  assert recurrent_fields(raw, model, graphs) == clean


@pytest.mark.parametrize("fold", [True, False])
def test_gemma_temporal_owners(fold, monkeypatch):
  from llm_dag_tracer.semantics import check_paths

  cfg = tiny_config("recurrent_gemma")
  cfg.lru_width, cfg.conv1d_width = 48, 2
  cfg.block_types = ["attention", "recurrent"]
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(cfg, mode="decode", cache_len=3, fold_layers=fold, enrich=False)
  path = "recurrent_gemma_state"
  assert verify.recurrent_geometry(model, graph) == path
  layer = model.model.layers[3]
  owner = layer.temporal_block
  for obj, key, bad in (
    (owner.conv_1d, "groups", 1),
    (owner, "lru_width", 64),
    (owner, "conv1d_width", 4),
    (owner.rg_lru, "num_attention_heads", 2),
    (owner.rg_lru, "block_width", 16),
    (model.config, "conv1d_width", 4),
    (model.config, "block_types", ["recurrent", "attention"]),
    (graph.model, "num_attention_heads", 2),
  ):
    with monkeypatch.context() as change:
      change.setattr(obj, key, bad)
      with pytest.raises(ValueError, match="layer|Gemma"):
        verify.recurrent_geometry(model, graph)
  for other in model.model.layers[:2]:
    with monkeypatch.context() as change:
      change.setitem(layer._modules, "temporal_block", other.temporal_block)
      with pytest.raises(ValueError, match="layer 3"):
        verify.recurrent_geometry(model, graph)

  mappings = graph.layer_folding.mappings
  for obj, key, bad in (
    (graph.layer_folding, "mappings", mappings[:-1]),
    (mappings[-1], "archetype", "sliding_attention|dense"),
    (mappings[-1], "original_layer_indices", [1, 1] if fold else [1]),
    (mappings[-1], "traced_layer_idx", 0),
    (mappings[1], "repeat_count", 3),
  ):
    with monkeypatch.context() as change:
      change.setattr(obj, key, bad)
      assert check_paths(graph)[path] != "match"
      with pytest.raises(ValueError):
        verify.recurrent_geometry(model, graph)

  tail = next(n for n in graph.nodes if n.label == "present_conv_1")
  edge = next(e for e in graph.edges if e.dst_node == tail.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=path + ": unsupported"):
    verify.recurrent_geometry(model, graph)
  graph.edges.append(edge)
  assert verify.recurrent_geometry(model, graph) == path
  prefill = trace_model(cfg, seq_len=3, fold_layers=fold, enrich=False)
  assert verify.recurrent_geometry(model, prefill) is None


def test_gemma_attention_only_has_no_recurrent_path():
  from llm_dag_tracer.semantics import check_paths

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["attention"]
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(cfg, mode="decode", cache_len=3, enrich=False)
  assert check_paths(graph)["recurrent_gemma_state"] == "unsupported"
  assert verify.recurrent_geometry(model, graph) is None
