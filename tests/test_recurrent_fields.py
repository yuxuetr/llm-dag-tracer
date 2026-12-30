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
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_gemma_temporal_owners(mode, fold, monkeypatch):
  from llm_dag_tracer.semantics import check_paths

  cfg = tiny_config("recurrent_gemma")
  cfg.lru_width, cfg.conv1d_width = 48, 2
  cfg.block_types = ["attention", "recurrent"]
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(cfg, mode=mode, seq_len=3, cache_len=3, fold_layers=fold, enrich=False)
  path = "recurrent_gemma_state" if mode == "decode" else "recurrent_gemma_prefill"
  assert verify.recurrent_geometry(model, graph) == path
  layer = model.model.layers[3]
  owner = layer.temporal_block
  for obj, key, bad in (
    (owner.linear_x, "out_features", 64),
    (owner.linear_y, "bias", owner.linear_x.bias),
    (owner.linear_out, "in_features", 64),
    (owner.conv_1d, "bias", None),
    (owner.conv_1d, "groups", 1),
    (owner.conv_1d, "stride", (2,)),
    (owner.conv_1d, "padding", (0,)),
    (owner.conv_1d, "dilation", (2,)),
    (owner.conv_1d, "padding_mode", "reflect"),
    (owner, "lru_width", 64),
    (owner, "conv1d_width", 4),
    (owner.rg_lru, "num_attention_heads", 2),
    (owner.rg_lru, "block_width", 16),
    (model.config, "conv1d_width", 4),
    (model.config, "block_types", ["recurrent", "attention"]),
    (graph.model, "num_attention_heads", 2),
  ):
    saved = getattr(obj, key)
    setattr(obj, key, bad)
    with pytest.raises(ValueError, match="layer|Gemma"):
      verify.recurrent_geometry(model, graph)
    setattr(obj, key, saved)
    assert verify.recurrent_geometry(model, graph) == path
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

  if mode == "decode":
    tail = next(n for n in graph.nodes if n.label == "present_conv_1")
  else:
    tail = next(n for n in graph.nodes if n.op == "aten.copy_.default")
    with monkeypatch.context() as change:
      change.setitem(tail.attrs, "non_blocking", "True")
      with pytest.raises(ValueError, match=path + ": mismatch"):
        verify.recurrent_geometry(model, graph)
  edge = next(e for e in graph.edges if e.dst_node == tail.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=path + ": unsupported"):
    verify.recurrent_geometry(model, graph)
  graph.edges.append(edge)
  assert verify.recurrent_geometry(model, graph) == path


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_gemma_attention_only_has_no_recurrent_path(mode):
  from llm_dag_tracer.semantics import check_paths

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["attention"]
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(cfg, mode=mode, seq_len=3, cache_len=3, enrich=False)
  assert check_paths(graph)["recurrent_gemma_prefill"] == "unsupported"
  assert check_paths(graph)["recurrent_gemma_state"] == "unsupported"
  assert verify.recurrent_geometry(model, graph) is None


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("kv,history,fold", [(1, 3, False), (2, 8, True), (4, 5, False)])
def test_gemma_sliding_attention(mode, kv, history, fold, monkeypatch):
  import torch
  from test_semantics import parent, rewire

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["attention", "recurrent"] if kv != 4 else ["attention"]
  cfg.num_key_value_heads, cfg.attention_window_size = kv, 6
  cfg.attention_bias = kv == 1
  cfg.rope_parameters["partial_rotary_factor"] = 1.0 if kv == 1 else 0.5
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(
    cfg,
    mode=mode,
    batch_size=2,
    seq_len=7,
    cache_len=history,
    fold_layers=fold,
    enrich=False,
  )
  kind = {1: "mqa", 2: "gqa", 4: "mha"}[kv]
  assert verify.attention_geometry(model, graph) == kind
  owner = model.model.layers[2].temporal_block
  for obj, key, bad in (
    (owner, "layer_idx", 0),
    (owner, "num_key_value_groups", 9),
    (owner, "sliding_window", 5),
    (owner, "is_causal", False),
    (owner, "scaling", 0.5),
    (owner, "num_key_value_heads", 3),
    (
      owner.rotary_emb._buffers,
      "inv_freq",
      torch.zeros_like(owner.rotary_emb.inv_freq, device="cpu"),
    ),
    (owner.rotary_emb, "attention_scaling", 0.5),
    (owner.o_proj._parameters, "bias", None),
    (model.config, "attention_window_size", 7),
    (graph.model, "rope_theta", 5000.0),
    (graph.model, "num_key_value_heads", 3),
    (graph.layer_folding.mappings[0], "repeat_count", 0),
  ):
    with monkeypatch.context() as change:
      if isinstance(obj, dict):
        change.setitem(obj, key, bad)
      else:
        change.setattr(obj, key, bad)
      with pytest.raises(ValueError):
        verify.attention_geometry(model, graph)
    assert verify.attention_geometry(model, graph) == kind
  call = next(n for n in graph.nodes if "scaled_dot_product_attention" in n.op)
  cutoff = next(n for n in graph.nodes if n.op == "aten.sub.Tensor" and n.namespace == "model")
  for node, key, bad in (
    (call, "scale", "0.5"),
    (call, "dropout_p", "0.1"),
    (cutoff, "arg_1", "5"),
  ):
    with monkeypatch.context() as change:
      change.setitem(node.attrs, key, bad)
      with pytest.raises(ValueError, match="SDPA"):
        verify.attention_geometry(model, graph)
  if mode == "decode":
    slots = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
    key = parent(graph, slots["present_key_0"])
    value = parent(graph, slots["present_value_0"])
    with monkeypatch.context() as change:
      change.setitem(key.attrs, "arg_2", "-4")
      with pytest.raises(ValueError, match="retained"):
        verify.attention_geometry(model, graph)
    for node, bad in ((parent(graph, key), slots["past_value_0"]), (slots["present_key_0"], value)):
      old = parent(graph, node)
      rewire(graph, node, 0, bad)
      with pytest.raises(ValueError, match="key|retained"):
        verify.attention_geometry(model, graph)
      rewire(graph, node, 0, old)
    edge = next(e for e in graph.edges if e.src_node == value.id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="retained"):
      verify.attention_geometry(model, graph)
    graph.edges.append(edge)
  assert verify.attention_geometry(model, graph) == kind


def test_gemma_recurrent_only_has_no_attention():
  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["recurrent"]
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(cfg, mode="prefill", seq_len=4, enrich=False)
  assert verify.attention_geometry(model, graph) is None


@pytest.mark.parametrize(
  "pattern,kv,tied,bias",
  [
    (["recurrent"], 4, False, False),
    (["attention"], 1, True, True),
    (["recurrent", "attention"], 2, False, True),
    (["recurrent", "recurrent", "attention"], 4, True, False),
  ],
)
def test_gemma_parameter_roles(pattern, kv, tied, bias):
  from torch import nn

  from llm_dag_tracer.causal_inventory import (
    active_inventory,
    parameter_inventory,
    parameter_ownership,
  )
  from llm_dag_tracer.meta_loader import compute_param_stats, prepare_meta_model

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types, cfg.num_key_value_heads = pattern, kv
  cfg.tie_word_embeddings, cfg.attention_bias = tied, bias
  cfg.lru_width, cfg.conv1d_width, cfg.intermediate_size = 48, 2, 129
  raw = dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"])
  model = full_model(raw)
  # Three biased projections, depthwise filter and two grouped gates plus decay.
  recurrent = 3 * 64 * 48 + 2 * 48 + 64 + 48 * (2 + 1) + 2 * 48 * (12 + 1) + 48
  qkv = 64 + 2 * kv * 16
  attention = qkv * (64 + int(bias)) + 64 * (64 + 1)
  n = sum(pattern[i % len(pattern)] == "attention" for i in range(4))
  temporal = n * attention + (4 - n) * recurrent
  dense = 4 * (3 * 64**2 + 3 * 64)
  total = temporal + dense + 9 * 64 + (1 if tied else 2) * 128 * 64
  assert parameter_inventory(model)["unique"] == total
  for fold in (False, True):
    prepared = prepare_meta_model(raw, fold_layers=fold)
    roles = prepared.param_breakdown
    assert roles is not None
    assert roles.total() == prepared.full_param_count == total
    assert roles.attention_or_ssm == temporal and roles.other == 0
    assert roles.dense_ffn == dense and roles.norm == 9 * 64
    assert roles.embedding == 128 * 64 and roles.output_head == (0 if tied else 128 * 64)
    assert parameter_ownership(model) == roles.model_dump()
    active, geometry = active_inventory(model, roles.model_dump())
    assert not geometry and active == {
      "active_incl_embedding": total,
      "active_excl_embedding": total - 128 * 64,
    }
    plain = nn.Module()
    plain.temporal_block = nn.Module()
    plain.temporal_block.linear_x = nn.Linear(64, 48)
    plain.temporal_block.rg_lru = nn.Linear(48, 48)
    unrelated = compute_param_stats(plain, prepared.folding)[-1]
    assert unrelated.other == unrelated.total() and unrelated.attention_or_ssm == 0
  model.model.layers[0].temporal_block.extra = model.model.layers[0].mlp_block.up_proj
  with pytest.raises(ValueError, match="ambiguous parameter ownership"):
    parameter_ownership(model)
