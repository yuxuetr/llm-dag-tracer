import json
from pathlib import Path

import pytest
from router_fields import router_fields
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from llm_dag_tracer import trace_model
from llm_dag_tracer.causal_inventory import full_model


@pytest.fixture(scope="module", params=["dots1", "deepseek_v2"])
def routers(request):
  raw = json.loads((Path(__file__).parent / f"fixtures/configs/{request.param}.json").read_text())
  raw.update(n_group=2, topk_group=1, routed_scaling_factor=1.5)
  corrected = request.param == "dots1"
  raw.update(
    topk_method="noaux_tc" if corrected else "group_limited_greedy",
    norm_topk_prob=corrected,
    scoring_func="sigmoid" if corrected else "softmax",
  )
  cfg = CONFIG_MAPPING[request.param].from_dict(raw)
  return (
    raw,
    full_model(raw).eval(),
    [
      trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
      trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
    ],
  )


def test_grouped_policy_uses_original_layers(routers):
  raw, model, graphs = routers
  clean = router_fields(raw, model, graphs)
  checks = clean["checks"]
  assert all(c["status"] == "verified" for c in checks.values())
  assert checks["sparse_layers"]["observed"] == [1, 2, 3]
  assert clean["expert_ids"] is None and clean["distinct_experts"] is None
  for i in (1, 2, 3):
    assert checks[f"{i}/shared_aggregation"]["observed"] == "add"
    assert checks[f"{i}/topk_group"]["observed"] == 1
    assert checks[f"{i}/correction_bias"]["observed"] == (raw["model_type"] == "dots1")
    assert set(clean["representatives"][str(i)]) == {"prefill", "decode"}
  for key, value in (
    ("n_group", 1),
    ("topk_group", 2),
    ("topk_method", "greedy"),
    ("scoring_func", "other"),
    ("norm_topk_prob", int(raw["norm_topk_prob"])),
    ("routed_scaling_factor", 1.0),
    ("n_shared_experts", 2),
  ):
    edited = router_fields(dict(raw, **{key: value}), model, graphs)
    changed = {k for k, v in edited["checks"].items() if v["status"] != "verified"}
    field = "shared_width" if key == "n_shared_experts" else key
    assert changed == {f"{i}/{field}" for i in (1, 2, 3)}
  shifted = router_fields(dict(raw, first_k_dense_replace=2), model, graphs)
  assert shifted["checks"]["sparse_layers"]["status"] == "mismatch"
  with pytest.raises(ValueError, match="shared"):
    router_fields(dict(raw, n_shared_experts=True), model, graphs)
  with pytest.raises(ValueError, match="missing router declaration"):
    router_fields({k: v for k, v in raw.items() if k != "routed_scaling_factor"}, model, graphs)
  assert router_fields(raw, model, graphs) == clean


def test_unrelated_switches_cannot_select_deepseek_or_dots_layers(routers):
  raw, _, graphs = routers
  config = dict(raw, decoder_sparse_step=2, moe_layer_freq=2)
  model = full_model(config).eval()
  result = router_fields(config, model, graphs)
  schedule = result["checks"]["sparse_layers"]
  assert schedule["expected"] == schedule["observed"] == [1, 2, 3]
  assert schedule["source"] == ["/num_hidden_layers", "/first_k_dense_replace"]
  selectors = result["selectors"]
  assert selectors["first_k_dense_replace"]["scope"] == "inference"
  for key in ("decoder_sparse_step", "moe_layer_freq"):
    assert selectors[key]["scope"] == "stored_only"
    changed = router_fields(dict(config, **{key: 1}), model, graphs)
    assert changed["selectors"][key]["status"] == "mismatch"
    assert changed["checks"] == result["checks"]


def test_router_output_controls_are_typed_and_follow_gate_order(monkeypatch):
  from test_cache_profiles import tiny

  from llm_dag_tracer.schema import check_config_scalars

  raw = dict(
    tiny("qwen3_moe"),
    architectures=["Qwen3MoeForCausalLM"],
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    norm_topk_prob=True,
    output_router_logits=False,
  )
  model = full_model(raw).eval()
  graphs = [
    trace_model(model.config, mode="prefill", seq_len=8, enrich=False),
    trace_model(model.config, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  key = "output_router_logits"
  clean = router_fields(raw, model, graphs)
  field = clean["selectors"][key]
  assert field["status"] == "verified" and field["observed"] is False
  assert field["scope"] == "inference"
  assert field["returned"] == {"disabled": [0, 0], "enabled": [2, 2]}
  assert model.config.output_router_logits is False
  for value in (0, None, "false"):
    with pytest.raises(ValueError, match=key):
      check_config_scalars(dict(raw, output_router_logits=value))
    with pytest.raises(ValueError, match=key):
      router_fields(dict(raw, output_router_logits=value), model, graphs)
  check_config_scalars({"model_type": "granitemoehybrid", key: None})
  with pytest.raises(ValueError, match=key):
    router_fields(dict(raw, output_router_logits=True), model, graphs)
  assert (
    key not in router_fields({k: v for k, v in raw.items() if k != key}, model, graphs)["selectors"]
  )

  def swap_decode(_, args, out):
    if out.logits.shape[1] == 1 and out.router_logits:
      out.router_logits = out.router_logits[::-1]

  with model.register_forward_hook(swap_decode), pytest.raises(ValueError, match="decode.*router"):
    router_fields(raw, model, graphs)
  assert model.config.output_router_logits is False
  with monkeypatch.context() as patch:
    patch.setattr(model.config, key, True)
    enabled = router_fields(dict(raw, output_router_logits=True), model, graphs)
    assert enabled["selectors"][key]["observed"] is True
  assert router_fields(raw, model, graphs) == clean


def test_dense_granite_does_not_claim_gate_outputs():
  from recurrent_numerics import tiny_config

  cfg = tiny_config("granitemoehybrid")
  raw = dict(
    cfg.to_dict(), architectures=["GraniteMoeHybridForCausalLM"], output_router_logits=False
  )
  model = full_model(raw).eval()
  graphs = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  field = router_fields(raw, model, graphs)["selectors"]["output_router_logits"]
  assert field["scope"] == "inactive" and field["returned"] == {"disabled": [0, 0]}


def test_qwen_exception_is_checked_even_when_the_layer_is_already_dense():
  from test_cache_profiles import tiny

  raw: dict = dict(
    tiny("qwen3_moe"),
    architectures=["Qwen3MoeForCausalLM"],
    num_hidden_layers=4,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    decoder_sparse_step=2,
    mlp_only_layers=[],
    norm_topk_prob=True,
  )
  model = full_model(raw).eval()
  graphs = [
    trace_model(model.config, mode="prefill", seq_len=8, enrich=False),
    trace_model(model.config, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  clean = router_fields(raw, model, graphs)
  schedule = clean["checks"]["sparse_layers"]
  assert schedule["expected"] == schedule["observed"] == [1, 3]
  assert clean["selectors"]["mlp_only_layers"]["status"] == "verified"
  same = router_fields(dict(raw, mlp_only_layers=[0]), model, graphs)
  assert same["checks"]["sparse_layers"] == schedule
  assert same["selectors"]["mlp_only_layers"]["status"] == "mismatch"
  assert same["selectors"]["decoder_sparse_step"] == clean["selectors"]["decoder_sparse_step"]
  changed = router_fields(dict(raw, mlp_only_layers=[3]), model, graphs)
  assert changed["checks"]["sparse_layers"]["status"] == "mismatch"
  with pytest.raises(ValueError, match="mlp_only_layers"):
    router_fields(dict(raw, mlp_only_layers=[False]), model, graphs)
  assert router_fields(raw, model, graphs) == clean


def test_v32_explicit_list_overrides_generated_prefix():
  from router_fields import expert_schedule
  from test_generative_cohort import indexed_config

  cfg = indexed_config(mlp_layer_types=["sparse", "dense"])
  raw = cfg.to_dict()
  schedule, checks = expert_schedule(raw, cfg, [0])
  assert schedule == [0]
  assert checks["mlp_layer_types"]["scope"] == "inference"
  assert checks["first_k_dense_replace"]["scope"] == "overridden"
  assert checks["first_k_dense_replace"]["status"] == "verified"
  edited = dict(raw, mlp_layer_types=["dense", "sparse"])
  assert expert_schedule(edited, cfg, [0])[1]["mlp_layer_types"]["status"] == "mismatch"
  with pytest.raises(ValueError, match="mlp_layer_types"):
    expert_schedule(dict(raw, mlp_layer_types=["dense"]), cfg, [0])


def test_late_router_and_decode_only_faults(routers, monkeypatch):
  raw, model, graphs = routers
  clean = router_fields(raw, model, graphs)
  gate = model.model.layers[-1].mlp.gate
  with monkeypatch.context() as patch:
    patch.setattr(gate, "routed_scaling_factor", 1.125)
    edited = router_fields(raw, model, graphs)
    assert edited["checks"]["3/routed_scaling_factor"]["status"] == "mismatch"
    assert edited["checks"]["2/routed_scaling_factor"] == clean["checks"]["2/routed_scaling_factor"]
  with monkeypatch.context() as patch:
    patch.setattr(gate, "topk_group", 2)
    with pytest.raises(ValueError, match="topk"):
      router_fields(raw, model, graphs)
  op = next(
    n for n in graphs[1].nodes if n.namespace.endswith("/gate") and n.op == "aten.mul.Tensor"
  )
  with monkeypatch.context() as patch:
    patch.setitem(op.attrs, "arg_1", "1.125")
    with pytest.raises(ValueError, match="decode.*routing"):
      router_fields(raw, model, graphs)
  with pytest.raises(ValueError, match="prefill and decode"):
    router_fields(raw, model, graphs[:1])
  assert router_fields(raw, model, graphs) == clean


def test_dense_control(monkeypatch):
  from test_cache_profiles import tiny

  raw = tiny("qwen2")
  model = full_model(raw).eval()
  cfg = model.config
  graphs = [
    trace_model(cfg, mode="prefill", seq_len=8, enrich=False),
    trace_model(cfg, mode="decode", seq_len=1, cache_len=13, enrich=False),
  ]
  result = router_fields(raw, model, graphs)
  assert result["excluded"] == "no expert router" and not result["checks"]
  with pytest.raises(ValueError, match="missing router"):
    router_fields(dict(raw, num_experts=4), model, graphs)
  with monkeypatch.context() as patch:
    patch.setattr(graphs[1].summary, "param_breakdown", None)
    with pytest.raises(ValueError, match="missing parameter breakdown"):
      router_fields(raw, model, graphs)
  assert router_fields(raw, model, graphs) == result


@pytest.mark.parametrize(
  "op,attribute,bad",
  [
    ("aten.expand.default", "arg_1", "[-1, 1, 4]"),
    ("aten.unsqueeze.default", "arg_1", "1"),
    ("aten.reshape.default", "arg_1", "[-1, 2]"),
  ],
)
def test_group_mask_must_follow_expert_order(routers, op, attribute, bad):
  from llm_dag_tracer.semantics import check_paths

  _, model, graphs = routers
  for original in graphs:
    edited = original.model_copy(deep=True)
    node = next(n for n in edited.nodes if n.namespace.endswith("/gate") and n.op == op)
    assert node.attrs[attribute] != bad
    node.attrs[attribute] = bad
    assert check_paths(edited, router_config=model.config)["expert_routing"] == "mismatch"
    assert check_paths(original, router_config=model.config)["expert_routing"] == "match"


@pytest.fixture(scope="module")
def greedy_v2():
  raw = json.loads((Path(__file__).parent / "fixtures/configs/deepseek_v2.json").read_text())
  raw.update(
    n_routed_experts=8,
    n_group=1,
    topk_group=1,
    topk_method="greedy",
    scoring_func="softmax",
    norm_topk_prob=False,
    routed_scaling_factor=1.5,
  )
  model = full_model(raw).eval()
  return (
    raw,
    model,
    [
      trace_model(model.config, mode="prefill", seq_len=8, enrich=False),
      trace_model(model.config, mode="decode", seq_len=1, cache_len=13, enrich=False),
    ],
  )


def test_greedy_v2_group_controls_need_grouped_contrast(greedy_v2):
  from config_inventory import typed
  from config_review import supported_scope

  raw, model, graphs = greedy_v2
  last = model.model.layers[-1].mlp.gate
  weight = last.weight
  row = router_fields(raw, model, graphs)
  row["architecture"] = "DeepseekV2ForCausalLM"
  assert last.weight is weight and last.weight.is_meta
  assert row["expert_ids"] is None
  inputs = {"/" + k: typed(v) for k, v in raw.items()}
  for key, pairs, enabled in (
    ("n_group", [[1, 1], [2, 1]], [[0, 7], [0, 3]]),
    ("topk_group", [[2, 1], [2, 2]], [[0, 3], [0, 7]]),
  ):
    item = row["selectors"][key]
    assert item["scope"] == "inactive"
    assert item["pairs"] == pairs
    assert item["synthetic"] == {"greedy": [[0, 7], [0, 7]], "group_limited_greedy": enabled}
    assert supported_scope("routers", key, row, item, inputs)
    for edit in (
      {"scope": "inference"},
      {"pairs": pairs[::-1]},
      {"synthetic": None},
      {"synthetic": {**item["synthetic"], "group_limited_greedy": [[0, 7], [0, 7]]}},
      {"synthetic": {**item["synthetic"], "greedy": [[False, 7], [0, 7]]}},
    ):
      assert not supported_scope("routers", key, row, {**item, **edit}, inputs)
    for changed in (
      dict(row, architecture="DeepseekV3ForCausalLM"),
      dict(
        row,
        representatives={
          **row["representatives"],
          "3": dict.fromkeys(("prefill", "decode"), "model/layers.0/mlp/gate"),
        },
      ),
      dict(
        row,
        checks={
          **row["checks"],
          "3/topk_method": dict(row["checks"]["3/topk_method"], module="group_limited_greedy"),
        },
      ),
      dict(
        row, representatives={**row["representatives"], "3": {"prefill": "model/layers.1/mlp/gate"}}
      ),
      dict(row, checks={k: v for k, v in row["checks"].items() if k != "3/" + key}),
    ):
      assert not supported_scope("routers", key, changed, item, inputs)
    for k, v in (
      ("topk_method", "group_limited_greedy"),
      ("num_experts_per_tok", True),
      ("n_group", True),
    ):
      assert not supported_scope("routers", key, row, item, {**inputs, "/" + k: typed(v)})


def test_greedy_v2_rejects_late_gate_and_declaration_drift(greedy_v2, monkeypatch):
  raw, model, graphs = greedy_v2
  for key in ("n_group", "topk_group"):
    with pytest.raises(ValueError, match=key):
      router_fields(dict(raw, **{key: True}), model, graphs)
    with pytest.raises(ValueError, match=key):
      router_fields({k: v for k, v in raw.items() if k != key}, model, graphs)
  gate = model.model.layers[-1].mlp.gate
  with monkeypatch.context() as patch:
    patch.setattr(gate, "num_group", 2)
    with pytest.raises(ValueError, match="layer 3"):
      router_fields(raw, model, graphs)

  def wrong_ids(module, args, out):
    return out[0], out[1], out[2].roll(1, -1)

  with gate.register_forward_hook(wrong_ids), pytest.raises(ValueError, match="layer 3"):
    router_fields(raw, model, graphs)
