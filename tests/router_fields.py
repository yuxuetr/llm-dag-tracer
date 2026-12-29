"""Compare pinned router declarations with the original gates and both folded paths."""

from generative_cohort import expert_activity
from operator_gaps import check_router_work

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.semantics import check_paths


def graph_policy(graph: GraphIR, site: str) -> dict:
  """Read only this router's operators after checking the edges to the expert banks."""
  nodes = [n for n in graph.nodes if n.namespace == site]
  tops = [n for n in nodes if n.op == "aten.topk.default"]
  (score,) = [n for n in nodes if n.op in ("aten.softmax.int", "aten.sigmoid.default")]
  selected_logits = site.endswith("/router")
  sigmoid = score.op == "aten.sigmoid.default"
  grouped = len(tops) > 1
  scales = [n.attrs["arg_1"] for n in nodes if n.op == "aten.mul.Tensor"]
  correction = any(n.op == "aten.add.Tensor" and "arg_1" not in n.attrs for n in nodes)
  result = {
    "scoring_func": "logits" if selected_logits else "sigmoid" if sigmoid else "softmax",
    "topk_method": "noaux_tc"
    if len(tops) == 3
    else "group_limited_greedy"
    if grouped
    else "greedy",
    "correction_bias": correction,
    "num_experts_per_tok": int(tops[-1].attrs["arg_1"]),
    "num_experts": tops[-1].inputs[0].shape[-1],
  }
  if grouped:
    result.update(n_group=tops[-2].inputs[0].shape[-1], topk_group=int(tops[-2].attrs["arg_1"]))
  if scales:
    (scale,) = scales
    result["routed_scaling_factor"] = float(scale)
  if selected_logits:
    result["normalization"] = "selected_softmax"
  else:
    result["norm_topk_prob"] = any(n.op in ("aten.div.Tensor", "aten.div_.Tensor") for n in nodes)
  return result


def router_fields(raw: dict, model, graphs: list[GraphIR]) -> dict:
  if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
    raise ValueError("expected prefill and decode")
  cfg = model.config
  family = cfg.model_type
  if family != raw["model_type"]:
    raise ValueError("wrong router family")
  for graph in graphs:
    if graph.summary.param_breakdown is None:
      raise ValueError(f"{graph.trace.mode} missing parameter breakdown")
    verify.layer_structure(model, graph)
  key = next(
    (k for k in ("num_local_experts", "n_routed_experts", "num_experts") if raw.get(k)), None
  )
  has_router = any(
    name.endswith((".gate", ".router")) and hasattr(m, "top_k") for name, m in model.named_modules()
  )
  if not key:
    if has_router or any(
      g.summary.param_breakdown and g.summary.param_breakdown.moe_routed for g in graphs
    ):
      raise ValueError("undeclared router")
    return {"excluded": "no expert router", "checks": {}}
  if not has_router:
    raise ValueError("missing router")
  if "n_shared_experts" in raw and any(
    type(raw.get(k)) is not int or raw[k] <= 0
    for k in ("n_shared_experts", "moe_intermediate_size")
  ):
    raise ValueError("invalid shared expert dimensions")

  granite = family in ("granitemoe", "granitemoehybrid")
  branch = "block_sparse_moe" if granite else "feed_forward" if family == "lfm2_moe" else "mlp"
  role = "router" if granite else "gate"
  layers = model.model.layers
  routed = [i for i, layer in enumerate(layers) if hasattr(getattr(layer, branch), "experts")]
  start = raw.get("first_k_dense_replace", raw.get("num_dense_layers", 0))
  step = raw.get("decoder_sparse_step", 1)
  dense = raw.get("mlp_only_layers", [])
  if type(start) is not int or not 0 <= start < len(layers) or type(step) is not int or step <= 0:
    raise ValueError("invalid router schedule")
  if not isinstance(dense, list) or any(
    type(i) is not int or not 0 <= i < len(layers) for i in dense
  ):
    raise ValueError("invalid dense exceptions")
  schedule = [
    i for i in range(start, raw["num_hidden_layers"]) if (i + 1) % step == 0 and i not in dense
  ]
  checks = {}

  def compare(name, expected, observed, source, *, module=None):
    matched = verify._same_value(expected, observed, "")
    row = {"expected": expected, "observed": observed, "source": source}
    if module is not None:
      row["module"] = module
      matched &= verify._same_value(module, observed, "")
    row["status"] = "verified" if matched else "mismatch"
    checks[name] = row

  compare(
    "sparse_layers",
    schedule,
    routed,
    [
      f"/{k}"
      for k in (
        "num_hidden_layers",
        "first_k_dense_replace",
        "num_dense_layers",
        "decoder_sparse_step",
        "mlp_only_layers",
      )
      if k in raw
    ],
  )
  reps = {str(i): {} for i in routed}
  policies = {}
  for graph in graphs:
    mode = graph.trace.mode
    activity = expert_activity(model, graph)
    check_router_work(model, graph)
    verdict = check_paths(graph, router_config=cfg)
    if verdict["expert_routing"] != "match":
      raise ValueError(f"{mode} routing path mismatch")
    if (
      any(row["moe_shared"] for row in activity["layers"])
      and verdict["shared_expert_aggregation"] != "match"
    ):
      raise ValueError(f"{mode} shared aggregation mismatch")
    for group in graph.layer_folding.mappings:
      if not group.archetype.endswith(("|moe", "|sparse")):
        continue
      site = f"model/layers.{group.traced_layer_idx}/{branch}/{role}"
      policy = graph_policy(graph, site)
      for i in group.original_layer_indices:
        if policies.setdefault(i, policy) != policy:
          raise ValueError(f"{mode} inconsistent router policy at layer {i}")
        reps[str(i)][mode] = site
  if not routed or any(len(paths) != 2 for paths in reps.values()):
    raise ValueError("missing router paths")

  corrected = family in ("deepseek_v3", "deepseek_v32", "dots1")
  lfm = family == "lfm2_moe"
  defaults = {
    "scoring_func": "logits" if granite else "sigmoid" if corrected or lfm else "softmax",
    "topk_method": "noaux_tc" if corrected else "greedy",
    "norm_topk_prob": family == "mixtral",
    "normalization": "selected_softmax",
    "correction_bias": corrected or lfm,
    "n_group": 1,
    "topk_group": 1,
  }
  for i in routed:
    layer = layers[i]
    mlp = getattr(layer, branch)
    gate = getattr(mlp, role)
    policy = policies[i]
    correction = (
      getattr(mlp, "expert_bias", None) if lfm else getattr(gate, "e_score_correction_bias", None)
    )
    if correction is not None and tuple(correction.shape) != (gate.weight.shape[0],):
      raise ValueError(f"wrong correction bias at layer {i}")
    direct = {
      "num_experts": gate.weight.shape[0],
      "num_experts_per_tok": gate.top_k,
      "correction_bias": correction is not None,
      "n_group": getattr(gate, "num_group", None),
    }
    for field, value in policy.items():
      src = (
        key
        if field == "num_experts"
        else "use_expert_bias"
        if field == "correction_bias" and lfm
        else field
      )
      if src not in raw and (
        field not in defaults or (field in ("n_group", "topk_group") and family != "dots1")
      ):
        raise ValueError(f"missing router declaration {src}")
      expected = raw.get(src, defaults.get(field))
      module = direct.get(field, getattr(gate, field, None))
      compare(
        f"{i}/{field}",
        expected,
        value,
        "/" + src if src in raw else f"{family} implementation",
        module=module,
      )

    # A direct greedy V2 router stores the group knobs but never calls a group selector.
    if "n_group" in raw and "n_group" not in policy:
      for k, observed in (("n_group", gate.num_group), ("topk_group", gate.topk_group)):
        compare(f"{i}/{k}", raw[k], observed, "/" + k)
        checks[f"{i}/{k}"]["scope"] = "stored_only"

    width = 0
    if hasattr(mlp, "shared_experts"):
      aggregation = "add"
      width = mlp.shared_experts.down_proj.weight.shape[1]
    elif hasattr(mlp, "shared_expert"):
      aggregation = "gated_add"
      width = mlp.shared_expert.down_proj.weight.shape[1]
    elif hasattr(layer, "shared_mlp"):
      aggregation = "add"
      width = layer.shared_mlp.output_linear.weight.shape[1]
    else:
      aggregation = "none"
    if "n_shared_experts" in raw:
      target = raw["n_shared_experts"] * raw["moe_intermediate_size"]
      source = ["/n_shared_experts", "/moe_intermediate_size"]
    else:
      size = "shared_intermediate_size" if granite else "shared_expert_intermediate_size"
      target = raw.get(size, 0)
      source = "/" + size if size in raw else f"{family} implementation"
    expected_merge = (
      "gated_add" if family in ("qwen2_moe", "qwen3_next") else "add" if target else "none"
    )
    compare(f"{i}/shared_aggregation", expected_merge, aggregation, source)
    compare(f"{i}/shared_width", target, width, source)
  return {"checks": checks, "representatives": reps, "expert_ids": None, "distinct_experts": None}
