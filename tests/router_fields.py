"""Compare pinned router declarations with the original gates and both folded paths."""

from contextlib import ExitStack

import torch
from decoder_fields import control_graphs
from generative_cohort import expert_activity
from operator_gaps import check_router_work

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.causal_inventory import full_model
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


def expert_schedule(raw: dict, cfg, routed: list[int]) -> tuple[list[int], dict]:
  """Derive positions only from the controls used by this decoder family."""
  family = cfg.model_type
  depth = raw["num_hidden_layers"]
  if type(depth) is not int or depth != cfg.num_hidden_layers:
    raise ValueError("wrong router depth")
  inputs = set()
  explicit = family == "deepseek_v32" and raw.get("mlp_layer_types") is not None
  if explicit:
    inputs.add("mlp_layer_types")
    kinds = raw["mlp_layer_types"]
    if (
      not isinstance(kinds, list)
      or len(kinds) != depth
      or any(kind not in ("dense", "sparse") for kind in kinds)
    ):
      raise ValueError("invalid mlp_layer_types")
    schedule = [i for i, kind in enumerate(kinds) if kind == "sparse"]
  elif family in ("deepseek_v2", "deepseek_v3", "deepseek_v32", "dots1", "lfm2_moe"):
    prefix = "num_dense_layers" if family == "lfm2_moe" else "first_k_dense_replace"
    inputs.add(prefix)
    start = raw.get(prefix, getattr(type(cfg), prefix))
    if type(start) is not int or start < 0:
      raise ValueError(f"invalid {prefix}")
    schedule = list(range(start, depth))
  elif family in ("qwen2_moe", "qwen3_moe", "qwen3_next"):
    inputs.update(("decoder_sparse_step", "mlp_only_layers"))
    step = raw.get("decoder_sparse_step", type(cfg).decoder_sparse_step)
    dense = raw.get("mlp_only_layers")
    if dense is None:
      dense = []
    if type(step) is not int or step <= 0:
      raise ValueError("invalid decoder_sparse_step")
    if not isinstance(dense, list) or any(type(i) is not int or not 0 <= i < depth for i in dense):
      raise ValueError("invalid mlp_only_layers")
    schedule = [i for i in range(depth) if i not in dense and (i + 1) % step == 0]
  else:
    schedule = list(range(depth))
  selectors = {}
  for key in (
    "first_k_dense_replace",
    "num_dense_layers",
    "decoder_sparse_step",
    "mlp_only_layers",
    "mlp_layer_types",
    "moe_layer_freq",
  ):
    if key not in raw or raw[key] is None:
      continue
    scope = "inference" if key in inputs else "stored_only"
    if explicit and key == "first_k_dense_replace":
      scope = "overridden"
    observed = getattr(cfg, key, None)
    status = "verified"
    if observed is None or (scope == "inference" and schedule != routed):
      status = "unknown"
    if observed is not None and not verify._same_value(raw[key], observed, ""):
      status = "mismatch"
    selectors[key] = {
      "source": "/" + key,
      "expected": raw[key],
      "observed": observed,
      "status": status,
      "scope": scope,
    }
  return schedule, selectors


def router_outputs(raw: dict, model, graphs: list[GraphIR], gates: list) -> dict:
  """Observe the task return, including gate order, independently of the folded graphs."""
  key = "output_router_logits"
  if key not in raw or raw[key] is None and raw["model_type"] in ("granitemoe", "granitemoehybrid"):
    return {}
  flag = raw[key]
  cfg = model.config
  if type(flag) is not bool or getattr(cfg, key, None) is not flag or (flag and not gates):
    raise ValueError("invalid output_router_logits")
  captured = []
  returned = {}

  def record(gate, args, out):
    captured.append((gate, out[0]))

  with ExitStack() as hooks, torch.no_grad(), torch.device("meta"):
    hooks.callback(setattr, cfg, key, flag)
    for gate in gates:
      hooks.enter_context(gate.register_forward_hook(record))
    # Change the configuration itself. A forward keyword could bypass the declaration.
    for enabled in (flag, not flag) if gates else (flag,):
      cfg.output_router_logits = enabled
      counts = []
      for graph in graphs:
        t = graph.trace
        ids = torch.ones((t.batch_size, t.seq_len), dtype=torch.long)
        cache = None
        if t.mode == "decode":
          prefix = torch.ones((t.batch_size, t.cache_len), dtype=torch.long)
          cache = model(input_ids=prefix, use_cache=True).cache
          # Hybrid caches can return a meta scalar for get_seq_length().
          if cache is None or {
            layer.keys.shape[-2]
            for layer in cache.layers
            if getattr(layer, "keys", None) is not None
          } != {t.cache_len}:
            raise ValueError("wrong router decode prefix")
        captured.clear()
        out = model(input_ids=ids, use_cache=True, cache=cache)
        logits = out.router_logits
        if (
          out.logits.shape != (*ids.shape, cfg.vocab_size)
          or (cache is not None and out.cache is not cache)
          or len(captured) != len(gates)
          or any(
            gate is not owner or value.shape != (ids.numel(), gate.weight.shape[0])
            for gate, (owner, value) in zip(gates, captured)
          )
          or (not enabled and (logits is not None or out.aux_loss is not None))
          or enabled
          and (
            not isinstance(logits, tuple)
            or len(logits) != len(gates)
            or any(x is not value for x, (_, value) in zip(logits, captured))
            or out.aux_loss is None
            or out.aux_loss.ndim != 0
          )
        ):
          raise ValueError(f"{t.mode} wrong router return")
        counts.append(len(logits) if logits is not None else 0)
      returned["enabled" if enabled else "disabled"] = counts
  return {
    key: {
      "source": "/" + key,
      "expected": flag,
      "observed": cfg.output_router_logits,
      "returned": returned,
      "scope": "inference" if gates else "inactive",
      "status": "verified",
    }
  }


def greedy_groups(raw, model, graphs, routed):
  """Isolate each inactive knob with the same scores on the grouped path."""
  for key in ("n_group", "topk_group"):
    if (
      type(raw.get(key)) is not int
      or raw[key] != 1
      or not verify._same_value(raw[key], getattr(model.config, key), "")
    ):
      raise ValueError(f"expected pinned greedy /{key}")
  experts, k, width = raw["n_routed_experts"], raw["num_experts_per_tok"], raw["hidden_size"]
  if raw.get("topk_method") != "greedy" or experts % 2 or not 1 < k <= experts // 2:
    raise ValueError("unsupported greedy contrast")
  # Expert zero wins. The other k-1 highest scores are in the second half.
  weight = torch.zeros(experts, width, dtype=torch.float32, device="cpu")
  weight[:, 0] = torch.arange(experts, dtype=torch.float32) / max(100, experts)
  weight[0, 0] = 1
  hidden = weight[:1].clone()
  probabilities = weight[:, 0].softmax(0) * raw["routed_scaling_factor"]

  def observe(method, groups, keep):
    original = (method, groups, keep) == ("greedy", 1, 1)
    data = dict(raw, topk_method=method, n_group=groups, topk_group=keep)
    task = model if original else full_model(data).eval()
    limit = experts // 2 if method == "group_limited_greedy" and groups > keep else experts
    wanted = [0, *range(limit - k + 1, limit)]
    ids = []
    for i in routed:
      gate = task.model.layers[i].mlp.gate
      if (
        gate.topk_method != method
        or not verify._same_value(gate.num_group, groups, "")
        or not verify._same_value(gate.topk_group, keep, "")
        or gate.weight.shape != weight.shape
        or gate.top_k != k
      ):
        raise ValueError(f"wrong group settings at layer {i}")
      with torch.no_grad():
        logits, values, indices = torch.func.functional_call(
          gate, {"weight": weight}, (hidden,), strict=True
        )
      ids = indices.flatten().sort().values.tolist()
      if (
        ids != wanted
        or logits.shape != (1, experts)
        or not torch.equal(logits[0], weight[:, 0])
        or indices.shape != (1, k)
        or values.shape != indices.shape
        or not torch.allclose(values, probabilities[indices])
      ):
        raise ValueError(f"wrong synthetic group selection at layer {i}")
    if not original:
      for graph in control_graphs(data, graphs):
        verify.layer_structure(task, graph)
        if check_paths(graph, router_config=task.config)["expert_routing"] != "match":
          raise ValueError(f"{graph.trace.mode} wrong {method} control")
    return ids

  pairs = [[1, 1], [2, 1], [2, 2]]
  results = {
    method: [observe(method, *pair) for pair in pairs]
    for method in ("greedy", "group_limited_greedy")
  }
  return {
    key: {
      "source": "/" + key,
      "expected": raw[key],
      "observed": getattr(model.config, key),
      "scope": "inactive",
      "status": "verified",
      "pairs": pairs[i : i + 2],
      "synthetic": {method: choices[i : i + 2] for method, choices in results.items()},
    }
    for i, key in enumerate(("n_group", "topk_group"))
  }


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
    return {
      "excluded": "no expert router",
      "checks": {},
      "selectors": router_outputs(raw, model, graphs, []),
    }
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
  schedule, selectors = expert_schedule(raw, cfg, routed)
  gates = [getattr(getattr(layers[i], branch), role) for i in routed]
  selectors.update(router_outputs(raw, model, graphs, gates))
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
    ["/num_hidden_layers"] + [s["source"] for s in selectors.values() if s["scope"] == "inference"],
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
  if family == "deepseek_v2" and cfg.topk_method == "greedy":
    selectors.update(greedy_groups(raw, model, graphs, routed))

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
  return {
    "checks": checks,
    "selectors": selectors,
    "representatives": reps,
    "expert_ids": None,
    "distinct_experts": None,
  }
