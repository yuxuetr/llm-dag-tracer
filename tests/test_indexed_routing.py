"""Joint V3.2 physical key and MoE routing checks on synthetic CPU requests."""

import math
import struct
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from typing import NamedTuple

import attention_numerics as a
import pytest
import test_deepseek_routing as routing
import test_indexed_numerics as indexed
import test_yarn_numerics as yarn
import torch
from torch.overrides import TorchFunctionMode
from transformers import AutoModelForCausalLM

pinned_yarn = yarn.pinned_yarn
CASE = "mla_routed_yarn_wide"
EARLY_CASE = "mla_early_yarn_wide"
CHUNKS = (3, 5, 8, 9, 10)

# Layer one, zero-based row and query, original and observed sorted assignments.
DRIFT: dict[tuple[int, torch.dtype, bool], dict[tuple[str, int, int], tuple[tuple, tuple]]] = {
  (795, dtype, False): {("expert", 1, 8): ((1, 6, 7), (1, 2, 6))}
  for dtype in (torch.bfloat16, torch.float16)
}
DRIFT[797, torch.bfloat16, True] = {("expert", 1, 9): ((4, 9, 10), (3, 4, 9))}
for cast_grid in (False, True):
  DRIFT[800, torch.bfloat16, cast_grid] = {
    ("group", 1, 6): ((0, 1), (1, 3)),
    ("expert", 1, 6): ((2, 3, 4), (3, 4, 10)),
  }


class RoutingDraws(TorchFunctionMode):
  """Fix only synthetic FP32 initialization, leaving decoder execution untouched."""

  def __torch_function__(self, func, types, args=(), kwargs=None):
    options = kwargs or {}
    if func is torch.nn.init.normal_ and options["tensor"].dtype == torch.float32:
      tensor = options["tensor"]
      assert options["mean"] == 0 and tensor.device.type == "cpu" and tensor.numel() % 16 == 0
      draws = routing.normal_blocks(tensor.shape, generator=options["generator"])
      return tensor.copy_(draws * options["std"])
    return func(*args, **options)


@torch.no_grad()
def routed_inputs(pinned, seed, dtype, cast, *, case=CASE):
  cfg = a.config(case)
  with RoutingDraws():
    _, dense, ids, grid, pos, mask = indexed.sparse_inputs(pinned, seed, cfg.index_topk)
  with torch.random.fork_rng(devices=[]), RoutingDraws():
    torch.default_generator.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    model.model.layers[1].mlp.gate.e_score_correction_bias.uniform_(-0.04, 0.04)
    if cfg.index_topk == 2048:
      # The different final MLP changes RNG consumption even in the first attention.
      # Pair with the T1029 dense control everywhere except that final MLP.
      for name, param in model.named_parameters():
        if not name.startswith("model.layers.1.mlp."):
          param.copy_(dense.get_parameter(name))
    weights = deepcopy(model).double()
    if cast:
      model.to(dtype)
      grid = grid.to(dtype)
    else:
      model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager", dtype=dtype).eval()
      model.load_state_dict(weights.state_dict())
  gate = model.model.layers[1].mlp.gate
  source = weights.model.layers[1].mlp.gate
  for name in ("weight", "e_score_correction_bias"):
    expected = getattr(source, name).to(dtype if cast else torch.float32)
    torch.testing.assert_close(getattr(gate, name), expected, rtol=0, atol=0)
  torch.testing.assert_close(model.model.rotary_emb.inv_freq, grid, rtol=0, atol=0)
  return model, weights, ids, grid, pos, mask


def prepared_inputs(pinned, seed, dtype, *, case=CASE):
  from llm_dag_tracer.meta_loader import _cast_floating_params_inplace

  inputs = routed_inputs(pinned, seed, dtype, False, case=case)
  model = inputs[0]
  _cast_floating_params_inplace(model, dtype)
  assert all(p.dtype == dtype for p in model.parameters())
  assert all(b.dtype == torch.float32 for b in model.buffers())
  return inputs


@contextmanager
def capture_route(stage, block, tokens, *, layer):
  observed, rankings, projected = {}, [], []

  class RouterCalls(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      if (
        projected
        and f"expert_ids_{layer}" not in observed
        and func in (torch.topk, torch.Tensor.topk)
      ):
        rankings.append((args[0], out[1]))
      return out

  with ExitStack() as stack, RouterCalls():
    stack.enter_context(
      block.gate.register_forward_pre_hook(lambda _, args: projected.append(args[0]))
    )
    a.observe_mixture(stack, block, tokens, observed, layer=layer)
    yield observed, rankings, projected
  if len(projected) != 1:
    raise ValueError(f"{stage}: missing or repeated gate")
  if "dispatch" not in observed:
    raise ValueError(f"{stage}: missing dispatch")


def warmup_boundary(chunk, layer, role, start, offset=None):
  key = f"{role}_scores"
  if key not in chunk:
    raise ValueError(f"warm: missing {key}")
  values, ids = chunk[key].sort(-1, descending=True)
  k = 2 if role == "group" else 3
  gaps = values[:, k - 1] - values[:, k]
  if offset is None:
    offset = int((gaps <= 1e-6).nonzero()[0, 0])
  pair = ids[offset, k - 1 : k + 1].tolist()
  return f"warm.{role}_ids_{layer}: query {start + offset}, IDs {pair}, gap {gaps[offset].item()}"


@contextmanager
def native_route(stage, block, tokens, valid, *, layer=1):
  if valid.shape != tokens.shape:
    raise ValueError(f"{stage}: invalid query mask")
  with capture_route(stage, block, tokens, layer=layer) as (observed, rankings, projected):
    yield observed
  x = projected[0]
  warm = stage.startswith("warm.") and len(rankings) == 3
  if warm:
    observed["group_scores"], observed["expert_scores"] = rankings[1][0], rankings[2][0]
  try:
    groups, chosen, scales = a.check_router(
      stage,
      block,
      x.flatten(0, 1),
      observed[f"router_logits_{layer}"].flatten(0, 1),
      rankings,
      valid=valid.flatten(),
      layer=layer,
    )
  except ValueError as error:
    if warm and valid.all():
      for role in ("group", "expert"):
        if str(error).startswith(f"ambiguous {stage}.{role} cutoff"):
          start = int(stage.split(".")[1]) - tokens.size(1)
          error.add_note(warmup_boundary(observed, layer, role, start))
    raise
  ids, order = chosen.sort(-1)
  torch.testing.assert_close(ids, observed.pop("dispatch"), atol=0, rtol=0)
  actual = observed.get(f"expert_ids_{layer}")
  if actual is None or not torch.equal(ids.unflatten(0, tokens.shape), actual):
    raise ValueError(f"{stage}.expert_ids_{layer}: inconsistent router observation")
  torch.testing.assert_close(
    scales.gather(1, order), observed[f"expert_weights_{layer}"].flatten(0, 1), atol=0, rtol=0
  )
  observed[f"group_ids_{layer}"] = groups.unflatten(0, tokens.shape)


def route_errors(stage, observed, expected, mask, dtype, changes, *, layer=1):
  fields = {
    f"group_ids_{layer}",
    f"expert_ids_{layer}",
    f"router_logits_{layer}",
    f"expert_weights_{layer}",
    f"routed_{layer}",
    f"shared_{layer}",
    f"moe_{layer}",
  }
  if stage.startswith("export."):
    fields.add(f"selected_{layer}")
  for field in sorted(fields):
    if observed.get(field) is None:
      raise ValueError(f"{stage}.{field}: missing route measurement")
  valid = mask[:, -observed[f"expert_ids_{layer}"].size(1) :].bool()
  start = mask.size(1) - valid.size(1)
  for role in ("group", "expert"):
    field = f"{role}_ids_{layer}"
    actual, target = observed[field], expected[field]
    assert actual.shape == target.shape and actual.dtype == target.dtype == torch.long
    for row, q in ((actual != target).any(-1) & valid).nonzero().tolist():
      changes[role, row, start + q] = (
        tuple(target[row, q].tolist()),
        tuple(actual[row, q].tolist()),
      )
  # Validate shapes, storage and finiteness even when assignments already changed.
  errors = {
    f"{stage}.{field}": a.compare_tokens(f"{stage}.{field}", value, expected[field], mask, dtype)
    for field, value in observed.items()
    if not field.endswith(f"_ids_{layer}")
  }
  return {} if changes else errors


def native_request(inputs, ends, *, warm=None, expected_decisions=None):
  model, weights, ids, grid, pos, mask = inputs
  (layer,) = [i for i, kind in enumerate(model.config.mlp_layer_types) if kind == "sparse"]
  block = model.model.layers[layer].mlp
  cache, history = (indexed.IndexedCache(model.config), {}) if warm is None else warm
  decisions, errors, changes, handoff = {}, {}, {}, {}
  start = history["indexer_0"].size(1) if history else 0
  for end in ends:
    stage = f"native.{end}"
    tokens = ids[:, start:end]
    prefix = mask[:, :end].contiguous()
    with pytest.MonkeyPatch.context() as patch:
      indexed.use_rounded_phases(patch, grid)
      expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], start, include_sdpa=True)
    with (
      indexed.observe_index(model) as (scores, columns),
      native_route(stage, block, tokens, prefix[:, start:].bool(), layer=layer) as observed,
    ):
      out = model(
        tokens,
        position_ids=pos[:, start:end],
        attention_mask=prefix,
        cache=cache,
        use_cache=True,
        output_attentions=True,
      )
    assert out.cache is cache and len(out.attentions) == len(cache.layers) == 2
    states = indexed.read_states(cache)
    cache.check_chunk(stage, history, states, end - start, 2)
    measured = {
      **states,
      "logits": out.logits,
      "probabilities_0": out.attentions[0],
      "probabilities_1": out.attentions[1],
    }
    errors.update(
      indexed.precision_step(
        stage,
        history,
        measured,
        scores,
        columns,
        [p > 0 for p in out.attentions],
        expected,
        prefix,
        model.dtype,
        decisions,
        budget=model.config.index_topk,
      )
    )
    errors.update(
      route_errors(stage, observed, expected, prefix, model.dtype, changes, layer=layer)
    )
    history = {k: v.clone() for k, v in states.items()}
    if end == 8:
      handoff = history
    start = end
  if expected_decisions is not None:
    assert decisions == expected_decisions
  changes.update({key: value for key, value in decisions.items() if value != "overlap"})
  return changes, {} if changes else errors, handoff


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@pytest.mark.parametrize("seed", range(789, 801))
@torch.no_grad()
def test_joint_native(pinned_yarn, seed, dtype, cast):
  inputs = routed_inputs(pinned_yarn, seed, dtype, cast)
  for ends in ((10,), CHUNKS):
    changes, _, _ = native_request(inputs, ends)
    assert changes == DRIFT.get((seed, dtype, cast), {})


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_native_faults(pinned_yarn, monkeypatch):
  inputs = routed_inputs(pinned_yarn, 800, torch.bfloat16, False)
  check = a.check_router

  def damaged(stage, block, x, logits, calls, **kwargs):
    calls = deepcopy(calls)
    if fault == "missing":
      calls.pop()
    elif fault == "projection":
      logits = logits + 0.01
    elif fault == "weight":
      block = deepcopy(block)
      block.gate.weight.copy_(block.gate.weight.bfloat16())
    elif fault == "bias":
      block = deepcopy(block)
      block.gate.e_score_correction_bias = block.gate.e_score_correction_bias.bfloat16()
    else:
      calls[fault][1].fill_(0)
    return check(stage, block, x, logits, calls, **kwargs)

  with monkeypatch.context() as patch:
    patch.setattr(a, "check_router", damaged)
    for fault, reason in (
      ("missing", "missing MoE topk"),
      ("projection", "router_logits"),
      ("weight", "router_logits"),
      ("bias", "group_inputs"),
      (0, "group_leaders"),
      (1, "group_ids"),
      (2, "expert_ids"),
    ):
      with pytest.raises(ValueError, match=reason):
        native_request(inputs, (10,))
  assert native_request(inputs, (10,))[0] == DRIFT[800, torch.bfloat16, False]


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_export_constructor(pinned_yarn):
  inputs = routed_inputs(pinned_yarn, 795, torch.bfloat16, False)
  model, weights, ids, grid, pos, mask = inputs
  _, _, history = native_request(inputs, CHUNKS[:3])
  prefix = mask[:, :9].contiguous()
  with pytest.MonkeyPatch.context() as patch:
    indexed.use_rounded_phases(patch, grid)
    expected = a.reference(weights, ids[:, :9], prefix, pos[:, :9], 8, include_sdpa=True)
  trace, _ = indexed.replay_indexed(
    CASE, model, "export.9", ids[:, 8:9], pos[:, 8:9], prefix, grid, history
  )
  block = model.model.layers[1].mlp
  mixture = trace.mixture
  assert mixture is not None

  def check():
    return mixture.errors("export.9", block, expected, prefix, model.dtype)

  assert check()["export.9.expert_ids_1"] == 0
  original = block.gate.e_score_correction_bias
  block.gate.e_score_correction_bias = original.bfloat16()
  with pytest.raises(ValueError, match="group_inputs"):
    check()
  block.gate.e_score_correction_bias = original
  assert check()["export.9.expert_ids_1"] == 0


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_early_dispatch(pinned_yarn, monkeypatch):
  inputs = early_inputs(pinned_yarn, 789, torch.bfloat16, False)
  model, weights, ids, grid, pos, mask = inputs
  _, _, history = native_request(inputs, CHUNKS[:3])
  prefix = mask[:, :9].contiguous()
  indexed.use_rounded_phases(monkeypatch, grid)
  expected = a.reference(weights, ids[:, :9], prefix, pos[:, :9], 8, include_sdpa=True)
  trace, results = indexed.replay_indexed(
    EARLY_CASE, model, "export.9", ids[:, 8:9], pos[:, 8:9], prefix, grid, history
  )
  assert len(trace.scores) == len(trace.ranks) == 2
  assert trace.mixture is not None
  router = trace.mixture.calls
  check = partial(
    joint_export_step, "export.9", model, trace, results, history, expected, prefix, {}, {}
  )
  errors, states = check()
  assert "export.9.selected_0" in errors and len(errors) == 27 and len(states) == 6
  for name, records in router.items():
    last = records.pop()
    with pytest.raises(ValueError, match=f"missing MoE {name}"):
      check()
    records.extend((last, last))
    with pytest.raises(a.NumericalConflict, match=f"extra MoE {name}"):
      check()
    records.pop()
  for tensor, reason in (
    (trace.ranks[1], "indexer_1: invalid rank"),
    (router["topk"][1][1], "group_ids_0"),
    (router["topk"][2][1], "expert_ids_0"),
    (router["bmm"][0][1], "gate_up_proj.input"),
    (router["bmm"][1][1], "down_proj.input"),
    (router["reduce"][0][1], "sum_0"),
  ):
    original = tensor.clone()
    tensor.zero_()
    with pytest.raises(a.NumericalConflict, match=reason):
      check()
    tensor.copy_(original)
  residual, combined, out = router["add"][1]
  router["add"][1] = (residual, torch.zeros_like(combined), out)
  with pytest.raises(a.NumericalConflict, match="residual_0"):
    check()
  router["add"][1] = (residual, combined, out)
  assert check()[0] == errors


def joint_export_step(stage, model, trace, results, history, expected, prefix, decisions, changes):
  errors, states = indexed.export_precision_step(
    stage,
    trace,
    results,
    history,
    expected,
    prefix,
    model.dtype,
    decisions,
    budget=model.config.index_topk,
  )
  if trace.mixture is None:
    raise ValueError(f"{stage}: missing expert dispatch")
  layer = trace.mixture.layer
  observed = trace.mixture.dispatch(
    stage, model.model.layers[layer].mlp, expected, prefix, model.dtype
  )
  errors.update(route_errors(stage, observed, expected, prefix, model.dtype, changes, layer=layer))
  return errors, states


def joint_decode(inputs, case, end, history, decisions, changes):
  model, weights, ids, grid, pos, mask = inputs
  stage = f"export.{end}"
  prefix = mask[:, :end].contiguous()
  with pytest.MonkeyPatch.context() as patch:
    indexed.use_rounded_phases(patch, grid)
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], end - 1, include_sdpa=True)
  trace, results = indexed.replay_indexed(
    case, model, stage, ids[:, end - 1 : end], pos[:, end - 1 : end], prefix, grid, history
  )
  errors, states = joint_export_step(
    stage, model, trace, results, history, expected, prefix, decisions, changes
  )
  return errors, states, results["logits"], trace.calls[1][0][3]


@torch.no_grad()
def joint_request(inputs, *, case=CASE):
  native, errors, history = native_request(inputs, CHUNKS)
  assert len(history) == 6
  exported, decisions = {}, {}
  for end in (9, 10):
    step, history, _, _ = joint_decode(inputs, case, end, history, decisions, exported)
    errors.update(step)
  exported.update({key: value for key, value in decisions.items() if value != "overlap"})
  return {} if native or exported else errors, native, exported


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@pytest.mark.parametrize("seed", [789, 795, 797, 800])
def test_joint_export(pinned_yarn, seed, dtype, cast):
  errors, native, exported = joint_request(routed_inputs(pinned_yarn, seed, dtype, cast))
  assert native == DRIFT.get((seed, dtype, cast), {})
  if seed == 797 and dtype == torch.bfloat16 and not cast:
    assert exported == {
      ("export", 1, 1, 8): "changed",
      ("group", 1, 8): ((0, 3), (0, 1)),
      ("expert", 1, 8): ((0, 1, 9), (0, 1, 3)),
    }
  else:
    assert exported == (native if seed == 795 and dtype == torch.float16 else {})
  if native or exported:
    assert not errors
  else:
    assert len(errors) == 134


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed", [800, 1017, 1020])
def test_joint_export_after_change(pinned_yarn, monkeypatch, seed):
  case, layer = (EARLY_CASE, 0) if seed == 1020 else (CASE, 1)
  if seed == 1020:
    inputs = early_inputs(pinned_yarn, seed, torch.bfloat16, True)
  elif seed == 1017:
    inputs = prepared_inputs(pinned_yarn, seed, torch.bfloat16)
  else:
    inputs = routed_inputs(pinned_yarn, seed, torch.bfloat16, False)
  replay = indexed.replay_indexed

  def corrupt(*args):
    trace, outputs = replay(*args)
    if args[2] == "export.10":
      assert trace.mixture is not None
      calls = trace.mixture.calls
      if fault == "rank":
        trace.ranks[0][0, 0, 0] = -1
      elif fault == "state":
        del outputs["present_k_rope_0"]
      elif fault == "ids":
        calls["topk"][-1][1].zero_()
      elif fault == "sum":
        calls["reduce"][0][1].zero_()
      elif fault == "history":
        outputs["present_indexer_0"][0, 0, 1] += 1
        trace.keys[0] = outputs["present_indexer_0"].float()
    return trace, outputs

  monkeypatch.setattr(indexed, "replay_indexed", corrupt)
  for fault, role in (
    ("rank", "indexer_0"),
    ("state", "missing present_k_rope_0"),
    ("ids", f"expert_ids_{layer}"),
    ("sum", f"sum_{layer}"),
    ("history", "indexer_0: changed"),
  ):
    with pytest.raises(ValueError, match=f"export.10.*{role}"):
      joint_request(inputs, case=case)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_export_key_reversal(pinned_yarn, monkeypatch):
  inputs = routed_inputs(pinned_yarn, 797, torch.bfloat16, False)
  model, weights, ids, grid, pos, mask = inputs
  _, _, history = native_request(inputs, CHUNKS[:3])
  prefix = mask[:, :9].contiguous()
  trace, results = indexed.replay_indexed(
    CASE, model, "export.9", ids[:, 8:9], pos[:, 8:9], prefix, grid, history
  )
  indexed.use_rounded_phases(monkeypatch, grid)
  args = (weights, ids[:, :9], prefix, pos[:, :9], 8)
  expected = a.reference(*args, include_sdpa=True)
  chosen = trace.physical_columns("export.9", 1, prefix)[1, 0]
  assert chosen.sort().values.tolist() == [1, 2, 7]
  assert expected["visible_1"][1, 0].nonzero().flatten().tolist() == [1, 2, 6]

  # Diagnostic only. Change a single support bit pair in the independent prefix.
  select = a.indexed_selection

  def replace(attn, *args, **kwargs):
    keys, scores, visible = select(attn, *args, **kwargs)
    if attn is weights.model.layers[1].self_attn:
      visible[1, 8, [6, 7]] = torch.tensor([False, True])
    return keys, scores, visible

  monkeypatch.setattr(a, "indexed_selection", replace)
  conditioned = a.reference(*args, include_sdpa=True)
  assert trace.mixture is not None
  observed = trace.mixture.dispatch(
    "export.9", model.model.layers[1].mlp, expected, prefix, model.dtype
  )
  for field in ("group_ids_1", "expert_ids_1"):
    assert torch.equal(observed[field], conditioned[field])
    assert not torch.equal(observed[field], expected[field])
  assert (results["logits"] - expected["logits"]).abs().max() > 0.18
  assert (results["logits"] - conditioned["logits"]).abs().max() < 0.004


def check_joint_errors(dtype, errors, *, parameters_only=False):
  # T1028. Each pair bounds absolute and relative L2 errors in input epsilon units.
  if dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("uncalibrated joint precision")
  half = dtype == torch.float16
  common = {
    "router_logits_1": (1, 4),
    "shared_1": (1 / 64, 4),
    "expert_weights_1": (1 / 4, 1 / 8),
  }
  native = {
    **common,
    "logits": (1 if half else 2, 4),
    "moe_1": (1 / 32, 4),
    "routed_1": (1 / 64 if half else 1 / 32, 4),
  }
  exported = {
    **common,
    "logits": (1, 2 if half else 4),
    "moe_1": (1 / 32 if half else 1 / 64, 4),
    "routed_1": (1 / 64, 4),
    "selected_1": (1 / 64, 4),
    "expert_weights_1": (1 / 4, 1 / 4 if half else 1 / 8),
  }
  for i in (0, 1):
    for path in (native, exported):
      path[f"indexer_{i}"] = path[f"kv_latent_{i}"] = (8, 2)
      path[f"k_rope_{i}"] = (2 if half else 1, 2)
    native[f"index_scores_{i}"] = (1 / 8, 8)
    native[f"probabilities_{i}"] = (0.5 if half else 1, 1)
    exported[f"index_scores_{i}"] = (1 / 8, 8 if half else 4)
    exported[f"sdpa_{i}.key_rope"] = exported[f"k_rope_{i}"]
    exported[f"sdpa_{i}.query_nope"] = (1, 4 if half else 2)
    for role in ("key_nope", "query_rope", "value"):
      exported[f"sdpa_{i}.{role}"] = (1, 2)
    exported[f"sdpa_{i}.context"] = (0.5, 2 if half else 4)
  if parameters_only:
    # T1034. These are the roles whose independent calibration differs from T1028.
    native.update(
      logits=(1, 4), routed_1=(1 / 32 if half else 1 / 64, 4), expert_weights_1=(1 / 4, 1 / 4)
    )
    exported.update(logits=(1, 2), expert_weights_1=(1 / 4, 1 / 4) if half else (1 / 8, 1 / 8))
    for i in (0, 1):
      native[f"index_scores_{i}"] = (1 / 8, 32 if half else 16)
      native[f"probabilities_{i}"] = (1, 1)
      exported[f"index_scores_{i}"] = (1 / 8 if half else 1 / 16, 4)
      exported[f"sdpa_{i}.query_rope"] = (1, 4)
      exported[f"sdpa_{i}.context"] = (0.5, 4 if half else 2)
  required = {f"native.{end}.{k}": v for end in CHUNKS for k, v in native.items()}
  required.update({f"export.{end}.{k}": v for end in (9, 10) for k, v in exported.items()})
  yarn.check_measurements(dtype, errors, required)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@pytest.mark.parametrize("seed", range(807, 810))
def test_joint_calibration(pinned_yarn, seed, dtype, cast):
  if seed == 808 and not cast:
    with pytest.raises(ValueError, match="ambiguous index cutoff"):
      joint_request(routed_inputs(pinned_yarn, seed, dtype, cast))
    return
  errors, native, exported = joint_request(routed_inputs(pinned_yarn, seed, dtype, cast))
  if seed == 807 and dtype == torch.bfloat16:
    assert not errors
    expert = {("expert", 0, 9): ((1, 3, 5), (1, 2, 3))}
    if cast:
      assert native == {**expert, ("native", 1, 1, 8): "changed"}
      assert exported == {**expert, ("export", 1, 1, 8): "changed"}
    else:
      assert native == {
        **expert,
        ("group", 1, 9): ((1, 3), (0, 1)),
        ("expert", 1, 9): ((3, 5, 11), (0, 3, 5)),
        ("native", 1, 1, 9): "changed",
      }
      assert not exported
    return
  assert not native and not exported
  check_joint_errors(dtype, errors)


def early_inputs(pinned, seed, dtype, parameters):
  inputs = (
    prepared_inputs(pinned, seed, dtype)
    if parameters
    else routed_inputs(pinned, seed, dtype, False)
  )
  move_mixture_first(*inputs[:2])
  return inputs


def move_mixture_first(live, weights):
  # Reinitializing in a different order would also change the attention weights.
  for model in (live, weights):
    first, last = model.model.layers
    first.mlp, last.mlp = last.mlp, first.mlp
    model.config.mlp_layer_types = ["sparse", "dense"]


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed", [789, 819, 854, 1020])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("parameters", [False, True])
@torch.no_grad()
def test_joint_early(pinned_yarn, seed, dtype, parameters):
  inputs = early_inputs(pinned_yarn, seed, dtype, parameters)
  expected = {}
  if dtype == torch.bfloat16:
    if seed == 854 and not parameters:
      expected["expert", 0, 4] = ((4, 5, 6), (4, 6, 7))
    if seed == 1020 and parameters:
      expected["group", 1, 8] = ((0, 1), (1, 3))
      expected["expert", 1, 8] = ((1, 4, 5), (4, 5, 11))
  if seed == 819:
    for ends in ((10,), CHUNKS):
      with pytest.raises(ValueError, match="ambiguous index cutoff"):
        native_request(inputs, ends)
    return
  changes, full, _ = native_request(inputs, (10,))
  errors, native, exported = joint_request(inputs, case=EARLY_CASE)
  assert changes == native == expected
  assert exported == {key: value for key, value in expected.items() if key[-1] >= 8}
  if changes:
    assert not full and not errors
  else:
    assert len(full) == 16 and len(errors) == 134
    assert "native.10.router_logits_0" in full
    for end in CHUNKS:
      assert f"native.{end}.router_logits_0" in errors
    for end in (9, 10):
      assert f"export.{end}.selected_0" in errors


def early_backend(inputs, backend, *, replacement=None, warm=()):
  from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

  model, _, ids, _, pos, mask = inputs
  model.set_attn_implementation(backend)
  first = model.model.layers[0]
  get_interface = ALL_ATTENTION_FUNCTIONS.get_interface
  seen = {}

  def inspect(mode, default):
    implementation = get_interface(mode, default)

    def capture(module, query, key, value, attention_mask, **kwargs):
      if module is first.self_attn:
        assert mode == backend and kwargs["dropout"] == 0 and not seen
        seen.update(
          query=query.clone(),
          key=key.clone(),
          value=value.clone(),
          mask=attention_mask.clone(),
          columns=kwargs["indices"].clone(),
          scale=kwargs["scaling"],
        )
      return implementation(module, query, key, value, attention_mask, **kwargs)

    return capture

  def substitute(module, args):
    assert not warm
    seen["original"] = args[0].clone()
    context = args[0].clone()
    context[0, 4] = replacement
    return (context,)

  def projected(module, args, output):
    seen["context"], seen["projected"] = args[0], output

  def normalized(module, args, output):
    seen["residual"], seen["gate"] = args[0], output

  cache = indexed.IndexedCache(model.config)
  history = {}
  start = 0
  for end in (*warm, 5):
    tokens = ids[:, start:end]
    with ExitStack() as stack:
      if end == 5:
        patch = stack.enter_context(pytest.MonkeyPatch.context())
        patch.setattr(ALL_ATTENTION_FUNCTIONS, "get_interface", inspect)
        projection = first.self_attn.o_proj
        if replacement is not None:
          stack.enter_context(projection.register_forward_pre_hook(substitute))
        stack.enter_context(projection.register_forward_hook(projected))
        stack.enter_context(first.post_attention_layernorm.register_forward_hook(normalized))
      with native_route(backend, first.mlp, tokens, mask[:, start:end].bool(), layer=0) as route:
        model(
          tokens,
          position_ids=pos[:, start:end],
          attention_mask=mask[:, :end].contiguous(),
          cache=cache,
          use_cache=True,
        )
    states = indexed.read_states(cache)
    cache.check_chunk(backend, history, states, end - start, 2)
    history = {k: v.clone() for k, v in states.items()}
    start = end
    if end == 5:
      seen.update(route)
  return seen


def compare_backend_inputs(eager, sdpa, expected):
  visible = expected["visible_0"]
  # The two interfaces encode the same physical support differently.
  additive = torch.zeros_like(visible, dtype=torch.bfloat16)
  additive.masked_fill_(~visible, torch.finfo(torch.bfloat16).min)
  for backend, seen, mask in (("eager", eager, additive), ("sdpa", sdpa, visible)):
    for field in ("query", "key", "value", "columns", "scale", "mask"):
      if seen.get(field) is None:
        raise ValueError(f"{backend}.{field}: missing observation")
    indexed.check_columns(backend, seen["columns"], visible, 3)
    if seen["mask"].dtype != mask.dtype or not torch.equal(seen["mask"], mask[:, None]):
      raise a.NumericalConflict(f"{backend}.mask")
    scale = (1 + 0.1 * math.log(40)) ** 2 / math.sqrt(192)
    if not math.isclose(seen["scale"], scale, rel_tol=1e-14):
      raise a.NumericalConflict(f"{backend}.scale")
    for field in ("query", "key", "value"):
      tensor = seen[field]
      if (
        tensor.dtype != torch.bfloat16
        or tensor.shape != expected[f"sdpa_0.{field}"].shape
        or not tensor.isfinite().all()
        or not torch.equal(tensor, eager[field])
      ):
        raise a.NumericalConflict(f"{backend}.{field}")
  if sdpa["scale"] != eager["scale"]:
    raise a.NumericalConflict("attention scale mismatch")


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed", [789, 854])
@torch.no_grad()
def test_joint_backend_inputs(pinned_yarn, seed, monkeypatch):
  inputs = early_inputs(pinned_yarn, seed, torch.bfloat16, False)
  _, weights, ids, grid, pos, mask = inputs
  indexed.use_rounded_phases(monkeypatch, grid)
  expected = a.reference(weights, ids[:, :5], mask[:, :5], pos[:, :5], 0, include_sdpa=True)
  eager = early_backend(inputs, "eager")
  sdpa = early_backend(inputs, "sdpa")
  compare_backend_inputs(eager, sdpa, expected)
  for field in ("query", "key", "value", "columns", "mask", "scale"):
    missing = sdpa.copy()
    del missing[field]
    with pytest.raises(ValueError, match=f"sdpa.{field}"):
      compare_backend_inputs(eager, missing, expected)
    wrong = 1.0 if field == "scale" else sdpa[field].roll(1, dims=0)
    with pytest.raises(a.NumericalConflict, match=field):
      compare_backend_inputs(eager, {**sdpa, field: wrong}, expected)
  with pytest.raises(a.NumericalConflict, match="eager.mask"):
    compare_backend_inputs({**eager, "mask": eager["mask"].clamp_min(-1)}, sdpa, expected)
  with pytest.raises(a.NumericalConflict, match="key"):
    compare_backend_inputs(eager, {**sdpa, "key": sdpa["key"].float()}, expected)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed", [789, 854])
@torch.no_grad()
def test_joint_backend_context(pinned_yarn, seed, monkeypatch):
  inputs = early_inputs(pinned_yarn, seed, torch.bfloat16, False)
  model, weights, ids, grid, pos, mask = inputs
  indexed.use_rounded_phases(monkeypatch, grid)
  expected = a.reference(weights, ids[:, :5], mask[:, :5], pos[:, :5], 0, include_sdpa=True)
  eager = early_backend(inputs, "eager")
  sdpa = early_backend(inputs, "sdpa")
  compare_backend_inputs(eager, sdpa, expected)
  fields = ("context", "projected", "residual", "gate")
  assert [int((eager[k][0, 4] != sdpa[k][0, 4]).sum()) for k in fields] == (
    [177, 24, 12, 12] if seed == 854 else [214, 25, 17, 17]
  )
  valid = mask[:, :5].bool()
  for mode, baseline, donor in (("eager", eager, sdpa), ("sdpa", sdpa, eager)):
    target = expected["expert_ids_0"].clone()
    if seed == 854:
      scores = (
        baseline["router_logits_0"][0, 4].sigmoid()
        + model.model.layers[0].mlp.gate.e_score_correction_bias
      )
      if mode == "eager":
        target[0, 4] = torch.tensor([4, 6, 7])
      assert float(scores[7] - scores[5]) == pytest.approx(
        2.6702881e-5 if mode == "eager" else -9.3579292e-6
      )
    assert torch.equal(baseline["expert_ids_0"][valid], target[valid])
    assert torch.equal(baseline["group_ids_0"][valid], expected["group_ids_0"][valid])
    swapped = early_backend(inputs, mode, replacement=donor["context"][0, 4])
    assert torch.equal(swapped["original"], baseline["context"])
    for field in (
      *fields,
      "router_logits_0",
      "group_ids_0",
      "expert_ids_0",
      "expert_weights_0",
      "moe_0",
    ):
      combined = baseline[field].clone()
      combined[0, 4] = donor[field][0, 4]
      torch.testing.assert_close(swapped[field], combined, rtol=0, atol=0, msg=field)
    for ends in ((3,), (4,), (1, 2, 3, 4)):
      split = early_backend(inputs, mode, warm=ends)
      for field in (*fields, "group_ids_0", "expert_ids_0"):
        assert torch.equal(split[field][0, -1], baseline[field][0, 4]), field
      # Replay the unchanged input with the chunk's matrix shape. FP32 reduction
      # order can differ from the unsplit projection even with identical BF16 input.
      gate = model.model.layers[0].mlp.gate
      x = baseline["gate"][:, ends[-1] :]
      logits = torch.nn.functional.linear(x.flatten(0, 1).float(), gate.weight)
      actual = split["router_logits_0"][0, -1]
      assert torch.equal(actual, logits.unflatten(0, x.shape[:2])[0, -1])
      if seed == 854:
        assert torch.equal(actual.sigmoid(), baseline["router_logits_0"][0, 4].sigmoid())


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed", [789, 854])
@torch.no_grad()
def test_joint_early_short(pinned_yarn, seed, monkeypatch):
  inputs = early_inputs(pinned_yarn, seed, torch.bfloat16, False)
  model, _, ids, _, pos, mask = inputs
  cache = indexed.IndexedCache(model.config)
  model(
    ids[:, :1], position_ids=pos[:, :1], attention_mask=mask[:, :1], cache=cache, use_cache=True
  )
  history = indexed.read_states(cache)
  cache.check_chunk("native.1", {}, history, 1, 2)
  decisions, changes = {}, {}
  replay = indexed.replay_indexed
  fault = None

  def challenge(*args):
    trace, outputs = replay(*args)
    if fault == "support":
      trace.calls[1][0][3][1, 0, 0, 1] = True
    elif fault == "score":
      trace.scores[1][1, 0, 1] = 0
    elif fault == "missing":
      trace.scores.pop()
    return trace, outputs

  for end in range(2, 7):
    if end == 5 and seed == 854:
      with monkeypatch.context() as patch:
        patch.setattr(indexed, "replay_indexed", challenge)
        for fault, reason in (("support", "support"), ("score", "scores"), ("missing", "missing")):
          with pytest.raises(ValueError, match=f"export.5.*{reason}"):
            joint_decode(inputs, EARLY_CASE, end, history, {}, {})
    errors, history, _, support = joint_decode(inputs, EARLY_CASE, end, history, decisions, changes)
    assert len(errors) == 27 and len(history) == 6
    counts = mask[:, :end].sum(-1).clamp_max(3) * mask[:, end - 1]
    assert torch.equal(support[:, 0, 0].sum(-1), counts)
  assert decisions == ({("export", 1, 0, 5): "overlap"} if seed == 789 else {})
  assert not changes
  native, _, _ = native_request(inputs, (3, 5, 6))
  assert native == ({("expert", 0, 4): ((4, 5, 6), (4, 6, 7))} if seed == 854 else {})


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_early_faults(pinned_yarn, monkeypatch):
  inputs = early_inputs(pinned_yarn, 1020, torch.bfloat16, True)
  observe = a.observe_mixture

  def broken(stack, block, tokens, observed, **kwargs):
    observe(stack, block, tokens, observed, **kwargs)

    def damage(*args):
      if fault == "expert_ids_0":
        observed[fault].zero_()
      else:
        del observed[fault]

    stack.enter_context(block.register_forward_hook(damage))

  monkeypatch.setattr(a, "observe_mixture", broken)
  for fault in ("expert_ids_0", "routed_0"):
    with pytest.raises(ValueError, match=f"native.10.*{fault}"):
      native_request(inputs, (10,))


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_early_cache_fault(pinned_yarn, monkeypatch):
  inputs = early_inputs(pinned_yarn, 854, torch.bfloat16, False)

  def damage(_, args, out):
    if out.logits.size(1) == 2:
      # Row zero's fifth token is the third valid key.
      out.cache.layers[1].compressed_states["indexer"][0, 2, 0] += 1

  with (
    inputs[0].register_forward_hook(damage),
    pytest.raises(ValueError, match="native.5.indexer_1: changed compact write"),
  ):
    native_request(inputs, CHUNKS)
  update = a.ObservedCache.update_compressed_states

  def damaged_read(cache, states, layer, mask, length):
    read = update(cache, states, layer, mask, length)
    if layer == 1 and length == 2:
      read = read.clone()
      read[0, 2, 0] += 1
    return read

  with monkeypatch.context() as patch:
    patch.setattr(a.ObservedCache, "update_compressed_states", damaged_read)
    with pytest.raises(ValueError, match="native.5.indexer_1: changed compact read"):
      native_request(inputs, CHUNKS)
  assert native_request(inputs, CHUNKS)[0] == {("expert", 0, 4): ((4, 5, 6), (4, 6, 7))}


def force_experts(module, out, slot, replacement):
  # Diagnostic only. Reweight the substituted set with the original FP32 logits.
  logits, weights, picks = out
  assert module.norm_topk_prob and logits.dtype == weights.dtype == torch.float32
  picks, weights = picks.clone(), weights.clone()
  picks[slot] = replacement
  scores = logits[slot].sigmoid()[replacement]
  weights[slot] = scores / scores.sum() * module.routed_scaling_factor
  return logits, weights, picks


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed,row,query,affected", [(854, 0, 4, [4, 5, 6, 7]), (1020, 1, 8, [8])])
@torch.no_grad()
def test_joint_early_causality(pinned_yarn, seed, row, query, affected):
  constructor = early_inputs(pinned_yarn, seed, torch.bfloat16, False)
  prepared = early_inputs(pinned_yarn, seed, torch.bfloat16, True)
  mask = constructor[-1].bool()

  def replay(inputs, replacement=None, *, end=10):
    model, _, ids, _, pos, prefix = inputs
    ids, pos, prefix = ids[:, :end], pos[:, :end], prefix[:, :end].contiguous()
    first, second = model.model.layers
    seen = {}

    def gate(module, args, out):
      if replacement is not None:
        out = force_experts(module, out, row * ids.size(1) + query, replacement)
      logits, weights, picks = out
      seen["ids"] = picks.unflatten(0, ids.shape)
      seen["gate"] = logits
      return logits, weights, picks

    def residual(module, args):
      seen["residual"] = args[0]

    cache = indexed.IndexedCache(model.config)
    with (
      first.mlp.gate.register_forward_hook(gate),
      second.input_layernorm.register_forward_pre_hook(residual),
    ):
      out = model(
        ids,
        position_ids=pos,
        attention_mask=prefix,
        cache=cache,
        use_cache=True,
        output_attentions=True,
      )
    states = indexed.read_states(cache)
    cache.check_chunk("intervention", {}, states, ids.size(1), 2)
    return {**seen, **states, "logits": out.logits, "support": out.attentions[1] > 0}

  baseline, rounded = replay(constructor), replay(prepared)
  target = rounded["ids"][row, query]
  changed = replay(constructor, target)
  assert torch.equal(changed["gate"], baseline["gate"])
  assert torch.equal(changed["ids"].sort(-1).values, rounded["ids"].sort(-1).values)
  assert torch.equal(changed["support"], baseline["support"])
  slot = int(mask[row, :query].sum())
  for result in (rounded, changed):
    for role in ("indexer", "kv_latent", "k_rope"):
      assert torch.equal(result[f"{role}_0"], baseline[f"{role}_0"])
    for field, index in (
      ("ids", query),
      ("residual", query),
      ("indexer_1", slot),
      ("kv_latent_1", query),
      ("k_rope_1", query),
      ("logits", query),
    ):
      delta = (result[field] != baseline[field]).flatten(1, -2).any(-1)
      assert delta[row, index], field
      if result is changed:
        if field == "logits":
          delta &= mask
        assert delta.nonzero().tolist() == [
          [row, i] for i in (affected if field == "logits" else [index])
        ], field
  # The current residual changes even if the current key was not selected.
  reads = baseline["support"][row, :, :, query].any(0) & mask[row]
  reads[query] = True
  assert reads.nonzero().flatten().tolist() == affected

  def decode(history, q):
    decisions, changes = {}, {}
    errors, states, logits, support = joint_decode(
      constructor, EARLY_CASE, q + 1, history, decisions, changes
    )
    assert not changes and set(decisions.values()) <= {"overlap"}
    assert len(errors) == 27 and len(states) == 6
    assert torch.equal(support, baseline["support"][:, :1, q : q + 1, : q + 1])
    return states, logits

  # Hand off only the native prefix through the intervention. Decode both
  # branches with the same constructor gate and no further substitutions.
  original = a.cache_states(replay(constructor, end=query + 1))
  altered = a.cache_states(replay(constructor, target, end=query + 1))
  for q in range(query + 1, mask.size(1)):
    original, logits = decode(original, q)
    altered, substituted = decode(altered, q)
    for name, before in original.items():
      diff = (before != altered[name]).flatten(1, -2).any(-1)
      index = slot if name == "indexer_1" else query
      assert diff.nonzero().tolist() == ([[row, index]] if name.endswith("_1") else []), name
    delta = (logits != substituted).any(-1)
    assert delta.nonzero().tolist() == ([[row, 0]] if q in affected else [])


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
def test_joint_gate_inventory(pinned_yarn):
  cfg = pinned_yarn
  assert cfg.dtype == torch.bfloat16
  assert cfg.mlp_layer_types == ["dense"] * 3 + ["sparse"] * 58

  def verify(model, indices, weight_dtype, buffer_dtype):
    gates = {
      i: layer.mlp.gate for i, layer in enumerate(model.model.layers) if hasattr(layer.mlp, "gate")
    }
    assert list(gates) == list(indices)
    for gate in gates.values():
      assert gate.weight.is_meta and gate.weight.shape == (256, 7168)
      assert gate.weight.dtype == weight_dtype
      bias = gate.e_score_correction_bias
      assert bias.is_meta and bias.shape == (256,) and bias.dtype == buffer_dtype
    for grid in (model.model.rotary_emb.inv_freq, model.model.rotary_emb.original_inv_freq):
      assert grid.is_meta and grid.shape == (32,) and grid.dtype == buffer_dtype
    return sum(g.weight.nbytes for g in gates.values())

  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(deepcopy(cfg), attn_implementation="eager")
  full = range(3, 61)
  assert verify(model, full, torch.float32, torch.float32) == 425721856
  assert verify(model.to(cfg.dtype), full, cfg.dtype, cfg.dtype) == 212860928
  for fold in (False, True):
    prepared = a.prepare_meta_model(
      deepcopy(cfg), mode="decode", batch_size=1, seq_len=3, cache_len=8, fold_layers=fold
    )
    size = verify(prepared.wrapper.m, [1] if fold else full, cfg.dtype, torch.float32)
    assert size == (3670016 if fold else 212860928)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_joint_gate_assignment(pinned_yarn, dtype):
  for policy in ("constructor", "whole", "parameters"):
    if policy == "parameters":
      model, weights, *_ = prepared_inputs(pinned_yarn, 789, dtype)
    else:
      model, weights, *_ = routed_inputs(pinned_yarn, 789, dtype, policy == "whole")
    live = a.prepare_export(CASE, model, "export.9", 2, 3, 8).wrapper
    gate = live.get_submodule("m.model.layers.1.mlp.gate")
    original = weights.model.layers[1].mlp.gate
    for name, low in (
      ("weight", policy != "constructor"),
      ("e_score_correction_bias", policy == "whole"),
    ):
      expected = getattr(original, name).to(dtype if low else torch.float32)
      torch.testing.assert_close(getattr(gate, name), expected, atol=0, rtol=0)
    grid = live.get_buffer("m.model.rotary_emb.inv_freq")
    assert grid.dtype == (dtype if policy == "whole" else torch.float32)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("case,layer", [(CASE, 1), (EARLY_CASE, 0)])
def test_joint_gate_assignment_faults(pinned_yarn, monkeypatch, case, layer):
  if case == EARLY_CASE:
    model = early_inputs(pinned_yarn, 1020, torch.bfloat16, True)[0]
  else:
    model = routed_inputs(pinned_yarn, 789, torch.bfloat16, False)[0]
  live = a.prepare_export(case, model, "export.9", 2, 3, 8).wrapper
  torch.testing.assert_close(
    live.get_parameter(f"m.model.layers.{layer}.mlp.gate.weight"),
    model.model.layers[layer].mlp.gate.weight,
    atol=0,
    rtol=0,
  )
  with monkeypatch.context() as patch:
    patch.setattr(model.config, "mlp_layer_types", model.config.mlp_layer_types[::-1])
    with pytest.raises(a.NumericalConflict, match="export.9: wrong mlp_layer_types"):
      a.prepare_export(case, model, "export.9", 2, 3, 8)
  prepare = a.prepare_meta_model

  def damaged(*args, **kwargs):
    prepared = prepare(*args, **kwargs)
    gate = prepared.wrapper.get_submodule(f"m.model.layers.{layer}.mlp.gate")
    if fault == "weight":
      gate.weight = torch.nn.Parameter(gate.get_parameter("weight").float())
    elif fault == "bias":
      gate.e_score_correction_bias = gate.get_buffer("e_score_correction_bias")[:-1]
    elif fault == "missing":
      del prepared.wrapper.get_submodule("m.model.rotary_emb").original_inv_freq
    else:

      def after_load(module, keys):
        module.e_score_correction_bias = module.e_score_correction_bias.bfloat16()

      gate.register_load_state_dict_post_hook(after_load)
    return prepared

  monkeypatch.setattr(a, "prepare_meta_model", damaged)
  for fault, reason in (
    ("weight", "meta.*gate.weight"),
    ("bias", "meta.*correction_bias"),
    ("missing", "meta.*original_inv_freq"),
    ("assigned", "assigned.*correction_bias"),
  ):
    with pytest.raises(ValueError, match=f"export.9.*{reason}"):
      a.prepare_export(case, model, "export.9", 2, 3, 8)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed,dtype", [(954, torch.bfloat16), (985, torch.float16)])
@torch.no_grad()
def test_joint_masked_cutoff(pinned_yarn, seed, dtype):
  inputs = routed_inputs(pinned_yarn, seed, dtype, False)
  full, _, _ = native_request(inputs, (10,))
  chunks, _, _ = native_request(inputs, CHUNKS)
  assert full == chunks == {}


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_valid_cutoff(pinned_yarn):
  inputs = prepared_inputs(pinned_yarn, 866, torch.bfloat16)
  with pytest.raises(ValueError, match="ambiguous native.10.expert cutoff"):
    native_request(inputs, (10,))


@torch.no_grad()
def test_joint_padding_does_not_relax_rank_checks():
  # Equal scores on padding permit multiple correct top sets but never duplicates.
  scores = torch.tensor([[0.0, 1.0, 1.0], [3.0, 1.0, 2.0]])
  valid = torch.tensor([False, True])
  assert a.ranked(scores, 1, "group", valid=valid)[1].item() == 0
  with pytest.raises(ValueError, match="ambiguous"):
    a.ranked(scores, 1, "group", valid=~valid)
  for bad in (valid[:1], valid[:, None], valid.int()):
    with pytest.raises(ValueError, match="mask"):
      a.ranked(scores, 1, "group", valid=bad)

  # Test a real router with all 12 scores tied on the ignored row.
  with torch.random.fork_rng(devices=[]):
    block = AutoModelForCausalLM.from_config(a.config(CASE)).model.layers[1].mlp
  x = torch.zeros(1, 48)
  logits = torch.zeros(1, 12)
  groups = torch.full((1, 4, 3), 0.5)
  leaders = torch.tensor([[[1, 2]]]).expand(1, 4, 2)
  winners = torch.tensor([[2, 3]])
  chosen = torch.tensor([[9, 10, 11]])
  candidates = groups.flatten(1).clone()
  candidates[:, :6] = -torch.inf
  calls = [(groups, leaders), (torch.ones(1, 4), winners), (candidates, chosen)]

  def check():
    return a.check_router("padding", block, x, logits, calls, valid=valid[:1])

  assert torch.equal(check()[1], chosen)
  for i, role in ((1, "group"), (2, "expert")):
    ids = calls[i][1]
    original = ids.clone()
    for wrong in (-1, 12, ids[0, 1].item()):
      ids[0, 0] = wrong
      with pytest.raises(ValueError, match=role):
        check()
    ids.copy_(original)
  chosen[0, 0] = 0
  with pytest.raises(ValueError, match="expert_ids"):
    check()
  chosen[0, 0] = 9
  assert torch.equal(check()[1], chosen)

  block.double()
  padded = valid[:1, None]
  a.mixture(block, block.config, x.double()[None], valid=padded)
  with pytest.raises(ValueError, match="ambiguous group"):
    a.mixture(block, block.config, x.double()[None], valid=~padded)


# FP64 disagreements on the eight constructor / parameter-cast reversals.
# Identical entries in all policies isolate changes independent of gate precision.
POLICY_DRIFT = {
  (837, "constructor"): {
    ("group", 0, 3): ((1, 2), (0, 2)),
    ("expert", 0, 3): ((5, 7, 8), (0, 7, 8)),
  },
  (868, "constructor"): {("expert", 0, 7): ((8, 10, 11), (8, 9, 10))},
  (967, "constructor"): {("expert", 0, 5): ((7, 8, 9), (6, 8, 9))},
  (973, "parameters"): {
    ("group", 1, 6): ((0, 1), (0, 3)),
    ("expert", 1, 6): ((0, 1, 3), (0, 1, 10)),
  },
  (1017, "parameters"): {("expert", 1, 8): ((0, 1, 3), (0, 3, 5))},
}


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("policy", ["constructor", "parameters", "whole"])
@pytest.mark.parametrize(
  "seed,dtype",
  [(seed, torch.bfloat16) for seed in (789, 840, 866, 868, 967, 973, 1001, 1004, 1017)]
  + [(789, torch.float16), (837, torch.float16)],
)
@torch.no_grad()
def test_joint_policy(pinned_yarn, seed, dtype, policy):
  if policy == "parameters":
    inputs = prepared_inputs(pinned_yarn, seed, dtype)
  else:
    inputs = routed_inputs(pinned_yarn, seed, dtype, policy == "whole")
  if seed == 866 and policy == "parameters":
    with pytest.raises(ValueError, match="ambiguous native.8.expert cutoff"):
      joint_request(inputs)
    return
  full, _, _ = native_request(inputs, (10,))
  errors, native, exported = joint_request(inputs)
  assert full == native
  assert exported == ({("export", 1, 0, 9): "changed"} if seed == 1004 else {})
  expected = POLICY_DRIFT.get((seed, policy), {}).copy()
  if seed == 840:
    expected["group", 1, 5] = ((0, 3), (1, 3))
    expected["expert", 1, 5] = ((0, 9, 11), (5, 9, 11))
    if policy != "constructor":
      expected["group", 0, 3] = ((0, 2), (0, 3))
      expected["expert", 0, 3] = ((0, 1, 7), (0, 1, 9))
  elif seed == 866:
    expected["group", 0, 5] = ((0, 1), (1, 3))
    expected["expert", 0, 5] = ((0, 4, 5), (5, 9, 10))
    expected["expert", 0, 6] = ((0, 10, 11), (0, 9, 11))
  elif seed == 1001 and policy != "parameters":
    expected["expert", 0, 5] = ((1, 9, 10), (1, 2, 9))
  elif seed == 1004:
    expected["group", 0, 7] = ((0, 3), (1, 3))
    expected["expert", 0, 7] = ((1, 10, 11), (4, 10, 11))
    if policy == "constructor":
      expected["expert", 1, 6] = ((2, 9, 10), (1, 2, 10))
    for layer, query in ((0, 7), (1, 7), (1, 9)):
      expected["native", layer, 0, query] = "changed"
  assert native == expected
  assert len(errors) == (0 if native or exported else 134)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_policy_missing_after_change(pinned_yarn, monkeypatch):
  inputs = prepared_inputs(pinned_yarn, 1017, torch.bfloat16)
  compare = route_errors

  def missing(stage, observed, *args, **kwargs):
    if stage == "native.10":
      del observed["routed_1"]
    return compare(stage, observed, *args, **kwargs)

  monkeypatch.setitem(globals(), "route_errors", missing)
  with pytest.raises(ValueError, match="native.10.*routed_1"):
    native_request(inputs, CHUNKS)


def released_decoder(pinned, dtype, policy, *, seed=789):
  case = "mla_routed_index_yarn_wide"
  assert a.config(case).index_topk == pinned.index_topk == 2048
  if policy == "parameters":
    inputs = prepared_inputs(pinned, seed, dtype, case=case)
  else:
    assert policy in ("whole", "constructor")
    inputs = routed_inputs(pinned, seed, dtype, policy == "whole", case=case)
  model, weights, _, grid, _, _ = inputs
  return case, model, weights, grid


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize(
  "seed,dtype,dropped,boundary,eviction",
  [
    (789, torch.bfloat16, (1712, 1963), ([1, 2], [4, 5, 7]), ([1, 2], [4, 5, 8])),
    (789, torch.float16, (1712, 1963), ([1, 2], [4, 5, 7]), ([1, 2], [4, 5, 8])),
    (791, torch.bfloat16, (33, 1437), ([2, 3], [7, 10, 11]), ([1, 2], [3, 6, 8])),
  ],
)
@torch.no_grad()
def test_joint_released_early(pinned_yarn, seed, dtype, dropped, boundary, eviction, monkeypatch):
  _, model, weights, grid = released_decoder(pinned_yarn, dtype, "parameters", seed=seed)
  move_mixture_first(model, weights)
  case = "mla_early_index_yarn_wide"
  cfg = a.config(case)
  assert cfg.index_topk == 2048 and cfg.mlp_layer_types == ["sparse", "dense"]
  if seed == 791:
    with pytest.raises(a.NumericalConflict, match="index_topk"):
      a.prepare_export(EARLY_CASE, model, "export.2048", 1, 3, 2047)
  indexed.use_rounded_phases(monkeypatch, grid)
  request = indexed.released_history(model, seed=seed)
  check_released_steps(
    case,
    model,
    weights,
    grid,
    request,
    dropped,
    boundary,
    eviction,
    layer=0,
    overlap=seed == 789 and dtype == torch.bfloat16,
  )


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("policy", ["parameters", "constructor", "whole"])
@pytest.mark.parametrize(
  "seed,dropped,boundary,eviction",
  [
    (789, (1712, 1586), ([1, 2], [4, 5, 7]), ([1, 2], [5, 7, 8])),
    (790, (892, 648), ([0, 2], [2, 6, 8]), ([0, 2], [0, 1, 8])),
    (791, (33, 1437), ([2, 3], [7, 10, 11]), ([1, 2], [3, 6, 8])),
  ],
)
@torch.no_grad()
def test_joint_released(pinned_yarn, dtype, policy, seed, dropped, boundary, eviction, monkeypatch):
  case, model, weights, grid = released_decoder(pinned_yarn, dtype, policy, seed=seed)
  indexed.use_rounded_phases(monkeypatch, grid)
  request = indexed.released_history(model, seed=seed)
  check_released_steps(case, model, weights, grid, request, dropped, boundary, eviction, layer=1)


def check_released_steps(
  case, model, weights, grid, request, dropped, boundary, eviction, *, layer, overlap=False
):
  ids, pos, mask, cache, history = request
  assert len(history) == 6
  changes, native, _ = native_request(
    (model, weights, ids, grid, pos, mask),
    (2048, 2049),
    warm=(cache, history),
    expected_decisions={("native", 1, 0, 2048): "overlap"} if overlap else {},
  )
  assert not changes and len(native) == 32
  for end, (groups, experts) in ((2048, boundary), (2049, eviction)):
    stage = f"export.{end}"
    prefix = mask[:, :end]
    expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], end - 1, include_sdpa=True)
    assert expected[f"group_ids_{layer}"].flatten().tolist() == groups
    assert expected[f"expert_ids_{layer}"].flatten().tolist() == experts
    for i, column in enumerate(dropped):
      missing = (~expected[f"visible_{i}"][0, 0]).nonzero().flatten().tolist()
      assert missing == ([] if end == 2048 else [column])
    previous = history
    trace, results = indexed.replay_indexed(
      case, model, stage, ids[:, end - 1 : end], pos[:, end - 1 : end], prefix, grid, previous
    )
    check = partial(joint_export_step, stage, model, trace, results, previous, expected, prefix)
    decisions = {}
    errors, history = check(decisions, changes)
    # At length 2049 the error intervals can overlap without a tie or a changed key.
    assert decisions == ({("export", 1, 0, 2048): "overlap"} if overlap and end == 2049 else {})
    assert not changes and len(errors) == 27 and len(history) == 6
    assert f"{stage}.selected_{layer}" in errors

  # Challenge the same second export without recomputing the 2047-token prefix.
  for observations in (trace.scores, trace.keys, trace.ranks, trace.calls):
    item = observations.pop()
    with pytest.raises(ValueError, match="export.2049: missing or repeated"):
      check({}, {})
    observations.extend([item, item])
    with pytest.raises(ValueError, match="export.2049: missing or repeated"):
      check({}, {})
    observations.pop()
  for name in list(previous):
    state = previous.pop(name)
    with pytest.raises(ValueError, match=f"export.2049: missing past_{name}"):
      check({}, {})
    previous[name] = state
  mixture = trace.mixture
  assert mixture is not None
  for tensor, role in (
    (trace.ranks[0], "indexer_0: invalid rank"),
    (trace.ranks[1], "indexer_1: invalid rank"),
    (mixture.calls["topk"][1][1], f"group_ids_{layer}"),
    (mixture.calls["topk"][2][1], f"expert_ids_{layer}"),
    (mixture.calls["reduce"][0][1], f"sum_{layer}"),
    (results["present_indexer_1"], "indexer_1"),
  ):
    original = tensor.clone()
    tensor.zero_()
    with pytest.raises(ValueError, match=f"export.2049.*{role}"):
      check({}, {})
    tensor.copy_(original)
  for name in previous:
    port = f"present_{name}"
    state = results.pop(port)
    with pytest.raises(ValueError, match=f"export.2049: missing {port}"):
      check({}, {})
    results[port] = state
  assert check({}, {})[0] == errors


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_released_history_fault(pinned_yarn):
  _, model, _, _ = released_decoder(pinned_yarn, torch.bfloat16, "parameters")

  def corrupt(_, args, result):
    keys = result.cache.layers[1].compressed_states["indexer"]
    if keys.size(1) == 128:
      keys[0, 0, 0] += 1

  with (
    model.register_forward_hook(corrupt),
    pytest.raises(ValueError, match="history.128.indexer_1"),
  ):
    indexed.released_history(model)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_warmup_faults(pinned_yarn, monkeypatch):
  _, model, _, _ = released_decoder(pinned_yarn, torch.bfloat16, "parameters")
  observe = indexed.observe_index

  @contextmanager
  def broken(model):
    with observe(model) as (scores, columns):
      yield scores, columns
    if scores[0].size(-1) == 128:
      if fault == "columns":
        columns[1][0, 0, -1] = columns[1][0, 0, 0]
      elif fault == "scores":
        scores[1][0, 0, -1] = 1.0
      else:
        columns.pop()

  with monkeypatch.context() as patch:
    patch.setattr(indexed, "observe_index", broken)
    for fault in ("columns", "scores", "missing"):
      with pytest.raises(ValueError, match=f"history.128.*{fault}"):
        indexed.released_history(model)

  def corrupt(_, args, out):
    out.attentions[1][0, 0, 0, -1] = torch.nan

  with model.register_forward_hook(corrupt), pytest.raises(ValueError, match="history.64.*support"):
    indexed.released_history(model)


def gate_effects(weights, gate, original, terms, excluded, live, assignments):
  """Cross the captured gate input and weight in FP64, keeping the correction fixed."""
  if live.shape != original.shape or live.dtype != gate.weight.dtype or not live.isfinite().all():
    raise ValueError("missing or invalid gate input")
  mlp = deepcopy(weights.model.layers[1].mlp)
  torch.testing.assert_close(gate.weight, mlp.gate.weight.to(live.dtype), rtol=0, atol=0)
  torch.testing.assert_close(
    gate.e_score_correction_bias, mlp.gate.e_score_correction_bias.float(), rtol=0, atol=0
  )

  def route(x, valid=None):
    return a.mixture(mlp, weights.config, x.double(), include_selected=True, valid=valid)

  input_only = route(live)
  mlp.gate.weight.copy_(gate.weight)
  both = route(live)
  valid = torch.ones(original.shape[:2], dtype=torch.bool)
  for q in excluded:
    with pytest.raises(ValueError, match=rf"ambiguous group cutoff at \[0, {q}\]"):
      route(original, valid)
    valid[0, q] = False
  weight_only = route(original, valid)

  def differences(actual, target):
    return set((actual != target).any(-1)[0].nonzero().flatten().tolist())

  ambiguous = set(excluded)
  effects = {}
  for role in ("group_ids", "expert_ids"):
    if not torch.equal(both[role], assignments[role]):
      raise a.NumericalConflict(f"warm.{role}: substituted gate disagrees with live routing")
    target = terms[role][:, : original.size(1)]
    inputs = differences(input_only[role], target)
    rounded = differences(weight_only[role], target) - ambiguous
    # An ambiguous group also invalidates the downstream expert comparison.
    joint = differences(both[role], target) - ambiguous
    singles = (inputs | rounded) - ambiguous
    counts = (len(inputs & rounded), len(singles - joint), len(joint - singles))
    effects[role] = (sorted(inputs), sorted(rounded), counts)
  return effects


# Weight-only changes from T1046 do not depend on the live hidden states.
WEIGHT_CHANGES = {
  (790, torch.bfloat16): ([1862], [1764, 1773, 1862]),
  (790, torch.float16): ([1361], [1361]),
  (791, torch.bfloat16): ([323], [42, 215, 323, 1383, 1440, 1756]),
  (791, torch.float16): ([], [1383, 1756]),
}


@contextmanager
def observe_warmup(model, chunks, layer, end, tokens, valid):
  assert end - tokens.size(1) == 64 * len(chunks)
  block = model.model.layers[layer].mlp
  with native_route(f"warm.{end}", block, tokens, valid, layer=layer) as observed:
    yield
  chunks.append(observed)


def warmup_reference(weights, grid, ids, pos, mask):
  # Capture the independent full-prefix terms before reference slices the last query.
  mixture = a.mixture
  terms, reference = {}, []

  def record(*args, **kwargs):
    assert not terms
    reference.append(args[2][:, :2047])
    terms.update(mixture(*args, **kwargs))
    return terms

  with pytest.MonkeyPatch.context() as patch:
    indexed.use_rounded_phases(patch, grid)
    patch.setattr(a, "mixture", record)
    a.reference(weights, ids[:, :2048], mask[:, :2048], pos[:, :2048], 2047, include_sdpa=True)
  (original,) = reference
  return terms, original


def forced_prefix(model, chunks, query, replacement):
  block = model.model.layers[0].mlp
  visited, dispatched = [], []

  @contextmanager
  def observe(end, tokens, valid):
    start = end - tokens.size(1)
    assert start == 64 * len(visited) and valid.all()
    control = chunks[len(visited)]
    ids = control["expert_ids_0"].clone()
    weights = control["expert_weights_0"].clone()
    logits = control["router_logits_0"]
    slot = query - start

    def substitute(module, args, out):
      assert torch.equal(out[2][slot].sort().values, ids[0, slot])
      # Observations are aligned by expert ID, regardless of the actual dispatch order.
      ids[0, slot], order = replacement.sort()
      scores = logits[0, slot, replacement].double().sigmoid()
      expected = scores / scores.sum() * module.routed_scaling_factor
      result = force_experts(module, out, slot, replacement)
      torch.testing.assert_close(result[1][slot].double(), expected, rtol=5e-7, atol=0)
      weights[0, slot] = result[1][slot, order]
      return result

    def check_order(module, args):
      torch.testing.assert_close(args[1][slot], replacement, atol=0, rtol=0)
      dispatched.append(start + slot)

    observed = {}
    with ExitStack() as stack:
      if start <= query < end:
        stack.enter_context(block.gate.register_forward_hook(substitute))
        stack.enter_context(block.experts.register_forward_pre_hook(check_order))
      # Register after substitution to check what the expert kernels actually received.
      a.observe_mixture(stack, block, tokens, observed, layer=0)
      yield
    assert torch.equal(observed["router_logits_0"], logits)
    assert torch.equal(observed["dispatch"], ids.flatten(0, 1))
    assert torch.equal(observed["expert_weights_0"], weights)
    visited.append(end)

  request = indexed.released_history(model, seed=791, observe=observe)
  assert len(visited) == len(chunks) and visited[-1] == 2047
  assert dispatched == [query]
  return request


def check_forced_states(original, changed, query):
  for name, before in original.items():
    after = changed.get(name)
    if after is None:
      raise ValueError(f"forced.{name}: missing state")
    assert after.shape == before.shape and after.dtype == before.dtype
    positions = (before != after).flatten(0, -3).any(0).any(-1).nonzero().flatten().tolist()
    if positions != ([query] if name.endswith("_1") else []):
      raise a.NumericalConflict(f"forced.{name}: changed slots {positions}")
  assert len(original) == len(changed) == 6


def eviction_steps(inputs, cache, history):
  steps = {}
  ends = (2048, 2049)

  def capture(module, args, out):
    states = {name: value.clone() for name, value in indexed.read_states(out.cache).items()}
    end = states["indexer_1"].size(1)
    assert end == ends[len(steps)]
    steps[f"native.{end}"] = (states, out.logits, out.attentions[1] > 0)

  with inputs[0].register_forward_hook(capture):
    changes, measurements, _ = native_request(
      inputs, ends, warm=(cache, history), expected_decisions={}
    )
  assert not changes and len(measurements) == 32 and len(steps) == 2

  # Start from the saved prefix, never from the cache advanced by native decode.
  decisions = {}
  for end in ends:
    errors, history, logits, support = joint_decode(
      inputs, "mla_early_index_yarn_wide", end, history, decisions, changes
    )
    assert not changes and not decisions and len(errors) == 27
    steps[f"export.{end}"] = (history, logits, support)
  return steps


def check_eviction_support(stage, end, support):
  heads = 4 if stage.startswith("native.") else 1
  expected = torch.ones(1, heads, 1, end, dtype=torch.bool)
  if end == 2049:
    expected[..., 1437] = False
  if support is None or support.dtype != torch.bool or not torch.equal(support, expected):
    raise a.NumericalConflict(f"{stage}.support: wrong second-layer reads")


def check_visible_slot(original, probe, query, before, after, stressed, visible):
  latent = original["kv_latent_1"].clone()
  latent[..., query, :] *= -8
  torch.testing.assert_close(
    probe, {**original, "kv_latent_1": latent}, rtol=0, atol=0, msg="wrong probe slot"
  )
  if visible:
    if torch.equal(before, stressed):
      raise a.NumericalConflict("visible slot had no response to the latent probe")
  elif not torch.equal(before, after) or not torch.equal(before, stressed):
    raise a.NumericalConflict("masked slot changed logits")


def test_joint_forced_prefix_visibility():
  latent = torch.ones(1, 3, 2, dtype=torch.bfloat16)
  original = {"kv_latent_1": latent}
  logits = torch.ones(1, 1, 128, dtype=torch.bfloat16)
  observed = latent.clone()
  observed[:, 1] *= -8
  probe = {"kv_latent_1": observed}
  changed = logits.clone()
  changed[..., 0] += 0.5
  check = partial(check_visible_slot, original, probe, 1, logits)
  check(logits, changed, True)
  check(changed, changed, True)
  check(logits, logits, False)
  with pytest.raises(a.NumericalConflict, match="visible"):
    check(logits, logits, True)
  with pytest.raises(a.NumericalConflict, match="masked"):
    check(changed, logits, False)
  observed[:, 2] *= -8
  with pytest.raises(AssertionError, match="slot"):
    check(logits, changed, True)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize(
  "query,live,target", [(1437, [6, 8, 10], [6, 7, 8]), (1040, [6, 7, 8], [3, 6, 8])]
)
@torch.no_grad()
def test_joint_forced_prefix(pinned_yarn, query, live, target):
  _, model, weights, grid = released_decoder(pinned_yarn, torch.bfloat16, "parameters", seed=791)
  move_mixture_first(model, weights)
  chunks = []
  baseline = indexed.released_history(
    model, seed=791, observe=partial(observe_warmup, model, chunks, 0)
  )
  ids, pos, mask, _, original = baseline
  terms, _ = warmup_reference(weights, grid, ids, pos, mask)
  assert len(chunks) == 32 and mask.all()
  assert chunks[query // 64]["expert_ids_0"][0, query % 64].tolist() == live
  replacement = terms["expert_ids"][0, query]
  assert replacement.tolist() == target
  forced = forced_prefix(model, chunks, query, replacement)
  for before, after in zip(baseline[:3], forced[:3], strict=True):
    assert torch.equal(before, after)
  changed = forced[-1]
  check_forced_states(original, changed, query)

  name = "indexer_1"
  damaged = changed.copy()
  damaged.pop(name)
  with pytest.raises(ValueError, match=name):
    check_forced_states(original, damaged, query)
  for positions in ([], [query + 1], [query, query + 1]):
    damaged[name] = original[name].clone()
    damaged[name][:, positions] = changed[name][:, query : query + 1]
    with pytest.raises(a.NumericalConflict, match=name):
      check_forced_states(original, damaged, query)

  # Move only the latent and rotary slot. The index key stays on the original
  # path, so an accidental dependency on its score changes the replay.
  hybrid = deepcopy(baseline[-2])
  for name in ("kv_latent_1", "k_rope_1"):
    indexed.read_states(hybrid)[name][..., query, :] = changed[name][..., query, :]
  history = {k: v.clone() for k, v in indexed.read_states(hybrid).items()}
  # The expert substitution can disappear at BF16 storage. Independently
  # stress one latent without changing the index key, rotation or support.
  probe = deepcopy(baseline[-2])
  indexed.read_states(probe)["kv_latent_1"][..., query, :] *= -8
  probe_history = {k: v.clone() for k, v in indexed.read_states(probe).items()}
  inputs = model, weights, ids, grid, pos, mask
  control = eviction_steps(inputs, *baseline[-2:])
  edited = eviction_steps(inputs, *forced[-2:])
  replay = eviction_steps(inputs, hybrid, history)
  stressed = eviction_steps(inputs, probe, probe_history)
  for path in ("native", "export"):
    for end in (2048, 2049):
      stage = f"{path}.{end}"
      before, after = control[stage], edited[stage]
      check_forced_states(before[0], after[0], query)
      visible = end == 2048 or query != 1437
      for states, logits, support in (before, after, replay[stage], stressed[stage]):
        assert states["indexer_1"].size(1) == end
        check_eviction_support(stage, end, support)
        assert bool(support[0, 0, 0, query]) == visible
        assert logits.shape == (1, 1, 128) and logits.isfinite().all()
      expected = {**after[0], "indexer_1": before[0]["indexer_1"]}
      torch.testing.assert_close(replay[stage][0], expected, rtol=0, atol=0)
      torch.testing.assert_close(replay[stage][1], after[1], rtol=0, atol=0)
      check_visible_slot(
        before[0], stressed[stage][0], query, before[1], after[1], stressed[stage][1], visible
      )
      if end == 2049:
        # Preserve the number of selected keys but swap a reader with the evicted key.
        bad = support.clone()
        bad[..., [1040, 1437]] = bad[..., [1437, 1040]]
        for invalid in (None, bad, support[..., :-1]):
          with pytest.raises(ValueError, match=f"{stage}.support"):
            check_eviction_support(stage, end, invalid)


def eviction_controls(model, weights):
  ids, pos, mask = indexed.released_tokens(789)
  attn = weights.model.layers[1].self_attn
  select = a.indexed_selection
  inputs, controls = [], []

  def capture(module, cfg, x, *args, **kwargs):
    if module is attn:
      inputs.append(x.clone())
    return select(module, cfg, x, *args, **kwargs)

  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(a, "indexed_selection", capture)
    for early in (False, True):
      if early:
        move_mixture_first(model, weights)
      result = a.reference(weights, ids, mask, pos, 2048)
      assert len(inputs) == len(controls) + 1
      controls.append({k: result[k] for k in ("indexer_1", "index_scores_1", "visible_1")})

  def replay(query, keys, *, head_input=None):
    project = a.project
    indexer = attn.indexer
    mixer = getattr(indexer, "selector", indexer).weights_proj

    def substitute(layer, x):
      if layer is mixer and head_input is not None:
        return project(layer, head_input[:, -1:])
      return project(layer, keys if layer is indexer.wk else x)

    with pytest.MonkeyPatch.context() as patch:
      patch.setattr(a, "project", substitute)
      compact, scores, visible = select(attn, weights.config, query, pos, mask, start=2048)
    return compact, scores, visible[:, -1:]

  return inputs, controls, replay


def check_eviction_scores(scores, visible, dropped, *, dtype=torch.float64):
  if scores is None or scores.shape != (1, 1, 2049) or scores.dtype != dtype:
    raise ValueError("missing or invalid index scores")
  ordered, columns = scores.sort()
  if not scores.isfinite().all() or ordered[..., 0] == ordered[..., 1]:
    raise a.NumericalConflict("invalid index cutoff")
  expected = torch.arange(2049)[None, None] != dropped
  if (
    columns[..., 0] != dropped or visible.dtype != torch.bool or not torch.equal(visible, expected)
  ):
    raise a.NumericalConflict("wrong physical eviction")


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_eviction_roles(pinned_yarn, monkeypatch):
  _, model, weights, grid = released_decoder(pinned_yarn, torch.bfloat16, "parameters")
  indexed.use_rounded_phases(monkeypatch, grid)
  x, controls, replay = eviction_controls(model, weights)
  # First index is the query source, second the key source. 0 = final MoE, 1 = early.
  banks = {}
  for query in (0, 1):
    for keys in (0, 1):
      compact, scores, visible = replay(x[query], x[keys])
      assert torch.equal(compact, controls[keys]["indexer_1"])
      assert (scores != controls[keys]["index_scores_1"]).sum() == (0 if query == keys else 2049)
      dropped = ((1586, 1423), (1963, 1963))[query][keys]
      check_eviction_scores(scores, visible, dropped)
      if query == keys:
        assert torch.equal(visible, controls[query]["visible_1"])
      banks[query, keys] = scores

  for receiver in (0, 1):
    donor = 1 - receiver
    for columns in ([2048], [1586, 1963], [1586], [1423], [1963], [2048, 1423], [2048, 1586]):
      mixed = x[receiver].clone()
      mixed[:, columns] = x[donor][:, columns]
      expected_keys = controls[receiver]["indexer_1"].clone()
      expected_keys[:, columns] = controls[donor]["indexer_1"][:, columns]
      for query in (receiver, donor):
        compact, scores, visible = replay(x[query], mixed)
        assert torch.equal(compact, expected_keys)
        expected = banks[query, receiver].clone()
        expected[..., columns] = banks[query, donor][..., columns]
        assert torch.equal(scores, expected)
        changed = (scores != banks[query, receiver])[0, 0].nonzero().flatten().tolist()
        assert changed == sorted(columns)
        dropped = 1963 if query else 1586
        if not query and receiver and not {1423, 1586}.intersection(columns):
          dropped = 1423
        check_eviction_scores(scores, visible, dropped)

  with pytest.raises(ValueError, match="scores"):
    check_eviction_scores(None, visible, dropped)
  with pytest.raises(a.NumericalConflict, match="eviction"):
    check_eviction_scores(scores, visible.roll(1, -1), dropped)
  tied = scores.clone()
  tied[..., dropped] = scores.sort().values[..., 1]
  with pytest.raises(a.NumericalConflict, match="cutoff"):
    check_eviction_scores(tied, visible, dropped)


def index_head_terms(weights, grid, source):
  """Recompute the last index query and physical keys without the selector helpers."""
  attn = weights.model.layers[1].self_attn
  indexer = attn.indexer
  mixer = getattr(indexer, "selector", indexer).weights_proj
  cfg = weights.config
  assert cfg.rope_parameters["mscale"] == cfg.rope_parameters["mscale_all_dim"] == 1
  _, pos, _ = indexed.released_tokens(789)
  phase = (pos[0, :, None].float() * grid.float()).double().repeat(1, 2)

  def rotate(x, angle):
    part, rest = x.split((cfg.qk_rope_head_dim, cfg.index_head_dim - cfg.qk_rope_head_dim), -1)
    rotated = part * angle.cos() + yarn.v32.rotate_half(part) * angle.sin()
    return torch.cat((rotated, rest), -1)

  token = source[0, -1]
  latent = attn.q_a_proj(token)
  norm = torch.nn.functional.rms_norm(latent, latent.shape, attn.q_a_layernorm.weight, eps=1e-6)
  query = indexer.wq_b(norm).reshape(cfg.index_n_heads, cfg.index_head_dim)
  keys = indexer.k_norm(indexer.wk(source[0]))
  return rotate(query, phase[-1]), mixer(token), rotate(keys, phase)


def compare_head_scores(scores, query, coefficients, keys):
  heads, width = query.shape
  if coefficients is None or coefficients.shape != (heads,) or coefficients.dtype != torch.float64:
    raise ValueError("invalid index head weights")
  # Accumulate unscaled head contributions by column before applying the two gains.
  direct = (keys @ query.T).clamp_min(0) @ coefficients / math.sqrt(heads * width)
  if not torch.allclose(direct, scores[0, 0], rtol=0, atol=torch.finfo(torch.float64).eps):
    raise a.NumericalConflict("inconsistent index head scores")


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_eviction_heads(pinned_yarn, monkeypatch):
  _, model, weights, grid = released_decoder(pinned_yarn, torch.bfloat16, "parameters")
  indexed.use_rounded_phases(monkeypatch, grid)
  x, controls, replay = eviction_controls(model, weights)
  # Query projection, head weights, key bank. Index 0 is final MoE and 1 is early.
  evicted = {
    (0, 0): (1586, 1423),
    (0, 1): (1586, 1423),
    (1, 0): (1586, 1586),
    (1, 1): (1963, 1963),
  }
  terms = [index_head_terms(weights, grid, source) for source in x]
  for q in (0, 1):
    for w in (0, 1):
      for k in (0, 1):
        keys, scores, visible = replay(x[q], x[k], head_input=x[w])
        assert torch.equal(keys, controls[k]["indexer_1"])
        if q != w:
          assert (scores != controls[k]["index_scores_1"]).all()
        dropped = evicted[q, w][k]
        check_eviction_scores(scores, visible, dropped)
        compare_head_scores(scores, terms[q][0], terms[w][1], terms[k][2])

  # A single corrupted non-contender still passes the selection check.
  damaged = scores.clone()
  damaged[..., -1] += 1e-6
  check_eviction_scores(damaged, visible, dropped)
  query, coefficients, compact = terms[1]
  with pytest.raises(a.NumericalConflict, match="head scores"):
    compare_head_scores(damaged, query, coefficients, compact)
  for invalid in (None, coefficients[:-1], coefficients.roll(1), coefficients.float()):
    with pytest.raises(ValueError, match="head"):
      compare_head_scores(scores, query, invalid, compact)


class LiveIndex(TorchFunctionMode):
  """Observe the last V3.2 query at the projection and FP32 scoring boundaries."""

  def __init__(self, model, replacement=None):
    super().__init__()
    index = model.model.layers[1].self_attn.indexer
    self.index = index
    self.grid = model.model.rotary_emb.inv_freq
    self.layers = {
      "q": index.wq_b,
      "w": getattr(index, "selector", index).weights_proj,
      "k": index.wk,
    }
    self.replacement = replacement or {}
    self.original = {}
    self.inputs = {}
    self.dots = []
    self.reductions = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    aten = torch.ops.aten
    if func in (torch.nn.functional.linear, aten.linear.default) and not a.is_fake(args[0]):
      for role, layer in self.layers.items():
        # Export assigns a copy of the state dict. Bind only the second indexer.
        if args[1] is layer.weight or (
          func is aten.linear.default
          and len(self.reductions) == 1
          and args[1].dtype == layer.weight.dtype
          and torch.equal(args[1], layer.weight)
        ):
          assert role not in self.inputs
          self.original[role] = args[0].clone()
          args = (self.replacement.get(role, args[0]), *args[1:])
          self.inputs[role] = args[0].clone()
    if func in (torch.einsum, aten.einsum.default) and args[0] == "bqhd,bkd->bqhk":
      q, keys = args[1:] if func is torch.einsum else args[1]
      if not a.is_fake(q):
        self.dots.append((q.clone(), keys.clone()))
    if func in (torch.matmul, aten.matmul.default) and not a.is_fake(args[0]):
      left, right = args
      if left.shape == (1, 1, 64, 128):
        self.dots.append((left.clone(), right.squeeze(1).transpose(-1, -2).clone()))
      if left.shape == (1, 1, 1, 64):
        self.reductions.append((left.clone(), right.clone()))
    return func(*args, **(kwargs or {}))

  def check(self, scores, keys):
    if self.inputs.keys() != self.layers.keys() or len(self.dots) != 2 or len(self.reductions) != 2:
      raise ValueError("missing or repeated index operands")
    query, read = self.dots[1]
    coeff, terms = self.reductions[1]
    for operand in (query, read, coeff, terms, scores):
      if operand.dtype != torch.float32 or not operand.isfinite().all():
        raise a.NumericalConflict("invalid FP32 index operand")
    # Both prefixes end at position 163839 with unit YaRN amplitude and half-split RoPE.
    angle = (self.grid * 163839).repeat(2)

    def rotate(t):
      x, rest = t.chunk(2, -1)
      lo, hi = x.chunk(2, -1)
      rotated = x * angle.cos().to(x) + torch.cat((-hi, lo), -1) * angle.sin().to(x)
      return torch.cat((rotated, rest), -1).float()

    projected = {role: layer(self.inputs[role]) for role, layer in self.layers.items()}
    if not torch.equal(query, rotate(projected["q"].view(1, 1, 64, 128))):
      raise a.NumericalConflict("index query")
    if not torch.equal(coeff, projected["w"].float().unsqueeze(2) / 8):
      raise a.NumericalConflict("index coefficients")
    current = rotate(self.index.k_norm(projected["k"]))
    if not torch.equal(read[:, -1:], current) or not torch.equal(read, keys.float()):
      raise a.NumericalConflict("index key read")

    # Bound each FP32 reduction locally. Cancellation makes a relative test on the sum unsafe.
    def compare(name, actual, reference, magnitude, n):
      u = torch.finfo(torch.float32).eps / 2
      bound = magnitude * (n * u / (1 - n * u))
      if (
        actual.shape != reference.shape or not ((actual.double() - reference).abs() <= bound).all()
      ):
        raise a.NumericalConflict(f"index {name}")

    q, k = query[0, 0].double(), read[0].double()
    expected = (k @ q.T).T.clamp_min(0) / math.sqrt(128)
    magnitude = (k.abs() @ q.abs().T).T / math.sqrt(128)
    # 128 products accumulated, then a rounded scale and a multiplication.
    compare("head terms", terms, expected[None, None], magnitude, 130)
    products = terms.double() * coeff.double().transpose(-1, -2)
    compare("reduction", scores, products.sum(2), products.abs().sum(2), 64)


class ContextCase(NamedTuple):
  model_seed: int
  token_seed: int
  dropped: tuple[int, int]
  groups: tuple[int, int]
  experts: tuple[int, int, int]


ORIGINAL_PREFIX = ContextCase(789, 789, (1712, 1963), (1, 2), (4, 5, 8))
TOKEN_PREFIX = ContextCase(789, 791, (783, 372), (1, 3), (3, 4, 9))
EXPERT_PREFIX = ContextCase(791, 791, (33, 1437), (1, 2), (3, 6, 8))


def append_boundary(model, request):
  ids, pos, mask, cache, history = request
  result = model(
    ids[:, 2047:2048],
    cache=cache,
    attention_mask=mask[:, :2048],
    position_ids=pos[:, 2047:2048],
    use_cache=True,
  )
  cache.check_chunk("prefix.2048", history, indexed.read_states(cache), 1, 2)
  assert (
    result.cache is cache and result.logits.shape == (1, 1, 128) and result.logits.isfinite().all()
  )
  return cache, result.logits


def live_index_prefix(model, *, seed=789):
  cache, _ = append_boundary(model, indexed.released_history(model, seed=seed))
  return cache


class IndexRun(NamedTuple):
  trace: LiveIndex
  scores: torch.Tensor
  states: dict[str, torch.Tensor]
  columns: torch.Tensor
  support: torch.Tensor
  logits: torch.Tensor
  route: dict[str, torch.Tensor]


def live_index_step(model, cache, replacement=None, *, case=ORIGINAL_PREFIX):
  ids, pos, mask = indexed.released_tokens(case.token_seed)
  history = indexed.read_states(cache)
  work = deepcopy(cache)
  with indexed.observe_index(model) as (scores, columns), LiveIndex(model, replacement) as trace:
    out = model(
      ids[:, -1:],
      cache=work,
      attention_mask=mask,
      position_ids=pos[:, -1:],
      use_cache=True,
      output_attentions=True,
    )
  states = indexed.read_states(work)
  work.check_chunk("native.2049", history, states, 1, 2)
  assert out.cache is work and len(scores) == len(columns) == len(out.attentions) == 2
  return IndexRun(trace, scores[1], states, columns[1], out.attentions[1] > 0, out.logits, {})


def read_export_index(model, cache, replacement, case):
  ids, pos, mask = indexed.released_tokens(case.token_seed)
  history = indexed.read_states(cache)
  with LiveIndex(model, replacement) as trace:
    attention, results = indexed.replay_indexed(
      "mla_early_index_yarn_wide",
      model,
      "export.2049",
      ids[:, -1:],
      pos[:, -1:],
      mask,
      trace.grid,
      history,
    )
  assert (
    len(attention.calls)
    == len(attention.keys)
    == len(attention.scores)
    == len(attention.ranks)
    == 2
  )
  attention.check_cache("export.2049", history, results)
  states = {name: results[f"present_{name}"] for name in history}
  for i, read in enumerate(attention.keys):
    name = f"indexer_{i}"
    torch.testing.assert_close(states[name][:, :-1], history[name], rtol=0, atol=0)
    torch.testing.assert_close(read, states[name].float(), rtol=0, atol=0)
  assert attention.mixture is not None and attention.mixture.layer == 0
  columns = attention.physical_columns("export.2049", 1, mask, budget=2048)
  support = attention.calls[1][0][3]
  assert support.shape == (1, 1, 1, 2049)
  run = IndexRun(
    trace,
    attention.scores[1],
    states,
    columns,
    support.expand(-1, 4, -1, -1),
    results["logits"],
    {},
  )
  return run, attention.mixture, mask


def check_export_route(model, case, run, mixture, mask):
  expected = {"expert_ids_0": torch.tensor([[case.experts]]), "logits": run.logits}
  route = mixture.dispatch("export.2049", model.model.layers[0].mlp, expected, mask, model.dtype)
  check_context_route(route, case)
  return run._replace(route=route)


def export_index_step(model, cache, replacement=None, *, case=ORIGINAL_PREFIX):
  return check_export_route(model, case, *read_export_index(model, cache, replacement, case))


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_joint_live_heads(pinned_yarn, dtype):
  _, model, _, _ = released_decoder(pinned_yarn, dtype, "parameters")
  cache = live_index_prefix(model)
  trace, scores, states, columns, support, *_ = live_index_step(model, cache)
  keys = states["indexer_1"]
  trace.check(scores, keys)
  assert scores.argmin() == 1586 and scores[..., -1] > scores.min()
  assert support[..., -1].all() and (columns == 2048).any()
  damaged = scores.clone()
  damaged[..., -1] += 1e-4
  assert torch.equal(
    scores.topk(2048).indices.sort().values, damaged.topk(2048).indices.sort().values
  )
  with pytest.raises(a.NumericalConflict, match="reduction"):
    trace.check(damaged, keys)
  with pytest.raises(a.NumericalConflict, match="key read"):
    trace.check(scores, keys.roll(1, 1))
  coefficients, heads = trace.reductions.pop()
  with pytest.raises(ValueError, match="missing"):
    trace.check(scores, keys)
  trace.reductions.append((coefficients.roll(1, -1), heads))
  with pytest.raises(a.NumericalConflict, match="coefficients"):
    trace.check(scores, keys)
  trace.reductions[-1] = (coefficients, heads)
  heads[..., 0, -1] += 1e-3
  with pytest.raises(a.NumericalConflict, match="head terms"):
    trace.check(scores, keys)


def check_live_eviction(run: IndexRun, dropped: int):
  trace, scores, states, columns, support, *_ = run
  trace.check(scores, states["indexer_1"])
  visible = torch.arange(2049)[None, None] != dropped
  if support.dtype != torch.bool or not torch.equal(
    support, visible[:, None].expand(-1, 4, -1, -1)
  ):
    raise a.NumericalConflict("live support")
  check_eviction_scores(scores, support[:, 0], dropped, dtype=torch.float32)
  indexed.check_columns("live", columns, visible, 2048)


def live_index_pair(pinned, dtype):
  _, final, weights, _ = released_decoder(pinned, dtype, "parameters")
  early = deepcopy(final)
  move_mixture_first(early, weights)
  pair = []
  for model, dropped in ((final, 1586), (early, 1963)):
    cache = live_index_prefix(model)
    run = live_index_step(model, cache)
    check_live_eviction(run, dropped)
    pair.append((model, cache, run))
  return pair


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_joint_live_projections(pinned_yarn, dtype):
  final, early = live_index_pair(pinned_yarn, dtype)
  for receiver, donor, evictions in (
    (final, early, (1586, 1586, 1586, 1963)),
    (early, final, (1963, 1423, 1586, 1423)),
  ):
    model, cache, baseline = receiver
    other = donor[2]
    original = baseline.trace.inputs
    for roles, dropped in zip(("", "q", "w", "qw"), evictions, strict=True):
      replacement = {name: other.trace.inputs[name] for name in roles}
      unchanged_key = None
      for current in (False, True):
        if current:
          replacement["k"] = other.trace.inputs["k"]
        run = live_index_step(model, cache, replacement)
        check_live_eviction(run, dropped)
        trace, scores, states, *_ = run
        for name, value in original.items():
          assert torch.equal(trace.original[name], value)
          assert torch.equal(trace.inputs[name], replacement.get(name, value))
          assert torch.equal(trace.inputs[name], value) == (name not in replacement)
        for name, before in baseline.states.items():
          expected = before.clone()
          if name == "indexer_1" and current:
            expected[:, -1] = other.states[name][:, -1]
          torch.testing.assert_close(states[name], expected, rtol=0, atol=0)
        if not current:
          assert (scores != baseline.scores).sum() == (2049 if roles else 0)
          unchanged_key = scores
        else:
          assert unchanged_key is not None
          assert (scores != unchanged_key).nonzero().tolist() == [[0, 0, 2048]]
  run = early[2]
  with pytest.raises(a.NumericalConflict, match="support"):
    check_live_eviction(run._replace(support=run.support.roll(1, -1)), 1963)
  with pytest.raises(a.NumericalConflict, match="columns"):
    check_live_eviction(run._replace(columns=run.columns * 0), 1963)


def check_past_key(baseline: IndexRun, run: IndexRun, source, slot: int):
  trace, scores, states, *_ = run
  if (scores != baseline.scores).nonzero().tolist() != [[0, 0, slot]]:
    raise a.NumericalConflict("wrong score slots")
  for name, value in baseline.trace.inputs.items():
    assert torch.equal(trace.inputs[name], value)
  if states.keys() != baseline.states.keys() or len(states) != 6:
    raise ValueError("missing cache state")
  for name, before in baseline.states.items():
    expected = before
    if name == "indexer_1":
      assert not torch.equal(before[:, slot], source[:, slot])
      expected = before.clone()
      expected[:, slot] = source[:, slot]
    if states[name].dtype != before.dtype or not torch.equal(states[name], expected):
      raise a.NumericalConflict(f"{name}: unexpected past-key edit")


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("export", [False, True], ids=["native", "export"])
@torch.no_grad()
def test_joint_live_past_key(pinned_yarn, dtype, export):
  step = export_index_step if export else live_index_step
  final, early = live_index_pair(pinned_yarn, dtype)
  model, cache, native = early
  control = step(model, cache)
  check_live_eviction(control, 1963)
  differences = {
    k: (v != native.trace.inputs[k]).sum().item() for k, v in control.trace.inputs.items()
  }
  if export and dtype == torch.float16:
    assert differences == {"q": 9, "k": 7, "w": 7}
  else:
    assert not any(differences.values())
  source = indexed.read_states(final[1])["indexer_1"]
  for roles, evictions in (("q", (1586, 1423, 1423)), ("qw", (1586, 1586, 1423))):
    replacement = {name: final[2].trace.inputs[name] for name in roles}
    baseline = step(model, cache, replacement)
    original_logits = baseline.logits
    check_live_eviction(baseline, 1423)
    for name, value in control.trace.inputs.items():
      assert torch.equal(baseline.trace.original[name], value)
      assert torch.equal(baseline.trace.inputs[name], replacement.get(name, value))
    for name, before in control.states.items():
      torch.testing.assert_close(baseline.states[name], before, rtol=0, atol=0)
    for slot, dropped in zip((1423, 1586, 1963), evictions, strict=True):
      edited = deepcopy(cache)
      edited.layers[1].compressed_states["indexer"][:, slot] = source[:, slot]
      run = step(model, edited, replacement)
      logits = run.logits
      check_past_key(baseline, run, source, slot)
      check_live_eviction(run, dropped)
      assert logits.shape == original_logits.shape == (1, 1, 128)
      assert logits.dtype == original_logits.dtype
      assert logits.isfinite().all() and original_logits.isfinite().all()
      assert torch.equal(logits, original_logits) == (dropped == 1423)
      with pytest.raises(a.NumericalConflict, match="score slots"):
        check_past_key(baseline, baseline, source, slot)
      corrupted = run.scores.clone()
      corrupted[..., -1] += 1e-4
      with pytest.raises(a.NumericalConflict, match="score slots"):
        check_past_key(baseline, run._replace(scores=corrupted), source, slot)
      with pytest.raises(ValueError, match="missing cache state"):
        check_past_key(baseline, run._replace(states={}), source, slot)
      for name, state in run.states.items():
        broken = run.states.copy()
        broken[name] = state.clone()
        broken[name][..., -1, 0] += 1
        with pytest.raises(a.NumericalConflict, match=name):
          check_past_key(baseline, run._replace(states=broken), source, slot)


def context_prefix(pinned, dtype, case=ORIGINAL_PREFIX):
  _, model, weights, _ = released_decoder(pinned, dtype, "parameters", seed=case.model_seed)
  move_mixture_first(model, weights)
  return model, live_index_prefix(model, seed=case.token_seed)


class LiveContexts(TorchFunctionMode):
  """Follow each V3.2 query projection through attention to its output linear."""

  def __init__(self, swap):
    super().__init__()
    self.calls = []
    self.swap = swap

  def __torch_function__(self, func, types, args=(), kwargs=None):
    options = kwargs or {}
    out = func(*args, **options)
    if not args or not isinstance(args[0], torch.Tensor) or a.is_fake(args[0]):
      return out
    x = args[0]
    aten = torch.ops.aten
    if func in (torch.nn.functional.linear, aten.linear.default):
      if args[1].shape == (768, 20):
        self.calls.append({"residual": x.clone(), "query_weight": args[1]})
      elif args[1].shape == (48, 512):
        self.record(projected=x, output_weight=args[1])
    elif func is aten.scaled_dot_product_attention.default:
      assert len(args) == 4 and options.keys() == {"scale"}
      self.record(query=x, key=args[1], value=args[2], mask=args[3], **options)
      return self.context(out)
    elif func is torch.matmul and x.shape == (1, 4, 1, 192):
      self.record(query=x, key=args[1].transpose(-1, -2), dots=out)
    elif x.shape == (1, 4, 1, 2049):
      if func is torch.Tensor.mul:
        self.record(scale=args[1])
      elif func is torch.Tensor.add:
        self.record(mask=args[1])
      elif func is torch.nn.functional.softmax:
        assert options["dim"] == -1 and options["dtype"] == torch.float32
        self.record(scores=x, softmax=out)
      elif func is torch.matmul:
        self.record(probabilities=x, value=args[1])
        return self.context(out)
    return out

  def context(self, out):
    self.record(context=out)
    donor = self.swap.get(len(self.calls) - 1)
    if donor is None:
      return out
    assert donor.shape == out.shape and donor.dtype == out.dtype
    return donor.clone()

  def record(self, **terms):
    if not self.calls or self.calls[-1].keys() & terms.keys():
      raise ValueError("missing or repeated attention read")
    self.calls[-1].update(
      {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in terms.items()}
    )


def check_context_route(route, case):
  for role, target in (("group_ids_0", case.groups), ("expert_ids_0", case.experts)):
    if role not in route:
      raise ValueError(f"missing {role}")
    if route[role].dtype != torch.long or route[role].tolist() != [[list(target)]]:
      raise a.NumericalConflict(f"wrong {role}")


def check_decode_logits(model, token, route, calls, logits):
  # Replay the two residual paths from the contexts actually consumed.
  if "moe_0" not in route:
    raise ValueError("missing moe_0")
  first, last = model.model.layers
  left, right = calls
  x = model.model.embed_tokens(token) + first.self_attn.o_proj(left["projected"])
  x = x + route["moe_0"]
  x = x + last.self_attn.o_proj(right["projected"])
  x = x + last.mlp(last.post_attention_layernorm(x))
  expected = model.lm_head(model.model.norm(x))
  if logits.dtype != expected.dtype or not torch.equal(logits, expected):
    raise a.NumericalConflict("decode logits disagree with residual replay")


def context_step(model, cache, step, swap=None, *, case=ORIGINAL_PREFIX):
  ids, _, mask = indexed.released_tokens(case.token_seed)
  with LiveContexts(swap or {}) as trace:
    if step is live_index_step:
      with native_route(
        "native.2049", model.model.layers[0].mlp, ids[:, -1:], mask[:, -1:].bool(), layer=0
      ) as route:
        run = step(model, cache, case=case)
      check_context_route(route, case)
      run = run._replace(route=route)
    else:
      run = step(model, cache, case=case)
  check_decode_logits(model, ids[:, -1:], run.route, trace.calls, run.logits)
  return run, trace.calls


def check_context_reads(model, run, step, calls, swap=None, *, case=ORIGINAL_PREFIX):
  if len(calls) != 2:
    raise ValueError("missing or repeated attention layer")
  gain = 1 + 0.1 * math.log(40)
  angle = model.model.rotary_emb.inv_freq * 163839
  for i, (call, dropped) in enumerate(zip(calls, case.dropped, strict=True)):
    attn = model.model.layers[i].self_attn
    fields = {
      "query_weight",
      "output_weight",
      "residual",
      "query",
      "key",
      "value",
      "mask",
      "scale",
      "context",
      "projected",
    }
    if step is live_index_step:
      fields.add("probabilities")
    for name in sorted(fields):
      if call.get(name) is None:
        raise ValueError(f"layer {i}: missing {name}")

    def exact(name, target, call=call, i=i):
      actual = call[name]
      if actual.dtype != target.dtype or not torch.equal(actual, target):
        raise a.NumericalConflict(f"layer {i}: wrong {name}")

    exact("query_weight", attn.q_b_proj.weight)
    exact("output_weight", attn.o_proj.weight)
    q = attn.q_b_proj(call["residual"]).view(1, 4, 1, 192)
    lo, hi = q[..., 128::2], q[..., 129::2]
    c, s = angle.cos().to(q), angle.sin().to(q)
    # V3.2 reads adjacent pairs but emits the real half before the imaginary half.
    rotated = torch.cat((lo * c - hi * s, hi * c + lo * s), -1)
    exact("query", torch.cat((q[..., :128], rotated), -1))
    kv = attn.kv_b_proj(run.states[f"kv_latent_{i}"]).view(1, 2049, 4, 256).transpose(1, 2)
    rope = run.states[f"k_rope_{i}"].expand(-1, 4, -1, -1)
    exact("key", torch.cat((kv[..., :128], rope), -1))
    exact("value", kv[..., 128:])
    if call["scale"] != 192**-0.5 * gain * gain:
      raise a.NumericalConflict(f"layer {i}: wrong scale")
    visible = torch.arange(2049).view(1, 1, 1, -1) != dropped
    if step is live_index_step:
      exact(
        "mask",
        torch.zeros_like(visible, dtype=q.dtype).masked_fill(~visible, torch.finfo(q.dtype).min),
      )
      p = call["probabilities"]
      if (
        p.dtype != q.dtype
        or not p.isfinite().all()
        or (p < 0).any()
        or not torch.equal(p > 0, visible.expand(-1, 4, -1, -1))
      ):
        raise a.NumericalConflict(f"layer {i}: wrong probability support")
    else:
      exact("mask", visible)
    context = call["context"]
    if context.dtype != q.dtype or context.shape != (1, 4, 1, 128) or not context.isfinite().all():
      raise a.NumericalConflict(f"layer {i}: invalid context")
    consumed = (swap or {}).get(i, context)
    exact("projected", consumed.transpose(1, 2).flatten(2))


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_joint_context_reads(pinned_yarn, dtype):
  model, cache = context_prefix(pinned_yarn, dtype)
  for step in (live_index_step, export_index_step):
    run, calls = context_step(model, cache, step)
    check_live_eviction(run, 1963)
    check = partial(check_context_reads, model, run, step)
    check(calls)
    with pytest.raises(ValueError, match="missing or repeated"):
      check(calls[:1])
    with pytest.raises(ValueError, match="missing or repeated"):
      check(calls + calls[:1])
    with pytest.raises(a.NumericalConflict, match="layer 0"):
      check(calls[::-1])
    for i, call in enumerate(calls):
      for role in ("query", "key", "value", "mask", "projected", "context"):
        altered = call.copy()
        value = altered.pop(role)
        broken = calls.copy()
        broken[i] = altered
        with pytest.raises(ValueError, match=f"layer {i}.*{role}"):
          check(broken)
        altered[role] = value.clone()
        if role == "mask":
          altered[role] = value.roll(1, -1)
        else:
          altered[role][..., 0, 0, 0] += 1
        with pytest.raises(a.NumericalConflict, match=f"layer {i}"):
          check(broken)
      broken = calls.copy()
      broken[i] = {**call, "scale": 192**-0.5}
      with pytest.raises(a.NumericalConflict, match=f"layer {i}.*scale"):
        check(broken)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_joint_context_swaps(pinned_yarn, dtype):
  model, cache = context_prefix(pinned_yarn, dtype)
  steps = (live_index_step, export_index_step)
  controls = [context_step(model, cache, step) for step in steps]
  half = dtype == torch.float16
  for i, step in enumerate(steps):
    base, original = controls[i]
    check_context_reads(model, base, step, original)
    check_live_eviction(base, 1963)
    donor, source = controls[1 - i]
    assert (original[0]["context"] != source[0]["context"]).sum() == 77
    assert not torch.equal(original[1]["context"], source[1]["context"])
    assert not torch.equal(base.logits, donor.logits)
    if half:
      check_forced_states(base.states, donor.states, 2048)
      for name, count in (("kv_latent_1", 5), ("k_rope_1", 29), ("indexer_1", 51)):
        assert (base.states[name] != donor.states[name]).sum() == count
    else:
      for name, state in base.states.items():
        torch.testing.assert_close(state, donor.states[name], rtol=0, atol=0)
    assert (base.scores != donor.scores).sum() == (2049 if half else 0)
    for layers in ((0,), (1,), (0, 1)):
      swap = {layer: source[layer]["context"] for layer in layers}
      run, calls = context_step(model, cache, step, swap)
      check_context_reads(model, run, step, calls, swap)
      check_live_eviction(run, 1963)
      expected = donor if 0 in layers else base
      assert torch.equal(calls[0]["context"], original[0]["context"])
      if 0 not in layers or not half:
        assert torch.equal(calls[1]["context"], original[1]["context"])
      for name in ("query", "key", "value"):
        assert torch.equal(calls[1][name], (source if 0 in layers else original)[1][name])
      for name, value in expected.trace.inputs.items():
        assert torch.equal(run.trace.inputs[name], value)
      assert run.states.keys() == expected.states.keys() and len(run.states) == 6
      for name, state in expected.states.items():
        torch.testing.assert_close(run.states[name], state, rtol=0, atol=0)
      torch.testing.assert_close(run.scores, expected.scores, rtol=0, atol=0)
      assert torch.equal(run.support, donor.support)
      assert run.logits.shape == donor.logits.shape == (1, 1, 128)
      assert run.logits.dtype == donor.logits.dtype
      assert run.logits.isfinite().all() and donor.logits.isfinite().all()
      # context_step replays all 128 logits from the inputs actually consumed.
      # A single FP16 swap reaches neither endpoint. In BF16 only layer 1
      # changes the result, and a joint swap always reproduces the donor.
      assert torch.equal(run.logits, donor.logits) == (1 in layers and (0 in layers or not half))
      assert torch.equal(run.logits, base.logits) == (not half and layers == (0,))
      assert run.logits.argmax() == base.logits.argmax() == donor.logits.argmax() == 66
      wrong = swap.copy()
      wrong[layers[0]] = source[1 - layers[0]]["context"]
      with pytest.raises(a.NumericalConflict, match="projected"):
        check_context_reads(model, run, step, calls, wrong)


def normalized_scores(scores, dropped):
  scores = scores.double().clone()
  scores[..., dropped] = -torch.inf
  weights = (scores - scores.amax(-1, keepdim=True)).exp()
  return weights / weights.sum(-1, keepdim=True)


def local_attention(call, layer, *, case=ORIGINAL_PREFIX):
  """Condition the reference on this call's rounded inputs, including the cached prefix."""
  dots = (call["query"].double() * call["key"].double()).sum(-1).unsqueeze(-2)
  gain = 1 + 0.1 * math.log(40)
  probability = normalized_scores(dots * (gain**2 / math.sqrt(192)), case.dropped[layer])
  return dots, probability @ call["value"].double()


def four_lane_dot(p, v):
  """One fixed FP32 reduction independent of matrix layout and BLAS dispatch."""
  terms = p.float() * v.float()
  lanes = terms.new_zeros(4)
  for group in torch.nn.functional.pad(terms, (0, -terms.numel() % 4)).view(-1, 4):
    lanes += group
  return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])


def check_context_rounding(role, reference, observed, *, operands=None):
  rounded = reference.to(observed.dtype)
  if torch.equal(observed, rounded):
    return
  if observed.dtype != torch.float16 or not torch.equal(
    torch.nextafter(rounded, observed), observed
  ):
    raise a.NumericalConflict(f"{role} beyond adjacent FP16 value")
  # Retain the head comparison's bound of 0.0002 FP16 steps from a midpoint.
  changed = rounded != observed
  left, right = rounded[changed].double(), observed[changed].double()
  offset = (reference[changed] - (left + right) / 2) / (left - right)
  near = offset.abs() < 0.0002
  if operands is None:
    if near.all():
      return
    raise a.NumericalConflict(f"{role} outside midpoint bound")
  p, v = operands
  if not torch.equal(p @ v.double(), reference):
    raise a.NumericalConflict(f"{role} stale midpoint reference")
  if near.all():
    return
  # A different coordinate can need an FP32 witness even in the same head.
  product = p.float() @ v.float()
  radius = torch.finfo(torch.float32).eps * (p @ v.double().abs())
  distance = (reference[changed] - (left + right) / 2).abs()
  within = distance <= radius[changed]

  def explains(dot, index):
    error = (dot.double() - reference[index]).abs()
    return (dot.half() == observed[index]) & (error <= radius[index])

  witnessed = within & explains(product[changed], changed)
  failed = ~near & ~witnessed
  if not failed.any():
    return
  # Both callers already require exact native replay. A second order can
  # explain cancellation, but cannot establish the kernel's internal order.
  indices = changed.nonzero()
  for first in failed.nonzero().flatten().tolist():
    index = tuple(indices[first].tolist())
    if p.ndim != v.ndim or p.ndim < 2 or v.dtype != torch.float16:
      break
    if not within[first]:
      break
    alternate = four_lane_dot(p[index[:-1]], v[index[:-2] + (slice(None), index[-1])])
    if not explains(alternate, index):
      break
  else:
    return
  detail = (
    f"{role} outside midpoint bound index={index} fp64={reference[index].item()} "
    f"fp32={product[index].item()} observed={observed[index].item()} "
    f"distance={distance[first].item()} radius={radius[index].item()}"
  )
  if p.ndim == v.ndim and p.ndim >= 2:
    # Tensor repr elides most of a 2,049-term dot on the hosted worker.
    for label, vector in (("p", p[index[:-1]]), ("v", v[index[:-2] + (slice(None), index[-1])])):
      raw = bytes(vector.contiguous().view(torch.uint8).tolist())
      detail += f" {label}_dtype={vector.dtype} {label}_hex={raw.hex()}"
  raise a.NumericalConflict(detail)


@pytest.mark.parametrize(
  "role,observed,product",
  [
    ("sdpa", -7.75456428527832e-05, -7.757509592920542e-05),
    ("eager", 0.00168609619140625, 0.0016865729121491313),
  ],
)
def test_joint_context_hosted(role, observed, product):
  from pathlib import Path

  import numpy as np

  # The two synthetic coordinates from T1168. SDPA p is the mathematical reference.
  path = Path(__file__).parent / "fixtures/v32-context-53289327928.npz"
  with np.load(path, allow_pickle=False) as data:
    p = torch.from_numpy(data[role + "_p"]).view(1, 1, 1, 2049)
    v = torch.from_numpy(data[role + "_v"]).view(1, 1, 2049, 1)
  reference = p @ v.double()
  actual = torch.full_like(reference, observed, dtype=torch.float16)
  assert not torch.equal(reference.half(), actual)
  check = partial(check_context_rounding, role, reference, actual)
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    check()
  with pytest.raises(a.NumericalConflict, match="stale"):
    check(operands=(p, v.roll(1, 2)))
  wrong = torch.nextafter(actual, torch.full_like(actual, -math.inf if observed > 0 else math.inf))
  with pytest.raises(a.NumericalConflict, match="adjacent"):
    check_context_rounding(role, reference, wrong, operands=(p, v))
  check(operands=(p, v))
  assert four_lane_dot(p.flatten(), v.flatten()).item() == product


def test_joint_context_product_outside_radius():
  p = torch.full((1, 32), 1 / 32, dtype=torch.float64)
  v = torch.zeros((32, 1), dtype=torch.float16)
  v[0], v[1], v[4::4] = 32, 2**-6, 2**-20
  # Lane zero loses seven increments. The midpoint is too far from the exact product.
  reference = p @ v.double()
  assert reference.item() == 1 + 2**-11 + 7 * 2**-25
  assert four_lane_dot(p.flatten(), v.flatten()).item() == 1 + 2**-11
  low = torch.ones_like(reference, dtype=torch.float16)
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    check_context_rounding("context", reference, low, operands=(p, v))

  # The midpoint can be close even though the FP32 result overshoots it.
  v[0], v[1], v[2], v[3], v[4::4] = 128, -96, 2**-6, -6 * 2**-17, 2**-17
  reference = p @ v.double()
  radius = torch.finfo(torch.float32).eps * (p @ v.double().abs())
  replay = four_lane_dot(p.flatten(), v.flatten())
  assert replay.half() == low
  assert abs(reference - (1 + 2**-11)) < radius < abs(reference - replay)
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    check_context_rounding("context", reference, low, operands=(p, v))


def test_joint_context_midpoint():
  high = torch.tensor([1 + 2**-10], dtype=torch.float16)
  low = torch.ones_like(high)
  midpoint = (high.double() + low.double()) / 2
  reference = midpoint + 2**-23
  check_context_rounding("context", reference, low)
  check_context_rounding("context", reference, high)
  with pytest.raises(a.NumericalConflict, match="context"):
    check_context_rounding("context", reference + 2**-23, low)
  with pytest.raises(a.NumericalConflict, match="context"):
    check_context_rounding("context", reference, low - 2**-11)
  with pytest.raises(a.NumericalConflict, match="context"):
    check_context_rounding("context", reference, (high + 2**-7).bfloat16())
  p = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    check_context_rounding("context", reference + 2**-23, low, operands=(p, low.repeat(2)))
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    v = torch.tensor([4.0, -2.0 + 2**-9 + 2**-21])
    check_context_rounding("context", p @ v.double(), low, operands=(p, v))


def test_joint_context_witness():
  p = torch.full((1, 4), 0.25, dtype=torch.float64)
  values = torch.tensor([[64.0], [2**-20], [2**-9], [-60.0]], dtype=torch.float16)
  target = p @ values.double()
  assert target.item() == 1 + 2**-11 + 2**-22
  # The first pair loses 2^-22 in FP32. The final midpoint rounds to even.
  terms = p.float().T * values.float()
  low = ((terms[0] + terms[1]) + (terms[2] + terms[3])).half().view_as(target)
  assert low.item() == 1 and target.half().item() == 1 + 2**-10
  check = partial(check_context_rounding, "context", target, low)
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    check()
  check(operands=(p, values))
  damaged = values.clone()
  damaged[1] = 0
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    check(operands=(p, damaged))


def test_joint_context_mixed_witnesses():
  p = torch.full((1, 1, 1, 4), 0.25, dtype=torch.float64)
  values = torch.tensor(
    [[64.0, 4.0], [2**-20, 2**-21], [2**-9, 2**-9], [-60.0, 0.0]], dtype=torch.float16
  ).view(1, 1, 4, 2)
  reference = p @ values.double()
  observed = torch.ones_like(reference, dtype=torch.float16)
  # Only channel 0 needs the FP32 witness. Channel 1 passes the tight midpoint test.
  assert reference.flatten().tolist() == [1 + 2**-11 + 2**-22, 1 + 2**-11 + 2**-23]
  assert (p.float() @ values.float()).half().flatten().tolist() == [1, 1 + 2**-10]
  check_context_rounding("context", reference, observed, operands=(p, values))
  values[0, 0, 1, 1] *= 2
  with pytest.raises(a.NumericalConflict, match="midpoint"):
    check_context_rounding("context", reference, observed, operands=(p, values))
  with pytest.raises(a.NumericalConflict, match="midpoint") as exc:
    check_context_rounding("context", p @ values.double(), observed, operands=(p, values))
  message = str(exc.value)
  assert "index=(0, 0, 0, 1)" in message
  assert "fp32=1.000488519668579" in message and "fp64=1.000488519668579" in message
  for label, expected in (("p", p.flatten()), ("v", values[0, 0, :, 1])):
    data = bytearray.fromhex(message.split(f" {label}_hex=")[1].split()[0])
    assert torch.equal(torch.frombuffer(data, dtype=expected.dtype), expected)


def eager_stages(call, layer, *, case=ORIGINAL_PREFIX):
  for role in ("dots", "scores", "softmax", "probabilities", "context"):
    if call.get(role) is None:
      raise ValueError(f"layer {layer}: missing {role}")

  def exact(role, expected):
    observed = call[role]
    if observed.dtype != expected.dtype or not torch.equal(observed, expected):
      raise a.NumericalConflict(f"layer {layer}: wrong {role}")

  dtype = call["query"].dtype
  reference, target = local_attention(call, layer, case=case)
  # Allow FP32 summation error before the final cast, including near cancellation.
  eps = torch.finfo(torch.float32).eps
  u = eps / 2
  magnitude = call["query"].double().abs() @ call["key"].double().abs().transpose(-1, -2)
  radius = magnitude * (192 * u / (1 - 192 * u))
  dots = call["dots"]
  if (
    dots.shape != reference.shape
    or dots.dtype != dtype
    or not (
      (dots >= (reference - radius).to(dtype)) & (dots <= (reference + radius).to(dtype))
    ).all()
  ):
    raise a.NumericalConflict(f"layer {layer}: wrong dots")
  scaled = (dots.double() * call["scale"]).to(dtype)
  exact("scores", scaled + call["mask"])
  probability = normalized_scores(call["scores"], case.dropped[layer])
  soft = call["softmax"]
  # Keep the seed 789 limits in FP32 eps for the seed 791 intervention.
  limit = 5 if dtype == torch.bfloat16 else 7
  if (
    soft.shape != probability.shape
    or soft.dtype != torch.float32
    or not ((soft.double() - probability).abs() <= limit * eps * probability).all()
  ):
    raise a.NumericalConflict(f"layer {layer}: wrong softmax")
  exact("probabilities", soft.to(dtype))
  v = call["value"].double()
  from_scores = probability @ v
  from_softmax = soft.double() @ v
  stored = call["probabilities"].double()
  weighted = stored @ v
  exact("context", call["probabilities"] @ call["value"])
  check_context_rounding(
    f"layer {layer}: context", weighted, call["context"], operands=(stored, call["value"])
  )
  return {
    "reference": target,
    "dots": normalized_scores(dots.double() * call["scale"], case.dropped[layer]) @ v,
    "scores": from_scores,
    "softmax": from_softmax,
    "storage": weighted,
    "context": call["context"].double(),
  }


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_joint_context_rounding(pinned_yarn, dtype):
  model, cache = context_prefix(pinned_yarn, dtype)
  run, calls = context_step(model, cache, live_index_step)
  check_context_reads(model, run, live_index_step, calls)
  for i, call in enumerate(calls):
    stages = eager_stages(call, i)
    observed = call["context"]
    adjacent = torch.nextafter(observed, torch.full_like(observed, torch.inf))
    altered = observed.clone()
    altered[0, 2, 0, 0] = adjacent[0, 2, 0, 0]
    with pytest.raises(a.NumericalConflict, match="context"):
      eager_stages({**call, "context": altered}, i)
    effects = {
      "scores": stages["scores"] - stages["reference"],
      "softmax": stages["softmax"] - stages["scores"],
      "storage": stages["storage"] - stages["softmax"],
      "sum": stages["context"] - stages["storage"],
    }
    for delta in effects.values():
      assert delta.shape == (1, 4, 1, 128) and delta.dtype == torch.float64
      assert delta.isfinite().all() and delta.abs().max() > 0
    _, target = local_attention(call, i)
    torch.testing.assert_close(
      sum(effects.values()), call["context"].double() - target, atol=1e-15, rtol=0
    )
    assert (
      effects["sum"].abs().max() > effects["storage"].abs().max() > effects["scores"].abs().max()
    )
    for role in ("dots", "scores", "softmax", "probabilities", "context"):
      broken = call.copy()
      x = broken.pop(role)
      with pytest.raises(ValueError, match=f"missing {role}"):
        eager_stages(broken, i)
      broken[role] = x.clone()
      broken[role][0, 1, 0, 5] += 0.001 if role in ("probabilities", "softmax") else 0.1
      with pytest.raises(a.NumericalConflict, match=role):
        eager_stages(broken, i)
    masked = call["softmax"].clone()
    masked[..., (1712, 1963)[i]] = 1e-20
    with pytest.raises(a.NumericalConflict, match="softmax"):
      eager_stages({**call, "softmax": masked}, i)


def compare_context_heads(eager, sdpa, layer):
  """Only compare errors against a common local reference on identical inputs."""
  for role in ("query", "key", "value", "mask", "scale", "context"):
    if eager.get(role) is None or sdpa.get(role) is None:
      raise ValueError(f"layer {layer}: missing {role}")
  for role in ("query", "key", "value"):
    x, y = eager[role], sdpa[role]
    if x.dtype != y.dtype or not torch.equal(x, y):
      raise a.NumericalConflict(f"layer {layer}: different {role}")
  if sdpa["mask"].dtype != torch.bool or not torch.equal(eager["mask"] == 0, sdpa["mask"]):
    raise a.NumericalConflict(f"layer {layer}: different mask")
  if eager["scale"] != sdpa["scale"]:
    raise a.NumericalConflict(f"layer {layer}: different scale")
  dots, target = local_attention(eager, layer)
  rounded = target.to(eager["query"].dtype)
  for call in (eager, sdpa):
    x = call["context"]
    if x.shape != target.shape or x.dtype != rounded.dtype or not x.isfinite().all():
      raise a.NumericalConflict(f"layer {layer}: invalid context")
  eager_stages(eager, layer)
  replay = torch.nn.functional.scaled_dot_product_attention(
    sdpa["query"], sdpa["key"], sdpa["value"], sdpa["mask"], scale=sdpa["scale"]
  )
  if not torch.equal(sdpa["context"], replay):
    raise a.NumericalConflict(f"layer {layer}: wrong SDPA context")
  p = normalized_scores(
    dots * ((1 + 0.1 * math.log(40)) ** 2 / math.sqrt(192)), ORIGINAL_PREFIX.dropped[layer]
  )
  check_context_rounding(
    f"layer {layer}: SDPA context", target, replay, operands=(p, sdpa["value"])
  )

  def errors(call, head):
    actual = call["context"][0, head]
    return {
      **a.precision_error(actual, target[0, head]),
      "mismatches": int((actual != rounded[0, head]).sum()),
    }

  return [(errors(eager, head), errors(sdpa, head)) for head in range(4)]


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_joint_context_heads(pinned_yarn, dtype):
  model, cache = context_prefix(pinned_yarn, dtype)

  def observe(step, swap=None):
    run, calls = context_step(model, cache, step, swap)
    check_context_reads(model, run, step, calls, swap)
    return calls

  native, export = observe(live_index_step), observe(export_index_step)
  pairs = [(0, native[0], export[0])]
  if dtype == torch.bfloat16:
    pairs.append((1, native[1], export[1]))
  else:
    for role in ("query", "key", "value"):
      assert not torch.equal(native[1][role], export[1][role])
    with pytest.raises(a.NumericalConflict, match="query"):
      compare_context_heads(native[1], export[1], 1)
    forced_native = observe(live_index_step, {0: export[0]["context"]})
    forced_export = observe(export_index_step, {0: native[0]["context"]})
    pairs.extend([(1, native[1], forced_export[1]), (1, forced_native[1], export[1])])
  for i, left, right in pairs:
    errors = compare_context_heads(left, right, i)
    assert len(errors) == 4
    for call in (left, right):
      damaged = call.copy()
      values = call["context"]
      damaged["context"] = values.clone()
      damaged["context"][0, 0, 0, 0] = torch.nextafter(
        values[0, 0, 0, 0], values.new_tensor(torch.inf)
      )
      with pytest.raises(a.NumericalConflict, match="context"):
        if call is left:
          compare_context_heads(damaged, right, i)
        else:
          compare_context_heads(left, damaged, i)
    assert sum(y["mismatches"] for _, y in errors) <= (1 if dtype == torch.float16 else 0)
    for x, y in errors:
      assert y["mismatches"] < x["mismatches"]
      assert y["absolute"] <= x["absolute"] and y["relative"] < x["relative"]
    for role in ("query", "key", "value", "context"):
      broken = right.copy()
      x = broken.pop(role)
      with pytest.raises(ValueError, match=f"missing {role}"):
        compare_context_heads(left, broken, i)
      broken[role] = x.clone()
      broken[role][0, 2, 0, 0] += 0.25
      with pytest.raises(a.NumericalConflict, match=role):
        compare_context_heads(left, broken, i)
    with pytest.raises(a.NumericalConflict, match="mask"):
      compare_context_heads(left, {**right, "mask": right["mask"].roll(1, -1)}, i)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("model_seed", [789, 791])
@torch.no_grad()
def test_joint_expert_seed(pinned_yarn, dtype, model_seed):
  case = EXPERT_PREFIX if model_seed == 791 else TOKEN_PREFIX
  model, cache = context_prefix(pinned_yarn, dtype, case)
  native, source = context_step(model, cache, live_index_step, case=case)
  check_context_reads(model, native, live_index_step, source, case=case)
  check_live_eviction(native, case.dropped[1])
  swap = {i: call["context"] for i, call in enumerate(source)}
  for edit in (None, swap):
    run, calls = context_step(model, cache, export_index_step, edit, case=case)
    check_context_reads(model, run, export_index_step, calls, edit, case=case)
    check_live_eviction(run, case.dropped[1])
    assert torch.equal(native.support, run.support)
    assert native.logits.argmax() == run.logits.argmax() == (104 if model_seed == 791 else 49)
    assert native.logits.shape == run.logits.shape == (1, 1, 128)
    assert native.logits.isfinite().all() and run.logits.isfinite().all()
    if model_seed == 791:
      assert not torch.equal(source[0]["context"], calls[0]["context"])
      if not edit:
        assert not torch.equal(native.logits, run.logits)
    if edit:
      # With both contexts supplied, only the expert product can change the sum.
      changed = (native.route["moe_0"] != run.route["moe_0"]).nonzero().tolist()
      if model_seed == 791 and dtype == torch.float16:
        assert changed in ([], [[0, 0, 46]])
      else:
        assert not changed
      assert torch.equal(native.logits, run.logits) == (not changed)
      for name in ("router_logits_0", "expert_weights_0", "shared_0"):
        torch.testing.assert_close(native.route[name], run.route[name], rtol=0, atol=0)
    other = TOKEN_PREFIX if model_seed == 791 else EXPERT_PREFIX
    with pytest.raises(a.NumericalConflict, match="group_ids"):
      check_context_route(run.route, other)
    with pytest.raises(a.NumericalConflict, match="mask"):
      check_context_reads(model, run, export_index_step, calls, edit, case=other)


def expert_midpoint_context(context):
  """Replay three FP16 coordinates from the original T1072 synthetic prefix."""
  if context.dtype != torch.float16 or context.shape != (1, 4, 1, 128):
    raise ValueError("missing FP16 expert context")
  fixed = context.clone()
  for head, channel, target in (
    (2, 56, -0.0013284683227539062),
    (2, 107, 0.004001617431640625),
    (3, 2, 0.003406524658203125),
  ):
    value = context[0, head, 0, channel]
    if torch.nextafter(value, value.new_tensor(target)) != target:
      raise a.NumericalConflict(f"expert context at head {head}, channel {channel}")
    fixed[0, head, 0, channel] = target
  return fixed


def test_joint_expert_context_control():
  x = torch.zeros(1, 4, 1, 128, dtype=torch.float16)
  x[0, 2, 0, 56] = -0.0013275146484375
  x[0, 2, 0, 107] = 0.00400543212890625
  x[0, 3, 0, 2] = 0.0034046173095703125
  fixed = expert_midpoint_context(x)
  assert (x != fixed).nonzero().tolist() == [[0, 2, 0, 56], [0, 2, 0, 107], [0, 3, 0, 2]]
  assert torch.equal(expert_midpoint_context(fixed), fixed)
  with pytest.raises(ValueError, match="context"):
    expert_midpoint_context(x[:, :3])
  x[0, 2, 0, 56] = 0
  with pytest.raises(a.NumericalConflict, match="context"):
    expert_midpoint_context(x)


class RoutedChannel(TorchFunctionMode):
  """Substitute one routed operand before the real shared addition."""

  def __init__(self, base, donor, channel):
    super().__init__()
    self.base = base
    self.donor = donor["routed_0"]
    self.channel = channel
    self.edited = None

  def __torch_function__(self, func, types, args=(), kwargs=None):
    if (
      func is torch.ops.aten.add.Tensor
      and not a.is_fake(args[0])
      and torch.equal(args[0], self.base["routed_0"])
      and torch.equal(args[1], self.base["shared_0"])
    ):
      assert len(args) == 2 and not kwargs
      return self.add(*args)
    return func(*args, **(kwargs or {}))

  def add(self, routed, shared):
    if self.edited is not None:
      raise ValueError("repeated routed addition")
    self.edited = routed.clone()
    self.edited[..., self.channel] = self.donor[..., self.channel]
    return torch.ops.aten.add.Tensor(self.edited, shared)

  def check(self, control, mixture, channel):
    if self.edited is None:
      raise ValueError("missing routed addition")
    (routed, shared, original), (residual, _, _) = control.calls["add"]
    changed = (self.edited != routed).nonzero().tolist()
    if changed != [[0, 0, channel]] or self.edited[0, 0, channel] != self.donor[0, 0, channel]:
      raise a.NumericalConflict("wrong routed channel")
    combined = self.edited + shared
    assert (combined != original).nonzero().tolist() == ([[0, 0, 46]] if channel == 46 else [])
    # The outer mode sees the original operands and the substituted result.
    # Only that result and its consumer may differ from the checked dispatch.
    additions = [(routed, shared, combined), (residual, combined, residual + combined)]
    torch.testing.assert_close(mixture.calls, {**control.calls, "add": additions}, rtol=0, atol=0)


class ExpertEndpoint(TorchFunctionMode):
  """Replay a calibrated FP16 token and one specified summation order."""

  def __init__(self, *, upper):
    super().__init__()
    self.upper = upper
    self.norms = self.hits = 0
    # T1072 layer 0 post-attention RMSNorm output at seed 791, in units of 2^-16.
    # Keep this input independent of the two projection results being tested.
    words = [
      [16704, 5756, -46144, 20208, -11024, 72128, -57792, 116672],
      [189952, 20128, 108544, -7028, 1884, 34336, -143360, 82816],
      [59104, 19792, 71168, -6420, 88896, -94080, -63040, -6408],
      [10776, 5220, -6380, 11280, -6624, -79296, -75712, 12976],
      [-44224, 17168, -48000, 14120, 14416, -1701, -104896, 77184],
      [96704, 80320, 1115, 70080, 89856, 97088, 1087, -36288],
    ]
    self.token = (torch.tensor(words).flatten() / 65536).half()

  def __torch_function__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if not args or not isinstance(args[0], torch.Tensor) or a.is_fake(args[0]):
      return out
    aten = torch.ops.aten
    if func in (torch.Tensor.mul, aten.mul.Tensor) and args[0].shape == (48,):
      self.norms += 1
      if self.norms == 2:
        assert out.shape == (1, 1, 48) and out.dtype == torch.float16
        return self.token.view_as(out).clone()
    if func is getattr(torch, "_grouped_mm", None) and args[0].shape == (3, 48):
      weight, token, index = args[1][3, :, 34], args[0][0], (0, 34)
    elif func is aten.bmm.default and args[0].shape == (3, 48, 48):
      weight, token, index = args[0][1, 34], args[1][1, :, 0], (1, 34, 0)
    else:
      return out
    torch.testing.assert_close(token, self.token, rtol=0, atol=0)
    products = weight.float() * token.float()
    serial = products.new_zeros(())
    for term in products:
      serial += term
    lower = serial.half()
    upper = products.double().sum().half()
    assert torch.nextafter(lower, lower.new_tensor(math.inf)) == upper
    assert out[index] in (lower, upper), "unexpected native expert projection"
    self.hits += 1
    out = out.clone()
    out[index] = upper if self.upper else lower
    return out


def channel_export(model, cache, swap, edit=None, *, upper=False):
  with ExpertEndpoint(upper=upper) as replay, LiveContexts(swap) as trace, edit or nullcontext():
    run, mixture, mask = read_export_index(model, cache, None, EXPERT_PREFIX)
  assert replay.hits == 1
  if edit is None:
    run = check_export_route(model, EXPERT_PREFIX, run, mixture, mask)
    ids, _, _ = indexed.released_tokens(EXPERT_PREFIX.token_seed)
    check_decode_logits(model, ids[:, -1:], run.route, trace.calls, run.logits)
  check_context_reads(model, run, export_index_step, trace.calls, swap, case=EXPERT_PREFIX)
  check_live_eviction(run, 1437)
  return run, trace.calls, mixture


def expert_midpoint_step(model, cache, products=None):
  # Capture the actual step first. Apply the same intervention to both paths.
  _, actual = context_step(model, cache, live_index_step, case=EXPERT_PREFIX)
  swap = {0: expert_midpoint_context(actual[0]["context"])}
  with ExpertEndpoint(upper=True) as replay, ExitStack() as stack:
    if products is not None:

      def dispatch(_, args):
        products.record(token=args[0], ids=args[1])

      stack.enter_context(model.model.layers[0].mlp.experts.register_forward_pre_hook(dispatch))
      stack.enter_context(products)
    native, source = context_step(model, cache, live_index_step, swap, case=EXPERT_PREFIX)
  assert replay.hits == 1
  check_context_reads(model, native, live_index_step, source, swap, case=EXPERT_PREFIX)
  check_live_eviction(native, 1437)
  assert torch.equal(source[0]["context"], actual[0]["context"])
  swap[1] = source[1]["context"]
  return native, source, swap


def check_expert_consumer(model, hidden, query, states):
  # Distinct residuals can round to the same query. Replay each consumer.
  layer = model.model.layers[1]
  x = layer.input_layernorm(hidden)
  attn = layer.self_attn
  latent = attn.q_a_layernorm(attn.q_a_proj(x))
  if query.dtype != latent.dtype or not torch.equal(query, latent):
    raise a.NumericalConflict("expert residual to query")
  angle = model.model.rotary_emb.inv_freq * 163839
  c, s = angle.cos().to(x), angle.sin().to(x)
  kv, rope = attn.kv_a_proj_with_mqa(x).split([attn.kv_lora_rank, 64], -1)
  even, odd = rope[..., ::2], rope[..., 1::2]
  # The indexer uses split halves, while MLA reads interleaved pairs.
  key = attn.indexer.k_norm(attn.indexer.wk(x))
  left, right, rest = key.split([32, 32, 64], -1)
  expected = {
    "kv_latent_1": attn.kv_a_layernorm(kv).unsqueeze(1),
    "k_rope_1": torch.cat((even * c - odd * s, odd * c + even * s), -1).unsqueeze(1),
    "indexer_1": torch.cat((left * c - right * s, right * c + left * s, rest), -1),
  }
  for name, target in expected.items():
    if states[name].dtype != target.dtype or not torch.equal(states[name][..., -1:, :], target):
      raise a.NumericalConflict(f"expert residual to {name}")


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_expert_channels(pinned_yarn):
  model, cache = context_prefix(pinned_yarn, torch.float16, EXPERT_PREFIX)
  native, source, swap = expert_midpoint_step(model, cache)
  base, original, control = channel_export(model, cache, swap)
  assert (native.route["routed_0"] != base.route["routed_0"]).nonzero()[:, -1].tolist() == [
    9,
    34,
    46,
  ]
  assert (native.route["moe_0"] != base.route["moe_0"]).nonzero().tolist() == [[0, 0, 46]]
  residual = control.calls["add"][1][0]
  for run, reads in ((native, source), (base, original)):
    check = partial(check_expert_consumer, model, residual + run.route["moe_0"])
    query = reads[1]["residual"]
    check(query, run.states)
    with pytest.raises(a.NumericalConflict, match="query"):
      check(query.roll(1, -1), run.states)
    for name in ("kv_latent_1", "k_rope_1", "indexer_1"):
      stale = run.states[name].clone()
      stale[..., -1, 0] += 1
      with pytest.raises(a.NumericalConflict, match=name):
        check(query, {**run.states, name: stale})
  assert not torch.equal(native.logits, base.logits)
  assert len(native.states) == len(base.states) == 6
  for name, before in native.states.items():
    after = base.states[name]
    if name.endswith("_1"):
      before, after = before[..., :-1, :], after[..., :-1, :]
    torch.testing.assert_close(before, after, rtol=0, atol=0)
  for channel in (9, 34, 46):
    edit = RoutedChannel(base.route, native.route, channel)
    run, calls, mixture = channel_export(model, cache, swap, edit)
    edit.check(control, mixture, channel)
    with pytest.raises(a.NumericalConflict, match="channel"):
      edit.check(control, mixture, (channel + 1) % 48)
    with pytest.raises(ValueError, match="missing"):
      RoutedChannel(base.route, native.route, channel).check(control, mixture, channel)
    with pytest.raises(ValueError, match="repeated"):
      edit.add(*control.calls["add"][0][:2])
    target, reads = (native, source) if channel == 46 else (base, original)
    for role in ("query", "key", "value"):
      torch.testing.assert_close(calls[1][role], reads[1][role], rtol=0, atol=0)
    torch.testing.assert_close(run.states, target.states, rtol=0, atol=0)
    torch.testing.assert_close(run.scores, target.scores, rtol=0, atol=0)
    torch.testing.assert_close(run.logits, target.logits, rtol=0, atol=0)
    assert run.logits.argmax() == 104


class ExpertProducts(TorchFunctionMode):
  """Record the two products and the intervening operations for one sparse block."""

  def __init__(self, *, tokens=1, slots=3, width=24, hidden=48):
    super().__init__()
    self.calls = {}
    self.activation_shape = (tokens * slots, width)
    self.selected_shape = (tokens, slots, hidden)

  def record(self, **values):
    for name, value in values.items():
      if name in self.calls:
        raise ValueError(f"repeated expert {name}")
      self.calls[name] = value.clone()

  def __torch_function__(self, func, types, args=(), kwargs=None):
    options = kwargs or {}
    out = func(*args, **options)
    if not args or not isinstance(args[0], torch.Tensor) or a.is_fake(args[0]):
      return out
    x = args[0]
    aten = torch.ops.aten
    grouped_mm = getattr(torch, "_grouped_mm", None)
    if func in (grouped_mm, torch.bmm, aten.bmm.default):
      name = "down" if "packed" in self.calls else "packed"
      if func is grouped_mm:
        self.record(**{name + "_offsets": options["offs"]})
        weight, vector = args[1].transpose(-2, -1), out
      else:
        weight, x, vector = x, args[1].squeeze(-1), out.squeeze(-1)
      self.record(**{name + "_input": x, name + "_bank": weight, name: vector})
    elif func in (torch.nn.functional.silu, aten.silu.default) and x.shape == self.activation_shape:
      self.record(gate=x, silu=out)
    elif func in (torch.Tensor.mul, aten.mul.Tensor):
      if x.shape == self.activation_shape:
        self.record(factor=x, up=args[1], activated=out)
      elif x.shape == self.selected_shape:
        self.record(selected=x, scales=args[1], weighted=out)
    elif func in (torch.Tensor.sum, aten.sum.dim_IntList) and x.shape == self.selected_shape:
      self.record(terms=x, reduced=out)
    return out


def expert_operations(pinned):
  model, cache = context_prefix(pinned, torch.float16, EXPERT_PREFIX)
  block = model.model.layers[0].mlp
  eager = ExpertProducts()
  native, _, swap = expert_midpoint_step(model, cache, eager)
  # Stop capture before dispatch independently evaluates SiLU and the weighted sum.
  with (
    ExpertEndpoint(upper=False) as replay,
    LiveContexts(swap) as trace,
    ExpertProducts() as batched,
  ):
    run, mixture, mask = read_export_index(model, cache, None, EXPERT_PREFIX)
  assert replay.hits == 1
  export = check_export_route(model, EXPERT_PREFIX, run, mixture, mask)
  check_context_reads(model, export, export_index_step, trace.calls, swap, case=EXPERT_PREFIX)
  batched.record(token=mixture.calls["projection"][0][0].half(), ids=mixture.calls["topk"][-1][1])
  return block, ((native.route, eager.calls), (export.route, batched.calls))


def check_expert_operations(block, route, grouped, calls):
  def read(name):
    if name not in calls:
      raise ValueError(f"missing expert {name}")
    return calls[name]

  def exact(name, expected):
    actual = read(name)
    if actual.dtype != expected.dtype or not torch.equal(actual, expected):
      raise a.NumericalConflict(f"expert {name} mismatch")
    return actual

  ids = read("ids")
  if ids.dtype != torch.long or ids.tolist() != [[8, 3, 6]]:
    raise a.NumericalConflict("expert dispatch order")
  sorted_ids, order = ids[0].sort()
  torch.testing.assert_close(sorted_ids, route["expert_ids_0"][0, 0], rtol=0, atol=0)
  # Grouped products run by expert ID. Batched products retain dispatch order.
  slots = torch.arange(3) if grouped else order
  for name, bank in (("packed", block.experts.gate_up_proj), ("down", block.experts.down_proj)):
    if grouped:
      counts = torch.bincount(sorted_ids, minlength=bank.size(0))
      exact(name + "_offsets", counts.cumsum(0, dtype=torch.int32))
      exact(name + "_bank", bank)
    else:
      exact(name + "_bank", bank[ids[0]])
  inputs = exact("packed_input", read("token").repeat(3, 1))
  packed = read("packed")
  gate, up = packed.chunk(2, -1)
  exact("gate", gate)
  exact("up", up)
  silu = exact("silu", torch.nn.functional.silu(gate))
  exact("factor", silu)
  activated = exact("activated", silu * up)
  exact("down_input", activated)
  down = read("down")
  restored = down[order.argsort()] if grouped else down
  selected = exact("selected", restored.unsqueeze(0))
  scales = route["expert_weights_0"][0, 0].view(3, 1)
  multipliers = exact("scales", scales[order.argsort()].unsqueeze(0))
  weighted = exact("weighted", selected * multipliers)
  exact("terms", weighted)
  reduced = exact("reduced", weighted.sum(1))
  if not torch.equal(reduced.half(), route["routed_0"][0]):
    raise a.NumericalConflict("routed expert result")
  return {
    "input": inputs,
    "packed": packed[slots],
    "silu": silu[slots],
    "activated": activated[slots],
    "down": down[slots],
    "scales": scales,
    "weighted": weighted[0, order],
    "reduced": reduced[0],
  }


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_expert_operations(pinned_yarn):
  block, observed = expert_operations(pinned_yarn)
  paired = []
  for grouped, (route, calls) in zip((True, False), observed, strict=True):
    check = partial(check_expert_operations, block, route, grouped)
    terms = check(calls)
    paired.append(terms)
    for name, value in calls.items():
      broken = calls.copy()
      del broken[name]
      with pytest.raises(ValueError, match=name):
        check(broken)
      broken[name] = value.clone()
      broken[name][(0,) * value.ndim] += 1
      with pytest.raises(a.NumericalConflict):
        check(broken)
    with pytest.raises(a.NumericalConflict, match="order"):
      check({**calls, "ids": calls["ids"].roll(1)})
    with pytest.raises(a.NumericalConflict, match="down_input"):
      check({**calls, "down_input": calls["down_input"].roll(1, 0)})
  left, right = paired
  for name in ("input", "scales", "silu"):
    torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
  for name, slots in (
    ("packed", [[0, 34]]),
    ("activated", [[0, 10]]),
    ("down", [[0, i] for i in (5, 9, 34, 46)]),
    ("weighted", [[0, i] for i in (5, 9, 34, 46)]),
  ):
    assert (left[name] != right[name]).nonzero().tolist() == slots


def check_expert_rounding(block, grouped, terms):
  """Compare each operation with FP64 on its own rounded inputs."""
  references = {}

  def compare(name, reference, dtype=torch.float16):
    if name not in terms:
      raise ValueError(f"missing {name}")
    references[name] = reference
    expected = reference.to(dtype)
    if name == "packed" and not grouped:
      # The serial intervention targets only the up coordinate next to this midpoint.
      near = expected[0, 34]
      lower = torch.nextafter(near, near.new_tensor(-math.inf))
      offset = (reference[0, 34] - (near.double() + lower.double()) / 2) / (near - lower).double()
      if not 0 < offset < 0.0001:
        raise a.NumericalConflict("packed midpoint")
      expected[0, 34] = lower
    actual = terms[name]
    if actual.dtype != dtype or not torch.equal(actual, expected) or not actual.isfinite().all():
      raise a.NumericalConflict(f"wrong {name} rounding")
    return actual.double()

  def project(rows, bank):
    weights = bank[list(EXPERT_PREFIX.experts)].double()
    return (rows[:, None] * weights).sum(-1)

  packed = compare("packed", project(terms["input"].double(), block.experts.gate_up_proj))
  gate, up = packed.chunk(2, -1)
  factor = compare("silu", gate / (1 + (-gate).exp()))
  features = compare("activated", factor * up)
  down = compare("down", project(features, block.experts.down_proj))
  weighted = compare("weighted", down * terms["scales"].double(), torch.float32)
  # Sorted rows are 3, 6, 8. Reproduce two FP32 additions in dispatch order 8, 3, 6.
  first = (weighted[2] + weighted[0]).float()
  reduced = compare("reduced", first.double() + weighted[1], torch.float32)
  routed = compare("routed", reduced)
  compare("combined", routed + terms["shared"].double())
  return references


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_expert_rounding(pinned_yarn):
  block, observed = expert_operations(pinned_yarn)
  paired = []
  for grouped, (route, calls) in zip((True, False), observed, strict=True):
    terms = check_expert_operations(block, route, grouped, calls)
    check = partial(check_expert_rounding, block, grouped)
    terms.update(
      routed=route["routed_0"][0, 0], shared=route["shared_0"][0, 0], combined=route["moe_0"][0, 0]
    )
    reference = check(terms)
    single = terms["weighted"].double().sum(0)
    # The two FP32 additions above are exact checks on the actual multipliers.
    # A single rounding need not change the same channels on another CPU.
    assert not torch.equal(single.float(), terms["reduced"])
    assert torch.equal(single.half(), terms["routed"])
    paired.append(terms)
    for name in reference:
      broken = terms.copy()
      value = broken.pop(name)
      with pytest.raises(ValueError, match=name):
        check(broken)
      broken[name] = value.clone()
      broken[name][(0,) * value.ndim] += 1
      with pytest.raises(a.NumericalConflict, match=name):
        check(broken)
    with pytest.raises(a.NumericalConflict, match="packed"):
      check_expert_rounding(block, not grouped, terms)
  left, right = paired
  for name, slots in (("reduced", [5, 9, 34, 46]), ("routed", [9, 34, 46]), ("combined", [46])):
    assert (left[name] != right[name]).nonzero().flatten().tolist() == slots


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_expert_up_replay(pinned_yarn):
  model, cache = context_prefix(pinned_yarn, torch.float16, EXPERT_PREFIX)
  native, source, swap = expert_midpoint_step(model, cache)
  base, _, control = channel_export(model, cache, swap)
  assert not torch.equal(base.logits, native.logits)
  # Simulate a batched kernel that already rounded to the grouped endpoint.
  with ExpertEndpoint(upper=True) as equal:
    replay, _, _ = channel_export(model, cache, swap)
  assert equal.hits == 1
  torch.testing.assert_close(replay.logits, base.logits, rtol=0, atol=0)
  run, calls, observed = channel_export(model, cache, swap, upper=True)
  torch.testing.assert_close(
    observed.calls["bmm"][0][:2], control.calls["bmm"][0][:2], rtol=0, atol=0
  )
  before = control.calls["bmm"][0][2]
  after = observed.calls["bmm"][0][2]
  assert (before != after).nonzero().tolist() == [[1, 34, 0]]
  for key in native.route:
    torch.testing.assert_close(run.route[key], native.route[key], rtol=0, atol=0)
  torch.testing.assert_close(calls[1]["query"], source[1]["query"], rtol=0, atol=0)
  torch.testing.assert_close(run.states, native.states, rtol=0, atol=0)
  torch.testing.assert_close(run.scores, native.scores, rtol=0, atol=0)
  torch.testing.assert_close(run.logits, native.logits, rtol=0, atol=0)


def check_cutoff_rank(block, source, x, observed, calls):
  gate = block.gate
  bias = gate.e_score_correction_bias
  assert bias.dtype == torch.float32 and torch.equal(bias.double(), source.e_score_correction_bias)
  assert x.dtype == gate.weight.dtype == torch.float16 and x.shape == (64, 48)
  assert torch.equal(gate.weight, source.weight.half())
  logits = observed["router_logits_0"][0]
  # The strict check covers projection, biased group inputs, leaders and candidate mask.
  try:
    a.check_router(
      "warm.1152", block, x, logits, calls, valid=torch.ones(64, dtype=torch.bool), layer=0
    )
  except ValueError as error:
    if str(error) != "ambiguous warm.1152.expert cutoff at [25]":
      raise
  else:
    pytest.fail("expected strict rejection at query 1113")

  candidates, chosen = calls[-1]
  values, order = candidates.sort(-1, descending=True)
  gaps = values[:, 2] - values[:, 3]
  assert (gaps <= 1e-6).nonzero().tolist() == [[25]]
  ids, slots = chosen.sort(-1)
  if not torch.equal(ids, order[:, :3].sort(-1).values) or not torch.equal(
    ids, observed["dispatch"]
  ):
    raise a.NumericalConflict("cutoff dispatch")
  scores = logits.sigmoid().gather(1, chosen)
  weights = scores / scores.sum(-1, keepdim=True) * gate.routed_scaling_factor
  torch.testing.assert_close(
    weights.gather(1, slots), observed["expert_weights_0"][0], atol=0, rtol=0
  )
  assert chosen[25].tolist() == [10, 7, 8]
  assert order[25, :4].tolist() == [10, 7, 8, 6]
  corrected = logits.sigmoid() + bias
  assert 0 < gaps[25] == corrected[25, 8] - corrected[25, 6] <= 1e-6

  # Change only weight precision, recomputing group selection for each projection.
  for weight, name in ((gate.weight.double(), "rounded"), (source.weight, "pre-cast")):
    choice = (x[25].double() @ weight.T).sigmoid() + bias.double()
    groups = choice.view(4, 3).sort(-1).values[:, -2:].sum(-1)
    winners = a.ranked(groups, 2, "group")
    assert winners.tolist() == [3, 2]
    eligible = (winners[:, None] * 3 + torch.arange(3)).flatten()
    assert eligible[choice[eligible].argsort(descending=True)][:4].tolist() == [10, 7, 8, 6]
    gap = (choice[8] - choice[6]).item()
    target = routing.scalar_expert_margin(x[25], weight, bias, 8, 6)
    if not math.isclose(gap, target, rel_tol=0, abs_tol=1e-14) or not (
      0 < gap <= 1e-6 if name == "rounded" else gap > 1e-6
    ):
      raise a.NumericalConflict(f"wrong {name} expert gap")


def cutoff_history(pinned):
  _, model, weights, _ = released_decoder(pinned, torch.float16, "parameters", seed=791)
  move_mixture_first(model, weights)
  block = model.model.layers[0].mlp
  source = weights.model.layers[0].mlp.gate
  captured, chunks = [], []

  @contextmanager
  def observe(end, tokens, valid):
    stage = f"warm.{end}"
    assert valid.all()
    if end == 1152:
      with capture_route(stage, block, tokens, layer=0) as (observed, calls, inputs):
        yield
      captured.append((inputs[0].flatten(0, 1), calls))
    else:
      with native_route(stage, block, tokens, valid, layer=0) as observed:
        yield
    chunks.append(observed)

  request = indexed.released_history(model, seed=791, observe=observe)
  ((x, calls),) = captured
  assert len(chunks) == 32
  check_cutoff_rank(block, source, x, chunks[17], calls)
  return model, request, chunks, source, x, calls


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_cutoff_rank(pinned_yarn):
  model, _, chunks, source, x, calls = cutoff_history(pinned_yarn)
  block, observed = model.model.layers[0].mlp, chunks[17]
  with pytest.raises(ValueError, match="missing MoE topk"):
    check_cutoff_rank(block, source, x, observed, calls[:-1])
  with pytest.raises(a.NumericalConflict, match="router_logits"):
    check_cutoff_rank(block, source, x.roll(1, 0), observed, calls)
  with pytest.raises(a.NumericalConflict, match="dispatch"):
    check_cutoff_rank(
      block, source, x, {**observed, "dispatch": observed["dispatch"].roll(1, 0)}, calls
    )
  masked, chosen = calls[-1]
  with pytest.raises(a.NumericalConflict, match="candidate_scores"):
    check_cutoff_rank(block, source, x, observed, [*calls[:-1], (masked.roll(1, 1), chosen)])
  source.weight.copy_(block.gate.weight)
  with pytest.raises(a.NumericalConflict, match="pre-cast"):
    check_cutoff_rank(block, source, x, observed, calls)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_cutoff_shift(pinned_yarn):
  model, _, chunks, source, x, calls = cutoff_history(pinned_yarn)
  block, observed = model.model.layers[0].mlp, chunks[17]
  # Shift expert 8 by one score ULP without changing the winning set.
  bias = block.gate.e_score_correction_bias
  bias[8] -= 2**-24
  source.e_score_correction_bias.copy_(bias)
  with routing.Rankings() as trace:
    block.gate(x)
  assert calls[-1][0][25, 8] - trace.calls[-1][0][25, 8] == 2**-24
  check_cutoff_rank(block, source, x, observed, trace.calls)
  with pytest.raises(a.NumericalConflict, match="group_inputs"):
    check_cutoff_rank(block, source, x, observed, calls)


def cutoff_prefixes(pinned, *choices):
  model, original, chunks, *_ = cutoff_history(pinned)

  def boundary(request):
    token = request[0][:, 2047:2048]
    block = model.model.layers[0].mlp
    with (
      LiveContexts({}) as trace,
      native_route(
        "native.2048", block, token, torch.ones_like(token, dtype=torch.bool), layer=0
      ) as route,
    ):
      cache, logits = append_boundary(model, request)
    check_decode_logits(model, token, route, trace.calls, logits)
    return cache, logits

  runs = [boundary(original)]
  for choice in choices:
    replay = forced_prefix(model, chunks, 1113, torch.tensor(choice))
    runs.append(boundary(replay))
  return model, runs


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@torch.no_grad()
def test_joint_cutoff_dispatch(pinned_yarn):
  model, runs = cutoff_prefixes(pinned_yarn, [10, 7, 8], [7, 8, 10], [10, 7, 6], [6, 7, 10])
  (base, old), same, reordered, (alt, new), permuted = runs
  for (cache, logits), control, expected in (
    (same, base, old),
    (reordered, base, old),
    (permuted, alt, new),
  ):
    torch.testing.assert_close(
      indexed.read_states(cache), indexed.read_states(control), rtol=0, atol=0
    )
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
  original, changed = indexed.read_states(base), indexed.read_states(alt)
  check_forced_states(original, changed, 1113)
  for name, count in (("kv_latent_1", 12), ("k_rope_1", 64), ("indexer_1", 127)):
    assert (original[name] != changed[name]).sum() == count
  assert old.argmax() == new.argmax() == 80 and not torch.equal(old, new)
  with pytest.raises(a.NumericalConflict, match="changed slots"):
    check_forced_states(original, changed, 1114)
  for step in (live_index_step, export_index_step):
    left, right = [cutoff_step(model, cache, step)[0] for cache in (base, alt)]
    check_forced_states(left.states, right.states, 1113)
    assert (left.scores != right.scores).nonzero().tolist() == [[0, 0, 1113]]
    assert not torch.equal(left.logits, right.logits)


def replace_cutoff_states(base, donor, fields):
  cache = deepcopy(base)
  states = indexed.read_states(cache)
  for name in fields:
    if name not in donor:
      raise ValueError(f"missing {name}")
    states[name][..., 1113, :] = donor[name][..., 1113, :]
  for name, before in indexed.read_states(base).items():
    expected = donor[name] if name in fields else before
    torch.testing.assert_close(states[name], expected, rtol=0, atol=0)
  return cache


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("step", [live_index_step, export_index_step], ids=["native", "export"])
@torch.no_grad()
def test_joint_cutoff_logits(pinned_yarn, step):
  model, cache = context_prefix(pinned_yarn, torch.float16, EXPERT_PREFIX)
  run, calls = context_step(model, cache, step, case=EXPERT_PREFIX)
  token = indexed.released_tokens(791)[0][:, -1:]
  check = partial(check_decode_logits, model, token)
  check(run.route, calls, run.logits)
  with pytest.raises(ValueError, match="missing moe_0"):
    check({}, calls, run.logits)
  with pytest.raises(a.NumericalConflict, match="logits"):
    check(run.route, calls[::-1], run.logits)
  # A one-step error in a non-winning logit leaves the greedy token unchanged.
  edited = run.logits.clone()
  edited[..., 0] = torch.nextafter(edited[..., 0], edited.new_tensor(torch.inf))
  assert run.logits.argmax() == edited.argmax() == 104
  with pytest.raises(a.NumericalConflict, match="logits"):
    check(run.route, calls, edited)


def cutoff_step(model, cache, step, swap=None):
  run, calls = context_step(model, cache, step, swap, case=EXPERT_PREFIX)
  check_context_reads(model, run, step, calls, swap, case=EXPERT_PREFIX)
  check_live_eviction(run, 1437)
  assert run.logits.shape == (1, 1, 128) and run.logits.isfinite().all()
  assert run.logits.argmax() == 104
  return run, calls[1]


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("step", [live_index_step, export_index_step], ids=["native", "export"])
@torch.no_grad()
def test_joint_cutoff_states(pinned_yarn, step):
  model, ((base, _), (alt, _)) = cutoff_prefixes(pinned_yarn, [10, 7, 6])
  donor = indexed.read_states(alt)
  check_forced_states(indexed.read_states(base), donor, 1113)
  control, original = cutoff_step(model, base, step)
  for fields in ((), ("k_rope_1",), ("kv_latent_1",), ("kv_latent_1", "k_rope_1")):
    cache = replace_cutoff_states(base, donor, fields)
    run, call = cutoff_step(model, cache, step)
    assert torch.equal(run.scores, control.scores)
    assert torch.equal(call["query"], original["query"])
    # check_context_reads reconstructed the complete projections from these states.
    for data, field in (("key", "k_rope_1"), ("key", "kv_latent_1"), ("value", "kv_latent_1")):
      channels = slice(128, None) if field == "k_rope_1" else slice(0, 128)
      diff = (call[data] != original[data])[..., channels]
      assert diff.any().item() == (field in fields)
      assert diff.sum() == diff[..., 1113, :].sum()
    if step is live_index_step:
      eager_stages(call, 1, case=EXPERT_PREFIX)
    else:
      check_export_context(call)
    if "kv_latent_1" in fields:
      assert not torch.equal(call["context"], original["context"])
      assert not torch.equal(run.logits, control.logits)
    elif torch.equal(call["context"], original["context"]):
      assert torch.equal(run.logits, control.logits)

    with_key = replace_cutoff_states(cache, donor, ("indexer_1",))
    indexed_run, indexed_call = cutoff_step(model, with_key, step)
    check_past_key(run, indexed_run, donor["indexer_1"], 1113)
    torch.testing.assert_close(indexed_call, call, atol=0, rtol=0)
    torch.testing.assert_close(indexed_run.logits, run.logits, atol=0, rtol=0)
  with pytest.raises(a.NumericalConflict, match="score slots"):
    check_past_key(run, indexed_run, donor["indexer_1"], 1114)
  with pytest.raises(ValueError, match="missing k_rope_1"):
    replace_cutoff_states(base, {}, ("k_rope_1",))


def test_joint_cutoff_analytic_edit():
  # One key takes twice its original share of unnormalized weight.
  before = torch.tensor([0.25, 0.75], dtype=torch.float64)
  after = torch.tensor([0.4, 0.6], dtype=torch.float64)
  value = torch.tensor([1.0, 0.0], dtype=torch.float64)
  check_rotary_delta(before, after, 0.25, math.log(2), value)
  check_rotary_delta(after, before, 0.4, -math.log(2), value)
  with pytest.raises(a.NumericalConflict, match="rotary"):
    check_rotary_delta(before, after.roll(1), 0.25, math.log(2), value)
  with pytest.raises(a.NumericalConflict, match="rotary"):
    check_rotary_delta(before, after, 0.25, 0.0, value)

  # A sub-tolerance change can still cross the midpoint between two FP16 values.
  unit = torch.tensor(1.0, dtype=torch.float64)
  midpoint = unit + 2**-11
  check_rotary_delta(unit, midpoint, 0.5, math.log(3), unit + 2**-10)
  with pytest.raises(a.NumericalConflict, match="rotary"):
    check_rotary_delta(unit, midpoint + 2**-52, 0.5, math.log(3), unit + 2**-10)


def test_joint_cutoff_binary16():
  # Nearest-even selects 0x3c00 below the first midpoint and 0x3c02 at the next.
  midpoints = 1 + torch.tensor([1, 3], dtype=torch.float64) * 2**-11
  assert direct_half(midpoints) == bytes.fromhex("3c00 3c02")
  assert direct_half(midpoints - 2**-52) == bytes.fromhex("3c00 3c01")
  assert direct_half(midpoints + 2**-52) == bytes.fromhex("3c01 3c02")
  assert direct_half(-midpoints) == bytes.fromhex("bc00 bc02")
  with pytest.raises(ValueError, match="FP64"):
    direct_half(midpoints.float())


def direct_half(x):
  # A backend cast can collapse both sides of a midpoint to the FP32 tie.
  if x.dtype != torch.float64:
    raise ValueError("direct binary16 rounding requires FP64")
  return struct.pack(f">{x.numel()}e", *x.flatten().tolist())


def check_rotary_delta(before, after, probability, delta, value):
  # Changing one score by d multiplies that key's unnormalized mass by exp(d).
  extra = probability * torch.as_tensor(delta, dtype=torch.float64).expm1()
  target = before + extra / (1 + extra) * (value - before)
  if (
    after.shape != target.shape
    or not torch.allclose(after, target, rtol=0, atol=1e-15)
    or direct_half(after) != direct_half(target)
  ):
    raise a.NumericalConflict("wrong rotary context change")


def check_cutoff_eager(left, right):
  before, after = [eager_stages(call, 1, case=EXPERT_PREFIX) for call in (left, right)]
  for role in ("dots", "scores"):
    assert (left[role] != right[role]).nonzero().tolist() == [[0, h, 0, 1113] for h in range(4)]
    scores = [call[role].double() for call in (left, right)]
    if role == "dots":
      scores = [x * left["scale"] for x in scores]
    p = normalized_scores(scores[0], 1437)
    check_rotary_delta(
      before[role],
      after[role],
      p[..., 1113:1114],
      (scores[1] - scores[0])[..., 1113:1114],
      left["value"][..., 1113:1114, :].double(),
    )
  for role, weights in (("softmax", "softmax"), ("storage", "probabilities")):
    delta = right[weights].double() - left[weights].double()
    effect = delta @ left["value"].double()
    torch.testing.assert_close(after[role] - before[role], effect, atol=1e-15, rtol=0)
    assert direct_half(before[role] + effect) == direct_half(after[role])


def check_export_context(call):
  _, target = local_attention(call, 1, case=EXPERT_PREFIX)
  rounded = target.half()
  actual = call["context"]
  replay = torch.nn.functional.scaled_dot_product_attention(
    call["query"], call["key"], call["value"], call["mask"], scale=call["scale"]
  )
  if not torch.equal(actual, replay) or not torch.equal(torch.nextafter(rounded, actual), actual):
    raise a.NumericalConflict("wrong exported context")


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("step", [live_index_step, export_index_step], ids=["native", "export"])
@torch.no_grad()
def test_joint_cutoff_rotary(pinned_yarn, step):
  model, ((base, _), (alt, _)) = cutoff_prefixes(pinned_yarn, [10, 7, 6])
  edited = replace_cutoff_states(base, indexed.read_states(alt), ("k_rope_1",))
  old, left = cutoff_step(model, base, step)
  new, right = cutoff_step(model, edited, step)
  assert torch.equal(left["query"], right["query"])
  assert torch.equal(left["value"], right["value"])
  # Reconstruct the FP64 response before any backend rounds probabilities.
  (x, a0), (y, a1) = [local_attention(call, 1, case=EXPERT_PREFIX) for call in (left, right)]
  scale = (1 + 0.1 * math.log(40)) ** 2 / math.sqrt(192)
  assert (x != y).nonzero().tolist() == [[0, h, 0, 1113] for h in range(4)]
  p = normalized_scores(x * scale, 1437)
  check_rotary_delta(
    a0,
    a1,
    p[..., 1113:1114],
    (y - x)[..., 1113:1114] * scale,
    left["value"][..., 1113:1114, :].double(),
  )
  if step is live_index_step:
    check_cutoff_eager(left, right)
    incomplete = right.copy()
    probabilities = incomplete.pop("probabilities")
    with pytest.raises(ValueError, match="missing probabilities"):
      check_cutoff_eager(left, incomplete)
    with pytest.raises(a.NumericalConflict, match="probabilities"):
      check_cutoff_eager(left, {**right, "probabilities": probabilities.roll(1, -1)})
    assert probabilities.dtype == torch.float16
  else:
    for call in (left, right):
      check_export_context(call)
    with pytest.raises(a.NumericalConflict, match="exported context"):
      check_export_context({**right, "context": right["context"].roll(1, -1)})
  if torch.equal(left["context"], right["context"]):
    assert torch.equal(old.logits, new.logits)
  for receiver, donor, target in ((base, right, new), (edited, left, old)):
    swapped, _ = cutoff_step(model, receiver, step, {1: donor["context"]})
    torch.testing.assert_close(swapped.logits, target.logits, atol=0, rtol=0)


def replay_gate(residuals, weight, bias, eps, inputs):
  """Rebuild unit-gain RMSNorm and rank all 12 experts without live top-k or masks."""
  if not inputs or len(inputs) != len(residuals):
    raise ValueError("missing gate inputs")
  rows = []
  for i, (x, observed) in enumerate(zip(residuals, inputs, strict=True)):
    if x.shape != observed.shape or x.dtype != observed.dtype:
      raise ValueError(f"invalid gate input in chunk {i}")
    values = x.float()
    scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
    row = (values * scale).to(x.dtype)
    if not torch.equal(row, observed):
      query = i * 64 + int((row != observed).nonzero()[0, 1])
      raise a.NumericalConflict(f"gate input at query {query}")
    rows.append(row)
  return projected_ids(torch.cat(rows, dim=1), weight, bias)


def projected_ids(x, weight, bias):
  logits = (x.double().unsqueeze(-2) * weight.double()).sum(-1)
  choice = 1 / (1 + (-logits).exp()) + bias.double()
  groups = choice.unflatten(-1, (4, 3))
  winners = a.ranked(groups.sum(-1) - groups.amin(-1), 2, "replayed group")
  pool = (winners.unsqueeze(-1) * 3 + torch.arange(3)).flatten(-2)
  leaders = a.ranked(choice.gather(-1, pool), 3, "replayed expert")
  return winners.sort(-1).values, pool.gather(-1, leaders).sort(-1).values


def scalar_choice(row, weight, bias):
  values = row.tolist()
  return (
    torch.tensor(
      [1 / (1 + math.exp(-math.sumprod(values, w))) for w in weight.tolist()], dtype=torch.float64
    )
    + bias.double()
  )


def require_gate_chunk(chunk, query):
  length = min(64, 2047 - query // 64 * 64)
  if chunk.shape != (1, length, 48) or chunk.dtype != torch.float16:
    raise ValueError(f"missing FP16 chunk for query {query}")


def check_rejected_gate(chunk, weight, bias, query, role, pair, *, error=None):
  require_gate_chunk(chunk, query)
  row = query % 64
  choice = (chunk[0].float() @ weight.float().T).sigmoid()[row] + bias
  scalar = scalar_choice(chunk[0, row], weight, bias)
  torch.testing.assert_close(choice.double(), scalar, rtol=0, atol=1e-7)
  groups = choice.view(4, 3).sort(-1).values[:, -2:].sum(-1)
  if role == "group":
    scores, ids = groups.sort(descending=True)
    k = 2
  else:
    winners = a.ranked(groups, 2, f"query {query} group")
    pool = (winners[:, None] * 3 + torch.arange(3)).flatten()
    scores, slots = choice[pool].sort(descending=True)
    ids, k = pool[slots], 3
  if isinstance(pair, set):
    # The same two experts can straddle the boundary in either order.
    pair = sorted(pair, key=lambda i: float(scalar[i]), reverse=True)
  if ids[k - 1 : k + 1].tolist() != pair:
    raise a.NumericalConflict(f"query {query}: wrong {role} pair")
  gap = float(scores[k - 1] - scores[k])
  if not 0 < gap <= 1e-6:
    raise a.NumericalConflict(f"query {query}: unconfirmed {role} gap")
  if error is not None:
    end = query - row + chunk.size(1)
    if str(error) != f"ambiguous warm.{end}.{role} cutoff at [{row}]":
      raise error
    note = f"warm.{role}_ids_1: query {query}, IDs {pair}, gap {gap}"
    if note not in getattr(error, "__notes__", ()):
      raise a.NumericalConflict(f"query {query}: missing or inconsistent boundary")


def test_joint_warmup_reconstruction():
  x = torch.ones(1, 64, 48, dtype=torch.float16)
  weight = torch.zeros(12, 48, dtype=torch.float16)
  weight[:, 0] = torch.arange(12) / 32
  bias = torch.zeros(12)
  check = partial(replay_gate, [x], weight, bias, 1e-6)
  groups, experts = check([x])
  assert groups.tolist() == [[[2, 3]] * 64]
  assert experts.tolist() == [[[9, 10, 11]] * 64]
  with pytest.raises(ValueError, match="missing"):
    check([])
  damaged = x.clone()
  damaged[0, 61, 0] *= -1
  with pytest.raises(a.NumericalConflict, match="gate input.*61"):
    check([damaged])
  weight.zero_()
  with pytest.raises(ValueError, match="ambiguous.*group"):
    check([x])


def test_joint_warmup_boundary():
  # The last 63-token chunk spans queries 1984 through 2046.
  terms = {
    "group_ids": torch.tensor([[[0, 1]]]).expand(1, 2047, 2),
    "expert_ids": torch.tensor([[[0, 1, 3]]]).expand(1, 2047, 3),
  }
  chunks = []
  for start in range(0, 2047, 64):
    chunk = {f"{key}_1": ids[:, start : start + 64].clone() for key, ids in terms.items()}
    n = chunk["group_ids_1"].size(1)
    chunk["group_scores"] = torch.tensor([0.875, 0.5, 0.25, 0.0]).expand(n, 4)
    chunk["expert_scores"] = torch.tensor([0.75, 0.625, 0.375, 0.5, 0.25, 0.0]).expand(n, 6)
    chunks.append(chunk)
  check = partial(warmup_assignments, terms, [], [], layer=1)
  check(chunks)
  chunks[-1]["group_ids_1"][0, -1, 1] = 2
  with pytest.raises(a.NumericalConflict, match=r"group_ids_1.*query 2046.*1, 2.*gap 0.25"):
    check(chunks)
  chunks[1]["expert_ids_1"][0, 0, 2] = 2
  with pytest.raises(a.NumericalConflict, match=r"expert_ids_1.*query 64.*3, 2.*gap 0.125"):
    check(chunks)
  chunks[1].pop("expert_scores")
  with pytest.raises(ValueError, match="missing expert_scores"):
    check(chunks)


def warmup_assignments(terms, groups, experts, chunks, *, layer):
  assignments = {}
  conflicts = []
  for role, positions in (("group_ids", groups), ("expert_ids", experts)):
    field = f"{role}_{layer}"
    original = terms[role][:, :2047]
    if any(chunk.get(field) is None for chunk in chunks):
      raise ValueError(f"warm.{field}: missing ranking")
    for i, chunk in enumerate(chunks):
      target = original[:, i * 64 : (i + 1) * 64]
      if chunk[field].shape != target.shape or chunk[field].dtype != torch.long:
        raise a.NumericalConflict(f"warm.{field}: invalid chunk {i}")
    observed = torch.cat([chunk[field] for chunk in chunks], dim=1)
    assert observed.shape == original.shape and observed.size(1) == 2047
    assert original.dtype == torch.long
    changed = (observed != original).any(-1)[0].nonzero().flatten().tolist()
    if changed != positions:
      assert positions == sorted(set(positions))
      query = min(set(changed) ^ set(positions))
      conflicts.append((query, role.removesuffix("_ids"), changed, positions))
    assignments[role] = observed
  if conflicts:
    query, role, changed, positions = min(conflicts, key=lambda entry: entry[0])
    index, offset = divmod(query, 64)
    detail = warmup_boundary(chunks[index], layer, role, index * 64, offset)
    raise a.NumericalConflict(f"{detail}, changed positions {changed}, expected {positions}")
  return assignments


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize(
  "seed,dtype,groups,experts",
  [
    (789, torch.bfloat16, [176, 281], [133, 176, 281, 304, 306, 540, 1589, 1887, 1933]),
    (789, torch.float16, [], [141]),
    (790, torch.bfloat16, None, None),
    (790, torch.float16, None, None),
    (
      791,
      torch.bfloat16,
      [623, 723, 1002, 1040, 1374],
      [171, 623, 723, 863, 1002, 1040, 1251, 1253, 1268, 1374, 1437, 1469, 1517, 1948, 1957],
    ),
    (791, torch.float16, None, None),
  ],
)
@torch.no_grad()
def test_joint_early_warmup(pinned_yarn, seed, dtype, groups, experts):
  _, model, weights, grid = released_decoder(pinned_yarn, dtype, "parameters", seed=seed)
  move_mixture_first(model, weights)
  chunks = []
  observe = partial(observe_warmup, model, chunks, 0)
  if seed == 791 and dtype == torch.float16:
    with pytest.raises(ValueError, match=r"ambiguous warm\.1152\.expert cutoff at \[25\]") as error:
      indexed.released_history(model, observe=observe, seed=seed)
    assert len(chunks) == 17
    (note,) = error.value.__notes__
    assert "expert_ids_0: query 1113" in note and "[8, 6]" in note
    assert 0 < float(note.split("gap ")[1]) <= 1e-6
    return
  ids, pos, mask, _, _ = indexed.released_history(model, observe=observe, seed=seed)
  assert len(chunks) == 32 and mask.all()
  if seed == 790:
    with pytest.raises(ValueError, match=r"ambiguous expert cutoff at \[0, 643\]"):
      warmup_reference(weights, grid, ids, pos, mask)
    return
  terms, _ = warmup_reference(weights, grid, ids, pos, mask)
  check = partial(warmup_assignments, terms, groups, experts, layer=0)
  check(chunks)
  if seed == 789 and dtype == torch.float16:
    for role in ("group_ids_0", "expert_ids_0"):
      damaged = chunks[0].copy()
      values = damaged.pop(role)
      with pytest.raises(ValueError, match=role):
        check([damaged, *chunks[1:]])
      for bad in (values[:, :-1], values.float(), values.roll(1, dims=1)):
        with pytest.raises(a.NumericalConflict, match=role):
          check([{**damaged, role: bad}, *chunks[1:]])


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize(
  "seed,dtype,policy,groups,experts",
  [
    (
      789,
      torch.bfloat16,
      "constructor",
      [278, 713, 1694, 2036],
      [87, 229, 278, 399, 486, 713, 819, 1257, 1260, 1274, 1694, 2036],
    ),
    (
      789,
      torch.bfloat16,
      "parameters",
      [713, 1694],
      [87, 229, 399, 486, 713, 819, 1257, 1260, 1274, 1465, 1694],
    ),
    (
      789,
      torch.bfloat16,
      "whole",
      [186, 278, 713],
      [87, 186, 229, 278, 399, 486, 540, 713, 793, 819, 908, 1257, 1260, 1274, 1292, 1378, 1465],
    ),
    (789, torch.float16, "constructor", None, None),
    (789, torch.float16, "parameters", [513], [513, 908, 937, 1274]),
    (789, torch.float16, "whole", [], [908, 937, 1274]),
    (
      790,
      torch.bfloat16,
      "constructor",
      [212, 929, 1090, 1152, 1862, 2017],
      [197, 212, 273, 306, 371, 698, 929, 1080, 1090, 1115, 1152, 1764, 1862, 2017],
    ),
    (
      790,
      torch.bfloat16,
      "parameters",
      [444, 929, 1090, 1152, 1862, 2017],
      [
        102,
        197,
        273,
        306,
        371,
        444,
        698,
        895,
        929,
        1048,
        1080,
        1090,
        1115,
        1152,
        1764,
        1773,
        1862,
        2017,
      ],
    ),
    (
      790,
      torch.bfloat16,
      "whole",
      [36, 929, 1152, 1862, 2017],
      [
        36,
        102,
        197,
        230,
        273,
        371,
        698,
        929,
        982,
        1048,
        1080,
        1115,
        1152,
        1281,
        1761,
        1764,
        1773,
        1862,
        2017,
      ],
    ),
    (790, torch.float16, "constructor", [1361], [1361]),
    (790, torch.float16, "parameters", [1361], [1361]),
    (790, torch.float16, "whole", [1361, 1862], [1361, 1773, 1862]),
    (
      791,
      torch.bfloat16,
      "constructor",
      [90, 780, 962, 1620],
      [90, 780, 962, 1179, 1229, 1383, 1620, 1756],
    ),
    (
      791,
      torch.bfloat16,
      "parameters",
      [90, 230, 780, 962, 1620],
      [90, 215, 230, 780, 962, 1154, 1179, 1369, 1383, 1620, 1756],
    ),
    (
      791,
      torch.bfloat16,
      "whole",
      [90, 230, 825, 1620],
      [90, 215, 230, 825, 1154, 1179, 1369, 1383, 1440, 1620, 1756],
    ),
    (791, torch.float16, "constructor", [], [1383, 1756]),
    (791, torch.float16, "parameters", [], [1383, 1756]),
    (791, torch.float16, "whole", [], [1383, 1756]),
  ],
)
@torch.no_grad()
def test_joint_warmup(pinned_yarn, seed, dtype, policy, groups, experts):
  _, model, weights, grid = released_decoder(pinned_yarn, dtype, policy, seed=seed)
  paired = seed == 791 and dtype == torch.float16 and policy in ("constructor", "parameters")
  check_warmup(model, weights, grid, seed, dtype, policy, groups, experts, paired=paired)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("policy", ["constructor", "parameters"])
@torch.no_grad()
def test_joint_warmup_native_1383(pinned_yarn, policy, monkeypatch):
  # Keep the original host RNG and require the complete, unambiguous prefix.
  monkeypatch.setitem(globals(), "RoutingDraws", nullcontext)
  _, model, weights, grid = released_decoder(pinned_yarn, torch.float16, policy, seed=791)
  check_warmup(model, weights, grid, 791, torch.float16, policy, [], [1383, 1756])


@pytest.mark.parametrize("query,role,pair", [(1274, "expert", [9, 11]), (1862, "group", [1, 3])])
def test_joint_warmup_hosted_cutoff(query, role, pair):
  x = torch.zeros(1, 64, 48, dtype=torch.float16)
  w = torch.zeros(12, 48)
  bias = torch.zeros(12)
  if role == "expert":
    bias[3], bias[4], bias[9], bias[11] = 0.04, 0.03, 0.01, 0.0099995
  else:
    bias[0], bias[3], bias[9] = 0.04, 0.01, 0.0099995
  check = partial(check_rejected_gate, x, w, bias, query, role)
  check(pair)
  with pytest.raises(a.NumericalConflict, match="pair"):
    check(pair[::-1])
  bias[11 if role == "expert" else 9] -= 1e-5
  with pytest.raises(a.NumericalConflict, match="gap"):
    check(pair)


def test_joint_warmup_reversed_boundary():
  chunk = torch.zeros(1, 64, 48, dtype=torch.float16)
  weight = torch.zeros(12, 48)
  bias = torch.zeros(12)
  bias[3], bias[4], bias[11], bias[9] = 0.04, 0.03, 0.01, 0.0099997
  check = partial(check_rejected_gate, chunk, weight, bias, 1274, "expert", {9, 11})
  error = ValueError("ambiguous warm.1280.expert cutoff at [58]")
  with pytest.raises(a.NumericalConflict, match="boundary"):
    check(error=error)
  scores = (0.5 + bias).expand(64, 12)
  error.add_note(warmup_boundary({"expert_scores": scores}, 1, "expert", 1216, 58))
  check(error=error)
  with pytest.raises(ValueError, match="group"):
    check(error=ValueError("ambiguous warm.1280.group cutoff at [58]"))
  bias[9], bias[11] = 0.01, 0.0099997
  with pytest.raises(a.NumericalConflict, match="boundary"):
    check(error=error)


def test_joint_warmup_dual_819():
  chunk = torch.zeros(1, 64, 48, dtype=torch.float16)
  chunk[0, 51, 0] = 1
  weight = torch.zeros(12, 48)
  weight[9, 0] = 0.015629
  bias = torch.zeros(12)
  bias[3], bias[4], bias[9], bias[11] = 0.04, 0.03, 0.0060933, 0.01
  raw = ambiguous_expert(chunk, weight, bias, 819, [3, 4, 9, 11])
  cast = ambiguous_expert(chunk, weight.half().float(), bias, 819, [3, 4, 11, 9])
  assert raw and cast
  for constructor in (False, True):
    assert rejected_819(chunk, weight, bias, constructor)
  bias[9] -= 1e-4
  with pytest.raises(a.NumericalConflict, match="candidates"):
    rejected_819(chunk, weight, bias, True)


def test_joint_warmup_last_chunk():
  chunk = torch.zeros(1, 63, 48, dtype=torch.float16)
  weight = torch.zeros(12, 48)
  bias = torch.zeros(12)
  bias[5], bias[8], bias[6], bias[3] = 0.04, 0.03, 0.01, 0.0099994
  check = partial(check_rejected_gate, chunk, weight, bias, 2014, "expert")
  check([6, 3])
  with pytest.raises(a.NumericalConflict, match="pair"):
    check([3, 6])
  for length in (62, 64):
    with pytest.raises(ValueError, match="2014"):
      check_rejected_gate(torch.zeros(1, length, 48).half(), weight, bias, 2014, "expert", [6, 3])
  crossed = partial(crossed_2014, chunk, weight.double())
  assert crossed(bias.double())
  bias[3], bias[6] = 0.01, 0.0099994
  assert crossed(bias.double())
  bias[3], bias[6] = 0.0099994, 0.01
  bias[3] -= 1e-5
  assert not crossed(bias.double())
  with pytest.raises(a.NumericalConflict, match="gap"):
    check([6, 3])


def test_joint_warmup_819_margin():
  chunk = torch.zeros(1, 64, 48, dtype=torch.float16)
  weight = torch.zeros(12, 48)
  bias = torch.zeros(12)
  bias[3], bias[4], bias[9], bias[11] = 0.04, 0.03, 0.01, 0.0099995
  check = partial(ambiguous_expert, chunk, weight, bias, 819, [3, 4, 9, 11])
  assert check()
  weight[9, 0] = 1e-5
  chunk[0, 51, 0] = 1
  assert not check()
  with pytest.raises(a.NumericalConflict, match="candidates"):
    ambiguous_expert(chunk, weight, bias, 819, [3, 4, 11, 9])
  with pytest.raises(ValueError, match="819"):
    ambiguous_expert(chunk[:, :51], weight, bias, 819, [3, 4, 9, 11])


def test_joint_warmup_1383_margin():
  row = torch.zeros(1, 64, 48, dtype=torch.float16)
  weight = torch.zeros(12, 48)
  bias = torch.zeros(12)
  bias[6], bias[7], bias[11], bias[9] = 0.04, 0.03, 0.01, 0.0099995
  check = partial(ambiguous_expert, query=1383, expected=[6, 7, 11, 9])
  assert check(row, weight, bias)
  assert check(row, weight.double(), bias.double())
  bias[9] -= 2e-6
  assert not check(row, weight, bias)
  assert not check(row, weight.double(), bias.double())
  with pytest.raises(ValueError, match="missing"):
    check(row[:, :39], weight, bias)
  with pytest.raises(a.NumericalConflict, match="candidates"):
    check(row, weight, bias.roll(1))


def crossed_2014(chunk, weight, bias):
  require_gate_chunk(chunk, 2014)
  scores = scalar_choice(chunk[0, 2014 % 64], weight, bias)
  pair = sorted((6, 3), key=lambda i: float(scores[i]), reverse=True)
  return ambiguous_expert(chunk, weight, bias, 2014, [5, 8, *pair])


def rejected_819(chunk, raw, bias, constructor):
  # Either or both projections may fall inside the strict exclusion interval.
  original = ambiguous_expert(chunk, raw, bias, 819, [3, 4, 9, 11])
  cast = ambiguous_expert(chunk, raw.half().float(), bias, 819, [3, 4, 11, 9])
  assert original or cast
  return original if constructor else cast


def ambiguous_expert(chunk, weight, bias, query, expected):
  require_gate_chunk(chunk, query)
  # Project the entire chunk in the live case, retaining the original batch shape.
  scores = (chunk[0].to(weight) @ weight.T).sigmoid() + bias
  offset = query % 64
  row = scores[offset]
  strength = row.view(4, 3).sort(-1).values[:, -2:].sum(-1)
  groups = a.ranked(strength, 2, f"query {query} group")
  pool = (groups[:, None] * 3 + torch.arange(3)).flatten()
  ids = pool[row[pool].argsort(descending=True)][:4]
  if ids.tolist() != expected:
    raise a.NumericalConflict(f"query {query} candidates")
  last, first_out = expected[-2:]
  gap = float(row[last] - row[first_out])
  scalar = routing.scalar_expert_margin(chunk[0, offset], weight, bias, last, first_out)
  assert 0 < gap and abs(gap - scalar) <= (1e-7 if weight.dtype == torch.float32 else 1e-14)
  return gap <= 1e-6


def compare_warmup(terms, chunks, projected, gate, live, probes):
  changes = []
  for role, target in zip(("group_ids", "expert_ids"), projected, strict=True):
    changed = (terms[role][:, :2047] != target).any(-1)[0].nonzero().flatten().tolist()
    changes.append(changed)
    probes.update(changed)
  assignments = warmup_assignments(terms, changes[0], changes[1], chunks, layer=1)
  for role, target in zip(("group_ids", "expert_ids"), projected, strict=True):
    if not torch.equal(target, assignments[role]):
      query = int((target != assignments[role]).nonzero()[0, 1])
      raise a.NumericalConflict(f"replayed {role} at query {query}")

  # The original T1040 positions are additional scalar probes. They cannot
  # predict which inputs will change on a different reduction backend.
  for query in sorted(probes):
    row = scalar_choice(live[0, query], gate.weight, gate.e_score_correction_bias)
    strength = row.view(4, 3).sort(-1).values[:, -2:].sum(-1)
    selected = a.ranked(strength, 2, "scalar group")
    pool = (selected[:, None] * 3 + torch.arange(3)).flatten()
    picked = pool[a.ranked(row[pool], 3, "scalar expert")]
    assert torch.equal(selected.sort().values, projected[0][0, query])
    assert torch.equal(picked.sort().values, projected[1][0, query])
  return assignments


def check_warmup(model, weights, grid, seed, dtype, policy, groups, experts, *, paired=False):
  chunks = []
  observe = partial(observe_warmup, model, chunks, 1)
  at_819 = seed == 789 and dtype == torch.float16 and policy != "whole"
  source = weights.model.layers[1].mlp.gate
  gate = model.model.layers[1].mlp.gate
  norm = model.model.layers[1].post_attention_layernorm
  assert (norm.weight == 1).all()
  residuals, inputs = [], []
  with (
    norm.register_forward_pre_hook(lambda _, args: residuals.append(args[0].clone())),
    gate.register_forward_pre_hook(lambda _, args: inputs.append(args[0])),
  ):
    try:
      history = indexed.released_history(model, observe=observe, seed=seed)
    except ValueError as error:
      if at_819 and str(error) == "ambiguous warm.832.expert cutoff at [51]":
        assert len(chunks) == 12 and len(inputs) == 13
      elif (
        paired
        and policy == "constructor"
        and str(error) == "ambiguous warm.1408.expert cutoff at [39]"
      ):
        assert len(chunks) == 21 and len(inputs) == 22
      else:
        boundary = {
          (789, "whole"): (1274, "expert", {9, 11}),
          (790, "parameters"): (1862, "group", [1, 3]),
          (790, "constructor"): (2014, "expert", [6, 3]),
        }.get((seed, policy))
        if dtype != torch.float16 or boundary is None:
          raise
        query, role, pair = boundary
        index = query // 64
        assert len(chunks) == index and len(inputs) == index + 1
        check_rejected_gate(
          inputs[index], gate.weight, gate.e_score_correction_bias, query, role, pair, error=error
        )
      history = None
  if at_819:
    # Keep the rounded row fixed and change only the precision of the gate.
    bias = gate.e_score_correction_bias
    raw, cast = source.weight.float(), source.weight.half()
    constructor = policy == "constructor"
    torch.testing.assert_close(gate.weight, raw if constructor else cast, atol=0, rtol=0)
    assert rejected_819(inputs[12], raw, bias, constructor) == (history is None)
    if constructor:
      groups, experts = [513], [513, 819, 908, 937, 1274]
  if paired:
    assert ambiguous_expert(
      inputs[21], gate.weight.float(), gate.e_score_correction_bias, 1383, [6, 7, 11, 9]
    ) == (history is None)
  if history is None:
    return
  ids, pos, mask, _, _ = history
  assert len(chunks) == 32 and mask.all()
  terms, reference_input = warmup_reference(weights, grid, ids, pos, mask)
  projected = replay_gate(
    residuals, gate.weight, gate.e_score_correction_bias, norm.variance_epsilon, inputs
  )
  live = torch.cat(inputs, dim=1)
  assignments = compare_warmup(terms, chunks, projected, gate, live, set(groups) | set(experts))
  if seed == 789 and policy == "whole" and dtype == torch.bfloat16:
    # Keep the same changed positions while corrupting the expert IDs.
    query = int((terms["expert_ids"][:, :2047] != projected[1]).nonzero()[0, 1])
    index, slot = divmod(query, 64)
    modified = chunks.copy()
    modified[index] = chunks[index].copy()
    ids = chunks[index]["expert_ids_1"].clone()
    ids[0, slot] = ids[0, slot].roll(1)
    modified[index]["expert_ids_1"] = ids
    with pytest.raises(a.NumericalConflict, match=f"replayed expert_ids at query {query}"):
      compare_warmup(terms, modified, projected, gate, live, set())

  if policy == "parameters" and seed in (790, 791):
    excluded = (698, 1443) if seed == 790 and dtype == torch.bfloat16 else ()
    check = partial(gate_effects, weights, gate, reference_input, terms, excluded)
    if dtype == torch.float16:
      query = 2014 if seed == 790 else 1383
      args = inputs[query // 64], source.weight, source.e_score_correction_bias
      rejected = (
        crossed_2014(*args) if seed == 790 else ambiguous_expert(*args, query, [6, 7, 11, 9])
      )
      if rejected:
        with pytest.raises(ValueError, match=rf"^ambiguous expert cutoff at \[0, {query}\]$"):
          check(live, assignments)
        return
    effects = check(live, assignments)
    inputs_only = projected_ids(live, source.weight, source.e_score_correction_bias)
    for role, raw, both, rounded in zip(
      ("group_ids", "expert_ids"), inputs_only, projected, WEIGHT_CHANGES[seed, dtype], strict=True
    ):
      target = terms[role][0, :2047]
      left = (raw[0] != target).any(-1)
      right = torch.zeros_like(left)
      right[rounded] = True
      joint = (both[0] != target).any(-1)
      valid = torch.ones_like(left)
      valid[list(excluded)] = False
      counts = (
        int((left & right).sum()),
        int(((left | right) & ~joint & valid).sum()),
        int((joint & ~(left | right) & valid).sum()),
      )
      assert effects[role] == (left.nonzero().flatten().tolist(), rounded, counts)
    if seed == 790 and dtype == torch.float16:
      for damaged in (live[:, :-1], live.float(), torch.full_like(live, torch.nan)):
        with pytest.raises(ValueError, match="gate input"):
          check(damaged, assignments)
      for role, ids_seen in assignments.items():
        with pytest.raises(a.NumericalConflict, match=role):
          check(live, {**assignments, role: ids_seen.roll(1, dims=1)})


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("seed", range(1029, 1037))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_joint_parameter_precision(pinned_yarn, seed, dtype):
  # T1034 uses 1029–1032 for calibration and 1033–1036 for holdout.
  errors, native, exported = joint_request(prepared_inputs(pinned_yarn, seed, dtype))
  if seed == 1033 and dtype == torch.bfloat16:
    assert native == {("expert", 0, 0): ((0, 6, 8), (0, 2, 8))}
    assert not errors and not exported
    return
  if seed == 1029 and dtype == torch.bfloat16:
    common = {("expert", 0, 9): ((6, 9, 10), (6, 8, 10))}
    for path, changes in (("native", native), ("export", exported)):
      expected = {
        **common,
        (path, 0, 0, 8): "changed",
        (path, 1, 0, 8): "changed",
        (path, 1, 0, 9): "changed",
      }
      if path == "native":
        expected[path, 1, 1, 9] = "changed"
      assert changes == expected
    assert not errors
    return
  assert not native and not exported
  check_joint_errors(dtype, errors, parameters_only=True)
  if seed == 1031 and dtype == torch.float16:
    with pytest.raises(ValueError, match="native.3.index_scores_1.relative"):
      check_joint_errors(dtype, errors)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("parameters", [False, True])
def test_joint_limits(pinned_yarn, parameters):
  inputs = (
    prepared_inputs(pinned_yarn, 1031, torch.float16)
    if parameters
    else routed_inputs(pinned_yarn, 807, torch.float16, False)
  )
  errors, native, exported = joint_request(inputs)
  assert not native and not exported and len(errors) == 134
  check_joint_errors(torch.float16, errors, parameters_only=parameters)
  for field, row in errors.items():
    broken = errors.copy()
    del broken[field]
    with pytest.raises(ValueError, match="fields"):
      check_joint_errors(torch.float16, broken, parameters_only=parameters)
    for name, value in (("absolute", 1.0), ("relative", 1.0), ("dtype", "torch.float64")):
      broken[field] = {**row, name: value}
      with pytest.raises(ValueError, match=field):
        check_joint_errors(torch.float16, broken, parameters_only=parameters)
  with pytest.raises(ValueError, match="uncalibrated"):
    check_joint_errors(torch.float32, errors, parameters_only=parameters)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", yarn.LOW_PRECISION)
@pytest.mark.parametrize("seed", range(810, 813))
def test_joint_holdout(pinned_yarn, seed, dtype, cast):
  errors, native, exported = joint_request(routed_inputs(pinned_yarn, seed, dtype, cast))
  if seed == 811 and dtype == torch.bfloat16:
    routes = {
      ("group", 0, 9): ((0, 3), (0, 2)),
      ("expert", 0, 9): ((1, 2, 10), (1, 2, 8)),
    }
    assert native == {**routes, ("native", 0, 0, 9): "changed"}
    assert exported == {**routes, ("export", 0, 0, 9): "changed"}
    assert not errors
    return
  if seed == 812 and dtype == torch.bfloat16:
    assert native == {("expert", 1, 2): ((2, 10, 11), (2, 9, 11))}
    assert not exported and not errors
    return
  assert not native and not exported
  check_joint_errors(dtype, errors)
