"""Joint V3.2 physical key and MoE routing checks on synthetic CPU requests."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy

import attention_numerics as a
import pytest
import test_indexed_numerics as indexed
import test_yarn_numerics as yarn
import torch
from torch.overrides import TorchFunctionMode
from transformers import AutoModelForCausalLM

pinned_yarn = yarn.pinned_yarn
CASE = "mla_routed_yarn_wide"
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


def routed_inputs(pinned, seed, dtype, cast):
  _, _, ids, grid, pos, mask = indexed.sparse_inputs(pinned, seed, 3)
  cfg = a.config(CASE)
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    model.model.layers[1].mlp.gate.e_score_correction_bias.uniform_(-0.04, 0.04)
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


@contextmanager
def native_route(stage, block, tokens):
  observed, rankings, projected = {}, [], []

  class RouterCalls(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      if projected and "expert_ids_1" not in observed and func in (torch.topk, torch.Tensor.topk):
        rankings.append((args[0], out[1]))
      return out

  with ExitStack() as stack, RouterCalls():
    stack.enter_context(
      block.gate.register_forward_pre_hook(lambda _, args: projected.append(args[0]))
    )
    a.observe_mixture(stack, block, tokens, observed)
    yield observed
  if len(projected) != 1:
    raise ValueError(f"{stage}: missing or repeated gate")
  x = projected[0]
  if "dispatch" not in observed:
    raise ValueError(f"{stage}: missing dispatch")
  groups, chosen, scales = a.check_router(
    stage, block, x.flatten(0, 1), observed["router_logits_1"].flatten(0, 1), rankings
  )
  ids, order = chosen.sort(-1)
  torch.testing.assert_close(ids, observed.pop("dispatch"), atol=0, rtol=0)
  torch.testing.assert_close(
    scales.gather(1, order), observed["expert_weights_1"].flatten(0, 1), atol=0, rtol=0
  )
  observed["group_ids_1"] = groups.unflatten(0, tokens.shape)


def route_errors(stage, observed, expected, mask, dtype, changes):
  valid = mask[:, -observed["expert_ids_1"].size(1) :].bool()
  start = mask.size(1) - valid.size(1)
  for role in ("group", "expert"):
    field = f"{role}_ids_1"
    actual, target = observed[field], expected[field]
    assert actual.shape == target.shape and actual.dtype == target.dtype == torch.long
    for row, q in ((actual != target).any(-1) & valid).nonzero().tolist():
      changes[role, row, start + q] = (
        tuple(target[row, q].tolist()),
        tuple(actual[row, q].tolist()),
      )
  if changes:
    return {}
  return {
    f"{stage}.{field}": a.compare_tokens(f"{stage}.{field}", value, expected[field], mask, dtype)
    for field, value in observed.items()
    if not field.endswith("_ids_1")
  }


def native_request(inputs, ends):
  model, weights, ids, grid, pos, mask = inputs
  block = model.model.layers[1].mlp
  cache = a.ObservedCache(model.config)
  history, decisions, errors, changes = {}, {}, {}, {}
  start = 0
  for end in ends:
    stage = f"native.{end}"
    tokens = ids[:, start:end]
    prefix = mask[:, :end].contiguous()
    with pytest.MonkeyPatch.context() as patch:
      indexed.use_rounded_phases(patch, grid)
      expected = a.reference(weights, ids[:, :end], prefix, pos[:, :end], start, include_sdpa=True)
    with (
      indexed.observe_index(model) as (scores, columns),
      native_route(stage, block, tokens) as observed,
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
      )
    )
    errors.update(route_errors(stage, observed, expected, prefix, model.dtype, changes))
    history = {k: v.clone() for k, v in states.items()}
    start = end
  changes.update({key: value for key, value in decisions.items() if value != "overlap"})
  return changes, {} if changes else errors, history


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

  def damaged(stage, block, x, logits, calls):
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
    return check(stage, block, x, logits, calls)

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
