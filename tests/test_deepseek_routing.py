"""Published DeepSeek gate dimensions with synthetic weights and activations."""

import json
import math
from copy import deepcopy
from types import SimpleNamespace
from typing import NamedTuple

import attention_numerics as a
import pytest
import torch
from checkpoint_cohort import unpack_pair
from torch.overrides import TorchFunctionMode
from transformers.models.deepseek_v3 import modeling_deepseek_v3 as v3
from transformers.models.deepseek_v32 import modeling_deepseek_v32 as v32

from llm_dag_tracer.meta_loader import load_config_json


@pytest.fixture(scope="module", autouse=True)
def single_thread():
  previous = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    yield
  finally:
    torch.set_num_threads(previous)


def check_declaration(name: str, raw: dict, cfg) -> None:
  expected = {
    "model_type": "deepseek_v32" if name == "V3.2" else "deepseek_v3",
    "hidden_size": 7168,
    "n_routed_experts": 256,
    "n_group": 8,
    "topk_group": 4,
    "num_experts_per_tok": 8,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
  }
  for key, value in expected.items():
    assert raw[key] == getattr(cfg, key) == value, key
    assert type(raw[key]) is type(getattr(cfg, key)) is type(value), key
  assert cfg.num_local_experts == cfg.n_routed_experts


@pytest.fixture(scope="module")
def router_config(request, tmp_path_factory):
  name = getattr(request, "param", "V3.2")
  raw, _, _ = unpack_pair(tmp_path_factory.mktemp("gate"), "deepseek-ai/DeepSeek-" + name)
  cfg, _ = load_config_json(raw.decode())
  check_declaration(name, json.loads(raw), cfg)
  return cfg


def operands(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  g = torch.Generator().manual_seed(seed)
  weight = torch.randn(256, 7168, generator=g) / math.sqrt(7168)
  bias = torch.empty(256).uniform_(-0.04, 0.04, generator=g)
  return torch.randn(256, 7168, generator=g), weight, bias


def make_gate(cfg, weight, bias):
  cls = v32.DeepseekV32TopkRouter if cfg.model_type == "deepseek_v32" else v3.DeepseekV3TopkRouter
  gate = cls(cfg).eval()
  assert gate.weight.shape == weight.shape == (256, 7168)
  assert (gate.num_group, gate.topk_group, gate.top_k) == (8, 4, 8)
  assert gate.norm_topk_prob is True and gate.routed_scaling_factor == 2.5
  gate.weight = torch.nn.Parameter(weight, requires_grad=False)
  gate.e_score_correction_bias.copy_(bias)
  torch.testing.assert_close(gate.get_buffer("e_score_correction_bias"), bias, rtol=0, atol=0)
  return gate


class Route(NamedTuple):
  logits: torch.Tensor
  groups: torch.Tensor
  experts: torch.Tensor


def reference(x, weight, bias) -> Route:
  logits = x.double() @ weight.double().T
  choice = logits.sigmoid() + bias.double()
  strength = choice.view(-1, 8, 32).sort(-1).values[:, :, -2:].sum(-1)
  groups = a.ranked(strength, 4, "reference group")
  # Rank only the 128 eligible experts, without using the live mask or top-k.
  pool = (groups.unsqueeze(-1) * 32 + torch.arange(32)).flatten(1)
  positions = a.ranked(choice.gather(1, pool), 8, "reference expert")
  experts = pool.gather(1, positions)
  return Route(logits, groups.sort(-1).values, experts.sort(-1).values)


def changed(before: Route, after: Route) -> tuple[list[int], list[int]]:
  def rows(left, right):
    return (left != right).any(-1).nonzero().flatten().tolist()

  return rows(before.groups, after.groups), rows(before.experts, after.experts)


class Rankings(TorchFunctionMode):
  def __init__(self):
    super().__init__()
    self.calls = []
    self.projections = []
    self.biases = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if not args or not isinstance(args[0], torch.Tensor) or a.is_fake(args[0]):
      return out
    aten = torch.ops.aten
    if func in (torch.topk, torch.Tensor.topk, aten.topk.default):
      self.calls.append((args[0], out[1]))
    elif func is aten.linear.default:
      self.projections.append(args[:2])
    elif func is aten.add.Tensor and isinstance(args[1], torch.Tensor):
      self.biases.append(args[1])
    return out


def check_live(cfg, gate, x, calls, output) -> Route:
  logits, scales, ids = output
  groups, chosen, weights = a.check_router(
    cfg.model_type,
    SimpleNamespace(config=cfg, gate=gate),
    x,
    logits,
    calls,
    valid=torch.ones(x.size(0), dtype=torch.bool),
  )
  torch.testing.assert_close(ids, chosen, rtol=0, atol=0, msg="slot IDs")
  torch.testing.assert_close(scales, weights, rtol=0, atol=0, msg="slot weights")
  return Route(logits, groups, ids.sort(-1).values)


def export_gate(gate, x):
  # Export shares storage with its module. Keep the eager control independent.
  program = torch.export.export(deepcopy(gate), (torch.zeros_like(x),), strict=False)
  assert program.graph_signature.parameters == ("weight",)
  assert program.graph_signature.buffers == ("e_score_correction_bias",)
  graph = program.module()
  torch.testing.assert_close(graph.get_parameter("weight"), gate.weight, rtol=0, atol=0)
  torch.testing.assert_close(
    graph.get_buffer("e_score_correction_bias"), gate.e_score_correction_bias, rtol=0, atol=0
  )
  return graph


def replay(cfg, gate, graph, x, calls, eager) -> Route:
  with Rankings() as trace:
    output = graph(x.clone())
  assert len(trace.projections) == len(trace.biases) == 1, "export operands"
  activation, weight = trace.projections[0]
  torch.testing.assert_close(activation, x.float(), rtol=0, atol=0, msg="projection input")
  torch.testing.assert_close(weight, gate.weight.float(), rtol=0, atol=0, msg="projection weight")
  torch.testing.assert_close(
    trace.biases[0], gate.e_score_correction_bias, rtol=0, atol=0, msg="selection bias"
  )
  live = check_live(cfg, gate, x, trace.calls, output)
  torch.testing.assert_close(trace.calls, calls, rtol=0, atol=0, msg="ranking inputs and IDs")
  torch.testing.assert_close(output, eager, rtol=0, atol=0, msg="export outputs")
  return live


def measure(cfg, gate, x) -> Route:
  with Rankings() as trace:
    output = gate(x)
  check_live(cfg, gate, x, trace.calls, output)
  live = replay(cfg, gate, export_gate(gate, x), x, trace.calls, output)
  target = reference(x, gate.weight, gate.e_score_correction_bias)
  assert changed(target, live) == ([], [])
  torch.testing.assert_close(live.logits.double(), target.logits, rtol=0, atol=2e-5)
  # The bias selects experts but must not affect their contributions.
  _, scales, ids = output
  selected = target.logits.sigmoid().gather(1, ids)
  expected = 2.5 * selected / selected.sum(-1, keepdim=True)
  torch.testing.assert_close(scales.double(), expected, rtol=0, atol=1e-6)
  return live


@pytest.mark.parametrize("router_config", ["V3", "R1", "V3.2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_full_router_native(router_config, dtype):
  x, weight, bias = operands(791)
  original = reference(x, weight, bias)
  gate = make_gate(router_config, weight.to(dtype), bias)
  route = measure(router_config, gate, x.to(dtype))
  groups, experts = changed(original, route)
  assert groups == ([19, 224, 240, 255] if dtype == torch.bfloat16 else [])
  assert experts == (
    [19, 35, 54, 103, 130, 133, 139, 224, 228, 240, 247, 255] if dtype == torch.bfloat16 else []
  )


def test_full_router_faults(router_config):
  x, weight, bias = operands(791)
  gate = make_gate(router_config, weight, bias)
  with Rankings() as trace:
    logits, scales, ids = gate(x)
  calls = trace.calls
  check_live(router_config, gate, x, calls, (logits, scales, ids))
  with pytest.raises(ValueError, match="missing MoE topk"):
    check_live(router_config, gate, x, calls[:-1], (logits, scales, ids))
  masked, picks = calls[-1]
  bad = masked.clone()
  bad[0, int(torch.isneginf(masked[0]).nonzero()[0, 0])] = 0
  with pytest.raises(a.NumericalConflict, match="candidate_scores"):
    check_live(router_config, gate, x, [*calls[:-1], (bad, picks)], (logits, scales, ids))
  biased = (logits.sigmoid() + bias).gather(1, ids)
  biased = biased / biased.sum(-1, keepdim=True) * 2.5
  for wrong in (biased, scales.roll(1, 1)):
    with pytest.raises(AssertionError, match="slot weights"):
      check_live(router_config, gate, x, calls, (logits, wrong, ids))
  with pytest.raises(AssertionError, match="slot IDs"):
    check_live(router_config, gate, x, calls, (logits, scales, ids.roll(1, 1)))


def expert_boundary(route: Route, bias, row: int, last: int, first_out: int) -> float:
  scores = route.logits[row].sigmoid() + bias
  eligible = torch.isin(torch.arange(256) // 32, route.groups[row])
  values, order = scores.masked_fill(~eligible, -torch.inf).sort(descending=True)
  assert order[7:9].tolist() == [last, first_out], "expert boundary IDs"
  return (values[7] - values[8]).item()


def test_full_router_isolated_casts(router_config):
  x, weight, bias = operands(791)
  original = reference(x, weight, bias)
  inputs = measure(router_config, make_gate(router_config, weight, bias), x.half())
  params = measure(router_config, make_gate(router_config, weight.half(), bias), x)
  both = measure(router_config, make_gate(router_config, weight.half(), bias), x.half())
  assert changed(original, both) == ([], [])
  assert changed(original, inputs) == ([85], [85])
  assert changed(original, params) == ([], [148])
  assert original.groups[85].tolist() == [1, 2, 3, 6]
  assert inputs.groups[85].tolist() == [1, 3, 5, 6]
  assert original.experts[85].tolist() == [50, 67, 80, 110, 124, 199, 201, 209]
  assert inputs.experts[85].tolist() == [50, 110, 124, 176, 193, 199, 201, 209]
  assert original.experts[148].tolist() == [9, 12, 52, 66, 67, 72, 139, 149]
  assert params.experts[148].tolist() == [9, 12, 52, 67, 72, 139, 140, 149]
  assert expert_boundary(original, bias, 148, 66, 140) == pytest.approx(1.15242444e-6, abs=1e-13)
  for route in (original, inputs, params, both):
    strength = (route.logits[85].sigmoid() + bias).view(8, 32).sort(-1).values[:, -2:].sum(-1)
    values, order = strength.sort(descending=True)
    assert order[3:5].tolist() == ([5, 2] if route is inputs else [2, 5])
    assert values[3] - values[4] > 1e-6
    last, first_out = (140, 66) if route is params else (66, 140)
    assert expert_boundary(route, bias, 148, last, first_out) > 1e-6
  with pytest.raises(AssertionError, match="boundary IDs"):
    expert_boundary(original, bias, 148, 140, 66)


def classify(before: Route, after: Route) -> tuple[list[int], list[int], list[int]]:
  groups, experts = map(set, changed(before, after))
  return sorted(groups - experts), sorted(groups & experts), sorted(experts - groups)


@pytest.mark.parametrize("seed", range(791, 797))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_full_router_seed_changes(router_config, seed, dtype):
  x, weight, bias = operands(seed)
  original = reference(x, weight, bias)
  route = measure(router_config, make_gate(router_config, weight.to(dtype), bias), x.to(dtype))
  group_only, both, expert_only = classify(original, route)
  if dtype == torch.float16:
    assert not group_only and not both
    assert expert_only == {792: [42], 793: [112], 795: [74]}.get(seed, [])
  else:
    assert group_only == ([220] if seed == 794 else [])
    assert both == ([19, 224, 240, 255], [], [210], [], [214], [120, 170])[seed - 791]
    assert (
      expert_only
      == (
        [35, 54, 103, 130, 133, 139, 228, 247],
        [16, 118],
        [156],
        [21, 69, 99, 120, 148, 150, 223],
        [32, 47, 58, 74, 130],
        [24, 239],
      )[seed - 791]
    )
    if seed == 794:
      assert original.groups[220].tolist() == [0, 2, 3, 4]
      assert route.groups[220].tolist() == [1, 2, 3, 4]
      assert route.experts[220].tolist() == [92, 120, 122, 128, 129, 133, 145, 155]


def boundary_bias(boundary: str, gap: float) -> torch.Tensor:
  # With zero logits, bias alone sets the fourth group and eighth expert margins.
  bias = torch.zeros(8, 32)
  bias[:4, :2] = torch.tensor([0.04, 0.03, 0.02, 0.01]).unsqueeze(1)
  if boundary == "group":
    bias[4, :2] = 0.01
    bias[4, 1] -= gap
  else:
    bias[0, 2] = 0.01 - gap
  return bias.flatten()


@pytest.mark.parametrize("boundary", ["group", "expert"])
def test_full_router_ambiguous(router_config, boundary):
  x, weight, _ = operands(791)
  x = torch.zeros_like(x[:1])
  for gap in (5e-7, 2e-6):
    bias = boundary_bias(boundary, gap)
    gate = make_gate(router_config, weight, bias)
    if gap < 1e-6:
      with pytest.raises(ValueError, match=rf"ambiguous reference {boundary} cutoff at \[0\]"):
        reference(x, weight, bias)
      with pytest.raises(ValueError, match=rf"ambiguous deepseek_v32\.{boundary} cutoff at \[0\]"):
        measure(router_config, gate, x)
      graph = export_gate(gate, x)
      with Rankings() as trace:
        eager = gate(x)
      with pytest.raises(ValueError, match=rf"ambiguous deepseek_v32\.{boundary} cutoff at \[0\]"):
        replay(router_config, gate, graph, x, trace.calls, eager)
    else:
      live = measure(router_config, gate, x)
      assert live.groups.tolist() == [[0, 1, 2, 3]]
      assert live.experts.tolist() == [[0, 1, 32, 33, 64, 65, 96, 97]]


def test_full_router_export_faults(router_config):
  x, weight, bias = operands(791)
  x = x.half()
  gate = make_gate(router_config, weight.half(), bias)
  graph = export_gate(gate, x)
  with Rankings() as trace:
    eager = gate(x)
  replay(router_config, gate, graph, x, trace.calls, eager)
  with pytest.raises(AssertionError, match="ranking inputs"):
    wrong = [(trace.calls[0][0].roll(1, 0), trace.calls[0][1]), *trace.calls[1:]]
    replay(router_config, gate, graph, x, wrong, eager)
  with pytest.raises(AssertionError, match="export outputs"):
    replay(router_config, gate, graph, x, trace.calls, (eager[0], eager[1].roll(1, 1), eager[2]))
  parameter = graph.get_parameter("weight")
  parameter[0, 0] += 0.1
  with pytest.raises(AssertionError, match="projection weight"):
    replay(router_config, gate, graph, x, trace.calls, eager)
  parameter.copy_(gate.weight)
  graph.get_buffer("e_score_correction_bias")[0] += 0.01
  with pytest.raises(AssertionError, match="selection bias"):
    replay(router_config, gate, graph, x, trace.calls, eager)
