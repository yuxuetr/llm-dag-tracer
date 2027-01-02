"""Published DeepSeek gate dimensions with synthetic weights and activations."""

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple

import attention_numerics as a
import pytest
import torch
from checkpoint_cohort import unpack_pair
from torch.overrides import TorchFunctionMode
from transformers import AutoModelForCausalLM
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2TopkRouter
from transformers.models.deepseek_v3 import modeling_deepseek_v3 as v3
from transformers.models.deepseek_v32 import modeling_deepseek_v32 as v32

from llm_dag_tracer.meta_loader import load_config_json
from llm_dag_tracer.repo_probe import read_indexed_safetensors


@pytest.fixture(scope="module", autouse=True)
def single_thread():
  previous = torch.get_num_threads()
  torch.set_num_threads(1)
  try:
    yield
  finally:
    torch.set_num_threads(previous)


def check_declaration(name: str, raw: dict, cfg) -> None:
  if name in ("V2", "V2-Lite"):
    lite = name == "V2-Lite"
    expected = {
      "model_type": "deepseek_v2",
      "hidden_size": 2048 if lite else 5120,
      "n_routed_experts": 64 if lite else 160,
      "n_shared_experts": 2,
      "moe_intermediate_size": 1408 if lite else 1536,
      "hidden_act": "silu",
      "n_group": 1 if lite else 8,
      "topk_group": 1 if lite else 3,
      "num_experts_per_tok": 6,
      "scoring_func": "softmax",
      "topk_method": "greedy" if lite else "group_limited_greedy",
      "norm_topk_prob": False,
      "routed_scaling_factor": 1.0 if lite else 16.0,
    }
    assert "num_experts" not in raw and cfg.num_experts == cfg.n_routed_experts
    assert "mlp_bias" not in raw and cfg.mlp_bias is False
  else:
    assert cfg.num_local_experts == cfg.n_routed_experts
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


@pytest.fixture(scope="module")
def router_config(request, tmp_path_factory):
  name = getattr(request, "param", "V3.2")
  raw, _, _ = unpack_pair(tmp_path_factory.mktemp("gate"), "deepseek-ai/DeepSeek-" + name)
  cfg, _ = load_config_json(raw.decode())
  check_declaration(name, json.loads(raw), cfg)
  return cfg


def normal_blocks(shape, *, generator):
  # Match the scalar Box-Muller pairing in PyTorch's NormalFill16.
  # Evaluate transcendental functions in double before rounding to FP32
  # so AVX2 approximations cannot change the FP16 boundary operands.
  pairs = torch.rand(shape, generator=generator, dtype=torch.float32).view(-1, 2, 8)
  radius = (-2 * (1 - pairs[:, 0].double()).log().float()).double().sqrt().float()
  angle = (pairs[:, 1].double() * math.tau).float().double()
  return torch.stack((radius * angle.cos().float(), radius * angle.sin().float()), 1).view(shape)


def operands(seed: int, *, normal=normal_blocks) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  g = torch.Generator().manual_seed(seed)
  weight = normal((256, 7168), generator=g) / math.sqrt(7168)
  bias = torch.empty(256).uniform_(-0.04, 0.04, generator=g)
  return normal((256, 7168), generator=g), weight, bias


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
    self.additions = []
    self.softmaxes = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if not args or not isinstance(args[0], torch.Tensor) or a.is_fake(args[0]):
      return out
    aten = torch.ops.aten
    if func in (torch.topk, torch.Tensor.topk, aten.topk.default):
      self.calls.append((args[0], out[1]))
    elif func is aten.softmax.int:
      self.softmaxes.append((args[0], out))
    elif func is aten.linear.default:
      self.projections.append(args[:2])
    elif func is aten.add.Tensor and isinstance(args[1], torch.Tensor):
      self.additions.append(args[:2])
    return out


def check_live(cfg, gate, x, calls, output) -> Route:
  logits, scales, ids = output
  try:
    groups, chosen, weights = a.check_router(
      cfg.model_type,
      SimpleNamespace(config=cfg, gate=gate),
      x,
      logits,
      calls,
      valid=torch.ones(x.size(0), dtype=torch.bool),
    )
  except ValueError as error:
    # Only the failing path needs to fingerprint the full gate.
    if str(error).startswith("ambiguous ") and len(calls) == 3:
      for stage, k, (scores, _) in (
        ("group", cfg.topk_group, calls[1]),
        ("expert", cfg.num_experts_per_tok, calls[2]),
      ):
        values, indices = scores.sort(-1, descending=True)
        gaps = values[:, k - 1] - values[:, k]
        rows = (gaps <= 1e-6).nonzero()
        if not rows.numel():
          continue
        row = int(rows[0, 0])
        evidence = {
          "stage": stage,
          "row": row,
          "gap": gaps[row].item(),
          "ids": indices[row, k - 1 : k + 1].tolist(),
          "scores": values[row, k - 1 : k + 1].tolist(),
        }
        for name, tensor in (
          ("input", x[row]),
          ("weight", gate.weight),
          ("bias", gate.e_score_correction_bias),
        ):
          data = tensor.detach().contiguous().view(torch.uint8).numpy()
          evidence[name] = {"dtype": str(tensor.dtype), "sha256": hashlib.sha256(data).hexdigest()}
        error.add_note(json.dumps(evidence))
        break
    raise
  torch.testing.assert_close(ids, chosen, rtol=0, atol=0, msg="slot IDs")
  torch.testing.assert_close(scales, weights, rtol=0, atol=0, msg="slot weights")
  return Route(logits, groups, ids.sort(-1).values)


def export_gate(gate, x):
  # Export shares storage with its module. Keep the eager control independent.
  program = torch.export.export(deepcopy(gate), (torch.zeros_like(x),), strict=False)
  assert program.graph_signature.parameters == ("weight",)
  buffers = () if isinstance(gate, DeepseekV2TopkRouter) else ("e_score_correction_bias",)
  assert program.graph_signature.buffers == buffers
  graph = program.module()
  torch.testing.assert_close(graph.get_parameter("weight"), gate.weight, rtol=0, atol=0)
  for name in buffers:
    torch.testing.assert_close(graph.get_buffer(name), gate.get_buffer(name), rtol=0, atol=0)
  return graph


def replay(cfg, gate, graph, x, calls, eager) -> Route:
  with Rankings() as trace:
    output = graph(x.clone())
  assert len(trace.projections) == 1, "export projection"
  activation, weight = trace.projections[0]
  torch.testing.assert_close(activation, x.float(), rtol=0, atol=0, msg="projection input")
  torch.testing.assert_close(weight, gate.weight.float(), rtol=0, atol=0, msg="projection weight")
  if cfg.model_type == "deepseek_v2":
    assert len(trace.softmaxes) == 1 and not trace.additions, "V2 export operands"
    logits = output[0]
    torch.testing.assert_close(
      trace.softmaxes[0], (logits, logits.softmax(-1)), rtol=0, atol=0, msg="global softmax"
    )
    live, _ = check_v2(gate, x, trace.calls, output)
  else:
    assert len(trace.additions) == 1 and not trace.softmaxes, "V3 export operands"
    torch.testing.assert_close(
      trace.additions[0][1], gate.e_score_correction_bias, rtol=0, atol=0, msg="selection bias"
    )
    live = check_live(cfg, gate, x, trace.calls, output)
  assert len(trace.calls) == len(calls), "ranking inputs missing or extra"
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


def scalar_expert_margin(row, weight, bias, last: int, first_out: int) -> float:
  # Normal draws can differ across CPU builds even with the same seed.
  inputs = row.tolist()

  def score(i):
    logit = math.sumprod(inputs, weight[i].tolist())
    return 1 / (1 + math.exp(-logit)) + bias[i].item()

  return score(last) - score(first_out)


def scalar_v2_group_margin(row, weight) -> float:
  if weight.size(0) != 160:
    raise ValueError("expected 160 V2 experts")
  inputs = row.tolist()
  logits = [math.sumprod(inputs, w.tolist()) for w in weight]
  peak = max(logits)
  mass = [math.exp(v - peak) for v in logits]
  winners = sorted((max(mass[i : i + 20]) for i in range(0, 160, 20)), reverse=True)
  return (winners[2] - winners[3]) / math.fsum(mass)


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
  gap = scalar_expert_margin(x[148], weight, bias, 66, 140)
  assert expert_boundary(original, bias, 148, 66, 140) == pytest.approx(gap, abs=1e-13)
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


def v2_operands(cfg, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
  g = torch.Generator().manual_seed(seed)
  weight = torch.randn(cfg.num_experts, cfg.hidden_size, generator=g) / math.sqrt(cfg.hidden_size)
  return torch.randn(256, cfg.hidden_size, generator=g), weight


def make_v2_gate(cfg, weight):
  gate = DeepseekV2TopkRouter(cfg).eval()
  assert gate.weight.shape == weight.shape == (gate.num_experts, gate.hidden_dim)
  assert (gate.num_group, gate.topk_group, gate.top_k) == (cfg.n_group, cfg.topk_group, 6)
  assert gate.topk_method == cfg.topk_method
  assert gate.routed_scaling_factor == cfg.routed_scaling_factor
  assert not list(gate.buffers())
  gate.weight = torch.nn.Parameter(weight, requires_grad=False)
  return gate


def v2_selection(logits: torch.Tensor) -> tuple[Route, dict[str, torch.Tensor]]:
  # Sort the eligible pool directly, independently of topk and the live zero mask.
  scores = logits.softmax(-1)
  gaps = {}
  pool = torch.arange(scores.size(1)).expand_as(scores)
  groups = pool[:, :0]
  if scores.size(1) == 160:
    strength = scores.view(-1, 8, 20).sort(-1).values[:, :, -1]
    values, order = strength.sort(-1, descending=True)
    gaps["group"] = values[:, 2] - values[:, 3]
    groups = order[:, :3].sort(-1).values
    pool = (groups.unsqueeze(-1) * 20 + torch.arange(20)).flatten(1)
  else:
    assert scores.size(1) == 64
  values, order = scores.gather(1, pool).sort(-1, descending=True)
  gaps["expert"] = values[:, 5] - values[:, 6]
  experts = pool.gather(1, order[:, :6]).sort(-1).values
  return Route(logits, groups, experts), gaps


def check_v2(gate, x, calls, output):
  logits, weights, ids = output
  grouped = gate.topk_method == "group_limited_greedy"
  if len(calls) != (2 if grouped else 1):
    raise ValueError("V2 ranking count")
  projection = torch.nn.functional.linear(x.float(), gate.weight.float())
  torch.testing.assert_close(logits, projection, rtol=0, atol=0, msg="V2 projection")
  route, gaps = v2_selection(logits)
  scores = logits.softmax(-1)
  candidates = scores
  if grouped:
    strength, winners = calls[0]
    expected = scores.view(-1, 8, 20).amax(-1)
    torch.testing.assert_close(strength, expected, rtol=0, atol=0, msg="group scores")
    torch.testing.assert_close(
      winners.sort(-1).values, route.groups, rtol=0, atol=0, msg="group IDs"
    )
    allowed = (torch.arange(160) // 20 == winners.unsqueeze(-1)).any(1)
    candidates = torch.where(allowed, scores, 0.0)
  actual, chosen = calls[-1]
  torch.testing.assert_close(actual, candidates, rtol=0, atol=0, msg="candidate scores")
  torch.testing.assert_close(
    chosen.sort(-1).values, route.experts, rtol=0, atol=0, msg="expert IDs"
  )
  torch.testing.assert_close(ids, chosen, rtol=0, atol=0, msg="slot IDs")
  expected = scores.gather(1, ids) * gate.routed_scaling_factor
  torch.testing.assert_close(weights, expected, rtol=0, atol=0, msg="slot weights")
  return route, gaps


def v2_ambiguities(original, rounded, live) -> dict[str, list[int]]:
  issues = {}
  shape = original[0].logits.shape
  required = {"group", "expert"} if shape[1] == 160 else {"expert"}
  for path, (route, gaps) in zip(("original", "rounded", "live"), (original, rounded, live)):
    if route.logits.shape != shape or set(gaps) != required:
      raise ValueError(f"incomplete {path} cutoffs")
    for kind, gap in gaps.items():
      if gap.shape != (shape[0],):
        raise ValueError(f"incomplete {path} {kind} gap")
      if not torch.isfinite(gap).all():
        raise ValueError(f"nonfinite {path} {kind} gap")
      rows = (gap <= 1e-6).nonzero().flatten().tolist()
      if rows:
        issues[f"{path} {kind}"] = rows
  return issues


def compare_v2(original, rounded, live, *, excluded=()) -> tuple[list[int], list[int]]:
  issues = v2_ambiguities(original, rounded, live)
  # Diagnostic runs must account for exactly the union, even when only one path is close.
  omitted = {row for rows in issues.values() for row in rows}
  if sorted(omitted) != list(excluded):
    raise ValueError(f"ambiguous V2 cutoffs {issues}, requested exclusions {excluded}")

  def eligible_changes(reference):
    groups, experts = changed(reference, live[0])
    return sorted(set(groups) - omitted), sorted(set(experts) - omitted)

  conflicts = eligible_changes(rounded[0])
  assert conflicts == ([], []), f"rounded FP64 disagreement {conflicts}"
  return eligible_changes(original[0])


def measure_v2(cfg, x, weight, dtype):
  gate = make_v2_gate(cfg, weight.to(dtype))
  inputs = x.to(dtype)
  with Rankings() as trace:
    output = gate(inputs)
  live = check_v2(gate, inputs, trace.calls, output)
  replay(cfg, gate, export_gate(gate, inputs), inputs, trace.calls, output)
  original = v2_selection(x.double() @ weight.double().T)
  rounded = v2_selection(inputs.double() @ gate.weight.double().T)
  ref = rounded[0].logits
  torch.testing.assert_close(live[0].logits.double(), ref, rtol=0, atol=2e-5)
  selected = (ref.gather(1, output[2]) - ref.logsumexp(-1, keepdim=True)).exp()
  torch.testing.assert_close(
    output[1].double(), selected * cfg.routed_scaling_factor, rtol=2e-5, atol=0
  )
  return original, rounded, live


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("seed", range(791, 797))
def test_full_router_v2_seed_changes(router_config, dtype, seed):
  x, weight = v2_operands(router_config, seed)
  runs = measure_v2(router_config, x, weight, dtype)
  lite = router_config.topk_method == "greedy"
  if lite:
    assert all(route.groups.size(1) == 0 and set(gaps) == {"expert"} for route, gaps in runs)
    excluded = {791: [250], 792: [141]}.get(seed, [])
  else:
    excluded = {791: [98], 792: [181], 795: [126]}.get(seed, [])
    if dtype == torch.float16:
      excluded += {791: [122, 215], 794: [69]}.get(seed, [])
  if excluded:
    with pytest.raises(ValueError, match="ambiguous V2"):
      compare_v2(*runs)

  groups, experts = compare_v2(*runs, excluded=excluded)
  if dtype == torch.float32:
    assert not groups and not experts
  elif dtype == torch.float16:
    assert groups == ([30] if not lite and seed == 793 else [])
    changes = {791: [86]} if lite else {791: [232], 793: [30], 794: [90]}
    assert experts == changes.get(seed, [])
  elif lite:
    assert not groups
    assert (
      experts
      == ([4, 38, 150, 157], [5, 237, 240], [3, 218], [2, 224, 237], [248], [14, 81, 234, 255])[
        seed - 791
      ]
    )
  else:
    assert (
      groups
      == ([37, 111], [9, 89, 96], [30, 148], [151], [158], [29, 112, 120, 164, 191])[seed - 791]
    )
    assert (
      experts
      == (
        [13, 37, 54, 55, 111, 205, 232],
        [9, 82, 89, 96],
        [7, 10, 30, 148],
        [8, 151],
        [158],
        [29, 112, 120, 130, 158, 164, 191],
      )[seed - 791]
    )


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
def test_full_router_v2_faults(router_config):
  x, weight = v2_operands(router_config, 793)
  gate = make_v2_gate(router_config, weight)
  with Rankings() as trace:
    output = gate(x)
  logits, scales, ids = output
  calls = trace.calls
  check_v2(gate, x, calls, output)
  for bad in (calls[:-1], [*calls, calls[-1]]):
    with pytest.raises(ValueError, match="V2 ranking count"):
      check_v2(gate, x, bad, output)
  if gate.topk_method == "group_limited_greedy":
    _, groups = calls[0]
    with pytest.raises(AssertionError, match="group IDs"):
      check_v2(gate, x, [(calls[0][0], groups.roll(1, 0)), calls[1]], output)
    wrong = logits.softmax(-1).view(-1, 8, 20).sum(-1)
    with pytest.raises(AssertionError, match="group scores"):
      check_v2(gate, x, [(wrong, groups), calls[1]], output)
    masked, _ = calls[-1]
    with pytest.raises(AssertionError, match="candidate scores"):
      check_v2(gate, x, [calls[0], (masked.masked_fill(masked == 0, -torch.inf), ids)], output)
  with pytest.raises(AssertionError, match="expert IDs"):
    check_v2(gate, x, [*calls[:-1], (calls[-1][0], ids.roll(1, 0))], output)
  with pytest.raises(AssertionError, match="slot IDs"):
    check_v2(gate, x, calls, (logits, scales, ids.roll(1, 1)))
  normalized = scales / scales.sum(-1, keepdim=True) * gate.routed_scaling_factor
  with pytest.raises(AssertionError, match="slot weights"):
    check_v2(gate, x, calls, (logits, normalized, ids))


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
def test_full_router_v2_export_faults(router_config):
  x, weight = v2_operands(router_config, 793)
  x = x.bfloat16()
  gate = make_v2_gate(router_config, weight.bfloat16())
  graph = export_gate(gate, x)
  with Rankings() as trace:
    eager = gate(x)
  calls = trace.calls
  replay(router_config, gate, graph, x, calls, eager)
  with pytest.raises(AssertionError, match="ranking inputs"):
    replay(router_config, gate, graph, x, calls[:-1], eager)
  with pytest.raises(AssertionError, match="export outputs"):
    replay(router_config, gate, graph, x, calls, (eager[0], eager[1].roll(1, 1), eager[2]))
  graph.get_parameter("weight")[0, 0] += 0.5
  with pytest.raises(AssertionError, match="projection weight"):
    replay(router_config, gate, graph, x, calls, eager)
  assert torch.equal(gate.weight, weight.bfloat16())
  graph.get_parameter("weight").copy_(gate.weight)
  softmax = next(node for node in graph.graph.nodes if node.target is torch.ops.aten.softmax.int)
  softmax.update_arg(1, 0)
  graph.recompile()
  with pytest.raises(AssertionError, match="global softmax"):
    replay(router_config, gate, graph, x, calls, eager)


@pytest.mark.parametrize("router_config", ["V2"], indirect=True)
@pytest.mark.parametrize(("seed", "row"), [(792, 181), (795, 126)])
def test_full_router_v2_batch_cutoffs(router_config, seed, row):
  x, weight = v2_operands(router_config, seed)
  gap = scalar_v2_group_margin(x[row], weight)
  assert 0 < gap <= 1e-6
  for size in (256, 32, 16, 8, 4, 2, 1):
    i = row % size
    block = x[row - i : row - i + size]
    original, rounded, live = measure_v2(router_config, block, weight, torch.float32)
    assert torch.equal(block[i], x[row])
    assert original[1]["group"][i].item() == pytest.approx(gap, abs=1e-13)
    with pytest.raises(ValueError, match="original group"):
      compare_v2(original, rounded, live)
    issues = v2_ambiguities(original, rounded, live)
    assert issues["original group"] == issues["rounded group"] == [i]
    assert issues.get("live group", []) == ([i] if live[1]["group"][i] <= 1e-6 else [])

    # Hold the projection fixed while changing softmax precision in each direction.
    ref, observed = original[0], live[0]
    once, _ = v2_selection(ref.logits.float())
    promoted, _ = v2_selection(observed.logits.double())
    assert changed(ref, once) == changed(observed, promoted) == ([], [])
    if seed == 792:
      assert ref.groups[i].tolist() == [1, 2, 4]
      assert ref.experts[i].tolist() == [34, 36, 49, 53, 85, 86]
      assert ref.logits[i, 34] > ref.logits[i, 8]
      assert issues["live group"] == [i]
      # BLAS implementations can accumulate the same dot products in different orders.
      if observed.logits[i, 8] > observed.logits[i, 34]:
        assert observed.groups[i].tolist() == [0, 2, 4]
        assert observed.experts[i].tolist() == [8, 14, 17, 49, 53, 86]
      else:
        assert changed(ref, observed) == ([], [])
    else:
      assert ref.groups[i].tolist() == [4, 5, 6]
      assert ref.experts[i].tolist() == [83, 91, 105, 115, 130, 133]
      assert changed(ref, observed) == ([], [])


@pytest.mark.parametrize("path", ["original", "rounded", "live"])
@pytest.mark.parametrize("kind", ["group", "expert"])
def test_full_router_v2_strict_cutoffs(path, kind):
  x = torch.arange(160, dtype=torch.float64).view(1, -1)
  runs = {name: v2_selection(x / 20) for name in ("original", "rounded", "live")}
  gap = runs[path][1][kind]
  gap.fill_(1e-6)
  assert v2_ambiguities(*runs.values()) == {f"{path} {kind}": [0]}
  with pytest.raises(ValueError, match=f"{path} {kind}"):
    compare_v2(*runs.values())
  gap.fill_(1.000001e-6)
  assert compare_v2(*runs.values()) == ([], [])
  gap.fill_(torch.nan)
  with pytest.raises(ValueError, match=f"{path} {kind}"):
    compare_v2(*runs.values())
  runs[path][1][kind] = gap[:0]
  with pytest.raises(ValueError, match=f"incomplete {path}"):
    compare_v2(*runs.values())
  del runs[path][1][kind]
  with pytest.raises(ValueError, match=f"incomplete {path}"):
    compare_v2(*runs.values())


def test_full_router_v2_exclusion_faults():
  logits = torch.arange(160, dtype=torch.float64).expand(3, -1) / 20
  original, rounded, live = (v2_selection(logits) for _ in range(3))
  original[1]["group"][0] = 0
  rounded[1]["expert"][0] = 0
  live[1]["expert"][1] = 0
  live[0].experts[:2, 0] = 0
  for wrong in ([0], [0, 0, 1], [0, 1, 2]):
    with pytest.raises(ValueError, match="ambiguous V2"):
      compare_v2(original, rounded, live, excluded=wrong)
  assert compare_v2(original, rounded, live, excluded=[0, 1]) == ([], [])
  live[0].experts[2, 0] = 0
  with pytest.raises(AssertionError, match="rounded FP64"):
    compare_v2(original, rounded, live, excluded=[0, 1])


def check_gate_inventory(raw: dict, gates: dict, native, prepared) -> None:
  first, stop = raw["first_k_dense_replace"], raw["num_hidden_layers"]
  extra = raw.get("num_nextn_predict_layers", 0)
  experts = raw["n_routed_experts"]
  params, buffers, headers = set(), set(), set()
  for i in range(first, stop + extra):
    prefix = f"model.layers.{i}.mlp.gate."
    expected = {"weight": ("bfloat16", [experts, raw["hidden_size"]])}
    if raw["model_type"] != "deepseek_v2":
      expected["e_score_correction_bias"] = ("float32", [experts])
    for leaf, (dtype, shape) in expected.items():
      key = prefix + leaf
      headers.add(key)
      assert key in gates and (gates[key].dtype, gates[key].shape) == (dtype, shape), key
      if i >= stop:
        continue
      (params if leaf == "weight" else buffers).add(key)
  assert set(gates) == headers
  for model, matrix_dtype in ((native, torch.float32), (prepared, torch.bfloat16)):
    for named, keys, dtype in (
      (model.named_parameters(), params, matrix_dtype),
      (model.named_buffers(), buffers, torch.float32),
    ):
      observed = {k: v for k, v in named if ".mlp.gate." in k}
      assert set(observed) == keys
      for key, tensor in observed.items():
        assert tensor.is_meta and tensor.dtype == dtype, key
        assert list(tensor.shape) == gates[key].shape, key


@pytest.mark.parametrize(
  "name, count", [("V2-Lite", 26), ("V2", 59), ("V3", 58), ("R1", 58), ("V3.2", 58)]
)
def test_full_router_inventory(tmp_path, name, count):
  raw, index, lock = unpack_pair(tmp_path, "deepseek-ai/DeepSeek-" + name)
  cfg, _ = load_config_json(raw.decode())
  declared = json.loads(raw)
  check_declaration(name, declared, cfg)
  assert declared["moe_layer_freq"] == 1
  assert declared["num_hidden_layers"] - declared["first_k_dense_replace"] == count
  has_prediction_layer = name in ("V3", "R1", "V3.2")
  assert declared.get("num_nextn_predict_layers", 0) == int(has_prediction_layer)
  assert declared["torch_dtype"] == "bfloat16" and cfg.dtype == torch.bfloat16
  spec = lock["header"]
  archive = read_indexed_safetensors(
    index,
    index_sha256=spec["sha256"],
    shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
  )
  assert archive.all_shards_parsed
  gates = {k: t for k, t in archive.tensors.items() if ".mlp.gate." in k}
  with torch.device("meta"):
    native = AutoModelForCausalLM.from_config(deepcopy(cfg), attn_implementation="eager")
  prepared = a.prepare_meta_model(
    deepcopy(cfg), mode="decode", batch_size=1, seq_len=3, cache_len=8, fold_layers=False
  ).wrapper.m
  check_gate_inventory(declared, gates, native, prepared)
  first = f"model.layers.{declared['first_k_dense_replace']}.mlp.gate."
  key = first + "weight"
  with pytest.raises(AssertionError, match=key):
    check_gate_inventory(
      declared, {**gates, key: replace(gates[key], dtype="float32")}, native, prepared
    )
  if has_prediction_layer:
    missing = first + "e_score_correction_bias"
    with pytest.raises(AssertionError, match=missing):
      check_gate_inventory(
        declared, {k: v for k, v in gates.items() if k != missing}, native, prepared
      )
  check_gate_inventory(declared, gates, native, prepared)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_full_router_widened_matrix(router_config, dtype):
  x, weight, bias = operands(791)
  rounded = weight.to(dtype)
  gate = make_gate(router_config, rounded, bias)
  widened = make_gate(router_config, rounded.float(), bias)
  assert not torch.equal(weight, widened.weight)
  x = x.to(dtype)
  with Rankings() as trace:
    output = gate(x)
  check_live(router_config, gate, x, trace.calls, output)
  torch.testing.assert_close(widened(x), output, rtol=0, atol=0)


def bias_pair(cfg, seed: int, dtype):
  x, weight, bias = operands(seed)
  x = x.to(dtype)
  gate = make_gate(cfg, weight.to(dtype), bias)
  cast = deepcopy(gate).to(dtype)
  torch.testing.assert_close(cast.weight, gate.weight, rtol=0, atol=0)
  torch.testing.assert_close(cast.e_score_correction_bias, bias.to(dtype), rtol=0, atol=0)
  assert not torch.equal(cast.e_score_correction_bias.float(), bias)

  def run(module):
    with Rankings() as trace:
      output = module(x)
    live = check_live(cfg, module, x, trace.calls, output)
    ideal = reference(x, module.weight, module.e_score_correction_bias)
    assert changed(ideal, live) == ([], [])
    return live.groups, output

  groups, before = run(gate)
  other, after = run(cast)
  assert torch.equal(groups, other)
  return x, (gate, before), (cast, after)


def check_normalization(before, after):
  logits, _, ids = before
  torch.testing.assert_close(after[0], logits, rtol=0, atol=0, msg="fixed logits")
  scores = logits.sigmoid()
  ordered = ids.sort(1).values
  common = scores.gather(1, ordered).sum(1, keepdim=True)

  def aligned(selection):
    _, factors, picks = selection
    if picks.shape != factors.shape or picks.shape != (len(scores), 8):
      raise ValueError("missing slots")
    values = scores.gather(1, picks)
    denom = values.sum(1, keepdim=True)
    torch.testing.assert_close(
      factors, values / denom * 2.5, rtol=0, atol=0, msg="normalized factors"
    )
    order = picks.argsort(1)
    shared = (values / common * 2.5).gather(1, order)
    return denom.squeeze(1), factors.gather(1, order), shared

  left, weights, canonical = aligned(before)
  right, other, control = aligned(after)
  picks = after[2]
  stable = (ordered == picks.sort(1).values).all(1)
  reordered = stable & (ids != picks).any(1)
  different = stable & (weights != other).any(1)
  assert torch.equal(canonical[stable], control[stable])
  assert torch.equal(different, stable & (left != right))
  return stable, reordered, different


def input_only_margin(logits, bias, row: int, last: int, out: int) -> float:
  choice = logits[row].sigmoid() + bias
  strength = choice.view(8, 32).sort(-1).values[:, -2:].sum(-1)
  groups = a.ranked(strength, 4, "input group")
  eligible = torch.isin(torch.arange(256) // 32, groups)
  values, order = choice.masked_fill(~eligible, -torch.inf).sort(descending=True)
  assert set(order[7:9].tolist()) == {last, out}
  return (values[7] - values[8]).item()


@pytest.mark.parametrize("seed", range(791, 797))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_full_router_bias_rounding(router_config, seed, dtype):
  _, (_, before), (_, after) = bias_pair(router_config, seed, dtype)
  stable, reordered, different = check_normalization(before, after)
  changed_ids = {792: [83, 199], 794: [120]} if dtype == torch.bfloat16 else {}
  assert (~stable).nonzero().flatten().tolist() == changed_ids.get(seed, [])
  assert not (different & ~reordered).any()


def test_full_router_bias_alignment(router_config):
  _, (_, before), _ = bias_pair(router_config, 791, torch.bfloat16)
  logits, _, ids = before
  # Force a permutation even on a backend that returns identical slot orders.
  picks = ids.roll(1, 1)
  selected = logits.sigmoid().gather(1, picks)
  factors = selected / selected.sum(1, keepdim=True) * 2.5
  after = logits, factors, picks
  stable, reordered, _ = check_normalization(before, after)
  assert stable.all() and reordered.all()
  with pytest.raises(AssertionError, match="normalized factors"):
    check_normalization(before, (logits, factors.roll(1, 1), picks))
  with pytest.raises(ValueError, match="missing slots"):
    check_normalization(before, (logits, factors[:, :-1], picks[:, :-1]))
  check_normalization(before, after)


@pytest.mark.parametrize("seed,row,last,out", [(792, 42, 202, 228), (794, 172, 22, 230)])
def test_full_router_input_only_cutoffs(router_config, seed, row, last, out):
  x, weight, bias = operands(seed)
  original = reference(x, weight, bias)
  assert expert_boundary(original, bias, row, last, out) > 1e-6
  inputs = x.half()
  gate = make_gate(router_config, weight, bias)
  with Rankings() as trace:
    output = gate(inputs)
  rounded = inputs.double() @ weight.double().T
  # Check which stage crosses the cutoff. The two competing IDs may swap.
  gap = input_only_margin(rounded, bias, row, last, out)
  expected = abs(scalar_expert_margin(inputs[row], weight, bias, last, out))
  assert gap == pytest.approx(expected, abs=1e-13)
  assert (gap <= 1e-6) == (seed == 792)
  if gap <= 1e-6:
    with pytest.raises(ValueError, match=rf"reference expert cutoff at \[{row}\]"):
      reference(inputs, weight, bias)
  else:
    reference(inputs, weight, bias)
  live_gap = input_only_margin(output[0], bias, row, last, out)
  if live_gap <= 1e-6:
    with pytest.raises(ValueError, match=rf"deepseek_v32\.expert cutoff at \[{row}\]"):
      check_live(router_config, gate, inputs, trace.calls, output)
  else:
    check_live(router_config, gate, inputs, trace.calls, output)


def test_full_router_scalar_margins():
  x = torch.tensor([0.25, -0.5], dtype=torch.float64)
  weight = torch.tensor([[2.0, 1.0], [1.0, 0.5]], dtype=torch.float64)
  bias = torch.tensor([1.1e-6, 0.0], dtype=torch.float64)
  margin = scalar_expert_margin(x, weight, bias, 0, 1)
  assert margin == pytest.approx(1.1e-6, abs=1e-13)
  assert scalar_expert_margin(x, weight, bias, 1, 0) == -margin
  weight[1, 0] += 4e-6
  edited = scalar_expert_margin(x, weight, bias, 0, 1)
  assert 0 < edited < 1e-6 < margin
  assert edited != pytest.approx(margin, abs=1e-13)
  with pytest.raises(ValueError):
    scalar_expert_margin(x[:1], weight, bias, 0, 1)

  # The eight group maxima are distinct. Extra mass within a winning
  # group must still affect the global denominator.
  bank = torch.zeros(160, 2, dtype=x.dtype)
  bank[::20, 0] = torch.arange(1, 9, dtype=x.dtype)
  initial = scalar_v2_group_margin(x, bank)
  bank[-1, 0] = 7.5
  changed = scalar_v2_group_margin(x, bank)
  assert changed < initial
  assert changed == pytest.approx(v2_selection((bank @ x)[None])[1]["group"].item(), abs=1e-13)
  with pytest.raises(ValueError, match="160"):
    scalar_v2_group_margin(x, bank[:-1])


@pytest.mark.parametrize("boundary", ["group", "expert"])
def test_full_router_cutoff_evidence(router_config, boundary):
  x, weight, _ = operands(791)
  row = torch.zeros_like(x[:1])
  gate = make_gate(router_config, weight, boundary_bias(boundary, 5e-7))

  def rejected():
    with Rankings() as trace:
      output = gate(row)
    with pytest.raises(ValueError, match="missing MoE topk") as missing:
      check_live(router_config, gate, row, trace.calls[:-1], output)
    assert not getattr(missing.value, "__notes__", [])
    with pytest.raises(ValueError, match=f"ambiguous deepseek_v32.{boundary}") as error:
      check_live(router_config, gate, row, trace.calls, output)
    (note,) = error.value.__notes__
    evidence = json.loads(note)
    assert evidence["stage"] == boundary and evidence["row"] == 0
    left, right = evidence["ids"]
    if boundary == "group":
      assert (left, right) == (3, 4)
    else:
      assert left in (96, 97) and right == 2
    scores = trace.calls[1 if boundary == "group" else 2][0][0]
    assert evidence["scores"] == scores[[left, right]].tolist()
    assert 0 < evidence["gap"] == (scores[left] - scores[right]).item() <= 1e-6
    assert evidence["input"]["sha256"] == hashlib.sha256(bytes(row.nbytes)).hexdigest()
    return evidence

  first = rejected()
  gate.weight[0, 0] += 1
  second = rejected()
  assert first.pop("weight")["sha256"] != second.pop("weight")["sha256"]
  assert first == second


@pytest.mark.parametrize(
  "seed,row,stage,ids,x_digest,w_digest",
  [
    (
      795,
      74,
      "expert",
      [98, 139],
      "68bf8901027c5d535b5a7dedb85b6f45fb3a5b22245ff5564fb93c1976c86c88",
      "57ef86d21b8e78bc91633cf1630497c022d8bb7e987069508a8ca239805ccaba",
    ),
    (
      796,
      129,
      "group",
      [1, 3],
      "d351c7b042985174deac84c777fbbac9ef00cb9f46172d1ed77e2647adaac55d",
      "930620c60ce3351f995a52286fe9747ddf0992e9338eb151adba03abc93985c2",
    ),
  ],
  ids=["expert-795", "group-796"],
)
def test_full_router_seed_boundary(router_config, seed, row, stage, ids, x_digest, w_digest):
  x, weight, bias = operands(seed)
  for tensor, expected in ((x, x_digest), (weight, w_digest)):
    assert hashlib.sha256(tensor.half().numpy()).hexdigest() == expected

  # Retain the host sampler as an independent stress case. Recompute the
  # cutoff from the projection rather than assuming this seed is unambiguous.
  inputs, raw, correction = operands(seed, normal=torch.randn)
  assert torch.equal(correction, bias)
  inputs = inputs.half()
  gate = make_gate(router_config, raw.half(), bias)
  if stage == "expert":
    gate.half()
  with Rankings() as trace:
    output = gate(inputs)
  choice = output[0].sigmoid() + gate.e_score_correction_bias
  groups = choice.view(-1, 8, 32).sort(-1).values[..., -2:].sum(-1)
  if stage == "group":
    scores, k = groups, 4
  else:
    winners = a.ranked(groups, 4, "group")
    allowed = (torch.arange(256) // 32 == winners[..., None]).any(1)
    scores, k = choice.masked_fill(~allowed, -torch.inf), 8
  values, order = scores.sort(-1, descending=True)
  assert order[row, k - 1 : k + 1].tolist() == ids
  gaps = values[:, k - 1] - values[:, k]
  if gaps[row] <= 1e-6:
    assert (gaps <= 1e-6).nonzero().tolist() == [[row]]
    with pytest.raises(ValueError, match=rf"ambiguous deepseek_v32\.{stage} cutoff at \[{row}\]"):
      check_live(router_config, gate, inputs, trace.calls, output)
  else:
    check_live(router_config, gate, inputs, trace.calls, output)
