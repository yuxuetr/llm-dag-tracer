"""DeepSeek gates and experts on synthetic operands at reduced and published widths."""

import math
from copy import deepcopy
from functools import partial
from itertools import pairwise

import pytest
import test_deepseek_routing as routing
import torch
from test_indexed_routing import ExpertProducts
from torch.overrides import TorchFunctionMode
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Experts, DeepseekV2Moe
from transformers.models.deepseek_v32.modeling_deepseek_v32 import (
  DeepseekV32Experts,
  DeepseekV32MoE,
)

router_config = routing.router_config
single_thread = routing.single_thread


def sparse_case(config, dtype):
  cfg = deepcopy(config)
  cfg.moe_intermediate_size = 8
  cfg._experts_implementation = "batched_mm"
  x, weight = routing.v2_operands(cfg, 793)
  start = 27 if cfg.num_experts == 160 else 0
  rows = x[start : start + 6]
  with torch.random.fork_rng(devices=[]):
    block = DeepseekV2Moe(cfg).eval()
  block.gate = routing.make_v2_gate(cfg, weight)
  g = torch.Generator().manual_seed(797)
  for p in (*block.experts.parameters(), *block.shared_experts.parameters()):
    p.normal_(0, 1 / math.sqrt(p.size(-1)), generator=g)
  block.to(dtype)
  x = rows.to(dtype)
  with routing.Rankings() as trace:
    output = block.gate(x)
  live = routing.check_v2(block.gate, x, trace.calls, output)
  original = routing.v2_selection(rows.double() @ weight.double().T)
  rounded = routing.v2_selection(x.double() @ block.gate.weight.double().T)
  routing.compare_v2(original, rounded, live)
  _, scales, ids = output
  assert scales.dtype == torch.float32
  return block, x, ids, scales


def reference(block, x, ids, scales):
  # Gather directly by (token, slot), without repeating rows or sorting experts.
  x = x.double()
  packed = torch.einsum("tsoh,th->tso", block.experts.gate_up_proj[ids].double(), x)
  gate, up = packed.chunk(2, -1)
  active = gate * gate.sigmoid() * up
  down = torch.einsum("tsoi,tsi->tso", block.experts.down_proj[ids].double(), active)
  routed = (down * scales.double().unsqueeze(-1)).sum(1)
  shared = block.shared_experts
  width = block.config.n_shared_experts * block.config.moe_intermediate_size
  assert shared.gate_proj.weight.shape == shared.up_proj.weight.shape == (width, x.size(1))
  assert shared.down_proj.weight.shape == (x.size(1), width)
  return down, (routed, shared_projection(shared, x))


def shared_projection(shared, rows):
  gate = rows.double() @ shared.gate_proj.weight.double().T
  up = rows.double() @ shared.up_proj.weight.double().T
  return (gate * gate.sigmoid() * up) @ shared.down_proj.weight.double().T


def capture(block, x, *, shape=(2, 3), slots=6):
  with ExpertProducts(tokens=x.size(0), slots=slots, width=8, hidden=x.size(1)) as trace:
    output = block(x.view(*shape, -1))
  return trace.calls, output


def require(calls, name, expected):
  if name not in calls:
    raise ValueError(f"missing expert {name}")
  torch.testing.assert_close(calls[name], expected, rtol=0, atol=0, msg=name)
  return calls[name]


def check_products(block, x, ids, scales, calls, grouped):
  exact = partial(require, calls)

  flat = ids.flatten()
  order = flat.sort().indices if grouped else torch.arange(flat.numel())
  inputs = exact("packed_input", x[order // ids.size(1)])
  for name, bank in (("packed", block.experts.gate_up_proj), ("down", block.experts.down_proj)):
    if grouped:
      counts = flat.bincount(minlength=bank.size(0))
      exact(name + "_offsets", counts.cumsum(0, dtype=torch.int32))
      exact(name + "_bank", bank)
    else:
      exact(name + "_bank", bank[flat])
    # Check each product on its own observed operands to isolate earlier rounding.
    target = torch.einsum("boi,bi->bo", bank[flat[order]].double(), inputs.double())
    if name not in calls:
      raise ValueError(f"missing expert {name}")
    product = calls[name]
    assert product.dtype == x.dtype, name
    torch.testing.assert_close(
      product.double(), target, rtol=torch.finfo(x.dtype).eps, atol=1e-5, msg=name
    )
    if name == "packed":
      gate, up = product.chunk(2, -1)
      exact("gate", gate)
      exact("up", up)
      silu = exact("silu", torch.nn.functional.silu(gate))
      exact("factor", silu)
      inputs = exact("down_input", exact("activated", silu * up))
  return check_reduction(calls, calls["down"][order.argsort()], scales)


def check_reduction(calls, down, scales):
  exact = partial(require, calls)
  selected = exact("selected", down.view(*scales.shape, -1))
  exact("scales", scales.unsqueeze(-1))
  weighted = exact("weighted", selected * scales.unsqueeze(-1))
  exact("terms", weighted)
  return exact("reduced", weighted.sum(1)).to(down.dtype)


def check_block(output, routed, shared, expected, *, shape=(2, 3)):
  assert output.shape == (*shape, routed.size(-1))
  actual = output.flatten(0, 1)
  torch.testing.assert_close(actual, routed + shared, rtol=0, atol=0, msg="shared addition")
  routed64, shared64 = expected
  atol = {torch.float32: 2e-5, torch.float16: 0.012, torch.bfloat16: 0.075}[output.dtype]
  for name, given, target in (
    ("routed", routed, routed64),
    ("shared", shared, shared64),
    ("block", actual, routed64 + shared64),
  ):
    torch.testing.assert_close(given.double(), target, rtol=0, atol=atol, msg=name)


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_dispatch(router_config, dtype):
  block, x, ids, scales = sparse_case(router_config, dtype)
  repeated = 2 if router_config.num_experts == 160 else (6 if dtype == torch.bfloat16 else 5)
  assert ids.shape == (6, 6)
  assert ids.unique().numel() == 36 - repeated
  assert int((ids.flatten().bincount() > 1).sum()) == repeated
  _, expected = reference(block, x, ids, scales)
  for mode in ("batched_mm", "grouped_mm", "eager"):
    block.config._experts_implementation = mode
    if mode == "eager":
      routed = block.experts(x, ids, scales)
      output = block(x.view(2, 3, -1))
    else:
      calls, output = capture(block, x)
      routed = check_products(block, x, ids, scales, calls, mode == "grouped_mm")
    shared = block.shared_experts(x)
    check_block(output, routed, shared, expected)


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_dispatch_faults(router_config):
  block, x, ids, scales = sparse_case(router_config, torch.float16)
  block.config._experts_implementation = "grouped_mm"
  calls, output = capture(block, x)
  routed = check_products(block, x, ids, scales, calls, True)
  for key in (
    "packed_offsets",
    "down_offsets",
    "packed_input",
    "down_input",
    "selected",
    "scales",
    "reduced",
  ):
    bad = calls.copy()
    del bad[key]
    with pytest.raises(ValueError, match=key):
      check_products(block, x, ids, scales, bad, True)
    bad[key] = calls[key].roll(1, 0)
    with pytest.raises(AssertionError, match=key):
      check_products(block, x, ids, scales, bad, True)
  with pytest.raises(AssertionError, match="scales"):
    check_products(block, x, ids, scales.roll(1, 1), calls, True)
  shared = block.shared_experts(x)
  _, expected = reference(block, x, ids, scales)
  with pytest.raises(AssertionError, match="shared addition"):
    check_block(routed.view_as(output), routed, shared, expected)
  normalized = scales / scales.sum(1, keepdim=True) * router_config.routed_scaling_factor
  with pytest.raises(AssertionError, match="routed"):
    check_block(output, routed, shared, reference(block, x, ids, normalized)[1])


class SwapProduct(TorchFunctionMode):
  """Substitute one observed projection while the official block runs the remaining ops."""

  def __init__(self, name, baseline, replacement):
    super().__init__()
    self.name = name
    self.baseline = baseline
    self.replacement = replacement
    self.hits = 0

  def __torch_function__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if self.name == "term":
      if func is not torch.Tensor.mul or out.shape != self.baseline.shape:
        return out
    elif (
      func not in (torch.bmm, torch.ops.aten.bmm.default, getattr(torch, "_grouped_mm", None))
      or out.shape[:2] != self.baseline.shape
    ):
      return out
    self.hits += 1
    torch.testing.assert_close(
      out.view_as(self.baseline), self.baseline, rtol=0, atol=0, msg=f"{self.name} baseline"
    )
    return self.replacement.view_as(out)


def check_exchange(block, x, ids, scales, *, shape):
  run = partial(capture, block, x, shape=shape, slots=ids.size(1))
  block.config._experts_implementation = "batched_mm"
  _, expected = reference(block, x, ids, scales)
  shared = block.shared_experts(x)
  order = ids.flatten().sort().indices
  batched, baseline = run()
  block.config._experts_implementation = "grouped_mm"
  grouped, _ = run()
  for use_groups, source, dest, perm in (
    (False, grouped, batched, order.argsort()),
    (True, batched, grouped, order),
  ):
    block.config._experts_implementation = "grouped_mm" if use_groups else "batched_mm"
    packed = source["packed"][perm]
    with SwapProduct("packed", dest["packed"], packed) as swap:
      calls, output = run()
    assert swap.hits == 1
    routed = check_products(block, x, ids, scales, calls, use_groups)
    torch.testing.assert_close(calls["down_input"], source["activated"][perm], rtol=0, atol=0)
    check_block(output, routed, shared, expected, shape=shape)
    # A fixed down kernel cannot change a slot with identical operands.
    fixed = (calls["down_input"] == dest["down_input"]).all(1)
    assert torch.equal(calls["down"][fixed], dest["down"][fixed])

  block.config._experts_implementation = "batched_mm"
  return batched, baseline, grouped


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_fp16_cross(router_config):
  block, x, ids, scales = sparse_case(router_config, torch.float16)
  batched, baseline, _ = check_exchange(block, x, ids, scales, shape=(2, 3))
  shared = block.shared_experts(x)
  # Nudge gate or up by one FP16 step even on CPUs where both kernels agree.
  expert = 90 if router_config.num_experts == 160 else 20
  slot = (ids[0] == expert).nonzero().item()
  for channel in (2, 10):
    packed = batched["packed"].clone()
    packed[slot, channel] = torch.nextafter(packed[slot, channel], packed.new_tensor(torch.inf))
    with SwapProduct("packed", batched["packed"], packed) as swap:
      calls, output = capture(block, x)
    assert swap.hits == 1
    assert (calls["activated"] != batched["activated"]).nonzero().tolist() == [[slot, 2]]
    assert (calls["down"] != batched["down"]).any(1).nonzero().flatten().tolist() == [slot]
    require(calls, "scales", batched["scales"])
    assert (output != baseline).any(-1).nonzero().tolist() == [[0, 0]]
    routed = check_reduction(calls, calls["down"], scales)
    torch.testing.assert_close(output.flatten(0, 1), routed + shared, rtol=0, atol=0)
  with (
    pytest.raises(AssertionError, match="packed baseline"),
    SwapProduct("packed", batched["packed"].roll(1, 0), batched["packed"]),
  ):
    capture(block, x)


def midpoint(block, x, ids, calls, channel, *, token=4, expert=126, distance=2**-27):
  # Locate by token and expert because topk(sorted=False) need not preserve slot order.
  i = token * ids.size(1) + (ids[token] == expert).nonzero().item()
  packed = (x[token].double() @ block.experts.gate_up_proj[expert].double().T).bfloat16()
  gate, up = packed.double().chunk(2)
  active = (gate * gate.sigmoid()).bfloat16() * up.bfloat16()
  if "down_input" not in calls:
    raise ValueError("missing down_input")
  torch.testing.assert_close(calls["down_input"][i], active, rtol=0, atol=0)
  terms = active.float() * block.experts.down_proj[expert, channel].float()
  assert terms.shape == (8,)
  # Two explicit summation orders bound this example without assuming either kernel's order.
  zero = torch.zeros((), dtype=torch.float32)
  low = sum(terms, zero).bfloat16()
  high = sum(terms.flip(0), zero).bfloat16()
  assert torch.nextafter(low, low.new_tensor(torch.inf)) == high, "adjacent midpoint values"
  middle = (low.double() + high.double()) / 2
  assert middle - terms.double().sum() == distance, "midpoint distance"
  return i, low.item(), high.item()


@pytest.mark.parametrize("router_config", ["V2"], indirect=True)
@torch.no_grad()
def test_v2_expert_bf16_midpoint(router_config):
  block, x, ids, scales = sparse_case(router_config, torch.bfloat16)
  calls, _ = capture(block, x)
  channel = 4508
  i, low, high = midpoint(block, x, ids, calls, channel)
  assert (low, high) == (0.11572265625, 0.1162109375)
  assert calls["down"][i, channel].item() in (low, high)
  block.config._experts_implementation = "grouped_mm"
  grouped, _ = capture(block, x)
  assert grouped["selected"].flatten(0, 1)[i, channel].item() in (low, high)
  with pytest.raises(AssertionError, match="midpoint"):
    midpoint(block, x, ids, calls, channel + 1)
  incomplete = calls.copy()
  del incomplete["down_input"]
  with pytest.raises(ValueError, match="down_input"):
    midpoint(block, x, ids, incomplete, channel)

  block.config._experts_implementation = "batched_mm"
  shared = block.shared_experts(x)
  assert shared[4, channel].item() == 1.3828125
  before = None
  sums = []
  rounded = [0.388671875] * 2 + [0.390625] * 7 + [0.392578125] * 8 + [0.39453125]
  for step, expected in enumerate(rounded):
    down = calls["down"].clone()
    down[i, channel] = low + step * (high - low)
    with SwapProduct("down", calls["down"], down) as swap:
      replay, output = capture(block, x)
    assert swap.hits == 1
    routed = check_reduction(replay, down, scales)
    result = output.flatten(0, 1)
    torch.testing.assert_close(result, routed + shared, rtol=0, atol=0)
    sums.append(replay["reduced"][4, channel].item())
    if before is None:
      before = result
    assert (result != before).nonzero().tolist() == ([[4, channel]] if step == 17 else [])
    assert routed[4, channel].item() == expected
    assert result[4, channel].item() == (1.78125 if step == 17 else 1.7734375)
    if step == 1:
      # The cast hides the difference, but the restored slot must still be checked.
      wrong = down.clone()
      wrong[i, channel] = low
      with pytest.raises(AssertionError, match="selected"):
        check_reduction(replay, wrong, scales)
  assert sums[0] == pytest.approx(0.38926822, abs=1e-5)
  assert sums[1] == pytest.approx(0.38953197, abs=1e-5)
  assert all(a < b for a, b in pairwise(sums))


def export_block(block, x):
  example = torch.zeros_like(x).view(2, 3, -1)
  program = torch.export.export(deepcopy(block), (example,), strict=False)
  assert set(program.graph_signature.parameters) == set(dict(block.named_parameters()))
  assert not program.graph_signature.buffers
  return program.module()


def check_export(block, graph, x, ids, scales, native):
  for name, weight in block.named_parameters():
    other = graph.get_parameter(name)
    assert weight.data_ptr() != other.data_ptr(), name
    torch.testing.assert_close(other, weight, rtol=0, atol=0, msg=name)
  with routing.Rankings() as trace:
    calls, output = capture(graph, x)
  assert len(trace.softmaxes) == 1 and len(trace.projections) == 4, "projection count"
  shared_mlp = block.shared_experts
  rows = x.view(2, 3, -1)
  active = torch.nn.functional.silu(shared_mlp.gate_proj(rows)) * shared_mlp.up_proj(rows)
  for actual, (name, inputs, weight) in zip(
    trace.projections,
    (
      ("router", x.float(), block.gate.weight.float()),
      ("shared gate", rows, shared_mlp.gate_proj.weight),
      ("shared up", rows, shared_mlp.up_proj.weight),
      ("shared down", active, shared_mlp.down_proj.weight),
    ),
    strict=True,
  ):
    torch.testing.assert_close(actual, (inputs, weight), rtol=0, atol=0, msg=name)
  logits, scores = trace.softmaxes[0]
  torch.testing.assert_close(scores, logits.softmax(-1), rtol=0, atol=0, msg="softmax")
  routing.check_v2(block.gate, x, trace.calls, (logits, scales, ids))

  # Require exact native intermediates even where a one-step change vanishes in the sum.
  eager, expected = native
  for key in ("packed", "down"):
    torch.testing.assert_close(calls[key], eager[key], rtol=0, atol=0, msg=f"{key} product")
  routed = check_products(block, x, ids, scales, calls, False)
  assert calls.keys() == eager.keys()
  torch.testing.assert_close(calls, eager, rtol=0, atol=0)
  assert len(trace.additions) == 1, "shared addition"
  left, right = trace.additions[0]
  shared = block.shared_experts(x)
  torch.testing.assert_close(left, routed.view_as(output), rtol=0, atol=0, msg="routed cast")
  torch.testing.assert_close(right, shared.view_as(output), rtol=0, atol=0, msg="shared operand")
  torch.testing.assert_close(output, expected, rtol=0, atol=0, msg="export output")


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_export(router_config, dtype):
  block, x, ids, scales = sparse_case(router_config, dtype)
  graph = export_block(block, x)
  native = capture(block, x)
  check_export(block, graph, x, ids, scales, native)


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_export_faults(router_config):
  block, x, ids, scales = sparse_case(router_config, torch.bfloat16)
  graph = export_block(block, x)
  native = capture(block, x)
  bank = graph.get_parameter("experts.down_proj")
  inactive = int((~torch.isin(torch.arange(bank.size(0)), ids)).nonzero()[0].item())
  bank[inactive, 0, 0] += 1
  assert torch.equal(graph(x.view(2, 3, -1)), native[1])
  with pytest.raises(AssertionError, match="experts.down_proj"):
    check_export(block, graph, x, ids, scales, native)
  bank.copy_(block.get_parameter("experts.down_proj"))

  aten = torch.ops.aten
  _, gate, up, _ = (n for n in graph.graph.nodes if n.target is aten.linear.default)
  original_weight = up.args[1]
  up.update_arg(1, gate.args[1])
  graph.recompile()
  with pytest.raises(AssertionError, match="shared up"):
    check_export(block, graph, x, ids, scales, native)
  up.update_arg(1, original_weight)
  graph.recompile()

  # Both reduction axes have size six. A shape check alone accepts the wrong sum.
  for op, index, replacement, error in (
    (aten.softmax.int, 1, 0, "softmax"),
    (aten.sum.dim_IntList, 1, [0], "reduced"),
    (aten.add.Tensor, 1, None, "shared"),
  ):
    (node,) = (n for n in graph.graph.nodes if n.target is op)
    original = node.args[index]
    node.update_arg(index, node.args[0] if replacement is None else replacement)
    graph.recompile()
    with pytest.raises(AssertionError, match=error):
      check_export(block, graph, x, ids, scales, native)
    node.update_arg(index, original)
    graph.recompile()
  check_export(block, graph, x, ids, scales, native)


@pytest.mark.parametrize("router_config", ["V2"], indirect=True)
@torch.no_grad()
def test_v2_expert_export_hidden_delta(router_config):
  block, x, ids, scales = sparse_case(router_config, torch.bfloat16)
  graph = export_block(block, x)
  native = capture(block, x)
  calls, output = native
  i, low, high = midpoint(block, x, ids, calls, 4508)
  down = calls["down"].clone()
  down[i, 4508] = high if down[i, 4508] == low else low
  with SwapProduct("down", calls["down"], down) as swap:
    assert torch.equal(graph(x.view(2, 3, -1)), output)
  assert swap.hits == 1
  with (
    pytest.raises(AssertionError, match="down product"),
    SwapProduct("down", calls["down"], down) as swap,
  ):
    check_export(block, graph, x, ids, scales, native)
  assert swap.hits == 1


def repeated_inputs(x, ids, scales):
  expert, expected = (43, [0, 5]) if x.size(1) == 5120 else (4, [1, 4])
  rows, slots = (ids == expert).nonzero(as_tuple=True)
  if rows.tolist() != expected:
    raise ValueError(f"wrong occurrences for expert {expert}")
  return expert, x[rows], scales[rows, slots, None]


def isolated_expert(config, expert, dtype, cls=DeepseekV2Experts):
  cfg = deepcopy(config)
  cfg.n_routed_experts = cfg.num_experts_per_tok = 1
  cfg._experts_implementation = "batched_mm"
  net = cls(cfg).eval()
  h, w = config.hidden_size, config.moe_intermediate_size
  assert net.gate_up_proj.shape == (1, 2 * w, h)
  assert net.down_proj.shape == (1, h, w)
  assert sum(p.numel() for p in net.parameters()) == 3 * h * w
  g = torch.Generator().manual_seed(797 + expert)
  for p in net.parameters():
    std = 1 / math.sqrt(p.size(-1))
    if cls is DeepseekV32Experts:
      # Keep the FP8 source identical in isolation and in the parent bank.
      # Bound temporary FP64 storage while preserving 16-value draw groups.
      for block in p.view(-1).split(1 << 20):
        block.copy_(routing.normal_blocks(block.shape, generator=g) * std)
    else:
      p.normal_(0, std, generator=g)
  return net.to(dtype), cfg


def isolated_projection(net, rows, index=0):
  packed = rows.double() @ net.gate_up_proj[index].double().T
  gate, up = packed.chunk(2, -1)
  return (gate * gate.sigmoid() * up) @ net.down_proj[index].double().T


def isolated_reference(net, x, ids, scales, expert):
  # Boolean selection in token order, independent of the mapping to local ID zero.
  selected = ids == expert
  return isolated_projection(net, x[selected.any(1)]), scales[selected].unsqueeze(-1)


class ExpertTerms(TorchFunctionMode):
  """Observe each routing multiplier before the product is cast or reduced."""

  def __init__(self):
    super().__init__()
    self.terms = []
    self.linears = []
    self.updates = []
    self.offsets = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if func is torch.Tensor.mul and isinstance(args[1], torch.Tensor) and args[1].size(-1) == 1:
      self.terms.append((args[0], args[1].clone(), out))
    elif func is torch.nn.functional.linear:
      self.linears.append((args[0], args[1], out))
    elif func is torch.Tensor.index_add_:
      self.updates.append((args[1], args[2], args[3], out.clone()))
    elif func is getattr(torch, "_grouped_mm", None):
      self.offsets.append((kwargs or {})["offs"].clone())
    return out


def check_wide(net, rows, local, weights, expected):
  with ExpertTerms() as trace:
    actual = net(rows, local, weights)
  ((product, multiplier, term),) = trace.terms
  down, target = expected
  torch.testing.assert_close(
    multiplier.view_as(target), target, rtol=0, atol=0, msg="expert weight"
  )
  weighted = product.view_as(rows) * target
  torch.testing.assert_close(term.view_as(rows), weighted, rtol=0, atol=0)
  torch.testing.assert_close(actual, weighted.to(rows.dtype), rtol=0, atol=0)
  atol = 0.001 if rows.dtype == torch.float16 else 0.008
  torch.testing.assert_close(
    actual.double(), down * target.double(), rtol=0, atol=atol, msg="weighted expert"
  )


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_wide(router_config, dtype):
  _, x, ids, scales = sparse_case(router_config, dtype)
  expert, rows, weights = repeated_inputs(x, ids, scales)
  net, cfg = isolated_expert(router_config, expert, dtype)
  # Compute the reference on the original tokens before rebasing the expert ID.
  expected = isolated_reference(net, x, ids, scales, expert)
  local = torch.zeros((2, 1), dtype=torch.long)
  for mode in ("batched_mm", "grouped_mm", "eager"):
    cfg._experts_implementation = mode
    assert net.config is cfg
    check_wide(net, rows, local, weights, expected)
  with pytest.raises(AssertionError, match="weighted expert"):
    check_wide(net, rows.flip(0), local, weights, expected)
  for wrong in (weights.flip(0), torch.ones_like(weights)):
    with pytest.raises(AssertionError, match="expert weight"):
      check_wide(net, rows, local, wrong, expected)

  incomplete = ids.clone()
  i, j = (ids == expert).nonzero()[0]
  incomplete[i, j] = -1
  with pytest.raises(ValueError, match="occurrences"):
    repeated_inputs(x, incomplete, scales)
  assert router_config.num_experts_per_tok == 6 and router_config.num_experts in (64, 160)


def check_eager(experts, x, ids, scales, trace, actual):
  active = ids.unique(sorted=True)
  n = active.numel()
  if len(trace.updates) != n or len(trace.linears) != 2 * n or len(trace.terms) != n:
    raise ValueError("expert projection, term or update count")
  down = x.new_full((*ids.shape, x.size(1)), torch.nan)
  total = torch.zeros_like(x)
  for i, expert in enumerate(active.tolist()):
    # One eager call per expert visits slots first, then tokens within that slot.
    slots, rows = (ids.T == expert).nonzero(as_tuple=True)
    assert rows.unique().numel() == rows.numel(), "duplicate expert within a token"
    dim, tokens, delta, after = trace.updates[i]
    assert dim == 0
    exact = partial(torch.testing.assert_close, rtol=0, atol=0)
    exact(tokens, rows, msg=f"expert {expert} destinations")
    inputs = x[rows]
    for name, bank, observed in (
      ("packed", experts.gate_up_proj, trace.linears[2 * i]),
      ("down", experts.down_proj, trace.linears[2 * i + 1]),
    ):
      weight = bank[expert]
      result = torch.nn.functional.linear(inputs, weight)
      exact(observed, (inputs, weight, result), msg=f"expert {expert} {name}")
      if name == "packed":
        gate, up = result.chunk(2, dim=-1)
        inputs = torch.nn.functional.silu(gate) * up
    down[rows, slots] = result
    weights = scales[rows, slots, None]
    term = result * weights
    exact(trace.terms[i], (result, weights, term), msg=f"expert {expert} multiplier")
    exact(delta, term.to(x.dtype), msg=f"expert {expert} delta")
    total[rows] += term.to(x.dtype)
    exact(after, total, msg=f"expert {expert} accumulator")
  assert torch.isfinite(down).all(), "unvisited slot"
  torch.testing.assert_close(actual, total, rtol=0, atol=0, msg="routed result")
  return down


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_eager_updates(router_config, dtype):
  block, x, ids, scales = sparse_case(router_config, dtype)
  block.config._experts_implementation = "eager"
  with ExpertTerms() as trace:
    actual = block.experts(x, ids, scales)
  down = check_eager(block.experts, x, ids, scales, trace, actual)
  assert down.shape == (6, 6, x.size(1))
  output = block(x.view(2, 3, -1))
  check_block(output, actual, block.shared_experts(x), reference(block, x, ids, scales)[1])


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_eager_faults(router_config):
  block, x, ids, scales = sparse_case(router_config, torch.bfloat16)
  block.config._experts_implementation = "eager"
  with ExpertTerms() as trace:
    actual = block.experts(x, ids, scales)
  check = partial(check_eager, block.experts, x, ids, scales, trace, actual)
  check()
  i = next(i for i, (_, tokens, _, _) in enumerate(trace.updates) if tokens.numel() == 2)
  update = trace.updates.pop(i)
  with pytest.raises(ValueError, match="update count"):
    check()
  trace.updates[i:i] = [update, update]
  with pytest.raises(ValueError, match="update count"):
    check()
  trace.updates.pop(i)
  dim, tokens, delta, after = update
  for bad, reason in (
    ((dim, tokens.flip(0), delta, after), "destinations"),
    ((dim, tokens[:1].expand_as(tokens), delta, after), "destinations"),
    ((dim, tokens, delta.flip(0), after), "delta"),
    ((dim, tokens, delta, after + 1), "accumulator"),
  ):
    trace.updates[i] = bad
    with pytest.raises(AssertionError, match=reason):
      check()
  trace.updates[i] = update
  with pytest.raises(AssertionError, match="multiplier"):
    check_eager(block.experts, x, ids, scales.roll(1, 1), trace, actual)
  packed = trace.linears[2 * i]
  trace.linears[2 * i] = (packed[0], packed[1].roll(1, 0), packed[2])
  with pytest.raises(AssertionError, match="packed"):
    check()
  trace.linears[2 * i] = packed
  check()


def reductions(terms, ids, dtype):
  def sequential(values):
    total = torch.zeros_like(values[:, 0])
    for slot in values.unbind(1):
      total += slot
    return total

  rounded = terms.to(dtype)
  once = terms.sum(1).to(dtype)
  cast = rounded.float().sum(1).to(dtype)
  # Rule out a change in FP32 summation order at the precision boundary.
  torch.testing.assert_close(sequential(rounded.float()).to(dtype), cast, rtol=0, atol=0)
  order = ids.argsort(1).unsqueeze(-1).expand_as(terms)
  return once, cast, sequential(rounded), sequential(rounded.gather(1, order))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_v2_expert_rounding_controls(dtype):
  # Each channel loses half an ULP at one and only one of the three transitions.
  half = torch.finfo(dtype).eps / 2
  terms = torch.tensor(
    [
      [1 + half, -1, 0, 0, 0, 0],
      [1, 0, 0, half, -1, 0],
      [1, -1, half, 0, 0, 0],
    ],
    dtype=torch.float32,
  ).T[None]
  ids = torch.tensor([[0, 2, 1, 3, 4, 5]])
  observed = reductions(terms, ids, dtype)
  expected = torch.tensor(
    [[half, half, half], [0, half, half], [0, 0, half], [0, 0, 0]], dtype=dtype
  )
  torch.testing.assert_close(torch.stack(observed)[:, 0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_rounding_paths(router_config, dtype):
  block, x, ids, scales = sparse_case(router_config, dtype)
  native, baseline = capture(block, x)
  block.config._experts_implementation = "eager"
  with ExpertTerms() as trace:
    actual = block.experts(x, ids, scales)
  down = check_eager(block.experts, x, ids, scales, trace, actual)
  terms = down * scales.unsqueeze(-1)
  once, cast, sequential, ordered = reductions(terms, ids, dtype)
  shared = block.shared_experts(x)
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact(ordered, actual)
  exact(ordered + shared, block(x.view(2, 3, -1)).flatten(0, 1))

  # Replace only the down results. Both endpoints now weight the same 36 vectors.
  block.config._experts_implementation = "batched_mm"
  with SwapProduct("down", native["down"], down.flatten(0, 1)) as swap:
    fixed, result = capture(block, x)
  assert swap.hits == 1
  exact(fixed["weighted"], terms)
  exact(once, check_reduction(fixed, down, scales))
  exact(once + shared, result.flatten(0, 1))
  if torch.equal(native["selected"], down):
    exact(result, baseline)
  # Six additions and one possible cast per term, relative to the sum of magnitudes.
  target = terms.double().sum(1)
  bound = 8 * torch.finfo(dtype).eps * terms.double().abs().sum(1)
  for value in (once, cast, sequential, ordered):
    assert ((value.double() - target).abs() <= bound).all()


def published_shared(config, dtype):
  # Let the official block choose the shared width without allocating the routed bank.
  with torch.device("meta"):
    block = DeepseekV2Moe(deepcopy(config)).eval()
  initialize_shared(block, dtype)
  return block.shared_experts


def initialize_shared(block, dtype):
  shared = block.shared_experts.to_empty(device="cpu")
  config = block.config
  count = 1 if config.model_type == "deepseek_v32" else 2
  assert config.n_shared_experts == count
  h, w = config.hidden_size, count * config.moe_intermediate_size
  assert shared.gate_proj.weight.shape == shared.up_proj.weight.shape == (w, h)
  assert shared.down_proj.weight.shape == (h, w)
  assert sum(p.numel() for p in shared.parameters()) == 3 * h * w
  g = torch.Generator().manual_seed(809)
  for p in shared.parameters():
    p.normal_(0, 1 / math.sqrt(p.size(-1)), generator=g)
  shared.to(dtype)


def shared_reference(shared, rows, width):
  halves = []
  for columns in (slice(0, width), slice(width, 2 * width)):
    gate = rows.double() @ shared.gate_proj.weight[columns].double().T
    up = rows.double() @ shared.up_proj.weight[columns].double().T
    halves.append((gate * gate.sigmoid() * up) @ shared.down_proj.weight[:, columns].double().T)
  return halves


def check_shared(shared, rows, expected):
  if len(expected) != 2:
    raise ValueError("missing shared contribution")
  with ExpertTerms() as trace:
    actual = shared(rows)
  (gate_x, gate_w, gate), (up_x, up_w, up), (active, weight, down) = trace.linears
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact((gate_x, gate_w), (rows, shared.gate_proj.weight))
  exact((up_x, up_w), (rows, shared.up_proj.weight))
  exact(active, torch.nn.functional.silu(gate) * up)
  exact(weight, shared.down_proj.weight)
  assert actual.dtype == rows.dtype
  exact(down, torch.nn.functional.linear(active, weight))
  exact(actual, down)
  atol = 0.005 if rows.dtype == torch.float16 else 0.04
  for i, (part, projection) in enumerate(zip(active.chunk(2, -1), weight.chunk(2, 1), strict=True)):
    contribution = part.double() @ projection.double().T
    torch.testing.assert_close(contribution, expected[i], rtol=0, atol=atol, msg=f"shared half {i}")
  torch.testing.assert_close(
    actual.double(), expected[0] + expected[1], rtol=0, atol=atol, msg="shared sum"
  )


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_shared_width(router_config, dtype):
  _, x, ids, scales = sparse_case(router_config, dtype)
  _, rows, _ = repeated_inputs(x, ids, scales)
  shared = published_shared(router_config, dtype)
  expected = shared_reference(shared, rows, router_config.moe_intermediate_size)
  check_shared(shared, rows, expected)
  with pytest.raises(ValueError, match="missing shared"):
    check_shared(shared, rows, expected[:1])

  # Keep the reference fixed while changing only the live down projection.
  left, right = shared.down_proj.weight.chunk(2, dim=1)
  saved = left.clone()
  left.zero_()
  with pytest.raises(AssertionError, match="shared half 0"):
    check_shared(shared, rows, expected)
  left.copy_(right)
  right.copy_(saved)
  with pytest.raises(AssertionError, match="shared half 0"):
    check_shared(shared, rows, expected)
  right.copy_(left)
  left.copy_(saved)
  check_shared(shared, rows, expected)


def active_bank(config, rows, original, active):
  cfg = deepcopy(config)
  cfg.n_routed_experts = active.numel()
  cfg._experts_implementation = "batched_mm"
  with torch.device("meta"):
    net = DeepseekV2Experts(cfg).eval()
  net.to(dtype=rows.dtype).to_empty(device="cpu")
  h, w = config.hidden_size, config.moe_intermediate_size
  assert original.shape == (2, cfg.num_experts_per_tok) == (2, 6)
  assert net.gate_up_proj.shape == (11, 2 * w, h)
  assert net.down_proj.shape == (11, h, w)
  assert sum(p.numel() for p in net.parameters()) == 11 * 3 * h * w

  # Build the reference by original ID, independently of local dispatch and bank order.
  target = torch.full((*original.shape, h), torch.nan, dtype=torch.float64)
  for i, expert in enumerate(active.tolist()):
    single, _ = isolated_expert(config, expert, rows.dtype)
    tokens, slots = (original == expert).nonzero(as_tuple=True)
    target[tokens, slots] = isolated_projection(single, rows[tokens])
    for name, matrix in single.named_parameters():
      net.get_parameter(name)[i].copy_(matrix[0])
  assert torch.isfinite(target).all()
  return net, cfg, target


def check_offsets(local, count, offsets):
  if len(offsets) != 2:
    raise ValueError("expected two grouped products")
  # Count local IDs directly, including those with empty intervals.
  expected = local.flatten().bincount(minlength=count).cumsum(0, dtype=torch.int32)
  for name, actual in zip(("packed", "down"), offsets, strict=True):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"{name} offsets")


def check_active(experts, rows, original, weights, active, local, target):
  if local.shape != original.shape or weights.shape != original.shape:
    raise ValueError("missing slot")
  assert local.min() >= 0 and local.max() < active.numel(), "local IDs"
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact(active[local], original, msg="original IDs")
  assert weights.dtype == torch.float32
  with ExpertTerms() as trace:
    routed = experts(rows, local, weights)
  factors = weights.unsqueeze(-1)
  mode = experts.config._experts_implementation
  if mode == "eager":
    down = check_eager(experts, rows, local, weights, trace, routed)
  else:
    if mode == "grouped_mm":
      check_offsets(local, active.numel(), trace.offsets)
    ((down, observed, terms),) = trace.terms
    exact(observed, factors, msg="slot multipliers")
    exact(terms, down * factors, msg="slot terms")
    exact(routed, terms.sum(1).to(rows.dtype), msg="slot reduction")
  eps = torch.finfo(rows.dtype).eps
  torch.testing.assert_close(down.double(), target, rtol=0, atol=4 * eps, msg="slot projection")
  expected = (target * factors.double()).sum(1)
  torch.testing.assert_close(routed.double(), expected, rtol=0, atol=8 * eps, msg="routed sum")
  return down, routed


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_active_bank(router_config, dtype):
  _, x, ids, scales = sparse_case(router_config, dtype)
  repeated, rows, _ = repeated_inputs(x, ids, scales)
  use = (ids == repeated).any(1)
  original, weights = ids[use], scales[use]
  active, local = original.unique(sorted=True, return_inverse=True)
  assert active.numel() == 11
  experts, cfg, target = active_bank(router_config, rows, original, active)
  baselines = {}
  for mode in ("batched_mm", "grouped_mm", "eager"):
    cfg._experts_implementation = mode
    baselines[mode] = check_active(experts, rows, original, weights, active, local, target)

  with pytest.raises(ValueError, match="missing slot"):
    check_active(experts, rows, original, weights, active, local[:, :-1], target)
  with pytest.raises(AssertionError, match="original IDs"):
    check_active(experts, rows, original, weights, active, local.roll(1, 1), target)
  left, right = experts.get_parameter("down_proj")[:2]
  saved = left.clone()
  left.copy_(right)
  with pytest.raises(AssertionError, match="slot projection"):
    check_active(experts, rows, original, weights, active, local, target)
  left.copy_(saved)
  check_active(experts, rows, original, weights, active, local, target)

  # Renumber without changing token, slot, original expert or multiplier.
  other = active.numel() - 1 - local
  reverse = partial(check_active, experts, rows, original, weights, active.flip(0), other, target)
  with pytest.raises(AssertionError, match="slot projection"):
    reverse()

  # Swap one pair at a time to avoid a second full bank.
  for matrix in experts.parameters():
    for i in range(matrix.size(0) // 2):
      tmp = matrix[i].clone()
      matrix[i].copy_(matrix[-1 - i])
      matrix[-1 - i].copy_(tmp)

  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  for mode, (fixed, before) in baselines.items():
    cfg._experts_implementation = mode
    down, after = reverse()
    exact(down, fixed, msg=f"{mode} renumbered projections")
    if mode == "eager":
      terms = fixed * weights.unsqueeze(-1)
      exact(before, reductions(terms, local, dtype)[-1], msg="original order")
      exact(after, reductions(terms, other, dtype)[-1], msg="reversed order")
    else:
      exact(after, before, msg=f"{mode} slot order")


def shared_rounding(active, weight, slices):
  if len(slices) != 2:
    raise ValueError("missing down slice")
  dtype = active.dtype
  full = active.double() @ weight.double().T
  pairs = list(zip(active.chunk(2, -1), slices, strict=True))
  left, right = (x.double() @ w.double().T for x, w in pairs)
  torch.testing.assert_close(left + right, full, rtol=0, atol=1e-13, msg="FP64 slice sum")

  # Compare separate casts to separate kernels on exactly the same activation.
  first, second = (torch.nn.functional.linear(x, w) for x, w in pairs)
  for i, (part, reference) in enumerate(((first, left), (second, right))):
    torch.testing.assert_close(
      part.double(), reference, rtol=torch.finfo(dtype).eps, atol=1e-5, msg=f"down slice {i}"
    )
  rounded = left.to(dtype) + right.to(dtype)
  return full, rounded, first + second


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_v2_expert_shared_rounding_controls(dtype):
  half = torch.finfo(dtype).eps / 2
  active = torch.ones((1, 4), dtype=dtype)
  # The first channel loses the tie before cancellation. The second loses it at the sum.
  weight = torch.tensor([[1, half, -1, 0], [1, 0, half, 0]], dtype=dtype)
  slices = weight.chunk(2, 1)
  full, rounded, split = shared_rounding(active, weight, slices)
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact(full, torch.tensor([[half, 1 + half]], dtype=torch.float64))
  exact(full.to(dtype), active.new_tensor([[half, 1]]))
  exact(rounded, active.new_tensor([[0, 1]]))
  exact(split, rounded)
  with pytest.raises(ValueError, match="missing down slice"):
    shared_rounding(active, weight, slices[:1])


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_v2_expert_shared_rounding(router_config, dtype):
  _, x, ids, scales = sparse_case(router_config, dtype)
  _, rows, _ = repeated_inputs(x, ids, scales)
  shared = published_shared(router_config, dtype)
  with ExpertTerms() as trace:
    actual = shared(rows)
  active, weight, down = trace.linears[-1]
  slices = weight.chunk(2, 1)
  full, rounded, split = shared_rounding(active, weight, slices)
  torch.testing.assert_close(down, actual, rtol=0, atol=0)
  torch.testing.assert_close(actual.double(), full, rtol=torch.finfo(dtype).eps, atol=1e-5)
  for result in (rounded, split):
    torch.testing.assert_close(result.double(), full, rtol=0, atol=4 * torch.finfo(dtype).eps)
  with pytest.raises(AssertionError, match="FP64 slice sum"):
    shared_rounding(active, weight, slices[::-1])


def capture_parent(block, rows, active, *, projections=None):
  gate, dispatch, sparse, shared = [], [], [], []

  def rebase(experts, args):
    x, ids, weights = args
    dispatch.append(args)
    if active is None:
      return
    # Search and eager accumulation require strictly increasing original IDs,
    # including idle rows that this invocation would never look up.
    if (
      active.shape != (experts.num_experts,)
      or active.dtype != ids.dtype
      or not (active[1:] > active[:-1]).all()
      or active[0] < 0
      or active[-1] >= block.config.n_routed_experts
    ):
      raise ValueError("invalid expert bank IDs")
    # Keep the full gate's normalization and candidate groups.
    local = torch.searchsorted(active, ids)
    assert (local < active.numel()).all() and torch.equal(active[local], ids), "inactive expert"
    return x, local, weights

  with (
    routing.Rankings() as trace,
    ExpertTerms() as products,
    block.gate.register_forward_hook(lambda _, args, out: gate.append(out)),
    block.experts.register_forward_pre_hook(rebase),
    block.experts.register_forward_hook(lambda _, args, out: sparse.append(out)),
    block.shared_experts.register_forward_hook(lambda _, args, out: shared.append((args[0], out))),
  ):
    output = block(rows.unsqueeze(0))
  (selection,) = gate
  if block.config.model_type == "deepseek_v2":
    routing.check_v2(block.gate, rows, trace.calls, selection)
  else:
    routing.check_live(block.config, block.gate, rows, trace.calls, selection)
  _, weights, ids = selection
  # Dispatch hooks cannot see a substitution inside the expert implementation.
  consumed = [factor for _, factor, _ in products.terms]

  def ordered(values):
    if block.experts.config._experts_implementation != "eager":
      return [values]
    # The sorted local bank preserves original ID order. Eager visits slots first.
    return [values.transpose(0, 1)[ids.T == expert] for expert in ids.unique(sorted=True)]

  expected = ordered(weights.unsqueeze(-1))
  if len(consumed) != len(expected):
    raise ValueError("missing expert multiplication or extra product")
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact(consumed, expected, msg="consumed multipliers")
  if projections is not None:
    exact([p for p, _, _ in products.terms], ordered(projections), msg="consumed projections")
    terms = torch.mul(projections, weights.unsqueeze(-1))
    exact([t for _, _, t in products.terms], ordered(terms), msg="consumed terms")
  (routed,) = sparse
  ((residual, extra),) = shared
  torch.testing.assert_close(residual, rows.unsqueeze(0), rtol=0, atol=0, msg="shared input")
  return dispatch, (routed, extra, output)


def check_parent(rows, original, weights, routed, shared, expected, dispatch, observed):
  if len(dispatch) != 1:
    raise ValueError("dispatch count")
  x, ids, scales = dispatch[0]
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact(x, rows, msg="dispatch input")
  exact(ids, original, msg="dispatch IDs")
  exact(scales, weights, msg="dispatch weights")
  sparse, extra, output = observed
  exact(sparse, routed, msg="parent routed")
  exact(extra, shared.unsqueeze(0), msg="parent shared")
  check_block(output, routed, shared, expected, shape=(1, rows.size(0)))


@pytest.fixture(scope="module", params=[torch.float16, torch.bfloat16])
@torch.no_grad()
def active_parent(router_config, request):
  dtype = request.param
  small, x, ids, scales = sparse_case(router_config, dtype)
  repeated, rows, _ = repeated_inputs(x, ids, scales)
  with torch.device("meta"):
    parent = DeepseekV2Moe(deepcopy(router_config)).eval()
  parent.gate = small.gate
  # Rerun the full gate at this batch shape before allocating the active bank.
  with routing.Rankings() as trace:
    gate = parent.gate(rows)
  routing.check_v2(parent.gate, rows, trace.calls, gate)
  _, _, original = gate
  selected = ids[(ids == repeated).any(1)]
  assert torch.equal(original.sort(1).values, selected.sort(1).values)
  active = original.unique(sorted=True)
  parent.experts, _, target = active_bank(router_config, rows, original, active)
  initialize_shared(parent, dtype)
  shared64 = sum(shared_reference(parent.shared_experts, rows, router_config.moe_intermediate_size))
  return parent, rows, active, target, shared64


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_active_parent(active_parent):
  parent, rows, active, target, shared64 = active_parent
  _, weights, original = parent.gate(rows)
  local = torch.searchsorted(active, original)
  shared = parent.shared_experts(rows)
  expected = (target * weights.double().unsqueeze(-1)).sum(1), shared64
  for mode in ("batched_mm", "grouped_mm", "eager"):
    parent.experts.config._experts_implementation = mode
    _, routed = check_active(parent.experts, rows, original, weights, active, local, target)
    dispatch, observed = capture_parent(parent, rows, active)
    check = partial(check_parent, rows, original, weights, routed, shared, expected)
    check(dispatch, observed)
    with pytest.raises(ValueError, match="dispatch count"):
      check([], observed)
    normalized = weights / weights.sum(1, keepdim=True) * parent.config.routed_scaling_factor
    with pytest.raises(AssertionError, match="dispatch weights"):
      check([(rows, original, normalized)], observed)
    sparse, extra, output = observed
    with pytest.raises(AssertionError, match="parent shared"):
      check(dispatch, (sparse, extra.flip(1), output))
    with pytest.raises(AssertionError, match="shared addition"):
      check(dispatch, (sparse, extra, routed.unsqueeze(0)))


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_single_parent(active_parent):
  check_single_parent(active_parent)


@pytest.mark.parametrize("router_config", ["V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_shared_shape(active_parent):
  parent, rows, *_ = active_parent
  shared = parent.shared_experts
  batch = shared(rows)
  single = shared(rows[:1].unsqueeze(0))

  # Model a backend with a different reduction kernel for one token.
  def shift_one(_, args, output):
    if output.numel() == rows.size(-1):
      output = output.clone()
      output[..., 0] = torch.nextafter(output[..., 0], output.new_tensor(torch.inf))
    return output

  with shared.register_forward_hook(shift_one):
    assert torch.equal(shared(rows), batch)
    assert (shared(rows[:1].unsqueeze(0)) != single).sum() == 1
    check_single_parent(active_parent)
  assert torch.equal(shared(rows[:1].unsqueeze(0)), single)


@pytest.mark.parametrize("router_config", ["V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_projection_shape(active_parent):
  parent, rows, *_ = active_parent
  edits = []

  class SingleProjection(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      result = func(*args, **(kwargs or {}))
      if func is torch.bmm and result.shape == (6, rows.size(-1), 1):
        result = result.clone()
        value = result[0, 0, 0]
        result[0, 0, 0] = torch.nextafter(value, value.new_tensor(torch.inf))
        edits.append(1)
      return result

  with SingleProjection():
    check_single_parent(active_parent)
  assert len(edits) == 4

  def wrong_sum(_, args, output):
    if output.size(0) == 2:
      return torch.nextafter(output, torch.full_like(output, torch.inf))

  with (
    parent.experts.register_forward_hook(wrong_sum),
    pytest.raises(AssertionError, match="slot reduction"),
  ):
    check_single_parent(active_parent)


def check_single_parent(active_parent):
  parent, rows, active, target, shared64 = active_parent
  _, weights, original = parent.gate(rows)
  local = torch.searchsorted(active, original)
  # Match the parent's [batch, tokens, hidden] shape for each exact replay.
  shared = torch.cat([parent.shared_experts(row.unsqueeze(0))[0] for row in rows.split(1)])

  def reduce_slots(projections, scales, mode):
    terms = projections * scales.unsqueeze(-1)
    if mode == "eager":
      return reductions(terms, local, rows.dtype)[-1]
    return terms.sum(1).to(rows.dtype)

  for mode in ("batched_mm", "grouped_mm", "eager"):
    parent.experts.config._experts_implementation = mode
    down, _ = check_active(parent.experts, rows, original, weights, active, local, target)
    parts = []
    for i, row in enumerate(rows.split(1)):
      slot = slice(i, i + 1)
      _, factors, ids = parent.gate(row)
      torch.testing.assert_close(ids, original[slot], rtol=0, atol=0, msg="single-row IDs")
      products, result = check_active(
        parent.experts, row, ids, factors, active, local[slot], target[slot]
      )
      dispatch, observed = capture_parent(parent, row, active)
      reference = (target[slot] * factors.double().unsqueeze(-1)).sum(1), shared64[slot]
      check = partial(check_parent, row, ids, factors, result, shared[slot], reference, dispatch)
      check(observed)
      sparse, extra, output = observed
      changed = torch.nextafter(extra, extra.new_tensor(torch.inf))
      with pytest.raises(AssertionError, match="parent shared"):
        check((sparse, changed, output))
      parts.append((factors, products, result, output[0]))

    scales, products, results, outputs = (torch.cat(v) for v in zip(*parts, strict=True))
    exact = partial(torch.testing.assert_close, rtol=0, atol=0)

    # Hold batch geometry fixed while replacing only the multipliers.
    fixed, replay = check_active(parent.experts, rows, original, scales, active, local, target)
    exact(fixed, down, msg="fixed projections")
    exact(replay, reduce_slots(down, scales, mode), msg="fixed-product reduction")
    # The two single-token calls can select a different projection kernel.
    exact(results, reduce_slots(products, scales, mode), msg="single-row weights")
    exact(results + shared, outputs, msg="single-row sum")


def cutoff_sums(pair, solo, down):
  first, second = pair[2], solo[2]
  union = torch.cat((first, second)).unique(sorted=True)
  if union.tolist() != sorted(down):
    raise ValueError("incomplete expert union")
  vectors = torch.stack([down[i] for i in union.tolist()])
  scores = [logits.softmax(-1) * 16 for logits, _, _ in (pair, solo)]
  for full, (_, weights, ids) in zip(scores, (pair, solo), strict=True):
    assert full.shape == (160,) and ids.shape == (6,) and ids.unique().numel() == 6
    torch.testing.assert_close(weights, full[ids], rtol=0, atol=0, msg="cutoff weights")

  # Change the ID set before changing scores, keeping the global denominator.
  def project(ids, full, factors):
    coefficients = torch.where(torch.isin(union, ids), full[union], 0.0)
    value = coefficients.double() @ vectors
    slots = torch.stack([down[i] for i in ids.tolist()])
    reference = (slots * factors.double().unsqueeze(1)).sum(0)
    torch.testing.assert_close(value, reference, rtol=0, atol=1e-13, msg="cutoff sum")
    return value

  return (
    project(first, scores[0], pair[1]),
    project(second, scores[0], scores[0][second]),
    project(second, scores[1], solo[1]),
  )


def test_v2_expert_cutoff_control():
  # Six slots overlap in five experts. Uniform logits give each slot 16/160.
  logits = torch.zeros(160)
  weights = torch.full((6,), 0.1)
  pair = logits, weights, torch.arange(6)
  solo = logits, weights, torch.arange(6, 0, -1)
  down = {i: torch.tensor([i], dtype=torch.float64) for i in range(7)}
  before, changed, after = cutoff_sums(pair, solo, down)
  assert before.item() == pytest.approx(1.5)
  assert changed.item() == after.item() == pytest.approx(2.1)
  with pytest.raises(ValueError, match="expert union"):
    cutoff_sums(pair, solo, {i: down[i] for i in range(6)})
  bad = weights.clone()
  bad[0] *= 2
  with pytest.raises(AssertionError, match="cutoff weights"):
    cutoff_sums(pair, (logits, bad, solo[2]), down)


@pytest.mark.parametrize("router_config", ["V2"], indirect=True)
@pytest.mark.parametrize(("seed", "row"), [(792, 181), (795, 126)])
@torch.no_grad()
def test_v2_expert_cutoff_replay(router_config, seed, row):
  x, weight = routing.v2_operands(router_config, seed)
  gate = routing.make_v2_gate(router_config, weight)

  def selection(size):
    i = row % size
    inputs = x[row - i : row - i + size]
    with routing.Rankings() as trace:
      output = gate(inputs)
    live = routing.check_v2(gate, inputs, trace.calls, output)
    ref = routing.v2_selection(inputs.double() @ weight.double().T)
    # Both original and rounded references use the same FP32 operands here.
    with pytest.raises(ValueError, match="original group"):
      routing.compare_v2(ref, ref, live)
    assert routing.compare_v2(ref, ref, live, excluded=[i]) == ([], [])
    return tuple(t[i] for t in output)

  pair, solo = selection(2), selection(1)
  down = {}
  for expert in set(pair[2].tolist()) | set(solo[2].tolist()):
    single, _ = isolated_expert(router_config, expert, torch.float32)
    down[expert] = isolated_projection(single, x[row : row + 1])[0]
  before, changed, after = cutoff_sums(pair, solo, down)
  if len(down) == 6:
    assert torch.equal(before, changed)
  else:
    # Accumulation order can vary by BLAS implementation.
    assert seed == 792 and len(down) == 9
    assert (before - changed).abs().max() > 1
  assert (changed - after).abs().max() < 1e-4


def compact_experts(bank, keep):
  config = deepcopy(bank.config)
  config.n_routed_experts = keep.numel()
  with torch.device("meta"):
    compact = DeepseekV2Experts(config).eval()
  for key, weights in bank.named_parameters():
    subset = weights.index_select(0, keep)
    assert subset.shape == compact.get_parameter(key).shape
    compact.register_parameter(key, torch.nn.Parameter(subset, requires_grad=False))
  return compact, config


def test_v2_expert_idle_offsets():
  local = torch.tensor([[9, 6, 4, 3, 10, 5]])
  offsets = torch.tensor([0, 0, 0, 1, 2, 3, 4, 4, 4, 5, 6], dtype=torch.int32)
  check_offsets(local, 11, [offsets, offsets])
  with pytest.raises(ValueError, match="grouped products"):
    check_offsets(local, 11, [offsets])
  shifted = offsets.clone()
  shifted[8] += 1
  with pytest.raises(AssertionError, match="packed offsets"):
    check_offsets(local, 11, [shifted, offsets])
  with pytest.raises(AssertionError, match="down offsets"):
    check_offsets(local, 11, [offsets, shifted])


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@torch.no_grad()
def test_v2_expert_idle_removal(active_parent):
  parent, rows, active, target, _ = active_parent
  bank = parent.experts
  for row, reference in zip(rows.split(1), target.split(1), strict=True):
    _, weights, ids = parent.gate(row)
    local = torch.searchsorted(active, ids)
    selected, compact_ids = ids.unique(sorted=True, return_inverse=True)
    assert selected.numel() == 6 and active.numel() == 11
    keep = torch.searchsorted(active, selected)
    compact, config = compact_experts(bank, keep)
    for mode in ("batched_mm", "grouped_mm", "eager"):
      bank.config._experts_implementation = config._experts_implementation = mode
      full = check_active(bank, row, ids, weights, active, local, reference)
      reduced = check_active(compact, row, ids, weights, selected, compact_ids, reference)
      torch.testing.assert_close(reduced, full, rtol=0, atol=0, msg=f"{mode} idle experts")
      with pytest.raises(AssertionError, match="original IDs"):
        check_active(compact, row, ids, weights, selected.flip(0), compact_ids, reference)


@pytest.mark.parametrize("router_config", ["V2", "V2-Lite"], indirect=True)
@pytest.mark.parametrize("mode", ["batched_mm", "grouped_mm", "eager"])
@torch.no_grad()
def test_v2_expert_hidden_multiplier(active_parent, mode, monkeypatch):
  parent, rows, active, _, _ = active_parent
  check_hidden_multiplier(parent, rows[:1], active, mode, monkeypatch)


def check_hidden_multiplier(parent, row, active, mode, monkeypatch):
  experts = parent.experts
  forward = experts.forward
  experts.config._experts_implementation = mode
  dispatch, baseline = capture_parent(parent, row, active)
  routed, shared, output = baseline
  _, ids, weights = dispatch[0]
  local = ids if active is None else torch.searchsorted(active, ids)
  # Require an actual one-step change invisible after the shared addition.
  for step in range(2 * weights.size(1)):
    slot, direction = divmod(step, 2)
    altered = weights.clone()
    value = weights[0, slot]
    altered[0, slot] = torch.nextafter(value, value.new_tensor((-math.inf, math.inf)[direction]))
    candidate = forward(row, local, altered)
    if torch.equal(candidate.unsqueeze(0) + shared, output):
      break
  else:
    pytest.fail(f"no hidden {mode} multiplier")
  assert (weights != altered).sum() == 1

  def edit(x, indices, factors):
    torch.testing.assert_close(factors, weights, rtol=0, atol=0)
    return forward(x, indices, altered)

  outputs = []
  with (
    monkeypatch.context() as patch,
    parent.register_forward_hook(lambda _, args, out: outputs.append(out)),
  ):
    patch.setattr(experts, "forward", edit)
    with pytest.raises(AssertionError, match="consumed multipliers"):
      capture_parent(parent, row, active)
    patch.setattr(experts, "forward", lambda *args: routed)
    with pytest.raises(ValueError, match="missing expert multiplication"):
      capture_parent(parent, row, active)
  torch.testing.assert_close(outputs, [output, output], rtol=0, atol=0)
  restored = capture_parent(parent, row, active)
  torch.testing.assert_close(restored, (dispatch, baseline), rtol=0, atol=0)


@pytest.fixture(scope="module", params=[torch.bfloat16, torch.float16])
@torch.no_grad()
def v3_block(router_config, request):
  cfg = deepcopy(router_config)
  assert cfg.model_type == "deepseek_v32" and cfg.n_shared_experts == 1
  assert cfg.moe_intermediate_size == 2048 and cfg.hidden_act == "silu"
  cfg.moe_intermediate_size = 8
  cfg._experts_implementation = "batched_mm"
  with torch.random.fork_rng(devices=[]):
    block = DeepseekV32MoE(cfg).eval()
  g = torch.Generator().manual_seed(797)
  for p in (*block.experts.parameters(), *block.shared_experts.parameters()):
    p.normal_(0, 1 / math.sqrt(p.size(-1)), generator=g)
  return block.to(request.param)


def v3_dispatch(block, row, ids, factors, mode="batched_mm"):
  block.config._experts_implementation = mode
  if mode == "eager":
    with ExpertTerms() as terms:
      actual = block.experts(row, ids, factors)
    return check_eager(block.experts, row, ids, factors, terms, actual), actual
  with ExpertProducts(tokens=1, slots=8, width=8, hidden=7168) as trace:
    actual = block.experts(row, ids, factors)
  routed = check_products(block, row, ids, factors, trace.calls, mode == "grouped_mm")
  torch.testing.assert_close(actual, routed, rtol=0, atol=0, msg=f"{mode} sum")
  return trace.calls["selected"], actual


def align_slots(ids, picks, factors, down):
  # Match by expert ID. Both permutations must use each original slot exactly once.
  if ids.shape != picks.shape or ids.shape != factors.shape or ids.shape != down.shape[:2]:
    raise ValueError("incomplete slot alignment")
  matches = picks.unsqueeze(-1) == ids.unsqueeze(1)
  if not (matches.sum(1) == 1).all() or not (matches.sum(2) == 1).all():
    raise ValueError("invalid slot alignment")
  order = matches.nonzero()[:, 2].view_as(ids)
  return factors.gather(1, order), down.gather(1, order.unsqueeze(-1).expand_as(down))


@pytest.mark.parametrize("seed", range(791, 797))
@torch.no_grad()
def test_v3_expert_bias_replay(v3_block, seed):
  dtype = v3_block.experts.down_proj.dtype
  x, (_, before), (_, after) = routing.bias_pair(v3_block.config, seed, dtype)
  stable, reordered, different = routing.check_normalization(before, after)
  rows = set((~stable | reordered).nonzero().flatten().tolist())
  # Always replay the observed cancellation row, even with a different top-k order.
  if seed == 793:
    rows.add(169)
  for i in sorted(rows):
    token = x[i : i + 1]
    factors, ids = (v[i : i + 1] for v in before[1:])
    scales, picks = (v[i : i + 1] for v in after[1:])
    left, original = v3_dispatch(v3_block, token, ids, factors)
    right, result = v3_dispatch(v3_block, token, picks, scales)
    if not stable[i]:
      # Seven shared experts must keep their projections despite renormalization.
      a, b = (ids[0, :, None] == picks[0, None, :]).nonzero(as_tuple=True)
      assert a.numel() == 7 and not torch.equal(result, original)
      torch.testing.assert_close(left[:, a], right[:, b], rtol=0, atol=0)
      continue
    aligned, fixed = align_slots(ids, picks, factors, left)
    replayed, middle = v3_dispatch(v3_block, token, picks, aligned)
    exact = partial(torch.testing.assert_close, rtol=0, atol=0)
    exact(right, fixed, msg="permuted projections")
    exact(replayed, fixed, msg="fixed projections")
    if not different[i]:
      exact(middle, result)
    # Reorder complete terms, without multiplying again in the new slot order.
    terms = left * factors.unsqueeze(-1)
    _, permuted = align_slots(ids, picks, factors, terms)
    exact(middle, permuted.sum(1).to(dtype), msg="order alone")


def test_v3_expert_cancellation():
  # Freeze one channel from BF16 seed 793, row 169, channel 7085 as exact dyadics.
  ids = torch.tensor([[188, 171, 166, 4, 35, 137, 139, 190]])
  picks = torch.tensor([[166, 171, 35, 137, 4, 188, 139, 190]])
  down = torch.tensor([[-624, -568, -1704, 6464, -720, -1512, 3856, -35]]) / 4096
  weights = (
    torch.tensor([[10893292, 10729115, 10763541, 11014132, 10088263, 10316106, 10238719, 9842904]])
    / 2**25
  )
  aligned, fixed = align_slots(ids, picks, weights, down.unsqueeze(-1))
  changed = aligned + torch.tensor([[1, 1, 1, 1, 2, 2, 0, 0]]) / 2**25

  # Make the accumulator order explicit independently of the host reduction kernel.
  def accumulate(terms):
    total = torch.zeros(1)
    for term in terms.unbind(1):
      total += term
    return total.bfloat16().item()

  assert accumulate(down * weights) == 0.41015625
  assert accumulate(fixed.squeeze(-1) * aligned) == 0.408203125
  assert accumulate(fixed.squeeze(-1) * changed) == 0.41015625
  with pytest.raises(ValueError, match="slot alignment"):
    align_slots(ids, picks, weights, fixed[:, :-1])
  with pytest.raises(ValueError, match="slot alignment"):
    align_slots(ids, picks.clamp(max=189), weights, fixed)


def check_v3_sum(mode, ids, factors, down, ideal, actual):
  # Projection kernels can round differently. Check each against the same FP64
  # slots, then require the exact reduction on that implementation's products.
  tolerance = 2 * torch.finfo(down.dtype).eps
  torch.testing.assert_close(
    down.double(), ideal, rtol=tolerance, atol=tolerance, msg="slot projection"
  )
  terms = down * factors.unsqueeze(-1)
  expected = (
    reductions(terms, ids, down.dtype)[-1] if mode == "eager" else terms.sum(1).to(down.dtype)
  )
  torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=f"{mode} fixed products")


@pytest.mark.parametrize("seed,index", [(792, 83), (792, 199), (793, 169), (794, 120), (796, 210)])
@torch.no_grad()
def test_v3_expert_parent(v3_block, seed, index):
  block = v3_block
  x, first, second = routing.bias_pair(block.config, seed, block.experts.down_proj.dtype)
  row = x[index : index + 1]
  for gate, batch in (first, second):
    block.gate = gate
    with routing.Rankings() as trace:
      selection = gate(row)
    live = routing.check_live(block.config, gate, row, trace.calls, selection)
    assert torch.equal(live.experts[0], batch[2][index].sort().values)
    _, factors, ids = selection
    ideal, expected = reference(block, row, ids, factors)
    shared = block.shared_experts(row)
    for mode in ("batched_mm", "grouped_mm", "eager"):
      down, routed = v3_dispatch(block, row, ids, factors, mode)
      dispatch, observed = capture_parent(block, row, None)
      check_parent(row, ids, factors, routed, shared, expected, dispatch, observed)
      check_v3_sum(mode, ids, factors, down, ideal, routed)


@pytest.mark.parametrize("mode", ["batched_mm", "grouped_mm", "eager"])
@torch.no_grad()
def test_v3_expert_hidden_multiplier(v3_block, mode, monkeypatch):
  x, (gate, _), _ = routing.bias_pair(v3_block.config, 793, v3_block.experts.down_proj.dtype)
  v3_block.gate = gate
  check_hidden_multiplier(v3_block, x[169:170], None, mode, monkeypatch)


def test_v3_expert_fixed_products():
  # A grouped projection may differ from the batched result within its own FP64 bound.
  ids = torch.arange(8).unsqueeze(0)
  factors = torch.full((1, 8), 0.3125)
  down = torch.eye(8, dtype=torch.float16).unsqueeze(0)
  actual = (down * factors.unsqueeze(-1)).sum(1).half()
  edited = down.clone()
  edited[0, 0, 0] += torch.finfo(down.dtype).eps
  for mode in ("batched_mm", "grouped_mm", "eager"):
    check_v3_sum(mode, ids, factors, down, down.double(), actual)
    with pytest.raises(AssertionError, match="slot projection"):
      check_v3_sum(mode, ids, factors, down.roll(1, 1), down.double(), actual)
    with pytest.raises(AssertionError, match="fixed products"):
      check_v3_sum(mode, ids, factors, edited, down.double(), actual)


@pytest.fixture(
  scope="module", params=[(792, 83, 208, 89), (792, 199, 139, 132), (794, 120, 209, 98)]
)
@torch.no_grad()
def v3_wide(router_config, request):
  return build_v3_wide(router_config, request.param)


def build_v3_wide(router_config, case, *, fp8_ops=None):
  seed, index, lost, gained = case
  cfg = deepcopy(router_config)
  assert cfg.model_type == "deepseek_v32" and cfg.n_shared_experts == 1
  assert cfg.moe_intermediate_size == 2048 and cfg.hidden_act == "silu"
  x, first, second = routing.bias_pair(cfg, seed, torch.bfloat16)
  row = x[index : index + 1]
  selections = [
    (gate, batch[1][index : index + 1], batch[2][index : index + 1])
    for gate, batch in (first, second)
  ]
  before, after = (set(ids[0].tolist()) for _, _, ids in selections)
  assert before - after == {lost} and after - before == {gained}
  active = torch.tensor(sorted(before | after))
  assert active.numel() == 9
  compact = deepcopy(cfg)
  compact.n_routed_experts = active.numel()
  with torch.device("meta"):
    parent = DeepseekV32MoE(cfg).eval()
    bank = DeepseekV32Experts(compact).eval().to(row.dtype)
  assert bank.gate_up_proj.shape == (9, 4096, 7168)
  assert bank.down_proj.shape == (9, 7168, 2048)
  assert sum(p.numel() for p in bank.parameters()) == 9 * 3 * 7168 * 2048
  parent.experts = bank.to_empty(device="cpu")

  # Generate by original ID, never by compact position. Only one FP32 expert is needed.
  ideal = {}
  isolated = {mode: row.new_empty((9, 7168)) for mode in ("batched_mm", "grouped_mm", "eager")}
  local, unit = torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1)
  for i, expert in enumerate(active.tolist()):
    single, config = isolated_expert(cfg, expert, row.dtype, DeepseekV32Experts)
    for name, matrix in single.named_parameters():
      dest = bank.get_parameter(name)[i]
      if fp8_ops is None:
        dest.copy_(matrix[0])
      else:
        restore_expert_row(fp8_ops, cfg, expert, name, matrix[0], dest)
    ideal[expert] = isolated_projection(single, row)[0]
    for mode, products in isolated.items():
      config._experts_implementation = mode
      product = single(row, local, unit)
      assert product.shape == row.shape and product.dtype == row.dtype
      products[i] = product[0]
  initialize_shared(parent, row.dtype)
  shared64 = shared_projection(parent.shared_experts, row)
  return parent, row, active, selections, ideal, isolated, shared64


def check_isolated(active, ideal, products):
  if products.size(0) != active.numel() or set(ideal) != set(active.tolist()):
    raise ValueError("missing expert projection")
  for expert, down in zip(active.tolist(), products, strict=True):
    torch.testing.assert_close(
      down.double(),
      ideal[expert],
      rtol=0,
      atol=4 * torch.finfo(down.dtype).eps,
      msg=f"isolated expert {expert}",
    )


@torch.no_grad()
def test_v3_expert_wide_projections(v3_wide):
  parent, row, active, _, ideal, isolated, shared64 = v3_wide
  for mode, products in isolated.items():
    check_isolated(active, ideal, products)
    wrong = products.clone()
    wrong[:2] = products[:2].flip(0)
    with pytest.raises(AssertionError, match="isolated expert"):
      check_isolated(active, ideal, wrong)
    with pytest.raises(ValueError, match="missing expert"):
      check_isolated(active, ideal, products[:-1])
    assert products.dtype == torch.bfloat16, mode
  with pytest.raises(ValueError, match="missing expert"):
    check_isolated(active, {}, isolated["eager"])
  shared = parent.shared_experts(row)
  torch.testing.assert_close(
    shared.double(), shared64, rtol=0, atol=4 * torch.finfo(row.dtype).eps, msg="shared projection"
  )


@torch.no_grad()
def test_v3_expert_bank_identity(v3_block):
  x, (gate, _), _ = routing.bias_pair(v3_block.config, 792, v3_block.experts.down_proj.dtype)
  v3_block.gate = gate
  v3_block.config._experts_implementation = "batched_mm"
  row = x[83:84]
  active = torch.arange(256)
  baseline = capture_parent(v3_block, row, active)
  # Neither of the last two experts is selected. Every live ID still maps correctly.
  assert baseline[0][0][1].max() < 254
  duplicate = active.clone()
  duplicate[-1] = duplicate[-2]
  for wrong in (duplicate, active[:-1]):
    with pytest.raises(ValueError, match="expert bank"):
      capture_parent(v3_block, row, wrong)
  torch.testing.assert_close(capture_parent(v3_block, row, active), baseline, rtol=0, atol=0)


@torch.no_grad()
def test_v3_expert_wide_parent(v3_wide):
  check_wide_parent(v3_wide)


@torch.no_grad()
def test_v3_expert_fp8_bank_parent(fp8_bank):
  check_wide_parent(fp8_bank)


def check_wide_parent(case):
  parent, row, active, selections, ideal, isolated, shared64 = case
  shared = parent.shared_experts(row)
  outputs = {}
  for gate, batch_weights, batch_ids in selections:
    parent.gate = gate
    _, factors, ids = gate(row)
    assert torch.equal(ids.sort(1).values, batch_ids.sort(1).values)
    target = torch.stack([ideal[i] for i in ids[0].tolist()])[None]
    local = torch.searchsorted(active, ids)
    expected = (target * factors.double().unsqueeze(-1)).sum(1), shared64
    # Exclude one selected ID without changing the number or order of bank rows.
    missing = active.clone()
    assert active[-1] in ids
    missing[-1] += 1
    with pytest.raises(AssertionError, match="inactive expert"):
      capture_parent(parent, row, missing)
    with pytest.raises(AssertionError, match="original IDs"):
      check_active(parent.experts, row, ids, factors, active, local.roll(1, 1), target)

    for mode, products in isolated.items():
      parent.experts.config._experts_implementation = mode
      down, routed = check_active(parent.experts, row, ids, factors, active, local, target)
      exact = partial(torch.testing.assert_close, rtol=0, atol=0)
      exact(down, products[local], msg="isolated projections")
      dispatch, observed = capture_parent(parent, row, active, projections=down)
      check = partial(check_parent, row, ids, factors, routed, shared, expected)
      check(dispatch, observed)
      with pytest.raises(AssertionError, match="dispatch weights"):
        check([(row, ids, factors.roll(1, 1))], observed)
      with pytest.raises(AssertionError, match="dispatch IDs"):
        check([(row, ids.roll(1, 1), factors)], observed)
      # Replay the 256-row multipliers only after restoring the live slot order.
      batch = products[torch.searchsorted(active, batch_ids)]
      weights, aligned = align_slots(batch_ids, ids, batch_weights, batch)
      exact(aligned, down, msg="batch projections")
      replay = parent.experts(row, local, weights)
      check_v3_sum(mode, ids, weights, down, target, replay)
      output = observed[-1]
      if mode in outputs:
        assert not torch.equal(outputs[mode], output)
      outputs[mode] = output


def check_fp16_cancellation(block):
  # Freeze the two expert 53 inputs at seed 792, row 83. Only channel 4 differs.
  inputs = torch.tensor([-1744896, -64896, -419584, -292096, 1551, -43936, 90496, -147584]) / 2**20
  other = inputs.clone()
  other[4] = 1553 / 2**20
  weight = block.experts.down_proj[53, 2769].float()
  even_first = [0, 2, 4, 6, 1, 3, 5, 7]
  zero = torch.zeros((), dtype=torch.float32)
  initial = sum((inputs * weight)[even_first], zero).half()
  terms = other * weight
  middle = sum(terms[even_first], zero).half()
  restored = sum(terms, zero).half()
  assert initial == restored == 0.42041015625
  assert middle == 0.420166015625
  boundary = (initial.double() + middle.double()) / 2
  assert boundary - terms.double().sum() == 9 * 2**-30
  assert sum(terms, zero).double() == boundary


@pytest.mark.parametrize("seed,index", [(792, 83), (792, 199), (793, 169), (794, 120), (796, 210)])
@torch.no_grad()
def test_v3_expert_exchange(v3_block, seed, index):
  block = v3_block
  dtype = block.experts.down_proj.dtype
  x, first, second = routing.bias_pair(block.config, seed, dtype)
  row = x[index : index + 1]
  for gate, _ in (first, second):
    block.gate = gate
    _, factors, ids = gate(row)
    batched, _, grouped = check_exchange(block, row, ids, factors, shape=(1, 1))
    if (seed, index) != (792, 83) or gate is not first[0]:
      continue
    if dtype == torch.float16:
      check_fp16_cancellation(block)
      continue
    channel = 937
    slot, low, high = midpoint(
      block, row, ids, batched, channel, token=0, expert=208, distance=2**-24
    )
    assert (low, high) == (1.3515625, 1.359375)
    for trace in (batched, grouped):
      assert trace["selected"][0, slot, channel].item() in (low, high)
    with pytest.raises(AssertionError, match="midpoint"):
      midpoint(block, row, ids, batched, channel, token=0, expert=208, distance=2**-27)

    block.config._experts_implementation = "batched_mm"
    shared = block.shared_experts(row)
    results = []
    for endpoint in (low, high):
      down = batched["down"].clone()
      down[slot, channel] = endpoint
      with SwapProduct("down", batched["down"], down) as swap:
        replay, output = capture(block, row, shape=(1, 1), slots=8)
      assert swap.hits == 1
      routed = check_reduction(replay, down, factors)
      torch.testing.assert_close(output[0], routed + shared, rtol=0, atol=0)
      results.append(output)
    assert (results[0] != results[1]).nonzero().tolist() == [[0, 0, channel]]


def verify_pair(parent, rows, active, ids, factors, target, shared64):
  bank = parent.experts
  mode = bank.config._experts_implementation
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)

  def observe(x, picks, weights, ideal, extra):
    local = torch.searchsorted(active, picks)
    down, routed = check_active(bank, x, picks, weights, active, local, ideal)
    shared = parent.shared_experts(x)
    expected = (ideal * weights.double().unsqueeze(-1)).sum(1), extra
    dispatch, observed = capture_parent(parent, x, active, projections=down)
    check = partial(check_parent, x, picks, weights, routed, shared, expected)
    check(dispatch, observed)
    if x.size(0) == 2:
      with pytest.raises(AssertionError, match="dispatch input"):
        check([(x.flip(0), picks, weights)], observed)
      sparse, branch, output = observed
      with pytest.raises(AssertionError, match="parent shared"):
        check(dispatch, (sparse, branch.flip(1), output))
    return down, routed, shared, observed[-1][0]

  down, _, shared, _ = observe(rows, ids, factors, target, shared64)
  parts = []
  for i, row in enumerate(rows.split(1)):
    token = slice(i, i + 1)
    _, scales, picks = parent.gate(row)
    _, ideal = align_slots(ids[token], picks, factors[token], target[token])
    products, routed, extra, output = observe(row, picks, scales, ideal, shared64[token])
    weights, aligned = align_slots(picks, ids[token], scales, products)
    # The single-row sum is only comparable in the same slot order. Eager
    # already visits experts by ascending ID regardless of slot order.
    if mode != "eager" and not torch.equal(picks, ids[token]):
      routed = (aligned * weights.unsqueeze(-1)).sum(1).to(row.dtype)
      output = routed + extra
    parts.append((weights, aligned, routed, extra, output))

  # Hold the pair's dispatch and projections fixed. Only the gate factors change.
  weights, products, routed, extra, outputs = (torch.cat(v) for v in zip(*parts, strict=True))
  projections, replay = check_active(
    bank, rows, ids, weights, active, torch.searchsorted(active, ids), target
  )
  exact(projections, down, msg="fixed pair projections")
  check_v3_sum(mode, ids, weights, down, target, replay)
  fixed = (products == down).all(1)
  assert fixed.any()
  exact(replay[fixed], routed[fixed], msg="same products")
  fixed &= shared == extra
  assert fixed.any()
  exact((replay + shared)[fixed], outputs[fixed], msg="same shared addition")


@torch.no_grad()
def test_v3_expert_wide_pair(v3_wide):
  check_wide_pair(v3_wide)


def check_wide_pair(case):
  parent, row, active, selections, ideal, isolated, shared64 = case
  rows = row.repeat(2, 1)
  rows[1, 0] += 0.125
  references = [
    ideal,
    {
      expert: isolated_projection(parent.experts, rows[1:], i)[0]
      for i, expert in enumerate(active.tolist())
    },
  ]
  shared = torch.cat([shared64, shared_projection(parent.shared_experts, rows[1:])])
  repeated = []
  for gate, _, _ in selections:
    parent.gate = gate
    _, factors, ids = gate(rows)
    counts = (active[:, None] == ids.flatten()).sum(1)
    repeated.append(int((counts == 2).sum()))
    assert (counts <= 2).all()
    target = torch.stack(
      [
        torch.stack([ref[i] for i in picks.tolist()])
        for ref, picks in zip(references, ids, strict=True)
      ]
    )
    for mode in isolated:
      parent.experts.config._experts_implementation = mode
      verify_pair(parent, rows, active, ids, factors, target, shared)
  # One policy uses all nine experts, the other leaves one range empty.
  assert sorted(repeated) == [7, 8]


@pytest.fixture(scope="module")
def expert_fp8_ops(router_config):
  from transformers import FineGrainedFP8Config
  from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

  assert router_config.model_type == "deepseek_v32"
  cfg = FineGrainedFP8Config.from_dict(router_config.quantization_config)
  assert isinstance(cfg, FineGrainedFP8Config)
  assert cfg.scale_fmt == "ue8m0" and tuple(cfg.weight_block_size) == (128, 128)
  return FineGrainedFP8HfQuantizer(cfg, pre_quantized=False).get_quantize_ops()


def restore_expert(ops, key: str, source: torch.Tensor, converted: dict) -> torch.Tensor:
  """Check synthetic V3.2 tiles against their source before allowing dequantization."""
  n, rows, cols = source.shape
  name = key + "_scale_inv"
  weight, scale = converted.get(key), converted.get(name)
  if weight is None or weight.shape != source.shape or weight.dtype != torch.float8_e4m3fn:
    raise ValueError(f"wrong E4M3 weight for {key}")
  if (
    not n
    or not rows
    or not cols
    or rows % 128
    or cols % 128
    or scale is None
    or scale.shape != (n, rows // 128, cols // 128)
    or scale.dtype not in (torch.float8_e8m0fnu, torch.uint8, torch.float32)
  ):
    raise ValueError(f"wrong grid for {name}")

  # The reverse converter infers its tile size from the grid and can broadcast experts.
  tiles = source.view(n, rows // 128, 128, cols // 128, 128)
  peaks = tiles.abs().amax((2, 4)).double()
  expected = torch.where(peaks == 0, 1.0, (peaks / 448).log2().ceil().exp2()).float()
  values = (scale.float() - 127).exp2() if scale.dtype == torch.uint8 else scale.float()
  torch.testing.assert_close(values, expected, rtol=0, atol=0, msg=name)
  # Encode magnitude independently of the framework's FP8 cast. Eight codes per
  # power of two, with the lowest interval sharing the subnormal spacing.
  for matrix, factors, actual in zip(tiles, expected, weight, strict=True):
    scaled = matrix.float() / factors[:, None, :, None]
    magnitude = scaled.abs()
    step = (magnitude.log2().floor() - 3).clamp_min(-9)
    codes = (magnitude / step.exp2()).round() + 8 * (step + 9)
    bits = codes.byte() | (scaled.signbit().byte() << 7)
    assert torch.equal(bits.view_as(actual), actual.view(torch.uint8)), f"{key} E4M3 bytes"
  (restored,) = ops.reverse_op.convert(converted)[key]
  dtype = torch.float32 if scale.dtype == torch.float32 else torch.bfloat16
  assert restored.shape == source.shape and restored.dtype == dtype, key
  reference = weight.float().view_as(tiles) * expected[:, :, None, :, None]
  assert torch.equal(restored.float(), reference.view_as(source)), f"{key} reconstruction"
  return restored


@pytest.mark.parametrize("dtype", [torch.float8_e8m0fnu, torch.uint8, torch.float32])
def test_v3_expert_fp8_grid(expert_fp8_ops, dtype):
  ops = expert_fp8_ops
  tiles = torch.tensor([[[3.0, -9.0], [7.0, 7.5]], [[12.0, -9.0], [3.5, 0.0]]])
  x = tiles.repeat_interleave(128, 1).repeat_interleave(128, 2).bfloat16()
  key = "down_proj"
  name = key + "_scale_inv"
  out = ops.convert({key: x})
  scales = out[name]
  assert scales.dtype == torch.float8_e8m0fnu
  if dtype == torch.float32:
    scales = scales.float()
  elif dtype == torch.uint8:
    scales = scales.view(torch.uint8)
  check = partial(restore_expert, ops, key, x)
  with pytest.raises(ValueError, match="down_proj_scale_inv"):
    check({key: out[key]})
  for missing in (scales[:1], scales[0], scales[:, :1], scales[..., :1]):
    with pytest.raises(ValueError, match="down_proj_scale_inv"):
      check({key: out[key], name: missing})
  swapped = scales.view(torch.uint8).flip(0).view(dtype)
  for wrong in (swapped, out[name].view(torch.uint8).float()):
    with pytest.raises(AssertionError, match="down_proj_scale_inv"):
      check({key: out[key], name: wrong})
  with pytest.raises(ValueError, match="down_proj_scale_inv"):
    check({key: out[key], name: scales.bfloat16()})
  restored = check({key: out[key], name: scales})
  assert restored.dtype == (torch.float32 if dtype == torch.float32 else torch.bfloat16)
  torch.testing.assert_close(restored, x.to(restored.dtype), rtol=0, atol=0)


def test_v3_expert_fp8_rounding(expert_fp8_ops):
  # The peak fixes the scale at 1. Include ties around zero and on both sides of 1.
  x = torch.zeros(1, 128, 128, dtype=torch.bfloat16)
  x[0, 0, :7] = torch.tensor([448.0, 2**-10, -(2**-10), 3 * 2**-10, 0.96875, 1.0625, 1.1875])
  out = expert_fp8_ops.convert({"down_proj": x})
  bits = out["down_proj"].view(torch.uint8)
  assert bits[0, 0, :7].tolist() == [126, 0, 128, 2, 56, 56, 58]
  for missing in (None, x, out["down_proj"][:, :-1]):
    with pytest.raises(ValueError, match="E4M3 weight"):
      restore_expert(expert_fp8_ops, "down_proj", x, dict(out, down_proj=missing))
  bits[0, 0, 5] ^= 1
  with pytest.raises(AssertionError, match="down_proj E4M3"):
    restore_expert(expert_fp8_ops, "down_proj", x, out)
  bits[0, 0, 5] ^= 1
  restored = restore_expert(expert_fp8_ops, "down_proj", x, out)
  assert restored[0, 0, :7].tolist() == [448.0, 0.0, -0.0, 2**-8, 1.0, 1.0, 1.25]


@pytest.fixture(scope="module")
@torch.no_grad()
def fp8_208(router_config, expert_fp8_ops):
  x, first, second = routing.bias_pair(router_config, 792, torch.bfloat16)
  assert 208 in first[1][2][83] and 208 not in second[1][2][83]
  original, _ = isolated_expert(router_config, 208, x.dtype, DeepseekV32Experts)
  restored = deepcopy(original)
  for key, source in original.named_parameters():
    out = expert_fp8_ops.convert({key: source})
    scale = out[key + "_scale_inv"]
    assert scale.dtype == torch.float8_e8m0fnu
    recovered = restore_expert(expert_fp8_ops, key, source, out)
    assert recovered.dtype == source.dtype and not torch.equal(source, recovered)
    restored.get_parameter(key).copy_(recovered)
  return x[83:84], original, restored


def test_v3_expert_fp8_draws(fp8_208):
  _, original, _ = fp8_208
  # A single row uses the same initial uniforms as the full expert bank.
  g = torch.Generator().manual_seed(797 + 208)
  row = routing.normal_blocks((7168,), generator=g) * (1 / math.sqrt(7168))
  expected = row.bfloat16()
  assert expected[[1899, 6152]].tolist() == [-1.8596649169921875e-05, -1.1175870895385742e-06]
  torch.testing.assert_close(original.gate_up_proj[0, 0], expected, rtol=0, atol=0)


def fp8_midpoint(net, row, channel=2053):
  packed = (row.double() @ net.gate_up_proj[0].double().T).bfloat16()
  gate, up = packed[0].double().chunk(2)
  active = (gate * gate.sigmoid()).bfloat16() * up.bfloat16()
  terms = active.float() * net.down_proj[0, channel].float()
  assert terms.shape == (2048,)
  zero = torch.zeros((), dtype=torch.float32)
  serial = sum(terms, zero)
  split = sum(terms[::2], zero) + sum(terms[1::2], zero)
  low, high = split.bfloat16(), serial.bfloat16()
  assert torch.nextafter(low, low.new_tensor(torch.inf)) == high, "midpoint endpoints"
  center = (low.double() + high.double()) / 2
  assert split < center < serial and center < terms.double().sum() < high, "midpoint order"
  return low.item(), high.item()


@torch.no_grad()
def test_v3_expert_fp8_width(fp8_208):
  row, original, restored = fp8_208
  assert row.shape == (1, 7168) and restored.intermediate_dim == 2048
  local, unit = torch.zeros((1, 1), dtype=torch.long), torch.ones((1, 1))
  baseline = original(row, local, unit)
  outputs = [baseline]
  low, high = fp8_midpoint(restored, row)
  assert (low, high) == (0.006988525390625, 0.00701904296875)
  for keys in (("gate_up_proj",), ("down_proj",), ("gate_up_proj", "down_proj")):
    net = deepcopy(original)
    for name in keys:
      net.get_parameter(name).copy_(restored.get_parameter(name))
    ideal = isolated_projection(net, row)
    for mode in ("batched_mm", "grouped_mm", "eager"):
      net.config._experts_implementation = mode
      observed = net(row, local, unit)
      torch.testing.assert_close(
        observed.double(), ideal, rtol=0, atol=2 * torch.finfo(row.dtype).eps
      )
      if len(keys) == 2:
        assert observed[0, 2053].item() in (low, high)
      if mode == "batched_mm":
        assert all(not torch.equal(observed, earlier) for earlier in outputs)
        outputs.append(observed)
  with pytest.raises(AssertionError, match="midpoint"):
    fp8_midpoint(restored, row, channel=2054)


def replay_fp8_slot(parent, active, down, expected, dispatch, endpoint):
  row, ids, factors = dispatch
  if (ids == 208).sum() != 1:
    raise ValueError("expected one slot for expert 208")
  changed = down.clone()
  changed[..., 2053][ids == 208] = endpoint
  shared = parent.shared_experts(row.unsqueeze(0))[0]
  with (
    SwapProduct("down", down.flatten(0, 1), changed.flatten(0, 1)) as swap,
    ExpertTerms() as trace,
  ):
    actual, observed = capture_parent(parent, row, active)
  assert swap.hits == 1
  ((selected, weights, terms),) = trace.terms
  torch.testing.assert_close(
    (selected, weights, terms),
    (changed, factors.unsqueeze(-1), changed * factors.unsqueeze(-1)),
    rtol=0,
    atol=0,
  )
  routed = terms.sum(1).to(row.dtype)
  check_parent(row, ids, factors, routed, shared, expected, actual, observed)
  return terms, routed, observed[-1]


@pytest.mark.parametrize("v3_wide", [(792, 83, 208, 89)], indirect=True)
@torch.no_grad()
def test_v3_expert_fp8_parent(v3_wide, fp8_208, monkeypatch):
  parent, row, active, selections, ideal, isolated, shared64 = v3_wide
  token, original, restored = fp8_208
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact(row, token)
  bank = parent.experts
  monkeypatch.setattr(bank.config, "_experts_implementation", "batched_mm")
  index = (active == 208).nonzero().item()
  live, idle = (selection[0] for selection in selections)
  # PyTorch registers submodules in _modules, outside the instance dictionary.
  monkeypatch.setitem(parent._modules, "gate", idle)
  control = capture_parent(parent, row, active)
  assert 208 not in control[0][0][1]
  parent.gate = live
  baseline = capture_parent(parent, row, active)
  (dispatch,) = baseline[0]
  _, ids, factors = dispatch
  slot = (ids[0] == 208).nonzero().item()
  local = torch.searchsorted(active, ids)
  target = torch.stack([ideal[i] for i in ids[0].tolist()])[None]
  target[0, slot] = isolated_projection(restored, row)[0]
  for key, source in original.named_parameters():
    exact(bank.get_parameter(key)[index], source[0])
  try:
    for key, parameter in restored.named_parameters():
      bank.get_parameter(key)[index].copy_(parameter[0])
    parent.gate = idle
    exact(capture_parent(parent, row, active), control)
    parent.gate = live
    down, routed = check_active(bank, row, ids, factors, active, local, target)
    other = ids != 208
    exact(down[other], isolated["batched_mm"][local[other]])
    single = restored(row, torch.zeros((1, 1), dtype=torch.long), torch.ones((1, 1)))
    exact(down[:, slot], single)
    assert not torch.equal(routed, baseline[1][0])
    endpoints = fp8_midpoint(restored, row)
    assert down[0, slot, 2053].item() in endpoints
    expected = (target * factors.double().unsqueeze(-1)).sum(1), shared64
    replay = partial(replay_fp8_slot, parent, active, down, expected)
    low, high = (replay(dispatch, value) for value in endpoints)
    assert (low[0] != high[0]).nonzero().tolist() == [[0, slot, 2053]]
    exact(low[1:], high[1:])
    exact(low[1], routed)
    visible = replay(dispatch, endpoints[1] + 0.0625)
    assert (visible[-1] != low[-1]).nonzero().tolist() == [[0, 0, 2053]]
    with pytest.raises(ValueError, match="expert 208"):
      replay(control[0][0], endpoints[0])
  finally:
    for key, source in original.named_parameters():
      bank.get_parameter(key)[index].copy_(source[0])
  exact(capture_parent(parent, row, active), baseline)


def check_expert_stack(physical, ids, parts, bank):
  owners = {(expert, part) for expert in ids for part in parts}
  if (
    not owners
    or owners != physical.keys()
    or len(owners) != len(ids) * len(parts)
    or any(t.size(0) != len(ids) for t in bank)
  ):
    raise ValueError("invalid expert ownership")
  for i, expert in enumerate(ids):
    for field, (label, stacked) in enumerate(
      zip(("weight", "scale", "restored"), bank, strict=True)
    ):
      # Scale rows follow the same gate/up split as the packed weight rows.
      for part, actual in zip(parts, stacked[i].chunk(len(parts)), strict=True):
        expected = physical[expert, part][field]
        assert actual.dtype == expected.dtype and torch.equal(
          actual.view(torch.uint8), expected.view(torch.uint8)
        ), f"expert {expert} {part} {label}"


def check_numeric_expert(ops, key, entry, scales, *, model=None):
  """Compare a numeric FP32 grid and the conversion at the destination precision."""
  weight, reference, expected = entry
  if scales is None or scales.dtype != torch.float32 or scales.shape != reference.shape:
    raise ValueError(f"wrong FP32 grid for {key}")
  assert torch.equal(scales, reference.float()), f"{key} numeric scales"
  target = key if model is not None else None
  name = "weight" if weight.ndim == 2 else key
  result = ops.reverse_op.convert(
    {name: weight, name + "_scale_inv": scales}, model=model, full_layer_name=target
  )
  if weight.ndim == 2:
    actual = result[target or name]
  else:
    (actual,) = result[key]
  # Only round after the FP32 product. Compare signed zeros as well.
  dtype = torch.float32 if model is None else torch.bfloat16
  assert actual.dtype == dtype and torch.equal(
    actual.view(torch.uint8), expected.to(dtype).view(torch.uint8)
  ), f"{key} {dtype} reconstruction"


def convert_expert_stack(ops, config, key, ids, matrices):
  parts = ("gate_proj", "up_proj") if key == "gate_up_proj" else (key,)
  physical = {}
  for expert, matrix in zip(ids, matrices, strict=True):
    for part, source in zip(parts, matrix.chunk(len(parts)), strict=True):
      name = f"model.layers.{config.first_k_dense_replace}.mlp.experts.{expert}.{part}.weight"
      out = ops.convert({name: source})
      w, s = out[name], out[name + "_scale_inv"]
      y = ops.reverse_op.convert({"weight": w, "weight_scale_inv": s})["weight"]
      physical[expert, part] = w, s, y

  stacked = torch.stack(matrices)
  out = ops.convert({key: stacked})
  restored = restore_expert(ops, key, stacked, out)
  bank = out[key], out[key + "_scale_inv"], restored
  assert bank[1].dtype == torch.float8_e8m0fnu
  check_expert_stack(physical, ids, parts, bank)
  for (expert, part), entry in physical.items():
    check_numeric_expert(ops, f"expert {expert} {part}", entry, entry[1].float())
  check_numeric_expert(ops, key, bank, bank[1].float())
  return physical, parts, bank


def restore_expert_row(ops, config, expert, key, matrix, dest):
  # The isolated expert uses separately named projections. The parent uses
  # the packed conversion and never reads the isolated reconstruction.
  physical, parts, bank = convert_expert_stack(ops, config, key, (expert,), (matrix,))
  assert not torch.equal(matrix, bank[2][0]), f"unchanged expert {expert} {key}"
  dest.copy_(bank[2][0])
  for part, piece in zip(parts, matrix.chunk(len(parts)), strict=True):
    piece.copy_(physical[expert, part][2])


@pytest.mark.parametrize("key", ["gate_up_proj", "down_proj"])
@torch.no_grad()
def test_v3_expert_fp8_stacked(router_config, expert_fp8_ops, fp8_208, key):
  _, original, _ = fp8_208
  other, _ = isolated_expert(router_config, 89, torch.bfloat16, DeepseekV32Experts)
  # ID 89 is idle for the first gate. Keep both experts in the stored representation.
  ids = (89, 208)
  matrices = (other.get_parameter(key)[0], original.get_parameter(key)[0])
  physical, parts, bank = convert_expert_stack(expert_fp8_ops, router_config, key, ids, matrices)
  # A raw exponent cast, a wrong column and a one-ULP edit all preserve shape.
  numeric = partial(check_numeric_expert, expert_fp8_ops, key, bank)
  scales = bank[1].float()
  for missing in (None, scales.bfloat16(), scales[:1], scales[:, :, :1], scales.transpose(-1, -2)):
    with pytest.raises(ValueError, match=key):
      numeric(missing)
  edited = scales.clone()
  edited.view(torch.int32)[1, 0, 0] += 1
  assert torch.equal(edited.bfloat16(), scales.bfloat16())
  for wrong_scale in (
    edited,
    scales.roll(1, -1),
    scales.flip(0),
    bank[1].view(torch.uint8).float(),
  ):
    with pytest.raises(AssertionError, match=key):
      numeric(wrong_scale)
  with pytest.raises(AssertionError, match="89"):
    check_numeric_expert(
      expert_fp8_ops,
      f"expert 89 {parts[0]}",
      physical[89, parts[0]],
      physical[208, parts[0]][1].float(),
    )
  restored = bank[2]
  with pytest.raises(ValueError, match="expert ownership"):
    check_expert_stack(physical, ids, parts, (bank[0], bank[1][:1], restored))
  with pytest.raises(ValueError, match="expert ownership"):
    check_expert_stack({}, ids, parts, bank)
  for wrong in (ids[:1], (89, 89)):
    with pytest.raises(ValueError, match="expert ownership"):
      check_expert_stack(physical, wrong, parts, bank)
  with pytest.raises(AssertionError, match="208.*weight"):
    check_expert_stack(physical, ids[::-1], parts, bank)
  if len(parts) == 2:
    with pytest.raises(AssertionError, match="89.*up_proj.*weight"):
      check_expert_stack(physical, ids, parts[::-1], bank)
  for matrix, label in zip(bank, ("weight", "scale", "restored"), strict=True):
    bits = matrix.view(torch.uint8)
    bits[0, 0, 0] ^= 1
    with pytest.raises(AssertionError, match=f"89.*{label}"):
      check_expert_stack(physical, ids, parts, bank)
    bits[0, 0, 0] ^= 1
  check_expert_stack(physical, ids, parts, bank)


@pytest.fixture(scope="module")
@torch.no_grad()
def fp8_bank(router_config, expert_fp8_ops):
  return build_v3_wide(router_config, (792, 83, 208, 89), fp8_ops=expert_fp8_ops)


@torch.no_grad()
def test_v3_expert_fp8_bank(fp8_bank, fp8_208):
  parent, row, active, selections, ideal, isolated, _ = fp8_bank
  token, original, restored = fp8_208
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  exact(row, token)
  expected = [
    routing.reference(row, gate.weight, gate.e_score_correction_bias).experts
    for gate, _, _ in selections
  ]
  exact(active, torch.cat(expected).unique(sorted=True))
  index = (active == 208).nonzero().item()
  for name, parameter in restored.named_parameters():
    actual = parent.experts.get_parameter(name)[index]
    assert torch.equal(actual, parameter[0]), f"expert 208 reconstructed {name}"
    assert not torch.equal(actual, original.get_parameter(name)[0])
  exact(ideal[208], isolated_projection(restored, row)[0])
  for products in isolated.values():
    check_isolated(active, ideal, products)
    with pytest.raises(AssertionError, match="isolated expert"):
      check_isolated(active, ideal, products.roll(1, 0))
    with pytest.raises(ValueError, match="missing expert"):
      check_isolated(active, ideal, products[:-1])


@pytest.mark.parametrize("fault", ["projections", "terms"])
@torch.no_grad()
def test_v3_expert_fp8_hidden_projection(fp8_bank, monkeypatch, fault):
  parent, row, active, selections, _, isolated, _ = fp8_bank
  monkeypatch.setitem(parent._modules, "gate", selections[0][0])
  monkeypatch.setattr(parent.experts.config, "_experts_implementation", "batched_mm")
  baseline = capture_parent(parent, row, active)
  ((_, ids, weights),) = baseline[0]
  down = isolated["batched_mm"][torch.searchsorted(active, ids)]
  # Search channels together, then change just one BF16 operand inside the parent.
  changed = down.clone()
  changed[:, 0] = torch.nextafter(down[:, 0], down.new_tensor(math.inf))
  terms = changed * weights.unsqueeze(-1)
  same = terms.sum(1).to(row.dtype) == baseline[1][0]
  hidden = same & (terms[:, 0] != down[:, 0] * weights[:, :1])
  assert hidden.any()
  channel = int(hidden.nonzero()[0, 1])
  edited = down.clone()
  edited[0, 0, channel] = changed[0, 0, channel]
  if fault == "projections":
    swap = SwapProduct("down", down[0], edited[0])
  else:
    swap = SwapProduct("term", down * weights.unsqueeze(-1), edited * weights.unsqueeze(-1))
  with swap:
    observed = capture_parent(parent, row, active)
    torch.testing.assert_close(observed, baseline, rtol=0, atol=0)
    with pytest.raises(AssertionError, match=f"consumed {fault}"):
      capture_parent(parent, row, active, projections=down)
  assert swap.hits == 2
  restored = capture_parent(parent, row, active, projections=down)
  torch.testing.assert_close(restored, baseline, rtol=0, atol=0)


@pytest.mark.parametrize("expert", [208, 89])
@torch.no_grad()
def test_v3_expert_fp8_idle(fp8_bank, monkeypatch, expert):
  parent, row, active, selections, ideal, isolated, shared64 = fp8_bank
  live, idle = selections if expert == 208 else selections[::-1]
  monkeypatch.setitem(parent._modules, "gate", live[0])
  bank = parent.experts
  weight = bank.down_proj[(active == expert).nonzero().item()]
  original = weight.clone()
  monkeypatch.setattr(bank.config, "_experts_implementation", "batched_mm")
  exact = partial(torch.testing.assert_close, rtol=0, atol=0)
  for mode, products in isolated.items():
    bank.config._experts_implementation = mode
    parent.gate = idle[0]
    _, _, other = parent.gate(row)
    assert expert not in other
    peers = products[torch.searchsorted(active, other)]
    control = capture_parent(parent, row, active, projections=peers)
    parent.gate = live[0]
    _, factors, ids = parent.gate(row)
    slot = ids == expert
    assert slot.sum() == 1 and (ids != expert).sum() == 7
    local = torch.searchsorted(active, ids)
    down = products[local]
    baseline = capture_parent(parent, row, active, projections=down)
    changed = down.clone()
    changed[slot] = -down[slot]
    target = torch.stack([ideal[i] for i in ids[0].tolist()])[None]
    target[slot] = -target[slot]
    expected = (target * factors.double().unsqueeze(-1)).sum(1), shared64
    shared = parent.shared_experts(row.unsqueeze(0))[0]

    # Negating only the final linear map leaves both the gate and SiLU input intact.
    try:
      weight.neg_()
      parent.gate = idle[0]
      exact(capture_parent(parent, row, active, projections=peers), control)
      parent.gate = live[0]
      dispatch, observed = capture_parent(parent, row, active, projections=changed)
      projections, routed = check_active(bank, row, ids, factors, active, local, target)
      exact(projections, changed)
      check_parent(row, ids, factors, routed, shared, expected, dispatch, observed)
      assert not torch.equal(routed, baseline[1][0])
      assert not torch.equal(observed[-1], baseline[1][-1])
    finally:
      weight.copy_(original)
    exact(capture_parent(parent, row, active, projections=down), baseline)
    parent.gate = idle[0]
    exact(capture_parent(parent, row, active, projections=peers), control)


@torch.no_grad()
def test_v3_expert_fp8_cumulative(fp8_bank, monkeypatch):
  parent, row, active, selections, ideal, isolated, shared64 = fp8_bank
  monkeypatch.setattr(parent.experts.config, "_experts_implementation", "batched_mm")
  monkeypatch.setitem(parent._modules, "gate", selections[0][0])
  # Keep the original projections only. A second nine-expert bank is unnecessary.
  original, reference = {}, {}
  unit = torch.ones(1, 1)
  for expert in active.tolist():
    net, _ = isolated_expert(parent.config, expert, row.dtype, DeepseekV32Experts)
    original[expert] = net(row, torch.zeros_like(unit, dtype=torch.long), unit)[0]
    reference[expert] = isolated_projection(net, row)[0]

  shared = parent.shared_experts(row.unsqueeze(0))[0]
  for gate, _, _ in selections:
    parent.gate = gate
    _, weights, ids = gate(row)
    full = isolated["batched_mm"][torch.searchsorted(active, ids)]
    before = torch.stack([original[i] for i in ids[0].tolist()])[None]
    assert (full != before).any(-1).all()
    only = torch.where((ids == 208).unsqueeze(-1), full, before)
    incomplete = full.clone()
    incomplete[:, 0] = before[:, 0]
    with (
      SwapProduct("down", full[0], incomplete[0]),
      pytest.raises(AssertionError, match="consumed projections"),
    ):
      capture_parent(parent, row, active, projections=full)

    outputs = []
    selected = ids[0].tolist()
    for down, restored in ((before, ()), (only, (208,)), (full, selected)):
      target = torch.stack([(ideal if i in restored else reference)[i] for i in selected])
      expected = (target * weights.double().T).sum(0, keepdim=True), shared64
      routed = (down * weights.unsqueeze(-1)).sum(1).to(row.dtype)
      if down is full:
        dispatch, observed = capture_parent(parent, row, active, projections=full)
      else:
        with SwapProduct("down", full[0], down[0]) as swap:
          dispatch, observed = capture_parent(parent, row, active, projections=down)
        assert swap.hits == 1
      check_parent(row, ids, weights, routed, shared, expected, dispatch, observed)
      outputs.append(observed[-1])
    base, single, complete = outputs
    assert torch.equal(base, single) == (208 not in ids)
    assert not torch.equal(complete, single) and not torch.equal(complete, base)


@torch.no_grad()
def test_v3_expert_fp8_pair(fp8_bank, monkeypatch):
  parent, row, active, selections, _, _, _ = fp8_bank
  rows = row.repeat(2, 1)
  rows[1, 0] += 0.125
  monkeypatch.setitem(parent._modules, "gate", selections[1][0])
  monkeypatch.setattr(parent.experts.config, "_experts_implementation", "batched_mm")
  _, weights, ids = parent.gate(rows)
  local = torch.searchsorted(active, ids)
  with ExpertTerms() as trace:
    parent.experts(rows, local, weights)
  ((down, _, _),) = trace.terms
  # Exchange only the two products for one shared ID. Keep the original multipliers.
  repeated = (ids[0, :, None] == ids[1]).nonzero()
  assert len(repeated) == 7
  first, second = repeated[0]
  edited = down.clone()
  edited[0, first], edited[1, second] = down[1, second], down[0, first]
  assert not torch.equal(edited, down)
  with (
    SwapProduct("down", down.flatten(0, 1), edited.flatten(0, 1)) as swap,
    pytest.raises(AssertionError, match="consumed projections"),
  ):
    capture_parent(parent, rows, active, projections=down)
  assert swap.hits == 1
  check_wide_pair(fp8_bank)


@pytest.mark.parametrize(
  "key", ["shared_experts.gate_proj.weight", "experts.gate_up_proj", "experts.down_proj"]
)
def test_v3_expert_fp8_destination(router_config, expert_fp8_ops, key):
  cfg = deepcopy(router_config)
  cfg.hidden_size, cfg.moe_intermediate_size, cfg.n_routed_experts = 256, 128, 2
  with torch.device("meta"):
    target = DeepseekV32MoE(cfg).bfloat16()
  shape = target.get_parameter(key).shape
  # Reverse-only inputs. This scale cannot be encoded as a UE8M0 exponent.
  scales = torch.full(tuple(shape[:-2]) + (shape[-2] // 128, shape[-1] // 128), 1 + 1 / 256)
  weight = torch.tensor([1.5, -1.5, 1.125, -0.0]).repeat(math.prod(shape) // 4).view(shape)
  encoded = weight.to(torch.float8_e4m3fn)
  product = (weight.double() * (257 / 256)).float()
  early = weight * float(scales.flatten()[0].bfloat16())
  assert product.flatten()[0].item() == 1.505859375
  assert product.bfloat16().flatten()[0].item() == 1.5078125
  assert early.flatten()[0].item() == 1.5
  for model in (None, target):
    check_numeric_expert(expert_fp8_ops, key, (encoded, scales, product), scales, model=model)
    with pytest.raises(AssertionError, match="reconstruction"):
      check_numeric_expert(expert_fp8_ops, key, (encoded, scales, early), scales, model=model)


def check_expert_load(cfg, state, prefix, expected):
  from transformers import DeepseekV32ForCausalLM, FineGrainedFP8Config
  from transformers.conversion_mapping import get_model_conversion_mapping
  from transformers.core_model_loading import (
    WeightConverter,
    WeightRenaming,
    convert_and_load_state_dict_in_model,
  )
  from transformers.modeling_utils import LoadStateDictConfig
  from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

  with torch.device("meta"):
    model = DeepseekV32ForCausalLM(cfg).bfloat16()
  quant = FineGrainedFP8Config.from_dict(dict(cfg.quantization_config, dequantize=True))
  assert isinstance(quant, FineGrainedFP8Config)
  loader = FineGrainedFP8HfQuantizer(quant, pre_quantized=True)
  mapping = []
  for transform in get_model_conversion_mapping(model, hf_quantizer=loader):
    assert isinstance(transform, (WeightConverter, WeightRenaming))
    mapping.append(transform)
  options = LoadStateDictConfig(hf_quantizer=loader, weight_mapping=mapping, dtype=torch.bfloat16)
  targets = {prefix + ".gate_up_proj", prefix + ".down_proj"}
  missing = model.state_dict().keys() - targets
  info, _ = convert_and_load_state_dict_in_model(model, state, options)
  assert not info.conversion_errors, info.conversion_errors
  assert not info.error_msgs and not info.unexpected_keys and not info.mismatched_keys
  assert info.missing_keys == missing
  assert {k for k, v in model.state_dict().items() if not v.is_meta} == targets
  for name in targets:
    assert model.get_parameter(name).dtype == torch.bfloat16, name
  gate, up = model.get_parameter(prefix + ".gate_up_proj").chunk(2, dim=1)
  down = model.get_parameter(prefix + ".down_proj")
  # The loader packs in numeric order even for a subset of physical IDs.
  ids = sorted({i for i, _ in expected})
  assert len(ids) == cfg.n_routed_experts
  for row, i in enumerate(ids):
    for part, matrix in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
      target = expected[i, part][2]
      assert target.dtype == matrix.dtype and torch.equal(
        matrix[row].view(torch.uint8), target.view(torch.uint8)
      ), f"expert {i} {part}"
  # Pairing by position can conceal a renamed last expert even in exact outputs.
  required = {
    f"{prefix}.{i}.{part}.{field}"
    for i, part in expected
    for field in ("weight", "weight_scale_inv")
  }
  assert state.keys() == required, (required - state.keys(), state.keys() - required)
  # Inferring tiles from the supplied grid can hide a different block size.
  # A one-ULP scale edit can disappear when the destination rounds to BF16.
  for (i, part), (encoded, scales, _) in expected.items():
    name = f"{prefix}.{i}.{part}.weight"
    weight = state[name]
    assert weight.dtype == torch.float8_e4m3fn, name
    assert weight.shape == (128 * scales.size(0), 128 * scales.size(1)), name
    assert torch.equal(weight.view(torch.uint8), encoded.view(torch.uint8)), name
    key = name + "_scale_inv"
    assert state[key].dtype == torch.float32 and torch.equal(state[key], scales.float()), key
  return model.get_submodule(prefix)


@pytest.mark.parametrize(
  "fault",
  [None, "missing", "absent", "exchanged", "gate_up", "owner", "grid", "weight", "scale", "ulp"],
)
@torch.no_grad()
def test_v3_expert_fp8_loader(router_config, fault):
  cfg = deepcopy(router_config)
  cfg.hidden_size, cfg.moe_intermediate_size, cfg.n_routed_experts = 256, 128, 16
  cfg.num_hidden_layers = cfg.first_k_dense_replace + 1
  cfg.mlp_layer_types = cfg.mlp_layer_types[: cfg.num_hidden_layers]
  prefix = f"model.layers.{cfg.first_k_dense_replace}.mlp.experts"
  weights, scales, expected = {}, {}, {}
  # Distinguish a natural sort from both insertion order and lexical order.
  for i in reversed(range(cfg.n_routed_experts)):
    for j, part in enumerate(("gate_proj", "up_proj", "down_proj")):
      name = f"{prefix}.{i}.{part}.weight"
      value = (1 + (i + 4) % 8 / 8) * 2**j * (1 if i < 8 else -1)
      grid = torch.tensor([[1 + 1 / 256, 0.5]]) * (1 + 3 * i + j)
      if j == 2:
        grid = grid.T
      source = torch.full((128 * grid.size(0), 128 * grid.size(1)), value)
      encoded = source.to(torch.float8_e4m3fn)
      weights[name] = encoded.clone()
      scales[name + "_scale_inv"] = grid.clone()
      product = (grid.double() * value).bfloat16()
      expected[i, part] = encoded, grid, product.repeat_interleave(128, 0).repeat_interleave(128, 1)
  state = {**weights, **dict(sorted(scales.items()))}
  up = f"{prefix}.10.up_proj.weight_scale_inv"
  weight = up.removesuffix("_scale_inv")
  if fault == "missing":
    del state[up]
  elif fault == "grid":
    state[up] = state[up].repeat_interleave(2, dim=1)
  elif fault == "weight":
    state[weight] = state[weight].float()
  elif fault == "scale":
    state[up] = state[up].double()
  elif fault == "ulp":
    state[up].view(torch.int32)[0, 0] += 1
  elif fault == "absent":
    state = {k: v for k, v in state.items() if not k.endswith("down_proj.weight_scale_inv")}
  elif fault == "owner":
    old = f"{prefix}.15.gate_proj.weight_scale_inv"
    state[old.replace(".15.", ".16.")] = state.pop(old)
  elif fault in ("exchanged", "gate_up"):
    other = (
      up.replace(".10.", ".2.") if fault == "exchanged" else up.replace("up_proj", "gate_proj")
    )
    state[up], state[other] = state[other], state[up]

  if fault is None:
    check_expert_load(cfg, state, prefix, expected)
  else:
    failure = {
      "missing": "gate_up_proj",
      "absent": "down_proj",
      "exchanged": "expert 2 up_proj",
      "gate_up": "expert 10 gate_proj",
      "owner": r"15\.gate_proj\.weight_scale_inv",
      "grid": r"10\.up_proj\.weight_scale_inv",
      "weight": r"10\.up_proj\.weight",
      "scale": r"10\.up_proj\.weight_scale_inv",
      "ulp": r"10\.up_proj\.weight_scale_inv",
    }[fault]
    with pytest.raises(AssertionError, match=failure):
      check_expert_load(cfg, state, prefix, expected)


@torch.no_grad()
def test_v3_expert_fp8_loaded_parent(router_config, expert_fp8_ops, fp8_bank):
  parent, _, active, *_ = fp8_bank
  ids = (89, 208)
  rows = torch.searchsorted(active, torch.tensor(ids))
  assert active[rows].tolist() == list(ids)
  # Only materialize two rows, while keeping the original IDs on the physical keys.
  cfg = deepcopy(router_config)
  cfg.n_routed_experts = len(ids)
  cfg.num_experts_per_tok = cfg.n_group = cfg.topk_group = 1
  cfg.num_hidden_layers = cfg.first_k_dense_replace + 1
  cfg.mlp_layer_types = cfg.mlp_layer_types[: cfg.num_hidden_layers]
  prefix = f"model.layers.{cfg.first_k_dense_replace}.mlp.experts"
  state, expected = {}, {}
  for i, row in reversed(list(zip(ids, rows.tolist(), strict=True))):
    source, _ = isolated_expert(cfg, i, torch.bfloat16, DeepseekV32Experts)
    gate, up = source.gate_up_proj[0].chunk(2)
    first, second = parent.experts.gate_up_proj[row].chunk(2)
    for part, matrix, target in (
      ("gate_proj", gate, first),
      ("up_proj", up, second),
      ("down_proj", source.down_proj[0], parent.experts.down_proj[row]),
    ):
      name = f"{prefix}.{i}.{part}.weight"
      encoded = expert_fp8_ops.convert({name: matrix})
      state[name] = encoded[name].clone()
      state[name + "_scale_inv"] = encoded[name + "_scale_inv"].float()
      expected[i, part] = encoded[name], encoded[name + "_scale_inv"], target

  swapped = state.copy()
  for field in ("weight", "weight_scale_inv"):
    a, b = (f"{prefix}.{i}.down_proj.{field}" for i in ids)
    swapped[a], swapped[b] = state[b], state[a]
  with pytest.raises(AssertionError, match="expert 89 down_proj"):
    check_expert_load(cfg, swapped, prefix, expected)

  loaded = check_expert_load(cfg, state, prefix, expected)
  # Only write after every byte agrees with the independently restored bank.
  for key in ("gate_up_proj", "down_proj"):
    parent.experts.get_parameter(key).index_copy_(0, rows, loaded.get_parameter(key))
  check_wide_parent(fp8_bank)
