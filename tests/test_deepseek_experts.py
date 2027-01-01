"""DeepSeek V2 sparse blocks with full gates, narrow experts and synthetic operands."""

import math
from copy import deepcopy

import pytest
import test_deepseek_routing as routing
import torch
from test_indexed_routing import ExpertProducts
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe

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
  assert shared.gate_proj.weight.shape == shared.up_proj.weight.shape == (16, x.size(1))
  assert shared.down_proj.weight.shape == (x.size(1), 16)
  gate = x @ shared.gate_proj.weight.double().T
  up = x @ shared.up_proj.weight.double().T
  return routed, (gate * gate.sigmoid() * up) @ shared.down_proj.weight.double().T


def capture(block, x):
  with ExpertProducts(tokens=6, slots=6, width=8, hidden=x.size(1)) as trace:
    output = block(x.view(2, 3, -1))
  return trace.calls, output


def check_products(block, x, ids, scales, calls, grouped):
  def exact(name, expected):
    if name not in calls:
      raise ValueError(f"missing expert {name}")
    torch.testing.assert_close(calls[name], expected, rtol=0, atol=0, msg=name)
    return calls[name]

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
  restored = calls["down"][order.argsort()].view(6, 6, -1)
  selected = exact("selected", restored)
  exact("scales", scales.unsqueeze(-1))
  weighted = exact("weighted", selected * scales.unsqueeze(-1))
  exact("terms", weighted)
  return exact("reduced", weighted.sum(1)).to(x.dtype)


def check_block(output, routed, shared, expected):
  assert output.shape == (2, 3, routed.size(-1))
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
  expected = reference(block, x, ids, scales)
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
  expected = reference(block, x, ids, scales)
  with pytest.raises(AssertionError, match="shared addition"):
    check_block(routed.view_as(output), routed, shared, expected)
  normalized = scales / scales.sum(1, keepdim=True) * router_config.routed_scaling_factor
  with pytest.raises(AssertionError, match="routed"):
    check_block(output, routed, shared, reference(block, x, ids, normalized))
