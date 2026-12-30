"""Offline RecurrentGemma CPU controls. All inputs and parameters are synthetic."""

from copy import deepcopy

import torch
from recurrent_numerics import NumericalConflict, compare, project, tiny_config
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoModelForCausalLM


def scan(block, hidden: Tensor, positions: Tensor) -> dict[str, Tensor]:
  """Replay the complete prefix in FP64 without the native convolution or scan."""
  hidden = hidden.double()
  conv = block.conv_1d
  k = conv.weight.shape[-1]
  x = project(block.linear_x, hidden)
  windows = F.pad(x, (0, 0, k - 1, 0)).unfold(1, k, 1)
  filtered = (windows * conv.weight[:, 0]).sum(-1) + conv.bias
  lru = block.rg_lru

  def gate(weight: Tensor, bias: Tensor) -> Tensor:
    parts = filtered.unflatten(-1, (weight.size(0), -1))
    return torch.sigmoid(torch.einsum("bthi,hij->bthj", parts, weight) + bias).flatten(2)

  update = filtered * gate(lru.input_gate_weight, lru.input_gate_bias)
  decay = gate(lru.recurrent_gate_weight, lru.recurrent_gate_bias)
  log_a = -8 * decay * F.softplus(lru.recurrent_param)
  # Use expm1 to retain accuracy when a is close to one.
  scale = (-torch.expm1(2 * log_a)).sqrt()
  state = torch.zeros_like(update[:, 0])
  reads = []
  for t in range(hidden.size(1)):
    next_state = log_a[:, t].exp() * state + scale[:, t] * update[:, t]
    # A document boundary restarts the recurrence but keeps the convolution tail.
    state = torch.where(positions[:, t, None] == 0, update[:, t], next_state)
    reads.append(state)
  trajectory = torch.stack(reads, dim=1)
  y = F.gelu(project(block.linear_y, hidden), approximate="tanh")
  return {
    "conv": windows[:, -1, :, 1:],
    "state": state,
    "reads": trajectory,
    "output": project(block.linear_out, trajectory * y),
  }


@torch.no_grad()
def check_block(length: int, width: int, kernel: int) -> dict[str, float]:
  """Challenge resets inside a prefix and at the first decode step in just one row."""
  if length < 1:
    raise ValueError("Expected a nonempty prefix")
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(821)
    cfg = tiny_config("recurrent_gemma")
    cfg.lru_width, cfg.conv1d_width = width, kernel
    model = AutoModelForCausalLM.from_config(cfg).eval()
    block = model.model.layers[0].temporal_block
    # Exercise the bias paths which can otherwise be identically zero.
    for name, parameter in block.named_parameters():
      if name.endswith("bias"):
        parameter.uniform_(-0.1, 0.1)
    hidden = torch.randn(2, length + 2, cfg.hidden_size)
  frozen = deepcopy(block).double()
  positions = torch.arange(length + 2).repeat(2, 1)
  positions[0, length // 2 :] -= length // 2
  positions[1, length:] -= length
  errors = {}
  start = 0
  for step, stage in enumerate(("prefill", "decode.1", "decode.2")):
    end = length + step
    expected = scan(frozen, hidden[:, :end], positions[:, :end])
    reads = []
    with block.rg_lru.register_forward_hook(lambda m, args, out, seen=reads: seen.append(out)):
      output, _ = block(
        hidden[:, start:end],
        position_ids=positions[:, start:end],
        attention_mask=None,
        use_cache=True,
      )
    actual = {
      "conv": block.conv1d_state,
      "state": block.rg_lru.recurrent_states,
      "reads": reads[0] if len(reads) == 1 else None,
      "output": output,
    }
    for role, observed in actual.items():
      target = expected[role]
      if role in ("reads", "output"):
        target = target[:, start:]
      key = f"{stage}.{role}"
      if role == "conv" and kernel == 1:
        # A width-one kernel stores no samples. Only geometry and dtype are testable.
        if observed is None or observed.shape != target.shape or observed.dtype != torch.float32:
          raise NumericalConflict(f"{key}: expected an empty FP32 convolution tail")
      else:
        errors[key] = compare(key, observed, target)
    start = end
  return errors
