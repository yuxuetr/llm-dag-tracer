"""Offline RecurrentGemma CPU controls. All inputs and parameters are synthetic."""

import hashlib
import json
from copy import deepcopy

import torch
import transformers
from recurrent_numerics import (
  NumericalConflict,
  compare,
  gemma_states,
  measure,
  project,
  replay_program,
  tiny_config,
  tiny_model,
)
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, DynamicCache

from llm_dag_tracer.meta_loader import prepare_meta_model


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


@torch.no_grad()
def check_padded(dtype: torch.dtype, masked_id: int) -> dict:
  """Separate graph fidelity, operator precision and padding effects on the same tokens."""
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(813)
    model = tiny_model("recurrent_gemma").to(dtype)
    ids = torch.randint(1, 128, (2, 8))
  ids[1, :3] = masked_id
  mask = torch.ones_like(ids)
  mask[1, :3] = 0
  positions = (mask.cumsum(-1) - 1).clamp_min(0)
  cfg = model.config
  native, wrapped = deepcopy(model), deepcopy(model)
  cache = DynamicCache(config=cfg)
  errors, drift = {}, {}

  def record(key, actual, target, precision=dtype, *, control=False):
    delta, close = measure(key, actual, target, precision)
    drift[key] = {
      "max_abs": delta.max().item(),
      "rms": delta.square().mean().sqrt().item(),
      "within_fp32_tolerance": close,
    }
    if dtype == torch.float32 and not control and not close:
      raise NumericalConflict(f"{key}: maximum absolute error {delta.max().item():.6g}")

  # Accumulate the actual inputs of each native block. Each FP64 reference
  # starts at token zero without consuming any measured cache or output.
  captured = {}
  frozen = {}
  for index, layer in enumerate(native.model.layers):
    block = layer.temporal_block
    if not hasattr(block, "rg_lru"):
      continue
    frozen[index] = deepcopy(block).double()
    seen = captured[index] = []
    block.register_forward_hook(
      lambda m, args, out, rows=seen: rows.append((args[0].clone(), out[0].clone()))
    )
  if set(captured) != {0, 1, 3}:
    raise ValueError("Unexpected RecurrentGemma block ownership")

  history = {}
  for step, stage in enumerate(("prefill", "decode.1", "decode.2")):
    end = 6 + step
    start = end - 1 if step else 0
    prefix, padding, timing = ids[:, :end], mask[:, :end], positions[:, :end]
    tokens = prefix[:, start:]
    actual = native(
      tokens, cache=cache, position_ids=timing[:, start:], attention_mask=padding, use_cache=True
    ).logits
    states = gemma_states(native, cache)
    prepared = prepare_meta_model(
      deepcopy(cfg),
      mode="decode" if step else "prefill",
      batch_size=2,
      seq_len=6,
      cache_len=end - 1,
      fold_layers=False,
      dtype_override=str(dtype).split(".")[-1],
    )
    prepared.wrapper.m = wrapped
    inputs = {"input_ids": tokens, "attention_mask": padding}
    if step:
      inputs.update(position_ids=timing[:, start:], **{"past_" + k: v for k, v in history.items()})
    exported = replay_program(prepared, inputs, stage, cfg.vocab_size)
    if not step:
      # Prefill has no position port and returns no cache. Do not seed a
      # padded decode from a different (implicitly timed) execution.
      implicit = deepcopy(model)(prefix, attention_mask=padding, use_cache=False).logits
      errors["prefill.logits"] = compare("prefill.logits", exported, implicit, dtype)
      history = {k: v.clone() for k, v in states.items()}
    else:
      expected = {"logits": actual, **{"present_" + k: v for k, v in states.items()}}
      if len(exported) != len(expected) or prepared.output_names != list(expected):
        raise NumericalConflict(f"{stage}.outputs: unexpected RecurrentGemma ports")
      result = dict(zip(prepared.output_names, exported, strict=True))
      for name, target in expected.items():
        key = f"{stage}.{name}"
        errors[key] = compare(key, result[name], target, target.dtype)
      history = {k: result["present_" + k] for k in states}

    for index, rows in captured.items():
      if len(rows) != step + 1:
        raise ValueError(f"{stage}.scan.{index}: missing or duplicate block")
      ref = scan(frozen[index], torch.cat([x for x, _ in rows], 1), timing)
      base = f"{stage}.scan.{index}."
      record(base + "conv", history[f"conv_{index}"], ref["conv"])
      record(base + "state", history[f"recurrent_{index}"], ref["state"], torch.float32)
      record(base + "output", rows[-1][1], ref["output"][:, start:])

    full = deepcopy(model)(prefix, attention_mask=padding, position_ids=timing, use_cache=False)
    record(stage + ".prefix", actual, full.logits[:, start:])
    if not step:
      record("prefill.implicit", exported[1, 3:], full.logits[1, 3:], control=True)
    for row, left in enumerate((0, 3)):
      single = deepcopy(model)(prefix[row : row + 1, left:], use_cache=False).logits
      record(
        f"{stage}.row.{row}",
        actual[row, 0 if step else left :],
        single[0, start - left if step else 0 :],
        control=bool(left and masked_id),
      )

  return {
    "dtype": str(dtype),
    "masked_id": masked_id,
    "config_sha256": hashlib.sha256(cfg.to_json_string(use_diff=False).encode()).hexdigest(),
    "export_max_absolute_errors": errors,
    "drift": drift,
  }


if __name__ == "__main__":
  report = {
    "scope": "synthetic_cpu",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "seed": 813,
    "prefix_lengths": [6, 3],
    "decode_steps": 2,
    "profiles": [
      check_padded(dtype, pad)
      for dtype in (torch.float32, torch.float16, torch.bfloat16)
      for pad in (0, 77)
    ],
  }
  print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
