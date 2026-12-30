"""Offline RecurrentGemma CPU controls. All inputs and parameters are synthetic."""

import hashlib
import json
from contextlib import ExitStack
from copy import deepcopy
from functools import partial

import torch
import transformers
from attention_numerics import attend, rotate
from recurrent_numerics import (
  NumericalConflict,
  compare,
  gemma_states,
  measure,
  project,
  replay_program,
  rms,
  tiny_config,
  tiny_model,
)
from torch import Tensor
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from transformers import AutoModelForCausalLM, DynamicCache
from transformers.cache_utils import DynamicSlidingWindowLayer, LinearAttentionLayer

from llm_dag_tracer.meta_loader import prepare_meta_model


def depthwise(conv, x: Tensor) -> tuple[Tensor, Tensor]:
  k = conv.weight.shape[-1]
  windows = F.pad(x, (0, 0, k - 1, 0)).unfold(1, k, 1)
  filtered = (windows * conv.weight[:, 0]).sum(-1) + conv.bias
  return windows[:, -1, :, 1:], filtered


def gate_terms(lru, filtered: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
  def gate(weight: Tensor, bias: Tensor) -> Tensor:
    parts = filtered.unflatten(-1, (weight.size(0), -1))
    return torch.sigmoid(torch.einsum("bthi,hij->bthj", parts, weight) + bias).flatten(2)

  update = filtered * gate(lru.input_gate_weight, lru.input_gate_bias)
  decay = gate(lru.recurrent_gate_weight, lru.recurrent_gate_bias)
  log_a = -8 * decay * F.softplus(lru.recurrent_param)
  # Use expm1 to retain accuracy when a is close to one.
  scale = (-torch.expm1(2 * log_a)).sqrt()
  return log_a.exp(), torch.where(positions[:, :, None] == 0, update, scale * update)


def accumulate(decay: Tensor, drive: Tensor, positions: Tensor) -> Tensor:
  state = torch.zeros_like(drive[:, 0])
  reads = []
  for t in range(drive.size(1)):
    carry = decay[:, t] * state
    # A document boundary restarts the recurrence but keeps the convolution tail.
    state = torch.where(positions[:, t, None] == 0, 0.0, carry) + drive[:, t]
    reads.append(state)
  return torch.stack(reads, dim=1)


def scan(block, hidden: Tensor, positions: Tensor) -> dict[str, Tensor]:
  """Replay the complete prefix in FP64 without the native convolution or scan."""
  hidden = hidden.double()
  tail, filtered = depthwise(block.conv_1d, project(block.linear_x, hidden))
  decay, drive = gate_terms(block.rg_lru, filtered, positions)
  trajectory = accumulate(decay, drive, positions)
  y = F.gelu(project(block.linear_y, hidden), approximate="tanh")
  return {
    "conv": tail,
    "state": trajectory[:, -1],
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


def observe_stages(block) -> dict[str, list[Tensor]]:
  """Instrument one disposable native block only. Keep the export and FP64 copies untouched."""
  seen = {
    k: []
    for k in ("hidden", "output", "projection", "filtered", "reads", "decay", "drive", "reset")
  }

  def capture_block(module, args, result):
    seen["hidden"].append(args[0].clone())
    seen["output"].append(result[0].clone())

  def capture_lru(module, args, result):
    seen["filtered"].append(args[0].clone())
    seen["reads"].append(result.clone())

  original = block.rg_lru._rnn_scan

  def capture_scan(**kwargs):
    seen["decay"].append(kwargs["recurrent_gate"].clone())
    seen["drive"].append(kwargs["hidden_states"].clone())
    seen["reset"].append(kwargs["reset"].clone())
    return original(**kwargs)

  block.register_forward_hook(capture_block)
  block.linear_x.register_forward_hook(lambda m, args, x: seen["projection"].append(x.clone()))
  block.rg_lru.register_forward_hook(capture_lru)
  block.rg_lru._rnn_scan = capture_scan
  return seen


def check_stages(key, block, captured, positions, state, dtype, record):
  """Measure each stage from its rounded inputs. Never feed a measured state into replay."""
  start = positions.size(1) - captured["hidden"][-1].size(1)
  count = len(captured["hidden"])
  for role, parts in captured.items():
    if len(parts) != count:
      raise ValueError(f"{key}{role}: missing or duplicate observation")
    if parts[-1].dtype != (torch.bool if role == "reset" else dtype):
      raise NumericalConflict(f"{key}{role}: unexpected dtype")
  if not torch.equal(captured["reset"][-1], positions[:, start:, None] == 0):
    raise NumericalConflict(key + "reset")

  projected = project(block.linear_x, captured["hidden"][-1].double())
  record(key + "projection", captured["projection"][-1], projected)
  _, filtered = depthwise(block.conv_1d, torch.cat(captured["projection"], 1).double())
  record(key + "filtered", captured["filtered"][-1], filtered[:, start:])
  decay, drive = gate_terms(block.rg_lru, captured["filtered"][-1].double(), positions[:, start:])
  record(key + "decay", captured["decay"][-1], decay)
  record(key + "drive", captured["drive"][-1], drive)

  a, x = (torch.cat(captured[role], 1) for role in ("decay", "drive"))
  reference = accumulate(a.double(), x.double(), positions)
  replay = accumulate(a.float(), x.float(), positions)
  record(key + "accumulation", replay[:, start:], reference[:, start:], torch.float32)
  reads = captured["reads"][-1]
  record(key + "readout", reads, replay[:, start:])
  errors = {}
  for name, actual, target in (
    ("state", state, replay[:, -1]),
    ("reads", reads, replay[:, start:].to(dtype)),
  ):
    error = compare(key + name, actual, target, target.dtype)
    if error:
      raise NumericalConflict(f"{key}{name}: expected exact scan replay")
    errors[key + name] = error
  return errors


def cache_lengths(cache: DynamicCache, kinds: list[str], end: int) -> dict:
  # Linear slots can expose a live tensor. Snapshot its scalar before the next step.
  def count(value) -> int:
    n = value.item() if isinstance(value, Tensor) else value
    if type(n) is not int or n < 0:
      raise NumericalConflict("invalid cache length")
    return n

  if len(cache.layers) != len(kinds):
    raise NumericalConflict("incomplete cache layer table")
  slots = []
  for i, (layer, kind) in enumerate(zip(cache.layers, kinds, strict=True)):
    owner = DynamicSlidingWindowLayer if kind == "sliding_attention" else LinearAttentionLayer
    if not isinstance(layer, owner):
      raise NumericalConflict(f"layer {i}: wrong cache owner")
    n = count(layer.get_seq_length())
    if n > end or (kind == "sliding_attention" and n != end):
      raise NumericalConflict(f"layer {i}: cache length {n} at {end} tokens")
    slots.append(n)
  default = count(cache.get_seq_length())
  if default != slots[0]:
    raise NumericalConflict("cache default length differs from layer 0")
  return {"layers": slots, "default": default}


def timing_inputs(
  width: int, length: int, masked_id: int | None, attention_first: bool, window: int | None = None
):
  cfg = tiny_config("recurrent_gemma")
  cfg.lru_width = width
  if window is not None:
    cfg.attention_window_size = window
  if attention_first:
    cfg.block_types = ["attention", "recurrent", "recurrent", "recurrent"]
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(813)
    model = AutoModelForCausalLM.from_config(cfg).eval().float()
    ids = torch.randint(1, cfg.vocab_size, (2, length + 2))
  mask = torch.ones_like(ids)
  if masked_id is not None:
    mask[1, : length // 2] = 0
    ids[mask == 0] = masked_id
  return model, ids, mask


def generate_steps(
  model,
  ids: Tensor,
  mask: Tensor | None,
  eos_ids: tuple[int, ...] | None = None,
  min_new_tokens: int = 3,
):
  """Snapshot a request before the next forward overwrites its live histories."""
  calls, positions = [], {}
  cfg = model.config

  def observe(module, args, kwargs, i):
    if i in positions:
      raise ValueError(f"layer {i}: duplicate position observation")
    positions[i] = kwargs["position_ids"].clone()

  def snapshot(module, args, kwargs, result):
    cache = kwargs["cache"]
    calls.append(
      {
        "input_ids": kwargs["input_ids"].clone(),
        "positions": positions.copy(),
        "cache_lengths": cache_lengths(cache, cfg.layer_types, ids.size(1) + len(calls)),
        "states": {k: v.clone() for k, v in gemma_states(module, cache).items()},
      }
    )
    positions.clear()

  with ExitStack() as hooks:
    for i, layer in enumerate(model.model.layers):
      hooks.enter_context(
        layer.temporal_block.register_forward_pre_hook(partial(observe, i=i), with_kwargs=True)
      )
    hooks.enter_context(model.register_forward_hook(snapshot, with_kwargs=True))
    output = model.generate(
      input_ids=ids,
      min_new_tokens=min_new_tokens,
      eos_token_id=cfg.eos_token_id if eos_ids is None else list(eos_ids),
      max_new_tokens=3,
      do_sample=False,
      use_cache=True,
      return_dict_in_generate=True,
      output_logits=True,
      output_scores=True,
      **({} if mask is None else {"attention_mask": mask}),
    )
  return output, calls


def check_greedy(
  width: int,
  length: int,
  masked_id: int | None,
  *,
  attention_first: bool = False,
  window: int | None = None,
  reuse: bool = False,
  eos_ids: tuple[int, ...] | None = None,
  min_new_tokens: int = 3,
) -> dict:
  model, ids, mask = timing_inputs(width, length, masked_id, attention_first, window)
  return _replay_greedy(
    model,
    ids[:, :length],
    mask[:, :length] if masked_id is not None else None,
    eos_ids,
    min_new_tokens,
    reuse=reuse,
  )


def check_staggered(attention_first: bool, reverse: bool) -> dict:
  """Two rows reach different stop tokens on consecutive calls."""
  model, ids, mask = timing_inputs(64, 6, 77, attention_first, 6)
  ids, mask = ids[:, :6], mask[:, :6]
  # Fixed prompts keep the stopping rule independent of the observed predictions.
  suffix, eos = ((44, 114, 116), 83) if attention_first else ((113, 23, 68), 11)
  ids[1, 3:] = torch.tensor(suffix)
  if reverse:
    ids, mask = ids.flip(0), mask.flip(0)
  row = _replay_greedy(model, ids, mask, (87, eos), 0)
  expected = [[87, model.config.pad_token_id], [suffix[-1], eos]]
  if row["continuation"] != (expected[::-1] if reverse else expected):
    raise NumericalConflict("expected staggered EOS on calls one and two")
  return row


@torch.no_grad()
def _replay_greedy(
  model,
  ids: Tensor,
  attention_mask: Tensor | None,
  eos_ids: tuple[int, ...] | None,
  min_new_tokens: int,
  *,
  reuse: bool = False,
) -> dict:
  length = ids.size(1)
  cfg = model.config
  native = deepcopy(model)
  if reuse:
    # Change the preceding request without changing batch size. Only the
    # tested instance receives it, never the full-prefix reference.
    generate_steps(
      native, ids.flip(0), attention_mask.flip(0) if attention_mask is not None else None
    )
  output, calls = generate_steps(
    native,
    ids.clone(),
    attention_mask.clone() if attention_mask is not None else None,
    eos_ids,
    min_new_tokens,
  )
  mask = attention_mask if attention_mask is not None else torch.ones_like(ids)
  stages = ("prefill", "decode.1", "decode.2")
  count = len(calls)
  if (
    not 1 <= count <= len(stages)
    or output.logits is None
    or len(output.logits) != count
    or output.sequences.shape != (ids.size(0), length + count)
  ):
    raise ValueError("incomplete generation steps")
  if output.scores is None or len(output.scores) != count:
    raise ValueError("incomplete generation scores")
  if output.sequences.dtype != ids.dtype or not torch.equal(output.sequences[:, :length], ids):
    raise NumericalConflict("changed prompt")

  eos = torch.tensor(eos_ids if eos_ids is not None else (cfg.eos_token_id,))
  stopping = {}
  if eos_ids is not None or min_new_tokens != 3:
    stopping = {
      "eos_ids": eos.tolist(),
      "min_new_tokens": min_new_tokens,
      "pad_token_id": cfg.pad_token_id,
    }
  active = torch.ones(ids.size(0), dtype=torch.bool)
  steps = {}
  for i, stage in enumerate(stages[:count]):
    if not active.any():
      raise ValueError(f"{stage}: extra step after all rows finished")
    end = length + i
    prefix = output.sequences[:, :end]
    padding = F.pad(mask, (0, i), value=1)
    timing = (padding.cumsum(-1) - 1).clamp_min(0)
    start = end - 1 if i else 0
    call = calls[i]
    tokens = call["input_ids"]
    if tokens.dtype != ids.dtype or not torch.equal(tokens, prefix[:, start:]):
      raise NumericalConflict(f"{stage}.input_ids")
    if set(call["positions"]) != set(range(cfg.num_hidden_layers)):
      raise ValueError(f"{stage}: incomplete layer positions")
    for layer, pos in call["positions"].items():
      if pos.dtype != torch.long or not torch.equal(pos, timing[:, start:]):
        raise NumericalConflict(f"{stage}.layer {layer}.position_ids")

    # Never continue a reference from observed cache tensors. Rebuild the
    # state from the entire prefix and check logits with caching disabled.
    fresh, cache = deepcopy(model), DynamicCache(config=cfg)
    fresh(prefix, attention_mask=padding, position_ids=timing, use_cache=True, cache=cache)
    expected = gemma_states(fresh, cache)
    if call["cache_lengths"] != cache_lengths(cache, cfg.layer_types, end):
      raise NumericalConflict(f"{stage}.cache_lengths")
    actual = call["states"]
    if len(expected) != cfg.num_hidden_layers * 2 or expected.keys() != actual.keys():
      raise ValueError(f"{stage}: incomplete histories {sorted(expected.keys() ^ actual.keys())}")
    retained = min(end, cfg.attention_window_size - 1)
    for name, value in actual.items():
      if name.startswith(("key_", "value_")) and value.shape != (
        ids.size(0),
        cfg.num_key_value_heads,
        retained,
        cfg.head_dim,
      ):
        raise NumericalConflict(f"{stage}.{name}: wrong sliding history")
    logits = deepcopy(model)(
      prefix, attention_mask=padding, position_ids=timing, use_cache=False
    ).logits[:, -1]
    errors, mismatches = {}, []
    for key, target in {**expected, "logits": logits}.items():
      observed = output.logits[i] if key == "logits" else actual[key]
      delta, close = measure(f"{stage}.{key}", observed, target, torch.float32)
      errors[key] = delta.max().item()
      if not close:
        mismatches.append(key)
    # A finished row still receives scores and advances its histories.
    # Replay the surviving row alone with its original left padding.
    detail: dict = {"active": active.tolist()} if stopping else {}
    if not active.all():
      live = deepcopy(model)(
        prefix[active], attention_mask=padding[active], position_ids=timing[active], use_cache=False
      ).logits[:, -1]
      detail["live_row_logit_error"] = compare(
        f"{stage}.live.logits", output.logits[i][active], live
      )
    scores = output.scores[i]
    processed = output.logits[i].clone()
    if i < min_new_tokens:
      processed[:, eos] = -torch.inf
      logits[:, eos] = -torch.inf
    if scores.dtype != processed.dtype or not torch.equal(scores, processed):
      raise NumericalConflict(f"{stage}.scores disagree with raw logits and EOS restriction")
    winner = scores.argmax(-1)
    selected = output.sequences[:, end]
    if not torch.equal(selected[active], winner[active]):
      raise NumericalConflict(f"{stage}.token disagrees with scores")
    if (selected[~active] != cfg.pad_token_id).any():
      raise NumericalConflict(f"{stage}: expected pad after EOS")
    active &= ~torch.isin(selected, eos)
    if not torch.equal(winner, logits.argmax(-1)):
      mismatches.append("token")
    # A reused request is a diagnostic control. Report its divergences
    # through both decode steps even when the first logits already differ.
    if mismatches and not reuse:
      raise NumericalConflict(f"{stage}.{mismatches[0]}")
    steps[stage] = {
      **detail,
      "raw_argmax": output.logits[i].argmax(-1).tolist(),
      "score_argmax": winner.tolist(),
      "kv_length": retained,
      "mismatches": mismatches,
      "positions": call["positions"][0].tolist(),
      "cache_lengths": call["cache_lengths"],
      "errors": errors,
    }
  if count < len(stages) and active.any():
    raise ValueError("generation stopped with unfinished rows")
  return {
    **stopping,
    "config_sha256": hashlib.sha256(cfg.to_json_string(use_diff=False).encode()).hexdigest(),
    "layer_types": cfg.layer_types,
    "lru_width": cfg.lru_width,
    "window": cfg.attention_window_size,
    "prior_input_ids": ids.flip(0).tolist() if reuse else None,
    "input_ids": ids.tolist(),
    "attention_mask": attention_mask.tolist() if attention_mask is not None else None,
    "continuation": output.sequences[:, length:].tolist(),
    "steps": steps,
  }


def generation_delta(actual, reference, layers: int) -> dict:
  """Compare two native runs, including histories not stored in DynamicCache."""
  output, calls = actual
  clean, baseline = reference
  if output.logits is None or clean.logits is None:
    raise ValueError("missing logits in isolation run")
  if any(len(steps) != 3 for steps in (calls, baseline, output.logits, clean.logits)):
    raise ValueError("incomplete isolation steps")
  if not torch.equal(output.sequences, clean.sequences):
    raise NumericalConflict("different generated sequences")
  errors, mismatches = {}, []
  for i, (call, target) in enumerate(zip(calls, baseline, strict=True)):
    if not torch.equal(call["input_ids"], target["input_ids"]):
      raise NumericalConflict(f"{i}.input_ids")
    if call["cache_lengths"] != target["cache_lengths"]:
      raise NumericalConflict(f"{i}.cache_lengths")
    for row in (call, target):
      if set(row["positions"]) != set(range(layers)):
        raise ValueError(f"{i}: incomplete positions")
    for j, pos in target["positions"].items():
      if not torch.equal(call["positions"][j], pos):
        raise NumericalConflict(f"{i}.layer {j}.positions")
    states, expected = call["states"], target["states"]
    if len(expected) != 2 * layers or states.keys() != expected.keys():
      raise ValueError(f"{i}: incomplete histories")
    for key, value in {**expected, "logits": clean.logits[i]}.items():
      name = f"{i}.{key}"
      observed = output.logits[i] if key == "logits" else states[key]
      delta, close = measure(name, observed, value, torch.float32)
      errors[name] = delta.max().item()
      if not close:
        mismatches.append(name)
  return {"errors": errors, "mismatches": mismatches}


@torch.no_grad()
def check_isolation(attention_first: bool) -> dict:
  model, ids, _ = timing_inputs(64, 1, None, attention_first, 6)
  ids = ids[:, :1]
  prior = ids.flip(0)
  reference = generate_steps(deepcopy(model), ids, None)
  controls = {}
  for reset in ("neither", "rg_lru", "first_conv", "conv", "both"):
    # Keep interventions local to one disposable, independently primed instance.
    native = deepcopy(model)
    generate_steps(native, prior, None)
    blocks = [
      layer.temporal_block
      for layer in native.model.layers
      if hasattr(layer.temporal_block, "rg_lru")
    ]
    for i, block in enumerate(blocks):
      if reset in ("rg_lru", "both"):
        block.rg_lru.recurrent_states.zero_()
      if reset in ("conv", "both") or (reset == "first_conv" and i == 0):
        block.conv1d_state.zero_()
    result = generation_delta(
      generate_steps(native, ids, None), reference, model.config.num_hidden_layers
    )
    if reset in ("conv", "both") and any(result["errors"].values()):
      raise NumericalConflict(f"{reset}: clearing convolution tails did not restore exact values")
    controls[reset] = result
  return {
    "layer_types": model.config.layer_types,
    "input_ids": ids.tolist(),
    "prior_input_ids": prior.tolist(),
    "continuation": reference[0].sequences[:, 1:].tolist(),
    "controls": controls,
  }


@torch.no_grad()
def check_batch_transition(
  width: int, attention_first: bool, prior_batch: int, length: int
) -> dict:
  model, ids, _ = timing_inputs(width, length, None, attention_first, 6)
  _, previous, _ = timing_inputs(width, 8, None, attention_first, 6)
  prior, ids = previous[:prior_batch, :8], ids[:, :length]
  cfg = model.config

  def run(native):
    try:
      result = generate_steps(native, ids, None)
    except RuntimeError as exc:
      # Only classify the native single-token cat error with the wrong
      # hidden-width tail actually present on the first recurrent layer.
      block = next(
        layer.temporal_block
        for layer in native.model.layers
        if hasattr(layer.temporal_block, "rg_lru")
      )
      tail = block.conv1d_state
      if (
        length == 1
        and cfg.hidden_size != width
        and f"Expected size {cfg.hidden_size} but got size {width} for tensor number 1" in str(exc)
        and tail is not None
        and tail.shape == (ids.size(0), cfg.hidden_size, cfg.conv1d_width - 1)
      ):
        return None
      raise
    output, calls = result
    if len(calls) != 3 or output.logits is None or len(output.logits) != 3:
      raise ValueError("incomplete transition steps")
    return result

  fresh = run(deepcopy(model))
  native = deepcopy(model)
  native(prior, use_cache=True, cache=DynamicCache(config=cfg))
  reused = run(native)
  report: dict = {
    "layer_types": cfg.layer_types,
    "lru_width": width,
    "prior_input_ids": prior.tolist(),
    "input_ids": ids.tolist(),
    "fresh": "cold_start" if fresh is None else "ran",
    "reused": "cold_start" if reused is None else "ran",
  }
  if reused is None:
    return report
  if fresh is not None:
    report["generation_delta"] = generation_delta(reused, fresh, cfg.num_hidden_layers)
  # A warm request may succeed even when a fresh cached request cannot
  # start. Uncached full prefixes still give an independent logit reference.
  output, _ = reused
  errors, mismatches = [], []
  for i, logits in enumerate(output.logits):
    prefix = output.sequences[:, : length + i]
    target = deepcopy(model)(prefix, use_cache=False).logits[:, -1]
    delta, close = measure(f"{i}.logits", logits, target, torch.float32)
    errors.append(delta.max().item())
    if not close:
      mismatches.append(i)
  return {
    **report,
    "continuation": output.sequences[:, length:].tolist(),
    "prefix_errors": errors,
    "prefix_mismatches": mismatches,
  }


@torch.no_grad()
def check_native_timing(
  width: int, length: int, masked_id: int, *, attention_first: bool = False
) -> dict:
  """Compare cached steps with a fresh prefix under the positions actually consumed."""
  model, ids, mask = timing_inputs(width, length, masked_id, attention_first)
  cfg = model.config
  per_row = (mask.cumsum(-1) - 1).clamp_min(0)
  absolute = torch.arange(ids.size(1)).expand_as(ids)
  positions, lengths, errors, differences = {}, {}, {}, {}
  baseline = {}
  for name, timing in (("absolute", absolute), ("implicit", None), ("per_row", per_row)):
    native, cache = deepcopy(model), DynamicCache(config=cfg)
    before = cache_lengths(cache, cfg.layer_types, 0)
    lengths[name] = {"initial": before}
    seen = []
    for layer in native.model.layers:
      layer.temporal_block.register_forward_pre_hook(
        lambda m, args, kw, rows=seen: rows.append(kw["position_ids"].clone()), with_kwargs=True
      )
    history = []
    for step, stage in enumerate(("prefill", "decode.1", "decode.2")):
      end = length + step
      start = end - 1 if step else 0
      tokens, padding = ids[:, start:end], mask[:, :end]
      requested = timing[:, start:end] if timing is not None else None
      seen.clear()
      actual = native(
        tokens, cache=cache, use_cache=True, position_ids=requested, attention_mask=padding
      ).logits
      expected = (
        requested
        if requested is not None
        else (torch.arange(tokens.size(1)) + before["default"]).expand_as(tokens)
      )
      if (
        len(seen) != cfg.num_hidden_layers
        or any(t.dtype != torch.long or not torch.equal(t, seen[0]) for t in seen)
        or seen[0].shape not in ((1, tokens.size(1)), tokens.shape)
        or not torch.equal(seen[0].expand_as(tokens), expected)
        or (requested is not None and seen[0].shape != requested.shape)
      ):
        raise NumericalConflict(f"{stage}.{name}: inconsistent block positions")
      before = cache_lengths(cache, cfg.layer_types, end)
      lengths[name][stage] = before
      history.append(seen[0].expand_as(tokens))
      prefix_positions = torch.cat(history, dim=1)
      fresh, empty = deepcopy(model), DynamicCache(config=cfg)
      target = fresh(
        ids[:, :end],
        cache=empty,
        use_cache=True,
        position_ids=prefix_positions,
        attention_mask=padding,
      ).logits[:, start:]
      values, reference = gemma_states(native, cache), gemma_states(fresh, empty)
      for row in range(2):
        live = padding[row, start:].bool()
        values[f"row_{row}"] = actual[row, live]
        reference[f"row_{row}"] = target[row, live]
      if values.keys() != reference.keys() or len(values) != 2 * cfg.num_hidden_layers + 2:
        raise ValueError(f"{stage}.{name}: incomplete native histories")
      for key, value in values.items():
        label = f"{stage}.{name}.{key}"
        errors[label] = compare(label, value, reference[key])
        if timing is absolute:
          baseline[stage, key] = value.clone()
          continue
        pair = "implicit_vs_absolute" if timing is None else "absolute_vs_per_row"
        label = f"{stage}.{pair}.{key}"
        other = baseline[stage, key]
        a, b = (value, other) if timing is None else (other, value)
        delta, close = measure(label, a, b, torch.float32)
        differences[label] = {"max_abs": delta.max().item(), "within_fp32_tolerance": close}
    positions[name] = torch.cat(history, dim=1).tolist()
  return {
    "lru_width": width,
    "prefix_length": length,
    "masked_id": masked_id,
    "config_sha256": hashlib.sha256(cfg.to_json_string(use_diff=False).encode()).hexdigest(),
    "layer_types": cfg.layer_types,
    "input_ids": ids.tolist(),
    "attention_mask": mask.tolist(),
    "cache_lengths": lengths,
    "positions": positions,
    "prefix_errors": errors,
    "differences": differences,
  }


def padded_inputs(dtype: torch.dtype, masked_id: int):
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(813)
    model = tiny_model("recurrent_gemma").to(dtype)
    ids = torch.randint(1, 128, (2, 8))
  ids[1, :3] = masked_id
  mask = torch.ones_like(ids)
  mask[1, :3] = 0
  positions = (mask.cumsum(-1) - 1).clamp_min(0)
  return model, ids, mask, positions


@torch.no_grad()
def check_padding_bias() -> dict:
  """Isolate the contribution of three masked projections to the first convolution."""
  model, ids, mask, positions = padded_inputs(torch.float32, 0)
  biased = deepcopy(model)
  first = biased.model.layers[0].temporal_block
  first.linear_x.bias.fill_(0.05)
  weights = first.conv_1d.weight[:, 0].double()
  errors = {}
  for end in (6, 7, 8):
    tokens = ids[:, :end]
    args = {"attention_mask": mask[:, :end], "position_ids": positions[:, :end], "use_cache": False}
    clean = model(tokens[1:, 3:], use_cache=False).logits[0]
    baseline = model(tokens, **args).logits[1, 3:]
    target = biased(tokens[1:, 3:], use_cache=False).logits[0]
    other = biased(tokens[:1], use_cache=False).logits[0]
    observed = []

    def clear_pads(module, inputs, projected, pads=mask[:, :end, None] == 0):
      return projected.masked_fill(pads, 0)

    with first.rg_lru.register_forward_pre_hook(
      lambda m, xs, rows=observed: rows.append(xs[0][1, 3:].clone())
    ):
      actual = biased(tokens, **args).logits
      with first.linear_x.register_forward_hook(clear_pads):
        isolated = biased(tokens, **args).logits

    # At real token j, the first K-1-j taps still multiply the pad bias.
    before, after = observed
    expected = torch.stack(
      [weights[:, : max(0, weights.size(1) - 1 - j)].sum(-1) * 0.05 for j in range(end - 3)]
    )
    delta, _ = measure("biased", actual[1, 3:], target, torch.float32)
    errors[str(end)] = {
      "unbiased": compare("unbiased", baseline, clean),
      "biased": delta.max().item(),
      "window": compare("window", before - after, expected),
      "isolated": compare("isolated", isolated[1, 3:], target),
      "unmasked_row": max(compare("unmasked_row", value[0], other) for value in (actual, isolated)),
    }
  return errors


@torch.no_grad()
def check_padded(dtype: torch.dtype, masked_id: int) -> dict:
  """Separate graph fidelity, operator precision and padding effects on the same tokens."""
  model, ids, mask, positions = padded_inputs(dtype, masked_id)
  cfg = model.config
  native, wrapped = deepcopy(model), deepcopy(model)
  cache = DynamicCache(config=cfg)
  errors, drift, replay_errors = {}, {}, {}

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
    captured[index] = observe_stages(block)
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
      if len(rows["hidden"]) != step + 1:
        raise ValueError(f"{stage}.scan.{index}: missing or duplicate block")
      replay_errors.update(
        check_stages(
          f"{stage}.local.{index}.",
          frozen[index],
          rows,
          timing,
          history[f"recurrent_{index}"],
          dtype,
          record,
        )
      )
      ref = scan(frozen[index], torch.cat(rows["hidden"], 1), timing)
      base = f"{stage}.scan.{index}."
      record(base + "conv", history[f"conv_{index}"], ref["conv"])
      record(base + "state", history[f"recurrent_{index}"], ref["state"], torch.float32)
      record(base + "output", rows["output"][-1], ref["output"][:, start:])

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
    "scan_replay_max_absolute_errors": replay_errors,
    "drift": drift,
  }


def attention_reference(model, ids: Tensor, positions: Tensor, mask: Tensor, start: int) -> dict:
  """Recompute the first block in FP64 from tokens alone, before any eviction."""
  cfg = model.config
  layer = model.model.layers[0]
  attn, mlp = layer.temporal_block, layer.mlp_block
  hidden = model.model.embed_tokens.weight[ids] * cfg.hidden_size**0.5
  x = rms(hidden, cfg.rms_norm_eps) * (1 + layer.temporal_pre_norm.weight)
  width = cfg.head_dim
  denominator = int(width * cfg.rope_parameters["partial_rotary_factor"])
  size = 2 * len(range(0, denominator, 2))
  # The complex reference divides powers by the physical half-width.
  # Convert the base so its exponents still use the unrounded denominator.
  theta = cfg.rope_parameters["rope_theta"] ** (size / denominator)

  def head(projection):
    values = project(projection, x).unflatten(-1, (-1, width)).transpose(1, 2)
    prefix = rotate(values[..., :size], positions, theta)
    return torch.cat((prefix, values[..., size:]), -1)

  q, k = head(attn.q_proj), head(attn.k_proj)
  v = project(attn.v_proj, x).unflatten(-1, (-1, width)).transpose(1, 2)
  # The mask uses physical indices, even when padded rows use different rotary positions.
  index = torch.arange(ids.size(1))
  age = index[:, None] - index
  window = cfg.attention_window_size
  allowed = (age >= 0) & (age < window) & mask[:, None, None, :].bool()
  context, _ = attend(q, k, v, allowed.unsqueeze(1))
  output = project(attn.o_proj, context)
  post = hidden + output
  y = rms(post, cfg.rms_norm_eps) * (1 + layer.channel_pre_norm.weight)
  gate = F.gelu(project(mlp.gate_proj, y), approximate="tanh")
  result = post + project(mlp.down_proj, gate * project(mlp.up_proj, y))
  return {
    "mask": allowed[:, :, start:, max(0, start + 1 - window) :],
    "key": k[:, :, 1 - window :],
    "value": v[:, :, 1 - window :],
    "attention": output[:, start:],
    "residual": result[:, start:],
  }


def attention_inputs(kv: int, length: int, head_dim: int | None = None):
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(833)
    cfg = tiny_config("recurrent_gemma")
    cfg.block_types, cfg.num_hidden_layers = ["attention", "recurrent"], 2
    cfg.num_key_value_heads, cfg.attention_window_size = kv, 6
    if head_dim is not None:
      cfg.head_dim = head_dim
    cfg.attention_bias = True
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa").eval()
    layer = model.model.layers[0]
    for name, param in layer.named_parameters():
      if name.endswith("bias") or "pre_norm" in name:
        param.uniform_(-0.05, 0.05)
    ids = torch.randint(1, cfg.vocab_size, (2, length + 2))
  mask = torch.ones_like(ids)
  mask[1, :2] = 0
  if length > 4:
    mask[1, 4] = 0
  positions = (mask.cumsum(-1) - 1).clamp_min(0)
  return model, ids, mask, positions


@torch.no_grad()
def check_attention(kv: int, length: int, *, head_dim: int | None = None) -> dict[str, float]:
  """Compare native SDPA and its persistent cache against full-prefix grouped attention."""
  model, ids, mask, positions = attention_inputs(kv, length, head_dim)
  layer = model.model.layers[0]
  frozen = deepcopy(model).double()
  cache = DynamicCache(config=model.config)
  errors = {}

  def capture(module, args, kwargs, output):
    calls.append((kwargs["attention_mask"], output[0]))

  for step, stage in enumerate(("prefill", "decode.1", "decode.2")):
    calls, results = [], []
    end = length + step
    start = end - 1 if step else 0
    expected = attention_reference(frozen, ids[:, :end], positions[:, :end], mask[:, :end], start)
    with (
      layer.temporal_block.register_forward_hook(capture, with_kwargs=True),
      layer.register_forward_hook(lambda m, args, output, seen=results: seen.append(output)),
    ):
      model(
        ids[:, start:end],
        attention_mask=mask[:, :end],
        position_ids=positions[:, start:end],
        cache=cache,
        use_cache=True,
      )
    if len(calls) != 1 or len(results) != 1:
      raise ValueError(f"{stage}: missing or duplicate attention measurement")
    observed, output = calls[0]
    slot = cache.layers[0]
    if not isinstance(slot, DynamicSlidingWindowLayer):
      raise TypeError(f"{stage}: missing sliding KV cache")
    actual = {
      "mask": observed,
      "key": slot.keys,
      "value": slot.values,
      "attention": output,
      "residual": results[0],
    }
    for role, target in expected.items():
      key = f"{stage}.{role}"
      errors[key] = compare(
        key, actual[role], target, torch.bool if role == "mask" else torch.float32
      )
  return errors


@torch.no_grad()
def check_attention_precision(
  kv: int, length: int, dtype: torch.dtype, *, head_dim: int | None = None
) -> dict:
  """Separate rounding at each observed input from full-prefix error on the T833 grid."""
  model, ids, mask, positions = attention_inputs(kv, length, head_dim)
  model.to(dtype)
  frozen = deepcopy(model).double()
  cfg = model.config
  block = model.model.layers[0].temporal_block
  cache = DynamicCache(config=cfg)
  width, window = cfg.head_dim, cfg.attention_window_size
  groups = cfg.num_attention_heads // kv
  theta = cfg.rope_parameters["rope_theta"]
  denominator = int(width * cfg.rope_parameters["partial_rotary_factor"])
  bins = torch.arange(0, denominator, 2).float()
  size = 2 * bins.numel()
  # model.to(dtype) also casts the frequency buffer before the FP32 trig functions.
  rounded = (1 / theta ** (bins / denominator)).to(dtype)
  for name in ("inv_freq", "original_inv_freq"):
    delta, _ = measure(name, getattr(block.rotary_emb, name, None), rounded, dtype)
    if delta.any():
      raise NumericalConflict(f"{name}: wrong rounded frequency grid")
  freq = rounded.float()
  # The FP64 complex reference divides by the physical span.
  reference_theta = theta ** (size / denominator)
  history_k, history_v = [], []
  replay, drift = {}, {}

  class Attention(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      kw = kwargs or {}
      if func is F.scaled_dot_product_attention:
        if kw.get("dropout_p") or kw.get("is_causal") or kw.get("scale") != width**-0.5:
          raise NumericalConflict(f"{stage}.sdpa: unexpected parameters")
        calls.append((*args, kw["attn_mask"]))
      return func(*args, **kw)

  def exact(role, actual, target):
    key = f"{stage}.{role}"
    error, _ = measure(key, actual, target, target.dtype)
    replay[key] = error.max().item()
    if replay[key]:
      raise NumericalConflict(f"{key}: expected exact replay")

  def record(role, actual, target):
    key = f"{stage}.{role}"
    error, close = measure(key, actual, target, dtype)
    drift[key] = {"max_abs": error.max().item(), "within_fp32_tolerance": close}

  for step, stage in enumerate(("prefill", "decode.1", "decode.2")):
    end = length + step
    start = end - 1 if step else 0
    timing = positions[:, start:end]
    expected = attention_reference(frozen, ids[:, :end], positions[:, :end], mask[:, :end], start)
    calls, outputs, contexts = [], [], []
    projected = {}

    def capture(module, args, output, seen=projected):
      if module in seen or output.dtype != dtype:
        raise NumericalConflict("duplicate projection or wrong attention dtype")
      seen[module] = output.unflatten(-1, (-1, width)).transpose(1, 2).clone()

    with (
      block.q_proj.register_forward_hook(capture),
      block.k_proj.register_forward_hook(capture),
      block.v_proj.register_forward_hook(capture),
      block.o_proj.register_forward_pre_hook(lambda m, args, seen=contexts: seen.append(args[0])),
      block.register_forward_hook(lambda m, args, out, seen=outputs: seen.append(out[0])),
      Attention(),
    ):
      model(
        ids[:, start:end],
        attention_mask=mask[:, :end],
        position_ids=timing,
        cache=cache,
        use_cache=True,
      )
    if len(calls) != 1 or len(projected) != 3 or len(outputs) != 1 or len(contexts) != 1:
      raise ValueError(f"{stage}: missing or duplicate attention measurement")
    query, keys, values, allowed = calls[0]
    exact("mask", allowed, expected["mask"])
    angles = timing[:, None, :, None].float() * freq
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)

    def rotated(x, cos=cos, sin=sin):
      left, right = x[..., :size].chunk(2, -1)
      return torch.cat((left * cos - right * sin, right * cos + left * sin, x[..., size:]), -1)

    q, k, v = (projected[m] for m in (block.q_proj, block.k_proj, block.v_proj))
    rq, rk = rotated(q), rotated(k)
    history_k.append(rk)
    history_v.append(v)
    # Rebuild the live interval without reading the native sliding cache.
    first = max(0, start + 1 - window)
    live_k = torch.cat(history_k, 2)[:, :, first:]
    live_v = torch.cat(history_v, 2)[:, :, first:]
    if step:
      # Native CPU decode packs each contiguous query group along the sequence axis.
      q_in = rq.reshape(rq.size(0), kv, groups, width)
      k_in, v_in = live_k, live_v
    else:
      q_in = rq
      k_in, v_in = (t.repeat_interleave(groups, dim=1) for t in (live_k, live_v))
    exact("query", query, q_in)
    exact("keys", keys, k_in)
    exact("values", values, v_in)
    slot = cache.layers[0]
    if not isinstance(slot, DynamicSlidingWindowLayer):
      raise TypeError(f"{stage}: missing sliding KV cache")
    exact("retained_key", slot.keys, live_k[:, :, 1 - window :])
    exact("retained_value", slot.values, live_v[:, :, 1 - window :])
    context = F.scaled_dot_product_attention(
      q_in, k_in, v_in, attn_mask=expected["mask"], scale=width**-0.5
    )
    context = context.reshape_as(rq).transpose(1, 2).flatten(2)
    exact("context", contexts[0], context)
    exact("output", outputs[0], project(block.o_proj, context))

    for role, source, actual in (("query", q, rq), ("key", k, rk)):
      record(
        "local." + role,
        actual[..., :size],
        rotate(source[..., :size].double(), timing, reference_theta),
      )
    reference, _ = attend(
      rq.double(), live_k.double(), live_v.double(), expected["mask"].unsqueeze(1)
    )
    record("local.context", contexts[0], reference)
    record(
      "local.output",
      outputs[0],
      project(frozen.model.layers[0].temporal_block.o_proj, contexts[0].double()),
    )
    record("prefix.key", slot.keys, expected["key"])
    record("prefix.value", slot.values, expected["value"])
    record("prefix.output", outputs[0], expected["attention"])
  row = {"dtype": str(dtype), "kv_heads": kv, "length": length, "replay": replay, "drift": drift}
  if head_dim is not None:
    row.update(
      head_dim=width,
      rotary_denominator=denominator,
      rotary_span=size,
      inv_freq=block.rotary_emb.inv_freq.tolist(),
    )
  return row


if __name__ == "__main__":
  report = {
    "scope": "synthetic_cpu",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "seed": 813,
    "prefix_lengths": [6, 3],
    "decode_steps": 2,
    "greedy": {
      "dtype": "torch.float32",
      "staggered_profiles": [
        check_staggered(first, reverse) for first in (False, True) for reverse in (False, True)
      ],
      "isolation_profiles": [check_isolation(first) for first in (False, True)],
      "batch_transitions": [
        check_batch_transition(width, first, batch, length)
        for first in (False, True)
        for width in (48, 64)
        for batch in (1, 2)
        for length in (1, 2)
      ],
      "stopping_profiles": [
        check_greedy(
          64, 6, 77, attention_first=first, window=6, eos_ids=eos, min_new_tokens=minimum
        )
        for first in (False, True)
        for eos, minimum in (((87,), 0), ((57,), 0), ((87, 57), 0), ((87, 57), 1), ((87, 57), 2))
      ],
      "eos_profiles": [
        check_greedy(64, 257, None, attention_first=first, window=6) for first in (False, True)
      ],
      "window_profiles": [
        check_greedy(64, length, pad, attention_first=first, window=6, reuse=reuse)
        for first in (False, True)
        for length in (1, 5, 6, 8)
        for pad in (None, 77)
        for reuse in (False, True)
      ],
      "profiles": [
        check_greedy(width, length, pad, attention_first=first)
        for first in (False, True)
        for width, length in ((48, 2), (64, 6))
        for pad in (0, 77)
      ],
    },
    "native_timing": {
      "dtype": "torch.float32",
      "profiles": [
        check_native_timing(width, length, pad, attention_first=first)
        for first in (False, True)
        for width, length in ((48, 2), (64, 6))
        for pad in (0, 77)
      ],
    },
    "sliding_attention": {
      "seed": 833,
      "window": 6,
      "dtype": "torch.float32",
      "profiles": [
        {"kv_heads": kv, "length": length, "errors": check_attention(kv, length)}
        for kv in (1, 2, 4)
        for length in (3, 5, 8)
      ],
    },
    "reduced_attention": {
      "seed": 833,
      "window": 6,
      "odd_profiles": [
        check_attention_precision(kv, length, dtype, head_dim=width)
        for width in (10, 14)
        for dtype in (torch.float16, torch.bfloat16)
        for kv in (1, 2, 4)
        for length in (3, 5, 8)
      ],
      "profiles": [
        check_attention_precision(kv, length, dtype)
        for dtype in (torch.float16, torch.bfloat16)
        for kv in (1, 2, 4)
        for length in (3, 5, 8)
      ],
    },
    "padding_bias": {
      "dtype": "torch.float32",
      "linear_x_bias": 0.05,
      "errors": check_padding_bias(),
    },
    "profiles": [
      check_padded(dtype, pad)
      for dtype in (torch.float32, torch.float16, torch.bfloat16)
      for pad in (0, 77)
    ],
  }
  print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
