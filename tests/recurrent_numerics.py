"""Offline CPU calibration of recurrent computations using synthetic inputs only."""

import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
import transformers
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.cache_utils import DynamicSlidingWindowLayer

from llm_dag_tracer.meta_loader import prepare_meta_model
from llm_dag_tracer.tracer import _export_program


def tiny_config(family: str):
  options: dict = {
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
  }
  if family == "recurrent_gemma":
    options.update(lru_width=64)
  elif family == "zamba":
    options.update(num_hidden_layers=6, attn_layer_period=3, attn_layer_offset=2, mamba_d_state=8)
  elif family in ("bamba", "granitemoehybrid"):
    options.update(mamba_n_heads=8, mamba_d_state=8, mamba_n_groups=2, mamba_chunk_size=8)
    if family == "bamba":
      options.update(attn_layer_indices=[1, 3])
    else:
      options.update(
        layer_types=["linear_attention", "full_attention"] * 2,
        shared_intermediate_size=64,
        num_local_experts=0,
        num_experts_per_tok=0,
        position_embedding_type="nope",
      )
  elif family == "nemotron_h":
    options.update(
      hybrid_override_pattern="M-*-",
      head_dim=16,
      mamba_num_heads=8,
      mamba_head_dim=16,
      n_groups=2,
      ssm_state_size=8,
      chunk_size=8,
    )
  elif family == "qwen3_next":
    options.update(
      head_dim=16,
      num_key_value_heads=2,
      linear_num_key_heads=2,
      linear_num_value_heads=4,
      linear_key_head_dim=16,
      linear_value_head_dim=8,
      num_experts=4,
      num_experts_per_tok=2,
      moe_intermediate_size=32,
      shared_expert_intermediate_size=32,
      layer_types=["linear_attention", "full_attention"] * 2,
    )
  elif family == "rwkv":
    options = {
      "hidden_size": 32,
      "num_hidden_layers": 3,
      "intermediate_size": 64,
      "rescale_every": 2,
    }
  elif family in ("mamba", "falcon_mamba"):
    options = {"hidden_size": 32, "num_hidden_layers": 2, "state_size": 8, "conv_kernel": 4}
  else:
    raise ValueError(f"Unsupported numerical fixture {family}")
  return AutoConfig.for_model(family, vocab_size=128, **options)


def tiny_model(family: str):
  return AutoModelForCausalLM.from_config(tiny_config(family)).eval().float()


class NumericalConflict(ValueError):
  """An observed mismatch, distinct from an unavailable measurement."""


def measure(
  name: str, actual: Tensor | None, expected: Tensor, dtype: torch.dtype
) -> tuple[Tensor, bool]:
  if actual is None:
    raise ValueError(f"{name}: missing measurement")
  if not isinstance(actual, Tensor):
    raise NumericalConflict(f"{name}: expected tensor")
  if actual.shape != expected.shape:
    raise NumericalConflict(f"{name}: expected {tuple(expected.shape)}, got {tuple(actual.shape)}")
  if actual.dtype != dtype:
    raise NumericalConflict(f"{name}: expected dtype {dtype}, got {actual.dtype}")
  error = (actual.double() - expected.double()).abs()
  if not error.numel() or not torch.isfinite(error).all():
    raise ValueError(f"{name}: empty or non-finite measurement")
  return error, bool((error <= 2e-6 + 2e-5 * expected.double().abs()).all())


def compare(
  name: str, actual: Tensor | None, expected: Tensor, dtype: torch.dtype = torch.float32
) -> float:
  error, close = measure(name, actual, expected, dtype)
  if not close:
    raise NumericalConflict(f"{name}: maximum absolute error {error.max().item():.6g}")
  return error.max().item()


def project(layer, x: Tensor) -> Tensor:
  return F.linear(x, layer.weight, layer.bias)


def causal_windows(conv, x: Tensor) -> tuple[Tensor, Tensor]:
  width = conv.weight.size(-1)
  windows = F.pad(x, (0, 0, width - 1, 0)).unfold(1, width, 1)
  y = (windows * conv.weight[:, 0]).sum(-1)
  if conv.bias is not None:
    y += conv.bias
  return F.silu(y), windows[:, -1]


def rms(x: Tensor, eps: float) -> Tensor:
  return x / (x.square().mean(-1, keepdim=True) + eps).sqrt()


def scan(x: Tensor, dt: Tensor, b: Tensor, c: Tensor, rate: Tensor, skip: Tensor):
  """Token-wise diagonal state update. The penultimate state axis is the channel."""
  state = x.new_zeros(*x[:, 0].shape, b.size(-1))
  reads = []
  for i in range(x.size(1)):
    step = dt[:, i, ..., None]
    write = (step * x[:, i, ..., None]) * b[:, i, ..., None, :]
    state = (-rate * step).exp() * state + write
    reads.append((state * c[:, i, ..., None, :]).sum(-1) + skip * x[:, i])
  return torch.stack(reads, dim=1), state


def selective(m, hidden: Tensor):
  raw, gate = project(m.in_proj, hidden).chunk(2, -1)
  x, window = causal_windows(m.conv1d, raw)
  sizes = [m.time_step_rank, m.ssm_state_size, m.ssm_state_size]
  dt, b, c = project(m.x_proj, x).split(sizes, -1)
  if m.config.model_type == "falcon_mamba":
    dt = rms(dt, m.dt_layernorm.variance_epsilon)
    b = rms(b, m.b_layernorm.variance_epsilon)
    c = rms(c, m.c_layernorm.variance_epsilon)
  dt = F.softplus(project(m.dt_proj, dt))
  reads, state = scan(x, dt, b, c, m.A_log.exp(), m.D)
  return project(m.out_proj, reads * F.silu(gate)), window, state


def zamba(m, hidden: Tensor):
  packed = project(m.in_proj, hidden)
  x, window = causal_windows(m.conv1d, packed[..., ::2])
  x = x.unflatten(-1, (m.n_mamba_heads, m.mamba_head_dim))
  sizes = [m.time_step_rank, m.ssm_state_size, m.ssm_state_size]
  dt, b, c = torch.einsum("bthd,hpd->bthp", x, m.x_proj_weight).split(sizes, -1)
  dt = F.softplus(torch.einsum("bthr,hdr->bthd", dt, m.dt_proj_weight) + m.dt_proj_bias)
  reads, state = scan(x, dt, b, c, m.A_log.exp(), m.D)
  gated = reads.flatten(2) * F.silu(packed[..., 1::2])
  return project(m.out_proj, gated), window, state


def grouped(m, hidden: Tensor):
  sizes = [m.intermediate_size, m.conv1d.in_channels, m.num_heads]
  gate, raw, delta = project(m.in_proj, hidden).split(sizes, -1)
  packed, window = causal_windows(m.conv1d, raw)
  width = m.n_groups * m.ssm_state_size
  x, b, c = packed.split([m.intermediate_size, width, width], -1)
  x = x.unflatten(-1, (m.num_heads, m.head_dim))
  # Each contiguous set of heads reads and writes with one pair of vectors.
  owners = torch.arange(m.num_heads) // (m.num_heads // m.n_groups)
  b = b.unflatten(-1, (m.n_groups, -1))[:, :, owners]
  c = c.unflatten(-1, (m.n_groups, -1))[:, :, owners]
  dt = F.softplus(delta + m.dt_bias).clamp(*m.time_step_limit).unsqueeze(-1)
  reads, state = scan(x, dt, b, c, m.A_log.exp()[:, None, None], m.D[:, None])
  gated = (reads.flatten(2) * F.silu(gate)).unflatten(-1, (m.n_groups, -1))
  normalized = rms(gated, m.norm.variance_epsilon).flatten(2) * m.norm.weight
  return project(m.out_proj, normalized), window, state


def delta(m, hidden: Tensor):
  groups = m.num_k_heads
  k_width, v_width = m.head_k_dim, m.head_v_dim
  packed = project(m.in_proj_qkvz, hidden).unflatten(-1, (groups, -1))
  q, k, v, gate = packed.split([k_width, k_width, m.value_dim // groups, m.value_dim // groups], -1)
  raw = torch.cat([part.flatten(2) for part in (q, k, v)], dim=-1)
  convolved, window = causal_windows(m.conv1d, raw)
  q, k, v = convolved.split([m.key_dim, m.key_dim, m.value_dim], dim=-1)
  qk = torch.stack([q, k]).unflatten(-1, (groups, k_width))
  qk = qk / (qk.square().sum(-1, keepdim=True) + 1e-6).sqrt()
  q, k = qk.repeat_interleave(m.num_v_heads // groups, dim=-2).unbind()
  v = v.unflatten(-1, (m.num_v_heads, v_width))
  b, a = project(m.in_proj_ba, hidden).unflatten(-1, (groups, -1)).chunk(2, dim=-1)
  decay = (-m.A_log.exp() * F.softplus(a.flatten(2) + m.dt_bias)).exp()
  beta = b.flatten(2).sigmoid()
  # Express the prediction correction as a rank-one change to the identity.
  identity = torch.eye(k_width, dtype=hidden.dtype)
  state = hidden.new_zeros(hidden.size(0), m.num_v_heads, k_width, v_width)
  reads = []
  for i in range(hidden.size(1)):
    key = k[:, i, :, :, None]
    write = key * beta[:, i, :, None, None]
    transition = (identity - write @ key.mT) * decay[:, i, :, None, None]
    state = transition @ state + write @ v[:, i, :, None, :]
    reads.append((q[:, i, :, None, :] @ state).squeeze(-2) / k_width**0.5)
  normalized = rms(torch.stack(reads, dim=1), m.norm.variance_epsilon) * m.norm.weight
  return project(m.out_proj, normalized.flatten(2) * F.silu(gate.flatten(2))), window, state


@torch.no_grad()
def check_mixer(family: str, length: int) -> dict[str, float]:
  """Compare one prefill and two cache updates to fresh full-history FP64 references."""
  if length < 1:
    raise ValueError("Expected a nonempty prefix")
  if family == "rwkv":
    raise ValueError("Use check_rwkv for the five-plane state")
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(603)
    model = tiny_model(family)
    if family == "zamba":
      mixer, reference = model.model.layers[0].mamba, zamba
      # The default synthetic head projections can be identical or zero.
      mixer.x_proj_weight.uniform_(-0.2, 0.2)
      mixer.dt_proj_weight.uniform_(-0.3, 0.3)
      mixer.dt_proj_bias.uniform_(-2, 0)
    elif family == "qwen3_next":
      mixer, reference = model.model.layers[0].linear_attn, delta
      # Retain measurable contributions from earlier tokens in every head.
      mixer.A_log.uniform_(-1, 0)
      mixer.dt_bias.uniform_(-2, -1)
    elif family in ("bamba", "granitemoehybrid", "nemotron_h"):
      layer = model.model.layers[0]
      mixer = layer.mixer if family == "nemotron_h" else layer.mamba
      reference = grouped
      mixer.dt_bias.uniform_(-2, 0)
    else:
      mixer, reference = model.backbone.layers[0].mixer, selective
    # Exercise non-negligible writes even on a very narrow model.
    mixer.conv1d.weight.uniform_(-0.5, 0.5)
    hidden = torch.randn(2, length + 2, model.config.hidden_size)
  cache = DynamicCache(config=model.config)
  frozen = deepcopy(mixer).double()
  errors = {}
  start = 0
  for i in range(3):
    end = length + i
    stage = "prefill" if i == 0 else f"decode.{i}"
    output, window, state = reference(frozen, hidden[:, :end].double())
    observed = mixer(hidden[:, start:end], cache=cache)
    for name, actual, expected in (
      ("conv", cache.get_conv_state(0), window),
      ("state", cache.get_recurrent_state(0), state),
      ("output", observed, output[:, start:]),
    ):
      key = f"{family}.{length}.{stage}.{name}"
      errors[key] = compare(key, actual, expected)
    start = end
  return errors


RWKV_PLANES = ("ff_shift", "attention_shift", "numerator", "denominator", "peak")


def mix(x: Tensor, weight: Tensor):
  previous = F.pad(x[:, :-1], (0, 0, 1, 0))
  return previous + weight * (x - previous)


def rwkv_history(block, hidden: Tensor):
  """Block 1 has no extra input normalization. Score all earlier positions directly."""
  attn, ff = block.attention, block.feed_forward
  x = F.layer_norm(
    hidden, block.ln1.normalized_shape, block.ln1.weight, block.ln1.bias, block.ln1.eps
  )
  key_input = mix(x, attn.time_mix_key)
  key = project(attn.key, key_input)
  value = project(attn.value, mix(x, attn.time_mix_value))
  gate = project(attn.receptance, mix(x, attn.time_mix_receptance)).sigmoid()
  positions = torch.arange(x.size(1))
  age = positions[:, None] - positions[None, :]
  decay = attn.time_decay.exp()
  scores = key[:, None] - (age[..., None] - 1) * decay
  scores = torch.where(age[..., None] == 0, key[:, None] + attn.time_first, scores)
  weights = scores.masked_fill(age[..., None] < 0, -torch.inf).softmax(dim=2)
  read = (weights * value[:, None]).sum(2)
  residual = hidden + project(attn.output, gate * read)

  # Storage includes the latest key without the read-only time_first bonus.
  retained = key - age[-1, :, None] * decay
  peak = retained.amax(1)
  factors = (retained - peak[:, None]).exp()
  numerator = (factors * value).sum(1)
  denominator = factors.sum(1)
  y = F.layer_norm(
    residual, block.ln2.normalized_shape, block.ln2.weight, block.ln2.bias, block.ln2.eps
  )
  ff_key = project(ff.key, mix(y, ff.time_mix_key)).relu().square()
  ff_gate = project(ff.receptance, mix(y, ff.time_mix_receptance)).sigmoid()
  output = residual + ff_gate * project(ff.value, ff_key)
  return key_input, output, (y[:, -1], x[:, -1], numerator, denominator, peak)


@torch.no_grad()
def check_rwkv(length: int, batch: int = 1) -> dict:
  if length < 1 or batch < 1:
    raise ValueError("Expected a nonempty RWKV batch and prefix")
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(607)
    model = tiny_model("rwkv")
    block = model.rwkv.blocks[1]
    width = model.config.hidden_size
    hidden = torch.randn(batch, length + 2, width)
  layers = model.config.num_hidden_layers
  result = _rwkv_run(block, hidden, layers)
  if batch > 1:
    controls = []
    for row in hidden.split(1):
      try:
        controls.append(_rwkv_run(block, row, layers))
      except NumericalConflict as exc:
        controls.append({"status": "conflict", "reason": str(exc)})
      except (ValueError, RuntimeError) as exc:
        controls.append({"status": "unknown", "reason": str(exc)})
    result["row_controls"] = controls
  return result


def _rwkv_run(block, hidden: Tensor, layers: int) -> dict:
  batch, steps, width = hidden.shape
  length = steps - 2
  state = [torch.zeros(batch, width, layers) for _ in RWKV_PLANES]
  state[-1].fill_(-1e30)
  frozen = deepcopy(block).double()
  errors, conflicts, missing = {}, {}, {}

  def check(name, value, target):
    try:
      errors[name] = compare(name, value, target)
    except NumericalConflict as exc:
      conflicts[name] = str(exc)
    except ValueError as exc:
      missing[name] = str(exc)

  start = 0
  for i in range(3):
    end = length + i
    stage = "prefill" if i == 0 else f"decode.{i}"
    key = f"rwkv.{length}.{stage}."
    mixed, expected, planes = rwkv_history(frozen, hidden[:, :end].double())
    observed = []
    with block.attention.key.register_forward_pre_hook(
      lambda module, args, seen=observed: seen.append(args[0].clone())
    ):
      actual, state, *_ = block(hidden[:, start:end], state=state, use_cache=True)
    check(key + "key_input", observed[0] if len(observed) == 1 else None, mixed[:, start:])
    check(key + "output", actual, expected[:, start:])
    # The broadcast can corrupt state without changing the stored tensor shapes.
    for j, name in enumerate(RWKV_PLANES):
      plane = state[j] if state is not None and j < len(state) else None
      if plane is not None and plane.shape != (batch, width, layers):
        conflicts[key + name] = f"{key}{name}: unexpected plane shape {tuple(plane.shape)}"
      else:
        check(key + name, plane[:, :, 1] if plane is not None else None, planes[j])
    if state is not None and len(state) > len(planes):
      conflicts[key + "state"] = f"{key}state: unexpected extra planes"
    if conflicts or missing:
      return {
        "status": "conflict" if conflicts else "unknown",
        "reason": next(iter((conflicts or missing).values())),
        "conflicts": conflicts,
        "missing": missing,
        "max_absolute_errors": errors,
      }
    start = end
  return {"status": "verified", "max_absolute_errors": errors}


def native_states(result) -> dict[str, Tensor]:
  """Name the official model's live states independently of the tracer slot plan."""
  if getattr(result, "state", None) is not None:
    return {
      f"recurrent_{i}_{j}": plane[:, :, i]
      for j, plane in enumerate(result.state)
      for i in range(plane.size(-1))
    }
  states = {}
  for i, layer in enumerate(result.cache.layers):
    if getattr(layer, "keys", None) is not None:
      states[f"key_{i}"] = layer.keys
      states[f"value_{i}"] = layer.values
    for role in ("conv", "recurrent"):
      for index, value in getattr(layer, f"{role}_states", {}).items():
        if value is not None:
          if index != 0:
            raise ValueError(f"Unexpected {role} index {index} at layer {i}")
          states[f"{role}_{i}"] = value
  return states


def replay_program(prepared, inputs: dict[str, Tensor], stage: str, vocab: int | None = None):
  if set(prepared.input_names) != set(inputs) or len(prepared.input_names) != len(inputs):
    raise NumericalConflict(f"{stage}.inputs: input name mismatch")
  for name, spec in zip(prepared.input_names, prepared.example_inputs, strict=True):
    if inputs[name].shape != spec.shape or inputs[name].dtype != spec.dtype:
      raise NumericalConflict(f"{stage}.{name}: input shape or dtype mismatch")
  args = tuple(inputs[name] for name in prepared.input_names)
  # Use distinct example values so a constant captured at export cannot pass replay.
  examples = []
  for name in prepared.input_names:
    t = inputs[name]
    if name == "input_ids":
      if vocab is None or vocab < 2:
        raise ValueError(f"{stage}: token replay requires a vocabulary with at least two entries")
      examples.append((t + 1) % vocab)
    elif name == "attention_mask":
      examples.append(torch.ones_like(t))
    else:
      examples.append(torch.zeros_like(t))
  prepared.example_inputs = tuple(examples)
  before = [t.clone() for t in args]
  program, strategy, _ = _export_program(prepared)
  if strategy != "export_non_strict":
    raise ValueError(f"{stage}: unexpected {strategy}")
  output = program.module()(*args)
  for name, current, original in zip(prepared.input_names, args, before, strict=True):
    if not torch.equal(current, original):
      raise NumericalConflict(f"{stage}.{name}: modified input")
  return output


@torch.no_grad()
def check_export(family: str, dtype: torch.dtype, *, batch: int | None = None) -> dict[str, float]:
  """Run static CPU programs from the tracer's wrappers with actual cache handoffs."""
  rwkv = family == "rwkv"
  if batch is None:
    batch = 1 if rwkv else 2
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(608)
    model = tiny_model(family).to(dtype)
    ids = torch.randint(1, 128, (batch, 7))
  native = model(input_ids=ids[:, :5], use_cache=True)
  replay = deepcopy(model)
  history = {k: v.clone() for k, v in native_states(native).items()}
  errors = {}
  for i in range(3):
    past = 4 + i
    mode = "decode" if i else "prefill"
    stage = f"decode.{i}" if i else "prefill"
    prepared = prepare_meta_model(
      deepcopy(model.config),
      mode=mode,
      batch_size=batch,
      seq_len=5,
      cache_len=past,
      fold_layers=False,
      dtype_override=str(dtype).split(".")[-1],
    )
    prepared.wrapper.m = replay
    prefix = ids[:, : past + 1]
    token = prefix[:, -1:]
    mask = torch.ones_like(prefix)
    positions = torch.full_like(token, past)
    if i:
      inputs = (
        {"input_ids": token}
        if rwkv
        else {"input_ids": token, "attention_mask": mask, "position_ids": positions}
      )
      inputs.update({f"past_{k}": v for k, v in history.items()})
    else:
      inputs = {"input_ids": prefix, "attention_mask": mask}
    output = replay_program(prepared, inputs, stage, model.config.vocab_size)
    if i:
      if rwkv:
        native = model(input_ids=token, state=native.state, use_cache=True)
      else:
        native = model(input_ids=token, cache=native.cache, use_cache=True, position_ids=positions)
      expected = {
        "logits": native.logits,
        **{f"present_{k}": v for k, v in native_states(native).items()},
      }
      values = output
    else:
      expected = {"logits": model(input_ids=prefix, attention_mask=mask, use_cache=False).logits}
      values = (output,)
    if (
      len(values) != len(expected)
      or len(prepared.output_names) != len(expected)
      or set(prepared.output_names) != set(expected)
    ):
      raise NumericalConflict(f"{stage}.outputs: unexpected names or count")
    results = dict(zip(prepared.output_names, values, strict=True))
    for name, target in expected.items():
      key = f"{stage}.{name}"
      errors[key] = compare(key, results[name], target, target.dtype)
    if i:
      history = {
        name.removeprefix("present_"): v for name, v in results.items() if name != "logits"
      }
      if dtype == torch.float32:
        # A cached native step may have the same row broadcast as its export.
        full = [model(input_ids=row[None], use_cache=rwkv) for row in prefix]
        rows = torch.cat([out.logits[:, -1:] for out in full])
        errors[f"{stage}.rows"] = compare(f"{stage}.rows", results["logits"], rows)
        if rwkv:
          states = [native_states(out) for out in full]
          for name, actual in history.items():
            key = f"{stage}.rows.{name}"
            errors[key] = compare(key, actual, torch.cat([s[name] for s in states]))
  return errors


def gemma_states(model, cache) -> dict[str, Tensor]:
  """Only the attention layer stores its tensors on DynamicCache."""
  states = {}
  for i, layer in enumerate(model.model.layers):
    block = layer.temporal_block
    if hasattr(block, "rg_lru"):
      states[f"conv_{i}"] = block.conv1d_state
      states[f"recurrent_{i}"] = block.rg_lru.recurrent_states
    else:
      slot = cache.layers[i]
      if not isinstance(slot, DynamicSlidingWindowLayer):
        raise ValueError(f"missing sliding history at layer {i}")
      states[f"key_{i}"] = slot.keys
      states[f"value_{i}"] = slot.values
  for name, value in states.items():
    if value is None:
      raise ValueError(f"missing RecurrentGemma history {name}")
  return states


@torch.no_grad()
def check_gemma_state(batch: int, length: int) -> dict:
  """Compare explicit histories with fresh full prefixes and isolate native cache behavior."""
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(813)
    model = tiny_model("recurrent_gemma")
    ids = torch.randint(1, 128, (batch, length + 2))
  cfg = model.config
  errors, native = {}, {}

  def observe(key, actual, expected):
    try:
      error = compare(key, actual, expected)
      native[key] = {"status": "verified", "max_absolute_error": error}
    except NumericalConflict as exc:
      native[key] = {"status": "conflict", "reason": str(exc)}

  # An empty external cache and a new model are separate controls.
  reused = deepcopy(model)
  first = ids[:, :1]
  target = deepcopy(model)(first, use_cache=False).logits
  for key in ("fresh", "reuse"):
    observe(key, reused(first, use_cache=True, cache=DynamicCache(config=cfg)).logits, target)

  explicit, implicit = deepcopy(model), deepcopy(model)
  timed, automatic = DynamicCache(config=cfg), DynamicCache(config=cfg)
  history = {}
  for step in range(3):
    end = length + step
    prefix = ids[:, :end]
    token = prefix[:, -1:]
    stage = f"decode.{step}" if step else "prefill"
    fresh = deepcopy(model)
    cache = DynamicCache(config=cfg)
    logits = fresh(prefix, cache=cache, use_cache=True).logits
    states = gemma_states(fresh, cache)
    prepared = prepare_meta_model(
      deepcopy(cfg),
      mode="decode" if step else "prefill",
      seq_len=length,
      batch_size=batch,
      cache_len=end - 1,
      fold_layers=False,
    )
    prepared.wrapper.m = reused
    inputs = {"input_ids": token if step else prefix, "attention_mask": torch.ones_like(prefix)}
    if not step:
      explicit(prefix, cache=timed, use_cache=True)
      implicit(prefix, cache=automatic, use_cache=True)
      output = replay_program(prepared, inputs, stage, cfg.vocab_size)
      errors["prefill.logits"] = compare("prefill.logits", output, logits)
      history = states
      continue
    positions = torch.full_like(token, end - 1)
    inputs.update(position_ids=positions, **{"past_" + k: v for k, v in history.items()})
    output = replay_program(prepared, inputs, stage, cfg.vocab_size)
    result = dict(zip(prepared.output_names, output, strict=True))
    expected = {"logits": logits[:, -1:], **{"present_" + k: v for k, v in states.items()}}
    if result.keys() != expected.keys() or len(output) != len(expected):
      raise NumericalConflict(f"{stage}: unexpected RecurrentGemma state names")
    for name, value in expected.items():
      errors[stage + "." + name] = compare(stage + "." + name, result[name], value)
    history = {k: result["present_" + k] for k in states}
    rows = torch.cat([deepcopy(model)(row[None], use_cache=False).logits[:, -1:] for row in prefix])
    errors[stage + ".rows"] = compare(stage + ".rows", result["logits"], rows)
    chosen = explicit(token, cache=timed, use_cache=True, position_ids=positions)
    errors[stage + ".explicit"] = compare(stage + ".explicit", chosen.logits, rows)
    observe(f"implicit.{step}", implicit(token, cache=automatic, use_cache=True).logits, rows)
  return {
    "scope": "synthetic_cpu",
    "seed": 813,
    "batch": batch,
    "prefix": length,
    "dtype": "torch.float32",
    "max_absolute_errors": errors,
    "native": native,
  }


def profiles():
  for family, lengths in (
    ("mamba", (1, 3, 4, 5)),
    ("falcon_mamba", (1, 3, 4, 5)),
    ("zamba", (1, 4, 9)),
    ("bamba", (7, 8, 9, 17)),
    ("granitemoehybrid", (7, 8, 9, 17)),
    ("nemotron_h", (7, 8, 9, 17)),
    ("qwen3_next", (1, 63, 64, 65, 129)),
    ("rwkv", (1, 5, 17)),
  ):
    batch = 1 if family == "rwkv" else 2
    for length in lengths:
      yield family, length, batch, None
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
      yield family, 5, batch, dtype
  for batch in (2, 3):
    yield "rwkv", 5, batch, None
    yield "rwkv", 5, batch, torch.float32


def audit() -> dict:
  from transformers.models.rwkv import modeling_rwkv

  results = []
  digests = {}
  for family, length, batch, dtype in profiles():
    if family not in digests:
      config = tiny_config(family).to_json_string(use_diff=False)
      digests[family] = hashlib.sha256(config.encode()).hexdigest()
    row = {
      "family": family,
      "prefix": length,
      "batch": batch,
      "requested_decode_steps": 2,
      "dtype": str(dtype or torch.float32),
      "comparison": "export_vs_native" if dtype else "fp32_vs_fp64",
      "seed": 608 if dtype else 607 if family == "rwkv" else 603,
    }
    try:
      if family == "rwkv" and dtype is None:
        row.update(check_rwkv(length, batch))
      else:
        errors = (
          check_export(family, dtype, batch=batch)
          if dtype is not None
          else check_mixer(family, length)
        )
        row.update(status="verified", max_absolute_errors=errors)
    except NumericalConflict as exc:
      row.update(status="conflict", reason=str(exc))
    except (RuntimeError, ValueError) as exc:
      row.update(status="unknown", reason=f"{type(exc).__name__}: {exc}")
    results.append(row)
  return {
    "scope": "synthetic_cpu",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "modeling_rwkv_sha256": hashlib.sha256(Path(modeling_rwkv.__file__).read_bytes()).hexdigest(),
    "fixture_config_sha256": digests,
    "profiles": results,
    "counts": dict(Counter(row["status"] for row in results)),
  }


if __name__ == "__main__":
  report = audit()
  print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
  failed = any(
    control["status"] != "verified"
    for row in report["profiles"]
    for control in row.get("row_controls", [])
  )
  raise SystemExit(int(failed or report["counts"].get("verified", 0) != len(report["profiles"])))
