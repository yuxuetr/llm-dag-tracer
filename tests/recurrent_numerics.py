"""Offline CPU calibration of recurrent computations using synthetic inputs only."""

from copy import deepcopy

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache


def tiny_model(family: str):
  options: dict = {
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
  }
  if family == "zamba":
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
  cfg = AutoConfig.for_model(family, vocab_size=128, **options)
  return AutoModelForCausalLM.from_config(cfg).eval().float()


def compare(name: str, actual: Tensor | None, expected: Tensor) -> float:
  if actual is None or actual.shape != expected.shape:
    shape = None if actual is None else tuple(actual.shape)
    raise ValueError(f"{name}: expected {tuple(expected.shape)}, got {shape}")
  error = (actual.double() - expected.double()).abs()
  if not error.numel() or not torch.isfinite(error).all():
    raise ValueError(f"{name}: empty or non-finite measurement")
  if (error > 2e-6 + 2e-5 * expected.abs()).any():
    raise ValueError(f"{name}: maximum absolute error {error.max().item():.6g}")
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
  key = project(attn.key, mix(x, attn.time_mix_key))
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
  return output, (y[:, -1], x[:, -1], numerator, denominator, peak)


@torch.no_grad()
def check_rwkv(length: int, batch: int = 1) -> dict[str, float]:
  if length < 1 or batch < 1:
    raise ValueError("Expected a nonempty RWKV batch and prefix")
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(607)
    model = tiny_model("rwkv")
    block = model.rwkv.blocks[1]
    width = model.config.hidden_size
    hidden = torch.randn(batch, length + 2, width)
  state = [torch.zeros(batch, width, model.config.num_hidden_layers) for _ in RWKV_PLANES]
  state[-1].fill_(-1e30)
  frozen = deepcopy(block).double()
  errors = {}
  start = 0
  for i in range(3):
    end = length + i
    stage = "prefill" if i == 0 else f"decode.{i}"
    key = f"rwkv.{length}.{stage}."
    expected, planes = rwkv_history(frozen, hidden[:, :end].double())
    actual, state, *_ = block(hidden[:, start:end], state=state, use_cache=True)
    errors[key + "output"] = compare(key + "output", actual, expected[:, start:])
    for name, observed, reference in zip(RWKV_PLANES, state, planes, strict=True):
      errors[key + name] = compare(key + name, observed[:, :, 1], reference)
    start = end
  return errors
