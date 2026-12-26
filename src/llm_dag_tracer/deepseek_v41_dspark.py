"""Logical V4.1-Flash draft graph. The reference CUDA kernels and sampling loop are excluded."""

import torch
from torch import nn
from torch.nn import functional as F

from llm_dag_tracer.deepseek_v41 import attention_schedule


def draft_inputs(states: torch.Tensor) -> torch.Tensor:
  """Read boundary i before block i, with the final output at boundary 40."""
  if states.ndim != 5 or states.shape[0] != 41 or states.shape[3] != 4:
    raise ValueError("expected [41, batch, sequence, 4, width] backbone boundaries")
  return torch.cat([states[i].mean(2) for i in (37, 38, 39)], dim=-1)


def draft_ids(seed: torch.Tensor) -> torch.Tensor:
  return torch.cat((seed[:, None], seed.new_full((len(seed), 4), 128799)), dim=1)


def draft_route(logits: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  if logits.size(-1) != 128 or bias.shape != (128,):
    raise ValueError("DSpark expects 128 text routing scores and corrections")
  scores = F.softplus(logits.float()).sqrt()
  chosen = (scores + bias).topk(3, dim=-1).indices
  raw = scores.gather(-1, chosen)
  return raw / (raw.sum(-1, keepdim=True) + 1e-20) * 1.5, chosen


def markov_chain(
  seed: torch.Tensor, base: torch.Tensor, embed: nn.Embedding, head: nn.Linear
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Feed each greedy choice into the next Markov step. Retain the seed in column zero."""
  ids, logits, features = [seed], [], []
  for position in base.unbind(dim=1):
    hidden = embed(ids[-1])
    adjusted = position + head(hidden.float())
    features.append(hidden)
    logits.append(adjusted)
    ids.append(adjusted.argmax(-1))
  return torch.stack(ids, 1), torch.stack(logits, 1), torch.stack(features, 1)


def _rope(x: torch.Tensor, start: int, inverse: bool = False) -> torch.Tensor:
  # Pure sliding-window layers use base RoPE, without YaRN scaling.
  positions = torch.arange(start, start + x.size(1), device=x.device)
  freq = 10000.0 ** (-torch.arange(32, device=x.device, dtype=torch.float32) / 32)
  angle = torch.outer(positions.float(), freq).view(1, x.size(1), -1, 32)
  if inverse:
    angle = -angle
  a, b = x[..., -64:].float().reshape(*x.shape[:2], -1, 32, 2).unbind(-1)
  c, s = angle.cos(), angle.sin()
  rotated = torch.stack((a * c - b * s, b * c + a * s), -1).reshape(*x.shape[:-1], 64)
  return torch.cat((x[..., :-64], rotated.to(x.dtype)), -1)


class _Mix(nn.Module):
  """Single-pass mHC. This sublayer's pre coefficients belong to the next sublayer."""

  def __init__(self):
    super().__init__()
    self.proj = nn.Linear(4 * 5120, 24, bias=False, dtype=torch.float32)
    self.base = nn.Parameter(torch.empty(24, dtype=torch.float32))
    self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = x.flatten(2).float()
    raw = self.proj(flat) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20)
    pre, post, comb = [
      v * self.scale[i] + base
      for i, (v, base) in enumerate(
        zip(raw.split((4, 4, 16), -1), self.base.split((4, 4, 16)), strict=True)
      )
    ]
    comb = comb.unflatten(-1, (4, 4)).softmax(-1) + 1e-6
    comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    for _ in range(19):
      comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
      comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    return pre.sigmoid() + 1e-6, 2 * post.sigmoid(), comb


def _collapse(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
  return (pre[..., None] * x.float()).sum(2).to(x.dtype)


def _expand(
  x: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
  return (post[..., None] * y.unsqueeze(2) + comb.transpose(-2, -1) @ x.float()).to(x.dtype)


def _swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
  return F.silu(gate.float().clamp_max(10)) * up.float().clamp(-10, 10)


class _DraftBlock(nn.Module):
  def __init__(self, layer_id: int, embed: nn.Embedding, head: nn.Linear):
    super().__init__()
    self.layer_id = layer_id
    self.embed, self.head = embed, head
    self.attn_mix, self.ffn_mix = _Mix(), _Mix()
    self.attn_norm, self.ffn_norm = _norm(5120), _norm(5120)
    self.wkv, self.kv_norm = _linear(5120, 512), _norm(512)
    self.wq_a, self.q_norm, self.wq_b = _linear(5120, 1280), _norm(1280), _linear(1280, 64 * 512)
    self.sink = nn.Parameter(torch.empty(64, dtype=torch.float32))
    self.wo_a = _linear(4096, 8192)
    self.wo_b = _linear(8192, 5120)
    self.gate = _linear(5120, 128)
    self.bias = nn.Parameter(torch.empty(128, dtype=torch.float32))
    # Gate allocates both biases even though forward_spec uses only the text bias.
    self.bias_vl = nn.Parameter(torch.empty_like(self.bias))
    self.up_gate = nn.Parameter(torch.empty(128, 4608, 5120, dtype=torch.bfloat16))
    self.down = nn.Parameter(torch.empty(128, 5120, 2304, dtype=torch.bfloat16))
    self.shared_in, self.shared_out = _linear(5120, 4608), _linear(2304, 5120)

  def kv(self, x: torch.Tensor, start: int) -> torch.Tensor:
    return _rope(self.kv_norm(self.wkv(x)), start)

  def update_window(
    self, main: torch.Tensor, start: int, windows: torch.Tensor | None
  ) -> torch.Tensor:
    current = self.kv(main, start)
    if windows is not None:
      current = torch.cat((windows[self.layer_id - 40], current), 1)
    return current[:, -128:]

  def _attention(self, x: torch.Tensor, window: torch.Tensor, start: int) -> torch.Tensor:
    q = self.wq_b(self.q_norm(self.wq_a(x))).unflatten(-1, (64, 512))
    q = _rope(q, start)
    # Every draft position can see the complete candidate block and the valid main window.
    kv = torch.cat((window, self.kv(x, start)), dim=1)
    scores = torch.einsum("bshd,btd->bsht", q, kv).float() * 512**-0.5
    sink = self.sink[:, None].expand(*scores.shape[:-1], 1)
    weights = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
    context = torch.einsum("bsht,btd->bshd", weights.to(x.dtype), kv)
    groups = _rope(context, start, inverse=True).reshape(*x.shape[:2], 8, 4096)
    projected = torch.einsum("bsgd,grd->bsgr", groups, self.wo_a.weight.view(8, 1024, 4096))
    return self.wo_b(projected.flatten(2))

  def _moe(self, x: torch.Tensor) -> torch.Tensor:
    flat = x.flatten(0, 1)
    weights, chosen = draft_route(F.linear(flat.float(), self.gate.weight.float()), self.bias)
    # Gather logical matrices on meta. No dense evaluation of all 128 experts.
    pair = torch.einsum("nd,nkhd->nkh", flat, self.up_gate[chosen])
    hidden = _swiglu(*pair.chunk(2, -1)) * weights[..., None]
    selected = torch.einsum("nkh,nkdh->nkd", hidden.to(flat.dtype), self.down[chosen])
    shared = _swiglu(*self.shared_in(flat).chunk(2, -1))
    out = selected.float().sum(1) + self.shared_out(shared.to(flat.dtype))
    return out.to(x.dtype).view_as(x)

  def forward(
    self, x: torch.Tensor, pre: torch.Tensor, window: torch.Tensor, start: int
  ) -> tuple[torch.Tensor, torch.Tensor]:
    next_pre, post, comb = self.attn_mix(x)
    y = self._attention(self.attn_norm(_collapse(x, pre)), window, start)
    x = _expand(x, y, post, comb)
    pre, post, comb = self.ffn_mix(x)
    y = self._moe(self.ffn_norm(_collapse(x, next_pre)))
    return _expand(x, y, post, comb), pre


def _linear(source: int, target: int) -> nn.Linear:
  return nn.Linear(source, target, bias=False, dtype=torch.bfloat16)


def _norm(width: int) -> nn.RMSNorm:
  return nn.RMSNorm(width, eps=1e-20, dtype=torch.bfloat16)


class DSpark(nn.Module):
  """Zero-weight draft path for the pinned Flash release, in logical (unpacked) dtypes."""

  def __init__(self, args: dict):
    super().__init__()
    attention_schedule(args)
    for key, expected in {
      "dspark_target_layer_ids": [37, 38, 39],
      "dspark_n_routed_experts": 128,
      "dspark_n_activated_experts": 3,
      "dspark_markov_rank": 256,
      "dspark_noise_token_id": 128799,
      "window_size": 128,
      "vocab_size": 129280,
      "dim": 5120,
      "moe_inter_dim": 2304,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "hc_eps": 1e-6,
      "norm_eps": 1e-20,
      "n_heads": 64,
      "head_dim": 512,
      "rope_head_dim": 64,
      "rope_theta": 10000,
      "q_lora_rank": 1280,
      "o_lora_rank": 1024,
      "o_groups": 8,
      "n_shared_experts": 1,
      "score_func": "sqrtsoftplus",
      "route_scale": 1.5,
      "swiglu_limit": 10.0,
    }.items():
      if (
        type(args.get(key)) is not type(expected)
        or args[key] != expected
        or (isinstance(expected, list) and any(type(i) is not int for i in args[key]))
      ):
        raise ValueError(f"inference/config.json#/{key}: expected {expected}")
    temp = args.get("gate_temp", 1.0)
    if args.get("norm_topk_prob", True) is not True or type(temp) not in (int, float) or temp != 1:
      raise ValueError("expected normalized DSpark routing at gate_temp=1")
    d, v, k = args["dim"], args["vocab_size"], args["dspark_markov_rank"]
    with torch.device("meta"):
      self.embed = nn.Embedding(v, d, dtype=torch.bfloat16)
      self.head = nn.Linear(d, v, bias=False, dtype=torch.float32)
      self.main_proj, self.main_norm = _linear(3 * d, d), _norm(d)
      self.mtp = nn.ModuleList(
        _DraftBlock(args["n_layers"] + i, self.embed, self.head)
        for i in range(args["n_mtp_layers"])
      )
      self.norm = _norm(d)
      self.markov_embed = nn.Embedding(v, k, dtype=torch.bfloat16)
      self.markov_head = nn.Linear(k, v, bias=False, dtype=torch.float32)
      self.confidence = nn.Linear(d + k, 1, bias=False, dtype=torch.float32)

  def _check_stages(self) -> None:
    if self.embed.weight is self.head.weight:
      raise ValueError("backbone embedding and output head must remain distinct")
    if len(self.mtp) != 3:
      raise ValueError("expected three DSpark stages")
    for i, stage in enumerate(self.mtp):
      if not isinstance(stage, _DraftBlock) or stage.layer_id != 40 + i:
        raise ValueError(f"mtp.{i} must be draft layer {40 + i}")
      # torch.export wraps shared modules in distinct proxies. Check aliases before capture.
      if torch.compiler.is_compiling():
        continue
      for key in ("embed", "head"):
        if getattr(stage, key) is not getattr(self, key):
          raise ValueError(f"mtp.{i}.{key} must share the backbone object")

  def extra_parameters(self) -> int:
    """Reject copied weights even when they have exactly the expected dimensions."""
    self._check_stages()
    return (
      sum(p.numel() for p in self.parameters())
      - self.embed.weight.numel()
      - self.head.weight.numel()
    )

  def ordinary_outputs(
    self, states: torch.Tensor, normalized: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """End of ordinary forward, given the backbone boundaries and normalized final states."""
    return self.head(normalized[:, -1].float()), draft_inputs(states)

  def forward(
    self,
    seed: torch.Tensor,
    main_hidden: torch.Tensor,
    windows: torch.Tensor | None = None,
    *,
    start_pos: int = 0,
  ) -> tuple[torch.Tensor, ...]:
    """Replay forward_spec. Return updated windows, then IDs, logits and confidence on decode."""
    self._check_stages()
    if (
      seed.ndim != 1
      or seed.dtype != torch.long
      or len(seed) < 1
      or main_hidden.dtype != torch.bfloat16
      or main_hidden.ndim != 3
      or main_hidden.shape[0] != len(seed)
      or main_hidden.size(2) != 15360
      or main_hidden.size(1) < 1
    ):
      raise ValueError("expected one seed per batch and [batch, length, 15360] main_hidden")
    if type(start_pos) is not int or start_pos < 0:
      raise ValueError("expected nonnegative draft start_pos")
    if start_pos == 0 and windows is not None:
      raise ValueError("draft prefill cannot consume existing windows")
    if start_pos and (
      windows is None
      or windows.shape != (3, len(seed), min(start_pos, 128), 512)
      or windows.dtype != torch.bfloat16
      or main_hidden.size(1) != 1
    ):
      raise ValueError("expected three valid draft windows only on single-token decode")
    main = self.main_norm(self.main_proj(main_hidden))
    x = self.embed(draft_ids(seed)).unsqueeze(2).repeat(1, 1, 4, 1)
    pre = F.pad(x.new_ones((*x.shape[:2], 1), dtype=torch.float32), (0, 3))
    updated = []
    for i, stage in enumerate(self.mtp):
      if not isinstance(stage, _DraftBlock):
        raise TypeError(f"mtp.{i} is not a draft block")
      window = stage.update_window(main, start_pos, windows)
      updated.append(window)
      if windows is not None:
        x, pre = stage(x, pre, window, start_pos + 1)
    cache = torch.stack(updated)
    if windows is None:
      return (cache,)
    hidden = _collapse(x, pre)
    base = self.head(self.norm(hidden).float())
    ids, logits, features = markov_chain(seed, base, self.markov_embed, self.markov_head)
    confidence = self.confidence(torch.cat((hidden, features), -1).float()).squeeze(-1)
    return cache, ids, logits, confidence
