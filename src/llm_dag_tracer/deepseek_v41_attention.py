"""Zero-weight replay of the V4.1-Flash shared cache, starting at projected tensors."""

import math

import torch
from torch.nn import functional as F

from llm_dag_tracer.deepseek_v41 import attention_schedule


def _rotate_rows(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
  left, right = x[..., -64:].float().unflatten(-1, (32, 2)).unbind(-1)
  c, s = angles.cos(), angles.sin()
  pairs = torch.stack((left * c - right * s, right * c + left * s), -1)
  return torch.cat((x[..., :-64], pairs.flatten(-2).to(x.dtype)), -1)


class _Bank:
  """One Full layer owns both caches and any unfinished compression group."""

  def __init__(
    self,
    batch: int,
    capacity: int,
    ratio: int,
    projection: torch.Tensor,
    norm: torch.Tensor,
    key_norm: torch.Tensor,
  ):
    self.ratio = ratio
    index_width, width = projection.shape
    self.projection, self.norm, self.key_norm = projection, norm, key_norm
    self.main = projection.new_empty(batch, capacity // ratio, width)
    self.keys = self.main.new_empty(batch, capacity // ratio, index_width)
    # YaRN for this pin's compressed layers only. Sliding windows use a different base.
    bands = torch.arange(32, device=projection.device, dtype=torch.float32)
    low, high = (32 * math.log(65536 / (turns * math.tau)) / math.log(160000) for turns in (32, 1))
    ramp = ((bands - math.floor(low)) / (math.ceil(high) - math.floor(low))).clamp(0, 1)
    self.freq = (1 - ramp + ramp / 16) / (160000.0 ** (bands / 32))
    slots = ratio if ratio > 1 else 0
    self.values = self.main.new_empty(batch, slots, width, dtype=torch.float32)
    self.scores = torch.empty_like(self.values)
    self.pending = 0
    self.rows = 0

  def append(self, projected: torch.Tensor, start: int, gate: torch.Tensor | None) -> int:
    if self.rows * self.ratio + self.pending != start:
      raise ValueError("compressor prefix lost cached rows or a partial group")
    latent = projected
    if self.ratio > 1:
      # The gate and value projections have identical FP32 shapes. Carry both.
      if gate is None or gate.shape != projected.shape:
        raise ValueError("missing or invalid compression gate")
      values = torch.cat((self.values[:, : self.pending], projected.float()), dim=1)
      scores = torch.cat((self.scores[:, : self.pending], gate.float()), dim=1)
      groups, self.pending = divmod(values.size(1), self.ratio)
      cut = groups * self.ratio
      self.values[:, : self.pending] = values[:, cut:]
      self.scores[:, : self.pending] = scores[:, cut:]
      shape = (groups, self.ratio)
      weights = scores[:, :cut].unflatten(1, shape).softmax(dim=2)
      latent = (values[:, :cut].unflatten(1, shape) * weights).sum(dim=2)

    # The indexer projects the latent before the main cache applies RoPE.
    count = latent.size(1)
    end = self.rows + count
    if count:

      def normalize(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        x = x.to(self.main.dtype).float()
        return (scale * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-20))).to(
          self.main.dtype
        )

      latent = normalize(latent, self.norm)
      keys = normalize(F.linear(latent, self.projection), self.key_norm)
      # Each group takes its first token's position, including across a decode boundary.
      positions = torch.arange(self.rows, end, device=latent.device) * self.ratio
      angles = torch.outer(positions.float(), self.freq)
      self.keys[:, self.rows : end] = _rotate_rows(keys, angles)
      self.main[:, self.rows : end] = _rotate_rows(latent, angles)
    self.rows = end
    return count


def _index(
  args: dict,
  keys: torch.Tensor,
  queries: int,
  visible: torch.Tensor,
  offset: int,
  layer: int,
  candidates: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
  batch, rows, width = keys.shape
  if not rows:
    return keys.new_empty(batch, queries, 0, dtype=torch.int32), None
  heads = args["index_n_heads"]
  q = keys.new_empty(batch, queries, heads, width)
  weights = keys.new_empty(batch, queries, heads)
  scores = (torch.einsum("bshd,btd->bsht", q, keys).relu() * weights.unsqueeze(-1)).sum(2)
  return _select_positions(args, scores, visible, offset, layer, candidates)


def _select_positions(
  args: dict,
  scores: torch.Tensor,
  visible: torch.Tensor,
  offset: int,
  layer: int,
  candidates: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
  rows = scores.size(-1)
  scores = scores.masked_fill(torch.arange(rows, device=scores.device) >= visible, -torch.inf)
  source = args["candidate_source_layer"]
  if layer <= source and candidates is not None:
    raise ValueError(f"layer {layer} unexpectedly reads candidates")
  if layer == source:
    size = args["candidate_block_size"]
    blocks = F.pad(scores, (0, -rows % size), value=-torch.inf).unflatten(-1, (-1, size)).amax(-1)
    # Pin the most recent block even when only one position is visible.
    latest = (visible - 1) // size
    blocks = blocks.masked_fill(
      torch.arange(blocks.size(-1), device=scores.device) == latest, torch.inf
    )
    chosen = blocks.topk(min(blocks.size(-1), args["candidate_topk_blocks"]), dim=-1)
    keep = torch.zeros_like(blocks, dtype=torch.bool).scatter_(
      -1, chosen.indices, chosen.values > -torch.inf
    )
    candidates = keep.repeat_interleave(size, dim=-1)[..., :rows]
  elif layer > source:
    if candidates is None or candidates.dtype != torch.bool or candidates.shape != scores.shape:
      raise ValueError(f"layer {layer} requires a boolean candidate mask of shape {scores.shape}")
    scores = scores.masked_fill(~candidates, -torch.inf)
  positions = scores.topk(min(rows, args["index_topk"]), dim=-1).indices.sort(dim=-1).values
  # Ties at -inf can give topk an arbitrary excluded row when too few entries survive.
  reachable = scores.gather(-1, positions) > -torch.inf
  return torch.where(reachable, positions + offset, -1).int(), candidates


def _window_indices(win: int, start: int, queries: int, device: torch.device) -> torch.Tensor:
  if start:
    slots = (torch.arange(win, device=device) + start + 1) % win
    return torch.where(slots <= start, slots, -1).int().unsqueeze(0)
  last = torch.arange(queries, device=device).unsqueeze(-1)
  slots = (last + 1 - win).clamp_min(0) + torch.arange(min(win, queries), device=device)
  return torch.where(slots <= last, slots, -1).int()


def _step(
  args: dict,
  layers: list[dict],
  windows: torch.Tensor,
  banks: dict[int, _Bank],
  start: int,
  queries: int,
  row_bytes: int,
) -> dict:
  _, batch, win, width = windows.shape
  end = start + queries
  slot = (end - 1) % win
  window = _window_indices(win, start, queries, windows.device).expand(batch, -1, -1)
  lengths = torch.arange(start + 1, end + 1, device=windows.device).unsqueeze(-1)
  kv_owner = index_owner = candidate_owner = None
  bank = positions = candidates = None
  rows = []
  for i, layer in enumerate(layers):
    local = windows.new_empty(batch, queries, width)
    if start:
      windows[i, :, slot] = local.squeeze(1)
      local = windows[i]
    elif queries <= win:
      windows[i, :, :queries] = local
    else:
      windows[i] = local[:, -win:].roll(end % win, dims=1)

    indices = window
    written = packed = pending = 0
    mask = None
    if i in banks:
      bank = banks[i]
      kv_owner = i
      dtype = torch.float32 if bank.ratio > 1 else windows.dtype
      projected = windows.new_empty(batch, queries, width, dtype=dtype)
      written = bank.append(
        projected, start, torch.empty_like(projected) if bank.ratio > 1 else None
      )
      packed = batch * bank.rows * row_bytes
      pending = bank.pending
    if bank is not None:
      if i in args["index_source_layers"]:
        index_owner = i
        positions, candidates = _index(
          args,
          bank.keys[:, : bank.rows],
          queries,
          lengths // bank.ratio,
          local.size(1),
          i,
          candidates,
        )
        if i == args["candidate_source_layer"]:
          candidate_owner = i
        mask = candidates
      if positions is None:
        raise ValueError(f"layer {i} reads missing Top-K positions")
      local = torch.cat((local, bank.main[:, : bank.rows]), dim=1)
      indices = torch.cat((indices, positions), dim=-1)
    source = candidate_owner if mask is not None else None
    actual = kv_owner, index_owner, source
    if actual != (layer["kv_source"], layer["index_source"], layer["candidate_source"]):
      raise ValueError(f"layer {i} reads unexpected cache sources {actual}")
    rows.append(
      {
        "layer": i,
        "kv_source": kv_owner,
        "index_source": index_owner,
        "candidate_source": source,
        "global_rows": bank.rows if bank is not None else 0,
        "written_rows": written,
        "pending": pending,
        "packed_global_bytes": packed,
        "window_slot": slot,
        "kv_shape": list(local.shape),
        "indices_shape": list(indices.shape),
        "candidate_shape": list(mask.shape) if mask is not None else None,
      }
    )
  return {
    "layers": rows,
    "packed_global_bytes": sum(row["packed_global_bytes"] for row in rows),
    "partial_bytes": sum(
      b.values[:, : b.pending].nbytes + b.scores[:, : b.pending].nbytes for b in banks.values()
    ),
  }


def replay_attention(args: dict, *, prefix_length: int, capacity: int, batch_size: int = 1) -> dict:
  """Replay cache writes and sparse input shapes for prefill plus one ordinary decode token.

  Uses flat inference arguments. Capacity is per sequence, with all batch slots
  occupied. Only compare_configs checks provenance of the original files.
  """
  if (
    any(type(n) is not int or n <= 0 for n in (prefix_length, capacity, batch_size))
    or prefix_length >= capacity
  ):
    raise ValueError("expected positive batch_size and 0 < prefix_length < capacity")
  schedule = attention_schedule(args)
  for key, value in (
    ("window_size", 128),
    ("head_dim", 512),
    ("rope_head_dim", 64),
    ("original_seq_len", 65536),
    ("compress_rope_theta", 160000),
    ("rope_factor", 16),
    ("beta_fast", 32),
    ("beta_slow", 1),
    ("norm_eps", 1e-20),
    ("index_head_dim", 128),
    ("index_n_heads", 32),
    ("index_topk", 512),
    ("candidate_topk_blocks", 2048),
    ("candidate_block_size", 8),
  ):
    if type(args.get(key)) is not type(value) or args[key] != value:
      raise ValueError(f"inference/config.json#/{key}: expected {value}")
  width, index_width = args["head_dim"], args["index_head_dim"]
  layers = schedule["layers"][: args["n_layers"]]
  windows = torch.empty(
    len(schedule["layers"]),
    batch_size,
    args["window_size"],
    width,
    dtype=torch.bfloat16,
    device="meta",
  )
  banks = {
    i: _Bank(
      batch_size,
      capacity,
      args["compress_ratios"][i],
      windows.new_empty(index_width, width),
      windows.new_empty(width),
      windows.new_empty(index_width),
    )
    for i in args["kv_source_layers"]
  }
  # FP4 pairs plus one one-byte scale per 16 main or 32 index elements.
  main_bytes = width // 2 + width // 16
  index_bytes = index_width // 2 + index_width // 32
  row_bytes = main_bytes + index_bytes
  rate = sum(row_bytes // b.ratio for b in banks.values())
  prefill = _step(args, layers, windows, banks, 0, prefix_length, row_bytes)
  decode = _step(args, layers, windows, banks, prefix_length, 1, row_bytes)
  return {
    "prefix_length": prefix_length,
    "capacity": capacity,
    "batch_size": batch_size,
    "packed": {
      "main_row_bytes": main_bytes,
      "index_row_bytes": index_bytes,
      "bytes_per_token": rate,
      "published_bytes_per_token": 890,
      "difference": rate - 890,
    },
    "allocated_bytes": {
      "backbone_windows": windows[: len(layers)].nbytes,
      "draft_windows": windows[len(layers) :].nbytes,
      "main": sum(b.main.nbytes for b in banks.values()),
      "index": sum(b.keys.nbytes for b in banks.values()),
      "compressor": sum(b.values.nbytes + b.scores.nbytes for b in banks.values()),
    },
    "prefill": prefill,
    "decode": decode,
  }
