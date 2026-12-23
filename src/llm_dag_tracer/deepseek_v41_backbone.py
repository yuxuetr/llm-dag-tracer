"""V4.1-Flash logical text inventory and isolated routing and history checks."""

from collections import Counter
from math import isqrt

import torch
from torch.nn import functional as F

from llm_dag_tracer.deepseek_v41 import attention_schedule


def route_experts(
  logits: torch.Tensor, text_bias: torch.Tensor, image_bias: torch.Tensor, image_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Apply the released backbone Gate after its projection, with one mask value per token."""
  if (
    logits.shape[-1:] != (384,)
    or image_mask.shape != logits.shape[:-1]
    or image_mask.dtype != torch.bool
    or text_bias.shape != (384,)
    or image_bias.shape != (384,)
  ):
    raise ValueError("expected 384 expert scores, two bias vectors and a boolean token mask")
  scores = F.softplus(logits.float()).sqrt()
  correction = torch.where(image_mask.unsqueeze(-1), image_bias, text_bias)
  selected = (scores + correction).topk(6, dim=-1).indices
  weights = scores.gather(-1, selected)
  return weights / (weights.sum(-1, keepdim=True) + 1e-20) * 1.5, selected


def engram_history(
  compressed_ids: torch.Tensor, image_mask: torch.Tensor, *, pad_id: int
) -> torch.Tensor:
  """Return current-to-oldest compressed IDs before hashing. Include up to three past tokens on decode."""
  if (
    compressed_ids.ndim != 2
    or compressed_ids.shape != image_mask.shape
    or image_mask.dtype != torch.bool
  ):
    raise ValueError("expected matching [batch, sequence] IDs and boolean image mask")
  ids = F.pad(compressed_ids, (3, 0), value=pad_id).unfold(1, 4, 1).flip(-1)
  images = F.pad(image_mask, (3, 0)).unfold(1, 4, 1).flip(-1)
  # One image blocks both its own slot and every older token in this n-gram.
  return ids.masked_fill(images.cumsum(-1) > 0, pad_id)


def _table_rows(first: int, columns: int) -> list[int]:
  # EngramLayout reserves successive distinct primes across both layers.
  candidate = first
  rows = []
  for _ in range(2):
    total = 0
    for _ in range(columns):
      while any(candidate % n == 0 for n in range(2, isqrt(candidate) + 1)):
        candidate += 1
      total += candidate
      candidate += 1
    rows.append(total)
  return rows


def backbone_inventory(args: dict) -> dict:
  """Count logical elements and single-rank runtime weight bytes for the reviewed Flash shape.

  The activity figures are structural text-token budgets. They assume populated
  caches and count each eligible projection once, independently of launch frequency.
  """
  schedule = attention_schedule(args)
  # These two fields are omitted in the release JSON. Gate uses the
  # defaults from ModelArgs, which route_experts reproduces above.
  if args.get("norm_topk_prob", True) is not True:
    raise ValueError("inference/config.json#/norm_topk_prob: expected true")
  temperature = args.get("gate_temp", 1.0)
  if type(temperature) not in (int, float) or temperature != 1:
    raise ValueError("inference/config.json#/gate_temp: expected 1.0")
  for key, expected in (
    ("dim", 5120),
    ("vocab_size", 129280),
    ("n_heads", 64),
    ("head_dim", 512),
    ("q_lora_rank", 1280),
    ("o_groups", 8),
    ("o_lora_rank", 1024),
    ("index_head_dim", 128),
    ("index_n_heads", 32),
    ("moe_inter_dim", 2304),
    ("n_routed_experts", 384),
    ("n_activated_experts", 6),
    ("n_shared_experts", 1),
    ("score_func", "sqrtsoftplus"),
    ("route_scale", 1.5),
    ("hc_mult", 4),
    ("hc_sinkhorn_iters", 20),
    ("engram_head_dim", 256),
    ("engram_n_heads", 8),
    ("engram_max_ngram_size", 4),
    ("engram_vocab_size", 16000000),
    ("dtype", "fp8"),
    ("expert_dtype", "fp4"),
  ):
    if type(args.get(key)) is not type(expected) or args[key] != expected:
      raise ValueError(f"inference/config.json#/{key}: expected {expected}")
  columns = (args["engram_max_ngram_size"] - 1) * args["engram_n_heads"]
  table_rows = _table_rows(args["engram_vocab_size"], columns)
  for key, values in (("engram_layer_ids", [1, 14]), ("engram_num_embeddings", table_rows)):
    if args.get(key) != values or any(type(n) is not int for n in args[key]):
      raise ValueError(f"inference/config.json#/{key}: expected {values}")
  tables = dict(zip(args["engram_layer_ids"], table_rows, strict=True))
  storage = Counter()
  d, vocab, streams = args["dim"], args["vocab_size"], args["hc_mult"]
  heads, width, rank = args["n_heads"], args["head_dim"], args["q_lora_rank"]
  groups, out = args["o_groups"], args["o_lora_rank"]
  index_heads, key_dim = args["index_n_heads"], args["index_head_dim"]
  experts, hidden = args["n_routed_experts"], args["moe_inter_dim"]
  lookup = args["engram_head_dim"]

  def weight(kind: str, *shape: int) -> int:
    # Use the unpacked matrix for element counts. Scales are storage metadata.
    dtype = torch.float32 if kind == "fp32" else torch.bfloat16
    matrix = torch.empty(shape, device="meta", dtype=dtype)
    count = matrix.numel()
    if kind == "fp4":
      storage[kind] += count // 2
      storage["fp4_scales"] += count // 32
    elif kind == "fp8":
      storage[kind] += count
      storage["fp8_scales"] += ((shape[0] + 31) // 32) * ((shape[1] + 31) // 32)
    elif kind == "tables":
      storage[kind] += count
      storage["table_scales"] += count // 32
    else:
      storage[kind] += matrix.nbytes
    return count

  embedding = weight("bf16", vocab, d)
  head = weight("fp32", vocab, d)
  norm = weight("bf16", d)
  layers = []
  transfer = 0
  for i, layer in enumerate(schedule["layers"][: args["n_layers"]]):
    attention = (
      weight("fp32", heads)
      + weight("fp8", rank, d)
      + weight("bf16", rank)
      + weight("fp8", heads * width, rank)
      + weight("fp8", width, d)
      + weight("bf16", width)
      + weight("bf16", groups * out, heads * width // groups)
      + weight("fp8", d, groups * out)
    )
    if layer["kv_source"] == i:
      pooled = layer["ratio"] > 1
      bank = weight("bf16", width) + weight("fp32" if pooled else "bf16", width, d)
      if pooled:
        bank += weight("fp32", width, d)
      bank += weight("bf16", key_dim, width) + weight("bf16", key_dim)
      if layer["component"] == "decoder":
        transfer = bank
      attention += bank
    if layer["index_source"] == i:
      attention += weight("fp8", index_heads * key_dim, rank) + weight("bf16", index_heads, d)

    mix = streams * (streams + 2)
    mhc = sum(
      weight("fp32", mix, streams * d) + weight("fp32", mix) + weight("fp32", 3) for _ in range(2)
    )
    norms = weight("bf16", d) + weight("bf16", d)
    gate = weight("bf16", experts, d) + weight("fp32", experts) + weight("fp32", experts)
    routed = sum(weight("fp4", experts, n, m) for n, m in ((hidden, d), (d, hidden), (hidden, d)))
    shared = weight("fp8", hidden, d) + weight("fp8", d, hidden) + weight("fp8", hidden, d)
    table = engram = 0
    if i in tables:
      table = weight("tables", tables[i], lookup)
      engram = (
        weight("fp8", (streams + 1) * d, columns * lookup)
        + weight("bf16", streams, d)
        + weight("bf16", streams, d)
      )

    common = attention + mhc + norms + gate + shared + engram
    # A text token uses one correction vector and one row per Engram column.
    active = common - experts + routed // experts * args["n_activated_experts"]
    if table:
      active += columns * lookup
    layers.append(
      {
        "layer": i,
        "component": layer["component"],
        "attention": attention,
        "mhc": mhc,
        "gate": gate,
        "norms": norms,
        "routed": routed,
        "shared": shared,
        "table": table,
        "engram_projection_and_norms": engram,
        "unique": common + routed + table,
        "active": active,
      }
    )

  unique = embedding + head + norm + sum(row["unique"] for row in layers)
  table_total = sum(row["table"] for row in layers)
  encoder = sum(row["active"] for row in layers if row["component"] == "encoder")
  ordinary = d + sum(row["active"] for row in layers) + norm
  return {
    "layers": layers,
    "unique": unique,
    "without_tables": unique - table_total,
    "engram_tables": table_total,
    "storage_bytes": dict(storage),
    "active": {
      "ced_bulk_prefill": d + encoder + transfer,
      "reference_prefill_nonfinal": ordinary,
      "reference_prefill_final": ordinary + head,
      "decode": ordinary + head,
    },
  }
