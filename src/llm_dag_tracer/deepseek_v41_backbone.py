"""V4.1-Flash logical text inventory and isolated routing and history checks."""

import hashlib
import struct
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


def _engram_layout(args: dict) -> list[list[int]]:
  for key, expected in (
    ("engram_head_dim", 256),
    ("engram_n_heads", 8),
    ("engram_max_ngram_size", 4),
    ("engram_vocab_size", 16000000),
    ("engram_compressed_vocab_size", 99092),
    ("engram_pad_id", 2),
  ):
    if type(args.get(key)) is not int or args[key] != expected:
      raise ValueError(f"inference/config.json#/{key}: expected {expected}")
  # Bucket sizes advance across layers, but offsets restart at each table.
  candidate = args["engram_vocab_size"]
  columns = (args["engram_max_ngram_size"] - 1) * args["engram_n_heads"]
  sizes = []
  for _ in range(2):
    layer = []
    for _ in range(columns):
      while any(candidate % n == 0 for n in range(2, isqrt(candidate) + 1)):
        candidate += 1
      layer.append(candidate)
      candidate += 1
    sizes.append(layer)
  for key, values in (
    ("engram_layer_ids", [1, 14]),
    ("engram_num_embeddings", list(map(sum, sizes))),
  ):
    if args.get(key) != values or any(type(n) is not int for n in args[key]):
      raise ValueError(f"inference/config.json#/{key}: expected {values}")
  return sizes


def _compressed_ids(tokenizer) -> list[int]:
  from tokenizers import Regex
  from tokenizers import normalizers as n

  # Preserve a whitespace-only key. An incomplete byte token must keep its
  # original spelling instead of collapsing into the replacement character.
  normalizer = n.Sequence(
    [
      n.NFKC(),
      n.NFD(),
      n.StripAccents(),
      n.Lowercase(),
      n.Replace(Regex(r"[ \t\r\n]+"), " "),
      n.Replace(Regex("^ $"), "\ue000"),
      n.Strip(),
      n.Replace("\ue000", " "),
    ]
  )
  keys: dict[str, int] = {}
  ids = []
  for i in range(tokenizer.get_vocab_size(with_added_tokens=True)):
    text = tokenizer.decode([i], skip_special_tokens=False)
    key = tokenizer.id_to_token(i) if "\ufffd" in text else normalizer.normalize_str(text) or text
    ids.append(keys.setdefault(key, len(keys)))
  return ids


def engram_token_map(args: dict, tokenizer_json: bytes) -> torch.Tensor:
  """Rebuild the pinned Flash raw-to-compressed lookup, including added IDs."""
  from tokenizers import Tokenizer

  _engram_layout(args)
  digest = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
  if hashlib.sha256(tokenizer_json).hexdigest() != digest:
    raise ValueError("tokenizer.json differs from the pinned DeepSeek-V4.1-Flash release")
  ids = _compressed_ids(Tokenizer.from_buffer(tokenizer_json))
  if len(ids) != args.get("vocab_size") or len(set(ids)) != args["engram_compressed_vocab_size"]:
    raise ValueError("Engram tokenizer vocabulary size mismatch")
  # Cardinality alone cannot detect exchanging two same-frequency IDs.
  ordered = struct.pack(f"<{len(ids)}I", *ids)
  if (
    hashlib.sha256(ordered).hexdigest()
    != "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481"
  ):
    raise ValueError("Engram compressed ID order mismatch")
  return torch.tensor(ids, dtype=torch.long, device="cpu")


def engram_addresses(
  args: dict, compressed_ids: torch.Tensor, image_mask: torch.Tensor, *, compressed_pad_id: int
) -> torch.Tensor:
  """CPU row addresses [batch, sequence, layer, column] before the image contribution mask.

  Supply the mapped pad ID and up to three preceding positions on decode.
  No tokenizer, embedding lookup or learned weights are involved.
  """
  sizes = _engram_layout(args)
  vocab = args["engram_compressed_vocab_size"]
  if type(compressed_pad_id) is not int or not 0 <= compressed_pad_id < vocab:
    raise ValueError("expected a mapped compressed pad ID")
  if (
    compressed_ids.device.type != "cpu"
    or image_mask.device.type != "cpu"
    or compressed_ids.dtype != torch.int64
    or not compressed_ids.numel()
    or ((compressed_ids < 0) | (compressed_ids >= vocab)).any()
  ):
    raise ValueError("expected nonempty CPU int64 compressed IDs within the vocabulary")
  history = engram_history(compressed_ids, image_mask, pad_id=compressed_pad_id)
  # Pinned PCG64 draws for layers 1 and 14, checked against the port's seed rule.
  factors = compressed_ids.new_tensor(
    [
      [76632096046245, 4839876093313, 35959672319349, 73987337458391],
      [67716810739261, 51510806800915, 30921347202721, 82619226485591],
    ]
  )
  products = history.unsqueeze(2) * factors
  unigram, second, third, fourth = products.unbind(-1)
  pair = unigram ^ second
  triple = pair ^ third
  keys = torch.stack((pair, triple, triple ^ fourth), -1)
  primes = compressed_ids.new_tensor(sizes)
  offsets = primes.cumsum(-1) - primes
  return keys.repeat_interleave(args["engram_n_heads"], -1) % primes + offsets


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
    ("dtype", "fp8"),
    ("expert_dtype", "fp4"),
  ):
    if type(args.get(key)) is not type(expected) or args[key] != expected:
      raise ValueError(f"inference/config.json#/{key}: expected {expected}")
  buckets = _engram_layout(args)
  columns = len(buckets[0])
  tables = dict(zip(args["engram_layer_ids"], map(sum, buckets), strict=True))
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
