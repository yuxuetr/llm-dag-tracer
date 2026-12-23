"""Compare the pinned V4.1-Flash archive with the three independent logical budgets."""

from collections import Counter
from importlib.resources import files
from math import prod
from pathlib import Path

from llm_dag_tracer.deepseek_v41 import _REPO, _REVISION
from llm_dag_tracer.deepseek_v41_backbone import backbone_inventory
from llm_dag_tracer.deepseek_v41_dspark import DSpark
from llm_dag_tracer.deepseek_v41_vision import VisionPrefill
from llm_dag_tracer.repo_probe import _RawSafetensorsData, read_indexed_safetensors
from llm_dag_tracer.schema import _DTYPE_BYTES, read_json_unique

_INDEX = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8"


def _projections(args: dict, tower: VisionPrefill):
  """Yield the expected on-disk shapes before the authors' model-parallel conversion."""

  def tensor(name: str, *shape: int, dtype: str = "bfloat16"):
    return name, shape, dtype

  def quant(name: str, rows: int, cols: int, *, fp4: bool = False, table: bool = False):
    yield tensor(
      name + ".weight", rows, cols // 2 if fp4 else cols, dtype="int8" if fp4 else "float8_e4m3fn"
    )
    yield tensor(
      name + ".scale", rows if fp4 or table else rows // 32, cols // 32, dtype="float8_e8m0fnu"
    )

  # Stored norms and heads are BF16 even where the runtime promotes to FP32.
  for name, p in tower.named_parameters():
    if name.startswith("aligner."):
      name = name.replace("aligner.0.", "aligner.w1.").replace("aligner.2.", "aligner.w2.")
    elif not name.startswith("image_"):
      name = "vision." + name.replace("patch_embed.", "patch_embed.proj.")
      for key in ("wqkv", "wo", "w1", "w2"):
        group = "attn" if key in ("wqkv", "wo") else "mlp"
        name = name.replace(f".{key}.", f".{group}.{key}.")
    yield tensor(name, *p.shape)

  d, v, h = args["dim"], args["vocab_size"], args["moe_inter_dim"]
  heads, width, rank = args["n_heads"], args["head_dim"], args["q_lora_rank"]
  groups, out = args["o_groups"], args["o_lora_rank"] * args["o_groups"]
  streams = args["hc_mult"]
  mix = streams * (streams + 2)
  tables = dict(zip(args["engram_layer_ids"], args["engram_num_embeddings"], strict=True))
  yield tensor("embed.weight", v, d)
  yield tensor("head.weight", v, d)
  yield tensor("norm.weight", d)
  depth = args["n_layers"]
  for i in range(depth + args["n_mtp_layers"]):
    block = f"layers.{i}." if i < depth else f"mtp.{i - depth}."
    for side in ("attn", "ffn"):
      yield tensor(block + side + "_norm.weight", d)
      yield tensor(block + f"hc_{side}_fn", mix, streams * d, dtype="float32")
      yield tensor(block + f"hc_{side}_base", mix, dtype="float32")
      yield tensor(block + f"hc_{side}_scale", 3, dtype="float32")
    a = block + "attn."
    yield tensor(a + "attn_sink", heads, dtype="float32")
    yield tensor(a + "q_norm.weight", rank)
    yield tensor(a + "kv_norm.weight", width)
    yield from quant(a + "wq_a", rank, d)
    yield from quant(a + "wq_b", heads * width, rank)
    yield from quant(a + "wkv", width, d)
    yield from quant(a + "wo_a", out, heads * width // groups)
    yield from quant(a + "wo_b", d, out)
    k = args["index_head_dim"]
    if i in args["kv_source_layers"]:
      yield tensor(a + "compressor.wkv.weight", width, d)
      if args["compress_ratios"][i] > 1:
        yield tensor(a + "compressor.wgate.weight", width, d)
      yield tensor(a + "compressor.norm.weight", width)
      yield tensor(a + "indexer.wk.weight", k, width)
      yield tensor(a + "indexer.k_norm.weight", k)
    if i in args["index_source_layers"]:
      yield from quant(a + "indexer.wq_b", args["index_n_heads"] * k, rank)
      yield tensor(a + "indexer.weights_proj.weight", args["index_n_heads"], d)
    if i in tables:
      e = block + "engram."
      lookup = args["engram_head_dim"]
      yield from quant(e + "embed", tables[i], lookup, table=True)
      yield from quant(
        e + "wkv",
        (streams + 1) * d,
        (args["engram_max_ngram_size"] - 1) * args["engram_n_heads"] * lookup,
      )
      yield tensor(e + "k_weight", streams, d)
      yield tensor(e + "q_weight", streams, d)

    f = block + "ffn."
    experts = args["n_routed_experts" if i < depth else "dspark_n_routed_experts"]
    yield tensor(f + "gate.weight", experts, d)
    yield tensor(f + "gate.bias", experts, dtype="float32")
    yield tensor(f + "gate.bias_vl", experts, dtype="float32")
    for name, rows, cols in (("w1", h, d), ("w2", d, h), ("w3", h, d)):
      yield from quant(f + "shared_experts." + name, rows, cols)
      for j in range(experts):
        yield from quant(f + f"experts.{j}." + name, rows, cols, fp4=True)

  # Stage embeddings and output heads alias the backbone. Only the final
  # Markov head owns an additional vocabulary pair.
  yield from quant("mtp.0.main_proj", d, len(args["dspark_target_layer_ids"]) * d)
  yield tensor("mtp.0.main_norm.weight", d)
  last = f"mtp.{args['n_mtp_layers'] - 1}."
  markov = args["dspark_markov_rank"]
  yield tensor(last + "norm.weight", d)
  yield tensor(last + "markov_head.embed.weight", v, markov)
  yield tensor(last + "markov_head.head.weight", v, markov)
  yield tensor(last + "confidence_head.proj.weight", 1, d + markov)


def _reconcile(data: _RawSafetensorsData, args: dict) -> dict:
  tower = VisionPrefill(args, [args["image_token_id"]], [(560, 574)])
  budgets = {
    "text": backbone_inventory(args)["unique"],
    "vision": sum(p.numel() for p in tower.parameters()),
    "draft": DSpark(args).extra_parameters(),
  }
  remaining = set(data.weight_map)
  counts = Counter()
  scales = packed = 0

  for key, shape, dtype in _projections(args, tower):
    if key not in remaining:
      raise ValueError(f"missing or repeated projection: {key}")
    remaining.remove(key)
    hdr = data.tensors.get(key)
    if hdr is None:
      if data.weight_map[key] in data.parsed_shard_names:
        raise ValueError(f"missing tensor: {key}")
      continue
    size = prod(shape) * int(_DTYPE_BYTES[dtype])
    if hdr.dtype != dtype or tuple(hdr.shape) != shape or hdr.nbytes != size:
      raise ValueError(
        f"{hdr.shard}/{key}: expected {dtype} {shape} {size} bytes, "
        f"observed {hdr.dtype} {hdr.shape} {hdr.nbytes} bytes"
      )
    if hdr.dtype == "float8_e8m0fnu":
      scales += hdr.nbytes
      continue
    scope = "text"
    if key.startswith("mtp."):
      scope = "draft"
    elif key.startswith(("vision.", "aligner.", "image_")):
      scope = "vision"
    elements = prod(hdr.shape)
    if hdr.dtype == "int8":
      # Only routed expert matrices use the two-nibble encoding in this release.
      elements *= 2
      packed += elements
    counts[scope] += elements

  if remaining:
    raise ValueError(f"unexpected indexed tensor: {min(remaining)}")

  size = sum(t.nbytes for t in data.tensors.values())
  full = data.all_shards_parsed
  if full and counts != budgets:
    raise ValueError(f"logical parameter mismatch: {dict(counts)} vs {budgets}")
  if full and size != data.index_total_size:
    raise ValueError(f"index total_size mismatch: {size} vs {data.index_total_size}")
  return {
    "observed_bytes": size,
    "storage_bytes": size if full else None,
    "scale_bytes": scales if full else None,
    "fp4_elements": packed if full else None,
    "components": dict(counts) if full else None,
    "unique_params": sum(counts.values()) if full else None,
  }


def check_checkpoint(index: Path, args: dict, *, revision: str, model_parallel: int = 1) -> dict:
  """Check local release headers. Pass ModelArgs from an already matched config pair."""
  if revision != _REVISION:
    raise ValueError("wrong V4.1 checkpoint revision")
  if type(model_parallel) is not int or model_parallel <= 0 or 32 % model_parallel:
    raise ValueError("model_parallel must divide the 32 index heads")
  pins = read_json_unique((files("llm_dag_tracer") / "deepseek_v41_headers.json").read_bytes())
  data = read_indexed_safetensors(
    index, index_sha256=_INDEX, shard_digests=pins, allow_partial=True
  )
  report = _reconcile(data, args)
  missing = sorted(pins.keys() - data.parsed_shard_names)
  padding = [(-n) % model_parallel for n in args["engram_num_embeddings"]]
  width = args["engram_head_dim"]
  return {
    **report,
    "repo": _REPO,
    "revision": revision,
    "index_sha256": _INDEX,
    "index_total_size": data.index_total_size,
    "status": "match" if not missing else "partial" if data.parsed_shards else "unknown",
    "coverage": "complete" if not missing else "sampled" if data.parsed_shards else "index_only",
    "expected_shards": data.num_shards,
    "shards": data.parsed_shards,
    "missing_shards": missing,
    "indexed_tensors": len(data.weight_map),
    "observed_tensors": len(data.tensors),
    "model_parallel": model_parallel,
    "engram_padding_rows": padding,
    "engram_padding_bytes": sum(padding) * (width + width // 32),
  }
