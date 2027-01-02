"""Query offline verification cells. Run from the repository with PYTHONPATH=tests:src."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from evidence_drift import matrix_delta
from generative_cohort import PUBLIC_REQUESTS, RWKV_BATCHES

from llm_dag_tracer.schema import _DTYPE_BYTES, ParamBreakdown, read_json_unique
from llm_dag_tracer.verify import _CACHE_BYTES, _DECLARATIONS, _same_value


def canonical(value):
  return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def nonblank(value):
  return isinstance(value, str) and bool(value.strip())


def measured(check):
  return (
    nonblank(check.get("source"))
    and check.get("expected") is not None
    and check.get("observed") is not None
  )


def backed_match(row: dict, check: dict) -> bool:
  if not (
    isinstance(check, dict)
    and check.get("status") == "match"
    and check.get("reason") == "exact"
    and measured(check)
    and nonblank(check.get("pointer"))
    and nonblank(row.get("unit"))
    and _same_value(check["expected"], check["observed"], row["unit"])
  ):
    return False
  if (
    row["group"] == "trace"
    and row["field"] in row["profile"]
    and not _same_value(row["profile"][row["field"]], check["observed"], row["unit"])
  ):
    return False
  # Direct observations store field and unit only on the enclosing cell.
  if not check.keys() & {"field", "unit", "evidence"}:
    return row["group"] in ("control", "paths", "runtime") or (
      row["group"] == "architecture"
      and row["field"] == "rope_scaling"
      and row.get("scope") == "effective"
    )
  proof = check.get("evidence")
  if (
    check.get("field") != row["field"]
    or check.get("unit") != row["unit"]
    or not isinstance(proof, dict)
  ):
    return False
  if row["group"] == "checkpoint":
    return (
      isinstance(proof.get("header_sha256"), str)
      and re.fullmatch("[0-9a-f]{64}", proof["header_sha256"]) is not None
      and type(proof.get("shards")) is int
      and proof["shards"] > 0
    )
  sources = proof.get("sources")
  return (
    proof.get("state") == "known"
    and isinstance(sources, list)
    and bool(sources)
    and all(
      isinstance(s, dict) and nonblank(s.get("kind")) and nonblank(s.get("locator"))
      for s in sources
    )
  )


def storage_widths(inventory: dict) -> tuple[int | None, list[str]]:
  """Recompute every dtype subtotal before combining mixed-width storage."""
  rows = inventory.get("dtype_breakdown")
  if not isinstance(rows, list) or not rows:
    return None, []
  sizes = {}
  invalid = []
  for entry in rows:
    if not isinstance(entry, dict):
      return None, []
    dtype, count, size = (entry.get(k) for k in ("dtype", "param_count", "bytes"))
    if (
      not isinstance(dtype, str)
      or dtype not in _DTYPE_BYTES
      or dtype in sizes
      or type(count) is not int
      or count < 0
      or type(size) is not int
    ):
      return None, []
    sizes[dtype], remainder = divmod(count * int(_DTYPE_BYTES[dtype] * 8), 8)
    if remainder or sizes[dtype] != size:
      invalid.append(dtype)
  return sum(sizes.values()), sorted(invalid)


def backed_checkpoint(case: dict, row: dict) -> bool:
  """Recheck the selected field against the archive, including on filtered reads."""
  archive = case.get("archive")
  if not isinstance(archive, dict) or len(row["comparisons"]) != 1:
    return False
  inventory = archive.get("inventory")
  if not isinstance(inventory, dict):
    return False
  check = row["comparisons"][0]
  proof = check["evidence"]
  indexed = "index_sha256" in archive
  index = archive.get("index")
  shards = inventory.get("shards", None if indexed else 1)
  if (
    row["component"] != "text"
    or row["profile"] != {"source": "archive"}
    or check["pointer"] != "/archive/inventory"
    or proof["header_sha256"] != inventory.get("header_sha256")
    or not _same_value(proof["shards"], shards, "")
  ):
    return False
  if indexed:
    if (
      not isinstance(index, dict)
      or not _same_value(index.get("shards"), shards, "")
      or not isinstance(archive["index_sha256"], str)
      or not re.fullmatch("[0-9a-f]{64}", archive["index_sha256"])
    ):
      return False
  elif index is not None or shards != 1:
    return False

  field, observed = row["field"], check["observed"]
  if field == "shard_ownership":
    return (
      indexed
      and row["unit"] == "shards"
      and check["source"] == "checkpoint_header"
      and _same_value(shards, observed, "")
    )
  size = inventory.get("storage_bytes")
  if field == "index_total_size":
    return (
      indexed
      and isinstance(index, dict)
      and row["unit"] == "bytes"
      and check["source"] == "index.metadata.total_size"
      and type(size) is int
      and size > 0
      and _same_value(size, observed, "")
      and _same_value(size, index.get("total_size"), "")
      and _same_value(size, inventory.get("index_total_size", size), "")
    )
  issues = inventory.get("issues")
  if not isinstance(issues, dict):
    return False
  failures = set()
  for errors in issues.values():
    if not isinstance(errors, list) or not errors or not all(isinstance(e, str) for e in errors):
      return False
    failures.update(errors)
  if failures - {"shape", "dtype", "missing", "unexpected", "bytes", "unknown_storage_type"}:
    return False
  if field == "storage_bytes":
    total, invalid = storage_widths(inventory)
    return (
      row["unit"] == "bytes"
      and check["source"] == "checkpoint_header"
      and total is not None
      and not invalid
      and _same_value(total, size, "")
      and _same_value(total, observed, "")
      and not failures.intersection({"bytes", "unknown_storage_type"})
    )
  if field not in ("tensor_shapes", "storage_dtype"):
    return False
  relevant = {"dtype"} if field == "storage_dtype" else {"shape", "missing", "unexpected"}
  return (
    row["unit"] == "issues"
    and check["source"] == "framework_model:stored_tensors"
    and observed == []
    and not relevant.intersection(failures)
  )


def backed_parameters(case: dict, row: dict) -> bool:
  """Reconcile the public text inventory before a filter hides any owners."""
  roles = ParamBreakdown.model_fields
  fields = {"unique", *roles}
  field = row["field"]
  active = field in ("active_incl_embedding", "active_excl_embedding")
  if active:
    fields.add(field)
  if case["cohort"] != "public" or field not in fields:
    return True
  experts = {"num_experts", "num_experts_per_tok"}
  seen = set()
  counts = {}
  for cell in case["cells"]:
    key = cell["field"]
    expert = active and cell["group"] == "architecture" and key in experts
    if not expert and (cell["group"] != "parameters" or key not in fields):
      continue
    if key in seen:
      return False
    seen.add(key)
    if expert and cell["status"] == "not_applicable":
      continue
    checks = cell.get("comparisons")
    if (
      cell["component"] != "text"
      or cell["profile"] != {}
      or cell["status"] != "verified"
      or cell.get("reason")
      or cell.get("unit") != ("experts" if expert else "parameters")
      or not isinstance(checks, list)
      or len(checks) != 1
      or not backed_match(cell, checks[0])
    ):
      return False
    check = checks[0]
    value = check["observed"]
    path = f"/components/0/{cell['group']}/" + ("breakdown/" if key in roles else "") + key
    if type(value) is not int or not 0 <= value < 2**64 or check["pointer"] != path:
      return False
    sources = check["evidence"]["sources"]
    if expert:
      name = check["source"].removeprefix("/")
      if (
        check["source"] != "/" + name
        or name not in _DECLARATIONS[key][1:]
        or any(
          {"component": "text", "kind": "config", "locator": name, "mode": request["mode"]}
          not in sources
          for request in PUBLIC_REQUESTS
        )
      ):
        return False
    else:
      source = {"kind": "framework_model", "locator": "summary"}
      if active and key == field:
        source = {
          "kind": "derived",
          "locator": "summary.active_param_count_" + key.removeprefix("active_"),
        }
      if check["source"] != "framework:AutoModelForCausalLM" or source not in sources:
        return False
    counts[key] = value
  if not fields <= counts.keys() or counts["unique"] != sum(counts[k] for k in roles):
    return False
  if not active:
    return True
  # Only the routed banks are sparse. Shared experts and the router stay active.
  total = counts["unique"]
  routed = counts["moe_routed"]
  if routed or experts & counts.keys():
    n, top = counts.get("num_experts", 0), counts.get("num_experts_per_tok", 0)
    if not routed or not 0 < top <= n or routed % n:
      return False
    total -= (n - top) * (routed // n)
  if field == "active_excl_embedding":
    total -= counts["embedding"]
  return counts[field] == total


def backed_compute(case: dict, row: dict) -> bool:
  """Recheck the v1 counting conventions even on a single-field query."""
  field = row["field"]
  byte_fields = ("traced_activation_bytes", "full_activation_bytes")
  if field not in (*byte_fields, "coverage", "flops_per_mac", "traced_flops", "full_flops"):
    # Scalar subtotals and opaque sites have no complete v1 counter.
    return not field.endswith("_flops")
  pointer = row["comparisons"][0]["pointer"]
  if not re.fullmatch(r"/components/\d+/traces/\d+/compute/" + field, pointer):
    return False
  path = pointer.removesuffix(field)

  def backed(cell, unit, kind, locator, *, prefix=path, source="GraphIR"):
    checks = cell.get("comparisons")
    return (
      cell["status"] == "verified"
      and not cell.get("reason")
      and cell.get("unit") == unit
      and isinstance(checks, list)
      and len(checks) == 1
      and backed_match(cell, checks[0])
      and checks[0]["pointer"] == prefix + cell["field"]
      and checks[0]["source"] == source
      and {"kind": kind, "locator": locator} in checks[0]["evidence"]["sources"]
    )

  scope = canonical(row["profile"])
  folded = None
  if case["cohort"] == "public":
    # The public matrix records the original trace independently of compute.
    folds = [
      c
      for c in case["cells"]
      if c["group"] == "trace"
      and c["field"] == "folded"
      and c["component"] == row["component"]
      and canonical(c["profile"]) == scope
    ]
    if len(folds) != 1 or not backed(
      folds[0],
      "boolean",
      "graph",
      "layer_folding.folded",
      prefix=path.removesuffix("compute/"),
      source=path.partition("/traces/")[0] + "/layers",
    ):
      return False
    folded = folds[0]["comparisons"][0]["observed"]
    if type(folded) is not bool:
      return False

  if field == "flops_per_mac":
    return backed(row, "FLOPs/MAC", "derived", "two_flops_per_mac") and _same_value(
      row["comparisons"][0]["observed"], 2, ""
    )

  # A filter must not hide an opaque site, a duplicate or a partial total.
  activation = field in byte_fields
  fields = (
    byte_fields
    if activation
    else ("coverage", "traced_flops", "full_flops", "scalar_flops", "opaque_flops")
  )
  peers = {}
  for cell in case["cells"]:
    key = cell["field"]
    if (
      cell["group"] == "compute"
      and key in fields
      and cell["component"] == row["component"]
      and canonical(cell["profile"]) == scope
    ):
      if key in peers:
        return False
      peers[key] = cell
  if activation:
    # A missing repeat count leaves the traced activation bytes independent.
    peers = {k: c for k, c in peers.items() if c["status"] == "verified"}
  else:
    label = peers.pop("coverage", None)
    if not label or not backed(label, "coverage", "derived", "nodes.flops"):
      return False
    coverage = label["comparisons"][0]["observed"]
    if coverage in ("partial", "unknown"):
      return field == "coverage" and all(c["status"] != "verified" for c in peers.values())
    if coverage != "complete" or peers.keys() != {"traced_flops", "full_flops"}:
      return False
  totals = {}
  for key, cell in peers.items():
    if not backed(cell, "bytes" if activation else "FLOPs", "graph", "summary"):
      return False
    value = cell["comparisons"][0]["observed"]
    if type(value) is not int or not 0 <= value < 2**64:
      return False
    totals[key] = value
  traced, full = byte_fields if activation else ("traced_flops", "full_flops")
  if folded is False and len(totals) == 2:
    return totals[full] == totals[traced]
  return len(totals) == 1 or totals[full] >= totals[traced]


def matches(scope: dict, profile: dict) -> bool:
  return all(k in scope and canonical(scope[k]) == canonical(v) for k, v in profile.items())


def trace_dtype(case: dict, request: dict) -> str | None:
  # Precision comes from the separate graph comparison, never the requested cell's label.
  rows = [
    r
    for r in case["cells"]
    if r["group"] == "trace"
    and r["field"] == "dtype"
    and r["component"] == "text"
    and matches(r["profile"], request)
  ]
  if len(rows) != 1:
    return None
  row = rows[0]
  dtype = row["profile"].get("dtype")
  if (
    row["status"] == "verified"
    and nonblank(dtype)
    and isinstance(row.get("comparisons"), list)
    and row["comparisons"]
    and all(backed_match(row, x) for x in row["comparisons"])
  ):
    return dtype
  return None


def decode_slots(owners: list[int], inputs: list, outputs: list) -> list[dict]:
  """Expand the public one-token handoff, preserving the original port roles."""

  def ports(specs, prefix):
    found = {}
    for spec in specs:
      if not isinstance(spec, dict) or not nonblank(spec.get("name")):
        raise ValueError("invalid decode tensor")
      if not spec["name"].startswith(prefix):
        continue
      name = spec["name"].removeprefix(prefix)
      shape, dtype = spec.get("shape"), spec.get("dtype")
      if (
        name in found
        or not isinstance(shape, list)
        or len(shape) < 2
        or any(type(d) is not int or not 0 < d < 2**64 for d in shape)
        or shape[0] != 1
        or not isinstance(dtype, str)
        or dtype not in _CACHE_BYTES
      ):
        raise ValueError(f"invalid or duplicate port {name}")
      found[name] = shape, dtype
    return found

  before, after = ports(inputs, "past_"), ports(outputs, "present_")
  if not before or before.keys() != after.keys():
    raise ValueError("incomplete decode state pair")
  slots = {i: {} for i in owners}
  for name, (shape, dtype) in before.items():
    m = re.fullmatch(
      r"(key|value|kv_latent|k_rope|indexer|conv|recurrent)_(0|[1-9][0-9]*)(_[0-9]+)?", name
    )
    if m is None or int(m[2]) not in slots:
      raise ValueError(f"unbound cache port {name}")
    role, owner, suffix = m[1], int(m[2]), m[3] or ""
    growth = role not in ("conv", "recurrent")
    expected = shape.copy()
    if growth:
      rank = 3 if role == "indexer" else 4
      if suffix or len(shape) != rank or shape[-2] != PUBLIC_REQUESTS[1]["cache_len"]:
        raise ValueError(f"wrong history for {name}")
      expected[-2] += 1
    if after[name] != (expected, dtype):
      raise ValueError(f"wrong handoff for {name}")
    slots[owner][role + suffix] = (expected, dtype, growth)
  return [slots[i] for i in owners]


def cache_geometry(layers: list, slots: list[dict]) -> dict:
  """Cross-check the layer schedule, including layers that legitimately have no state."""
  kv, mla = {"key", "value"}, {"kv_latent", "k_rope"}
  recurrent = {"conv", "recurrent"}
  numbered = {f"recurrent_{i}" for i in range(5)}
  allowed = {
    "full_attention": (kv, mla),
    "sliding_attention": (kv,),
    "indexed_attention": (mla | {"indexer"},),
    "conv": ({"conv"},),
    "linear_attention": (recurrent, numbered),
    "linear_attention_layer0": (numbered,),
    "hybrid": (kv | recurrent,),
    "mlp": (set(),),
  }
  rates, size, fixed = [], 0, 0
  layouts = set()
  for kind, ports in zip(layers, slots, strict=True):
    if not isinstance(kind, str) or ports.keys() not in allowed.get(kind, ()):
      raise ValueError("unverified cache layout")
    if "key" in ports:
      layouts.add("standard_kv")
    if "kv_latent" in ports:
      layouts.add("mla_compressed")
    rate = 0
    for shape, dtype, growth in ports.values():
      if growth:
        # Only the penultimate axis grows. Each index key contributes once.
        width = math.prod(shape[1:-2]) * shape[-1]
        rate += width
        size += width * _CACHE_BYTES[dtype]
      else:
        # Recurrent states can stay FP32 alongside BF16 convolutions and keys.
        fixed += math.prod(shape[1:]) * _CACHE_BYTES[dtype]
        layouts.add("linear_state")
    rates.append(rate)
  if not layouts or max(size, fixed, sum(rates)) >= 2**64:
    raise ValueError("missing or out-of-range cache storage")
  return {
    "per_layer_elems_per_token": rates,
    "total_elems_per_token": sum(rates),
    "total_bytes_per_token": size,
    "fixed_state_bytes": fixed,
    "cache_kind": next(iter(layouts)) if len(layouts) == 1 else "hybrid",
  }


def request_ports(field: str, tensors: list, request: dict, family: str, vocab: int | None) -> bool:
  """Check the ordered causal arguments before the separate cache suffix."""
  batch, length = request["batch_size"], request["seq_len"]
  decode = request["mode"] == "decode"
  if field == "inputs":
    expected = [("input_ids", [batch, length])]
    if not decode or family != "rwkv":
      expected.append(("attention_mask", [batch, request["cache_len"] + length]))
      if decode:
        expected.append(("position_ids", [batch, length]))
    prefix = "past_"
  else:
    if type(vocab) is not int or not 0 < vocab < 2**64:
      return False
    expected = [("logits", [batch, length, vocab])]
    prefix = "present_"
  if len(tensors) < len(expected) or any(
    not isinstance(t, dict) or not nonblank(t.get("name")) for t in tensors
  ):
    return False
  for tensor, (name, shape) in zip(tensors, expected, strict=False):
    dtype = tensor.get("dtype")
    if (
      tensor["name"] != name
      or not _same_value(shape, tensor.get("shape"), "shape")
      or not isinstance(dtype, str)
      or (dtype != "int64" if field == "inputs" else dtype not in _CACHE_BYTES)
    ):
      return False
  return all(decode and t["name"].startswith(prefix) for t in tensors[len(expected) :])


def valid_layer_map(depth, owners: list, layers: list, folded) -> bool:
  if not (
    type(depth) is int
    and depth > 0
    and type(folded) is bool
    and len(owners) == len(layers) == depth
  ):
    return False
  # A new representative gets the next index in order of first appearance.
  kinds = {}
  for i, (owner, kind) in enumerate(zip(owners, layers, strict=True)):
    if type(owner) is not int or not nonblank(kind) or (not folded and owner != i):
      return False
    if owner not in kinds and owner != len(kinds):
      return False
    if kinds.setdefault(owner, kind) != kind:
      return False
  return True


def backed_geometry(case: dict, row: dict) -> bool:
  """Bind public request tensors, layer ownership and cache measurements on filtered reads."""
  if case["cohort"] != "public":
    return True
  direct_map = row["group"] == "layers"
  mode = "decode" if direct_map else row["profile"].get("mode")
  if mode not in ("prefill", "decode") or (row["group"] == "cache" and mode != "decode"):
    return False
  request = PUBLIC_REQUESTS[1 if mode == "decode" else 0]
  dtype = trace_dtype(case, request)
  if dtype not in _CACHE_BYTES:
    return False
  scope = dict(request, dtype=dtype)
  trace = "/components/0/traces/0/" if mode == "decode" else "/components/0/traces/1/"

  def read(group, key, unit, path, source, *sources, profile=scope):
    hits = [
      c
      for c in case["cells"]
      if c["group"] == group
      and c["field"] == key
      and (group != "trace" or c["profile"].get("mode") == profile["mode"])
    ]
    if len(hits) != 1:
      return None
    cell = hits[0]
    checks = cell.get("comparisons")
    if (
      cell["component"] != "text"
      or not _same_value(cell["profile"], profile if group in ("cache", "trace") else {}, "")
      or cell["status"] != "verified"
      or cell.get("reason")
      or cell.get("unit") != unit
      or not isinstance(checks, list)
      or len(checks) != 1
      or not backed_match(cell, checks[0])
      or checks[0]["pointer"] != path
      or (source is not None and checks[0]["source"] != source)
      or any(s not in checks[0]["evidence"]["sources"] for s in sources)
    ):
      return None
    if key == "layer_types" and not re.fullmatch(
      r"/(layer_types|layers_block_type|hybrid_override_pattern|full_attn_idxs|full_attention_interval|attn_layer_indices)"
      r"|framework_model:\w+\.(layers|blocks|h)",
      checks[0]["source"],
    ):
      return None
    if key == "dtype" and not any(
      {"component": "text", "kind": kind, "locator": locator, "mode": profile["mode"]}
      in checks[0]["evidence"]["sources"]
      for kind, locator in (("config", "dtype"), ("config", "torch_dtype"), ("fallback", "dtype"))
    ):
      return None
    return checks[0]["observed"]

  def declared(key, unit):
    return read(
      "architecture",
      key,
      unit,
      "/components/0/architecture/" + key,
      "/" + key,
      *(
        {"component": "text", "kind": "config", "locator": key, "mode": p["mode"]}
        for p in PUBLIC_REQUESTS
      ),
    )

  if read("trace", "dtype", "dtype", trace + "dtype", "GraphIR") != dtype:
    return False
  field = row["field"]
  ports = {
    k: read("trace", k, "tensors", trace + k, "GraphIR", {"kind": "graph", "locator": k})
    for k in ("inputs", "outputs")
    if not direct_map and (mode == "decode" or k == field)
  }
  if row["group"] == "trace":
    tensors = ports[field]
    vocab = declared("vocab_size", "tokens") if field == "outputs" else None
    if not isinstance(tensors, list) or not request_ports(
      field, tensors, request, case.get("family", ""), vocab
    ):
      return False
    if mode == "prefill":
      return True

  depth = declared("num_hidden_layers", "layers")
  owners = read(
    "layers",
    "representative",
    "indices",
    "/components/0/layers",
    "framework:AutoModelForCausalLM",
    {"kind": "graph", "locator": "layer_folding"},
  )

  def measurement(field, unit):
    return read(
      "cache",
      field,
      unit,
      trace + "cache/" + field,
      "framework_model:check_cache_step",
      {"kind": "derived", "locator": "summary.kv_cache"},
    )

  layers = read(
    "architecture",
    "layer_types",
    "schedule",
    "/components/0/layers",
    None,
    {"kind": "graph", "locator": "layer_folding"},
  )

  def folding(path, profile):
    return read(
      "trace",
      "folded",
      "boolean",
      path + "folded",
      "/components/0/layers",
      {"kind": "graph", "locator": "layer_folding.folded"},
      profile=profile,
    )

  folded = folding(trace, scope)
  if (
    not isinstance(layers, list)
    or not isinstance(owners, list)
    or not valid_layer_map(depth, owners, layers, folded)
  ):
    return False
  if direct_map:
    prefill = PUBLIC_REQUESTS[0]
    precision = trace_dtype(case, prefill)
    prompt = dict(prefill, dtype=precision)
    path = "/components/0/traces/1/"
    return (
      precision in _CACHE_BYTES
      and read("trace", "dtype", "dtype", path + "dtype", "GraphIR", profile=prompt) == precision
      and folding(path, prompt) is folded
    )
  inputs, outputs = ports["inputs"], ports["outputs"]
  if not isinstance(inputs, list) or not isinstance(outputs, list):
    return False
  try:
    expected = cache_geometry(layers, decode_slots(owners, inputs, outputs))
  except ValueError:
    return False
  if row["group"] == "trace":
    return True
  if field not in expected:
    return False
  if field.endswith("_per_token"):
    for key in ("per_layer_elems_per_token", "total_elems_per_token"):
      if not _same_value(expected[key], measurement(key, "elements"), "elements"):
        return False
    if field != "total_bytes_per_token":
      return True
  unit = "layout" if field == "cache_kind" else "bytes"
  return _same_value(expected[field], measurement(field, unit), unit)


def required_profiles(case: dict, key: str, profile: dict) -> list[dict] | None:
  if case["cohort"] != "public":
    return None
  group, _, field = key.partition(".")
  if group in ("trace", "compute", "paths", "cache") or key == "runtime.native_cache_step":
    decode_only = (
      group == "cache"
      or key == "runtime.native_cache_step"
      or (
        group == "paths"
        and field
        in (
          "short_conv",
          "grouped_state",
          "delta_state",
          "rwkv_state",
          "zamba_state",
          "recurrent_gemma_state",
        )
      )
    )
    # Dtype filters must not hide a deleted request or its missing dtype evidence.
    prefill_only = key == "paths.recurrent_gemma_prefill"
    filters = {k: v for k, v in profile.items() if k != "dtype"}
    return [
      dict(request, dtype=trace_dtype(case, request))
      for request in PUBLIC_REQUESTS
      if (not decode_only or request["mode"] == "decode")
      and (not prefill_only or request["mode"] == "prefill")
      and matches(request, filters)
    ]
  if key == "runtime.logits_shape" and case.get("family") == "rwkv":
    profiles = [
      dict(PUBLIC_REQUESTS[1], batch_size=batch, backend="meta", dtype="torch.float32")
      for batch in RWKV_BATCHES
    ]
    return [scope for scope in profiles if matches(scope, profile)]
  if group in ("task", "architecture", "layers", "parameters", "checkpoint"):
    return [{"source": "archive"} if group == "checkpoint" else {}]
  return None


def backed_logits_shape(case: dict, row: dict) -> bool:
  profile = row["profile"]
  planned = required_profiles(case, "runtime.logits_shape", {})
  if (
    not planned
    or canonical(profile) not in map(canonical, planned)
    or row["component"] != "text"
    or row["unit"] != "shape"
    or len(row["comparisons"]) != 1
  ):
    return False
  # Reconstruct the expected shape even if the query selects only runtime cells.
  vocab = [
    r
    for r in case["cells"]
    if r["component"] == "text" and r["group"] == "architecture" and r["field"] == "vocab_size"
  ]
  if len(vocab) != 1 or vocab[0]["status"] != "verified" or vocab[0]["profile"] != {}:
    return False
  proof = vocab[0].get("comparisons")
  if not isinstance(proof, list) or len(proof) != 1 or not backed_match(vocab[0], proof[0]):
    return False
  size = proof[0]["observed"]
  check = row["comparisons"][0]
  return (
    type(size) is int
    and size > 0
    and vocab[0]["unit"] == "tokens"
    and proof[0]["source"] == "/vocab_size"
    and proof[0]["pointer"] == "/components/0/architecture/vocab_size"
    and check["source"] == "framework_model:RWKV"
    and check["pointer"] == "logits"
    and _same_value(check["observed"], [profile["batch_size"], profile["seq_len"], size], "shape")
  )


def summarize(cells: list) -> dict:
  counts = Counter(c["status"] for c in cells)
  eligible = len(cells) - counts["not_applicable"]
  compared = sum(
    c["status"] != "not_applicable"
    and any(
      r["status"] in {"match", "mismatch", "conflict"} and measured(r) for r in c["comparisons"]
    )
    for c in cells
  )
  return {
    "total": len(cells),
    "counts": dict(counts),
    "eligible": eligible,
    "compared": compared,
    "verified_fraction": counts["verified"] / eligible if eligible else None,
    "compared_fraction": compared / eligible if eligible else None,
  }


def reasons(row):
  if row.get("reason"):
    yield row["reason"]
  for check in row["comparisons"]:
    if check.get("reason") and check["status"] != "match":
      yield check["reason"]


def view(
  data: dict,
  *,
  model=None,
  cohort=None,
  revision=None,
  component=None,
  group=None,
  field=None,
  status=None,
  reason=None,
  profile=None,
  require_field=(),
  details=False,
) -> dict:
  if data["version"] != 1 or (profile is not None and not isinstance(profile, dict)):
    raise ValueError("expected matrix v1 and a profile object")
  if require_field and (status or reason):
    raise ValueError("a required field cannot be filtered by its outcome")
  profile = profile or {}
  releases = set()
  by_group, by_field, by_profile = defaultdict(list), defaultdict(list), defaultdict(list)
  models, excluded, failures, observations, all_rows = [], [], [], [], []
  for i, case in enumerate(data["cases"]):
    if (
      (model and case["repo"] != model)
      or (cohort and case["cohort"] != cohort)
      or (revision and case["revision"] != revision)
    ):
      continue
    identity = {k: case[k] for k in ("cohort", "name", "repo", "revision", "sha256")}
    release = case["cohort"], case["name"], case["repo"]
    if release in releases:
      raise ValueError(f"duplicate release at /cases/{i}")
    releases.add(release)
    if case.get("excluded"):
      excluded.append({**identity, "reason": case["excluded"]})
      continue
    selected = []
    seen = set()
    for j, row in enumerate(case["cells"]):
      if any(
        value is not None and row[k] != value
        for k, value in (
          ("component", component),
          ("group", group),
          ("field", field),
        )
      ):
        continue
      if not matches(row["profile"], profile):
        continue
      scope = canonical(row["profile"])
      cell = row["component"], row["group"], row["field"], scope
      if cell in seen:
        raise ValueError(f"duplicate cell at /cases/{i}/cells/{j}")
      seen.add(cell)
      if (status is not None and row["status"] != status) or (
        reason and reason not in reasons(row)
      ):
        continue
      if row["status"] == "verified" and (
        not isinstance(row.get("comparisons"), list)
        or not row["comparisons"]
        or not all(backed_match(row, r) for r in row["comparisons"])
        or (row["group"] == "checkpoint" and not backed_checkpoint(case, row))
        or (row["group"] == "parameters" and not backed_parameters(case, row))
        or (
          (
            row["group"] == "cache"
            or (row["group"] == "layers" and row["field"] == "representative")
            or (row["group"] == "trace" and row["field"] in ("inputs", "outputs"))
          )
          and not backed_geometry(case, row)
        )
        or (
          row["group"] == "runtime"
          and row["field"] == "logits_shape"
          and not backed_logits_shape(case, row)
        )
        or (row["group"] == "compute" and not backed_compute(case, row))
      ):
        raise ValueError(f"missing or conflicting evidence at /cases/{i}/cells/{j}")
      selected.append(row)
      by_group[row["group"]].append(row)
      by_field[row["group"], row["field"]].append(row)
      by_profile[scope].append(row)
      if details:
        observations.append(
          {
            **identity,
            "report_sha256": case.get("report_sha256"),
            "pointer": f"/cases/{i}/cells/{j}",
            "cell": row,
          }
        )
    all_rows.extend(selected)
    models.append({**identity, **summarize(selected)})
    for key in require_field:
      hits = [r for r in selected if f"{r['group']}.{r['field']}" == key]
      planned = required_profiles(case, key, profile)
      incomplete = planned is not None and (
        any(r["component"] != "text" for r in hits)
        or any("dtype" in p and p["dtype"] is None for p in planned)
        or sorted(canonical(r["profile"]) for r in hits) != sorted(map(canonical, planned))
      )
      if not hits or incomplete or any(r["status"] != "verified" for r in hits):
        failure = {**identity, "required": key, "counts": summarize(hits)["counts"]}
        if incomplete:
          failure["expected_profiles"] = planned
        failures.append(failure)
  if not models and require_field:
    failures.append({"reason": "empty_selection"})
  return {
    "transformers_version": data["transformers_version"],
    "models": models,
    "excluded": excluded,
    "totals": summarize(all_rows),
    "groups": [{"group": k, **summarize(v)} for k, v in sorted(by_group.items())],
    "fields": [{"group": g, "field": f, **summarize(v)} for (g, f), v in sorted(by_field.items())],
    "profiles": [{"profile": json.loads(k), **summarize(v)} for k, v in sorted(by_profile.items())],
    "failures": failures,
    "observations": observations,
  }


def native_delta(rebuilt: dict, candidate: dict) -> dict:
  """Keep the original native worklist even if an outcome was relabeled."""
  repos = {case["repo"] for case in rebuilt["cases"]}
  cases = [
    c
    for c in candidate["cases"]
    if c["cohort"] == "public" and (c["repo"] in repos or c["native"]["status"] == "passed")
  ]
  selected = {k: candidate[k] for k in ("version", "transformers_version")}
  if not cases:
    raise ValueError("missing native cases")
  return {
    "scope": "public_native",
    "models": len(repos),
    "cells": sum(len(c["cells"]) for c in rebuilt["cases"]),
    **matrix_delta(rebuilt, dict(selected, cases=cases)),
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  for name in ("model", "revision", "cohort", "component", "group", "field", "status", "reason"):
    parser.add_argument("--" + name)
  parser.add_argument(
    "--profile", type=read_json_unique, help="subset of profile keys as a JSON object"
  )
  parser.add_argument("--require-field", action="append", default=[], metavar="GROUP.FIELD")
  parser.add_argument("--details", action="store_true")
  compare = parser.add_mutually_exclusive_group()
  compare.add_argument(
    "--baseline", type=Path, help="compare the entire matrix and fail on any drift"
  )
  compare.add_argument(
    "--replay-native",
    type=Path,
    nargs=4,
    metavar=("BINARY", "EXPANSION_CACHE", "GRAPHS", "PAIRED"),
    help="rebuild the public native cases from independent offline inputs and fail on drift",
  )
  options = vars(parser.parse_args())
  data = read_json_unique(options.pop("matrix").read_bytes())
  baseline, replay = options.pop("baseline"), options.pop("replay_native")
  if baseline or replay:
    if (
      any(v is not None for k, v in options.items() if k not in ("details", "require_field"))
      or options["details"]
      or options["require_field"]
    ):
      parser.error("comparison requires unfiltered matrices")
    try:
      if replay:
        from verification_matrix import rebuild_native

        delta = native_delta(rebuild_native(*replay), data)
      else:
        delta = matrix_delta(read_json_unique(baseline.read_bytes()), data)
    except (OSError, ValueError, KeyError) as error:
      parser.error(str(error))
    print(canonical(delta))
    raise SystemExit(int(bool(delta["changes"])))
  try:
    result = view(data, **options)
  except ValueError as error:
    parser.error(str(error))
  print(canonical(result))
  raise SystemExit(int(bool(result["failures"])))
