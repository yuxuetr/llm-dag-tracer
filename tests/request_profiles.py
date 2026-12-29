"""Check new batch and precision requests against the same pinned causal release."""

import hashlib
import re
from copy import deepcopy

import torch
from operator_gaps import expanded_products, traced_products
from recurrent_numerics import native_states

from llm_dag_tracer import GraphIR, trace_model, verify
from llm_dag_tracer.causal_inventory import (
  active_inventory,
  parameter_inventory,
  parameter_ownership,
)


def retained(graph: GraphIR, output, prefix: str) -> int:
  """Compare each unfolded port with the original owner's live tensor."""
  live = native_states(output)
  for i, layer in enumerate(getattr(getattr(output, "cache", None), "layers", ())):
    for role, value in getattr(layer, "compressed_states", {}).items():
      if value is not None:
        live[f"{role}_{i}"] = value
  batch = graph.trace.batch_size
  ports = graph.inputs if prefix == "past" else graph.outputs
  owners = {g.traced_layer_idx: g.original_layer_indices for g in graph.layer_folding.mappings}
  fixed = slope = size = 0
  for port in ports:
    if not port.name.startswith(prefix + "_"):
      continue
    match = re.fullmatch(
      prefix + r"_(key|value|kv_latent|k_rope|indexer|conv|recurrent)_(\d+)(_\d+)?", port.name
    )
    if not match or int(match[2]) not in owners:
      raise ValueError(f"unbound state {port.name}")
    kind = {"kv_latent": "key", "k_rope": "value"}.get(match[1], match[1])
    for i in owners[int(match[2])]:
      name = f"{kind}_{i}{match[3] or ''}"
      tensor = live.pop(name, None)
      if (
        tensor is None
        or list(tensor.shape) != port.shape
        or port.shape[0] != batch
        or str(tensor.dtype) != "torch." + port.dtype
      ):
        raise ValueError(f"wrong {prefix} state {name}")
      size += tensor.nbytes
      if kind in ("conv", "recurrent"):
        fixed += tensor.nbytes
      else:
        slope += tensor.nbytes // tensor.shape[-2]
  summary = graph.summary.kv_cache
  if (
    live
    or not size
    or summary is None
    or (slope, fixed) != (batch * summary.total_bytes_per_token, batch * summary.fixed_state_bytes)
  ):
    raise ValueError(f"wrong {prefix} state bytes")
  return size


@torch.no_grad()
def profile_check(model, original: GraphIR, graph: GraphIR, request: dict) -> dict:
  actual = {k: getattr(graph.trace, k) for k in ("mode", "batch_size", "seq_len", "cache_len")}
  actual["dtype"] = graph.model.dtype
  if (
    not verify._same_value(actual, request, "")
    or original.trace.mode != graph.trace.mode
    or graph.model.config_sha256 != original.model.config_sha256
  ):
    raise ValueError("wrong request or config")

  def weights(g):
    return sorted((w.fqn, w.shape, sorted(w.tied_aliases)) for w in g.weights if w.kind == "param")

  if weights(original) != weights(graph):
    raise ValueError("changed traced parameter aliases or owners")
  verify.layer_structure(model, graph)
  inventory = parameter_inventory(model)
  runtime = deepcopy(model).to(dtype=getattr(torch, graph.model.dtype))
  observed = parameter_inventory(runtime)
  if any(observed[k] != inventory[k] for k in ("aliases", "unique", "tie_word_embeddings")):
    raise ValueError("changed parameter sharing after cast")
  owners = parameter_ownership(runtime)
  active, _ = active_inventory(runtime, owners)
  for g in (original, graph):
    s = g.summary
    if (
      s.full_param_count != inventory["unique"]
      or not s.param_breakdown
      or s.param_breakdown.model_dump() != owners
      or s.active_param_count_incl_embedding != active["active_incl_embedding"]
      or s.active_param_count_excl_embedding != active["active_excl_embedding"]
    ):
      raise ValueError("wrong parameter inventory")
  products = traced_products(graph)
  if sum(products.values()) != graph.summary.traced_flops:
    raise ValueError("wrong traced products")
  row = {
    "request": actual,
    "unique": inventory["unique"],
    "aliases": inventory["aliases"],
    **active,
    "traced_products": products,
    "graph_sha256": hashlib.sha256(graph.model_dump_json().encode()).hexdigest(),
  }
  batch, length = graph.trace.batch_size, graph.trace.seq_len
  expected = [batch, length, model.config.vocab_size]
  if graph.trace.mode == "decode":
    with torch.device("meta"):
      initial = runtime(
        input_ids=torch.ones(batch, graph.trace.cache_len, dtype=torch.long), use_cache=True
      )
      before = retained(graph, initial, "past")
      key = "state" if graph.model.model_type == "rwkv" else "cache"
      step = runtime(
        input_ids=torch.ones(batch, length, dtype=torch.long),
        use_cache=True,
        **{key: getattr(initial, key)},
      )
      row["retained_bytes"] = [before, retained(graph, step, "present")]
      if (
        list(step.logits.shape) != graph.outputs[0].shape
        or str(step.logits.dtype) != "torch." + graph.outputs[0].dtype
      ):
        raise ValueError("native and traced logits disagree")
  if graph.outputs[0].name != "logits" or graph.outputs[0].shape != expected:
    return dict(
      row, status="mismatch", reason="logits", expected=expected, observed=graph.outputs[0].shape
    )
  row["expanded_products"] = expanded_products(model, graph)
  return dict(row, status="verified")


def request_profiles(raw: dict, model, graphs: list[GraphIR]) -> dict:
  checks = {}
  for original in graphs:
    mode = original.trace.mode
    dtype = "bfloat16" if original.model.dtype == "float32" else "float32"
    decode = mode == "decode"
    histories = [7 if decode else 0]
    window = raw.get("sliding_window")
    if (
      decode
      and window
      and window < raw.get("max_position_embeddings", 0)
      and any(g.archetype.startswith("sliding_attention") for g in original.layer_folding.mappings)
    ):
      histories.append(window)
    for history in histories:
      request = {
        "mode": mode,
        "batch_size": 2,
        "seq_len": 1 if decode else 7,
        "cache_len": history,
        "dtype": dtype,
      }
      try:
        g = trace_model(deepcopy(raw), **request, enrich=False)
      except (NotImplementedError, RuntimeError) as exc:
        row = {"request": request, "status": "unsupported", "reason": str(exc)}
      else:
        try:
          row = profile_check(model, original, g, request)
        except ValueError as exc:
          row = {"request": request, "status": "mismatch", "reason": str(exc)}
      checks[f"{mode}/{history}"] = row
  return {"checks": checks}
