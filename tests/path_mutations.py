"""Reproduce the seven additional T559 path controls against offline public captures."""

import json
import sys
from collections import Counter
from functools import partial
from pathlib import Path

from attention_mutations import verified_pairs
from huggingface_hub.constants import HF_HUB_OFFLINE

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.semantics import HYBRID_ATTENTION_TYPES, _Paths, check_paths

EXPECTED = {
  "kv": {"prefill": 98, "decode": 98},
  "mla": {"stride": 48, "subtract": 24, "complex": 16},
  "dense": {"smollm3": 18, "nemotron": 18, "falcon": 12, "phi3": 42},
  "expert": {
    "residual": 42,
    "cast": 84,
    "aten.bmm.default": 84,
    "aten.mul.Tensor": 84,
    "aten.view.default": 84,
    "aten.unsqueeze.default": 126,
    "aten.chunk.default": 42,
    "aten.repeat_interleave.self_int": 42,
    "aten.silu.default": 42,
    "aten.sum.dim_IntList": 42,
  },
  "edge": {
    "qwen3_moe": 216,
    "lfm2_moe": 108,
    "qwen3_next": 108,
    "deepseek_v3": 108,
    "deepseek_v2": 108,
    "mixtral": 108,
    "granitemoehybrid": 108,
    "dots1": 54,
    "olmoe": 54,
    "granitemoe": 54,
    "qwen2_moe": 54,
    "deepseek_v32": 54,
  },
  "hybrid": {
    "lfm2": 24,
    "granitemoehybrid": 20,
    "lfm2_moe": 12,
    "qwen3_next": 8,
    "zamba": 8,
    "bamba": 8,
    "nemotron_h": 6,
  },
  "batch": {"input_ids": 126, "attention_mask": 126, "position_ids": 63},
}


def verify_counts(counts: dict) -> int:
  if counts.keys() != EXPECTED.keys():
    raise ValueError(f"unexpected groups {counts.keys()}")
  for kind, sites in EXPECTED.items():
    if counts[kind] != sites:
      raise ValueError(f"changed {kind} controls {counts[kind]}")
  return sum(sum(sites.values()) for sites in counts.values())


def probe(target, field, value, check, *, missing=False):
  previous = getattr(target, field)
  site = f"{getattr(target, 'id', getattr(target, 'name', 'graph'))}.{field}"
  if previous == value:
    raise ValueError(f"unchanged control at {site}")
  if check() is not True:
    raise ValueError(f"invalid original at {site}")
  try:
    setattr(target, field, value)
    result = check()
  finally:
    setattr(target, field, previous)
  if result is None and not missing:
    raise ValueError(f"unavailable check at {site}")
  if result is True:
    raise ValueError(f"accepted edit at {site}")
  if result is not (None if missing else False):
    raise ValueError(f"unexpected rejection at {site}")
  if check() is not True:
    raise ValueError(f"invalid restored path at {site}")


def kv_axes(graph: GraphIR, counts):
  paths = _Paths(graph)
  stop = {
    n.id for n in graph.nodes if n.op in ("nn.Linear", "aten.linear.default", "aten.matmul.default")
  }
  for attn in graph.nodes:
    if attn.op != "aten.scaled_dot_product_attention.default":
      continue
    prefix = attn.namespace.replace("/", ".") + "."
    rope = graph.model.model_type == "falcon" or any(
      paths.nodes[i].namespace.endswith("rotary_emb")
      for i in paths.ancestors(paths.source(attn), stop)
    )
    for port in (1, 2):
      reshape = paths.source(attn, port)
      if reshape.op != "aten.reshape.default":
        continue
      axis = paths.source(paths.source(reshape))
      if axis.op != "aten.unsqueeze.default" or axis.attrs["arg_1"] != "2":
        raise ValueError(f"unexpected KV layout at {axis.id}")
      probe(
        axis, "attrs", {**axis.attrs, "arg_1": "1"}, partial(paths.attention, prefix, use_rope=rope)
      )
      counts[graph.trace.mode] += 1


def mla_paths(graph: GraphIR, counts):
  def check():
    return {"match": True, "mismatch": False}.get(check_paths(graph)["mla_latent_rope"])

  for node in graph.nodes:
    if not node.namespace.endswith("/self_attn"):
      continue
    if node.op == "aten.view_as_real.default":
      probe(node, "op", "aten.abs.default", check)
      counts["complex"] += 1
    elif node.op == "aten.sub.Tensor":
      probe(node, "op", "aten.add.Tensor", check)
      counts["subtract"] += 1
    elif node.op == "aten.slice.Tensor" and node.attrs.get("arg_4") == "2":
      probe(node, "attrs", {**node.attrs, "arg_4": "1"}, check)
      counts["stride"] += 1


def dense_blocks(model, pair, graph: GraphIR, counts):
  family = graph.model.model_type

  def check():
    try:
      verify.dense_decoder_paths(model, pair)
    except ValueError as exc:
      if not str(exc).startswith(f"{graph.trace.mode} {family} dense path:"):
        raise
      return False
    return True

  for node in graph.nodes:
    if node.op in ("aten.add.Tensor", "aten.add_.Tensor") and node.namespace in (
      "model/layers.0",
      "transformer/h.0",
    ):
      probe(node, "attrs", {"alpha": "0"}, check)
    elif (
      node.op in ("aten.gelu.default", "aten.silu.default", "aten.square.default")
      and "/mlp/" in node.namespace
    ):
      probe(node, "op", "aten.abs.default", check)
    elif node.op == "aten.layer_norm.default" or (
      node.namespace.endswith("norm") and node.op == "aten.add.Tensor"
    ):
      key = "arg_4" if node.op == "aten.layer_norm.default" else "arg_1"
      probe(node, "attrs", {**node.attrs, key: "0.25"}, check)
    elif node.op == "aten.chunk.default" and node.namespace.endswith("mlp"):
      probe(node, "attrs", {"arg_1": "2", "arg_2": "0"}, check)
    else:
      continue
    counts[family] += 1


def experts(model, graph: GraphIR, shared: bool, arithmetic, edges):
  def check():
    paths = check_paths(graph, router_config=model.config)
    results = {paths["expert_routing"]}
    if shared:
      results.add(paths["shared_expert_aggregation"])
    if results <= {"match", "mismatch"}:
      return results == {"match"}
    if results == {"unsupported"} or (
      shared
      and paths["expert_routing"] == "match"
      and paths["shared_expert_aggregation"] == "unsupported"
    ):
      return None
    raise ValueError(f"unexpected router results {results}")

  missing = 0
  for total in graph.nodes:
    if total.op != "aten.sum.dim_IntList" or not total.namespace.endswith("/experts"):
      continue
    root = total.namespace.rsplit("/", 2)[0]
    residual = next(
      n for n in reversed(graph.nodes) if n.namespace == root and n.op == "aten.add.Tensor"
    )
    probe(residual, "attrs", {"alpha": "0"}, check)
    arithmetic["residual"] += 1
    targets = {residual.id: residual.op}
    for node in graph.nodes:
      if not node.namespace.startswith(total.namespace):
        continue
      targets[node.id] = node.op
      if node is total:
        # Without the reduction there is no routing anchor.
        probe(node, "op", "aten.abs.default", check, missing=True)
        missing += 1
      elif node.op in ("aten.bmm.default", "aten.silu.default", "aten.mul.Tensor"):
        probe(node, "op", "aten.abs.default", check)
      elif node.op == "aten.to.dtype":
        probe(node, "attrs", {"arg_1": "float64"}, check)
      elif node.op in (
        "aten.chunk.default",
        "aten.repeat_interleave.self_int",
        "aten.view.default",
        "aten.unsqueeze.default",
      ):
        probe(node, "attrs", {**node.attrs, "arg_1": "0"}, check)
      else:
        continue
      arithmetic["cast" if node.op == "aten.to.dtype" else node.op] += 1
    for i, edge in enumerate(graph.edges):
      if edge.dst_node in targets:
        # An isolated shared-branch cast loses the evidence for aggregation.
        lost = shared and targets[edge.dst_node] == "aten.to.dtype"
        try:
          probe(graph, "edges", graph.edges[:i] + graph.edges[i + 1 :], check, missing=lost)
        except ValueError as exc:
          raise ValueError(f"{edge.dst_node} port {edge.dst_port}: {exc}") from exc
        edges[graph.model.model_type] += 1
        missing += int(lost)
  return missing


def hybrid_residuals(model, graph: GraphIR, counts):
  def check():
    try:
      verify.recurrent_geometry(model, graph)
    except ValueError as exc:
      if not str(exc).startswith(f"{graph.trace.mode} hybrid handoff:"):
        raise
      return False
    return True

  adds = [
    n
    for n in graph.nodes
    if n.op == "aten.add.Tensor"
    and n.namespace.startswith("model/layers.")
    and (n.namespace.count("/") == 1 or n.namespace.endswith("/mamba_decoder"))
    and len(n.inputs) == 2
  ]
  if graph.model.model_type == "zamba":
    # Unfolded stack. Sample the endpoints and both adds in the first shared call.
    adds = [adds[0], adds[2], adds[3], adds[-1]]
  for node in adds:
    if node.attrs:
      raise ValueError(f"unexpected residual coefficient at {node.id}")
    probe(node, "attrs", {"alpha": "0"}, check)
    counts[graph.model.model_type] += 1


def batch_axes(model, graph: GraphIR, counts):
  geometry = verify.attention_geometry(model, graph)
  if geometry is None:
    return

  def check():
    try:
      current = verify.attention_geometry(model, graph)
    except ValueError as exc:
      if "attention input" in str(exc) or (
        graph.model.model_type == "deepseek_v32" and "indexer mask path" in str(exc)
      ):
        return False
      raise
    return True if current == geometry else None

  for port in graph.inputs:
    if port.name in EXPECTED["batch"]:
      probe(port, "shape", [port.shape[0] + 1, *port.shape[1:]], check)
      counts[port.name] += 1


def audit(binary: Path, root: Path, expansion_cache: Path):
  counts = {kind: Counter() for kind in EXPECTED}
  missing = 0
  for report, pin, _, doc, pair, model in verified_pairs(binary, root, expansion_cache):
    family = pin["family"]
    breakdown = doc["components"][0]["parameters"]["breakdown"]
    for graph in pair:
      try:
        if family.startswith("deepseek"):
          mla_paths(graph, counts["mla"])
        else:
          kv_axes(graph, counts["kv"])
        if family in EXPECTED["dense"]:
          dense_blocks(model, pair, graph, counts["dense"])
        if breakdown["moe_routed"]:
          missing += experts(
            model, graph, bool(breakdown["moe_shared"]), counts["expert"], counts["edge"]
          )
        if family in HYBRID_ATTENTION_TYPES:
          hybrid_residuals(model, graph, counts["hybrid"])
        batch_axes(model, graph, counts["batch"])
      except Exception as exc:
        exc.add_note(f"{report.stem} {graph.trace.mode}")
        raise
  if missing != 86:
    raise ValueError(f"changed missing evidence count {missing}")
  return {"rejected": verify_counts(counts), "missing_evidence": missing, "sites": counts}


if __name__ == "__main__":
  if not HF_HUB_OFFLINE:
    raise SystemExit("set HF_HUB_OFFLINE=1")
  binary, root, expansion_cache = map(Path, sys.argv[1:])
  print(json.dumps(audit(binary, root, expansion_cache), sort_keys=True))
