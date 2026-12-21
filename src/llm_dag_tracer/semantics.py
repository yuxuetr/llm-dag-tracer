"""Conservative path checks on validated, operator-level GraphIR."""

from collections.abc import Iterable

from .schema import GraphIR, OpNode


def _status(results: Iterable[bool | None]) -> str:
  checks = list(results)
  if False in checks:
    return "mismatch"
  return "match" if checks and all(checks) else "unsupported"


class _Paths:
  def __init__(self, graph: GraphIR):
    self.nodes = {n.id: n for n in graph.nodes}
    names = {w.id: w.fqn for w in graph.weights}
    self.by_weight = {
      names[t.weight_id]: n for n in graph.nodes for t in n.inputs if t.weight_id in names
    }

  def parents(self, node: OpNode) -> list[OpNode]:
    return [self.nodes[t.source_node_id] for t in node.inputs if t.source_node_id in self.nodes]

  def ancestors(self, node: OpNode, stop: set[str]) -> set[str]:
    pending = [node]
    seen = set()
    while pending:
      current = pending.pop()
      if current.id not in seen:
        seen.add(current.id)
        if current.id not in stop:
          pending.extend(self.parents(current))
    return seen

  def attention(self, prefix: str) -> bool | None:
    namespace = prefix.rstrip(".")
    # FQNs use dots for both module boundaries and layer indices.
    candidates = [
      n
      for n in self.nodes.values()
      if n.namespace.replace("/", ".") == namespace
      and n.op == "aten.scaled_dot_product_attention.default"
    ]
    if len(candidates) != 1:
      return None
    attn = candidates[0]
    weights = [prefix + role + "_proj.weight" for role in "qkv"]
    if not all(w in self.by_weight for w in weights):
      return None
    projections = [self.by_weight[w].id for w in weights]
    stops = set(projections)
    if len(attn.inputs) < 3:
      return False
    for port, expected in enumerate(projections):
      source = self.nodes.get(attn.inputs[port].source_node_id)
      if source is None:
        return False
      branch = self.ancestors(source, stops)
      if branch & stops != {expected}:
        return False
      rotary = {self.nodes[i].op for i in branch if self.nodes[i].namespace.endswith("rotary_emb")}
      if port == 2:
        if rotary:
          return False
      elif not {"aten.cos.default", "aten.sin.default"} <= rotary:
        return False
    return True


def check_paths(graph: GraphIR) -> dict[str, str]:
  """Require all observed blocks to agree. Missing and opaque paths cannot pass."""
  paths = _Paths(graph)
  return {
    "qkv_rope": _status(
      paths.attention(w.removesuffix("q_proj.weight"))
      for w in paths.by_weight
      if w.endswith("self_attn.q_proj.weight")
      and graph.model.model_type in {"qwen3", "qwen3_moe", "llama"}
    ),
  }
