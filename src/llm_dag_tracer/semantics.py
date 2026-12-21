"""Conservative path checks on validated, operator-level GraphIR."""

from collections.abc import Iterable
from itertools import pairwise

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
    cross = prefix.endswith("encoder_attn.")
    if cross:
      enc = {
        n.id
        for n in self.nodes.values()
        if n.kind == "input" and n.label == "encoder_hidden_states"
      }
      if len(enc) != 1:
        return None
      q, k, v = (self.nodes[i] for i in projections)
      if any({p.id for p in self.parents(n)} != enc for n in (k, v)):
        return False
      if not any(
        n.kind == "input" and n.label == "decoder_input_ids" and n.id in self.ancestors(q, set())
        for n in self.nodes.values()
      ):
        return False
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
      if cross:
        continue
      rotary = {self.nodes[i].op for i in branch if self.nodes[i].namespace.endswith("rotary_emb")}
      if port == 2:
        if rotary:
          return False
      elif not {"aten.cos.default", "aten.sin.default"} <= rotary:
        return False
    return True

  def norm_input(self, norm: OpNode) -> str | None:
    pending = [norm]
    seen, outside = set(), set()
    while pending:
      node = pending.pop()
      if node.id in seen:
        continue
      seen.add(node.id)
      if node.namespace != norm.namespace:
        outside.add(node.id)
      else:
        pending.extend(self.parents(node))
    return next(iter(outside)) if len(outside) == 1 else None

  def residual(self, prefix: str) -> bool | None:
    roles = (
      "input_layernorm",
      "self_attn.q_proj",
      "self_attn.k_proj",
      "self_attn.v_proj",
      "self_attn.o_proj",
      "post_attention_layernorm",
      "mlp.gate_proj",
      "mlp.up_proj",
      "mlp.down_proj",
    )
    try:
      pre, q, k, v, out, post, gate, up, down = [
        self.by_weight[prefix + r + ".weight"] for r in roles
      ]
    except KeyError:
      return None
    if any(self.parents(n) != [pre] for n in (q, k, v)) or any(
      self.parents(n) != [post] for n in (gate, up)
    ):
      return False
    skip = self.norm_input(pre)
    mid = self.norm_input(post)
    if not skip or not mid:
      return False

    def adds(n, branch, bypass):
      if n.op != "aten.add.Tensor":
        return False
      ids = set()
      for parent in self.parents(n):
        if parent.op == "aten.to.dtype" and parent.id != bypass and self.parents(parent):
          parent = self.parents(parent)[0]
        ids.add(parent.id)
      return ids == {branch.id, bypass}

    return adds(self.nodes[mid], out, skip) and any(adds(n, down, mid) for n in self.nodes.values())

  def swiglu(self, prefix: str) -> bool | None:
    try:
      gate, up, down = [
        self.by_weight[prefix + role + "_proj.weight"] for role in ("gate", "up", "down")
      ]
    except KeyError:
      return None
    if len(self.parents(down)) != 1:
      return False
    product = self.parents(down)[0]
    factors = self.parents(product)
    return (
      product.op == "aten.mul.Tensor"
      and len(factors) == 2
      and up in factors
      and any(n.op == "aten.silu.default" and self.parents(n) == [gate] for n in factors)
    )

  def routing(self, prefix: str) -> bool | None:
    router = self.by_weight[prefix + "gate.weight"]
    selected = [self.by_weight.get(prefix + "experts." + w) for w in ("gate_up_proj", "down_proj")]
    if any(not n or n.op != "aten.index.Tensor" for n in selected):
      return None
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".").startswith(prefix)]
    tops = [n for n in local if n.op == "aten.topk.default"]
    sums = [n for n in local if n.op == "aten.sum.dim_IntList" and n.namespace.endswith("/experts")]
    if len(tops) != 1 or len(sums) != 1:
      return None
    top = tops[0]
    if router.id not in self.ancestors(top, {router.id}):
      return False

    # Top-k output 0 carries probabilities, output 1 addresses both expert banks.
    def ports(n):
      branch = self.ancestors(n, {top.id})
      return {
        t.source_output_index
        for i in branch
        for t in self.nodes[i].inputs
        if t.source_node_id == top.id
      }

    if any(ports(n) != {1} for n in selected):
      return False
    terms = self.parents(sums[0])
    if len(terms) != 1 or terms[0].op != "aten.mul.Tensor":
      return False
    factors = self.parents(terms[0])
    banks = {n.id for n in selected}
    return (
      len(factors) == 2
      and any(ports(n) == {0} for n in factors)
      and any(banks <= self.ancestors(n, {top.id}) and ports(n) == {1} for n in factors)
    )

  def visual_merger(
    self, inputs: dict[str, str], join: OpNode, image_token_id: int | None
  ) -> bool | None:
    if image_token_id is None or not {"input_ids", "pixel_values"} <= inputs.keys():
      return None
    roles = []
    for suffix in (
      "patch_embed.proj.weight",
      "blocks.0.attn.qkv.weight",
      "blocks.0.attn.proj.weight",
      "merger.ln_q.weight",
      "merger.mlp.0.weight",
      "merger.mlp.2.weight",
      "language_model.embed_tokens.weight",
      "language_model.layers.0.self_attn.q_proj.weight",
    ):
      matches = [n for name, n in self.by_weight.items() if name.endswith(suffix)]
      if len(matches) != 1:
        return None
      roles.append(matches[0])
    patch, qkv, out, norm, up, down, words, query = roles
    if len(join.inputs) != 3 or len(self.parents(join)) != 3:
      return False
    text, mask, features = self.parents(join)
    # An image and a video mask have identical shape. Verify the token
    # comparison on the mask port, independently of the embedding lookup.
    mask_branch = self.ancestors(mask, set())
    comparisons = [self.nodes[i] for i in mask_branch if self.nodes[i].op == "aten.eq.Scalar"]
    if len(comparisons) != 1 or "arg_1" not in comparisons[0].attrs:
      return None
    test = comparisons[0]
    if test.attrs["arg_1"] != str(image_token_id) or self.parents(test) != [
      self.nodes[inputs["input_ids"]]
    ]:
      return False
    chain = [self.nodes[inputs["pixel_values"]], patch, qkv, out, norm, up, down, features]
    return (
      text.id == words.id
      and inputs["input_ids"] in self.ancestors(words, set())
      and all(a.id in self.ancestors(b, {a.id}) for a, b in pairwise(chain))
      and join.id in self.ancestors(query, {join.id, words.id})
    )

  def injection(self, image_token_id: int | None) -> bool | None:
    inputs = {n.label: n.id for n in self.nodes.values() if n.kind == "input"}
    joins = [n for n in self.nodes.values() if n.op == "aten.masked_scatter.default"]
    if len(joins) != 1:
      return None
    join = joins[0]
    if "pixel_values" in inputs:
      return self.visual_merger(inputs, join, image_token_id)
    roles = ("inputs_embeds", "image_mask", "image_embeds")
    if not all(k in inputs for k in roles):
      return None
    if not any(
      join.id in self.ancestors(n, set())
      for w, n in self.by_weight.items()
      if w.endswith(".self_attn.q_proj.weight")
    ):
      return None
    return len(join.inputs) == 3 and all(
      t.source_node_id in self.nodes
      and inputs[k] in self.ancestors(self.nodes[t.source_node_id], set())
      for t, k in zip(join.inputs, roles, strict=True)
    )


def check_paths(graph: GraphIR, *, image_token_id: int | None = None) -> dict[str, str]:
  """Require all observed blocks to agree. Missing and opaque paths cannot pass."""
  paths = _Paths(graph)
  family = graph.model.model_type
  dense = family in {"qwen2", "qwen3", "llama"}

  def blocks(suffix, supported):
    if not supported:
      return []
    prefixes = [w.removesuffix(suffix) for w in paths.by_weight if w.endswith("." + suffix)]
    return prefixes if len(prefixes) == graph.layer_folding.traced_num_layers else []

  return {
    "pre_norm_residual": _status(
      paths.residual(p) for p in blocks("input_layernorm.weight", dense)
    ),
    "swiglu": _status(paths.swiglu(p + "mlp.") for p in blocks("mlp.gate_proj.weight", dense)),
    "expert_routing": _status(
      paths.routing(w.removesuffix("gate.weight"))
      for w in paths.by_weight
      if w.endswith(".mlp.gate.weight")
    ),
    "cross_attention": _status(
      paths.attention(p + "encoder_attn.")
      for p in blocks("encoder_attn.q_proj.weight", family == "whisper")
    ),
    "visual_injection": _status([paths.injection(image_token_id)]),
    "qkv_rope": _status(
      paths.attention(p + "self_attn.")
      for p in blocks("self_attn.q_proj.weight", dense or family == "qwen3_moe")
    ),
  }
