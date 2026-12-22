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
    self.family = graph.model.model_type
    self.depth = graph.layer_folding.traced_num_layers
    self.nodes = {n.id: n for n in graph.nodes}
    weights = {w.id: w for w in graph.weights}
    self.by_weight = {
      weights[t.weight_id].fqn: n for n in graph.nodes for t in n.inputs if t.weight_id in weights
    }
    # A tied LM head may supply the lifted weight for the embedding lookup.
    # Select the lookup by operation, even when the projection uses the same ID.
    self.tables = {
      name: n
      for n in graph.nodes
      if n.op in {"nn.Embedding", "aten.embedding.default"}
      for t in n.inputs
      if (weight := weights.get(t.weight_id))
      for name in (weight.fqn, *(weight.tied_aliases or ()))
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
    if cross:
      return True
    out = self.by_weight.get(prefix + "o_proj.weight")
    if out is None:
      return None
    # An earlier layer's SDPA is also an ancestor of this output. Follow
    # the local context through layout changes only, stopping at the first op.
    seen = set()
    while out.id not in seen:
      seen.add(out.id)
      parents = self.parents(out)
      if len(parents) != 1:
        return False
      out = parents[0]
      if out.op == "aten.scaled_dot_product_attention.default":
        return out.id == attn.id
      if out.op not in {
        "aten.reshape.default",
        "aten.view.default",
        "aten.transpose.int",
        "aten.contiguous.default",
        "aten.to.dtype",
        "aten.clone.default",
      }:
        return None if attn.id in self.ancestors(out, stops) else False
    return False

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

  def ports(self, node: OpNode, source: OpNode) -> set[int | None]:
    return {
      t.source_output_index
      for i in self.ancestors(node, {source.id})
      for t in self.nodes[i].inputs
      if t.source_node_id == source.id
    }

  def mla(self, prefix: str, decode: bool) -> bool | None:
    try:
      projection, norm, expansion = [
        self.by_weight[prefix + role + ".weight"]
        for role in ("kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj")
      ]
    except KeyError:
      return None
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") == prefix[:-1]]
    splits = [
      n
      for n in local
      if n.op == "aten.split_with_sizes.default" and self.parents(n) == [projection]
    ]
    heads = [n for n in local if n.op == "aten.scaled_dot_product_attention.default"]
    if len(splits) != 1 or len(heads) != 1:
      return None
    split, attn = splits[0], heads[0]
    if len(attn.inputs) < 3 or not self.parents(expansion):
      return False
    key = self.nodes.get(attn.inputs[1].source_node_id)
    values = self.nodes.get(attn.inputs[2].source_node_id)
    if (
      not key
      or key.op != "aten.new_empty.default"
      or not values
      or values.op != "aten.split_with_sizes.default"
    ):
      return None
    if attn.inputs[2].source_output_index != 1 or expansion.id not in self.ancestors(
      values, {projection.id}
    ):
      return False
    # expand_kv writes into two slices of one allocated key. The allocation
    # alone only describes shape and cannot prove either data dependency.
    writes = {}
    for node in local:
      if node.id == attn.id:
        break
      if node.op != "aten.copy_.default" or len(self.parents(node)) != 2:
        continue
      dest, src = self.parents(node)
      if dest.op == "aten.slice.Tensor" and self.parents(dest) == [key]:
        start = dest.attrs.get("arg_2")
        if start in writes or dest.attrs.get("arg_1") != "3":
          return False
        writes[start] = (src, node.inputs[1].source_output_index)
    if len(writes) != 2 or len(values.outputs) != 2 or len(values.outputs[0].shape) != 4:
      return False
    width = str(values.outputs[0].shape[-1])
    if writes.get("0") != (values, 0) or width not in writes:
      return False
    rotary = writes[width][0]
    if rotary.op != "aten.expand.default" or not self.parents(rotary):
      return False
    latent = self.parents(expansion)[0]
    rotated = self.parents(rotary)[0]
    if decode:
      index = prefix.split(".")[-3]
      for node, role in ((latent, "kv_latent"), (rotated, "k_rope")):
        pair = self.parents(node)
        if (
          node.op != "aten.cat.default"
          or len(pair) != 2
          or pair[0].kind != "input"
          or pair[0].label != f"past_{role}_{index}"
        ):
          return False
      latent, rotated = self.parents(latent)[1], self.parents(rotated)[1]
    if norm.id not in self.ancestors(latent, {split.id}) or self.ports(latent, split) != {0}:
      return False
    # V2 uses complex multiplication. The second type_as input gives only
    # a dtype and cannot stand in for a missing key data path.
    if rotated.op == "aten.type_as.default" and self.parents(rotated):
      rotated = self.parents(rotated)[0]
    if self.ports(rotated, split) != {1}:
      return False
    branch = [self.nodes[i] for i in self.ancestors(rotated, {split.id})]
    frequencies = {n.op for n in branch if n.namespace.endswith("rotary_emb")}
    if self.family == "deepseek_v2":
      return "aten.polar.default" in frequencies and {
        "aten.view_as_complex.default",
        "aten.view_as_real.default",
        "aten.mul.Tensor",
      } <= {n.op for n in branch if n.namespace.replace("/", ".") == prefix[:-1]}
    return {"aten.sin.default", "aten.cos.default"} <= frequencies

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

    root, marker, index = prefix.rstrip(".").rpartition("layers.")
    if not marker or not index.isdecimal() or int(index) >= self.depth:
      return None
    if int(index) == 0:
      table = self.tables.get(root + "embed_tokens.weight")
      if table is None:
        return None
      if skip != table.id:
        return False
    following = int(index) + 1
    target = f"layers.{following}.input_layernorm" if following < self.depth else "norm"
    norm = self.by_weight.get(root + target + ".weight")
    if norm is None:
      return None
    # A disconnected add anywhere in the graph cannot prove a live skip.
    end = self.norm_input(norm)
    return bool(end and adds(self.nodes[mid], out, skip) and adds(self.nodes[end], down, mid))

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

  def routing(self, prefix: str, total: OpNode) -> bool | None:
    router = self.by_weight[prefix + "gate.weight"]
    selected = [self.by_weight.get(prefix + "experts." + w) for w in ("gate_up_proj", "down_proj")]
    if any(not n or n.op != "aten.index.Tensor" for n in selected):
      return None
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".").startswith(prefix)]
    gather = None
    if self.family == "deepseek_v3":
      # Group selection also uses top-k. Only the final indices gather
      # probabilities from the original scores, before the correction bias.
      gathers = [n for n in local if n.op == "aten.gather.default"]
      if len(gathers) != 1:
        return None
      gather = gathers[0]
      if len(self.parents(gather)) != 2:
        return False
      scores, top = self.parents(gather)
      if top.op != "aten.topk.default":
        return None
      if (
        scores.op != "aten.sigmoid.default"
        or router.id not in self.ancestors(scores, {router.id})
        or scores.id not in self.ancestors(top, {scores.id})
        or gather.inputs[1].source_output_index != 1
      ):
        return False
    else:
      tops = [n for n in local if n.op == "aten.topk.default"]
      if len(tops) != 1:
        return None
      top = tops[0]
    if router.id not in self.ancestors(top, {router.id}):
      return False

    # Top-k output 0 carries probabilities, output 1 addresses both expert banks.
    if any(self.ports(n, top) != {1} for n in selected):
      return False
    terms = self.parents(total)
    if len(terms) != 1 or terms[0].op != "aten.mul.Tensor":
      return False
    factors = self.parents(terms[0])
    banks = {n.id for n in selected}
    if len(factors) != 2:
      return False
    for values, weights in (factors, factors[::-1]):
      if self.ports(values, top) != {1} or not banks <= self.ancestors(values, {top.id}):
        continue
      if gather is None:
        return self.ports(weights, top) == {0}
      sources = banks | {gather.id}
      return self.ancestors(weights, sources) & sources == {gather.id}
    return False

  def aggregation(self, prefix: str, total: OpNode) -> bool | None:
    gated = self.family == "qwen3_next"
    shared = prefix + ("shared_expert." if gated else "shared_experts.")
    valid = self.swiglu(shared)
    if not valid:
      return valid
    down = self.by_weight[shared + "down_proj.weight"]
    mlp = prefix.rstrip(".")
    adds = [n for n in self.nodes.values() if n.op == "aten.add.Tensor"]
    merges = [n for n in adds if n.namespace.replace("/", ".") == mlp]
    if len(merges) != 1:
      return None
    merge = merges[0]

    def origin(node):
      while node.op in {
        "aten.reshape.default",
        "aten.view.default",
        "aten.to.dtype",
        "aten.to.dtype_layout",
      } and self.parents(node):
        node = self.parents(node)[0]
      return node

    branches = [origin(n) for n in self.parents(merge)]
    if len(branches) != 2 or total not in branches:
      return False
    branches.remove(total)
    branch = branches[0]
    if gated:
      gate = self.by_weight.get(prefix + "shared_expert_gate.weight")
      if gate is None:
        return None
      factors = self.parents(branch)
      if not (
        branch.op == "aten.mul.Tensor"
        and len(factors) == 2
        and down in factors
        and any(n.op == "aten.sigmoid.default" and self.parents(n) == [gate] for n in factors)
      ):
        return False
    elif branch != down:
      return False
    return any(
      origin(n) == merge
      for add in adds
      if add.namespace.replace("/", ".") == mlp.removesuffix(".mlp")
      for n in self.parents(add)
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

  # Dense blocks in a mixed stack have no router. Account for each sparse
  # representative independently, even when a weight label is missing.
  expected = {
    str(m.traced_layer_idx) for m in graph.layer_folding.mappings if m.archetype.endswith("|moe")
  }
  prefixes = [
    w.removesuffix("gate.weight") for w in paths.by_weight if w.endswith(".mlp.gate.weight")
  ]
  observed = {p.split(".")[-3] for p in prefixes}
  routing, aggregation = [], []
  if observed != expected or len(prefixes) != len(expected):
    routing.append(None)
    aggregation.append(None)
  for prefix in prefixes:
    sums = [
      n
      for n in graph.nodes
      if n.op == "aten.sum.dim_IntList" and n.namespace.replace("/", ".") == prefix + "experts"
    ]
    result = paths.routing(prefix, sums[0]) if len(sums) == 1 else None
    routing.append(result)
    if family in {"deepseek_v2", "deepseek_v3", "qwen3_next"}:
      aggregation.append(paths.aggregation(prefix, sums[0]) if result else result)

  return {
    "pre_norm_residual": _status(
      paths.residual(p) for p in blocks("input_layernorm.weight", dense)
    ),
    "swiglu": _status(paths.swiglu(p + "mlp.") for p in blocks("mlp.gate_proj.weight", dense)),
    "expert_routing": _status(routing),
    "shared_expert_aggregation": _status(aggregation),
    "cross_attention": _status(
      paths.attention(p + "encoder_attn.")
      for p in blocks("encoder_attn.q_proj.weight", family == "whisper")
    ),
    "visual_injection": _status([paths.injection(image_token_id)]),
    "mla_latent_rope": _status(
      paths.mla(p + "self_attn.", graph.trace.mode == "decode")
      for p in blocks(
        "self_attn.kv_a_proj_with_mqa.weight", family in {"deepseek_v2", "deepseek_v3"}
      )
    ),
    "qkv_rope": _status(
      paths.attention(p + "self_attn.")
      for p in blocks("self_attn.q_proj.weight", dense or family == "qwen3_moe")
    ),
  }
