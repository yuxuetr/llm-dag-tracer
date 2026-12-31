"""Conservative path checks on validated, operator-level GraphIR."""

import math
from collections.abc import Iterable
from functools import cached_property

from .schema import GraphIR, OpNode, TensorSpec, WeightSpec, check_qkv_clip

# Only these effective layer types run SDPA in their respective mixed stacks.
HYBRID_ATTENTION_TYPES = {
  "lfm2": "full_attention",
  "lfm2_moe": "full_attention",
  "bamba": "full_attention",
  "granitemoehybrid": "full_attention",
  "nemotron_h": "full_attention",
  "qwen3_next": "full_attention",
  "zamba": "hybrid",
}

# Full-width split-half RoPE, two pre-norm residuals and a gated SiLU MLP.
DENSE_ROTARY_FAMILIES = frozenset({"llama", "qwen2", "qwen3", "mistral"})
DENSE_DECODER_FAMILIES = DENSE_ROTARY_FAMILIES | {
  "falcon",
  "granite",
  "nemotron",
  "olmo",
  "olmo2",
  "olmo3",
  "phi",
  "phi3",
  "smollm3",
  "starcoder2",
}
PARTIAL_ROTARY_FAMILIES = frozenset(
  {"phi", "phi3", "bamba", "nemotron", "qwen3_next", "recurrent_gemma"}
)
FP32_EXPERT_ROUTERS = frozenset({"deepseek_v2", "deepseek_v3", "deepseek_v32", "dots1"})
LONGT5_ENCODER_ATTENTION = {
  "local": "LocalSelfAttention",
  "transient-global": "TransientGlobalSelfAttention",
}
TRANSLATION_BASES = {
  "bart": "BartModel",
  "marian": "MarianModel",
  "m2m_100": "M2M100Model",
  "pegasus_x": "PegasusXModel",
}

# These decoders project Q, K and V separately and expand KV by integer repetition.
SEPARATE_QKV_FAMILIES = frozenset(
  {
    "llama",
    "qwen2",
    "qwen3",
    "qwen3_moe",
    "granite",
    "granitemoe",
    "olmo",
    "olmo2",
    "olmoe",
    "olmo3",
    "dots1",
    "qwen2_moe",
    "smollm3",
    "starcoder2",
    "phi",
    "nemotron",
    "mistral",
    "mixtral",
  }
)


ROTARY_GRIDS = ("default", "llama3", "dynamic", "yarn", "longrope")


def gemma_rotary_span(denominator: int, head_dim: int) -> int:
  """Each even index below the frequency denominator rotates two channels."""
  span = denominator + denominator % 2
  if not 0 < span <= head_dim:
    raise ValueError("invalid RecurrentGemma rotary span")
  return span


def rotary_factors(params: dict, limit: int | None) -> tuple[float, float]:
  """Return the extension ratio and the multiplier applied to both trigonometric outputs."""
  kind = params.get("rope_type", "default")
  if kind not in ("dynamic", "yarn", "longrope"):
    return 1.0, 1.0
  context = limit if kind == "dynamic" else params.get("original_max_position_embeddings")
  if type(context) is not int or context < 1 or type(limit) is not int or limit < 1:
    raise ValueError("invalid rotary context")
  factor = params.get("factor")
  if factor is None and kind != "dynamic":
    factor = limit / context
  if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 1 <= factor < math.inf:
    raise ValueError("invalid rotary factor")
  if kind == "dynamic":
    return factor, 1.0
  if kind == "yarn":
    # Numeric zero selects the framework fallback. False must not count as zero.
    for key in ("mscale", "mscale_all_dim"):
      value = params.get(key)
      if value is not None and (type(value) not in (int, float) or not 0 <= value < math.inf):
        raise ValueError(f"invalid rotary {key}")
  scale = params.get("attention_factor")
  if scale is None:
    if kind == "longrope":
      if context <= 1 and factor > 1:
        raise ValueError("invalid LongRoPE context")
      scale = math.sqrt(1 + math.log(factor) / math.log(context)) if factor > 1 else 1.0
    else:
      gain = math.log(factor)
      a, b = params.get("mscale"), params.get("mscale_all_dim")
      if a and b:
        scale = (1 + 0.1 * a * gain) / (1 + 0.1 * b * gain)
      else:
        scale = 1 + 0.1 * gain
  if type(scale) not in (int, float) or not 0 < scale < math.inf:
    raise ValueError("invalid rotary attention factor")
  return factor, scale


def attention_module(family: str) -> str:
  if family == "recurrent_gemma":
    return "temporal_block"
  if family == "falcon":
    return "self_attention"
  if family == "nemotron_h":
    return "mixer"
  if family == "zamba":
    return "shared_transf.self_attn"
  return "self_attn"


def attention_output_name(family: str) -> str:
  if family in ("phi", "falcon"):
    return "dense"
  if family in ("lfm2", "lfm2_moe", "whisper") or family in TRANSLATION_BASES:
    return "out_proj"
  return "o_proj"


def weight_at_call(weight: WeightSpec, namespace: str) -> str:
  # Export can lift the last shared projection for every Zamba call.
  if weight.tied_aliases and "/shared_transf/" in namespace:
    prefix = namespace.replace("/", ".") + "."
    for alias in weight.tied_aliases:
      if alias.startswith(prefix):
        return alias
  return weight.fqn


def _status(results: Iterable[bool | None]) -> str:
  checks = list(results)
  if False in checks:
    return "mismatch"
  return "match" if checks and all(checks) else "unsupported"


_MASK_MIN = {
  "float16": "-65504.0",
  "bfloat16": "-3.3895313892515355e+38",
  "float32": "-3.4028234663852886e+38",
  "float64": "-1.7976931348623157e+308",
}


class _Paths:
  def __init__(self, graph: GraphIR, *, clip_qkv: float | None = None):
    self.graph = graph
    self.clip_qkv = clip_qkv
    self.model = graph.model
    self.trace = graph.trace
    self.family = graph.model.model_type
    self.depth = graph.layer_folding.traced_num_layers
    self.nodes = {n.id: n for n in graph.nodes}
    # An input ID alone cannot establish a dependency. Require a single edge
    # and both endpoint descriptors to agree before traversing that port.
    self.links: dict[tuple[str, int], OpNode] = {}
    seen = set()
    for edge in graph.edges:
      key = edge.dst_node, edge.dst_port
      if key in seen:
        self.links.pop(key, None)
        continue
      seen.add(key)
      src, dst = self.nodes.get(edge.src_node), self.nodes.get(edge.dst_node)
      if (
        src is None
        or dst is None
        or not 0 <= edge.src_port < len(src.outputs)
        or not 0 <= edge.dst_port < len(dst.inputs)
      ):
        continue
      out, t = src.outputs[edge.src_port], dst.inputs[edge.dst_port]
      if (
        t.role == out.role == "activation"
        and t.weight_id is out.weight_id is None
        and out.source_node_id is None
        and out.source_output_index is None
        and t.source_node_id == edge.src_node
        and t.source_output_index == edge.src_port
        and t.shape == edge.shape == out.shape
        and t.dtype == edge.dtype == out.dtype
      ):
        self.links[key] = src
    self.weights = {w.id: w for w in graph.weights}
    self.by_weight: dict[str, OpNode] = {}
    self.tables: dict[str, OpNode] = {}
    self.broken: set[str] = set()
    for node in graph.nodes:
      for port, t in enumerate(node.inputs):
        if t.source_node_id is not None or t.role == "activation":
          if (node.id, port) not in self.links:
            self.broken.add(node.id)
          continue
        weight = self.weights.get(t.weight_id) if t.weight_id is not None else None
        if (
          weight is None
          or t.source_output_index is not None
          or t.role != ("weight" if weight.kind == "param" else weight.kind)
          or t.shape != weight.shape
          or t.dtype != weight.dtype
        ):
          continue
        # A tied LM head may supply the lifted weight for the embedding lookup.
        if node.op in {"nn.Embedding", "aten.embedding.default"} and t.role == "weight":
          for name in (weight.fqn, *weight.tied_aliases):
            self.tables[name] = node
          if weight.fqn == "lm_head.weight" and weight.tied_aliases:
            continue
        self.by_weight[weight_at_call(weight, node.namespace)] = node

  def parents(self, node: OpNode) -> list[OpNode]:
    if node.id in self.broken:
      return []
    return [p for i in range(len(node.inputs)) if (p := self.links.get((node.id, i))) is not None]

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

  def phi3_slices(self, packed: OpNode) -> list[str]:
    n, kv, dim = self.model.num_attention_heads, self.model.num_key_value_heads, self.model.head_dim
    if not n or not kv or not dim or packed.op not in ("nn.Linear", "aten.linear.default"):
      return []
    total = (n + 2 * kv) * dim
    if len(packed.outputs) != 1 or packed.outputs[0].shape[2:] != [total]:
      return []
    # Match by interval, independent of node order. Torch uses INT64_MAX for an open end.
    slices = [
      op
      for op in self.nodes.values()
      if op.op == "aten.slice.Tensor" and self.parents(op) == [packed]
    ]
    if len(slices) != 3:
      return []
    result = []
    start = 0
    for heads in (n, kv, kv):
      end = start + heads * dim
      bounds = {"arg_1": "2", "arg_2": str(start), "arg_3": str(end if end < total else 2**63 - 1)}
      result.extend(
        op.id
        for op in slices
        if op.attrs == bounds
        and len(op.outputs) == 1
        and op.outputs[0].shape == [*packed.outputs[0].shape[:2], end - start]
      )
      start = end
    return result

  def falcon_linear(self, name: str) -> OpNode | None:
    # FalconLinear emits input @ weight.T, including for the square output.
    weight = self.by_weight.get(name + ".weight")
    if not weight or weight.op != "aten.numpy_T.default" or len(weight.inputs) != 1:
      return None
    ops = [
      n
      for n in self.nodes.values()
      if n.namespace.replace("/", ".") == name
      and n.op == "aten.matmul.default"
      and len(n.inputs) == 2
      and self.links.get((n.id, 1)) is weight
    ]
    return ops[0] if len(ops) == 1 else None

  def falcon_groups(self, prefix: str) -> list[str] | None:
    packed = self.falcon_linear(prefix + "query_key_value")
    n, kv, dim = self.model.num_attention_heads, self.model.num_key_value_heads, self.model.head_dim
    if packed is None or not n or not kv or not dim or n % kv:
      return None
    local = [op for op in self.nodes.values() if op.namespace.replace("/", ".") == prefix[:-1]]
    tokens = [self.trace.batch_size, self.trace.seq_len]
    for axes, requested in (
      ([n + 2 * kv, dim], [-1, dim]),
      ([kv, n // kv + 2, dim], [kv, -1, dim]),
    ):
      views = [op for op in local if op.op == "aten.view.default" and self.parents(op) == [packed]]
      if (
        len(views) != 1
        or len(views[0].inputs) != 1
        or len(views[0].outputs) != 1
        or views[0].outputs[0].shape != tokens + axes
      ):
        return None
      if views[0].attrs != {"arg_1": str(tokens + requested)}:
        return []
      packed = views[0]
    # Each group contains its queries and exactly one trailing K/V pair.
    selectors = [
      ("aten.slice.Tensor", {"arg_1": "3", "arg_2": "0", "arg_3": "-2"}),
      ("aten.select.int", {"arg_1": "3", "arg_2": "-2"}),
      ("aten.select.int", {"arg_1": "3", "arg_2": "-1"}),
    ]
    result = []
    for kind, attrs in selectors:
      matches = [
        op for op in local if op.op == kind and op.attrs == attrs and self.parents(op) == [packed]
      ]
      if len(matches) != 1:
        return []
      result.append(matches[0].id)
    queries = [
      op
      for op in local
      if op.op == "aten.flatten.using_ints"
      and op.attrs == {"arg_1": "-3", "arg_2": "-2"}
      and self.parents(op) == [self.nodes[result[0]]]
    ]
    if len(queries) != 1:
      return []
    result[0] = queries[0].id
    return result

  def zamba_input(self, prefix: str, projections: list[str]) -> bool:
    sources = [self.parents(self.nodes[i]) for i in projections]
    if len(sources[0]) != 1 or not all(p == sources[0] for p in sources):
      return False
    norm = sources[0][0]
    join = self.nodes.get(self.norm_input(norm) or "")
    hidden = self.model.hidden_size
    if (
      not hidden
      or norm.namespace.replace("/", ".") != prefix.removesuffix("self_attn.") + "input_layernorm"
      or not join
      or join.op != "aten.concatenate.default"
      or join.attrs != {"arg_1": "-1"}
      or [t.shape[2:] for t in join.inputs] != [[hidden], [hidden]]
      or [t.shape[2:] for t in join.outputs] != [[2 * hidden]]
      or len(self.parents(join)) != 2
    ):
      return False
    state, original = self.parents(join)
    index = int(prefix.split(".")[2])
    embedding = self.tables.get("model.embed_tokens.weight")
    if not embedding or original != embedding:
      return False
    if index == 0:
      return state == embedding
    previous = f"model/layers.{index - 1}"
    return state.op == "aten.add.Tensor" and state.namespace in (
      previous,
      previous + "/mamba_decoder",
    )

  def longrope_update(self, update: OpNode, positions: OpNode, width: int) -> bool:
    """Follow the actual in-place selection and both tables, including the lifted factors."""
    params = self.model.rope_scaling or {}
    if update.op != "aten.copy_.default" or len(update.inputs) != 2 or update.attrs:
      return False
    choice = self.source(update, 1)
    if choice.op != "aten.where.self" or len(choice.inputs) != 3 or choice.attrs:
      return False
    condition, extended, original = self.parents(choice)
    length = self.unary(condition, "gt.Scalar", params["original_max_position_embeddings"])
    maximum = self.unary(length, "add.Tensor", 1)
    if self.unary(maximum, "max.default") is not positions:
      return False
    for table in (extended, original):
      if (
        table.op != "aten.to.dtype_layout"
        or len(table.inputs) != 1
        or table.attrs != {"dtype": "float32", "layout": "torch.strided", "device": "meta"}
        or table.inputs[0].shape != [width // 2]
        or table.inputs[0].dtype != "float32"
      ):
        return False
    name = "model.rotary_emb.original_inv_freq"
    if (
      self.by_weight.get(name) is not original
      or original.inputs[0].name != name
      or original.inputs[0].role != "buffer"
    ):
      return False
    reciprocal = self.unary(self.source(extended), "mul.Tensor", 1.0)
    product = self.unary(reciprocal, "reciprocal.default")
    if product.op != "aten.mul.Tensor" or len(product.inputs) != 2 or product.attrs:
      return False
    factors, power = self.parents(product)
    if (
      factors.op != "aten.detach_.default"
      or factors.attrs
      or len(factors.inputs) != 1
      or factors.inputs[0].role != "constant"
      or not factors.inputs[0].name.startswith("model.rotary_emb.lifted_tensor_")
      or self.by_weight.get(factors.inputs[0].name) is not factors
      or factors.inputs[0].shape != [width // 2]
      or factors.inputs[0].dtype != "float32"
      or power.op != "aten.pow.Scalar"
      or len(power.inputs) != 1
      or params["rope_theta"] != self.model.rope_theta
      or power.attrs != {"arg_0": str(params["rope_theta"])}
    ):
      return False
    cast = self.unary(self.source(power), "div.Tensor", width)
    bins = self.unary(cast, "to.dtype", "float32")
    return (
      bins.op == "aten.arange.start_step"
      and not bins.inputs
      and bins.attrs
      == {
        "arg_0": "0",
        "arg_1": str(width),
        "arg_2": "2",
        "dtype": "int64",
        "device": "meta",
        "pin_memory": "False",
      }
    )

  def rotary_angles(
    self, angles: OpNode, rows: int, width: int, site: str = "model/rotary_emb"
  ) -> bool:
    """Require the shared phase to repeat one position-by-frequency product."""
    if (
      angles.op != "aten.cat.default"
      or angles.attrs != {"arg_1": "-1"}
      or len(angles.inputs) != 2
      or self.source(angles) is not self.source(angles, 1)
      or angles.namespace != site
      or len(angles.outputs) != 1
      or angles.outputs[0].shape != [rows, self.trace.seq_len, width]
      or angles.outputs[0].dtype != "float32"
    ):
      return False
    return self.rotary_product(self.source(angles), rows, width, site)

  @cached_property
  def rotary_device(self) -> str:
    # Live CPU MLA exports also create the decoder's position and mask ranges on CPU.
    if self.family in {"deepseek_v2", "deepseek_v3", "deepseek_v32"}:
      devices = {
        n.attrs.get("device")
        for n in self.nodes.values()
        if n.namespace == "model" and n.op == "aten.arange.default"
      }
      if devices == {"cpu"}:
        return "cpu"
    return "meta"

  @cached_property
  def decode_position(self) -> bool | None:
    # The placeholder can survive a change to the public DecodeWrapper arguments.
    names = [t.name for t in self.graph.inputs]
    if "position_ids" not in names:
      return None
    try:
      self.state_slot(self.graph, "input", "position_ids", [self.trace.batch_size, 1], "int64")
    except KeyError:
      return None
    except ValueError:
      return False
    return names[:3] == ["input_ids", "attention_mask", "position_ids"]

  def rotary_product(
    self, product: OpNode, rows: int, width: int, site: str = "model/rotary_emb"
  ) -> bool:
    length = self.trace.seq_len
    if product.op != "aten.mul.Tensor" or product.attrs or len(product.inputs) != 2:
      return False
    cast, freq = self.source(product), self.source(product, 1)
    position = self.unary(cast, "to.dtype", "float32")
    source = self.unary(position, "unsqueeze.default", 2)
    owner = freq
    if (self.model.rope_scaling or {}).get("rope_type") == "longrope":
      owner = self.source(freq)
      if not self.longrope_update(owner, source, width):
        return False
    name = site.replace("/", ".") + ".inv_freq"
    if self.family == "olmo3":
      # The full-model check binds the selected table to the original layer type.
      if len(owner.inputs) != 1:
        return False
      name = owner.inputs[0].name
      if name not in (
        "model.rotary_emb.full_attention_inv_freq",
        "model.rotary_emb.sliding_attention_inv_freq",
      ):
        return False
    if (
      self.by_weight.get(name) is not owner
      or freq.op != "aten.to.device"
      or freq.attrs != {"arg_1": self.rotary_device, "arg_2": "float32"}
      or len(freq.inputs) != 1
      or owner.inputs[0].name != name
      or owner.inputs[0].role != "buffer"
      or owner.inputs[0].shape != [width // 2]
      or owner.inputs[0].dtype != "float32"
    ):
      return False
    for node, shape in (
      (freq, [width // 2]),
      (cast, [rows, length, 1]),
      (product, [rows, length, width // 2]),
    ):
      if (
        node.namespace != site
        or len(node.outputs) != 1
        or node.outputs[0].shape != shape
        or node.outputs[0].dtype != "float32"
      ):
        return False
    if (
      (self.family == "recurrent_gemma" and position.namespace != site)
      or position.inputs[0].dtype != "int64"
      or position.inputs[0].shape != [rows, length]
    ):
      return False
    if self.trace.mode == "decode":
      # OCR and SVG parent replays derive positions from the physical KV history.
      if self.family == "deepseek_vl_v2" and self.model.resolved_class == "ParentReplay":
        return self.implicit_positions(source, self.trace.cache_len)
      return source is self.slot("input", "position_ids")
    return self.implicit_positions(source)

  def implicit_positions(self, source: OpNode, past: int = 0) -> bool:
    length = self.trace.seq_len
    offset = self.unary(source, "unsqueeze.default", 0)
    # Bamba builds the prefill range directly without adding a cache offset.
    start = offset if self.family == "bamba" else self.unary(offset, "add.Tensor", past)
    return (
      start.op == "aten.arange.default"
      and not start.inputs
      and start.attrs == {"arg_0": str(length), "device": self.rotary_device, "pin_memory": "False"}
      and len(start.outputs) == 1
      and start.outputs[0].shape == [length]
      and start.outputs[0].dtype == "int64"
    )

  def kv_before_repeat(self, attn: OpNode, port: int, kv: int) -> OpNode:
    """Recover the unexpanded KV heads consumed by this exact SDPA port."""
    batch, heads, length, width = attn.inputs[port].shape
    if (
      kv <= 0
      or heads < kv
      or heads % kv
      or heads != self.model.num_attention_heads
      or batch != self.trace.batch_size
      or width != self.model.head_dim
    ):
      raise ValueError("invalid KV grouping")
    node = self.source(attn, port)
    if heads == kv:
      return node
    expand = self.unary(node, "reshape.default", [batch, heads, length, width])
    repeated = [batch, kv, heads // kv, length, width]
    insert = self.unary(expand, "expand.default", repeated)
    source = self.unary(insert, "unsqueeze.default", 2)
    for step, shape in (
      (node, repeated),
      (expand, [batch, kv, 1, length, width]),
      (insert, [batch, kv, length, width]),
    ):
      if step.inputs[0].shape != shape or step.inputs[0].dtype != attn.inputs[port].dtype:
        raise ValueError("wrong KV expansion")
    return source

  def current_kv(self, attn: OpNode, port: int, prefix: str) -> OpNode:
    """Separate the new K/V from the ordered cache update before checking its projection."""
    kv = self.model.num_key_value_heads
    update = self.kv_before_repeat(attn, port, kv or 0)
    batch, _, total, width = attn.inputs[port].shape
    length = self.trace.seq_len
    if self.trace.mode == "prefill":
      if total != length:
        raise ValueError("wrong prefill length")
      return update
    # Sliding layers can retain fewer positions than the absolute cache offset.
    index = prefix.split(".")[2]
    role = "key" if port == 1 else "value"
    if (
      not length <= total <= length + self.trace.cache_len
      or update.op != "aten.cat.default"
      or update.attrs != {"arg_1": "-2"}
      or len(update.inputs) != 2
      or len(update.outputs) != 1
      or update.inputs[0].shape != [batch, kv, total - length, width]
      or update.inputs[1].shape != [batch, kv, length, width]
      or any(t.dtype != attn.inputs[port].dtype for t in update.inputs)
      or self.source(update) is not self.slot("input", f"past_{role}_{index}")
    ):
      raise ValueError("wrong KV update")
    return self.source(update, 1)

  def state_slot(
    self, graph: GraphIR, kind: str, name: str, shape: list[int], dtype: str
  ) -> OpNode:
    slot = self.slot(kind, name)
    boundary = graph.inputs if kind == "input" else graph.outputs
    expected = TensorSpec(name=name, shape=shape, dtype=dtype)
    if (
      slot.outputs != [expected]
      or [t for t in boundary if t.name == name] != [expected]
      or len(slot.inputs) != (0 if kind == "input" else 1)
      or (slot.inputs and (slot.inputs[0].shape != shape or slot.inputs[0].dtype != dtype))
    ):
      raise ValueError(name)
    return slot

  def retained_update(
    self, graph: GraphIR, update: OpNode, label: str, kv: int, width: int, window: int | None = None
  ) -> OpNode:
    """The next decode must receive the same update used by this attention call."""
    batch, past = self.trace.batch_size, self.trace.cache_len
    before = past if window is None else min(past, window - 1)
    after = past + 1 if window is None else min(past + 1, window - 1)
    dtype = self.model.dtype
    previous = self.state_slot(graph, "input", "past_" + label, [batch, kv, before, width], dtype)
    present = self.state_slot(graph, "output", "present_" + label, [batch, kv, after, width], dtype)
    saved = self.source(present)
    if window is not None:
      saved = self.unary(saved, "slice.Tensor", 2, 1 - window, 2**63 - 1)
    if (
      self.trace.seq_len != 1
      or saved is not update
      or update.op != "aten.cat.default"
      or update.attrs != {"arg_1": "-2"}
      or len(update.inputs) != 2
      or len(update.outputs) != 1
      or update.outputs[0].shape != [batch, kv, before + 1, width]
      or update.outputs[0].dtype != dtype
      or self.source(update) is not previous
      or update.inputs[1].shape != [batch, kv, 1, width]
      or update.inputs[1].dtype != dtype
    ):
      raise ValueError(label)
    return self.source(update, 1)

  def retained_kv(
    self, graph: GraphIR, attn: OpNode, idx: int, kv: int, window: int | None
  ) -> bool:
    try:
      for port, role in ((1, "key"), (2, "value")):
        width = attn.inputs[port].shape[-1]
        update = self.kv_before_repeat(attn, port, kv)
        self.retained_update(graph, update, f"{role}_{idx}", kv, width, window)
    except (KeyError, ValueError, IndexError):
      return False
    return True

  def projected_head(
    self, prefix: str, port: int, projection: OpNode, head: OpNode, dtype: str
  ) -> bool:
    """Check the actual token/head permutation even when the two extents agree."""
    heads = self.model.num_key_value_heads if port else self.model.num_attention_heads
    width = self.model.head_dim
    if not heads or not width or min(heads, width) <= 0:
      return False
    batch, length = self.trace.batch_size, self.trace.seq_len
    tokens = [batch, length]
    role = "qkv"[port]

    def matches(node, shape):
      return (
        len(node.outputs) == 1 and node.outputs[0].shape == shape and node.outputs[0].dtype == dtype
      )

    def before_norm(node, suffix):
      name = prefix + role + suffix
      weight = self.by_weight[name + ".weight"]
      if self.family == "qwen3" and node is not weight:
        raise ValueError(name)
      source = self.nodes[self.norm_input(node) or ""]
      if node.namespace.replace("/", ".") != name or weight.id not in self.ancestors(
        node, {source.id, weight.id}
      ):
        raise ValueError(name)
      return source

    view = self.unary(head, "transpose.int", 1, 2)
    if not matches(head, [batch, heads, length, width]) or not matches(
      view, tokens + [heads, width]
    ):
      return False
    if self.family == "falcon":
      return view is projection
    if port != 2:
      if self.family in ("qwen3", "qwen3_moe", "qwen3_next", "dots1"):
        view = before_norm(view, "_norm")
      elif self.family in ("lfm2", "lfm2_moe"):
        view = before_norm(view, "_layernorm")
    source = self.unary(view, "view.default", [batch, length, -1, width])
    if not matches(view, tokens + [heads, width]):
      return False
    if self.family == "qwen3_next" and port == 0:
      if source.op != "aten.chunk.default" or view.inputs[0].source_output_index != 0:
        return False
      # gated_context checks both chunk outputs and the independent gate branch.
      return (
        self.unary(self.source(source), "view.default", [batch, length, -1, 2 * width])
        is projection
      )
    if self.family in ("olmo", "olmoe") and self.clip_qkv is not None:
      # OLMoE clips the flat normalized Q/K and the unnormalized V.
      check_qkv_clip(self.family, self.clip_qkv)
      if not matches(source, tokens + [heads * width]) or source.namespace != head.namespace:
        return False
      source = self.unary(source, "clamp_.default", -self.clip_qkv, self.clip_qkv)
    if port != 2 and self.family in ("olmo2", "olmo3", "olmoe"):
      source = before_norm(source, "_norm")
    return source is projection and matches(projection, tokens + [heads * width])

  def partial_rotation(
    self, current: OpNode, head: OpNode, port: int, prefix: str
  ) -> tuple[OpNode, OpNode]:
    """Return the sum and its input only after proving the untouched suffix."""
    factor = (self.model.rope_scaling or {}).get("partial_rotary_factor")
    width = self.model.head_dim
    if not width or factor is None or type(factor) not in (int, float) or not 0 < factor <= 1:
      raise ValueError("invalid partial rotary factor")
    size = int(width * factor)
    if self.family == "recurrent_gemma":
      size = gemma_rotary_span(size, width)
    if (
      not size
      or size % 2
      or current.op != "aten.cat.default"
      or len(current.inputs) != 2
      or current.attrs != {"arg_1": "-1"}
      or len(current.outputs) != 1
      or current.outputs[0].shape != head.outputs[0].shape
      or current.outputs[0].dtype != head.outputs[0].dtype
      or current.inputs[0].shape != [*head.outputs[0].shape[:-1], size]
    ):
      raise ValueError("wrong partial rotary join")
    if self.family == "phi":
      norm = self.by_weight.get(prefix + "qk"[port] + "_layernorm.weight")
      if norm is not None:
        if self.norm_input(norm) != head.id:
          raise ValueError("wrong Phi rotary input")
        head = norm
    join, tail = self.parents(current)
    if (
      self.unary(tail, "slice.Tensor", 3, size, 2**63 - 1) is not head
      or current.inputs[1].shape != [*current.outputs[0].shape[:-1], width - size]
      or current.inputs[1].dtype != current.outputs[0].dtype
    ):
      raise ValueError("wrong partial rotary suffix")
    # At full width export elides the prefix slice but keeps an empty suffix.
    if size < width:
      first = self.source(self.source(join))
      if self.unary(first, "slice.Tensor", 3, 0, size) is not head:
        raise ValueError("wrong partial rotary prefix")
      head = first
    return join, head

  def split_half_rotation(
    self, join: OpNode, head: OpNode, slot: int = 0, *, axis: int = 1
  ) -> bool:
    """Bind both products and both half slices to the same head output port."""
    if slot >= len(head.outputs) or len(head.outputs[slot].shape) != 4:
      return False
    full = head.outputs[slot].shape
    d = full[-1]
    batch, length = self.trace.batch_size, self.trace.seq_len
    if d <= 0 or d % 2 or full[0] != batch or full[3 - axis] != length:
      return False
    half = [*full[:-1], d // 2]
    dtype = head.outputs[slot].dtype
    # OLMo keeps both factors and the sum in float32 and casts the resulting heads back.
    olmo = self.family in ("olmo", "olmo2", "olmo3")
    compute = "float32" if olmo else dtype

    def matches(node, shape, expected=dtype):
      return (
        len(node.outputs) == 1
        and node.outputs[0].shape == shape
        and node.outputs[0].dtype == expected
      )

    try:
      if olmo:
        if not matches(join, full):
          return False
        join = self.unary(join, "to.dtype", dtype)
      if not self.unit_add(join):
        return False
      plain, rotated = self.parents(join)
      for product in (plain, rotated):
        if product.op != "aten.mul.Tensor" or product.attrs or len(product.inputs) != 2:
          return False
      x, cos = self.parents(plain)
      cat, sin = self.parents(rotated)
      if cat.op != "aten.cat.default" or cat.attrs != {"arg_1": "-1"} or len(cat.inputs) != 2:
        return False
      neg, left = self.parents(cat)
      right = self.unary(neg, "neg.default")
      if (
        self.unary(left, "slice.Tensor", 3, 0, d // 2) is not x
        or self.unary(right, "slice.Tensor", 3, d // 2, 2**63 - 1) is not x
        or not all(matches(node, half) for node in (neg, left, right))
        or any(node.inputs[0].source_output_index != slot for node in (left, right, plain))
        or not matches(cat, full)
        or not all(matches(node, full, compute) for node in (plain, rotated, join))
      ):
        return False
      if x is not head:
        return False

      rows = batch if self.trace.mode == "decode" else 1
      broadcast = [rows, length, d]
      broadcast.insert(axis, 1)
      angles = []
      owner = "transformer/rotary_emb" if self.family == "falcon" else "model/rotary_emb"
      params = self.model.rope_scaling or {}
      if self.family == "recurrent_gemma":
        if params.get("rope_type") != "default":
          return False
        owner = head.namespace + "/rotary_emb"
      known = params.get("rope_type", "default") in ROTARY_GRIDS
      for factor, op in ((cos, "cos.default"), (sin, "sin.default")):
        cast = self.unary(factor, "unsqueeze.default", axis)
        scaled = cast if olmo else self.unary(cast, "to.dtype", dtype)
        if (
          not matches(factor, broadcast, compute)
          or not matches(cast, [rows, length, d], compute)
          or scaled.op != "aten.mul.Tensor"
          or len(scaled.inputs) != 1
        ):
          return False
        # OLMo 3 selects a separate scale per layer type in _check_olmo3_rotary.
        if known and self.family != "olmo3":
          _, scale = rotary_factors(params, self.model.max_position_embeddings)
          trig = self.unary(scaled, "mul.Tensor", scale)
        else:
          trig = self.source(scaled)
        angles.append(self.unary(trig, op))
        if any(
          node.namespace != owner or not matches(node, [rows, length, d], "float32")
          for node in (scaled, trig)
        ):
          return False
      if angles[0] is not angles[1]:
        return False
      if known:
        return self.rotary_angles(angles[0], rows, d, owner)
    except (KeyError, ValueError):
      return False
    return True

  def attention(self, prefix: str, *, use_rope: bool = True) -> bool | None:
    if self.trace.mode == "decode" and use_rope and not self.decode_position:
      return self.decode_position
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
    if self.family == "falcon":
      groups = self.falcon_groups(prefix)
      if groups is None:
        return None
      if not groups:
        return False
      projections = groups
    elif self.family == "phi3":
      packed = self.by_weight.get(prefix + "qkv_proj.weight")
      if packed is None:
        return None
      projections = self.phi3_slices(packed)
      if len(projections) != 3:
        return False
    else:
      weights = [prefix + role + "_proj.weight" for role in "qkv"]
      if not all(w in self.by_weight for w in weights):
        return None
      projections = [self.by_weight[w].id for w in weights]
    if self.family == "zamba" and not self.zamba_input(prefix, projections):
      return False
    stops = set(projections)
    if len(attn.inputs) < 3:
      return False
    for port, expected in enumerate(projections):
      source = self.links.get((attn.id, port))
      if source is None:
        return False
      branch = self.ancestors(source, stops)
      if branch & stops != {expected}:
        return False
      try:
        current = self.current_kv(attn, port, prefix) if port else source
        head = self.unique(
          self.nodes[i]
          for i in branch
          if self.nodes[i].namespace == attn.namespace and self.nodes[i].op == "aten.transpose.int"
        )
        if not self.projected_head(
          prefix, port, self.nodes[expected], head, attn.inputs[port].dtype
        ):
          return False
        if use_rope and port != 2 and self.family in PARTIAL_ROTARY_FAMILIES:
          current, head = self.partial_rotation(current, head, port, prefix)
          if self.family == "recurrent_gemma" and head.namespace != attn.namespace:
            return False
      except (KeyError, ValueError):
        return False
      rotary = {self.nodes[i].op for i in branch if self.nodes[i].namespace.endswith("rotary_emb")}
      if port == 2 or not use_rope:
        if rotary or current is not head:
          return False
      elif self.family == "falcon" and not rotary:
        # The standalone graph may use ALiBi in place of RoPE.
        return None
      elif not self.split_half_rotation(current, head):
        return False
    return self.attention_output(prefix, attn)

  def decoder_residual(self, join: OpNode, skip: OpNode, branch: OpNode) -> None:
    if not self.unit_add(join) or self.source(join) is not skip or join.id not in self.logits_path:
      raise ValueError(join.id)
    drop = self.source(join, 1)
    if (
      drop.op != "aten.dropout.default"
      or len(drop.inputs) != 1
      or drop.attrs.get("arg_2") != "False"
      or self.source(drop) is not branch
    ):
      raise ValueError(drop.id)

  def prenorm_decoder_residuals(self, base: str, i: int, hidden: int) -> None:
    layer = f"{base}.layers.{i}."
    following = (
      f"{base}.layers.{i + 1}.self_attn_layer_norm" if i + 1 < self.depth else f"{base}.layer_norm"
    )
    # Whisper, M2M100 and Pegasus-X use the framework default epsilon.
    skip = self.layer_norm(layer + "self_attn_layer_norm", hidden, 1e-5)
    for site, branch in (
      (layer + "encoder_attn_layer_norm", "self_attn.out_proj"),
      (layer + "final_layer_norm", "encoder_attn.out_proj"),
      (following, "fc2"),
    ):
      # The next call checks its own Q/K/V input norm. A missing Q edge there
      # must not turn this block's valid residual into a contradiction.
      if site == following and i + 1 < self.depth:
        join = self.source(self.by_weight[site + ".weight"])
      else:
        join = self.layer_norm(site, hidden, 1e-5)
      bias = branch == "fc2" or self.family != "pegasus_x"
      self.decoder_residual(join, skip, self._condition_linear(layer + branch, bias=bias))
      skip = join
    if (
      self.source(self._condition_linear(layer + "fc1"))
      is not self.by_weight[layer + "final_layer_norm.weight"]
    ):
      raise ValueError(layer)

  def whisper_mask(self, attn: OpNode) -> bool:
    """Check causal order and the segment boundaries derived from decoder positions."""
    batch, length = self.trace.batch_size, self.trace.seq_len
    past = self.trace.cache_len if self.trace.mode == "decode" else 0
    keys = length + past
    mask = attn.inputs[3]
    if mask.dtype != "bool" or mask.shape != [batch, 1, length, keys]:
      return False
    embedding = self.by_weight["model.decoder.embed_positions.weight"]
    ids = self.source(embedding, 1)
    offset = self.unary(self.unary(ids, "repeat.default", [batch, 1]), "unsqueeze.default", 0)
    device = self.source(offset).attrs.get("device")
    if device not in ("cpu", "meta"):
      return False

    def read(node, op, count, **attrs):
      if node.op != "aten." + op or len(node.inputs) != count or node.attrs != attrs:
        raise ValueError(node.id)
      return [self.source(node, j) for j in range(count)]

    def boolean(node):
      (value,) = read(
        node, "to.dtype_layout", 1, dtype="bool", layout="torch.strided", device=device
      )
      return value

    def positions(node, axes, size, start=None):
      for axis in reversed(axes):
        node = self.unary(node, "unsqueeze.default", axis)
      if start is not None:
        node = self.unary(node, "add.Tensor", start)
      read(node, "arange.default", 0, arg_0=str(size), device=device, pin_memory="False")

    positions(offset, (), length, past)
    joined = self.unary(self.source(attn, 3), "expand.default", [batch, -1, length, keys])
    if self.trace.mode == "decode":
      key, query = read(joined, "le.Tensor", 2)
      positions(key, (0, 1, 2), keys, 0)
      positions(query, (0, 1, 3), length, past)
      return True
    limits, segments = read(joined, "__and__.Tensor", 2)
    seed, order = read(limits, "__and__.Tensor", 2)
    key, query = read(boolean(order), "le.Tensor", 2)
    table, rows, col = read(key, "index.Tensor", 3)
    if self.unary(table, "expand.default", [batch, -1]) is not ids:
      return False
    row = self.source(query, 2)
    if read(query, "index.Tensor", 3) != [table, rows, row]:
      return False
    positions(rows, (1, 2, 3), batch)
    positions(row, (0, 1, 3), length, 0)
    positions(col, (0, 1, 2), length, 0)
    if read(seed, "new_ones.default", 1, arg_1="[]", dtype="bool", pin_memory="False") != [row]:
      return False
    left, right = read(boolean(segments), "eq.Tensor", 2)
    groups = self.source(left)
    if read(left, "index.Tensor", 3) != [groups, rows, row] or read(right, "index.Tensor", 3) != [
      groups,
      rows,
      col,
    ]:
      return False
    change = self.unary(groups, "cumsum.default", -1)
    diff = self.unary(change, "ne.Scalar", 1)
    values, previous = read(diff, "diff.default", 2, arg_1="1", arg_2="-1")
    first = self.unary(previous, "sub.Tensor", 1)
    if length > 1:
      first = self.unary(first, "slice.Tensor", 1, 0, 1)
    return values is ids and first is ids

  @cached_property
  def decoder_base(self) -> str:
    if (
      self.family in TRANSLATION_BASES
      and self.model.resolved_class == TRANSLATION_BASES[self.family]
    ):
      return "decoder"
    return "model.decoder"

  @cached_property
  def decoder_device(self) -> str | None:
    devices = {
      n.attrs.get("device")
      for n in self.nodes.values()
      if n.namespace.replace("/", ".") == self.decoder_base and n.op == "aten.arange.default"
    }
    return next(iter(devices)) if devices in ({"cpu"}, {"meta"}) else None

  def translation_mask(self, attn: OpNode, frames: int, cross: bool) -> bool:
    base = self.decoder_base
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    past = self.trace.cache_len if self.trace.mode == "decode" and not cross else 0
    frames += past
    mask = attn.inputs[3]
    if not self.decoder_device or mask.dtype != "bool" or mask.shape != [batch, 1, tokens, frames]:
      return False
    valid = self.unary(self.source(attn, 3), "expand.default", [batch, -1, tokens, frames])

    def positions(node, axes, length, offset):
      for axis in reversed(axes):
        node = self.unary(node, "unsqueeze.default", axis)
      start = self.unary(node, "add.Tensor", offset)
      return (
        start.op == "aten.arange.default"
        and not start.inputs
        and start.namespace.replace("/", ".") == base
        and start.attrs
        == {"arg_0": str(length), "device": self.decoder_device, "pin_memory": "False"}
      )

    if cross:
      # No encoder padding is supplied. Every query sees all memory keys.
      return positions(self.unary(valid, "ge.Scalar", 0), (0, 1, 3), tokens, 0)
    if valid.op != "aten.le.Tensor" or valid.attrs or len(valid.inputs) != 2:
      return False
    if not positions(self.source(valid), (0, 1, 2), frames, 0) or not positions(
      self.source(valid, 1), (0, 1, 3), tokens, past
    ):
      return False
    if self.family == "m2m_100":
      return True
    table = self.by_weight[base + ".embed_positions.weight"]
    ids = self.source(table, 1)
    if self.family == "bart":
      ids = self.unary(ids, "add.Tensor", 2)
    return table.id in self.logits_path and positions(
      ids, (0,) if self.family == "bart" else (), tokens, past
    )

  def seq2seq_kv(self, head: OpNode, bank: str, layout: list[int], cross: bool) -> OpNode | None:
    """Cross K/V are fixed. Self attention must read and return the same append."""
    dtype = self.model.dtype
    current = None
    if cross:
      bank = "cross_" + bank
    else:
      batch, heads, _, width = layout
      past = self.trace.cache_len
      total = [batch, heads, past + 1, width]
      present = self.state_slot(self.graph, "output", "present_" + bank, total, dtype)
      if (
        self.source(present) is not head
        or head.op != "aten.cat.default"
        or head.attrs != {"arg_1": "-2"}
        or len(head.inputs) != 2
      ):
        raise ValueError(bank)
      head, current = self.source(head), self.source(head, 1)
      layout = [batch, heads, past, width]
    slot = self.state_slot(self.graph, "input", "past_" + bank, layout, dtype)
    if (
      head.op != "aten.cat.default"
      or head.attrs != {"arg_1": "-2"}
      or len(head.inputs) != 2
      or self.source(head, 1) is not slot
      or len(head.outputs) != 1
      or head.outputs[0].shape != layout
      or head.outputs[0].dtype != dtype
    ):
      raise ValueError(bank)
    empty = self.source(head)
    if (
      empty.op != "aten.detach_.default"
      or empty.attrs
      or len(empty.inputs) != 1
      or len(empty.outputs) != 1
      or empty.outputs[0].shape != [0]
      or empty.outputs[0].dtype != dtype
    ):
      raise ValueError(bank)
    seed = empty.inputs[0]
    constant = self.weights[seed.weight_id or ""]
    if (
      seed.role != "constant"
      or seed.shape != [0]
      or seed.dtype != dtype
      or self.by_weight[constant.fqn] is not empty
    ):
      raise ValueError(bank)
    return current

  def additive_mask(self, mask: OpNode, stack: str, frames: int, cross: bool) -> None:
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    dtype = self.model.dtype
    lower = _MASK_MIN[dtype]
    if (
      mask.op != "aten.where.ScalarOther" or mask.attrs != {"arg_2": lower} or len(mask.inputs) != 2
    ):
      raise ValueError(mask.id)
    zeros = self.source(mask, 1)
    device = zeros.attrs.get("device")
    if (
      device not in ("cpu", "meta")
      or zeros.op != "aten.zeros.default"
      or zeros.inputs
      or zeros.attrs != {"arg_0": "[]", "device": device, "dtype": dtype, "pin_memory": "False"}
    ):
      raise ValueError(zeros.id)

    def positions(node, axes, size, offset):
      for axis in reversed(axes):
        node = self.unary(node, "unsqueeze.default", axis)
      if offset is not None:
        node = self.unary(node, "add.Tensor", offset)
      if (
        node.op != "aten.arange.default"
        or node.inputs
        or node.namespace.replace("/", ".") != stack
        or node.attrs != {"arg_0": str(size), "device": device, "pin_memory": "False"}
      ):
        raise ValueError(node.id)

    def boolean(node):
      if (
        node.op != "aten.to.dtype_layout"
        or len(node.inputs) != 1
        or node.attrs != {"dtype": "bool", "layout": "torch.strided", "device": device}
      ):
        raise ValueError(node.id)
      return self.source(node)

    active = self.unary(self.source(mask), "expand.default", [batch, -1, tokens, frames])
    if cross:
      positions(self.unary(active, "ge.Scalar", 0), (0, 1, 3), tokens, 0)
      return
    if stack in ("decoder", "model.decoder"):
      key, query = self.binary(active, "le.Tensor")
    else:
      # Bidirectional encoder queries see exactly the selected row's non-padding keys.
      bounds, padding = self.binary(active, "__and__.Tensor")
      seed, allowed = self.binary(bounds, "__and__.Tensor")
      query = self.unary(boolean(allowed), "ge.Scalar", 0)
      if (
        seed.op != "aten.new_ones.default"
        or len(seed.inputs) != 1
        or self.source(seed) is not query
        or seed.attrs != {"arg_1": "[]", "dtype": "bool", "pin_memory": "False"}
      ):
        raise ValueError(seed.id)
      index = boolean(padding)
      if index.op != "aten.index.Tensor" or index.attrs or len(index.inputs) != 3:
        raise ValueError(index.id)
      port = self.state_slot(self.graph, "input", "attention_mask", [batch, tokens], "int64")
      if self.unary(self.source(index), "to.device", device, "bool") is not port:
        raise ValueError(index.id)
      positions(self.source(index, 1), (1, 2, 3), batch, None)
      key = self.source(index, 2)
    positions(key, (0, 1, 2), frames, 0)
    positions(query, (0, 1, 3), tokens, frames - tokens)

  def longt5_grid(self, delta: OpNode, block: int, dtype: str) -> bool:
    """Both the local mask and learned bias center queries on the middle block."""
    key, query = self.binary(delta, "sub.Tensor")
    grid = self.unary(key, "unsqueeze.default", 0)
    center = self.unary(query, "unsqueeze.default", 1)
    device = grid.attrs.get("device")
    return (
      self.unary(center, "slice.Tensor", 0, block, -block) is grid
      and grid.op == "aten.arange.default"
      and not grid.inputs
      and device in ("cpu", "meta")
      and grid.attrs
      == {"arg_0": str(3 * block), "dtype": dtype, "device": device, "pin_memory": "False"}
    )

  def t5_bucket_delta(
    self, table: OpNode, count: int, distance: int, decoder: bool, shape: list[int]
  ) -> OpNode:
    """Recover the distance shared by the direction, exact and logarithmic bins."""
    unary = self.unary
    if (
      len(table.inputs) != 2
      or table.inputs[0].shape != [count, self.model.num_attention_heads]
      or table.inputs[1].shape != shape
      or table.inputs[1].dtype != "int64"
    ):
      raise ValueError(table.id)
    bins = count if decoder else count // 2
    exact = bins // 2
    if not exact or distance <= exact:
      raise ValueError(table.id)
    indices = self.source(table, 1)
    if decoder:
      select = unary(indices, "add.Tensor", 0)
      sign = None
    else:
      direction, select = self.binary(indices, "add_.Tensor")
      high = unary(unary(direction, "add.Tensor", 0), "mul.Tensor", bins)
      sign = unary(unary(high, "to.dtype", "int64"), "gt.Scalar", 0)
    if select.op != "aten.where.self" or select.attrs or len(select.inputs) != 3:
      raise ValueError(table.id)
    small, size, large = (self.source(select, j) for j in range(3))
    if unary(small, "lt.Scalar", exact) is not size:
      raise ValueError(table.id)
    increment, cap = self.binary(large, "min.other")
    if (
      cap.op != "aten.full_like.default"
      or len(cap.inputs) != 1
      or self.source(cap) is not increment
      or cap.attrs != {"arg_1": str(bins - 1), "pin_memory": "False"}
    ):
      raise ValueError(table.id)
    fraction = unary(unary(increment, "add.Tensor", exact), "to.dtype", "int64")
    log = unary(
      unary(fraction, "mul.Tensor", bins - exact), "div.Tensor", math.log(distance / exact)
    )
    cast = unary(unary(log, "log.default"), "div.Tensor", exact)
    if unary(cast, "to.dtype", "float32") is not size:
      raise ValueError(table.id)
    if decoder:
      delta, zero = self.binary(unary(size, "neg.default"), "min.other")
      if (
        zero.op != "aten.zeros_like.default"
        or zero.attrs != {"pin_memory": "False"}
        or len(zero.inputs) != 1
        or self.source(zero) is not delta
      ):
        raise ValueError(table.id)
    else:
      delta = unary(size, "abs.default")
      if delta is not sign:
        raise ValueError(table.id)
    return delta

  def t5_buckets(
    self, table: OpNode, count: int, distance: int, decoder: bool, block: int = 0
  ) -> bool:
    """Recover key minus absolute query, then the exact and logarithmic regimes."""
    unary = self.unary
    tokens = block or self.trace.seq_len
    past = self.trace.cache_len if self.trace.mode == "decode" else 0
    frames = 3 * block if block else past + tokens
    delta = self.t5_bucket_delta(table, count, distance, decoder, [tokens, frames])
    if block:
      return self.longt5_grid(delta, block, "int64")
    key, query = self.binary(delta, "sub.Tensor")
    for node, length, axis in ((key, frames, 0), (unary(query, "add.Tensor", past), tokens, 1)):
      start = unary(node, "unsqueeze.default", axis)
      if (
        start.op != "aten.arange.default"
        or start.inputs
        or start.attrs.get("device") not in ("cpu", "meta")
        or start.attrs
        != {
          "arg_0": str(length),
          "device": start.attrs["device"],
          "dtype": "int64",
          "pin_memory": "False",
        }
      ):
        return False
    return True

  def t5_bias(self, cfg) -> bool | None:
    decoder = self.model.component == "decoder"
    if cfg is None:
      return None
    block = 0
    attention = "SelfAttention"
    if not decoder and self.family == "longt5":
      attention = LONGT5_ENCODER_ATTENTION.get(getattr(cfg, "encoder_attention_type", ""))
      if not attention:
        return None
      radius = getattr(cfg, "local_radius", None)
      if type(radius) is not int or radius < 0:
        return False
      block = radius + 1
    count = getattr(cfg, "relative_attention_num_buckets", None)
    distance = getattr(cfg, "relative_attention_max_distance", None)
    depth = getattr(cfg, "num_decoder_layers" if decoder else "num_layers", None)
    if count is None or distance is None or depth is None:
      return None
    plan = self.graph.layer_folding
    if (
      getattr(cfg, "model_type", None) != self.family
      or getattr(cfg, "num_heads", None) != self.model.num_attention_heads
      or any(type(v) is not int or v <= 0 for v in (count, distance, depth))
      or depth != plan.original_num_layers
      or depth != self.model.num_hidden_layers
      or self.depth != len(plan.mappings)
      or not self.depth
    ):
      return False
    shared = self.family != "umt5"
    if plan.folded and self.depth != (2 if shared else 1):
      return False
    if not plan.folded and self.depth != depth:
      return False
    stack = "decoder" if decoder else "encoder"
    try:
      for i, group in enumerate(plan.mappings):
        kind = "relative_bias_attention" if shared and i == 0 else "full_attention"
        start = i if not plan.folded else int(shared and i > 0)
        stop = depth if plan.folded and i == self.depth - 1 else i + 1
        if (
          group.traced_layer_idx != i
          or group.archetype != kind + "|dense"
          or group.repeat_count != stop - start
          or group.original_layer_indices != list(range(start, stop))
        ):
          return False
        name = f"{stack}.block.{i}.layer.0.{attention}.relative_attention_bias.weight"
        if shared and i:
          if name in self.tables:
            return False
        elif not self.t5_buckets(self.tables[name], count, distance, decoder, block):
          return False
      return True
    except KeyError:
      return None
    except (IndexError, ValueError, OverflowError):
      return False

  def t5_norm_input(self, site: str, full: list[int], eps: float) -> tuple[OpNode, OpNode]:
    dtype, width = self.model.dtype, full[-1]
    mixed = dtype != "float32"
    unary = self.unary
    norm = self.by_weight[site + ".weight"]
    if (
      norm.op != "aten.mul.Tensor"
      or norm.attrs
      or len(norm.inputs) != 2
      or norm.inputs[0].shape != [width]
      or norm.inputs[0].role != "weight"
      or norm.inputs[0].dtype != dtype
      or norm.inputs[1].shape != full
      or norm.namespace.replace("/", ".") != site
      or norm.id not in self.logits_path
    ):
      raise ValueError(site)
    product = self.source(norm, 1)
    if mixed:
      product = unary(product, "to.dtype", dtype)
    cast = self.rms_product(product, full, eps, norm.namespace, mixed=mixed)
    previous = unary(cast, "to.dtype", "float32")
    if cast.inputs[0].shape != full or cast.inputs[0].dtype != dtype:
      raise ValueError(site)
    return previous, previous if mixed else cast

  def t5_block(self, cfg) -> bool | None:
    """Follow the output through every residual, FFN and pre-normalized branch."""
    decoder = self.model.component == "decoder"
    stack = "decoder" if decoder else "encoder"
    dtype, width = self.model.dtype, self.model.hidden_size
    if cfg is None or dtype not in ("float32", "bfloat16"):
      return None
    if not width or getattr(cfg, "dense_act_fn", None) not in ("gelu_new", "relu", "silu"):
      return None
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    full = [batch, tokens, width]
    unary = self.unary

    def drop(node):
      return unary(node, "dropout.default", cfg.dropout_rate, False)

    def ffn(layer, branch, norm):
      site = layer + "DenseReluDense."
      if branch is not self._condition_linear(site + "wo", bias=False) or branch.inputs[
        1
      ].shape != [width, cfg.d_ff]:
        raise ValueError(site)
      act = drop(self.source(branch))

      def incoming(name):
        proj = self._condition_linear(site + name, bias=False)
        if self.source(proj) is not norm or proj.inputs[1].shape != [cfg.d_ff, width]:
          raise ValueError(name)
        return proj

      if cfg.is_gated_act:
        act, gate = self.binary(act, "mul.Tensor")
        if gate is not incoming("wi_1"):
          raise ValueError(site)
      value = incoming("wi_0" if cfg.is_gated_act else "wi")
      if cfg.dense_act_fn == "gelu_new":
        if not self.tanh_gelu(act, value):
          raise ValueError(site)
      elif unary(act, cfg.dense_act_fn + ".default") is not value:
        raise ValueError(site)

    try:
      if (
        cfg.model_type != self.family
        or cfg.d_model != width
        or cfg.d_ff != self.model.intermediate_size
        or cfg.d_kv != self.model.head_dim
        or cfg.num_heads != self.model.num_attention_heads
        or cfg.dense_act_fn != self.model.activation
        or cfg.layer_norm_epsilon != self.model.norm_eps
      ):
        return False
      generation = decoder and (self.model.resolved_class or "").endswith(
        "ForConditionalGeneration"
      )
      role = "logits" if generation else "last_hidden_state"
      shape = [batch, tokens, cfg.vocab_size] if generation else full
      tail = self.source(self.state_slot(self.graph, "output", role, shape, dtype))
      if generation:
        if tail is not self._condition_linear("lm_head", bias=False) or tail.inputs[1].shape != [
          cfg.vocab_size,
          width,
        ]:
          return False
        tail = self.source(tail)
        if self.family != "mt5" and cfg.scale_decoder_outputs:
          tail = unary(tail, "mul.Tensor", width**-0.5)
      if drop(tail) is not self.by_weight[stack + ".final_layer_norm.weight"]:
        return False
      cursor, _ = self.t5_norm_input(stack + ".final_layer_norm", full, cfg.layer_norm_epsilon)
      sites = ["SelfAttention", "EncDecAttention", "ffn"] if decoder else ["SelfAttention", "ffn"]
      if not decoder and self.family == "longt5":
        sites[0] = LONGT5_ENCODER_ATTENTION[cfg.encoder_attention_type]
      for i in reversed(range(self.depth)):
        for j in reversed(range(len(sites))):
          layer = f"{stack}.block.{i}.layer.{j}."
          previous, skip = self.t5_norm_input(layer + "layer_norm", full, cfg.layer_norm_epsilon)
          left, right = self.binary(cursor, "add.Tensor")
          if left is not skip or cursor.namespace.replace("/", ".") != layer[:-1]:
            return False
          branch = drop(right)
          if sites[j] == "ffn":
            ffn(layer, branch, self.by_weight[layer + "layer_norm.weight"])
          elif branch is not self._condition_linear(layer + sites[j] + ".o", bias=False):
            return False
          cursor = previous
      embedding = drop(cursor)
      ids = "decoder_input_ids" if decoder else "input_ids"
      indices = self.source(embedding, 1)
      if self.family == "longt5":
        indices = unary(indices, "view.default", [-1, tokens])
      return embedding is self.tables[
        stack + ".embed_tokens.weight"
      ] and indices is self.state_slot(self.graph, "input", ids, [batch, tokens], "int64")
    except (KeyError, AttributeError):
      return None
    except (IndexError, ValueError):
      return False

  def require_activation(self, node: OpNode, shape: list[int]) -> None:
    if (
      len(node.outputs) != 1
      or node.outputs[0].shape != shape
      or node.outputs[0].dtype != self.model.dtype
    ):
      raise ValueError(node.id)

  def eager_seq2seq_heads(
    self, out: OpNode, stack: str, frames: int, cross: bool
  ) -> tuple[OpNode, OpNode, OpNode, OpNode | None]:
    """Trace the two explicit matrix products, softmax and additive mask."""
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    heads, width = self.model.num_attention_heads, self.model.head_dim
    if not heads or not width:
      raise KeyError("missing head layout")
    inner = heads * width

    require = self.require_activation

    flat = self.source(out)
    require(flat, [batch, tokens, inner])
    transpose = self.unary(flat, "reshape.default", [batch, tokens, -1])
    if transpose.op == "aten.contiguous.default":
      require(transpose, [batch, tokens, heads, width])
      transpose = self.unary(transpose, "contiguous.default")
    require(transpose, [batch, tokens, heads, width])
    context = self.unary(transpose, "transpose.int", 1, 2)
    require(context, [batch, heads, tokens, width])
    dropout, value = self.binary(context, "matmul.default")
    probabilities = self.unary(dropout, "dropout.default", 0.0, False)
    masked = self.unary(probabilities, "softmax.int", -1)
    if cross and self.family == "longt5":
      biased = masked
    else:
      biased, mask = self.binary(masked, "add.Tensor")
      require(mask, [batch, 1, tokens, frames])
      self.additive_mask(mask, stack, frames, cross)
    if self.family == "pegasus_x":
      # Pegasus-X scales the product. T5 adds relative bias to unscaled scores.
      scaled, bias, scale = biased, None, width**-0.5
    else:
      scaled, bias = self.binary(biased, "add.Tensor")
      scale = 1.0
    scores = self.unary(scaled, "mul.Tensor", scale)
    query, transposed_key = self.binary(scores, "matmul.default")
    key = self.unary(transposed_key, "transpose.int", 2, 3)
    require(transposed_key, [batch, heads, width, frames])
    for node in (scores, scaled, biased, masked, probabilities, dropout):
      require(node, [batch, heads, tokens, frames])
    return query, key, value, bias

  def longt5_blocks(self, node: OpNode, block: int, tail: list[int], *, neighbors: bool) -> OpNode:
    """Undo block concatenation and remove only padding outside the real sequence."""
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    pad = -tokens % block
    count = (tokens + pad) // block
    extra = [0, 0] * len(tail)
    if neighbors:
      if node.op != "aten.cat.default" or node.attrs != {"arg_1": "2"} or len(node.inputs) != 3:
        raise ValueError(node.id)
      # Identical shapes do not establish either order or common origin.
      windows = [
        self.unary(self.source(node, j), "slice.Tensor", 1, j, j + count) for j in range(3)
      ]
      if not windows[0] is windows[1] is windows[2]:
        raise ValueError(node.id)
      node = self.unary(windows[0], "pad.default", extra + [0, 0, 1, 1, 0, 0], "'constant'", 0.0)
    raw = self.unary(node, "reshape.default", [batch, count, block, *tail])
    if pad:
      raw = self.unary(raw, "pad.default", extra + [0, pad, 0, 0], "'constant'", 0.0)
    return raw

  def longt5_local_bias(self, bias: OpNode, table: OpNode, block: int) -> None:
    unary = self.unary
    relative, mask = self.binary(bias, "add.Tensor")
    values = unary(unary(relative, "unsqueeze.default", 0), "unsqueeze.default", 0)
    if unary(values, "permute.default", [2, 0, 1]) is not table:
      raise ValueError(relative.id)
    penalty = unary(mask, "transpose.int", 1, 2)
    valid = unary(unary(penalty, "where.Scalar", 0.0, -1e10), "gt.Scalar", 0)
    device = valid.attrs.get("device")

    def boolean(node):
      if (
        node.op != "aten.to.dtype_layout"
        or device not in ("cpu", "meta")
        or node.attrs != {"dtype": "bool", "layout": "torch.strided", "device": device}
        or len(node.inputs) != 1
      ):
        raise ValueError(node.id)
      return self.source(node)

    padding, radius = self.binary(
      unary(boolean(valid), "unsqueeze.default", 1), "logical_and.default"
    )
    radius = unary(unary(boolean(radius), "unsqueeze.default", 1), "unsqueeze.default", 0)
    delta = unary(unary(radius, "lt.Scalar", block), "abs.default")
    if not self.longt5_grid(delta, block, "int32"):
      raise ValueError(delta.id)
    query, key = self.binary(padding, "logical_and.default")
    mask_input = self.state_slot(
      self.graph, "input", "attention_mask", [self.trace.batch_size, self.trace.seq_len], "int64"
    )
    for side, axis in ((query, -1), (key, -2)):
      blocks = unary(side, "unsqueeze.default", axis)
      if self.longt5_blocks(blocks, block, [], neighbors=axis == -2) is not mask_input:
        raise ValueError(side.id)

  def longt5_global_ids(self, ids: OpNode, mask: OpNode, size: int) -> OpNode:
    """Check the fixed block index, padding sentinel and orphan-token clamp."""
    one, pair = self.unary, self.binary

    def select(node, comparison):
      if node.op != "aten.where.self" or node.attrs or len(node.inputs) != 3:
        raise ValueError(node.id)
      left, right = pair(self.source(node), comparison)
      if self.source(node, 1) is not left or self.source(node, 2) is not right:
        raise ValueError(node.id)
      return left, right

    assignment = one(ids, "to.dtype", "int32")
    raw, last = select(assignment, "lt.Tensor")
    total = one(one(last, "sub.Tensor", 1), "to.dtype", "int64")
    ends = one(one(total, "unsqueeze.default", -1), "sum.dim_IntList", [-1])
    grid, active = pair(ends, "logical_and.default")
    if one(active, "ge.Scalar", 0) is not raw:
      raise ValueError(ends.id)
    device = grid.attrs.get("device")
    if (
      device not in ("cpu", "meta")
      or grid.op != "aten.to.dtype_layout"
      or len(grid.inputs) != 1
      or grid.attrs != {"dtype": "bool", "layout": "torch.strided", "device": device}
    ):
      raise ValueError(grid.id)
    pos = one(one(self.source(grid), "eq.Scalar", size - 1), "remainder.Scalar", size)
    if (
      pos.op != "aten.arange.default"
      or pos.inputs
      or pos.attrs != {"arg_0": str(self.trace.seq_len), "device": "cpu", "pin_memory": "False"}
    ):
      raise ValueError(pos.id)
    product, offset = pair(raw, "add.Tensor")
    bounded, valid = pair(product, "mul.Tensor")
    if valid is not mask or one(offset, "sub.Tensor", 1) is not mask:
      raise ValueError(raw.id)
    index, lower = select(bounded, "gt.Tensor")
    if (
      lower.op != "aten.full.default"
      or lower.inputs
      or lower.attrs
      != {"arg_0": "[]", "arg_1": "-1", "dtype": "int64", "device": device, "pin_memory": "False"}
    ):
      raise ValueError(lower.id)
    floor = one(one(index, "to.dtype", "int64"), "floor.default")
    flags, steps = pair(one(floor, "sub.Tensor", 1.0), "add.Tensor")
    chosen = one(one(flags, "to.dtype", "int64"), "where.Scalar", 1.0, -1000.0)
    cumulative, step = pair(steps, "sub.Tensor")
    seed = one(step, "div.Tensor", size)
    if (
      one(chosen, "ne.Scalar", 0.0) is not mask
      or one(cumulative, "cumsum.default", 1) is not step
      or seed.op != "aten.ones_like.default"
      or len(seed.inputs) != 1
      or seed.attrs != {"device": device, "pin_memory": "False"}
      or self.source(seed) is not mask
    ):
      raise ValueError(steps.id)
    return assignment

  def longt5_aggregate(self, site, norm, mask, groups, cfg):
    """Trace the shared K/V input back through RMSNorm and one-hot reduction."""
    shape = [self.trace.batch_size, groups, cfg.d_model]
    name = site + "global_input_layer_norm"
    aggregate, _ = self.t5_norm_input(name, shape, cfg.layer_norm_epsilon)
    if (
      aggregate.op != "aten.einsum.default"
      or aggregate.attrs != {"arg_0": "'...nd,...ng->...gd'"}
      or len(aggregate.inputs) != 2
      or self.source(aggregate) is not norm
    ):
      raise ValueError(name)
    one = self.unary
    weights = one(self.source(aggregate, 1), "to.dtype", self.model.dtype)
    encoded = one(weights, "slice.Tensor", 2, 0, -1)
    selected = one(one(encoded, "one_hot.default", groups + 1), "to.dtype", "int64")
    if selected.op != "aten.where.self" or selected.attrs or len(selected.inputs) != 3:
      raise ValueError(selected.id)
    ids = self.source(selected, 1)
    sentinel = self.source(selected, 2)
    # GraphIR exposes the lifted scalar's role and layout, not its numeric payload.
    if (
      one(self.source(selected), "ge.Scalar", 0) is not ids
      or sentinel.op != "aten.detach_.default"
      or sentinel.attrs
      or len(sentinel.inputs) != 1
      or sentinel.inputs[0].role != "constant"
      or sentinel.inputs[0].shape != []
      or sentinel.inputs[0].dtype != "int32"
    ):
      raise ValueError(selected.id)
    constant = self.weights[sentinel.inputs[0].weight_id or ""]
    if (
      not constant.fqn.startswith(site + "lifted_tensor_")
      or self.by_weight[constant.fqn] is not sentinel
    ):
      raise ValueError(sentinel.id)
    assignment = self.longt5_global_ids(ids, mask, cfg.global_block_size)
    return self.by_weight[name + ".weight"], assignment

  def longt5_side_bias(self, node, site, mask, assignment, groups, cfg):
    """Trace the live segment mask and the independent side bucket calculation."""
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    block, heads = cfg.local_radius + 1, cfg.num_heads
    count = (tokens + block - 1) // block
    one, pair = self.unary, self.binary
    device, dtype = node.attrs.get("device"), self.model.dtype
    if (
      node.op != "aten.to.dtype_layout"
      or len(node.inputs) != 1
      or device not in ("cpu", "meta")
      or node.attrs != {"dtype": dtype, "device": device, "layout": "torch.strided"}
    ):
      raise ValueError(node.id)
    blocked = one(one(self.source(node), "to.dtype", dtype), "transpose.int", 1, 2)
    side = one(blocked, "reshape.default", [batch, heads, count, block, groups])
    if count * block != tokens:
      side = one(
        side, "pad.default", [0, 0, 0, count * block - tokens, 0, 0, 0, 0], "'constant'", 0.0
      )
    penalty, relative = pair(side, "add.Tensor")
    table = one(relative, "permute.default", [0, 3, 1, 2])
    if table is not self.tables[site + "global_relative_attention_bias.weight"]:
      raise ValueError(table.id)
    delta = self.t5_bucket_delta(
      table,
      cfg.relative_attention_num_buckets,
      cfg.relative_attention_max_distance,
      False,
      [batch, tokens, groups],
    )
    positions, ids = pair(one(delta, "to.dtype", "int64"), "sub.Tensor")
    if (
      positions.op != "aten.arange.default"
      or positions.inputs
      or positions.attrs != {"arg_0": str(groups), "device": device, "pin_memory": "False"}
    ):
      raise ValueError(positions.id)
    self.longt5_global_ids(one(ids, "unsqueeze.default", 2), mask, cfg.global_block_size)

    active = one(one(penalty, "where.Scalar", 0.0, -1e10), "gt.Scalar", 0)
    query, keys = pair(one(active, "unsqueeze.default", 1), "eq.Tensor")
    if one(query, "unsqueeze.default", 2) is not mask:
      raise ValueError(query.id)
    segments = one(one(keys, "unsqueeze.default", 1), "to.dtype", "int32")
    ranks, limits = pair(one(segments, "where.Scalar", 1, 0), "le.Tensor")
    tiled = one(limits, "transpose.int", 0, 1)
    maximum = one(tiled, "repeat.default", [groups, 1])
    if tiled.inputs[0].source_output_index != 0 or one(maximum, "max.dim", -1) is not assignment:
      raise ValueError(tiled.id)
    if (
      ranks.op != "aten.to.dtype_layout"
      or len(ranks.inputs) != 1
      or ranks.attrs != {"dtype": "float32", "device": device, "layout": "torch.strided"}
    ):
      raise ValueError(ranks.id)
    seed = one(one(self.source(ranks), "sub.Tensor", 1), "cumsum.default", -1)
    if (
      seed.op != "aten.ones.default"
      or seed.inputs
      or seed.attrs != {"arg_0": str([batch, groups]), "device": "cpu", "pin_memory": "False"}
    ):
      raise ValueError(seed.id)

  def longt5_attention(self, cfg) -> bool | None:
    """Check actual LongT5 encoder windows against an independent configuration."""
    if self.trace.mode != "prefill" or self.model.dtype not in ("float32", "bfloat16"):
      return None
    valid = self.t5_bias(cfg)
    if valid is not True:
      return valid
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    block = cfg.local_radius + 1
    count = (tokens + block - 1) // block
    heads, width, hidden = (
      self.model.num_attention_heads,
      self.model.head_dim,
      self.model.hidden_size,
    )
    if not heads or not width or not hidden:
      return None
    inner = heads * width
    dtype = self.model.dtype
    unary, require = self.unary, self.require_activation

    def einsum(node, equation):
      if (
        node.op != "aten.einsum.default"
        or node.attrs != {"arg_0": repr(equation)}
        or len(node.inputs) != 2
      ):
        raise ValueError(node.id)
      return self.source(node), self.source(node, 1)

    def split(node, axis):
      if (
        node.op != "aten.cat.default" or node.attrs != {"arg_1": str(axis)} or len(node.inputs) != 2
      ):
        raise ValueError(node.id)
      return self.source(node), self.source(node, 1)

    def projection(view, role, source, length):
      require(view, [batch, length, heads, width])
      linear = unary(view, "view.default", [batch, -1, heads, width])
      require(linear, [batch, length, inner])
      # K and V each run twice on different sources with the same weight.
      owner = linear.namespace.replace("/", ".")
      if linear.op == "nn.Linear":
        owner += "." + linear.label
      if (
        linear.op not in ("aten.linear.default", "nn.Linear")
        or len(linear.inputs) != 2
        or owner != site + role
        or self.source(linear) is not source
      ):
        raise ValueError(linear.id)
      weight = linear.inputs[1]
      if (
        weight.role != "weight"
        or weight.shape != [inner, hidden]
        or weight.dtype != dtype
        or self.weights[weight.weight_id or ""].fqn != site + role + ".weight"
        or self._condition_linear(site + role, bias=False).inputs[1] != weight
      ):
        raise ValueError(linear.id)

    try:
      if cfg.d_model != hidden or cfg.d_kv != width or cfg.num_heads != heads:
        return False
      attention = LONGT5_ENCODER_ATTENTION[cfg.encoder_attention_type]
      groups = 0
      if cfg.encoder_attention_type == "transient-global":
        if type(cfg.global_block_size) is not int or cfg.global_block_size <= 0:
          return False
        groups = tokens // cfg.global_block_size
        if not groups:
          return None
      mask = self.state_slot(self.graph, "input", "attention_mask", [batch, tokens], "int64")
      shared = None
      for i in range(self.depth):
        layer = f"encoder.block.{i}.layer.0."
        site = layer + attention + "."
        norm = self.by_weight[layer + "layer_norm.weight"]
        out = self._condition_linear(site + "o", bias=False)
        if out.id not in self.logits_path or out.inputs[1].shape != [hidden, inner]:
          return False
        require(out, [batch, tokens, hidden])
        flat = self.source(out)
        require(flat, [batch, tokens, inner])
        if count * block != tokens:
          flat = unary(flat, "slice.Tensor", 1, 0, tokens)
        require(flat, [batch, count * block, inner])
        context = unary(flat, "view.default", [batch, -1, inner])
        if context.op == "aten.contiguous.default":
          context = unary(context, "contiguous.default")
        require(context, [batch, count, block, heads, width])
        weights, value = einsum(context, "...hqk,...khd->...qhd")
        drop = unary(weights, "to.dtype", dtype)
        typed = unary(drop, "dropout.default", cfg.dropout_rate, False)
        prob, like = self.binary(typed, "type_as.default")
        fp32 = unary(prob, "softmax.int", -1)
        total = unary(fp32, "to.dtype", "float32")
        if like is not (fp32 if dtype == "float32" else total):
          return False
        scores, bias = self.binary(total, "add_.Tensor")
        query, key = einsum(scores, "...qhd,...khd->...hqk")
        for node in (scores, total, typed, drop, weights):
          require(node, [batch, count, heads, block, 3 * block + groups])
        local = bias
        if groups:
          global_norm, assignment = self.longt5_aggregate(site, norm, mask, groups, cfg)
          key, side_key = split(key, 2)
          value, side_value = split(value, 2)
          for role, branch in (("k", side_key), ("v", side_value)):
            require(branch, [batch, count, groups, heads, width])
            tiled = unary(branch, "repeat.default", [1, count, 1, 1, 1])
            projection(unary(tiled, "unsqueeze.default", 1), role, global_norm, groups)
          if i == 0:
            cast, side = split(bias, -1)
            local = unary(cast, "to.dtype", dtype)
            self.longt5_side_bias(side, site, mask, assignment, groups, cfg)
        if i == 0:
          shared = bias
          self.longt5_local_bias(local, self.tables[site + "relative_attention_bias.weight"], block)
        elif bias is not shared:
          return False
        for role, operand in (("q", query), ("k", key), ("v", value)):
          length = block if role == "q" else 3 * block
          require(operand, [batch, count, length, heads, width])
          view = self.longt5_blocks(operand, block, [heads, width], neighbors=role != "q")
          projection(view, role, norm, tokens)
      return True
    except (KeyError, AttributeError):
      return None
    except (ValueError, IndexError, TypeError):
      return False

  def t5_attention(self, i: int, *, cross: bool = False) -> bool | None:
    """Trace from the live output projection through eager attention back to each head."""
    decoder = self.model.component == "decoder"
    decode = self.trace.mode == "decode"
    if not decoder and decode:
      return None
    stack = "decoder" if decoder else "encoder"
    layer = f"{stack}.block.{i}.layer.{int(cross)}."
    site = layer + ("EncDecAttention." if cross else "SelfAttention.")
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    heads, width, hidden = (
      self.model.num_attention_heads,
      self.model.head_dim,
      self.model.hidden_size,
    )
    dtype = self.model.dtype
    if not heads or not width or not hidden:
      return None
    if decode and tokens != 1:
      return False
    frames = tokens + (self.trace.cache_len if decode else 0)
    inner = heads * width

    require = self.require_activation

    def linear(role, channels, size, length):
      proj = self._condition_linear(site + role, bias=False)
      if proj.inputs[1].shape != [size, channels] or proj.inputs[1].dtype != dtype:
        raise ValueError(proj.id)
      require(proj, [batch, length, size])
      return proj

    try:
      norm = self.by_weight[layer + "layer_norm.weight"]
      require(norm, [batch, tokens, hidden])
      memory = norm
      if cross:
        if len(self.graph.inputs) < 2 or len(self.graph.inputs[1].shape) != 3:
          return None
        frames = self.graph.inputs[1].shape[1]
        if frames <= 0 or (not decode and frames != tokens):
          return False
        memory = self.state_slot(
          self.graph, "input", "encoder_hidden_states", [batch, frames, hidden], dtype
        )
      out = linear("o", inner, hidden, tokens)
      if out.id not in self.logits_path:
        return False
      query, key, value, bias = self.eager_seq2seq_heads(out, stack, frames, cross)
      if bias is None:
        return False
      require(bias, [1, heads, tokens, frames])
      if cross:
        device = bias.attrs.get("device")
        if (
          bias.op != "aten.zeros.default"
          or bias.inputs
          or device not in ("meta", "cpu")
          or bias.attrs
          != {
            "arg_0": str([1, heads, tokens, frames]),
            "dtype": dtype,
            "device": device,
            "pin_memory": "False",
          }
        ):
          return False
      else:
        table = self.unary(self.unary(bias, "unsqueeze.default", 0), "permute.default", [2, 0, 1])
        owner = i if self.family == "umt5" else 0
        if (
          table
          is not self.tables[
            f"{stack}.block.{owner}.layer.0.SelfAttention.relative_attention_bias.weight"
          ]
        ):
          return False
      for role, head in (("q", query), ("k", key), ("v", value)):
        length = frames if cross and role != "q" else tokens
        shape = [batch, heads, length, width]
        if decode and role != "q":
          bank = f"{'key' if role == 'k' else 'value'}_{i}"
          current = self.seq2seq_kv(head, bank, shape, cross)
          if current is None:
            continue
          head = current
        require(head, shape)
        view = self.unary(head, "transpose.int", 1, 2)
        require(view, [batch, length, heads, width])
        layout = [batch, -1, heads, width] if self.family == "umt5" else [batch, length, -1, width]
        projection = self.unary(view, "view.default", layout)
        source = norm if role == "q" else memory
        if (
          projection is not linear(role, hidden, inner, length)
          or self.source(projection) is not source
        ):
          return False
      return True
    except KeyError:
      return None
    except (IndexError, ValueError):
      return False

  def decoder_attention(self, graph: GraphIR, i: int, *, cross: bool) -> bool | None:
    """Bind each attention operand to the live decoder branch and its cache slot."""
    whisper = self.family == "whisper"
    postnorm = self.family in ("bart", "marian")
    base = self.decoder_base
    layer = f"{base}.layers.{i}."
    prefix = layer + ("encoder_attn." if cross else "self_attn.")
    batch, tokens = self.trace.batch_size, self.trace.seq_len
    heads, width = self.model.num_attention_heads, self.model.head_dim
    hidden, dtype = self.model.hidden_size, self.model.dtype
    if not heads or not width or not hidden:
      return None
    decode = self.trace.mode == "decode"
    if decode and tokens != 1:
      return False
    if heads * width != hidden or self.model.num_key_value_heads != heads:
      return False

    require = self.require_activation

    try:
      ids = self.state_slot(graph, "input", "decoder_input_ids", [batch, tokens], "int64")
      norm_site = layer + (
        "self_attn_layer_norm" if postnorm or not cross else "encoder_attn_layer_norm"
      )
      norm = self.by_weight[norm_site + ".weight"]
      frames, kv_source = tokens, norm
      if cross:
        memory = next((t for t in graph.inputs if t.name == "encoder_hidden_states"), None)
        if memory is None:
          return None
        if len(memory.shape) != 3 or memory.shape[1] <= 0:
          return False
        frames = memory.shape[1]
        if not whisper and (graph.inputs[1] is not memory or (not decode and frames != tokens)):
          return False
        kv_source = self.state_slot(graph, "input", memory.name, [batch, frames, hidden], dtype)
      if decode and not whisper:
        # Seq2SeqDecodeWrapper unpacks positional pairs, even at equal lengths.
        start = 2 + 4 * i + (2 if cross else 0)
        pair = graph.inputs[start : start + 2]
        if len(pair) < 2:
          return None
        bank = "past_cross_" if cross else "past_"
        if [t.name for t in pair] != [f"{bank}key_{i}", f"{bank}value_{i}"]:
          return False
      bias = self.family != "pegasus_x"
      out = self._condition_linear(prefix + "out_proj", bias=bias)
      require(out, [batch, tokens, hidden])
      if self.family == "pegasus_x":
        keys = frames + (self.trace.cache_len if decode and not cross else 0)
        query, key, value, _ = self.eager_seq2seq_heads(out, base, keys, cross)
        operands = (query, key, value)
      else:
        attn = self.unique(
          n
          for n in graph.nodes
          if n.namespace.replace("/", ".") == prefix[:-1]
          and n.op == "aten.scaled_dot_product_attention.default"
        )
        scale = 1.0 if whisper else width**-0.5
        if len(attn.inputs) != (3 if cross and whisper else 4) or attn.attrs != {
          "scale": str(scale)
        }:
          return False
        if whisper:
          if not cross and not self.whisper_mask(attn):
            return False
        elif not self.translation_mask(attn, frames, cross):
          return False
        operands = tuple(self.source(attn, j) for j in range(3))
        result = self.attention_output(prefix, attn)
        if result is not True:
          return result
      if postnorm and not cross:
        join = self.layer_norm(norm_site, hidden, 1e-5)
        # BART and Marian project the residual stream before post-normalization.
        norm = kv_source = self.source(join)
        if i:
          previous = f"{base}.layers.{i - 1}.final_layer_norm"
          self.layer_norm(previous, hidden, 1e-5)
          if norm is not self.by_weight[previous + ".weight"]:
            return False
        else:
          if (
            norm.op != "aten.dropout.default"
            or len(norm.inputs) != 1
            or norm.attrs.get("arg_2") != "False"
          ):
            return False
          if self.family == "bart":
            self.layer_norm(base + ".layernorm_embedding", hidden, 1e-5)
            if self.source(norm) is not self.by_weight[base + ".layernorm_embedding.weight"]:
              return False
          else:
            _, positions = self.binary(self.source(norm), "add.Tensor")
            if positions is not self.by_weight[base + ".embed_positions.weight"]:
              return False
        self.decoder_residual(join, norm, out)
        if (
          self.source(self._condition_linear(layer + "encoder_attn.q_proj"))
          is not self.by_weight[norm_site + ".weight"]
        ):
          return False
      elif postnorm:
        self.layer_norm(norm_site, hidden, 1e-5)
        post = layer + "encoder_attn_layer_norm"
        join = self.layer_norm(post, hidden, 1e-5)
        self.decoder_residual(join, norm, out)
        if (
          self.source(self._condition_linear(layer + "fc1")) is not self.by_weight[post + ".weight"]
        ):
          return False
      else:
        self.prenorm_decoder_residuals(base, i, hidden)
      if ids.id not in self.ancestors(norm, set()):
        return False
      require(norm, [batch, tokens, hidden])
      for port, role in enumerate("qkv"):
        length = frames if port else tokens
        head = operands[port]
        layout = [batch, heads, length, width]
        if decode and port:
          bank = f"{'key' if port == 1 else 'value'}_{i}"
          current = self.seq2seq_kv(head, bank, layout, cross)
          if current is None:
            continue
          head = current
        require(head, layout)
        if head.op == "aten.contiguous.default":
          head = self.unary(head, "contiguous.default")
          require(head, layout)
        view = self.unary(head, "transpose.int", 1, 2)
        require(view, [batch, length, heads, width])
        shape = [batch, -1, heads, width] if port and whisper else [batch, length, -1, width]
        projection = self.unary(view, "view.default", shape)
        if not port and whisper:
          require(projection, [batch, tokens, hidden])
          projection = self.unary(projection, "mul.Tensor", width**-0.5)
        require(projection, [batch, length, hidden])
        expected = self._condition_linear(
          prefix + role + "_proj", bias=bias and not (whisper and role == "k")
        )
        if projection is not expected or self.source(projection) is not (
          kv_source if port else norm
        ):
          return False

      return True
    except KeyError:
      return None
    except (IndexError, ValueError):
      return False

  def gated_context(self, prefix: str, attn: OpNode, out: OpNode) -> OpNode | None:
    # Each head is split independently. Both ports have identical shapes.
    n, width = self.model.num_attention_heads, self.model.head_dim
    if not n or not width or len(self.parents(out)) != 1:
      return None
    tokens = [self.trace.batch_size, self.trace.seq_len]
    product = self.parents(out)[0]
    if (
      product.op != "aten.mul.Tensor"
      or product.attrs
      or len(product.inputs) != 2
      or len(self.parents(product)) != 2
      or product.inputs[0].shape != product.inputs[1].shape
      or product.inputs[0].shape != tokens + [n * width]
      or out.inputs[0].shape != product.inputs[0].shape
    ):
      return None
    context, gate = self.parents(product)
    flattened = self.unary(gate, "sigmoid.default")
    chunk = self.unary(flattened, "reshape.default", tokens + [-1])
    if (
      flattened.inputs[0].source_output_index != 1
      or gate.inputs[0].shape != tokens + [n * width]
      or chunk.op != "aten.chunk.default"
      or chunk.attrs != {"arg_1": "2", "arg_2": "-1"}
      or [t.shape for t in chunk.outputs] != [tokens + [n, width]] * 2
      or len(self.parents(chunk)) != 1
    ):
      return None
    view = self.parents(chunk)[0]
    query = self.links.get((attn.id, 0))
    if (
      view.op != "aten.view.default"
      or len(view.outputs) != 1
      or view.outputs[0].shape[2:] != [n, 2 * width]
      or self.parents(view) != [self.by_weight.get(prefix + "q_proj.weight")]
      or query is None
      or self.ports(query, chunk) != {0}
    ):
      return None
    return context

  def attention_output(self, prefix: str, attn: OpNode) -> bool | None:
    if self.family == "falcon":
      out = self.falcon_linear(prefix + "dense")
    else:
      out = self.by_weight.get(prefix + attention_output_name(self.family) + ".weight")
    if out is None:
      return None
    # MLA can use a value width distinct from the Q/K head width.
    if len(attn.inputs) < 3 or len(attn.inputs[2].shape) != 4:
      return False
    batch, length = self.trace.batch_size, self.trace.seq_len
    heads, width = self.model.num_attention_heads, attn.inputs[2].shape[-1]
    if not heads or width <= 0 or len(attn.outputs) != 1:
      return False
    if self.family != "falcon" and len(self.parents(out)) != 1:
      return False
    try:
      flat = (
        self.gated_context(prefix, attn, out) if self.family == "qwen3_next" else self.source(out)
      )
      if flat is None:
        return False
      if flat.op != "aten.reshape.default":
        # An opaque consumer can retain the correct provenance while hiding its layout.
        return None if attn.id in self.ancestors(flat, {attn.id}) else False
      contiguous = self.unary(flat, "reshape.default", [batch, length, -1])
      # CPU BART SDPA can also leave the transposed result contiguous.
      direct = (
        length == 1
        or heads == 1
        or (self.family in TRANSLATION_BASES and self.decoder_device == "cpu")
      )
      swap = (
        contiguous
        if direct and contiguous.op == "aten.transpose.int"
        else self.unary(contiguous, "contiguous.default")
      )
      context = self.unary(swap, "transpose.int", 1, 2)
      if self.unary(context, "reshape.default", [batch, -1, length, width]) is not attn:
        return False
    except (KeyError, ValueError):
      return False
    per_head = [batch, heads, length, width]
    per_token = [batch, length, heads, width]
    return all(
      len(node.outputs) == 1
      and node.outputs[0].shape == shape
      and node.outputs[0].dtype == attn.inputs[2].dtype
      for node, shape in (
        (attn, per_head),
        (context, per_head),
        (swap, per_token),
        (contiguous, per_token),
        (flat, [batch, length, heads * width]),
      )
    )

  def falcon_alibi_mask(self, mask: OpNode, keys: int) -> OpNode:
    """Walk the power-of-two Falcon bias back to the underlying boolean mask."""
    n, width = self.model.num_attention_heads, self.model.head_dim
    dtype, batch = self.model.dtype, self.trace.batch_size
    if not n or n & (n - 1) or not width:
      raise ValueError("unsupported ALiBi dimensions")
    bias, excluded = self.parents(mask)
    condition = self.unary(excluded, "lt.Scalar", -1)
    allowed, zero = self.parents(condition)
    if (
      mask.op != "aten.masked_fill.Scalar"
      or condition.op != "aten.where.ScalarOther"
      or mask.attrs != {"arg_2": _MASK_MIN[dtype]}
      or mask.attrs != condition.attrs
      or zero.op != "aten.full.default"
      or zero.attrs.get("arg_1") != "0.0"
    ):
      raise ValueError("ALiBi causal mask")
    value = self.unary(bias, "div.Tensor", math.sqrt(width))
    value = self.unary(value, "reshape.default", [batch, -1, 1, keys])
    value = self.unary(value, "to.dtype", dtype)
    product = self.unary(value, "reshape.default", [batch * n, 1, keys])
    slopes, positions = self.parents(product)
    power = self.unary(self.unary(slopes, "to.dtype", "bfloat16"), "unsqueeze.default", 1)
    base, exponents = self.parents(power)
    positions = self.unary(positions, "unsqueeze.default", 1)
    offset, padding = self.parents(positions)
    counts = self.unary(offset, "sub.Tensor", 1)
    if (
      product.op != "aten.mul.Tensor"
      or power.op != "aten.pow.Tensor_Tensor"
      or base.op != "aten.full.default"
      or base.attrs.get("arg_1") != str(2 ** (-8 / n))
      or exponents.op != "aten.arange.start"
      or exponents.attrs.get("arg_0") != "1"
      or exponents.attrs.get("arg_1") != str(n + 1)
      or positions.op != "aten.mul.Tensor"
      or padding is not self.slot("input", "attention_mask")
      or self.unary(counts, "cumsum.default", -1) is not padding
    ):
      raise ValueError("ALiBi slopes or positions")
    return allowed

  def causal_mask(
    self, graph: GraphIR, call: OpNode, window: int | None, *, alibi: bool = False
  ) -> bool:
    """Follow the live padding lookup and absolute key bounds in a causal SDPA call."""
    batch, length = graph.trace.batch_size, graph.trace.seq_len
    past = graph.trace.cache_len if graph.trace.mode == "decode" else 0
    if window is not None and (type(window) is not int or window < 1):
      return False
    keys = length + (past if window is None else min(past, window - 1))
    offset = past + length - keys
    if (
      len(call.inputs) != 4
      or call.inputs[3].shape
      != [batch, self.model.num_attention_heads if alibi else 1, length, keys]
      or call.inputs[3].dtype != (self.model.dtype if alibi else "bool")
      or call.inputs[0].shape[2:3] != [length]
      or any(t.shape[2:3] != [keys] for t in call.inputs[1:3])
    ):
      return False

    def operands(node, op, count, **attrs):
      if (
        node.op != "aten." + op
        or len(node.inputs) != count
        or any(t.source_output_index != 0 for t in node.inputs)
        or node.attrs != attrs
      ):
        raise ValueError(node.id)
      return [self.source(node, i) for i in range(count)]

    def boolean(node):
      (value,) = operands(
        node, "to.dtype_layout", 1, dtype="bool", layout="torch.strided", device="meta"
      )
      return value

    def positions(node, axes, size, start=None):
      for axis in reversed(axes):
        (node,) = operands(node, "unsqueeze.default", 1, arg_1=str(axis))
      if start is not None:
        (node,) = operands(node, "add.Tensor", 1, arg_1=str(start))
      operands(node, "arange.default", 0, arg_0=str(size), device="meta", pin_memory="False")

    try:
      mask = self.source(call, 3)
      if alibi:
        mask = self.falcon_alibi_mask(mask, keys)
      (joined,) = operands(mask, "expand.default", 1, arg_1=str([batch, -1, length, keys]))
      limits, padding = operands(joined, "__and__.Tensor", 2)
      initial, allowed = operands(limits, "__and__.Tensor", 2)
      seeds = [initial]
      bounds = boolean(allowed)
      lower_bound = None
      if window is not None:
        lower, upper = operands(bounds, "__and__.Tensor", 2)
        seed, after = operands(lower, "__and__.Tensor", 2)
        seeds.append(seed)
        left_key, cutoff = operands(boolean(after), "gt.Tensor", 2)
        (left_query,) = operands(cutoff, "sub.Tensor", 1, arg_1=str(window))
        lower_bound = (left_key.id, left_query.id)
        bounds = boolean(upper)
      key, query = operands(bounds, "le.Tensor", 2)
      if lower_bound is not None and lower_bound != (key.id, query.id):
        return False
      for seed in seeds:
        (origin,) = operands(
          seed, "new_ones.default", 1, arg_1="[]", dtype="bool", pin_memory="False"
        )
        if origin is not query:
          return False
      positions(key, (0, 1, 2), keys, offset)
      positions(query, (0, 1, 3), length, past)
      mask, rows, columns = operands(boolean(padding), "index.Tensor", 3)
      positions(rows, (1, 2, 3), batch)
      (source,) = operands(mask, "to.device", 1, arg_1="meta", arg_2="bool")
      return (
        columns is key
        and source is self.slot("input", "attention_mask")
        and mask.inputs[0].shape == [batch, past + length]
      )
    except (KeyError, ValueError):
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
      for port, t in enumerate(self.nodes[i].inputs)
      if self.links.get((i, port)) is source
    }

  def source(self, node: OpNode, port: int = 0) -> OpNode:
    return self.links[node.id, port]

  def unary(self, node: OpNode, op: str, *args) -> OpNode:
    if (
      node.op != "aten." + op
      or len(node.inputs) != 1
      or node.attrs != {f"arg_{i}": str(v) for i, v in enumerate(args, 1)}
    ):
      raise ValueError(node.id)
    return self.source(node)

  @staticmethod
  def unique(nodes: Iterable[OpNode]) -> OpNode:
    found = list(nodes)
    if len(found) != 1:
      raise KeyError("missing or ambiguous state path")
    return found[0]

  def slot(self, kind: str, label: str) -> OpNode:
    return self.unique(n for n in self.nodes.values() if n.kind == kind and n.label == label)

  @cached_property
  def logits_path(self) -> set[str]:
    if self.decoder_base == "decoder" or (
      self.family in ("t5", "mt5", "umt5", "longt5")
      and (self.model.resolved_class or "").endswith("Model")
    ):
      return self.ancestors(self.slot("output", "last_hidden_state"), set())
    return self.ancestors(self.slot("output", "logits"), set())

  def conv_step(self, i: int, local: list[OpNode], weight: str) -> tuple[OpNode, OpNode] | None:
    """The cache tail and depthwise kernel must consume the same history plus one token."""
    source = self.source
    conv = self.slot("input", f"past_conv_{i}")
    save = source(self.slot("output", f"present_conv_{i}"))
    kernel = self.unique(n for n in local if n.op == "aten.conv1d.default")
    if save.op != "aten.copy_.default" or save not in local or source(save) != conv:
      return None
    tail, window = source(save, 1), source(kernel)
    join = source(window)
    last = self.unique(n for n in local if n.op == "aten.slice.Tensor" and source(n) == kernel)
    batch, channels, width = conv.outputs[0].shape
    if (
      tail.op != "aten.slice.Tensor"
      or source(tail) != window
      or tail.attrs.get("arg_1") != "2"
      or tail.attrs.get("arg_2") != str(-width)
      or window.op != "aten.to.dtype"
      or join.op != "aten.cat.default"
      or join.attrs.get("arg_1") != "-1"
      or len(join.inputs) != 2
      or source(join) != conv
      or join.inputs[1].shape != [batch, channels, 1]
      or kernel.attrs.get("arg_6") != str(channels)
      or kernel.inputs[1].shape != [channels, 1, width]
      or self.by_weight[weight].id not in self.ancestors(source(kernel, 1), set())
      or last.attrs.get("arg_1") != "2"
      or last.attrs.get("arg_2") != "-1"
    ):
      return None
    return join, last

  def selective_rate(self, rate: OpNode, prefix: str) -> bool:
    """Check the live -exp(A_log.float()) when two calls can read the same parameter."""
    log = self.unary(self.unary(rate, "neg.default"), "exp.default")
    # FP32 selective and grouped scans reuse an earlier cast, except Falcon-Mamba.
    if self.family != "falcon_mamba" and self.model.dtype == "float32":
      log = self.unary(log, "to.dtype", "float32")
    return (
      log.op == "aten.to.dtype"
      and log.attrs == {"arg_1": "float32"}
      and len(log.inputs) == 1
      and log.inputs == self.by_weight[prefix + "A_log"].inputs
    )

  def scan_unary(self, node, name, *args, index=0):
    parent = self.unary(node, name, *args)
    if node.inputs[0].source_output_index != index:
      raise ValueError(node.id)
    return parent

  def scan_pair(self, node, name):
    if any(t.source_output_index != 0 for t in node.inputs):
      raise ValueError(node.id)
    return self.binary(node, name)

  def scan_inputs(
    self, stack: OpNode, width: int, size: int, dtype: str
  ) -> tuple[OpNode, OpNode, OpNode]:
    src, one, pair = self.source, self.scan_unary, self.scan_pair
    batch, length = self.trace.batch_size, self.trace.seq_len
    if (
      stack.op != "aten.stack.default"
      or stack.attrs != {"arg_1": "-1"}
      or len(stack.inputs) != length
      or stack.outputs[0].shape != [batch, width, length]
    ):
      raise ValueError(stack.id)
    # The recurrence carries FP32 state. A lower-precision cast belongs only to the read.
    previous = scan_inputs = None
    for j in range(length):
      read = one(src(stack, j), "select.int", 2, 0)
      cast, column = pair(read, "matmul.default")
      update = one(cast, "to.dtype", dtype)
      retained, added = pair(update, "add.Tensor")
      decay, prior = pair(retained, "mul.Tensor")
      factors = (
        one(decay, "select.int", 2, j),
        one(added, "select.int", 2, j),
        one(one(column, "unsqueeze.default", -1), "select.int", 1, j),
      )
      if previous is None:
        scan_inputs = factors
        if (
          prior.op != "aten.zeros.default"
          or prior.inputs
          or prior.attrs.get("arg_0") != str([batch, width, size])
          or prior.attrs.get("dtype") != dtype
        ):
          raise ValueError(stack.id)
      elif prior is not previous or factors != scan_inputs:
        raise ValueError(stack.id)
      if update.outputs[0].shape != [batch, width, size] or update.outputs[0].dtype != "float32":
        raise ValueError(stack.id)
      previous = cast if dtype == "float32" else update

    if scan_inputs is None:
      raise ValueError(stack.id)
    return scan_inputs

  def selective_prefill(self, i: int, batch: int, length: int) -> bool | None:
    """Follow the explicit zero-state scan from its ordered reads to the mixer inputs."""
    prefix = f"backbone.layers.{i}.mixer."
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") + "." == prefix]
    stacks = [n for n in local if n.op == "aten.stack.default"]
    if len(stacks) != 1:
      return None
    stack = stacks[0]
    src = self.source

    one, pair = self.scan_unary, self.scan_pair

    def transpose(node):
      return one(node, "transpose.int", 1, 2)

    def weight(name):
      return self.by_weight[prefix + name]

    try:
      project, x, out = (weight(k + "_proj.weight") for k in ("in", "x", "out"))
      if any(n.op not in ("nn.Linear", "aten.linear.default") for n in (project, x, out)):
        return None
      width, size = weight("A_log").inputs[0].shape
      dtype = project.outputs[0].dtype
      if length < 1 or any(n.id in self.broken for n in local) or out.id not in self.logits_path:
        return False
      start = (
        self.by_weight[f"backbone.layers.{i - 1}.mixer.out_proj.weight"]
        if i
        else self.slot("input", "input_ids")
      )
      if start.id not in self.ancestors(project, {start.id}):
        return False
      _, padding = pair(one(src(project), "to.dtype", dtype), "mul.Tensor")
      mask_input = self.slot("input", "attention_mask")
      if one(padding, "unsqueeze.default", 2) is not mask_input:
        return False

      a, drive, c = self.scan_inputs(stack, width, size, dtype)
      coefficient, step = pair(one(a, "exp.default"), "mul.Tensor")
      rate = one(one(coefficient, "unsqueeze.default", 2), "unsqueeze.default", 0)
      dt = one(step, "unsqueeze.default", 3)
      times, bias = pair(one(dt, "softplus.default"), "add.Tensor")
      if (
        not self.selective_rate(rate, prefix)
        or any(
          weight(w).op != "aten.to.dtype" or weight(w).attrs != {"arg_1": "float32"}
          for w in ("D", "dt_proj.bias")
        )
        or one(times, "tensor_split.indices", [length], 2) is not weight("dt_proj.weight")
        or one(one(bias, "unsqueeze.default", 1), "to.dtype", dtype) is not weight("dt_proj.bias")
      ):
        return False
      scaled, signal = pair(drive, "mul.Tensor")
      step, b = pair(scaled, "mul.Tensor")
      if one(step, "unsqueeze.default", 3) is not dt:
        return False
      b = one(one(b, "to.dtype", "float32"), "unsqueeze.default", 1)
      signal = one(one(signal, "to.dtype", "float32"), "unsqueeze.default", 3)
      split = self.unique(n for n in local if n.op == "aten.split_with_sizes.default")
      projection = weight("dt_proj.weight")
      widths = [projection.inputs[0].shape[1], size, size]
      if (
        projection.op != "aten.matmul.default"
        or one(split, "split_with_sizes.default", widths, -1) is not x
        or [t.shape for t in split.outputs] != [[batch, length, w] for w in widths]
      ):
        return False
      # Falcon normalizes the three split outputs separately before the scan.
      dt_view = src(projection, 1)
      for port, view in enumerate((dt_view, transpose(transpose(b)), transpose(transpose(c)))):
        index = 0 if self.family == "falcon_mamba" else port
        branch = (
          one(view, "tensor_split.indices", [length], 1, index=index) if port else transpose(view)
        )
        if self.family == "falcon_mamba":
          # The locked export uses type_as, the source export casts by dtype.
          if branch.op == "aten.type_as.default":
            if len(branch.inputs) != 2 or self.ports(branch, split) != {port}:
              return False
            normalized = src(branch)
          else:
            normalized = one(branch, "to.dtype", dtype)
          value, inv = pair(normalized, "mul.Tensor")
          variance = one(inv, "rsqrt.default")
          if (
            one(value, "to.dtype", "float32", index=port) is not split
            or (
              len(branch.inputs) == 2
              and src(branch, 1) is not (value if dtype == "float32" else split)
            )
            or variance.op != "aten.add.Tensor"
            or one(one(src(variance), "mean.dim", [-1], True), "pow.Tensor_Scalar", 2) is not value
          ):
            return False
        elif branch is not split:
          return False

      # Both the D skip and input term must use this same masked causal convolution.
      features = transpose(one(signal, "tensor_split.indices", [length], 2))
      masked, mask = pair(one(features, "to.dtype", dtype), "mul.Tensor")
      if src(x) is not features or one(mask, "unsqueeze.default", 2) is not mask_input:
        return False
      sliced = one(one(transpose(masked), "to.dtype", dtype), "silu.default")
      conv = one(sliced, "slice.Tensor", 2, 0, length)
      kernel = weight("conv1d.weight")
      chunk = one(src(conv), "to.dtype", dtype)
      if (
        conv.op != "aten.conv1d.default"
        or kernel.op != "aten.squeeze.dim"
        or kernel.attrs != {"arg_1": "1"}
        or (len(conv.inputs) == 3 and weight("conv1d.bias") is not conv)
        or conv.attrs
        != {
          "arg_3": "[1]",
          "arg_4": str([kernel.inputs[0].shape[-1] - 1]),
          "arg_5": "[1]",
          "arg_6": str(width),
        }
        or one(src(conv, 1), "unsqueeze.default", 1) is not kernel
        or transpose(one(chunk, "chunk.default", 2, 1)) is not project
      ):
        return False
      joined = transpose(one(src(out), "to.dtype", dtype))
      summed, gate = pair(one(joined, "cat.default", 2), "mul.Tensor")
      reads, skip = pair(summed, "add.Tensor")
      hidden, scale = pair(skip, "mul.Tensor")
      return (
        reads is stack
        and hidden is signal
        and one(one(scale, "unsqueeze.default", 2), "unsqueeze.default", 0) is weight("D")
        and one(one(gate, "silu.default"), "tensor_split.indices", [length], 2, index=1) is chunk
      )
    except (IndexError, KeyError, ValueError):
      return False

  def selective_residuals(self, cfg) -> None:
    """Walk the stream backwards from the final norm, allowing only identity cast reuse."""
    final = self.by_weight["backbone.norm_f.weight"]
    if final.id not in self.logits_path:
      raise ValueError("backbone.norm_f")
    state = self.nodes[self.norm_input(final) or ""]
    for i in reversed(range(self.depth)):
      layer = f"backbone.layers.{i}"
      norm = self.by_weight[layer + ".norm.weight"]
      if (
        not self.unit_add(state)
        or state.namespace.replace("/", ".") != layer
        or state.id in self.broken
      ):
        raise ValueError(layer)
      skip, branch = self.parents(state)
      if branch is not self.by_weight[layer + ".mixer.out_proj.weight"]:
        raise ValueError(layer + " mixer output")
      project = self.by_weight[layer + ".mixer.in_proj.weight"]
      incoming = self.source(project)
      if self.trace.mode == "prefill":
        masked = self.unary(incoming, "to.dtype", self.model.dtype)
        incoming = self.source(masked)
      if incoming is not norm:
        raise ValueError(layer + " mixer input")
      cast = self.nodes[self.norm_input(norm) or ""]
      state = self.unary(cast, "to.dtype", self.model.dtype)
      if cfg.residual_in_fp32:
        if skip.op != "aten.to.dtype" or skip.attrs != {"arg_1": "float32"}:
          raise ValueError(layer + " precision")
        skip = self.unary(skip, "to.dtype", "float32")
      # An unfolded BF16 stack must bypass the lossy downcast of its FP32 stream.
      if skip.namespace == norm.namespace and skip.inputs and skip.inputs[0].dtype == "float32":
        skip = self.unary(skip, "to.dtype", "float32")
      if skip is cast and cast.inputs[0].dtype == self.model.dtype:
        skip = state
      if skip is not state:
        raise ValueError(layer + " bypass")
    if state is not self.tables["backbone.embeddings.weight"]:
      raise ValueError("backbone.embeddings")

  def selective_state(self, i: int) -> bool | None:
    """Check the explicit single-token Mamba update and both cache writes."""
    prefix = f"backbone.layers.{i}.mixer."
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") + "." == prefix]
    source, unique = self.source, self.unique
    try:
      state = self.slot("input", f"past_recurrent_{i}")
      save_state = source(self.slot("output", f"present_recurrent_{i}"))
      chunk = unique(n for n in local if n.op == "aten.chunk.default")
      split = unique(n for n in local if n.op == "aten.split_with_sizes.default")
      dt = unique(n for n in local if n.op == "aten.softplus.default")
      read = unique(n for n in local if n.op == "aten.matmul.default" and len(self.parents(n)) == 2)
      project = self.by_weight[prefix + "in_proj.weight"]
      x = self.by_weight[prefix + "x_proj.weight"]
      out = self.by_weight[prefix + "out_proj.weight"]
      start = (
        self.by_weight[f"backbone.layers.{i - 1}.mixer.out_proj.weight"]
        if i
        else unique(n for n in self.nodes.values() if n.kind == "input" and n.label == "input_ids")
      )
      if start.id not in self.ancestors(project, {start.id}):
        return False
      if i == self.depth - 1:
        logits = unique(
          n for n in self.nodes.values() if n.kind == "output" and n.label == "logits"
        )
        if out.id not in self.ancestors(logits, {out.id}):
          return False
      step = self.conv_step(i, local, prefix + "conv1d.weight")
      if not step or save_state.op != "aten.copy_.default" or save_state not in local:
        return False
      join, last = step
      if (
        source(join, 1) != chunk
        or join.inputs[1].source_output_index != 0
        or chunk.attrs != {"arg_1": "2", "arg_2": "1"}
        or source(source(chunk)) != project
        or last.id not in self.ancestors(x, {last.id})
        or source(split) != x
      ):
        return False

      # The outer copy writes back to the cache. Only its value port
      # proves an update. Following the destination alone accepts stale state.
      write = source(save_state, 1)
      if source(save_state) != state or write.op != "aten.copy_.default":
        return False
      previous, value = source(write), source(write, 1)
      update = source(value)
      if not self.unit_add(update) or not self.unit_add(source(dt)):
        return False
      retained, added = source(update), source(update, 1)
      if retained is added or retained.op != "aten.mul.Tensor" or added.op != "aten.mul.Tensor":
        return False
      decay = source(retained, 1)
      exponent = self.unary(source(decay), "exp.default")
      if exponent.op != "aten.mul.Tensor" or exponent.attrs or len(exponent.inputs) != 2:
        return False
      rate = self.unary(source(exponent, 1), "to.dtype", "float32")
      drive = source(added)
      gate = unique(n for n in local if n.op == "aten.select.int" and source(n) == chunk)
      times, bias = self.parents(source(dt))
      dtype = project.outputs[0].dtype
      branch = self.unary(self.unary(source(out), "to.dtype", dtype), "transpose.int", 1, 2)
      gated = self.unary(self.unary(branch, "unsqueeze.default", -1), "to.dtype", dtype)
      if gated.op != "aten.mul.Tensor" or gated.attrs or not self.unit_add(source(gated)):
        return False
      result, skip = self.parents(source(gated))
      # FP32 exports reuse the cast used to discretize the input.
      signal = self.unary(source(added, 1), "unsqueeze.default", 2)
      hidden = self.unary(signal, "to.dtype", "float32")
      return (
        source(previous) == state
        and source(retained) == previous
        and self.selective_rate(rate, prefix)
        and dt.id in self.ancestors(source(exponent), {split.id})
        and self.unary(times, "select.int", 2, 0) is self.by_weight[prefix + "dt_proj.weight"]
        and self.unary(bias, "to.dtype", dtype) is self.by_weight[prefix + "dt_proj.bias"]
        and self.ports(dt, split) == {0}
        and drive.op == "aten.mul.Tensor"
        and dt.id in self.ancestors(source(drive), {split.id})
        and self.ports(source(drive, 1), split) == {1}
        and last.id in self.ancestors(source(added, 1), {split.id, last.id})
        and source(source(read)) == value
        and self.ports(source(read, 1), split) == {2}
        and gate.inputs[0].source_output_index == 1
        and self.unary(source(gated, 1), "silu.default") is gate
        and self.unary(result, "squeeze.dim", -1) is read
        and skip is self.by_weight[prefix + "D"]
        and skip.op == "aten.mul.Tensor"
        and not skip.attrs
        and len(skip.inputs) == 2
        and source(skip) is (signal if dtype == "float32" else hidden)
      )
    except (KeyError, IndexError, ValueError):
      return None

  @staticmethod
  def unit_sub(node: OpNode) -> bool:
    return (
      node.op == "aten.sub.Tensor"
      and len(node.inputs) == 2
      and node.attrs in ({}, {"alpha": "1"}, {"alpha": "1.0"})
    )

  def grouped_prefill(self, prefix: str, path: set[str], cfg) -> None:
    """Bind the within-chunk and carried reads, the decay difference and the D skip."""
    src = self.source
    live = [
      self.nodes[j] for j in path if self.nodes[j].namespace.replace("/", ".") + "." == prefix
    ]
    dt = self.unique(n for n in live if n.op == "aten.softplus.default")
    diff = self.unique(n for n in live if n.op == "aten.sub.Tensor")
    total = self.unique(n for n in live if self.unit_add(n) and src(n).op == "aten.reshape.default")
    combined = self.unary(src(src(total)), "contiguous.default")
    diag, carried = self.parents(combined)
    tail, cumulative = self.parents(diff)
    nemotron = self.family == "nemotron_h"
    heads = cfg.mamba_num_heads if nemotron else cfg.mamba_n_heads
    chunk = cfg.chunk_size if nemotron else cfg.mamba_chunk_size
    batch = self.trace.batch_size
    count = (self.trace.seq_len + chunk - 1) // chunk
    # The cumulative decay feeds both reads. A different partition can preserve numel.
    view = self.unary(src(cumulative), "permute.default", [0, 3, 1, 2])
    padded = self.unary(view, "reshape.default", [batch, -1, chunk, heads])
    if (
      padded.outputs[0].shape != [batch, count * chunk, heads]
      or view.outputs[0].shape != [batch, count, chunk, heads]
      or cumulative.outputs[0].shape != [batch, heads, count, chunk]
    ):
      raise ValueError(prefix + "chunk layout")
    skip = src(total, 1)
    times, bias = self.parents(src(dt))
    if (
      not self.unit_add(src(dt))
      or bias is not self.by_weight[prefix + "dt_bias"]
      or times.op != "aten.tensor_split.indices"
      or times.inputs[0].source_output_index != 2
      or not self.unit_sub(diff)
      or self.unary(tail, "slice.Tensor", 3, -1, 2**63 - 1) is not cumulative
      or cumulative.op != "aten.cumsum.default"
      or cumulative.attrs != {"arg_1": "-1"}
      or dt.id not in self.ancestors(cumulative, {times.id})
      or not self.unit_add(combined)
      or diag.op != "aten.einsum.default"
      or diag.attrs.get("arg_0") != "'bclsh,bcshp->bclhp'"
      or carried.op != "aten.mul.Tensor"
      or diff.id not in self.ancestors(src(carried), {cumulative.id})
      or skip.op != "aten.mul.Tensor"
      or src(skip) is not self.by_weight[prefix + "D"]
      or src(skip, 1).op != "aten.pad.default"
    ):
      raise ValueError(prefix)

  def grouped_state(self, i: int) -> bool | None:
    """Follow the one-token Mamba2 update, including the grouped B and C branches."""
    layer = f"model.layers.{i}."
    nemotron = self.family == "nemotron_h"
    prefix = layer + ("mixer." if nemotron else "mamba.")
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") + "." == prefix]
    if any(n.id in self.broken for n in local):
      return False
    source, unique = self.source, self.unique
    try:
      state = self.slot("input", f"past_recurrent_{i}")
      save = source(self.slot("output", f"present_recurrent_{i}"))
      step = self.conv_step(i, local, prefix + "conv1d.weight")
      if not step or save.op != "aten.copy_.default" or save not in local or source(save) != state:
        return False
      join, last = step
      project = self.by_weight[prefix + "in_proj.weight"]
      norm = self.by_weight[layer + ("norm.weight" if nemotron else "input_layernorm.weight")]
      splits = [n for n in local if n.op == "aten.split_with_sizes.default"]
      packed = source(source(join, 1))
      split = unique(n for n in splits if n != packed)
      batch, heads, dim, size = state.outputs[0].shape
      width = heads * dim
      channels = join.inputs[1].shape[1]
      groups, remainder = divmod(channels - width, 2 * size)
      if (
        groups <= 0
        or remainder
        or heads % groups
        or packed not in splits
        or source(packed) != project
        or norm.id not in self.ancestors(project, {norm.id})
        or source(join, 1).inputs[0].source_output_index != 1
        or last.id not in self.ancestors(split, {last.id})
      ):
        return False
      for node, widths in (
        (packed, [width, channels, heads]),
        (split, [width, groups * size, groups * size]),
      ):
        if node.attrs != {"arg_1": str(widths), "arg_2": "-1"} or [
          t.shape for t in node.outputs
        ] != [[batch, 1, w] for w in widths]:
          return False

      write = source(save, 1)
      if write.op != "aten.copy_.default" or source(write) != state:
        return False
      value = source(write, 1)
      if value.op != "aten.to.dtype":
        return False
      update = source(value)
      if not self.unit_add(update):
        return False
      retained, added = source(update), source(source(update, 1))
      if (
        retained.op != "aten.mul.Tensor"
        or source(retained) != state
        or added.op != "aten.mul.Tensor"
      ):
        return False
      decay, drive = source(source(retained, 1)), source(added)
      exponent = self.unary(decay, "exp.default")
      expanded = self.unary(source(exponent, 1), "to.dtype", "float32")
      axes = self.unary(expanded, "expand.default", [-1, dim, size])
      rate = self.unary(self.unary(axes, "unsqueeze.default", 2), "unsqueeze.default", 1)
      dt = unique(n for n in local if n.op == "aten.softplus.default")
      read = unique(n for n in local if n.op == "aten.bmm.default")
      # B drives the update and C reads it back. Both repeat within each group.
      for branch, port in ((source(drive, 1), 1), (source(source(read, 1)), 2)):
        shape = [batch, heads, 1, size] if port == 1 else [batch, heads, size]
        expand = self.unary(branch, "reshape.default", shape)
        # B and C are strided slices across batches, even with one head per group.
        if batch > 1 or heads != groups:
          expand = self.unary(expand, "contiguous.default")
        axes = [batch, groups, heads // groups, size]
        grouped = self.unary(expand, "expand.default", axes)
        view = self.unary(grouped, "reshape.default", [batch, groups, 1, size])
        if (
          expand.outputs[0].shape != axes
          or view.outputs[0].shape != [batch, groups, size]
          or source(view) != split
          or view.inputs[0].source_output_index != port
        ):
          return False
      out = self.by_weight[prefix + "out_proj.weight"]
      total = unique(
        n for n in local if n.op == "aten.add.Tensor" and source(n).op == "aten.view.default"
      )
      skip = source(total, 1)
      if (
        not self.unit_add(source(dt))
        or not self.unit_add(total)
        or source(source(total)) is not read
        or skip.op != "aten.mul.Tensor"
        or source(skip) is not source(source(added, 1))
        or source(source(skip, 1)) is not self.by_weight[prefix + "D"]
        or total.id not in self.ancestors(out, {split.id, packed.id})
      ):
        return False
      gate = unique(
        n
        for n in self.nodes.values()
        if n.namespace.replace("/", ".") == prefix + "norm" and n.op == "aten.silu.default"
      )
      return (
        exponent.op == "aten.mul.Tensor"
        and self.selective_rate(rate, prefix)
        and dt.id in self.ancestors(source(exponent), {packed.id})
        and self.ports(dt, packed) == {2}
        and self.by_weight[prefix + "dt_bias"].id
        in self.ancestors(source(source(dt), 1), {packed.id})
        and drive.op == "aten.mul.Tensor"
        and dt.id in self.ancestors(source(drive), {packed.id})
        and self.ports(source(added, 1), split) == {0}
        and source(source(source(read))) == value
        and self.ports(gate, packed) == {0}
        and {read.id, gate.id, self.by_weight[prefix + "D"].id}
        <= self.ancestors(out, {read.id, split.id})
        and out.id in self.logits_path
      )
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
      return None

  def binary(self, node: OpNode, op: str) -> tuple[OpNode, OpNode]:
    if (
      node.op != "aten." + op
      or len(node.inputs) != 2
      or (node.attrs and not (self.unit_add(node) or self.unit_sub(node)))
    ):
      raise ValueError(node.id)
    return self.source(node), self.source(node, 1)

  def delta_prefill(self, prefix: str, path: set[str]) -> None:
    """Check the exported triangular solve and sequential correction across chunks."""
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") + "." == prefix]
    src, one, pair = self.source, self.unary, self.binary
    cumulative = self.unique(n for n in local if n.op == "aten.cumsum.default")
    bias = self.by_weight[prefix + "dt_bias"]
    rate = self.unique(n for n in local if n.op == "aten.softplus.default")
    if (
      not self.unit_add(bias)
      or one(rate, "softplus.default") is not bias
      or rate.id not in self.ancestors(cumulative, {rate.id})
    ):
      raise ValueError(prefix + "dt_bias")
    buffer = self.unique(n for n in local if n.op == "aten.zeros_like.default" and n.id in path)
    values = src(buffer)
    inverse, _ = pair(values, "matmul.default")
    triangle, eye = pair(inverse, "add.Tensor")
    width = int(eye.attrs["arg_0"])
    if eye.op != "aten.eye.default" or width < 1 or cumulative.outputs[0].shape[-1] != width:
      raise ValueError(prefix + "identity")
    system = one(one(triangle, "neg.default"), "tril.default", -1)
    masked = one(src(system, 1), "exp.default")
    left, right = pair(src(masked), "sub.Tensor")
    if (
      one(left, "unsqueeze.default", 4) is not cumulative
      or one(right, "unsqueeze.default", 3) is not cumulative
    ):
      raise ValueError(prefix + "pairwise decay")

    rows, chunks = set(), {}
    for write in local:
      if write.op != "aten.copy_.default":
        continue
      slot, value = pair(write, "copy_.default")
      if slot.op == "aten.select.int":
        index = int(slot.attrs["arg_2"])
        if one(slot, "select.int", 2, index) is not buffer or index in chunks:
          raise ValueError(prefix + "chunk slot")
        chunks[index] = value
        continue
      index = int(slot.attrs["arg_3"])
      row, correction = pair(value, "add.Tensor")
      for view in (slot, row):
        selected = one(view, "slice.Tensor", 3, 0, index)
        if one(selected, "select.int", 3, index) is not triangle:
          raise ValueError(prefix + "row")
      scale, sub = pair(one(correction, "sum.dim_IntList", [-2]), "mul.Tensor")
      square = one(sub, "slice.Tensor", 4, 0, index)
      if (
        one(scale, "unsqueeze.default", -1) is not row
        or index in rows
        or one(square, "slice.Tensor", 3, 0, index) is not triangle
      ):
        raise ValueError(prefix + "triangular correction")
      rows.add(index)
    count = (self.trace.seq_len + width - 1) // width
    if (
      len(rows) != width - 1
      or len(chunks) != count
      or rows != set(range(1, width))
      or set(chunks) != set(range(count))
    ):
      raise ValueError(prefix + "incomplete solve")

    state = self.unique(n for n in local if n.op == "aten.zeros.default")
    updates = {}
    for node in local:
      if self.unit_add(node) and src(node).op == "aten.mul.Tensor":
        previous, scale = pair(src(node), "mul.Tensor")
        if previous.id in updates:
          raise ValueError(prefix + "duplicate update")
        updates[previous.id] = node, scale
    for index in range(count):
      inter, intra = pair(chunks[index], "add.Tensor")
      _, prior = pair(inter, "matmul.default")
      _, delta = pair(intra, "matmul.default")
      current, memory = pair(delta, "sub.Tensor")
      keys, history = pair(memory, "matmul.default")
      if (
        prior is not state
        or history is not state
        or one(current, "select.int", 2, index) is not values
        or src(one(keys, "select.int", 2, index)) is not inverse
      ):
        raise ValueError(prefix + "memory")
      update, scale = updates[state.id]
      factor = one(
        one(one(scale, "select.int", 2, index), "unsqueeze.default", 4), "unsqueeze.default", 3
      )
      if one(one(factor, "exp.default"), "select.int", 3, -1) is not cumulative:
        raise ValueError(prefix + "chunk decay")
      key, correction = pair(src(update, 1), "matmul.default")
      key = one(one(key, "transpose.int", -1, -2), "select.int", 2, index)
      decay = one(one(src(key, 1), "unsqueeze.default", -1), "exp.default")
      tail, base = pair(decay, "sub.Tensor")
      if (
        correction is not delta
        or base is not cumulative
        or one(tail, "slice.Tensor", 3, -1, 2**63 - 1) is not cumulative
      ):
        raise ValueError(prefix + "chunk update")
      state = update

  def delta_state(self, i: int) -> bool | None:
    """Follow the explicit one-token Gated DeltaNet recurrence and readout buffer."""
    prefix = f"model.layers.{i}.linear_attn."
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") + "." == prefix]
    source, unique = self.source, self.unique
    try:
      state = self.slot("input", f"past_recurrent_{i}")
      save = source(self.slot("output", f"present_recurrent_{i}"))
      step = self.conv_step(i, local, prefix + "conv1d.weight")
      if not step or save.op != "aten.copy_.default" or save not in local:
        return False
      join, last = step
      qkvz, ba, qkv = (
        unique(
          n for n in local if n.op == "aten.split_with_sizes.default" and len(n.outputs) == count
        )
        for count in (4, 2, 3)
      )
      project = self.by_weight[prefix + "in_proj_qkvz.weight"]
      gates = self.by_weight[prefix + "in_proj_ba.weight"]
      norm = self.by_weight[f"model.layers.{i}.input_layernorm.weight"]
      concat = source(source(join, 1))
      batch, heads, k, v = state.outputs[0].shape
      keys = qkvz.outputs[0].shape[2]
      ratio, remainder = divmod(heads, keys)
      if (
        remainder
        or not ratio
        or source(source(qkvz)) != project
        or source(source(ba)) != gates
        or source(project) != source(gates)
        or norm.id not in self.ancestors(project, {norm.id})
        or concat.op != "aten.cat.default"
        or [self.ports(n, qkvz) for n in self.parents(concat)] != [{0}, {1}, {2}]
        or last.id not in self.ancestors(qkv, {last.id})
      ):
        return False
      for split, dims, widths, axis in (
        (qkvz, [batch, 1, keys], [k, k, v * ratio, v * ratio], "3"),
        (ba, [batch, 1, keys], [ratio, ratio], "3"),
        (qkv, [batch, 1], [keys * k, keys * k, heads * v], "-1"),
      ):
        if split.attrs != {"arg_1": str(widths), "arg_2": axis} or [
          t.shape for t in split.outputs
        ] != [[*dims, w] for w in widths]:
          return False

      previous, update = source(save), source(save, 1)
      if previous.op != "aten.to.device" or source(previous) != state or not self.unit_add(update):
        return False
      retained, outer = source(update), source(update, 1)
      if (
        retained.op != "aten.mul.Tensor"
        or source(retained) != previous
        or outer.op != "aten.mul.Tensor"
      ):
        return False
      decay = source(source(source(retained, 1)))
      rate = unique(n for n in local if n.op == "aten.softplus.default")
      beta = unique(n for n in local if n.op == "aten.sigmoid.default")
      key, delta = source(source(outer)), source(source(outer, 1))
      if delta.op != "aten.mul.Tensor" or not self.unit_sub(source(delta)):
        return False
      value, memory = source(source(delta)), source(source(delta), 1)
      # The returned attention buffer aliases the selected destination of copy_.
      write = unique(
        n for n in local if n.op == "aten.copy_.default" and source(n).op == "aten.select.int"
      )
      buffer, read = source(source(write)), source(write, 1)
      out = self.by_weight[prefix + "out_proj.weight"]
      gate = unique(
        n
        for n in self.nodes.values()
        if n.namespace.replace("/", ".") == prefix + "norm" and n.op == "aten.silu.default"
      )
      for reduced, matrix in ((memory, retained), (read, update)):
        if reduced.op != "aten.sum.dim_IntList" or reduced.attrs.get("arg_1") != "[-2]":
          return False
        product = source(reduced)
        if (
          product.op != "aten.mul.Tensor"
          or source(product) != matrix
          or source(product, 1).attrs.get("arg_1") != "-1"
        ):
          return False
      query = source(source(source(read), 1))
      for vector in (query, key):
        repeats = [
          self.nodes[j]
          for j in self.ancestors(vector, {qkv.id})
          if self.nodes[j].op == "aten.repeat_interleave.self_int"
        ]
        if ratio > 1 and (
          len(repeats) != 1 or repeats[0].attrs != {"arg_1": str(ratio), "arg_2": "2"}
        ):
          return False
        if ratio == 1 and repeats:
          return False
      # Per-head log decay is -exp(A_log) * softplus(a + dt_bias).
      log_decay = source(source(source(source(decay))))
      if log_decay.op != "aten.mul.Tensor" or source(log_decay, 1) != rate:
        return False
      negative = source(log_decay)
      return (
        decay.op == "aten.exp.default"
        and negative.op == "aten.neg.default"
        and source(negative).op == "aten.exp.default"
        and source(source(negative)) == self.by_weight[prefix + "A_log"]
        and self.unit_add(source(rate))
        and source(rate) == self.by_weight[prefix + "dt_bias"]
        and self.ports(rate, ba) == {1}
        and self.ports(beta, ba) == {0}
        and beta.id in self.ancestors(source(delta, 1), {ba.id})
        and source(outer).attrs.get("arg_1") == "-1"
        and source(outer, 1).attrs.get("arg_1") == "-2"
        and source(source(source(memory), 1)) == key
        and self.ports(key, qkv) == {1}
        and self.ports(query, qkv) == {0}
        and self.ports(value, qkv) == {2}
        and source(query).op == "aten.div.Tensor"
        and source(query).attrs.get("arg_1") == str(k**0.5)
        and buffer.op == "aten.zeros_like.default"
        and source(buffer) == source(value)
        and source(write).attrs == {"arg_1": "2", "arg_2": "0"}
        and self.ports(gate, qkvz) == {3}
        and {gate.id, buffer.id} <= self.ancestors(out, {qkv.id, buffer.id})
        and out.id in self.logits_path
      )
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
      return None

  def hybrid_ffn_input(self, layer: str, ff: OpNode) -> OpNode:
    """Return the normalized input consumed by this live feed-forward branch."""
    if self.family == "granitemoehybrid":
      if ff.op == "aten.add.Tensor":
        if not self.unit_add(ff):
          raise ValueError(layer + "shared addition")
        ff = self.source(ff, 1)
      prefix = layer + "shared_mlp."
      first, last = ("input_linear",), "output_linear"
    else:
      delta = self.family == "qwen3_next"
      prefix = layer + ("mlp." if delta else "feed_forward.")
      if ff.op == "aten.reshape.default":
        gate = self.by_weight[prefix + "gate.weight"]
        flat = self.source(gate)
        if delta:
          flat = self.unary(flat, "reshape.default", [-1, self.model.hidden_size])
        norm = self.unary(flat, "view.default", [-1, self.model.hidden_size])
        self.unary(ff, "reshape.default", norm.outputs[0].shape)
        if ff.namespace.replace("/", ".") != prefix.rstrip(".") or gate.id not in self.ancestors(
          ff, {norm.id}
        ):
          raise ValueError(layer + "expert output")
        return norm
      if self.family in ("lfm2", "lfm2_moe"):
        first, last = ("w1", "w3"), "w2"
      else:
        first, last = ("gate_proj", "up_proj"), "down_proj"
    projections = [self.by_weight[prefix + name + ".weight"] for name in first]
    norm = self.source(projections[0])
    branch = self.ancestors(ff, {norm.id})
    if ff is not self.by_weight[prefix + last + ".weight"] or any(
      self.source(p) is not norm or p.id not in branch for p in projections
    ):
      raise ValueError(prefix + "projections")
    return norm

  def convolution_activation(self, prefix: str, path: set[str], activation: str) -> None:
    # Other SiLU calls gate the scan or the norm. Only follow the live convolution slice.
    local = [
      self.nodes[j] for j in path if self.nodes[j].namespace.replace("/", ".") + "." == prefix
    ]
    kernel = self.unique(n for n in local if n.op == "aten.conv1d.default")
    sliced = self.unique(n for n in local if self.links.get((n.id, 0)) is kernel)
    active = self.unique(n for n in local if self.links.get((n.id, 0)) is sliced)
    length = self.trace.seq_len
    start, end = (-length, 2**63 - 1) if self.trace.mode == "decode" else (0, length)
    op = "silu" if activation == "swish" else activation
    if (
      self.unary(sliced, "slice.Tensor", 2, start, end) is not kernel
      or self.unary(active, op + ".default") is not sliced
      or active.outputs[0].shape != [self.trace.batch_size, kernel.inputs[1].shape[0], length]
    ):
      raise ValueError(prefix)

  def hybrid_handoffs(self, cfg, mappings, conv_activation: str | None) -> None:
    """Walk each traced residual backwards, independent of the order of the graph nodes."""
    lfm = self.family in ("lfm2", "lfm2_moe")
    granite = self.family == "granitemoehybrid"
    nemotron = self.family == "nemotron_h"
    zamba = self.family == "zamba"
    table = self.tables["model.embeddings.weight" if nemotron else "model.embed_tokens.weight"]

    def before_norm(node, site):
      source = self.nodes[self.norm_input(node) or ""]
      weight = self.by_weight[site + ".weight"]
      if node.namespace.replace("/", ".") != site or weight.id not in self.ancestors(
        node, {source.id}
      ):
        raise ValueError(site)
      return source

    def join(node, prefix, reverse=False):
      if not self.unit_add(node) or node.namespace.replace("/", ".") != prefix.rstrip("."):
        raise ValueError(prefix + "residual")
      skip, branch = self.parents(node)
      if reverse:
        skip, branch = branch, skip
      if granite:
        branch = self.unary(branch, "mul.Tensor", cfg.residual_multiplier)
      # An FP32 no-op cast can be reused by both the norm and the bypass.
      if (
        skip.op == "aten.to.dtype"
        and skip.namespace.endswith("norm")
        and skip.inputs[0].dtype == "float32"
      ):
        skip = self.unary(skip, "to.dtype", "float32")
      return skip, branch

    head = self.source(self.slot("output", "logits"))
    if granite:
      head = self.unary(head, "div.Tensor", cfg.logits_scaling)
    if nemotron:
      head = self.unary(head, "to.dtype", "float32")
    if head is not self.by_weight["lm_head.weight"]:
      raise ValueError("output projection")
    if lfm:
      final, ff_norm = "embedding_norm", "ffn_norm"
    elif zamba or self.family == "bamba":
      final, ff_norm = "final_layernorm", "pre_ff_layernorm"
    else:
      final, ff_norm = "norm_f" if nemotron else "norm", "post_attention_layernorm"
    state = before_norm(self.source(head), "model." + final)
    mask_input = self.slot("input", "attention_mask") if self.trace.seq_len > 1 else None
    kinds = {m.traced_layer_idx: m.archetype.partition("|")[0] for m in mappings}
    if not self.depth or len(kinds) != self.depth:
      raise ValueError("representative count")
    for i in reversed(range(self.depth)):
      layer = f"model.layers.{i}."
      kind = kinds[i]
      if not zamba and not nemotron:
        state, ff = join(state, layer)
        norm = self.hybrid_ffn_input(layer, ff)
        if before_norm(norm, layer + ff_norm) is not state:
          raise ValueError(layer + "feed-forward input")

      root = layer + "mamba_decoder." if kind == "hybrid" else layer
      state, branch = join(state, root, reverse=lfm)
      if kind == "full_attention":
        op = root + attention_module(self.family) + "."
        inputs, output = ("q_proj", "k_proj", "v_proj"), attention_output_name(self.family)
      elif kind == "mlp" and nemotron:
        op = root + "mixer."
        inputs, output = ("up_proj",), "down_proj"
      elif self.family == "qwen3_next":
        op = root + "linear_attn."
        inputs, output = ("in_proj_qkvz", "in_proj_ba"), "out_proj"
      else:
        op = root + ("conv." if lfm else "mixer." if nemotron else "mamba.")
        inputs, output = ("in_proj",), "out_proj"
      if branch is not self.by_weight[op + output + ".weight"]:
        raise ValueError(op + "output")
      projections = [self.by_weight[op + name + ".weight"] for name in inputs]
      norm = self.source(projections[0])
      # DeltaNet's second projection reaches the readout via an in-place state write.
      path = self.ancestors(branch, {norm.id})
      if any(self.source(p) is not norm for p in projections) or projections[0].id not in path:
        raise ValueError(op + "input")
      if conv_activation is not None and kind in ("linear_attention", "hybrid"):
        try:
          self.convolution_activation(op, path, conv_activation)
        except (KeyError, IndexError, ValueError) as exc:
          raise ValueError(op + "convolution activation") from exc
      if self.trace.mode == "prefill" and kind not in ("full_attention", "mlp") and not lfm:
        try:
          if zamba:
            self.zamba_prefill(op, branch, cfg.n_mamba_heads)
          elif self.family == "qwen3_next":
            self.delta_prefill(op, path)
          else:
            self.grouped_prefill(op, path, cfg)
        except (KeyError, IndexError, ValueError) as exc:
          raise ValueError(op + "recurrent arithmetic") from exc
      # The official masking helper bypasses every single-token call, including prefill.
      if mask_input is not None and kind not in ("full_attention", "mlp"):
        product = self.unary(norm, "to.dtype", self.model.dtype)
        if product.op != "aten.mul.Tensor" or product.attrs:
          raise ValueError(op + "padding")
        norm, mask = self.parents(product)
        tail = self.unary(mask, "unsqueeze.default", 2)
        if self.unary(tail, "slice.Tensor", 1, -self.trace.seq_len, 2**63 - 1) is not mask_input:
          raise ValueError(op + "mask")
      incoming = before_norm(
        norm, root + ("operator_norm" if lfm else "norm" if nemotron else "input_layernorm")
      )
      if kind == "hybrid":
        # Zamba injects the shared branch before Mamba but skips it in the outer residual.
        incoming, bridge = join(incoming, root)
        attn = layer + "shared_transf.self_attn."
        concat = self.nodes[
          self.norm_input(self.source(self.by_weight[attn + "q_proj.weight"])) or ""
        ]
        if (
          bridge is not self.by_weight[layer + "linear.weight"]
          or self.parents(concat) != [state, table]
          or self.by_weight[attn + "o_proj.weight"].id not in self.ancestors(bridge, {concat.id})
        ):
          raise ValueError(layer + "shared bridge")
      if incoming is not state:
        raise ValueError(root + "bypass")
      if nemotron:
        state = self.unary(state, "to.dtype", self.model.dtype)
    if granite:
      state = self.unary(state, "mul.Tensor", cfg.embedding_multiplier)
    if state is not table:
      raise ValueError("embedding")

  def short_conv(self, i: int) -> bool | None:
    """LFM2 convolves B * x, then gates only the current position with C."""
    layer = f"model.layers.{i}."
    prefix = layer + "conv."
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") + "." == prefix]
    source = self.source
    try:
      step = self.conv_step(i, local, prefix + "conv.weight")
      if not step:
        return False
      join, last = step
      project = self.by_weight[prefix + "in_proj.weight"]
      norm = self.by_weight[layer + "operator_norm.weight"]
      out = self.by_weight[prefix + "out_proj.weight"]
      chunk = self.unique(n for n in local if n.op == "aten.chunk.default")
      left, right = source(join, 1), source(source(out))
      return (
        norm.id in self.ancestors(project, {norm.id})
        and source(source(chunk)) == project
        and chunk.attrs == {"arg_1": "3", "arg_2": "-2"}
        and left.op == right.op == "aten.mul.Tensor"
        and self.parents(left) == [chunk, chunk]
        and [t.source_output_index for t in left.inputs] == [0, 2]
        and source(right) == chunk
        and right.inputs[0].source_output_index == 1
        and source(right, 1).op == "aten.to.dtype"
        and source(source(right, 1)) == last
        and source(out).op == "aten.transpose.int"
        and source(out).attrs == {"arg_1": "-1", "arg_2": "-2"}
        and out.id in self.logits_path
      )
    except (KeyError, IndexError, ValueError):
      return None

  def rwkv_history(
    self,
    prefix: str,
    index: int,
    numerator: OpNode,
    denominator: OpNode,
    saved_peak: OpNode | None = None,
  ) -> tuple[OpNode, OpNode, OpNode]:
    """Recover the previous three planes from a stable read or state update."""
    pair, one = self.binary, self.unary
    old, new = pair(numerator, "add.Tensor")
    history, increment = pair(denominator, "add.Tensor")
    weight, num = pair(old, "mul.Tensor")
    same_weight, den = pair(history, "mul.Tensor")
    scale, value = pair(new, "mul.Tensor")
    if (
      same_weight is not weight
      or scale is not increment
      or one(value, "select.int", 1, index) is not self.by_weight[prefix + "value.weight"]
    ):
      raise ValueError(prefix + "weighted terms")
    left, peak = pair(one(weight, "exp.default"), "sub.Tensor")
    right, other = pair(one(increment, "exp.default"), "sub.Tensor")
    prior, key = pair(peak, "maximum.default")
    if other is not peak:
      raise ValueError(prefix + "peak")
    if saved_peak is None:
      # The exporter emits the addition twice. Only the current read uses time_first.
      first = self.by_weight[prefix + "time_first"]
      if (
        prior is not left
        or not self.unit_add(key)
        or not self.unit_add(right)
        or key.inputs[1] != first.inputs[1]
        or right.inputs[1] != first.inputs[1]
        or self.source(right) is not self.source(key)
      ):
        raise ValueError(prefix + "time_first")
      key = self.source(key)
    else:
      earlier, decay = pair(prior, "add.Tensor")
      same, other_decay = pair(left, "add.Tensor")
      rate = one(decay, "neg.default")
      if (
        peak is not saved_peak
        or key is not right
        or same is not earlier
        or decay is not other_decay
        or rate is not self.by_weight[prefix + "time_decay"]
        or rate.op != "aten.exp.default"
        or rate.attrs
        or len(rate.inputs) != 1
      ):
        raise ValueError(prefix + "time_decay")
      prior = earlier
    if (
      one(one(key, "to.dtype", "float32"), "select.int", 1, index)
      is not self.by_weight[prefix + "key.weight"]
    ):
      raise ValueError(prefix + "key position")
    return num, den, prior

  def rwkv_prefill_writes(self, prefix: str, buffer: OpNode) -> None:
    """Link each read to the preceding update, independent of node order."""
    reads = {}
    for write in self.nodes.values():
      if write.op != "aten.copy_.default" or write.namespace != buffer.namespace:
        continue
      slot, cast = self.binary(write, "copy_.default")
      index = int(slot.attrs["arg_2"])
      if self.unary(slot, "select.int", 1, index) is not buffer or index in reads:
        raise ValueError(prefix + "write position")
      ratio = self.unary(cast, "to.dtype", self.model.dtype)
      reads[index] = self.rwkv_history(prefix, index, *self.binary(ratio, "div.Tensor"))
    if not reads or len(reads) != self.trace.seq_len or set(reads) != set(range(len(reads))):
      raise ValueError(prefix + "incomplete readout")
    num, den, peak = reads[0]
    zero = self.unary(peak, "sub.Tensor", 1e38)
    for plane in (num, den, zero):
      if (
        plane.op != "aten.zeros_like.default"
        or plane.attrs.get("dtype") != "float32"
        or len(plane.inputs) != 1
        or self.unary(self.source(plane), "select.int", 1, 0)
        is not self.by_weight[prefix + "key.weight"]
      ):
        raise ValueError(prefix + "initial state")
    # Logits-only prefill need not materialize a final unused update.
    for index in range(1, len(reads)):
      if self.rwkv_history(prefix, index - 1, *reads[index]) != reads[index - 1]:
        raise ValueError(prefix + "history")

  def rwkv_shift(self, prefix: str, name: str, hidden: OpNode) -> OpNode:
    mix = self.source(self.by_weight[prefix + name + ".weight"])
    current, previous = self.binary(mix, "add.Tensor")
    shifted, complement = self.binary(previous, "mul.Tensor")
    if (
      current.op != "aten.mul.Tensor"
      or current.attrs
      or len(current.inputs) != 2
      or self.source(current) is not hidden
      or complement.op != "aten.rsub.Scalar"
      or complement.attrs != {"arg_1": "1"}
      or complement.inputs != current.inputs[1:]
      or self.by_weight[prefix + "time_mix_" + name] not in (current, complement)
    ):
      raise ValueError(prefix + name)
    if self.trace.mode == "decode":
      batch, width = self.trace.batch_size, self.model.hidden_size
      token = [batch, 1, width]
      if self.trace.seq_len != 1 or any(
        n.outputs[0].shape != token for n in (hidden, current, previous, mix)
      ):
        raise ValueError(prefix + name + " token shape")
      # [B,H] aligns B with the time axis of [B,1,H] unless B is one.
      if shifted.op == "aten.unsqueeze.default":
        if shifted.outputs[0].shape != token:
          raise ValueError(prefix + name + " time axis")
        shifted = self.unary(shifted, "unsqueeze.default", 1)
      elif batch != 1:
        raise ValueError(prefix + name + " batch broadcast")
    return shifted

  def rwkv_residuals(self, cfg) -> None:
    """Follow the time and channel branches, including RWKV's inference rescaling."""
    every = cfg.rescale_every
    final = self.by_weight["rwkv.ln_out.weight"]
    if final.id not in self.logits_path or (
      0 < every <= cfg.num_hidden_layers and self.depth != cfg.num_hidden_layers
    ):
      raise ValueError("rwkv.ln_out or rescale schedule")
    state = self.source(final)
    for i in reversed(range(self.depth)):
      layer = f"rwkv.blocks.{i}"
      if every > 0 and (i + 1) % every == 0:
        state = self.unary(state, "div.Tensor", 2)
      for part, site in (("feed_forward", "ln2"), ("attention", "ln1")):
        prefix = f"{layer}.{part}."
        norm = self.by_weight[f"{layer}.{site}.weight"]
        if not self.unit_add(state) or state.namespace.replace("/", ".") != layer:
          raise ValueError(layer + " " + part)
        state, branch = self.parents(state)
        if self.source(norm) is not state:
          raise ValueError(prefix + "bypass")
        attention = part == "attention"
        # In evaluation mode the two output weights are divided in-place before use.
        product = self.source(branch) if attention else branch
        if product.op != "aten.mul.Tensor" or product.attrs or len(product.inputs) != 2:
          raise ValueError(prefix + "receptance")
        gate, value = self.parents(product)
        projection = branch if attention else value
        if self.unary(gate, "sigmoid.default") is not self.by_weight[prefix + "receptance.weight"]:
          raise ValueError(prefix + "gate")
        key = self.by_weight[prefix + "key.weight"]
        if attention:
          if value.op != "aten.zeros_like.default" or self.source(value) is not key:
            raise ValueError(prefix + "readout")
          if self.trace.mode == "prefill":
            self.rwkv_prefill_writes(prefix, value)
        else:
          relu = self.unary(self.source(value), "square.default")
          if self.unary(relu, "relu.default") is not key:
            raise ValueError(prefix + "key")
        weight = self.by_weight[prefix + ("output.weight" if attention else "value.weight")]
        if projection.op not in ("nn.Linear", "aten.linear.default") or len(projection.inputs) != 2:
          raise ValueError(prefix + "projection")
        if every > 0:
          if (
            self.source(projection, 1) is not weight
            or weight.op != "aten.div_.Tensor"
            or weight.attrs != {"arg_1": str(2 ** (i // every))}
            or len(weight.inputs) != 1
          ):
            raise ValueError(prefix + "weight scale")
        elif projection is not weight:
          raise ValueError(prefix + "weight")
        if self.trace.mode == "prefill":
          for name in ("key", "receptance", "value") if attention else ("key", "receptance"):
            shifted = self.rwkv_shift(prefix, name, norm)
            if self.unary(shifted, "pad.default", [0, 0, 1, -1], "'constant'", 0.0) is not norm:
              raise ValueError(prefix + name)
    if (
      state is not self.by_weight["rwkv.blocks.0.pre_ln.weight"]
      or self.source(state) is not self.tables["rwkv.embeddings.weight"]
    ):
      raise ValueError("rwkv.blocks.0.pre_ln")

  def recurrent_gemma(self) -> tuple[str, str]:
    """Account for every layer before scoring the two temporal paths independently."""
    folding, kinds = self.graph.layer_folding, self.model.layer_types
    if not kinds or not folding.mappings:
      return "unsupported", "unsupported"
    invalid = ("mismatch", "mismatch")
    groups: dict[int, list[int]] = {}
    ranks = {}
    for i, kind in enumerate(kinds):
      owner = ranks.setdefault(kind, len(ranks)) if folding.folded else i
      groups.setdefault(owner, []).append(i)
    if (
      folding.original_num_layers != len(kinds)
      or self.model.num_hidden_layers != len(kinds)
      or self.depth != len(groups)
      or sorted(m.traced_layer_idx for m in folding.mappings) != list(groups)
    ):
      return invalid
    states, attention = [], []
    for m in folding.mappings:
      indices = groups[m.traced_layer_idx]
      kind = kinds[indices[0]]
      if (
        kind not in ("linear_attention", "sliding_attention")
        or m.archetype != kind + "|dense"
        or m.original_layer_indices != indices
        or m.repeat_count != len(indices)
      ):
        return invalid
      if kind == "linear_attention":
        states.append(self.gemma_recurrence(m.traced_layer_idx))
      else:
        attention.append(self.gemma_attention(m.traced_layer_idx))
    return _status(states), _status(attention)

  def gemma_linear(self, site: str, inputs: int, outputs: int, *, bias: bool = True) -> OpNode:
    node = self._condition_linear(site, bias=bias)
    shapes = [[outputs, inputs], [outputs]] if bias else [[outputs, inputs]]
    for tensor, shape, role in zip(node.inputs[1:], shapes, ("weight", "bias")):
      if (
        tensor.role != "weight"
        or self.weights[tensor.weight_id or ""].fqn != f"{site}.{role}"
        or tensor.shape != shape
        or tensor.dtype != self.model.dtype
      ):
        raise ValueError(site)
    self.require_activation(node, [self.trace.batch_size, self.trace.seq_len, outputs])
    return node

  def gemma_attention(self, i: int) -> bool | None:
    prefix = f"model.layers.{i}.temporal_block."
    hidden, width, kv = self.model.hidden_size, self.model.head_dim, self.model.num_key_value_heads
    heads = self.model.num_attention_heads
    if not hidden or not width or not kv or not heads:
      return None
    try:
      norm = self.norm_result(f"model.layers.{i}.temporal_pre_norm")
      bias = prefix + "q_proj.bias" in self.by_weight
      for role in "qkv":
        size = width * (heads if role == "q" else kv)
        proj = self.gemma_linear(prefix + role + "_proj", hidden, size, bias=bias)
        if self.source(proj) is not norm:
          return False
      out = self.gemma_linear(prefix + "o_proj", heads * width, hidden)
      return out.id in self.logits_path and self.attention(prefix)
    except (KeyError, IndexError):
      return None
    except ValueError:
      return False

  def gemma_prefill_scan(
    self, site: str, read: OpNode, join: OpNode, width: int
  ) -> tuple[OpNode, OpNode]:
    """Recover decay and drive through the selected views written before linear_out."""
    batch, length, dtype = self.trace.batch_size, self.trace.seq_len, self.model.dtype
    one, pair, src = self.unary, self.binary, self.source
    # copy_ aliases the selected buffer. There is no value edge from it to the join.
    local = []
    consumed = False
    for node in self.graph.nodes:
      if node is join:
        consumed = True
      if node.namespace == site:
        if consumed and node.op == "aten.copy_.default":
          raise ValueError("late RG-LRU write")
        local.append(node)
    writes = [n for n in local if n.op == "aten.copy_.default"]
    used = {t.source_node_id for n in local for t in n.inputs}
    shape = [batch, width]
    if length == 1 and not writes:
      # This branch emits decay and an internal FP32 state, but reads the drive directly.
      state = self.unique(n for n in local if n.op == "aten.to.dtype" and n.id not in used)
      slot = one(state, "to.dtype", "float32")
      self.require_activation(slot, shape)
      if (
        one(slot, "select.int", 1, 0) is not read
        or len(state.outputs) != 1
        or state.outputs[0].shape != shape
        or state.outputs[0].dtype != "float32"
      ):
        raise ValueError("wrong RG-LRU initial read")
      decay = self.unique(n for n in local if n.op == "aten.mul.Tensor" and n.id not in used)
      return decay, read
    if (
      len(writes) != length
      or length <= 1
      or read.namespace != site
      or read.op != "aten.zeros_like.default"
      or read.attrs != {"pin_memory": "False"}
      or len(read.inputs) != 1
    ):
      raise ValueError("invalid RG-LRU readout")
    drive = src(read)
    decay = previous = None
    for step, write in enumerate(writes):
      slot, cast = pair(write, "copy_.default")
      if one(slot, "select.int", 1, step) is not read:
        raise ValueError("wrong RG-LRU destination")
      update = one(cast, "to.dtype", dtype)
      product, addend = pair(update, "add.Tensor")
      factor, prior = pair(product, "mul.Tensor")
      for node in (write, slot, cast):
        self.require_activation(node, shape)
      for node in (update, product, addend, factor, prior):
        if (
          node.namespace != site
          or len(node.outputs) != 1
          or node.outputs[0].shape != shape
          or node.outputs[0].dtype != "float32"
        ):
          raise ValueError("wrong RG-LRU accumulator")
      selected = one(factor, "to.dtype", "float32")
      coefficient = one(selected, "select.int", 1, step)
      token = one(addend, "to.dtype", "float32")
      for node in (selected, token):
        self.require_activation(node, shape)
      if (
        one(token, "select.int", 1, step) is not drive
        or (decay is not None and decay is not coefficient)
        or prior.op != "aten.to.dtype_layout"
        or len(prior.inputs) != 1
        or prior.attrs != {"dtype": "float32", "layout": "torch.strided", "device": "meta"}
      ):
        raise ValueError("wrong RG-LRU step")
      history = src(prior)
      if previous is None:
        if (
          history.op != "aten.zeros.default"
          or history.namespace != site
          or history.inputs
          or history.attrs
          != {"arg_0": str(shape), "dtype": "float32", "device": "meta", "pin_memory": "False"}
          or len(history.outputs) != 1
          or history.outputs[0].shape != shape
          or history.outputs[0].dtype != "float32"
        ):
          raise ValueError("wrong RG-LRU initial state")
      elif history is not previous:
        raise ValueError("wrong RG-LRU carry")
      # FP32 to FP32 is an alias. Reduced precision must keep the unrounded sum.
      previous = cast if dtype == "float32" else update
      decay = coefficient
    if decay is None:
      raise KeyError("missing RG-LRU decay")
    # The first slice supplies the initial state's shape, not a value edge to zeros.
    initial = self.unique(n for n in local if n.op == "aten.select.int" and n.id not in used)
    self.require_activation(initial, shape)
    if one(initial, "select.int", 1, 0) is not drive:
      raise ValueError("wrong RG-LRU initial slice")
    return decay, drive

  def gemma_decode_step(
    self, i: int, x: OpNode, conv: OpNode, biased: OpNode, read: OpNode
  ) -> tuple[OpNode, OpNode]:
    src, one, pair = self.source, self.unary, self.binary
    batch, dtype = self.trace.batch_size, self.model.dtype
    width, _, kernel = conv.inputs[0].shape
    axes = [batch, 1, width]

    def history(role, shape, precision):
      label = f"{role}_{i}"
      past = self.state_slot(self.graph, "input", "past_" + label, shape, precision)
      saved = self.state_slot(self.graph, "output", "present_" + label, shape, precision)
      return past, src(saved)

    past, tail = history("conv", [batch, width, kernel - 1], dtype)
    window = one(tail, "slice.Tensor", 2, 1, 2**63 - 1)
    if (
      window.op != "aten.cat.default"
      or window.attrs != {"arg_1": "-1"}
      or len(window.inputs) != 2
      or src(window) is not past
      or one(src(window, 1), "transpose.int", 1, 2) is not x
      or conv.op != "aten.select.int"
      or len(conv.inputs) != 1
      or conv.attrs != {"arg_1": "1", "arg_2": "0"}
      or biased.op != "aten.add.Tensor"
      or biased.attrs
      or len(biased.inputs) != 2
      or pair(one(src(biased), "sum.dim_IntList", [-1]), "mul.Tensor") != (window, conv)
    ):
      raise ValueError("wrong RG-LRU decode step")

    previous, saved = history("recurrent", [batch, width], "float32")
    update = one(read, "to.dtype", dtype)
    # A no-op FP32 cast aliases the accumulator. Reduced precision reads cannot feed it.
    if one(saved, "select.int", 1, -1) is not (read if dtype == "float32" else update):
      raise ValueError("wrong RG-LRU decode step")
    carry, drive = pair(update, "add_.Tensor")
    decay, prior = pair(carry, "mul.Tensor")
    for node in (update, carry, drive, decay, prior):
      if (
        len(node.outputs) != 1
        or node.outputs[0].shape != axes
        or node.outputs[0].dtype != "float32"
      ):
        raise ValueError("wrong RG-LRU decode step")
    if (
      prior.op != "aten.to.dtype_layout"
      or len(prior.inputs) != 1
      or prior.attrs != {"dtype": "float32", "layout": "torch.strided", "device": "meta"}
      or one(src(prior), "unsqueeze.default", 1) is not previous
    ):
      raise ValueError("wrong RG-LRU decode step")
    return one(decay, "to.dtype", "float32"), one(drive, "to.dtype", "float32")

  def gemma_recurrence(self, i: int) -> bool | None:
    """Check both projected branches, shared gates and the mode-specific temporal read."""
    src, one, pair = self.source, self.unary, self.binary
    batch, dtype = self.trace.batch_size, self.model.dtype
    heads, hidden = self.model.num_attention_heads, self.model.hidden_size
    if not heads or not hidden or self.model.activation != "gelu_pytorch_tanh":
      return None
    base = f"model.layers.{i}.temporal_block."
    site = f"model/layers.{i}/temporal_block/rg_lru"
    length, decode = self.trace.seq_len, self.trace.mode == "decode"

    def parameter(node, port, name, shape):
      t = node.inputs[port]
      if (
        self.by_weight[base + name] is not node
        or self.weights[t.weight_id].fqn != base + name
        or t.shape != shape
        or t.dtype != dtype
        or t.role != "weight"
      ):
        raise ValueError(name)

    try:
      conv = self.by_weight[base + "conv_1d.weight"]
      weight_port = 0 if decode else 1
      width, _, kernel = conv.inputs[weight_port].shape
      if min(width, kernel, heads) < 1 or width % heads or length < 1 or (decode and length != 1):
        return False
      axes = [batch, length, width]
      x = self.gemma_linear(base + "linear_x", hidden, width)
      y = self.gemma_linear(base + "linear_y", hidden, width)
      out = self.gemma_linear(base + "linear_out", width, hidden)
      norm = src(x)
      join = src(out)
      read, act = pair(join, "mul.Tensor")
      self.require_activation(norm, [batch, length, hidden])
      self.require_activation(read, axes)
      self.require_activation(act, axes)
      if (
        out.id not in self.logits_path
        or src(y) is not norm
        or norm is not self.norm_result(f"model.layers.{i}.temporal_pre_norm")
        or act.op != "aten.gelu.default"
        or act.attrs != {"approximate": "'tanh'"}
        or len(act.inputs) != 1
        or src(act) is not y
      ):
        return False

      parameter(conv, weight_port, "conv_1d.weight", [width, 1, kernel])
      biased = self.by_weight[base + "conv_1d.bias"]
      if decode:
        parameter(biased, 1, "conv_1d.bias", [width])
        decay, drive = self.gemma_decode_step(i, x, conv, biased, read)
      else:
        parameter(conv, 2, "conv_1d.bias", [width])
        attrs = {"arg_3": "[1]", "arg_4": str([kernel - 1]), "arg_5": "[1]", "arg_6": str(width)}
        if conv.op == "nn.Conv1d":
          attrs["aten_op"] = "aten.conv1d.default"
        if (
          conv.op not in ("nn.Conv1d", "aten.conv1d.default")
          or conv.attrs != attrs
          or len(conv.inputs) != 3
          or one(src(conv), "transpose.int", 1, 2) is not x
        ):
          return False
        self.require_activation(src(conv), [batch, width, length])
        self.require_activation(conv, [batch, width, length + kernel - 1])
        decay, drive = self.gemma_prefill_scan(site, read, join, width)

      self.require_activation(drive, axes)
      gated, scale = pair(drive, "mul.Tensor")
      reset, normalized = pair(one(scale, "to.dtype", dtype), "add.Tensor")
      mask, gamma = pair(normalized, "mul.Tensor")
      position_view = one(reset, "eq.Scalar", 0)
      positions = one(position_view, "unsqueeze.default", 2)
      if decode:
        if positions is not self.state_slot(
          self.graph, "input", "position_ids", [batch, 1], "int64"
        ):
          return False
      elif (
        not self.implicit_positions(positions)
        or position_view.inputs[0].shape != [1, length]
        or position_view.inputs[0].dtype != "int64"
      ):
        return False
      square = one(one(gamma, "sqrt.default"), "rsub.Scalar", 1)
      log_a = one(one(square, "exp.default"), "mul.Tensor", 2)
      if position_view.namespace != site or one(mask, "bitwise_not.default") is not reset:
        return False
      self.require_activation(decay, axes)
      a, keep = pair(decay, "mul.Tensor")
      if (
        mask is keep
        or one(keep, "bitwise_not.default") is not reset
        or one(a, "exp.default") is not log_a
      ):
        return False
      rate, param = pair(log_a, "mul.Tensor")
      parameter(param, 0, "rg_lru.recurrent_param", [width])
      filtered, input_gate = pair(gated, "mul.Tensor")
      self.require_activation(filtered, axes)
      sequence = one(filtered, "transpose.int", 1, 2)
      if decode:
        if one(sequence, "unsqueeze.default", -1) is not biased:
          return False
      else:
        self.require_activation(sequence, [batch, width, length])
        if (one(sequence, "slice.Tensor", 2, 0, length) if kernel > 1 else sequence) is not conv:
          return False
      if param.op != "aten.softplus.default" or param.attrs or len(param.inputs) != 1:
        return False

      size = width // heads
      for role, gate in (("input", input_gate), ("recurrent", one(rate, "mul.Tensor", -8.0))):
        name = f"rg_lru.{role}_gate_"
        view = one(one(gate, "sigmoid.default"), "reshape.default", axes)
        mm = one(view, "transpose.int", 0, 1)
        if mm.op != "aten.baddbmm.default" or mm.attrs or len(mm.inputs) != 3:
          return False
        bias = src(mm)
        parameter(mm, 2, name + "weight", [heads, size, size])
        parameter(bias, 0, name + "bias", [heads, size])
        parts = one(src(mm, 1), "permute.default", [1, 0, 2])
        if (
          bias.op != "aten.unsqueeze.default"
          or bias.attrs != {"arg_1": "1"}
          or len(bias.inputs) != 1
          or one(parts, "reshape.default", [batch * length, heads, size]) is not filtered
        ):
          return False
      return True
    except (KeyError, IndexError):
      return None
    except ValueError:
      return False

  def rwkv_state(self, graph: GraphIR, i: int) -> bool | None:
    """RWKV writes two shifts and three accumulator planes through selected views."""
    if self.model.hidden_size is None:
      return None
    shape = [self.trace.batch_size, self.model.hidden_size]
    base = f"rwkv.blocks.{i}."
    local = [n for n in self.nodes.values() if n.namespace.startswith(f"rwkv/blocks.{i}/")]
    source = self.source
    try:
      reads, values = [], []
      for plane in range(5):
        label = f"recurrent_{i}_{plane}"
        dtype = self.model.dtype if plane < 2 else "float32"
        past = self.state_slot(graph, "input", "past_" + label, shape, dtype)
        present = self.state_slot(graph, "output", "present_" + label, shape, dtype)
        result = source(present)
        stack = self.unary(result, "select.int", 2, i)
        if (
          stack.op != "aten.stack.default"
          or stack.attrs != {"arg_1": "-1"}
          or len(stack.inputs) != self.depth
          or len(stack.outputs) != 1
          or stack.outputs[0].shape != [*shape, self.depth]
          or stack.outputs[0].dtype != dtype
          or source(stack, i) is not past
        ):
          return False
        selects = [n for n in local if n.op == "aten.select.int" and source(n) == stack]
        if any(len(n.inputs) != 1 or n.attrs != result.attrs for n in selects):
          return False
        write = self.unique(
          n for n in local if n.op == "aten.copy_.default" and source(n) in selects
        )
        reads.append(self.unique(n for n in selects if n != source(write)))
        values.append(self.binary(write, "copy_.default")[1])
        if any(
          len(n.outputs) != 1 or n.outputs[0].shape != shape or n.outputs[0].dtype != dtype
          for n in (*selects, values[-1], write, result)
        ):
          return False

      for plane, role, norm in ((0, "feed_forward", "ln2"), (1, "attention", "ln1")):
        hidden = self.by_weight[base + norm + ".weight"]
        shift = values[plane]
        if (
          shift.op != "aten.select.int"
          or source(shift) != hidden
          or shift.attrs != {"arg_1": "1", "arg_2": "-1"}
        ):
          return False
        for name in ("key", "receptance") if plane == 0 else ("key", "receptance", "value"):
          if self.rwkv_shift(base + role + ".", name, hidden) is not reads[plane]:
            return False

      prefix = base + "attention."
      key = self.by_weight[prefix + "key.weight"]
      buffer = self.unique(
        n for n in local if n.op == "aten.zeros_like.default" and source(n) == key
      )
      write = self.unique(
        n for n in local if n.op == "aten.copy_.default" and source(source(n)) == buffer
      )
      slot, cast = self.binary(write, "copy_.default")
      if self.unary(slot, "select.int", 1, 0) is not buffer or buffer.id not in self.logits_path:
        return False
      ratio = self.unary(cast, "to.dtype", self.model.dtype)
      # Both the read and the update must start from the same three cache planes.
      history = tuple(reads[2:])
      return (
        self.rwkv_history(prefix, 0, *self.binary(ratio, "div.Tensor")) == history
        and self.rwkv_history(prefix, 0, values[2], values[3], values[4]) == history
      )
    except ValueError:
      return False
    except (KeyError, IndexError):
      return None

  def zamba_prefill(self, prefix: str, out: OpNode, heads: int) -> None:
    """Validate each ordered scan before concatenating head outputs."""
    src, one, pair = self.source, self.unary, self.binary
    dtype = self.model.dtype
    merged = one(one(src(out), "to.dtype", dtype), "transpose.int", 1, 2)
    count, width, size = self.by_weight[prefix + "A_log"].inputs[0].shape
    if (
      merged.op != "aten.cat.default"
      or merged.attrs != {"arg_1": "1"}
      or len(merged.inputs) != heads
      or count != heads
    ):
      raise ValueError(prefix + "heads")
    for head in range(heads):
      gated, gate = pair(src(merged, head), "mul.Tensor")
      stack, skip = pair(gated, "add.Tensor")
      signal, scale = pair(skip, "mul.Tensor")
      d = one(
        one(one(scale, "unsqueeze.default", 2), "unsqueeze.default", 0), "to.dtype", "float32"
      )
      a, drive, column = self.scan_inputs(stack, width, size, dtype)
      coefficient, step = pair(one(a, "exp.default"), "mul.Tensor")
      dt = one(step, "unsqueeze.default", 3)
      times, bias = pair(one(dt, "softplus.default"), "add.Tensor")
      selected = one(one(bias, "unsqueeze.default", 1), "to.dtype", dtype)
      scaled, hidden = pair(drive, "mul.Tensor")
      if (
        one(selected, "select.int", 0, head) is not self.by_weight[prefix + "dt_proj_bias"]
        or src(one(times, "select.int", 0, head)) is not self.by_weight[prefix + "dt_proj_weight"]
        or one(src(scaled), "unsqueeze.default", 3) is not dt
        or one(one(hidden, "to.dtype", "float32"), "unsqueeze.default", 3) is not signal
        or d.inputs != self.by_weight[prefix + "D"].inputs
      ):
        raise ValueError(prefix + "step")
      rate = one(one(coefficient, "unsqueeze.default", 2), "unsqueeze.default", 0)
      b = one(one(src(scaled, 1), "to.dtype", "float32"), "unsqueeze.default", 1)
      for view in (signal, d, rate, one(gate, "silu.default")):
        if view.op != "aten.select.int" or view.attrs != {"arg_1": "0", "arg_2": str(head)}:
          raise ValueError(prefix + "head")
      for port, data in ((1, b), (2, column)):
        view = one(one(data, "transpose.int", 1, 2), "transpose.int", 1, 2)
        if (
          one(view, "select.int", 0, head).op != "aten.split_with_sizes.default"
          or view.inputs[0].source_output_index != port
        ):
          raise ValueError(prefix + "B/C")

  def zamba_state(self, i: int, hybrid: bool) -> bool | None:
    """Each Zamba head updates a slice of its own state, including at shared attention calls."""
    layer = f"model.layers.{i}." + ("mamba_decoder." if hybrid else "")
    prefix = layer + "mamba."
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".") + "." == prefix]
    source, unique = self.source, self.unique
    try:
      state = self.slot("input", f"past_recurrent_{i}")
      step = self.conv_step(i, local, prefix + "conv1d.weight")
      if not step or source(self.slot("output", f"present_recurrent_{i}")) != state:
        return False
      join, last = step
      heads = state.outputs[0].shape[1]
      chunk = unique(n for n in local if n.op == "aten.chunk.default")
      split = unique(n for n in local if n.op == "aten.split_with_sizes.default")
      merged = unique(
        n for n in local if n.op == "aten.cat.default" and n.attrs.get("arg_1") == "1"
      )
      project = self.by_weight[prefix + "in_proj.weight"]
      out = self.by_weight[prefix + "out_proj.weight"]
      norm = self.by_weight[layer + "input_layernorm.weight"]
      if (
        source(project) != norm
        or project.id not in self.ancestors(chunk, {norm.id})
        or self.ports(source(join, 1), chunk) != {0}
        or {last.id, self.by_weight[prefix + "x_proj_weight"].id} - self.ancestors(split, {last.id})
        or len(merged.inputs) != heads
        or out.id not in self.logits_path
        or merged.id not in self.ancestors(out, {merged.id})
      ):
        return False
      if hybrid:
        attention = self.by_weight[f"model.layers.{i}.shared_transf.self_attn.o_proj.weight"]
        linear = self.by_weight[f"model.layers.{i}.linear.weight"]
        if linear.id not in self.ancestors(norm, {linear.id}) or attention.id not in self.ancestors(
          linear, {attention.id}
        ):
          return False
      writes = [n for n in local if n.op == "aten.copy_.default" and source(n) != source(join)]
      if len(writes) != heads:
        return None
      for head in range(heads):
        readout = source(merged, head)
        branch = self.ancestors(readout, {split.id, last.id, chunk.id})
        reads = [
          self.nodes[j]
          for j in branch
          if self.nodes[j].op == "aten.matmul.default"
          and len(self.parents(self.nodes[j])) == 2
          and source(self.nodes[j]).op == "aten.to.dtype"
        ]
        read = unique(reads)
        value = source(source(read))
        write = next((w for w in writes if source(w, 1) == value), None)
        if write is None or value.op != "aten.to.dtype" or not self.unit_add(source(value)):
          return False
        previous = source(write)
        if (
          previous.op != "aten.to.dtype"
          or previous.attrs.get("arg_1") != "float32"
          or state.outputs[0].dtype != "float32"
        ):
          return False
        selected = source(previous)
        if (
          selected.op != "aten.select.int"
          or source(selected) != state
          or selected.attrs != {"arg_1": "1", "arg_2": str(head)}
        ):
          return False
        retained, added = source(source(value)), source(source(value), 1)
        if (
          retained.op != "aten.mul.Tensor"
          or source(retained) != previous
          or added.op != "aten.mul.Tensor"
        ):
          return False
        step_size = unique(
          self.nodes[j] for j in branch if self.nodes[j].op == "aten.softplus.default"
        )
        gated = source(source(readout))
        if (
          gated.op != "aten.mul.Tensor"
          or not self.unit_add(source(gated))
          or not self.unit_add(source(step_size))
        ):
          return False
        result, skip = self.parents(source(gated))
        signal = source(source(added, 1))
        bias = self.unary(source(source(step_size), 1), "to.dtype", self.model.dtype)
        scale = source(skip, 1)
        if (
          self.unary(result, "squeeze.dim", -1) is not read
          or skip.op != "aten.mul.Tensor"
          or source(skip) is not (signal if self.model.dtype == "float32" else source(signal))
          or scale.op != "aten.select.int"
          or scale.attrs != {"arg_1": "0", "arg_2": str(head)}
          or scale.inputs != self.by_weight[prefix + "D"].inputs
          or self.unary(bias, "select.int", 0, head) is not self.by_weight[prefix + "dt_proj_bias"]
        ):
          return False
        gate = source(gated, 1)
        drive = source(added)
        decay = source(source(retained, 1))
        if (
          drive.op != "aten.mul.Tensor"
          or decay.op != "aten.exp.default"
          or {step_size.id, self.by_weight[prefix + "A_log"].id} - self.ancestors(decay, {split.id})
          or self.ports(step_size, split) != {0}
          or self.by_weight[prefix + "dt_proj_weight"].id not in branch
          or step_size.id not in self.ancestors(source(drive), {split.id})
          or self.ports(source(drive, 1), split) != {1}
          or self.ports(source(read, 1), split) != {2}
          or last.id not in self.ancestors(source(added, 1), {last.id})
          or gate.op != "aten.silu.default"
          or self.ports(gate, chunk) != {1}
        ):
          return False
        # The head-major projections and gate use dim 0, the cache uses dim 1.
        if any(
          self.nodes[j].attrs.get("arg_2") != str(head)
          for j in branch
          if self.nodes[j].op == "aten.select.int" and self.nodes[j].attrs.get("arg_1") == "0"
        ):
          return False
      return True
    except (KeyError, IndexError, ValueError):
      return None

  def mla_heads(
    self,
    split: OpNode,
    projection: OpNode,
    length: int,
    sizes: list[int],
    dtype: str,
    *,
    compressed: bool = False,
  ) -> OpNode:
    """Recover the head-major tensor, even when token and head extents coincide."""
    batch, heads = self.trace.batch_size, self.model.num_attention_heads
    width = sum(sizes)
    leading = [batch, 1, length] if compressed else [batch, length]
    swap = self.unary(split, "split_with_sizes.default", sizes, -1)
    view = self.unary(swap, "transpose.int", 1, 2)
    if (
      not heads
      or min(sizes) <= 0
      or self.unary(view, "view.default", [batch, length, -1, width]) is not projection
      or projection.op not in ("nn.Linear", "aten.linear.default")
      or [t.shape for t in projection.outputs] != [leading + [heads * width]]
      or [t.shape for t in view.outputs] != [[batch, length, heads, width]]
      or [t.shape for t in swap.outputs] != [[batch, heads, length, width]]
      or [t.shape for t in split.outputs] != [[batch, heads, length, d] for d in sizes]
      or any(t.dtype != dtype for n in (projection, view, swap, split) for t in n.outputs)
    ):
      raise ValueError(split.id)
    return swap

  def mla_rotation(self, prefix: str, attn: OpNode, split: OpNode, key: OpNode, plain: int) -> bool:
    """Follow the trailing Q and K coordinates on the unexpanded, current token."""
    query = self.source(attn)
    qsplit, q = self.source(query), self.source(query, 1)
    batch, length = self.trace.batch_size, self.trace.seq_len
    width = (self.model.head_dim or 0) - plain
    projection = self.unique(
      self.by_weight[prefix + role]
      for role in ("q_proj.weight", "q_b_proj.weight")
      if prefix + role in self.by_weight
    )
    self.mla_heads(qsplit, projection, length, [plain, width], attn.inputs[0].dtype)
    if (
      width <= 0
      or width % 2
      or query.op != "aten.cat.default"
      or query.attrs != {"arg_1": "-1"}
      or len(query.inputs) != 2
      or query.inputs[0].source_output_index != 0
      or len(split.outputs) != 2
      or split.outputs[1].shape != [batch, length, width]
    ):
      return False

    def pair(node, op):
      if node.op != "aten." + op or node.attrs or len(node.inputs) != 2:
        raise ValueError(node.id)
      a, b = self.parents(node)
      return a, b

    def complex_phase(result, x, slot):
      flat, like = pair(result, "type_as.default")
      real = self.unary(flat, "flatten.using_ints", 3)
      product = self.unary(real, "view_as_real.default")
      coords, phase = pair(product, "mul.Tensor")
      view = self.unary(coords, "view_as_complex.default")
      cast = self.unary(view, "reshape.default", [*x.outputs[slot].shape[:-1], -1, 2])
      # For a float32 input export can reuse the cast as the type_as reference.
      same_type = like is cast and x.outputs[slot].dtype == "float32"
      if (
        self.unary(cast, "to.dtype", "float32") is not x
        or cast.inputs[0].source_output_index != slot
        or not (same_type or (like is x and result.inputs[1].source_output_index == slot))
      ):
        raise ValueError("wrong complex coordinates")
      return phase

    def interleaved(result, x, slot):
      if result.op != "aten.cat.default" or result.attrs != {"arg_1": "-1"}:
        raise ValueError(result.id)
      real, imag = self.parents(result)
      even_cos, odd_sin = pair(real, "sub.Tensor")
      odd_cos, even_sin = pair(imag, "add.Tensor")
      even, cos = pair(even_cos, "mul.Tensor")
      odd, sin = pair(odd_sin, "mul.Tensor")
      if pair(odd_cos, "mul.Tensor") != (odd, cos) or pair(even_sin, "mul.Tensor") != (even, sin):
        raise ValueError("wrong imaginary component")
      for start, part in enumerate((even, odd)):
        if (
          self.unary(part, "slice.Tensor", 3, start, 2**63 - 1, 2) is not x
          or part.inputs[0].source_output_index != slot
        ):
          raise ValueError("wrong interleaved coordinates")
      return cos, sin

    # The compressed key carries one rotary head regardless of the number of queries.
    raw = self.unique(
      n
      for n in self.nodes.values()
      if n.op == "aten.view.default"
      and self.parents(n) == [split]
      and n.inputs[0].source_output_index == 1
    )
    if self.unary(raw, "view.default", [batch, 1, length, width]) is not split:
      return False
    rows = batch if self.trace.mode == "decode" else 1
    params = self.model.rope_scaling or {}
    if params.get("rope_type", "default") not in ROTARY_GRIDS:
      raise KeyError("unsupported MLA rotary grid")
    _, scale = rotary_factors(params, self.model.max_position_embeddings)
    if self.family == "deepseek_v2":
      phase = complex_phase(q, qsplit, 1)
      if complex_phase(key, raw, 0) is not phase:
        return False

      # Later blocks may consume the device cast already made by a preceding block.
      def before_cast(node):
        if (
          node.op != "aten.to.dtype_layout"
          or len(node.inputs) != 1
          or node.attrs
          != {"dtype": "complex64", "layout": "torch.strided", "device": self.rotary_device}
        ):
          raise ValueError(node.id)
        return self.source(node)

      cast = self.unary(before_cast(phase), "unsqueeze.default", 1)
      scaled = before_cast(cast)
      seen = {cast.id}
      while scaled.op == "aten.to.dtype_layout":
        if scaled.id in seen:
          return False
        seen.add(scaled.id)
        scaled = before_cast(scaled)
      polar = self.unary(scaled, "mul.Tensor", scale)
      radius, angle = pair(polar, "polar.default")
      for node, dtype in ((scaled, "complex64"), (polar, "complex64"), (radius, "float32")):
        if (
          node.namespace != "model/rotary_emb"
          or len(node.outputs) != 1
          or node.outputs[0].shape != [rows, length, width // 2]
          or node.outputs[0].dtype != dtype
        ):
          return False
      return (
        radius.op == "aten.ones_like.default"
        and radius.attrs == {"pin_memory": "False"}
        and len(radius.inputs) == 1
        and self.source(radius) is angle
        and self.rotary_product(angle, rows, width)
      )
    if self.family == "deepseek_v3" and q.op == "aten.add.Tensor":
      return self.split_half_rotation(q, qsplit, 1) and self.split_half_rotation(key, raw)
    factors = interleaved(q, qsplit, 1)
    if interleaved(key, raw, 0) != factors:
      return False
    angles = []
    for factor, op in zip(factors, ("cos.default", "sin.default"), strict=True):
      half = self.unary(factor, "unsqueeze.default", 1)
      cast = self.unary(half, "slice.Tensor", 2, 0, width // 2)
      scaled = self.unary(cast, "to.dtype", attn.inputs[0].dtype)
      trig = self.unary(scaled, "mul.Tensor", scale)
      for node in (scaled, trig):
        if (
          node.namespace != "model/rotary_emb"
          or len(node.outputs) != 1
          or node.outputs[0].shape != [rows, length, width]
          or node.outputs[0].dtype != "float32"
        ):
          return False
      angles.append(self.unary(trig, op))
    return angles[0] is angles[1] and self.rotary_angles(angles[0], rows, width)

  def mla_expansion(
    self, local: list[OpNode], attn: OpNode, expansion: OpNode, key: OpNode, values: OpNode
  ) -> tuple[OpNode, int]:
    """Check both writes into the allocated key and return the shared rotary head."""
    batch, heads = self.trace.batch_size, self.model.num_attention_heads
    length = self.trace.seq_len + (self.trace.cache_len if self.trace.mode == "decode" else 0)
    width = self.model.head_dim or 0
    plain = values.outputs[0].shape[-1]
    value = attn.inputs[2].shape[-1]
    dtype = attn.inputs[0].dtype
    swap = self.mla_heads(values, expansion, length, [plain, value], dtype, compressed=True)
    shape = [batch, heads, length]
    if (
      not heads
      or width <= plain
      or attn.inputs[2].source_output_index != 1
      or len(key.inputs) != 1
      or self.source(key) is not swap
      or key.attrs != {"arg_1": str(shape + [width]), "pin_memory": "False"}
      or [t.shape for t in key.outputs] != [shape + [width]]
      or key.outputs[0].dtype != dtype
    ):
      raise ValueError(key.id)

    writes = {}
    for node in local:
      if node is attn:
        break
      if node.op != "aten.copy_.default":
        continue
      dest, src = self.binary(node, "copy_.default")
      if dest.op != "aten.slice.Tensor" or self.source(dest) is not key:
        raise ValueError(dest.id)
      start, stop, size = (0, plain, plain) if src is values else (plain, 2**63 - 1, width - plain)
      self.unary(dest, "slice.Tensor", 3, start, stop)
      if (
        start in writes
        or node.inputs[1].source_output_index != 0
        or len(node.outputs) != 1
        or any(t.shape != shape + [size] or t.dtype != dtype for t in node.inputs + node.outputs)
      ):
        raise ValueError(node.id)
      writes[start] = src
    if 0 not in writes:
      raise KeyError("missing plain key write")
    rotated = self.unary(writes[plain], "expand.default", [-1, heads, -1, -1])
    if [t.shape for t in rotated.outputs] != [[batch, 1, length, width - plain]]:
      raise ValueError(rotated.id)
    return rotated, plain

  def mla(self, prefix: str, graph: GraphIR) -> bool | None:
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
    key, values = (self.links.get((attn.id, i)) for i in (1, 2))
    if (
      not key
      or key.op != "aten.new_empty.default"
      or not values
      or values.op != "aten.split_with_sizes.default"
    ):
      return None
    try:
      rotated, plain = self.mla_expansion(local, attn, expansion, key, values)
      latent = self.source(expansion)
      if graph.trace.mode == "decode":
        if not self.decode_position:
          return self.decode_position
        index = prefix.split(".")[-3]
        compressed, rope = split.outputs
        latent = self.retained_update(graph, latent, f"kv_latent_{index}", 1, compressed.shape[-1])
        rotated = self.retained_update(graph, rotated, f"k_rope_{index}", 1, rope.shape[-1])
      if norm.id not in self.ancestors(latent, {split.id}) or self.ports(latent, split) != {0}:
        return False
      if not self.mla_rotation(prefix, attn, split, rotated, plain):
        return False
    except KeyError:
      return None
    except (IndexError, ValueError):
      return False
    return self.attention_output(prefix, attn)

  def rms_product(
    self, product: OpNode, full: list[int], eps: float, namespace: str, *, mixed: bool = False
  ) -> OpNode:
    unary = self.unary
    if product.op != "aten.mul.Tensor" or product.attrs or len(product.inputs) != 2:
      raise ValueError(namespace)
    value, inverse = self.parents(product)
    shifted = unary(inverse, "rsqrt.default")
    mean = unary(shifted, "add.Tensor", eps)
    square = unary(mean, "mean.dim", [-1], True)
    cast = unary(square, "pow.Tensor_Scalar", 2)
    # T5 uses the original BF16 residual in the product and FP32 for the variance.
    if (unary(cast, "to.dtype", "float32") if mixed else cast) is not value:
      raise ValueError(namespace)
    for node in (cast, square, mean, shifted, inverse, product):
      shape = full[:-1] + [1] if node in (mean, shifted, inverse) else full
      if (
        node.namespace != namespace
        or len(node.outputs) != 1
        or node.outputs[0].shape != shape
        or node.outputs[0].dtype != "float32"
      ):
        raise ValueError(namespace)
    return cast

  def rms_norm(self, site: str, width: int, eps: float, post: bool = False) -> OpNode:
    """Check one live weighted RMSNorm and return the input before the FP32 cast."""
    unary = self.unary
    norm = self.by_weight[site + ".weight"]
    if (
      norm.id not in self.logits_path
      or norm.namespace.replace("/", ".") != site
      or norm.op != "aten.mul.Tensor"
      or norm.attrs
      or len(norm.inputs) != 2
      or norm.inputs[0].role != "weight"
      or norm.inputs[0].shape != [width]
      or norm.inputs[1].shape[-1:] != [width]
    ):
      raise ValueError(site)
    # OLMo 2/3 multiplies by the norm weight before restoring the input dtype.
    product = self.source(norm, 1)
    if not post:
      product = unary(product, "to.dtype", norm.inputs[1].dtype)
    value = self.rms_product(product, norm.inputs[1].shape, eps, norm.namespace)
    source = unary(value, "to.dtype", "float32")
    full = norm.inputs[1].shape
    if post:
      cast = self.unique(
        node
        for node in self.nodes.values()
        if node.id in self.logits_path and self.links.get((node.id, 0)) is norm
      )
      unary(cast, "to.dtype", value.inputs[0].dtype)
      if (
        cast.namespace != norm.namespace
        or len(cast.outputs) != 1
        or cast.outputs[0].dtype != value.inputs[0].dtype
      ):
        raise ValueError(site)
    elif value.inputs[0].dtype != norm.inputs[1].dtype:
      raise ValueError(site)
    if value.inputs[0].shape != full:
      raise ValueError(site)
    return source

  def norm_result(self, site: str) -> OpNode:
    local = [
      n
      for n in self.nodes.values()
      if n.namespace.replace("/", ".") == site and n.id in self.logits_path
    ]

    # Locked and source exports use type_as and explicit dtype casts respectively.
    return self.unique(
      n
      for n in local
      if n.op in ("aten.type_as.default", "aten.to.dtype")
      and (src := self.links.get((n.id, 0))) is not None
      and src.op == "aten.mul.Tensor"
      and src.namespace == n.namespace
      and all(n not in self.parents(other) for other in local)
    )

  def recurrent_norm(self, site: str, width: int, eps: float, cfg) -> OpNode | None:
    """Check the order of gating, scale and casts on non-standard RMSNorm paths."""

    def product(node):
      if node.op != "aten.mul.Tensor" or node.attrs or len(node.inputs) != 2:
        raise ValueError(site)
      left, right = self.parents(node)
      return left, right

    def gate(node, value):
      cast = self.unary(node, "silu.default")
      raw = self.unary(cast, "to.dtype", "float32")
      if raw is value or cast.inputs[0].shape != node.outputs[0].shape:
        raise ValueError(site)

    if site.endswith((".mamba.norm", ".mixer.norm")):
      # The grouped SSM applies SiLU before computing a separate variance per group.
      groups = cfg.n_groups if self.family == "nemotron_h" else cfg.mamba_n_groups
      norm = self.by_weight[site + ".weight"]
      if (
        groups <= 0
        or width % groups
        or norm.op != "aten.mul.Tensor"
        or norm.attrs
        or len(norm.inputs) != 2
        or norm.inputs[0].role != "weight"
        or norm.inputs[0].shape != [width]
        or norm.namespace.replace("/", ".") != site
        or norm.id not in self.logits_path
      ):
        raise ValueError(site)
      full = [self.trace.batch_size, self.trace.seq_len, width]
      shape = [*full[:-1], groups, width // groups]
      cast = self.source(norm, 1)
      flat = self.unary(cast, "to.dtype", norm.inputs[1].dtype)
      scaled = self.unary(flat, "view.default", full)
      view = self.rms_product(scaled, shape, eps, norm.namespace)
      gated = self.unary(view, "view.default", shape)
      data, activation = product(gated)
      raw = self.unary(data, "to.dtype", "float32")
      gate(activation, raw)
      if data.inputs[0].dtype != norm.inputs[1].dtype or norm.inputs[1].shape != full:
        raise ValueError(site)
      return

    result = self.norm_result(site)
    scaled = self.source(result)
    full = result.inputs[0].shape
    if not full or len(result.outputs) != 1 or result.outputs[0].shape != full:
      raise ValueError(site)
    if site.endswith(".linear_attn.norm"):
      # Delta attention gates the weighted result instead of the input.
      norm, activation = product(scaled)
      raw = self.rms_norm(site, width, eps)
      if norm is not self.by_weight[site + ".weight"]:
        raise ValueError(site)
      gate(activation, raw)
      dtype = norm.inputs[1].dtype
      if self.unary(result, "to.dtype", dtype) is not scaled or result.outputs[0].dtype != dtype:
        raise ValueError(site)
      return

    if self.family == "falcon_mamba":
      # The dummy module buffer is absent from the arithmetic.
      port = {"dt_layernorm": 0, "b_layernorm": 1, "c_layernorm": 2}[site.rsplit(".", 1)[1]]
      expected = cfg.time_step_rank if port == 0 else cfg.state_size
    else:
      port, expected = 0, width
      scale = self.by_weight[site + ".weight"]
      if scale.op == "aten.mul.Tensor" and self.family == "nemotron_h":
        if scaled is not scale or scale.attrs or len(scale.inputs) != 2:
          raise ValueError(site)
        scaled = self.source(scale, 1)
      else:
        if (
          scale.op != "aten.to.dtype"
          or scale.attrs != {"arg_1": "float32"}
          or len(scale.inputs) != 1
        ):
          raise ValueError(site)
        left, right = product(scaled)
        if self.family in ("qwen3_next", "recurrent_gemma"):
          if self.unary(right, "add.Tensor", 1.0) is not scale:
            raise ValueError(site)
          scaled = left
        else:
          if left is not scale:
            raise ValueError(site)
          scaled = right
      if scale.inputs[0].shape != [width] or scale.namespace != result.namespace:
        raise ValueError(site)
    value = self.rms_product(scaled, full, eps, result.namespace)
    raw = self.unary(value, "to.dtype", "float32")
    dtype = value.inputs[0].dtype
    if (
      full[-1] != expected
      or full != value.inputs[0].shape
      or value.inputs[0].source_output_index != port
      or result.outputs[0].dtype != dtype
    ):
      raise ValueError(site)
    if result.op == "aten.to.dtype":
      self.unary(result, "to.dtype", dtype)
    elif (
      len(result.inputs) != 2
      or result.attrs
      or not (
        (self.source(result, 1) is raw and result.inputs[1].source_output_index == port)
        or (dtype == "float32" and self.source(result, 1) is value)
      )
    ):
      raise ValueError(site)
    return raw

  def gemma_handoffs(self, cfg, sources: dict[str, OpNode]) -> None:
    """Bind each branch and skip to the input of the following verified norm."""
    hidden, width = cfg.hidden_size, cfg.intermediate_size // 2
    tokens = [self.trace.batch_size, self.trace.seq_len]
    start, scale = self.binary(sources["model.layers.0.temporal_pre_norm"], "mul.Tensor")
    if (
      start is not self.tables["model.embed_tokens.weight"]
      or self.source(start, 1) is not self.slot("input", "input_ids")
      or scale is not self.by_weight["model.normalizer"]
      or scale.op != "aten.to.dtype"
      or scale.attrs != {"arg_1": self.model.dtype}
      or len(scale.inputs) != 1
      or scale.inputs[0].role != "buffer"
      or scale.inputs[0].shape != []
      or scale.inputs[0].dtype != "bfloat16"
    ):
      raise ValueError("embedding scale")
    self.require_activation(scale, [])
    self.require_activation(start, tokens + [hidden])

    def branch(join, site):
      result, skip = self.binary(join, "add.Tensor")
      self.require_activation(join, tokens + [hidden])
      self.require_activation(result, tokens + [hidden])
      # FP32 can reuse the norm's identity cast for the skip.
      if skip.namespace.replace("/", ".") == site and self.model.dtype == "float32":
        skip = self.unary(skip, "to.dtype", "float32")
      if skip is not sources[site]:
        raise ValueError(site)
      return result

    for group in self.graph.layer_folding.mappings:
      i = group.traced_layer_idx
      root = f"model.layers.{i}."
      pre, post = root + "temporal_pre_norm", root + "channel_pre_norm"
      following = (
        f"model.layers.{i + 1}.temporal_pre_norm" if i + 1 < self.depth else "model.final_norm"
      )
      temporal = root + "temporal_block."
      recurrent = group.archetype == "linear_attention|dense"
      roles = ("linear_x", "linear_y") if recurrent else ("q_proj", "k_proj", "v_proj")
      output = "linear_out" if recurrent else "o_proj"
      size = cfg.lru_width if recurrent else cfg.num_attention_heads * cfg.head_dim
      norm = self.norm_result(pre)
      self.require_activation(norm, tokens + [hidden])
      if any(
        self.source(self.by_weight[temporal + r + ".weight"]) is not norm for r in roles
      ) or branch(sources[post], pre) is not self.gemma_linear(temporal + output, size, hidden):
        raise ValueError(pre)
      mlp = root + "mlp_block."
      gate = self.gemma_linear(mlp + "gate_proj", hidden, width)
      up = self.gemma_linear(mlp + "up_proj", hidden, width)
      down = self.gemma_linear(mlp + "down_proj", width, hidden)
      product = self.source(down)
      act, value = self.binary(product, "mul.Tensor")
      self.require_activation(product, tokens + [width])
      self.require_activation(act, tokens + [width])
      channel = self.norm_result(post)
      self.require_activation(channel, tokens + [hidden])
      if (
        self.source(gate) is not channel
        or self.source(up) is not channel
        or value is not up
        or act.op != "aten.gelu.default"
        or act.attrs != {"approximate": "'tanh'"}
        or len(act.inputs) != 1
        or self.source(act) is not gate
        or branch(sources[following], post) is not down
      ):
        raise ValueError(post)

  def layer_norm(self, site: str, width: int, eps: float) -> OpNode:
    norm = self.by_weight[site + ".weight"]
    if (
      norm.id not in self.logits_path
      or norm.namespace.replace("/", ".") != site
      or norm.op != "aten.layer_norm.default"
      or norm.attrs != {"arg_1": str([width]), "arg_4": str(eps), "arg_5": "False"}
      or len(norm.inputs) != 3
      or norm.inputs[0].shape[-1:] != [width]
      or len(norm.outputs) != 1
      or norm.outputs[0].shape != norm.inputs[0].shape
      or norm.outputs[0].dtype != norm.inputs[0].dtype
    ):
      raise ValueError(site)
    for port, suffix in enumerate((".weight", ".bias"), 1):
      t = norm.inputs[port]
      if (
        t.weight_id is None
        or self.weights[t.weight_id].fqn != site + suffix
        or self.by_weight[site + suffix] is not norm
        or t.shape != [width]
      ):
        raise ValueError(site)
    return self.source(norm)

  def mla_norm(self, site: str, source: OpNode, cfg) -> None:
    """Bind low-rank normalization to its projection and the exact current KV slice."""
    prefix, role = site.split(".self_attn.")
    incoming = self.by_weight[prefix + ".input_layernorm.weight"]
    norm = self.by_weight[site + ".weight"]

    def projection(name):
      node = self.by_weight[prefix + ".self_attn." + name + ".weight"]
      if node.op not in ("nn.Linear", "aten.linear.default") or node.id not in self.logits_path:
        raise ValueError(name)
      return node

    if role == "indexer.k_norm":
      if source is not projection("indexer.wk") or self.source(source) is not incoming:
        raise ValueError(site)
    elif role == "q_a_layernorm":
      if (
        source is not projection("q_a_proj")
        or self.source(source) is not incoming
        or self.source(projection("q_b_proj")) is not norm
        or (self.family == "deepseek_v32" and self.source(projection("indexer.wq_b")) is not norm)
      ):
        raise ValueError(site)
    else:
      sizes = [cfg.kv_lora_rank, cfg.qk_rope_head_dim]
      packed = projection("kv_a_proj_with_mqa")
      if (
        self.unary(source, "split_with_sizes.default", sizes, -1) is not packed
        or self.source(packed) is not incoming
        or self.ports(norm, source) != {0}
      ):
        raise ValueError(site)
      current = self.source(projection("kv_b_proj"))
      if self.trace.mode == "decode":
        index = prefix.rsplit(".", 1)[1]
        if (
          current.op != "aten.cat.default"
          or current.attrs != {"arg_1": "-2"}
          or len(current.inputs) != 2
          or self.source(current) is not self.slot("input", "past_kv_latent_" + index)
        ):
          raise ValueError(site)
        current = self.source(current, 1)
      shape = [self.trace.batch_size, 1, self.trace.seq_len, cfg.kv_lora_rank]
      if self.unary(current, "view.default", shape) is not norm:
        raise ValueError(site)

  def dense_rms_norm(self) -> bool | None:
    """Check each live RMSNorm, including Qwen3's per-head query and key norms."""
    eps = self.model.norm_eps
    if eps is None or not self.depth:
      return None
    if not 0 < eps < math.inf:
      return False
    post = self.family in ("olmo2", "olmo3")
    roles = [
      "post_feedforward_layernorm" if post else "input_layernorm",
      "post_attention_layernorm",
    ]
    if post or self.family == "qwen3":
      roles.extend(("self_attn.q_norm", "self_attn.k_norm"))
    sites = [f"model.layers.{i}.{role}" for i in range(self.depth) for role in roles]

    try:
      for site in [*sites, "model.norm"]:
        width = self.model.head_dim if ".self_attn." in site else self.model.hidden_size
        if post and ".self_attn." in site:
          heads = (
            self.model.num_key_value_heads
            if site.endswith("k_norm")
            else self.model.num_attention_heads
          )
          if not width or not heads:
            return None
          width *= heads
        if not width:
          return None
        self.rms_norm(site, width, eps, post)
    except KeyError:
      return None
    except ValueError:
      return False
    return True

  @staticmethod
  def unit_add(node: OpNode) -> bool:
    return (
      node.op == "aten.add.Tensor"
      and len(node.inputs) == 2
      and node.attrs in ({}, {"alpha": "1"}, {"alpha": "1.0"})
    )

  def routed_handoffs(self, i: int, cfg, sources: dict[str, OpNode]) -> OpNode:
    """Bind both additions to the verified norm inputs, including the next block."""
    layer = f"model.layers.{i}"
    pre, post = layer + ".input_layernorm", layer + ".post_attention_layernorm"
    following = f"model.layers.{i + 1}.input_layernorm" if i + 1 < self.depth else "model.norm"
    granite = self.family == "granitemoe"

    def branch(add, site):
      if not self.unit_add(add) or add.namespace.replace("/", ".") != layer:
        raise ValueError(add.id)
      skip, result = self.parents(add)
      # FP32 exports can share the norm's identity cast with the residual.
      if (
        skip.namespace.replace("/", ".") == site
        and skip.inputs
        and skip.inputs[0].dtype == "float32"
      ):
        skip = self.unary(skip, "to.dtype", "float32")
      if skip is not sources[site]:
        raise ValueError(site)
      return self.unary(result, "mul.Tensor", cfg.residual_multiplier) if granite else result

    if i == 0:
      start = sources[pre]
      if granite:
        start = self.unary(start, "mul.Tensor", cfg.embedding_multiplier)
      if start is not self.tables["model.embed_tokens.weight"]:
        raise ValueError("embedding")
    attn = layer + ".self_attn."
    if self.family in ("deepseek_v2", "deepseek_v3", "deepseek_v32"):
      roles = ("q_proj" if cfg.q_lora_rank is None else "q_a_proj", "kv_a_proj_with_mqa")
    else:
      roles = ("q_proj", "k_proj", "v_proj")
    norm = self.by_weight[pre + ".weight"]
    if any(self.source(self.by_weight[attn + role + ".weight"]) is not norm for role in roles):
      raise ValueError(pre)
    if branch(sources[post], pre) is not self.by_weight[attn + "o_proj.weight"]:
      raise ValueError(post)
    return branch(sources[following], post)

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
      if not self.unit_add(n):
        return False
      ids = set()
      for parent in self.parents(n):
        if parent.op == "aten.to.dtype" and parent.id != bypass:
          if len(parent.inputs) != 1 or len(sources := self.parents(parent)) != 1:
            return False
          parent = sources[0]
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

  def swiglu(self, prefix: str, *, dense: bool = False) -> bool | None:
    try:
      gate, up, down = [
        self.by_weight[prefix + role + "_proj.weight"] for role in ("gate", "up", "down")
      ]
    except KeyError:
      return None
    if dense:
      if self.model.activation is None:
        return None
      if self.model.activation != "silu" or any(
        n.op not in ("nn.Linear", "aten.linear.default") for n in (gate, up, down)
      ):
        return False
    if len(self.parents(down)) != 1:
      return False
    product = self.parents(down)[0]
    factors = self.parents(product)
    return (
      product.op == "aten.mul.Tensor"
      and not product.attrs
      and len(product.inputs) == 2
      and len(factors) == 2
      and up in factors
      and any(
        n.op == "aten.silu.default"
        and not n.attrs
        and len(n.inputs) == 1
        and self.parents(n) == [gate]
        for n in factors
      )
    )

  def gelu_mlp(self, prefix: str, incoming: OpNode, out: OpNode) -> bool:
    """Phi expands tanh GELU. StarCoder2 exports the equivalent fused operation."""
    phi = self.family == "phi"
    first, last = ("fc1", "fc2") if phi else ("c_fc", "c_proj")
    x = self.by_weight[prefix + first + ".weight"]
    if (
      out is not self.by_weight[prefix + last + ".weight"]
      or self.parents(x) != [incoming]
      or any(n.op not in ("nn.Linear", "aten.linear.default") for n in (x, out))
    ):
      return False
    act = self.source(out)
    if not phi:
      return (
        act.op == "aten.gelu.default"
        and act.attrs == {"approximate": "'tanh'"}
        and self.parents(act) == [x]
      )
    return self.tanh_gelu(act, x)

  def tanh_gelu(self, act: OpNode, x: OpNode) -> bool:
    if act.op != "aten.mul.Tensor" or act.attrs or len(act.inputs) != 2:
      return False
    half, shifted = self.parents(act)
    tanh = self.unary(shifted, "add.Tensor", 1.0)
    scaled = self.unary(tanh, "tanh.default")
    plus = self.unary(scaled, "mul.Tensor", math.sqrt(2 / math.pi))
    if not self.unit_add(plus) or self.source(plus) is not x:
      return False
    cube = self.unary(self.source(plus, 1), "mul.Tensor", 0.044715)
    return (
      self.unary(cube, "pow.Tensor_Scalar", 3.0) is x and self.unary(half, "mul.Tensor", 0.5) is x
    )

  def phi3_mlp(self, prefix: str, packed: OpNode, down: OpNode, width: int) -> bool:
    if down is not self.by_weight[prefix + "down_proj.weight"] or any(
      n.op not in ("nn.Linear", "aten.linear.default") for n in (packed, down)
    ):
      return False
    product = self.source(down)
    if product.op != "aten.mul.Tensor" or product.attrs or len(product.inputs) != 2:
      return False
    split, gate = self.parents(product)
    return (
      self.unary(gate, "silu.default") is split
      and self.unary(split, "chunk.default", 2, -1) is packed
      and gate.inputs[0].source_output_index == 0
      and product.inputs[0].source_output_index == 1
      and len(split.outputs) == 2
      and all(t.shape == [*packed.inputs[0].shape[:-1], width] for t in split.outputs)
      and split.inputs[0].shape[-1:] == [2 * width]
    )

  def dense_variant(self, cfg) -> None:
    """Walk the serial or parallel residual stream from the live head back to the embedding."""
    phi, star = self.family == "phi", self.family == "starcoder2"
    granite, olmo = self.family == "granite", self.family == "olmo"
    post = self.family in ("olmo2", "olmo3")
    phi3, falcon = self.family == "phi3", self.family == "falcon"
    rms = post or granite or phi3 or self.family == "smollm3"

    def norm_input(node, site):
      if post or olmo:
        node = self.unary(node, "to.dtype", self.model.dtype)
      if node.namespace.replace("/", ".") != site:
        raise ValueError(site)
      if rms:
        if node is not self.by_weight[site + ".weight"]:
          raise ValueError(site)
        return self.nodes[self.norm_input(node) or ""]
      attrs = {"arg_1": str([cfg.hidden_size]), "arg_4": str(self.model.norm_eps), "arg_5": "False"}
      if node.op != "aten.layer_norm.default" or node.attrs != attrs:
        raise ValueError(site)
      if olmo:
        if len(node.inputs) != 1:
          raise ValueError(site)
        return self.unary(self.source(node), "to.dtype", "float32")
      if len(node.inputs) != 3:
        raise ValueError(site)
      weight, bias = node.inputs[1:]
      owner = node
      if self.family == "nemotron":
        # LayerNorm1P uses (1 + scale), while the bias remains unshifted.
        owner = self.source(node, 1)
        if (
          owner.op != "aten.add.Tensor"
          or owner.attrs != {"arg_1": "1.0"}
          or owner.namespace != node.namespace
          or weight.shape != [cfg.hidden_size]
        ):
          raise ValueError(site)
        (weight,) = owner.inputs
      if any(
        t.weight_id is None
        or t.role != "weight"
        or self.by_weight[site + suffix] is not op
        or self.weights[t.weight_id].fqn != site + suffix
        or t.shape != [cfg.hidden_size]
        for t, op, suffix in ((weight, owner, ".weight"), (bias, node, ".bias"))
      ):
        raise ValueError(site)
      return self.source(node)

    def terms(join):
      if not self.unit_add(join):
        raise ValueError("residual addition")
      return self.source(join), self.source(join, 1)

    def skip_input(skip, normalized, site):
      source = norm_input(normalized, site)
      # FP32 exports can reuse the normalization input cast as the residual.
      if (
        (rms or olmo)
        and skip.namespace.replace("/", ".") == site
        and skip.op == "aten.to.dtype"
        and len(skip.inputs) == 1
        and skip.inputs[0].dtype == "float32"
        and skip.id in self.ancestors(normalized, {source.id})
      ):
        skip = self.unary(skip, "to.dtype", "float32")
      if source is not skip:
        raise ValueError(site)
      return source

    if not self.depth or (rms and not self.dense_rms_norm()):
      raise ValueError("RMSNorm")
    head = self.source(self.slot("output", "logits"))
    if granite:
      head = self.unary(head, "div.Tensor", cfg.logits_scaling)
    if head is not self.by_weight["lm_head.weight"]:
      raise ValueError("output projection")
    final = "transformer.ln_f" if falcon else "model.final_layernorm" if phi else "model.norm"
    state = norm_input(self.source(head), final)
    for i in reversed(range(self.depth)):
      mid, tail = terms(state)
      if falcon:
        prefix = f"transformer.h.{i}."
        ff = self.unary(tail, "dropout.default", cfg.hidden_dropout, False)
        separate = cfg.new_decoder_architecture and cfg.num_ln_in_parallel_attn == 2
        if cfg.parallel_attn:
          if ff.op != "aten.add_.Tensor" or ff.attrs or len(ff.inputs) != 2:
            raise ValueError(prefix + "parallel addition")
          ff, attention = self.parents(ff)
          mlp_skip = mid
          mlp_norm = "ln_mlp" if separate else "input_layernorm"
        else:
          mlp_skip = mid
          mid, drop = terms(mid)
          attention = self.unary(drop, "dropout.default", cfg.attention_dropout, False)
          mlp_norm = "post_attention_layernorm"
        packed = self.falcon_linear(prefix + "self_attention.query_key_value")
        first = self.falcon_linear(prefix + "mlp.dense_h_to_4h")
        if (
          packed is None
          or first is None
          or norm_input(
            self.source(packed), prefix + ("ln_attn" if separate else "input_layernorm")
          )
          is not mid
          or norm_input(self.source(first), prefix + mlp_norm) is not mlp_skip
          or attention is not self.falcon_linear(prefix + "self_attention.dense")
          or ff is not self.falcon_linear(prefix + "mlp.dense_4h_to_h")
          or self.unary(self.source(ff), "gelu.default") is not first
        ):
          raise ValueError(prefix + "parallel branches")
        state = mid
        continue
      prefix = f"model.layers.{i}."
      attn, mlp = prefix + "self_attn.", prefix + "mlp."
      roles = ("qkv",) if phi3 else ("q", "k", "v")
      projections = [self.by_weight[attn + role + "_proj.weight"] for role in roles]
      incoming = self.source(projections[0])
      if any(self.parents(n) != [incoming] for n in projections):
        raise ValueError(attn + "input")
      role = {
        "phi": "fc1",
        "starcoder2": "c_fc",
        "phi3": "gate_up_proj",
        "nemotron": "up_proj",
      }.get(self.family, "gate_proj")
      first = self.by_weight[mlp + role + ".weight"]
      if phi:
        attention, ff = terms(mid)
        state = skip_input(tail, incoming, prefix + "input_layernorm")
        hidden = incoming
      else:
        ff = tail
        hidden = self.source(first)
        if not post:
          mid = skip_input(mid, hidden, prefix + "post_attention_layernorm")
        skip, attention = terms(mid)
        if post:
          if incoming is not skip or hidden is not mid:
            raise ValueError(prefix + "post-norm inputs")
          attention = norm_input(attention, prefix + "post_attention_layernorm")
          ff = norm_input(ff, prefix + "post_feedforward_layernorm")
          state = skip
        else:
          state = skip_input(skip, incoming, prefix + "input_layernorm")
      if granite:
        attention = self.unary(attention, "mul.Tensor", cfg.residual_multiplier)
        ff = self.unary(ff, "mul.Tensor", cfg.residual_multiplier)
      if phi or phi3 or star:
        p = cfg.residual_dropout if star else cfg.resid_pdrop
        attention = self.unary(attention, "dropout.default", p, False)
        ff = self.unary(ff, "dropout.default", p, False)
      if phi or star:
        if not self.gelu_mlp(mlp, hidden, ff):
          raise ValueError(mlp + "GELU")
      elif phi3:
        if not self.phi3_mlp(mlp, first, ff, cfg.intermediate_size):
          raise ValueError(mlp + "packed SwiGLU")
      elif self.family == "nemotron":
        if (
          ff is not self.by_weight[mlp + "down_proj.weight"]
          or any(n.op not in ("nn.Linear", "aten.linear.default") for n in (first, ff))
          or self.unary(self.unary(self.source(ff), "square.default"), "relu.default") is not first
        ):
          raise ValueError(mlp + "squared ReLU")
      elif (
        ff is not self.by_weight[mlp + "down_proj.weight"]
        or any(
          self.parents(self.by_weight[mlp + role + "_proj.weight"]) != [hidden]
          for role in ("gate", "up")
        )
        or not self.swiglu(mlp, dense=True)
      ):
        raise ValueError(mlp + "SwiGLU")
      if attention is not self.by_weight[attn + attention_output_name(self.family) + ".weight"]:
        raise ValueError(attn + "residual")
    if granite:
      state = self.unary(state, "mul.Tensor", cfg.embedding_multiplier)
    if phi or star:
      state = self.unary(
        state, "dropout.default", cfg.embd_pdrop if phi else cfg.embedding_dropout, False
      )
    table = "transformer.word_embeddings.weight" if falcon else "model.embed_tokens.weight"
    if state is not self.tables[table]:
      raise ValueError("embedding")

  def softmax_weights(self, router, score, top, weights, division, k: int) -> bool:
    # Mixtral promotes logits before scoring. Other softmax routers
    # request FP32 directly and cast only the selected probabilities back.
    if (
      router.op != "aten.linear.default"
      or len(router.outputs) != 1
      or score.outputs[0].dtype != "float32"
      or len(top.outputs) != 2
      or top.outputs[0].dtype != "float32"
      or top.outputs[1].dtype != "int64"
      or top.outputs[0].shape != top.outputs[1].shape
      or top.outputs[0].shape != [*score.outputs[0].shape[:-1], k]
    ):
      return False
    try:
      if self.family == "mixtral":
        (cast,) = self.parents(score)
        if (
          score.attrs != {"arg_1": "-1"}
          or cast.op != "aten.to.dtype"
          or cast.attrs != {"arg_1": "float32"}
          or self.parents(cast) != [router]
        ):
          return False
      elif score.attrs != {"arg_1": "-1", "arg_2": "float32"} or self.parents(score) != [router]:
        return False
      # Require the actual broadcast weights to use the selected values.
      steps = [
        ("unsqueeze.default", "-1"),
        ("view.default", str(top.outputs[0].shape)),
        ("reshape.default", "[-1]"),
      ]
      if self.family != "mixtral":
        steps.append(("to.dtype", router.outputs[0].dtype))
      for name, arg in steps:
        if weights.op != "aten." + name or weights.attrs != {"arg_1": arg}:
          return False
        (weights,) = self.parents(weights)
      if division is not None:
        return weights is division and self.source(weights) is top
      return weights is top
    except (KeyError, ValueError):
      return False

  def scaled_weights(self, prefix, router, weights, top, gather, cfg) -> bool:
    """Check the actual scaled scores, including where the correction stops."""
    lfm = self.family == "lfm2_moe"
    experts = cfg.num_experts if lfm else cfg.n_routed_experts
    if (
      cfg.model_type != self.family
      or len(top.outputs) != 2
      or top.outputs[1].dtype != "int64"
      or top.outputs[0].shape != top.outputs[1].shape
      or top.outputs[0].shape[-1:] != [cfg.num_experts_per_tok]
      or (lfm and top.attrs != {"arg_1": str(cfg.num_experts_per_tok)})
    ):
      return False
    try:
      view = self.unary(weights, "unsqueeze.default", -1)
      flat = self.unary(view, "view.default", top.outputs[0].shape)
      scaled = self.unary(flat, "reshape.default", [-1])
      selected = self.unary(scaled, "mul.Tensor", cfg.routed_scaling_factor)
      if self.family == "deepseek_v2":
        return selected is top and scaled.inputs[0].source_output_index == 0
      if cfg.norm_topk_prob:
        if selected.op != ("aten.div.Tensor" if lfm else "aten.div_.Tensor"):
          return False
        selected, denom = self.parents(selected)
        total = self.unary(denom, "add.Tensor", 1e-6 if lfm else 1e-20)
        if self.unary(total, "sum.dim_IntList", [-1], True) is not selected:
          return False
      if not lfm:
        return selected is gather
      ranked = self.source(top)
      if cfg.use_expert_bias:
        if (
          not self.unit_add(ranked)
          or self.by_weight.get(prefix + "expert_bias") is not ranked
          or ranked.inputs[1].role != "buffer"
          or ranked.inputs[1].shape != [experts]
          or ranked.inputs[1].dtype != "float32"
          or selected.op != "aten.type_as.default"
          or self.parents(selected) != [gather, router]
        ):
          return False
        score = self.source(ranked)
        if self.source(gather) is not score:
          return False
      else:
        if selected is not top or gather is not None:
          return False
        score = ranked
      return (
        router.op == "aten.linear.default"
        and self.unary(score, "sigmoid.default") is router
        and len(score.outputs) == 1
        and score.outputs[0].shape == [*top.outputs[0].shape[:-1], experts]
      )
    except (KeyError, ValueError):
      return False

  def router_policy(self, prefix: str, weights: OpNode, top: OpNode, cfg) -> bool | None:
    """Check the score path that actually supplied the weighted expert sum."""
    if self.family not in (
      "deepseek_v2",
      "deepseek_v3",
      "deepseek_v32",
      "dots1",
      "qwen2_moe",
      "qwen3_moe",
      "qwen3_next",
      "qwen4_moe_text",
      "mixtral",
      "olmoe",
    ):
      return None
    if cfg.model_type != self.family or top.attrs.get("arg_1") != str(cfg.num_experts_per_tok):
      return False
    router = self.by_weight[prefix + "gate.weight"]
    path = self.ancestors(weights, {router.id})
    gate = [
      n
      for n in self.nodes.values()
      if n.id in path and n.namespace.replace("/", ".") == prefix + "gate"
    ]
    corrected = self.family in ("deepseek_v3", "deepseek_v32", "dots1")
    v2 = self.family == "deepseek_v2"
    scoring = "aten.sigmoid.default" if corrected else "aten.softmax.int"
    scores = [n for n in gate if n.op == scoring]
    if len(scores) != 1 or not scores[0].outputs:
      return False
    if not corrected and scores[0].attrs.get("arg_1") != "-1":
      return False
    for node in gate:
      if node.op == "aten.topk.default" and (
        node.attrs.get("arg_2", "-1") != "-1" or node.attrs.get("arg_3", "True") != "True"
      ):
        return False
    experts = cfg.n_routed_experts if v2 or corrected else cfg.num_experts
    if scores[0].outputs[0].shape[-1:] != [experts]:
      return False
    divisions = [n for n in gate if n.op == "aten.div_.Tensor"]
    normalize = self.family == "mixtral" or (not v2 and cfg.norm_topk_prob)
    if len(divisions) != int(normalize):
      return False
    if divisions:
      operands = self.parents(divisions[0])
      if len(operands) != 2:
        return False
      values, denom = operands
      if corrected:
        if (
          denom.op != "aten.add.Tensor"
          or denom.attrs.get("arg_1") != "1e-20"
          or len(self.parents(denom)) != 1
        ):
          return False
        denom = self.parents(denom)[0]
      if (
        denom.op != "aten.sum.dim_IntList"
        or self.parents(denom) != [values]
        or denom.attrs.get("arg_1") != "[-1]"
        or denom.attrs.get("arg_2") != "True"
      ):
        return False
    scales = [n.attrs.get("arg_1") for n in gate if n.op == "aten.mul.Tensor"]
    if scales != ([str(cfg.routed_scaling_factor)] if v2 or corrected else []):
      return False
    grouped = corrected or (v2 and cfg.topk_method == "group_limited_greedy")
    if not grouped:
      if self.parents(top) != scores:
        return False
      if v2:
        return cfg.topk_method == "greedy"
      return self.softmax_weights(
        router,
        scores[0],
        top,
        weights,
        divisions[0] if normalize else None,
        cfg.num_experts_per_tok,
      )
    if (
      type(cfg.n_group) is not int
      or cfg.n_group <= 0
      or type(cfg.topk_group) is not int
      or experts % cfg.n_group
      or not 0 < cfg.topk_group <= cfg.n_group
      or cfg.num_experts_per_tok > cfg.topk_group * (experts // cfg.n_group)
    ):
      return False
    masked = self.parents(top)
    if len(masked) != 1 or masked[0].op != "aten.masked_fill.Scalar":
      return False
    if masked[0].attrs.get("arg_2") != ("-inf" if corrected else "0.0"):
      return False
    scatters = [n for n in gate if n.op == "aten.scatter_.value"]
    if len(scatters) != 1 or len(self.parents(scatters[0])) != 2:
      return False
    group = self.parents(scatters[0])[1]
    if (
      group.op != "aten.topk.default"
      or scatters[0].attrs.get("arg_3") != "1"
      or scatters[0].attrs.get("arg_1") != "1"
      or group.attrs.get("arg_1") != str(cfg.topk_group)
      or scatters[0].inputs[1].source_output_index != 1
      or len(self.parents(group)) != 1
    ):
      return False
    reduction = self.parents(group)[0]
    if reduction.op != (
      "aten.sum.dim_IntList" if corrected else "aten.max.dim"
    ) or reduction.attrs.get("arg_1") != ("[-1]" if corrected else "-1"):
      return False
    if corrected:
      if len(self.parents(reduction)) != 1 or reduction.inputs[0].source_output_index != 0:
        return False
      reduction = self.parents(reduction)[0]
      if reduction.op != "aten.topk.default" or reduction.attrs.get("arg_1") != "2":
        return False
    split = self.parents(reduction)
    operands = self.parents(masked[0])
    if len(split) != 1 or len(operands) != 2 or operands[1].op != "aten.bitwise_not.default":
      return False
    ranked = operands[0]
    if corrected and (
      not self.unit_add(ranked)
      or self.by_weight.get(prefix + "gate.e_score_correction_bias") is not ranked
      or ranked.inputs[1].role != "buffer"
      or ranked.inputs[1].shape != [experts]
      or ranked.inputs[1].dtype != "float32"
      or self.parents(ranked) != scores
    ):
      return False
    # Both grouped routers must apply the selected groups in expert order.
    shape = [-1, cfg.n_group, experts // cfg.n_group]
    try:
      keep = self.unary(operands[1], "bitwise_not.default")
      flat = self.unary(keep, "to.dtype", "bool")
      expanded = self.unary(flat, "reshape.default", [-1, experts])
      column = self.unary(expanded, "expand.default", shape)
      if self.unary(column, "unsqueeze.default", -1) is not scatters[0]:
        return False
      zeros = self.source(scatters[0])
      if zeros.op != "aten.zeros_like.default" or self.parents(zeros) != self.parents(group):
        return False
      if self.unary(split[0], "view.default", shape) is not ranked:
        return False
    except (KeyError, ValueError):
      return False
    return (
      (corrected or ranked == scores[0])
      and group.inputs[0].source_output_index == 0
      and reduction.inputs[0].shape[-2:] == [cfg.n_group, experts // cfg.n_group]
    )

  def expert_router(self, prefix: str) -> OpNode:
    # DeepSeek and Dots lift the FP32 weight conversion, not the projection.
    weight = self.by_weight[prefix + "gate.weight"]
    projection = self.unique(
      n
      for n in self.nodes.values()
      if n.op == "aten.linear.default" and n.namespace.replace("/", ".") == prefix + "gate"
    )
    if (
      weight.op != "aten.to.dtype"
      or weight.attrs != {"arg_1": "float32"}
      or len(weight.inputs) != 1
      or len(projection.inputs) != 2
      or self.source(projection, 1) is not weight
    ):
      raise ValueError(prefix + "router")
    return projection

  def packed_experts(self, router, top, banks, values, cfg) -> bool:
    """Follow both indexed products back to the tokens used to score the router."""

    unary = self.unary

    def project(result, bank):
      mm = unary(result, "squeeze.dim", -1)
      if (
        mm.op != "aten.bmm.default"
        or mm.attrs
        or len(mm.inputs) != 2
        or self.source(mm) is not bank
      ):
        raise ValueError(mm.id)
      return unary(self.source(mm, 1), "unsqueeze.default", -1)

    try:
      for bank in banks:
        if len(bank.inputs) != 2 or bank.inputs[0].role != "weight" or bank.attrs:
          return False
        ids = self.source(bank, 1)
        if unary(ids, "reshape.default", [-1]) is not top or ids.inputs[0].source_output_index != 1:
          return False
      flat = unary(values, "view.default", [*top.outputs[0].shape, cfg.hidden_size])
      product = project(flat, banks[1])
      if product.op != "aten.mul.Tensor" or product.attrs or len(product.inputs) != 2:
        return False
      gate, split = self.parents(product)
      if (
        unary(gate, "silu.default") is not split
        or gate.inputs[0].source_output_index != 0
        or product.inputs[1].source_output_index != 1
      ):
        return False
      repeated = project(unary(split, "chunk.default", 2, -1), banks[0])
      tokens = unary(repeated, "repeat_interleave.self_int", cfg.num_experts_per_tok, 0)
      if self.family in ("granitemoe", "granitemoehybrid", "lfm2_moe"):
        return self.source(router) is tokens
      if self.family in FP32_EXPERT_ROUTERS or self.family == "deepseek_vl_v2":
        shape = [-1, cfg.hidden_size]
        gate_input = unary(self.source(router), "to.dtype", "float32")
        return unary(gate_input, "view.default", shape) is unary(tokens, "view.default", shape)
      return unary(self.source(router), "reshape.default", [-1, cfg.hidden_size]) is tokens
    except (KeyError, ValueError):
      return False

  def granite_weights(self, router, top, weights, cfg) -> bool:
    """Granite normalizes only the selected logits."""
    if (
      cfg.model_type != self.family
      or router.op != "aten.linear.default"
      or len(router.outputs) != 1
      or router.outputs[0].shape[-1:] != [cfg.num_local_experts]
      or top.attrs != {"arg_1": str(cfg.num_experts_per_tok)}
      or len(top.outputs) != 2
      or top.outputs[0].dtype != "float32"
      or top.outputs[1].dtype != "int64"
      or top.outputs[0].shape != top.outputs[1].shape
      or top.outputs[0].shape != [*router.outputs[0].shape[:-1], cfg.num_experts_per_tok]
    ):
      return False
    try:
      view = self.unary(weights, "unsqueeze.default", -1)
      flat = self.unary(view, "view.default", top.outputs[0].shape)
      cast = self.unary(flat, "reshape.default", [-1])
      scores, tokens = self.parents(cast)
      return (
        cast.op == "aten.type_as.default"
        and tokens is self.source(router)
        and self.unary(scores, "softmax.int", -1) is top
        and scores.inputs[0].source_output_index == 0
        and self.unary(self.source(top), "to.dtype", "float32") is router
      )
    except (KeyError, ValueError):
      return False

  def shared_projection(self, name: str) -> OpNode:
    """Bind both linear ports. Filtering down to activation parents loses their positions."""
    node = self.by_weight[name + ".weight"]
    scope = node.namespace.replace("/", ".")
    if node.op == "nn.Linear":
      scope += "." + node.label
      valid = node.attrs == {"aten_op": "aten.linear.default"}
    else:
      valid = node.op == "aten.linear.default" and not node.attrs
    if (
      not valid
      or scope != name
      or len(node.inputs) != 2
      or len(node.outputs) != 1
      or node.id not in self.logits_path
      or (node.id, 0) not in self.links
    ):
      raise ValueError(name)
    data, weight = node.inputs
    result = node.outputs[0]
    if (
      weight.role != "weight"
      or weight.weight_id is None
      or self.weights[weight.weight_id].fqn != name + ".weight"
      or len(weight.shape) != 2
      or data.shape[-1:] != weight.shape[1:]
      or result.shape != data.shape[:-1] + weight.shape[:1]
      or data.dtype != weight.dtype
      or result.dtype != data.dtype
    ):
      raise ValueError(name)
    return node

  def granite_shared(self, prefix, total, cfg) -> bool | None:
    """The fused shared MLP receives the unflattened input to the routed branch."""
    layer = prefix.removesuffix("block_sparse_moe.")
    try:
      router = self.by_weight[prefix + "router.weight"]
      shared = self.shared_projection(layer + "shared_mlp.input_linear")
      down = self.shared_projection(layer + "shared_mlp.output_linear")
      tokens = self.unary(self.source(router), "reshape.default", [-1, cfg.hidden_size])
      product = self.source(down)
      gate, split = self.parents(product)
      if (
        self.source(shared) is not tokens
        or product.op != "aten.mul.Tensor"
        or self.unary(gate, "silu.default") is not split
        or gate.inputs[0].source_output_index != 0
        or product.inputs[1].source_output_index != 1
        or self.unary(split, "chunk.default", 2, -1) is not shared
      ):
        return False
      join = self.unique(
        n
        for n in self.nodes.values()
        if n.op == "aten.add.Tensor" and self.parents(n)[1:] == [down]
      )
      if not self.unit_add(join):
        return False
      routed = self.unary(self.source(join), "view.default", tokens.outputs[0].shape)
      return self.expert_sum(routed, tokens) is total and self.expert_residual(
        prefix, tokens, join, cfg
      )
    except KeyError:
      return None
    except ValueError:
      return False

  def expert_sum(self, node: OpNode, tokens: OpNode) -> OpNode:
    for _ in range(2):
      node = self.unary(node, "to.dtype", tokens.outputs[0].dtype)
    return node

  def expert_residual(self, prefix, tokens, result, cfg=None) -> bool:
    layer = prefix.rstrip(".").rsplit(".", 1)[0]
    norm = "ffn_norm" if self.family == "lfm2_moe" else "post_attention_layernorm"
    if tokens.namespace.replace("/", ".") != layer + "." + norm:
      return False
    bypass = self.norm_input(tokens)
    for add in self.nodes.values():
      if (
        add.namespace.replace("/", ".") != layer
        or not self.unit_add(add)
        or add.id not in self.logits_path
      ):
        continue
      try:
        skip, branch = self.parents(add)
        if (
          skip.namespace == tokens.namespace
          and skip.op == "aten.to.dtype"
          and skip.inputs
          and skip.inputs[0].dtype == "float32"
        ):
          skip = self.unary(skip, "to.dtype", "float32")
        if skip.id != bypass:
          continue
        if self.family in ("granitemoe", "granitemoehybrid"):
          if cfg is None:
            return False
          branch = self.unary(branch, "mul.Tensor", cfg.residual_multiplier)
        if self.family == "granitemoe":
          branch = self.unary(branch, "view.default", tokens.outputs[0].shape)
        elif self.family not in FP32_EXPERT_ROUTERS and self.family != "granitemoehybrid":
          branch = self.unary(branch, "reshape.default", tokens.outputs[0].shape)
        if result.op == "aten.sum.dim_IntList":
          branch = self.expert_sum(branch, tokens)
        return branch is result
      except (KeyError, ValueError):
        continue
    return False

  def routing(self, prefix: str, total: OpNode, cfg=None) -> bool | None:
    if total.attrs != {"arg_1": "[1]"}:
      return False
    granite = self.family in ("granitemoe", "granitemoehybrid")
    router = self.by_weight[prefix + ("router.weight" if granite else "gate.weight")]
    selected = []
    for name in ("gate_up_proj", "down_proj"):
      bank = self.by_weight.get(prefix + "experts." + name)
      if bank is None or bank.op != "aten.index.Tensor":
        return None
      selected.append(bank)
    local = [n for n in self.nodes.values() if n.namespace.replace("/", ".").startswith(prefix)]
    gather = None
    if self.family in ("deepseek_v3", "deepseek_v32", "dots1") or (
      self.family == "lfm2_moe" and any(n.op == "aten.gather.default" for n in local)
    ):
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
        gather.attrs != {"arg_1": "1"}
        or scores.op != "aten.sigmoid.default"
        or router.id not in self.ancestors(scores, {router.id})
        or scores.id not in self.ancestors(top, {scores.id})
        or gather.inputs[1].source_output_index != 1
      ):
        return False
    else:
      tops = [n for n in local if n.op == "aten.topk.default"]
      if self.family == "deepseek_v2" and len(tops) == 2:
        # Group-limited greedy has one selection for groups, another for experts.
        tops = [n for n in tops if any(p.op == "aten.masked_fill.Scalar" for p in self.parents(n))]
      if len(tops) != 1:
        return None
      top = tops[0]
    if router.id not in self.ancestors(top, {router.id}):
      return False
    if self.family in FP32_EXPERT_ROUTERS:
      try:
        router = self.expert_router(prefix)
        if self.family == "deepseek_v2":
          scores = self.unique(n for n in local if n.op == "aten.softmax.int")
          if self.unary(scores, "softmax.int", -1, "float32") is not router:
            return False
        elif gather is None or self.unary(self.source(gather), "sigmoid.default") is not router:
          return False
      except (KeyError, ValueError):
        return False

    # Top-k output 0 carries probabilities, output 1 addresses both expert banks.
    if any(self.ports(n, top) != {1} for n in selected):
      return False
    terms = self.parents(total)
    if len(terms) != 1 or terms[0].op != "aten.mul.Tensor" or terms[0].attrs:
      return False
    factors = self.parents(terms[0])
    banks = {n.id for n in selected}
    if len(factors) != 2:
      return False
    for values, weights in (factors, factors[::-1]):
      if self.ports(values, top) != {1} or not banks <= self.ancestors(values, {top.id}):
        continue
      if cfg is not None:
        if granite:
          policy = self.granite_weights(router, top, weights, cfg)
        elif self.family == "lfm2_moe" or self.family in FP32_EXPERT_ROUTERS:
          policy = self.scaled_weights(prefix, router, weights, top, gather, cfg)
          if policy and self.family in FP32_EXPERT_ROUTERS:
            policy = self.router_policy(prefix, weights, top, cfg)
        else:
          policy = self.router_policy(prefix, weights, top, cfg)
        if not policy:
          return policy
        if not self.packed_experts(router, top, selected, values, cfg):
          return False
        if self.family in ("mixtral", "olmoe", "lfm2_moe", "qwen3_moe", "granitemoe"):
          try:
            flat = self.source(router)
            if not granite and self.family != "lfm2_moe":
              flat = self.source(flat)
            tokens = self.unary(
              flat, "reshape.default" if granite else "view.default", [-1, cfg.hidden_size]
            )
            if not self.expert_residual(prefix, tokens, total, cfg):
              return False
          except (KeyError, ValueError):
            return False
      if gather is None:
        return self.ports(weights, top) == {0}
      sources = banks | {gather.id}
      return self.ancestors(weights, sources) & sources == {gather.id}
    return False

  def aggregation(self, prefix: str, total: OpNode) -> bool | None:
    gated = self.family in ("qwen2_moe", "qwen3_next")
    shared = prefix + ("shared_expert." if gated else "shared_experts.")
    valid = self.swiglu(shared)
    if not valid:
      return valid
    mlp = prefix.rstrip(".")
    merges = [
      n
      for n in self.nodes.values()
      if n.op == "aten.add.Tensor" and n.namespace.replace("/", ".") == mlp
    ]
    if len(merges) != 1:
      return None
    merge = merges[0]
    if not self.unit_add(merge):
      return False

    try:
      down = self.shared_projection(shared + "down_proj")
      routed, branch = self.parents(merge)
      shape = [-1, self.model.hidden_size]
      if gated:
        gate = self.shared_projection(prefix + "shared_expert_gate")
        router = self.by_weight[prefix + "gate.weight"]
        tokens = self.unary(self.source(router), "reshape.default", shape)
        norm = self.unary(tokens, "view.default", shape)
        if branch.op != "aten.mul.Tensor" or branch.attrs or len(branch.inputs) != 2:
          return False
        sigmoid, value = self.parents(branch)
        if (
          self.source(gate) is not tokens
          or self.unary(sigmoid, "sigmoid.default") is not gate
          or value is not down
        ):
          return False
      else:
        projection = self.expert_router(prefix)
        flat = self.unary(self.source(projection), "to.dtype", "float32")
        tokens = norm = self.unary(flat, "view.default", shape)
        routed = self.unary(routed, "view.default", tokens.outputs[0].shape)
        if branch is not down:
          return False
      if self.expert_sum(routed, norm) is not total or any(
        self.source(self.shared_projection(shared + name)) is not tokens
        for name in ("gate_proj", "up_proj")
      ):
        return False
      return self.expert_residual(prefix, norm, merge)
    except KeyError:
      return None
    except ValueError:
      return False

  def injection(self, token_id: int | None, *, audio: bool = False) -> bool | None:
    inputs = {n.label: n for n in self.nodes.values() if n.kind == "input"}
    joins = [n for n in self.nodes.values() if n.op == "aten.masked_scatter.default"]
    if not audio and "pixel_values" not in inputs:
      roles = ("inputs_embeds", "image_mask", "image_embeds")
      if len(joins) != 1 or not all(k in inputs for k in roles):
        return None
      join = joins[0]
      if not any(
        join.id in self.ancestors(n, set())
        for w, n in self.by_weight.items()
        if w.endswith(".self_attn.q_proj.weight")
      ):
        return None
      return len(join.inputs) == 3 and all(
        (parent := self.links.get((join.id, i))) is not None
        and inputs[k].id in self.ancestors(parent, set())
        for i, k in enumerate(roles)
      )

    source = "input_features" if audio else "pixel_values"
    if token_id is None or not {"input_ids", source} <= inputs.keys():
      return None
    if len(joins) != int("input_features" in inputs) + int("pixel_values" in inputs):
      return None

    def unique(suffix: str) -> OpNode | None:
      nodes = [n for w, n in self.by_weight.items() if w.endswith(suffix)]
      return nodes[0] if len(nodes) == 1 else None

    words = unique("language_model.embed_tokens.weight")
    query = unique("language_model.layers.0.self_attn.q_proj.weight")
    if words is None or query is None:
      return None
    # The Thinker inserts audio into the word embeddings, then image features
    # into that result. Determine order from the text port, never the node IDs.
    if any(len(n.inputs) != 3 or len(self.parents(n)) != 3 for n in joins):
      return False
    first = [n for n in joins if self.parents(n)[0] == words]
    if len(first) != 1:
      return False
    last = first[0]
    if len(joins) == 2:
      last = next(n for n in joins if n.id != first[0].id)
      if self.parents(last)[0] != first[0]:
        return False
    join = first[0] if audio else last
    _, mask, features = self.parents(join)
    if inputs["input_ids"].id not in self.ancestors(words, set()):
      return False
    if last.id not in self.ancestors(query, {last.id, first[0].id, words.id}):
      return False
    # The placeholder masks share a shape, so check the scalar and the input.
    branch = self.ancestors(mask, set())
    comparisons = [self.nodes[i] for i in branch if self.nodes[i].op == "aten.eq.Scalar"]
    if len(comparisons) != 1 or "arg_1" not in comparisons[0].attrs:
      return None
    test = comparisons[0]
    if test.attrs["arg_1"] != str(token_id) or self.parents(test) != [inputs["input_ids"]]:
      return False

    if audio:
      roots = [
        w.removesuffix("conv1.weight") for w in self.by_weight if w.endswith(".conv1.weight")
      ]
      if len(roots) != 1:
        return None
      root = roots[0]
      stages = [
        [root + "conv1"],
        [root + "conv2"],
        [root + "layers.0.self_attn." + p + "_proj" for p in "qkv"],
        [root + "layers.0.self_attn.out_proj"],
        [root + "ln_post"],
        [root + "proj"],
      ]
    else:
      attn = "blocks.0.attn."
      projections = ["q", "k", "v"] if self.family == "qwen2_5_omni_thinker" else ["qkv"]
      stages = [
        ["patch_embed.proj"],
        [attn + p for p in projections],
        [attn + "proj"],
        ["merger.ln_q"],
        ["merger.mlp.0"],
        ["merger.mlp.2"],
      ]
    previous = {inputs[source].id}
    for stage in stages:
      current = set()
      for suffix in stage:
        node = unique(suffix + ".weight")
        if node is None:
          return None
        if not previous <= self.ancestors(node, previous):
          return False
        current.add(node.id)
      previous = current
    return previous <= self.ancestors(features, previous)

  def action_prediction(self, graph: GraphIR) -> bool | None:
    if self.family != "lerobot_xvla" or graph.model.component != "policy":
      return None
    inputs = {n.label: n for n in graph.nodes if n.kind == "input"}
    required = {
      "action_with_noise",
      "proprio",
      "timestep",
      "domain_id",
      "input_ids",
      "pixel_values",
    }
    if not required <= inputs.keys():
      return None
    outputs = [n for n in graph.nodes if n.kind == "output" and n.label == "predicted_action"]
    heads = [
      n
      for n in graph.nodes
      if n.namespace == "model/transformer/action_decoder" and n.op == "aten.matmul.default"
    ]
    weight = self.by_weight.get("model.transformer.action_decoder.fc.weight")
    bias = self.by_weight.get("model.transformer.action_decoder.bias.weight")
    if len(heads) != 1 or len(outputs) != 1 or weight is None or bias is None:
      return None
    (head,), (output,) = heads, outputs
    noise = inputs["action_with_noise"].outputs
    if len(noise) != 1 or len(output.inputs) != 1 or len(head.outputs) != 1:
      return None
    (noisy,) = noise
    if len(noisy.shape) != 3 or min(noisy.shape) < 1:
      return None
    batch, steps, width = noisy.shape
    if len(head.inputs) != 2 or len(head.inputs[0].shape) != 3:
      return False
    hidden, matrix = head.inputs
    if (
      hidden.shape[:2] != [batch, steps]
      or matrix.shape != [batch, hidden.shape[2], width]
      or head.outputs[0].shape != noisy.shape
      or output.inputs[0].shape != noisy.shape
      or len(graph.outputs) != 1
      or graph.outputs[0].shape != noisy.shape
    ):
      return False
    # The output is a domain-specific projection plus a separate domain bias.
    domain = inputs["domain_id"].id
    if any([p.id for p in self.parents(n)] != [domain] for n in (weight, bias)):
      return False
    projected = self.links.get((head.id, 1))
    features = self.links.get((head.id, 0))
    if projected is None or features is None or weight.id not in self.ancestors(projected, set()):
      return False
    if not {head.id, bias.id} <= self.ancestors(output, {head.id, bias.id}):
      return False
    # The action segment must still depend on visual and language context.
    ancestors = self.ancestors(features, set())
    return all(inputs[name].id in ancestors for name in required)

  def _condition_input(self, graph: GraphIR, label: str, projection: OpNode) -> bool:
    ports = [t for t in graph.inputs if t.name == label]
    if len(ports) != 1 or len(projection.inputs) < 2:
      return False
    source = self.slot("input", label)
    x, weight = projection.inputs[:2]
    return (
      self.links.get((projection.id, 0)) is source
      and x.source_output_index == 0
      and len(source.outputs) == 1
      and len(weight.shape) == 2
      and len(x.shape) == (2 if label == "class_labels" else 3)
      and x.shape == source.outputs[0].shape == ports[0].shape
      and x.dtype == source.outputs[0].dtype == ports[0].dtype
      and x.shape[-1] == weight.shape[1]
    )

  def _class_conditioning(self, graph: GraphIR) -> bool | None:
    # AudioLDM concatenates time and class embeddings before each residual projection.
    if {t.name for t in graph.inputs} != {"sample", "class_labels", "timestep"}:
      return None
    source = self.source
    cls = self.by_weight["class_embedding.weight"]
    time = self.by_weight["time_embedding.linear_2.weight"]
    start = self.by_weight["conv_in.weight"]
    end = self.by_weight["conv_out.weight"]
    if (
      not self._condition_input(graph, "class_labels", cls)
      or self.slot("input", "timestep").id not in self.ancestors(time, set())
      or source(start) is not self.slot("input", "sample")
      or source(self.slot("output", "sample")) is not end
    ):
      return False
    active = self.ancestors(end, set())
    blocks = {
      k.removesuffix("conv1.weight")
      for k in self.by_weight
      if ".resnets." in k and k.endswith(".conv1.weight")
    }
    if (
      not blocks
      or start.id not in active
      or {
        k.removesuffix("time_emb_proj.weight")
        for k in self.by_weight
        if k.endswith(".time_emb_proj.weight")
      }
      != blocks
    ):
      return False
    for block in blocks:
      projection = self.by_weight[block + "time_emb_proj.weight"]
      activation = source(projection)
      join = source(activation)
      if (
        projection.id not in active
        or activation.op != "aten.silu.default"
        or join.op != "aten.cat.default"
        or join.attrs.get("arg_1") != "-1"
        or len(join.inputs) != 2
        or source(join) is not time
        or source(join, 1).op != "aten.to.dtype"
        or source(source(join, 1)) is not cls
      ):
        return False
    return True

  def _timestep_argument(self, first: OpNode) -> OpNode:
    """Trace Diffusers' flipped sinusoidal embedding back to its scalar input."""
    unary = self.unary
    features = self.source(first)
    width = first.inputs[1].shape[1]
    half = width // 2
    if not half or first.inputs[0].shape[-1] != width:
      raise ValueError(first.id)
    if features.op == "aten.to.dtype":
      features = unary(features, "to.dtype", first.inputs[1].dtype)
    if width % 2:
      features = unary(features, "pad.default", [0, 1, 0, 0])

    def halves(node):
      if node.op != "aten.cat.default" or node.attrs != {"arg_1": "-1"} or len(node.inputs) != 2:
        raise ValueError(node.id)
      return self.source(node), self.source(node, 1)

    right, left = halves(features)
    pair = unary(left, "slice.Tensor", 1, 0, half)
    if unary(right, "slice.Tensor", 1, half, 2**63 - 1) is not pair:
      raise ValueError(right.id)
    sin, cos = halves(pair)
    phase = unary(sin, "sin.default")
    if unary(cos, "cos.default") is not phase:
      raise ValueError(cos.id)
    time, freq = self.binary(unary(phase, "mul.Tensor", 1), "mul.Tensor")
    exponent = unary(unary(freq, "unsqueeze.default", 0), "exp.default")
    bins = unary(unary(exponent, "div.Tensor", half), "mul.Tensor", -math.log(10000))
    if (
      bins.op != "aten.arange.start"
      or bins.inputs
      or bins.attrs
      != {
        "arg_0": "0",
        "arg_1": str(half),
        "dtype": "float32",
        "device": "meta",
        "pin_memory": "False",
      }
    ):
      raise ValueError(bins.id)
    return unary(unary(time, "to.dtype", "float32"), "unsqueeze.default", 1)

  def _wan_time(self, graph: GraphIR, active: set[str]) -> bool:
    time = self.state_slot(graph, "input", "timestep", [self.trace.batch_size], "int64")
    first = self._condition_linear("condition_embedder.time_embedder.linear_1")
    last = self._condition_linear("condition_embedder.time_embedder.linear_2")
    proj = self._condition_linear("condition_embedder.time_proj")
    embedding = self.unary(self.source(proj), "silu.default")
    value, like = self.binary(embedding, "type_as.default")
    if (
      self._timestep_argument(first) is not time
      or self.unary(self.source(last), "silu.default") is not first
      or value is not last
      or like is not self.slot("input", "encoder_hidden_states")
    ):
      return False
    casts = set()
    for i in range(self.depth):
      add = self.by_weight[f"blocks.{i}.scale_shift_table"]
      if add.id not in active or not self.unit_add(add):
        return False
      # FP32 export can reuse a preceding block's cast of the very same vectors.
      cast = self.source(add, 1)
      vectors = self.unary(cast, "to.dtype", "float32")
      if vectors.id not in casts and self.unary(vectors, "unflatten.int", 1, [6, -1]) is not proj:
        return False
      casts.add(cast.id)
    # The final shift and scale use the embedding before the six-way projection.
    table = self.by_weight["scale_shift_table"]
    join = self.unique(self.nodes[i] for i in active if self.links.get((i, 0)) is table)
    return (
      self.unit_add(join) and self.unary(self.source(join, 1), "unsqueeze.default", 1) is embedding
    )

  def _pixart_modulation(self, graph: GraphIR, active: set[str]) -> bool | None:
    batch = self.trace.batch_size
    inputs = {n.id for n in self.nodes.values() if n.kind == "input"}
    sizes = ("resolution", "aspect_ratio")
    sized = (
      any(t.name in sizes for t in graph.inputs)
      or any(self.nodes[i].label in sizes for i in inputs)
      or any(
        name.startswith(("adaln_single.emb.resolution_", "adaln_single.emb.aspect_ratio_"))
        for name in self.by_weight
      )
    )
    projections = {}
    linear = ("nn.Linear", "aten.linear.default")
    shapes = {"timestep": [batch]}
    if sized:
      shapes.update(resolution=[batch, 2], aspect_ratio=[batch, 1])
    for name, shape in shapes.items():
      slot = self.slot("input", name)
      ports = [t for t in graph.inputs if t.name == name]
      if not ports or not slot.outputs:
        return None
      if (
        len(ports) != 1
        or len(slot.outputs) != 1
        or ports[0].shape != shape
        or slot.outputs[0].shape != shape
        or ports[0].dtype != self.model.dtype
        or slot.outputs[0].dtype != self.model.dtype
      ):
        return False
      prefix = f"adaln_single.emb.{name}_embedder."
      first = self.by_weight[prefix + "linear_1.weight"]
      second = self.by_weight[prefix + "linear_2.weight"]
      origin = self._timestep_argument(first)
      if name != "timestep":
        origin = self.unary(origin, "flatten.using_ints")
      if (
        first.op not in linear
        or second.op not in linear
        or origin is not slot
        or self.unary(self.source(second), "silu.default") is not first
      ):
        return False
      projections[name] = second

    mod = self.by_weight["adaln_single.linear.weight"]
    if mod.op not in linear:
      return False
    combined = self.unary(self.source(mod), "silu.default")
    time = projections["timestep"]
    if sized:
      if not self.unit_add(combined) or self.source(combined) is not time:
        return False
      join = self.source(combined, 1)
      if join.op != "aten.cat.default" or join.attrs != {"arg_1": "1"} or len(join.inputs) != 2:
        return False
      for index, name in enumerate(sizes):
        if (
          self.unary(self.source(join, index), "reshape.default", [batch, -1])
          is not projections[name]
        ):
          return False
    elif combined is not time:
      return False

    # Every block adds the six modulation vectors to its table. The output
    # table uses the combined embedding directly, before SiLU and projection.
    adds = [self.nodes[i] for i in active if self.nodes[i].op == "aten.add.Tensor"]

    def update(name: str) -> OpNode:
      table = self.by_weight[name]
      join = self.unique(n for n in adds if self.links.get((n.id, 0)) is table)
      if (
        not self.unit_add(join)
        or table.op != "aten.unsqueeze.default"
        or table.attrs != {"arg_1": "0"}
        or table.namespace.replace("/", ".") != name.rpartition(".")[0]
        or table.namespace != join.namespace
      ):
        raise ValueError(name)
      return self.source(join, 1)

    for i in range(self.depth):
      factors = update(f"transformer_blocks.{i}.scale_shift_table")
      if self.unary(factors, "reshape.default", [batch, 6, -1]) is not mod:
        return False
    final = update("scale_shift_table")
    if final.op == "aten.to.dtype_layout":
      final = self.source(final)
    return self.unary(final, "unsqueeze.default", 1) is combined

  def _condition_linear(self, site: str, *, bias: bool = True) -> OpNode:
    node = self.by_weight[site + ".weight"]
    owner = node.namespace.replace("/", ".")
    if node.op == "nn.Linear":
      owner = f"{owner}.{node.label}" if owner else node.label
    if (
      node.op not in ("nn.Linear", "aten.linear.default")
      or owner != site
      or len(node.inputs) != 2 + int(bias)
      or (bias and self.by_weight[site + ".bias"] is not node)
    ):
      raise ValueError(site)
    return node

  def _wan_image_context(self, graph: GraphIR, text: OpNode) -> tuple[OpNode, int]:
    prefix = "condition_embedder.image_embedder."
    label = "encoder_hidden_states_image"
    image = self.slot("input", label)
    ports = [t for t in graph.inputs if t.name == label]
    if not ports or not image.outputs:
      raise KeyError(label)
    batch, dtype = self.trace.batch_size, self.model.dtype
    port = ports[0]
    if (
      len(ports) != 1
      or len(image.outputs) != 1
      or len(port.shape) != 3
      or port.shape != image.outputs[0].shape
      or min(port.shape) < 1
      or port.dtype != dtype
      or image.outputs[0].dtype != dtype
    ):
      raise ValueError(label)
    rows, tokens, width = port.shape
    if rows == 2 * batch:
      # Consecutive endpoint rows become one image prefix for each video.
      tokens *= 2
      positions = self.by_weight[prefix + "pos_embed"]
      if (
        not self.unit_add(positions)
        or positions.inputs[1].shape != [1, tokens, width]
        or self.unary(self.source(positions), "view.default", [-1, tokens, width]) is not image
      ):
        raise ValueError("paired positions")
      image = positions
    elif rows != batch or prefix + "pos_embed" in self.by_weight:
      raise ValueError("image batch")

    def before_norm(result: OpNode, site: str) -> OpNode:
      norm = self.unary(result, "to.dtype", dtype)
      if norm.op != "aten.layer_norm.default" or len(norm.inputs) != 3:
        raise ValueError(site)
      for port, suffix in enumerate((".weight", ".bias"), 1):
        if self.source(norm, port) is not self.by_weight[prefix + site + suffix]:
          raise ValueError(site)
      return self.unary(self.source(norm), "to.dtype", "float32")

    first = self._condition_linear(prefix + "ff.net.0.proj")
    last = self._condition_linear(prefix + "ff.net.2")
    join = self.unique(
      n for n in self.nodes.values() if n.op == "aten.concat.default" and n.namespace == ""
    )
    hidden = self.model.hidden_size
    if (
      self.source(join, 1) is not text
      or join.attrs != {"arg_1": "1"}
      or len(join.inputs) != 2
      or join.inputs[0].shape != [batch, tokens, hidden]
      or join.inputs[1].shape != [batch, self.trace.seq_len, hidden]
      or before_norm(self.source(join), "norm2") is not last
      or self.unary(self.unary(self.source(last), "dropout.default", 0.0, False), "gelu.default")
      is not first
      or before_norm(self.source(first), "norm1") is not image
    ):
      raise ValueError("image embedding")
    return join, tokens

  def _wan_image_attention(self, graph: GraphIR, text: OpNode, active: set[str]) -> bool:
    join, tokens = self._wan_image_context(graph, text)
    heads = self.model.num_attention_heads
    split = any(name.endswith(".attn2.add_k_proj.weight") for name in self.by_weight)
    if split and self.trace.seq_len != 512:
      return False
    latent = self.slot("input", "hidden_states")
    axes = [0, 2, 1, 3]

    def heads_input(node: OpNode) -> OpNode:
      return self.unary(node, "unflatten.int", 2, [heads, -1])

    for i in range(self.depth):
      prefix = f"blocks.{i}.attn2."
      calls = {
        n.id
        for n in self.nodes.values()
        if n.namespace == f"blocks.{i}/attn2"
        and n.op == "aten.scaled_dot_product_attention.default"
      }
      if len(calls) != (2 if split else 1):
        raise KeyError(prefix)
      out = self._condition_linear(prefix + "to_out.0")
      if out.id not in active:
        return False
      merged = self.source(out)
      if split and not self.unit_add(merged):
        return False
      q = self._condition_linear(prefix + "to_q")
      norm_q = self.by_weight[prefix + "norm_q.weight"]
      origin = self.source(q)
      if (
        norm_q.op != "aten.rms_norm.default"
        or self.source(norm_q) is not q
        or origin.namespace != f"blocks.{i}"
        or origin.op != "aten.type_as.default"
        or latent.id not in self.ancestors(self.source(origin), set())
      ):
        return False
      query = None
      for image in range(len(calls)):
        result = self.source(merged, image) if split else merged
        # type_as has a second, non-data operand. It must be the same query
        # used by both SDPA calls, never a substitute for either result.
        if result.op != "aten.type_as.default" or len(result.inputs) != 2:
          return False
        current = self.source(result, 1)
        if query is None:
          query = current
          if heads_input(query) is not norm_q:
            return False
        elif current is not query:
          return False
        permuted = self.unary(self.source(result), "flatten.using_ints", 2, 3)
        sdpa = self.unary(permuted, "permute.default", axes)
        if sdpa.id not in calls or sdpa.attrs or len(sdpa.inputs) != 3:
          return False
        calls.remove(sdpa.id)
        qh, kh, vh = (self.unary(self.source(sdpa, p), "permute.default", axes) for p in range(3))
        key, value = (
          self._condition_linear(prefix + (f"add_{r}_proj" if image else f"to_{r}")) for r in "kv"
        )
        norm = self.by_weight[prefix + ("norm_added_k.weight" if image else "norm_k.weight")]
        stream = self.source(key)
        if (
          qh is not query
          or norm.op != "aten.rms_norm.default"
          or heads_input(kh) is not norm
          or self.source(norm) is not key
          or heads_input(vh) is not value
          or self.source(value) is not stream
        ):
          return False
        if split:
          start, end = (0, tokens) if image else (tokens, 2**63 - 1)
          stream = self.unary(stream, "slice.Tensor", 1, start, end)
        if stream is not join:
          return False
    return True

  def _audio_conditioning(self, graph: GraphIR, active: set[str]) -> bool:
    source = self.source
    batch = self.trace.batch_size
    time = self.slot("input", "timestep")
    audio = self.slot("input", "hidden_states")
    for slot in (audio, time):
      ports = [t for t in graph.inputs if t.name == slot.label]
      if len(ports) != 1:
        raise KeyError(slot.label)
      port = ports[0]
      if (
        len(slot.outputs) != 1
        or port.shape != slot.outputs[0].shape
        or port.dtype != slot.outputs[0].dtype
        or port.dtype != self.model.dtype
      ):
        return False
    if time.outputs[0].shape != [batch] or len(audio.outputs[0].shape) != 3:
      return False

    def projection(name: str, label: str | None) -> tuple[OpNode, OpNode]:
      first = self._condition_linear(name + ".0", bias=label is None)
      last = self._condition_linear(name + ".2", bias=label is None)
      if self.unary(source(last), "silu.default") is not first:
        raise ValueError(name)
      if label and not self._condition_input(graph, label, first):
        raise ValueError(label)
      return first, last

    projection("cross_attention_proj", "encoder_hidden_states")
    global_in, duration = projection("global_proj", "global_hidden_states")
    step_in, step = projection("timestep_proj", None)
    fourier = source(step_in)
    phase = self.unary(source(fourier), "cos.default")
    frequencies = self.by_weight["time_proj.weight"]
    if (
      fourier.op != "aten.cat.default"
      or fourier.attrs != {"arg_1": "-1"}
      or len(fourier.inputs) != 2
      or self.unary(source(fourier, 1), "sin.default") is not phase
      or phase.op != "aten.matmul.default"
      or phase.attrs
      or len(phase.inputs) != 2
      or source(phase, 1) is not frequencies
      or frequencies.op != "aten.unsqueeze.default"
      or frequencies.attrs != {"arg_1": "0"}
    ):
      return False
    scaled = self.unary(source(phase), "mul.Tensor", math.tau)
    cast = self.unary(scaled, "unsqueeze.default", 1)
    if self.unary(cast, "to.dtype", self.model.dtype) is not time:
      return False

    # One global token enters the first block and must be removed before the audio residual.
    norm = self.by_weight["transformer_blocks.0.norm1.weight"]
    join = source(norm)
    prefix = source(join)
    latent = self._condition_linear("proj_in", bias=False)
    residual = self.unary(source(latent), "transpose.int", 1, 2)
    pre = self.by_weight["preprocess_conv.weight"]
    if (
      norm.id not in active
      or global_in.inputs[0].shape[:2] != [batch, 1]
      or join.op != "aten.cat.default"
      or join.attrs != {"arg_1": "-2"}
      or len(join.inputs) != 2
      or source(join, 1) is not latent
      or not self.unit_add(prefix)
      or source(prefix) is not duration
      or self.unary(source(prefix, 1), "unsqueeze.default", 1) is not step
      or not self.unit_add(residual)
      or source(residual) is not pre
      or source(residual, 1) is not audio
      or source(pre) is not audio
    ):
      return False
    out = source(self.slot("output", "sample"))
    post = self.by_weight["postprocess_conv.weight"]
    crop = source(post)
    projected = self.unary(crop, "slice.Tensor", 2, 1, 2**63 - 1)
    return (
      self.unit_add(out)
      and source(out) is post
      and source(out, 1) is crop
      and self.unary(projected, "transpose.int", 1, 2)
      is self._condition_linear("proj_out", bias=False)
    )

  def _flux_conditioning(self, active: set[str], depth: int) -> OpNode:
    source = self.source
    slots = {n.id for n in self.nodes.values() if n.kind == "input"}

    def embedding(site: str, label: str) -> OpNode:
      first = self._condition_linear(f"time_text_embed.{site}_embedder.linear_1")
      last = self._condition_linear(f"time_text_embed.{site}_embedder.linear_2")
      origin = self.slot("input", label)
      if self.unary(source(last), "silu.default") is not first:
        raise ValueError(site)
      if site == "text":
        if source(first) is not origin:
          raise ValueError(label)
      else:
        scale = self._timestep_argument(first)
        cast = self.unary(scale, "mul.Tensor", 1000)
        if self.unary(cast, "to.dtype", self.model.dtype) is not origin:
          raise ValueError(label)
      return last

    time = embedding("timestep", "timestep")
    text = embedding("text", "pooled_projections")
    cast = source(self.by_weight["norm_out.linear.weight"])
    combined = self.unary(self.unary(cast, "to.dtype", self.model.dtype), "silu.default")
    if not self.unit_add(combined) or source(combined, 1) is not text or combined.id not in active:
      raise ValueError("pooled projections")
    step = source(combined)
    if (
      any(self.nodes[i].label == "guidance" for i in slots)
      or "time_text_embed.guidance_embedder.linear_1.weight" in self.by_weight
    ):
      guidance = embedding("guidance", "guidance")
      if not self.unit_add(step) or source(step) is not time or source(step, 1) is not guidance:
        raise ValueError("guidance")
    elif step is not time:
      raise ValueError("timestep")
    for i in range(depth):
      for norm in ("norm1", "norm1_context"):
        layer = self.by_weight[f"transformer_blocks.{i}.{norm}.linear.weight"]
        if layer.id not in active or self.unary(source(layer), "silu.default") is not combined:
          raise ValueError(norm)

    ids = self.unique(
      n
      for n in self.nodes.values()
      if n.op == "aten.cat.default" and not n.namespace and n.id in active
    )
    if (
      len(ids.inputs) != 2
      or ids.attrs
      or source(ids) is not self.slot("input", "txt_ids")
      or source(ids, 1) is not self.slot("input", "img_ids")
    ):
      raise ValueError("position order")
    return ids

  def _flux_ports(self, sdpa: OpNode, prefix: str, ids: OpNode) -> bool:
    # A set of ancestors cannot distinguish [text, image] from [image, text].
    joins = [
      n
      for n in self.nodes.values()
      if n.namespace.replace("/", ".") == prefix[:-1] and n.op == "aten.cat.default"
    ]
    stops = {n.id for n in joins}
    for i, role in enumerate("qkv"):
      path = self.ancestors(self.source(sdpa, i), stops)
      if len(path & stops) != 1 or (i < 2 and ids.id not in path):
        return False
      join = self.nodes[next(iter(path & stops))]
      if len(join.inputs) != 2 or join.attrs != {"arg_1": "1"}:
        return False
      for j, site in enumerate((f"add_{role}_proj", f"to_{role}")):
        value = self.source(join, j)
        if role != "v":
          norm = "norm_added_" if j == 0 else "norm_"
          if (
            value is not self.by_weight[prefix + norm + role + ".weight"]
            or value.op != "aten.rms_norm.default"
          ):
            return False
          value = self.source(value)
        if (
          value.op != "aten.unflatten.int"
          or self.source(value) is not self.by_weight[prefix + site + ".weight"]
        ):
          return False

    sizes = [t.shape[0] for t in ids.inputs]
    split = None
    for index, name in enumerate(("to_add_out", "to_out.0")):
      projection = self.by_weight[prefix + name + ".weight"]
      current = self.source(projection)
      if current.op == "aten.contiguous.default":
        projection = current
        current = self.source(current)
      if (
        projection.inputs[0].source_output_index != index
        or current.op != "aten.split_with_sizes.default"
        or current.attrs != {"arg_1": str(sizes), "arg_2": "1"}
        or (split is not None and current is not split)
      ):
        return False
      split = current
    return True

  def diffusion_conditioning(self, graph: GraphIR) -> bool | None:
    if self.family == "UNet2DConditionModel":
      try:
        return self._class_conditioning(graph)
      except (KeyError, IndexError):
        return None
    joint = self.family == "FluxTransformer2DModel"
    if joint:
      embed, block = "context_embedder", "transformer_blocks.{}.attn."
      depth = sum(
        m.archetype == "transformer_blocks|joint_attention" for m in graph.layer_folding.mappings
      )
    elif self.family == "WanTransformer3DModel":
      embed, block, depth = (
        "condition_embedder.text_embedder.linear_2",
        "blocks.{}.attn2.",
        self.depth,
      )
    elif self.family == "StableAudioDiTModel":
      embed, block, depth = "cross_attention_proj.2", "transformer_blocks.{}.attn2.", self.depth
    elif self.family == "PixArtTransformer2DModel":
      embed, block, depth = (
        "caption_projection.linear_2",
        "transformer_blocks.{}.attn2.",
        self.depth,
      )
    else:
      return None
    inputs = {n.label: n.id for n in self.nodes.values() if n.kind == "input"}
    outputs = [n for n in self.nodes.values() if n.kind == "output"]
    context = self.by_weight.get(embed + ".weight")
    end = self.by_weight.get("proj_out.weight")
    if not depth or context is None or end is None or len(outputs) != 1:
      return None
    if not {"encoder_hidden_states", "hidden_states"} <= inputs.keys():
      return None
    if self.family in ("WanTransformer3DModel", "PixArtTransformer2DModel"):
      first = self.by_weight.get(embed.rsplit(".", 1)[0] + ".linear_1.weight")
      if first is None:
        return None
      try:
        if not self._condition_input(graph, "encoder_hidden_states", first):
          return False
      except KeyError:
        return None
      activation = self.links.get((context.id, 0))
      if activation is None:
        return None
      if (
        activation.op != "aten.gelu.default"
        or activation.attrs != {"approximate": "'tanh'"}
        or self.parents(activation) != [first]
      ):
        return False
    if inputs["encoder_hidden_states"] not in self.ancestors(context, set()):
      return False
    if end.id not in self.ancestors(outputs[0], {end.id}):
      return False
    active = self.ancestors(end, set())
    positions = None
    if joint:
      try:
        positions = self._flux_conditioning(active, depth)
      except KeyError:
        return None
      except (ValueError, IndexError):
        return False
    if self.family == "WanTransformer3DModel":
      try:
        if not self._wan_time(graph, active):
          return False
        if "encoder_hidden_states_image" in inputs or any(
          name.startswith("condition_embedder.image_embedder.") for name in self.by_weight
        ):
          return self._wan_image_attention(graph, context, active)
      except KeyError:
        return None
      except (ValueError, IndexError):
        return False
    if self.family in {"PixArtTransformer2DModel", "StableAudioDiTModel"}:
      try:
        if self.family == "StableAudioDiTModel":
          result = self._audio_conditioning(graph, active)
        else:
          result = self._pixart_modulation(graph, active)
      except KeyError:
        return None
      except (ValueError, IndexError):
        return False
      if result is not True:
        return result
    for index in range(depth):
      prefix = block.format(index)
      attention = [
        n
        for n in self.nodes.values()
        if n.namespace.replace("/", ".") == prefix[:-1]
        and n.op == "aten.scaled_dot_product_attention.default"
      ]
      out = self.by_weight.get(prefix + "to_out.0.weight")
      if len(attention) != 1 or out is None:
        return None
      (sdpa,) = attention
      if out.id not in active or sdpa.id not in self.ancestors(out, {sdpa.id}):
        return False
      if positions is not None:
        try:
          if not self._flux_ports(sdpa, prefix, positions):
            return False
        except KeyError:
          return None
        except IndexError:
          return False
      # FLUX concatenates encoder and latent streams for each of Q, K and V.
      # Cross-attention takes Q from the latent and K/V only from the encoder.
      ports = []
      streams: dict[str, str] = {}
      for role in "qkv":
        names = ["to_" + role]
        if joint:
          names.append("add_" + role + "_proj")
        sources = set()
        for name in names:
          projection = self.by_weight.get(prefix + name + ".weight")
          if projection is None:
            return None
          latent = name.startswith("to_") and (joint or role == "q")
          origin = inputs["hidden_states"] if latent else context.id
          parents = self.parents(projection)
          if len(parents) != 1:
            return False
          # K and V project the same stream independently, never each other.
          if origin not in streams:
            if origin not in self.ancestors(parents[0], {origin}):
              return False
            streams[origin] = parents[0].id
          elif streams[origin] != parents[0].id:
            return False
          sources.add(projection.id)
        ports.append(sources)
      if len(set(streams.values())) != 2:
        return False
      # Stop at this block's projections so a preceding attention cannot
      # satisfy the port check through a residual connection.
      stops = set().union(*ports)
      if len(sdpa.inputs) < 3:
        return False
      for i, expected in enumerate(ports):
        source = self.links.get((sdpa.id, i))
        if source is None or self.ancestors(source, stops) & stops != expected:
          return False
    return True


def check_paths(
  graph: GraphIR,
  *,
  image_token_id: int | None = None,
  audio_token_id: int | None = None,
  router_config=None,
  t5_config=None,
  rotary_by_layer: dict[int, bool] | None = None,
  clip_qkv: float | None = None,
) -> dict[str, str]:
  """Require all observed blocks to agree. Missing and opaque paths cannot pass."""
  paths = _Paths(graph, clip_qkv=clip_qkv)
  family = graph.model.model_type
  dense = family in DENSE_ROTARY_FAMILIES
  t5 = family in ("t5", "mt5", "umt5", "longt5")
  decoder = graph.model.component == "decoder"
  translation_or_speech = family in TRANSLATION_BASES or family == "whisper"

  def blocks(suffix, supported):
    if not supported:
      return []
    prefixes = [w.removesuffix(suffix) for w in paths.by_weight if w.endswith("." + suffix)]
    return prefixes if len(prefixes) == graph.layer_folding.traced_num_layers else []

  def qkv(prefix):
    if family == "falcon":
      return paths.attention(prefix + "self_attention.")
    if family != "smollm3":
      return paths.attention(prefix + "self_attn.")
    # Two full-mask SmolLM3 blocks can have different rotary behavior.
    index = prefix.rstrip(".").split(".")[-1]
    if not index.isdecimal() or not rotary_by_layer or int(index) not in rotary_by_layer:
      return None
    return paths.attention(prefix + "self_attn.", use_rope=rotary_by_layer[int(index)])

  # Dense blocks in a mixed stack have no router. Account for each sparse
  # representative independently, even when a weight label is missing.
  routed = "|sparse" if family == "deepseek_v32" else "|moe"
  expected = {
    str(m.traced_layer_idx) for m in graph.layer_folding.mappings if m.archetype.endswith(routed)
  }
  granite = family in ("granitemoe", "granitemoehybrid")
  name = "router.weight" if granite else "gate.weight"
  suffix = ".block_sparse_moe." if granite else ".mlp."
  if family == "lfm2_moe":
    suffix = ".feed_forward."
  prefixes = [w.removesuffix(name) for w in paths.by_weight if w.endswith(suffix + name)]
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
    result = paths.routing(prefix, sums[0], router_config) if len(sums) == 1 else None
    routing.append(result)
    if family == "granitemoehybrid" and router_config is not None:
      aggregation.append(paths.granite_shared(prefix, sums[0], router_config) if result else result)
    if family in FP32_EXPERT_ROUTERS or family in ("qwen2_moe", "qwen3_next"):
      aggregation.append(paths.aggregation(prefix, sums[0]) if result else result)

  suffix = {
    "phi3": "self_attn.qkv_proj.weight",
    "falcon": "self_attention.query_key_value.weight",
  }.get(family, "self_attn.q_proj.weight")
  if family in HYBRID_ATTENTION_TYPES:
    # Only a full-model comparison can supply the active owners and rotary policy.
    owners = {
      m.traced_layer_idx
      for m in graph.layer_folding.mappings
      if m.archetype.partition("|")[0] == HYBRID_ATTENTION_TYPES[family]
    }
    qkv_status = "unsupported"
    if rotary_by_layer and rotary_by_layer.keys() == owners:
      qkv_status = _status(
        paths.attention(f"model.layers.{i}.{attention_module(family)}.", use_rope=rotary)
        for i, rotary in rotary_by_layer.items()
      )
  elif family in ("olmo", "olmoe") and sum(n.op == "aten.clamp_.default" for n in graph.nodes) != (
    0 if clip_qkv is None else 3 * paths.depth
  ):
    # Even an unused clamp result can mutate a projection read by a later view.
    qkv_status = "mismatch"
  else:
    qkv_status = _status(
      qkv(p)
      for p in blocks(suffix, family in ("phi3", "falcon") or family in SEPARATE_QKV_FAMILIES)
    )
  t5_self = []
  long_encoder = family == "longt5" and graph.model.component == "text_encoder"
  if long_encoder:
    t5_self = [paths.longt5_attention(t5_config)]
  elif t5 and graph.model.component in ("text_encoder", "decoder"):
    t5_self = [paths.t5_attention(i) for i in range(paths.depth)]
  bias = list(t5_self)
  if t5_self and not long_encoder and t5_config is not None:
    bias.append(paths.t5_bias(t5_config))
  results = {
    "t5_block": _status([paths.t5_block(t5_config)]) if t5_self else "unsupported",
    "relative_position_bias": _status(bias) if t5_config is not None else "unsupported",
    "pre_norm_residual": _status(
      paths.residual(p) for p in blocks("input_layernorm.weight", dense)
    ),
    "rms_norm": _status([paths.dense_rms_norm()]) if dense else "unsupported",
    "swiglu": _status(
      paths.swiglu(p + "mlp.", dense=True) for p in blocks("mlp.gate_proj.weight", dense)
    ),
    "expert_routing": _status(routing),
    "shared_expert_aggregation": _status(aggregation),
    "cross_attention": _status(
      paths.t5_attention(i, cross=True) if t5 else paths.decoder_attention(graph, i, cross=True)
      for i in range(paths.depth)
      if decoder and (t5 or translation_or_speech)
    ),
    "encoder_self_attention": _status(t5_self)
    if graph.model.component == "text_encoder"
    else "unsupported",
    "decoder_self_attention": _status(t5_self)
    if t5 and decoder
    else _status(
      paths.decoder_attention(graph, i, cross=False)
      for i in range(paths.depth)
      if decoder and translation_or_speech
    ),
    "visual_injection": _status([paths.injection(image_token_id)]),
    "audio_injection": _status([paths.injection(audio_token_id, audio=True)]),
    "diffusion_conditioning": _status([paths.diffusion_conditioning(graph)]),
    "action_prediction": _status([paths.action_prediction(graph)]),
    "selective_state": _status(
      paths.selective_state(i)
      if graph.trace.mode == "decode"
      else paths.selective_prefill(i, graph.trace.batch_size, graph.trace.seq_len)
      for i in range(paths.depth)
      if family in ("mamba", "falcon_mamba") and graph.trace.mode in ("prefill", "decode")
    ),
    "grouped_state": _status(
      paths.grouped_state(m.traced_layer_idx)
      for m in graph.layer_folding.mappings
      if family in ("bamba", "granitemoehybrid", "nemotron_h")
      and graph.trace.mode == "decode"
      and m.archetype.startswith("linear_attention|")
    ),
    "delta_state": _status(
      paths.delta_state(m.traced_layer_idx)
      for m in graph.layer_folding.mappings
      if family == "qwen3_next"
      and graph.trace.mode == "decode"
      and m.archetype.startswith("linear_attention|")
    ),
    "short_conv": _status(
      paths.short_conv(m.traced_layer_idx)
      for m in graph.layer_folding.mappings
      if family in ("lfm2", "lfm2_moe")
      and graph.trace.mode == "decode"
      and m.archetype.startswith("conv|")
    ),
    "rwkv_state": _status(
      paths.rwkv_state(graph, i)
      for i in range(paths.depth)
      if family == "rwkv" and graph.trace.mode == "decode"
    ),
    "zamba_state": _status(
      paths.zamba_state(m.traced_layer_idx, m.archetype.startswith("hybrid|"))
      for m in graph.layer_folding.mappings
      if family == "zamba" and graph.trace.mode == "decode"
    ),
    "mla_latent_rope": _status(
      paths.mla(p + "self_attn.", graph)
      for p in blocks(
        "self_attn.kv_a_proj_with_mqa.weight",
        family in {"deepseek_v2", "deepseek_v3", "deepseek_v32"},
      )
    ),
    "qkv_rope": qkv_status,
  }
  if family == "recurrent_gemma":
    recurrent, results["qkv_rope"] = paths.recurrent_gemma()
    decode = graph.trace.mode == "decode"
    results["recurrent_gemma_state"] = recurrent if decode else "unsupported"
    results["recurrent_gemma_prefill"] = "unsupported" if decode else recurrent
  return results
