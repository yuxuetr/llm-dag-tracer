"""Check the operands of indexed attention on dynamic, two-dimensional masks."""

import math
import re
from functools import partial

from .schema import OpNode, TensorSpec
from .semantics import _Paths

_END = str(2**63 - 1)


def check_kernel_owners(graph, paths: _Paths, *, nested_selector: bool) -> None:
  """Bind DeepSeek V3.2 selections and cache writes to their actual module and depth."""
  expected = {}
  for group in graph.layer_folding.mappings:
    owner = f"model/layers.{group.traced_layer_idx}/self_attn/indexer"
    selector = owner + "/selector" if nested_selector else owner
    repeat = len(group.original_layer_indices)
    if not repeat or repeat != group.repeat_count:
      raise ValueError(f"wrong indexer depth at {owner}")
    expected[selector, "aten.topk.default"] = repeat
    expected[selector, "aten.searchsorted.Tensor"] = repeat
    if graph.trace.mode == "decode":
      expected[owner, "aten.index_put_.default"] = repeat

  kernels = set()
  for node in graph.nodes:
    if node.op not in ("aten.topk.default", "aten.searchsorted.Tensor", "aten.index_put_.default"):
      continue
    # Expert routing uses its own top-k calls outside indexed attention.
    if node.op == "aten.topk.default" and node.namespace.endswith("/mlp/gate"):
      continue
    repeat = expected.pop((node.namespace, node.op), None)
    if (
      repeat is None
      or node.repeat_count != repeat
      or node.kind != "op"
      or node.id in paths.broken
      or node.id in kernels
    ):
      raise ValueError(f"wrong indexer kernel at {node.namespace}/{node.id}")
    kernels.add(node.id)
  if expected:
    raise ValueError(f"missing indexer kernels {sorted(expected)}")
  for node in graph.nodes:
    for port, tensor in enumerate(node.inputs):
      if tensor.source_node_id in kernels and (node.id, port) not in paths.links:
        raise ValueError(f"missing indexer consumer edge at {node.id}/{port}")


def _inputs(
  nodes: dict[str, OpNode], edge: TensorSpec, op: str, *, port: int = 0, **attrs: str
) -> list[TensorSpec]:
  node = nodes.get(edge.source_node_id or "")
  expected = "aten." + op
  if op == "linear.default" and node is not None and node.op == "nn.Linear":
    attrs["aten_op"] = expected
    expected = "nn.Linear"
  if (
    node is None
    or node.kind != "op"
    or node.op != expected
    or "attrs" not in node.model_fields_set
    or node.attrs != attrs
    or edge.source_output_index != port
    or edge.weight_id is not None
    or edge.role != "activation"
    or port >= len(node.outputs)
    or node.outputs[port].shape != edge.shape
    or node.outputs[port].dtype != edge.dtype
  ):
    raise ValueError(f"expected {op} port {port} at {edge.source_node_id}")
  return node.inputs


def _check_prefix(graph, nodes, prefix):
  """Dynamic masks select exactly the padded cumulative sum at positions 0..K."""
  inputs = partial(_inputs, nodes)
  batch, length, past = graph.trace.batch_size, graph.trace.seq_len, graph.trace.cache_len
  keys = past + length
  # Export can reuse a preceding indexer's view of the same rank-two mask.
  seen = set()
  while (view := nodes.get(prefix.source_node_id)) and view.op == "aten.atleast_2d.default":
    if view.id in seen or prefix.shape != [batch, keys + 1] or prefix.dtype != "int64":
      raise ValueError("invalid cumulative mask view")
    seen.add(view.id)
    (prefix,) = inputs(prefix, "atleast_2d.default")
  negative, positions, selected = inputs(prefix, "where.self")
  cumulative, indices = inputs(selected, "index_select.default", arg_1="1")
  (sums,) = inputs(cumulative, "pad.default", arg_1="[1, 0]")
  (cast,) = inputs(sums, "cumsum.default", arg_1="-1", dtype="int64")
  (mask,) = inputs(cast, "to.dtype_layout", dtype="int64", layout="torch.strided", device="meta")
  source = nodes.get(mask.source_node_id)
  if (
    source is None
    or source.kind != "input"
    or source.label != "attention_mask"
    or mask.source_output_index != 0
    or mask.weight_id is not None
    or mask.dtype != "int64"
    or mask.shape != [batch, keys]
    or source.outputs != [t for t in graph.inputs if t.name == "attention_mask"]
    or len(source.outputs) != 1
    or source.outputs[0].shape != mask.shape
    or source.outputs[0].dtype != mask.dtype
    or prefix.shape != [batch, keys + 1]
    or prefix.dtype != "int64"
    or inputs(negative, "lt.Scalar", arg_1="0") != [positions]
    or inputs(indices, "clamp_min.default", arg_1="0") != [positions]
  ):
    raise ValueError("wrong attention mask prefix")
  (shifted,) = inputs(positions, "add.Tensor", arg_1=str(length))
  (start,) = inputs(shifted, "add.Tensor", arg_1=str(past))
  if inputs(start, "arange.start", arg_0=str(-keys), arg_1="1", device="meta", pin_memory="False"):
    raise ValueError("wrong prefix positions")


def check_compaction(graph, nodes, scatter, *, group_size=None):
  """Prove slot bounds conditional on a binary input mask. Return the count source."""
  inputs = partial(_inputs, nodes)
  target, index, source = scatter.inputs
  (output,) = scatter.outputs
  batch, length, width = source.shape
  if (
    scatter.op != "aten.scatter_add_.default"
    or scatter.attrs != {"arg_1": "1"}
    or "flops" not in scatter.model_fields_set
    or scatter.flops != 0
    or not scatter.repeat_count
    or scatter.repeat_count < 0
    or (batch, length) != (graph.trace.batch_size, graph.trace.seq_len)
    or min(batch, length, width) <= 0
    or graph.trace.cache_len < 0
    or source.dtype not in ("float16", "bfloat16", "float32", "float64")
    or index.shape != source.shape
    or index.dtype != "int64"
    or target.dtype != source.dtype
    or output.dtype != target.dtype
    or len(target.shape) != 3
    or output.shape != target.shape
    or any(
      t.role != "activation" or t.weight_id is not None for t in [target, index, source, output]
    )
  ):
    raise ValueError("wrong compaction write")
  column, expanded = inputs(index, "expand_as.default")
  states, padding = inputs(source, "masked_fill.Scalar", arg_2="0")
  producer = nodes.get(states.source_node_id)
  grouped_step = graph.model.model_type == "qwen4_moe_text" and graph.trace.mode == "decode"
  if grouped_step:
    # The previous partial group occupies the first half of the update window.
    group_size_from_port = target.shape[1] // 2
    (history,) = inputs(target, "pad.default", arg_1=str([0, 0, 0, group_size_from_port]))
    port = nodes.get(history.source_node_id)
    owner = re.fullmatch(r"model/layers\.(\d+)/self_attn/indexer", scatter.namespace)
    if (
      length != 1
      or graph.trace.cache_len <= 0
      or not owner
      or port is None
      or port.kind != "input"
      or port.label != f"past_compression_tail_{owner[1]}"
      or history.source_output_index != 0
      or history.weight_id is not None
      or history.role != "activation"
      or history.dtype != source.dtype
      or history.shape != [batch, group_size_from_port, width]
      or len(port.outputs) != 1
      or port.outputs[0].shape != history.shape
      or port.outputs[0].dtype != history.dtype
      or port.outputs != [t for t in graph.inputs if t.name == port.label]
    ):
      raise ValueError("wrong grouped compression tail")
  elif inputs(target, "new_zeros.default", arg_1=str(target.shape), pin_memory="False") != [states]:
    raise ValueError("wrong compaction destination")
  if (
    expanded != states
    or states.shape != source.shape
    or states.dtype != source.dtype
    or states.source_output_index != 0
    or producer is None
    or not producer.outputs
    or states.weight_id is not None
    or producer.outputs[0].shape != states.shape
    or producer.outputs[0].dtype != states.dtype
    or any(nodes[t.source_node_id].repeat_count != scatter.repeat_count for t in scatter.inputs)
  ):
    raise ValueError("wrong compacted states")
  (invalid,) = inputs(padding, "bitwise_not.default")
  (valid,) = inputs(invalid, "unsqueeze.default", arg_1="2")
  (diff,) = inputs(valid, "gt.Scalar", arg_1="0")
  (counts,) = inputs(diff, "diff.default", arg_1="1", arg_2="1")
  (tail,) = inputs(counts, "atleast_2d.default")
  (prefix,) = inputs(tail, "slice.Tensor", arg_1="1", arg_2=str(-length - 1), arg_3=_END)
  _check_prefix(graph, nodes, prefix)
  (slots,) = inputs(column, "unsqueeze.default", arg_1="2")
  (relative,) = inputs(slots, "clamp_min.default", arg_1="0")
  if graph.model.model_type == "deepseek_v32":
    (delta,) = inputs(relative, "sub.Tensor", arg_1="1")
    current, previous = inputs(delta, "sub.Tensor")
    capacity = length
  elif grouped_step or (
    graph.model.model_type == "qwen4_moe_text"
    and graph.trace.mode == "prefill"
    and not graph.trace.cache_len
  ):
    # Subtract whole previous groups. The extra group covers any incomplete tail.
    absolute, offset = inputs(relative, "sub.Tensor")
    (current,) = inputs(absolute, "sub.Tensor", arg_1="1")
    multiply = nodes.get(offset.source_node_id)
    if multiply is None:
      raise ValueError("missing group offset")
    group = int(multiply.attrs.get("arg_1", ""))
    if not 0 < group <= target.shape[1] or (group_size is not None and group != group_size):
      raise ValueError("invalid compression group")
    (groups,) = inputs(offset, "mul.Tensor", arg_1=str(group))
    (previous,) = inputs(groups, "floor_divide.default", arg_1=str(group))
    capacity = ((length + group - 1) // group + 1) * group
  else:
    raise ValueError("unsupported compaction")
  if (
    target.shape != [batch, capacity, width]
    or counts.shape != [batch, length + 1]
    or counts.dtype != "int64"
    or padding.shape != [batch, length, 1]
    or padding.dtype != "bool"
    or column.shape != [batch, length, 1]
    or column.dtype != "int64"
    or slots.shape != [batch, length]
    or slots.dtype != "int64"
    or inputs(current, "slice.Tensor", arg_1="1", arg_2="1", arg_3=_END) != [counts]
    or inputs(previous, "slice.Tensor", arg_1="1", arg_2="0", arg_3="1") != [counts]
  ):
    raise ValueError("wrong relative slots or capacity")
  # The slot proof starts at the projected states. An unrelated missing
  # edge upstream of that projection does not change the write count.
  paths = _Paths(graph)
  if len(paths.nodes) != len(graph.nodes) or (
    paths.broken and (paths.ancestors(scatter, {producer.id}) - {producer.id}) & paths.broken
  ):
    raise ValueError("incomplete compaction edges")
  return prefix


def _dot_product(nodes, dots, score):
  inputs = partial(_inputs, nodes)
  if dots.source_node_id != score.id:
    raise ValueError("wrong score product")
  if score.op == "aten.matmul.default":
    query, matrix = inputs(dots, "matmul.default")
    (cast,) = inputs(matrix, "unsqueeze.default", arg_1="1")
    (transposed,) = inputs(cast, "to.dtype", arg_1="float32")
    (keys,) = inputs(transposed, "transpose.int", arg_1="-1", arg_2="-2")
    if cast.shape != matrix.shape[:1] + matrix.shape[2:] or cast.dtype != "float32":
      raise ValueError("wrong key broadcast")
  else:
    query, matrix = inputs(dots, "einsum.default", arg_0="'bqhd,bkd->bqhk'")
    (keys,) = inputs(matrix, "to.dtype", arg_1="float32")
  (q,) = inputs(query, "to.dtype", arg_1="float32")
  inputs(q, "cat.default", arg_1="-1")
  if q.shape != query.shape or any(t.dtype != "float32" for t in (query, matrix, dots)):
    raise ValueError("wrong indexer dot product")
  return query, keys


def check_scoring(nodes, score, reduction, cfg):
  """Follow both FP32 reduction operands back to the selector and query-key product."""
  inputs = partial(_inputs, nodes)
  weights, positive = reduction.inputs
  (scaled,) = inputs(positive, "relu.default")
  (dots,) = inputs(scaled, "mul.Tensor", arg_1=str(cfg.index_head_dim**-0.5))
  query, keys = _dot_product(nodes, dots, score)
  (scaled_heads,) = inputs(weights, "unsqueeze.default", arg_1="-2")
  (heads,) = inputs(scaled_heads, "mul.Tensor", arg_1=str(cfg.index_n_heads**-0.5))
  (projection,) = inputs(heads, "to.dtype", arg_1="float32")
  cast_hidden, parameter = inputs(projection, "linear.default")
  (hidden,) = inputs(cast_hidden, "to.dtype", arg_1=parameter.dtype)
  # The key and weight projections consume the same unprojected hidden states.
  key_sources = [
    n.inputs[0]
    for n in nodes.values()
    if n.op in ("nn.Linear", "aten.linear.default")
    and len(n.inputs) == 2
    and n.inputs[1].name.endswith(".indexer.wk.weight")
  ]
  if (
    key_sources != [hidden]
    or hidden.source_node_id is None
    or hidden.shape != [*query.shape[:2], cfg.hidden_size]
    or not parameter.weight_id
    or not parameter.name.endswith(".weights_proj.weight")
    or cast_hidden.dtype != parameter.dtype
    or keys.shape != [query.shape[0], positive.shape[-1], cfg.index_head_dim]
    or any(t.shape != positive.shape for t in (scaled, dots))
    or any(t.shape != query.shape[:3] for t in (scaled_heads, heads, projection))
    or any(t.dtype != "float32" for t in (scaled, positive, weights, scaled_heads, heads))
  ):
    raise ValueError("wrong score operands")
  return keys


def _updated_keys(graph, nodes, layer, keys, prefix, group=1):
  """The score and next step must see exactly the same layer's updated keys."""
  inputs = partial(_inputs, nodes)
  states = keys
  if graph.trace.mode == "decode":
    batch, length, width = graph.trace.batch_size, graph.trace.seq_len, keys.shape[-1]
    capacity = (graph.trace.cache_len + group - 1) // group
    growth = (graph.trace.cache_len + length + group - 1) // group - capacity
    padded, rows, slots, states = inputs(keys, "index_put_.default")
    past = padded
    if growth:
      (past,) = inputs(padded, "pad.default", arg_1=str([0, 0, 0, growth]))
    source = nodes.get(past.source_node_id)
    name = f"past_indexer_{layer}"
    if (
      source is None
      or source.kind != "input"
      or source.label != name
      or source.outputs != [t for t in graph.inputs if t.name == name]
      or past.source_output_index != 0
      or past.weight_id is not None
      or past.shape != [batch, capacity, width]
      or padded.shape != keys.shape
      or any(t.dtype != keys.dtype for t in (source.outputs[0], past, padded, states))
    ):
      raise ValueError("wrong cache history")
    (batches,) = inputs(rows, "unsqueeze.default", arg_1="1")
    groups, steps = inputs(slots, "add.Tensor")
    (previous,) = inputs(groups, "floor_divide.default", arg_1=str(group))
    if (
      inputs(previous, "slice.Tensor", arg_1="1", arg_2=str(-length - 1), arg_3=str(-length))
      != [prefix]
      or any(t.shape != [batch, 1] for t in (previous, groups, rows))
      or slots.shape != [batch, length]
      or any(t.dtype != "int64" for t in (previous, groups, rows, slots))
    ):
      raise ValueError("wrong prior count or cache positions")
    for axis, size in ((batches, batch), (steps, length)):
      if (
        axis.shape != [size]
        or axis.dtype != "int64"
        or inputs(axis, "arange.default", arg_0=str(size), device="meta", pin_memory="False")
      ):
        raise ValueError("wrong cache index range")
    if batch == length == 1 and states.shape == [width]:
      (states,) = inputs(states, "view.default", arg_1=str([width]))

    name = f"present_indexer_{layer}"
    (output,) = [n for n in graph.nodes if n.kind == "output" and n.label == name]
    (returned,) = output.inputs
    (declared,) = [t for t in graph.outputs if t.name == name]
    if output.outputs != [declared] or declared.shape != keys.shape or declared.dtype != keys.dtype:
      raise ValueError("wrong cache output")
    # When keys are already FP32, export may reuse the identity score cast.
    if returned != keys and not (
      keys.dtype == returned.dtype == "float32"
      and returned.shape == keys.shape
      and inputs(returned, "to.dtype", arg_1="float32") == [keys]
    ):
      raise ValueError("wrong returned keys")
  return states


def check_key_history(graph, nodes, layer, keys, compact, prefix):
  states = _updated_keys(graph, nodes, layer, keys, prefix)
  if (
    states.source_node_id != compact.id
    or _inputs(nodes, states, "scatter_add_.default", arg_1="1") != compact.inputs
  ):
    raise ValueError("wrong compacted keys")


def _physical_indices(nodes, mask, keys, write):
  """Invert either installed SDPA mask builder, including its invalid-index handling."""
  inputs = partial(_inputs, nodes)
  (selected,) = inputs(mask, "unsqueeze.default", arg_1="1")
  if mask.dtype != "bool" or selected.shape != [mask.shape[0], *mask.shape[2:]]:
    raise ValueError("expected a Boolean selection per query")
  if selected.source_node_id not in nodes:
    raise ValueError("missing selection")
  if nodes[selected.source_node_id].op == "aten.ne.Scalar":
    # Invalid entries may collide with the first or last real token. They add zero.
    (scatter,) = inputs(selected, "ne.Scalar", arg_1="0")
    zeros, index, source = inputs(scatter, "scatter_add_.default", arg_1="-1")
    (valid,) = inputs(source, "to.dtype", arg_1="int32")
    (safe,) = inputs(index, "to.dtype", arg_1="int64")
    (positions,) = inputs(safe, "clamp.default", arg_1="0", arg_2=str(keys - 1))
    width, dtype = keys, "int32"
  else:
    # A singleton query may already be contiguous after dropping the dummy column.
    if nodes[selected.source_node_id].op == "aten.contiguous.default":
      (selected,) = inputs(selected, "contiguous.default")
    (scatter,) = inputs(selected, "slice.Tensor", arg_1="2", arg_2="0", arg_3=str(keys))
    zeros, index = inputs(scatter, "scatter_.value", arg_1="-1", arg_3="True")
    (safe,) = inputs(index, "to.dtype", arg_1="int64")
    valid, positions = inputs(safe, "where.ScalarOther", arg_2=str(keys))
    width, dtype = keys + 1, "bool"
  shape = [mask.shape[0], mask.shape[2], width]
  if (
    scatter.source_node_id != write.id
    or inputs(
      zeros, "zeros.default", arg_0=str(shape), dtype=dtype, device="meta", pin_memory="False"
    )
    or zeros.shape != shape
    or zeros.dtype != dtype
    or scatter.shape != shape
    or scatter.dtype != dtype
    or index.dtype != "int64"
    or index.shape != positions.shape
  ):
    raise ValueError("wrong selection destination or indices")
  low, high = inputs(valid, "__and__.Tensor")
  if inputs(low, "ge.Scalar", arg_1="0") != [positions] or inputs(
    high, "lt.Scalar", arg_1=str(keys)
  ) != [positions]:
    raise ValueError("wrong valid KV range")
  return positions


def _lookup(nodes, mask, limit, lookup, write):
  batch, _, length, keys = mask.shape
  inputs = partial(_inputs, nodes)
  positions = _physical_indices(nodes, mask, keys, write)
  ranks, offset = inputs(positions, "add.Tensor")
  (reshaped,) = inputs(ranks, "sub.Tensor", arg_1="1")
  search, padded = inputs(reshaped, "reshape_as.default")
  counts, flat = inputs(search, "searchsorted.Tensor", out_int32="True", right="True")
  (row,) = inputs(offset, "select.int", arg_1="0", arg_2="0")
  if (
    search.source_node_id != lookup.id
    or inputs(row, "select.int", arg_1="0", arg_2="0") != [counts]
    or inputs(flat, "flatten.using_ints", arg_1="1") != [padded]
    or counts.shape != [batch, keys + 1]
    or flat.shape != [batch, length * limit]
    or positions.shape != [batch, length, limit]
    or padded.shape != positions.shape
  ):
    raise ValueError("wrong rank lookup")
  return padded, counts


def _ranked_scores(inputs, indices, top, budget):
  chosen, missing = inputs(indices, "masked_fill.Scalar", arg_2="-1")
  (values,) = inputs(missing, "eq.Scalar", arg_1="-inf")
  (scores,) = inputs(chosen, "topk.default", port=1, arg_1=str(budget))
  if (
    chosen.source_node_id != top.id
    or values.source_node_id != top.id
    or inputs(values, "topk.default", arg_1=str(budget)) != [scores]
  ):
    raise ValueError("wrong top-k ports")
  raw, invalid = inputs(scores, "masked_fill.Scalar", arg_2="-inf")
  before, after = inputs(invalid, "__or__.Tensor")
  candidates, start = inputs(before, "lt.Tensor")
  same, end = inputs(after, "ge.Tensor")
  if (
    len(raw.shape) != 3
    or same != candidates
    or inputs(
      candidates, "arange.default", arg_0=str(raw.shape[-1]), device="meta", pin_memory="False"
    )
  ):
    raise ValueError("wrong candidate order")
  return raw, start, end


def check_selection(nodes, mask, top, reduction, limit, lookup, write):
  """Trace the visible positions back to ranked, causal scores and their count table."""
  batch, _, length, keys = mask.shape
  inputs = partial(_inputs, nodes)
  padded, counts = _lookup(nodes, mask, limit, lookup, write)
  indices = padded
  if limit > keys:
    (indices,) = inputs(
      padded, "pad.default", arg_1=str([0, limit - keys]), arg_2="'constant'", arg_3="-1.0"
    )
  raw, start, end = _ranked_scores(inputs, indices, top, min(limit, keys))
  (projected,) = inputs(raw, "squeeze.dim", arg_1="-2")
  if (
    projected.source_node_id != reduction.id
    or projected.shape != [batch, length, 1, keys]
    or projected.dtype != "float32"
    or inputs(projected, "matmul.default") != reduction.inputs
    or raw.shape != [batch, length, keys]
  ):
    raise ValueError("wrong score or candidate order")
  return _query_prefix(inputs, start, end, length, counts)


def _query_prefix(inputs, start, end, length, counts):
  # A padding token has no visible keys. A jump starts a new packed sequence.
  (boundary,) = inputs(start, "cummax.default", arg_1="1")
  jump, previous = inputs(boundary, "where.ScalarOther", arg_2="0")
  current, padding = inputs(end, "masked_fill.Scalar", arg_2="0")
  (increments,) = inputs(padding, "eq.Scalar", arg_1="0")
  (window,) = inputs(increments, "diff.default", arg_1="1", arg_2="1")
  (suffix,) = inputs(window, "unsqueeze.default", arg_1="2")
  if (
    inputs(previous, "sub.Tensor", arg_1="1") != [end]
    or inputs(jump, "gt.Scalar", arg_1="1") != [increments]
    or inputs(current, "slice.Tensor", arg_1="1", arg_2="1", arg_3=_END) != [window]
    or inputs(suffix, "slice.Tensor", arg_1="1", arg_2=str(-length - 1), arg_3=_END) != [counts]
  ):
    raise ValueError("wrong query boundaries")
  (prefix,) = inputs(counts, "atleast_2d.default")
  return prefix


def _group_ranks(inputs, padded, group, budget, available):
  """Undo expansion of the selected complete groups and the extra unfinished tail."""
  full, tail = inputs(padded, "cat.default", arg_1="-1")
  ranks, invalid = inputs(tail, "masked_fill.Scalar", arg_2="-1")
  base, partial_offsets = inputs(ranks, "add.Tensor")
  (complete,) = inputs(base, "mul.Tensor", arg_1=str(group))
  (end,) = inputs(complete, "floor_divide.default", arg_1=str(group))
  if inputs(invalid, "ge.Tensor") != [ranks, end]:
    raise ValueError("wrong unfinished group limit")
  if available < budget:
    (full,) = inputs(
      full, "pad.default", arg_1=str([0, budget - available]), arg_2="'constant'", arg_3="-1.0"
    )
  (flat,) = inputs(full, "clamp_min.default", arg_1="-1")
  (expanded,) = inputs(flat, "flatten.using_ints", arg_1="-2")
  starts, offsets = inputs(expanded, "add.Tensor")
  if inputs(
    offsets, "arange.default", arg_0=str(group), device="meta", pin_memory="False"
  ) or inputs(partial_offsets, "slice.Tensor", arg_1="0", arg_2="0", arg_3="-1") != [offsets]:
    raise ValueError("wrong group offsets")
  (columns,) = inputs(starts, "mul.Tensor", arg_1=str(group))
  (indices,) = inputs(columns, "unsqueeze.default", arg_1="3")
  return indices, complete, end


def _group_mean(nodes, keys, compact, group, width):
  # The normalization paths differ. Follow the scored key back to the common
  # FP32 mean, excluding the unused compression tail and the rotary channels.
  live = {keys.source_node_id}
  for node in reversed(nodes.values()):
    if node.id in live:
      live.update(t.source_node_id for t in node.inputs if t.source_node_id)
  (mean,) = [
    n
    for n in nodes.values()
    if n.id in live
    and n.op == "aten.mean.dim"
    and len(n.inputs) == 1
    and n.inputs[0].shape == [*keys.shape[:2], group, width]
  ]
  if mean.attrs != {"arg_1": "[2]"} or mean.inputs[0].dtype != "float32":
    raise ValueError("wrong compression mean")
  inputs = partial(_inputs, nodes)
  (part,) = inputs(mean.inputs[0], "to.dtype", arg_1="float32")
  rotary = (compact.outputs[0].shape[-1] - width) // 2
  (blocks,) = inputs(
    part, "split_with_sizes.default", arg_1=str([width, rotary, rotary]), arg_2="-1"
  )
  (all_groups,) = inputs(blocks, "slice.Tensor", arg_1="1", arg_2="0", arg_3="-1")
  (states,) = inputs(all_groups, "unflatten.int", arg_1="1", arg_2=str([-1, group]))
  if states.source_node_id != compact.id or states.source_output_index != 0:
    raise ValueError("wrong grouped keys")
  for port in (1, 2):
    (start,) = [
      n
      for n in nodes.values()
      if n.id in live
      and n.op == "aten.select.int"
      and n.inputs[0].source_node_id == part.source_node_id
      and n.inputs[0].source_output_index == port
    ]
    if start.attrs != {"arg_1": "2", "arg_2": "0"}:
      raise ValueError("wrong group-start rotary position")
  return all_groups


def _group_tail(graph, nodes, layer, prefix, blocks, group):
  """Advance past a completed group only when this row filled its last slot."""
  inputs = partial(_inputs, nodes)
  name = f"present_compression_tail_{layer}"
  (output,) = [n for n in graph.nodes if n.kind == "output" and n.label == name]
  (tail,) = output.inputs
  (declared,) = [t for t in graph.outputs if t.name == name]
  pools, rows, index = inputs(tail, "index.Tensor")
  (delta,) = inputs(index, "squeeze.dim", arg_1="1")
  after, before = inputs(delta, "sub.Tensor")
  (last,) = inputs(after, "floor_divide.default", arg_1=str(group))
  (first,) = inputs(before, "floor_divide.default", arg_1=str(group))
  (counts,) = inputs(first, "slice.Tensor", arg_1="1", arg_2="0", arg_3="1")
  (window,) = inputs(counts, "atleast_2d.default")
  batch = graph.trace.batch_size
  if (
    output.outputs != [declared]
    or pools != blocks
    or tail.shape != [batch, group, blocks.shape[-1]]
    or declared.shape != tail.shape
    or declared.dtype != tail.dtype
    or tail.dtype != blocks.dtype
    or inputs(rows, "arange.default", arg_0=str(batch), device="meta", pin_memory="False")
    or inputs(last, "slice.Tensor", arg_1="1", arg_2="-1", arg_3=_END) != [counts]
    or inputs(window, "slice.Tensor", arg_1="1", arg_2="-2", arg_3=_END) != [prefix]
  ):
    raise ValueError("wrong returned compression tail")


def check_grouped_prefill(graph, config: dict) -> int:
  if graph.trace.mode != "prefill":
    raise ValueError("expected grouped prefill")
  return check_grouped_attention(graph, config)


def check_grouped_attention(graph, config: dict) -> int:
  """Check the Qwen4 grouped selector and physical mask against a pinned text config."""
  batch, length = graph.trace.batch_size, graph.trace.seq_len
  past = graph.trace.cache_len
  group, budget = config.get("indexer_compress_ratio", 0), config.get("indexer_budget", 0)
  heads, width = config.get("indexer_n_heads", 0), config.get("indexer_head_dim", 0)
  dim = config.get("head_dim", 0)
  if (
    graph.model.model_type != "qwen4_moe_text"
    or not (
      (graph.trace.mode == "prefill" and not past)
      or (graph.trace.mode == "decode" and past > 0 and length == 1)
    )
    or config.get("indexer_kv_heads") != 1
    or any(type(v) is not int or v <= 0 for v in (group, budget, heads, width, dim))
    or budget % group
  ):
    raise ValueError("unsupported grouped indexer configuration")
  groups = (past + length + group - 1) // group
  nodes = {n.id: n for n in graph.nodes}
  expected = [
    i
    for i, kind in enumerate(config.get("layer_types", []))
    if kind in ("indexed_attention", "full_attention")
  ]
  seen = []
  for mapping in graph.layer_folding.mappings:
    if mapping.archetype.partition("|")[0] != "indexed_attention":
      continue
    scope = f"model/layers.{mapping.traced_layer_idx}/self_attn"
    local = {
      n.id: n
      for n in graph.nodes
      if n.namespace == scope or n.namespace.startswith(scope + "/indexer")
    }
    inputs = partial(_inputs, local)
    (sdpa,) = [n for n in local.values() if n.op == "aten.scaled_dot_product_attention.default"]
    (write,) = [
      n
      for n in local.values()
      if n.namespace == scope and n.op in ("aten.scatter_add_.default", "aten.scatter_.value")
    ]
    (compact,) = [
      n for n in local.values() if n.namespace != scope and n.op == "aten.scatter_add_.default"
    ]
    (lookup,) = [n for n in local.values() if n.op == "aten.searchsorted.Tensor"]
    (top,) = [n for n in local.values() if n.op == "aten.topk.default"]
    (product,) = [
      n
      for n in local.values()
      if "/indexer" in n.namespace and n.op in ("aten.matmul.default", "aten.einsum.default")
    ]
    if (
      sdpa.attrs != {"scale": str(dim**-0.5)}
      or len(sdpa.inputs) != 4
      or sdpa.inputs[3].shape != [batch, 1, length, past + length]
      or not mapping.original_layer_indices
      or any(
        n.repeat_count != len(mapping.original_layer_indices)
        for n in (sdpa, compact, lookup, top, product)
      )
    ):
      raise ValueError("wrong grouped attention scale, mask or coverage")
    padded, counts = _lookup(local, sdpa.inputs[3], budget + group - 1, lookup, write)
    indices, complete, end = _group_ranks(inputs, padded, group, budget, groups * group)
    raw, first, stop = _ranked_scores(inputs, indices, top, min(groups, budget // group))
    (start,) = inputs(first, "floor_divide.default", arg_1=str(group))
    prefix = _query_prefix(inputs, start, end, length, counts)
    if stop != complete or check_compaction(graph, nodes, compact, group_size=group) != prefix:
      raise ValueError("wrong complete group limit or count source")
    (reduced,) = inputs(raw, "div.Tensor", arg_1=str(math.sqrt(width)))
    (positive,) = inputs(reduced, "sum.dim_IntList", arg_1="[-2]")
    (dots,) = inputs(positive, "relu.default")
    query, keys = _dot_product(local, dots, product)
    layer = mapping.traced_layer_idx
    current = _updated_keys(graph, nodes, layer, keys, prefix, group)
    inputs(current, "squeeze.dim", arg_1="2")
    blocks = _group_mean(local, current, compact, group, width)
    if past:
      _group_tail(graph, nodes, layer, prefix, blocks, group)
    if (
      query.shape != [batch, length, heads, width]
      or keys.shape != [batch, groups, width]
      or dots.shape != [batch, length, heads, groups]
      or positive.shape != dots.shape
      or raw.shape != [batch, length, groups]
      or reduced.shape != raw.shape
      or any(t.dtype != "float32" for t in (positive, reduced, raw))
    ):
      raise ValueError("wrong grouped score operands")
    seen.extend(mapping.original_layer_indices)
  if not expected or sorted(seen) != expected:
    raise ValueError("wrong grouped indexer schedule")
  return len(seen)
