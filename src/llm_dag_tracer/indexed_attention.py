"""Check the operands of indexed attention on dynamic, two-dimensional masks."""

from functools import partial

from .schema import OpNode, TensorSpec

_END = str(2**63 - 1)


def _inputs(
  nodes: dict[str, OpNode], edge: TensorSpec, op: str, *, port: int = 0, **attrs: str
) -> list[TensorSpec]:
  node = nodes.get(edge.source_node_id or "")
  if (
    node is None
    or node.kind != "op"
    or node.op != "aten." + op
    or "attrs" not in node.model_fields_set
    or node.attrs != attrs
    or edge.source_output_index != port
    or edge.weight_id is not None
    or port >= len(node.outputs)
    or node.outputs[port].shape != edge.shape
    or node.outputs[port].dtype != edge.dtype
  ):
    raise ValueError(f"expected {op} port {port} at {edge.source_node_id}")
  return node.inputs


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


def check_selection(nodes, mask, top, reduction, limit, lookup, write):
  """Trace the visible positions back to ranked, causal scores and their count table."""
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
  indices = padded
  if limit > keys:
    (indices,) = inputs(
      padded, "pad.default", arg_1=str([0, limit - keys]), arg_2="'constant'", arg_3="-1.0"
    )
  chosen, missing = inputs(indices, "masked_fill.Scalar", arg_2="-1")
  (values,) = inputs(missing, "eq.Scalar", arg_1="-inf")
  budget = str(min(limit, keys))
  (scores,) = inputs(chosen, "topk.default", port=1, arg_1=budget)
  if (
    chosen.source_node_id != top.id
    or values.source_node_id != top.id
    or inputs(values, "topk.default", arg_1=budget) != [scores]
  ):
    raise ValueError("wrong top-k ports")

  raw, invalid = inputs(scores, "masked_fill.Scalar", arg_2="-inf")
  (projected,) = inputs(raw, "squeeze.dim", arg_1="-2")
  before, after = inputs(invalid, "__or__.Tensor")
  candidates, start = inputs(before, "lt.Tensor")
  same, end = inputs(after, "ge.Tensor")
  if (
    projected.source_node_id != reduction.id
    or projected.source_output_index != 0
    or same != candidates
    or inputs(candidates, "arange.default", arg_0=str(keys), device="meta", pin_memory="False")
  ):
    raise ValueError("wrong score or candidate order")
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
  return counts
