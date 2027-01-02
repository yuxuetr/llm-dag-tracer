"""Measure operator coverage on the exact inputs to the P93 evidence exports."""

import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.schema import (
  OpNode,
  lookup_folded_origins,
  lookup_folded_repeat,
  match_folded_layer_namespace,
  read_json_unique,
  tensor_bytes,
)
from llm_dag_tracer.semantics import _Paths


def capture(files: list[Path], evidence: bytes) -> None:
  """Keep optional local replay inputs separate from published reports."""
  if root := os.getenv("TRACER_AUDIT_GRAPHS"):
    group = Path(root) / hashlib.sha256(evidence).hexdigest()
    group.mkdir(parents=True, exist_ok=True)
    digests = []
    for i, file in enumerate(files):
      data = file.read_bytes()
      digests.append(hashlib.sha256(data).hexdigest())
      (group / f"{i}.json").write_bytes(data)
    (group / "graphs.sha256").write_text("\n".join(digests) + "\n")


# These are observed overloads only. Unknown operators stay opaque.
_LAYOUT = {
  "atleast_2d.default",
  "chunk.default",
  "contiguous.default",
  "detach_.default",
  "expand.default",
  "expand_as.default",
  "flatten.using_ints",
  "numpy_T.default",
  "permute.default",
  "reshape.default",
  "reshape_as.default",
  "select.int",
  "slice.Tensor",
  "split.Tensor",
  "split_with_sizes.default",
  "squeeze.default",
  "squeeze.dim",
  "tensor_split.indices",
  "transpose.int",
  "unflatten.int",
  "unsqueeze.default",
  "view.default",
  "view_as_complex.default",
  "view_as_real.default",
}
_DATA = {
  "arange.default",
  "arange.start",
  "arange.start_step",
  "cat.default",
  "concatenate.default",
  "copy_.default",
  "embedding.default",
  "eye.default",
  "full.default",
  "full_like.default",
  "gather.default",
  "index.Tensor",
  "index_select.default",
  "new_empty.default",
  "new_full.default",
  "new_ones.default",
  "new_zeros.default",
  "ones.default",
  "ones_like.default",
  "pad.default",
  "repeat.default",
  "repeat_interleave.self_int",
  "stack.default",
  "to.device",
  "to.dtype",
  "to.dtype_layout",
  "type_as.default",
  "zeros.default",
  "zeros_like.default",
}
_MASK = {
  "__and__.Tensor",
  "__or__.Tensor",
  "any.dim",
  "bitwise_not.default",
  "bitwise_xor.Tensor",
  "eq.Scalar",
  "eq.Tensor",
  "ge.Scalar",
  "ge.Tensor",
  "gt.Scalar",
  "gt.Tensor",
  "le.Tensor",
  "lt.Scalar",
  "lt.Tensor",
  "logical_and.default",
  "masked_fill.Scalar",
  "ne.Scalar",
  "scatter_.value",
  "tril.default",
  "triu.default",
  "where.Scalar",
  "where.ScalarOther",
  "where.self",
}
_GAPS = {
  "abs.default",
  "add_.Tensor",
  "amax.default",
  "avg_pool1d.default",
  "clamp.default",
  "clamp_min.default",
  "cummax.default",
  "diff.default",
  "div_.Tensor",
  "floor_divide.default",
  "max.default",
  "max.dim",
  "maximum.default",
  "min.other",
  "polar.default",
  "pow.Scalar",
  "pow.Tensor_Tensor",
  "reciprocal.default",
  "remainder.Tensor",
  "rsub.Scalar",
  "scatter_add_.default",
  "sign.default",
  "softplus.default",
  "square.default",
  "sub_.Tensor",
}


def _category(node: OpNode, status: str | None) -> str:
  if status in ("counted", "non_floating"):
    return status
  if status == "match":
    return "sdpa"
  if "collapsed_ops" in node.attrs:
    return "opaque"
  if (
    node.op in ("aten.div_.Tensor", "aten.add_.Tensor")
    and node.inputs
    and node.inputs[0].role == "weight"
  ):
    return "weight_update"
  if node.op in (
    "nn.Linear",
    "nn.Conv1d",
    "aten.linear.default",
    "aten.conv1d.default",
    "aten.addmm.default",
  ):
    if len(node.inputs) == 3:
      return "bias_gap"
    return "matrix" if node.flops else "opaque"
  op = node.op.removeprefix("aten.")
  if not node.op.startswith("aten."):
    return "data" if node.op == "nn.Embedding" else "opaque"
  if op in {"bmm.default", "mm.default", "matmul.default", "einsum.default"} and node.flops:
    return "matrix"
  if node.flops or op == "scaled_dot_product_attention.default":
    return "opaque"
  if op in _LAYOUT:
    return "layout"
  if op in _DATA or (op == "dropout.default" and node.attrs.get("arg_2") == "False"):
    return "data"
  if op in _MASK:
    return "mask"
  if op in _GAPS or status == "unknown":
    if all(t.dtype in {"int32", "int64", "bool"} for t in node.outputs):
      return "integer"
    return "arithmetic_gap"
  return "opaque"


def _expert_bmm(graph: GraphIR, nodes: list[OpNode], path: str) -> dict | None:
  """Recount the indexed gate/up and down products already in recorded FLOPs."""
  groups: dict[str, list[OpNode]] = {}
  for node in nodes:
    if node.op == "aten.bmm.default" and node.namespace.endswith("/experts"):
      groups.setdefault(node.namespace, []).append(node)
  counts = graph.summary.param_breakdown
  bank = counts.moe_routed if counts else None
  if not bank and not groups:
    return None
  n, k, h = graph.model.num_experts, graph.model.num_experts_per_tok, graph.model.hidden_size
  if not groups or not bank or not n or not k or not 0 < k <= n or not h or h < 1:
    raise ValueError(f"incomplete expert inventory at {path}")
  tokens = graph.trace.batch_size * graph.trace.seq_len
  selected = tokens * k
  by_id = {node.id: node for node in nodes}
  layers = flops = 0
  for namespace, pair in groups.items():
    if len(pair) != 2 or not pair[1].inputs or len(pair[1].inputs[0].shape) != 3:
      raise ValueError(f"incomplete expert pair at {path}/{namespace}")
    width = pair[1].inputs[0].shape[2]
    repeat = pair[0].repeat_count
    if not repeat or width <= 0 or selected <= 0:
      raise ValueError(f"invalid expert dimensions at {path}/{namespace}")
    ids = None
    for mm, (rows, cols) in zip(pair, ((2 * width, h), (h, width)), strict=True):
      index = by_id.get(mm.inputs[0].source_node_id or "") if mm.inputs else None
      source = (
        by_id.get(index.inputs[1].source_node_id or "")
        if index and len(index.inputs) == 2
        else None
      )
      shape = [selected, rows, cols]
      if (
        index is None
        or mm.inputs[0].source_output_index != 0
        or index.op != "aten.index.Tensor"
        or index.namespace != namespace
        or index.repeat_count != repeat
        or len(index.inputs) != 2
        or index.inputs[0].role != "weight"
        or index.inputs[0].shape != [n, rows, cols]
        or index.inputs[1].shape != [selected]
        or index.inputs[1].dtype != "int64"
        or index.inputs[1].source_output_index != 0
        or source is None
        or source.namespace != namespace
        or source.op != "aten.reshape.default"
        or len(source.outputs) != 1
        or source.outputs[0].dtype != "int64"
        or source.outputs[0].shape != [selected]
        or (ids is not None and ids is not source)
        or [t.shape for t in index.outputs] != [shape]
        or mm.repeat_count != repeat
        or [t.shape for t in mm.inputs] != [shape, [selected, cols, 1]]
        or [t.shape for t in mm.outputs] != [[selected, rows, 1]]
        or mm.flops != 2 * selected * rows * cols
      ):
        raise ValueError(f"invalid expert product at {path}/{mm.id}")
      ids = source
      flops += repeat * mm.flops
    # Only the index output of top-k guarantees k different experts per token.
    gate = by_id.get(ids.inputs[0].source_node_id or "") if ids and len(ids.inputs) == 1 else None
    owner = namespace.removesuffix("/experts")
    if (
      ids is None
      or gate is None
      or gate.op != "aten.topk.default"
      or gate.namespace not in (owner + "/gate", owner + "/router")
      or gate.repeat_count != repeat
      or ids.repeat_count != repeat
      or ids.inputs[0].source_output_index != 1
      or ids.inputs[0].shape != [tokens, k]
      or ids.inputs[0].dtype != "int64"
      or gate.attrs.get("arg_1") != str(k)
      or gate.attrs.get("arg_2", "-1") not in ("-1", "1")
      or [t.shape for t in gate.inputs] != [[tokens, n]]
      or [t.shape for t in gate.outputs] != [[tokens, k], [tokens, k]]
      or gate.outputs[1].dtype != "int64"
    ):
      raise ValueError(f"invalid expert selection at {path}/{namespace}")
    layers += repeat
  if flops * n != 2 * selected * bank:
    raise ValueError(f"expert bank disagrees with matrix work at {path}")
  # IDs are local to each bank. Reuse changes the parameter union, never the BMM count.
  visits = (k, min(n, selected))
  return {
    "expanded_assignments": layers * selected,
    "expanded_flops": flops,
    "distinct_experts": None,
    "distinct_expert_bounds": [layers * count for count in visits],
    "routed_parameter_bounds": [bank // n * count for count in visits],
  }


def traced_products(graph: GraphIR) -> dict[str, int]:
  """Re-execute the public cohort's product shapes under PyTorch's own counter."""
  import torch
  from torch.utils.flop_counter import FlopCounterMode

  from llm_dag_tracer.arithmetic import PRODUCTS

  totals: Counter[str] = Counter()
  paths = _Paths(graph)
  for node in graph.nodes:
    op = node.op
    if node.kind != "op" or (op not in PRODUCTS and not node.flops):
      continue
    error = f"unverified product {op} at {node.id}"
    if not verify._bound_operator_inputs(paths, node):
      raise ValueError(error)
    try:
      args = [
        torch.empty(t.shape, device="meta", dtype=getattr(torch, t.dtype)) for t in node.inputs
      ]
      with FlopCounterMode(display=False) as counter:
        if op in ("nn.Linear", "aten.linear.default"):
          out = torch.nn.functional.linear(*args)
        elif op == "aten.bmm.default":
          out = torch.bmm(*args)
        elif op == "aten.baddbmm.default" and not node.attrs:
          out = torch.baddbmm(*args)
        elif op == "aten.matmul.default":
          out = torch.matmul(*args)
        elif op == "aten.einsum.default":
          out = torch.einsum(node.attrs["arg_0"][1:-1], *args)
        elif op in ("nn.Conv1d", "aten.conv1d.default"):
          axes = [
            read_json_unique(node.attrs.get(f"arg_{i}", default))[0]
            for i, default in ((3, "[1]"), (4, "[0]"), (5, "[1]"))
          ]
          groups = read_json_unique(node.attrs.get("arg_6", "1"))
          out = torch.conv1d(
            *args, stride=axes[0], padding=axes[1], dilation=axes[2], groups=groups
          )
        elif op == "aten.scaled_dot_product_attention.default":
          # The pinned graphs already expand KV heads. Exclude mask, scale and softmax.
          q, k, v = args[:3]
          out = (q @ k.transpose(-2, -1)) @ v
        else:
          raise ValueError(error)
    except (RuntimeError, TypeError, ValueError, IndexError, KeyError, AttributeError) as exc:
      raise ValueError(error) from exc
    measured = counter.get_total_flops()
    if (
      not measured
      or measured != node.flops
      or len(node.outputs) != 1
      or list(out.shape) != node.outputs[0].shape
      or str(out.dtype).removeprefix("torch.") != node.outputs[0].dtype
    ):
      raise ValueError(error)
    totals[op] += measured
  return dict(totals)


_CONDITIONAL = {"aten.softplus.default", "aten.scatter_add_.default"}
_NONINTEGER = {
  "aten.add.Tensor",
  "aten.add_.Tensor",
  "aten.sub.Tensor",
  "aten.rsub.Scalar",
  "aten.mul.Tensor",
  "aten.div.Tensor",
  "aten.div_.Tensor",
  "aten.scatter_add_.default",
  "aten.cumsum.default",
  "aten.sum.dim_IntList",
  "aten.max.dim",
  "aten.maximum.default",
  "aten.clamp.default",
  "aten.neg.default",
}
_PROJECTIONS = {"nn.Linear": "aten.linear.default", "nn.Conv1d": "aten.conv1d.default"}
_DISPATCH = {
  **_PROJECTIONS,
  "aten.layer_norm.default": "aten.native_layer_norm.default",
  "aten.softmax.int": "aten._softmax.default",
  "aten.square.default": "aten.pow.Tensor_Scalar",
}
_FULL_CALLS = (
  _CONDITIONAL
  | _NONINTEGER
  | set(_DISPATCH.values())
  | {
    "aten.topk.default",
    "aten.searchsorted.Tensor",
    "aten.index_put_.default",
    "aten.silu.default",
    "aten.gelu.default",
    "aten.relu.default",
    "aten.sigmoid.default",
    "aten.tanh.default",
    "aten.exp.default",
    "aten.sin.default",
    "aten.cos.default",
    "aten.mean.dim",
    "aten.rsqrt.default",
    "aten.reciprocal.default",
    "aten.polar.default",
    "aten.pow.Scalar",
  }
)


def _conv_weight(paths: _Paths, node: OpNode, scope: str) -> str:
  """Resolve direct kernels or the depthwise squeeze/unsqueeze in the pinned graphs."""
  error = f"wrong convolution weight at {scope} for {node.id}"
  kernel = node.inputs[1]
  source, port = node, 1
  if kernel.role == "activation":
    try:
      expand = paths.source(node, 1)
      source = paths.unary(expand, "unsqueeze.default", 1)
    except (KeyError, ValueError) as exc:
      raise ValueError(error) from exc
    port = 0
    if (
      source.op != "aten.squeeze.dim"
      or source.attrs != {"arg_1": "1"}
      or len(source.inputs) != 1
      or kernel.shape[1:2] != [1]
      or expand.inputs[0].shape != kernel.shape[:1] + kernel.shape[2:]
      or expand.inputs[0].dtype != kernel.dtype
      or any(
        v.namespace != node.namespace or v.repeat_count != node.repeat_count or len(v.outputs) != 1
        for v in (source, expand)
      )
    ):
      raise ValueError(error)
  tensor = source.inputs[port]
  if (
    tensor.role != "weight"
    or tensor.shape != kernel.shape
    or tensor.dtype != kernel.dtype
    or not verify._bound_operator_input(paths, source, port)
  ):
    raise ValueError(error)
  param = paths.weights[tensor.weight_id or ""]
  prefix = scope + "." if scope else ""
  for name in (param.fqn, *param.tied_aliases):
    if name.startswith(prefix):
      return name.removeprefix(prefix)
  raise ValueError(error)


def _check_full_calls(paths: _Paths, root: str, observed: Counter) -> None:
  """Compare original calls, including multiple selections by the same router."""
  graph = paths.graph
  origins = {g.traced_layer_idx: g.original_layer_indices for g in graph.layer_folding.mappings}
  parameters = {w.id: w for w in graph.weights if w.kind == "param"}
  expected = Counter()
  for node in graph.nodes:
    op = _DISPATCH.get(node.op, node.op)
    if node.kind != "op" or op not in _FULL_CALLS:
      continue
    if not node.inputs or not node.outputs:
      raise ValueError(f"missing operands for {node.op} at {node.id}")
    if op in _NONINTEGER and not node.inputs[0].dtype.startswith(("float", "bfloat", "complex")):
      continue
    layer = match_folded_layer_namespace(node.namespace)
    if layer:
      idx, prefix, _ = layer
      owners = [
        prefix.rpartition(".")[0] + f".{i}" + node.namespace.removeprefix(prefix)
        for i in origins.get(idx, [])
      ]
    else:
      owners = [node.namespace]
    if not owners or node.repeat_count != len(owners):
      raise ValueError(f"wrong repeat or owner for {node.op} at {node.id}")
    inputs = [(tuple(t.shape), t.dtype) for t in node.inputs]
    attrs = node.attrs.copy()
    if op in _PROJECTIONS.values():
      if len(node.inputs) not in (2, 3) or len(node.outputs) != 1:
        raise ValueError(f"wrong projection operands at {node.id}")
      scope = node.namespace.replace("/", ".")
      if node.op in _PROJECTIONS:
        if attrs.pop("aten_op", None) != op:
          raise ValueError(f"wrong projection operator at {node.id}")
        scope = f"{scope}.{node.label}" if scope else node.label
        owners = [f"{owner}/{node.label}" if owner else node.label for owner in owners]
      # The representative and each original layer have different absolute paths.
      if len(node.inputs) == 3:
        param = parameters.get(node.inputs[2].weight_id or "")
        prefix = scope + "." if scope else ""
        if param is None or node.inputs[2].role != "weight":
          raise ValueError(f"missing bias at {scope} for {node.id}")
        names = [p for p in (param.fqn, *param.tied_aliases) if p.startswith(prefix)]
        if not names:
          raise ValueError(f"wrong bias at {scope} for {node.id}")
        attrs["bias_parameter"] = names[0].removeprefix(prefix)
      # The entire convolution result receives bias, even if the caller crops it.
      inputs.extend((tuple(t.shape), t.dtype) for t in node.outputs)
      if op == "aten.conv1d.default":
        attrs["weight_parameter"] = _conv_weight(paths, node, scope)
        for i, default in enumerate(("[1]", "[0]", "[1]", "1"), 3):
          attrs.setdefault(f"arg_{i}", default)
    elif node.op == "aten.layer_norm.default":
      # The native operator has no cuDNN switch and keeps absent affine arguments.
      attrs.pop("arg_5", None)
      if len(inputs) == 1:
        attrs.update(arg_2="None", arg_3="None")
    elif node.op == "aten.softmax.int":
      # Explicit casts precede _softmax on meta. SDPA uses a distinct _safe_softmax.
      shape, dtype = inputs[0]
      inputs[0] = (shape, attrs.get("arg_2", dtype))
      attrs["arg_2"] = "False"
    elif node.op == "aten.square.default" and not attrs:
      attrs["arg_1"] = "2"
    for owner in owners:
      name = root + "." + owner.replace("/", ".") if owner else root
      expected[name, op, tuple(inputs), tuple(sorted(attrs.items()))] += 1
  if observed != expected:
    bad = next(iter((expected - observed) or (observed - expected)))
    kind = "conditional" if bad[1] in _CONDITIONAL else "full-depth"
    raise ValueError(f"wrong {kind} call at {bad}")


def _same_layout(actual, expected) -> bool:
  return (
    actual.shape == expected.shape
    and actual.dtype == expected.dtype
    and actual.stride() == expected.stride()
    and actual.storage_offset() == expected.storage_offset()
  )


def _same_operand(actual, expected) -> bool:
  if expected is None or actual is None:
    return False
  if expected._base is None:
    return actual is expected
  return actual._base is expected._base and _same_layout(actual, expected)


class _DecoderOperands:
  """Follow live residual, normalization and attention tensors through each original layer."""

  def __init__(self, model, trace, request):
    self.model = model
    self.trace = trace
    self.ranges = {}
    self.padding = request["attention_mask"]
    self.mask_ops = {}
    self.position_ids = request.get("position_ids")
    self.positions = None
    self.frequencies = None
    self.table = None
    self.silu = model.config.hidden_act == "silu"
    self.head_norms = model.config.model_type == "qwen3"
    self.skip = None
    self.projections = {}
    self.angles = {}
    self.producers = {}
    self.normalized = {}
    self.history_by_role = {}
    if trace.mode == "decode":
      # DynamicCache replaces these references during the measured call.
      for i, layer in enumerate(request["cache"].layers):
        owner = f"{type(model).__name__}.model.layers.{i}.self_attn"
        self.history_by_role[owner + ".k"] = layer.keys
        self.history_by_role[owner + ".v"] = layer.values
    self.repeats = {}

  def projection(self, owner, input, output):
    if owner.endswith(".o_proj"):
      # With one token the transposed SDPA result may already be contiguous.
      heads = self.projections.pop(owner, None)
      if (
        heads is None
        or not heads.is_contiguous()
        or not _same_operand(input, heads.reshape(*heads.shape[:2], -1))
      ):
        raise ValueError(f"wrong attention input at {owner}")
    elif owner.endswith(".down_proj"):
      if input is not self.projections.pop(owner, None):
        raise ValueError(f"wrong MLP product input at {owner}")
    elif owner.endswith(".lm_head"):
      # The full-logits request selects every token with a full-range slice.
      final = self.normalized.pop(owner, None)
      if final is None or (input is not final and not _same_operand(input, final.view_as(final))):
        raise ValueError(f"wrong final norm input at {owner}")
    if owner.endswith(
      (".q_proj", ".k_proj", ".v_proj", ".gate_proj", ".up_proj")
    ) and input is not self.normalized.pop(owner, None):
      raise ValueError(f"wrong normalized input at {owner}")
    if owner.endswith((".q_proj", ".k_proj", ".o_proj", ".down_proj", ".up_proj")) or (
      self.silu and owner.endswith(".gate_proj")
    ):
      self.projections[owner] = output
    elif owner.endswith(".v_proj"):
      self.projections[owner.removesuffix("_proj")] = self.heads_of(
        owner.rpartition(".")[0], output
      )

  def heads_of(self, owner, projection):
    width = self.model.get_submodule(owner.partition(".")[2]).head_dim
    return projection.unflatten(-1, (-1, width)).transpose(1, 2)

  def inputs(self, tensor, op, error):
    actual, operands = self.producers.pop(tensor, (None, ()))
    if actual != op:
      raise ValueError(error)
    return operands

  def norm_output(self, owner, args, result):
    import torch

    weight, scaled = args
    layer, _, name = owner.rpartition(".")
    head = name in ("q_norm", "k_norm")
    expected = self.projections.pop(f"{layer}.{name[0]}_proj", None) if head else self.skip
    error = f"wrong rotary norm operands at {owner}" if head else f"wrong norm operands at {owner}"
    module = self.model.get_submodule(owner.partition(".")[2])
    if expected is None or weight is not module.weight or scaled.dtype != expected.dtype:
      raise ValueError(error)
    # The two casts disappear for FP32. Both branches must read the same input.
    if expected.dtype != torch.float32:
      (scaled,) = self.inputs(scaled, "aten._to_copy.default", error)
    data, inverse = self.inputs(scaled, "aten.mul.Tensor", error)
    (adjusted,) = self.inputs(inverse, "aten.rsqrt.default", error)
    variance, eps = self.inputs(adjusted, "aten.add.Tensor", error)
    square, axes, keep = self.inputs(variance, "aten.mean.dim", error)
    source, power = self.inputs(square, "aten.pow.Tensor_Scalar", error)
    if (
      data is not source
      or data.dtype != torch.float32
      or power != 2
      or axes != [-1]
      or not keep
      or eps != module.variance_epsilon
    ):
      raise ValueError(error)
    if expected.dtype != torch.float32:
      (source,) = self.inputs(source, "aten._to_copy.default", error)
    if head:
      # Dense Qwen3 normalizes the split projection before transposing the heads.
      width = self.model.get_submodule(layer.partition(".")[2]).head_dim
      if (
        source._base is not expected
        or source._version
        or not _same_layout(source, expected.unflatten(-1, (-1, width)))
      ):
        raise ValueError(error)
      self.projections[owner] = result
      return
    if source is not expected:
      raise ValueError(error)
    if name == "norm":
      self.normalized[owner.partition(".")[0] + ".lm_head"] = result
    elif name == "input_layernorm":
      for role in ("q", "k", "v"):
        self.normalized[f"{layer}.self_attn.{role}_proj"] = result
    else:
      for role in ("gate", "up"):
        self.normalized[f"{layer}.mlp.{role}_proj"] = result

  def range_view(self, tensor, start, shape):
    base = getattr(tensor, "_base", None)
    return (
      base is not None
      and self.ranges.get(base) == start
      and base.numel() == math.prod(shape)
      and not base._version
      and _same_layout(tensor, base.view(shape))
    )

  def rotary_table(self, owner, op, args, result):
    import torch

    module = self.model.model.rotary_emb
    if op == "aten._to_copy.default" and args[0].dtype == torch.long:
      # Prefill generates a range, while decode receives the actual request index.
      view = args[0]
      if self.position_ids is None:
        valid = self.range_view(view, 0, (1, self.trace.seq_len, 1))
      else:
        valid = (
          view._base is self.position_ids
          and not view._version
          and _same_layout(view, self.position_ids.unsqueeze(-1))
        )
      if not valid or result.dtype != torch.float32:
        raise ValueError(f"wrong rotary positions at {owner}")
      self.positions = result
    elif op == "aten.mul.Tensor" and args[0] is self.positions:
      if args[1] is not module.inv_freq or args[0]._version:
        raise ValueError(f"wrong rotary frequencies at {owner}")
      self.frequencies = result
    elif op == "aten.cat.default":
      parts, axis = args
      if (
        axis != -1 or len(parts) != 2 or any(t is not self.frequencies or t._version for t in parts)
      ):
        raise ValueError(f"wrong rotary frequency halves at {owner}")
      self.table = result
    elif op in ("aten.cos.default", "aten.sin.default"):
      if args[0] is not self.table or args[0]._version:
        raise ValueError(f"wrong rotary table at {owner}")
      self.angles[result] = op
    elif op in ("aten.mul.Tensor", "aten._to_copy.default") and args[0] in self.angles:
      if op == "aten.mul.Tensor" and args[1] != module.attention_scaling:
        raise ValueError(f"wrong rotary scaling at {owner}")
      self.angles[result] = self.angles.pop(args[0])

  def rotary_sum(self, owner, args, result):
    error = f"wrong rotary operands at {owner}"
    head, cos = self.inputs(args[0], "aten.mul.Tensor", error)
    rotated, sin = self.inputs(args[1], "aten.mul.Tensor", error)
    for table, expected in ((cos, "aten.cos.default"), (sin, "aten.sin.default")):
      base = getattr(table, "_base", None)
      if (
        base is None
        or self.angles.get(base) != expected
        or not _same_layout(table, base.unsqueeze(1))
      ):
        raise ValueError(f"wrong rotary table at {owner} for {expected}")

    suffix = "_norm" if self.head_norms else "_proj"
    for key in (owner + ".q" + suffix, owner + ".k" + suffix):
      if key in self.projections and head._base is self.projections[key]:
        projection = self.projections.pop(key)
        heads = projection.transpose(1, 2) if self.head_norms else self.heads_of(owner, projection)
        if head._version or not _same_layout(head, heads):
          raise ValueError(f"wrong rotary head layout at {key}")
        break
    else:
      raise ValueError(error)

    # Follow the actual sum back through cat(-second, first), including storage offsets.
    parts, axis = self.inputs(rotated, "aten.cat.default", error)
    if axis != -1 or len(parts) != 2:
      raise ValueError(error)
    (second,) = self.inputs(parts[0], "aten.neg.default", error)
    for part, expected in zip((parts[1], second), heads.chunk(2, dim=-1), strict=True):
      if part._base is not projection or not _same_layout(part, expected):
        raise ValueError(f"wrong rotary half at {key}")
    self.projections[key.removesuffix(suffix)] = result

  def check_mask(self, owner, mask, query, key):
    import torch

    batch, length = self.trace.batch_size, self.trace.seq_len
    history = self.trace.cache_len if self.trace.mode == "decode" else 0
    cfg = self.model.config
    window = getattr(cfg, "sliding_window", None)
    kinds = getattr(cfg, "layer_types", None)
    if kinds and kinds[int(owner.split(".")[-2])] != "sliding_attention":
      window = None
    start = max(0, history + 1 - window) if window else 0
    keys = history + length - start
    error = f"wrong SDPA mask at {owner}"
    if (
      mask is None
      or mask.dtype != torch.bool
      or mask.shape != (batch, 1, length, keys)
      or query.shape[-2] != length
      or key.shape[-2] != keys
      or not mask.is_contiguous()
      or mask._version
    ):
      raise ValueError(error)

    # Read only the predicates that actually reached this layer. The same mask
    # can feed many layers, so keep its producers and check for in-place edits.
    op, args = self.mask_ops.get(mask, (None, ()))
    if op != "aten.expand.default":
      raise ValueError(error)
    pending = [args[0]]
    required = {"aten.le.Tensor", "aten.index.Tensor"}
    if window:
      required.add("aten.gt.Tensor")
    while pending:
      term = pending.pop()
      op, args = self.mask_ops.get(term, (None, ()))
      if term._version:
        raise ValueError(error)
      if op == "aten.bitwise_and.Tensor":
        pending.extend(args)
        continue
      if op == "aten.new_ones.default" and term.ndim == 0:
        continue
      if op not in required:
        raise ValueError(error)
      required.remove(op)
      if op == "aten.index.Tensor":
        padding, indices = args
        cast, source = self.mask_ops.get(padding, (None, ()))
        if (
          cast != "aten._to_copy.default"
          or source[0] is not self.padding
          or padding._version
          or self.padding._version
          or len(indices) != 2
          or not self.range_view(indices[0], 0, (batch, 1, 1, 1))
        ):
          raise ValueError(error)
        k = indices[1]
      else:
        k, q = args
        if op == "aten.gt.Tensor":
          sub, operands = self.mask_ops.get(q, (None, ()))
          if sub != "aten.sub.Tensor" or operands[1] != window or q._version:
            raise ValueError(error)
          q = operands[0]
        if not self.range_view(q, history, (1, 1, length, 1)):
          raise ValueError(error)
      if not self.range_view(k, start, (1, 1, 1, keys)):
        raise ValueError(error)
    if required:
      raise ValueError(error)

  def check_sdpa(
    self,
    owner,
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
  ):
    if query is not self.projections.pop(owner + ".q", None):
      raise ValueError(f"wrong SDPA query at {owner}")
    # None selects SDPA's own inverse square root of the query width.
    if scale is not None and scale != query.shape[-1] ** -0.5:
      raise ValueError(f"wrong SDPA scale at {owner}")
    if dropout_p != 0.0:
      raise ValueError(f"wrong SDPA dropout_p at {owner}")
    self.check_mask(owner, attn_mask, query, key)
    if is_causal:
      raise ValueError(f"wrong SDPA is_causal with explicit mask at {owner}")
    groups = self.model.get_submodule(owner.partition(".")[2]).num_key_value_groups
    for role, actual in ((".k", key), (".v", value)):
      path = owner + role
      expected = self.projections.pop(path, None)
      if expected is None or path in self.history_by_role:
        raise ValueError(f"missing SDPA operand or cache at {path}")
      if groups > 1 and not enable_gqa:
        # Reshaping can materialize a copy. Compare the expanded view before that copy.
        b, h, s, d = expected.shape
        if actual.shape != (b, h * groups, s, d):
          raise ValueError(f"wrong SDPA head count at {path}")
        actual = self.repeats.pop(actual, None)
        expected = expected.unsqueeze(2).expand(b, h, groups, s, d)
      if not _same_operand(actual, expected):
        raise ValueError(f"wrong SDPA operand at {path}")

  def observe(self, owner, op, args, result, kwargs):
    import torch

    if owner.endswith(".model"):
      if op == "aten.arange.default" and result.dtype == torch.long:
        self.ranges[result] = 0
      elif op == "aten.detach.default" and args[0] in self.ranges and not args[0]._version:
        self.ranges[result] = self.ranges[args[0]]
      elif (
        op == "aten.add.Tensor"
        and args[0] in self.ranges
        and not args[0]._version
        and isinstance(args[1], int)
        and not kwargs
      ):
        self.ranges[result] = self.ranges[args[0]] + args[1]
      elif (isinstance(result, torch.Tensor) and result.dtype == torch.bool) or (
        op == "aten.sub.Tensor" and not kwargs
      ):
        self.mask_ops[result] = op, args
    elif owner.endswith(".model.embed_tokens") and op == "aten.embedding.default":
      self.skip = result
    elif owner.endswith(
      (".input_layernorm", ".post_attention_layernorm", ".model.norm", ".q_norm", ".k_norm")
    ):
      if op == "aten.mul.Tensor" and args[0].ndim == 1:
        self.norm_output(owner, args, result)
      elif op in _FULL_CALLS or op in ("aten._to_copy.default", "aten.pow.Tensor_Scalar"):
        self.producers[result] = op, args
    elif owner.endswith(".model.rotary_emb"):
      self.rotary_table(owner, op, args, result)
    elif self.silu and owner.endswith(".mlp.act_fn") and op == "aten.silu.default":
      gate = owner.rpartition(".")[0] + ".gate_proj"
      if args[0] is not self.projections.pop(gate, None):
        raise ValueError(f"wrong MLP gate input at {owner}")
      self.projections[owner] = result
    elif owner.endswith(".mlp") and op == "aten.mul.Tensor":
      if self.silu and owner + ".act_fn" not in self.projections:
        raise ValueError(f"missing MLP activation at {owner}.act_fn for aten.silu.default")
      if args[1] is not self.projections.pop(owner + ".up_proj", None) or (
        self.silu and args[0] is not self.projections.pop(owner + ".act_fn", None)
      ):
        raise ValueError(f"wrong MLP product at {owner} for {op}")
      self.projections[owner + ".down_proj"] = result
    elif owner.endswith(".self_attn"):
      if op == "aten.add.Tensor":
        self.rotary_sum(owner, args, result)
      elif op == "aten.clone.default" and owner + ".o_proj" in self.projections:
        # Prefill materializes the transposed heads before merging the last two axes.
        if not _same_operand(args[0], self.projections[owner + ".o_proj"]):
          raise ValueError(f"wrong attention copy input at {owner}.o_proj")
        self.projections[owner + ".o_proj"] = result
      elif op == "aten.cat.default" and args[1:] == (-2,):
        for key in (owner + ".k", owner + ".v"):
          if len(args[0]) == 2 and args[0][0] is self.history_by_role.get(key):
            if not _same_operand(args[0][1], self.projections.get(key)):
              raise ValueError(f"wrong cache update at {key}")
            del self.history_by_role[key]
            self.projections[key] = result
            break
        else:
          raise ValueError(f"wrong cache history at {owner}")
      elif op in ("aten.mul.Tensor", "aten.neg.default") or (
        op == "aten.cat.default" and args[1:] == (-1,)
      ):
        self.producers[result] = op, args
    elif op == "aten.add.Tensor" and owner.rpartition(".")[0].endswith(".model.layers"):
      # The first join consumes attention. Its result becomes the skip for the MLP.
      branch = self.projections.pop(owner + ".self_attn.o_proj", None)
      if branch is None:
        branch = self.projections.pop(owner + ".mlp.down_proj", None)
      if args[0] is not self.skip or args[1] is not branch:
        raise ValueError(f"wrong residual operands at {owner}")
      self.skip = result


def _full_products(model, paths: _Paths) -> dict[str, int]:
  """Execute the full official stack. Do not charge history generation to decode."""
  from copy import deepcopy

  import torch
  from torch._export.utils import _compiling_state_context
  from torch.overrides import TorchFunctionMode
  from torch.utils._python_dispatch import TorchDispatchMode
  from torch.utils.flop_counter import FlopCounterMode

  from llm_dag_tracer.meta_loader import _cast_floating_params_inplace

  graph = paths.graph
  observed = Counter()
  casts = {}

  def record_projection(
    op, output, input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1
  ):
    owner = max(counter.mod_tracker.parents, key=len)
    module = model.get_submodule(owner.partition(".")[2])
    if op == "aten.linear.default":
      # Functional MoE routers can promote their registered weight to FP32.
      source = weight if isinstance(module, torch.nn.Linear) else casts.get(weight, weight)
      if source is not module._parameters.get("weight"):
        raise ValueError(f"wrong projection weight at {owner} for {op}")
      if decoder is not None:
        decoder.projection(owner, input, output)
    attrs = {}
    if bias is not None:
      # Functional Mamba convolutions run on the parent and read a child's bias.
      path = next((name for name, p in module.named_parameters() if p is bias), None)
      if path is None:
        raise ValueError(f"unregistered bias at {owner} for {op}")
      attrs["bias_parameter"] = path
    tensors = tuple(
      (tuple(t.shape), str(t.dtype).removeprefix("torch."))
      for t in (input, weight, bias, output)
      if t is not None
    )
    if op == "aten.conv1d.default":
      # All meta tensors can share a null data pointer. Check the object and its layout.
      base = weight if weight._base is None else weight._base
      name = next((n for n, p in module.named_parameters() if p is base), None)
      if name is None or not _same_layout(weight, base):
        raise ValueError(f"wrong convolution weight at {owner}")
      attrs["weight_parameter"] = name
      for i, value in enumerate((stride, padding, dilation), 3):
        attrs[f"arg_{i}"] = str([value] if isinstance(value, int) else list(value))
      attrs["arg_6"] = str(groups)
    observed[owner, op, tensors, tuple(sorted(attrs.items()))] += 1

  class FusedScope(TorchFunctionMode):
    inside = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
      if decoder is not None and func is torch.Tensor.reshape and args[0].ndim == 5:
        result = func(*args, **(kwargs or {}))
        decoder.repeats[result] = args[0]
        return result
      # Meta can lower an SDPA mask or a linear bias to an ordinary ATen add.
      if func not in (
        torch.nn.functional.scaled_dot_product_attention,
        torch.nn.functional.linear,
        torch.conv1d,
      ):
        return func(*args, **(kwargs or {}))
      self.inside = True
      try:
        if decoder is not None and func is torch.nn.functional.scaled_dot_product_attention:
          owner = max(counter.mod_tracker.parents, key=len)
          decoder.check_sdpa(owner, *args, **(kwargs or {}))
          result = func(*args, **(kwargs or {}))
          decoder.projections[owner + ".o_proj"] = result.transpose(1, 2)
          return result
        result = func(*args, **(kwargs or {}))
        if func is torch.nn.functional.linear:
          record_projection("aten.linear.default", result, *args, **(kwargs or {}))
        elif func is torch.conv1d:
          record_projection("aten.conv1d.default", result, *args, **(kwargs or {}))
        return result
      finally:
        self.inside = False

  class FullCalls(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      op = str(func)
      if op == "aten._to_copy.default" and isinstance(args[0], torch.nn.Parameter):
        result = func(*args, **(kwargs or {}))
        if result.dtype != args[0].dtype:
          casts[result] = args[0]
        return result
      # Indexer ranks and mask scans are integer work.
      if (
        not fused.inside
        and op in _FULL_CALLS
        and (op not in _NONINTEGER or args[0].is_floating_point() or args[0].is_complex())
      ):
        owner = max(counter.mod_tracker.parents, key=len)
        operands = args
        if op == "aten.index_put_.default":
          operands = (args[0], *args[1], *args[2:])
        inputs = []
        attrs = {k: repr(v) for k, v in (kwargs or {}).items()}
        for i, value in enumerate(operands):
          if isinstance(value, torch.Tensor):
            inputs.append((tuple(value.shape), str(value.dtype).removeprefix("torch.")))
          else:
            attrs[f"arg_{i}"] = str(value)
        observed[owner, op, tuple(inputs), tuple(sorted(attrs.items()))] += 1
      result = func(*args, **(kwargs or {}))
      if decoder is not None and not fused.inside:
        decoder.observe(max(counter.mod_tracker.parents, key=len), op, args, result, kwargs)
      return result

  batch, length = graph.trace.batch_size, graph.trace.seq_len
  decode = graph.trace.mode == "decode"
  with torch.device("meta"), torch.no_grad():
    model = deepcopy(model).requires_grad_(False).eval()
    # LFM2 MoE keeps its selection bias in FP32 even for BF16 projections.
    _cast_floating_params_inplace(model, getattr(torch, graph.model.dtype))
    if graph.model.num_experts:
      model.config._experts_implementation = "batched_mm"
    ids = torch.ones((batch, length), dtype=torch.long)
    kwargs: dict = {"attention_mask": torch.ones_like(ids)}
    if decode and model.config.model_type == "recurrent_gemma":
      from transformers import DynamicCache

      # RecurrentGemma keeps both recurrent histories on its modules and returns no cache.
      cfg = model.config
      history = graph.trace.cache_len
      cache = DynamicCache(config=cfg)
      for i, layer in enumerate(model.model.layers):
        block = layer.temporal_block
        if hasattr(block, "rg_lru"):
          block.conv1d_state = torch.zeros(
            batch, cfg.lru_width, cfg.conv1d_width - 1, dtype=model.dtype
          )
          block.rg_lru.recurrent_states = torch.zeros(batch, cfg.lru_width, dtype=torch.float32)
        else:
          past = torch.zeros(
            batch, cfg.num_key_value_heads, history, cfg.head_dim, dtype=model.dtype
          )
          cache.update(past, past.clone(), i)
      kwargs = {
        "cache": cache,
        "position_ids": torch.full_like(ids, history),
        "attention_mask": torch.ones((batch, history + length), dtype=torch.long)
        if "sliding_attention" in cfg.layer_types
        else {"sliding_attention": None},
      }
    elif decode:
      history = graph.trace.cache_len
      # Direct traces include first-call LongRoPE initialization and RWKV rescaling.
      rope = getattr(model.config, "rope_parameters", None) or {}
      cold = rope.get("rope_type") == "longrope" or model.config.model_type == "rwkv"
      prefix_model = deepcopy(model) if cold else model
      initial = prefix_model(
        input_ids=torch.ones((batch, history), dtype=torch.long), use_cache=True
      )
      if hasattr(initial, "state"):
        kwargs = {"state": initial.state}
      else:
        kwargs = {"cache": initial.cache, "position_ids": torch.full_like(ids, history)}
        if model.config.model_type not in ("mamba", "falcon_mamba"):
          kwargs["attention_mask"] = torch.ones((batch, history + length), dtype=torch.long)
    decoder = (
      _DecoderOperands(model, graph.trace, kwargs)
      if graph.model.model_type in ("qwen2", "llama", "mistral", "qwen3")
      else None
    )
    # Qwen3-Next uses two triangular solves in eager mode, but products during export.
    with (
      _compiling_state_context(),
      FlopCounterMode(display=False) as counter,
      FusedScope() as fused,
      FullCalls(),
    ):
      output = model(input_ids=ids, use_cache=decode, **kwargs)
    if output.logits.shape != (batch, length, model.config.vocab_size):
      raise ValueError("wrong full-depth output")
  _check_full_calls(paths, type(model).__name__, observed)
  if decoder is not None:
    if decoder.normalized:
      raise ValueError(f"unused normalized input at {next(iter(decoder.normalized))}")
    if decoder.projections:
      raise ValueError(f"unused decoder projection at {next(iter(decoder.projections))}")
  return {
    name.removeprefix(type(model).__name__ + "."): sum(counts.values())
    for name, counts in counter.get_flop_counts().items()
  }


def _product_role(path: str, layer_type: str | None) -> str:
  parts = path.split(".")
  if "experts" in parts:
    return "routed"
  if parts[-1] in ("gate", "router"):
    return "router"
  if any(p.startswith("shared_expert") or p == "shared_mlp" for p in parts):
    return "shared"
  if "mlp" in parts or "mlp_block" in parts or "feed_forward" in parts or layer_type == "mlp":
    return "dense"
  if parts[0] == "temporal_block" and layer_type in ("sliding_attention", "linear_attention"):
    return "attention" if layer_type == "sliding_attention" else "recurrent"
  if (
    "self_attn" in parts
    or "self_attention" in parts
    or (parts[0] == "mixer" and layer_type == "full_attention")
  ):
    return "attention"
  if parts[0] in ("mamba", "mamba_decoder", "mixer", "conv", "linear_attn", "attention"):
    return "recurrent"
  if layer_type == "hybrid" and path == "linear":
    return "hybrid_projection"
  raise ValueError(f"unknown product owner {path}")


def expanded_products(model, graph: GraphIR) -> dict[str, int]:
  """Match full-depth module counters to each original call, even for shared weights."""
  if graph.model.model_type == "recurrent_gemma":
    from llm_dag_tracer.arithmetic import graph_totals

    # The two baddbmm calls share a module counter. Reject offsetting errors first.
    if graph_totals(graph)["full_flops"] is None:
      raise ValueError("incomplete RecurrentGemma products")
    verify.recurrent_geometry(model, graph)
  stack = verify.layer_structure(model, graph)["stack"]
  kinds = [
    verify.framework_layer_type(block, i) for i, block in enumerate(model.get_submodule(stack))
  ]
  modules = dict(model.named_modules(remove_duplicate=False))
  origins = {g.traced_layer_idx: g.original_layer_indices for g in graph.layer_folding.mappings}
  paths = _Paths(graph)
  expected: Counter[str] = Counter()
  roles: Counter[str] = Counter()
  lookups = heads = 0
  for node in graph.nodes:
    if node.kind != "op":
      continue
    if node.op in ("nn.Embedding", "aten.embedding.default"):
      if node.flops or node.repeat_count != 1:
        raise ValueError("expected token lookup once")
      lookups += 1
    if not node.flops:
      continue
    layer = match_folded_layer_namespace(node.namespace)
    if not layer:
      head = node.namespace if node.op == "aten.linear.default" else node.label
      if (
        node.op not in ("aten.linear.default", "nn.Linear")
        or (node.op == "nn.Linear" and node.namespace)
        or head not in ("head", "lm_head")
        or node.repeat_count != 1
      ):
        raise ValueError(f"expected output head once at {node.id}")
      heads += 1
      expected[head] += node.flops
      roles["output_head"] += node.flops
      continue
    idx, prefix, _ = layer
    indices = origins.get(idx, [])
    if (
      not indices
      or prefix.replace("/", ".") != f"{stack}.{idx}"
      or node.repeat_count != len(indices)
    ):
      raise ValueError(f"wrong repeat or owner at {node.id}")
    owner = node.namespace.replace("/", ".")
    if node.op in ("nn.Linear", "nn.Conv1d"):
      owner += "." + node.label
    if node.op in ("nn.Linear", "aten.linear.default"):
      source = paths.by_weight.get(owner + ".weight")
      if source is not node and not (
        source is not None
        and (
          (
            source.op == "aten.to.dtype"
            and len(source.inputs) == len(source.outputs) == 1
            and source.inputs[0].shape == node.inputs[1].shape
            and source.attrs == {"arg_1": node.inputs[1].dtype}
            and source.namespace == node.namespace
            and source.repeat_count == node.repeat_count
          )
          or (graph.model.model_type == "rwkv" and source.op == "aten.div_.Tensor")
        )
        and paths.links.get((node.id, 1)) is source
      ):
        raise ValueError(f"wrong projection owner {owner} at {node.id}")
      if len(node.inputs) == 3 and paths.by_weight.get(owner + ".bias") is not node:
        raise ValueError(f"wrong bias owner {owner} at {node.id}")
    if (
      graph.model.model_type == "falcon"
      and node.op == "aten.matmul.default"
      and paths.falcon_linear(owner) is not node
    ):
      raise ValueError(f"wrong Falcon projection owner {owner} at {node.id}")
    suffix = owner.removeprefix(f"{stack}.{idx}.")
    for i in indices:
      name = f"{stack}.{i}.{suffix}"
      if name not in modules or (
        node.op == "nn.Linear"
        and len(node.inputs) != 2 + int(getattr(modules[name], "bias", None) is not None)
      ):
        raise ValueError(f"wrong projection owner {name} at {node.id}")
      roles[_product_role(suffix, kinds[i])] += node.flops
      # PyTorch reports inclusive counters. Only sum leaf products into roles.
      while name != stack:
        expected[name] += node.flops
        name = name.rpartition(".")[0]
  if lookups != 1 or heads != 1:
    raise ValueError("expected token lookup and output head exactly once")
  verify.output_projection(model, graph)
  actual = _full_products(model, paths)
  for name, amount in expected.items():
    if actual.get(name) != amount:
      raise ValueError(f"wrong full-depth FLOPs at {name}: {amount} vs {actual.get(name)}")
  if actual.get("Global") != roles.total() or roles.total() != graph.summary.full_flops:
    raise ValueError("wrong full-depth product total")
  return dict(roles)


def scalar_work(graph: GraphIR, counts: dict) -> dict:
  """Recount the public paths by output elements, reduction rows and attention scores."""
  nodes = [n for n in graph.nodes if n.kind == "op"]
  sites = {n.fx_name for n in nodes if n.fx_name}
  if len(sites) != len(nodes) or len(nodes) != graph.summary.num_ops:
    raise ValueError("missing or duplicate scalar input sites")
  paths = _Paths(graph)
  repeats = {
    g.traced_layer_idx: len(g.original_layer_indices) for g in graph.layer_folding.mappings
  }
  explicit: Counter[str] = Counter()
  other: Counter[str] = Counter()
  fused: Counter[str] = Counter()
  updates: Counter[str] = Counter()
  conditional: dict[str, dict] = {}
  charged = set()
  counted = 0
  for node in nodes:
    out = node.outputs[0]
    if not out.dtype.startswith(("float", "bfloat", "complex")):
      continue
    op = node.op.removeprefix("aten.")
    if _category(node, None) in ("data", "layout", "mask", "matrix") or op in (
      "topk.default",
      "index_put_.default",
    ):
      continue
    repeat = node.repeat_count
    layer = match_folded_layer_namespace(node.namespace)
    if repeat != (repeats.get(layer[0]) if layer else 1):
      raise ValueError(f"wrong scalar repeat at {node.id}")
    if (
      not repeat
      or repeat < 0
      or not node.inputs
      or (op == "softplus.default" and len(node.inputs) != 1)
      or (op == "scatter_add_.default" and len(node.inputs) != 3)
      or not all(verify._bound_operator_input(paths, node, i) for i in range(len(node.inputs)))
    ):
      raise ValueError(f"unbound scalar work at {node.id}")
    size = math.prod(out.shape) * repeat
    x = node.inputs[0]
    source = math.prod(x.shape) * repeat
    amount = 0
    if op in (
      "nn.Linear",
      "linear.default",
      "nn.Conv1d",
      "conv1d.default",
      "baddbmm.default",
      "scaled_dot_product_attention.default",
    ):
      # These captures have one bias or fused call per owner and operand tuple.
      key = (
        node.namespace,
        op,
        tuple((t.weight_id, t.source_node_id, t.source_output_index) for t in node.inputs),
      )
      if key in charged:
        raise ValueError(f"duplicate bias or fused work at {node.id}")
      charged.add(key)
    if op == "scaled_dot_product_attention.default":
      # Dense reference only. Each query reduces one row of scores.
      rows = math.prod(x.shape[:-1]) * repeat
      scores = rows * node.inputs[1].shape[-2]
      scale = float(node.attrs["scale"]) if "scale" in node.attrs else x.shape[-1] ** -0.5
      bias = len(node.inputs) == 4 and node.inputs[3].dtype != "bool"
      fused["matrix_flops"] += 2 * scores * (x.shape[-1] + node.inputs[2].shape[-1])
      fused["comparisons"] += scores - rows
      fused["exp"] += scores
      fused["scalar_flops"] += scores * (2 + (scale != 1) + bias) + scores - rows
      continue
    if op == "div_.Tensor" and x.role == "weight" and graph.model.model_type == "rwkv":
      # Rescaling mutates the parameter. It is outside the per-token subtotal.
      updates[node.attrs["arg_1"]] += size
      continue
    if op == "softplus.default":
      bounds = conditional.setdefault(
        "softplus",
        {"nodes": 0, "expanded_nodes": 0, "scalar_flops": [0, 0], "exp": [0, 0], "log1p": [0, 0]},
      )
      bounds["nodes"] += 1
      bounds["expanded_nodes"] += repeat
      other["comparisons"] += source
      if float(node.attrs.get("arg_1", "1")) != 1:
        bounds["scalar_flops"][0] += source
        bounds["scalar_flops"][1] += 2 * source
      for key in ("exp", "log1p"):
        bounds[key][1] += source
      continue
    if op == "scatter_add_.default":
      scatter = conditional.setdefault("if_binary_attention_mask", Counter())
      scatter["nodes"] += 1
      scatter["expanded_nodes"] += repeat
      scatter["expanded_flops"] += math.prod(node.inputs[1].shape) * repeat
      continue
    if op in ("nn.Linear", "linear.default", "nn.Conv1d", "conv1d.default", "baddbmm.default"):
      amount = size  # Only the bias survives the matrix-only filter above.
    elif op in (
      "add.Tensor",
      "add_.Tensor",
      "sub.Tensor",
      "rsub.Scalar",
      "mul.Tensor",
      "div.Tensor",
      "div_.Tensor",
      "reciprocal.default",
      "square.default",
    ):
      amount = size
      if out.dtype.startswith("complex"):
        amount *= 6 if len(node.inputs) == 2 else 2
    elif op == "polar.default":
      amount = 2 * size
      other["sin"] += size
      other["cos"] += size
    elif op == "pow.Tensor_Scalar":
      amount = size * (int(float(node.attrs["arg_1"])) - 1)
    elif op == "pow.Scalar":
      other["pow"] += size
    elif op in (
      "sin.default",
      "cos.default",
      "neg.default",
      "exp.default",
      "sqrt.default",
      "rsqrt.default",
      "tanh.default",
    ):
      other[op.partition(".")[0]] += size
    elif op == "layer_norm.default":
      rows = source // math.prod(read_json_unique(node.attrs["arg_1"]))
      # Two means, centering, squaring, epsilon, standardization, optional affine.
      amount = 2 * (source - rows) + 3 * rows + 3 * size
      if len(node.inputs) == 3:
        amount += 2 * size
      other["rsqrt"] += rows
    elif op == "mean.dim":
      amount = source
    elif op == "sum.dim_IntList":
      amount = source - size
    elif op == "cumsum.default":
      amount = source - source // x.shape[int(node.attrs["arg_1"])]
    elif op == "clamp.default":
      other["comparisons"] += 2 * source
    elif op == "softmax.int":
      rows = source // x.shape[int(node.attrs["arg_1"])]
      other["comparisons"] += source - rows
      other["exp"] += source
      amount = (source - rows) + 2 * size
    elif op == "gelu.default":
      tanh = node.attrs.get("approximate") == "'tanh'"
      other["tanh" if tanh else "erf"] += size
      amount = (8 if tanh else 4) * size
    elif op in ("sigmoid.default", "silu.default"):
      other["exp"] += size
      amount = (2 + (op == "silu.default")) * size
    elif op in ("max.dim", "relu.default", "maximum.default"):
      other["comparisons"] += source - size if op == "max.dim" else size
    else:
      raise ValueError(f"unreviewed scalar operator {node.op} at {node.id}")
    explicit[node.op] += amount
    counted += 1
  if counted != counts["nodes"]["counted"] or explicit.total() != counts["scalar_flops"]:
    raise ValueError("wrong explicit scalar subtotal")
  if conditional != counts["conditional"]:
    raise ValueError("wrong conditional work or missing bounds")
  for name, reference in (("other", other), ("sdpa", fused)):
    if dict(reference) != counts[name]:
      raise ValueError(f"wrong {name} subtotal")
  result = {"explicit_flops": dict(explicit)}
  if updates:
    result["weight_divisions_by_divisor"] = dict(updates)
  return result


def check_router_work(model, graph: GraphIR) -> None:
  """Replay every original router, including group choices before the final expert IDs."""
  import torch
  from torch.utils._python_dispatch import TorchDispatchMode

  calls = []

  class RecordTopK(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      result = func(*args, **(kwargs or {}))
      if func == torch.ops.aten.topk.default:
        scores = args[0]
        attrs = {f"arg_{i}": str(v) for i, v in enumerate(args[1:], 1)}
        calls.append((list(scores.shape), str(scores.dtype).removeprefix("torch."), attrs))
      return result

  layers = model.model.layers
  groups = graph.layer_folding.mappings
  owners = {g.traced_layer_idx: g for g in groups}
  if (
    len(owners) != len(groups)
    or sorted(i for g in groups for i in g.original_layer_indices) != list(range(len(layers)))
    or any(
      not g.original_layer_indices or g.repeat_count != len(g.original_layer_indices)
      for g in groups
    )
  ):
    raise ValueError("incomplete topk layer schedule")
  recorded: dict[str, list] = {}
  for node in graph.nodes:
    if node.op != "aten.topk.default":
      continue
    if graph.model.model_type == "deepseek_v32" and node.namespace.endswith(
      ("/self_attn/indexer", "/self_attn/indexer/selector")
    ):
      continue
    if len(node.inputs) != 1 or node.kind != "op":
      raise ValueError(f"invalid topk input at {node.id}")
    scores = node.inputs[0]
    recorded.setdefault(node.namespace, []).append(
      (scores.shape, scores.dtype, node.attrs, node.repeat_count)
    )

  tokens = graph.trace.batch_size * graph.trace.seq_len
  checked: Counter[str] = Counter()
  with torch.no_grad():
    for idx, group in owners.items():
      for original in group.original_layer_indices:
        layer = layers[original]
        for name, gate in layer.named_modules():
          if not name.endswith((".gate", ".router")) or not hasattr(gate, "top_k"):
            continue
          namespace = f"model/layers.{idx}/" + name.replace(".", "/")
          kwargs = {}
          if getattr(gate, "use_expert_bias", False):
            kwargs["expert_bias"] = layer.get_submodule(name.rsplit(".", 1)[0]).expert_bias
          hidden = gate.weight.new_empty((tokens, model.config.hidden_size), device="meta")
          calls.clear()
          with RecordTopK():
            _, _, ids = gate(hidden, **kwargs)
          if (
            not calls
            or list(ids.shape) != [tokens, graph.model.num_experts_per_tok]
            or [(*call, group.repeat_count) for call in calls] != recorded.get(namespace)
          ):
            raise ValueError(f"wrong topk calls at {namespace}, layer {original}")
          checked[namespace] += 1
  if not checked:
    raise ValueError("missing topk routers")
  for namespace, sites in recorded.items():
    if checked[namespace] != sites[0][-1]:
      raise ValueError(f"wrong topk router count at {namespace}")


def _kernel_work(node: OpNode, links: _Paths, path: str) -> dict[str, int]:
  """Recount the visible items for the reviewed overloads, leaving kernel work unknown."""
  error = f"unverified operator {node.op} at {path}/{node.id}"
  args, outputs, attrs = node.inputs, node.outputs, node.attrs
  if (
    "attrs" not in node.model_fields_set
    or not verify._bound_operator_inputs(links, node)
    or (node.op != "aten.baddbmm.default" and any(t.role != "activation" for t in args))
    or any(d <= 0 for t in args + outputs for d in t.shape)
    or (node.op != "aten.baddbmm.default" and node.flops)
  ):
    raise ValueError(error)

  def volume(tensor):
    # GraphIR has a default width for unknown types. Do not use it as evidence.
    if tensor.dtype not in {"int64", "int32", "float16", "bfloat16", "float32", "float64"}:
      raise ValueError(error)
    return tensor_bytes(tensor.shape, tensor.dtype)

  if node.op == "aten.topk.default" and len(args) == 1 and len(outputs) == 2:
    scores = args[0]
    values, ids = outputs
    # Routing, group selection and sparse attention all return one pair per choice.
    if (
      scores.shape
      and values.shape
      and values.shape == ids.shape
      and values.shape[:-1] == scores.shape[:-1]
      and values.shape[-1] <= scores.shape[-1]
      and values.dtype == scores.dtype
      and ids.dtype == "int64"
      and attrs.get("arg_1") == str(values.shape[-1])
      and attrs.get("arg_2", "-1") in ("-1", str(len(scores.shape) - 1))
      and attrs.get("arg_3", "True") == "True"
      and attrs.get("arg_4", "True") in ("True", "False")
      and attrs.keys() <= {"arg_1", "arg_2", "arg_3", "arg_4"}
    ):
      return {
        "candidates": math.prod(scores.shape),
        "selected_pairs": math.prod(ids.shape),
        "argument_bytes": volume(scores),
        "result_bytes": volume(values) + volume(ids),
      }
  if len(outputs) != 1:
    raise ValueError(error)
  out = outputs[0]
  if node.op == "aten.searchsorted.Tensor" and len(args) == 2:
    boundaries, queries = args
    if (
      attrs == {"out_int32": "True", "right": "True"}
      and boundaries.dtype == queries.dtype == "int64"
      and len(boundaries.shape) == 2
      and boundaries.shape[:-1] == queries.shape[:-1]
      and out.shape == queries.shape
      and out.dtype == "int32"
    ):
      return {
        "boundaries": math.prod(boundaries.shape),
        "queries": math.prod(queries.shape),
        "argument_bytes": volume(boundaries) + volume(queries),
        "result_bytes": volume(out),
      }
  if node.op == "aten.index_put_.default" and len(args) == 4:
    dest, batch, slots, values = args
    if (
      not attrs
      and len(dest.shape) == 3
      and out.shape == dest.shape
      and dest.dtype == values.dtype == out.dtype
      and batch.dtype == slots.dtype == "int64"
      and batch.shape == slots.shape == [dest.shape[0], 1]
      and values.shape in (dest.shape[2:], [*slots.shape, dest.shape[2]])
    ):
      # Each pair addresses a row. Repeated IDs need not touch distinct rows.
      elements = math.prod(slots.shape) * dest.shape[2]
      return {
        "indexed_elements": elements,
        "argument_bytes": volume(batch) + volume(slots) + volume(values),
        "result_bytes": tensor_bytes([elements], dest.dtype),
      }
  if node.op == "aten.baddbmm.default" and len(args) == 3:
    bias, q, k = args
    if len(q.shape) != 3 or len(k.shape) != 3:
      raise ValueError(error)
    batch, rows, inner = q.shape
    cols = k.shape[-1]
    size = batch * rows * cols
    try:
      scales = [read_json_unique(attrs.get(key, "1")) for key in ("alpha", "beta")]
    except ValueError as exc:
      raise ValueError(error) from exc
    if (
      attrs.keys() <= {"alpha", "beta"}
      and all(type(v) in (int, float) and v != 0 for v in scales)
      and bias.shape == [batch, 1, cols]
      and k.shape == [batch, inner, cols]
      and out.shape == [batch, rows, cols]
      and bias.dtype == q.dtype == k.dtype == out.dtype
      and node.flops == 2 * size * inner
    ):
      return {
        "recorded_matrix_flops": node.flops,
        "output_additions": size,
        "output_scales": size * sum(v != 1 for v in scales),
      }
  raise ValueError(error)


def audit(graphs: Iterable[tuple[str, GraphIR]]) -> dict:
  paths = set()
  rows: dict[tuple[str, str], dict] = {}
  counts: Counter[str] = Counter()
  modes: Counter[str] = Counter()
  other: Counter[str] = Counter()
  sdpa: Counter[str] = Counter()
  conditional = {}
  expert_bmm = {}
  scalar = recorded = 0
  for name, graph in graphs:
    path = f"{name}/{graph.model.component}/{graph.trace.mode}"
    if path in paths:
      raise ValueError(f"duplicate path {path}")
    paths.add(path)
    modes[graph.trace.mode] += 1
    nodes = [node for node in graph.nodes if node.kind == "op"]
    if len(nodes) != graph.summary.num_ops or len({n.id for n in nodes}) != len(nodes):
      raise ValueError(f"missing or duplicate nodes at {path}")
    explicit = verify.operator_work(graph)
    fused = verify.sdpa_work(graph)
    work = {r["node_id"]: r for r in explicit["rows"]}
    scalar += explicit["expanded_subtotal"]
    other.update(explicit["expanded_other"])
    sdpa.update(fused["expanded"])
    statuses = {r["node_id"]: r["status"] for r in explicit["rows"] + fused["rows"]}
    if products := _expert_bmm(graph, nodes, path):
      expert_bmm[path] = products
    links = None
    traced = expanded = 0
    for node in nodes:
      repeat = node.repeat_count
      if (
        not repeat
        or repeat < 0
        or "flops" not in node.model_fields_set
        or node.flops < 0
        or not node.outputs
        or any(d < 0 for t in node.outputs for d in t.shape)
      ):
        raise ValueError(f"incomplete observation {path}/{node.id}")
      # A recorded cost would hide the unknown branch behind "already_counted".
      if node.flops and (
        node.op == "aten.softplus.default"
        or (
          node.op == "aten.scatter_add_.default"
          and node.outputs[0].dtype.startswith(("float", "bfloat"))
        )
      ):
        raise ValueError(f"conditional work in recorded FLOPs at {path}/{node.id}")
      kind = _category(node, statuses.get(node.id))
      detail = work.get(node.id, {})
      if "softplus_bounds" in detail:
        bounds = conditional.setdefault(
          "softplus",
          {"nodes": 0, "expanded_nodes": 0, "scalar_flops": [0, 0], "exp": [0, 0], "log1p": [0, 0]},
        )
        bounds["nodes"] += 1
        bounds["expanded_nodes"] += repeat
        for metric, (low, high) in detail["softplus_bounds"]["expanded"].items():
          bounds[metric][0] += low
          bounds[metric][1] += high
      if "if_binary_attention_mask" in detail:
        scatter = conditional.setdefault("if_binary_attention_mask", Counter())
        scatter["nodes"] += 1
        scatter["expanded_nodes"] += repeat
        scatter["expanded_flops"] += detail["if_binary_attention_mask"]["expanded_flops"]
      counts[kind] += 1
      traced += node.flops
      expanded += node.flops * repeat
      row = rows.setdefault(
        (kind, node.op),
        {
          "category": kind,
          "op": node.op,
          "nodes": 0,
          "expanded_nodes": 0,
          "expanded_outputs": 0,
          "paths": Counter(),
          "namespaces": set(),
        },
      )
      row["nodes"] += 1
      row["expanded_nodes"] += repeat
      size = repeat * sum(math.prod(t.shape) for t in node.outputs)
      row["expanded_outputs"] += size
      row["paths"][path] += size
      row["namespaces"].add(node.namespace)
      if node.op in (
        "aten.topk.default",
        "aten.searchsorted.Tensor",
        "aten.index_put_.default",
        "aten.baddbmm.default",
      ):
        if links is None:
          links = _Paths(graph)
        measured = row.setdefault("expanded_work", {"flops": None})
        units = _kernel_work(node, links, path)
        if node.op != "aten.baddbmm.default":
          # These calls add no recorded matrix FLOPs. A wrong multiplicity
          # can change the logical byte count without affecting either product total.
          folding = graph.layer_folding
          owner = match_folded_layer_namespace(node.namespace)
          if folding.folded and owner:
            idx, _, token = owner
            origins = lookup_folded_origins(folding, token, idx, node.namespace)
            if (
              repeat != lookup_folded_repeat(folding, token, idx, node.namespace)
              or repeat != len(origins)
              or len(set(origins)) != repeat
              or any(not 0 <= i < folding.original_num_layers for i in origins)
              or not any(
                m.traced_layer_idx == idx and m.original_layer_indices == origins
                for m in folding.mappings
              )
            ):
              raise ValueError(f"wrong kernel repeat at {path}/{node.id}")
          elif (folding.folded or owner) and repeat != 1:
            raise ValueError(f"unbound kernel repeat at {path}/{node.id}")
          row.setdefault("calls", []).append(
            dict(path=path, id=node.id, namespace=node.namespace, repeat_count=repeat, **units)
          )
        if node.op == "aten.baddbmm.default":
          expected = units["output_additions"] + units["output_scales"]
          if kind != "counted" or detail["expanded_flops"] != repeat * expected:
            raise ValueError(f"unverified output arithmetic at {path}/{node.id}")
        for unit, amount in units.items():
          measured[unit] = measured.get(unit, 0) + repeat * amount
    for key, total in (("traced_flops", traced), ("full_flops", expanded)):
      if key not in graph.summary.model_fields_set or total != getattr(graph.summary, key):
        raise ValueError(f"inconsistent {key} at {path}")
    recorded += expanded
  for row in rows.values():
    row["namespaces"] = sorted(row["namespaces"])
  return {
    "paths": len(paths),
    "modes": modes,
    "nodes": counts,
    "recorded_flops": recorded,
    "recorded_expert_bmm": expert_bmm,
    "scalar_flops": scalar,
    "conditional": conditional,
    "other": other,
    "sdpa": sdpa,
    "operators": sorted(
      rows.values(), key=lambda r: (-r["expanded_outputs"], r["op"], r["category"])
    ),
  }


def replay(binary: Path, saved: Path, reports: list[Path]) -> Iterator[tuple[str, GraphIR]]:
  for report in reports:
    raw = report.read_bytes()
    files = sorted((saved / hashlib.sha256(raw).hexdigest()).glob("*.json"))
    if not files or subprocess.check_output([binary, "evidence", "export", *files]) != raw:
      raise ValueError(f"missing or changed export for {report.stem}")
    for file in files:
      yield report.stem, GraphIR.model_validate_json(file.read_bytes())


if __name__ == "__main__":
  from checkpoint_cohort import batch_reports
  from test_upstream import SOURCES, SPEECH_CONFIGS, T5_VARIANTS

  binary, saved, original, first, second = map(Path, sys.argv[1:])
  reports = sorted(original.rglob("*.json"))
  if len(reports) != 32 or {p.stem for p in reports} != set(SOURCES | SPEECH_CONFIGS | T5_VARIANTS):
    raise SystemExit("expected the 32 original reports")
  reports.extend(sorted(batch_reports(first, False)))
  reports.extend(sorted(batch_reports(second, True)))
  result = audit(replay(binary, saved, reports))
  result["reports"] = len(reports)
  result["evidence_sha256"] = hashlib.sha256(b"".join(p.read_bytes() for p in reports)).hexdigest()
  if result["modes"] != {"prefill": 108, "decode": 71}:
    raise SystemExit(f"unexpected P93 paths {result['modes']}")
  print(json.dumps(result, sort_keys=True))
