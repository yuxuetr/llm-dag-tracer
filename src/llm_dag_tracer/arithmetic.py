"""Audit visible arithmetic in a saved GraphIR without changing its MAC counters."""

from __future__ import annotations

import math
import re

import torch

from llm_dag_tracer.schema import (
  GraphIR,
  OpNode,
  match_folded_layer_namespace,
  normalize_dtype,
  read_json_unique,
  tensor_bytes,
)

ELEMENTWISE = {"aten.add.Tensor", "aten.mul.Tensor"}
LINEAR = {"nn.Linear", "aten.linear.default"}
_LAYOUT = {
  "aten.view.default",
  "aten.reshape.default",
  "aten.transpose.int",
  "aten.permute.default",
  "aten.unsqueeze.default",
  "aten.squeeze.dim",
  "aten.squeeze.default",
  "aten.expand.default",
  "aten.select.int",
  "aten.slice.Tensor",
  "aten.flatten.using_ints",
  "aten.unflatten.int",
  "aten.split_with_sizes.default",
  "aten.contiguous.default",
}
CONV1D = {"nn.Conv1d", "aten.conv1d.default"}
BIASED = LINEAR | CONV1D | {"aten.addmm.default", "aten.baddbmm.default"}
PRODUCTS = BIASED | {
  "aten.mm.default",
  "aten.bmm.default",
  "aten.matmul.default",
  "aten.einsum.default",
  "aten.conv2d.default",
  "aten.scaled_dot_product_attention.default",
}
BINARY = {
  "aten.add.Tensor": torch.add,
  "aten.add_.Tensor": torch.Tensor.add_,
  "aten.mul.Tensor": torch.mul,
  "aten.sub.Tensor": torch.sub,
  "aten.div.Tensor": torch.div,
  "aten.div_.Tensor": torch.Tensor.div_,
  "aten.rsub.Scalar": torch.rsub,
  "aten.maximum.default": torch.maximum,
  "aten.pow.Tensor_Tensor": torch.pow,
  "aten.polar.default": torch.polar,
}
REDUCTIONS = {
  "aten.sum.dim_IntList",
  "aten.sum.default",
  "aten.mean.dim",
  "aten.mean.default",
  "aten.cumsum.default",
}
UNARY_CALLS = {
  "aten.abs.default": torch.abs,
  "aten.sign.default": torch.sign,
  "aten.neg.default": torch.neg,
  "aten.sin.default": torch.sin,
  "aten.cos.default": torch.cos,
  "aten.log.default": torch.log,
  "aten.sqrt.default": torch.sqrt,
  "aten.rsqrt.default": torch.rsqrt,
  "aten.exp.default": torch.exp,
  "aten.tanh.default": torch.tanh,
}
UNARY_AND_NORMS = {
  *UNARY_CALLS,
  "aten.avg_pool1d.default",
  "aten.max.dim",
  "aten.reciprocal.default",
  "aten.clamp_min.default",
  "aten.pow.Scalar",
  "aten.square.default",
  "aten.softplus.default",
  "aten.clamp.default",
  "aten.layer_norm.default",
  "aten.linalg_vector_norm.default",
  "aten.pow.Tensor_Scalar",
  "aten.softmax.int",
  "aten.gelu.default",
  "aten.silu.default",
  "aten.sigmoid.default",
  "aten.relu.default",
}
_DTYPES = {
  "float64",
  "float32",
  "float16",
  "bfloat16",
  "int64",
  "int32",
  "int16",
  "int8",
  "uint8",
  "bool",
}


def _axes(raw: str) -> list[int]:
  axes = read_json_unique(raw)
  if not isinstance(axes, list) or not axes or any(type(d) is not int for d in axes):
    raise ValueError("expected explicit integer axes")
  return axes


def _boolean(raw: str) -> bool:
  if raw not in ("True", "False"):
    raise ValueError("expected a boolean")
  return raw == "True"


def _dtype(raw: str | None) -> torch.dtype | None:
  if raw is None:
    return None
  if raw not in _DTYPES:
    raise ValueError("unsupported dtype")
  return getattr(torch, raw)


def _reduction(op: str, x: torch.Tensor, attrs: dict[str, str]) -> tuple[torch.Tensor, int]:
  dtype = _dtype(attrs.pop("dtype", None))
  if op == "aten.cumsum.default":
    axis = read_json_unique(attrs.pop("arg_1", ""))
    if type(axis) is not int:
      raise ValueError("expected a single axis")
    result = torch.cumsum(x, dim=axis, dtype=dtype)
    width = x.size(axis) if x.ndim else 1
    # The first element of each scan requires no addition.
    return result, x.numel() - x.numel() // width if width else 0

  mean = op in ("aten.mean.default", "aten.mean.dim")
  operation = torch.mean if mean else torch.sum
  if op.endswith(".default"):
    result = operation(x, dtype=dtype)
    width = x.numel()
  else:
    axes = _axes(attrs.pop("arg_1", ""))
    keepdim = _boolean(attrs.pop("arg_2", "False"))
    result = operation(x, dim=axes, keepdim=keepdim, dtype=dtype)
    width = math.prod(x.size(d) for d in axes) if x.ndim else 1
  if not width:
    raise ValueError("empty reduction domain")
  return result, result.numel() * (width if mean else width - 1)


def _layer_norm(
  operands: list[torch.Tensor], attrs: dict[str, str]
) -> tuple[torch.Tensor, int, dict[str, int]]:
  x, *affine = operands
  shape = _axes(attrs.pop("arg_1", ""))
  eps = read_json_unique(attrs.pop("arg_4", "1e-5"))
  if type(eps) not in (int, float) or eps < 0:
    raise ValueError("invalid epsilon")
  if any(d <= 0 for d in shape) or list(x.shape[-len(shape) :]) != shape:
    raise ValueError("invalid normalized shape")
  # Meta kernels can accept integer or mismatched affine dtypes that eager rejects.
  if affine:
    weight, bias = affine
    if weight.dtype != bias.dtype or any(list(t.shape) != shape for t in affine):
      raise ValueError("inconsistent affine parameters")
    mixed = x.dtype in (torch.float16, torch.bfloat16) and weight.dtype == torch.float32
    if weight.dtype != x.dtype and not mixed:
      raise ValueError("unsupported affine dtype")
  else:
    weight = bias = None
  cudnn = _boolean(attrs.pop("arg_5", "True"))
  result = torch.layer_norm(x, shape, weight, bias, eps, cudnn)
  groups = x.numel() // math.prod(shape)
  # Mean, center, square, variance mean and scale. Reuse the centered values.
  return result, (5 + len(affine)) * x.numel() + groups, {"rsqrt": groups}


def _nonlinear(
  op: str, x: torch.Tensor, attrs: dict[str, str]
) -> tuple[torch.Tensor, int | None, dict[str, int]]:
  n = x.numel()
  if op == "aten.avg_pool1d.default":
    (width,) = _axes(attrs.pop("arg_1", ""))
    (stride,) = _axes(attrs.pop("arg_2", f"[{width}]"))
    if width <= 0 or stride <= 0 or x.ndim not in (2, 3) or x.size(-1) < width:
      raise ValueError("invalid pooling window")
    result = torch.nn.functional.avg_pool1d(x, width, stride)
    # Each full, unpadded window uses width-1 adds and one division.
    return result, result.numel() * width, {}
  if op == "aten.reciprocal.default":
    return x.reciprocal(), n, {}
  if op == "aten.pow.Scalar":
    base = read_json_unique(attrs.pop("arg_0", ""))
    if type(base) not in (int, float):
      raise ValueError("invalid power base")
    return torch.pow(base, x), 0, {"pow": n}
  if op == "aten.softplus.default":
    beta = read_json_unique(attrs.pop("arg_1", "1"))
    threshold = read_json_unique(attrs.pop("arg_2", "20"))
    if type(beta) not in (int, float) or beta <= 0 or type(threshold) not in (int, float):
      raise ValueError("invalid Softplus parameters")
    # The graph lacks the values needed to decide which comparisons take the linear path.
    result = torch.nn.functional.softplus(x, beta=beta, threshold=threshold)
    return result, None if n else 0, {"comparisons": n}
  if op == "aten.square.default":
    return x.square(), n, {}
  if op == "aten.linalg_vector_norm.default":
    if read_json_unique(attrs.pop("arg_1", "2")) != 2:
      raise ValueError("expected L2 norm")
    axes = _axes(attrs.pop("arg_2")) if "arg_2" in attrs else None
    keepdim = _boolean(attrs.pop("arg_3", "False"))
    dtype = _dtype(attrs.pop("dtype", None))
    result = torch.linalg.vector_norm(x, dim=axes, keepdim=keepdim, dtype=dtype)
    if not n:
      raise ValueError("empty norm")
    return result, 2 * n - result.numel(), {"sqrt": result.numel()}
  if op == "aten.pow.Tensor_Scalar":
    power = read_json_unique(attrs.pop("arg_1", ""))
    if power not in (2, 3):
      raise ValueError("expected square or cube")
    return x.pow(power), n * (int(power) - 1), {}
  if op == "aten.softmax.int":
    axis = read_json_unique(attrs.pop("arg_1", ""))
    dtype = _dtype(attrs.pop("arg_2", None))
    if type(axis) is not int or (dtype is not None and not dtype.is_floating_point):
      raise ValueError("invalid softmax arguments")
    result = x.softmax(axis, dtype=dtype)
    width = x.size(axis) if x.ndim else 1
    if not width:
      raise ValueError("empty softmax axis")
    # Subtract the maximum, sum exponentials, then divide.
    reductions = n - n // width
    return result, 2 * n + reductions, {"comparisons": reductions, "exp": n}
  if op == "aten.gelu.default":
    approximation = attrs.pop("approximate", "'none'")
    if approximation == "'tanh'":
      return torch.nn.functional.gelu(x, approximate="tanh"), 8 * n, {"tanh": n}
    if approximation != "'none'":
      raise ValueError("unknown GELU approximation")
    return torch.nn.functional.gelu(x), 4 * n, {"erf": n}
  if op == "aten.silu.default":
    return torch.nn.functional.silu(x), 3 * n, {"exp": n}
  if op == "aten.sigmoid.default":
    return x.sigmoid(), 2 * n, {"exp": n}
  if op == "aten.relu.default":
    return x.relu(), 0, {"comparisons": n}
  raise ValueError("unsupported nonlinear operation")


def sdpa(node: OpNode) -> dict:
  """Compare a fused SDPA counter with a dense reference on static B,H,L,D tensors."""
  if "flops" not in node.model_fields_set or "attrs" not in node.model_fields_set:
    return {"status": "unknown", "reason": "missing_observation"}
  if not node.repeat_count or node.repeat_count < 0:
    return {"status": "unknown", "reason": "invalid_repeat"}
  if len(node.inputs) not in (3, 4) or len(node.outputs) != 1:
    return {"status": "unknown", "reason": "invalid_arity"}
  q, k, v = node.inputs[:3]
  mask = node.inputs[3] if len(node.inputs) == 4 else None
  (out,) = node.outputs
  if any(len(t.shape) != 4 for t in (q, k, v)) or any(
    d <= 0 for t in [*node.inputs, out] for d in t.shape
  ):
    return {"status": "unknown", "reason": "unsupported_shape"}
  if q.dtype not in ("float64", "float32", "float16", "bfloat16"):
    return {"status": "unknown", "reason": "unsupported_dtype"}
  b, heads, queries, width = q.shape
  batch, kv_heads, keys, key_width = k.shape
  if width != key_width or keys != v.shape[2]:
    return {"status": "mismatch", "reason": "qkv_shape"}
  if q.dtype != k.dtype or q.dtype != v.dtype:
    return {"status": "mismatch", "reason": "qkv_dtype"}
  attrs = node.attrs.copy()
  try:
    gqa = _boolean(attrs.pop("enable_gqa", "False"))
    causal = _boolean(attrs.pop("arg_5", "False"))
    dropout = read_json_unique(attrs.pop("arg_4", "0"))
    scale = read_json_unique(attrs.pop("scale")) if "scale" in attrs else None
    if type(dropout) not in (float, int) or dropout != 0 or attrs or (causal and mask):
      return {"status": "unknown", "reason": "unsupported_attributes"}
    if "scale" in node.attrs and type(scale) not in (float, int):
      return {"status": "unknown", "reason": "invalid_scale"}
    if gqa:
      if kv_heads != v.shape[1]:
        return {"status": "unknown", "reason": "asymmetric_grouped_heads"}
      if heads % kv_heads:
        return {"status": "mismatch", "reason": "grouped_heads"}
    elif heads != kv_heads and min(heads, kv_heads) != 1:
      return {"status": "mismatch", "reason": "head_broadcast"}
    if b != batch and min(b, batch) != 1:
      return {"status": "mismatch", "reason": "batch_broadcast"}
    b, heads = max(b, batch), max(heads, kv_heads)
    if mask:
      if mask.dtype not in ("bool", "float32", q.dtype):
        return {"status": "mismatch", "reason": "mask_dtype"}
      if not 2 <= len(mask.shape) <= 4:
        return {"status": "unknown", "reason": "mask_rank"}
      scores = [b, heads, queries, keys]
      if any(d not in (1, s) for d, s in zip(reversed(mask.shape), reversed(scores))):
        return {"status": "mismatch", "reason": "mask_shape"}
    tensors = [torch.empty(t.shape, device="meta", dtype=_dtype(t.dtype)) for t in node.inputs]
    result = torch.nn.functional.scaled_dot_product_attention(
      tensors[0],
      tensors[1],
      tensors[2],
      tensors[3] if mask else None,
      is_causal=causal,
      scale=scale,
      enable_gqa=gqa,
    )
  except (RuntimeError, TypeError, ValueError, OverflowError, IndexError, RecursionError):
    return {"status": "unknown", "reason": "unsupported_replay"}
  if list(result.shape) != out.shape or normalize_dtype(result.dtype) != out.dtype:
    return {"status": "mismatch", "reason": "output_mismatch"}
  groups = b * heads * queries
  n = groups * keys
  # Independently replay the output so a V-only expansion does not inflate softmax.
  matrix = 2 * (n * width + keys * result.numel())
  if matrix != node.flops:
    return {"status": "mismatch", "reason": "matrix_flops", "expected_flops": matrix}
  # Count one scale per score unless it is unity, and one add for a floating mask.
  scaled = scale != 1 if scale is not None else width != 1
  bias = mask is not None and mask.dtype != "bool"
  work = {
    "matrix_flops": matrix,
    "scalar_flops": (3 + scaled + bias) * n - groups,
    "exp": n,
    "comparisons": n - groups,
  }
  return {"status": "match", "traced": work}


def _conv1d(
  x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, attrs: dict[str, str]
) -> torch.Tensor:
  def axis(index: int, default: str) -> int:
    value = read_json_unique(attrs.pop(f"arg_{index}", default))
    if not isinstance(value, list) or len(value) != 1 or type(value[0]) is not int:
      raise ValueError("expected one explicit convolution axis")
    return value[0]

  stride, padding, dilation = axis(3, "[1]"), axis(4, "[0]"), axis(5, "[1]")
  groups = read_json_unique(attrs.pop("arg_6", "1"))
  if (
    type(groups) is not int
    or groups < 1
    or stride < 1
    or padding < 0
    or dilation < 1
    or x.ndim != 3
    or weight.ndim != 3
    or (bias is not None and bias.shape != weight.shape[:1])
    or min(*x.shape, *weight.shape) <= 0
    or x.size(1) != groups * weight.size(1)
    or weight.size(0) % groups
    or x.size(2) + 2 * padding <= dilation * (weight.size(2) - 1)
  ):
    raise ValueError("invalid Conv1d geometry")
  return torch.nn.functional.conv1d(x, weight, bias, stride, padding, dilation, groups)


def count(
  node: OpNode, *, destination: OpNode | None = None
) -> tuple[int | None, dict[str, int]] | str:
  """Return scalar FLOPs and other work by unit, or a reason to omit the node."""
  # GraphIR defaults an omitted legacy counter to zero.
  if "flops" not in node.model_fields_set or node.flops < 0:
    return "missing_or_invalid_counter"
  if node.flops and node.op not in BIASED:
    return "already_counted"
  if node.repeat_count is None or node.repeat_count <= 0:
    return "missing_or_invalid_repeat"
  if len(node.outputs) != (2 if node.op == "aten.max.dim" else 1) or not node.inputs:
    return "invalid_arity"
  attrs = node.attrs.copy()
  scalar = None
  if node.op in BINARY:
    if len(node.inputs) > 2:
      return "invalid_arity"
    if node.op == "aten.rsub.Scalar" and (len(node.inputs) != 1 or node.inputs[0].dtype == "bool"):
      return "invalid_operands"
    if (
      node.op in ("aten.maximum.default", "aten.polar.default", "aten.pow.Tensor_Tensor")
      and len(node.inputs) != 2
    ):
      return "invalid_arity"
    if node.op in ("aten.add_.Tensor", "aten.div_.Tensor"):
      target = node.inputs[0]
      if target.role != "activation" or target.weight_id is not None:
        return "state_update"
      # A view can refer to a weight or overlap itself. Only charge fresh results.
      if target.dtype.startswith(("float", "bfloat")) and (
        destination is None
        or target.source_node_id != destination.id
        or target.source_output_index != 0
        or len(destination.outputs) != (2 if destination.op == "aten.topk.default" else 1)
        or destination.outputs[0].shape != target.shape
        or destination.outputs[0].dtype != target.dtype
      ):
        return "unverified_destination"
      if node.op == "aten.div_.Tensor":
        if (
          destination is None
          or destination.op not in ("aten.topk.default", "aten.gather.default")
          or not destination.inputs
          or len(node.inputs) != 2
          or not target.dtype.startswith(("float", "bfloat"))
        ):
          return "unverified_destination"
      elif destination is not None and destination.op == "aten.mul.Tensor":
        # The RG-LRU adds its drive to a freshly allocated pointwise product.
        if len(destination.inputs) != 2 or not isinstance(count(destination), tuple):
          return "unverified_destination"
      elif target.dtype.startswith(("float", "bfloat")) and (
        destination is None
        or destination.op
        not in ("aten.matmul.default", "aten.mm.default", "aten.bmm.default", "aten.einsum.default")
        or destination.flops <= 0
        or len(destination.inputs) < 2
      ):
        return "unverified_destination"
    if node.op in ("aten.add.Tensor", "aten.add_.Tensor", "aten.sub.Tensor") and attrs.pop(
      "alpha", "1"
    ) not in (
      "1",
      "1.0",
    ):
      return "unsupported_attributes"
    # Mixed Boolean subtraction can succeed on meta but fails in eager mode.
    if node.op == "aten.sub.Tensor" and any(t.dtype == "bool" for t in node.inputs):
      return "unsupported_dtype"
    if len(node.inputs) == 1:
      try:
        scalar = read_json_unique(attrs.pop("arg_1", ""))
      except (ValueError, RecursionError):
        return "invalid_scalar"
      if type(scalar) not in (int, float):
        return "invalid_scalar"
  elif node.op in BIASED:
    if len(node.inputs) != 3:
      return "invalid_arity"
    if node.op == "nn.Linear" and attrs.pop("aten_op", None) != "aten.linear.default":
      return "unsupported_attributes"
    if node.op == "nn.Conv1d" and attrs.pop("aten_op", None) != "aten.conv1d.default":
      return "unsupported_attributes"
    if node.op not in CONV1D and node.op != "aten.baddbmm.default" and attrs:
      return "unsupported_attributes"
  elif node.op == "aten.layer_norm.default":
    if len(node.inputs) == 2:
      return "ambiguous_affine"
    if len(node.inputs) not in (1, 3):
      return "invalid_arity"
  elif len(node.inputs) != 1:
    return "invalid_arity"
  if "attrs" not in node.model_fields_set or (node.op in BINARY and attrs):
    return "unsupported_attributes"
  tensors = [*node.inputs, *node.outputs]
  if any(d < 0 for t in tensors for d in t.shape):
    return "dynamic_shape"
  complex_types = {"complex64", "complex128"}
  if any(t.dtype in complex_types for t in tensors):
    if node.op == "aten.mul.Tensor":
      if tensors[0].dtype not in complex_types or any(t.dtype != tensors[0].dtype for t in tensors):
        return "unsupported_dtype"
    elif node.op != "aten.polar.default":
      return "unsupported_dtype"
  if any(t.dtype not in _DTYPES and t.dtype not in complex_types for t in tensors):
    return "unsupported_dtype"
  # Meta accepts a Boolean accumulator that eager CPU rejects. Boolean input
  # with the default promotion to int64 remains valid.
  if node.op == "aten.cumsum.default" and attrs.get("dtype") == "bool":
    return "unsupported_dtype"
  try:
    operands = [
      torch.empty(t.shape, device="meta", dtype=getattr(torch, t.dtype)) for t in node.inputs
    ]
    other = {}
    if node.op in BINARY:
      if node.op == "aten.polar.default" and (
        operands[0].dtype not in (torch.float32, torch.float64)
        or operands[0].dtype != operands[1].dtype
      ):
        return "unsupported_dtype"
      if node.op == "aten.pow.Tensor_Tensor" and (
        not operands[0].is_floating_point() or operands[1].dtype == torch.bool
      ):
        return "unsupported_dtype"
      result = BINARY[node.op](operands[0], operands[1] if scalar is None else scalar)
      if node.attrs.get("alpha") == "1.0" and not result.is_floating_point():
        return "unsupported_attributes"
      value = result.numel()
      if node.op == "aten.polar.default":
        value, other = 2 * value, {"cos": value, "sin": value}
      elif result.is_complex():
        # (a+bi)(c+di) uses four real products and two sums. A real scale uses two products.
        value *= 2 if scalar is not None else 6
      elif node.op == "aten.maximum.default":
        value, other = 0, {"comparisons": value}
      elif node.op == "aten.pow.Tensor_Tensor":
        value, other = 0, {"pow": value}
    elif node.op == "aten.max.dim":
      x = operands[0]
      axis = read_json_unique(attrs.pop("arg_1", ""))
      keep = _boolean(attrs.pop("arg_2", "False"))
      if type(axis) is not int or not x.ndim or not x.size(axis):
        return "invalid_operands"
      result, indices = x.max(axis, keepdim=keep)
      if node.outputs[1].dtype != "int64" or node.outputs[1].shape != list(indices.shape):
        return "output_mismatch"
      value, other = 0, {"comparisons": x.numel() - result.numel()}
    elif node.op in REDUCTIONS:
      result, value = _reduction(node.op, operands[0], attrs)
    elif node.op in ("aten.clamp.default", "aten.clamp_min.default"):
      x = operands[0]
      low = read_json_unique(attrs.pop("arg_1", ""))
      one_bound = node.op == "aten.clamp_min.default"
      if x.dtype == torch.bool:
        return "unsupported_dtype"
      floating = x.is_floating_point()
      bounds = torch.finfo(x.dtype) if floating else torch.iinfo(x.dtype)
      upper = None if one_bound else attrs.pop("arg_2", "")
      # The exporter spells a disabled upper limit as a string, not a JSON number.
      if floating and upper == "inf":
        high = math.inf
      else:
        high = low if upper is None else read_json_unique(upper)
      if (
        any(type(v) is not int and not (floating and type(v) is float) for v in (low, high))
        or not bounds.min <= low <= bounds.max
        or high < low
        or (high != math.inf and high > bounds.max)
      ):
        return "invalid_operands"
      result = x.clamp_min(low) if one_bound else x.clamp(low, high)
      value, other = 0, {"comparisons": x.numel() * (1 if one_bound else 2)}
    elif node.op in UNARY_CALLS:
      # Explicit sign changes have their own unit. Integer negation stays integral.
      if node.op == "aten.neg.default" and operands[0].dtype == torch.bool:
        return "unsupported_dtype"
      result = UNARY_CALLS[node.op](operands[0])
      value, other = 0, {node.op.split(".")[1]: result.numel()}
    elif not operands[0].is_floating_point():
      return "unsupported_dtype"
    elif node.op == "aten.baddbmm.default":
      bias, left, right = operands
      alpha, beta = (read_json_unique(attrs.pop(key, "1")) for key in ("alpha", "beta"))
      if any(type(s) not in (int, float) or not s or not math.isfinite(s) for s in (alpha, beta)):
        return "unsupported_attributes"
      if (
        left.ndim != 3
        or right.ndim != 3
        or left.dtype != right.dtype
        or bias.dtype != left.dtype
        or right.shape[:2] != (left.size(0), left.size(2))
        or bias.shape != (left.size(0), 1, right.size(2))
      ):
        return "invalid_operands"
      result = torch.baddbmm(bias, left, right, alpha=alpha, beta=beta)
      if not node.flops or node.flops != 2 * left.size(2) * result.numel():
        return "matrix_flops"
      # Count one addition and nonidentity scalings per output, excluding the recorded BMM.
      value = result.numel() * (1 + (alpha != 1) + (beta != 1))
    elif node.op == "aten.addmm.default":
      bias, left, right = operands
      if (
        left.ndim != 2
        or right.ndim != 2
        or left.size(1) != right.size(0)
        or bias.shape != right.shape[1:]
        or left.dtype != right.dtype
        or bias.dtype != left.dtype
      ):
        return "invalid_operands"
      result = torch.addmm(bias, left, right)
      value = result.numel()
      if not node.flops or node.flops != 2 * left.size(1) * value:
        return "matrix_flops"
    elif node.op in BIASED:
      x, weight, bias = operands
      if x.dtype != weight.dtype or x.dtype != bias.dtype:
        return "unsupported_dtype"
      if node.op in CONV1D:
        result = _conv1d(x, weight, bias, attrs)
      elif (
        not x.ndim
        or weight.ndim != 2
        or bias.shape != weight.shape[:1]
        or x.shape[-1] != weight.shape[1]
      ):
        return "invalid_operands"
      else:
        result = torch.nn.functional.linear(x, weight, bias)
      value = result.numel()
      # Accept only a positive matrix-only counter. A fused total could include the bias.
      if not node.flops or node.flops != 2 * math.prod(weight.shape[1:]) * value:
        return "matrix_flops"
    elif node.op == "aten.layer_norm.default":
      result, value, other = _layer_norm(operands, attrs)
    else:
      result, value, other = _nonlinear(node.op, operands[0], attrs)
  except (RuntimeError, TypeError, ValueError, OverflowError, IndexError, RecursionError):
    return "invalid_operands"
  if attrs:
    return "unsupported_attributes"
  output = node.outputs[0]
  if list(result.shape) != output.shape or normalize_dtype(result.dtype) != output.dtype:
    return "output_mismatch"
  if not result.is_floating_point() and not result.is_complex():
    return "non_floating"
  return value, other


def _matrix_work(node: OpNode) -> int | None:
  if len(node.inputs) != 2 or len(node.outputs) != 1:
    return None
  a, b = node.inputs
  (out,) = node.outputs
  if (
    not a.shape
    or not out.shape
    or a.dtype not in ("float16", "bfloat16", "float32", "float64")
    or a.dtype != b.dtype
    or a.dtype != out.dtype
    or a.shape[:-1] != out.shape[:-1]
  ):
    return None
  k, n = a.shape[-1], out.shape[-1]
  if node.op in LINEAR:
    expected = [n, k]
  else:
    ranks = {"aten.mm.default": 2, "aten.bmm.default": 3, "aten.matmul.default": len(a.shape)}
    if len(a.shape) < 2 or ranks.get(node.op) != len(a.shape):
      return None
    expected = [*a.shape[:-2], k, n]
  if b.shape != expected:
    return None
  return 2 * k * math.prod(out.shape) or None


def graph_coverage(graph: GraphIR) -> str:
  """Independently apply the v1 complete-coverage contract to explicit node counters."""
  summary = graph.summary
  if not summary.num_ops or "traced_flops" not in summary.model_fields_set:
    return "unknown"
  if "full_flops" not in summary.model_fields_set:
    return "partial"
  if any(d < 0 for t in graph.inputs + graph.outputs for d in t.shape):
    return "partial"
  count = traced = expanded = 0
  for node in graph.nodes:
    if any(d < 0 for t in node.inputs + node.outputs for d in t.shape):
      return "partial"
    if node.kind != "op":
      continue
    expected = 0 if node.op in _LAYOUT else _matrix_work(node)
    if (
      not node.inputs
      or not node.outputs
      or "flops" not in node.model_fields_set
      or expected is None
      or expected != node.flops
      or node.repeat_count is None
      or node.repeat_count <= 0
    ):
      return "partial"
    count += 1
    traced += expected
    expanded += expected * node.repeat_count
  if (count, traced, expanded) != (
    summary.num_ops,
    summary.traced_flops,
    summary.full_flops,
  ) or expanded >= 2**64:
    return "partial"
  return "complete"


def _recorded_product(node: OpNode) -> int | None:
  """Recount supported MACs even when non-matrix work leaves coverage partial."""
  if node.op == "aten.conv2d.default":
    # The SAM patch stem and neck use ordinary 2D kernels. Bias is separate from MACs.
    if (
      node.attrs.keys() - {"arg_3", "arg_4"}
      or len(node.inputs) not in (2, 3)
      or len(node.outputs) != 1
    ):
      return None
    image, kernel, *bias = node.inputs
    stride = read_json_unique(node.attrs.get("arg_3", "[1, 1]"))
    padding = read_json_unique(node.attrs.get("arg_4", "[0, 0]"))
    if (
      len(image.shape) != 4
      or len(kernel.shape) != 4
      or min(*image.shape, *kernel.shape) < 1
      or image.shape[1] != kernel.shape[1]
      or (bias and bias[0].shape != kernel.shape[:1])
      or any(
        not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair)
        for pair in (stride, padding)
      )
      or min(stride) < 1
      or min(padding) < 0
    ):
      raise ValueError(f"invalid Conv2d geometry at {node.id}")
    spatial = [
      (size + 2 * pad - width) // step + 1
      for size, width, pad, step in zip(
        image.shape[2:], kernel.shape[2:], padding, stride, strict=True
      )
    ]
    shape = [image.shape[0], kernel.shape[0], *spatial]
    if min(spatial) < 1 or shape != node.outputs[0].shape:
      raise ValueError(f"inconsistent Conv2d output at {node.id}")
    return 2 * math.prod(shape) * math.prod(kernel.shape[1:])
  if node.op == "aten.scaled_dot_product_attention.default":
    result = sdpa(node)
    if result["status"] == "mismatch":
      raise ValueError(f"inconsistent flops at {node.id}")
    return result.get("traced", {}).get("matrix_flops")
  if node.op in BIASED and len(node.inputs) == 3:
    # count validates the product before returning separate bias work.
    if not isinstance(count(node), tuple):
      raise ValueError(f"inconsistent biased flops at {node.id}")
    return node.flops
  if node.op not in CONV1D | {"aten.matmul.default", "aten.einsum.default"}:
    return _matrix_work(node)
  if len(node.inputs) != 2 or len(node.outputs) != 1:
    return None
  a, b = node.inputs
  (out,) = node.outputs
  if node.op == "aten.einsum.default":
    # Two operands, exactly one common contracted axis and no diagonal or broadcast.
    equation = node.attrs.get("arg_0", "")
    batch = []
    if equation in ("'...qhd,...khd->...hqk'", "'...hqk,...khd->...qhd'"):
      # LongT5 groups attention by batch and block. Never infer broadcast work.
      if a.shape[:-3] != b.shape[:-3]:
        return None
      batch = a.shape[:-3]
      equation = equation.replace("...", "")
    match = re.fullmatch(r"'([a-z]+),([a-z]+)->([a-z]+)'", equation)
    if not match:
      return None
    left, right, target = match.groups()
    axes = {}
    for labels, t in ((left, a), (right, b)):
      dims = t.shape[len(batch) :]
      if len(labels) != len(dims) or len(set(labels)) != len(labels):
        return None
      for name, size in zip(labels, dims, strict=True):
        if axes.setdefault(name, size) != size:
          return None
    reduced = axes.keys() - set(target)
    if len(reduced) != 1 or not reduced <= set(left) & set(right):
      return None
    if len(set(target)) != len(target) or batch + [axes.get(k) for k in target] != out.shape:
      raise ValueError(f"inconsistent einsum flops at {node.id}")
    return 2 * math.prod(batch) * math.prod(axes.values())
  if node.op in CONV1D:
    result = _conv1d(
      torch.empty(a.shape, device="meta"),
      torch.empty(b.shape, device="meta"),
      None,
      node.attrs.copy(),
    )
    width = math.prod(b.shape[1:])
    shape = result.shape
  elif len(a.shape) >= 2 and len(b.shape) >= 2 and a.shape[-1] == b.shape[-2]:
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    shape = (*batch, a.shape[-2], b.shape[-1])
    width = a.shape[-1]
  else:
    return None
  if list(shape) != out.shape:
    raise ValueError(f"inconsistent product flops at {node.id}")
  return 2 * math.prod(shape) * width


def graph_totals(graph: GraphIR) -> dict[str, int | None]:
  """Reconcile measured operator subtotals. Unknown work stays outside the sum."""
  ids = [n.id for n in graph.nodes if n.kind == "op"]
  if len(ids) != graph.summary.num_ops or len(set(ids)) != len(ids):
    raise ValueError("missing or duplicate graph operators")
  repeats = {
    g.traced_layer_idx: len(g.original_layer_indices) for g in graph.layer_folding.mappings
  }
  totals = {
    f"{scope}_{metric}": 0
    for metric in ("flops", "activation_bytes")
    for scope in ("traced", "full")
  }
  missing = set()
  for node in graph.nodes:
    if node.kind != "op":
      continue
    layer = match_folded_layer_namespace(node.namespace)
    repeat = repeats.get(layer[0]) if layer and graph.layer_folding.folded else 1
    if not repeat or node.repeat_count is not None and node.repeat_count != repeat:
      raise ValueError(f"inconsistent repeat_count at {node.id}")
    static = all(d >= 0 for t in node.inputs + node.outputs for d in t.shape)
    size = work = None
    if static:
      if all(t.dtype in _DTYPES or t.dtype == "complex64" for t in node.outputs):
        size = sum(tensor_bytes(t.shape, t.dtype) for t in node.outputs)
      if "flops" in node.model_fields_set:
        try:
          work = _recorded_product(node)
        except (RuntimeError, IndexError, OverflowError) as error:
          raise ValueError(f"invalid product flops at {node.id}") from error
        # A zero on an unresolved product cannot establish the MAC subtotal.
        if work is None and node.flops == 0 and node.op not in PRODUCTS:
          work = 0
    for metric, amount in (("flops", work), ("activation_bytes", size)):
      if amount is None or metric not in node.model_fields_set:
        missing.update(("traced_" + metric, "full_" + metric))
        continue
      if amount != getattr(node, metric):
        raise ValueError(f"inconsistent {metric} at {node.id}")
      totals["traced_" + metric] += amount
      if node.repeat_count is None:
        missing.add("full_" + metric)
      totals["full_" + metric] += amount * repeat
  result = {}
  for key, value in totals.items():
    if key in missing or key not in graph.summary.model_fields_set:
      result[key] = None
    elif value != getattr(graph.summary, key) or value >= 2**64:
      raise ValueError(f"inconsistent graph summary {key}")
    else:
      result[key] = value
  return result
