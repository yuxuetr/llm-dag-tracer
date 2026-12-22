"""Audit visible arithmetic in a saved GraphIR without changing its MAC counters."""

from __future__ import annotations

import math

import torch

from llm_dag_tracer.schema import OpNode, normalize_dtype, read_json_unique

ELEMENTWISE = {"aten.add.Tensor", "aten.mul.Tensor"}
REDUCTIONS = {
  "aten.sum.dim_IntList",
  "aten.sum.default",
  "aten.mean.dim",
  "aten.mean.default",
  "aten.cumsum.default",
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


def _keepdim(raw: str) -> bool:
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
    keepdim = _keepdim(attrs.pop("arg_2", "False"))
    result = operation(x, dim=axes, keepdim=keepdim, dtype=dtype)
    width = math.prod(x.size(d) for d in axes) if x.ndim else 1
  if not width:
    raise ValueError("empty reduction domain")
  return result, result.numel() * (width if mean else width - 1)


def count(node: OpNode) -> tuple[int | None, str]:
  """Return the scalar arithmetic contribution or a reason to omit it."""
  # GraphIR defaults an omitted legacy counter to zero.
  if "flops" not in node.model_fields_set or node.flops < 0:
    return None, "missing_or_invalid_counter"
  if node.flops:
    return None, "already_counted"
  if node.repeat_count is None or node.repeat_count <= 0:
    return None, "missing_or_invalid_repeat"
  if len(node.outputs) != 1 or not node.inputs:
    return None, "invalid_arity"
  attrs = node.attrs.copy()
  scalar = None
  if node.op in ELEMENTWISE:
    if len(node.inputs) > 2:
      return None, "invalid_arity"
    if node.op == "aten.add.Tensor" and attrs.pop("alpha", "1") not in ("1", "1.0"):
      return None, "unsupported_attributes"
    if len(node.inputs) == 1:
      try:
        scalar = read_json_unique(attrs.pop("arg_1", ""))
      except (ValueError, RecursionError):
        return None, "invalid_scalar"
      if type(scalar) not in (int, float):
        return None, "invalid_scalar"
  elif node.op not in REDUCTIONS:
    return None, "unsupported_operation"
  elif len(node.inputs) != 1:
    return None, "invalid_arity"
  if "attrs" not in node.model_fields_set or (node.op in ELEMENTWISE and attrs):
    return None, "unsupported_attributes"
  tensors = [*node.inputs, *node.outputs]
  if any(d < 0 for t in tensors for d in t.shape):
    return None, "dynamic_shape"
  if any(t.dtype not in _DTYPES for t in tensors):
    return None, "unsupported_dtype"
  try:
    operands = [
      torch.empty(t.shape, device="meta", dtype=getattr(torch, t.dtype)) for t in node.inputs
    ]
    if node.op in ELEMENTWISE:
      operation = torch.add if node.op == "aten.add.Tensor" else torch.mul
      result = operation(operands[0], operands[1] if scalar is None else scalar)
      value = result.numel()
    else:
      result, value = _reduction(node.op, operands[0], attrs)
  except (RuntimeError, TypeError, ValueError, OverflowError, IndexError, RecursionError):
    return None, "invalid_operands"
  if attrs:
    return None, "unsupported_attributes"
  output = node.outputs[0]
  if list(result.shape) != output.shape or normalize_dtype(result.dtype) != output.dtype:
    return None, "output_mismatch"
  if not result.is_floating_point():
    return 0, "non_floating"
  return value, "counted"
