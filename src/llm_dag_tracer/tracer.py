"""Symbolic FX graph tracer and exact per-operator shape/dtype extractor."""

from __future__ import annotations

import collections
import operator
import re
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import transformers
from huggingface_hub.errors import HfHubHTTPError
from torch import fx, nn
from transformers import PretrainedConfig

from llm_dag_tracer.meta_loader import (
  PreparedModel,
  compute_buffer_stats,
  compute_param_stats,
  list_traceable_components,
  load_config,
  prepare_meta_model,
)
from llm_dag_tracer.repo_probe import (
  RepoProbeResult,
  annotate_lora_on_ir,
  enrich_graph_ir,
  format_unsupported_repo_error,
  load_adapter_info,
  materialize_modelscope_config_dir,
  parse_modelscope_source,
  probe_repository,
  read_repo_json,
  read_sentence_pooling,
  repo_session_scope,
)
from llm_dag_tracer.schema import (
  AdapterInfo,
  Edge,
  ExportStrategy,
  Granularity,
  GraphIR,
  GraphSummary,
  KvCacheKind,
  KvCacheSummary,
  LayerFoldingInfo,
  ModelMetadata,
  OpNode,
  ParamBreakdown,
  RepoEnrichment,
  TensorRole,
  TensorSpec,
  TraceConfig,
  TraceMode,
  WeightKind,
  WeightSpec,
  lookup_folded_repeat,
  match_folded_layer_namespace,
  normalize_dtype,
  tensor_bytes,
  tensor_numel,
)

_LEAF_COLLAPSE_CLASSES: frozenset[str] = frozenset(
  {
    "Linear",
    "Embedding",
    "Conv1d",
    "Conv2d",
    "Conv3d",
    "ConvTranspose1d",
    "ConvTranspose2d",
    "ConvTranspose3d",
    "ParametrizedConv1d",
    "ParametrizedConvTranspose1d",
  }
)

_NORMALIZED_LEAF_OP_NAMES: dict[str, str] = {
  "ParametrizedConv1d": "Conv1d",
  "ParametrizedConvTranspose1d": "ConvTranspose1d",
}

_PASSTHROUGH_OPS: frozenset[str] = frozenset(
  {
    "aten.detach.default",
    "aten.alias.default",
    "aten.lift_fresh_copy.default",
    "aten.clone.default",
  }
)

_STACK_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+), in ([^\n]+)')
_SKIP_FRAME_MARKERS = (
  "torch/_dynamo",
  "torch/fx",
  "torch/export",
  "torch/_functorch",
  "torch/utils/_pytree",
  "torch/nn/modules/",
  "llm_dag_tracer/meta_loader.py",
)

_MAX_ATTR_LEN = 120


def _expand_einsum_subscripts(spec: str, rank: int) -> list[str] | None:
  """Expands an einsum subscript term (handling optional `...`) into per-axis tokens."""
  spec = spec.replace(" ", "")
  if "..." in spec:
    if spec.count("...") > 1:
      return None
    left, right = spec.split("...", 1)
    if not (left.isascii() and right.isascii()):
      return None
    if not all(c.isalpha() for c in left + right):
      return None
    n_ell = rank - len(left) - len(right)
    if n_ell < 0:
      return None
    return [*left, *(f"*{i}" for i in range(n_ell)), *right]
  if len(spec) != rank or not spec.isascii() or not all(c.isalpha() for c in spec):
    return None
  return list(spec)


def _estimate_einsum_flops(
  equation: str | None,
  inputs: list[TensorSpec],
  out_shape: list[int],
) -> int:
  """Computes exact 2 * MACs for standard 2-operand `aten.einsum` tensor contractions."""
  if not equation or len(inputs) != 2:
    return 0
  cleaned = equation.replace(" ", "")
  if "->" in cleaned:
    if cleaned.count("->") > 1:
      return 0
    lhs_str, rhs_str = cleaned.split("->", 1)
    explicit_rhs = True
  else:
    lhs_str, rhs_str = cleaned, ""
    explicit_rhs = False

  lhs_terms = lhs_str.split(",")
  if len(lhs_terms) != 2:
    return 0
  shape_a, shape_b = inputs[0].shape, inputs[1].shape
  if any(d <= 0 for d in (*shape_a, *shape_b, *out_shape)):
    return 0

  axes_a = _expand_einsum_subscripts(lhs_terms[0], len(shape_a))
  axes_b = _expand_einsum_subscripts(lhs_terms[1], len(shape_b))
  if axes_a is None or axes_b is None:
    return 0
  # Right-align ellipsis axes so broadcast ranks match cleanly.
  ell_a = sum(1 for ax in axes_a if ax.startswith("*"))
  ell_b = sum(1 for ax in axes_b if ax.startswith("*"))
  max_ell = max(ell_a, ell_b)
  if ell_a < max_ell:
    shift = max_ell - ell_a
    axes_a = [f"*{int(ax[1:]) + shift}" if ax.startswith("*") else ax for ax in axes_a]
  if ell_b < max_ell:
    shift = max_ell - ell_b
    axes_b = [f"*{int(ax[1:]) + shift}" if ax.startswith("*") else ax for ax in axes_b]

  # Bail out on intra-operand diagonal/trace repeated subscripts.
  if len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b):
    return 0

  if explicit_rhs:
    axes_out = _expand_einsum_subscripts(rhs_str, len(out_shape))
    if axes_out is None or len(set(axes_out)) != len(axes_out):
      return 0
    ell_out = sum(1 for ax in axes_out if ax.startswith("*"))
    if ell_out < max_ell:
      shift = max_ell - ell_out
      axes_out = [f"*{int(ax[1:]) + shift}" if ax.startswith("*") else ax for ax in axes_out]
  else:
    counts = collections.Counter([*axes_a, *axes_b])
    ell_axes = [f"*{i}" for i in range(max_ell)]
    letter_axes = sorted(ax for ax, c in counts.items() if not ax.startswith("*") and c == 1)
    axes_out = [*ell_axes, *letter_axes]
    if len(axes_out) != len(out_shape):
      return 0

  dims: dict[str, int] = {}
  for ax, dim in (*zip(axes_a, shape_a, strict=True), *zip(axes_b, shape_b, strict=True)):
    prev = dims.get(ax)
    if prev is None:
      dims[ax] = dim
    elif prev != dim:
      if prev == 1:
        dims[ax] = dim
      elif dim != 1:
        return 0

  set_a, set_b, set_out = set(axes_a), set(axes_b), set(axes_out)
  if not set_out.issubset(set_a | set_b):
    return 0
  contract = (set_a & set_b) - set_out
  if not contract:
    return 0

  # Single-operand axes missing from output are reduced prior to contraction (0 MACs).
  active = set_out | contract
  macs = 1
  for ax in active:
    macs *= dims[ax]
  return 2 * macs


def _estimate_op_flops(
  op: str,
  inputs: list[TensorSpec],
  outputs: list[TensorSpec],
  *,
  einsum_equation: str | None = None,
) -> int:
  """Computes exact static FLOPs (2 * MACs) from tensor shapes for core compute ops."""
  if not outputs or not inputs:
    return 0
  out_shape = outputs[0].shape
  out_numel = tensor_numel(out_shape)
  if out_numel <= 0:
    return 0

  if op == "nn.Linear" or op.startswith("aten.linear."):
    # Prefer the 2D weight matrix [N, K] to handle any bias/activation ordering.
    weight_2d = next(
      (inp for inp in inputs if inp.role == "weight" and len(inp.shape) == 2),
      None,
    )
    if weight_2d is not None and weight_2d.shape[1] > 0:
      return 2 * out_numel * weight_2d.shape[1]
    act = next((inp for inp in inputs if inp.role == "activation" and inp.shape), None)
    if act is not None and act.shape[-1] > 0:
      return 2 * out_numel * act.shape[-1]
    return 0

  if op.startswith("aten.addmm."):
    if len(inputs) >= 3 and len(inputs[1].shape) == 2 and inputs[1].shape[1] > 0:
      return 2 * out_numel * inputs[1].shape[1]
    return 0

  if op.startswith("aten.baddbmm."):
    if (
      len(inputs) >= 3
      and len(inputs[1].shape) == 3
      and len(inputs[2].shape) == 3
      and inputs[1].shape[2] > 0
    ):
      return 2 * out_numel * inputs[1].shape[2]
    return 0

  if op.startswith("aten.einsum."):
    return _estimate_einsum_flops(einsum_equation, inputs, out_shape)

  if op.startswith(("aten.mm.", "aten.bmm.")):
    if len(inputs) >= 2 and inputs[0].shape and inputs[0].shape[-1] > 0:
      return 2 * out_numel * inputs[0].shape[-1]
    return 0

  if op.startswith("aten.matmul."):
    if len(inputs) >= 2 and inputs[0].shape and inputs[1].shape:
      a_shape = inputs[0].shape
      b_shape = inputs[1].shape
      if len(a_shape) >= 2 and len(b_shape) >= 2 and a_shape[-1] > 0:
        return 2 * out_numel * a_shape[-1]
      if len(a_shape) == 1 and len(b_shape) == 1 and a_shape[0] > 0:
        return 2 * a_shape[0]
      if len(a_shape) == 1 and len(b_shape) >= 2 and a_shape[0] > 0:
        return 2 * out_numel * a_shape[0]
      if len(b_shape) == 1 and a_shape[-1] > 0:
        return 2 * tensor_numel(a_shape)
    return 0

  if op == "aten.lstm.input":
    # Each 2D matrix (weight_ih, weight_hh, optional weight_hr projection) multiplies once per step.
    x_shape = inputs[0].shape
    if len(x_shape) < 2:
      return 0
    steps = tensor_numel(x_shape[:-1])
    if steps <= 0:
      return 0
    weight_2d = [inp for inp in inputs[1:] if inp.role == "weight" and len(inp.shape) == 2]
    if not weight_2d and len(inputs) > 3:
      weight_2d = [inp for inp in inputs[3:] if len(inp.shape) == 2]
    total_weight_elems = 0
    for w in weight_2d:
      w_numel = tensor_numel(w.shape)
      if w_numel <= 0:
        return 0
      total_weight_elems += w_numel
    return 2 * steps * total_weight_elems

  if "scaled_dot_product_attention" in op or "scaled_dot_product_flash_attention" in op:
    if (
      len(inputs) >= 3
      and len(inputs[0].shape) >= 3
      and len(inputs[1].shape) >= 3
      and len(inputs[2].shape) >= 3
    ):
      q_shape = inputs[0].shape
      k_shape = inputs[1].shape
      v_shape = inputs[2].shape
      if min(*q_shape, *k_shape, *v_shape) <= 0:
        return 0
      # QK can broadcast before softmax. V can expand the second product alone.
      try:
        batch = torch.broadcast_shapes(q_shape[:-3], k_shape[:-3])
      except RuntimeError:
        return 0
      heads = max(q_shape[-3], k_shape[-3])
      rows = tensor_numel(list(batch)) * heads * q_shape[-2]
      return 2 * k_shape[-2] * (rows * q_shape[-1] + out_numel)
    return 0

  if op in (
    "nn.ConvTranspose1d",
    "nn.ConvTranspose2d",
    "nn.ConvTranspose3d",
  ) or op.startswith(
    (
      "aten.conv_transpose1d.",
      "aten.conv_transpose2d.",
      "aten.conv_transpose3d.",
    )
  ):
    weight_nd = next(
      (inp for inp in inputs if inp.role == "weight" and len(inp.shape) >= 3),
      None,
    )
    if weight_nd is None and len(inputs) >= 2 and len(inputs[1].shape) >= 3:
      weight_nd = inputs[1]
    act_in = next(
      (inp for inp in inputs if inp is not weight_nd and len(inp.shape) >= 3),
      None,
    )
    if weight_nd is not None and act_in is not None:
      in_numel = tensor_numel(act_in.shape)
      macs_per_in = tensor_numel(weight_nd.shape[1:])
      if in_numel > 0 and macs_per_in > 0:
        return 2 * in_numel * macs_per_in
    return 0

  if op in ("nn.Conv1d", "nn.Conv2d", "nn.Conv3d") or op.startswith(
    (
      "aten.conv1d.",
      "aten.conv2d.",
      "aten.conv3d.",
      "aten.convolution.",
    )
  ):
    weight_nd = next(
      (inp for inp in inputs if inp.role == "weight" and len(inp.shape) >= 3),
      None,
    )
    if weight_nd is None and len(inputs) >= 2 and len(inputs[1].shape) >= 3:
      weight_nd = inputs[1]
    if weight_nd is not None:
      macs_per_out = tensor_numel(weight_nd.shape[1:])
      if macs_per_out > 0:
        return 2 * out_numel * macs_per_out
    return 0

  return 0


def _node_layer_scale(namespace: str, folding: LayerFoldingInfo) -> int:
  if not namespace or not folding.folded:
    return 1
  matched = match_folded_layer_namespace(namespace)
  if matched is not None:
    return lookup_folded_repeat(folding, matched[2], matched[0], namespace=namespace)
  return 1


def _strip_wrapper_prefix(path: str) -> str:
  if path == "m":
    return ""
  if path.startswith("m."):
    return path[2:]
  return path


def _op_name(target: Any) -> str:
  if target is operator.getitem:
    return "operator.getitem"
  text = str(target)
  if text.startswith("aten."):
    return text
  if hasattr(target, "__module__") and hasattr(target, "__name__"):
    mod = target.__module__
    name = target.__name__
    if mod == "builtins":
      return name
    return f"{mod}.{name}"
  return text


def _short_op_label(op: str) -> str:
  if op.startswith("aten."):
    parts = op.split(".")
    if len(parts) >= 2:
      return parts[1]
  return op.rsplit(".", 1)[-1]


def _extract_tensor_vals(val: Any) -> tuple[list[tuple[list[int], str]], dict[int, int]]:
  """Extracts tensor (shape, dtype) list and original tuple_idx -> port_idx map."""
  if isinstance(val, torch.Tensor):
    shape = [int(d) if isinstance(d, int) else -1 for d in val.shape]
    return [(shape, normalize_dtype(val.dtype))], {0: 0}

  if isinstance(val, (tuple, list)):
    tensors: list[tuple[list[int], str]] = []
    idx_map: dict[int, int] = {}
    for orig_idx, item in enumerate(val):
      if isinstance(item, torch.Tensor):
        shape = [int(d) if isinstance(d, int) else -1 for d in item.shape]
        idx_map[orig_idx] = len(tensors)
        tensors.append((shape, normalize_dtype(item.dtype)))
    return tensors, idx_map

  return [], {}


def _extract_module_info(node: fx.Node) -> tuple[str, str | None]:
  """Returns (stripped_module_fqn, module_class_name) from nn_module_stack."""
  stack = node.meta.get("nn_module_stack")
  if not isinstance(stack, dict) or not stack:
    return "", None
  entries = list(stack.values())
  for raw_path, raw_cls in reversed(entries):
    fqn = _strip_wrapper_prefix(str(raw_path))
    cls_name = str(raw_cls).rsplit(".", 1)[-1]
    if fqn:
      return fqn, cls_name
  return "", None


def _fqn_to_namespace(fqn: str) -> str:
  """Converts PyTorch dotted module FQN into a Model Explorer slash namespace.

  Merges numeric ModuleList indices with their parent (`layers.0`) for concise
  hierarchy readability.
  """
  if not fqn:
    return ""
  parts = fqn.split(".")
  merged: list[str] = []
  for part in parts:
    if part.isdigit() and merged:
      merged[-1] = f"{merged[-1]}.{part}"
    else:
      merged.append(part)
  return "/".join(merged)


def _split_parent_and_leaf(fqn: str) -> tuple[str, str]:
  """Splits 'model.layers.0.self_attn.q_proj' into ('model/layers.0/self_attn', 'q_proj')."""
  ns = _fqn_to_namespace(fqn)
  if "/" not in ns:
    return "", ns
  parent, leaf = ns.rsplit("/", 1)
  return parent, leaf


def _extract_source_location(node: fx.Node) -> tuple[str, int]:
  """Returns (short_file_path, line_number) for the innermost relevant frame."""
  trace_text = node.meta.get("stack_trace")
  if not isinstance(trace_text, str) or not trace_text:
    return "", 0
  matches = _STACK_FRAME_RE.findall(trace_text)
  for file_path, line_str, _func in reversed(matches):
    normalized = file_path.replace("\\", "/")
    if any(marker in normalized for marker in _SKIP_FRAME_MARKERS):
      continue
    short = _shorten_source_path(normalized)
    return short, int(line_str)
  if matches:
    file_path, line_str, _func = matches[-1]
    return _shorten_source_path(file_path.replace("\\", "/")), int(line_str)
  return "", 0


def _shorten_source_path(path: str) -> str:
  for marker in ("transformers/", "torch/nn/", "site-packages/"):
    pos = path.find(marker)
    if pos != -1:
      if marker == "site-packages/":
        return path[pos + len(marker) :]
      return path[pos:]
  return Path(path).name


def _format_attr_value(val: Any) -> str:
  if isinstance(val, torch.dtype):
    return normalize_dtype(val)
  if isinstance(val, torch.device):
    return str(val)
  text = repr(val)
  if len(text) > _MAX_ATTR_LEN:
    return text[: _MAX_ATTR_LEN - 3] + "..."
  return text


def _collect_fx_node_args(obj: Any, out: list[fx.Node]) -> None:
  if isinstance(obj, fx.Node):
    out.append(obj)
  elif isinstance(obj, (list, tuple)):
    for item in obj:
      _collect_fx_node_args(item, out)
  elif isinstance(obj, dict):
    for item in obj.values():
      _collect_fx_node_args(item, out)


def _extract_non_node_attrs(node: fx.Node) -> dict[str, str]:
  attrs: dict[str, str] = {}
  non_node_pos = [
    (i, arg) for i, arg in enumerate(node.args) if not _contains_fx_node(arg) and arg is not None
  ]
  for i, arg in non_node_pos:
    attrs[f"arg_{i}"] = _format_attr_value(arg)
  for key, val in node.kwargs.items():
    if not _contains_fx_node(val) and val is not None:
      attrs[str(key)] = _format_attr_value(val)
  return attrs


def _contains_fx_node(obj: Any) -> bool:
  if isinstance(obj, fx.Node):
    return True
  if isinstance(obj, (list, tuple)):
    return any(_contains_fx_node(item) for item in obj)
  if isinstance(obj, dict):
    return any(_contains_fx_node(item) for item in obj.values())
  return False


def _export_program(
  prepared: PreparedModel,
) -> tuple[torch.export.ExportedProgram, ExportStrategy, list[str]]:
  """Runs torch.export with automatic fallback to draft_export."""
  warnings = list(prepared.warnings)
  try:
    ep = torch.export.export(
      prepared.wrapper,
      prepared.example_inputs,
      strict=False,
    )
    return ep, "export_non_strict", warnings
  # torch.export raises diverse Dynamo/Guard/UserError/RuntimeError exceptions
  # on data-dependent control flow; fall back to draft_export before failing.
  except Exception as err:  # noqa: BLE001
    warnings.append(
      f"torch.export(strict=False) failed ({type(err).__name__}: {err}); "
      "falling back to torch.export.draft_export."
    )

  if not hasattr(torch.export, "draft_export"):
    raise RuntimeError(
      f"torch.export failed and torch.export.draft_export is unavailable: {warnings[-1]}"
    )

  ep = torch.export.draft_export(
    prepared.wrapper,
    prepared.example_inputs,
  )
  return ep, "draft_export", warnings


def _find_collapsible_leaf_groups(
  graph: fx.Graph,
  granularity: Granularity,
) -> tuple[dict[fx.Node, list[fx.Node]], set[fx.Node]]:
  """Identifies leaf module op groups (Linear/Embedding/Conv) eligible for collapse.

  Returns:
    exit_to_group: maps each leaf module's exit FX node to its ordered member FX nodes.
    internal_nodes: FX nodes absorbed into a multi-op leaf group's exit node.
  """
  if granularity != "module":
    return {}, set()

  by_leaf_fqn: dict[str, list[fx.Node]] = collections.defaultdict(list)
  for node in graph.nodes:
    if node.op != "call_function":
      continue
    if node.target is operator.getitem:
      continue
    if _op_name(node.target) in _PASSTHROUGH_OPS:
      continue
    tensors, _ = _extract_tensor_vals(node.meta.get("val"))
    if not tensors:
      continue
    fqn, cls_name = _extract_module_info(node)
    if fqn and cls_name in _LEAF_COLLAPSE_CLASSES:
      by_leaf_fqn[fqn].append(node)

  exit_to_group: dict[fx.Node, list[fx.Node]] = {}
  internal_nodes: set[fx.Node] = set()
  for member_nodes in by_leaf_fqn.values():
    if len(member_nodes) == 1:
      exit_to_group[member_nodes[0]] = member_nodes
      continue
    member_set = set(member_nodes)
    exits = [n for n in member_nodes if any(u not in member_set for u in n.users)]
    # Only collapse multi-op leaf when it has a single clean exit node.
    if len(exits) == 1:
      exit_node = exits[0]
      exit_to_group[exit_node] = member_nodes
      for n in member_nodes:
        if n is not exit_node:
          internal_nodes.add(n)

  return exit_to_group, internal_nodes


_GRAD_MODE_HOP = "torch.ops.higher_order.wrap_with_set_grad_enabled"


def _inline_grad_mode_subgraphs(
  graph_module: fx.GraphModule,
  *,
  _depth: int = 0,
) -> None:
  """Inlines pure-inference `wrap_with_set_grad_enabled` subgraphs into `graph_module`.

  During `torch.export(strict=False)`, blocks wrapped in `torch.no_grad()` or
  `torch.enable_grad()` (e.g. DeepSeek-V3.2 Lightning Indexer, Reformer reversible
  blocks, HRM reasoning loops) are emitted as opaque higher-order calls referencing
  `submod_*` attributes. Since DAG tracing is inference-only, flattening those
  subgraphs preserves every inner op, weight edge, module stack, and FLOP count.
  """
  if _depth >= 8:
    return
  graph = graph_module.graph
  for node in list(graph.nodes):
    if node.op != "call_function" or _op_name(node.target) != _GRAD_MODE_HOP:
      continue
    if node.kwargs or len(node.args) < 2:
      continue
    sub_attr_node = node.args[1]
    if not isinstance(sub_attr_node, fx.Node) or sub_attr_node.op != "get_attr":
      continue
    submod = getattr(graph_module, str(sub_attr_node.target), None)
    if not isinstance(submod, fx.GraphModule):
      continue

    _inline_grad_mode_subgraphs(submod, _depth=_depth + 1)

    sub_nodes = list(submod.graph.nodes)
    placeholders = [sn for sn in sub_nodes if sn.op == "placeholder"]
    call_args = list(node.args[2:])
    if len(placeholders) != len(call_args):
      continue
    if any(sn.op == "get_attr" for sn in sub_nodes):
      continue
    output_node = next((sn for sn in reversed(sub_nodes) if sn.op == "output"), None)
    if output_node is None or len(output_node.args) != 1:
      continue
    sub_out = output_node.args[0]

    users = list(node.users)
    if isinstance(sub_out, (tuple, list)):
      if not all(
        u.op == "call_function"
        and u.target is operator.getitem
        and len(u.args) == 2
        and u.args[0] is node
        and isinstance(u.args[1], int)
        and 0 <= u.args[1] < len(sub_out)
        for u in users
      ):
        continue
    elif not isinstance(sub_out, fx.Node):
      continue

    val_map: dict[fx.Node, Any] = dict(zip(placeholders, call_args, strict=True))
    with graph.inserting_before(node):
      for sn in sub_nodes:
        if sn.op in ("placeholder", "output"):
          continue
        val_map[sn] = graph.node_copy(sn, arg_transform=lambda a, _m=val_map: _m.get(a, a))

    def _remap(val: Any, _m: dict[fx.Node, Any] = val_map) -> Any:
      return _m.get(val, val) if isinstance(val, fx.Node) else val

    if isinstance(sub_out, (tuple, list)):
      for user in users:
        idx = int(user.args[1])  # type: ignore[arg-type]
        user.replace_all_uses_with(_remap(sub_out[idx]))
        graph.erase_node(user)
    else:
      node.replace_all_uses_with(_remap(sub_out))

    graph.erase_node(node)
    if not sub_attr_node.users:
      graph.erase_node(sub_attr_node)


def _compute_active_param_counts(
  full_param_count: int,
  breakdown: ParamBreakdown | None,
  num_experts: int | None,
  num_experts_per_tok: int | None,
) -> tuple[int | None, int | None]:
  """Returns (active_excl_embedding, active_incl_embedding) from exact breakdown & MoE top-k."""
  if breakdown is None:
    return None, None
  if breakdown.moe_routed == 0:
    return full_param_count - breakdown.embedding, full_param_count
  if (
    num_experts is None
    or num_experts <= 0
    or num_experts_per_tok is None
    or num_experts_per_tok <= 0
    or num_experts_per_tok > num_experts
    or breakdown.moe_routed % num_experts != 0
  ):
    return None, None
  inactive_routed = (breakdown.moe_routed // num_experts) * (num_experts - num_experts_per_tok)
  active_incl = full_param_count - inactive_routed
  return active_incl - breakdown.embedding, active_incl


_PAST_KV_RE = re.compile(r"^past_(key|value|kv_latent|k_rope|indexer)_(\d+)$")
_PAST_STATE_RE = re.compile(
  r"^past_(conv|recurrent|cross_key|cross_value|compression_tail)_(\d+)(?:_\d+)?$"
)


def _compute_kv_cache_summary(
  mode: TraceMode,
  graph_inputs: list[TensorSpec],
  folding: LayerFoldingInfo,
) -> KvCacheSummary | None:
  """Derives per-sequence (`batch_size=1`) decode cache geometry from traced `past_*` inputs."""
  if mode != "decode":
    return None
  kv_elems_by_traced: dict[int, int] = collections.defaultdict(int)
  kv_bytes_by_traced: dict[int, int] = collections.defaultdict(int)
  fixed_bytes_by_traced: dict[int, int] = collections.defaultdict(int)
  has_std_kv = False
  has_mla_kv = False
  has_linear = False
  max_traced_idx = -1
  groups = {
    t.name.removeprefix("past_compression_tail_"): t.shape[1]
    for t in graph_inputs
    if t.name.startswith("past_compression_tail_") and len(t.shape) == 3
  }

  for inp in graph_inputs:
    m_kv = _PAST_KV_RE.match(inp.name)
    if m_kv is not None:
      kind_tok, idx = m_kv.group(1), int(m_kv.group(2))
      max_traced_idx = max(max_traced_idx, idx)
      if kind_tok == "indexer":
        if len(inp.shape) != 3 or inp.shape[-1] <= 0:
          raise ValueError(f"Invalid indexer cache shape for {inp.name}.")
        group = groups.get(str(idx), 1)
        has_mla_kv |= str(idx) not in groups
        if group <= 0 or inp.shape[-1] % group:
          raise ValueError(f"Invalid indexer group size for {inp.name}.")
        # The port carries rounded capacity. The summary gives the amortized slope.
        rate = inp.shape[-1] // group
        kv_elems_by_traced[idx] += rate
        kv_bytes_by_traced[idx] += tensor_bytes([rate], inp.dtype)
        continue
      if kind_tok in ("kv_latent", "k_rope"):
        has_mla_kv = True
      else:
        has_std_kv = True
      if len(inp.shape) == 4 and inp.shape[1] > 0 and inp.shape[3] > 0:
        kv_elems_by_traced[idx] += inp.shape[1] * inp.shape[3]
        kv_bytes_by_traced[idx] += tensor_bytes([1, inp.shape[1], 1, inp.shape[3]], inp.dtype)
      continue
    m_st = _PAST_STATE_RE.match(inp.name)
    if m_st is not None:
      idx = int(m_st.group(2))
      max_traced_idx = max(max_traced_idx, idx)
      has_linear |= m_st.group(1) in ("conv", "recurrent")
      if len(inp.shape) >= 2 and all(d > 0 for d in inp.shape[1:]):
        fixed_bytes_by_traced[idx] += tensor_bytes([1, *inp.shape[1:]], inp.dtype)

  if not (has_std_kv or has_mla_kv or has_linear):
    return None

  has_kv = has_std_kv or has_mla_kv
  cache_kind: KvCacheKind
  if (has_kv and has_linear) or (has_std_kv and has_mla_kv):
    cache_kind = "hybrid"
  elif has_mla_kv:
    cache_kind = "mla_compressed"
  elif has_std_kv:
    cache_kind = "standard_kv"
  else:
    cache_kind = "linear_state"

  orig_layers = max(folding.original_num_layers, max_traced_idx + 1)
  orig_by_traced: dict[int, list[int]] = {}
  repeat_by_traced: dict[int, int] = {}
  if folding.folded and folding.mappings:
    for m in folding.mappings:
      if m.original_layer_indices:
        orig_by_traced[m.traced_layer_idx] = list(m.original_layer_indices)
        orig_layers = max(orig_layers, max(m.original_layer_indices) + 1)
      repeat_by_traced[m.traced_layer_idx] = m.repeat_count

  per_layer = [0] * orig_layers
  total_elems = 0
  total_bytes = 0
  fixed_bytes = 0
  for idx in sorted(set(kv_elems_by_traced) | set(kv_bytes_by_traced) | set(fixed_bytes_by_traced)):
    elems = kv_elems_by_traced.get(idx, 0)
    nbytes = kv_bytes_by_traced.get(idx, 0)
    fbytes = fixed_bytes_by_traced.get(idx, 0)
    orig_indices = orig_by_traced.get(idx)
    if orig_indices is not None:
      for orig_i in orig_indices:
        per_layer[orig_i] = elems
      rep = len(orig_indices)
    else:
      rep = repeat_by_traced.get(idx, 1)
      if idx < len(per_layer):
        per_layer[idx] = elems
    total_elems += elems * rep
    total_bytes += nbytes * rep
    fixed_bytes += fbytes * rep

  return KvCacheSummary(
    cache_kind=cache_kind,
    total_elems_per_token=total_elems,
    total_bytes_per_token=total_bytes,
    per_layer_elems_per_token=per_layer,
    fixed_state_bytes=fixed_bytes,
  )


def _extract_graph_ir(
  ep: torch.export.ExportedProgram,
  prepared: PreparedModel,
  *,
  mode: TraceMode,
  granularity: Granularity,
  batch_size: int,
  seq_len: int,
  cache_len: int,
  fold_layers: bool,
  export_strategy: ExportStrategy,
  warnings: list[str],
) -> GraphIR:
  """Converts an ExportedProgram into a lossless GraphIR with exact per-op shapes."""
  _inline_grad_mode_subgraphs(ep.graph_module)
  sig = ep.graph_signature
  param_map = dict(sig.inputs_to_parameters)
  buffer_map = dict(sig.inputs_to_buffers)
  const_map = dict(getattr(sig, "inputs_to_lifted_tensor_constants", {}))

  # Collect object identities of referenced parameters/buffers so tied aliases
  # (e.g. model.embed_tokens.weight tied to lm_head.weight) are preserved even
  # when torch.export routes all users to one placeholder, while genuinely unused
  # sibling submodule weights (e.g. Whisper encoder layers during decoder export)
  # are pruned.
  used_state_ids: set[int] = set()
  param_names: dict[int, set[str]] = collections.defaultdict(set)
  for name, param in prepared.wrapper.named_parameters(remove_duplicate=False):
    param_names[id(param)].add(_strip_wrapper_prefix(name))
  for fx_node in ep.graph.nodes:
    if fx_node.op != "placeholder" or not fx_node.users:
      continue
    fqn_key = param_map.get(fx_node.name) or buffer_map.get(fx_node.name)
    if fqn_key is not None and fqn_key in ep.state_dict:
      used_state_ids.add(id(ep.state_dict[fqn_key]))

  weights: list[WeightSpec] = []
  # fx_node -> WeightSpec for lifted parameters / buffers / constants
  weight_by_fx: dict[fx.Node, WeightSpec] = {}
  # fx_node -> (emitted_node_id, output_port_idx, TensorSpec)
  producer_by_fx: dict[fx.Node, tuple[str, int, TensorSpec]] = {}
  # fx_node -> {orig_tuple_idx: (emitted_node_id, output_port_idx, TensorSpec)}
  tuple_producer_by_fx: dict[fx.Node, dict[int, tuple[str, int, TensorSpec]]] = {}

  nodes: list[OpNode] = []
  edges: list[Edge] = []
  graph_inputs: list[TensorSpec] = []
  graph_outputs: list[TensorSpec] = []
  op_counts: dict[str, int] = collections.Counter()

  exit_to_group, internal_nodes = _find_collapsible_leaf_groups(ep.graph, granularity)

  user_input_idx = 0
  op_counter = 0

  def resolve_fx_input(
    fx_node: fx.Node,
  ) -> tuple[WeightSpec | None, tuple[str, int, TensorSpec] | None]:
    if fx_node in weight_by_fx:
      return weight_by_fx[fx_node], None
    if fx_node in producer_by_fx:
      return None, producer_by_fx[fx_node]
    return None, None

  for fx_node in ep.graph.nodes:
    if fx_node.op == "placeholder":
      tensors, _ = _extract_tensor_vals(fx_node.meta.get("val"))
      if not tensors:
        continue
      shape, dtype = tensors[0]

      weight_kind: WeightKind | None = None
      raw_fqn: str | None = None
      if fx_node.name in param_map:
        weight_kind = "param"
        raw_fqn = param_map[fx_node.name]
      elif fx_node.name in buffer_map:
        weight_kind = "buffer"
        raw_fqn = buffer_map[fx_node.name]
      elif fx_node.name in const_map:
        weight_kind = "constant"
        raw_fqn = const_map[fx_node.name]

      if weight_kind is not None and raw_fqn is not None:
        if not fx_node.users:
          state_obj = ep.state_dict.get(raw_fqn)
          if state_obj is None or id(state_obj) not in used_state_ids:
            continue
        fqn = _strip_wrapper_prefix(raw_fqn)
        aliases = param_names.get(id(ep.state_dict.get(raw_fqn)))
        wid = f"w_{len(weights)}"
        spec = WeightSpec(
          id=wid,
          fqn=fqn,
          kind=weight_kind,
          shape=shape,
          dtype=dtype,
          numel=tensor_numel(shape),
          bytes=tensor_bytes(shape, dtype),
          tied_aliases=sorted(aliases - {fqn}) if aliases else [],
        )
        weights.append(spec)
        weight_by_fx[fx_node] = spec
        continue

      in_name = (
        prepared.input_names[user_input_idx]
        if user_input_idx < len(prepared.input_names)
        else fx_node.name
      )
      node_id = f"input_{user_input_idx}"
      user_input_idx += 1
      tspec = TensorSpec(name=in_name, shape=shape, dtype=dtype, role="activation")
      graph_inputs.append(tspec)
      nodes.append(
        OpNode(
          id=node_id,
          kind="input",
          op="Placeholder",
          label=in_name,
          fx_name=fx_node.name,
          outputs=[tspec],
        )
      )
      producer_by_fx[fx_node] = (node_id, 0, tspec)
      continue

    if fx_node.op == "call_function":
      raw_op = _op_name(fx_node.target)

      # Unpack tuple outputs cleanly without cluttering the DAG.
      if fx_node.target is operator.getitem and len(fx_node.args) == 2:
        src_fx, idx = fx_node.args
        if isinstance(src_fx, fx.Node) and isinstance(idx, int):
          if src_fx in tuple_producer_by_fx and idx in tuple_producer_by_fx[src_fx]:
            producer_by_fx[fx_node] = tuple_producer_by_fx[src_fx][idx]
            continue
          if src_fx in producer_by_fx and idx == 0:
            producer_by_fx[fx_node] = producer_by_fx[src_fx]
            continue

      # Forward pass-through ops (detach/alias/clone) so edges never break.
      if raw_op in _PASSTHROUGH_OPS and fx_node.args:
        first_arg = fx_node.args[0]
        if isinstance(first_arg, fx.Node):
          w_spec, prod = resolve_fx_input(first_arg)
          if w_spec is not None:
            weight_by_fx[fx_node] = w_spec
            continue
          if prod is not None:
            producer_by_fx[fx_node] = prod
            continue

      if fx_node in internal_nodes:
        continue

      out_tensors, idx_map = _extract_tensor_vals(fx_node.meta.get("val"))
      if not out_tensors:
        continue

      node_id = f"op_{op_counter}"
      op_counter += 1

      fqn, mod_cls = _extract_module_info(fx_node)
      src_file, src_line = _extract_source_location(fx_node)

      # Gather inputs (either for a single FX node or a collapsed multi-op leaf).
      group_nodes = exit_to_group.get(fx_node)
      if group_nodes is not None and mod_cls in _LEAF_COLLAPSE_CLASSES:
        group_set = set(group_nodes)
        raw_input_fx: list[fx.Node] = []
        for member in group_nodes:
          member_args: list[fx.Node] = []
          _collect_fx_node_args(member.args, member_args)
          _collect_fx_node_args(member.kwargs, member_args)
          for dep in member_args:
            if dep not in group_set:
              raw_input_fx.append(dep)
        parent_ns, leaf_label = _split_parent_and_leaf(fqn)
        norm_cls = _NORMALIZED_LEAF_OP_NAMES.get(mod_cls, mod_cls)
        op_type = f"nn.{norm_cls}"
        label = leaf_label or norm_cls
        namespace = parent_ns
        attrs = _extract_non_node_attrs(fx_node)
        if len(group_nodes) == 1:
          attrs["aten_op"] = raw_op
        else:
          attrs["collapsed_ops"] = ", ".join(_op_name(n.target) for n in group_nodes)
      else:
        raw_input_fx = []
        _collect_fx_node_args(fx_node.args, raw_input_fx)
        _collect_fx_node_args(fx_node.kwargs, raw_input_fx)
        op_type = raw_op
        label = _short_op_label(raw_op)
        namespace = _fqn_to_namespace(fqn)
        attrs = _extract_non_node_attrs(fx_node)

      node_inputs: list[TensorSpec] = []
      for dep_fx in raw_input_fx:
        w_spec, prod = resolve_fx_input(dep_fx)
        if w_spec is not None:
          role: TensorRole = (
            "weight"
            if w_spec.kind == "param"
            else ("buffer" if w_spec.kind == "buffer" else "constant")
          )
          node_inputs.append(
            TensorSpec(
              name=w_spec.fqn,
              shape=w_spec.shape,
              dtype=w_spec.dtype,
              role=role,
              weight_id=w_spec.id,
            )
          )
        elif prod is not None:
          src_id, src_port, src_tspec = prod
          dst_port = len(node_inputs)
          node_inputs.append(
            TensorSpec(
              name=src_tspec.name,
              shape=src_tspec.shape,
              dtype=src_tspec.dtype,
              role="activation",
              source_node_id=src_id,
              source_output_index=src_port,
            )
          )
          edges.append(
            Edge(
              src_node=src_id,
              src_port=src_port,
              dst_node=node_id,
              dst_port=dst_port,
              shape=src_tspec.shape,
              dtype=src_tspec.dtype,
              name=src_tspec.name,
            )
          )

      node_outputs: list[TensorSpec] = []
      for port_idx, (out_shape, out_dtype) in enumerate(out_tensors):
        out_name = f"{fx_node.name}:{port_idx}" if len(out_tensors) > 1 else fx_node.name
        node_outputs.append(
          TensorSpec(
            name=out_name,
            shape=out_shape,
            dtype=out_dtype,
            role="activation",
          )
        )

      einsum_eq = (
        fx_node.args[0]
        if op_type.startswith("aten.einsum.") and fx_node.args and isinstance(fx_node.args[0], str)
        else None
      )
      node_flops = _estimate_op_flops(op_type, node_inputs, node_outputs, einsum_equation=einsum_eq)
      node_act_bytes = sum(tensor_bytes(t.shape, t.dtype) for t in node_outputs)

      nodes.append(
        OpNode(
          id=node_id,
          kind="op",
          op=op_type,
          label=label,
          namespace=namespace,
          module_class=mod_cls,
          fx_name=fx_node.name,
          source_file=src_file,
          source_line=src_line,
          inputs=node_inputs,
          outputs=node_outputs,
          attrs=attrs,
          flops=node_flops,
          activation_bytes=node_act_bytes,
        )
      )
      op_counts[op_type] += 1

      if len(node_outputs) == 1:
        producer_by_fx[fx_node] = (node_id, 0, node_outputs[0])
      tuple_producer_by_fx[fx_node] = {
        orig_idx: (node_id, port_idx, node_outputs[port_idx])
        for orig_idx, port_idx in idx_map.items()
      }
      continue

    if fx_node.op == "output":
      raw_outs: list[fx.Node] = []
      _collect_fx_node_args(fx_node.args, raw_outs)
      for out_idx, out_fx in enumerate(raw_outs):
        w_spec, prod = resolve_fx_input(out_fx)
        out_label = (
          prepared.output_names[out_idx]
          if out_idx < len(prepared.output_names)
          else f"output_{out_idx}"
        )
        out_node_id = f"output_{out_idx}"
        if prod is not None:
          src_id, src_port, src_tspec = prod
          in_tspec = TensorSpec(
            name=src_tspec.name,
            shape=src_tspec.shape,
            dtype=src_tspec.dtype,
            role="activation",
            source_node_id=src_id,
            source_output_index=src_port,
          )
          out_tspec = TensorSpec(
            name=out_label,
            shape=src_tspec.shape,
            dtype=src_tspec.dtype,
            role="activation",
          )
          graph_outputs.append(out_tspec)
          nodes.append(
            OpNode(
              id=out_node_id,
              kind="output",
              op="Output",
              label=out_label,
              fx_name=out_fx.name,
              inputs=[in_tspec],
              outputs=[out_tspec],
            )
          )
          edges.append(
            Edge(
              src_node=src_id,
              src_port=src_port,
              dst_node=out_node_id,
              dst_port=0,
              shape=src_tspec.shape,
              dtype=src_tspec.dtype,
              name=out_label,
            )
          )
        elif w_spec is not None:
          out_tspec = TensorSpec(
            name=out_label,
            shape=w_spec.shape,
            dtype=w_spec.dtype,
            role="weight",
            weight_id=w_spec.id,
          )
          graph_outputs.append(out_tspec)
          nodes.append(
            OpNode(
              id=out_node_id,
              kind="output",
              op="Output",
              label=out_label,
              fx_name=out_fx.name,
              inputs=[out_tspec],
              outputs=[out_tspec],
            )
          )

  traced_flops = 0
  full_flops = 0
  traced_act_bytes = 0
  full_act_bytes = 0
  for node in nodes:
    if node.kind != "op":
      continue
    scale = _node_layer_scale(node.namespace, prepared.folding)
    node.repeat_count = scale
    traced_flops += node.flops
    full_flops += node.flops * scale
    traced_act_bytes += node.activation_bytes
    full_act_bytes += node.activation_bytes * scale

  active_excl_emb, active_incl_emb = _compute_active_param_counts(
    prepared.full_param_count,
    prepared.param_breakdown,
    prepared.metadata.num_experts,
    prepared.metadata.num_experts_per_tok,
  )
  kv_cache = _compute_kv_cache_summary(mode, graph_inputs, prepared.folding)
  # Each PLE layer owns a distinct hash table and is isolated by plan_layer_folding.
  # Count only that table, leaving projections and convolutions on the dense path.
  ple_tables = {
    w.fqn: w.numel
    for w in weights
    if w.kind == "param" and w.fqn.endswith(".ple_embedding.ngram_embedding.weight")
  }
  summary = GraphSummary(
    num_nodes=len(nodes),
    num_ops=op_counter,
    num_edges=len(edges),
    traced_param_count=prepared.traced_param_count,
    traced_param_bytes=prepared.traced_param_bytes,
    full_param_count=prepared.full_param_count,
    full_param_bytes=prepared.full_param_bytes,
    active_param_count_excl_embedding=active_excl_emb,
    active_param_count_incl_embedding=active_incl_emb,
    sparse_ple_params=sum(ple_tables.values()) or None,
    param_breakdown=prepared.param_breakdown,
    buffers=prepared.buffers,
    seq2seq_params=prepared.seq2seq_params,
    kv_cache=kv_cache,
    estimated_quantized_param_bytes=prepared.estimated_quantized_param_bytes,
    traced_flops=traced_flops,
    full_flops=full_flops,
    traced_activation_bytes=traced_act_bytes,
    full_activation_bytes=full_act_bytes,
    op_counts=dict(sorted(op_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
  )

  import llm_dag_tracer

  return GraphIR(
    model=prepared.metadata,
    trace=TraceConfig(
      mode=mode,
      granularity=granularity,
      batch_size=batch_size,
      seq_len=1 if mode == "decode" else seq_len,
      cache_len=cache_len if mode == "decode" else 0,
      fold_layers=fold_layers,
      export_strategy=export_strategy,
      tracer_version=llm_dag_tracer.__version__,
      torch_version=torch.__version__,
      transformers_version=transformers.__version__,
      warnings=warnings,
    ),
    layer_folding=prepared.folding,
    summary=summary,
    inputs=graph_inputs,
    outputs=graph_outputs,
    weights=weights,
    nodes=nodes,
    edges=edges,
  )


# `init_params_on_meta()` patches `nn.Module.register_parameter` and `torch.export`
# pushes/pops process-global PyTorch FakeTensorMode dispatch stacks while C++ ops
# release the GIL; serialize tracing so multi-threaded callers (Python or Rust/PyO3)
# never corrupt each other's mode stack.
_TRACE_LOCK = threading.Lock()


def _should_probe_source(model_source: str | Path | dict[str, Any] | PretrainedConfig) -> bool:
  """Returns True when model_source refers to a repo dir, config/adapter/pipeline manifest, or HF repo ID."""
  if not isinstance(model_source, (str, Path)):
    return False
  raw = str(model_source)
  if raw.startswith(("http://", "https://")) or raw.lower().startswith("modelscope:"):
    return True
  path = Path(raw).expanduser()
  if path.is_file():
    return path.name in ("config.json", "adapter_config.json", "model_index.json")
  return True


def trace_nn_module(
  module: nn.Module,
  example_inputs: tuple[torch.Tensor, ...],
  *,
  model_id: str,
  model_type: str = "custom",
  architectures: list[str] | None = None,
  component: str = "model",
  dtype: str | None = None,
  mode: TraceMode = "prefill",
  granularity: Granularity = "module",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 0,
  input_names: Sequence[str] | None = None,
  output_names: Sequence[str] | None = None,
  folding: LayerFoldingInfo | None = None,
  param_module: nn.Module | Sequence[nn.Module | tuple[str, nn.Module]] | None = None,
  full_param_count: int | None = None,
  full_param_bytes: int | None = None,
  param_breakdown: ParamBreakdown | None = None,
  metadata: ModelMetadata | None = None,
  checkpoint_source: str | Path | None = None,
  checkpoint_subdir: str = "",
  all_shards: bool = False,
) -> GraphIR:
  """Traces an arbitrary pre-built PyTorch `nn.Module` (typically on `meta`) into `GraphIR`.

  Intended for standalone custom PyTorch repositories (external GitHub models lacking a
  Hugging Face `model_type`, Diffusers `model_index.json`, or LeRobot `type`). Optionally
  cross-checks lifted weights against a local, Hugging Face, or ModelScope `checkpoint_source`
  using zero-weight safetensors header reads.
  """
  if not example_inputs:
    raise ValueError("trace_nn_module requires at least one tensor in example_inputs.")
  with _TRACE_LOCK:
    module.eval()
    active_folding = folding or LayerFoldingInfo(
      folded=False,
      original_num_layers=0,
      traced_num_layers=0,
      mappings=[],
    )
    stat_target = param_module if param_module is not None else module
    traced_pc, traced_pb, calc_full_pc, calc_full_pb, _, calc_breakdown = compute_param_stats(
      stat_target,
      active_folding,
    )
    resolved_full_pc = calc_full_pc if full_param_count is None else int(full_param_count)
    resolved_full_pb = calc_full_pb if full_param_bytes is None else int(full_param_bytes)
    if param_breakdown is not None:
      if param_breakdown.total() != resolved_full_pc:
        raise ValueError(
          f"param_breakdown.total() ({param_breakdown.total()}) != "
          f"full_param_count ({resolved_full_pc})."
        )
      resolved_breakdown: ParamBreakdown | None = param_breakdown
    elif calc_breakdown.total() == resolved_full_pc:
      resolved_breakdown = calc_breakdown
    else:
      resolved_breakdown = None

    if dtype is not None:
      inferred_dtype = normalize_dtype(dtype)
    else:
      first_float = next(
        (p.dtype for p in module.parameters() if p.is_floating_point()),
        next((t.dtype for t in example_inputs if t.is_floating_point()), torch.float32),
      )
      inferred_dtype = normalize_dtype(first_float)

    resolved_meta = metadata or ModelMetadata(
      model_id=model_id,
      model_type=model_type,
      architectures=list(architectures) if architectures is not None else [type(module).__name__],
      component=component,
      dtype=inferred_dtype,
      num_hidden_layers=active_folding.original_num_layers or None,
    )
    resolved_in_names = (
      list(input_names)
      if input_names is not None
      else [f"input_{idx}" for idx in range(len(example_inputs))]
    )
    resolved_out_names = list(output_names) if output_names is not None else []
    prepared = PreparedModel(
      wrapper=module,
      example_inputs=tuple(example_inputs),
      input_names=resolved_in_names,
      output_names=resolved_out_names,
      metadata=resolved_meta,
      folding=active_folding,
      traced_param_count=traced_pc,
      traced_param_bytes=traced_pb,
      full_param_count=resolved_full_pc,
      full_param_bytes=resolved_full_pb,
      estimated_quantized_param_bytes=None,
      warnings=[],
      root_config=None,
      param_breakdown=resolved_breakdown,
      buffers=compute_buffer_stats(stat_target, active_folding),
    )
    ep, strategy, export_warnings = _export_program(prepared)
    ir = _extract_graph_ir(
      ep,
      prepared,
      mode=mode,
      granularity=granularity,
      batch_size=batch_size,
      seq_len=seq_len,
      cache_len=cache_len,
      fold_layers=active_folding.folded,
      export_strategy=strategy,
      warnings=list(export_warnings),
    )
    if checkpoint_source is not None:
      ckpt_probe = probe_repository(checkpoint_source)
      _, enrich_warnings = enrich_graph_ir(
        ir,
        checkpoint_source,
        probe=ckpt_probe,
        subdir=checkpoint_subdir,
        all_shards=all_shards,
      )
      ir.trace.warnings.extend(enrich_warnings)
    return ir


def trace_model(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  mode: TraceMode = "prefill",
  component: str = "text",
  granularity: Granularity = "module",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 128,
  fold_layers: bool = True,
  dtype: str | None = None,
  attn_implementation: str = "sdpa",
  trust_remote_code: bool = False,
  enrich: bool = True,
  all_shards: bool = False,
  base_model: str | Path | None = None,
  height: int | None = None,
  width: int | None = None,
  num_frames: int | None = None,
) -> GraphIR:
  """Traces a Hugging Face model config, Diffusers pipeline, or PEFT adapter on meta into GraphIR."""
  with _TRACE_LOCK, repo_session_scope():
    probe: RepoProbeResult | None = None
    probe_warnings: list[str] = []
    adapter_info: AdapterInfo | None = None
    adapter_files: list[str] = []
    adapter_source_label: str | None = None
    effective_source: str | Path | dict[str, Any] | PretrainedConfig = model_source
    base_probe: RepoProbeResult | None = None
    enrich_subdir = ""

    can_probe = _should_probe_source(model_source) and isinstance(model_source, (str, Path))
    should_probe = enrich and can_probe
    # Always run lightweight file-list classification (`probe_repository`) so remote and local
    # diffusers / lerobot / peft_adapter repos dispatch accurately even under `enrich=False`,
    # while skipping safetensors headers and tokenizer/preprocessor/generation metadata.
    if can_probe and isinstance(model_source, (str, Path)):
      try:
        probe = probe_repository(model_source)
      except (HfHubHTTPError, OSError, ValueError) as exc:
        if parse_modelscope_source(model_source) is not None:
          raise OSError(f"Failed to probe ModelScope repository '{model_source}': {exc}") from exc
        if should_probe:
          probe_warnings.append(f"Skipped repository enrichment ({exc}).")
      else:
        if probe.repo_kind == "gguf" or probe.is_jax_only or probe.missing_model_type_keys:
          raise ValueError(format_unsupported_repo_error(probe))
        if probe.repo_kind in ("diffusers", "lerobot"):
          base_probe = probe
        elif probe.repo_kind == "peft_adapter" or (
          should_probe and "adapter_config.json" in probe.files
        ):
          if should_probe:
            adapter_info, adapter_files, adapter_warns = load_adapter_info(probe)
            probe_warnings.extend(adapter_warns)
          if probe.repo_kind == "peft_adapter":
            resolved_base: str | Path | None = base_model
            if resolved_base is None:
              if adapter_info is not None:
                resolved_base = adapter_info.base_model_name_or_path
              else:
                raw_adapter = read_repo_json(probe, "adapter_config.json")
                raw_base = (
                  raw_adapter.get("base_model_name_or_path")
                  if isinstance(raw_adapter, dict)
                  else None
                )
                resolved_base = (
                  raw_base.strip() if isinstance(raw_base, str) and raw_base.strip() else None
                )
            if not resolved_base:
              raise ValueError(
                f"PEFT adapter '{probe.source}' does not declare 'base_model_name_or_path'; "
                "pass base_model / --base-model to trace the base architecture."
              )
            if adapter_info is not None and base_model is not None:
              adapter_info.base_model_name_or_path = str(base_model)
            adapter_source_label = (
              probe.local_dir.name if probe.local_dir is not None else probe.source
            )
            effective_source = resolved_base
            try:
              base_probe = probe_repository(resolved_base)
            except (HfHubHTTPError, OSError, ValueError) as exc:
              if should_probe:
                probe_warnings.append(f"Skipped base model enrichment ({exc}).")
          else:
            base_probe = probe
        else:
          base_probe = probe

    if base_probe is not None and base_probe.repo_kind == "diffusers":
      from llm_dag_tracer.diffusers_loader import prepare_diffusers_model

      prepared, enrich_subdir = prepare_diffusers_model(
        base_probe,
        component=component,
        batch_size=batch_size,
        seq_len=seq_len,
        fold_layers=fold_layers,
        dtype_override=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
        height=height,
        width=width,
        num_frames=num_frames,
      )
    elif base_probe is not None and base_probe.repo_kind == "lerobot":
      from llm_dag_tracer.lerobot_loader import prepare_lerobot_model

      prepared = prepare_lerobot_model(
        base_probe,
        batch_size=batch_size,
        seq_len=seq_len,
        fold_layers=fold_layers,
        dtype_override=dtype,
        height=height,
        width=width,
      )
    else:
      raw_preprocessor: dict[str, Any] | None = None
      if (
        should_probe
        and base_probe is not None
        and "preprocessor_config.json" in base_probe.files
        and component in ("audio", "audio_encoder", "audio_decoder", "encoder", "decoder", "auto")
      ):
        try:
          raw_preprocessor = read_repo_json(base_probe, "preprocessor_config.json")
        except (HfHubHTTPError, OSError, ValueError):
          raw_preprocessor = None

      config_source: str | Path | dict[str, Any] | PretrainedConfig = effective_source
      resolved_model_id: str | None = None
      ms_tmpdir: tempfile.TemporaryDirectory[str] | None = None
      if base_probe is not None and base_probe.hub == "modelscope":
        raw_ms_cfg = read_repo_json(base_probe, "config.json")
        if raw_ms_cfg is None:
          raise ValueError(format_unsupported_repo_error(base_probe))
        resolved_model_id = base_probe.source
        if trust_remote_code and "auto_map" in raw_ms_cfg:
          ms_tmpdir = tempfile.TemporaryDirectory(prefix="llm_dag_ms_")
          config_source = materialize_modelscope_config_dir(
            base_probe, Path(ms_tmpdir.name), include_python=True
          )
        else:
          config_source = raw_ms_cfg

      pooling = None
      if base_probe and "modules.json" in base_probe.files and component in ("auto", "text"):
        if should_probe:
          try:
            pooling = read_sentence_pooling(base_probe)
          except (HfHubHTTPError, OSError, ValueError) as exc:
            probe_warnings.append(f"Only tracing the configured model. {exc}")
        else:
          probe_warnings.append("Enrichment disabled. Ignored modules.json and traced config only.")

      try:
        prepared = prepare_meta_model(
          config_source,
          mode=mode,
          component=component,  # type: ignore[arg-type]
          batch_size=batch_size,
          seq_len=seq_len,
          cache_len=cache_len,
          fold_layers=fold_layers,
          dtype_override=dtype,
          attn_implementation=attn_implementation,
          trust_remote_code=trust_remote_code,
          preprocessor_config=raw_preprocessor,
          sentence_pooling=pooling,
        )
      finally:
        if ms_tmpdir is not None:
          ms_tmpdir.cleanup()
      if resolved_model_id is not None:
        prepared.metadata.model_id = resolved_model_id
    ep, strategy, warnings = _export_program(prepared)
    ir = _extract_graph_ir(
      ep,
      prepared,
      mode=mode,
      granularity=granularity,
      batch_size=batch_size,
      seq_len=seq_len,
      cache_len=cache_len,
      fold_layers=fold_layers,
      export_strategy=strategy,
      warnings=[*warnings, *probe_warnings],
    )
    if adapter_source_label is not None:
      ir.model.model_id = adapter_source_label
      # The config was resolved from the base, not the adapter repository.
      ir.model.source_revision = None
    elif base_probe is not None and base_probe.revision and not ir.model.source_revision:
      ir.model.source_revision = base_probe.revision

    if should_probe and base_probe is not None and isinstance(effective_source, (str, Path)):
      _, enrich_warnings = enrich_graph_ir(
        ir,
        effective_source,
        root_config=prepared.root_config,
        probe=base_probe,
        subdir=enrich_subdir,
        all_shards=all_shards,
      )
      ir.trace.warnings.extend(enrich_warnings)

    if adapter_info is not None:
      annotate_lora_on_ir(ir, adapter_info)
      if ir.enrichment is None:
        ir.enrichment = RepoEnrichment(
          repo_kind=probe.repo_kind if probe is not None else "peft_adapter",
          source=probe.source if probe is not None else str(model_source),
          files_loaded=list(adapter_files),
          adapter=adapter_info,
        )
      else:
        if probe is not None and probe.repo_kind == "peft_adapter":
          ir.enrichment.repo_kind = "peft_adapter"
          ir.enrichment.source = probe.source
        ir.enrichment.files_loaded = list(
          dict.fromkeys([*adapter_files, *ir.enrichment.files_loaded])
        )
        ir.enrichment.adapter = adapter_info
    return ir


def discover_components(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  base_model: str | Path | None = None,
  trust_remote_code: bool = False,
  require_optional_deps: bool = False,
) -> dict[str, Any]:
  """Discovers repo kind, pipeline metadata, and traceable sub-component names without tracing."""
  with repo_session_scope():
    return _discover_components_impl(
      model_source,
      base_model=base_model,
      trust_remote_code=trust_remote_code,
      require_optional_deps=require_optional_deps,
    )


def _discover_components_impl(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  base_model: str | Path | None = None,
  trust_remote_code: bool = False,
  require_optional_deps: bool = False,
) -> dict[str, Any]:
  cfg_source: str | Path | dict[str, Any] | PretrainedConfig = model_source
  target_components: list[str] | None = None
  warnings: list[str] = []
  repo_kind = "transformers"
  pipeline_class: str | None = None
  lerobot_policy_type: str | None = None
  resolved_base_model: str | None = None
  source_label = (
    str(model_source)
    if isinstance(model_source, (str, Path))
    else str(getattr(model_source, "_name_or_path", "") or "inline")
  )

  if base_model is not None:
    cfg_source = base_model
    resolved_base_model = str(base_model)
    if isinstance(model_source, (str, Path)):
      local_path = Path(str(model_source)).expanduser()
      if (local_path.is_file() and local_path.name == "adapter_config.json") or (
        local_path.is_dir()
        and (local_path / "adapter_config.json").is_file()
        and not (local_path / "config.json").is_file()
      ):
        repo_kind = "peft_adapter"
  elif _should_probe_source(model_source) and isinstance(model_source, (str, Path)):
    probe = probe_repository(model_source)
    source_label = probe.source
    repo_kind = probe.repo_kind
    pipeline_class = probe.pipeline_class
    lerobot_policy_type = probe.lerobot_policy_type
    if probe.repo_kind == "gguf" or probe.is_jax_only or probe.missing_model_type_keys:
      raise ValueError(format_unsupported_repo_error(probe))
    if probe.repo_kind == "lerobot":
      if require_optional_deps:
        from llm_dag_tracer.lerobot_loader import _require_lerobot

        _require_lerobot(probe)
      target_components = ["policy"]
    elif probe.repo_kind == "diffusers":
      from llm_dag_tracer.diffusers_loader import (
        _require_diffusers,
        list_diffusers_traceable_components,
      )

      if require_optional_deps:
        _require_diffusers(probe)
      target_components = list_diffusers_traceable_components(probe.diffusers_components)
    elif probe.repo_kind == "peft_adapter":
      adapter_info, _, _ = load_adapter_info(probe)
      if adapter_info and adapter_info.base_model_name_or_path:
        cfg_source = adapter_info.base_model_name_or_path
        resolved_base_model = adapter_info.base_model_name_or_path
      else:
        raise ValueError(
          f"PEFT adapter '{probe.source}' does not declare base_model_name_or_path; "
          "pass --base-model to resolve traceable components."
        )

  if target_components is None:
    ms_tmpdir_disc: tempfile.TemporaryDirectory[str] | None = None
    disc_probe = (
      probe_repository(cfg_source)
      if isinstance(cfg_source, (str, Path))
      and (
        str(cfg_source).startswith(("http://", "https://"))
        or str(cfg_source).lower().startswith("modelscope:")
      )
      else None
    )
    if disc_probe is not None and disc_probe.hub == "modelscope":
      raw_ms_cfg = read_repo_json(disc_probe, "config.json")
      if raw_ms_cfg is None:
        raise ValueError(format_unsupported_repo_error(disc_probe))
      if trust_remote_code and "auto_map" in raw_ms_cfg:
        ms_tmpdir_disc = tempfile.TemporaryDirectory(prefix="llm_dag_ms_disc_")
        cfg_source = materialize_modelscope_config_dir(
          disc_probe, Path(ms_tmpdir_disc.name), include_python=True
        )
      else:
        cfg_source = raw_ms_cfg
    try:
      root_cfg, _ = load_config(cfg_source, trust_remote_code=trust_remote_code)
    finally:
      if ms_tmpdir_disc is not None:
        ms_tmpdir_disc.cleanup()
    target_components = list_traceable_components(root_cfg)
    if warning := getattr(root_cfg, "_inline_subconfig_warning", None):
      warnings.append(warning)

  return {
    "source": source_label,
    "repo_kind": repo_kind,
    "pipeline_class": pipeline_class,
    "lerobot_policy_type": lerobot_policy_type,
    "base_model": resolved_base_model,
    "components": target_components,
    **({"warnings": warnings} if warnings else {}),
  }


def trace_components(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  components: list[str] | None = None,
  mode: TraceMode = "prefill",
  granularity: Granularity = "module",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 128,
  fold_layers: bool = True,
  dtype: str | None = None,
  attn_implementation: str = "sdpa",
  trust_remote_code: bool = False,
  enrich: bool = True,
  all_shards: bool = False,
  base_model: str | Path | None = None,
  height: int | None = None,
  width: int | None = None,
  num_frames: int | None = None,
) -> list[GraphIR]:
  """Traces multiple sub-components of a transformers or Diffusers repo into GraphIRs."""
  with repo_session_scope():
    if components is None:
      discovered = discover_components(
        model_source,
        base_model=base_model,
        trust_remote_code=trust_remote_code,
        require_optional_deps=True,
      )
      target_components: list[str] = list(discovered["components"])
    else:
      target_components = list(components)

    return [
      trace_model(
        model_source,
        mode=mode,
        component=comp,
        granularity=granularity,
        batch_size=batch_size,
        seq_len=seq_len,
        cache_len=cache_len,
        fold_layers=fold_layers,
        dtype=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
        enrich=enrich,
        all_shards=all_shards,
        base_model=base_model,
        height=height,
        width=width,
        num_frames=num_frames,
      )
      for comp in target_components
    ]
