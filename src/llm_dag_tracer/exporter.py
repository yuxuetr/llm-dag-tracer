"""Exporters for GraphIR JSON and Model Explorer GraphCollection JSON."""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any, Literal

from llm_dag_tracer.schema import (
  AdapterInfo,
  Edge,
  GenerationInfo,
  GraphIR,
  OpNode,
  PreprocessorInfo,
  QuantizationInfo,
  SafetensorsAudit,
  TokenizerInfo,
  _mapping_path_and_token,
  match_folded_layer_namespace,
)

NodeDataMetric = Literal["flops", "activation_bytes"]

_HEATMAP_GRADIENT: list[dict[str, Any]] = [
  {"stop": 0, "bgColor": "#f1f8e9", "textColor": "#1b5e20"},
  {"stop": 0.5, "bgColor": "#fff3e0", "textColor": "#e65100"},
  {"stop": 1, "bgColor": "#ffebee", "textColor": "#b71c1c"},
]

_OP_BG_COLORS: dict[str, str] = {
  "nn.Linear": "#e3f2fd",
  "linear": "#e3f2fd",
  "matmul": "#e3f2fd",
  "bmm": "#e3f2fd",
  "addmm": "#e3f2fd",
  "baddbmm": "#e3f2fd",
  "einsum": "#e3f2fd",
  "nn.Embedding": "#f3e5f5",
  "embedding": "#f3e5f5",
  "nn.Conv1d": "#e8f5e9",
  "nn.Conv2d": "#e8f5e9",
  "nn.Conv3d": "#e8f5e9",
  "nn.ConvTranspose1d": "#e8f5e9",
  "nn.ConvTranspose2d": "#e8f5e9",
  "nn.ConvTranspose3d": "#e8f5e9",
  "conv1d": "#e8f5e9",
  "conv2d": "#e8f5e9",
  "conv3d": "#e8f5e9",
  "conv_transpose1d": "#e8f5e9",
  "conv_transpose2d": "#e8f5e9",
  "conv_transpose3d": "#e8f5e9",
  "scaled_dot_product_attention": "#fff3e0",
  "softmax": "#fff8e1",
  "silu": "#fce4ec",
  "gelu": "#fce4ec",
  "rsqrt": "#e0f2f1",
  "layer_norm": "#e0f2f1",
  "native_layer_norm": "#e0f2f1",
  "Placeholder": "#eceff1",
  "Output": "#eceff1",
}


def _format_index_ranges(indices: list[int]) -> str:
  """Formats sorted integers like [0, 1, 2, 5, 6] into '0..2, 5..6'."""
  if not indices:
    return ""
  sorted_idx = sorted(indices)
  ranges: list[str] = []
  start = prev = sorted_idx[0]
  for val in sorted_idx[1:]:
    if val == prev + 1:
      prev = val
      continue
    ranges.append(f"{start}..{prev}" if start != prev else str(start))
    start = prev = val
  ranges.append(f"{start}..{prev}" if start != prev else str(start))
  return ", ".join(ranges)


def _format_count(count: int) -> str:
  if count >= 1_000_000_000:
    return f"{count / 1_000_000_000:.2f}B"
  if count >= 1_000_000:
    return f"{count / 1_000_000:.2f}M"
  if count >= 1_000:
    return f"{count / 1_000:.2f}K"
  return str(count)


def _format_bytes(nbytes: int) -> str:
  gib = 1024**3
  mib = 1024**2
  kib = 1024
  if nbytes >= gib:
    return f"{nbytes / gib:.2f} GiB"
  if nbytes >= mib:
    return f"{nbytes / mib:.2f} MiB"
  if nbytes >= kib:
    return f"{nbytes / kib:.2f} KiB"
  return f"{nbytes} B"


def _format_flops(flops: int) -> str:
  if flops >= 1_000_000_000_000:
    return f"{flops / 1_000_000_000_000:.2f} TFLOPs"
  if flops >= 1_000_000_000:
    return f"{flops / 1_000_000_000:.2f} GFLOPs"
  if flops >= 1_000_000:
    return f"{flops / 1_000_000:.2f} MFLOPs"
  if flops >= 1_000:
    return f"{flops / 1_000:.2f} KFLOPs"
  return f"{flops} FLOPs"


def _node_bg_color(node: OpNode) -> str | None:
  if node.op in _OP_BG_COLORS:
    return _OP_BG_COLORS[node.op]
  base = node.op.removeprefix("aten.").split(".")[0]
  return _OP_BG_COLORS.get(base)


def _graph_id(ir: GraphIR) -> str:
  if ir.model.component != "text":
    return f"{ir.model.component}_{ir.trace.granularity}"
  if ir.trace.mode == "decode":
    return f"decode_cache{ir.trace.cache_len}_{ir.trace.granularity}"
  return f"prefill_seq{ir.trace.seq_len}_{ir.trace.granularity}"


def format_quantization_summary(q: QuantizationInfo) -> str:
  """Formats QuantizationInfo into a concise human-readable label."""
  details: list[str] = []
  if q.fmt:
    details.append(q.fmt)
  if q.bits is not None:
    details.append(f"{q.bits}-bit")
  if q.weight_block_size:
    details.append(f"block={q.weight_block_size}")
  if q.group_size is not None:
    details.append(f"group={q.group_size}")
  if q.activation_scheme:
    details.append(f"act={q.activation_scheme}")
  if details:
    return f"{q.quant_method} ({', '.join(details)})"
  return q.quant_method


def format_safetensors_summary(audit: SafetensorsAudit) -> str:
  """Formats SafetensorsAudit into a concise summary with exact disk size and dtypes."""
  shard_desc = (
    f"{audit.parsed_shards}/{audit.num_shards} shards"
    if audit.sharded
    else "1 file"
  )
  parts = [f"{_format_bytes(audit.total_bytes)} ({shard_desc}, {audit.total_tensors} tensors)"]
  if audit.dtype_breakdown:
    dt_str = ", ".join(
      f"{d.dtype}:{_format_bytes(d.bytes)}" for d in audit.dtype_breakdown[:4]
    )
    parts.append(dt_str)
  audit_bits = [f"matched={audit.matched_traced_weights}"]
  if audit.fused_or_packed_traced_weights:
    audit_bits.append(f"packed/moe={audit.fused_or_packed_traced_weights}")
  if audit.tied_traced_weights:
    audit_bits.append(f"tied={audit.tied_traced_weights}")
  if audit.missing_traced_weights:
    audit_bits.append(f"missing={len(audit.missing_traced_weights)}")
  if (c := audit.coverage) is not None:
    audit_bits.append(f"original shapes={c.verified}/{c.expected}")
  parts.append(" ".join(audit_bits))
  if audit.index_size_mismatch_ratio is not None:
    parts.append(f"index mismatch {audit.index_size_mismatch_ratio:.3f}x")
  return " | ".join(parts)


def format_preprocessor_summary(pre: PreprocessorInfo) -> str:
  """Formats PreprocessorInfo into a compact human-readable label."""
  parts: list[str] = []
  kind = pre.image_processor_type or pre.feature_extractor_type or pre.processor_class
  if kind:
    parts.append(kind)
  if pre.min_pixels is not None or pre.max_pixels is not None:
    parts.append(f"pixels={pre.min_pixels or '?'}..{pre.max_pixels or '?'}")
  elif pre.size:
    size_str = "x".join(str(v) for v in pre.size.values())
    parts.append(f"size={size_str}")
  if pre.patch_size is not None:
    parts.append(f"patch={pre.patch_size}")
  if pre.merge_size is not None:
    parts.append(f"merge={pre.merge_size}")
  if pre.sampling_rate is not None:
    parts.append(f"sr={pre.sampling_rate}Hz")
  if pre.feature_size is not None:
    parts.append(f"feats={pre.feature_size}")
  return ", ".join(parts) if parts else pre.source_file


def format_generation_summary(gen: GenerationInfo) -> str:
  """Formats GenerationInfo into a compact sampling/EOS summary."""
  parts: list[str] = []
  if gen.do_sample is not None:
    parts.append(f"sample={gen.do_sample}")
  if gen.temperature is not None:
    parts.append(f"temp={gen.temperature}")
  if gen.top_p is not None:
    parts.append(f"top_p={gen.top_p}")
  if gen.top_k is not None:
    parts.append(f"top_k={gen.top_k}")
  if gen.eos_token_id:
    parts.append(f"eos={gen.eos_token_id}")
  return ", ".join(parts)


def format_tokenizer_summary(tok: TokenizerInfo) -> str:
  """Formats TokenizerInfo distinguishing added vs special token counts."""
  parts: list[str] = []
  if tok.tokenizer_class:
    parts.append(tok.tokenizer_class)
  if tok.added_tokens_count or tok.special_tokens_count:
    parts.append(
      f"added={tok.added_tokens_count}, special={tok.special_tokens_count}"
    )
  if tok.model_max_length is not None:
    parts.append(f"max_len={tok.model_max_length}")
  if tok.has_chat_template:
    parts.append("chat_template=yes")
  return ", ".join(parts)


def format_adapter_summary(adapter: AdapterInfo) -> str:
  """Formats AdapterInfo into a concise PEFT / LoRA summary."""
  kind = "DoRA" if adapter.use_dora else adapter.peft_type
  details: list[str] = []
  if adapter.r is not None:
    details.append(f"r={adapter.r}")
  if adapter.lora_alpha is not None:
    a_str = (
      f"{int(adapter.lora_alpha)}"
      if adapter.lora_alpha.is_integer()
      else f"{adapter.lora_alpha:g}"
    )
    details.append(f"alpha={a_str}")
  if adapter.use_rslora:
    details.append("rslora")
  header = f"{kind} ({', '.join(details)})" if details else kind
  parts = [header]
  if adapter.base_model_name_or_path:
    parts.append(f"base={adapter.base_model_name_or_path}")
  if adapter.matched_full_modules > 0:
    parts.append(
      f"{adapter.matched_full_modules} modules, "
      f"+{_format_count(adapter.estimated_trainable_params)} "
      f"({_format_bytes(adapter.estimated_trainable_bytes)})"
    )
  if adapter.adapter_safetensors_bytes is not None:
    parts.append(f"file={_format_bytes(adapter.adapter_safetensors_bytes)}")
  return " | ".join(parts)


def _build_layer_group_attributes(ir: GraphIR) -> dict[str, dict[str, str]]:
  """Builds Model Explorer groupNodeAttributes for root graph info and folded layers."""
  root_attrs: dict[str, str] = {
    "model_id": ir.model.model_id,
    "model_type": ir.model.model_type,
    "component": ir.model.component,
    "dtype": ir.model.dtype,
    "mode": ir.trace.mode,
    "granularity": ir.trace.granularity,
    "traced_layers": (
      f"{ir.layer_folding.traced_num_layers} / {ir.layer_folding.original_num_layers}"
    ),
    "traced_params": (
      f"{_format_count(ir.summary.traced_param_count)} "
      f"({_format_bytes(ir.summary.traced_param_bytes)})"
    ),
    "full_params": (
      f"{_format_count(ir.summary.full_param_count)} "
      f"({_format_bytes(ir.summary.full_param_bytes)}) in {ir.model.component} component"
    ),
  }
  if ir.summary.seq2seq_params is not None:
    root_attrs["parent_unique_params"] = str(ir.summary.seq2seq_params.unique)
  if ir.summary.full_flops > 0:
    root_attrs["full_flops"] = _format_flops(ir.summary.full_flops)
    root_attrs["traced_flops"] = _format_flops(ir.summary.traced_flops)
  if ir.summary.traced_activation_bytes > 0:
    root_attrs["traced_activation_bytes"] = _format_bytes(
      ir.summary.traced_activation_bytes
    )
  if ir.model.quantization is not None:
    root_attrs["quantization"] = format_quantization_summary(ir.model.quantization)
    if ir.summary.estimated_quantized_param_bytes is not None:
      root_attrs["estimated_quantized_size"] = _format_bytes(
        ir.summary.estimated_quantized_param_bytes
      )
  if ir.enrichment is not None:
    enr = ir.enrichment
    root_attrs["repo_kind"] = enr.repo_kind
    if enr.pipeline_class:
      root_attrs["pipeline_class"] = enr.pipeline_class
    if enr.files_loaded:
      root_attrs["files_loaded"] = ", ".join(enr.files_loaded[:8])
    if enr.safetensors is not None:
      root_attrs["checkpoint"] = format_safetensors_summary(enr.safetensors)
      if enr.safetensors.extra_key_prefixes:
        extra_str = ", ".join(
          f"{k} ({v})" for k, v in list(enr.safetensors.extra_key_prefixes.items())[:6]
        )
        root_attrs["checkpoint_extra_layers"] = extra_str
      if enr.safetensors.lm_head_tied is not None:
        root_attrs["lm_head_tied"] = str(enr.safetensors.lm_head_tied)
    if enr.preprocessor is not None:
      root_attrs["preprocessor"] = format_preprocessor_summary(enr.preprocessor)
    if enr.video_preprocessor is not None:
      root_attrs["video_preprocessor"] = format_preprocessor_summary(
        enr.video_preprocessor
      )
    if enr.tokenizer is not None:
      tok_summary = format_tokenizer_summary(enr.tokenizer)
      if tok_summary:
        root_attrs["tokenizer"] = tok_summary
    if enr.generation is not None:
      gen_summary = format_generation_summary(enr.generation)
      if gen_summary:
        root_attrs["generation"] = gen_summary
    if enr.adapter is not None:
      root_attrs["adapter"] = format_adapter_summary(enr.adapter)
      if enr.adapter.target_modules:
        root_attrs["adapter_targets"] = ", ".join(enr.adapter.target_modules[:12])
  group_attrs: dict[str, dict[str, str]] = {"": root_attrs}

  # Match actual layer group prefix present in node namespaces (e.g. "model/layers.0").
  layer_ns_by_key: dict[tuple[str, int], list[str]] = collections.defaultdict(list)
  layer_ns_by_idx: dict[int, str] = {}
  for node in ir.nodes:
    matched = match_folded_layer_namespace(node.namespace)
    if matched is not None:
      idx, group_ns, token = matched
      candidates = layer_ns_by_key[(token, idx)]
      if group_ns not in candidates:
        candidates.append(group_ns)
      layer_ns_by_idx.setdefault(idx, group_ns)

  for mapping in ir.layer_folding.mappings:
    parent_hint, prefix_tok = _mapping_path_and_token(mapping.archetype)
    ns: str | None = None
    if parent_hint is not None and prefix_tok is not None:
      for cand in layer_ns_by_key.get((prefix_tok, mapping.traced_layer_idx), ()):
        if parent_hint in cand:
          ns = cand
          break
    elif prefix_tok is not None:
      cands = layer_ns_by_key.get((prefix_tok, mapping.traced_layer_idx))
      ns = cands[0] if cands else layer_ns_by_idx.get(mapping.traced_layer_idx)
    else:
      ns = layer_ns_by_idx.get(mapping.traced_layer_idx)
    if ns is None:
      continue
    group_attrs[ns] = {
      "archetype": mapping.archetype,
      "repeat_count": str(mapping.repeat_count),
      "original_layers": _format_index_ranges(mapping.original_layer_indices),
    }

  return group_attrs


def ir_to_model_explorer_graph(ir: GraphIR, graph_id: str | None = None) -> dict[str, Any]:
  """Converts a single GraphIR into one Model Explorer Graph dict."""
  incoming_by_dst: dict[str, list[Edge]] = collections.defaultdict(list)
  for edge in ir.edges:
    incoming_by_dst[edge.dst_node].append(edge)

  weights_by_id = {w.id: w for w in ir.weights}
  me_nodes: list[dict[str, Any]] = []
  for node in ir.nodes:
    attrs: list[dict[str, str]] = [
      {"key": "op", "value": node.op},
      {"key": "kind", "value": node.kind},
    ]
    if node.module_class:
      attrs.append({"key": "module_class", "value": node.module_class})
    if node.source_file:
      src_val = (
        f"{node.source_file}:{node.source_line}"
        if node.source_line
        else node.source_file
      )
      attrs.append({"key": "source", "value": src_val})
    for k, v in node.attrs.items():
      attrs.append({"key": k, "value": v})
    if node.flops > 0:
      attrs.append({
        "key": "flops",
        "value": f"{node.flops:,} ({_format_flops(node.flops)})",
      })
    if node.activation_bytes > 0:
      attrs.append({
        "key": "activation_bytes",
        "value": f"{node.activation_bytes:,} ({_format_bytes(node.activation_bytes)})",
      })

    # Attach non-activation weight/buffer summary entries as quick-view attrs too.
    for inp in node.inputs:
      if inp.role != "activation":
        short_name = inp.name.rsplit(".", 1)[-1]
        val = f"{inp.name} {inp.dtype}{inp.shape}"
        w_spec = weights_by_id.get(inp.weight_id) if inp.weight_id else None
        if w_spec is not None and w_spec.checkpoint_dtype:
          val += f" [ckpt:{w_spec.checkpoint_dtype}]"
        attrs.append({
          "key": f"{inp.role}:{short_name}",
          "value": val,
        })

    inputs_meta = [
      {
        "id": str(i),
        "attrs": [
          {"key": "tensor_name", "value": t.name},
          {"key": "tensor_shape", "value": f"{t.dtype}{t.shape}"},
          {"key": "role", "value": t.role},
        ],
      }
      for i, t in enumerate(node.inputs)
    ]

    outputs_meta = [
      {
        "id": str(i),
        "attrs": [
          {"key": "tensor_name", "value": t.name},
          {"key": "tensor_shape", "value": f"{t.dtype}{t.shape}"},
        ],
      }
      for i, t in enumerate(node.outputs)
    ]

    incoming_edges = [
      {
        "sourceNodeId": edge.src_node,
        "sourceNodeOutputId": str(edge.src_port),
        "targetNodeInputId": str(edge.dst_port),
      }
      for edge in incoming_by_dst.get(node.id, [])
    ]

    me_node: dict[str, Any] = {
      "id": node.id,
      "label": node.label,
      "namespace": node.namespace,
      "attrs": attrs,
      "incomingEdges": incoming_edges,
      "inputsMetadata": inputs_meta,
      "outputsMetadata": outputs_meta,
    }
    style: dict[str, str] = {}
    bg = _node_bg_color(node)
    if bg is not None:
      style["backgroundColor"] = bg
    if "adapter" in node.attrs:
      style["borderColor"] = "#6a1b9a"
    if style:
      me_node["style"] = style
    me_nodes.append(me_node)

  return {
    "id": graph_id or _graph_id(ir),
    "nodes": me_nodes,
    "groupNodeAttributes": _build_layer_group_attributes(ir),
    "layoutConfigs": {"keepLayersWithASingleChild": True},
  }


def _unique_graph_ids(ir_list: list[GraphIR]) -> list[str]:
  base_ids = [_graph_id(ir) for ir in ir_list]
  counts = collections.Counter(base_ids)
  seen: collections.Counter[str] = collections.Counter()
  resolved: list[str] = []
  for ir, gid in zip(ir_list, base_ids, strict=True):
    if counts[gid] == 1:
      resolved.append(gid)
      continue
    candidate = f"{ir.model.component}_{ir.trace.mode}_{ir.trace.granularity}"
    seen[candidate] += 1
    if seen[candidate] == 1:
      resolved.append(candidate)
    else:
      resolved.append(f"{candidate}_{seen[candidate]}")
  return resolved


def to_model_explorer_collection(
  irs: GraphIR | list[GraphIR],
  label: str | None = None,
) -> dict[str, Any]:
  """Builds a Model Explorer GraphCollection dict from one or more GraphIRs."""
  ir_list = [irs] if isinstance(irs, GraphIR) else list(irs)
  if not ir_list:
    raise ValueError("At least one GraphIR is required to build a GraphCollection.")
  collection_label = label or ir_list[0].model.model_id.replace("/", "_")
  graph_ids = _unique_graph_ids(ir_list)
  return {
    "label": collection_label,
    "graphs": [
      ir_to_model_explorer_graph(ir, graph_id=gid)
      for ir, gid in zip(ir_list, graph_ids, strict=True)
    ],
  }


def to_graph_ir_json(ir: GraphIR, indent: int | None = 2) -> str:
  """Serializes GraphIR to a JSON string (PyO3/serde friendly)."""
  return ir.model_dump_json(indent=indent)


def to_model_explorer_json(
  irs: GraphIR | list[GraphIR],
  *,
  label: str | None = None,
  indent: int | None = 2,
) -> str:
  """Serializes one or more GraphIRs to a Model Explorer GraphCollection JSON string."""
  payload = to_model_explorer_collection(irs, label=label)
  return json.dumps(payload, indent=indent, ensure_ascii=False)


def write_graph_ir(ir: GraphIR, path: str | Path, indent: int | None = 2) -> Path:
  """Writes GraphIR JSON to disk, creating parent directories if needed."""
  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(to_graph_ir_json(ir, indent=indent), encoding="utf-8")
  return out


def write_model_explorer(
  irs: GraphIR | list[GraphIR],
  path: str | Path,
  *,
  label: str | None = None,
  indent: int | None = 2,
) -> Path:
  """Writes Model Explorer GraphCollection JSON to disk."""
  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(
    to_model_explorer_json(irs, label=label, indent=indent),
    encoding="utf-8",
  )
  return out


def to_model_explorer_node_data(
  irs: GraphIR | list[GraphIR],
  *,
  metric: NodeDataMetric = "flops",
  name: str | None = None,
) -> dict[str, Any]:
  """Builds a Model Explorer ModelNodeData dict indexed by graph_id for heatmap overlays."""
  ir_list = [irs] if isinstance(irs, GraphIR) else list(irs)
  if not ir_list:
    raise ValueError("At least one GraphIR is required to build NodeData.")
  if metric == "flops":
    display_name = name or "FLOPs"
  elif metric == "activation_bytes":
    display_name = name or "Activation Bytes"
  else:
    raise ValueError(f"Unsupported NodeData metric: {metric}")

  graphs_data: dict[str, Any] = {}
  graph_ids = _unique_graph_ids(ir_list)
  for ir, gid in zip(ir_list, graph_ids, strict=True):
    results: dict[str, dict[str, int]] = {}
    for node in ir.nodes:
      if node.kind != "op":
        continue
      val = node.flops if metric == "flops" else node.activation_bytes
      if val > 0:
        results[node.id] = {"value": val}
    graphs_data[gid] = {
      "name": display_name,
      "results": results,
      "gradient": list(_HEATMAP_GRADIENT),
    }
  return graphs_data


def to_model_explorer_node_data_json(
  irs: GraphIR | list[GraphIR],
  *,
  metric: NodeDataMetric = "flops",
  name: str | None = None,
  indent: int | None = 2,
) -> str:
  """Serializes Model Explorer NodeData heatmap overlay JSON."""
  payload = to_model_explorer_node_data(irs, metric=metric, name=name)
  return json.dumps(payload, indent=indent, ensure_ascii=False)


def write_model_explorer_node_data(
  irs: GraphIR | list[GraphIR],
  path: str | Path,
  *,
  metric: NodeDataMetric = "flops",
  name: str | None = None,
  indent: int | None = 2,
) -> Path:
  """Writes Model Explorer NodeData JSON to disk."""
  out = Path(path)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(
    to_model_explorer_node_data_json(irs, metric=metric, name=name, indent=indent),
    encoding="utf-8",
  )
  return out
