"""Zero-weight Hugging Face LLM architecture DAG and per-op shape tracer.

Public functions (`extract_graph`, `extract_graph_json`,
`extract_model_explorer_json`) are pure data-in / data-out with zero global
state so Rust/PyO3 callers can invoke them directly and deserialize via serde.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from transformers import PretrainedConfig

from llm_dag_tracer.exporter import (
  NodeDataMetric,
  to_graph_ir_json,
  to_model_explorer_collection,
  to_model_explorer_json,
  to_model_explorer_node_data,
  to_model_explorer_node_data_json,
  write_graph_ir,
  write_model_explorer,
  write_model_explorer_node_data,
)
from llm_dag_tracer.meta_loader import (
  ComponentKind,
  list_traceable_components,
  load_config_json,
)
from llm_dag_tracer.repo_probe import RepoProbeResult, probe_repository
from llm_dag_tracer.schema import (
  SCHEMA_VERSION,
  AdapterInfo,
  CheckpointWeightStatus,
  Edge,
  GenerationInfo,
  Granularity,
  GraphIR,
  GraphSummary,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  OpNode,
  PreprocessorInfo,
  QuantizationInfo,
  RepoEnrichment,
  RepoKind,
  SafetensorsAudit,
  SafetensorsDtypeStat,
  TensorSpec,
  TokenizerInfo,
  TraceConfig,
  TraceMode,
  WeightSpec,
)
from llm_dag_tracer.tracer import trace_components, trace_model

__version__ = "0.7.0"

__all__ = [
  "SCHEMA_VERSION",
  "AdapterInfo",
  "CheckpointWeightStatus",
  "Edge",
  "GenerationInfo",
  "Granularity",
  "GraphIR",
  "GraphSummary",
  "LayerFoldingInfo",
  "LayerGroupMapping",
  "ModelMetadata",
  "NodeDataMetric",
  "OpNode",
  "PreprocessorInfo",
  "QuantizationInfo",
  "RepoEnrichment",
  "RepoKind",
  "RepoProbeResult",
  "SafetensorsAudit",
  "SafetensorsDtypeStat",
  "TensorSpec",
  "TokenizerInfo",
  "TraceConfig",
  "TraceMode",
  "WeightSpec",
  "extract_components",
  "extract_components_model_explorer_json",
  "extract_from_config_json",
  "extract_graph",
  "extract_graph_json",
  "extract_model_explorer_json",
  "graph_ir_json_schema",
  "list_traceable_components",
  "probe_repository",
  "to_graph_ir_json",
  "to_model_explorer_collection",
  "to_model_explorer_json",
  "to_model_explorer_node_data",
  "to_model_explorer_node_data_json",
  "trace_components",
  "trace_model",
  "write_graph_ir",
  "write_model_explorer",
  "write_model_explorer_node_data",
]


def extract_graph(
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
  """Extracts a lossless GraphIR with exact per-op input/output shapes."""
  return trace_model(
    model_source,
    mode=mode,
    component=component,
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


def extract_graph_json(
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
  indent: int | None = None,
) -> str:
  """Pure string-out API for PyO3 / FFI callers returning GraphIR JSON."""
  ir = extract_graph(
    model_source,
    mode=mode,
    component=component,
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
  return to_graph_ir_json(ir, indent=indent)


def extract_model_explorer_json(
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
  indent: int | None = None,
) -> str:
  """Pure string-out API returning Model Explorer GraphCollection JSON."""
  ir = extract_graph(
    model_source,
    mode=mode,
    component=component,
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
  return to_model_explorer_json(ir, indent=indent)


def extract_components(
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
  """Extracts GraphIRs for all (or selected) sub-components of a composite model."""
  return trace_components(
    model_source,
    components=components,
    mode=mode,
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


def extract_components_model_explorer_json(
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
  indent: int | None = None,
) -> str:
  """Exports multiple sub-components into a single Model Explorer GraphCollection JSON."""
  irs = extract_components(
    model_source,
    components=components,
    mode=mode,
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
  return to_model_explorer_json(irs, indent=indent)


def extract_from_config_json(
  config_json: str,
  *,
  model_id: str | None = None,
  mode: TraceMode = "prefill",
  component: ComponentKind = "text",
  granularity: Granularity = "module",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 128,
  fold_layers: bool = True,
  dtype: str | None = None,
  attn_implementation: str = "sdpa",
  output_format: Literal["ir", "model_explorer"] = "ir",
  indent: int | None = None,
) -> str:
  """Pure string-in / string-out API for PyO3 callers passing raw config.json text."""
  cfg, _ = load_config_json(config_json, model_id=model_id)
  ir = extract_graph(
    cfg,
    mode=mode,
    component=component,
    granularity=granularity,
    batch_size=batch_size,
    seq_len=seq_len,
    cache_len=cache_len,
    fold_layers=fold_layers,
    dtype=dtype,
    attn_implementation=attn_implementation,
  )
  if output_format == "model_explorer":
    return to_model_explorer_json(ir, indent=indent)
  if output_format == "ir":
    return to_graph_ir_json(ir, indent=indent)
  raise ValueError(f"Unsupported output_format: {output_format}")


def graph_ir_json_schema(indent: int | None = 2) -> str:
  """Returns the JSON Schema string for GraphIR (for Rust/TypeScript codegen & validation)."""
  return json.dumps(GraphIR.model_json_schema(), indent=indent, ensure_ascii=False)
