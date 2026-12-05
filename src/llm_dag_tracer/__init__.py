"""Zero-weight Hugging Face LLM architecture DAG and per-op shape tracer.

Public functions (`extract_graph`, `extract_graph_json`,
`extract_model_explorer_json`) are pure data-in / data-out with zero global
state so Rust/PyO3 callers can invoke them directly and deserialize via serde.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import PretrainedConfig

from llm_dag_tracer.exporter import (
  to_graph_ir_json,
  to_model_explorer_collection,
  to_model_explorer_json,
  write_graph_ir,
  write_model_explorer,
)
from llm_dag_tracer.meta_loader import ComponentKind
from llm_dag_tracer.schema import (
  SCHEMA_VERSION,
  Edge,
  Granularity,
  GraphIR,
  GraphSummary,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  OpNode,
  QuantizationInfo,
  TensorSpec,
  TraceConfig,
  TraceMode,
  WeightSpec,
)
from llm_dag_tracer.tracer import trace_model

__version__ = "0.1.0"

__all__ = [
  "SCHEMA_VERSION",
  "Edge",
  "Granularity",
  "GraphIR",
  "GraphSummary",
  "LayerFoldingInfo",
  "LayerGroupMapping",
  "ModelMetadata",
  "OpNode",
  "QuantizationInfo",
  "TensorSpec",
  "TraceConfig",
  "TraceMode",
  "WeightSpec",
  "extract_graph",
  "extract_graph_json",
  "extract_model_explorer_json",
  "to_graph_ir_json",
  "to_model_explorer_collection",
  "to_model_explorer_json",
  "trace_model",
  "write_graph_ir",
  "write_model_explorer",
]


def extract_graph(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  mode: TraceMode = "prefill",
  component: ComponentKind = "text",
  granularity: Granularity = "module",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 128,
  fold_layers: bool = True,
  dtype: str | None = None,
  attn_implementation: str = "sdpa",
  trust_remote_code: bool = False,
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
  )


def extract_graph_json(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  mode: TraceMode = "prefill",
  component: ComponentKind = "text",
  granularity: Granularity = "module",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 128,
  fold_layers: bool = True,
  dtype: str | None = None,
  attn_implementation: str = "sdpa",
  trust_remote_code: bool = False,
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
  )
  return to_graph_ir_json(ir, indent=indent)


def extract_model_explorer_json(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  mode: TraceMode = "prefill",
  component: ComponentKind = "text",
  granularity: Granularity = "module",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 128,
  fold_layers: bool = True,
  dtype: str | None = None,
  attn_implementation: str = "sdpa",
  trust_remote_code: bool = False,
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
  )
  return to_model_explorer_json(ir, indent=indent)
