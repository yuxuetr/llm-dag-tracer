"""Versioned Graph IR schema for Hugging Face LLM architecture DAGs.

Designed as a clean, language-agnostic JSON contract that can be consumed
directly from Python or deserialized in Rust (`serde`) via PyO3 FFI.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1

TensorRole = Literal["activation", "weight", "buffer", "constant"]
WeightKind = Literal["param", "buffer", "constant"]
NodeKind = Literal["input", "op", "output"]
Granularity = Literal["module", "aten"]
TraceMode = Literal["prefill", "decode"]
ExportStrategy = Literal["export_non_strict", "export_strict", "draft_export"]

_DTYPE_BYTES: dict[str, float] = {
  "float64": 8,
  "double": 8,
  "complex64": 8,
  "complex128": 16,
  "float32": 4,
  "float": 4,
  "int64": 8,
  "long": 8,
  "uint64": 8,
  "int32": 4,
  "int": 4,
  "uint32": 4,
  "float16": 2,
  "half": 2,
  "bfloat16": 2,
  "int16": 2,
  "short": 2,
  "uint16": 2,
  "int8": 1,
  "uint8": 1,
  "bool": 1,
  "float8_e4m3fn": 1,
  "float8_e5m2": 1,
  "float8_e4m3fnuz": 1,
  "float8_e5m2fnuz": 1,
  "int4": 0.5,
  "uint4": 0.5,
}


def normalize_dtype(dtype: Any) -> str:
  """Normalizes a torch.dtype or string into a compact dtype label."""
  return str(dtype).removeprefix("torch.")


def tensor_numel(shape: list[int]) -> int:
  """Returns exact element count for static shapes, or 0 if dynamic/empty."""
  if not shape:
    return 1
  total = 1
  for dim in shape:
    if dim < 0:
      return 0
    total *= dim
  return total


def tensor_bytes(shape: list[int], dtype: str) -> int:
  """Computes byte storage size for a tensor shape and dtype."""
  numel = tensor_numel(shape)
  itemsize = _DTYPE_BYTES.get(normalize_dtype(dtype), 4)
  return int(numel * itemsize)


class TensorSpec(BaseModel):
  """Exact tensor specification for an operator input/output or graph boundary."""

  name: str
  shape: list[int]
  dtype: str
  role: TensorRole = "activation"
  weight_id: str | None = None
  source_node_id: str | None = None
  source_output_index: int | None = None


class WeightSpec(BaseModel):
  """Parameter, buffer, or constant tensor referenced by the traced graph."""

  id: str
  fqn: str
  kind: WeightKind
  shape: list[int]
  dtype: str
  numel: int
  bytes: int


class OpNode(BaseModel):
  """Single node in the DAG (graph input, operator/collapsed leaf module, or output)."""

  id: str
  kind: NodeKind
  op: str
  label: str
  namespace: str = ""
  module_class: str | None = None
  fx_name: str = ""
  source_file: str = ""
  source_line: int = 0
  inputs: list[TensorSpec] = Field(default_factory=list)
  outputs: list[TensorSpec] = Field(default_factory=list)
  attrs: dict[str, str] = Field(default_factory=dict)
  flops: int = 0
  activation_bytes: int = 0


class Edge(BaseModel):
  """Directed dataflow edge connecting a producer output port to a consumer input port."""

  src_node: str
  src_port: int
  dst_node: str
  dst_port: int
  shape: list[int]
  dtype: str
  name: str = ""


class LayerGroupMapping(BaseModel):
  """Maps a single traced representative layer back to all matching layers in the full model."""

  traced_layer_idx: int
  archetype: str
  original_layer_indices: list[int]
  repeat_count: int


class LayerFoldingInfo(BaseModel):
  """Describes whether repeated Transformer layers were folded during tracing."""

  folded: bool
  original_num_layers: int
  traced_num_layers: int
  mappings: list[LayerGroupMapping] = Field(default_factory=list)


class QuantizationInfo(BaseModel):
  """Structured summary of Hugging Face quantization_config (FP8/AWQ/GPTQ/BnB/etc.)."""

  quant_method: str
  bits: int | None = None
  fmt: str | None = None
  activation_scheme: str | None = None
  group_size: int | None = None
  weight_block_size: list[int] | None = None
  modules_to_not_convert: list[str] = Field(default_factory=list)
  raw: dict[str, Any] = Field(default_factory=dict)


class ModelMetadata(BaseModel):
  """Architecture summary extracted from Hugging Face config.json."""

  model_id: str
  model_type: str
  architectures: list[str] = Field(default_factory=list)
  component: str = "text"
  dtype: str = "bfloat16"
  vocab_size: int | None = None
  hidden_size: int | None = None
  num_hidden_layers: int | None = None
  num_attention_heads: int | None = None
  num_key_value_heads: int | None = None
  head_dim: int | None = None
  intermediate_size: int | None = None
  num_experts: int | None = None
  num_experts_per_tok: int | None = None
  layer_types: list[str] = Field(default_factory=list)
  quantization: QuantizationInfo | None = None


class TraceConfig(BaseModel):
  """Exact tracing parameters and strategy used to capture the DAG."""

  mode: TraceMode = "prefill"
  granularity: Granularity = "module"
  batch_size: int = 1
  seq_len: int = 16
  cache_len: int = 0
  fold_layers: bool = True
  export_strategy: ExportStrategy = "export_non_strict"
  warnings: list[str] = Field(default_factory=list)


class GraphSummary(BaseModel):
  """Aggregate graph, parameter, and operator statistics."""

  num_nodes: int
  num_ops: int
  num_edges: int
  traced_param_count: int
  traced_param_bytes: int
  full_param_count: int
  full_param_bytes: int
  estimated_quantized_param_bytes: int | None = None
  traced_flops: int = 0
  full_flops: int = 0
  traced_activation_bytes: int = 0
  full_activation_bytes: int = 0
  op_counts: dict[str, int] = Field(default_factory=dict)


class GraphIR(BaseModel):
  """Top-level architecture DAG and shape IR produced by llm-dag-tracer."""

  schema_version: int = SCHEMA_VERSION
  model: ModelMetadata
  trace: TraceConfig
  layer_folding: LayerFoldingInfo
  summary: GraphSummary
  inputs: list[TensorSpec] = Field(default_factory=list)
  outputs: list[TensorSpec] = Field(default_factory=list)
  weights: list[WeightSpec] = Field(default_factory=list)
  nodes: list[OpNode] = Field(default_factory=list)
  edges: list[Edge] = Field(default_factory=list)
