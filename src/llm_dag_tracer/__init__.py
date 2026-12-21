"""Zero-weight Hugging Face LLM architecture DAG and per-op shape tracer.

Public functions (`extract_graph`, `extract_graph_json`,
`extract_model_explorer_json`) are pure data-in / data-out with zero global
state so Rust/PyO3 callers can invoke them directly and deserialize via serde.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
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
  BuiltinArchFamily,
  ComponentKind,
  config_dict_from_json,
  init_params_on_meta,
  list_builtin_architectures,
  list_traceable_components,
  load_config_json,
  move_buffers_to_meta,
  resolve_builtin_arch_config,
)
from llm_dag_tracer.repo_probe import (
  RepoProbeResult,
  parse_modelscope_source,
  probe_repository,
  probe_repository_report,
  repo_session_scope,
)
from llm_dag_tracer.schema import (
  SCHEMA_VERSION,
  AdapterInfo,
  BufferStats,
  CheckpointWeightStatus,
  Edge,
  ExtraLayerStat,
  GenerationInfo,
  Granularity,
  GraphIR,
  GraphSummary,
  KvCacheKind,
  KvCacheSummary,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  OpNode,
  ParamBreakdown,
  PreprocessorInfo,
  QuantizationInfo,
  RepoEnrichment,
  RepoKind,
  SafetensorsAudit,
  SafetensorsDtypeStat,
  Seq2SeqParams,
  TensorSpec,
  TokenizerInfo,
  TraceConfig,
  TraceMode,
  WeightCoverage,
  WeightSpec,
)
from llm_dag_tracer.tracer import (
  discover_components,
  trace_components,
  trace_model,
  trace_nn_module,
)

__version__ = "0.18.0"

__all__ = [
  "SCHEMA_VERSION",
  "AdapterInfo",
  "BufferStats",
  "BuiltinArchFamily",
  "CheckpointWeightStatus",
  "Edge",
  "ExtraLayerStat",
  "GenerationInfo",
  "Granularity",
  "GraphIR",
  "GraphSummary",
  "KvCacheKind",
  "KvCacheSummary",
  "LayerFoldingInfo",
  "LayerGroupMapping",
  "ModelMetadata",
  "NodeDataMetric",
  "OpNode",
  "ParamBreakdown",
  "PreprocessorInfo",
  "QuantizationInfo",
  "RepoEnrichment",
  "RepoKind",
  "RepoProbeResult",
  "SafetensorsAudit",
  "SafetensorsDtypeStat",
  "Seq2SeqParams",
  "TensorSpec",
  "TokenizerInfo",
  "TraceConfig",
  "TraceMode",
  "WeightCoverage",
  "WeightSpec",
  "discover_components",
  "discover_components_json",
  "extract_bundle",
  "extract_components",
  "extract_components_model_explorer_json",
  "extract_from_config_json",
  "extract_graph",
  "extract_graph_json",
  "extract_model_explorer_json",
  "graph_ir_json_schema",
  "init_params_on_meta",
  "list_builtin_architectures",
  "list_builtin_architectures_json",
  "list_traceable_components",
  "load_config_json",
  "move_buffers_to_meta",
  "parse_modelscope_source",
  "probe_repository",
  "probe_repository_report",
  "probe_repository_report_json",
  "resolve_builtin_arch_config",
  "to_graph_ir_json",
  "to_model_explorer_collection",
  "to_model_explorer_json",
  "to_model_explorer_node_data",
  "to_model_explorer_node_data_json",
  "trace_components",
  "trace_model",
  "trace_nn_module",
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
  cfg = config_dict_from_json(config_json, model_id=model_id)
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
  ir.model.config_sources["raw_config_sha256"] = hashlib.sha256(config_json.encode()).hexdigest()
  if output_format == "model_explorer":
    return to_model_explorer_json(ir, indent=indent)
  if output_format == "ir":
    return to_graph_ir_json(ir, indent=indent)
  raise ValueError(f"Unsupported output_format: {output_format}")


def discover_components_json(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  base_model: str | Path | None = None,
  trust_remote_code: bool = False,
  indent: int | None = None,
) -> str:
  """Pure string-out API returning repo classification and traceable components JSON."""
  info = discover_components(
    model_source,
    base_model=base_model,
    trust_remote_code=trust_remote_code,
    require_optional_deps=False,
  )
  return json.dumps(info, indent=indent, ensure_ascii=False)


def probe_repository_report_json(
  model_source: str | Path,
  *,
  base_model: str | Path | None = None,
  all_shards: bool = False,
  trust_remote_code: bool = False,
  indent: int | None = None,
) -> str:
  """Pure string-out API returning zero-weight repository inspection report JSON."""
  report = probe_repository_report(
    model_source,
    base_model=base_model,
    all_shards=all_shards,
    trust_remote_code=trust_remote_code,
  )
  return json.dumps(report, indent=indent, ensure_ascii=False)


def list_builtin_architectures_json(
  family: BuiltinArchFamily = "all",
  *,
  indent: int | None = None,
) -> str:
  """Pure string-out API returning built-in `transformers` architectures as JSON."""
  return json.dumps(
    list_builtin_architectures(family=family),
    indent=indent,
    ensure_ascii=False,
  )


def extract_bundle(
  model_source: str | Path | dict[str, Any] | PretrainedConfig | None = None,
  *,
  config_json: str | None = None,
  arch: str | None = None,
  model_id: str | None = None,
  modes: Sequence[TraceMode] = ("prefill",),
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
  include_model_explorer: bool = True,
  include_node_data: bool = False,
  ir_indent: int | None = None,
  indent: int | None = 2,
) -> dict[str, Any]:
  """Single-pass tracer returning GraphIR JSON list plus optional Model Explorer/NodeData JSON."""
  provided = sum(x is not None for x in (model_source, config_json, arch))
  if provided != 1:
    raise ValueError("Specify exactly one of `model_source`, `config_json`, or `arch`.")
  mode_list = list(modes)
  if not mode_list:
    raise ValueError("`modes` must contain at least one TraceMode ('prefill' or 'decode').")
  for mode in mode_list:
    if mode not in ("prefill", "decode"):
      raise ValueError(f"Unsupported trace mode: {mode!r}")

  effective_source: str | Path | dict[str, Any] | PretrainedConfig
  effective_enrich = enrich
  if config_json is not None:
    effective_source = config_dict_from_json(config_json, model_id=model_id)
    effective_enrich = False
  elif arch is not None:
    cfg, _ = resolve_builtin_arch_config(arch, model_id=model_id)
    effective_source = cfg
    effective_enrich = False
  else:
    assert model_source is not None
    effective_source = model_source

  traced_irs: list[GraphIR] = []
  with repo_session_scope():
    for mode in mode_list:
      if component == "all":
        batch_irs = trace_components(
          effective_source,
          mode=mode,
          granularity=granularity,
          batch_size=batch_size,
          seq_len=seq_len,
          cache_len=cache_len,
          fold_layers=fold_layers,
          dtype=dtype,
          attn_implementation=attn_implementation,
          trust_remote_code=trust_remote_code,
          enrich=effective_enrich,
          all_shards=all_shards,
          base_model=base_model,
          height=height,
          width=width,
          num_frames=num_frames,
        )
      else:
        batch_irs = [
          trace_model(
            effective_source,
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
            enrich=effective_enrich,
            all_shards=all_shards,
            base_model=base_model,
            height=height,
            width=width,
            num_frames=num_frames,
          )
        ]
      traced_irs.extend(batch_irs)

  if config_json is not None:
    digest = hashlib.sha256(config_json.encode()).hexdigest()
    for ir in traced_irs:
      ir.model.config_sources["raw_config_sha256"] = digest

  return {
    "irs_json": [to_graph_ir_json(ir, indent=ir_indent) for ir in traced_irs],
    "model_explorer_json": (
      to_model_explorer_json(traced_irs, indent=indent) if include_model_explorer else None
    ),
    "node_data_flops_json": (
      to_model_explorer_node_data_json(traced_irs, metric="flops", indent=indent)
      if include_node_data
      else None
    ),
    "node_data_activation_bytes_json": (
      to_model_explorer_node_data_json(traced_irs, metric="activation_bytes", indent=indent)
      if include_node_data
      else None
    ),
  }


def graph_ir_json_schema(indent: int | None = 2) -> str:
  """Returns the JSON Schema string for GraphIR (for Rust/TypeScript codegen & validation)."""
  return json.dumps(GraphIR.model_json_schema(), indent=indent, ensure_ascii=False)
