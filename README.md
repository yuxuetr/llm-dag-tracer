# llm-dag-tracer

Zero-weight Hugging Face LLM architecture DAG and per-operator tensor shape/dtype extractor.

## Features

- **Zero Weight Download**: Instantiates models from `config.json` only using `init_params_on_meta()` (parameters on `meta`, small buffers like RoPE `inv_freq` initialized cleanly) and preserves native `dtype` and full model widths.
- **Representative Layer Folding**: Keeps real `hidden_size` / `num_heads` / `intermediate_size` / `num_experts` while folding repeated homogeneous or periodic layer patterns for fast tracing, recording exact `layer_folding` maps and full-model parameter counts (or `--no-fold-layers` to trace every layer).
- **Exact Per-Operator I/O Shapes**: Extracts every op's `inputs[]` and `outputs[]` with exact `shape`, `dtype`, and `role` (`activation` / `weight` / `buffer`), module `namespace`, and source `file:line`.
- **Dual Granularity**: Defaults to `module` (collapses leaf `Linear` / `Embedding` / `Conv1d` ops), or `--granularity aten` for raw ATen ops.
- **Dual Output Formats**:
  - `graph_ir.json`: Clean, versioned, PyO3/Rust `serde`-friendly JSON contract.
  - `model_explorer.json`: Directly openable in Google AI Edge Model Explorer (with both `inputsMetadata` and `outputsMetadata`).

## Quick Start

```bash
uv sync --extra dev

# Trace a Hugging Face repo ID (downloads config.json only)
uv run llm-dag-tracer extract Qwen/Qwen2.5-7B-Instruct -o out/qwen25_7b

# Trace from a local config.json (offline, zero network)
uv run llm-dag-tracer extract ./config.json -o out/local_model --mode prefill --seq-len 16

# Trace decode step with meta KV cache & raw ATen granularity
uv run llm-dag-tracer extract Qwen/Qwen2.5-7B-Instruct -o out/qwen_decode \
  --mode decode --cache-len 128 --granularity aten
```

## PyO3 / Python API

```python
from llm_dag_tracer import extract_graph, extract_graph_json

# Pure string-out interface for Rust/PyO3 FFI callers
ir_json: str = extract_graph_json("Qwen/Qwen2.5-7B-Instruct", mode="prefill", seq_len=16)
```
