# llm-dag-tracer

Zero-weight Hugging Face LLM architecture DAG and per-operator tensor shape/dtype extractor.

## Features

- **Zero Weight Download**: Instantiates models from `config.json` only using `init_params_on_meta()` (parameters on `meta`, small buffers like RoPE `inv_freq` initialized cleanly) and preserves native `dtype` and full model widths.
- **Representative Layer Folding**: Keeps real `hidden_size` / `num_heads` / `intermediate_size` / `num_experts` while folding repeated homogeneous or periodic layer patterns for fast tracing, recording exact `layer_folding` maps and full-model parameter counts (or `--no-fold-layers` to trace every layer).
- **Exact Per-Operator I/O Shapes**: Extracts every op's `inputs[]` and `outputs[]` with exact `shape`, `dtype`, and `role` (`activation` / `weight` / `buffer`), module `namespace`, and source `file:line`.
- **Dual Granularity**: Defaults to `module` (collapses leaf `Linear` / `Embedding` / `Conv1d` / `Conv2d` / `Conv3d` ops), or `--granularity aten` for raw ATen ops.
- **Broad Architecture Coverage**: Supports GQA/MQA, MoE (`batched_mm`), MLA compressed-latent Decode cache (DeepSeek-V2/V3), hybrid Linear-Attention/SSM Decode states (Qwen3.5 GatedDeltaNet), dynamic-resolution NaViT Vision towers (Qwen2.5-VL / Qwen3-VL / Qwen3.5), and `quantization_config` metadata/storage estimation (FP8 / AWQ / GPTQ / BnB).
- **Zero-Weight Repository Classification & Enrichment**: Automatically classifies repositories (`transformers` / `peft_adapter` / `diffusers` / `gguf`), audits local and Hugging Face single/sharded `safetensors` headers (via single-request `get_sharded_safetensors_metadata` + HTTP Range fallback — true `data_offsets` disk byte size, per-dtype breakdown, packed/MoE/tied checks, and extra layer detection such as DeepSeek-V3 MTP layers), loads modality-matched `preprocessor_config.json` / `video_preprocessor_config.json` / `generation_config.json` / `tokenizer_config.json` (skipping multi-MB `tokenizer.json`), and chains PEFT/LoRA/DoRA `adapter_config.json` repos onto their base model with per-node LoRA rank/scale/param annotations (disable with `--no-enrich`).
- **Dual Output Formats**:
  - `graph_ir.json`: Clean, versioned, PyO3/Rust `serde`-friendly JSON contract (with `llm-dag-tracer schema` JSON Schema export).
  - `model_explorer.json`: Directly openable in Google AI Edge Model Explorer (with both `inputsMetadata` and `outputsMetadata`), plus optional `--with-node-data` FLOPs & activation-byte heatmap overlays (`node_data_flops.json`, `node_data_activation_bytes.json`).

## Quick Start

```bash
uv sync --extra dev

# Trace a Hugging Face repo ID (downloads config.json only)
uv run llm-dag-tracer extract Qwen/Qwen2.5-7B-Instruct -o out/qwen25_7b

# Trace from a local config.json (offline, zero network)
uv run llm-dag-tracer extract ./config.json -o out/local_model --mode prefill --seq-len 16

# Trace decode step with meta KV / MLA / linear-attention cache
uv run llm-dag-tracer extract Qwen/Qwen3.5-2B -o out/qwen35_decode --mode decode --cache-len 64
uv run llm-dag-tracer extract deepseek-ai/DeepSeek-V3 -o out/dsv3_decode --mode decode --cache-len 64

# Trace dynamic-resolution NaViT vision tower
uv run llm-dag-tracer extract Qwen/Qwen2.5-VL-7B-Instruct --component vision -o out/qwen25vl_vision

# Trace a PEFT / LoRA adapter repo (auto-chains base_model_name_or_path, or override via --base-model)
uv run llm-dag-tracer extract ./my-lora-adapter --base-model Qwen/Qwen2.5-7B-Instruct -o out/lora

# Skip auxiliary repo probing (config.json only)
uv run llm-dag-tracer extract Qwen/Qwen2.5-7B-Instruct --no-enrich -o out/qwen25_7b_plain

# Export versioned GraphIR JSON Schema for Rust/TypeScript consumers
uv run llm-dag-tracer schema -o graph_ir.schema.json
```

## PyO3 / Rust Consumer Contract

All top-level JSON APIs are pure string-in / string-out with zero global state:

```python
from llm_dag_tracer import (
  extract_from_config_json,
  extract_graph_json,
  graph_ir_json_schema,
)

# 1. From Hugging Face repo ID or local path
ir_json: str = extract_graph_json("Qwen/Qwen2.5-7B-Instruct", mode="prefill", seq_len=16)

# 2. Directly from raw config.json text in memory (no temp files needed)
raw_config = open("config.json", encoding="utf-8").read()
ir_json = extract_from_config_json(
  raw_config, model_id="my-org/my-model", mode="decode", cache_len=128
)
```

Calling from Rust via the bundled [`llm-dag-tracer-rs`](rust/) crate (`pyo3` + `serde`, with strict `#[serde(deny_unknown_fields)]` schema verification and automatic `uv` virtualenv `PyConfig` initialization):

```rust
use llm_dag_tracer_rs::{TraceMode, TraceOptions, extract_from_config_json};

let opts = TraceOptions {
  mode: TraceMode::Decode,
  cache_len: 128,
  ..TraceOptions::default()
};
let ir = extract_from_config_json(raw_config_json, Some("my-org/my-model"), &opts)?;
println!("ops={} full_flops={}", ir.summary.num_ops, ir.summary.full_flops);
```

For pure-Rust / `wasm32` consumers that only deserialize `graph_ir.json` without linking CPython:

```toml
[dependencies]
llm-dag-tracer-rs = { path = "../llm-dag-tracer/rust", default-features = false }
```

Verify the Rust contract and end-to-end PyO3 tests locally:

```bash
# Pure-Rust schema tests (zero Python dependency, wasm32-compatible)
cargo test --manifest-path rust/Cargo.toml --no-default-features

# End-to-end Rust -> PyO3 -> Python tests (schema parity + GQA/MLA/GDN/NaViT)
uv run -- cargo test --manifest-path rust/Cargo.toml
```
