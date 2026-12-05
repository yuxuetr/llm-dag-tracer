# TODOs: llm-dag-tracer

## v0.1: Core Meta-Tracer, Graph IR & Model Explorer Export (Completed)

- [x] **T1** *(DONE)*: Initialize repository scaffold, `pyproject.toml`, and `uv` Python 3.12 environment (`torch`, `transformers`, `pydantic`, `pytest`) — `torch 2.15.0`, `transformers 5.26.0`, `pydantic 2.14.4`
- [x] **T2** *(DONE)*: Implement versioned `GraphIR` Pydantic schema (`schema.py`) and schema validation tests — 2/2 tests passed, ruff clean
- [x] **T3** *(DONE)*: Implement zero-weight config loader, `init_params_on_meta`, representative layer folding, and Prefill/Decode/Multimodal wrappers (`meta_loader.py`) — 5/5 tests passed, exact param parity on Qwen2/Gemma3/DeepSeek-V3/SigLIP
- [x] **T4** *(DONE)*: Implement FX tracer (`torch.export` + `draft_export` fallback) with exact per-op `inputs[]`/`outputs[]` shape extraction and `module`/`aten` granularity (`tracer.py`) — 6/6 multi-architecture tests passed, ruff clean
- [x] **T5** *(DONE)*: Implement `GraphIR` JSON + `Model Explorer` `GraphCollection` JSON exporters, PyO3-friendly public API, and CLI (`exporter.py`, `__init__.py`, `cli.py`) — 16/16 tests passed, ruff clean
- [x] **T6** *(DONE)*: Run comprehensive unit tests (GQA, MoE, Hybrid Sliding/Full, Decode KV Cache, Multimodal) and real Hugging Face config end-to-end verification — 16/16 offline tests + 6 live HF repos verified (`Qwen2.5-7B`, `Qwen3-30B-A3B`, `Qwen3.5-2B`, `Qwen2.5-VL-7B`, `DeepSeek-V3 671B`, `SigLIP-SO400M`)

## v0.2: Edge-Case Hardening & PyO3 Contract Readiness

- [x] **T7** *(DONE)*: Support hybrid linear-attention / SSM Decode cache (`Qwen3.5` GatedDeltaNet) — updated `meta_loader.py` (`DynamicCache(config=traced_cfg)`, explicit KV/conv/recurrent state slots + clone-on-bind) and verified on offline config + live `Qwen/Qwen3.5-2B --mode decode` (`288 ops`, `export_non_strict`, 0 warnings)
- [x] **T8** *(DONE)*: Support DeepSeek-V3 MLA compressed-latent Decode cache — fixed MLA cache slots to `[B, 1, cache_len, kv_lora_rank]` (`past_kv_latent_i`) and `[B, 1, cache_len, qk_rope_head_dim]` (`past_k_rope_i`) in `meta_loader.py`, verified on offline config + live `deepseek-ai/DeepSeek-V3 --mode decode` (`671.03B`, `272 ops`, `export_non_strict`, 0 warnings)
- [x] **T9** *(DONE)*: Support dynamic-resolution NaViT Vision towers (`Qwen2.5-VL` / `Qwen3-VL` / `Qwen3.5`) — added `NaViTVisionWrapper` with `_StaticCuSeqlens` + `fullatt_block_indexes` folding + `Conv3d` leaf collapse; verified on offline configs + live `Qwen/Qwen2.5-VL-7B-Instruct --component vision` (`676.55M`, `181 ops`, `export_non_strict`, 0 warnings, 0 `-1` dims) and `Qwen/Qwen3.5-2B --component vision` (`331.42M`, `77 ops`)
- [x] **T10** *(DONE)*: Capture `quantization_config` metadata and quantized storage size estimate — added `QuantizationInfo`, `ModelMetadata.quantization`, and `GraphSummary.estimated_quantized_param_bytes`, surfaced in CLI & Model Explorer root attributes; verified on unit tests + live `deepseek-ai/DeepSeek-V3` (`fp8 (e4m3, 8-bit, block=[128, 128], act=dynamic) | est. 626.67 GiB`)
- [x] **T11** *(DONE)*: Add PyO3 / Rust consumer contract APIs (`extract_from_config_json` & `schema` CLI) — added `load_config_json`, `extract_from_config_json`, `graph_ir_json_schema`, `llm-dag-tracer schema [-o PATH] [--compact]`, and Rust/PyO3 documentation in `README.md`; 23/23 tests passed, ruff clean
- [x] **T12** *(DONE)*: Add per-op static FLOPs / activation memory accounting and Model Explorer `NodeData` heatmap export — added exact `flops`/`activation_bytes` per `OpNode` (`nn.Linear`, `mm`/`addmm`/`bmm`/`matmul`, `sdpa`, `nn.Conv1d/2d/3d`) with layer-folded `full_flops` parity, plus `to_model_explorer_node_data*` and `--with-node-data` CLI export (`node_data_flops.json`, `node_data_activation_bytes.json`); 25/25 tests passed, ruff clean

## v0.3: Quality Gate, Release & Downstream Integration

- [x] **T13** *(DONE)*: Pass full quality gate (`pytest` 25/25, `ruff check` 0 errors, 12/12 live HF smoke cases covering GQA/MoE/MLA/GDN/VLM Prefill+Decode+Vision all passing via `export_non_strict` with 0 `-1` dims), bump version to `0.2.0`, merge `feat/v1-meta-dag-tracer` into `main`, and tag `v0.2.0`
- [x] **T14** *(DONE)*: Validate Rust/PyO3 FFI consumer integration against exported `GraphIR` JSON Schema — added `rust/` (`llm-dag-tracer-rs`, pure-Rust `serde` + `#[serde(deny_unknown_fields)]` schema compiling on `wasm32` with `--no-default-features`, plus `pyo3 0.27` FFI bridge with `PyConfig` `uv`-venv auto-discovery and thread-safe tracing lock in both Python & Rust); verified 4/4 Rust schema tests + 7/7 multi-architecture PyO3 integration tests + `clippy -D warnings` + 26/26 Python tests

## v0.4: Repository Classification & Zero-Weight Auxiliary Enrichment

- [x] **T15** *(DONE)*: Extend `GraphIR` schema (`schema.py`) with optional repository enrichment & `safetensors` weight-level audit models (`RepoKind`, `SafetensorsAudit`, `SafetensorsDtypeStat`, `PreprocessorInfo`, `GenerationInfo`, `TokenizerInfo`, `RepoEnrichment`, `WeightSpec.checkpoint_*`, `GraphSummary.actual_checkpoint_bytes`)
- [x] **T16** *(DONE)*: Implement zero-weight repository classifier & `safetensors` Header auditor (`repo_probe.py`) — classifies `transformers` / `peft_adapter` / `diffusers` / `gguf` / `unknown`, parses local & HF single/sharded safetensors headers (single-request `get_sharded_safetensors_metadata` + selective fallback), computes exact `data_offsets` byte totals, maps folded representative layers back to original checkpoint indices, and detects packed/fused/tied/missing/MTP extra keys
- [x] **T17** *(DONE)*: Add modality-matched P1 auxiliary metadata loaders (`preprocessor_config.json`, `video_preprocessor_config.json`, `generation_config.json`, `tokenizer_config.json`) in `repo_probe.py` with unit tests covering local fixtures and graceful fallback warnings
- [x] **T18** *(DONE)*: Wire `enrich` into `tracer.py`, `__init__.py`, `exporter.py` (Model Explorer root & weight attributes), and `cli.py` (`--no-enrich`, `probe` summary lines) with tests
- [ ] **T19**: Synchronize `rust/` (`llm-dag-tracer-rs` `schema.rs`, `lib.rs`, `ffi.rs`, `pyo3_integration.rs`) with the enriched `GraphIR` JSON Schema and run live HF verification across dense/MoE/MLA-FP8/VLM repos (Scheme A gate)
- [ ] **T20**: Add P2 PEFT/LoRA `adapter_config.json` support (`AdapterInfo`), base-model chaining (`--base-model` override), node-level LoRA target matching & trainable param accounting, Rust schema sync, and tests (Scheme B)
