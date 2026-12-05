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
- [x] **T19** *(DONE)*: Synchronize `rust/` (`llm-dag-tracer-rs` `schema.rs`, `lib.rs`, `ffi.rs`, `pyo3_integration.rs`) with the enriched `GraphIR` JSON Schema and run live HF verification across dense/MoE/MLA-FP8/VLM repos (Scheme A gate) — 4/4 Rust schema + 8/8 PyO3 tests + `clippy -D warnings` + `wasm32` passed; 8/8 live HF repos (`Qwen2.5-7B`, `Qwen3-30B-A3B`, `DeepSeek-V3` 163/163 shards 641.29 GiB + MTP layer 61, `Qwen2.5-VL-7B` text/vision, `Qwen3.5-2B` text/vision, `SigLIP-SO400M`) passed with 0 missing weights and 0 warnings
- [x] **T20** *(DONE)*: Add P2 PEFT/LoRA `adapter_config.json` support (`AdapterInfo`), base-model chaining (`--base-model` override), node-level LoRA target matching & trainable param accounting, Rust schema sync, and tests (Scheme B) — supports LoRA/DoRA/rsLoRA, `rank_pattern`/`alpha_pattern`, `all-linear`, `exclude_modules`, `adapter_model.safetensors` header stats, Model Explorer border highlight; verified 34/34 Python tests + 4/4 Rust schema + 9/9 PyO3 tests + `clippy -D warnings` + `wasm32`

## v0.5: Audio Understanding & Generation (`transformers`, Zero New Dependencies)

- [ ] **T21**: Implement `AudioWrapper` and audio sub-config resolution (`audio_config` / `audio_encoder` / standalone audio configs) in `meta_loader.py` — construct Mel spectrogram (`[B, feature_size, T]`, Whisper / Qwen2-Audio / Qwen2.5-Omni `audio_tower`) and raw waveform (`[B, samples]`, Wav2Vec2 / HuBERT / EnCodec / Mimi) meta inputs from `config.json` + optional `preprocessor_config.json` (`feature_size`, `sampling_rate`, `nb_max_frames`), reusing `nn.Conv1d` leaf collapse & FLOPs
- [ ] **T22**: Support encoder-decoder and audio codec/generation models (`Whisper` encoder+decoder, `EnCodec` / `Mimi` encode/decode, `MusicGen` sub-components) with representative folding for `encoder_layers` / `decoder_layers` and multi-graph export
- [ ] **T23**: Pass offline audio unit tests + live Hugging Face audio smoke suite (`openai/whisper-large-v3`, `facebook/wav2vec2-base`, `facebook/encodec_24khz`, `Qwen/Qwen2-Audio-7B-Instruct --component audio`, `facebook/musicgen-small`) including zero-weight `safetensors` header audit (`missing=0`)

## v0.6: Image, Video & Audio Diffusion Pipelines (`[diffusers]` Optional Extra)

- [ ] **T24**: Add `diffusers` optional dependency extra (`pyproject.toml`) with clear install hint when tracing `model_index.json` repos without it; extend `schema.py` & `rust/src/schema.rs` only as needed for multi-component pipeline metadata (keeping `schema_version = 1` strictly backwards-compatible)
- [ ] **T25**: Implement `diffusers_loader.py` parsing `model_index.json` and instantiating sub-components on `meta` via `init_params_on_meta()` (`ModelMixin.from_config` for `transformer`/`unet`/`vae`/`controlnet`, reusing `transformers` loader for `text_encoder*`), plus DiT/MMDiT representative layer folding (`num_layers`, `num_single_layers` with exact full-model param & FLOPs restoration)
- [ ] **T26**: Add Image Diffusion tracers (`UNet2DConditionModel` SD1.5/SDXL, `SD3Transformer2DModel` SD3.5, `FluxTransformer2DModel` FLUX.1, `Sana`/`PixArt`/`QwenImage` DiT, `AutoencoderKL` encode/decode) with configurable `--height` / `--width` latent dimensions
- [ ] **T27**: Add Video & Audio Diffusion tracers — 5D spacetime latent inputs `[B, C, T, H, W]` (`--num-frames`), 3D VAE, and 3D RoPE (`WanTransformer3DModel`, `CogVideoXTransformer3DModel`, `HunyuanVideoTransformer3DModel`, `LTXVideoTransformer3DModel`), plus `StableAudioDiTModel` / `AudioLDM`
- [ ] **T28**: Add `--component all` multi-graph pipeline export (single `model_explorer.json` collection containing `text_encoder*` + `transformer`/`unet` + `vae` + per-graph `NodeData` FLOPs/activation heatmaps) and sub-directory `safetensors` header auditing (`transformer/diffusion_pytorch_model.safetensors[.index.json]`, `vae/...`)
- [ ] **T29**: Verify offline unit tests + live HF `diffusers` zero-weight smoke suite (SDXL, SD3.5, FLUX.1-schnell, Wan 2.1, Stable Audio Open), synchronize Rust `llm-dag-tracer-rs` schema & PyO3 tests, and pass full quality gates (`ruff`, `pytest`, `clippy`, `wasm32`)

## v0.7: Embodied AI / VLA & Robot Policy Models (`transformers` + `[lerobot]` Optional Extra)

- [ ] **T30**: Audit & verify `transformers`-based VLA architectures (PaliGemma-VLA, OpenVLA / Prismatic vision+projector+LLM, SpatialVLA); add `RepoKind` `"lerobot"` classification in `repo_probe.py` (detecting `lerobot` policy `config.json` `type`: `act`/`diffusion`/`vqbet`/`smolvla`/`pi0`/`pi05`/`groot`) and actionable diagnostics for unsupported JAX-only repos (native OpenPI JAX / Octo)
- [ ] **T31**: Add `lerobot` optional extra (`pyproject.toml`) and implement `lerobot_loader.py` for zero-weight `meta` instantiation & tracing of PyTorch robot policies (**ACT**, **Diffusion Policy**, **VQ-BeT**, **SmolVLA**, **Pi0 / Pi0.5**), deriving camera image (`[B, C, H, W]`), state (`[B, state_dim]`), and action-chunk (`[B, chunk_size, action_dim]`) meta tensors from `input_features` / `output_features`
- [ ] **T32**: Synchronize Rust `llm-dag-tracer-rs` (`RepoKind::Lerobot` + optional fields/options) & PyO3 tests, verify live HF `lerobot` / VLA checkpoints (`safetensors` header parity), and run a live public HF PEFT/LoRA repo smoke test
- [ ] **T33**: Pass cross-modality release gate (`LLM` + `VLM` + `LoRA` + `Audio` + `Image/Video/Audio Diffusion` + `Embodied VLA/Policy`), update `README.md` with per-modality command matrix, bump version, merge into `main`, and tag

## Explicit Non-Goals (Current Scope)

- **Single-file `.safetensors` without `config.json` / `model_index.json`** (ComfyUI / Civitai checkpoints): inspectable only via raw header stats; no heuristic graph guessing.
- **Standalone custom TTS/audio scripts lacking unified `config.json`** (e.g. CosyVoice, F5-TTS, Fish-Speech, IndexTTS): re-evaluate if upstream merges into `transformers` or `diffusers`.
- **JAX/Flax-only embodied repos** (native OpenPI JAX, Octo): incompatible with PyTorch `torch.export`; re-evaluate when standard PyTorch `lerobot` or `transformers` ports ship.
