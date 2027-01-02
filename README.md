# llm-dag-tracer

Zero-weight Hugging Face multi-modality architecture DAG and per-operator tensor shape/dtype/FLOPs extractor (LLMs, VLMs, PEFT/LoRA adapters, Audio, Image/Video/Audio Diffusion pipelines, and Embodied VLA / LeRobot robot policies).

## Features

- **Zero Weight Download & Zero Weight RAM**: Instantiates models from `config.json` / `model_index.json` only using `init_params_on_meta()` (`torch.device("meta")` + `register_parameter` fallback so multi-dozen-GiB parameters never allocate CPU RAM) and preserves native `dtype` and full model widths.
- **Representative Layer Folding**: Keeps real `hidden_size` / `num_heads` / `intermediate_size` / `num_experts` while folding repeated homogeneous, periodic, T5 layer-0 relative-bias, Whisper `encoder_layers`/`decoder_layers`, dual-stream MMDiT (`num_layers` + `num_single_layers` on FLUX/HunyuanVideo), and SD3 `dual_attention_layers` + final `context_pre_only` blocks with exact full-model parameter and FLOPs restoration (or `--no-fold-layers` to trace every layer).
- **Exact Per-Operator I/O Shapes**: Extracts every op's `inputs[]` and `outputs[]` with exact `shape`, `dtype`, and `role` (`activation` / `weight` / `buffer`), module `namespace`, and source `file:line`.
- **Dual Granularity & Higher-Order Inlining**: Defaults to `module` (collapses leaf `Linear` / `Embedding` / `Conv1d` / `Conv2d` / `Conv3d` / `ConvTranspose1d..3d` / `ParametrizedConv1d` ops), or `--granularity aten` for raw ATen ops; recursively inlines pure-inference `wrap_with_set_grad_enabled` subgraphs and computes exact analytic `2 * MACs` FLOPs across `Linear`/`mm`/`addmm`/`baddbmm`/`bmm`/`matmul`/`einsum`, `aten.lstm.input`, SDPA, `Conv1d..3d`, and `ConvTranspose1d..3d`.
- **Broad Multi-Modality Coverage**:
  - **LLM, Seq2Seq & VLM (`transformers`)**: GQA/MQA, MoE (`batched_mm`), DeepSeek-V2/V3/V3.2 MLA compressed-latent Decode cache & Lightning Indexer, heterogeneous per-layer KV cache (`Gemma4`, `Dots3Note`), hybrid linear-attention/SSM Decode caches (`Qwen3.5` GatedDeltaNet, `Bamba`, `GraniteMoeHybrid`, `RWKV`, `Zamba`), generic `is_encoder_decoder` & composite `(encoder, decoder)` `--component encoder|decoder|all` (`T5`/`mT5`/`UMT5`/`BART`/`Pegasus-X`/`Marian`/`M2M100`/`T5Gemma`/`T5Gemma2`/`Moonshine`/`CohereASR`), dynamic-resolution NaViT Vision towers (`Qwen2.5-VL` / `Qwen3-VL` / `Qwen3.5` / `GLM4V` / `LLaVA-OneVision-1.5` / `Ovis2.5` / `MuseGlimmer` / `Cosmos3Edge` / `ERNIE-4.5-VL`), patchified NaFlex / flattened / linear-patch encoders (`SigLIP2`, `Pix2Struct`, `Kosmos-2.5`, `Molmo2`/`3`, `Gemma4Vision`), fixed-res ViT (`SigLIP`, `Florence2`), and `quantization_config` metadata/storage estimation (FP8 / AWQ / GPTQ / BnB).
  - **Audio (`transformers`, zero new deps)**: Mel spectrogram encoders & seq2seq (`Whisper` encoder+decoder, `Qwen2-Audio`, `AudioFlamingo3` / `MusicFlamingo`, `Fun-ASR-Nano`, `GraniteSpeech`, `Nemotron-3.5-Transcribe`, `Qwen2.5-Omni` packed `audio_tower`), raw 2D/3D waveform encoders (`Wav2Vec2`, `HuBERT`, `OmniASR`), neural audio codecs/tokenizers (`EnCodec`, `Mimi` encode+decode with static conv padding, `VibeVoice` acoustic tokenizer), and multi-component audio generation (`MusicGen`: T5 + 4-codebook decoder + EnCodec).
  - **Image / Video / Audio Diffusion (`[diffusers]` optional extra)**: `model_index.json` pipelines covering `UNet2DConditionModel` (SD1.5 / SDXL / AudioLDM), `SD3Transformer2DModel` (SD3.5), `FluxTransformer2DModel` / `Flux2Transformer2DModel`, `Sana`, `PixArt` (incl. legacy `Transformer2DModel` alias), `QwenImage`, `ControlNet`, `WanTransformer3DModel`, `CogVideoXTransformer3DModel` (3D RoPE), `HunyuanVideoTransformer3DModel`, `LTXVideoTransformer3DModel`, `StableAudioDiTModel` / `StableAudioProjectionModel`, and 2D/3D/1D VAEs (`AutoencoderKL`, `AutoencoderKLWan`, `AutoencoderKLCogVideoX`, `AutoencoderKLLTXVideo`, `AutoencoderOobleck`).
  - **Embodied AI / VLA & Robot Policies (`transformers` + `[lerobot]` optional extra)**: Native `transformers` VLAs (`PaliGemma`, `PI0` / `PI05` with `text` + `vision` + `action_expert`), safe inline sub-config fallback for custom `auto_map` VLAs (`OpenVLA`, `SpatialVLA`), and **10** LeRobot PyTorch policies (`ACT`, `Diffusion Policy`, `VQ-BeT`, `SmolVLA`, `Pi0`, `Pi0.5`, `Pi0-FAST`, `TD-MPC`, `X-VLA`, `LingBot-VA`, plus classification for all 29 registered `lerobot 0.7.0` policy types). Actionable diagnostics for unsupported JAX/Flax/Orbax-only repos (e.g. Octo, native OpenPI JAX) and policies requiring remote code (`groot`) or extra packages (`wall_x`).
- **Zero-Weight Repository Classification, Probe & Request-Scoped Caching**: Automatically classifies remote and local repositories (`transformers` / `peft_adapter` / `diffusers` / `lerobot` / `gguf`, including under `--no-enrich`), audits root & Diffusers subdirectory single/sharded `safetensors` headers (exact `data_offsets` disk byte size, `index_size_mismatch_ratio` when `all_shards_parsed=true` and `index.json` diverges by `> 1%`, per-dtype breakdown, packed/MoE/weight-norm/legacy-rename/tied/reverse-tied checks, extra MTP layer detection with per-layer `extra_layer_stats`), loads modality-matched `preprocessor_config.json` / `video_preprocessor_config.json` / `generation_config.json` / `tokenizer_config.json` (skipping multi-MB `tokenizer.json`), and chains PEFT/LoRA/DoRA `adapter_config.json` repos onto their base model with per-node LoRA rank/scale/param annotations (`--no-enrich` skips safetensors header reads and auxiliary metadata while keeping repo dispatch). Multi-mode (`--mode both`) and multi-component (`--component all`) calls deduplicate file-list, manifest JSON, and safetensors header fetches via a request-scoped session cache (zero global stale state). Use `llm-dag-tracer probe <REPO_OR_DIR>` for instant zero-weight repo inspection (including GGUF, JAX, standalone `.safetensors`, and custom configs lacking `model_type`) without running `torch.export`.
- **Ground-Truth Verification Summaries (`schema_version = 1`, additive & optional)**:
  - **Parameter, buffer and storage counts**. `summary.full_param_count` counts unique parameter objects in the selected scope after layer expansion. `summary.buffers` reports persistent and non-persistent buffer elements and bytes separately. DeepSeek-V3's 58 × 256 routing corrections are persistent buffers. Safetensors `total_params` counts physical elements in parsed headers, including any stored buffers, extra layers and quantization tensors. `extra_layer_stats` excludes quantization auxiliaries. `quant_aux_elements` and `quant_aux_bytes` require complete headers and remain unknown for partial reads. `estimated_quantized_param_bytes` is an estimate for model parameters only.
  - **Active parameters & functional `param_breakdown`** (`summary.active_param_count_excl_embedding`, `summary.active_param_count_incl_embedding`, `summary.param_breakdown`): 9-bucket conservation breakdown (`embedding`, `attention_or_ssm`, `dense_ffn`, `moe_routed`, `moe_shared`, `router`, `norm`, `output_head`, `other`) with exact invariant `sum == full_param_count` (verified by Rust `validate`), order-independent tied-embedding deduplication into `embedding`, and deterministic sub-layer normalization attribution into `norm`.
  - **Context, RoPE scaling & decode `kv_cache`**: `model.max_position_embeddings`, `model.rope_theta`, normalized `model.rope_scaling` (supporting `transformers` v5 `rope_parameters`, YaRN `factor`/`mscale`, and nested per-layer-type maps; trivial unscaled default omitted), plus decode-mode batch-1 `summary.kv_cache` (`standard_kv` | `mla_compressed` | `linear_state` | `hybrid`, `total_elems_per_token`, `total_bytes_per_token`, `per_layer_elems_per_token`, `fixed_state_bytes`) derived directly from traced `past_*` inputs expanded via `layer_folding.mappings`.
  - **`full_flops` execution-path semantics**: `summary.full_flops` and per-op `flops` measure the exact traced `transformers` forward path (`2 * MACs`), **not** inference-engine algebraic rewrites such as matrix-absorbed MLA decode (e.g., on `deepseek-ai/DeepSeek-V3` decode, `transformers` executes explicit `kv_b_proj` cache decompression every step). For engine-optimized analytical estimates, derive from `active_param_count_*` and `summary.kv_cache`.
- **Dual Output Formats & Multi-Graph `--component all`**:
  - `graph_ir.json` (or `graph_ir_<component>.json` with `--component all`): Clean, versioned (`schema_version = 1`), PyO3/Rust `serde`-friendly JSON contract (`llm-dag-tracer schema`).
  - `model_explorer.json`: Directly openable in Google AI Edge Model Explorer (single or multi-graph `GraphCollection`), plus optional `--with-node-data` FLOPs & activation-byte heatmap overlays (`node_data_flops.json`, `node_data_activation_bytes.json`).

## Installation

Requires `Python >= 3.12 (< 3.14)`, `torch >= 2.8`, and `transformers >= 5.0` (verified on `Python 3.12.9`, `torch 2.15.0`, `transformers 5.26.0`, `diffusers 0.43.0`, `lerobot 0.7.0`).

```bash
# Core (LLM, VLM, PEFT/LoRA, Audio, transformers VLA — zero extra deps)
uv sync --extra dev

# Optional modality extras
uv sync --extra diffusers          # Image / Video / Audio Diffusion pipelines
uv sync --extra lerobot            # LeRobot PyTorch robot policies
uv sync --extra all --extra dev    # All modalities + dev tools
```

## Per-Modality Command Matrix

| Modality | Extra | Example Command | Key Flags |
| --- | --- | --- | --- |
| **LLM Prefill** | core | `uv run llm-dag-tracer extract Qwen/Qwen2.5-7B-Instruct -o out/qwen25` | `--seq-len 16 --granularity module\|aten` |
| **LLM Decode (KV / MLA / GDN)** | core | `uv run llm-dag-tracer extract deepseek-ai/DeepSeek-V3 --mode decode --cache-len 64 -o out/dsv3` | `--mode decode\|both --cache-len 64` |
| **VLM Vision (NaViT / ViT)** | core | `uv run llm-dag-tracer extract Qwen/Qwen2.5-VL-7B-Instruct --component vision -o out/vl` | `--component text\|vision\|all` |
| **PEFT / LoRA / DoRA** | core | `uv run llm-dag-tracer extract posprivacy/teachmaster -o out/lora` | `--base-model <repo_or_dir>` |
| **Audio Encoder / Seq2Seq** | core | `uv run llm-dag-tracer extract openai/whisper-large-v3 --component all -o out/whisper` | `--component encoder\|decoder\|audio\|all` |
| **Audio Codec / Waveform** | core | `uv run llm-dag-tracer extract facebook/encodec_24khz --component all -o out/encodec` | `--component audio_encoder\|audio_decoder\|all` |
| **Audio Generation (MusicGen)** | core | `uv run llm-dag-tracer extract facebook/musicgen-small --component all -o out/musicgen` | `--component text_encoder\|decoder\|audio_encoder\|audio_decoder\|all` |
| **Image Diffusion** | `[diffusers]` | `uv run llm-dag-tracer extract stabilityai/stable-diffusion-xl-base-1.0 --component all --height 1024 --width 1024 -o out/sdxl` | `--height --width --component transformer\|unet\|vae_encoder\|vae_decoder\|all` |
| **Video Diffusion** | `[diffusers]` | `uv run llm-dag-tracer extract Wan-AI/Wan2.1-T2V-1.3B-Diffusers --component all --height 480 --width 832 --num-frames 17 -o out/wan` | `--height --width --num-frames` |
| **Audio Diffusion** | `[diffusers]` | `uv run llm-dag-tracer extract cvssp/audioldm-s-full-v2 --component unet --height 256 --width 128 -o out/audioldm` | `--height --width --num-frames` |
| **VLA (`transformers`)** | core | `uv run llm-dag-tracer extract IPEC-COMMUNITY/spatialvla-4b-224-pt --component all -o out/spatialvla` | `--component text\|vision\|action_expert\|all` |
| **Robot Policy (`lerobot`)** | `[lerobot]` | `uv run llm-dag-tracer extract lerobot/pi05_base -o out/pi05` | `--seq-len 8 --height --width` |
| **Offline `config.json`** | core | `uv run llm-dag-tracer extract ./config.json --no-enrich -o out/local` | `--no-enrich --no-fold-layers --with-node-data` |
| **Repo Probe & Components** | core | `uv run llm-dag-tracer probe deepseek-ai/DeepSeek-V3` | `probe [--all-shards --json]`, `components [--json]`, `archs --filter` |
| **JSON Schema Export** | core | `uv run llm-dag-tracer schema -o graph_ir.schema.json` | `--compact` |

## Explicit Non-Goals

- **Single-file `.safetensors` without `config.json` / `model_index.json`** (ComfyUI / Civitai checkpoints): header inspection only, no heuristic graph guessing.
- **Standalone custom TTS/audio repos lacking unified `config.json`** (e.g. CosyVoice, F5-TTS, Fish-Speech, IndexTTS).
- **JAX/Flax/Orbax-only embodied repos** (e.g. native OpenPI JAX, Octo): use PyTorch `lerobot` or `transformers` ports instead.

## PyO3 / Rust Consumer Contract

All top-level JSON APIs are pure string-in / string-out with zero global state:

```python
from llm_dag_tracer import (
  extract_components_model_explorer_json,
  extract_from_config_json,
  extract_graph_json,
  graph_ir_json_schema,
)

# 1. From Hugging Face repo ID or local path (single component)
ir_json: str = extract_graph_json("Qwen/Qwen2.5-7B-Instruct", mode="prefill", seq_len=16)

# 2. Multi-component Diffusers / Audio / VLA GraphCollection JSON
me_json: str = extract_components_model_explorer_json(
  "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", height=256, width=256, num_frames=5
)

# 3. Directly from raw config.json text in memory (no temp files needed)
raw_config = open("config.json", encoding="utf-8").read()
ir_json = extract_from_config_json(
  raw_config, model_id="my-org/my-model", mode="decode", cache_len=128
)
```

Calling from Rust via the bundled [`llm-dag-tracer-rs`](rust/) crate (`pyo3` + `serde`, with strict `#[serde(deny_unknown_fields)]` schema verification and automatic `uv` virtualenv `PyConfig` initialization):

```rust
use llm_dag_tracer_rs::{
  ComponentKind, TraceOptions, extract_components_model_explorer_json, extract_graph,
};

let opts = TraceOptions {
  component: ComponentKind::Transformer,
  height: Some(512),
  width: Some(512),
  ..TraceOptions::default()
};
let ir = extract_graph("PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", &opts)?;
println!("ops={} full_flops={}", ir.summary.num_ops, ir.summary.full_flops);

let collection = extract_components_model_explorer_json("openai/whisper-large-v3", None, &opts)?;
```

For pure-Rust / `wasm32` consumers that deserialize `graph_ir.json`, build `AtlasSummary` digests, aggregate folded Top-N FLOPs, or diff single/multi-graph sets without linking CPython:

```toml
[dependencies]
llm-dag-tracer-rs = { path = "../llm-dag-tracer/rust", default-features = false }
```

```rust
use llm_dag_tracer_rs::{
  AtlasSummaryOptions, GraphIr, aggregate_top_flops_ops, build_atlas_summary,
  diff_graph_sets, diff_graphs,
};

let ir = GraphIr::from_json_str(&raw_json)?;
ir.validate_invariants()?;
let top_ops = aggregate_top_flops_ops(&ir, 12);
let summary = build_atlas_summary(&[ir.clone()], &AtlasSummaryOptions::default())?;
let diff = diff_graphs("left.json", &ir, "right.json", &ir);
let dir_diff = diff_graph_sets("out/a", &[("a.json".into(), ir.clone())], "out/b", &[("b.json".into(), ir)])?;
assert!(diff.identical && dir_diff.identical && !top_ops.is_empty() && summary.graphs.len() == 1);
```

Verify the Rust contract and end-to-end PyO3 tests locally:

```bash
# Pure-Rust schema, atlas & diff tests (zero Python dependency, wasm32-compatible)
cargo test --manifest-path rust/Cargo.toml --no-default-features

# End-to-end Rust -> PyO3 -> Python tests (schema parity + LLM/VLM/LoRA/Audio/Diffusers/LeRobot)
uv run -- cargo test --manifest-path rust/Cargo.toml

# End-to-end Rust CLI binary integration tests (standalone execution outside repo)
uv run -- cargo test --manifest-path rust/Cargo.toml --features cli
```

## Native Rust CLI Binary (`--features cli`)

For direct command-line invocation by scripts, editors, or external tools, build or install the native `llm-dag-tracer` binary (embedded CPython via PyO3 with `build.rs`-embedded Unix `libpython` `rpath` and default `.venv` resolution):

```bash
# Build release binary (inside `uv run --` so PyO3 links against `.venv`'s Python)
uv run -- cargo build --manifest-path rust/Cargo.toml --release --features cli --bin llm-dag-tracer

# Or install directly into ~/.cargo/bin/llm-dag-tracer
uv run -- cargo install --path rust --features cli
```

Once installed, `llm-dag-tracer` runs from any directory without `uv run` or `DYLD_LIBRARY_PATH` (override the virtualenv via `--venv <DIR>`, `LLM_DAG_TRACER_VENV`, or `VIRTUAL_ENV`):

```bash
# Zero-weight repository probe (repo kind, components, quantization, safetensors bytes/dtypes, aux metadata — no torch.export)
llm-dag-tracer probe deepseek-ai/DeepSeek-V3
llm-dag-tracer probe black-forest-labs/FLUX.1-schnell --json
llm-dag-tracer probe modelscope:GensPI/Motubrain2.0-Base --all-shards

# Discover traceable sub-components without running torch.export
llm-dag-tracer components Wan-AI/Wan2.1-T2V-1.3B-Diffusers --json

# Stream GraphIR JSON directly to stdout (human summary & warnings routed to stderr)
llm-dag-tracer extract Qwen/Qwen2.5-7B-Instruct --format ir --stdout --compact | llm-dag-tracer validate - --strict-static --strict-export --strict-weights --json

# Trace raw config.json from stdin
cat config.json | llm-dag-tracer extract --from-config - --model-id my/model --format ir --stdout --quiet

# Write files to out/ and print a machine-readable JSON manifest to stdout
llm-dag-tracer extract deepseek-ai/DeepSeek-V3 --mode both --with-node-data --json-summary -o out/dsv3

# Pure-Rust zero-Python validation, diffing & terminal inspection (completes in milliseconds;
# accepts individual `graph_ir.json` files or whole `extract -o <dir>` directories;
# enforces Kahn DAG acyclicity, FLOPs/activation/op_counts/param_breakdown/kv_cache/dtype_breakdown conservation)
llm-dag-tracer validate out/dsv3 --strict-static --strict-export --strict-weights --strict-warnings
llm-dag-tracer diff out/dsv3/graph_ir_prefill.json out/dsv3/graph_ir_decode.json --fail-on-drift
llm-dag-tracer diff out/flux_v1 out/flux_v2 --json --fail-on-drift    # pairs graph_ir*.json by {component}:{mode}
llm-dag-tracer inspect out/dsv3/graph_ir_prefill.json --breakdown --ops --top-flops --weights all --limit 15
llm-dag-tracer inspect out/dsv3 --json
llm-dag-tracer inspect out/dsv3 --atlas-summary --top-ops 12 --sample-weights 16 -o out/dsv3/dag_trace.summary.json

# List built-in transformers architectures and trace base operators directly (no HF repo needed;
# `--component` defaults to `auto`, resolving concrete modality labels & audio-seq2seq decode -> decoder)
llm-dag-tracer archs --family causal-lm --filter Llama
llm-dag-tracer extract --arch LlamaForCausalLM --granularity aten --mode both --format ir --stdout --compact
llm-dag-tracer extract --arch Siglip2ForImageClassification --format ir --stdout --compact

# Custom unbuilt modeling_*.py repos (auto_map) — opt-in only, off by default
llm-dag-tracer extract <local-or-hf-repo> --trust-remote-code -o out/custom

# ModelScope repositories (URL or `modelscope:<owner>/<repo>[@rev]`, zero-weight HTTP Range headers)
# Hub auth tokens are auto-discovered from HF_TOKEN / HUGGING_FACE_HUB_TOKEN / HUGGINGFACE_HUB_READ_TOKEN
# and MODELSCOPE_API_TOKEN / MODELSCOPE_READ_TOKEN (Bearer header).
llm-dag-tracer extract https://www.modelscope.cn/models/Qwen/Qwen3-8B --mode both --format ir -o out/ms_qwen3
llm-dag-tracer extract modelscope:LLM-Research/gemma-3-27b-it --mode both --format ir -o out/ms_gemma3
```

JSON strings, dictionaries and ordinary local config files use the same Transformers
config class. A registered model's validation errors propagate. For an unknown
parent with recognized embedded configs, `components --json` reports partial
coverage in `warnings`. Plain output sends warnings to stderr. The trace repeats
the warning and identifies skipped sub-configs. For inline text backbones,
the first object in `text_config`, `language_config`, `llm_config` order
selects the tower. If that class is unsupported, a lower-priority alias
cannot replace it. The fallback never runs `auto_map` code.

Encoder and decoder depths, head counts, FFN widths and position limits
must be positive integers when supplied. A zero decoder depth fails before
layer folding. A null T5 decoder depth still follows the framework default.
When two input fields set the same dimension in a Transformers config
class, their values must agree. This includes GPT-2's `hidden_size` and
`n_embd` and BLOOM's legacy `n_embed`. Nested errors identify the tower
and field. Separate towers can have different dimensions.

GraphIR reports effective `model.activation`, `model.norm_eps` and
`model.config_sources` for supported Transformers fields. With a raw dictionary,
JSON string or ordinary local config, `declared:n_embd` names the input key,
`default` means the framework supplied the field, `derived` identifies tracer
calculations, and `override` records an explicit dtype override. `fallback`
identifies the tracer's float32 fallback. `config` means only the effective
configuration was available, as with a preconstructed config. Missing or null
values do not count as explicit declarations. These fields are optional when
reading existing v1 graphs. Rebuild strict Rust readers with this schema before
consuming newly generated graphs, since older readers reject unknown fields.

Nested declarations include the component path, for example
`declared:vision_config.depth`. Encoder and decoder position limits refer to
their own sequences. The [attention geometry check](calibration/verification.md#t977-results)
derives the score scale for each supported causal stack, even when
the graph and model agree. Most use the inverse square root of head
width. Falcon takes the reciprocal after the square root, Zamba
uses half the projected head width, and Granite variants use
`attention_multiplier`.

For MLA, `model.head_dim` describes the complete query
projection per head. DeepSeek-V3 uses 128 non-rotary and 64 rotary dimensions.
The [combined width check](calibration/verification.md#t1008-results)
requires integer `qk_head_dim` values of 192 on the resolved V3
configuration and each attention layer. Transformers uses
`head_dim` for the 64 rotary channels in this configuration.
The [layer checks](calibration/verification.md#t1014-results)
also distinguish integer dimensions, ranks and V3.2 index
settings from equal floats. A direct query projection must
explicitly declare its absent rank.
The [DeepSeek MLA check](calibration/verification.md#t966-results)
derives the attention score scale from this full width and the YaRN
all-dimension gain. It checks each original layer and its exported
SDPA scale separately from rotary amplitude and indexer scaling.
The compressed cache stores a 512-wide latent and a 64-wide rotary key per token.
DeepSeek-V3.2 also stores one 128-wide indexer key per layer and token.
Its `past_indexer_i` and `present_indexer_i` tensors use batch, sequence
and width axes. Regenerate older V3.2 decode graphs that lack this history
and use the updated Rust reader to validate them. The report schema is unchanged.
[Strict source replay](docs/model-evidence-v1.md#strict-and-exploratory-replay)
flags incomplete V3.2 decode reports with `field:indexed_cache`.
Across 61 main layers, V3 adds 35,136 elements per token per sequence.
V3.2 adds 42,944 elements including the indexer, or 85,888 bytes in BF16.
The decode tests compare each input shape and dtype with the official cache
after 5 and 13 tokens. For hybrid models, the recurrent and convolution states
contribute fixed bytes separately from the growing KV cache. Rust validation
checks the layer order against the lifted cache inputs and folding map.

For [supported text decoders](docs/model-evidence-v1.md#strict-and-exploratory-replay),
strict source replay also checks the saved report against the original
configuration. `cache_input` and `cache_output` identify incorrect or
missing state tensors. `cache_storage` checks the ordered growth and
fixed storage over the original layers. Sliding windows limit physical
history without shortening the logical mask.

`model.architectures` records the declaration and `model.resolved_class` records
the instantiated class. Text tracing checks the declaration against the upstream
task mappings. Check `outputs[].name` for vocabulary or classifier logits,
backbone hidden states, or both BERT pretraining outputs. ELECTRA pretraining
returns one discriminator logit per token. Ambiguous or unsupported declared
text heads fail explicitly. Without a declaration, the legacy head selection
remains available and warns for families with masked-language heads.

### Comparing evidence from multiple graphs

`inspect --atlas-summary` and calibration accept distinct component/mode
pairs for one model. They reject mixed model IDs, revisions, framework
versions, config digests and incompatible trace inputs. Prefill and decode
can use different sequence lengths. Complete header inventories must agree
between modes of the same component. Use a consistent source identifier
across runs. Legacy local graphs from different directories remain readable
individually, but their paths alone cannot establish a shared identity.

`model.config_sha256` hashes sorted compact JSON without the root
`_name_or_path` or `_commit_hash`. See `config_sources.config_sha256` for
declared versus effective input. `model.config_sources.raw_config_sha256`
records the exact input bytes when available. A Hub revision resolved for
the configuration load is recorded in `model.source_revision`. An inline
`_commit_hash` or a local directory name cannot establish that revision.
`header_sha256` hashes sorted records of observed tensor names, normalized
dtypes, shapes and byte counts. Read it alongside each graph's coverage
and warning count. Atlas digests omit raw warnings, local model paths and
nonportable commands. Calibration keeps evidence outside baseline metrics.

### Model Evidence v1 for offline consumers

To read a report in another project, start with the
[standalone Python and Rust examples](docs/model-evidence-v1.md#consuming-a-report-offline).

For multiple inputs see [batch verification](docs/model-evidence-v1.md#batch-verification), [older graphs](docs/model-evidence-v1.md#migrating-older-graphs) and [coverage by family](docs/model-evidence-v1.md#coverage-by-pinned-family).

For independent config checks, follow the [strict and exploratory examples](docs/model-evidence-v1.md#strict-and-exploratory-replay).
The [task matrix](calibration/verification.md#task-and-source-checks-after-v1)
lists the checked roles, untraced components and missing evidence.
The [integrated verification](calibration/verification.md#p93-integrated-verification)
tracks 100 generative candidates. In the [latest causal replay](calibration/verification.md#t757-results),
69 of 75 public candidates passed native prefill and decode. All 69
retain partial compute counts. For those 69, full
official modules and targeted mask controls independently checked all
2,770 layer labels. [Projection checks](docs/model-evidence-v1.md#operator-path-checks)
covered all 63 models that use scaled dot-product attention (SDPA).
Their 2,174 attention layers include 66 of the 378 layers in ten hybrid
models. Their [inference checks](calibration/verification.md#t488-results)
compare each call's scale, inference arguments and explicit mask.
For 22 dense Llama, Qwen2, Qwen3 and Mistral releases, both modes
require [split-half rotary arithmetic](calibration/verification.md#t514-results),
residual, RMSNorm and SwiGLU paths. The [rotary reference](calibration/verification.md#t515-results)
checks default and Llama 3 frequencies and samples positions on CPU.
Another 16 [dense releases](calibration/verification.md#t548-results)
include Granite scaling, OLMo normalization order, parallel and
serial GELU paths, packed Phi3 gates and Nemotron squared ReLU.
The 38 full dense models have 3,358 normalization sites, 1,154 gated
layers, 186 GELU layers and 32 squared ReLU layers. The remaining
31 releases have [4,116 normalization sites](calibration/verification.md#t563-results)
counting repeated calls by layer. After folding, the graph checks cover
429 normalization calls per mode across all 69 releases.
The [output checks](calibration/verification.md#t565-results) follow
the final normalization into the logits head. They confirm 28 shared
and 41 independent embedding and output weight pairs. These checks
use the original GraphIR and official meta model alongside the native
report. The [token lookup](calibration/verification.md#t593-results)
must use the declared input IDs in both modes. Numerical logits
on learned weights remain unverified.
All 18 releases with routed experts require router policy checks in both
modes. Of 848 layer positions, 834 have routed banks. Nine releases
also require [shared expert aggregation](calibration/verification.md#t567-results).
Per-token parameter counts agree with the full inventories. The
[offline batch](calibration/verification.md#t568-results) compares
the full expert banks with the traced matrix products and reports
separate prefill and decode parameter bounds. Exact visits remain
unknown without observed expert IDs.
For the 15 non-hybrid routed models, the batch follows
[attention residuals](calibration/verification.md#t589-results)
through the normalization inputs. Six mixed DeepSeek and Dots
models also require the [dense SwiGLU gate](calibration/verification.md#t590-results).
The six verified models without SDPA use recurrent stacks. The
[Mamba](calibration/verification.md#t591-results) and
[RWKV](calibration/verification.md#t592-results) checks follow the
live residuals through the final normalization. The
[recurrent checks](calibration/verification.md#p344p351-recurrent-arithmetic-and-state-verification)
also follow selective and grouped updates, Zamba's per-head scans,
Qwen3-Next's chunk corrections and RWKV's running numerator,
denominator and peak. RWKV's strict pass
is limited to the tested single-row profile. The
[two- and three-row controls](calibration/verification.md#t594-rwkv-batch-probe)
failed the single-token output check. The
[six unresolved releases](calibration/verification.md#t558-results) have
[separate source comparisons](calibration/verification.md#t440-results). The
[field checks](calibration/verification.md#t509-results)
cover 17 fields across 98 components. Of 1,666 positions, 1,219 match,
440 are independently inactive and seven context limits remain
unscored. The 99.58% coverage includes both matches and verified
inapplicable fields.
The [seven unknown context limits](calibration/verification.md#t584-results)
are on BLOOM, Mamba and Falcon-Mamba. These families retain explicit
`max_position_embeddings` as a declaration. Generic sequence lengths
do not establish a runtime limit. The offline audit requires an explicit
null and its evidence pointer for each unknown limit.
[Recurrent decode checks](calibration/verification.md#t394-results)
cover 584 positions on 103 traced representatives. Thirteen Zamba
positions also use SDPA. The [checkpoint comparisons](calibration/verification.md#t511-results)
match 62 of the 69 public passes against archived inventories. Three have
conflicting index sizes and one has a storage dtype mismatch. Three lack
an archive at the original revision.

**Re-trace RecurrentGemma decode graphs** if any recurrent block
lacks `past_recurrent_i` or carries a full convolution kernel. The
[corrected state ports](calibration/verification.md#t814-results)
carry the previous K−1 projections and a separate FP32 accumulator.
An old FP32 total can agree even when both ports are wrong. Use
explicit positions and keep each sequence's state together. The
uncached prefill graph returns logits only. The [CPU replay](calibration/verification.md#t815-results)
found stale state on reused native models with a new external cache
and incorrect implicit positions on both tested Transformers builds.
The [configuration checks](calibration/verification.md#t816-results)
cover both folded and unfolded temporal owners. The reader also
checks [head grouping](calibration/verification.md#t819-results)
for the active layers. Supply int64 `position_ids` of shape
`[batch, 1]` for decode. Zero resets that row's accumulator while
the convolution retains its history. For comparisons with unpadded
execution, run each prompt separately. Left padding can change
real token outputs even with explicit positions.

Re-trace both modes to refresh the [RecurrentGemma parameter breakdown](calibration/verification.md#t848-results).
Earlier captures put the recurrent and sliding attention parameters
under `other`. They now count toward `attention_or_ssm`. The unique
total is unchanged. The full model verifier detects the two stale
subtotals in old reports.

For RecurrentGemma, `llm_dag_tracer.semantics.check_paths(graph)`
checks the temporal connections in the observed tanh GELU lowering.
Use the key for the request being verified.

- [Prefill](calibration/verification.md#t836-results) uses
  `recurrent_gemma_prefill` for the causal convolution, implicit
  positions, grouped gates, FP32 scan and ordered readout writes.
  An uncached single token reads the normalized drive directly.
- [Decode](calibration/verification.md#t824-results) uses
  `recurrent_gemma_state` for the explicit histories, update,
  saved states and readout.

Pass the original official meta model and graph to
`llm_dag_tracer.verify.recurrent_geometry(model, graph)` for a
[full-depth check](calibration/verification.md#t837-results).
It returns the matching key, raises on incomplete or contradictory
recurrent evidence and returns `None` for attention-only stacks.
For both modes, `verify.output_projection(model, graph)`
checks the [final RMSNorm and capped logits](calibration/verification.md#t829-results).
It returns whether the embedding and head share weights and raises
on disagreement.

Use these complementary RecurrentGemma checks for prefill and decode.
Pass the original full-depth causal meta model to the `verify` functions.

| Check | Successful result and scope |
| --- | --- |
| [`check_paths(graph)["qkv_rope"]`](calibration/verification.md#t830-results) | `match` for local Q/K/V, partial rotation, ordered cache reads and context layout in the traced attention blocks |
| [`verify.attention_geometry(model, graph)`](calibration/verification.md#t831-results) | `mha`, `gqa` or `mqa` after checking original modules, frequency grids, SDPA scale, sliding mask and the exact KV tails returned by decode |
| [`verify.normalization_paths(model, graph)`](calibration/verification.md#t832-results) | Counts of original norm modules and traced calls after checking embedding scaling, offset RMSNorm, both residuals and the tanh GELU gated MLP through the final norm |

The offline matrix reports [`runtime.native_cache_step`](calibration/verification.md#t843-results)
for a fresh full model with an empty external cache and explicitly
timed decode. With a single-token prefix, a native convolution can
start at the wrong width. In that case the matrix reports
`unsupported` and leaves unconfirmed cache counts unknown.
The supplied-history graph remains independently checkable.

For [recurrent-only decode](calibration/verification.md#t835-results),
the wrapper still requires the full mask extent when a mask is
provided. No attention layer consumes it. The attention checks
return `unsupported` and `None` respectively.

**Re-trace Granite Hybrid models using NoPE and routed Nemotron-H models**
to refresh the [hybrid measurements](docs/model-evidence-v1.md#hybrid-expert-inventories).
Earlier Granite reports can retain an unused rotary base. Earlier
Nemotron-H graphs can assign the router and latent projections to
attention. The v1 schema is unchanged.

**Re-trace earlier Qwen4 MoE text decode graphs** if the grouped index
keys or unfinished group are missing. See the [migration notes](docs/model-evidence-v1.md#migrating-older-graphs)
for the required states and the difference between group capacity and
amortized growth.

**Re-export earlier Mamba and Falcon Mamba decode reports** if one
input token produced multiple output positions. A history mask could
broadcast that token inside the mixer. The cached generation path now
matches the [official single-step work](calibration/verification.md#independent-work-comparison).
Strict causal replay checks the input and output axes even when the
cache dimensions and byte counts agree.

The **native Rust CLI** exports a single [Model Evidence report](docs/model-evidence-v1.md)
from compatible GraphIR files. Its `evidence` commands run without initializing
Python. The Python entry point still produces GraphIR. From the repository root
with cached dependencies, use the public Qwen3-8B config or start directly
with the [checked-in report](examples/qwen3-8b.evidence.json).

```sh
# Build the native executable and select it explicitly.
export HF_HUB_OFFLINE=1
uv run --no-sync -- cargo build --offline --manifest-path rust/Cargo.toml --features cli
target=$(cargo metadata --offline --manifest-path rust/Cargo.toml --no-deps --format-version 1 | python3 -c 'import json,sys;print(json.load(sys.stdin)["target_directory"])')
tracer="$target/debug/llm-dag-tracer"
"$tracer" evidence schema -o out/model-evidence.schema.json
"$tracer" extract --from-config tests/fixtures/upstream/qwen3-8b.json \
  --model-id Qwen/Qwen3-8B --mode decode --cache-len 13 --format ir --no-enrich -o out/qwen3
"$tracer" evidence export out/qwen3 -o out/model.evidence.json
"$tracer" evidence validate out/model.evidence.json

# Read the checked-in v1.0 sample with both consumers.
python3 -I -S examples/read_evidence.py --tracer "$tracer" examples/qwen3-8b.evidence.json
cargo run --offline --manifest-path rust/Cargo.toml --no-default-features \
  --example read_evidence -- examples/qwen3-8b.evidence.json
# Read the freshly exported v1.1 profile as well.
python3 -I -S examples/read_evidence.py --tracer "$tracer" out/model.evidence.json
```

The text width is 4,096 from `hidden_size`. The selected causal LM has
8,190,735,360 unique parameters and 36 ordered increments of 2,048 KV
elements per token per sequence. The sample has no checkpoint headers
(`weights.status = absent`) or captured repository revision (`weak_identity`).
Its FLOPs describe the recorded execution path. A zero counter can mean
unmeasured arithmetic. Use an exact integer reader even above 2^53.

Both examples require a text decode trace with known width. A valid
prefill-only report cannot answer this query. Use `width_evidence` as a
key into the report's `evidence` map for all sources. The `origin` field
shows the first locator. The examples return the reported model ID,
revision, normalized config digest, digest origin and `weak_identity`
reasons. An empty warning list alone cannot establish identity.

Read `full_flops` alongside `compute_coverage` and `flops_per_mac`. The
1.0 sample has partial coverage and omits the MAC convention. Missing
measurements, including the optional parameter inventory, give `null`.
The Rust example validates the full document. The standard-library Python
example passes the same bytes to the native CLI before parsing. Omit
`--tracer` only when the input has already passed native validation.

Export accepts files, directories of `graph_ir*.json` or stdin (`-`).
Validation checks the [schema](rust/schema/model-evidence-v1.json), evidence
targets, layer order and conserved totals. Exit codes are 0 for success,
1 for invalid data and 2 for usage or I/O errors. Verifying the model
itself still requires independent evidence. Keep GraphIR for operator wiring.

### Inspect elementwise FLOPs

The Python CLI can write a separate `elementwise_flops.json` alongside the
usual files. Run this offline from the repository root.

```sh
HF_HUB_OFFLINE=1 python -m llm_dag_tracer.cli extract tests/fixtures/upstream/qwen3-8b.json \
  --no-enrich --mode both --seq-len 8 --cache-len 13 --format ir \
  --with-elementwise-flops -o out/qwen3-ops
```

Each entry covers one component and mode. For this input the expanded
subtotals are 18,069,832 FLOPs for prefill and 2,258,729 for decode. To
inspect a saved graph without tracing again, use the same Python API.

```python
from pathlib import Path
from llm_dag_tracer import GraphIR
from llm_dag_tracer.verify import elementwise_flops

graph = GraphIR.model_validate_json(Path("out/qwen3-ops/graph_ir_decode.json").read_bytes())
report = elementwise_flops(graph)
print(report["counts"], report["traced_subtotal"], report["expanded_subtotal"])
```

Only explicit `aten.add.Tensor` and `aten.mul.Tensor` nodes are inspected.
The subtotals exclude integer work, unknowns and operations with an existing
positive counter. Inspect `rows` for node IDs and reasons. GraphIR and Model
Evidence retain their original two-FLOPs-per-MAC totals and coverage.
See the [counting rules](docs/model-evidence-v1.md#comparing-compute)
and [two-build replay](calibration/verification.md#elementwise-flops).

### Inspect reductions, normalization and activations

Use `--with-operator-work` in the command above to write
`operator_work.json`. This report checks explicit subtraction and true
division, reductions, normalization, activations and special functions.
For linear projections, Conv1d and default addmm with connected operands,
a verified matrix-only counter and a bias vector, it counts one additional
scalar addition per output element. Complex rotary products use six real operations per
element and real scaling of a complex tensor uses two.
Two-sided floating clamps with finite bounds contribute two comparisons
per element in `expanded_other`. The arithmetic subtotal excludes them.
Softplus contributes one threshold comparison per element. The optional
`softplus_bounds` gives inclusive scalar FLOP and special function ranges
while the actual branch work remains unknown. Explicit squares and verified
in-place residual additions contribute one scalar FLOP per element.
The [RecurrentGemma replay](calibration/verification.md#t839-results)
checks the padded Conv1d output before cropping. Decode checks the
explicit multiply, sum and bias separately. A verified in-place
RG-LRU update contributes one addition per accumulator element.
DeepSeek-V3.2 key compaction and Qwen4 MoE grouped prefill can report
conditional scatter additions under `if_binary_attention_mask`.
These rows stay unknown and outside the subtotal without input values.
It **already includes the add and multiply rows**. Adding both files'
subtotals would count those nodes twice.

```python
from pathlib import Path
from llm_dag_tracer import GraphIR
from llm_dag_tracer.verify import operator_work

graph = GraphIR.model_validate_json(Path("out/qwen3-ops/graph_ir_decode.json").read_bytes())
work = operator_work(graph)
print(work["expanded_subtotal"], work["expanded_other"])
print([row for row in work["rows"] if row["status"] == "unknown"])
```

Qwen3-8B decode in this example gives 4,552,489 scalar FLOPs, 442,368
exponentials, 1,513 reciprocal square roots and 128 calls each to sine
and cosine. The 92,160 explicit floating sign changes are listed under
`expanded_other["neg"]`. Sign changes, special function calls and
comparisons have separate units.
The [formulas](docs/model-evidence-v1.md#operator-work)
describe visible operators. They leave the original MAC counters and
partial coverage unchanged. See the [full-depth check](calibration/verification.md#operator-work)
and the [179-path bias audit](calibration/verification.md#t324-results).

The [offline census](tests/operator_gaps.py) reconciles both GraphIR
FLOP counters for each path. Its `recorded_expert_bmm` rows are a
subset of `recorded_flops`. Each token contributes top-k assignments
per routed layer, including repeated visits. The number of distinct
experts visited stays unknown without selections.
[`distinct_expert_bounds`](calibration/verification.md#t535-results)
counts each expert once per layer, and `routed_parameter_bounds`
bounds the corresponding parameter union. For T tokens choosing k
different experts out of n per token, one layer visits between k and
min(T × k, n) experts. A repeated selection still incurs the same
matrix work. Softplus bounds and mask-dependent scatters remain
separate in `conditional`.

For the [reviewed opaque operators](calibration/verification.md#t582-results),
`operators[].expanded_work` reports the number of top-k pairs, search
queries or indexed elements written. Comparison counts and kernel
FLOPs remain unknown. For BLOOM's explicit `baddbmm`, the matrix
FLOPs are already in `recorded_flops`. The scale and addition counts
describe the formula at the output shape and stay outside the totals.

### Audit fused attention

Add `--with-sdpa-work` to the Python extraction command to save
`sdpa_work.json`. Each report checks the two dense matrix products of
visible SDPA calls and estimates scaling, bias and softmax separately.
To replay a saved graph, call `llm_dag_tracer.verify.sdpa_work(graph)`.
Inspect `counts` and `rows` before using `expanded`. Matrix FLOPs already
contribute to the graph total. The [dense reference](docs/model-evidence-v1.md#fused-attention)
does not measure kernel instructions or make compute coverage complete.
For attention, LayerNorm, softmax and the [checked activations](calibration/verification.md#t771-results),
each operand needs a matching weight record or one consistent input
edge. Missing operands leave the site's work unknown. Preserve graph
inputs and edges when extracting a subgraph for replay.

### Graph wiring comparisons

Rust `diff --fail-on-drift` compares connections by operator role, namespace,
label, bound weight names and source/destination ports. The JSON report lists
changed multiplicities under `wiring_changes`. Renumbering nodes or changing
edge order is harmless. Moving the gate projection to the other side of SiLU
is detectable even when shapes and operator counts stay fixed. This local
comparison does not prove equivalence of arbitrary computation graphs.

### Checkpoint shape and sharing evidence

Remote Safetensors file reads request the eight-byte length and then the
exact JSON range. A server ignoring the requested range cannot establish
complete coverage. The [paired Qwen2.5 replay](calibration/verification.md#p69-real-config-and-header)
checks both modes against the original header and a full meta model offline.
Live source identity requires a separate Hub capture.

Run the [paired archive checks](calibration/verification.md#t312-paired-sharded-controls)
with the native binary and development dependencies from the repository root.

```sh
HF_HUB_OFFLINE=1 python tests/evidence_conformance.py "$tracer" out/paired --paired-header
```

The command exports both modes for 16 single-file and 50 indexed cohort
releases, plus Qwen2.5-0.5B and a [separate Dots1 release](calibration/verification.md#t423-results).
The [header pins](tests/fixtures/headers/pins.json)
record the revision, index or header digest and individual shard digests.
For Qwen3 MoE, `llm_dag_tracer.verify.qwen3_moe_inventory(model)`
builds the `header.tensors` map from a full-depth Transformers meta
model. The independent comparison checks each expert matrix. The native
graph still labels the packed banks `unverified_layout`. Bamba uses
an explicit FP16 storage check because its config omits dtype. The
separate `deepseek-ocr.interfaces.json` lists the scope of a partial
check without claiming full parent evidence.

To compare the 66 cohort archives with the [strict public batches](calibration/verification.md#p73-generative-cohort),
set `TRACER_AUDIT_GRAPHS` to the same fresh directory during both
batch runs. Use each build's own binary and archived replay.

```sh
HF_HUB_OFFLINE=1 python tests/checkpoint_cohort.py "$tracer" "$FIRST/reports" "$SECOND/reports" \
  --paired out/paired --graphs "$TRACER_AUDIT_GRAPHS" > out/checkpoints.json
```

`rows[repo].native` preserves the two original checkpoint statuses.
For each match, `archive` adds the pinned storage inventory and direct
layout counts. Single files have `raw_header_sha256` and indexed releases
have `index_sha256`. Qwen3-0.6B, Qwen3-1.7B, Falcon-40B and
[Granite 3.0 1B A400M](calibration/verification.md#t420-results)
store both the embedding and the output table for one shared parameter.
[Zamba 7B](calibration/verification.md#t422-results) stores the nine shared
transformer tensors once for 13 calls. Each call has its own linear projection.
For [65 releases](calibration/verification.md#t439-results) the replay
counts parameters by role directly from archived shapes and checks the
active total for one token with and without embeddings. These include
36 dense releases and the three FP8 releases with index size conflicts.
SmolLM-135M has `archive_mismatch` because the FP32 header conflicts
with the declared BF16 dtype. Its [dtype comparison](calibration/verification.md#t408-results)
groups all 272 tensors under `archive_mismatch.inventory.dtype_mismatches`.
Its shape coverage alone cannot establish a matching inventory.
Twelve releases have `archive.converted` for stacked experts. These include
four Qwen3 MoE, Qwen3 Next, two DeepSeek-V2, [Qwen1.5 MoE and OLMoE](calibration/verification.md#t415-results),
[LFM2 MoE](calibration/verification.md#t416-results) and [two Mixtral releases](calibration/verification.md#t419-results).
`llm_dag_tracer.verify.stacked_expert_layout(graph, config, tensors)`
checks each original expert matrix against its graph bank. Each bank
counts once across both modes. LFM2 reports routing corrections under
`buffer_bytes` separately from expert matrix storage. [Granite 4.0 H Tiny](calibration/verification.md#t417-results)
and Granite 3.0 1B A400M store the banks intact under older names,
allowing direct shape checks.
[Qwen3 Next](calibration/verification.md#t426-results) has 48 decoder
layers and one separately stored multi-token predictor. Its
`archive.inventory.mtp` records 1,553 tensors outside the decoder's
unique and active counts. The full archive includes their 3,300,942,848
bytes. The offline [predictor check](calibration/verification.md#t571-results)
records the framework config blocker, any diagnostic overrides, additional
parameters, meta logits and draft cache under `predictor`. DeepSeek V3 and
R1 run with their original configs. Qwen3 Next and DeepSeek V3.2 need
explicit predictor schedules on a copy. All four leave `accepted_tokens`
unknown. Only the synthetic CPU control observes numerical acceptance.
The three [DeepSeek FP8 releases](calibration/verification.md#t429-results)
have `archive_conflict`. Their full decoder shapes and counts agree with
the headers. Their declared index byte totals exceed the sum of all
tensor spans. The replay retains both numbers, checks the 116 stacked
expert banks per model and reports predictor storage separately.
With `--paired`, these three conflicts and
SmolLM-135M include a [storage_delta](calibration/verification.md#t583-results)
section. Its signed byte differences are stored bytes minus the reference,
broken down by physical dtype. For DeepSeek the reference is the original
index total. For SmolLM it is the hypothetical size of the stored tensors
at the declared BF16 width. Neither comparison changes the verdict.
The [FP8 audit](calibration/verification.md#t768-results) reports decoder
and predictor scale counts and cross-shard pairs in `storage_delta.fp8`.
The matrix reader also checks each dtype's byte count separately.
The scale format declaration and the header's stored dtype are distinct.
The [FP8 layout check](calibration/verification.md#t1164-results)
accepts `n_routed_experts` or `num_local_experts` on V3 and V3.2.
V3.2 also accepts a legacy `num_experts` count. All supplied counts
must agree. A null legacy input is ignored, while a null live alias
is invalid. The [source check](calibration/verification.md#t1169-results)
retains the original key and prefers the native name when both agree.
For V3.2 the inventory also checks each
explicit `mlp_layer_types` entry against the stored dense prefix
and sparse suffix. The appended predictor is counted separately.

Without headers, [`mlp_partition`](calibration/verification.md#t1170-results)
compares the V3.2 folded layer groups with the explicit MLP schedule
or declared dense prefix. The full meta comparison reads the original
MLP classes independently. Both checks can locate a change of group.
The same grouping can represent a global exchange of dense and sparse
labels. Use the graph parameters or physical tensors to verify the
labels themselves. An unfolded layer list or an empty trace list
leaves this check unknown. Conflicting folding evidence is reported
as a [conflict](calibration/verification.md#t1178-results).

When the declarations establish active V3 or V3.2 routers, the
[group checks](calibration/verification.md#t1171-results) reject
uneven splits, fewer than two experts per group and selections beyond
the available groups or experts. Raw comparisons use supplied values
only. Folding checks the effective settings including defaults.

With a complete tensor match, the Python verifier exposes
[`checkpoint.storage_bytes_by_role`](calibration/verification.md#t534-results).
Sum `parameters`, `stored_aliases`, `mtp_parameters`, `buffers` and
`quant_aux` to recover the physical tensor bytes. Only an alias with
its own stored span contributes bytes. Predictor buffers and scales
belong to the last two groups. The existing `mtp.storage_bytes`
already includes them. A missing or mismatched tensor leaves the
partition unknown. An index size conflict stays visible even when all
individual spans match.

The [partial-block control](calibration/verification.md#partial-fp8-blocks)
explains why the 576-row projection requires five rows of scales.
The additional `dots-studio--dots.llm1.base.json` replay checks 23,424
routed matrices and accounts for BF16 correction buffers separately
from the FP32 buffers in memory. Its repository and revision differ
from the rednote-hilab capture, which remains unpaired.
In paired mode, [`archive_unavailable`](calibration/verification.md#t511-results)
records `missing_indexed_shards` for that capture and
`no_safetensors` for the reviewed RWKV and Nemotron Mini revisions.
The paired audit and verification matrix include the pinned [file listings](tests/fixtures/headers/unpaired)
under `archive_gap`. For Dots, `missing_shards` names all 67 files absent
from the original listing. For Nemotron Mini and RWKV, `files` gives
container sizes. Tensor spans, dtypes and index applicability remain
unknown for both releases.
These checks establish geometry and storage. Learned values remain untested.
Omit both flags to audit original coverage without a graph archive.

For [Phi-3.5-MoE](calibration/verification.md#p97-phi-35-moe),
`llm_dag_tracer.verify.phimoe_inventory(model)` reverses the built-in
expert packing for comparison against the original 17 shards. It
checks cache ownership, grouped heads, scaling and the four attention
projections at all 32 layers, plus all 65 affine LayerNorms, the
embedding and the untied, biased language head. The command also writes
`phi-3.5-moe-instruct.inventory.json`. It keeps
Microsoft's declared config and task mappings separate from the built-in
classes. A complete storage match alone cannot establish equivalent model
behavior.
The [LongRoPE check](calibration/verification.md#t499-results) compares
both FP32 frequency tables, the selected buffer and the actual rotations
at contiguous positions. The summary records the built-in control's
own config hash, prefill and direct decode observations at length 4,097.
The [32-layer generation replay](calibration/verification.md#t576-results)
records the selected buffer, actual rotations, differences from the
publisher formula and logits dtype under `built_in_control.generation`.
It follows the live SparseMixer inputs, expert IDs and weights to
each of the 32 expert banks. `sparsemixer_slots` counts the ID
elements passed to those banks on meta tensors. A separate
[one-layer BF16 test](calibration/verification.md#t724-results)
checks numerical choices on synthetic CPU inputs. It also measures
the change in last-token logits when only the rotary phases follow
the publisher formula.
At length 4,097 the built-in model rebuilds its cache and switches the
frequency buffer. Its emitted rotations still match the short factors
through the final chunk ending at 8,193. The built-in head returns BF16
logits where the publisher code casts to FP32. The original release
remains outside the strict passing set.

To compare [OpenELM-270M layer layouts](calibration/verification.md#t529-results),
run the full decoder and the three folded attention profiles offline.

```sh
HF_HUB_OFFLINE=1 python examples/verify_openelm.py out/openelm --tracer "$tracer"
```

The replay follows the 12/3, 16/4 and 20/5 query/KV head counts through
normalization, rotation, the unexpanded cache and grouped attention.
It checks the V connections, rotary buffers, both rotation terms
and gate/up widths against each layer's own dimensions. An independent
[CPU control](calibration/verification.md#t578-results) compares cached
FP32 block outputs, keys and values against full FP64 causal attention
across all 16 profiles with synthetic parameters. The
[full decoder test](calibration/verification.md#t722-results) also checks
token lookup, final RMSNorm and the 32,000 shared logits for two rows
of 14 tokens, both together and in chunks of 8, 5 and 1. The two cache
conventions agree when each key is rotated exactly once for attention.
Passing rotated keys directly into the Apple replay changes the logits.
These checks use local equations and synthetic weights. The original
task still requires custom code. The summary retains all 16 KV costs.
Varying head counts and intermediate widths remain unset in the scalar
Model Evidence fields.

To compare the full [DeepSeek-OCR and Unlimited-SVG inventories](calibration/verification.md#t317-results),
run the following with a new output directory.

```sh
HF_HUB_OFFLINE=1 python examples/verify_deepseek_ocr.py out/ocr-svg --tracer "$tracer"
```

Each directory contains the prefill and cached decode graphs,
`model.evidence.json`, the original `config.json`, a `source.lock.json`
with the source and graph digests, and a `summary.json` with checkpoint
counts by component. Retain a separate trusted copy of the lock for
later replay. The [parameter_activity](calibration/verification.md#t580-results)
section counts each parameter referenced on the logits path once per
call, including whole embedding and expert tables. Tiled views reuse
the visual parameters. Cached text decoding skips them. The separate
range for distinct routed expert elements accounts for repeated choices
across positions. A zero-weight graph cannot identify which experts
were selected.

The [processor check](calibration/verification.md#t531-results)
records the pinned processor digest, declared resolution, replay canvas
and image position count separately. The local replay uses installed Transformers layers and
reviewed PyTorch code. It keeps the declared task separate from the
executed `ParentReplay` class. A complete storage match leaves
`parent_verified` false. The [attention checks](calibration/verification.md#t410-results)
follow each output projection back to its query, mask and the exact
key and value tensors returned to the caller.
The [SAM check](calibration/verification.md#t502-results) follows each
view from its stride-16 pixel projection through 12 attention blocks
and both stride-2 downsamplers. It distinguishes 14 × 14 windows from
global attention at blocks 2, 5, 8 and 11. See the [image layouts](calibration/verification.md#t316-results)
for how row markers and the final separator affect context length.
The example uses [recorded prompt IDs](calibration/verification.md#t532-results)
by default. OCR uses one BOS, 273 image positions and four text tokens
for a total of 278. SVG uses one BOS, 1,057 image positions and two text
tokens for a total of 1,060. To reproduce the IDs locally, add
`--tokenizers DIR` with `DIR/deepseek-ai/DeepSeek-OCR/tokenizer.json`
and `DIR/baidu/Unlimited-SVG/tokenizer.json` from the pinned revisions.
The summary records the digest only when the file was checked.
`ParentReplay` retains its four-token synthetic control unless called
with `release_prompt=True`.

The [fusion check](calibration/verification.md#t503-results) follows
the class token, position grid, all 24 CLIP blocks, CLS removal, SAM
patch order, projector parameters and crop rows into the prompt.
Eager prefill with concrete IDs requires
placeholder 128815 at every image position and nowhere else. Meta
traces check the span and its producers without observing ID values.
The [decoder check](calibration/verification.md#t579-results) follows
the inserted states through 25 RMSNorm operations, both residuals of
each block and the BF16 head with its final FP32 cast. The processor
check also verifies padding and dilation at all three SAM downsampling
operations.
The 2,048-pixel SVG example disables cropping. Tiled SVG inputs only
exercise the separate default inference path.

`ParentReplay.check_boundary(decode, previous=prefill)` checks the
handoff between consecutive graphs. It verifies all 24 cache ports,
the BF16 storage rate, causal mask bounds and rotary positions. The
previous graph may also be a decode. This compares graph structure
and tensor descriptors. No cache values or generated tokens are read.

For [the two pinned local replays](calibration/verification.md#t720-results),
`check_boundary(prefill)` also checks both visual towers, patch positions,
crop markers and image insertion. When verifying exported evidence,
provide the source lock and captured revision. The prompt takes no
history and returns 12 ordered K/V pairs. A paired decode must consume
that prompt length and append one token. The report checks port geometry.
Use the graphs to check the operations and the actual injection path.

To [verify the SVG release example](calibration/verification.md#t721-results)
again, supply both graphs and the retained lock.

```sh
dir=out/ocr-svg/unlimited-svg
HF_HUB_OFFLINE=1 python -m llm_dag_tracer.verify \
  "$dir/model.evidence.json" "$dir/config.json" --component model \
  --tracer "$tracer" --strict --require-identity captured \
  --lock "$dir/source.lock.json" --prefill-graph "$dir/prefill.graph.json" \
  --decode-graph "$dir/decode.graph.json"
```

This checks the declared SVG task, the uncropped 2,048-pixel path
through SAM and CLIP, the 1,060-token prompt and its first cached
step. Use `dir=out/ocr-svg/deepseek-ocr` for the separate OCR release.
The summary lists `graph_checks` separately. Matching partial FLOP
coverage still leaves unmeasured work. Both examples run the local
`ParentReplay` and keep `parent_verified=false`.

To replay [xLSTM-7b](calibration/verification.md#t319-results), use the
native Transformers implementation with the development dependencies
and a new output directory.

```sh
HF_HUB_OFFLINE=1 python examples/verify_xlstm.py out/xlstm --tracer "$tracer"
```

`summary.json` records the requested Triton kernels, the native
alternatives, the six-shard inventory and a synthetic CPU comparison
at 63–65 and 127–129 tokens. The first backend is compared with
its own individual steps. The [all-block check](calibration/verification.md#t577-results)
also checks each native kernel selector and bound inference function.
It feeds each of the 32 backends the same 63 + 1 + 65 synthetic tokens
and nonzero initial states. `all_blocks_fp64_max_abs_error` reports
the largest deviation from an independent FP64 recurrence for each
output and carried state at each boundary. A separate
[continuation test](calibration/verification.md#t501-results) compares
63 + 1 + 65 tokens with a single call at the release head widths,
including an emulation of NX-AI's padding rules.
The [two-row check](calibration/verification.md#t723-results) records
the native CPU backend, output and state dtypes, and errors after each
of four calls in `native_padded_batch`. It follows the publisher's
padding convention at block 31 and carries the complete padded state
into the next call. The reference uses only valid tokens.
`requested_runtime` records local CUDA availability, package discovery
and rejected selectors separately. A successful CPU comparison cannot
establish Triton equivalence.
The two graphs and `model.evidence.json`
identify the local native control. Its 32 recurrent blocks require
134,480,896 fixed state bytes per sequence with no token-growing KV
storage. The [state check](calibration/verification.md#t530-results)
requires a separate compact FP32 allocation per native C, n and m
tensor. It rejects broadcast views and slices of larger allocations.
The [native graph checks](calibration/verification.md#t462-results)
verify each gate, state update, normalized readout and cache write for
an eight-token prompt and one decoded token after 13 prior tokens.
The original Triton backend remains unverified.

For an ordinary weight, `matched` with a header requires the exact shape in
axis order. `shape_mismatch` keeps the observed `checkpoint_shape` and lists
the name in `missing_traced_weights` so strict validation fails. A missing
weight may use a surviving alias only when the model registered both names
on the same parameter object. The tracer records those names in
`weights[].tied_aliases`. Legacy graphs lacking that proof cannot pass a
strict tie check. Matching dimensions alone do not prove sharing.

The `fused_or_packed` status covers separate expert matrices, split lookup
tables, packed quantization keys and bitsandbytes NF4/FP4 state. Transformers'
Qwen3-VL MoE conversion also allows axes 1 and 2 to swap for stacked
`mlp.experts.gate_up_proj` and `mlp.experts.down_proj` tensors. This exception
does not apply to attention projections.

`enrichment.safetensors.coverage` expands each folded weight to its original
layer positions. `expected` and `verified` count names. `verified_params`
counts elements once per parameter identity. `missing` and `shape_mismatches`
give the affected original names. Index entries without headers are
`index_only`. Packed and transformed storage stays in `unverified_layout`
when a direct shape comparison is unavailable.

Use `validate --strict-weights` to reject observed missing or incompatible
weights, including late layers. For a complete component check, request all
shard headers and use the stronger gate below.

```sh
llm-dag-tracer extract Qwen/Qwen3-8B --all-shards --format ir --stdout --quiet |
  llm-dag-tracer validate - --require-full-weights --json
```

Only `weight_coverage: "complete"` passes this gate. It requires all shards,
all original shapes, matching component parameter totals and evidence for
ties. Config-only graphs remain valid without this flag and report `absent`.
Older audits without expanded counts report `legacy`. A header check cannot
verify tensor contents or modules outside the selected component.

### Active parameter conventions

For a uniform Top-K MoE, `active_param_count_incl_embedding` subtracts
`moe_routed / num_experts × (num_experts - K)` from the component total.
Shared experts and their gates, routers, dense layers and untied heads stay
in both counts. `active_param_count_excl_embedding` additionally removes the
whole embedding bucket, including a tied head counted once there. Both values
are unknown for routed tensors without valid routing counts or an integral
per-expert size. These conventions describe parameter capacity on a token's
path. Actual rows read by a lookup and FLOPs are separate measurements.

Qwen4-35B-A3B text routes 8 of 256 experts per layer. Its embedding bucket
contains 508,559,360 token parameters and one sparse PLE n-gram table of
160,003,584 × 128 = 20,480,458,752 parameters. The optional
`summary.sparse_ple_params` measures just the lifted tables. Subtract it
once from the inclusive count to keep the vocabulary and the PLE projections.

| Text component scope | Parameters |
| --- | ---: |
| All experts, all embeddings | 55,518,065,792 |
| Top-8 including all embeddings | 24,312,444,032 |
| Top-8 including token embeddings, excluding PLE tables | 3,831,985,280 |
| Top-8 excluding the entire embedding bucket | 3,323,425,920 |

For prefill and single-token decode,
[`verify.qwen4_hybrid_paths`](calibration/verification.md#t521-results)
checks which layers own the grouped selector, PLE lookup, histories
and expert projections. The pinned text model executes 1,132,462,080
expert projection MACs per token across 40 layers. This excludes
router and shared gate projections.

### Encoder and decoder parameter totals

For BART, T5, mT5, UMT5 and LongT5 backbones and conditional generation models, read
`summary.seq2seq_params.unique` from a decoder graph for the complete parent count.
The decoder trace retains the encoder, so the tracer can compare parameter
identity and report `shared_names` on the same parent. The identity is
`unique = encoder + decoder - shared + parent_only`. Each component keeps its
own `summary.full_param_count`. Read the parent total once across prefill and
decode. An absent inventory leaves the parent count unverified.

For example, BART Base shares 38,603,520 parameters across its two components
and has 139,420,416 unique parameters. Its declared `BartModel` returns decoder
hidden states. T5 Small shares 16,449,536 parameters and has 60,506,624 unique
parameters including its tied vocabulary projection. The
[three additional T5 variants](calibration/verification.md#archived-t5-variants)
all share input and output weights in both tested builds, even though their
archived configurations specify `tie_word_embeddings=false`.

### Multimodal component coverage

`full_param_count` expands repeated layers within the selected component.
The components below omit entire parent modules. The parent column comes
from independent, full-depth Transformers models on the meta device.
The offline test compares every included parameter name and shape, then
accounts for the following exclusions once.

| Model | Traced components combined | Excluded parent parameters | Parent total |
| --- | ---: | --- | ---: |
| Gemma 3 27B | 27,426,212,336 | `model.multi_modal_projector` 6,194,304 | 27,432,406,640 |
| Llama 4 Scout | 108,620,822,016 | `multi_modal_projector` 20,971,520 | 108,641,793,536 |
| Qwen2.5-VL 72B | 72,165,069,056 | `lm_head` 1,245,708,288 | 73,410,777,344 |
| Qwen2.5-Omni 7B | 8,386,816,512 | `thinker.lm_head` 544,997,376, `talker` 1,351,360,256, `token2wav` 449,051,264 | 10,732,225,408 |

The Gemma and Scout tests reproduce the relevant dimensions. Both Qwen tests
use pinned repository configs. The Omni config declares `Qwen2_5OmniModel`.
The reference uses the framework's `Qwen2_5OmniForConditionalGeneration`
with audio output enabled. These counts provide no evidence of execution
or checkpoint coverage for the excluded modules.

The [Omni verifier](calibration/verification.md#p71-multimodal-parents)
reports the Thinker scope separately. Its 8,931,813,888 parameters include
the untied output head. The vision merger and audio projection belong to
their respective towers. Strict verification of either tower requires an
observed output width that agrees with the official projection and text
embedding. Equal widths alone cannot establish the injection path.

To check one image through the official Qwen2.5-VL or Omni Thinker meta model, run
`verify.qwen_vl_forward(config, height=112, width=224)` with the raw parent
config. It measures BF16 patch embeddings, merger input and output, the
decoder and LM head, and cache sizes before and after a one-token step.
It checks patch coordinates, local and full attention boundaries, the
window permutation and its inverse before insertion. Pass `left_padding=3`
to include masked KV slots. `image_span` is the half-open physical token
interval, `next_position` the logical continuation index and
`window_patch_counts` the local patch counts before merging. The
[variable-grid checks](calibration/verification.md#t483-results) use
eager text attention for padded prompts. The [Thinker probe](calibration/verification.md#t366-results)
excludes audio, video, the Talker and waveform synthesis.
Use dimensions divisible by the patch and merge factors. The
[pinned examples](calibration/verification.md#t343-results) exercise
packed inputs with synthetic tokens. These observations are separate
from tower exports and do not test pixel preprocessing or numeric accuracy.

Use `verify.qwen35_forward(config)` with the original Qwen3.5 dense or
MoE parent config and its explicit layer schedule. The [joint image
probe](calibration/verification.md#t520-results) follows six merged
image tokens through the first decoder block and checks the original
hybrid stack, logits shape and cache updates on the next token.
It passes the continuation position explicitly after checking the
parent's multimodal positions and delta. The result covers one
synthetic prompt and a direct decode on meta.

Use `verify.gemma3_forward(config)` for the original Gemma 3 conditional
generation class with a square image grid and a local window up to 4,096.
The [27B dimension control](calibration/verification.md#t522-results)
follows 4,096 patches through pooling, normalization, projection and
insertion of 256 image tokens. It checks both masks on CPU and their
use at every text attention call on meta, including one cached step.
This test uses synthetic dimensions and inputs.

Use `verify.scout_forward(config)` for a [two-image Scout
control](calibration/verification.md#t523-results). It follows the
original parent through projection, ordered placeholder replacement,
all 48 MoE layers and a cached continuation. The reference selects
one expert per token while executing two packed products over all
16 banks. The probe reports the two counts independently.

For a [two-row Qwen2.5-VL probe](calibration/verification.md#t504-results),
call `verify.qwen_vl_batch(config)` with the raw VL parent config. The fixed
prompt packs three images and two videos, with 24 masked slots in the second
row. Each span gives the row, physical start and exclusive end. The probe
checks window and frame boundaries, media ownership, generation positions,
logits shapes and BF16 cache bytes through one decode step.
The [placement checks](calibration/verification.md#t553-results) follow
patch rows and both rotary tables through window gathers, then check
the merged rows and text positions at the first decoder layer.
With TorchVision installed, pass the parsed [72B preprocessor
settings](tests/fixtures/upstream/qwen2-5-vl-72b/preprocessor_config.json)
as `preprocessor=` to the same call. The [raw controls](calibration/verification.md#t572-results)
start with three synthetic RGB images and two videos on CPU. They check
the resized and normalized patch rows, repeated frames, expanded marker
IDs, modality labels, padding and timing before the BF16 meta forward.
The six-token control vocabulary only exercises marker placement.
The two values in `seconds_per_grid=(0.5, 1.0)` specify seconds per temporal
group for each video. The [timing check](calibration/verification.md#t640-results)
uses the actual FP32 intervals before scaling and rejects positive
inputs that round to zero. With `(1.25, 0.5)` on the pinned 72B config, Transformers
5.26.0 puts text inside the video's time range. The probe reports the first
conflict at column 53. The tested 5.28.0.dev0 checkout advances past that range.

For Qwen2.5-Omni speech, `extract_graph(path, component="audio")` keeps
the declared `nb_max_frames` and pads only the final chunk of each item
inside the encoder. The output contains `(frames + 1) // 4` rows per
utterance. A separate [speech probe](calibration/verification.md#t484-results)
checks one utterance through the official meta components.

```python
from llm_dag_tracer.qwen_omni import speech_forward

report = speech_forward(config, frames=203)  # raw Qwen2.5-Omni parent config
```

The probe uses forced text and codec IDs, an explicit Thinker to Talker
handoff and synthetic speaker conditioning. It checks one cached step
per decoder and one Token2Wav integration interval through the BigVGAN
output convolution. It does not run automatic sampling, load speaker
data or produce audio samples.

For the [joint Thinker probe](calibration/verification.md#t505-results),
use the same raw parent config with a synthetic image, speech and text.

```python
from llm_dag_tracer.qwen_omni import joint_forward

report = joint_forward(config, frames=59)
```

The pinned 7B parent produces 15 rows each for the image and the
59-frame utterance. The probe follows both projections to their own
placeholder spans and checks the decoder's position inputs. It traces
keys and values into the cache at prefill and two forced continuations.
Here the logical positions are 26 and 27 while the physical cache
grows from 36 to 38 slots. Use `frames=203` for a partial second
audio chunk. The joint probe stops at the Thinker's text logits.

For [Qwen3-Omni Instruct](calibration/verification.md#t524-results),
use the raw parent configuration with a 101-frame speech control.

```python
from llm_dag_tracer.qwen_omni import qwen3_speech_forward

report = qwen3_speech_forward(config)
print(report["native_position_error"], report["codes"], report["waveform"])
```

Both tested Transformers versions read a missing `talker_config.audio_config`
when preparing positions for speech. The probe records the failure and
uses independently checked Thinker positions to exercise the remaining
Talker, code predictor and Code2Wav stages. The returned shapes describe
forced tokens and meta tensors. Automatic generation remains unverified.
The [chunk control](calibration/verification.md#t554-results) verifies
100 + 1 real mel frames before padding. It decodes the same three code
frames in one pass and in two overlapping chunks. Compare
`report["waveform"]`, `report["chunked_waveform"]` and
`report["chunk_samples"]` for the effect of context cropping.
Set `frames=801` to [cross the encoder attention window](calibration/verification.md#t573-results).
Eight 100-frame chunks and one tail frame give `audio_boundaries` of
`[0, 104, 105]` after convolution. The probe follows the position views
and rotary tables into every Thinker and Talker text attention layer.
The input must fit one convolution batch. It represents one complete
mel sequence, with forced continuation after prefill.

Use `qwen3_media_batch(config)` from the same module to check the
[two-row Thinker batch](calibration/verification.md#t525-results).
It follows three images and two videos through both the final
projection and three DeepStack additions. At 13 positions per second,
the video clocks retain fractional coordinates. The two prompts
continue at 20.5 and 16.5 with the same physical cache length.

### Sentence embedding scope

Repository tracing recognizes a declarative Sentence Transformers pipeline with
a root Transformer, `1_Pooling` (CLS or last non-padding token), and optional
`2_Normalize`. The graph returns `sentence_embedding` with shape
`[batch, hidden_size]`. It records the original declaration, selected backbone,
pooling mode and loaded manifests. Conflicting LM head keys or incomplete
checkpoint evidence produce warnings. Use `validate --strict-warnings` to reject
these cases. Pooling width mismatches stop tracing. Extra stages such as Dense
are unsupported and leave a warning on the config-only graph.

For Qwen3-Embedding-8B the repository pipeline selects `Qwen3Model` and outputs
one 4096-wide vector per example. Raw config input or `--no-enrich` keeps
`Qwen3ForCausalLM` and outputs vocabulary logits. BGE-M3 uses CLS pooling with
1024 features. This scope excludes any separately trained sparse or multi-vector
retrieval heads.

For standalone custom PyTorch repositories whose `config.json` lacks a Hugging Face `model_type` (and whose modeling code lives in an external GitHub package, e.g. custom World-Action / TTS models), instantiate the `nn.Module` on `meta` with `init_params_on_meta()` and trace it directly via `trace_nn_module(..., checkpoint_source=...)` (supporting local directories, Hugging Face repo IDs, and ModelScope URLs for zero-weight `safetensors` header auditing).

Exit codes: `0` success, `1` runtime / trace / validation error (written to `stderr`), `2` CLI usage error.

## Calibration, Sweep & Examples

The [offline audit](calibration/verification.md#t666-results) covers 145
synthetic numerical profiles. The locked build passed 139 and the tested
source checkout passed 141. Two isolated copies passed all 145 after
applying the [RWKV fix](calibration/verification.md#t638-results) to both
and the [video position fixes](calibration/verification.md#t641-results)
to the lock copy. The tracer leaves installed packages unchanged.
The [strict public cohort](calibration/verification.md#t666-results)
passed 69 of 75 pinned releases in both environments. The
[six remaining releases](calibration/verification.md#t653-results)
have partial evidence. Synthetic runs do not establish the values of
pretrained weights.

### Per-release field verification

The [T773 matrix audit](calibration/verification.md#t773-results)
reproduced all 5,995 cells on the 69 native passes. Of 5,673 applicable
cells, 5,197 verified and 476 remain open. The [configuration inventory](calibration/verification.md#configuration-evidence)
counts raw declarations separately. A model can have verified parameter
counts and still lack a context limit or a complete computation total.

With the [offline inputs](calibration/verification.md#t736-results) for
one build, generate a local matrix and inspect individual observations.

```sh
export HF_HUB_OFFLINE=1 PYTHONPATH=tests:src OMP_NUM_THREADS=1
python tests/verification_matrix.py "$BIN" "$FIRST" "$SECOND" "$REFERENCE" "$EXPANSION_CACHE" \
  --graphs "$GRAPHS" --paired "$PAIRED" --controls --patched-numerics > matrix.json
python tests/matrix_report.py matrix.json --cohort public --model HuggingFaceTB/SmolLM-135M \
  --group checkpoint --details --require-field checkpoint.tensor_shapes
python tests/matrix_report.py matrix.json --field outputs --profile '{"mode":"decode","batch_size":1}'
python tests/matrix_report.py matrix.json --reason index_range_disagreement --details
python tests/matrix_report.py matrix.json --cohort public --field rope_scaling --details
python tests/matrix_report.py matrix.json --cohort public --field traced_flops --details
python tests/matrix_report.py matrix.json --cohort public --field full_flops --details
python tests/matrix_report.py matrix.json --cohort public --field scalar_flops --details
```

The SmolLM query verifies tensor shapes and byte counts while reporting
272 dtype differences. Requiring `checkpoint.storage_dtype` exits 1.
Each observation links to its matrix cell and retains the source pointers.
Use `--cohort public` to count pinned releases separately from fixtures.
Fractions apply only to selected cells. Empty scopes return null.
The reader checks the values, types, units and source records behind
each selected verified cell. A stale match fails with its matrix pointer.
A verified `compute.coverage` cell confirms the reported classification.
Inspect its value with `--details`. Both `partial` and `unknown` leave
total work unresolved. The [reader](calibration/verification.md#t874-results)
requires a `complete` label, both product totals and no opaque sites
for the same component, request and trace before accepting a complete
FLOPs claim. A single-field query still checks that evidence. For
`compute.flops_per_mac` the verified convention is two FLOPs per MAC.
Use the graph replay below to recompute individual subtotals.

The [activation byte checks](calibration/verification.md#t875-results)
use unsigned 64-bit counts from the same graph summary. When both
counts are verified, expanded bytes must be at least the traced
bytes. A missing layer repeat count can leave the expanded value
unknown while the traced value is still verifiable.
For [public requests](calibration/verification.md#t876-results),
the independent `trace.folded` cell must identify the same component,
profile and trace index as the compute field. On an unfolded graph,
both verified activation counts must agree. The same equality applies
to complete FLOPs totals. Reference cohorts without public trace cells
retain the checks within their compute records.

For [checkpoint matches](calibration/verification.md#t812-results)
the digest and shard count must agree with the embedded inventory.
The reader also checks the relevant tensor issues, byte totals or
index metadata for the selected field. A dtype discrepancy can coexist
with verified tensor shapes. Use `--baseline` with an independently
trusted matrix to detect coordinated changes to an archive and its cells.

For a [public parameter count](calibration/verification.md#t877-results),
even a query limited to `parameters.unique` checks the nine functional
roles against the full text inventory. Each role must be present once
with the original model source, unit and pointer. The roles count each
shared parameter once. Buffers and physical storage are separate.
The sum alone cannot detect an equal transfer between roles.

For [active counts](calibration/verification.md#t878-results), a
dense model uses every role. For the pinned MoE models, divide
the routed parameters by the expert count, then subtract the slots
of the unselected experts from the unique total. Both expert counts
need config evidence from both traces. Shared experts stay active.
`parameters.active_excl_embedding` also subtracts the embedding role,
including when it shares weights with the output head. These are
per-token counts, independent of how many experts a batch visits.

`--require-field` checks every selected release against its planned requests.
For public traces this includes batch 1 with eight prefill tokens and a
one-token decode after 13 cached tokens. The reader takes the dtype from
the corresponding graph comparison. Missing or substituted profiles
appear under `failures` with `expected_profiles`. Cache fields require
decode only. Use `--profile '{"mode":"prefill"}'` to check prefill alone.
Reference fixtures retain their own modes. Duplicate releases or cells
in the selection fail even when their verdicts agree.

For [public input and output queries](calibration/verification.md#t886-results),
the reader checks the ordered integer arguments against the selected
request. Decode includes the prefix in the mask length. RWKV decode
uses token IDs and recurrent state alone. Logits must have one row per
batch and token and match the verified vocabulary width. The reader
allows floating logits even when a BF16 model returns FP32. Replay
the original graphs to verify the exact output precision.

For [public layer maps](calibration/verification.md#t887-results),
`layers.representative` checks both folding flags, the declared depth
and the layer schedule. Unfolded layers own their own state. Reused
indices must map to the same layer type. Distinguishing representatives
of the same type still needs the original graph and model.

For [public cache fields](calibration/verification.md#t884-results), even a
single-field query uses the verified depth, layer types, representative
indices and paired decode tensors. For example, inspect the per-sequence
fixed state of a model with both BF16 and FP32 ports.

```sh
python tests/matrix_report.py matrix.json --model Qwen/Qwen3-Next-80B-A3B-Instruct \
  --group cache --field fixed_state_bytes --require-field cache.fixed_state_bytes --details
```

The reader expands folded layers and counts each port at its own
precision. The token growth checks include the per-layer element
counts and their sum. Fixed states contribute zero growth. The layout
comes from the observed roles. These checks cover the pinned decode
from 13 to 14 tokens. Grouped capacity and saturated windows need
separate rate evidence. A coordinated change to all supporting cells
still needs `--replay-native` or a trusted `--baseline`.

For [RWKV runtime shapes](calibration/verification.md#t818-results)
the reader also checks batch size, one-token output and the verified
text vocabulary. A query limited to `runtime.logits_shape` still needs
that vocabulary evidence. Batches two and three remain mismatches
on the current native builds.

To inspect the [raw configuration inventory](calibration/verification.md#t760-results)
for the 69 native passes, use the same build, matrix and offline caches.

```sh
python tests/config_inventory.py matrix.json "$EXPANSION_CACHE" > config-inventory.json
```

Each release has typed JSON pointers under `raw`, a separate `defaults`
table and the aliases used for that config class. Comparison pointers
are relative to the matching case in the input matrix. Unmapped entries
produce exit 1. A link to a derived width or an effective setting
does not verify the underlying raw inputs individually.

Replay the [291 declarations from the T773 review](calibration/verification.md#t811-results)
with the pinned configurations, graph directory and checked-in header archives.

```sh
python tests/config_review.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" > review.json
```

The [checklist](tests/fixtures/t773-config-review.json) freezes the original
repositories and JSON pointers. Each run reads the values from the pinned
config bytes and repeats the observations. Inspect `cases[].items[]`
for each typed declaration, its audit and any supporting `evidence`.
The command writes the report and exits 1 while any pointer remains
`unresolved`. The decoder, position, router and recurrent checks must
agree with the text component, both graph digests and both request
profiles, including precision. Missing or inconsistent required
evidence aborts the run.

| Scope | What the observation supports |
| --- | --- |
| `inference` | A decision exercised by this model or request |
| `prefill` | A chunk width in the prefill scan only |
| `generation` | [Output positions](calibration/verification.md#t793-results) after generation input preparation, checked separately from ordinary forward |
| `storage` | [Physical FP8 layout or appended depth](calibration/verification.md#t780-results) from pinned headers |
| `quantized_layout` | [Activation parameter ownership](calibration/verification.md#t808-results) before weight loading under dynamic and static FP8 |
| `synthetic_conversion` | [UE8M0 rounding and reconstruction](calibration/verification.md#t809-results) on synthetic CPU tiles |
| `initialization` | [Synthetic time steps](calibration/verification.md#t782-results) generated by the official initializer |
| `inactive`, `overridden`, `stored_only` | A disabled, superseded or retained value, with no inference credit |
| `unresolved` | No supported conclusion for this pointer |

For DeepSeek-R1, V3 and V3.2, the two FP8 controls have separate
scopes. The dynamic decoder has no activation scale parameters.
The static control adds FP32 scalars and per-expert vectors. V3.2
also uses one-byte UE8M0 scales in the conversion experiment. Its
published inverse scales have F32 headers. Neither observation
identifies their learned values or measures an FP8 forward.

Filter the 14 remaining declarations with
`jq -r '.cases[] | .repo as $r | .items[] | select(.scope=="unresolved") | [$r,.source,.type,(.value|tojson)] | @tsv' review.json`.

To compare [parallel plans](calibration/verification.md#t810-results)
when changing only `pretraining_tp` or `ep_size`, run

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --parallel-plans > plans.json
jq '.cases[] | select(.checks != {}) | {repo,checks}' plans.json
python -m pytest -q tests/test_parallel_fields.py
```

The diagnostic checks all 14 edits and the concrete plans under
separate distributed settings. Its success leaves the training
partition and deployment unknown. The two-process test requires
Gloo and local loopback sockets. It partitions synthetic expert
IDs on CPU without loading pretrained weights.

To inspect the [LFM2](calibration/verification.md#t785-results),
[StarCoder2](calibration/verification.md#t786-results),
[Mamba](calibration/verification.md#t789-results),
[Granite Hybrid](calibration/verification.md#t790-results),
[Bamba, Nemotron H and Zamba](calibration/verification.md#t795-results),
[Falcon-40B](calibration/verification.md#t798-results),
[OLMo, OLMoE and Phi](calibration/verification.md#t803-results) and
[retained decoder settings](calibration/verification.md#t804-results), run

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --decoders > decoders.json
jq '.cases[] | select(.row==27) | .selectors | {intermediate_size,block_auto_adjust_ff_dim,tie_embedding}' decoders.json
jq '.cases[] | select(.row==24 or .row==61) | {repo,selectors}' decoders.json
jq '.cases[] | select(.selectors.num_logits_to_keep) | {repo,counts:.selectors.num_logits_to_keep}' decoders.json
jq '.cases[] | select(.repo=="tiiuae/falcon-40b") | .selectors' decoders.json
jq '.cases[] | select(.selectors.clip_qkv or .selectors.num_key_value_heads) | {repo,selectors}' decoders.json
```

Each selector pairs the declared value and its observed effect
(`effective`) with a changed input (`control`) and that run's
observation (`control_effective`). On LFM2-2.6B, doubling only
`intermediate_size` leaves the MLP at 10,752 channels. Doubling
`block_ff_dim` moves it to 21,504. The verifier also checks
`tie_embedding` against input and output weight identity on LFM2
and LFM2-MoE. The review counts this pointer once on both original
and regenerated matrices. StarCoder2-7B exposes the eager softmax
dtype. Internal SDPA precision stays unknown.

On Granite Hybrid, `position_embedding_type` accepts the framework
default (omitted or null), `"nope"` and `"rope"`. Other values fail
validation. Micro and Tiny use `"nope"`. Their `rope_theta` settings
affect the synthetic rotation controls only. On Micro, the shared
projection follows `shared_intermediate_size` with routing disabled.
The Mamba releases keep 50,280 rows even when the control sets the
padding multiple to 16. The presence of `fused_add_norm` cannot
establish device kernel fusion.

On Bamba, Nemotron H and Zamba, `num_logits_to_keep` changes how
many positions reach the generation head. The values 1 and 2 give
one and two positions on an eight-token prompt. Both give one position
on the cached step. The ordinary prefill graph still projects eight.
Zero keeps all positions. Negative counts fail validation.
The [Bamba configuration](calibration/verification.md#t792-results)
accepts `null`, which adds an axis in the tested releases.
The generation check rejects that shape.

On [Zamba](calibration/verification.md#t794-results), the explicit block
list overrides the attention period and offset. On Nemotron H, check
`num_key_value_heads` for attention and `n_groups` for the mixer.
Neither the legacy group count nor `use_mamba_kernels` establishes
which kernels run on an accelerator.

Falcon-40B requires parallel attention in the tested Transformers
builds. The [layout check](calibration/verification.md#t797-results)
rejects incompatible configurations before tracing. In the decoder
report, `parallel_attn.control_effective` describes the norms created
by the alternative constructor. The working serial forward in
`legacy` uses the old architecture. The `alibi` control follows the
additive position bias into SDPA. The residual flag leaves the skip
connection unchanged on both measured paths.

For [OLMo and OLMoE](calibration/verification.md#t802-results),
omit `clip_qkv` or set it to `null` to leave Q/K/V unclipped. A
finite, nonnegative float sets symmetric bounds. In particular,
`0.0` clips all three projections to zero. The geometry check follows
each clamp into its head view and checks OLMoE Q/K normalization
before clipping. In the decoder report, `[]` means no clamp.

On Phi-1.5, `num_key_value_heads` is explicitly null. The decoder
report preserves that declaration in `expected`. Both `observed`
and the measured cache show 32 heads. The `omitted` control gives
the same result. Setting 16 halves both K and V projection widths.

Inspect `consumer` for retained fields. For example, Falcon3-1B
keeps the SiLU gate when `activation` changes to `relu`. The
tested Llama implementation reads `hidden_act`. This observation
is specific to the tested builds and paths.

Use the same inputs to check [cache behavior](calibration/verification.md#t761-results)
on the full-depth official meta models.

```sh
python tests/cache_profiles.py matrix.json "$EXPANSION_CACHE" > cache-profiles.json
```

Inspect `use_cache.requests` for the omitted, false and true arguments
with the same mask. A null override means the argument was omitted.
`sliding_window.observed` follows the layer order. Each entry is a
window length, null for a full K/V layer or `non_kv` for another layer.
The [window selectors](calibration/verification.md#t775-results) list
the raw switch and cutoff separately under `selectors`. Only
`scope: inference` links to an exercised decision. A disabled switch
can suppress a positive window while leaving a cutoff inactive.
Keep unsupported mask controls separate from the three main requests.
For the six active windows see [the boundary measurements](calibration/verification.md#t762-results).
`window_growth.profiles` lists retained K/V bytes per layer before and
after decoding one token without a mask. Growth measures logical tensor
bytes. The meta device provides no measurement of allocated memory.

Run the [batched continuation audit](calibration/verification.md#t763-results)
with the same pinned inputs. It returns exit 1 when any request is
partial, unsupported or mismatched. Inspect the JSON even on exit 1.

```sh
python tests/batched_decode.py matrix.json "$EXPANSION_CACHE" > batched-decode.json
```

Each `profiles` entry records a prefill and two one-token steps.
`steps[].meta_counters` lists layers whose position cannot be read
on meta. RWKV uses fixed state planes without a cache position API.
The audit checks structure and logical bytes. Numerical comparisons
use separate, small CPU models.

For [attention and projection settings](calibration/verification.md#t764-results)
supply the graph directory used to build the matrix. It contains a
subdirectory per report digest with the two graphs and their manifest.

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" > attention-fields.json
```

Each release lists original layer indices and field comparisons for
the two pinned paths together. The source is a raw JSON pointer, a
pair of pointers for head grouping, or an implementation rule.
Inspect `index_topk.selected` for the shorter effective selections.
The command rejects a missing graph or foreign source and returns
exit 1 for unresolved field comparisons.

For [expert routing](calibration/verification.md#t765-results) use the
same inputs with `--routers`.

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --routers > routers.json
jq '.cases[] | select(.repo=="deepseek-ai/DeepSeek-V2-Lite") | .selectors | {n_group,topk_group}' routers.json
```

`checks.sparse_layers` lists the original zero-based router positions.
The [placement selectors](calibration/verification.md#t777-results)
compare each prefix, step and exception list to its effective value.
Check `selector_counts` separately. Equal positions can conceal
different arguments. The [output switch](calibration/verification.md#t779-results)
includes `returned` counts in prefill and decode order for each tested
setting. A dense task with no gates has only a disabled observation.
Look up a field such as `checks["3/topk_group"]` and the matching
`representatives["3"]` for the prefill and decode sites. The
`stored_only` count identifies settings retained by the module with
no corresponding group selection. Expert IDs and distinct experts
visited stay null on meta inputs.

On [DeepSeek V2 Lite](calibration/verification.md#t799-results), each
`pairs` entry gives the number of groups and how many to keep. The
`synthetic` lists record CPU expert selections in the same order.
The declared greedy method ignores both settings. Group-limited
selection changes under the same edits. The review counts the two
declarations once each as inactive.

For [recurrent and hybrid settings](calibration/verification.md#t766-results)
use the same pinned graphs with `--recurrent`.

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --recurrent > recurrent.json
```

`owners` lists the original layers carrying fixed state. Compare the dtype
and ordered axes of each plane in `checks.state_layout`. The byte count is
per sample and excludes growing K/V tensors. The audit distinguishes
prefill chunks, stored settings and overridden expansion factors.
For [legacy widths](calibration/verification.md#t781-results), inspect
`selectors` for the effective dimension and `matches_effective`. A retained
setting can differ from the original modules. `initialization` lists raw
inputs outside the inference comparisons. For the three audited time-step
controls inspect `samples`, `clamped` and `control_clamped` under `selectors`.

For [context and position checks](calibration/verification.md#t767-results)
run the following command. It writes the JSON and exits 1 if any bound
is unknown, including the five missing limits in the original sample.

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --positions > positions.json
```

Each grid lists its original layers, rotated and untouched widths,
settings, and the zero-based position IDs exercised on CPU. The numerical
probes use four keys around a boundary, including two positions outside
the limit when probing the configured context. They cannot establish
an extended context or long-sequence quality. `rebuild_at_lengths` reports
token counts from a separate Phi generation input check. A rebuild can
occur with an unchanged frequency grid. The [position selectors](calibration/verification.md#t776-results)
include each SmolLM3 flag's original index and both graph representatives.
Explicit flags take precedence over the interval.

For [generation settings and token IDs](calibration/verification.md#t769-results)
use the same graphs and the offline Hub snapshots listed in
[`generation-pins.json`](tests/fixtures/generation-pins.json).

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --generation > generation.json
```

Compare `constructor`, the pinned `generation` file and the settings
Transformers prepares in `effective`. A `constructor_only` row has no
verified generation file. Tokenizer checks need an unambiguous special
token ID for each named role. The primary EOS and the ordered list of
stop IDs are separate checks. The command exits 1 for missing evidence
or mismatches. The repository probe rejects malformed stop lists as a
whole, including booleans, negative IDs and empty lists.

For rotary scaling, `scope: effective` describes what the installed
model uses on the two recorded profiles. Inspect `input` to distinguish
an explicit null from an omitted key. The original comparison remains
in `declaration`. A verified default does not establish a publisher
claim. Inactive settings require a checked stack and both graphs.
See the [per-model results](calibration/verification.md#t747-results)
for the evidence and remaining checks.

To [verify the computation subtotals](calibration/verification.md#t770-results)
against all 138 graphs, supply the Rust executable from the same build.

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --compute "$BIN" > work.json
```

The command fails on a missing, duplicated or changed compute cell.
Exit zero means the scoped results reproduced. Read `checks` by mode
and category, with source pointers relative to the matrix case.
`no_sites` means no matching sites in that capture. The original
FLOP verdicts remain in `claims`. No overall FLOP total is implied.

In the [fresh native replay](calibration/verification.md#t1172-results),
43 releases have exactly six remaining checks. Each of the two
requests has partial traced products, expanded products and explicit
scalar work. The [Qwen2.5-7B control](calibration/verification.md#t1175-results)
checks all three against separate formulas. SDPA arithmetic outside
the two matrix products remains a reference. A filtered query rejects
a complete total if the same request still has a partial scalar row.

During the [full-depth replay](calibration/verification.md#t890-results),
the verifier checks original module calls against the folded graph.
It compares input shapes, effective dtypes, arguments and multiplicity
for routing, indexing, conditional work, selected activations,
normalizations, reductions, [explicit binary arithmetic](calibration/verification.md#t892-results)
and [in-place and rotary operations](calibration/verification.md#t894-results).
Explicit softmax is checked after its input cast. Mask additions
and softmax inside fused attention stay in the SDPA reference.
The [bias check](calibration/verification.md#t893-results) observes
functional linear and Conv1d with their actual operands and full
output shapes before cropping. It [matches the registered bias](calibration/verification.md#t897-results)
by its path within the original module, including a child convolution
called by its parent. It counts bias separately from MACs.
The replay also checks [direct Linear weights](calibration/verification.md#t898-results),
[router casts](calibration/verification.md#t899-results) and
[convolution views](calibration/verification.md#t900-results).
Bias-free projections participate in the same call comparison.
For [Qwen2, Llama and Mistral](calibration/verification.md#t907-results)
and [dense Qwen3](calibration/verification.md#t913-results),
the replay follows each original layer's residuals through both
[RMSNorms](calibration/verification.md#t906-results) into the attention
and MLP projections. For dense Qwen3 it also checks each Q and K head
norm before the transpose. It follows the [request positions](calibration/verification.md#t911-results)
into the rotary tables and checks the [views](calibration/verification.md#t903-results),
[signed halves and sums](calibration/verification.md#t904-results)
and the actual [Q, K and V inputs to SDPA](calibration/verification.md#t905-results),
including cache concatenation and grouped head order.
For these unpadded requests it checks [scale, dropout and causal mode](calibration/verification.md#t910-results)
and traces the [boolean mask](calibration/verification.md#t912-results)
back to absolute query and key positions, the layer's window and
the request padding input.
It also checks [the inputs to the output projections](calibration/verification.md#t909-results)
against the merged attention heads, MLP product and final normalized
states for full-sequence logits.
These checks establish selected tensor origins on meta. They do
not verify checkpoint values or every intermediate activation.
Scalar-base powers, floating clamps and elementwise maxima have
[function or comparison counts](calibration/verification.md#t895-results)
even when their explicit scalar FLOP entries are zero.

For LFM2 MoE, BF16 parameter casting preserves the FP32 routing bias.
Direct LongRoPE and RWKV decode construct history on a separate copy
so the measured call includes first-use setup. RWKV weight divisions
are checked separately and excluded from request arithmetic.
The replay checks call counts without observing expert IDs, input
values or kernel instructions.

The [69 public pairs](calibration/verification.md#t914-results)
reproduced every recorded explicit scalar subtotal in both builds.
This result covers those requests only. Conditional work remains
bounded and the cost of opaque kernels remains unknown.

To [rebuild all native fields](calibration/verification.md#t879-results)
without a baseline matrix, use the original graph directory, matching
Rust executable, pinned config caches and validated paired reports.
Keep these inputs independent of the matrix under review.

```sh
python tests/matrix_report.py matrix.json --replay-native \
  "$BIN" "$EXPANSION_CACHE" "$GRAPHS" "$PAIRED"
```

The reader locates one capture per pinned repository in `$GRAPHS`.
It checks the two graph digests, revisions, framework versions and
export digest, reconstructs the full meta models, then compares every
native case and cell by identity. The graph summaries for prefill and
decode must each agree with the official parameter inventory.
Missing or ambiguous captures and missing required paired archives
abort the run. The three documented archive gaps remain unknown.

Exit 1 with `changes` reports drift. Exit 0 means that all 5,995 cells
for the 69 pinned native passes reproduced, including 322 inapplicable
cells and 476 unresolved ones. This reuses captured graphs and does
not retrace models or establish complete verification. Neither
comparison mode accepts query filters. Use `--baseline trusted.json`
to include blocked releases, references and numerical suites in a
whole-matrix comparison.

To [compare batch, sequence, cache and precision changes](calibration/verification.md#t772-results),
use the same offline inputs with `--requests`.

```sh
python tests/attention_fields.py matrix.json "$EXPANSION_CACHE" "$GRAPHS" --requests > requests.json
```

Each new check includes its own request. The outer `profiles` identify
the original pair. `retained_bytes` describes the entire batch before
and after decode. Active parameters are per token. The command exits 1
for incomplete checks, including RWKV's batch-two output mismatch.

For the 69 public captures, `traced_flops` includes a `product_flops`
breakdown from [independent PyTorch replay](calibration/verification.md#t753-results).
It counts each traced product once, with two FLOPs per MAC.
`full_flops.expanded_product_flops` groups the corresponding full-depth
work by module role. The [official meta model](calibration/verification.md#t754-results)
checks the expansion on the export path. Do not add traced and expanded
counts or multiply the expanded values by layer depth again.

For `scalar_flops`, sum `explicit_flops` to reproduce `subtotal`.
`other` records functions and comparisons. Keep the `sdpa` reference,
RWKV setup work in `weight_divisions_by_divisor` and value-dependent
`conditional` bounds separate. Meta inputs cannot show how often a
[Softplus branch](calibration/verification.md#t756-results) ran.
All three FLOP fields remain partial.

For routing and indexed attention, `opaque_flops.sites[].calls` records the visible
work per representative call. Multiply by `repeat_count` once to compare
with `expanded_work`. The byte counts describe logical operands and
results. Kernel arithmetic and physical memory traffic remain unknown.

### Offline attention and routing checks

Run the [synthetic decoder checks](calibration/verification.md#t613-results)
from the repository root with the development dependencies installed.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/attention_numerics.py > attention.json
```

The JSON reports 74 profiles for tiny Llama, Qwen2, Mistral, Qwen3,
DeepSeek-V2 and DeepSeek-V3 decoders. Of these, 58 check prefill and
two single-token steps in eager execution (44) or exported SDPA (14).
The [Qwen2 and Mistral checks](calibration/verification.md#t915-results)
exercise nonzero Q/K/V biases and a uniform three-token window,
respectively. Their [padded profiles](calibration/verification.md#t919-results)
mask different keys in each row and vary decode positions. Direct SDPA
prefill uses the model's default positions and returns only logits.
Its first decode uses reference history.
The [V2 checks](calibration/verification.md#t661-results) use real
FP64 arithmetic to verify the complex rotation and cached coordinates.
Eight [chunked eager runs](calibration/verification.md#t635-results) continue
a five-token prefix with two, three and one token. Eight more
[cache handoff runs](calibration/verification.md#t645-results) start
with three tokens, process chunks of two and three in eager mode
and pass the resulting cache to two consecutive single-token exports.
Each step uses full-prefix FP64 recomputation as its reference.
Eager checks include attention probabilities,
window eviction, latent KV expansion and grouped expert selection.
The exported checks cover vocabulary logits and named cache outputs.
Separate [MLA regression tests](calibration/verification.md#t650-results)
change a transpose in a live export when token and head counts coincide.
They verify that both graph validation and the FP64 comparison detect it.
The command exits 1 on a conflict or unknown. No trained checkpoint
is loaded or scored.

For [precision checks](calibration/verification.md#t917-results), run
`python tests/check_warnings.py -q tests/test_attention_numerics.py -k causal_precision`.
These separate CPU tests compare FP32, BF16 and FP16 with FP64
full prefixes. They include the rotated queries entering the attention
score products of Llama, Qwen2, Mistral and dense Qwen3. The
[padded precision checks](calibration/verification.md#t922-results)
validate physical cache shapes before comparing valid tokens.
Some BF16 query errors pass every cache and logit check in these small fixtures.
The [eager score check](calibration/verification.md#t923-results)
also compares visible softmax inputs to the scaled matrix products
and checks that forbidden keys receive zero probability.

To save a separate [BF16 and FP16 export report](calibration/verification.md#t956-results),
run the following command from the same environment.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/attention_numerics.py --sdpa-precision > sdpa-precision.json
```

The command runs 336 synthetic CPU requests across 14 fixtures,
two dtypes, two cache paths and six seeds. The `splits` summaries keep
calibration (717–719) and holdout (720–722) separate. Each split expects
168 requests, 8,772 floating measurements and 96 stages with exact
expert ID comparisons. Each verified profile reports the maximum
absolute error, relative L2 error and both limits against a full-prefix
FP64 reference. Router values measured in FP32 use the input dtype
for their limits. Failed requests keep their reason and count toward
the expected totals. The command exits 1 for conflicts, unknowns or
an incomplete run. Mask and position interventions are separate tests.

Run `python tests/check_warnings.py -q tests/test_attention_numerics.py -k sdpa_precision`
for the checks and their fault controls. [Unpadded Llama, Qwen2, Mistral and
full-attention Qwen3](calibration/verification.md#t948-results),
[padded Qwen2 and Mistral](calibration/verification.md#t926-results),
[mixed-window Qwen3](calibration/verification.md#t942-results),
[five dense DeepSeek MLA fixtures](calibration/verification.md#t934-results)
and [two routed DeepSeek-V3 fixtures](calibration/verification.md#t938-results)
use a seven-token direct prefill or an eight-token native history
built in chunks of three, two and three.
Both paths run two single-token exports. The tests compare the
live SDPA inputs and context to FP64, check scale and visible keys,
and validate the named cache outputs and logits. Grouped attention
checks [exact head copies and cache retention](calibration/verification.md#t940-results),
including masked slots. Before each [native handoff chunk](calibration/verification.md#t945-results)
the tests save the physical history of grouped and compressed caches.
They check that the [sequence returned for attention](calibration/verification.md#t951-results)
contains this history followed by the new K/V inputs, even when a
Mistral chunk replaces all past slots. They check the retained
history and new writes separately in storage. Both Qwen3 variants
use separate bounds for normalized Q/K.

The [padded](calibration/verification.md#t961-results) and
[unpadded](calibration/verification.md#t964-results) mask tests
toggle each historical key with a later valid query in its row.
Across 140 exported graphs, both layers must respect their own
windows. The [position checks](calibration/verification.md#t962-results)
move each batch row independently on all 112 decode graphs.
Only the selected row's current query and key may change among
the observed Q/K tokens. With these default RoPE settings the
[angle checks](calibration/verification.md#t965-results) also
compare every FP32 input angle to the requested position times
the rounded inverse frequency. All 28 [direct prefills](calibration/verification.md#t967-results)
use a single broadcast row of positions zero through six, including
padded slots. The 84 [native chunks](calibration/verification.md#t968-results)
use two explicit rows. The checks include positions at gaps and both
sides of each chunk boundary. These structural tests use seed 721 and
keep modified inputs outside the numerical calibration.

On each single-token export the tests compare [retained K/V entries](calibration/verification.md#t980-results)
exactly, including masked positions. A full layer keeps its entire
history. A sliding layer copies only the surviving tail. The new
token is compared numerically against the reference.

For MLA, the tests separate unrotated and rotary features in Q and K. They check both
expanded operands and [exact retention](calibration/verification.md#t932-results)
of the compressed history. The limits apply only to these synthetic
CPU requests. Internal accumulation precision remains unknown.
The default 74-profile report covers FP32 only.

Run these scaled rotary checks separately from the calibrated reports.

```sh
python tests/check_warnings.py -q tests/test_attention_numerics.py \
  -k 'mla_yarn or llama3 or mixed_scaled or scaled_meta_grid'
```

The [DeepSeek V2 and V3 YaRN checks](calibration/verification.md#t973-results)
vary one coefficient at a time. Both affect rotary amplitude.
Only `mscale_all_dim` scales the full attention score. The
[Llama 3 checks](calibration/verification.md#t974-results) cover
64 frequency pairs, including all six interpolated bands. Both
use short synthetic FP32 requests with full-prefix FP64 references.
The [rotary module test](calibration/verification.md#t975-results)
checks positions around 8192 in FP32, BF16 and FP16. A separate
[high-offset decoder test](calibration/verification.md#t978-results)
uses FP32 frequency and angle products within the FP64 reference.
It runs nine tokens starting at 0, 8188 or 131063. The
[exported decode checks](calibration/verification.md#t981-results)
use eight native tokens and two single-token exports. They
cross positions 8191 and 8192 and reach 131071 with independent
batch rows. These are short histories at large absolute offsets.
Long-context model accuracy remains unmeasured.

The [BF16 and FP16 comparison](calibration/verification.md#t982-results)
uses identical synthetic weights and separates direct construction
from a whole-model cast. Direct construction keeps the Llama 3
frequency table in FP32. Casting changes 63 of 64 frequencies.
At high positions this can change cached keys substantially even
when logits stay close.

The [scaled SDPA tests](calibration/verification.md#t988-results)
check both constructions on 96 requests, including 48 held-out
requests. Each uses eight native tokens and two single-token exports.
The [distance comparison](calibration/verification.md#t987-results)
keeps the last two positions at 131070 and 131071 and changes the
spacing of earlier tokens. It reconstructs scores in FP64 from
the observed Q, K and scale. The kernel's internal scores remain
unobserved. Error limits apply to the reference with independently
rounded phases. The tests also record deviations from ideal phases,
which can be much larger after a whole-model cast. Run these checks
with `-k 'llama3_scaled_'` in the command above. The 336-request
`--sdpa-precision` report retains its original scope.

The [DeepSeek YaRN comparison](calibration/verification.md#t994-results)
covers 384 synthetic BF16 and FP16 requests, including 192 held-out
cases. It tests both constructions, six gain settings and adjacent
or sparse positions up to 163839. The [cache checks](calibration/verification.md#t993-results)
compare each head's shared rotary key with the original history.
A separate [latent check](calibration/verification.md#t996-results)
compares the input before projection with the compressed cache.
This catches a changed read even if the returned history is restored.

These short decoder requests use four frequency pairs. Run
`python tests/check_warnings.py -q tests/test_yarn_numerics.py`
to check [all 32 pairs](calibration/verification.md#t998-results)
on the pinned V2, V2-Lite, V3, R1 and V3.2 rotary modules. The
verifier also checks [static CPU tables](calibration/verification.md#t997-results)
for a one-step difference from a fresh constructor or a change during replay.

The [relative rotation comparison](calibration/verification.md#t1000-results)
uses fixed synthetic vectors. Casting the frequency table can
preserve close agreement on adjacent keys while changing the
dot products for distant keys substantially. The tests check
each rotated coordinate as well as each final-query dot product.
This comparison excludes nonrotary channels, index selection
and model weights.

The [full-width decoder checks](calibration/verification.md#t1005-results)
combine 128 nonrotary and 64 rotary channels in two small V2
and V3 decoders. They observe the scaled scores before masking,
check native cache handoffs and compare logits with an FP64
prefix reconstruction. The [precision results](calibration/verification.md#t1006-results)
include the first BF16 miss and 48 fresh holdout requests.
The limits apply to synthetic CPU inputs.

The [full-width SDPA checks](calibration/verification.md#t1010-results)
continue the same eight-token history through two exported decode
steps. They reconstruct scores from the observed Q/K tensors and
compare them with the FP64 prefix and the eager scores. The
[export limits](calibration/verification.md#t1011-results) cover
48 synthetic BF16 and FP16 requests, including 24 held out during
calibration. Internal fused scores remain unobserved.

The separate [V3.2 indexer check](calibration/verification.md#t1002-results)
uses the released budget of 2048 and 2049 synthetic candidates.
It verifies the cache, pre-selection scores and physical indices.
Casting the frequency table changes which of two keys gets the
last slot in this constructed example. The test repeats one
observed key to fill the cache and uses no checkpoint weights.
The [padded example](calibration/verification.md#t1003-results)
checks compact ranks, physical columns and both mask formats.
The [two-row example](calibration/verification.md#t1012-results)
shares 2051 positions between rows with 2049 and 2048 valid
keys. It also checks the reversed batch order.
The [cutoff test](calibration/verification.md#t1004-results)
reports whether the gap exceeds the sum of the two observed
score errors. An exact tie permits either contender once.

Run `python tests/check_warnings.py -q tests/test_indexed_numerics.py`
for the [V3.2 decoder checks](calibration/verification.md#t1016-results).
They reconstruct physical key selection and both attention layers
in FP64 from synthetic weights. Two FP32
[exported steps](calibration/verification.md#t1017-results) carry
six states including the compact index keys. With the released
[2048-key budget](calibration/verification.md#t1018-results), both
layers retained all 2048 valid keys and excluded different keys
at 2049. A separate [eager MoE check](calibration/verification.md#t1020-results)
follows the explicit per-layer schedule. The
[routed FP32 export](calibration/verification.md#t1024-results)
checks both key selections and all three expert rankings at
their own operators, including the shared and routed branches.

The [low-precision checks](calibration/verification.md#t1021-results)
separate changed selections from errors in physical indices.
On [12 fresh requests](calibration/verification.md#t1023-results)
with a three-key budget, seven retained the same selections.
All 679 numerical measurements from those requests met the
[frozen limits](calibration/verification.md#t1022-results).
Five BF16 requests changed keys and were excluded from the
error comparison. These CPU checks cover selected synthetic paths.
Checkpoint values and internal top-k costs remain unverified.

Run `python tests/check_warnings.py -q tests/test_indexed_routing.py`
to [check V3.2 routing](calibration/verification.md#t1027-results)
with native chunks and two exported steps. The checks use the
actual router weight and correction bias precision. In the
[three-key holdout](calibration/verification.md#t1028-results),
eight of 12 requests matched FP64 key sets, groups and experts
throughout. Their 1,072 measurements passed the frozen limits.
Four BF16 requests changed selections.

The [prepared parameter cast](calibration/verification.md#t1032-results)
rounds the gate weights while keeping the FP32 correction and
rotary buffers. This differs from the native constructor and the
whole-model cast. In its [separate three-key holdout](calibration/verification.md#t1034-results),
seven of eight requests matched throughout. Their 938 measurements
passed the frozen limits. The other request changed experts.

The [dense](calibration/verification.md#t1029-results) and
[routed](calibration/verification.md#t1035-results) controls share
all parameters outside the second MLP. With a 2048-key budget,
the [three-seed replay](calibration/verification.md#t1041-results)
matched FP64 at tokens 2048 and 2049 for all 144 layer key sets
and 72 router decisions across native and exported paths. The
[2047-token warm-up](calibration/verification.md#t1040-results)
showed earlier expert differences in all 17 completed prefixes.
The remaining prefix had an ambiguous FP16 cutoff at query 819.
[Replaying both projections](calibration/verification.md#t1134-results)
showed that the rejecting policy depends on the rounded input.
At the same query [both projections can reject](calibration/verification.md#t1152-results).
The final chunk has 63 positions. Its query 2,014 check
separates native rejection from a crossed FP64 projection.
The [cross-host comparison](calibration/verification.md#t1144-results)
separates test passes from complete, unambiguous prefixes.
For each complete prefix, [independent projections](calibration/verification.md#t1141-results)
predict which positions change and check every group and expert ID.
No full request qualified for a precision bound.

For two of those seeds, [substituting the live gate input and rounded
weight](calibration/verification.md#t1046-results) in FP64 reproduced
all 8,188 live group and expert sets. They differed from the original
FP64 path at 12 group and 32 expert positions. Two ambiguous group
cutoffs reduced the weight-only comparison to 8,186 positions.

The [early routing control](calibration/verification.md#t1045-results)
moves the MoE before the second attention. With a three-key budget,
ten of 16 settings matched throughout native and exported decode,
two changed routing and four had ambiguous reference selections.
[Changing one BF16 expert set](calibration/verification.md#t1039-results)
changed a single downstream compact key, latent and rotary slot.
In exported decode, only later queries that read that slot changed
logits. A [shorter handoff](calibration/verification.md#t1048-results)
also checks queries with fewer than three keys, including fully
masked rows. At seed 854 the fifth token picked different experts
under eager attention and SDPA. The [attention inputs](calibration/verification.md#t1049-results)
matched. [Swapping that token's context](calibration/verification.md#t1050-results)
before the output projection reproduced the other backend's
expert choice in both directions.

With the MoE first and a 2048-key budget, three of six
[long prefixes](calibration/verification.md#t1051-results) had
ambiguous cutoffs. The other three changed experts at 25 of
6,141 positions. All 24 [boundary key sets](calibration/verification.md#t1052-results)
and 12 routing decisions matched FP64. At seed 789, BF16 score
intervals overlapped at the first eviction on both paths.
[Forcing one expert set](calibration/verification.md#t1055-results)
at seed 791 changed a single position in three layer-one cache
tensors. Both backends kept that change in memory. Its effect on
logits disappeared when attention omitted the modified column.
Even a visible change can leave stored BF16 logits unchanged.
A [separate latent intervention](calibration/verification.md#t1143-results)
checks whether the decoder responds to a visible slot.
For seed 789 the [FP64 selector checks](calibration/verification.md#t1057-results)
separate the query projection, per-head coefficients and keys.
They compare all 2,049 scores even when the selected columns agree.
The [live checks](calibration/verification.md#t1059-results) also
recompute each head term from the rounded operands in BF16 and
FP16 runs. [Replacing a single stored index key](calibration/verification.md#t1062-results)
changed only its own score. Across these paired runs, logits
changed exactly when the selected set changed, on both native
and exported paths. These synthetic checks establish no
whole-request precision bound.

For the [live attention checks](calibration/verification.md#t1064-results)
run `python tests/check_warnings.py -q tests/test_indexed_routing.py -k joint_context`.
On one synthetic early-MoE prefix, both paths chose token 66
despite 58 BF16 and 57 FP16 logit differences.
[Swapping both contexts](calibration/verification.md#t1065-results)
aligned all logits. The [FP64 comparison](calibration/verification.md#t1067-results)
uses identical rounded operands per head. Two FP16 second-layer
comparisons required matching the first context by intervention.
The [cross-host checks](calibration/verification.md#t1137-results)
replay the two attention operations and check their individual
errors. For an adjacent FP16 result outside the midpoint
limit, the [FP32 witness](calibration/verification.md#t1153-results)
must use operands that reproduce the FP64 reference. The
counts above describe the original CPU sample.

Run `python tests/check_warnings.py -q tests/test_indexed_routing.py -k joint_expert`
for the [independent seed checks](calibration/verification.md#t1069-results).
With seed 791 and both eager contexts supplied, 17 of 128 FP16
logits still differed on the original macOS run. The Linux CPU
probe matched all logits on its own inputs. A [separate
intervention](calibration/verification.md#t1154-results) replays
a fixed synthetic input and the two adjacent rounding endpoints
even when the kernels originally agreed. The [expert checks](calibration/verification.md#t1071-results)
align grouped and batched products by expert ID. Recomputing
[one up projection coordinate](calibration/verification.md#t1072-results)
in FP64 from the exported operands and rounding once to FP16
aligned all logits. This intervention applies to a single CPU
decode step. The ambiguous warm-up at query 1113 remains excluded.

Run `python tests/check_warnings.py -q tests/test_indexed_routing.py -k joint_cutoff`
to [inspect the rejection](calibration/verification.md#t1074-results).
Forcing expert 6 in place of 8 at that token changed three
cached states at a single position. [Replaying only the rotary
key](calibration/verification.md#t1077-results) changed one
exported context channel and 13 of 128 logits on the original
macOS run. The native context stayed fixed after rounding
there. These counts depend on CPU arithmetic even with
[matched initialization](calibration/verification.md#t1129-results).
The [cross-host checks](calibration/verification.md#t1130-results)
recompute all logits from the consumed projections and
verify the change from a single key against the softmax
formula. These synthetic tests use a 12-expert router and
give no precision bound for a released checkpoint.

Run `python tests/check_warnings.py -q tests/test_deepseek_routing.py`
for the [full-size V3, R1 and V3.2 gates](calibration/verification.md#t1079-results).
These tests use the published dimensions and synthetic inputs
and parameters. [Fixed normal draws](calibration/verification.md#t1128-results)
keep the FP16 operands comparable across CPU builds. Separate
native draws still exercise the strict rejection boundary.
The tests compare native and exported rankings and slot
weights with an independent FP64 calculation. On the
[six V3.2 seeds](calibration/verification.md#t1081-results),
joint FP16 rounding changed expert sets on 3 of 1,536 rows
and BF16 on 33. One BF16 row changed only the group mask.
These counts describe the sampled CPU gates. They exclude
the expert networks and give no checkpoint accuracy estimate.

The [gate inventory](calibration/verification.md#t1109-results)
also checks the five archived releases against two full meta
models per release. The 259 backbone gate matrices are BF16
in the headers and prepared models, and FP32 at construction.
All 174 V3-family correction buffers stay FP32. The inventory
counts the three extra prediction layers separately.

On [V3.2](calibration/verification.md#t1110-results), rounding
only the correction buffer changed three BF16 selections
and no FP16 selections in 1,536 rows per dtype. Even when
the same eight experts win, their returned order can change
the FP32 normalization denominator.

The same command checks [V2 and V2-Lite](calibration/verification.md#t1087-results)
at their published gate widths. V2 selects three groups by
maximum probability before choosing six experts. Lite selects
six directly. Both keep the selected global softmax weights
and apply their configured scale. A gap at or below 1e-6 on
any applicable boundary in the original FP64, rounded FP64
or live calculation makes the row ambiguous. The diagnostic
lists those rows separately. For example, switching from a
batch to a [single row](calibration/verification.md#t1086-results)
changed three V2 experts inside that ambiguity range.

Run `python tests/check_warnings.py -q tests/test_deepseek_experts.py`
to follow the [V2 and Lite blocks](calibration/verification.md#t1089-results)
through dispatch, both expert products, the weighted sum and
shared addition. These synthetic blocks preserve the full gate
but reduce the intermediate width to eight per expert. The tests
[exchange FP16 projections](calibration/verification.md#t1090-results)
with fixed routing and [replay exported blocks](calibration/verification.md#t1092-results)
on two sequences of three tokens. In the [BF16 example](calibration/verification.md#t1091-results),
changing one down projection by a single representable step
changes the FP32 sum while the final output stays identical.
The [eager checks](calibration/verification.md#t1095-results)
verify each accumulator update and [separate product casting,
sum precision and order](calibration/verification.md#t1096-results).

At published projection widths, the [V2 and Lite parent
checks](calibration/verification.md#t1102-results) run two token
rows per model through the full gate. They materialize only
the [eleven active experts](calibration/verification.md#t1099-results)
for the twelve slots and the full shared MLP. They verify FP32
multipliers even when a weight swap fits the output tolerance.
The [cutoff checks](calibration/verification.md#t1104-results)
separate changes in selected IDs from changes in scores while
keeping ambiguous rows excluded. Replaying [one row at a time](calibration/verification.md#t1105-results)
checks whether the FP32 weights alone explain the difference.
The tests also verify [empty expert ranges](calibration/verification.md#t1106-results)
and the [multipliers used inside the parent](calibration/verification.md#t1107-results)
when a one-step edit leaves the final output unchanged.
Separate tests isolate [expert order](calibration/verification.md#t1100-results)
and [shared projection rounding](calibration/verification.md#t1101-results).
These synthetic checks give no accuracy estimate for released weights.

The same expert suite checks [V3.2 slot order and
cancellation](calibration/verification.md#t1111-results)
with 256 experts, hidden size 7,168 and intermediate width
eight. It [rechecks single-row parent calls](calibration/verification.md#t1112-results)
with both buffer precisions. Batched and grouped kernels
can round projections differently. The tests compare each
to FP64, then reproduce each implementation's reduction
and shared addition on its own products.
[Projection exchanges](calibration/verification.md#t1116-results)
separate the effect of the packed projection from rounding
in the down projection.

For the [published width](calibration/verification.md#t1114-results)
of 2,048, select `-k v3_expert_wide` in the same suite.
Each synthetic BF16 case keeps the 256-way gate and materializes
nine routed experts plus the shared MLP. The tests compare the
[official parent](calibration/verification.md#t1115-results)
with isolated experts, then [replay two tokens](calibration/verification.md#t1117-results)
with the factors from separate calls. This covers the three
observed substitutions. Released FP8 weights and activation
quantization remain outside the numerical comparison.

Use `-k v3_expert_fp8` in `tests/test_deepseek_experts.py`
for the synthetic CPU conversion checks. They validate
[scale ownership](calibration/verification.md#t1119-results)
and [E4M3 bytes](calibration/verification.md#t1120-results)
before checking reconstructed BF16 projections. The tests
[replay a rounding boundary](calibration/verification.md#t1121-results)
through the parent and compare [separate and stacked expert
weights](calibration/verification.md#t1122-results). The
[paired draws](calibration/verification.md#t1139-results) preserve
the synthetic source values across the tested CPUs.

For seed 792, token 83, the tests [reconstruct all nine
experts](calibration/verification.md#t1145-results) used across
the two gate policies. They check the [eight projections and
weighted products](calibration/verification.md#t1146-results)
inside the parent, including edits hidden by BF16 rounding.
Negating the down projection of [expert 208 or 89](calibration/verification.md#t1147-results)
changes the output only while that expert is selected. These
tests also [compare the cumulative effect](calibration/verification.md#t1149-results)
with changing only expert 208 and [check repeated destinations](calibration/verification.md#t1150-results)
when two tokens share an expert.

The [numeric FP32 scale replay](calibration/verification.md#t1156-results)
checks every reconstructed entry in both layouts. A
[rounding control](calibration/verification.md#t1157-results) distinguishes
rounding each multiplier from rounding the final product. In a
[partial load of 16 synthetic experts](calibration/verification.md#t1158-results),
Transformers reported success with all down projection scales
missing. The resulting parameter stayed in E4M3. The tests check
the [original expert IDs](calibration/verification.md#t1159-results),
loaded keys, dtypes and values independently. They also detect
[raw edits](calibration/verification.md#t1165-results) that vanish
in BF16 and [replay the loaded rows](calibration/verification.md#t1166-results)
for experts 89 and 208 through both gate selections at full width.
These synthetic CPU tests do not verify released values, activation
quantization or hardware FP8 kernels.

For [routed exports](calibration/verification.md#t939-results), the tests
check the scores entering all three top-k calls, selected groups and
expert IDs, both inputs to each batched product and the FP32 multipliers
applied to individual expert outputs. The
[reduction checks](calibration/verification.md#t943-results) compare
the actual weighted terms, FP32 sum, shared addition and residual input.
The FP64 reference evaluates all 12 experts and selects three per token.
It checks the routed and shared outputs separately and together. The
tests cover normalized and unnormalized weights. They do not measure
work inside top-k kernels.

For [DeepSeek MLA](calibration/verification.md#t928-results), run
`python tests/check_warnings.py -q tests/test_attention_numerics.py -k mla_precision`.
These eager tests check unrotated and rotary channels separately
in both queries and [expanded keys](calibration/verification.md#t929-results)
at the actual score product. They cover V2 and V3, including direct
and low-rank projections and two routed variants. The reference
uses the full query width for attention scaling. The tests also
check the compressed KV and shared rotary key in the cache.

### Choosing a sequence mode

Use `mode="prefill"` for encoder passes, full decoder prompts and audio
codec reconstruction. Select `component="decoder"` for a cached step.
The supported seq2seq families are BART, Whisper, M2M100, Marian,
Pegasus-X, T5, mT5, UMT5 and LongT5. Encoder requests and decoders without a cached implementation
reject `mode="decode"`, even when the prompt has length one.

M2M100, Marian and Pegasus-X use the same self and cross cache ports
as BART. Their [CPU comparisons](calibration/verification.md#t679-results)
cover both base and generation classes. Marian uses its separate target
vocabulary when configured, applies the final logits bias for generation
and checks the fixed decoder position table before export.

### Translation decoder attention

For BART, Marian, M2M100 and Pegasus-X, `decoder_self_attention` follows
the projected heads, causal bounds and residual stream in prefill and
decode. The cache append must feed both attention and the returned state.
Marian uses fixed positions without BART's learned offset. M2M100 and
Pegasus-X normalize before attention. The Pegasus-X check follows the
explicit score product, scale, additive mask, softmax and value product.
The other three use SDPA. The graph check does not establish the numerical
values of sinusoidal embeddings.

For `component="decoder"`, BART prefill uses `seq_len` tokens for both
the prompt and encoder memory. Decode takes one new token, `cache_len`
previous self-attention positions and `seq_len` fixed encoder positions.
Each layer receives both cache pairs and returns the updated self K/V.
`BartModel` returns hidden states. `BartForConditionalGeneration` returns
logits including the final bias.

For all four families, `check_paths(graph)["cross_attention"]` checks
the projected query, unrestricted encoder mask, score scale and residual.
Prefill requires K/V projections from encoder memory. Decode reads each
layer's fixed cross K/V pair in wrapper order, even when self and cross
lengths agree. A cached read alone cannot prove how the pair was produced.
The [BART controls](calibration/verification.md#t665-results)
cover both task classes. `check_paths(graph)["decoder_self_attention"]`
checks causal order, the learned position offset, head layout, residual
and the handoff from the self-cache append to SDPA and returned K/V.
Strict source checks compare decoder ports and full-depth cache storage.
The [FP64 comparison](calibration/verification.md#t671-results) uses
synthetic weights and runs separately from the attention profile matrix.
For BART and Whisper, prefill and cached decode reject positions outside
the learned decoder table before export.

### T5 family encoder and decoder

T5, mT5, UMT5 and LongT5 support `text_encoder` prefill and `decoder`
prefill or cached decode. Pass `component="decoder"` for decode.
The decoder takes one new token, `seq_len` encoder positions and
`cache_len` self-attention history positions. Each K or V has
`num_heads` heads of width `d_kv`. The generation wrapper applies the
official output scaling when enabled. Base models return hidden states.

Strict source checks cover ordered ports, cache ownership and storage.
The [CPU replay](calibration/verification.md#t672-results) compares
exports with official full-prefix runs. The `encoder_self_attention`
and `decoder_self_attention` diagnostics check dense T5 attention from
the live output projection through unscaled scores, masks and Q/K/V
heads. For the LongT5 local encoder, pass the original configuration
to `check_paths(graph, t5_config=cfg)`. This checks padding, block size
(`local_radius + 1`), ordered K/V windows, query and key validity,
the distance limit, the shared bias and the slice back to real tokens.
Without the reference configuration the local check stays `unsupported`.

For LongT5 transient-global attention the same call also follows fixed
block assignments, padding, the final partial group, one-hot aggregation,
RMS normalization, shared K/V projections and the joint local and global
softmax. With no complete global block the attention and bias checks
return `unsupported`. GraphIR records the lifted padding sentinel's type
and origin. Its value is absent from the graph. A separate
[CPU comparison](calibration/verification.md#t696-results) checks real
padding behavior on a small synthetic layer.

The decoder checks require the same self K/V update to feed both the
attention product and the returned state. `cross_attention` checks
encoder memory projections during prefill and fixed K/V reads in decode.

Pass an independently loaded Transformers configuration as
`check_paths(graph, t5_config=cfg)` to check `relative_position_bias`.
This verifies the bucket arithmetic, the absolute decode offset and
the sharing of bias tables across folded blocks. UMT5 owns a table per
block. Without a reference configuration the result is `unsupported`.

The same configuration enables `t5_block` for FP32 and BF16. This
follows the residual stream, RMS normalization, ReLU, gated GELU or
SiLU and the projection to vocabulary logits when present. Use the
effective `scale_decoder_outputs` flag from the original configuration.
The mT5 generation head does not apply this scaling.

Run `python -m pytest tests/test_attention_numerics.py -k t5_fp64`
for [independent full-prefix comparisons](calibration/verification.md#t684-results)
with synthetic weights. The mT5 test checks raw logits at PyTorch's
FP32 tolerance and compares both sides in units of `sqrt(d_model)`.
Three raw mT5 comparisons exceed the generic absolute-plus-relative
threshold. These tests are separate from the 145-profile matrix.

### Whisper decoder attention

For an SDPA decoder graph, `check_paths(graph)["cross_attention"]`
in `llm_dag_tracer.semantics` verifies the query scaling, head layout,
attention call and output projection through the residual connection.
During prefill it follows the key and value projections from encoder
memory. During single-token decode it checks the fixed cross-cache
inputs for each traced layer. Folded graphs cover representative layers.
The [Large v3 replay](calibration/verification.md#t658-results)
also checks the full 32-layer decoder on meta.

`check_paths(graph)["decoder_self_attention"]` checks Whisper's
causal mask, Q/K/V projections and head layout. In decode it follows
the prior self cache through the one-token append to both SDPA and
the returned state. Both diagnostics check the decoder's LayerNorm
parameters, epsilon and residual connections.

Run the [separate CPU regression](calibration/verification.md#t657-results)
to compare synthetic logits and cache values against a full-prefix
FP64 calculation. It runs outside the 50-profile attention report.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/check_warnings.py -q \
  tests/test_semantics.py tests/test_attention_numerics.py -k whisper
```

### Offline multimodal numerical checks

The [Qwen2.5-VL checks](calibration/verification.md#t617-results) start
with packed image and video pixels in a small seeded model. An FP64
reference checks patch projection, axial rotary factors, local and
per-frame attention, residuals, merging and placement in two text rows.
It also checks three-axis positions, cache contents and vocabulary
logits through two decode steps. At each decoder entry, `cache_handoffs`
records whether the keys and values still equal the previous outputs
exactly, including masked positions.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/multimodal_numerics.py > multimodal.json
```

The command exits 1 for a conflict or unknown. All four profiles
passed on the tested source checkout. Transformers 5.26.0 passed the
two unpadded short-interval profiles. It resumed text too early for
longer intervals. With [left padding](calibration/verification.md#t641-results)
and a full attention mask, it supplied 18 positions for one new token.
The report records the shape at the decoder boundary and the model
file digest. The [explicit position control](calibration/verification.md#t628-results)
repeats the two affected cases with independently computed positions
and the same pixels, masks and tokens. Both builds then agree with the reference.
These synthetic checks exclude raw media processing and trained checkpoints.

### Offline diffusion numerical checks

With the optional `diffusers` dependency installed, run the synthetic
denoiser checks. Each profile records its family, seed and config digest.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/diffusion_numerics.py > diffusion.json
```

For [PixArt](calibration/verification.md#t621-results), four eager
profiles compare intermediate features and the final
eight-channel output to an FP64 calculation. Three profiles run
the project's unrolled exports on square and rectangular latents.
When PixArt enables size conditioning, the tracer exposes two more
inputs, `resolution` (pixel height and width per row) and `aspect_ratio`
(height divided by width). Both eager and export checks exercise these
inputs with different values per row.
The caption mask is tested only in eager mode.

[FLUX](calibration/verification.md#t624-results) checks separate text and
image streams, joint attention, single-stream blocks and the image output.
Both eager and exported runs cover guided and unguided inputs. Guided runs
recompute the scalar phases in FP32 before independent FP64 evaluation.
The JSON also reports sensitivity to pure FP64 phases.

[Wan](calibration/verification.md#t626-results) compares a three-frame
latent video with an independent FP64 calculation. The six runs cover
text alone, one image and a pair of endpoint images in eager and exported
programs. Eager checks include per-layer image and text projections,
time and spatial rotations and frame reconstruction. These measurements
start from synthetic embeddings and latents. The [GraphIR conditioning
check](calibration/verification.md#t627-results) follows the ordered
image and text inputs through shared K/V or two separate attention
calls. For separate calls it checks both slices, the common query and
the sum before the output projection.

[Stable Audio](calibration/verification.md#t629-results) checks one
denoising step with four, two or one cross-attention K/V heads.
It tracks duration embeddings through both the global prefix and
the context tokens. Six eager runs cover the component alone and
the partial rotary inputs used by the pipeline. Three exports
replay the component's four live inputs without rotary embeddings.

The [DiT path check](calibration/verification.md#t631-results) verifies
the global and timestep projections, the Fourier features and removal
of the single prefix. The [projection component](calibration/verification.md#t632-results)
exports `text_hidden_states`, `seconds_start_hidden_states` and
`seconds_end_hidden_states` in that order. Older graphs with only
the first output lack duration evidence. Re-extract them to check both
time branches.

Four [duration checks](calibration/verification.md#t633-results) start
from raw seconds and five text embeddings per row. They compare the
three projection outputs, the two ordered joins and one denoising
step against FP64. Both identity and learned text projections run
eagerly and through two live component exports.

For Stable Audio DiT extraction, the default latent length follows
the [effective sample size](calibration/verification.md#t630-results).
Stable Audio Open 1.0 stores this as `1024.0`, which resolves to 1024.
Set `--num-frames 64` to reproduce the previous 64-position measurement
for this component. The flag counts latent positions here.

Two [FLUX schedule checks](calibration/verification.md#t635-results)
also compare three consecutive FlowMatch Euler steps to an independent
trajectory, with and without guidance embeddings. The schedule is
synthetic. Other profiles cover one denoising step. The command exits
1 on conflict or unknown. These runs exclude VAE decoding.

### Offline recurrent numerical checks

Run the [synthetic CPU checks](calibration/verification.md#t608-results)
from the repository root using an installed development environment.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/recurrent_numerics.py > recurrent.json
```

The JSON separates FP32 mixers checked against independent FP64
calculations from exported programs checked against the same seeded
model in eager mode. The latter covers FP32, BF16 and FP16 prefill
and two consecutive decode steps, including the named cache tensors.
The command exits 1 on any conflict or unknown. On the two tested
builds, 55 of 59 profiles passed. [RWKV](calibration/verification.md#t623-results)
expanded the first decode key input from one position to the batch
size for batches of two and three. Four of five cache planes diverged
even though their shapes stayed the same. The report preserves each
measurement at that step and stops before reusing the state. The
[row controls](calibration/verification.md#t628-results) start with
fresh caches and replay each original input row separately. All five
rows passed. Diagnostic controls appear under their original profile
and leave its verdict unchanged. These small fixtures load no checkpoints
and do not contribute to public release counts.

Two [batched export checks](calibration/verification.md#t639-results)
also expose that broadcast in the vocabulary logits. At each step,
FP32 RWKV replay checks the logits and all 15 state tensors against
full histories computed one row at a time. The report records
`modeling_rwkv_sha256` to distinguish the original implementation
from the [isolated two-line fix](calibration/verification.md#t638-results).

Run the [RecurrentGemma audit](calibration/verification.md#t822-results)
separately to compare left-padded prompts and two decode steps in
FP32, FP16 and BF16.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/gemma_numerics.py > gemma.json
```

[`native_timing.profiles`](calibration/verification.md#t853-results)
records positions consumed by the original temporal blocks with
implicit, absolute and per-row timing. Match the synthetic input IDs
and masks across the two layer orders. `cache_lengths` records the
default count and every original slot before prefill and after each
call. On both tested builds the default follows layer zero. A leading
recurrent slot stays at zero while attention history grows. A leading
attention slot advances with the full padded sequence length.
Neither choice gives row-local positions for left-padded prompts.
`prefix_errors` compares
each cached result against a fresh prefix at those observed positions.
`differences` isolates the effects of changing the timing. A successful
prefix replay can still involve a reset at the wrong position.

[`greedy.profiles`](calibration/verification.md#t856-results) checks
the actual `generate()` inputs, block positions, all original histories,
raw logits and chosen tokens against fresh full prefixes. Inspect
[`greedy.window_profiles`](calibration/verification.md#t857-results)
for the six-token window. A non-null `prior_input_ids` identifies a
reused instance. Read each step's `mismatches` even if the generated
tokens agree. On the tested builds a new single-token prompt can
consume convolution history left by the preceding request. Use a
fresh instance for independent reference runs.

[`greedy.isolation_profiles`](calibration/verification.md#t864-results)
compares five interventions on disposable instances. Each key under
`errors` identifies a zero-based generation step and the logit or
state tensor. Clearing all convolution tails restored the fresh
results exactly in this experiment. Clearing RG-LRU state alone
left the observed differences unchanged.

[`greedy.batch_transitions`](calibration/verification.md#t865-results)
starts a new request after one eight-token prefill. Check `fresh`
and `reused` before interpreting the errors. `cold_start` means
the native run failed during convolution initialization. If only
the reused run succeeds, its logits can still be checked against
uncached prefixes. No fresh cached comparison is reported in that case.

[`greedy.eos_profiles`](calibration/verification.md#t862-results)
exercises a minimum of three new tokens with a three-token horizon.
Compare `raw_argmax` with `score_argmax` to see when suppressing EOS
changes the choice. The check requires exact processed scores,
including the negative infinity at EOS, and compares the original
logits separately with an uncached reference.

[`greedy.stopping_profiles`](calibration/verification.md#t863-results)
tracks which rows are active before each call. A finished row emits
padding even when its score winner differs. The run must stop once
every row finishes or the three-token budget is exhausted. Inspect
`live_row_logit_error` for the remaining row's independent uncached
replay with the same masked prefix.

[`greedy.staggered_profiles`](calibration/verification.md#t872-results)
repeats both layer schedules with the two prompts in either order.
One row finishes on the first call and emits padding on the next.
The other row finishes on that second call. Both rows still have
scores and cache histories to verify on the last call.

`sliding_attention` contains a separate [first-block FP32 check](calibration/verification.md#t833-results).
For each KV head count and prefix length, inspect the mask, retained
keys and values, attention output and second residual against a
full-prefix FP64 calculation. All inputs and parameters are synthetic.

For FP16 and BF16, inspect [`reduced_attention.profiles`](calibration/verification.md#t838-results).
Each `replay` value must be zero when reconstructing the observed
CPU path at its original precision. Under `drift`, compare `.local.`
errors from measured inputs with `.prefix.` errors from an independent
FP64 calculation over the entire prefix. Both use the FP32 threshold.

[`reduced_attention.odd_profiles`](calibration/verification.md#t871-results)
uses head widths 10 and 14. Inspect `rotary_denominator` (5 or 7)
and `rotary_span` (6 or 8) separately. The stored `inv_freq` values
include the cast to FP16 or BF16 before the FP32 trigonometric
calculation. Replay checks every query and key channel, including
the suffix outside the rotation.

`export_max_absolute_errors` compares each program with the native
call using the same inputs. The initial decode histories come from
an explicitly timed native prefill. `drift` reports maximum absolute
and RMS errors against independent block calculations, full prefixes
and individual rows. Inspect `within_fp32_tolerance` for each comparison.
The command fails on export disagreement or a failed FP32 reference
check. Lower precision drift and deliberate padding controls are
reported separately and can exceed that tolerance on a successful run.

The [stage comparisons](calibration/verification.md#t826-results)
under `drift` use `.local.` for errors measured from each stage's
actual inputs and `.scan.` for whole-prefix references.
`scan_replay_max_absolute_errors` requires exact reproduction of
the FP32 accumulator and rounded reads from the observed decay and
drive. `padding_bias` isolates the [effect of masked projections](calibration/verification.md#t827-results)
in a synthetic FP32 model. Zeroing those projections is an experiment
in this test only.

The [cache checks](calibration/verification.md#t840-results) distinguish
decode with supplied history from native initialization. On both
tested Transformers builds, a one-token cold start can fail when
the recurrent width differs from the hidden width.

### Offline configuration and counting gate

The [offline qualification report](calibration/verification.md) lists results
by family, failed mutations, evidence limits and the commands for checking a
local Transformers checkout with both CLIs.

Run `uv run --no-sync python tests/check_warnings.py -q` after syncing the
locked environment with all extras. This runs the offline pytest suite and
fails on a warning outside the [reviewed cases](calibration/verification.md#export-warning-review)
or above the reviewed count for its test and category.
The original warnings remain visible. This CI check is separate from
`validate --strict-warnings`, which inspects warnings recorded in GraphIR.

Run the full type check from the repository root. Pyright 1.1.414 was
used for the [two-build comparison](calibration/verification.md#t402-results).
Set `PYTHON` to the Python executable of each environment in turn. The first
command shows which Transformers checkout the interpreter actually loads.

```sh
PYTHON=${PYTHON:-.venv/bin/python}
"$PYTHON" -I -c 'import transformers as t; print(t.__version__, t.__file__)'
pyright --pythonpath "$PYTHON" src tests scripts examples/read_evidence.py
```

The optional [causal model replays](calibration/verification.md#p87-full-depth-inventories)
use pinned offline Hub snapshots. Each successful report must pass both
prefill and decode checks and match the full official meta model's unique
and active parameter counts, embedding sharing and expert projections.
The [hybrid architecture checks](calibration/verification.md#p89-to-p92-hybrid-architecture-checks)
also verify LFM2 projection widths, Nemotron-H block selection and layer
order from compact declarations. The [offline comparison](calibration/verification.md#t557-results)
reproduced 69 of 75 public releases in both modes. For 38 of those 69
models, it also checked the traced dense decoder paths against the
full model on meta. The six unresolved releases and one separate
access exclusion remain visible.

Each [batch command](calibration/verification.md#t546-acceptance-plan)
returns a `verification_depth` summary. Read `pins` for the number of
observed, rejected and unknown checks at each stage. A successful
config load establishes that the official parser accepted the snapshot.
`layer_labels` counts original layers. `traced_operators` counts nodes
before expansion, split by mode and arithmetic category. Opaque and
conditional operations can still have unknown cost. The cache check
executes a full model on meta and leaves numerical inference unknown.
The [family breakdown](calibration/verification.md#t585-results) under
`verification_depth.by_family` uses the same denominators for each
declared model type. `parameter_elements` sums unique elements once
per verified full inventory. `cache_layers` counts original layers in
successful cache checks. `formula_nodes` counts explicit operator
formulas and matched SDPA over all traced operation nodes in each
mode. `activation_ports` counts activation inputs with a matching
producer, edge and consumer, including returned tensors. These checks
establish connectivity. Semantic checks separately verify which
producer belongs at an input.

To replay [2,581 isolated changes](calibration/verification.md#t586-results)
after capturing both batches, keep the original graphs, reports and
offline config snapshots together. Use the same CLI and environment
that produced the reports.

```sh
HF_HUB_OFFLINE=1 python tests/path_mutations.py "$BIN" "$ROOT" "$EXPANSION_CACHE"
```

The command checks the original and restored graph for each change.
It fails on accepted edits or changed counts and reports the subset
where an edit removed required evidence.

The separate [CPU MTP control](calibration/verification.md#t556-results)
tracks calculated, submitted and accepted tokens on a synthetic checkpoint.

With the [pinned generator configurations](tests/generation_components.py)
in the local Hub cache, run
`.venv/bin/python tests/check_warnings.py --with-generation -q`
to include them in the offline suite. The command fails if it collects
no generator tests. It lists reviewed warnings by test and cause and
fails on unexpected warnings, including any in the generator suite.
To check just those configurations, run
`HF_HUB_OFFLINE=1 .venv/bin/python tests/check_warnings.py -q tests/generation_components.py`.
The [component checks](calibration/verification.md#t413-results) include
PixArt-Sigma, Wan 2.1 14B and AudioLDM. The parameter counts cover the
tested denoisers only.
The [FLUX.1-schnell check](calibration/verification.md#t506-results)
follows CLIP and T5 features through two official pipeline steps,
latent unpacking and VAE decoding. The scheduler uses explicit synthetic
sigmas. The probe checks connections and shapes without learned values.
For [Wan 2.1](calibration/verification.md#t507-results), the loader
follows the pipeline's frame adjustment. With 4× temporal compression,
requesting eight frames yields nine output frames and three latent
frames. The trace warns whenever the request changes.

For [Wan with separate image K/V](calibration/verification.md#t625-results),
pass `--seq-len 512`. The tested Diffusers processor reserves the last
512 context positions for text. Other lengths would mix the two inputs.
Text-only models retain their requested length. A paired positional
table of length 2N requires image input shaped `[2B, N, image_dim]`.
Without a table the trace warns that it used 16 synthetic image tokens
per row. This count does not establish the image encoder's output length.

The [offline pipeline probe](calibration/verification.md#t526-results)
requires `scheduler/scheduler_config.json` in the input mapping.
Both Wan pins use the [same UniPC config](tests/fixtures/upstream/wan2.1-unipc.json).
The three-step replay checks the flow schedule, time, row and column
rotations at each block, the handoff between steps and the final
per-channel conversion before VAE decoding.
With `wan_video(files, frames=5, guidance_scale=5.0)`, the
[guidance check](calibration/verification.md#t555-results) also follows
both prompt projections to cross-attention and checks their combined
prediction at each scheduler input. Scale one remains the default.
Use `wan_video(files, frames=9, guidance_scale=5.0, num_inference_steps=5)`
for [consecutive second-order updates](calibration/verification.md#t574-results).
The probe checks patch reconstruction from each output projection,
the order of the three decoded chunks and the layout and scaling
of the returned video tensor. Meta tensors establish the path and
shapes only.
The [X-VLA Base replay](calibration/verification.md#t508-results)
checks the configured ten action predictions and a masked camera case.
It traces the original noise and previous action at each step and
checks the two EE6D gripper channels. Single-step graphs retain their
original cost scope.

The 23 public probes in [test_upstream.py](tests/test_upstream.py) use
[pinned configs](tests/fixtures/upstream) and explicit, full-depth Transformers
classes on the meta device. Each probe checks the class, output shape and exact
parameter count against a folded trace at batch 1, sequence length 8.
The original 20 inputs also test a deliberately unsupported head. The
three additional T5 variants test backbone selection and a wrong-family
decoder separately on small explicit configs.

```sh
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_upstream.py \
  -k 'public_config_logits or shared_seq2seq_inventory or (declared_task_matches_reference and electra)'
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q tests/test_upstream.py -k public_config_rejects_wrong_head
```

The locked 5.26.0 and source 5.28.0.dev0 (`810061e9`) runs agreed on all
23 cases. BART's reference uses eager attention to avoid reading data from a
meta mask. The 17 vocabulary-head cases include causal and masked language
models. ELECTRA uses discriminator logits. BART and the T5 family check both stacks and
the shared parent count. These checks require no network or weight payloads.

In the separate two-layer BLOOM FLOP check, 5.26.0 uses `baddbmm` and
`bmm`, while the source checkout uses SDPA. Both match PyTorch's independent
counter at 1,867,776 FLOPs. The operator test follows the upstream backend.

### Compare DeepSeek-V4.1-Flash configs offline

This static check works without a Transformers mapping. The example uses
the [two original files](tests/fixtures/upstream/deepseek-v41-flash) from
one reviewed release. Supply each file's resolved commit independently
when replaying a local copy. Pass `None` for unavailable bytes.

```python
from pathlib import Path
from llm_dag_tracer.deepseek_v41 import compare_configs

snapshot = Path("tests/fixtures/upstream/deepseek-v41-flash")
revision = "314113f8a7dadb388215396ba5fbee2c610a04d6"
report = compare_configs(
  (snapshot / "config.json").read_bytes(),
  (snapshot / "inference/config.json").read_bytes(),
  config_revision=revision,
  inference_revision=revision,
)
assert report["status"] == "match", report["sources"]
print(report["fields"]["n_activated_experts"])
```

The overall status checks both revisions, raw digests and all 64 supplied
`ModelArgs` fields. A different revision or byte change gives `conflict`
even if a field still matches. Inspect each field's `claims` for exact file
paths, JSON pointers and values. A missing comparison is `unknown`.
Malformed JSON, duplicate keys, invalid object shapes and other model
families raise exceptions. See [scope and results](calibration/verification.md#p94-deepseek-v41-flash-configuration-comparison)
before using the result. This does not export a graph or verify a forward pass.

A matching pair also returns `report["schedule"]` with the separate
vision depth and 43 ordered text and draft entries. Each entry names the
component, compression ratio, role and supplying layers. Other pairs return
`None` for this schedule. To diagnose an edited inference file separately,
call `llm_dag_tracer.deepseek_v41.attention_schedule(flat_args)` on its
parsed object. This structural check raises `ValueError` on an invalid
layout. It cannot establish file identity.

After checking the pair, replay the shared attention cache for a prompt
and one decode step. The example fills the last available sequence slot.

```python
import json
from llm_dag_tracer.deepseek_v41_attention import replay_attention

args = json.loads((snapshot / "inference/config.json").read_bytes())
cache = replay_attention(args, prefix_length=127, capacity=128)
print(cache["packed"])
print(cache["allocated_bytes"])
for mode in ("prefill", "decode"):
  print(mode, cache[mode]["packed_global_bytes"], cache[mode]["partial_bytes"])
```

This [component replay](calibration/verification.md#t306-shared-attention-cache)
starts with projected meta tensors. It distinguishes the packed global
KV rate from the BF16 cache buffers, FP32 compressor state and local
windows. Per-layer shapes end at the inputs to sparse attention.
No GPU kernels, learned values or checkpoint payloads are used.
The reindexers at layers 24, 28, 32 and 36 require layer 20's
candidate mask with one flag per batch, query and key. The first
possible eviction occurs at 16,385 keys (2,048 blocks of eight).

Use the same flat arguments to inspect the text inventory and compare
the long-prompt CED estimate with the reference implementation.

```python
from llm_dag_tracer.deepseek_v41_backbone import backbone_inventory

inventory = backbone_inventory(args)
print(inventory["without_tables"], inventory["engram_tables"])
print(inventory["active"])
print(inventory["storage_bytes"])
```

The [inventory](calibration/verification.md#t307-text-backbone-routing-and-engram)
includes all 40 blocks, token embeddings, the output head and Engram.
It excludes vision, image delimiters and draft modules. Activity is a
per-text-token estimate. Storage uses the reference implementation's
single-rank packing and dtype rules. Checkpoint headers are a separate
source of evidence.

To check Engram addresses on CPU, supply compressed IDs and the
**mapped** pad ID. Both are synthetic in this example. The raw
`engram_pad_id` in the config is an index into the tokenizer map.

```python
import torch
from llm_dag_tracer.deepseek_v41_backbone import engram_addresses

ids = torch.tensor([[7, 9, 3, 4, 5]])
image_mask = ids == 9
rows = engram_addresses(args, ids, image_mask, compressed_pad_id=11)
assert rows.shape == (1, 5, 2, 24)
step = engram_addresses(args, ids[:, -4:], image_mask[:, -4:], compressed_pad_id=11)
assert torch.equal(step[:, -1], rows[:, -1])
```

The last two axes select layers 1 and 14, then eight buckets each
for 2-, 3- and 4-grams. Image positions block earlier history and
produce all-pad addresses before their contributions are masked.
Include the last three available positions when checking a decode
step. This [address check](calibration/verification.md#t480-results)
excludes tokenizer normalization, table values and embedding lookup.

To start from raw IDs instead, supply a local copy of the
[pinned tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json).
The [lookup check](calibration/verification.md#t527-results) verifies
the file and the ordered mapping of all 129,280 IDs to 99,092 keys.

```python
from pathlib import Path
from llm_dag_tracer.deepseek_v41_backbone import engram_token_map

lookup = engram_token_map(args, Path("tokenizer.json").read_bytes())
pad = int(lookup[args["engram_pad_id"]])
raw = torch.tensor([[270, 455, 39922, 97, 98]])
assert lookup[raw].tolist() == [[237, 237, 237, 71, 72]]
rows = engram_addresses(
  args, lookup[raw], torch.zeros_like(raw, dtype=torch.bool), compressed_pad_id=pad
)
```

To follow one prompt through the [vision path](calibration/verification.md#t308-image-packing-and-the-vision-path),
pass unexpanded IDs and original (width, height) pairs. Use the planned
patch grid to supply resized, normalized BF16 images on meta.

```python
import torch
from llm_dag_tracer.deepseek_v41_vision import VisionPrefill, plan_prompt

path = VisionPrefill(args, [8, args["image_token_id"], 9], [(560, 574)])
n = len(path.plan["ids"])
h, w = path.plan["spans"][0]["patches"]
with torch.device("meta"):
  text = torch.empty(1, n, args["dim"], dtype=torch.bfloat16)
  pixels = torch.empty(3, h * path.patch, w * path.patch, dtype=torch.bfloat16)
  assert path(text, pixels).shape == (1, 214, 5120)
mask = torch.tensor(path.plan["types"]) >= 0
assert mask.sum().item() == 212
assert plan_prompt(args, [10], [], start_pos=n)["types"] == [-1]
```

`plan_prompt` also handles text-only prompts. The expanded image positions
include the start, newline and end vectors. All use the visual routing
bias and interrupt Engram history. Decode receives no image spans.

The [DSpark replay](calibration/verification.md#t309-dspark-speculative-forward)
starts with the concatenated means of the four residual streams at
the inputs to blocks 37, 38 and 39. Only an explicit speculative call
runs these draft stages. Supply one seed ID per batch item.

```python
from llm_dag_tracer.deepseek_v41_dspark import DSpark

draft = DSpark(args)
print(draft.extra_parameters())  # excludes shared backbone embedding and head
with torch.device("meta"):
  seed = torch.empty(1, dtype=torch.long)
  taps = torch.empty(1, 129, 15360, dtype=torch.bfloat16)
  (windows,) = draft(seed, taps)
  updated, ids, logits, confidence = draft(seed, taps[:, :1], windows, start_pos=129)
assert ids.shape == (1, 6) and logits.shape == (1, 5, 129280)
assert confidence.shape == (1, 5)
```

The local replay returns valid window rows in age order. The six IDs
include the seed. The component export checks all five greedy Markov
steps, including which previous ID supplies each logit adjustment
and confidence feature. It does not run quantized GPU kernels or
predict acceptance rates.

#### Export V4.1 component evidence offline

From the checkout with the Python package installed and the native
Rust CLI built with the `cli` feature, point `TRACER_BIN` at that binary.
Use a new output directory for each run.

```bash
HF_HUB_OFFLINE=1 python examples/verify_deepseek_v41.py out/v41 --tracer "$TRACER_BIN"
HF_HUB_OFFLINE=1 python examples/verify_deepseek_v41.py out/v41-static --static-only
```

The [example](examples/verify_deepseek_v41.py) calls
`llm_dag_tracer.deepseek_v41_trace.trace_release` with the original file
bytes and their revisions. It returns a summary and GraphIR lists grouped
by component. The script exports and validates each list with the native
Model Evidence v1 reader. The static command needs only Python and writes
`summary.json` without any graphs. Missing files or pin conflicts produce
a config diagnostic and a nonzero exit.

| Component | Captured inputs and outputs |
| --- | --- |
| `vision` | One image and expanded token embeddings to merged embeddings. Folded prefill is checked against the full 32 layers. |
| `routing_history` | Supplied gate logits, compressed IDs and token types to selected experts, weights and pre-hash history in prefill and decode. |
| `dspark` | Backbone boundaries to draft windows in prefill. The next call also emits IDs, logits and confidence. |

The [boundary checks](calibration/verification.md#t498-results)
compare both modes with the root text configuration. They follow the
draft projection to pre-block states 37, 38 and 39 in order, check the
image barrier against the router and bind Engram tables to layers 1 and
14. The cache replay checks owners, row counts, unfinished pairs and
window slots for all 40 backbone layers. The [gate checks](calibration/verification.md#t575-results)
follow the corrected expert choices back to unbiased routing weights,
through normalization and scaling. Decode also checks the three draft
stages' routed and shared expert paths. Both modes check the widths,
epsilon and live inputs of the draft RMSNorm projections.
The [component handoff checks](calibration/verification.md#t719-results)
also follow the visual projector, delimiters and two text slices for
the 214-token example. They verify each draft's returned window and
the history used by its attention, then reconcile compressed KV and
index shapes, packed byte estimates and pending FP32 pairs by owner.
The history trace ends before
hashing and uses a synthetic pad. It does not observe tokenizer mapping.

Read [the limits and results](calibration/verification.md#t310-offline-v41-component-evidence)
alongside the output. The summary preserves the source claims, unsupported
kernels, component checks and `parent_verified: false`. The release declares
`DeepseekV41ForCausalLM`. Each graph names the local PyTorch class that
actually ran. Counts overlap across components. This example stays outside
the strict Transformers cohort.

#### Verify the V4.1 checkpoint inventory offline

After matching the two configs above, use the supplied archive or point
`index` at the original index beside local shards. The archive contains
the index and exactly the 8-byte length and JSON of each shard. The
files are suitable for inspection only. Never load them as weights.

```python
import tarfile
from tempfile import TemporaryDirectory
from llm_dag_tracer.deepseek_v41_checkpoint import check_checkpoint

with TemporaryDirectory() as directory:
  with tarfile.open(snapshot / "headers.tar.xz") as archive:
    archive.extractall(directory, filter="data")
  index = Path(directory) / "model.safetensors.index.json"
  result = check_checkpoint(index, args, revision=revision, model_parallel=8)
  assert result["status"] == "match", result["missing_shards"]
  print(result["components"], result["unique_params"], result["storage_bytes"])
```

The [48 headers](calibration/verification.md#t311-v41-flash-physical-and-logical-inventories)
cover 763,205,315,794 unique logical elements. The 510,286,023,000
stored bytes include scales. Model parallelism changes only the reported
Engram padding estimate. Absent shards yield `partial` or `unknown` with
no full totals. A wrong revision, digest, name, geometry or budget raises
`ValueError`. Matching this inventory does not establish numerical agreement,
full-parent execution or GPU kernel behavior.

### CLI and live calibration

- **Lightweight offline CLI showcase & regression fixtures**: run [`examples/cli_usage.sh`](examples/cli_usage.sh) against tiny configs in `examples/configs/` (`36 KiB` total; outputs stay inside a temp dir); `tests/fixtures/configs/` holds compact zero-weight `config.json` snapshots for architectures whose upstream zero-arg `Config()` omits required fields (`deepseek_v2`, `lfm2_moe`, `nemotron`, `dots1`, `esm`, `glm4v`, `glm4v_moe`, `qwen3_omni_moe_thinker`).
- **Live Hugging Face & ModelScope golden calibration**: [`scripts/calibrate.py`](scripts/calibrate.py) runs the compiled Rust `llm-dag-tracer` binary (`--json-summary` + `validate --strict-static --strict-export --strict-weights`, with transient-network `--retries 1`) against versioned baselines in [`calibration/hf_matrix.json`](calibration/hf_matrix.json) (`38` public HF cases / `65` graphs across LLM, Seq2Seq, VLM, LoRA, Audio, Image/Video/Audio Diffusion, VLA, and 9 LeRobot policies, `2` live GGUF/JAX negative checks, `7` opt-in ModelScope cases / `20` positive graphs incl. `FLUX.1-schnell` & `stable-audio-open-1.0` + `1` missing-`model_type` negative check, and `4` locked HF gated cases / `17` graphs):
  ```bash
  python3 scripts/calibrate.py --suite smoke       # fast cross-modality HF gate
  python3 scripts/calibrate.py --suite full        # full 40-case ungated HF calibration
  python3 scripts/calibrate.py --suite modelscope  # 7-case ModelScope suite (unlocks gated mirrors)
  python3 scripts/calibrate.py --suite gated       # uses HF_TOKEN / HUGGINGFACE_HUB_READ_TOKEN
  ```
- **Built-in `transformers` multi-family sweep**: [`scripts/sweep_transformers.py`](scripts/sweep_transformers.py) sweeps all 6 built-in `transformers` families on `meta` (`--component auto`, `--granularity aten`, `--mode prefill`, `transformers 5.26.0`, `torch 2.15.0` — **367/403 (91.1%)** deduplicated `model_type`s `PASS`, `0` `draft_export`, `196` unique ATen base ops; snapshots in [`calibration/transformers_sweep.md`](calibration/transformers_sweep.md), [`calibration/causal_lm_sweep.md`](calibration/causal_lm_sweep.md), [`calibration/multimode_sweep.md`](calibration/multimode_sweep.md), and full inventory in [`calibration/supported_ops_and_architectures.md`](calibration/supported_ops_and_architectures.md)):
  - `causal-lm`: `192/204` (`94.1%`) | `vlm`: `92/106` (`86.8%`) | `seq2seq`: `34/38` (`89.5%`) | `speech`: `17/22` (`77.3%`) | `masked-lm`: `48/51` (`94.1%`) | `vision`: `39/42` (`92.9%`)
  - Non-default mode/component sweeps ([`calibration/multimode_sweep.md`](calibration/multimode_sweep.md)): `causal-lm:decode` `178/204` (`87.3%`), `vlm:text:decode` **`83/106` (`78.3%`, `+20` in `v0.14`, `0` dyn / `0` draft)**, `vlm:vision` **`81/106` (`76.4%`; `81/99 = 81.8%` with vision config)**, `seq2seq:decoder` `22/38` (`57.9%`; `22/25 = 88.0%` of `is_encoder_decoder`), `seq2seq:encoder` **`34/38` (`89.5%`; `34/37 = 91.9%` with encoder)**, `seq2seq:all` **`32/38` (`84.2%`, `63` graphs)**, `speech:decoder` `9/22` (`40.9%`; `9/12 = 75.0%` of `is_encoder_decoder`), `speech:encoder` **`17/22` (`77.3%`; `17/20 = 85.0%` with encoder)**, `speech:all` **`16/22` (`72.7%`, `31` graphs)**.
  ```bash
  uv run python scripts/sweep_transformers.py --all-families --granularity aten --mode prefill \
    --report-md calibration/transformers_sweep.md \
    --causal-lm-md calibration/causal_lm_sweep.md \
    --inventory-md calibration/supported_ops_and_architectures.md
  uv run python scripts/sweep_transformers.py --family causal-lm --granularity aten --mode prefill
  # Crash-isolated subprocess sweep & folded-vs-unfolded param/FLOPs parity check
  uv run python scripts/sweep_transformers.py --family vlm --component text --mode decode --granularity module --cache-len 8 --subprocess --workers 6
  uv run python scripts/sweep_transformers.py --family vision --granularity module --subprocess --workers 6 --check-fold-parity --parity-max-layers 24
  ```
- **Gated HF calibration note**: all 4 gated entries in `calibration/hf_matrix.json` (`FLUX.1-schnell`, `SD3.5-large`, `stable-audio-open-1.0`, and `Llama-3.1-8B-Instruct` — `17` graphs, verified 100% identical to their ModelScope mirrors) auto-detect `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HUGGINGFACE_HUB_READ_TOKEN` (and `~/.cache/huggingface/token`), skipping cleanly when no token is configured.

## License

Licensed under the [MIT License](LICENSE).
