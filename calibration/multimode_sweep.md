# Built-In `transformers` Non-Default Mode & Component Sweep

- Granularity / Folding / Sequence: `module` / `fold_layers=True` / `seq_len=8`, `cache_len=16`
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total wall time (all 8 subprocess-isolated matrices): `217.0s` (`2` `draft_export` in `vlm:vision` [`hy_v4_vl`, `video_llama_3`], `0` in all other 7 matrices, `0` crashes)

## Summary

| Matrix | Family | Mode | Component | Total | PASS | Pass Rate | Graphs | `no_comp` | `fail` | `dyn` | `draft` | Time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal-lm:decode` | `causal-lm` | `decode` | `auto` | 204 | **178** | 87.3% | 178 | 0 | 26 | 1 | 0 | 120.4s |
| `vlm:vision` | `vlm` | `prefill` | `vision` | 106 | **81** | 76.4% | 81 | 7 | 18 | 6 | 2 | 19.3s |
| `seq2seq:decoder` | `seq2seq` | `prefill` | `decoder` | 38 | **22** | 57.9% | 22 | 13 | 3 | 0 | 0 | 8.0s |
| `seq2seq:encoder` | `seq2seq` | `prefill` | `encoder` | 38 | **34** | 89.5% | 34 | 1 | 3 | 0 | 0 | 10.4s |
| `seq2seq:all` | `seq2seq` | `prefill` | `all` | 38 | **32** | 84.2% | 63 | 0 | 6 | 0 | 0 | 18.6s |
| `speech:decoder` | `speech` | `prefill` | `decoder` | 22 | **9** | 40.9% | 9 | 10 | 3 | 0 | 0 | 4.0s |
| `speech:encoder` | `speech` | `prefill` | `encoder` | 22 | **17** | 77.3% | 17 | 2 | 3 | 0 | 0 | 4.6s |
| `speech:all` | `speech` | `prefill` | `all` | 22 | **16** | 72.7% | 31 | 0 | 6 | 0 | 0 | 8.8s |

> Note: Among architectures exposing a vision config, `vlm:vision` passes **`81/99` (81.8%)** (`7` `no_comp` entries either default `vision_config=None` or use discrete VQ/protein/flat-seq2seq backbones). Among architectures exposing an encoder, `seq2seq:encoder` passes **`34/37` (91.9%)** and `speech:encoder` passes **`17/20` (85.0%)**. Among true `is_encoder_decoder` architectures, `--component decoder` passes **`22/25` (88.0%)** in `seq2seq` (the `13` `no_comp` entries are audio-LLM models exposing decoder-only `text_config` via `--component text`) and **`9/12` (75.0%)** in `speech` (`10` `no_comp` decoder-only audio-LLMs). In `--component all`, encoder+decoder / audio-LLM dual exports produce **`63` graphs** in `seq2seq:all` (`+12`) and **`31` graphs** in `speech:all` (`+10`).

## Shared Fixes Applied Across `v0.10`–`v0.12`

- **Shared `vlm:vision` wrapper gaps (`T68`)**: extended `_StaticCuSeqlens` (`shape`/`dtype`/`device`, `__add__`, `cumsum`) and meta `grid_thw` buffering (`glm4v*`, `llava_onevision1_5`), inferred `temporal_patch_size` from `temporal_patch_size`/`patch_temporal`/`Conv3d.kernel_size[0]` with default `1` instead of `2` (`cosmos3_edge`, `dots3_note`, `ernie4_5_vl_moe`, `hy_v4_vl`, `llava_onevision1_5`), added submodule `num_grid_per_side` / `model.spatial_merge_size` / `pixel_shuffle_index` / `frame_lengths` / `merge_sizes` / `image_grid_thw` support (`ovis2_5`, `muse_glimmer`, `muse_spark`, `video_llama_3`, `inkling2*`), extended `VisionWrapper` for `flattened_patches` (`pix2struct`, `kosmos-2.5`), `nn.Linear` `patch_embedding` (`molmo2`, `molmo3`), `hidden_states` (`florence2`), and `pixel_position_ids` (`diffusion_gemma` / `Gemma4VisionModel`), and resolved nested `encoder.vision_config` / standalone vision `encoder` (`t5gemma2`, `vision-encoder-decoder`) — **`vlm:vision` `58 -> 81/106` (`+23`, `0` regressions, `23/23` exact `0`-diff param & FLOPs folding parity)**.
- **Shared `AudioWrapper` encoder input signatures (`T69`)**: added `mask_kwarg` (`input_features_mask`), `hidden_states` fallback kwarg, and `latents` output lookup (`audioflamingo3`, `musicflamingo`, `fun_asr_nano`, `granite_speech*`), 3D `[B, C, T]` waveform inputs (`omniasr`, `vibevoice`), stacked-frame / `subsampling_factor` time-first spectrogram layout (`fun_asr_nano`, `nemo_speechlm`), and exact `0`-diff folding archetypes for `fun_asr_nano` (`70 -> 3` `layer0`/`final_norm`) and `granite_speech*` (`10 -> 2` preserving mid-stack CTC head) — **`seq2seq:encoder` `28 -> 34/38` (`+6`), `seq2seq:all` `26 -> 32/38` (`63` graphs), `speech:encoder` `12 -> 17/22` (`+5`), `speech:all` `11 -> 16/22` (`31` graphs), `0` regressions / `0` `draft_export` / `0` dynamic dims**.
- **Generic `is_encoder_decoder` & composite `(encoder, decoder)` routing (`T64`)**: extended `select_component_config`, `list_traceable_components`, `Seq2SeqDecoderWrapper`, and `prepare_meta_model` (`seq2seq:decoder` **`2 -> 22/38`**, `speech:decoder` **`4 -> 9/22`**), added `encoder_config` dimension lookup (`cohere_asr`), `MODEL_MAPPING_NAMES` composite encoder fallback (`t5gemma`), `pop2piano` block-0 relative bias, and `pegasus_x` `stagger_local_blocks` alternating archetypes (all verified with exact 0-diff param/FLOPs folding parity).
- **Real-HF folding bounds & hybrid decode (`T65`)**: unlocked `rwkv` (layer-0 `pre_ln` archetype, `2/N`) and `zamba` (unfolded shared-transformer `hybrid` guard) (`causal-lm:decode` **`176 -> 178/204`**), sliced list-valued `attention_window` (`longformer`), and remapped `attn_layer_indices` (`bamba` real hybrid decode folds cleanly; zero-arg `BambaConfig`/`GraniteMoeHybridConfig` omit attention layers and hit upstream `create_causal_mask`).
- **Heterogeneous `per_layer_config` decode KV cache (`T56`)**: updated `_resolve_kv_head_dims` to resolve `_PerLayerConfigView` per layer via `_safe_cfg_int` (`causal-lm:decode` `170 -> 176/204`: `gemma4*`, `dots3_note*`).
- **VLM vision package fallback & `NaViTVisionWrapper` input kwarg (`T56`)**: expanded `_ROLE_CLASS_SUFFIXES['vision']` with `modeling_*` submodule fallback and auto-detected `pixel_values` vs `hidden_states` (`vlm:vision` `48 -> 58/106`).

## Remaining Failure Clusters (`count >= 2`)

### `causal-lm:decode` (`178/204` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 4 | `AttributeError: '<X>' object has no attribute '<X>'` | `blt`, `dbrx`, `gemma4_unified_assistant`, `xlstm` |
| 2 | `TypeError: unsupported operand type(s) for +: '<X>' and '<X>'` | `qwen4_exp`, `qwen4_exp_text` |
| 2 | ``ValueError: `get_mask_sizes` can only be called on Attention layers, and the current Cache seem to only contain LinearAttenti`` | `bamba`, `granitemoehybrid` |

### `vlm:vision` (`81/106` PASS; `81/99` with vision config)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 7 | `ValueError: Config '<X>' has no vision_config.` | `chameleon`, `emu3`, `evolla`, `gemma4`, `gemma4_unified`, `mistral4`, `udop` |
| 3 | `AttributeError: '<X>' object has no attribute '<X>'` | `minicpm_ocr`, `minicpmv4_6`, `minicpmv4_7` *(upstream builds `cu_seqlens` without `kwargs` pop then calls `.tolist()`)* |
| 3 | `ImportError: TimmWrapperModel requires the timm library` | `fast_vlm`, `gemma3n`, `perception_lm` |

### `seq2seq:decoder` (`22/38` PASS; `22/25` `is_encoder_decoder`)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 13 | `ValueError: Config '<X>' has no decoder component.` | `audioflamingo3`, `glmasr`, `granite_speech`, `granite_speech_plus`, `moss_transcribe_diarize`, `musicflamingo`, `nemo_speechlm`, `omniasr` (+5) |
| 2 | `RuntimeError: _apply(): Couldn't swap Linear.weight` | `nllb-moe`, `switch_transformers` |

### `seq2seq:encoder` (`34/38` PASS; `34/37` with encoder)

No remaining failure clusters with `count >= 2` (only `1` `no_comp` and `3` singleton upstream errors: `led`, `qwen3_asr`, `switch_transformers`).

### `seq2seq:all` (`32/38` PASS, `63` graphs)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 2 | `RuntimeError: _apply(): Couldn't swap Linear.weight` | `nllb-moe`, `switch_transformers` |

### `speech:decoder` (`9/22` PASS; `9/12` `is_encoder_decoder`)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 10 | `ValueError: Config '<X>' has no decoder component.` | `fun_asr_nano`, `granite_speech`, `granite_speech_plus`, `kyutai_speech_to_text`, `omniasr`, `qwen3_asr`, `vibevoice`, `vibevoice_asr` (+2) |

### `speech:encoder` (`17/22` PASS; `17/20` with encoder)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 2 | `ValueError: Config '<X>' has no encoder component.` | `kyutai_speech_to_text`, `vibevoice_asr` |

### `speech:all` (`16/22` PASS, `31` graphs)

No remaining failure clusters with `count >= 2` (`6` singleton upstream errors: `dia`, `kyutai_speech_to_text`, `moonshine_streaming`, `qwen3_asr`, `speecht5`, `voxtral_realtime`).

## Dynamic-Dimension Root-Cause Audit (`T57`)

All 3 passing default-sweep architectures with `has_dynamic_dims = True` originate from inherently data-dependent upstream model operations (no avoidable wrapper-side defect):

| `model_type` | Family | Dynamic Ops / Total | First Dynamic Op | Source | Root Cause |
| --- | --- | ---: | --- | --- | --- |
| `blt` | `causal-lm` | 1623/3433 | `aten.index.Tensor` | `modeling_blt.py:919` | Entropy-based byte patcher boolean-mask indexing produces data-dependent patch count |
| `jetmoe` | `causal-lm` | 45/227 | `aten.split_with_sizes.default` | `modeling_jetmoe.py:152` | Sparse attention MoE splits routed tokens dynamically across experts (`split_with_sizes`) |
| `reformer` | `masked-lm` | 5/105 | `aten.slice.Tensor` | `modeling_reformer.py:282` | Axial position embeddings slice columns via `position_ids.max().item()` on symbolic `position_ids` |
