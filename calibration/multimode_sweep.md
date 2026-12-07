# Built-In `transformers` Non-Default Mode & Component Sweep

- Granularity / Folding / Sequence: `module` / `fold_layers=True` / `seq_len=8`, `cache_len=16`
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total wall time (all 8 subprocess-isolated matrices): `203.9s` (`0` `draft_export`, `0` crashes)

## Summary

| Matrix | Family | Mode | Component | Total | PASS | Pass Rate | Graphs | `no_comp` | `fail` | `dyn` | `draft` | Time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal-lm:decode` | `causal-lm` | `decode` | `auto` | 204 | **178** | 87.3% | 178 | 0 | 26 | 1 | 0 | 121.7s |
| `vlm:vision` | `vlm` | `prefill` | `vision` | 106 | **58** | 54.7% | 58 | 9 | 39 | 1 | 0 | 13.7s |
| `seq2seq:decoder` | `seq2seq` | `prefill` | `decoder` | 38 | **22** | 57.9% | 22 | 13 | 3 | 0 | 0 | 8.0s |
| `seq2seq:encoder` | `seq2seq` | `prefill` | `encoder` | 38 | **28** | 73.7% | 28 | 1 | 9 | 0 | 0 | 7.8s |
| `seq2seq:all` | `seq2seq` | `prefill` | `all` | 38 | **26** | 68.4% | 51 | 0 | 12 | 0 | 0 | 15.7s |
| `speech:decoder` | `speech` | `prefill` | `decoder` | 22 | **9** | 40.9% | 9 | 10 | 3 | 0 | 0 | 3.9s |
| `speech:encoder` | `speech` | `prefill` | `encoder` | 22 | **12** | 54.5% | 12 | 2 | 8 | 0 | 0 | 3.7s |
| `speech:all` | `speech` | `prefill` | `all` | 22 | **11** | 50.0% | 21 | 0 | 11 | 0 | 0 | 7.7s |

> Note: Among true `is_encoder_decoder` architectures, `--component decoder` passes **`22/25` (88.0%)** in `seq2seq` (the `13` `no_comp` entries are audio-LLM models exposing decoder-only `text_config` via `--component text`) and **`9/12` (75.0%)** in `speech` (`10` `no_comp` decoder-only audio-LLMs). In `--component all`, generic `is_encoder_decoder` models now export both encoder and decoder graphs (`51` graphs in `seq2seq:all`, `21` graphs in `speech:all`; `fsmt` fails decoder positional mask arguments, accounting for `27 -> 26` models while doubling graph coverage).

## Shared Fixes Applied Across `v0.10`–`v0.11`

- **Generic `is_encoder_decoder` & composite `(encoder, decoder)` routing (`T64`)**: extended `select_component_config`, `list_traceable_components`, `Seq2SeqDecoderWrapper`, and `prepare_meta_model` (`seq2seq:decoder` **`2 -> 22/38`**, `speech:decoder` **`4 -> 9/22`**), added `encoder_config` dimension lookup (`cohere_asr`), `MODEL_MAPPING_NAMES` composite encoder fallback (`t5gemma`), `pop2piano` block-0 relative bias, and `pegasus_x` `stagger_local_blocks` alternating archetypes (all verified with exact 0-diff param/FLOPs folding parity).
- **Real-HF folding bounds & hybrid decode (`T65`)**: unlocked `rwkv` (layer-0 `pre_ln` archetype, `2/N`) and `zamba` (unfolded shared-transformer `hybrid` guard) (`causal-lm:decode` **`176 -> 178/204`**), sliced list-valued `attention_window` (`longformer`), and remapped `attn_layer_indices` (`bamba` real hybrid decode folds cleanly; zero-arg `BambaConfig`/`GraniteMoeHybridConfig` omit attention layers and hit upstream `create_causal_mask`).
- **Heterogeneous `per_layer_config` decode KV cache (`T56`)**: updated `_resolve_kv_head_dims` to resolve `_PerLayerConfigView` per layer via `_safe_cfg_int` (`causal-lm:decode` `170 -> 176/204`: `gemma4*`, `dots3_note*`).
- **VLM vision package fallback & `NaViTVisionWrapper` input kwarg (`T56`)**: expanded `_ROLE_CLASS_SUFFIXES['vision']` with `modeling_*` submodule fallback and auto-detected `pixel_values` vs `hidden_states` (`vlm:vision` `48 -> 58/106`; `58/97 = 59.8%` with `vision_config`).

## Remaining Failure Clusters (`count >= 2`)

### `causal-lm:decode` (`178/204` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 4 | `AttributeError: '<X>' object has no attribute '<X>'` | `blt`, `dbrx`, `gemma4_unified_assistant`, `xlstm` |
| 2 | `TypeError: unsupported operand type(s) for +: '<X>' and '<X>'` | `qwen4_exp`, `qwen4_exp_text` |
| 2 | ``ValueError: `get_mask_sizes` can only be called on Attention layers, and the current Cache seem to only contain LinearAttenti`` | `bamba`, `granitemoehybrid` |

### `vlm:vision` (`58/106` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 9 | `ValueError: Config '<X>' has no vision_config.` | `chameleon`, `emu3`, `evolla`, `gemma4`, `gemma4_unified`, `mistral4`, `t5gemma2`, `udop` (+1) |
| 8 | `AttributeError: '<X>' object has no attribute '<X>'` | `glm46v`, `glm4v`, `glm4v_moe`, `glmga`, `llava_onevision1_5`, `minicpm_ocr`, `minicpmv4_6`, `minicpmv4_7` |
| 3 | `ImportError: TimmWrapperModel requires the timm library` | `fast_vlm`, `gemma3n`, `perception_lm` |
| 3 | `PendingUnbackedSymbolNotFound: Pending unbacked symbols {u4} not in returned outputs` | `muse_glimmer`, `muse_spark`, `ovis2_5` |
| 2 | `RuntimeError: a and b must have same reduction dim, but got [1134, 378] X [588, 1152].` | `molmo2`, `molmo3` |
| 2 | `TypeError: Inkling2VisionModel.forward() missing 1 required positional argument: '<X>'` | `inkling2`, `inkling2_loop` |
| 2 | `ValueError: You have to specify flattened_patches` | `kosmos-2.5`, `pix2struct` |

### `seq2seq:decoder` (`22/38` PASS; `22/25` `is_encoder_decoder`)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 13 | `ValueError: Config '<X>' has no decoder component.` | `audioflamingo3`, `glmasr`, `granite_speech`, `granite_speech_plus`, `moss_transcribe_diarize`, `musicflamingo`, `nemo_speechlm`, `omniasr` (+5) |
| 2 | `RuntimeError: _apply(): Couldn't swap Linear.weight` | `nllb-moe`, `switch_transformers` |

### `seq2seq:encoder` (`28/38` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 2 | `AttributeError: '<X>' object has no attribute '<X>'` | `audioflamingo3`, `musicflamingo` |

### `seq2seq:all` (`26/38` PASS, `51` graphs)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 2 | `AttributeError: '<X>' object has no attribute '<X>'` | `audioflamingo3`, `musicflamingo` |
| 2 | `RuntimeError: _apply(): Couldn't swap Linear.weight` | `nllb-moe`, `switch_transformers` |

### `speech:decoder` (`9/22` PASS; `9/12` `is_encoder_decoder`)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 10 | `ValueError: Config '<X>' has no decoder component.` | `fun_asr_nano`, `granite_speech`, `granite_speech_plus`, `kyutai_speech_to_text`, `omniasr`, `qwen3_asr`, `vibevoice`, `vibevoice_asr` (+2) |

### `speech:encoder` (`12/22` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 2 | `IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2)` | `omniasr`, `vibevoice` |
| 2 | `ValueError: Config '<X>' has no encoder component.` | `kyutai_speech_to_text`, `vibevoice_asr` |

### `speech:all` (`11/22` PASS, `21` graphs)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 2 | `IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2)` | `omniasr`, `vibevoice` |

## Dynamic-Dimension Root-Cause Audit (`T57`)

All 3 passing default-sweep architectures with `has_dynamic_dims = True` originate from inherently data-dependent upstream model operations (no avoidable wrapper-side defect):

| `model_type` | Family | Dynamic Ops / Total | First Dynamic Op | Source | Root Cause |
| --- | --- | ---: | --- | --- | --- |
| `blt` | `causal-lm` | 1623/3433 | `aten.index.Tensor` | `modeling_blt.py:919` | Entropy-based byte patcher boolean-mask indexing produces data-dependent patch count |
| `jetmoe` | `causal-lm` | 45/227 | `aten.split_with_sizes.default` | `modeling_jetmoe.py:152` | Sparse attention MoE splits routed tokens dynamically across experts (`split_with_sizes`) |
| `reformer` | `masked-lm` | 5/105 | `aten.slice.Tensor` | `modeling_reformer.py:282` | Axial position embeddings slice columns via `position_ids.max().item()` on symbolic `position_ids` |
