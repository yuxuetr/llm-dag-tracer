# Built-In `transformers` Non-Default Mode & Component Sweep

- Granularity / Folding / Sequence: `module` / `fold_layers=True` / `seq_len=8`, `cache_len=16`
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total wall time (all 6 matrices + dynamic-dim audit): `176.5s` (`0` `draft_export`, `0` crashes)

## Summary

| Matrix | Family | Mode | Component | Total | PASS | Pass Rate | `no_comp` | `fail` | `dyn` | `draft` | Time |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal-lm:decode` | `causal-lm` | `decode` | `auto` | 204 | **176** | 86.3% | 0 | 28 | 1 | 0 | 113.9s |
| `vlm:vision` | `vlm` | `prefill` | `vision` | 106 | **58** | 54.7% | 9 | 39 | 1 | 0 | 16.0s |
| `seq2seq:decoder` | `seq2seq` | `prefill` | `decoder` | 38 | **2** | 5.3% | 36 | 0 | 0 | 0 | 3.7s |
| `seq2seq:all` | `seq2seq` | `prefill` | `all` | 38 | **27** | 71.1% | 0 | 11 | 0 | 0 | 22.6s |
| `speech:decoder` | `speech` | `prefill` | `decoder` | 22 | **4** | 18.2% | 17 | 1 | 0 | 0 | 4.2s |
| `speech:all` | `speech` | `prefill` | `all` | 22 | **11** | 50.0% | 0 | 11 | 0 | 0 | 8.9s |

> Note: `seq2seq:decoder` (`no_comp=36`, `fail=0`) and `speech:decoder` (`no_comp=17`, `fail=1`) reflect that `select_component_config(..., 'decoder')` currently targets audio seq2seq, composite audio generation, and audio codec decoders; multi-component `--component all` sweeps cover **`27/38` (71.1%)** of `seq2seq` and **`11/22` (50.0%)** of `speech`.

## Shared Fixes Applied During This Sweep (`T56`)

- **Heterogeneous `per_layer_config` decode KV cache (`causal-lm:decode`: `170 -> 176/204`, `+6`)**: updated `_resolve_kv_head_dims` to resolve `_PerLayerConfigView` per layer via `_safe_cfg_int`, unlocking `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text`, `dots3_note`, and `dots3_note_text` (`dyn=False`).
- **VLM vision package fallback & `NaViTVisionWrapper` input kwarg (`vlm:vision`: `48 -> 58/106`, `+10`; `58/97 = 59.8%` with `vision_config`)**: expanded `_ROLE_CLASS_SUFFIXES['vision']` (`VisionTransformer`, `VisionTransformerPretrainedModel`, `VisionEncoder`, `VisionBackbone`) with `modeling_*` submodule fallback in `_instantiate_from_config_package`, and auto-detected `pixel_values` vs `hidden_states` on `NaViTVisionWrapper`.

## Remaining Failure Clusters (`count >= 2`)

### `causal-lm:decode` (`176/204` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 4 | `AttributeError: '<X>' object has no attribute '<X>'` | `blt`, `dbrx`, `gemma4_unified_assistant`, `xlstm` |
| 2 | `TypeError: unsupported operand type(s) for +: '<X>' and '<X>'` | `qwen4_exp`, `qwen4_exp_text` |
| 2 | ``ValueError: `get_mask_sizes` can only be called on Attention layers, and the current Cache seem to only contain LinearAtte`` | `bamba`, `granitemoehybrid` |

### `vlm:vision` (`58/106` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 9 | `ValueError: Config '<X>' has no vision_config.` | `chameleon`, `emu3`, `evolla`, `gemma4`, `gemma4_unified`, `mistral4`, `t5gemma2`, `udop` (+1) |
| 8 | `AttributeError: '<X>' object has no attribute '<X>'` | `glm46v`, `glm4v`, `glm4v_moe`, `glmga`, `llava_onevision1_5`, `minicpm_ocr`, `minicpmv4_6`, `minicpmv4_7` |
| 3 | `ImportError: TimmWrapperModel requires the timm library but it was not found in your environment. You can install it with p` | `fast_vlm`, `gemma3n`, `perception_lm` |
| 3 | `PendingUnbackedSymbolNotFound: Pending unbacked symbols {u4} not in returned outputs FakeTensor(..., size=(u1,), dtype=torch.int64) ((1,), 0)` | `muse_glimmer`, `muse_spark`, `ovis2_5` |
| 2 | `RuntimeError: a and b must have same reduction dim, but got [1134, 378] X [588, 1152].` | `molmo2`, `molmo3` |
| 2 | `TypeError: Inkling2VisionModel.forward() missing 1 required positional argument: '<X>'` | `inkling2`, `inkling2_loop` |
| 2 | `ValueError: Unrecognized configuration class <class '<X>'> for this kind of AutoModel: AutoModelForImageClassification.` | `idefics`, `pp_chart2table` |
| 2 | `ValueError: You have to specify flattened_patches` | `kosmos-2.5`, `pix2struct` |

### `seq2seq:decoder` (`2/38` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 36 | `ValueError: Config '<X>' has no decoder component.` | `audioflamingo3`, `bart`, `bigbird_pegasus`, `blenderbot`, `blenderbot-small`, `encoder-decoder`, `fsmt`, `glmasr` (+28) |

### `seq2seq:all` (`27/38` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 2 | `AttributeError: '<X>' object has no attribute '<X>'` | `audioflamingo3`, `musicflamingo` |
| 2 | `RuntimeError: _apply(): Couldn't swap Linear.weight` | `nllb-moe`, `switch_transformers` |

### `speech:decoder` (`4/22` PASS)

| Count | Pattern | Sample `model_type`s |
| ---: | --- | --- |
| 17 | `ValueError: Config '<X>' has no decoder component.` | `canary`, `cohere_asr`, `dia`, `fun_asr_nano`, `granite_speech`, `granite_speech_plus`, `kyutai_speech_to_text`, `moonshine` (+9) |

### `speech:all` (`11/22` PASS)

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
