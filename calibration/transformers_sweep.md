# Built-In `transformers` Multi-Family Architecture Sweep

- Mode / Component / Granularity: `prefill` / `auto` / `aten` (`fold_layers=True`, `seq_len=8`)
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total sweep wall time: `242.3s`

## Family Summary

| Family | Total | PASS | Pass Rate | `non_strict` | `draft` | `dyn` | `NEED_CONFIG_FIELD` | `UNSUPPORTED_OP` | Unique Ops | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal-lm` | 204 | **192** | 94.1% | 192 | 0 | 2 | 5 | 7 | 164 | 142.7s |
| `vlm` | 106 | **92** | 86.8% | 92 | 0 | 0 | 5 | 9 | 135 | 57.5s |
| `seq2seq` | 38 | **34** | 89.5% | 34 | 0 | 0 | 0 | 4 | 105 | 15.7s |
| `speech` | 22 | **17** | 77.3% | 17 | 0 | 0 | 0 | 5 | 68 | 3.1s |
| `masked-lm` | 51 | **48** | 94.1% | 48 | 0 | 1 | 1 | 2 | 106 | 9.3s |
| `vision` | 42 | **39** | 92.9% | 39 | 0 | 0 | 1 | 2 | 96 | 13.9s |

- Deduplicated across all 6 families: **367/403 (91.1%)** unique `model_type`s pass in at least one family.

## Top Base Operators Across All Families (`aten` granularity)

| Operator | Unique Archs | Total Nodes |
| --- | ---: | ---: |
| `aten.add.Tensor` | 363 | 20480 |
| `aten.linear.default` | 356 | 13509 |
| `aten.transpose.int` | 347 | 9883 |
| `aten.view.default` | 347 | 8304 |
| `aten.unsqueeze.default` | 340 | 16950 |
| `aten.contiguous.default` | 339 | 2160 |
| `aten.expand.default` | 332 | 1638 |
| `aten.mul.Tensor` | 329 | 27734 |
| `aten.reshape.default` | 328 | 5430 |
| `aten.embedding.default` | 326 | 461 |
| `aten.arange.default` | 325 | 1963 |
| `aten.to.dtype_layout` | 305 | 1119 |
| `aten.to.device` | 303 | 645 |
| `aten.index.Tensor` | 302 | 1141 |
| `aten.__and__.Tensor` | 301 | 934 |
| `aten.to.dtype` | 298 | 26023 |
| `aten.new_ones.default` | 288 | 436 |
| `aten.slice.Tensor` | 286 | 11393 |
| `aten.scaled_dot_product_attention.default` | 279 | 1113 |
| `aten.cat.default` | 262 | 3410 |
| `aten.le.Tensor` | 243 | 295 |
| `aten.pow.Tensor_Scalar` | 241 | 6942 |
| `aten.mean.dim` | 236 | 6008 |
| `aten.neg.default` | 224 | 1797 |
| `aten.cos.default` | 223 | 265 |
| `aten.sin.default` | 223 | 265 |
| `aten.rsqrt.default` | 218 | 4223 |
| `aten.silu.default` | 197 | 1564 |
| `aten.dropout.default` | 147 | 2183 |
| `aten.layer_norm.default` | 137 | 1292 |
| `aten.sub.Tensor` | 134 | 1093 |
| `aten.gelu.default` | 114 | 976 |
| `aten.chunk.default` | 104 | 577 |
| `aten.repeat_interleave.self_int` | 102 | 553 |
| `aten.squeeze.dim` | 99 | 1468 |
| `aten.softmax.int` | 99 | 768 |
| `aten.ge.Scalar` | 98 | 318 |
| `aten.sum.dim_IntList` | 97 | 2685 |
| `aten.matmul.default` | 94 | 3226 |
| `aten.div.Tensor` | 90 | 1714 |

## Per-Family Remaining Failure Clusters

### `causal-lm` (192/204 PASS, 12 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 2 | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: '<X>' and '<X>'` | `qwen4_exp`, `qwen4_exp_text` |
| 2 | `UNSUPPORTED_OP` | `KeyError: '<X>'` | `cohere_compass_text`, `gemma4_unified_assistant` |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: '<X>' object is not subscriptable` | `lfm2_moe` |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: topk(): argument '<X>' must be int, not NoneType` | `deepseek_v2` |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for //: '<X>' and '<X>'` | `nemotron` |
| 1 | `UNSUPPORTED_OP` | `AssertionError: If you want to use `ReformerModelWithLMHead` make sure that `is_decoder=True`.` | `reformer` |
| 1 | `UNSUPPORTED_OP` | `AttributeError: '<X>' object has no attribute '<X>'` | `dbrx` |
| 1 | `UNSUPPORTED_OP` | `StrictDataclassClassValidationError: Class validation error for validator '<X>':` | `gemma4_assistant` |
| 1 | `UNSUPPORTED_OP` | `TypeError: empty() takes 1 positional argument but 3 were given` | `dots1` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Input language unknown. Please call `XmodPreTrainedModel.set_default_language()`` | `xmod` |

### `vlm` (92/106 PASS, 14 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 3 | `UNSUPPORTED_OP` | `ValueError: Split sizes add up to 32 but got the tensor's size of 64` | `glm46v`, `glm4v`, `glmga` |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: '<X>' object is not subscriptable` | `deepseek_ocr2` |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: empty(): argument '<X>' (position 1) must be tuple of ints, but found element of type NoneType at pos 0` | `diffusion_gemma` |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: object of type '<X>' has no len()` | `hunyuan_vl` |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: '<X>' and '<X>'` | `qwen4_exp` |
| 1 | `NEED_CONFIG_FIELD` | `ValueError: Bbox is required for horizontal relative position bias` | `udop` |
| 1 | `UNSUPPORTED_OP` | `AttributeError: '<X>' object has no attribute '<X>'` | `chameleon` |
| 1 | `UNSUPPORTED_OP` | `KeyError: '<X>'` | `cohere_compass` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Attempting to broadcast a dimension of length 74 at -1! Mismatching argument at index 1 had torch.Size([1, 1, 8, 74]); b` | `qwen3_omni_moe_thinker` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Could not find a `sliding_window` argument in the config, or it is not set` | `step3p7` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Exactly 1 of pixel_values, image_encoder_embeddings or perceiver_embeddings has to be not-None.` | `idefics` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Split sizes add up to 32 but got the tensor's size of 11` | `glm4v_moe` |

### `seq2seq` (34/38 PASS, 4 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 2 | `UNSUPPORTED_OP` | `RuntimeError: _apply(): Couldn't swap Linear.weight` | `nllb-moe`, `switch_transformers` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Cannot cast tensor(False) to number` | `led` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Could not find VoxtralRealtimeTextModel neither in <module '<X>' from '<X>'> nor in <module '<X>' from '<X>'>!` | `voxtral_realtime` |

### `speech` (17/22 PASS, 5 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 1 | `UNSUPPORTED_OP` | `AttributeError: '<X>' object has no attribute '<X>'` | `moonshine_streaming` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Attempting to broadcast a dimension of length 33 at -1! Mismatching argument at index 1 had torch.Size([33]); but expect` | `kyutai_speech_to_text` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Given normalized_shape=[768], expected input with shape [768], but got input of size torch.Size([1, 16000])` | `speecht5` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Could not find VoxtralRealtimeTextModel neither in <module '<X>' from '<X>'> nor in <module '<X>' from '<X>'>!` | `voxtral_realtime` |
| 1 | `UNSUPPORTED_OP` | `ValueError: You have to specify either decoder_input_ids or decoder_inputs_embeds` | `pop2piano` |

### `masked-lm` (48/51 PASS, 3 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: empty(): argument '<X>' (position 1) must be tuple of ints, but found element of type NoneType at pos 0` | `esm` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Cannot cast tensor(False) to number` | `longformer` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Input language unknown. Please call `XmodPreTrainedModel.set_default_language()`` | `xmod` |

### `vision` (39/42 PASS, 3 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: PerceiverModel.forward() missing 1 required positional argument: '<X>'` | `perceiver` |
| 1 | `UNSUPPORTED_OP` | `ImportError: DinatModel requires the natten library but it was not found in your environment. You can install it by referring to:` | `dinat` |
| 1 | `UNSUPPORTED_OP` | `ImportError: TimmWrapperModel requires the timm library but it was not found in your environment. You can install it with pip:` | `timm_wrapper` |

