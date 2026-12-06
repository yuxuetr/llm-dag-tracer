# Built-In `transformers` Multi-Family Architecture Sweep

- Mode / Component / Granularity: `prefill` / `auto` / `aten` (`fold_layers=True`, `seq_len=8`)
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total sweep wall time: `233.4s`

## Family Summary

| Family | Total | PASS | Pass Rate | `non_strict` | `draft` | `dyn` | `NEED_CONFIG_FIELD` | `UNSUPPORTED_OP` | Unique Ops | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal-lm` | 204 | **190** | 93.1% | 190 | 0 | 2 | 5 | 9 | 164 | 132.5s |
| `vlm` | 106 | **92** | 86.8% | 92 | 0 | 0 | 5 | 9 | 135 | 57.8s |
| `seq2seq` | 38 | **34** | 89.5% | 34 | 0 | 0 | 0 | 4 | 105 | 17.4s |
| `speech` | 22 | **17** | 77.3% | 17 | 0 | 0 | 0 | 5 | 68 | 3.2s |
| `masked-lm` | 51 | **48** | 94.1% | 48 | 0 | 1 | 1 | 2 | 106 | 8.9s |
| `vision` | 42 | **39** | 92.9% | 39 | 0 | 0 | 1 | 2 | 96 | 13.5s |

- Deduplicated across all 6 families: **365/403 (90.6%)** unique `model_type`s pass in at least one family.

## Top Base Operators Across All Families (`aten` granularity)

| Operator | Unique Archs | Total Nodes |
| --- | ---: | ---: |
| `aten.add.Tensor` | 361 | 18643 |
| `aten.linear.default` | 354 | 13267 |
| `aten.transpose.int` | 346 | 8635 |
| `aten.view.default` | 346 | 8204 |
| `aten.unsqueeze.default` | 339 | 13983 |
| `aten.contiguous.default` | 338 | 2076 |
| `aten.expand.default` | 331 | 1637 |
| `aten.mul.Tensor` | 327 | 25287 |
| `aten.reshape.default` | 327 | 5262 |
| `aten.arange.default` | 324 | 1958 |
| `aten.embedding.default` | 324 | 459 |
| `aten.to.dtype_layout` | 304 | 1117 |
| `aten.to.device` | 302 | 644 |
| `aten.index.Tensor` | 301 | 1140 |
| `aten.__and__.Tensor` | 300 | 932 |
| `aten.to.dtype` | 296 | 23429 |
| `aten.new_ones.default` | 287 | 435 |
| `aten.slice.Tensor` | 285 | 11366 |
| `aten.scaled_dot_product_attention.default` | 278 | 1105 |
| `aten.cat.default` | 261 | 3344 |
| `aten.le.Tensor` | 242 | 294 |
| `aten.pow.Tensor_Scalar` | 240 | 6839 |
| `aten.mean.dim` | 235 | 5905 |
| `aten.cos.default` | 223 | 265 |
| `aten.sin.default` | 223 | 265 |
| `aten.neg.default` | 222 | 1729 |
| `aten.rsqrt.default` | 217 | 4120 |
| `aten.silu.default` | 196 | 1336 |
| `aten.dropout.default` | 147 | 2183 |
| `aten.layer_norm.default` | 136 | 1296 |
| `aten.sub.Tensor` | 133 | 1027 |
| `aten.gelu.default` | 113 | 968 |
| `aten.chunk.default` | 103 | 501 |
| `aten.repeat_interleave.self_int` | 102 | 563 |
| `aten.softmax.int` | 99 | 768 |
| `aten.squeeze.dim` | 98 | 1316 |
| `aten.ge.Scalar` | 98 | 318 |
| `aten.sum.dim_IntList` | 97 | 2685 |
| `aten.matmul.default` | 93 | 1858 |
| `aten.div.Tensor` | 89 | 1698 |

## Per-Family Remaining Failure Clusters

### `causal-lm` (190/204 PASS, 14 failed)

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
| 1 | `UNSUPPORTED_OP` | `ValueError: There is an issue with your definition of `tie_weights_keys` for ^layers.1.shared_transf:^layers.(?!1\.)\d+.shared_trans` | `zamba` |
| 1 | `UNSUPPORTED_OP` | `ZeroDivisionError: division by zero` | `rwkv` |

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

