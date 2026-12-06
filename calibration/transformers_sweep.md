# Built-In `transformers` Multi-Family Architecture Sweep

- Mode / Component / Granularity: `prefill` / `auto` / `aten` (`fold_layers=True`, `seq_len=8`)
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total sweep wall time: `216.7s`

## Family Summary

| Family | Total | PASS | Pass Rate | `non_strict` | `draft` | `dyn` | `NEED_CONFIG_FIELD` | `UNSUPPORTED_OP` | Unique Ops | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal-lm` | 204 | **190** | 93.1% | 190 | 0 | 2 | 5 | 9 | 166 | 117.1s |
| `vlm` | 106 | **88** | 83.0% | 88 | 0 | 0 | 5 | 13 | 135 | 42.5s |
| `seq2seq` | 38 | **28** | 73.7% | 28 | 0 | 0 | 0 | 10 | 96 | 28.4s |
| `speech` | 22 | **16** | 72.7% | 16 | 0 | 0 | 0 | 6 | 66 | 6.9s |
| `masked-lm` | 51 | **48** | 94.1% | 48 | 0 | 1 | 1 | 2 | 104 | 8.3s |
| `vision` | 42 | **38** | 90.5% | 38 | 0 | 0 | 1 | 3 | 80 | 13.3s |

- Deduplicated across all 6 families: **354/403 (87.8%)** unique `model_type`s pass in at least one family.

## Top Base Operators Across All Families (`aten` granularity)

| Operator | Unique Archs | Total Nodes |
| --- | ---: | ---: |
| `aten.add.Tensor` | 350 | 15162 |
| `aten.linear.default` | 342 | 10673 |
| `aten.view.default` | 334 | 6271 |
| `aten.transpose.int` | 334 | 6042 |
| `aten.unsqueeze.default` | 328 | 13317 |
| `aten.contiguous.default` | 327 | 1763 |
| `aten.expand.default` | 321 | 1013 |
| `aten.mul.Tensor` | 318 | 19802 |
| `aten.reshape.default` | 317 | 4128 |
| `aten.embedding.default` | 316 | 470 |
| `aten.arange.default` | 313 | 1900 |
| `aten.to.device` | 296 | 634 |
| `aten.__and__.Tensor` | 294 | 897 |
| `aten.to.dtype_layout` | 293 | 1072 |
| `aten.index.Tensor` | 289 | 802 |
| `aten.to.dtype` | 286 | 16268 |
| `aten.new_ones.default` | 281 | 426 |
| `aten.slice.Tensor` | 279 | 9198 |
| `aten.scaled_dot_product_attention.default` | 270 | 989 |
| `aten.cat.default` | 256 | 2222 |
| `aten.le.Tensor` | 242 | 294 |
| `aten.pow.Tensor_Scalar` | 237 | 5882 |
| `aten.mean.dim` | 231 | 4268 |
| `aten.cos.default` | 220 | 261 |
| `aten.sin.default` | 220 | 261 |
| `aten.neg.default` | 218 | 1632 |
| `aten.rsqrt.default` | 214 | 2484 |
| `aten.silu.default` | 196 | 1304 |
| `aten.dropout.default` | 137 | 1683 |
| `aten.sub.Tensor` | 127 | 1280 |
| `aten.layer_norm.default` | 117 | 1335 |
| `aten.gelu.default` | 104 | 865 |
| `aten.softmax.int` | 92 | 357 |
| `aten.ge.Scalar` | 91 | 202 |
| `aten.chunk.default` | 89 | 351 |
| `aten.repeat_interleave.self_int` | 87 | 393 |
| `aten.zeros.default` | 86 | 290 |
| `aten.sum.dim_IntList` | 85 | 2049 |
| `aten.matmul.default` | 84 | 1720 |
| `aten.squeeze.dim` | 81 | 1055 |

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

### `vlm` (88/106 PASS, 18 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 3 | `UNSUPPORTED_OP` | `ValueError: Split sizes add up to 32 but got the tensor's size of 64` | `glm46v`, `glm4v`, `glmga` |
| 2 | `UNSUPPORTED_OP` | `ValueError: Unrecognized configuration class <class '<X>'> for this kind of AutoModel: AutoModel.` | `kosmos-2`, `kosmos-2.5` |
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
| 1 | `UNSUPPORTED_OP` | `ValueError: You have to specify pixel_values` | `vision-encoder-decoder` |
| 1 | `UNSUPPORTED_OP` | `ValueError: You must specify exactly one of input_ids or inputs_embeds` | `t5gemma2` |

### `seq2seq` (28/38 PASS, 10 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 3 | `UNSUPPORTED_OP` | `ValueError: You must specify exactly one of input_ids or inputs_embeds` | `encoder-decoder`, `t5gemma`, `t5gemma2` |
| 2 | `UNSUPPORTED_OP` | `RuntimeError: Cannot cast tensor(False) to number` | `fsmt`, `led` |
| 2 | `UNSUPPORTED_OP` | `RuntimeError: _apply(): Couldn't swap Linear.weight` | `nllb-moe`, `switch_transformers` |
| 2 | `UNSUPPORTED_OP` | `ValueError: You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time` | `m2m_100`, `pegasus_x` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Could not find VoxtralRealtimeTextModel neither in <module '<X>' from '<X>'> nor in <module '<X>' from '<X>'>!` | `voxtral_realtime` |

### `speech` (16/22 PASS, 6 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 1 | `UNSUPPORTED_OP` | `AttributeError: '<X>' object has no attribute '<X>'` | `moonshine_streaming` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Attempting to broadcast a dimension of length 33 at -1! Mismatching argument at index 1 had torch.Size([33]); but expect` | `kyutai_speech_to_text` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Given normalized_shape=[768], expected input with shape [768], but got input of size torch.Size([1, 16000])` | `speecht5` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Could not find VoxtralRealtimeTextModel neither in <module '<X>' from '<X>'> nor in <module '<X>' from '<X>'>!` | `voxtral_realtime` |
| 1 | `UNSUPPORTED_OP` | `ValueError: You have to specify either decoder_input_ids or decoder_inputs_embeds` | `pop2piano` |
| 1 | `UNSUPPORTED_OP` | `ValueError: You have to specify either input_values or input_features` | `speech-encoder-decoder` |

### `masked-lm` (48/51 PASS, 3 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: empty(): argument '<X>' (position 1) must be tuple of ints, but found element of type NoneType at pos 0` | `esm` |
| 1 | `UNSUPPORTED_OP` | `RuntimeError: Cannot cast tensor(False) to number` | `longformer` |
| 1 | `UNSUPPORTED_OP` | `ValueError: Input language unknown. Please call `XmodPreTrainedModel.set_default_language()`` | `xmod` |

### `vision` (38/42 PASS, 4 failed)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 1 | `NEED_CONFIG_FIELD` | `TypeError: PerceiverModel.forward() missing 1 required positional argument: '<X>'` | `perceiver` |
| 1 | `UNSUPPORTED_OP` | `ImportError: DinatModel requires the natten library but it was not found in your environment. You can install it by referring to:` | `dinat` |
| 1 | `UNSUPPORTED_OP` | `ImportError: TimmWrapperModel requires the timm library but it was not found in your environment. You can install it with pip:` | `timm_wrapper` |
| 1 | `UNSUPPORTED_OP` | `TypeError: Siglip2VisionModel.forward() missing 2 required positional arguments: '<X>' and '<X>'` | `siglip2` |

