# Built-In `transformers` Architecture Sweep (`causal-lm`)

- Mode / Granularity: `prefill` / `aten` (`fold_layers=True`, `seq_len=8`)
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total unique `model_type`s: **204** (`116.7s`)
- `PASS`: **185** (`export_non_strict=185`, `draft_export=0`, `dynamic_dims=2`)
- `NEED_CONFIG_FIELD`: **8**
- `UNSUPPORTED_OP`: **11**

## Failure Clusters (count desc)

| Count | Status | Pattern | Sample `model_type`s |
| ---: | --- | --- | --- |
| 3 | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for ** or pow(): '<X>' and '<X>'` | `hunyuan_v1_dense`, `hunyuan_v1_moe`, `ministral` |
| 2 | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: '<X>' and '<X>'` | `qwen4_exp`, `qwen4_exp_text` |
| 2 | `UNSUPPORTED_OP` | `KeyError: '<X>'` | `cohere_compass_text`, `gemma4_unified_assistant` |
| 2 | `UNSUPPORTED_OP` | `ValueError: Unrecognized configuration class <class '<X>'> for this kind of AutoModel: AutoModel.` | `emu3`, `mllama` |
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

## Top Base Operators (`aten` granularity, across 185 PASS archs)

| Operator | Archs Using | Total Nodes |
| --- | ---: | ---: |
| `aten.add.Tensor` | 185 | 11333 |
| `aten.unsqueeze.default` | 185 | 9927 |
| `aten.linear.default` | 185 | 7355 |
| `aten.embedding.default` | 185 | 252 |
| `aten.transpose.int` | 184 | 3986 |
| `aten.view.default` | 181 | 3981 |
| `aten.arange.default` | 180 | 1052 |
| `aten.expand.default` | 179 | 671 |
| `aten.contiguous.default` | 178 | 1194 |
| `aten.__and__.Tensor` | 178 | 538 |
| `aten.to.device` | 177 | 380 |
| `aten.to.dtype_layout` | 176 | 700 |
| `aten.mul.Tensor` | 173 | 16087 |
| `aten.reshape.default` | 173 | 3077 |
| `aten.index.Tensor` | 172 | 579 |
| `aten.new_ones.default` | 168 | 247 |
| `aten.to.dtype` | 159 | 14047 |
| `aten.slice.Tensor` | 156 | 7070 |
| `aten.le.Tensor` | 152 | 191 |
| `aten.scaled_dot_product_attention.default` | 148 | 690 |
| `aten.cat.default` | 139 | 1646 |
| `aten.pow.Tensor_Scalar` | 138 | 5156 |
| `aten.mean.dim` | 128 | 3580 |
| `aten.neg.default` | 126 | 1325 |
| `aten.cos.default` | 126 | 156 |
| `aten.sin.default` | 126 | 156 |
| `aten.rsqrt.default` | 123 | 1947 |
| `aten.silu.default` | 108 | 789 |
| `aten.sub.Tensor` | 82 | 1099 |
| `aten.dropout.default` | 71 | 641 |
| `aten.chunk.default` | 68 | 294 |
| `aten.repeat_interleave.self_int` | 65 | 347 |
| `aten.sum.dim_IntList` | 62 | 1550 |
| `aten.squeeze.dim` | 61 | 993 |
| `aten.zeros.default` | 56 | 248 |
| `aten.layer_norm.default` | 55 | 415 |
| `aten.softmax.int` | 55 | 162 |
| `aten.bmm.default` | 53 | 383 |
| `aten.gelu.default` | 52 | 538 |
| `aten.sigmoid.default` | 51 | 487 |

## Failed Architectures

| `model_type` | `class_name` | Status | Error |
| --- | --- | --- | --- |
| `cohere_compass_text` | `CohereCompassForCausalLM` | `UNSUPPORTED_OP` | `KeyError: 'full_attention'` |
| `dbrx` | `DbrxForCausalLM` | `UNSUPPORTED_OP` | `AttributeError: 'DbrxAttentionConfig' object has no attribute 'rope_theta'` |
| `deepseek_v2` | `DeepseekV2ForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: topk(): argument 'k' must be int, not NoneType` |
| `dots1` | `Dots1ForCausalLM` | `UNSUPPORTED_OP` | `TypeError: empty() takes 1 positional argument but 3 were given` |
| `emu3` | `Emu3ForCausalLM` | `UNSUPPORTED_OP` | `ValueError: Unrecognized configuration class <class 'transformers.models.emu3.configuration_emu3.Emu3TextConfig'> for this kind of AutoModel: AutoModel.` |
| `gemma4_assistant` | `Gemma4AssistantForCausalLM` | `UNSUPPORTED_OP` | `StrictDataclassClassValidationError: Class validation error for validator 'validate_architecture':` |
| `gemma4_unified_assistant` | `Gemma4UnifiedAssistantForCausalLM` | `UNSUPPORTED_OP` | `KeyError: 'sliding_attention'` |
| `hunyuan_v1_dense` | `HunYuanDenseV1ForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for ** or pow(): 'NoneType' and 'float'` |
| `hunyuan_v1_moe` | `HunYuanMoEV1ForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for ** or pow(): 'NoneType' and 'float'` |
| `lfm2_moe` | `Lfm2MoeForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: 'NoneType' object is not subscriptable` |
| `ministral` | `MinistralForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for ** or pow(): 'NoneType' and 'float'` |
| `mllama` | `MllamaForCausalLM` | `UNSUPPORTED_OP` | `ValueError: Unrecognized configuration class <class 'transformers.models.mllama.configuration_mllama.MllamaTextConfig'> for this kind of AutoModel: Auto` |
| `nemotron` | `NemotronForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for //: 'int' and 'NoneType'` |
| `qwen4_exp` | `Qwen4ExpForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: 'NoneType' and 'NoneType'` |
| `qwen4_exp_text` | `Qwen4ExpForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: 'NoneType' and 'NoneType'` |
| `reformer` | `ReformerModelWithLMHead` | `UNSUPPORTED_OP` | `AssertionError: If you want to use `ReformerModelWithLMHead` make sure that `is_decoder=True`.` |
| `rwkv` | `RwkvForCausalLM` | `UNSUPPORTED_OP` | `ZeroDivisionError: division by zero` |
| `xmod` | `XmodForCausalLM` | `UNSUPPORTED_OP` | `ValueError: Input language unknown. Please call `XmodPreTrainedModel.set_default_language()`` |
| `zamba` | `ZambaForCausalLM` | `UNSUPPORTED_OP` | `ValueError: There is an issue with your definition of `tie_weights_keys` for ^layers.1.shared_transf:^layers.(?!1\.)\d+.shared_transf. We found ['layers` |
