# Built-In `transformers` Architecture Sweep (`causal-lm`)

- Mode / Component / Granularity: `prefill` / `auto` / `aten` (`fold_layers=True`, `seq_len=8`)
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total unique `model_type`s: **204** (`117.1s`)
- `PASS`: **190** (`93.1%`, `export_non_strict=190`, `draft_export=0`, `dynamic_dims=2`)
- `NEED_CONFIG_FIELD`: **5**
- `UNSUPPORTED_OP`: **9**

## Failure Clusters (count desc)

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

## Top Base Operators (`aten` granularity, across 190 PASS archs)

| Operator | Archs Using | Total Nodes |
| --- | ---: | ---: |
| `aten.add.Tensor` | 190 | 11373 |
| `aten.linear.default` | 190 | 7391 |
| `aten.embedding.default` | 190 | 261 |
| `aten.unsqueeze.default` | 189 | 10015 |
| `aten.transpose.int` | 189 | 3994 |
| `aten.view.default` | 186 | 3995 |
| `aten.arange.default` | 185 | 1079 |
| `aten.contiguous.default` | 183 | 1194 |
| `aten.expand.default` | 183 | 676 |
| `aten.to.dtype_layout` | 180 | 709 |
| `aten.__and__.Tensor` | 180 | 546 |
| `aten.to.device` | 180 | 389 |
| `aten.reshape.default` | 178 | 3095 |
| `aten.mul.Tensor` | 176 | 16138 |
| `aten.index.Tensor` | 174 | 580 |
| `aten.new_ones.default` | 170 | 251 |
| `aten.to.dtype` | 162 | 14089 |
| `aten.slice.Tensor` | 160 | 7089 |
| `aten.le.Tensor` | 158 | 198 |
| `aten.scaled_dot_product_attention.default` | 155 | 697 |
| `aten.cat.default` | 145 | 1662 |
| `aten.pow.Tensor_Scalar` | 141 | 5165 |
| `aten.mean.dim` | 131 | 3589 |
| `aten.neg.default` | 131 | 1335 |
| `aten.cos.default` | 131 | 161 |
| `aten.sin.default` | 131 | 161 |
| `aten.rsqrt.default` | 126 | 1956 |
| `aten.silu.default` | 113 | 795 |
| `aten.sub.Tensor` | 80 | 1097 |
| `aten.dropout.default` | 72 | 631 |
| `aten.chunk.default` | 69 | 295 |
| `aten.repeat_interleave.self_int` | 66 | 348 |
| `aten.sum.dim_IntList` | 63 | 1552 |
| `aten.squeeze.dim` | 62 | 995 |
| `aten.layer_norm.default` | 57 | 421 |
| `aten.gelu.default` | 54 | 542 |
| `aten.bmm.default` | 54 | 385 |
| `aten.zeros.default` | 54 | 246 |
| `aten.softmax.int` | 54 | 159 |
| `aten.topk.default` | 52 | 382 |

## Failed Architectures

| `model_type` | `class_name` | Status | Error |
| --- | --- | --- | --- |
| `cohere_compass_text` | `CohereCompassForCausalLM` | `UNSUPPORTED_OP` | `KeyError: 'full_attention'` |
| `dbrx` | `DbrxForCausalLM` | `UNSUPPORTED_OP` | `AttributeError: 'DbrxAttentionConfig' object has no attribute 'rope_theta'` |
| `deepseek_v2` | `DeepseekV2ForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: topk(): argument 'k' must be int, not NoneType` |
| `dots1` | `Dots1ForCausalLM` | `UNSUPPORTED_OP` | `TypeError: empty() takes 1 positional argument but 3 were given` |
| `gemma4_assistant` | `Gemma4AssistantForCausalLM` | `UNSUPPORTED_OP` | `StrictDataclassClassValidationError: Class validation error for validator 'validate_architecture':` |
| `gemma4_unified_assistant` | `Gemma4UnifiedAssistantForCausalLM` | `UNSUPPORTED_OP` | `KeyError: 'sliding_attention'` |
| `lfm2_moe` | `Lfm2MoeForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: 'NoneType' object is not subscriptable` |
| `nemotron` | `NemotronForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for //: 'int' and 'NoneType'` |
| `qwen4_exp` | `Qwen4ExpForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: 'NoneType' and 'NoneType'` |
| `qwen4_exp_text` | `Qwen4ExpForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: 'NoneType' and 'NoneType'` |
| `reformer` | `ReformerModelWithLMHead` | `UNSUPPORTED_OP` | `AssertionError: If you want to use `ReformerModelWithLMHead` make sure that `is_decoder=True`.` |
| `rwkv` | `RwkvForCausalLM` | `UNSUPPORTED_OP` | `ZeroDivisionError: division by zero` |
| `xmod` | `XmodForCausalLM` | `UNSUPPORTED_OP` | `ValueError: Input language unknown. Please call `XmodPreTrainedModel.set_default_language()`` |
| `zamba` | `ZambaForCausalLM` | `UNSUPPORTED_OP` | `ValueError: There is an issue with your definition of `tie_weights_keys` for ^layers.1.shared_transf:^layers.(?!1\.)\d+.shared_transf. We found ['layers` |
