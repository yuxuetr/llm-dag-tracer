# Built-In `transformers` Architecture Sweep (`causal-lm`)

- Mode / Component / Granularity: `prefill` / `auto` / `aten` (`fold_layers=True`, `seq_len=8`)
- Versions: `transformers 5.26.0`, `torch 2.15.0`
- Total unique `model_type`s: **204** (`142.7s`)
- `PASS`: **192** (`94.1%`, `export_non_strict=192`, `draft_export=0`, `dynamic_dims=2`)
- `NEED_CONFIG_FIELD`: **5**
- `UNSUPPORTED_OP`: **7**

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

## Top Base Operators (`aten` granularity, across 192 PASS archs)

| Operator | Archs Using | Total Nodes |
| --- | ---: | ---: |
| `aten.add.Tensor` | 192 | 14408 |
| `aten.linear.default` | 192 | 9024 |
| `aten.embedding.default` | 192 | 263 |
| `aten.unsqueeze.default` | 190 | 12378 |
| `aten.transpose.int` | 190 | 6595 |
| `aten.view.default` | 187 | 5264 |
| `aten.arange.default` | 186 | 1141 |
| `aten.contiguous.default` | 184 | 1322 |
| `aten.expand.default` | 184 | 967 |
| `aten.to.dtype_layout` | 181 | 719 |
| `aten.__and__.Tensor` | 181 | 560 |
| `aten.to.device` | 181 | 391 |
| `aten.reshape.default` | 179 | 3897 |
| `aten.index.Tensor` | 179 | 805 |
| `aten.mul.Tensor` | 178 | 20983 |
| `aten.new_ones.default` | 171 | 252 |
| `aten.to.dtype` | 164 | 18989 |
| `aten.slice.Tensor` | 161 | 8496 |
| `aten.le.Tensor` | 159 | 199 |
| `aten.scaled_dot_product_attention.default` | 156 | 817 |
| `aten.cat.default` | 146 | 2370 |
| `aten.pow.Tensor_Scalar` | 142 | 5780 |
| `aten.neg.default` | 135 | 1370 |
| `aten.mean.dim` | 132 | 4534 |
| `aten.cos.default` | 131 | 162 |
| `aten.sin.default` | 131 | 162 |
| `aten.rsqrt.default` | 127 | 2901 |
| `aten.silu.default` | 114 | 1166 |
| `aten.sub.Tensor` | 83 | 884 |
| `aten.chunk.default` | 80 | 484 |
| `aten.repeat_interleave.self_int` | 77 | 464 |
| `aten.squeeze.dim` | 75 | 1116 |
| `aten.sum.dim_IntList` | 73 | 1912 |
| `aten.dropout.default` | 72 | 799 |
| `aten.bmm.default` | 66 | 610 |
| `aten.topk.default` | 64 | 553 |
| `aten.layer_norm.default` | 64 | 463 |
| `aten.sigmoid.default` | 58 | 733 |
| `aten.gelu.default` | 55 | 556 |
| `aten.softmax.int` | 55 | 329 |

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
| `xmod` | `XmodForCausalLM` | `UNSUPPORTED_OP` | `ValueError: Input language unknown. Please call `XmodPreTrainedModel.set_default_language()`` |
