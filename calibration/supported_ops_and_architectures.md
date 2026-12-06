# `llm-dag-tracer` 基础算子与架构全量清单

- **扫描配置**：`mode=prefill` / `component=auto` / `granularity=aten` / `fold_layers=True` / `seq_len=8`
- **依赖版本**：`transformers 5.26.0`、`torch 2.15.0`（总耗时 `233.4s`）
- **内置 `transformers` 6 家族汇总**：去重 **`365 / 403` (90.6%)** 唯一 `model_type` 通过（其中 `2` 个在部分家族通过、另一家族未通过：`perceiver`、`reformer`），**`38`** 个在所有所属家族均未通过；原始 `(family, model_type)` 条目 `420 PASS + 43 FAIL = 463`，`0` 次 `draft_export`。
- **实测唯一基础算子**：**`196`** 个 ATen / PyTorch 高阶算子（不含 `diffusers` 3D VAE / 音频 Codec 动态导出的 `conv3d`、`conv_transpose1d..3d`）。
- **数据来源**：`scripts/sweep_transformers.py --all-families --granularity aten --mode prefill`、[transformers_sweep.md](transformers_sweep.md)、[causal_lm_sweep.md](causal_lm_sweep.md)、[multimode_sweep.md](multimode_sweep.md)、[tracer.py](../src/llm_dag_tracer/tracer.py)、[meta_loader.py](../src/llm_dag_tracer/meta_loader.py)、[diffusers_loader.py](../src/llm_dag_tracer/diffusers_loader.py)、[lerobot_loader.py](../src/llm_dag_tracer/lerobot_loader.py)

## 1. 家族总览

| 家族 | 总数 | PASS | 通过率 | `non_strict` | `draft` | `dyn` | `NEED_CONFIG_FIELD` | `UNSUPPORTED_OP` | 唯一算子 | 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `causal-lm` | 204 | **190** | 93.1% | 190 | 0 | 2 | 5 | 9 | 164 | 132.5s |
| `vlm` | 106 | **92** | 86.8% | 92 | 0 | 0 | 5 | 9 | 135 | 57.8s |
| `seq2seq` | 38 | **34** | 89.5% | 34 | 0 | 0 | 0 | 4 | 105 | 17.4s |
| `speech` | 22 | **17** | 77.3% | 17 | 0 | 0 | 0 | 5 | 68 | 3.2s |
| `masked-lm` | 51 | **48** | 94.1% | 48 | 0 | 1 | 1 | 2 | 106 | 8.9s |
| `vision` | 42 | **39** | 92.9% | 39 | 0 | 0 | 1 | 2 | 96 | 13.5s |

## 2. 显式算子规则与非 `transformers` 模态架构

- **叶子模块折叠（`--granularity module`，[tracer.py](../src/llm_dag_tracer/tracer.py)）**：`nn.Linear`、`nn.Embedding`、`nn.Conv1d`（含 `ParametrizedConv1d`）、`nn.Conv2d`、`nn.Conv3d`、`nn.ConvTranspose1d`（含 `ParametrizedConvTranspose1d`）、`nn.ConvTranspose2d`、`nn.ConvTranspose3d`。
- **透传消除与高阶子图内联（[tracer.py](../src/llm_dag_tracer/tracer.py)）**：`aten.detach.default`、`aten.alias.default`、`aten.lift_fresh_copy.default`、`aten.clone.default`；递归展开 `torch.ops.higher_order.wrap_with_set_grad_enabled` 纯推理子图。
- **解析 FLOPs（`2 * MACs`，[tracer.py](../src/llm_dag_tracer/tracer.py)）**：`nn.Linear` / `aten.linear.*`、`aten.addmm.*`、`aten.baddbmm.*`、`aten.mm.*`、`aten.bmm.*`、`aten.matmul.*`、`aten.einsum.*`（双操作数收缩）、`scaled_dot_product_attention` / `scaled_dot_product_flash_attention`、`Conv1d..3d` / `aten.convolution.*`、`ConvTranspose1d..3d`。
- **神经音频 Codec（[meta_loader.py](../src/llm_dag_tracer/meta_loader.py)）**：`dac`、`encodec`、`mimi`（含 `mimi_encoder`、`mimi_decoder`）、`xcodec`、`xcodec2`。
- **`diffusers` 显式支持类（[diffusers_loader.py](../src/llm_dag_tracer/diffusers_loader.py)）**：`UNet2DConditionModel`、`ControlNetModel`、`SD3Transformer2DModel`、`FluxTransformer2DModel`、`Flux2Transformer2DModel`、`SanaTransformer2DModel`、`PixArtTransformer2DModel`（含旧别名 `Transformer2DModel`）、`QwenImageTransformer2DModel`、`WanTransformer3DModel`、`CogVideoXTransformer3DModel`、`HunyuanVideoTransformer3DModel`、`LTXVideoTransformer3DModel`、`StableAudioDiTModel`、`StableAudioProjectionModel`；2D VAE（`Autoencoder*`、`ConsistencyDecoderVAE`、`AsymmetricAutoencoderKL`、`TinyAutoencoderKL`）；3D 视频 VAE（`AutoencoderKLWan`、`AutoencoderKLCogVideoX`、`AutoencoderKLHunyuanVideo`、`AutoencoderKLLTXVideo`、`AutoencoderKLMochi`、`AutoencoderKLAllegro`、`AutoencoderKLCosmos`）；1D 音频 VAE（`AutoencoderOobleck`）；内嵌 `transformers` 文本编码器。
- **`lerobot` 策略（[lerobot_loader.py#L38-L45](../src/llm_dag_tracer/lerobot_loader.py#L38-L45)）**：`act`、`diffusion`、`vqbet`、`smolvla`、`pi0`、`pi05`。
- **扩展路径**：`auto_map` 自定义 `modeling_*.py`（`--trust-remote-code`）、自定义 VLA 零代码内联子配置回退（`OpenVLA` / `SpatialVLA`）、PEFT/LoRA/DoRA 适配器挂载。

## 3. 全量通过的 `model_type` 名单（共 365 个，去重）

> 说明：若同一 `model_type` 在多个家族中均通过，默认展示其按 `causal-lm → vlm → seq2seq → speech → masked-lm → vision` 顺序的首个通过条目指标，并在「通过家族」列列出全部通过家族。带 `*` 标记的 `perceiver`、`reformer` 在另一家族失败（详见第 4 节附表）。

| # | `model_type` | 代表类名 | 通过家族 | 组件 | 层折叠 (`traced/orig`) | ATen 节点 | 全量参数 | 全量 FLOPs | 动态维 |
| ---: | --- | --- | --- | --- | :---: | ---: | ---: | ---: | :---: |
| 1 | `afmoe` | `AfmoeForCausalLM` | `causal-lm` | `text` | Y (3/32) | 408 | 19.23B | 52.31G | N |
| 2 | `albert` | `AlbertForMaskedLM` | `masked-lm` | `text` | N (12/12) | 410 | 206.4M | 38.75G | N |
| 3 | `apertus` | `ApertusForCausalLM` | `causal-lm` | `text` | Y (1/32) | 133 | 6.98B | 103.11G | N |
| 4 | `apertus1p5` | `Apertus1p5ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 133 | 8.09B | 112.00G | N |
| 5 | `apertus1p5_text` | `Apertus1p5TextForCausalLM` | `causal-lm` | `text` | Y (1/32) | 133 | 8.09B | 112.00G | N |
| 6 | `arcee` | `ArceeForCausalLM` | `causal-lm` | `text` | Y (1/32) | 104 | 4.02B | 63.07G | N |
| 7 | `aria` | `AriaForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 133 | 18.52B | 139.59G | N |
| 8 | `aria_text` | `AriaTextForCausalLM` | `causal-lm` | `text` | Y (1/32) | 133 | 18.52B | 139.59G | N |
| 9 | `audioflamingo3` | `AudioFlamingo3ForConditionalGeneration` | `seq2seq` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 10 | `axk1` | `AXK1ForCausalLM` | `causal-lm` | `text` | Y (2/61) | 281 | 518.98B | 505.82G | N |
| 11 | `axk2` | `AXK2ForCausalLM` | `causal-lm` | `text` | Y (2/48) | 465 | 20.31B | 35.83G | N |
| 12 | `aya_vision` | `AyaVisionForConditionalGeneration` | `vlm` | `text` | Y (2/40) | 180 | 34.98B | 559.77G | N |
| 13 | `bailing_hybrid` | `BailingHybridForCausalLM` | `causal-lm` | `text` | Y (3/42) | 1990 | 124.41B | 92.24G | N |
| 14 | `bamba` | `BambaForCausalLM` | `causal-lm` | `text` | Y (1/32) | 204 | 9.99B | 392.54G | N |
| 15 | `bart` | `BartForCausalLM` | `causal-lm`, `seq2seq`, `masked-lm` | `text` | N (12/12) | 359 | 254.1M | 3.24G | N |
| 16 | `beam` | `BeamForCausalLM` | `causal-lm` | `text` | Y (3/52) | 473 | 501.27B | 362.52G | N |
| 17 | `beit` | `BeitForImageClassification` | `vision` | `vision` | Y (1/12) | 55 | 85.7M | 35.13G | N |
| 18 | `bert` | `BertLMHeadModel` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 66 | 109.5M | 1.75G | N |
| 19 | `bert-generation` | `BertGenerationDecoder` | `causal-lm` | `text` | Y (1/24) | 58 | 354.5M | 5.66G | N |
| 20 | `big_bird` | `BigBirdForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 101 | 128.1M | 1.99G | N |
| 21 | `bigbird_pegasus` | `BigBirdPegasusForCausalLM` | `causal-lm`, `seq2seq` | `text` | N (16/16) | 669 | 469.6M | 4.80G | N |
| 22 | `biogpt` | `BioGptForCausalLM` | `causal-lm` | `text` | Y (1/24) | 63 | 346.8M | 5.53G | N |
| 23 | `bit` | `BitForImageClassification` | `vision` | `vision` | N | 329 | 23.5M | 8.17G | N |
| 24 | `bitnet` | `BitNetForCausalLM` | `causal-lm` | `text` | Y (1/30) | 122 | 2.74B | 38.62G | N |
| 25 | `blenderbot` | `BlenderbotForCausalLM` | `causal-lm`, `seq2seq` | `text` | N (2/2) | 656 | 2.54B | 30.54G | N |
| 26 | `blenderbot-small` | `BlenderbotSmallForCausalLM` | `causal-lm`, `seq2seq` | `text` | N (8/8) | 255 | 59.6M | 815.5M | N |
| 27 | `blip` | `BlipForConditionalGeneration` | `vlm` | `text` | Y (1/12) | 69 | 137.9M | 1.75G | N |
| 28 | `blip-2` | `Blip2ForConditionalGeneration` | `vlm` | `text` | Y (1/12) | 66 | 125.2M | 1.98G | N |
| 29 | `bloom` | `BloomForCausalLM` | `causal-lm` | `text` | Y (1/2) | 86 | 16.2M | 258.5M | N |
| 30 | `blt` | `BltForCausalLM` | `causal-lm` | `text` | N | 3433 | 4.63B | 3.98G | Y |
| 31 | `camembert` | `CamembertForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 74 | 109.5M | 1.75G | N |
| 32 | `canary` | `CanaryForConditionalGeneration` | `speech` | `audio` | Y (1/32) | 82 | 811.0M | 673.80G | N |
| 33 | `clip` | `CLIPForImageClassification` | `vision` | `vision` | Y (1/12) | 35 | 87.5M | 8.82G | N |
| 34 | `codegen` | `CodeGenForCausalLM` | `causal-lm` | `text` | Y (1/28) | 98 | 6.05B | 93.53G | N |
| 35 | `cohere` | `CohereForCausalLM` | `causal-lm` | `text` | Y (1/40) | 112 | 34.98B | 559.77G | N |
| 36 | `cohere2` | `Cohere2ForCausalLM` | `causal-lm` | `text` | Y (2/40) | 180 | 34.98B | 559.77G | N |
| 37 | `cohere2_moe` | `Cohere2MoeForCausalLM` | `causal-lm` | `text` | Y (2/40) | 224 | 190.00B | 914.15G | N |
| 38 | `cohere2_vision` | `Cohere2VisionForConditionalGeneration` | `vlm` | `text` | Y (2/40) | 180 | 34.98B | 559.77G | N |
| 39 | `cohere_asr` | `CohereAsrForConditionalGeneration` | `speech` | `audio` | Y (1/48) | 82 | 1.90B | 1.55T | N |
| 40 | `convbert` | `ConvBertForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 94 | 106.3M | 1.69G | N |
| 41 | `convnext` | `ConvNextForImageClassification` | `vision` | `vision` | N (4/4) | 180 | 27.8M | 8.91G | N |
| 42 | `convnextv2` | `ConvNextV2ForImageClassification` | `vision` | `vision` | N (4/4) | 306 | 27.9M | 8.91G | N |
| 43 | `cosmos3_edge` | `Cosmos3EdgeForConditionalGeneration` | `vlm` | `text` | Y (1/28) | 124 | 1.68B | 22.56G | N |
| 44 | `cosmos3_omni` | `Cosmos3OmniForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 143 | 11.43B | 172.91G | N |
| 45 | `cpmant` | `CpmAntForCausalLM` | `causal-lm` | `text` | Y (1/48) | 145 | 9.52B | 744.15G | N |
| 46 | `ctrl` | `CTRLLMHeadModel` | `causal-lm` | `text` | Y (1/48) | 63 | 1.64B | 26.20G | N |
| 47 | `cvt` | `CvtForImageClassification` | `vision` | `vision` | N | 608 | 19.6M | 9.13G | N |
| 48 | `cwm` | `CwmForCausalLM` | `causal-lm` | `text` | Y (2/64) | 193 | 32.58B | 508.78G | N |
| 49 | `data2vec-text` | `Data2VecTextForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 74 | 109.5M | 1.75G | N |
| 50 | `data2vec-vision` | `Data2VecVisionForImageClassification` | `vision` | `vision` | Y (1/12) | 32 | 85.7M | 35.13G | N |
| 51 | `deberta` | `DebertaForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 94 | 124.7M | 1.99G | N |
| 52 | `deberta-v2` | `DebertaV2ForMaskedLM` | `masked-lm` | `text` | Y (1/24) | 64 | 880.0M | 14.07G | N |
| 53 | `deepseek_v3` | `DeepseekV3ForCausalLM` | `causal-lm` | `text` | Y (2/61) | 273 | 671.03B | 586.31G | N |
| 54 | `deepseek_v32` | `DeepseekV32ForCausalLM` | `causal-lm` | `text` | Y (2/61) | 442 | 671.88B | 600.00G | N |
| 55 | `deepseek_v4` | `DeepseekV4ForCausalLM` | `causal-lm` | `text` | Y (3/43) | 2005 | 284.33B | 212.71G | N |
| 56 | `deepseek_vl` | `DeepseekVLForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 57 | `deepseek_vl_hybrid` | `DeepseekVLHybridForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 58 | `deit` | `DeiTForImageClassification` | `vision` | `vision` | Y (1/12) | 56 | 86.4M | 35.31G | N |
| 59 | `dia` | `DiaForConditionalGeneration` | `speech` | `text` | N | 697 | 251.9M | 4.03G | N |
| 60 | `diffllama` | `DiffLlamaForCausalLM` | `causal-lm` | `text` | Y (1/16) | 128 | 1.20B | 18.25G | N |
| 61 | `dinov2` | `Dinov2ForImageClassification` | `vision` | `vision` | Y (1/12) | 54 | 85.7M | 46.32G | N |
| 62 | `dinov2_with_registers` | `Dinov2WithRegistersForImageClassification` | `vision` | `vision` | Y (1/12) | 58 | 85.8M | 35.86G | N |
| 63 | `distilbert` | `DistilBertForMaskedLM` | `masked-lm` | `text` | Y (1/6) | 60 | 67.0M | 1.07G | N |
| 64 | `doge` | `DogeForCausalLM` | `causal-lm` | `text` | Y (1/32) | 138 | 403.1M | 5.92G | N |
| 65 | `donut-swin` | `DonutSwinForImageClassification` | `vision` | `vision` | N (4/4) | 819 | 27.5M | 8.98G | N |
| 66 | `dory` | `DoryForCausalLM` | `causal-lm` | `text` | Y (2/36) | 586 | 3.98B | 111.14G | N |
| 67 | `dots3_note` | `Dots3NoteForCausalLM` | `causal-lm`, `vlm` | `text` | N (46/46) | 8311 | 279.55B | 247.79G | N |
| 68 | `dots3_note_text` | `Dots3NoteForCausalLM` | `causal-lm` | `text` | N (46/46) | 8311 | 279.55B | 247.79G | N |
| 69 | `efficientnet` | `EfficientNetForImageClassification` | `vision` | `vision` | N (64/64) | 867 | 63.8M | 71.03G | N |
| 70 | `electra` | `ElectraForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 67 | 13.5M | 215.3M | N |
| 71 | `emu3` | `Emu3ForCausalLM` | `causal-lm`, `vlm` | `text` | Y (1/32) | 107 | 8.49B | 123.80G | N |
| 72 | `encoder-decoder` | `EncoderDecoderModel` | `seq2seq` | `text` | Y (1/12) | 66 | 109.5M | 1.75G | N |
| 73 | `ergo` | `ErgoForCausalLM` | `causal-lm` | `text` | Y (3/64) | 421 | 1105.55B | 876.27G | N |
| 74 | `ernie` | `ErnieForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 67 | 109.5M | 1.75G | N |
| 75 | `ernie4_5` | `Ernie4_5ForCausalLM` | `causal-lm` | `text` | Y (1/18) | 115 | 360.7M | 5.78G | N |
| 76 | `ernie4_5_moe` | `Ernie4_5_MoeForCausalLM` | `causal-lm` | `text` | Y (2/28) | 218 | 21.83B | 53.65G | N |
| 77 | `ernie4_5_vl_moe` | `Ernie4_5_VLMoeForConditionalGeneration` | `vlm` | `text` | Y (2/28) | 228 | 28.62B | 49.41G | N |
| 78 | `esmc` | `EsmcForMaskedLM` | `masked-lm` | `text` | Y (1/80) | 97 | 6.35B | 101.66G | N |
| 79 | `eurobert` | `EuroBertForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 104 | 310.3M | 3.39G | N |
| 80 | `evolla` | `EvollaForProteinText2Text` | `vlm` | `text` | N (32/32) | 1970 | 9.87B | 111.70G | N |
| 81 | `exaone` | `LlamaForCausalLM` | `causal-lm` | `text` | Y (1/32) | 105 | 7.82B | 118.41G | N |
| 82 | `exaone4` | `Exaone4ForCausalLM` | `causal-lm` | `text` | Y (2/32) | 209 | 9.43B | 144.18G | N |
| 83 | `exaone4_5` | `Exaone4_5_ForConditionalGeneration` | `vlm` | `text` | Y (2/32) | 209 | 9.43B | 144.18G | N |
| 84 | `exaone_moe` | `ExaoneMoeForCausalLM` | `causal-lm` | `text` | Y (3/32) | 375 | 28.55B | 100.63G | N |
| 85 | `falcon` | `FalconForCausalLM` | `causal-lm` | `text` | Y (1/32) | 83 | 6.92B | 110.78G | N |
| 86 | `falcon_h1` | `FalconH1ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 236 | 8.51B | 278.27G | N |
| 87 | `falcon_mamba` | `FalconMambaForCausalLM` | `causal-lm` | `text` | Y (1/32) | 181 | 159.3M | 2.55G | N |
| 88 | `fast_vlm` | `FastVlmForConditionalGeneration` | `vlm` | `text` | Y (1/28) | 105 | 7.62B | 113.15G | N |
| 89 | `flaubert` | `FlaubertWithLMHeadModel` | `masked-lm` | `text` | Y (1/12) | 61 | 667.1M | 9.67G | N |
| 90 | `flex_olmo` | `FlexOlmoForCausalLM` | `causal-lm` | `text` | Y (1/32) | 144 | 33.27B | 387.27G | N |
| 91 | `flint` | `FlintForCausalLM` | `causal-lm` | `text` | Y (3/49) | 385 | 39.79B | 40.30G | N |
| 92 | `florence2` | `Florence2ForConditionalGeneration` | `vlm` | `text` | N (12/12) | 359 | 254.1M | 3.24G | N |
| 93 | `fnet` | `FNetForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 42 | 83.5M | 1.32G | N |
| 94 | `focalnet` | `FocalNetForImageClassification` | `vision` | `vision` | N | 495 | 27.7M | 8.81G | N |
| 95 | `fsmt` | `FSMTForConditionalGeneration` | `seq2seq` | `text` | N (12/12) | 448 | 195.2M | 2.42G | N |
| 96 | `fun_asr_nano` | `FunAsrNanoForConditionalGeneration` | `speech` | `text` | Y (1/28) | 121 | 596.0M | 9.55G | N |
| 97 | `funnel` | `FunnelForMaskedLM` | `masked-lm` | `text` | N (12/12) | 1010 | 131.0M | 1.60G | N |
| 98 | `fuyu` | `FuyuForCausalLM` | `causal-lm`, `vlm` | `text` | Y (1/36) | 91 | 9.40B | 133.18G | N |
| 99 | `gemma` | `GemmaForCausalLM` | `causal-lm` | `text` | Y (1/28) | 113 | 8.54B | 136.63G | N |
| 100 | `gemma2` | `Gemma2ForCausalLM` | `causal-lm` | `text` | Y (2/26) | 282 | 2.61B | 41.84G | N |
| 101 | `gemma3` | `Gemma3ForConditionalGeneration` | `causal-lm`, `vlm` | `text` | Y (2/26) | 296 | 2.63B | 42.07G | N |
| 102 | `gemma3_text` | `Gemma3ForCausalLM` | `causal-lm` | `text` | Y (2/26) | 296 | 2.63B | 42.07G | N |
| 103 | `gemma3n` | `Gemma3nForConditionalGeneration` | `causal-lm`, `vlm` | `text` | N (35/35) | 6303 | 6.84B | 71.81G | N |
| 104 | `gemma3n_text` | `Gemma3nForCausalLM` | `causal-lm` | `text` | N (35/35) | 6303 | 6.84B | 71.81G | N |
| 105 | `gemma4` | `Gemma4ForConditionalGeneration` | `causal-lm`, `vlm` | `text` | N (30/30) | 3627 | 5.08B | 49.04G | N |
| 106 | `gemma4_text` | `Gemma4ForCausalLM` | `causal-lm` | `text` | N (30/30) | 3627 | 5.08B | 49.04G | N |
| 107 | `gemma4_unified` | `Gemma4UnifiedForConditionalGeneration` | `causal-lm`, `vlm` | `text` | N (30/30) | 3159 | 3.01B | 48.19G | N |
| 108 | `gemma4_unified_text` | `Gemma4UnifiedForCausalLM` | `causal-lm` | `text` | N (30/30) | 3159 | 3.01B | 48.19G | N |
| 109 | `git` | `GitForCausalLM` | `causal-lm`, `vlm` | `text` | Y (1/6) | 80 | 176.6M | 1.06G | N |
| 110 | `glm` | `GlmForCausalLM` | `causal-lm` | `text` | Y (1/40) | 117 | 9.40B | 140.50G | N |
| 111 | `glm4` | `Glm4ForCausalLM` | `causal-lm` | `text` | Y (1/40) | 133 | 9.40B | 140.50G | N |
| 112 | `glm4_moe` | `Glm4MoeForCausalLM` | `causal-lm` | `text` | Y (2/46) | 219 | 103.48B | 150.96G | N |
| 113 | `glm4_moe_lite` | `Glm4MoeLiteForCausalLM` | `causal-lm` | `text` | Y (2/47) | 273 | 29.94B | 57.33G | N |
| 114 | `glm5_next` | `Glm5NextForConditionalGeneration` | `vlm` | `text` | Y (3/45) | 3000 | 312.69B | 278.41G | N |
| 115 | `glm_moe_dsa` | `GlmMoeDsaForCausalLM` | `causal-lm` | `text` | Y (2/78) | 454 | 743.91B | 653.68G | N |
| 116 | `glm_ocr` | `GlmOcrForConditionalGeneration` | `vlm` | `text` | Y (1/16) | 139 | 312.5M | 4.03G | N |
| 117 | `glmasr` | `GlmAsrForConditionalGeneration` | `seq2seq` | `text` | Y (1/28) | 105 | 1.59B | 23.57G | N |
| 118 | `got_ocr2` | `GotOcr2ForConditionalGeneration` | `causal-lm`, `vlm` | `text` | Y (1/24) | 105 | 463.9M | 7.43G | N |
| 119 | `gpt-sw3` | `GPT2LMHeadModel` | `causal-lm` | `text` | Y (1/12) | 78 | 124.4M | 1.98G | N |
| 120 | `gpt2` | `GPT2LMHeadModel` | `causal-lm` | `text` | Y (1/12) | 78 | 124.4M | 1.98G | N |
| 121 | `gpt_bigcode` | `GPTBigCodeForCausalLM` | `causal-lm` | `text` | Y (1/12) | 58 | 111.4M | 1.77G | N |
| 122 | `gpt_neo` | `GPTNeoForCausalLM` | `causal-lm` | `text` | Y (1/24) | 81 | 1.32B | 20.99G | N |
| 123 | `gpt_neox` | `GPTNeoXForCausalLM` | `causal-lm` | `text` | Y (1/44) | 86 | 20.55B | 323.93G | N |
| 124 | `gpt_neox_japanese` | `GPTNeoXJapaneseForCausalLM` | `causal-lm` | `text` | Y (1/32) | 100 | 2.60B | 41.60G | N |
| 125 | `gpt_oss` | `GptOssForCausalLM` | `causal-lm` | `text` | Y (2/36) | 298 | 116.83B | 82.14G | N |
| 126 | `gptj` | `GPTJForCausalLM` | `causal-lm` | `text` | Y (1/28) | 97 | 6.05B | 93.53G | N |
| 127 | `granite` | `GraniteForCausalLM` | `causal-lm` | `text` | Y (1/32) | 109 | 6.74B | 105.75G | N |
| 128 | `granite4_vision` | `Granite4VisionForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 107 | 6.61B | 103.65G | N |
| 129 | `granite_docling` | `GraniteDoclingForConditionalGeneration` | `vlm` | `text` | Y (1/28) | 107 | 386.6M | 4.00G | N |
| 130 | `granite_speech` | `GraniteSpeechForConditionalGeneration` | `seq2seq`, `speech` | `text` | Y (1/32) | 109 | 6.74B | 105.75G | N |
| 131 | `granite_speech_plus` | `GraniteSpeechPlusForConditionalGeneration` | `seq2seq`, `speech` | `text` | Y (1/32) | 109 | 6.74B | 105.75G | N |
| 132 | `granite_swa` | `GraniteSWAForCausalLM` | `causal-lm` | `text` | Y (2/24) | 243 | 2.14B | 34.33G | N |
| 133 | `granitemoe` | `GraniteMoeForCausalLM` | `causal-lm` | `text` | Y (1/32) | 132 | 37.04B | 175.02G | N |
| 134 | `granitemoe_swa` | `GraniteMoeSWAForCausalLM` | `causal-lm` | `text` | Y (2/32) | 277 | 37.04B | 175.02G | N |
| 135 | `granitemoehybrid` | `GraniteMoeHybridForCausalLM` | `causal-lm` | `text` | Y (1/32) | 227 | 38.60B | 441.03G | N |
| 136 | `granitemoeshared` | `GraniteMoeSharedForCausalLM` | `causal-lm` | `text` | Y (1/32) | 132 | 37.04B | 175.02G | N |
| 137 | `gte` | `GteForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 93 | 306.2M | 4.90G | N |
| 138 | `helium` | `HeliumForCausalLM` | `causal-lm` | `text` | Y (1/24) | 114 | 2.17B | 32.81G | N |
| 139 | `hgnet_v2` | `HGNetV2ForImageClassification` | `vision` | `vision` | N | 225 | 13.6M | 5.46G | N |
| 140 | `hiera` | `HieraForImageClassification` | `vision` | `vision` | N | 490 | 50.8M | 18.75G | N |
| 141 | `hrm_text` | `HrmTextForCausalLM` | `causal-lm` | `text` | N (128/128) | 7287 | 1.45B | 66.60G | N |
| 142 | `hunyuan_v1_dense` | `HunYuanDenseV1ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 121 | 8.86B | 122.72G | N |
| 143 | `hunyuan_v1_moe` | `HunYuanMoEV1ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 153 | 13.19B | 191.98G | N |
| 144 | `hy_v3` | `HYV3ForCausalLM` | `causal-lm` | `text` | Y (2/80) | 230 | 295.03B | 323.05G | N |
| 145 | `hy_v4` | `HYV4ForCausalLM` | `causal-lm` | `text` | Y (3/34) | 890 | 58.28B | 77.50G | N |
| 146 | `hy_v4_vl` | `HYV4VLForConditionalGeneration` | `vlm` | `text` | Y (3/78) | 909 | 769.16B | 761.48G | N |
| 147 | `hyperclovax` | `HyperCLOVAXForCausalLM` | `causal-lm` | `text` | Y (1/32) | 125 | 6.74B | 105.75G | N |
| 148 | `hyperclovax_vision_v2` | `HyperCLOVAXVisionV2ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 125 | 6.74B | 105.75G | N |
| 149 | `ibert` | `IBertForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 103 | 109.5M | 1.75G | N |
| 150 | `idefics2` | `Idefics2ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 112 | 7.24B | 113.80G | N |
| 151 | `idefics3` | `Idefics3ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 152 | `ijepa` | `IJepaForImageClassification` | `vision` | `vision` | Y (1/12) | 50 | 85.8M | 34.94G | N |
| 153 | `imagegpt` | `ImageGPTForImageClassification` | `vision` | `text` | Y (1/24) | 99 | 76.4M | 1.21G | N |
| 154 | `inkling2` | `Inkling2ForConditionalGeneration` | `vlm` | `text` | Y (2/48) | 693 | 593.72B | 287.95G | N |
| 155 | `inkling2_loop` | `Inkling2LoopForConditionalGeneration` | `vlm` | `text` | N (24/24) | 16729 | 26.07B | 78.51G | N |
| 156 | `inkling2_loop_text` | `Inkling2LoopForCausalLM` | `causal-lm` | `text` | N (24/24) | 16729 | 26.07B | 78.51G | N |
| 157 | `inkling2_text` | `Inkling2ForCausalLM` | `causal-lm` | `text` | Y (2/48) | 693 | 593.72B | 287.95G | N |
| 158 | `inkling_mm_model` | `InklingForConditionalGeneration` | `vlm` | `text` | Y (2/66) | 468 | 975.34B | 637.97G | N |
| 159 | `inkling_text` | `InklingForCausalLM` | `causal-lm` | `text` | Y (2/66) | 468 | 975.34B | 637.97G | N |
| 160 | `instructblip` | `InstructBlipForConditionalGeneration` | `vlm` | `text` | Y (1/12) | 66 | 125.2M | 1.98G | N |
| 161 | `instructblipvideo` | `InstructBlipVideoForConditionalGeneration` | `vlm` | `text` | Y (1/12) | 66 | 125.2M | 1.98G | N |
| 162 | `internlm3` | `LlamaForCausalLM` | `causal-lm` | `text` | Y (1/48) | 105 | 8.80B | 132.49G | N |
| 163 | `internvl` | `InternVLForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 164 | `iquestcoder` | `LlamaForCausalLM` | `causal-lm` | `text` | Y (1/80) | 105 | 39.79B | 630.51G | N |
| 165 | `jais2` | `Jais2ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 83 | 8.09B | 121.44G | N |
| 166 | `jamba` | `JambaForCausalLM` | `causal-lm` | `text` | N (32/32) | 5697 | 51.57B | 189.46G | N |
| 167 | `janus` | `JanusForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 168 | `jetmoe` | `JetMoeForCausalLM` | `causal-lm` | `text` | Y (1/12) | 227 | 4.29B | 2.68G | Y |
| 169 | `jina_embeddings_v3` | `JinaEmbeddingsV3ForMaskedLM` | `masked-lm` | `text` | Y (1/24) | 90 | 559.6M | 8.95G | N |
| 170 | `kimi_k25` | `Kimi_K25ForConditionalGeneration` | `vlm` | `text` | Y (2/61) | 273 | 671.03B | 586.31G | N |
| 171 | `kimi_linear` | `KimiLinearForCausalLM` | `causal-lm` | `text` | Y (3/27) | 1961 | 49.13B | 56.23G | N |
| 172 | `kolibri1` | `Kolibri1ForCausalLM` | `causal-lm` | `text` | Y (2/50) | 305 | 78.10B | 55.39G | N |
| 173 | `kolibri1_1` | `Kolibri1_1ForCausalLM` | `causal-lm` | `text` | N (50/50) | 6360 | 75.11B | 55.11G | N |
| 174 | `kosmos-2` | `Kosmos2ForConditionalGeneration` | `vlm` | `text` | Y (1/24) | 67 | 1.34B | 21.47G | N |
| 175 | `kosmos-2.5` | `Kosmos2_5ForConditionalGeneration` | `vlm` | `text` | Y (1/24) | 78 | 846.9M | 13.55G | N |
| 176 | `laguna` | `LagunaForCausalLM` | `causal-lm` | `text` | Y (2/40) | 255 | 33.19B | 41.00G | N |
| 177 | `lara_mini` | `LaraMiniForCausalLM` | `causal-lm` | `text` | Y (3/34) | 1182 | 7.28B | 13.00G | N |
| 178 | `layoutlm` | `LayoutLMForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 68 | 113.3M | 1.75G | N |
| 179 | `levit` | `LevitForImageClassification` | `vision` | `vision` | N | 506 | 8.4M | 809.1M | N |
| 180 | `lfm2` | `Lfm2ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 122 | 2.71B | 43.31G | N |
| 181 | `lfm2_vl` | `Lfm2VlForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 122 | 2.71B | 43.31G | N |
| 182 | `lfm3` | `Lfm3ForCausalLM` | `causal-lm` | `text` | Y (3/24) | 332 | 1.73B | 27.67G | N |
| 183 | `lfm3_vl` | `Lfm3VlForConditionalGeneration` | `vlm` | `text` | Y (3/24) | 332 | 1.73B | 27.67G | N |
| 184 | `lighton_ocr` | `LightOnOcrForConditionalGeneration` | `vlm` | `text` | Y (1/28) | 121 | 751.6M | 9.55G | N |
| 185 | `llama` | `LlamaForCausalLM` | `causal-lm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 186 | `llama4` | `Llama4ForCausalLM` | `causal-lm`, `vlm` | `text` | Y (2/48) | 257 | 107.77B | 1.71T | N |
| 187 | `llama4_text` | `Llama4ForCausalLM` | `causal-lm` | `text` | Y (2/48) | 257 | 107.77B | 1.71T | N |
| 188 | `llava` | `LlavaForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 189 | `llava_next` | `LlavaNextForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 190 | `llava_next_video` | `LlavaNextVideoForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 191 | `llava_onevision` | `LlavaOnevisionForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 192 | `llava_onevision1_5` | `LlavaOnevision15ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 121 | 12.05B | 182.86G | N |
| 193 | `longcat_flash` | `LongcatFlashForCausalLM` | `causal-lm` | `text` | Y (1/28) | 279 | 560.66B | 502.17G | N |
| 194 | `longt5` | `LongT5ForConditionalGeneration` | `seq2seq` | `text_encoder` | Y (2/6) | 151 | 35.3M | 302.8M | N |
| 195 | `luke` | `LukeForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 83 | 314.4M | 1.99G | N |
| 196 | `m2m_100` | `M2M100ForConditionalGeneration` | `seq2seq` | `text` | N (12/12) | 345 | 282.3M | 2.42G | N |
| 197 | `mamba` | `MambaForCausalLM` | `causal-lm` | `text` | Y (1/32) | 163 | 159.3M | 2.55G | N |
| 198 | `mamba2` | `Mamba2ForCausalLM` | `causal-lm` | `text` | Y (1/64) | 154 | 7.29B | 389.83G | N |
| 199 | `marian` | `MarianForCausalLM` | `causal-lm`, `seq2seq` | `text` | N (12/12) | 355 | 262.1M | 3.37G | N |
| 200 | `mbart` | `MBartForCausalLM` | `causal-lm`, `seq2seq`, `masked-lm` | `text` | N (12/12) | 360 | 254.1M | 3.24G | N |
| 201 | `megatron-bert` | `MegatronBertForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/24) | 71 | 333.7M | 5.33G | N |
| 202 | `mellum` | `MellumForCausalLM` | `causal-lm` | `text` | Y (1/28) | 146 | 12.15B | 35.43G | N |
| 203 | `metaclip_2` | `MetaClip2ForImageClassification` | `vision` | `vision` | Y (1/12) | 35 | 87.5M | 8.82G | N |
| 204 | `mimo_v2_flash` | `MiMoV2FlashForCausalLM` | `causal-lm` | `text` | Y (3/48) | 413 | 308.78B | 237.26G | N |
| 205 | `minicpm3` | `MiniCPM3ForCausalLM` | `causal-lm` | `text` | Y (1/62) | 137 | 4.07B | 65.23G | N |
| 206 | `minicpm5_moe` | `MiniCPM5MoeForCausalLM` | `causal-lm` | `text` | Y (2/28) | 215 | 15.00B | 40.10G | N |
| 207 | `minicpm_ocr` | `MiniCPMOcrForConditionalGeneration` | `vlm` | `text` | Y (2/32) | 1032 | 8.95B | 135.85G | N |
| 208 | `minicpmv4_6` | `MiniCPMV4_6ForConditionalGeneration` | `vlm` | `text` | Y (2/32) | 1032 | 8.95B | 135.85G | N |
| 209 | `minicpmv4_7` | `MiniCPMV4_7ForConditionalGeneration` | `vlm` | `text` | Y (2/32) | 1032 | 8.95B | 135.85G | N |
| 210 | `minimax` | `MiniMaxForCausalLM` | `causal-lm` | `text` | Y (2/32) | 232 | 47.37B | 215.02G | N |
| 211 | `minimax_m2` | `MiniMaxM2ForCausalLM` | `causal-lm` | `text` | Y (1/62) | 153 | 228.69B | 166.74G | N |
| 212 | `minimax_m3_vl` | `MiniMaxM3SparseForConditionalGeneration` | `vlm` | `text` | Y (1/60) | 180 | 447.19B | 395.02G | N |
| 213 | `minimax_m3_vl_text` | `MiniMaxM3VLForCausalLM` | `causal-lm` | `text` | Y (1/60) | 180 | 447.19B | 395.02G | N |
| 214 | `ministral` | `MinistralForCausalLM` | `causal-lm` | `text` | Y (1/32) | 139 | 7.24B | 113.80G | N |
| 215 | `ministral3` | `Ministral3ForCausalLM` | `causal-lm` | `text` | Y (1/34) | 115 | 8.49B | 127.27G | N |
| 216 | `mistral` | `MistralForCausalLM` | `causal-lm` | `text` | Y (1/32) | 112 | 7.24B | 113.80G | N |
| 217 | `mistral3` | `Mistral3ForConditionalGeneration` | `vlm` | `text` | Y (1/40) | 105 | 23.57B | 366.46G | N |
| 218 | `mistral4` | `Mistral4ForCausalLM` | `vlm` | `text` | Y (1/36) | 192 | 118.44B | 88.97G | N |
| 219 | `mistral_large4` | `MistralLarge4ForConditionalGeneration` | `vlm` | `text` | Y (3/72) | 705 | 1048.86B | 809.47G | N |
| 220 | `mixtral` | `MixtralForCausalLM` | `causal-lm` | `text` | Y (1/32) | 130 | 46.70B | 204.01G | N |
| 221 | `mllama` | `MllamaForCausalLM` | `causal-lm`, `vlm` | `text` | Y (2/40) | 106 | 9.78B | 120.11G | N |
| 222 | `mobilebert` | `MobileBertForMaskedLM` | `masked-lm` | `text` | Y (1/24) | 103 | 36.6M | 579.0M | N |
| 223 | `mobilenet_v1` | `MobileNetV1ForImageClassification` | `vision` | `vision` | N | 110 | 3.2M | 1.14G | N |
| 224 | `mobilenet_v2` | `MobileNetV2ForImageClassification` | `vision` | `vision` | N | 203 | 2.2M | 599.0M | N |
| 225 | `mobilevit` | `MobileViTForImageClassification` | `vision` | `vision` | N | 383 | 4.9M | 4.00G | N |
| 226 | `mobilevitv2` | `MobileViTV2ForImageClassification` | `vision` | `vision` | N | 257 | 4.4M | 3.62G | N |
| 227 | `modernbert` | `ModernBertForMaskedLM` | `masked-lm` | `text` | Y (3/22) | 225 | 149.7M | 2.40G | N |
| 228 | `modernbert-decoder` | `ModernBertDecoderForCausalLM` | `causal-lm` | `text` | Y (3/22) | 238 | 149.7M | 2.40G | N |
| 229 | `modernvbert` | `ModernVBertForMaskedLM` | `masked-lm` | `text` | Y (3/22) | 221 | 149.0M | 1.77G | N |
| 230 | `molmo2` | `Molmo2ForConditionalGeneration` | `vlm` | `text` | Y (1/36) | 131 | 7.57B | 111.17G | N |
| 231 | `molmo3` | `Molmo3ForConditionalGeneration` | `vlm` | `text` | Y (1/36) | 120 | 4.02B | 58.17G | N |
| 232 | `moonshine` | `MoonshineForConditionalGeneration` | `speech` | `audio` | N (6/6) | 343 | 7.7M | 735.0M | N |
| 233 | `moshi` | `MoshiForCausalLM` | `causal-lm` | `text` | Y (1/32) | 110 | 6.84B | 107.36G | N |
| 234 | `moss_transcribe_diarize` | `MossTranscribeDiarizeForConditionalGeneration` | `causal-lm`, `seq2seq` | `text` | Y (1/28) | 121 | 751.6M | 9.55G | N |
| 235 | `mpnet` | `MPNetForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 103 | 109.5M | 1.75G | N |
| 236 | `mpt` | `MptForCausalLM` | `causal-lm` | `text` | Y (1/24) | 76 | 1.31B | 20.99G | N |
| 237 | `mra` | `MraForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 45 | 124.7M | 1.99G | N |
| 238 | `mt5` | `MT5ForConditionalGeneration` | `seq2seq` | `text_encoder` | Y (2/8) | 169 | 146.9M | 302.8M | N |
| 239 | `muse_glimmer` | `MuseGlimmerForConditionalGeneration` | `vlm` | `text` | Y (2/52) | 284 | 26.51B | 402.67G | N |
| 240 | `muse_spark` | `MuseSparkForConditionalGeneration` | `vlm` | `text` | Y (2/62) | 434 | 818.34B | 684.57G | N |
| 241 | `musicflamingo` | `MusicFlamingoForConditionalGeneration` | `seq2seq` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 242 | `musicgen` | `MusicgenForCausalLM` | `causal-lm` | `decoder` | Y (1/24) | 110 | 419.6M | 6.59G | N |
| 243 | `musicgen_melody` | `MusicgenMelodyForCausalLM` | `causal-lm` | `decoder` | Y (1/24) | 73 | 318.9M | 9.96G | N |
| 244 | `mvp` | `MvpForCausalLM` | `causal-lm`, `seq2seq`, `masked-lm` | `text` | N (12/12) | 460 | 254.1M | 3.24G | N |
| 245 | `nanochat` | `NanoChatForCausalLM` | `causal-lm` | `text` | Y (1/12) | 125 | 256.6M | 3.49G | N |
| 246 | `nemo_speechlm` | `Nemotron3_5TranscribeForConditionalGeneration` | `seq2seq` | `text` | Y (3/52) | 272 | 31.58B | 67.18G | N |
| 247 | `nemotron_h` | `NemotronHForCausalLM` | `causal-lm` | `text` | N (4/4) | 287 | 1.97B | 18.21G | N |
| 248 | `nemotron_h_omni` | `NemotronH_Omni_Reasoning_V3` | `vlm` | `text` | N (4/4) | 287 | 1.97B | 18.21G | N |
| 249 | `neomme` | `NeoMMEForMaskedLM` | `masked-lm` | `text` | N (17/17) | 2305 | 262.9M | 3.54G | N |
| 250 | `nomic_bert` | `NomicBertForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 92 | 137.4M | 2.20G | N |
| 251 | `nystromformer` | `NystromformerForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 88 | 109.1M | 1.75G | N |
| 252 | `olmo` | `OlmoForCausalLM` | `causal-lm` | `text` | Y (1/32) | 90 | 6.89B | 106.95G | N |
| 253 | `olmo2` | `Olmo2ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 121 | 6.89B | 106.95G | N |
| 254 | `olmo3` | `Olmo3ForCausalLM` | `causal-lm` | `text` | Y (2/32) | 236 | 6.89B | 106.95G | N |
| 255 | `olmo_hybrid` | `OlmoHybridForCausalLM` | `causal-lm` | `text` | Y (2/32) | 985 | 7.43B | 121.80G | N |
| 256 | `olmoe` | `OlmoeForCausalLM` | `causal-lm` | `text` | Y (1/16) | 144 | 13.36B | 31.76G | N |
| 257 | `omniasr` | `OmniASRForConditionalGeneration` | `seq2seq`, `speech` | `text` | Y (1/12) | 105 | 1.32B | 20.33G | N |
| 258 | `openai-gpt` | `OpenAIGPTLMHeadModel` | `causal-lm` | `text` | Y (1/12) | 63 | 116.5M | 1.86G | N |
| 259 | `opt` | `OPTForCausalLM` | `causal-lm` | `text` | Y (1/12) | 66 | 125.2M | 1.98G | N |
| 260 | `ovis2` | `Ovis2ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 261 | `ovis2_5` | `Ovis2_5ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 121 | 12.05B | 182.86G | N |
| 262 | `paddleocr_vl` | `PaddleOCRVLForConditionalGeneration` | `vlm` | `text` | Y (1/18) | 117 | 360.7M | 4.09G | N |
| 263 | `paligemma` | `PaliGemmaForConditionalGeneration` | `vlm` | `text` | Y (1/18) | 113 | 2.51B | 40.14G | N |
| 264 | `param2moe` | `Glm4MoeForCausalLM` | `causal-lm` | `text` | Y (2/21) | 247 | 17.15B | 40.89G | N |
| 265 | `pegasus` | `PegasusForCausalLM` | `causal-lm`, `seq2seq` | `text` | N (12/12) | 356 | 254.1M | 3.24G | N |
| 266 | `pegasus_x` | `PegasusXForConditionalGeneration` | `seq2seq` | `text` | N (16/16) | 1370 | 300.0M | 282.46G | N |
| 267 | `perceiver`* | `PerceiverForMaskedLM` | `masked-lm` | `text` | N | 770 | 269.3M | 152.92G | N |
| 268 | `perception_lm` | `PerceptionLMForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 269 | `persimmon` | `PersimmonForCausalLM` | `causal-lm` | `text` | Y (1/36) | 91 | 9.40B | 133.18G | N |
| 270 | `phi` | `PhiForCausalLM` | `causal-lm` | `text` | Y (1/24) | 97 | 1.42B | 21.02G | N |
| 271 | `phi3` | `Phi3ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 112 | 3.82B | 59.58G | N |
| 272 | `phi4_multimodal` | `Phi4MultimodalForCausalLM` | `causal-lm` | `text` | Y (1/32) | 115 | 5.31B | 60.59G | N |
| 273 | `phimoe` | `PhimoeForCausalLM` | `causal-lm` | `text` | Y (1/32) | 131 | 41.87B | 104.17G | N |
| 274 | `pi0` | `PI0ForConditionalGeneration` | `vlm` | `text` | Y (1/18) | 113 | 2.51B | 40.14G | N |
| 275 | `pi05` | `PI05ForConditionalGeneration` | `vlm` | `text` | Y (1/18) | 113 | 2.51B | 40.14G | N |
| 276 | `pix2struct` | `Pix2StructForConditionalGeneration` | `vlm` | `text` | N (12/12) | 639 | 190.4M | 1.98G | N |
| 277 | `plbart` | `PLBartForCausalLM` | `causal-lm`, `seq2seq` | `text` | N (6/6) | 209 | 95.9M | 1.30G | N |
| 278 | `poolformer` | `PoolFormerForImageClassification` | `vision` | `vision` | N | 184 | 11.4M | 3.62G | N |
| 279 | `pp_chart2table` | `GotOcr2ForConditionalGeneration` | `vlm` | `text` | Y (1/24) | 105 | 463.9M | 7.43G | N |
| 280 | `pp_formulanet` | `PPFormulaNetForConditionalGeneration` | `vlm` | `text` | N (12/12) | 259 | 60.5M | 403.7M | N |
| 281 | `pp_lcnet` | `PPLCNetForImageClassification` | `vision` | `vision` | N | 99 | 1.7M | 308.8M | N |
| 282 | `prophetnet` | `ProphetNetForCausalLM` | `causal-lm`, `seq2seq` | `text` | N (12/12) | 1208 | 239.6M | 8.57G | N |
| 283 | `pvt` | `PvtForImageClassification` | `vision` | `vision` | N | 325 | 12.7M | 3.86G | N |
| 284 | `pvt_v2` | `PvtV2ForImageClassification` | `vision` | `vision` | N | 332 | 3.4M | 1.13G | N |
| 285 | `qianfan_ocr` | `QianfanOCRForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 121 | 12.05B | 182.86G | N |
| 286 | `qwen2` | `Qwen2ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 287 | `qwen2_5_omni_thinker` | `Qwen2_5OmniThinkerForConditionalGeneration` | `vlm` | `text` | Y (1/28) | 117 | 7.07B | 104.43G | N |
| 288 | `qwen2_5_vl` | `Qwen2_5_VLForConditionalGeneration` | `vlm` | `text` | Y (1/80) | 117 | 71.46B | 1.12T | N |
| 289 | `qwen2_audio` | `Qwen2AudioForConditionalGeneration` | `seq2seq` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 290 | `qwen2_moe` | `Qwen2MoeForCausalLM` | `causal-lm` | `text` | Y (1/24) | 171 | 14.32B | 38.06G | N |
| 291 | `qwen2_vl` | `Qwen2VLForConditionalGeneration` | `vlm` | `text` | Y (1/80) | 117 | 71.46B | 1.12T | N |
| 292 | `qwen3` | `Qwen3ForCausalLM` | `causal-lm` | `text` | Y (1/32) | 121 | 12.05B | 182.86G | N |
| 293 | `qwen3_5` | `Qwen3_5ForCausalLM` | `causal-lm`, `vlm` | `text` | Y (2/32) | 1032 | 8.95B | 135.85G | N |
| 294 | `qwen3_5_moe` | `Qwen3_5MoeForCausalLM` | `causal-lm`, `vlm` | `text` | Y (2/40) | 1100 | 34.66B | 58.23G | N |
| 295 | `qwen3_5_moe_text` | `Qwen3_5MoeForCausalLM` | `causal-lm` | `text` | Y (2/40) | 1100 | 34.66B | 58.23G | N |
| 296 | `qwen3_5_text` | `Qwen3_5ForCausalLM` | `causal-lm` | `text` | Y (2/32) | 1032 | 8.95B | 135.85G | N |
| 297 | `qwen3_asr` | `Qwen3ASRForConditionalGeneration` | `seq2seq`, `speech` | `text` | Y (1/28) | 121 | 1.72B | 27.54G | N |
| 298 | `qwen3_moe` | `Qwen3MoeForCausalLM` | `causal-lm` | `text` | Y (1/24) | 144 | 15.35B | 23.21G | N |
| 299 | `qwen3_next` | `Qwen3NextForCausalLM` | `causal-lm` | `text` | Y (2/48) | 1087 | 79.67B | 70.32G | N |
| 300 | `qwen3_vl` | `Qwen3VLForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 143 | 11.43B | 172.91G | N |
| 301 | `qwen3_vl_moe` | `Qwen3VLMoeForConditionalGeneration` | `vlm` | `text` | Y (1/24) | 168 | 13.17B | 19.79G | N |
| 302 | `qwen4` | `Qwen4ForCausalLM` | `causal-lm`, `vlm` | `text` | Y (2/40) | 1243 | 5.84B | 96.36G | N |
| 303 | `qwen4_moe` | `Qwen4MoeForCausalLM` | `causal-lm`, `vlm` | `text` | Y (2/40) | 1311 | 67.35B | 69.85G | N |
| 304 | `qwen4_moe_text` | `Qwen4MoeForCausalLM` | `causal-lm` | `text` | Y (2/40) | 1311 | 67.35B | 69.85G | N |
| 305 | `qwen4_text` | `Qwen4ForCausalLM` | `causal-lm` | `text` | Y (2/40) | 1243 | 5.84B | 96.36G | N |
| 306 | `recurrent_gemma` | `RecurrentGemmaForCausalLM` | `causal-lm` | `text` | N (26/26) | 3336 | 2.01B | 32.16G | N |
| 307 | `reformer`* | `ReformerForMaskedLM` | `masked-lm` | `text` | Y (2/6) | 105 | 6.0M | 95.0M | Y |
| 308 | `regnet` | `RegNetForImageClassification` | `vision` | `vision` | N | 364 | 19.6M | 7.94G | N |
| 309 | `rembert` | `RemBertForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/32) | 72 | 993.3M | 14.86G | N |
| 310 | `resnet` | `ResNetForImageClassification` | `vision` | `vision` | N | 173 | 23.5M | 8.17G | N |
| 311 | `roberta` | `RobertaForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 74 | 124.7M | 1.99G | N |
| 312 | `roberta-prelayernorm` | `RobertaPreLayerNormForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 75 | 124.7M | 1.99G | N |
| 313 | `roc_bert` | `RoCBertForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 73 | 124.5M | 1.77G | N |
| 314 | `roformer` | `RoFormerForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 93 | 124.2M | 1.99G | N |
| 315 | `sarvam_mla` | `DeepseekV3ForCausalLM` | `causal-lm` | `text` | Y (2/32) | 255 | 106.03B | 181.54G | N |
| 316 | `sarvam_moe` | `Glm4MoeForCausalLM` | `causal-lm` | `text` | Y (2/19) | 247 | 32.15B | 55.17G | N |
| 317 | `seamless_m4t` | `SeamlessM4TForTextToText` | `seq2seq`, `speech` | `audio` | Y (1/24) | 163 | 660.1M | 23.75T | N |
| 318 | `seamless_m4t_v2` | `SeamlessM4Tv2ForTextToText` | `seq2seq`, `speech` | `audio` | Y (1/24) | 132 | 635.0M | 4.89T | N |
| 319 | `seed_oss` | `SeedOssForCausalLM` | `causal-lm` | `text` | Y (1/64) | 107 | 28.92B | 452.72G | N |
| 320 | `segformer` | `SegformerForImageClassification` | `vision` | `vision` | N (4/4) | 306 | 3.3M | 904.4M | N |
| 321 | `shieldgemma2` | `Gemma3ForConditionalGeneration` | `vlm`, `vision` | `text` | Y (2/26) | 296 | 2.63B | 42.07G | N |
| 322 | `siglip` | `SiglipForImageClassification` | `vision` | `vision` | Y (1/12) | 67 | 92.9M | 35.42G | N |
| 323 | `siglip2` | `Siglip2ForImageClassification` | `vision` | `vision` | Y (1/12) | 148 | 92.9M | 46.92G | N |
| 324 | `smollm3` | `SmolLM3ForCausalLM` | `causal-lm` | `text` | Y (2/36) | 143 | 3.08B | 49.22G | N |
| 325 | `smolvlm` | `SmolVLMForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 326 | `solar_open` | `SolarOpenForCausalLM` | `causal-lm` | `text` | Y (1/48) | 153 | 102.65B | 180.09G | N |
| 327 | `speech-encoder-decoder` | `SpeechEncoderDecoderModel` | `speech` | `audio` | Y (1/12) | 75 | 94.4M | 13.82G | N |
| 328 | `speech_to_text` | `Speech2TextForConditionalGeneration` | `speech` | `audio` | Y (1/12) | 77 | 17.5M | 217.74G | N |
| 329 | `squeezebert` | `SqueezeBertForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 78 | 51.7M | 812.7M | N |
| 330 | `stablelm` | `StableLmForCausalLM` | `causal-lm` | `text` | Y (1/32) | 91 | 2.80B | 42.68G | N |
| 331 | `starcoder2` | `Starcoder2ForCausalLM` | `causal-lm` | `text` | Y (1/30) | 85 | 3.03B | 48.49G | N |
| 332 | `swiftformer` | `SwiftFormerForImageClassification` | `vision` | `vision` | N | 276 | 3.0M | 1.20G | N |
| 333 | `swin` | `SwinForImageClassification` | `vision` | `vision` | N (4/4) | 760 | 27.5M | 8.98G | N |
| 334 | `swinv2` | `Swinv2ForImageClassification` | `vision` | `vision` | N (4/4) | 1027 | 27.6M | 9.01G | N |
| 335 | `t5` | `T5ForConditionalGeneration` | `seq2seq` | `text_encoder` | Y (2/6) | 151 | 35.3M | 302.8M | N |
| 336 | `t5gemma` | `T5GemmaForConditionalGeneration` | `seq2seq` | `text` | N | 2590 | 2.61B | 32.40G | N |
| 337 | `t5gemma2` | `T5Gemma2ForConditionalGeneration` | `vlm`, `seq2seq` | `text` | N | 2733 | 2.72B | 32.40G | N |
| 338 | `tapas` | `TapasForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 124 | 110.7M | 1.75G | N |
| 339 | `textnet` | `TextNetForImageClassification` | `vision` | `vision` | N | 143 | 10.7M | 38.42G | N |
| 340 | `trocr` | `TrOCRForCausalLM` | `causal-lm` | `text` | Y (1/12) | 76 | 253.6M | 3.24G | N |
| 341 | `ultrabert` | `UltrabertForMaskedLM` | `masked-lm` | `text` | Y (2/32) | 208 | 6.74B | 105.85G | N |
| 342 | `ultravbert` | `UltraVBertForMaskedLM` | `masked-lm` | `text` | Y (2/32) | 203 | 6.61B | 103.65G | N |
| 343 | `umt5` | `UMT5ForConditionalGeneration` | `seq2seq` | `text_encoder` | Y (1/8) | 117 | 146.9M | 302.8M | N |
| 344 | `unlimited_ocr` | `UnlimitedOcrForConditionalGeneration` | `vlm` | `text` | Y (2/12) | 233 | 2.77B | 6.54G | N |
| 345 | `vaultgemma` | `VaultGemmaForCausalLM` | `causal-lm` | `text` | Y (2/26) | 242 | 2.61B | 41.84G | N |
| 346 | `vibevoice` | `VibeVoiceForConditionalGeneration` | `speech` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 347 | `vibevoice_asr` | `VibeVoiceAsrForConditionalGeneration` | `seq2seq`, `speech` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 348 | `video_llama_3` | `VideoLlama3ForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 12.05B | 182.86G | N |
| 349 | `video_llava` | `VideoLlavaForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 350 | `vipllava` | `VipLlavaForConditionalGeneration` | `vlm` | `text` | Y (1/32) | 105 | 6.74B | 105.75G | N |
| 351 | `vision-encoder-decoder` | `VisionEncoderDecoderModel` | `vlm` | `vision` | Y (1/12) | 55 | 86.4M | 35.13G | N |
| 352 | `vit` | `ViTForImageClassification` | `vision` | `vision` | Y (1/12) | 55 | 86.4M | 35.13G | N |
| 353 | `vit_msn` | `ViTMSNForImageClassification` | `vision` | `vision` | Y (1/12) | 52 | 85.8M | 35.13G | N |
| 354 | `voxtral` | `VoxtralForConditionalGeneration` | `seq2seq`, `speech` | `text` | Y (1/30) | 105 | 4.01B | 57.81G | N |
| 355 | `whisper` | `WhisperForCausalLM` | `causal-lm`, `speech` | `audio` | Y (1/4) | 39 | 8.2M | 36.94G | N |
| 356 | `xglm` | `XGLMForCausalLM` | `causal-lm` | `text` | Y (1/24) | 81 | 564.5M | 9.03G | N |
| 357 | `xlm` | `XLMWithLMHeadModel` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 61 | 667.1M | 10.66G | N |
| 358 | `xlm-roberta` | `XLMRobertaForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/12) | 74 | 109.5M | 1.75G | N |
| 359 | `xlm-roberta-xl` | `XLMRobertaXLForCausalLM` | `causal-lm`, `masked-lm` | `text` | Y (1/36) | 72 | 3.48B | 55.70G | N |
| 360 | `xlnet` | `XLNetLMHeadModel` | `causal-lm` | `text` | Y (1/24) | 70 | 360.3M | 6.17G | N |
| 361 | `xlstm` | `xLSTMForCausalLM` | `causal-lm` | `text` | Y (1/32) | 494 | 6.87B | 107.62G | N |
| 362 | `yoso` | `YosoForMaskedLM` | `masked-lm` | `text` | Y (1/12) | 69 | 127.4M | 1.99G | N |
| 363 | `youtu` | `YoutuForCausalLM` | `causal-lm` | `text` | Y (1/32) | 138 | 1.96B | 31.40G | N |
| 364 | `zamba2` | `Zamba2ForCausalLM` | `causal-lm` | `text` | N (54/54) | 7925 | 2.48B | 119.65G | N |
| 365 | `zaya` | `ZayaForCausalLM` | `causal-lm` | `text` | Y (1/40) | 214 | 8.84B | 20.67G | N |

## 4. 未通过的 `model_type` 及原因（共 38 个去重项）

| # | `model_type` | 所属家族 | 类名 | 状态 | 错误信息 |
| ---: | --- | --- | --- | --- | --- |
| 1 | `chameleon` | `vlm` | `ChameleonForConditionalGeneration` | `UNSUPPORTED_OP` | `AttributeError: 'NoneType' object has no attribute 'get'` |
| 2 | `cohere_compass` | `vlm` | `CohereCompassForConditionalGeneration` | `UNSUPPORTED_OP` | `KeyError: 'full_attention'` |
| 3 | `cohere_compass_text` | `causal-lm` | `CohereCompassForCausalLM` | `UNSUPPORTED_OP` | `KeyError: 'full_attention'` |
| 4 | `dbrx` | `causal-lm` | `DbrxForCausalLM` | `UNSUPPORTED_OP` | `AttributeError: 'DbrxAttentionConfig' object has no attribute 'rope_theta'` |
| 5 | `deepseek_ocr2` | `vlm` | `DeepseekOcr2ForConditionalGeneration` | `NEED_CONFIG_FIELD` | `TypeError: 'NoneType' object is not subscriptable` |
| 6 | `deepseek_v2` | `causal-lm` | `DeepseekV2ForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: topk(): argument 'k' must be int, not NoneType` |
| 7 | `diffusion_gemma` | `vlm` | `DiffusionGemmaForBlockDiffusion` | `NEED_CONFIG_FIELD` | `TypeError: empty(): argument 'size' (position 1) must be tuple of ints, but found element of type NoneType at pos 0` |
| 8 | `dinat` | `vision` | `DinatForImageClassification` | `UNSUPPORTED_OP` | `ImportError: DinatModel requires the natten library but it was not found in your environment. You can install it by referring to:` |
| 9 | `dots1` | `causal-lm` | `Dots1ForCausalLM` | `UNSUPPORTED_OP` | `TypeError: empty() takes 1 positional argument but 3 were given` |
| 10 | `esm` | `masked-lm` | `EsmForMaskedLM` | `NEED_CONFIG_FIELD` | `TypeError: empty(): argument 'size' (position 1) must be tuple of ints, but found element of type NoneType at pos 0` |
| 11 | `gemma4_assistant` | `causal-lm` | `Gemma4AssistantForCausalLM` | `UNSUPPORTED_OP` | `StrictDataclassClassValidationError: Class validation error for validator 'validate_architecture':` |
| 12 | `gemma4_unified_assistant` | `causal-lm` | `Gemma4UnifiedAssistantForCausalLM` | `UNSUPPORTED_OP` | `KeyError: 'sliding_attention'` |
| 13 | `glm46v` | `vlm` | `Glm46VForConditionalGeneration` | `UNSUPPORTED_OP` | `ValueError: Split sizes add up to 32 but got the tensor's size of 64` |
| 14 | `glm4v` | `vlm` | `Glm4vForConditionalGeneration` | `UNSUPPORTED_OP` | `ValueError: Split sizes add up to 32 but got the tensor's size of 64` |
| 15 | `glm4v_moe` | `vlm` | `Glm4vMoeForConditionalGeneration` | `UNSUPPORTED_OP` | `ValueError: Split sizes add up to 32 but got the tensor's size of 11` |
| 16 | `glmga` | `vlm` | `Glm46VForConditionalGeneration` | `UNSUPPORTED_OP` | `ValueError: Split sizes add up to 32 but got the tensor's size of 64` |
| 17 | `hunyuan_vl` | `vlm` | `HunYuanVLForConditionalGeneration` | `NEED_CONFIG_FIELD` | `TypeError: object of type 'NoneType' has no len()` |
| 18 | `idefics` | `vlm` | `IdeficsForVisionText2Text` | `UNSUPPORTED_OP` | `ValueError: Exactly 1 of pixel_values, image_encoder_embeddings or perceiver_embeddings has to be not-None.` |
| 19 | `kyutai_speech_to_text` | `speech` | `KyutaiSpeechToTextForConditionalGeneration` | `UNSUPPORTED_OP` | `RuntimeError: Attempting to broadcast a dimension of length 33 at -1! Mismatching argument at index 1 had torch.Size([33]); but expected shape should be b` |
| 20 | `led` | `seq2seq` | `LEDForConditionalGeneration` | `UNSUPPORTED_OP` | `RuntimeError: Cannot cast tensor(False) to number` |
| 21 | `lfm2_moe` | `causal-lm` | `Lfm2MoeForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: 'NoneType' object is not subscriptable` |
| 22 | `longformer` | `masked-lm` | `LongformerForMaskedLM` | `UNSUPPORTED_OP` | `RuntimeError: Cannot cast tensor(False) to number` |
| 23 | `moonshine_streaming` | `speech` | `MoonshineStreamingForConditionalGeneration` | `UNSUPPORTED_OP` | `AttributeError: 'MoonshineStreamingConfig' object has no attribute 'num_key_value_heads'` |
| 24 | `nemotron` | `causal-lm` | `NemotronForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for //: 'int' and 'NoneType'` |
| 25 | `nllb-moe` | `seq2seq` | `NllbMoeForConditionalGeneration` | `UNSUPPORTED_OP` | `RuntimeError: _apply(): Couldn't swap Linear.weight` |
| 26 | `pop2piano` | `speech` | `Pop2PianoForConditionalGeneration` | `UNSUPPORTED_OP` | `ValueError: You have to specify either decoder_input_ids or decoder_inputs_embeds` |
| 27 | `qwen3_omni_moe_thinker` | `vlm` | `Qwen3OmniMoeThinkerForConditionalGeneration` | `UNSUPPORTED_OP` | `RuntimeError: Attempting to broadcast a dimension of length 74 at -1! Mismatching argument at index 1 had torch.Size([1, 1, 8, 74]); but expected shape sh` |
| 28 | `qwen4_exp` | `causal-lm`, `vlm` | `Qwen4ExpForCausalLM`, `Qwen4ExpForConditionalGeneration` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: 'NoneType' and 'NoneType'` |
| 29 | `qwen4_exp_text` | `causal-lm` | `Qwen4ExpForCausalLM` | `NEED_CONFIG_FIELD` | `TypeError: unsupported operand type(s) for +: 'NoneType' and 'NoneType'` |
| 30 | `rwkv` | `causal-lm` | `RwkvForCausalLM` | `UNSUPPORTED_OP` | `ZeroDivisionError: division by zero` |
| 31 | `speecht5` | `speech` | `SpeechT5ForSpeechToText` | `UNSUPPORTED_OP` | `RuntimeError: Given normalized_shape=[768], expected input with shape [768], but got input of size torch.Size([1, 16000])` |
| 32 | `step3p7` | `vlm` | `Step3p7ForConditionalGeneration` | `UNSUPPORTED_OP` | ``ValueError: Could not find a `sliding_window` argument in the config, or it is not set`` |
| 33 | `switch_transformers` | `seq2seq` | `SwitchTransformersForConditionalGeneration` | `UNSUPPORTED_OP` | `RuntimeError: _apply(): Couldn't swap Linear.weight` |
| 34 | `timm_wrapper` | `vision` | `TimmWrapperForImageClassification` | `UNSUPPORTED_OP` | `ImportError: TimmWrapperModel requires the timm library but it was not found in your environment. You can install it with pip:` |
| 35 | `udop` | `vlm` | `UdopForConditionalGeneration` | `NEED_CONFIG_FIELD` | `ValueError: Bbox is required for horizontal relative position bias` |
| 36 | `voxtral_realtime` | `seq2seq`, `speech` | `VoxtralRealtimeForConditionalGeneration` | `UNSUPPORTED_OP` | `ValueError: Could not find VoxtralRealtimeTextModel neither in <module 'transformers.models.voxtral_realtime' from '<local-path>` |
| 37 | `xmod` | `causal-lm`, `masked-lm` | `XmodForCausalLM`, `XmodForMaskedLM` | `UNSUPPORTED_OP` | `` ValueError: Input language unknown. Please call `XmodPreTrainedModel.set_default_language()` `` |
| 38 | `zamba` | `causal-lm` | `ZambaForCausalLM` | `UNSUPPORTED_OP` | ``ValueError: There is an issue with your definition of `tie_weights_keys` for ^layers.1.shared_transf:^layers.(?!1\.)\d+.shared_transf. We found ['layers`` |

### 4.1 跨家族部分失败附表（2 个，已计入 365 通过）

| `model_type` | 通过家族 | 失败家族 | 失败类名 | 状态 | 错误信息 |
| --- | --- | --- | --- | --- | --- |
| `perceiver` | `masked-lm` | `vision` | `PerceiverForImageClassificationConvProcessing` | `NEED_CONFIG_FIELD` | `TypeError: PerceiverModel.forward() missing 1 required positional argument: 'inputs'` |
| `reformer` | `masked-lm` | `causal-lm` | `ReformerModelWithLMHead` | `UNSUPPORTED_OP` | ``AssertionError: If you want to use `ReformerModelWithLMHead` make sure that `is_decoder=True`.`` |

## 5. 全量 196 个 ATen 基础算子逐条频次表

### 5.1 类别汇总

| 类别 | 唯一算子数 | 总节点数 |
| --- | ---: | ---: |
| Elementwise / Trig / RoPE | 37 | 63,746 |
| Shape / Slice / Concat / Pad | 36 | 67,278 |
| Creation / Cast / Copy | 22 | 33,557 |
| Embedding / Index / Scatter / TopK | 21 | 3,999 |
| Compare / Logic / Bitwise | 17 | 2,938 |
| Reduction / Cumsum / Extrema | 16 | 8,986 |
| Activation / Softmax / Dropout | 15 | 7,908 |
| Conv / Pool / Upsample | 11 | 1,790 |
| MatMul / Linear / MoE | 6 | 16,518 |
| Normalization | 6 | 2,552 |
| Complex / FFT | 5 | 12 |
| Higher-Order / Functorch | 3 | 18 |
| Attention (SDPA) | 1 | 1,105 |
| **合计** | **196** | **210,407** |

### 5.2 逐条明细（按覆盖唯一架构数降序）

| # | 算子 | 类别 | 解析 FLOPs | 覆盖唯一架构 | 总节点数 | 出现家族 |
| ---: | --- | --- | :---: | ---: | ---: | --- |
| 1 | `aten.add.Tensor` | Elementwise / Trig / RoPE | No (0) | 361 | 18,643 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 2 | `aten.linear.default` | MatMul / Linear / MoE | Yes | 354 | 13,267 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 3 | `aten.transpose.int` | Shape / Slice / Concat / Pad | No (0) | 346 | 8,635 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 4 | `aten.view.default` | Shape / Slice / Concat / Pad | No (0) | 346 | 8,204 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 5 | `aten.unsqueeze.default` | Shape / Slice / Concat / Pad | No (0) | 339 | 13,983 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 6 | `aten.contiguous.default` | Shape / Slice / Concat / Pad | No (0) | 338 | 2,076 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 7 | `aten.expand.default` | Shape / Slice / Concat / Pad | No (0) | 331 | 1,637 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 8 | `aten.mul.Tensor` | Elementwise / Trig / RoPE | No (0) | 327 | 25,287 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 9 | `aten.reshape.default` | Shape / Slice / Concat / Pad | No (0) | 327 | 5,262 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 10 | `aten.arange.default` | Creation / Cast / Copy | No (0) | 324 | 1,958 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 11 | `aten.embedding.default` | Embedding / Index / Scatter / TopK | No (0) | 324 | 459 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 12 | `aten.to.dtype_layout` | Creation / Cast / Copy | No (0) | 304 | 1,117 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 13 | `aten.to.device` | Creation / Cast / Copy | No (0) | 302 | 644 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 14 | `aten.index.Tensor` | Embedding / Index / Scatter / TopK | No (0) | 301 | 1,140 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 15 | `aten.__and__.Tensor` | Compare / Logic / Bitwise | No (0) | 300 | 932 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 16 | `aten.to.dtype` | Creation / Cast / Copy | No (0) | 296 | 23,429 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 17 | `aten.new_ones.default` | Creation / Cast / Copy | No (0) | 287 | 435 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 18 | `aten.slice.Tensor` | Shape / Slice / Concat / Pad | No (0) | 285 | 11,366 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 19 | `aten.scaled_dot_product_attention.default` | Attention (SDPA) | Yes | 278 | 1,105 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 20 | `aten.cat.default` | Shape / Slice / Concat / Pad | No (0) | 261 | 3,344 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 21 | `aten.le.Tensor` | Compare / Logic / Bitwise | No (0) | 242 | 294 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 22 | `aten.pow.Tensor_Scalar` | Elementwise / Trig / RoPE | No (0) | 240 | 6,839 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 23 | `aten.mean.dim` | Reduction / Cumsum / Extrema | No (0) | 235 | 5,905 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 24 | `aten.cos.default` | Elementwise / Trig / RoPE | No (0) | 223 | 265 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 25 | `aten.sin.default` | Elementwise / Trig / RoPE | No (0) | 223 | 265 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 26 | `aten.neg.default` | Elementwise / Trig / RoPE | No (0) | 222 | 1,729 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 27 | `aten.rsqrt.default` | Elementwise / Trig / RoPE | No (0) | 217 | 4,120 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 28 | `aten.silu.default` | Activation / Softmax / Dropout | No (0) | 196 | 1,336 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 29 | `aten.dropout.default` | Activation / Softmax / Dropout | No (0) | 147 | 2,183 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 30 | `aten.layer_norm.default` | Normalization | No (0) | 136 | 1,296 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 31 | `aten.sub.Tensor` | Elementwise / Trig / RoPE | No (0) | 133 | 1,027 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 32 | `aten.gelu.default` | Activation / Softmax / Dropout | No (0) | 113 | 968 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 33 | `aten.chunk.default` | Shape / Slice / Concat / Pad | No (0) | 103 | 501 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 34 | `aten.repeat_interleave.self_int` | Shape / Slice / Concat / Pad | No (0) | 102 | 563 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 35 | `aten.softmax.int` | Activation / Softmax / Dropout | No (0) | 99 | 768 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 36 | `aten.squeeze.dim` | Shape / Slice / Concat / Pad | No (0) | 98 | 1,316 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 37 | `aten.ge.Scalar` | Compare / Logic / Bitwise | No (0) | 98 | 318 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 38 | `aten.sum.dim_IntList` | Reduction / Cumsum / Extrema | No (0) | 97 | 2,685 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 39 | `aten.matmul.default` | MatMul / Linear / MoE | Yes | 93 | 1,858 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 40 | `aten.div.Tensor` | Elementwise / Trig / RoPE | No (0) | 89 | 1,698 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 41 | `aten.zeros.default` | Creation / Cast / Copy | No (0) | 89 | 224 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 42 | `aten.bmm.default` | MatMul / Linear / MoE | Yes | 86 | 783 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 43 | `aten.select.int` | Shape / Slice / Concat / Pad | No (0) | 81 | 5,100 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 44 | `aten.topk.default` | Embedding / Index / Scatter / TopK | No (0) | 80 | 648 | `causal-lm`, `vlm`, `seq2seq` |
| 45 | `aten.sigmoid.default` | Activation / Softmax / Dropout | No (0) | 79 | 1,056 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 46 | `aten.masked_fill.Scalar` | Embedding / Index / Scatter / TopK | No (0) | 69 | 765 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 47 | `aten.type_as.default` | Creation / Cast / Copy | No (0) | 66 | 3,010 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 48 | `aten.permute.default` | Shape / Slice / Concat / Pad | No (0) | 66 | 1,276 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 49 | `aten.gather.default` | Embedding / Index / Scatter / TopK | No (0) | 65 | 450 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm` |
| 50 | `aten.split_with_sizes.default` | Shape / Slice / Concat / Pad | No (0) | 62 | 742 | `causal-lm`, `vlm`, `seq2seq`, `vision` |
| 51 | `aten.where.ScalarOther` | Embedding / Index / Scatter / TopK | No (0) | 62 | 125 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 52 | `aten.flatten.using_ints` | Shape / Slice / Concat / Pad | No (0) | 61 | 418 | `causal-lm`, `vlm`, `speech`, `masked-lm`, `vision` |
| 53 | `aten.cumsum.default` | Reduction / Cumsum / Extrema | No (0) | 58 | 243 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 54 | `aten.pad.default` | Shape / Slice / Concat / Pad | No (0) | 55 | 744 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 55 | `aten.zeros_like.default` | Creation / Cast / Copy | No (0) | 55 | 235 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 56 | `aten.gt.Tensor` | Compare / Logic / Bitwise | No (0) | 53 | 54 | `causal-lm`, `vlm` |
| 57 | `aten.relu.default` | Activation / Softmax / Dropout | No (0) | 52 | 422 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 58 | `aten.conv1d.default` | Conv / Pool / Upsample | Yes | 48 | 551 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 59 | `aten.bitwise_not.default` | Compare / Logic / Bitwise | No (0) | 45 | 461 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 60 | `aten.copy_.default` | Creation / Cast / Copy | No (0) | 43 | 1,814 | `causal-lm`, `vlm`, `seq2seq`, `speech` |
| 61 | `aten.clamp.default` | Elementwise / Trig / RoPE | No (0) | 42 | 674 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `vision` |
| 62 | `aten.exp.default` | Elementwise / Trig / RoPE | No (0) | 42 | 641 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 63 | `aten.div_.Tensor` | Elementwise / Trig / RoPE | No (0) | 42 | 145 | `causal-lm`, `vlm`, `seq2seq`, `vision` |
| 64 | `aten.tanh.default` | Activation / Softmax / Dropout | No (0) | 38 | 866 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 65 | `aten.conv2d.default` | Conv / Pool / Upsample | Yes | 38 | 842 | `vlm`, `speech`, `masked-lm`, `vision` |
| 66 | `aten.ne.Scalar` | Compare / Logic / Bitwise | No (0) | 38 | 93 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 67 | `aten.lt.Scalar` | Compare / Logic / Bitwise | No (0) | 33 | 232 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm` |
| 68 | `aten.softplus.default` | Activation / Softmax / Dropout | No (0) | 33 | 141 | `causal-lm`, `vlm`, `seq2seq` |
| 69 | `aten.new_zeros.default` | Creation / Cast / Copy | No (0) | 32 | 146 | `causal-lm`, `vlm`, `seq2seq` |
| 70 | `aten.where.self` | Embedding / Index / Scatter / TopK | No (0) | 32 | 52 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 71 | `aten.arange.start` | Creation / Cast / Copy | No (0) | 32 | 34 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 72 | `aten.stack.default` | Shape / Slice / Concat / Pad | No (0) | 31 | 245 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 73 | `aten.add_.Tensor` | Elementwise / Trig / RoPE | No (0) | 29 | 292 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 74 | `aten.tensor_split.indices` | Shape / Slice / Concat / Pad | No (0) | 28 | 494 | `causal-lm`, `vlm`, `seq2seq` |
| 75 | `aten.ones.default` | Creation / Cast / Copy | No (0) | 27 | 278 | `causal-lm`, `vlm`, `seq2seq` |
| 76 | `aten.scatter_.value` | Embedding / Index / Scatter / TopK | No (0) | 27 | 124 | `causal-lm`, `vlm`, `seq2seq` |
| 77 | `aten.gt.Scalar` | Compare / Logic / Bitwise | No (0) | 27 | 108 | `causal-lm`, `vlm`, `seq2seq`, `vision` |
| 78 | `aten.eq.Scalar` | Compare / Logic / Bitwise | No (0) | 26 | 136 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 79 | `aten.__or__.Tensor` | Compare / Logic / Bitwise | No (0) | 24 | 158 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm` |
| 80 | `aten.index_select.default` | Embedding / Index / Scatter / TopK | No (0) | 24 | 24 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 81 | `aten.expand_as.default` | Shape / Slice / Concat / Pad | No (0) | 23 | 115 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 82 | `aten.square.default` | Elementwise / Trig / RoPE | No (0) | 22 | 810 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 83 | `aten.tril.default` | Shape / Slice / Concat / Pad | No (0) | 22 | 258 | `causal-lm`, `vlm`, `seq2seq` |
| 84 | `aten.repeat.default` | Shape / Slice / Concat / Pad | No (0) | 20 | 129 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 85 | `aten.new_empty.default` | Creation / Cast / Copy | No (0) | 20 | 125 | `causal-lm`, `vlm` |
| 86 | `aten.clamp_min.default` | Elementwise / Trig / RoPE | No (0) | 20 | 123 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 87 | `aten.lt.Tensor` | Compare / Logic / Bitwise | No (0) | 18 | 50 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `vision` |
| 88 | `aten.triu.default` | Shape / Slice / Concat / Pad | No (0) | 18 | 33 | `causal-lm`, `vlm`, `seq2seq` |
| 89 | `aten.eye.default` | Creation / Cast / Copy | No (0) | 18 | 21 | `causal-lm`, `vlm` |
| 90 | `aten.batch_norm.default` | Normalization | No (0) | 17 | 763 | `seq2seq`, `speech`, `vision` |
| 91 | `aten.ge.Tensor` | Compare / Logic / Bitwise | No (0) | 17 | 62 | `causal-lm`, `vlm`, `seq2seq`, `speech` |
| 92 | `aten.reshape_as.default` | Shape / Slice / Concat / Pad | No (0) | 16 | 159 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 93 | `aten.abs.default` | Elementwise / Trig / RoPE | No (0) | 16 | 83 | `causal-lm`, `seq2seq`, `masked-lm` |
| 94 | `aten.log.default` | Elementwise / Trig / RoPE | No (0) | 16 | 55 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm` |
| 95 | `aten.scatter_add_.default` | Embedding / Index / Scatter / TopK | No (0) | 15 | 105 | `causal-lm`, `vlm` |
| 96 | `aten.diff.default` | Elementwise / Trig / RoPE | No (0) | 15 | 96 | `causal-lm`, `vlm` |
| 97 | `aten.einsum.default` | MatMul / Linear / MoE | Yes | 14 | 555 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm`, `vision` |
| 98 | `aten.rsub.Scalar` | Elementwise / Trig / RoPE | No (0) | 13 | 236 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm`, `vision` |
| 99 | `aten.atleast_2d.default` | Shape / Slice / Concat / Pad | No (0) | 13 | 88 | `causal-lm`, `vlm` |
| 100 | `aten.sqrt.default` | Elementwise / Trig / RoPE | No (0) | 13 | 66 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 101 | `aten.cummax.default` | Reduction / Cumsum / Extrema | No (0) | 13 | 44 | `causal-lm`, `vlm` |
| 102 | `aten.searchsorted.Tensor` | Embedding / Index / Scatter / TopK | No (0) | 13 | 44 | `causal-lm`, `vlm` |
| 103 | `aten.unbind.int` | Shape / Slice / Concat / Pad | No (0) | 12 | 304 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 104 | `aten.min.other` | Reduction / Cumsum / Extrema | No (0) | 12 | 14 | `causal-lm`, `vlm`, `seq2seq`, `masked-lm` |
| 105 | `aten.split.Tensor` | Shape / Slice / Concat / Pad | No (0) | 11 | 47 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 106 | `aten.full_like.default` | Creation / Cast / Copy | No (0) | 11 | 14 | `causal-lm`, `vlm`, `seq2seq`, `speech`, `masked-lm` |
| 107 | `aten.linalg_vector_norm.default` | Normalization | No (0) | 10 | 372 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 108 | `aten.reciprocal.default` | Elementwise / Trig / RoPE | No (0) | 10 | 308 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 109 | `aten.mul_.Tensor` | Elementwise / Trig / RoPE | No (0) | 10 | 155 | `causal-lm`, `vlm`, `masked-lm` |
| 110 | `aten.detach_.default` | Creation / Cast / Copy | No (0) | 10 | 20 | `causal-lm`, `seq2seq`, `masked-lm`, `vision` |
| 111 | `aten.floor_divide.default` | Elementwise / Trig / RoPE | No (0) | 9 | 40 | `causal-lm`, `vlm` |
| 112 | `aten.full.default` | Creation / Cast / Copy | No (0) | 9 | 15 | `causal-lm`, `vlm`, `seq2seq` |
| 113 | `aten.adaptive_avg_pool2d.default` | Conv / Pool / Upsample | No (0) | 8 | 86 | `vision` |
| 114 | `aten.unflatten.int` | Shape / Slice / Concat / Pad | No (0) | 8 | 67 | `causal-lm`, `vlm`, `vision` |
| 115 | `aten.max.dim` | Reduction / Cumsum / Extrema | No (0) | 7 | 22 | `causal-lm`, `vlm`, `vision` |
| 116 | `aten.le.Scalar` | Compare / Logic / Bitwise | No (0) | 7 | 20 | `seq2seq`, `masked-lm`, `vision` |
| 117 | `aten.unfold.default` | Shape / Slice / Concat / Pad | No (0) | 6 | 46 | `causal-lm`, `vlm` |
| 118 | `aten.arange.start_step` | Creation / Cast / Copy | No (0) | 6 | 20 | `causal-lm`, `seq2seq`, `speech`, `masked-lm` |
| 119 | `aten.eq.Tensor` | Compare / Logic / Bitwise | No (0) | 6 | 15 | `causal-lm`, `vlm`, `masked-lm` |
| 120 | `aten.logsumexp.default` | Activation / Softmax / Dropout | No (0) | 6 | 11 | `causal-lm`, `vlm`, `masked-lm` |
| 121 | `aten.group_norm.default` | Normalization | No (0) | 5 | 96 | `speech`, `vision` |
| 122 | `aten.numpy_T.default` | Shape / Slice / Concat / Pad | No (0) | 5 | 40 | `causal-lm`, `vlm` |
| 123 | `aten.flip.default` | Shape / Slice / Concat / Pad | No (0) | 5 | 37 | `causal-lm`, `vlm`, `seq2seq`, `speech` |
| 124 | `aten.glu.default` | Activation / Softmax / Dropout | No (0) | 5 | 10 | `seq2seq`, `speech` |
| 125 | `aten.adaptive_avg_pool1d.default` | Conv / Pool / Upsample | No (0) | 5 | 5 | `vision` |
| 126 | `aten.max.default` | Reduction / Cumsum / Extrema | No (0) | 5 | 5 | `causal-lm`, `masked-lm` |
| 127 | `aten.baddbmm.default` | MatMul / Linear / MoE | Yes | 4 | 39 | `causal-lm`, `vision` |
| 128 | `aten.addmm.default` | MatMul / Linear / MoE | Yes | 4 | 16 | `causal-lm`, `vision` |
| 129 | `aten.max_pool2d.default` | Conv / Pool / Upsample | No (0) | 4 | 5 | `masked-lm`, `vision` |
| 130 | `aten.pow.Scalar` | Elementwise / Trig / RoPE | No (0) | 4 | 5 | `causal-lm`, `masked-lm` |
| 131 | `aten.floor.default` | Elementwise / Trig / RoPE | No (0) | 4 | 4 | `causal-lm`, `vlm` |
| 132 | `aten.masked_fill_.Scalar` | Embedding / Index / Scatter / TopK | No (0) | 4 | 4 | `causal-lm`, `vlm`, `masked-lm`, `vision` |
| 133 | `aten.multiply.Tensor` | Elementwise / Trig / RoPE | No (0) | 3 | 71 | `causal-lm`, `vlm`, `masked-lm` |
| 134 | `aten.roll.default` | Shape / Slice / Concat / Pad | No (0) | 3 | 30 | `vision` |
| 135 | `aten.where.Scalar` | Embedding / Index / Scatter / TopK | No (0) | 3 | 22 | `causal-lm`, `vlm` |
| 136 | `aten.avg_pool2d.default` | Conv / Pool / Upsample | No (0) | 3 | 15 | `masked-lm`, `vision` |
| 137 | `aten.log_sigmoid.default` | Activation / Softmax / Dropout | No (0) | 3 | 12 | `causal-lm`, `vlm` |
| 138 | `aten.max.other` | Reduction / Cumsum / Extrema | No (0) | 3 | 11 | `causal-lm`, `seq2seq` |
| 139 | `aten.ones_like.default` | Creation / Cast / Copy | No (0) | 3 | 4 | `causal-lm`, `vlm`, `seq2seq` |
| 140 | `aten.expm1.default` | Elementwise / Trig / RoPE | No (0) | 3 | 3 | `causal-lm`, `vlm` |
| 141 | `aten.log1p.default` | Elementwise / Trig / RoPE | No (0) | 3 | 3 | `causal-lm`, `vlm` |
| 142 | `aten.squeeze.default` | Shape / Slice / Concat / Pad | No (0) | 3 | 3 | `causal-lm`, `vlm`, `masked-lm` |
| 143 | `aten.conv2d.padding` | Conv / Pool / Upsample | Yes | 2 | 274 | `vision` |
| 144 | `aten.hardtanh.default` | Activation / Softmax / Dropout | No (0) | 2 | 62 | `vision` |
| 145 | `aten.hardswish.default` | Activation / Softmax / Dropout | No (0) | 2 | 59 | `vision` |
| 146 | `aten.rms_norm.default` | Normalization | No (0) | 2 | 24 | `causal-lm` |
| 147 | `aten.std.dim` | Reduction / Cumsum / Extrema | No (0) | 2 | 20 | `causal-lm`, `vlm` |
| 148 | `aten.concatenate.default` | Shape / Slice / Concat / Pad | No (0) | 2 | 10 | `causal-lm` |
| 149 | `torch._functorch.predispatch._add_batch_dim` | Higher-Order / Functorch | No (0) | 2 | 8 | `vlm`, `seq2seq` |
| 150 | `torch._functorch.predispatch._remove_batch_dim` | Higher-Order / Functorch | No (0) | 2 | 8 | `vlm`, `seq2seq` |
| 151 | `aten.pow.Tensor_Tensor` | Elementwise / Trig / RoPE | No (0) | 2 | 7 | `causal-lm` |
| 152 | `aten.im2col.default` | Conv / Pool / Upsample | No (0) | 2 | 4 | `masked-lm`, `vision` |
| 153 | `aten.scatter_.src` | Embedding / Index / Scatter / TopK | No (0) | 2 | 4 | `causal-lm`, `vlm` |
| 154 | `aten.view_as_complex.default` | Complex / FFT | No (0) | 2 | 4 | `causal-lm`, `vlm` |
| 155 | `aten.view_as_real.default` | Complex / FFT | No (0) | 2 | 4 | `causal-lm`, `vlm` |
| 156 | `aten._is_all_true.default` | Reduction / Cumsum / Extrema | No (0) | 2 | 3 | `causal-lm`, `vision` |
| 157 | `aten.clamp_.default` | Elementwise / Trig / RoPE | No (0) | 2 | 3 | `seq2seq`, `speech`, `vision` |
| 158 | `aten.div.Tensor_mode` | Elementwise / Trig / RoPE | No (0) | 2 | 3 | `causal-lm`, `vision` |
| 159 | `aten.scatter.value` | Embedding / Index / Scatter / TopK | No (0) | 2 | 3 | `causal-lm` |
| 160 | `aten.logical_and.default` | Compare / Logic / Bitwise | No (0) | 2 | 2 | `causal-lm`, `vlm` |
| 161 | `aten.ne.Tensor` | Compare / Logic / Bitwise | No (0) | 2 | 2 | `causal-lm`, `seq2seq`, `masked-lm` |
| 162 | `aten.polar.default` | Complex / FFT | No (0) | 2 | 2 | `causal-lm`, `vlm` |
| 163 | `aten.scatter_reduce.two` | Embedding / Index / Scatter / TopK | No (0) | 2 | 2 | `causal-lm`, `masked-lm` |
| 164 | `torch.ops.higher_order.flat_apply` | Higher-Order / Functorch | No (0) | 2 | 2 | `vlm`, `seq2seq` |
| 165 | `aten.amax.default` | Reduction / Cumsum / Extrema | No (0) | 1 | 20 | `causal-lm` |
| 166 | `aten.copysign.Tensor` | Elementwise / Trig / RoPE | No (0) | 1 | 20 | `causal-lm` |
| 167 | `aten.round.default` | Elementwise / Trig / RoPE | No (0) | 1 | 20 | `causal-lm` |
| 168 | `aten.where.ScalarSelf` | Embedding / Index / Scatter / TopK | No (0) | 1 | 20 | `causal-lm` |
| 169 | `aten.relu_.default` | Activation / Softmax / Dropout | No (0) | 1 | 12 | `vision` |
| 170 | `aten.maximum.default` | Reduction / Cumsum / Extrema | No (0) | 1 | 8 | `causal-lm` |
| 171 | `aten.empty.memory_format` | Creation / Cast / Copy | No (0) | 1 | 6 | `causal-lm`, `masked-lm` |
| 172 | `aten.remainder.Scalar` | Elementwise / Trig / RoPE | No (0) | 1 | 6 | `causal-lm` |
| 173 | `aten.uniform_.default` | Creation / Cast / Copy | No (0) | 1 | 6 | `causal-lm`, `masked-lm` |
| 174 | `aten.upsample_bilinear2d.vec` | Conv / Pool / Upsample | No (0) | 1 | 4 | `vision` |
| 175 | `aten.col2im.default` | Conv / Pool / Upsample | No (0) | 1 | 3 | `vision` |
| 176 | `aten.index_add.default` | Embedding / Index / Scatter / TopK | No (0) | 1 | 3 | `causal-lm` |
| 177 | `aten.view_as.default` | Shape / Slice / Concat / Pad | No (0) | 1 | 3 | `causal-lm` |
| 178 | `aten.all.default` | Reduction / Cumsum / Extrema | No (0) | 1 | 2 | `vision` |
| 179 | `aten.clamp.Tensor` | Elementwise / Trig / RoPE | No (0) | 1 | 2 | `causal-lm` |
| 180 | `aten.concat.default` | Shape / Slice / Concat / Pad | No (0) | 1 | 2 | `causal-lm` |
| 181 | `aten.hardsigmoid.default` | Activation / Softmax / Dropout | No (0) | 1 | 2 | `vision` |
| 182 | `aten.masked_fill.Tensor` | Embedding / Index / Scatter / TopK | No (0) | 1 | 2 | `causal-lm` |
| 183 | `aten.prod.dim_int` | Reduction / Cumsum / Extrema | No (0) | 1 | 2 | `vision` |
| 184 | `aten.scalar_tensor.default` | Creation / Cast / Copy | No (0) | 1 | 2 | `causal-lm` |
| 185 | `aten.sort.default` | Embedding / Index / Scatter / TopK | No (0) | 1 | 2 | `causal-lm` |
| 186 | `aten._weight_norm.default` | Normalization | No (0) | 1 | 1 | `speech` |
| 187 | `aten.abs_.default` | Elementwise / Trig / RoPE | No (0) | 1 | 1 | `vision` |
| 188 | `aten.acos.default` | Elementwise / Trig / RoPE | No (0) | 1 | 1 | `masked-lm` |
| 189 | `aten.all.dim` | Reduction / Cumsum / Extrema | No (0) | 1 | 1 | `causal-lm` |
| 190 | `aten.conv1d.padding` | Conv / Pool / Upsample | Yes | 1 | 1 | `seq2seq`, `speech` |
| 191 | `aten.fft_fftn.default` | Complex / FFT | No (0) | 1 | 1 | `masked-lm` |
| 192 | `aten.index_put_.default` | Embedding / Index / Scatter / TopK | No (0) | 1 | 1 | `vlm`, `seq2seq` |
| 193 | `aten.logical_not.default` | Compare / Logic / Bitwise | No (0) | 1 | 1 | `causal-lm` |
| 194 | `aten.real.default` | Complex / FFT | No (0) | 1 | 1 | `masked-lm` |
| 195 | `aten.t.default` | Shape / Slice / Concat / Pad | No (0) | 1 | 1 | `masked-lm` |
| 196 | `aten.var.dim` | Reduction / Cumsum / Extrema | No (0) | 1 | 1 | `causal-lm` |
