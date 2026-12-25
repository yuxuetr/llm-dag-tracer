"""Offline independent calibration tests for FLOPs, parameter counts, and CLI parity."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import struct
import subprocess
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
from torch.utils.flop_counter import FlopCounterMode
from transformers import (
  AutoConfig,
  AutoModelForCausalLM,
  EncodecConfig,
  EncodecModel,
  WhisperConfig,
  WhisperForConditionalGeneration,
)
from transformers.cache_utils import DynamicCache

from llm_dag_tracer.cli import main as py_cli_main
from llm_dag_tracer.tracer import _estimate_op_flops, trace_model, trace_nn_module


def _cpu_flop_count(fn: Any, *args: Any, **kwargs: Any) -> int:
  # Disable oneDNN/MKLDNN so fused CPU RNN kernels (lstm_mkldnn_stub) fall back
  # to ATen linear/mm/addmm ops tracked by FlopCounterMode on Linux x86_64.
  # Toggle .enabled directly instead of mkldnn.flags(enabled=False) to avoid
  # mutating TF32 settings (which warns on builds without Intel GPU support).
  prev_mkldnn = torch.backends.mkldnn.enabled
  torch.backends.mkldnn.enabled = False
  try:
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
      fn(*args, **kwargs)
  finally:
    torch.backends.mkldnn.enabled = prev_mkldnn
  return int(counter.get_total_flops())


def _unique_param_count(module: torch.nn.Module) -> int:
  seen: set[int] = set()
  total = 0
  for param in module.parameters():
    pid = id(param)
    if pid in seen:
      continue
    seen.add(pid)
    total += int(param.numel())
  return total


@pytest.mark.parametrize(
  "name,stages,count,head_width",
  [
    ("resnet50", ("maxpool", "layer1", "layer2", "layer3", "layer4"), 25_557_032, 2048),
    (
      "vgg16",
      ("features.4", "features.9", "features.16", "features.23", "features.30"),
      138_357_544,
      4096,
    ),
  ],
)
def test_torchvision_stages_and_classifier(name, stages, count, head_width):
  models = pytest.importorskip("torchvision.models")
  constructor = getattr(models, name)
  with torch.device("meta"):
    pixels = torch.empty(1, 3, 224, 224)
    reference = constructor(weights=None).eval()
  assert _unique_param_count(reference) == count
  shapes = []

  def record(module, args, output):
    shapes.append(list(output.shape))

  for stage in stages:
    reference.get_submodule(stage).register_forward_hook(record)
  with torch.no_grad():
    assert reference(pixels).shape == (1, 1000)
  assert len(shapes) == len(stages)

  def trace(classes):
    with torch.device("meta"):
      model = constructor(weights=None, num_classes=classes)
    assert all(p.is_meta for p in model.parameters())
    ir = trace_nn_module(model, (pixels,), model_id=name, input_names=["pixel_values"])
    observed = []
    for stage in stages:
      last = next(
        n for n in reversed(ir.nodes) if n.namespace == stage or n.namespace.startswith(stage + ".")
      )
      observed.append(last.outputs[0].shape)
    assert observed == shapes
    return ir.outputs[0].shape, ir.summary.full_param_count

  assert trace(1000) == ([1, 1000], count)
  # Removing one class drops one row and its bias, leaving all five stages intact.
  assert trace(999) == ([1, 999], count - head_width - 1)


def _write_stub_safetensors(
  path: Path,
  tensors: dict[str, tuple[str, list[int], int]],
) -> None:
  header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
  offset = 0
  for name, (dtype, shape, nbytes) in tensors.items():
    header[name] = {
      "dtype": dtype,
      "shape": shape,
      "data_offsets": [offset, offset + nbytes],
    }
    offset += nbytes
  raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
  with path.open("wb") as fh:
    fh.write(struct.pack("<Q", len(raw)))
    fh.write(raw)


def _find_rust_cli_binary() -> Path | None:
  candidates: list[Path] = []
  cargo_target_dir = os.environ.get("CARGO_TARGET_DIR")
  if cargo_target_dir:
    base = Path(cargo_target_dir).expanduser()
    candidates.extend([base / "debug" / "llm-dag-tracer", base / "release" / "llm-dag-tracer"])
  home_target = Path.home() / ".target"
  candidates.extend(
    [
      home_target / "debug" / "llm-dag-tracer",
      home_target / "release" / "llm-dag-tracer",
      Path(__file__).resolve().parents[1] / "rust" / "target" / "debug" / "llm-dag-tracer",
      Path(__file__).resolve().parents[1] / "rust" / "target" / "release" / "llm-dag-tracer",
    ]
  )
  for cand in candidates:
    if cand.is_file() and os.access(cand, os.X_OK):
      return cand
  on_path = shutil.which("llm-dag-tracer")
  if on_path:
    resolved = Path(on_path)
    # Exclude the Python venv console script so parity truly compares Rust vs Python.
    if ".venv" not in resolved.parts:
      return resolved
  return None


def test_flops_exact_parity_with_flop_counter_mode(tmp_path: Path) -> None:
  # 1. Dense GQA LLM (Qwen2) prefill & decode: check module + aten + FlopCounterMode + analytic.
  batch, seq_len, cache_len = 1, 16, 32
  hidden, inter, n_layers, n_heads, n_kv, vocab = 128, 256, 4, 4, 2, 512
  head_dim = hidden // n_heads
  qwen_dict = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": hidden,
    "intermediate_size": inter,
    "num_hidden_layers": n_layers,
    "num_attention_heads": n_heads,
    "num_key_value_heads": n_kv,
    "vocab_size": vocab,
    "dtype": "float32",
    "tie_word_embeddings": False,
  }
  q_cfg = AutoConfig.for_model(**{k: v for k, v in qwen_dict.items() if k != "architectures"})
  q_mod = AutoModelForCausalLM.from_config(q_cfg, attn_implementation="sdpa").eval()

  fm_prefill = _cpu_flop_count(
    q_mod,
    input_ids=torch.zeros(batch, seq_len, dtype=torch.long),
    use_cache=False,
  )
  ir_prefill_mod = trace_model(
    qwen_dict, mode="prefill", seq_len=seq_len, fold_layers=True, dtype="float32"
  )
  ir_prefill_aten = trace_model(
    qwen_dict,
    mode="prefill",
    seq_len=seq_len,
    fold_layers=True,
    granularity="aten",
    dtype="float32",
  )
  per_layer_proj = (
    2
    * batch
    * seq_len
    * (
      hidden * (n_heads * head_dim)
      + 2 * hidden * (n_kv * head_dim)
      + (n_heads * head_dim) * hidden
      + 3 * hidden * inter
    )
  )
  per_layer_sdpa = 2 * batch * n_heads * seq_len * seq_len * (2 * head_dim)
  lm_head_flops = 2 * batch * seq_len * hidden * vocab
  analytic_prefill = n_layers * (per_layer_proj + per_layer_sdpa) + lm_head_flops

  assert ir_prefill_mod.summary.full_flops == analytic_prefill
  assert ir_prefill_mod.summary.full_flops == fm_prefill
  assert ir_prefill_aten.summary.full_flops == fm_prefill

  # Decode with KV cache length = 32 -> attending over 33 tokens.
  cache = DynamicCache(config=q_cfg)
  for layer_idx in range(n_layers):
    cache.update(
      torch.zeros(batch, n_kv, cache_len, head_dim),
      torch.zeros(batch, n_kv, cache_len, head_dim),
      layer_idx,
    )
  fm_decode = _cpu_flop_count(
    q_mod,
    input_ids=torch.zeros(batch, 1, dtype=torch.long),
    cache=cache,
    cache_position=torch.tensor([cache_len]),
    use_cache=True,
  )
  ir_decode = trace_model(
    qwen_dict, mode="decode", cache_len=cache_len, fold_layers=True, dtype="float32"
  )
  assert ir_decode.summary.full_flops == fm_decode

  # 2. Whisper encoder (Conv1d + self-attention) and decoder (self + cross-attention + proj_out).
  whisper_dict = {
    "model_type": "whisper",
    "architectures": ["WhisperForConditionalGeneration"],
    "d_model": 64,
    "encoder_layers": 4,
    "decoder_layers": 4,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 4,
    "encoder_ffn_dim": 128,
    "decoder_ffn_dim": 128,
    "num_mel_bins": 80,
    "max_source_positions": 50,
    "vocab_size": 256,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "decoder_start_token_id": 1,
  }
  w_cfg = AutoConfig.for_model(**{k: v for k, v in whisper_dict.items() if k != "architectures"})
  assert isinstance(w_cfg, WhisperConfig)
  w_mod = WhisperForConditionalGeneration(w_cfg).eval()
  fm_w_enc = _cpu_flop_count(w_mod.model.encoder, input_features=torch.zeros(1, 80, 100))
  ir_w_enc = trace_model(whisper_dict, component="encoder", fold_layers=True, dtype="float32")
  assert ir_w_enc.summary.full_flops == fm_w_enc

  dec_ids = torch.zeros(1, 8, dtype=torch.long)
  enc_states = torch.zeros(1, 50, 64)
  fm_w_dec = _cpu_flop_count(
    lambda: w_mod.proj_out(
      w_mod.model.decoder(
        input_ids=dec_ids, encoder_hidden_states=enc_states, use_cache=False
      ).last_hidden_state
    )
  )
  ir_w_dec = trace_model(
    whisper_dict, component="decoder", seq_len=8, fold_layers=True, dtype="float32"
  )
  assert ir_w_dec.summary.full_flops == fm_w_dec

  # 3. EnCodec decoder: exact full-model (Conv1d + ConvTranspose1d + LSTM) parity vs FlopCounterMode.
  ec_cfg = EncodecConfig(
    audio_channels=1,
    hidden_size=16,
    num_filters=8,
    num_residual_layers=1,
    upsampling_ratios=[8, 5, 4, 2],
    num_lstm_layers=2,
    sampling_rate=24000,
  )
  ec_mod = EncodecModel(ec_cfg).eval()
  ir_ec_dec = trace_model(ec_cfg, component="decoder", dtype="float32")
  assert any(n.op == "nn.ConvTranspose1d" for n in ir_ec_dec.nodes)
  assert any(n.op == "aten.lstm.input" and n.flops > 0 for n in ir_ec_dec.nodes)
  ec_codes = torch.zeros(*ir_ec_dec.inputs[0].shape, dtype=torch.long)
  ec_scales = torch.ones(*ir_ec_dec.inputs[1].shape)
  fm_ec_total = _cpu_flop_count(ec_mod.decode, audio_codes=ec_codes, audio_scales=ec_scales)
  assert ir_ec_dec.summary.full_flops == fm_ec_total

  # 4. Diffusers AutoencoderKL encoder/decoder (Conv2d) + FluxTransformer2DModel folding parity.
  pipe_dir = tmp_path / "flux_pipe"
  (pipe_dir / "vae").mkdir(parents=True)
  (pipe_dir / "transformer").mkdir(parents=True)
  (pipe_dir / "model_index.json").write_text(
    json.dumps(
      {
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
      }
    ),
    encoding="utf-8",
  )
  vae_cfg = {
    "in_channels": 3,
    "out_channels": 3,
    "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
    "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
    "block_out_channels": [16, 32],
    "layers_per_block": 1,
    "latent_channels": 4,
    "norm_num_groups": 8,
    "sample_size": 64,
  }
  tx_cfg = {
    "patch_size": 1,
    "in_channels": 64,
    "out_channels": 64,
    "num_layers": 2,
    "num_single_layers": 3,
    "attention_head_dim": 16,
    "num_attention_heads": 4,
    "joint_attention_dim": 64,
    "pooled_projection_dim": 64,
    "guidance_embeds": True,
    "axes_dims_rope": [4, 6, 6],
  }
  (pipe_dir / "vae" / "config.json").write_text(json.dumps(vae_cfg), encoding="utf-8")
  (pipe_dir / "transformer" / "config.json").write_text(json.dumps(tx_cfg), encoding="utf-8")

  vae = AutoencoderKL.from_config(vae_cfg)
  assert isinstance(vae, AutoencoderKL)
  vae.eval()
  ir_ve = trace_model(pipe_dir, component="vae_encoder", height=64, width=64, dtype="float32")
  fm_ve = _cpu_flop_count(vae.encode, torch.zeros(1, 3, 64, 64))
  assert ir_ve.summary.full_flops == fm_ve

  ir_vd = trace_model(pipe_dir, component="vae_decoder", height=64, width=64, dtype="float32")
  fm_vd = _cpu_flop_count(vae.decode, torch.zeros(1, 4, 32, 32))
  assert ir_vd.summary.full_flops == fm_vd

  ir_tx_folded = trace_model(
    pipe_dir,
    component="transformer",
    seq_len=8,
    height=128,
    width=128,
    fold_layers=True,
    dtype="float32",
  )
  ir_tx_unfolded = trace_model(
    pipe_dir,
    component="transformer",
    seq_len=8,
    height=128,
    width=128,
    fold_layers=False,
    dtype="float32",
  )
  assert ir_tx_folded.summary.full_flops == ir_tx_unfolded.summary.full_flops

  # 5. Qwen2.5-VL NaViT Conv3d patch embed exact analytic FLOPs check.
  navit_cfg = {
    "model_type": "qwen2_5_vl",
    "torch_dtype": "float32",
    "vision_config": {
      "depth": 4,
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_heads": 4,
      "in_channels": 3,
      "patch_size": 14,
      "temporal_patch_size": 2,
      "spatial_merge_size": 2,
      "window_size": 112,
      "fullatt_block_indexes": [1, 3],
      "out_hidden_size": 256,
    },
  }
  ir_vis_f = trace_model(navit_cfg, component="vision", fold_layers=True, dtype="float32")
  ir_vis_u = trace_model(navit_cfg, component="vision", fold_layers=False, dtype="float32")
  assert ir_vis_f.summary.full_flops == ir_vis_u.summary.full_flops
  conv3d_node = next(n for n in ir_vis_f.nodes if n.op == "nn.Conv3d")
  # 256 tokens * out_c=128 * (in_c=3 * t=2 * p=14 * p=14) * 2 MACs
  assert conv3d_node.flops == 2 * 256 * 128 * (3 * 2 * 14 * 14)


def test_moe_batched_mm_vs_sparse_active_flops_calibration() -> None:
  # Static torch.export uses experts_implementation="batched_mm", evaluating all E experts
  # uniformly to avoid data-dependent dispatch. Verify exact equality with FlopCounterMode
  # under batched_mm AND the exact analytic delta over sparse top-k execution.
  seq_len = 8
  hidden, moe_inter, n_layers, n_experts, top_k = 128, 64, 2, 4, 2
  moe_dict = {
    "model_type": "qwen3_moe",
    "architectures": ["Qwen3MoeForCausalLM"],
    "hidden_size": hidden,
    "intermediate_size": 256,
    "moe_intermediate_size": moe_inter,
    "num_hidden_layers": n_layers,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": n_experts,
    "num_experts_per_tok": top_k,
    "vocab_size": 512,
    "dtype": "float32",
  }
  moe_kwargs = {k: v for k, v in moe_dict.items() if k != "architectures"}
  batched_mod = AutoModelForCausalLM.from_config(
    AutoConfig.for_model(**moe_kwargs),
    attn_implementation="sdpa",
    experts_implementation="batched_mm",
  ).eval()
  sparse_mod = AutoModelForCausalLM.from_config(
    AutoConfig.for_model(**moe_kwargs),
    attn_implementation="sdpa",
    experts_implementation="grouped_mm",
  ).eval()

  ids = torch.zeros(1, seq_len, dtype=torch.long)
  fm_batched = _cpu_flop_count(batched_mod, input_ids=ids, use_cache=False)
  fm_sparse = _cpu_flop_count(sparse_mod, input_ids=ids, use_cache=False)

  ir_mod = trace_model(moe_dict, mode="prefill", seq_len=seq_len, fold_layers=True, dtype="float32")
  ir_aten = trace_model(
    moe_dict,
    mode="prefill",
    seq_len=seq_len,
    fold_layers=True,
    granularity="aten",
    dtype="float32",
  )
  assert ir_mod.summary.full_flops == fm_batched
  assert ir_aten.summary.full_flops == fm_batched

  expected_inactive_expert_flops = (
    n_layers * (n_experts - top_k) * 3 * 2 * seq_len * hidden * moe_inter
  )
  assert ir_mod.summary.full_flops - fm_sparse == expected_inactive_expert_flops

  # DeepSeek-V3 hybrid dense + routed/shared MoE + MLA prefill.
  ds_dict = {
    "model_type": "deepseek_v3",
    "architectures": ["DeepseekV3ForCausalLM"],
    "hidden_size": 128,
    "intermediate_size": 256,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 3,
    "first_k_dense_replace": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "kv_lora_rank": 32,
    "q_lora_rank": 48,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "qk_nope_head_dim": 16,
    "n_routed_experts": 4,
    "n_group": 2,
    "topk_group": 1,
    "num_experts_per_tok": 2,
    "n_shared_experts": 1,
    "vocab_size": 512,
    "dtype": "float32",
  }
  ds_cfg = AutoConfig.for_model(**{k: v for k, v in ds_dict.items() if k != "architectures"})
  ds_mod = AutoModelForCausalLM.from_config(
    ds_cfg, attn_implementation="sdpa", experts_implementation="batched_mm"
  ).eval()
  fm_ds = _cpu_flop_count(ds_mod, input_ids=ids, use_cache=False)
  ir_ds = trace_model(ds_dict, mode="prefill", seq_len=seq_len, fold_layers=True, dtype="float32")
  assert ir_ds.summary.full_flops == fm_ds


def test_unfolded_full_param_count_tied_weights_and_lora(tmp_path: Path) -> None:
  base_fields = {
    "model_type": "qwen2",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "dtype": "bfloat16",
  }
  untied_cfg = AutoConfig.for_model(**base_fields, tie_word_embeddings=False)
  tied_cfg = AutoConfig.for_model(**base_fields, tie_word_embeddings=True)

  with torch.device("meta"):
    untied_mod = AutoModelForCausalLM.from_config(untied_cfg)
    tied_mod = AutoModelForCausalLM.from_config(tied_cfg)

  ir_untied = trace_model(untied_cfg, fold_layers=True)
  ir_tied = trace_model(tied_cfg, fold_layers=True)

  expected_untied = _unique_param_count(untied_mod)
  expected_tied = _unique_param_count(tied_mod)
  assert ir_untied.summary.full_param_count == expected_untied
  assert ir_tied.summary.full_param_count == expected_tied
  assert ir_untied.summary.full_param_count - ir_tied.summary.full_param_count == 512 * 128

  # DeepSeek-V3 hybrid dense/MoE unfolded param parity.
  ds_cfg = AutoConfig.for_model(
    model_type="deepseek_v3",
    hidden_size=128,
    intermediate_size=256,
    moe_intermediate_size=64,
    num_hidden_layers=5,
    first_k_dense_replace=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    kv_lora_rank=32,
    q_lora_rank=48,
    qk_rope_head_dim=16,
    v_head_dim=32,
    qk_nope_head_dim=16,
    n_routed_experts=4,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=2,
    n_shared_experts=1,
    vocab_size=512,
    dtype="bfloat16",
  )
  with torch.device("meta"):
    ds_mod = AutoModelForCausalLM.from_config(ds_cfg)
  ir_ds = trace_model(ds_cfg, fold_layers=True)
  assert ir_ds.summary.full_param_count == _unique_param_count(ds_mod)

  # FluxTransformer2DModel unfolded param parity across dual + single MMDiT stacks.
  flux_dir = tmp_path / "flux_params"
  (flux_dir / "transformer").mkdir(parents=True)
  (flux_dir / "model_index.json").write_text(
    json.dumps(
      {
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
      }
    ),
    encoding="utf-8",
  )
  tx_cfg = {
    "patch_size": 1,
    "in_channels": 64,
    "out_channels": 64,
    "num_layers": 2,
    "num_single_layers": 3,
    "attention_head_dim": 16,
    "num_attention_heads": 4,
    "joint_attention_dim": 64,
    "pooled_projection_dim": 64,
    "guidance_embeds": True,
    "axes_dims_rope": [4, 6, 6],
  }
  (flux_dir / "transformer" / "config.json").write_text(json.dumps(tx_cfg), encoding="utf-8")
  with torch.device("meta"):
    tx_mod = FluxTransformer2DModel.from_config(tx_cfg)
  assert isinstance(tx_mod, FluxTransformer2DModel)
  ir_tx = trace_model(
    flux_dir, component="transformer", seq_len=8, height=128, width=128, fold_layers=True
  )
  assert ir_tx.summary.full_param_count == _unique_param_count(tx_mod)

  # PEFT/LoRA trainable parameter formula parity (with rank_pattern + DoRA magnitude vector).
  base_dir = tmp_path / "lora_base"
  adapter_dir = tmp_path / "lora_adapter"
  base_dir.mkdir()
  adapter_dir.mkdir()
  (base_dir / "config.json").write_text(untied_cfg.to_json_string(), encoding="utf-8")
  (adapter_dir / "adapter_config.json").write_text(
    json.dumps(
      {
        "peft_type": "LORA",
        "r": 8,
        "lora_alpha": 16,
        "use_dora": True,
        "target_modules": ["q_proj", "v_proj"],
        "rank_pattern": {"v_proj": 4},
      }
    ),
    encoding="utf-8",
  )
  ir_lora = trace_model(adapter_dir, base_model=base_dir, fold_layers=True)
  assert ir_lora.enrichment is not None and ir_lora.enrichment.adapter is not None
  adapter = ir_lora.enrichment.adapter
  # q_proj: [128 -> 128], r=8, DoRA +128; v_proj: [128 -> 64], r=4, DoRA +64; 4 layers.
  expected_trainable = 4 * ((8 * (128 + 128) + 128) + (4 * (128 + 64) + 64))
  assert adapter.matched_traced_nodes == 2
  assert adapter.matched_full_modules == 8
  assert adapter.estimated_trainable_params == expected_trainable
  assert ir_lora.summary.full_param_count == expected_untied


def test_rust_cli_matches_python_cli_output_parity(tmp_path: Path) -> None:
  rust_bin = _find_rust_cli_binary()
  if rust_bin is None:
    pytest.skip("compiled Rust llm-dag-tracer binary not found")

  def run_rust(args: list[str]) -> subprocess.CompletedProcess[str]:
    clean_env = {
      k: v
      for k, v in os.environ.items()
      if k
      not in {
        "VIRTUAL_ENV",
        "LLM_DAG_TRACER_VENV",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONHOME",
      }
    }
    return subprocess.run(
      [str(rust_bin), *args],
      cwd=tmp_path,
      env=clean_env,
      capture_output=True,
      text=True,
      check=False,
    )

  # Case 1: Qwen2 repo with stub safetensors header, --mode both --with-node-data.
  qwen_repo = tmp_path / "qwen_repo"
  qwen_repo.mkdir()
  (qwen_repo / "config.json").write_text(
    json.dumps(
      {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 512,
        "torch_dtype": "bfloat16",
      }
    ),
    encoding="utf-8",
  )
  _write_stub_safetensors(
    qwen_repo / "model.safetensors",
    {"model.embed_tokens.weight": ("BF16", [512, 128], 512 * 128 * 2)},
  )

  py_out = tmp_path / "py_qwen"
  rs_out = tmp_path / "rs_qwen"
  common_qwen = [
    "extract",
    str(qwen_repo),
    "--mode",
    "both",
    "--with-node-data",
    "--compact",
    "--seq-len",
    "8",
    "--cache-len",
    "16",
  ]
  assert py_cli_main([*common_qwen, "-o", str(py_out)]) == 0
  rs_res = run_rust([*common_qwen, "-o", str(rs_out), "--quiet"])
  assert rs_res.returncode == 0, f"rust cli failed: {rs_res.stderr}"

  for fname in (
    "graph_ir_prefill.json",
    "graph_ir_decode.json",
    "model_explorer.json",
    "node_data_flops.json",
    "node_data_activation_bytes.json",
  ):
    py_data = json.loads((py_out / fname).read_text(encoding="utf-8"))
    rs_data = json.loads((rs_out / fname).read_text(encoding="utf-8"))
    assert rs_data == py_data, f"output mismatch in {fname}"

  # Case 2: Whisper multi-component (--component all).
  whisper_repo = tmp_path / "whisper_repo"
  whisper_repo.mkdir()
  (whisper_repo / "config.json").write_text(
    json.dumps(
      {
        "model_type": "whisper",
        "architectures": ["WhisperForConditionalGeneration"],
        "d_model": 64,
        "encoder_layers": 2,
        "decoder_layers": 2,
        "encoder_attention_heads": 4,
        "decoder_attention_heads": 4,
        "encoder_ffn_dim": 128,
        "decoder_ffn_dim": 128,
        "num_mel_bins": 80,
        "max_source_positions": 50,
        "vocab_size": 256,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 1,
      }
    ),
    encoding="utf-8",
  )
  py_w = tmp_path / "py_whisper"
  rs_w = tmp_path / "rs_whisper"
  common_w = ["extract", str(whisper_repo), "--component", "all", "--compact", "--seq-len", "8"]
  assert py_cli_main([*common_w, "-o", str(py_w)]) == 0
  rs_w_res = run_rust([*common_w, "-o", str(rs_w), "--quiet"])
  assert rs_w_res.returncode == 0, f"rust whisper failed: {rs_w_res.stderr}"

  for fname in ("graph_ir_encoder.json", "graph_ir_decoder.json", "model_explorer.json"):
    assert json.loads((rs_w / fname).read_text(encoding="utf-8")) == json.loads(
      (py_w / fname).read_text(encoding="utf-8")
    ), f"whisper mismatch in {fname}"


def test_einsum_and_baddbmm_flops_parity_with_flop_counter_mode() -> None:
  from transformers import BloomConfig, BloomForCausalLM, Mamba2Config, Mamba2ForCausalLM

  from llm_dag_tracer.schema import TensorSpec
  from llm_dag_tracer.tracer import _estimate_op_flops

  # 1. Exact 0-diff parity against FlopCounterMode across real einsum patterns.
  cases: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = [
    ("bclhn,bcshn->bclsh", (1, 1, 16, 4, 8), (1, 1, 16, 4, 8)),  # mamba2 / bamba SSD
    ("bclsh,bcshp->bclhp", (1, 1, 16, 16, 4), (1, 1, 16, 4, 8)),  # mamba2 output
    ("bzch,bzhpn->bchpn", (1, 2, 2, 4), (1, 2, 4, 8, 6)),  # mamba2 state passing
    ("BHGF,BHXF->BHGX", (1, 4, 8, 16), (1, 4, 12, 16)),  # pegasus_x uppercase
    ("bhld,lrd->bhlr", (1, 4, 10, 8), (10, 10, 8)),  # seamless_m4t_v2 rel pos
    ("ibnd,hnd->ibh", (4, 2, 4, 8), (16, 4, 8)),  # xlnet multi-axis contract
    ("...ik,...kj->...ij", (2, 1, 4, 6), (2, 3, 6, 5)),  # ellipsis + broadcast
    ("ij,jk", (5, 7), (7, 3)),  # implicit rhs
  ]
  for eq, sa, sb in cases:
    a = torch.zeros(sa)
    b = torch.zeros(sb)
    out = torch.einsum(eq, a, b)
    fm_flops = _cpu_flop_count(torch.einsum, eq, a, b)
    est = _estimate_op_flops(
      "aten.einsum.default",
      [
        TensorSpec(name="a", shape=list(sa), dtype="float32", role="activation"),
        TensorSpec(name="b", shape=list(sb), dtype="float32", role="activation"),
      ],
      [TensorSpec(name="out", shape=list(out.shape), dtype="float32", role="activation")],
      einsum_equation=eq,
    )
    assert est == fm_flops and est > 0, f"mismatch for {eq}: est={est} vs fm={fm_flops}"

  # Non-contraction / single-operand transpose / dynamic / malformed return 0 safely.
  assert (
    _estimate_op_flops(
      "aten.einsum.default",
      [TensorSpec(name="a", shape=[4, 4, 1, 1], dtype="float32", role="activation")],
      [TensorSpec(name="o", shape=[1, 1, 4, 4], dtype="float32", role="activation")],
      einsum_equation="ijbn->bnij",
    )
    == 0
  )
  assert (
    _estimate_op_flops(
      "aten.einsum.default",
      [
        TensorSpec(name="a", shape=[-1, 4], dtype="float32", role="activation"),
        TensorSpec(name="b", shape=[4, 8], dtype="float32", role="activation"),
      ],
      [TensorSpec(name="o", shape=[-1, 8], dtype="float32", role="activation")],
      einsum_equation="ij,jk->ik",
    )
    == 0
  )
  assert (
    _estimate_op_flops(
      "aten.einsum.default",
      [
        TensorSpec(name="a", shape=[4, 4], dtype="float32", role="activation"),
        TensorSpec(name="b", shape=[4, 4], dtype="float32", role="activation"),
      ],
      [TensorSpec(name="o", shape=[4, 4], dtype="float32", role="activation")],
      einsum_equation="bad->eq->syntax",
    )
    == 0
  )

  # 2. Bloom 5.26 uses baddbmm + bmm, while 5.28 defaults to SDPA.
  bloom_cfg = BloomConfig(
    hidden_size=64,
    n_layer=2,
    n_head=4,
    vocab_size=256,
    dtype="float32",
  )
  bloom_mod = BloomForCausalLM(bloom_cfg).eval()
  bloom_ir = trace_model(bloom_cfg, seq_len=8, granularity="aten", dtype="float32", enrich=False)
  backend = bloom_mod.config._attn_implementation
  assert backend in ("eager", "sdpa")
  attention_ops = {
    "eager": {"aten.baddbmm.default": 8192, "aten.bmm.default": 8192},
    "sdpa": {"aten.scaled_dot_product_attention.default": 16384},
  }[backend]
  assert {n.op: n.flops for n in bloom_ir.nodes if n.op in attention_ops} == attention_ops
  bloom_fm = _cpu_flop_count(
    lambda x: bloom_mod(input_ids=x, use_cache=False).logits,
    torch.zeros((1, 8), dtype=torch.long),
  )
  assert bloom_ir.summary.full_flops == bloom_fm == 1_867_776

  mamba2_cfg = Mamba2Config(
    hidden_size=64,
    num_heads=4,
    head_dim=32,
    state_size=16,
    n_groups=1,
    num_hidden_layers=2,
    chunk_size=16,
    vocab_size=256,
    dtype="float32",
  )
  mamba2_mod = Mamba2ForCausalLM(mamba2_cfg).eval().requires_grad_(False)
  mamba2_ir = trace_model(mamba2_cfg, seq_len=8, granularity="aten", dtype="float32", enrich=False)
  mamba2_ir_mod = trace_model(
    mamba2_cfg, seq_len=8, granularity="module", dtype="float32", enrich=False
  )
  assert any(n.op == "aten.einsum.default" and n.flops > 0 for n in mamba2_ir.nodes)
  mamba2_fm = _cpu_flop_count(
    lambda x: mamba2_mod(input_ids=x, use_cache=False).logits,
    torch.zeros((1, 8), dtype=torch.long),
  )
  assert mamba2_ir.summary.full_flops == mamba2_fm
  assert mamba2_ir_mod.summary.full_flops == mamba2_fm


def test_calibrate_script_locks_v013_metrics_and_strict_export() -> None:
  script_path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py"
  spec = importlib.util.spec_from_file_location("llm_dag_tracer_calibrate", script_path)
  assert spec is not None and spec.loader is not None
  cal = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(cal)

  sample_graph: dict[str, Any] = {
    "component": "text",
    "mode": "decode",
    "export_strategy": "export_non_strict",
    "has_dynamic_dims": False,
    "folded": True,
    "original_num_layers": 61,
    "traced_num_layers": 2,
    "max_position_embeddings": 163840,
    "rope_theta": 10000.0,
    "repo_kind": "transformers",
    "pipeline_class": None,
    "summary": {
      "num_ops": 272,
      "full_param_count": 671_026_404_352,
      "active_param_count_excl_embedding": 36_625_603_584,
      "active_param_count_incl_embedding": 37_552_282_624,
      "full_flops": 335_890_000_000,
      "kv_cache": {
        "cache_kind": "mla_compressed",
        "total_elems_per_token": 35_136,
        "total_bytes_per_token": 70_272,
        "fixed_state_bytes": 0,
      },
    },
    "safetensors": {
      "total_bytes": 688_574_839_360,
      "index_size_mismatch_ratio": 1.988256,
      "missing_traced_weights_count": 0,
      "extra_layer_stats": [
        {"layer_index": 61, "prefix": "model.layers.61", "tensor_count": 788},
      ],
    },
    "adapter": None,
  }
  metrics = cal.extract_graph_metrics(sample_graph)
  assert metrics["active_param_count_excl_embedding"] == 36_625_603_584
  assert metrics["active_param_count_incl_embedding"] == 37_552_282_624
  assert metrics["max_position_embeddings"] == 163840
  assert metrics["rope_theta"] == 10000.0
  assert metrics["kv_cache_kind"] == "mla_compressed"
  assert metrics["kv_cache_elems_per_token"] == 35_136
  assert metrics["kv_cache_bytes_per_token"] == 70_272
  assert metrics["kv_cache_fixed_state_bytes"] == 0
  assert metrics["index_size_mismatch_ratio"] == 1.988256
  assert metrics["extra_layer_count"] == 1

  baseline = {"text:decode": dict(metrics)}
  assert cal.compare_baseline(baseline, {"text:decode": dict(metrics)}) == []

  for field, bad_val in (
    ("active_param_count_excl_embedding", 36_625_603_585),
    ("kv_cache_elems_per_token", 35_137),
    ("index_size_mismatch_ratio", 1.988257),
    ("extra_layer_count", 0),
    ("max_position_embeddings", 131072),
  ):
    drifted = dict(metrics)
    drifted[field] = bad_val
    errs = cal.compare_baseline(baseline, {"text:decode": drifted})
    assert len(errs) == 1 and field in errs[0], f"expected drift on {field}, got {errs}"

  assert "--strict-export" in cal.build_validate_args("ir.json", allow_draft=False)
  assert "--strict-export" not in cal.build_validate_args("ir.json", allow_draft=True)

  # T85: `--suite modelscope` isolates ModelScope cases without polluting HF `smoke`/`full`.
  parsed_ms = cal.parse_args(["--suite", "modelscope"])
  assert parsed_ms.suite == "modelscope"
  sample_cases = [
    {"id": "hf_s", "suite": "smoke", "modality": "llm"},
    {"id": "hf_f", "suite": "full", "modality": "llm"},
    {"id": "hf_g", "suite": "gated", "modality": "diffusion"},
    {"id": "ms_1", "suite": "modelscope", "modality": "diffusion"},
  ]
  assert [
    c["id"] for c in cal.select_cases(sample_cases, suite="smoke", modalities=None, case_ids=None)
  ] == ["hf_s"]
  assert [
    c["id"] for c in cal.select_cases(sample_cases, suite="full", modalities=None, case_ids=None)
  ] == ["hf_s", "hf_f"]
  assert [
    c["id"]
    for c in cal.select_cases(sample_cases, suite="modelscope", modalities=None, case_ids=None)
  ] == ["ms_1"]
  assert [
    c["id"] for c in cal.select_cases(sample_cases, suite="all", modalities=None, case_ids=None)
  ] == [
    "hf_s",
    "hf_f",
    "hf_g",
    "ms_1",
  ]


def test_calibrate_script_token_detection_and_unapproved_gated_skip(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  script_path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py"
  spec = importlib.util.spec_from_file_location("llm_dag_tracer_calibrate_t94", script_path)
  assert spec is not None and spec.loader is not None
  cal = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(cal)

  for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_READ_TOKEN"):
    monkeypatch.delenv(var, raising=False)
  monkeypatch.setenv("HOME", str(tmp_path))
  assert cal.has_hf_auth() is False

  monkeypatch.setenv("HUGGINGFACE_HUB_READ_TOKEN", "hf_read_demo")
  assert cal.has_hf_auth() is True

  assert cal.is_gated_access_denied(
    "Access to model black-forest-labs/FLUX.1-schnell is restricted and you are not in the authorized list."
  )
  assert not cal.is_gated_access_denied("error: unrelated export failure")

  def _fake_403(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
      args=["llm-dag-tracer"],
      returncode=1,
      stdout="",
      stderr="Access to model org/gated is restricted and you are not in the authorized list.",
    )

  monkeypatch.setattr(cal, "run_cli", _fake_403)
  uncaptured = {
    "id": "g1",
    "repo": "org/gated",
    "modality": "diffusion",
    "suite": "gated",
    "baseline": None,
  }
  row_skip = cal.run_case(Path("/bin/true"), uncaptured, update_baseline=False, timeout=10.0)
  assert row_skip["status"] == "SKIP"

  locked = {
    "id": "g2",
    "repo": "org/gated",
    "modality": "diffusion",
    "suite": "gated",
    "baseline": {"text:prefill": {}},
  }
  row_fail = cal.run_case(Path("/bin/true"), locked, update_baseline=False, timeout=10.0)
  assert row_fail["status"] == "FAIL"


def test_calibrate_script_retries_transient_errors_and_enforces_strict_weights(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  """T107: calibrate.py retries transient network/timeout failures only and passes --strict-weights."""
  script_path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py"
  spec = importlib.util.spec_from_file_location("llm_dag_tracer_calibrate_t107", script_path)
  assert spec is not None and spec.loader is not None
  cal = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(cal)

  # 1. --strict-weights flag gating & --retries CLI default.
  assert "--strict-weights" in cal.build_validate_args(
    "ir.json", allow_draft=False, strict_weights=True
  )
  assert "--strict-weights" not in cal.build_validate_args(
    "ir.json", allow_draft=False, strict_weights=False
  )
  assert cal.parse_args([]).retries == 1
  assert cal.parse_args(["--retries", "3"]).retries == 3

  # 2. Transient classifier distinguishes network/gateway errors from deterministic failures.
  assert cal.is_transient_network_error("HfHubHTTPError: 503 Service Unavailable") is True
  assert cal.is_transient_network_error("HTTPError: 429 Too Many Requests") is True
  assert cal.is_transient_network_error("ReadTimeoutError: HTTPSConnectionPool timed out") is True
  assert cal.is_transient_network_error("ConnectionResetError: [Errno 54]") is True
  assert cal.is_transient_network_error("403 Client Error: restricted repo") is False
  assert cal.is_transient_network_error("ValueError: unsupported model_type") is False
  assert cal.is_transient_network_error("GraphIR integrity violation: cycle") is False

  # 3. Transient failure retries once and passes on attempt 2; validate receives --strict-weights.
  extract_calls = 0
  seen_validate_args: list[list[str]] = []
  fake_ir = tmp_path / "graph_ir.json"
  fake_ir.write_text("{}", encoding="utf-8")
  ok_manifest = {
    "graphs": [
      {
        "model_id": "org/flaky",
        "component": "text",
        "mode": "prefill",
        "export_strategy": "export_non_strict",
        "has_dynamic_dims": False,
        "folded": True,
        "original_num_layers": 2,
        "traced_num_layers": 1,
        "summary": {"num_ops": 10, "full_param_count": 1000, "full_flops": 2000},
        "safetensors": {"total_bytes": 2000, "missing_traced_weights_count": 0},
        "repo_kind": "transformers",
      }
    ],
    "files": {"ir": [str(fake_ir)]},
  }
  expected_metrics = cal.extract_graph_metrics(ok_manifest["graphs"][0])

  def _flaky_run_cli(
    _binary: Path, args: list[str], *, cwd: Path, timeout: float
  ) -> subprocess.CompletedProcess[str]:
    nonlocal extract_calls
    _ = (cwd, timeout)
    if args[0] == "inspect":
      assert "--atlas-summary" in args
      return subprocess.CompletedProcess(
        args=args,
        returncode=0,
        stdout=json.dumps({"graphs": ok_manifest["graphs"]}),
        stderr="",
      )
    if args[0] == "validate":
      seen_validate_args.append(list(args))
      return subprocess.CompletedProcess(
        args=args,
        returncode=0,
        stdout=json.dumps(
          {
            "valid": True,
            "has_dynamic_dims": False,
            "model_id": "org/flaky",
            "component": "text",
            "mode": "prefill",
          }
        ),
        stderr="",
      )
    extract_calls += 1
    if extract_calls == 1:
      raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)
    return subprocess.CompletedProcess(
      args=args, returncode=0, stdout=json.dumps(ok_manifest), stderr=""
    )

  monkeypatch.setattr(cal, "run_cli", _flaky_run_cli)
  case_ok = {
    "id": "flaky_llm",
    "repo": "org/flaky",
    "modality": "llm",
    "suite": "smoke",
    "max_missing_weights": 0,
    "baseline": {"text:prefill": expected_metrics},
  }
  row_ok = cal.run_case(
    Path("/bin/true"),
    case_ok,
    update_baseline=False,
    timeout=10.0,
    retries=1,
    retry_backoff_s=0.0,
  )
  assert row_ok["status"] == "PASS"
  assert extract_calls == 2
  assert row_ok["attempts"] == 2
  assert seen_validate_args and "--strict-weights" in seen_validate_args[0]
  assert cal.report_repo("/Users/alice/private") == "local-model"
  assert cal.report_repo("https://hf_secret@example.org/repo") == "local-model"
  assert cal.report_repo("modelscope:org/model") == "modelscope:org/model"

  # Invalid manifests must never replace a recorded baseline.
  for model_id, mode in (("org/flaky", "prefill"), ("org/unrelated", "decode")):
    ok_manifest["graphs"].append(dict(ok_manifest["graphs"][0], model_id=model_id, mode=mode))
    row = cal.run_case(Path("/bin/true"), case_ok, update_baseline=True, timeout=10.0)
    assert row["status"] == "FAIL"
    assert case_ok["baseline"] == {"text:prefill": expected_metrics}
    ok_manifest["graphs"].pop()

  # 4. Deterministic non-transient extract error is NEVER retried.
  det_calls = 0

  def _det_fail_cli(
    _binary: Path, args: list[str], *, cwd: Path, timeout: float
  ) -> subprocess.CompletedProcess[str]:
    nonlocal det_calls
    _ = (cwd, timeout)
    det_calls += 1
    return subprocess.CompletedProcess(
      args=args, returncode=1, stdout="", stderr="ValueError: unsupported architecture"
    )

  monkeypatch.setattr(cal, "run_cli", _det_fail_cli)
  row_det = cal.run_case(
    Path("/bin/true"),
    case_ok,
    update_baseline=False,
    timeout=10.0,
    retries=2,
    retry_backoff_s=0.0,
  )
  assert row_det["status"] == "FAIL"
  assert det_calls == 1

  # 5. Baseline drift is NEVER retried (extract succeeds once, comparison fails deterministically).
  drift_calls = 0

  def _drift_cli(
    _binary: Path, args: list[str], *, cwd: Path, timeout: float
  ) -> subprocess.CompletedProcess[str]:
    nonlocal drift_calls
    _ = (cwd, timeout)
    if args[0] in ("validate", "inspect"):
      return _flaky_run_cli(_binary, args, cwd=cwd, timeout=timeout)
    drift_calls += 1
    return subprocess.CompletedProcess(
      args=args, returncode=0, stdout=json.dumps(ok_manifest), stderr=""
    )

  monkeypatch.setattr(cal, "run_cli", _drift_cli)
  drifted_base = dict(expected_metrics)
  drifted_base["num_ops"] = 999
  case_drift = dict(case_ok, baseline={"text:prefill": drifted_base})
  row_drift = cal.run_case(
    Path("/bin/true"),
    case_drift,
    update_baseline=False,
    timeout=10.0,
    retries=2,
    retry_backoff_s=0.0,
  )
  assert row_drift["status"] == "FAIL"
  assert drift_calls == 1
  assert any("num_ops" in err for err in row_drift["errors"])


def test_all_estimate_op_flops_branches_against_flop_counter_mode() -> None:
  from llm_dag_tracer.schema import TensorSpec

  class _FnMod(torch.nn.Module):
    def __init__(self, fn: Any) -> None:
      super().__init__()
      self.fn = fn

    def forward(self, *args: torch.Tensor) -> torch.Tensor:
      return self.fn(*args)

  class _LstmMod(torch.nn.Module):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
      super().__init__()
      self.lstm = torch.nn.LSTM(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return self.lstm(x)[0]

  fm_cases: list[tuple[str, torch.nn.Module, tuple[torch.Tensor, ...]]] = [
    ("linear_bias", torch.nn.Linear(16, 24, bias=True), (torch.zeros(2, 5, 16),)),
    ("linear_nobias", torch.nn.Linear(16, 24, bias=False), (torch.zeros(2, 5, 16),)),
    ("mm_2d", _FnMod(torch.mm), (torch.zeros(4, 16), torch.zeros(16, 8))),
    ("addmm_2d", _FnMod(torch.addmm), (torch.zeros(8), torch.zeros(4, 16), torch.zeros(16, 8))),
    ("bmm_3d", _FnMod(torch.bmm), (torch.zeros(3, 4, 16), torch.zeros(3, 16, 8))),
    (
      "baddbmm_3d",
      _FnMod(torch.baddbmm),
      (torch.zeros(3, 4, 8), torch.zeros(3, 4, 16), torch.zeros(3, 16, 8)),
    ),
    ("matmul_4d", _FnMod(torch.matmul), (torch.zeros(2, 3, 4, 16), torch.zeros(2, 1, 16, 8))),
    ("matmul_1d_2d", _FnMod(torch.matmul), (torch.zeros(16), torch.zeros(16, 8))),
    ("matmul_1d_3d", _FnMod(torch.matmul), (torch.zeros(16), torch.zeros(2, 16, 8))),
    (
      "einsum_bcast",
      _FnMod(lambda a, b: torch.einsum("...ik,...kj->...ij", a, b)),
      (torch.zeros(2, 1, 4, 12), torch.zeros(1, 3, 12, 6)),
    ),
    (
      "sdpa_gqa_asym",
      _FnMod(
        lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=True)
      ),
      (torch.zeros(2, 4, 6, 16), torch.zeros(2, 2, 10, 16), torch.zeros(2, 2, 10, 8)),
    ),
    (
      "sdpa_causal",
      _FnMod(
        lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
      ),
      (torch.zeros(2, 4, 6, 16), torch.zeros(2, 4, 6, 16), torch.zeros(2, 4, 6, 16)),
    ),
    (
      "conv1d_grp2",
      torch.nn.Conv1d(8, 12, kernel_size=3, stride=2, padding=1, groups=2),
      (torch.zeros(2, 8, 15),),
    ),
    (
      "conv2d_grp2",
      torch.nn.Conv2d(8, 12, kernel_size=3, stride=2, padding=1, groups=2),
      (torch.zeros(2, 8, 12, 10),),
    ),
    (
      "conv3d_grp2",
      torch.nn.Conv3d(4, 6, kernel_size=(2, 3, 3), stride=2, padding=(0, 1, 1), groups=2),
      (torch.zeros(1, 4, 4, 8, 8),),
    ),
    (
      "convt1d_pad_grp2",
      torch.nn.ConvTranspose1d(8, 12, kernel_size=4, stride=2, padding=1, groups=2),
      (torch.zeros(2, 8, 10),),
    ),
    (
      "convt2d_pad_grp2",
      torch.nn.ConvTranspose2d(
        8, 12, kernel_size=4, stride=2, padding=1, output_padding=1, groups=2
      ),
      (torch.zeros(2, 8, 6, 5),),
    ),
    (
      "convt3d_pad_grp2",
      torch.nn.ConvTranspose3d(
        4, 6, kernel_size=(2, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1), groups=2
      ),
      (torch.zeros(1, 4, 3, 4, 4),),
    ),
    ("lstm_1l", _LstmMod(16, 32, num_layers=1), (torch.zeros(5, 2, 16),)),
    ("lstm_1l_nobias", _LstmMod(16, 32, num_layers=1, bias=False), (torch.zeros(5, 2, 16),)),
    ("lstm_2l_bf", _LstmMod(16, 32, num_layers=2, batch_first=True), (torch.zeros(2, 5, 16),)),
    ("lstm_2l_bi", _LstmMod(16, 32, num_layers=2, bidirectional=True), (torch.zeros(5, 2, 16),)),
    ("lstm_2l_proj", _LstmMod(16, 32, num_layers=2, proj_size=12), (torch.zeros(5, 2, 16),)),
    ("lstm_unbatched_2d", _LstmMod(16, 32, num_layers=2), (torch.zeros(5, 16),)),
  ]
  for name, mod, inputs in fm_cases:
    mod.eval()
    expected = _cpu_flop_count(mod, *inputs)
    assert expected > 0, f"{name}: FlopCounterMode returned 0"
    meta_mod = mod.to("meta")
    meta_inputs = tuple(torch.empty_like(t, device="meta") for t in inputs)
    ir_mod = trace_nn_module(meta_mod, meta_inputs, model_id=name, granularity="module")
    ir_aten = trace_nn_module(meta_mod, meta_inputs, model_id=name, granularity="aten")
    assert ir_mod.summary.full_flops == expected, (
      f"{name} (module): {ir_mod.summary.full_flops} != {expected}"
    )
    assert ir_aten.summary.full_flops == expected, (
      f"{name} (aten): {ir_aten.summary.full_flops} != {expected}"
    )

  # Vector-dot / matrix-vector matmul forms are omitted by FlopCounterMode (dot/mv); verify analytic 2*MACs.
  for name, a_shape, b_shape, expected in (
    ("matmul_1d_1d", (16,), (16,), 2 * 16),
    ("matmul_2d_1d", (4, 16), (16,), 2 * 4 * 16),
    ("matmul_3d_1d", (2, 4, 16), (16,), 2 * 2 * 4 * 16),
  ):
    mod = _FnMod(torch.matmul).eval().to("meta")
    meta_in = (torch.empty(a_shape, device="meta"), torch.empty(b_shape, device="meta"))
    ir = trace_nn_module(mod, meta_in, model_id=name, granularity="aten")
    assert ir.summary.full_flops == expected, f"{name}: {ir.summary.full_flops} != {expected}"

  # Dynamic (-1) dimensions must fail safe to 0 FLOPs rather than negative products.
  dyn_in = [
    TensorSpec(name="x", shape=[-1, 2, 16], dtype="float32", role="activation"),
    TensorSpec(name="hx", shape=[1, 2, 32], dtype="float32", role="activation"),
    TensorSpec(name="cx", shape=[1, 2, 32], dtype="float32", role="activation"),
    TensorSpec(name="w_ih", shape=[128, 16], dtype="float32", role="weight"),
    TensorSpec(name="w_hh", shape=[128, 32], dtype="float32", role="weight"),
  ]
  dyn_out = [TensorSpec(name="y", shape=[-1, 2, 32], dtype="float32", role="activation")]
  assert _estimate_op_flops("aten.lstm.input", dyn_in, dyn_out) == 0
  dyn_w_in = [
    TensorSpec(name="x", shape=[5, 2, 16], dtype="float32", role="activation"),
    TensorSpec(name="hx", shape=[1, 2, 32], dtype="float32", role="activation"),
    TensorSpec(name="cx", shape=[1, 2, 32], dtype="float32", role="activation"),
    TensorSpec(name="w_ih", shape=[-1, 16], dtype="float32", role="weight"),
  ]
  static_out = [TensorSpec(name="y", shape=[5, 2, 32], dtype="float32", role="activation")]
  assert _estimate_op_flops("aten.lstm.input", dyn_w_in, static_out) == 0
  assert (
    _estimate_op_flops(
      "aten.matmul.default",
      [
        TensorSpec(name="a", shape=[-1], dtype="float32"),
        TensorSpec(name="b", shape=[-1, 8], dtype="float32"),
      ],
      [TensorSpec(name="y", shape=[8], dtype="float32")],
    )
    == 0
  )

  # Linux x86_64 routes nn.LSTM to fused oneDNN (lstm_mkldnn_stub) unless mkldnn is disabled,
  # making FlopCounterMode return 0; guard that _cpu_flop_count disables & restores it cleanly.
  orig_mkldnn = torch.backends.mkldnn.enabled
  torch.backends.mkldnn.enabled = True
  try:
    seen_mkldnn: list[bool] = []
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      _cpu_flop_count(lambda: seen_mkldnn.append(bool(torch.backends.mkldnn.enabled)))
    assert seen_mkldnn == [False]
    assert torch.backends.mkldnn.enabled is True
    assert not caught

    def _boom() -> None:
      raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
      _cpu_flop_count(_boom)
    assert torch.backends.mkldnn.enabled is True
  finally:
    torch.backends.mkldnn.enabled = orig_mkldnn


def test_sweep_transformers_subprocess_and_fold_parity(tmp_path: Path) -> None:
  script_path = Path(__file__).resolve().parents[1] / "scripts" / "sweep_transformers.py"
  spec = importlib.util.spec_from_file_location("llm_dag_tracer_sweep", script_path)
  assert spec is not None and spec.loader is not None
  sweep = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(sweep)

  parsed = sweep.parse_args(
    [
      "--family",
      "vision",
      "--subprocess",
      "--workers",
      "2",
      "--check-fold-parity",
      "--parity-max-layers",
      "16",
      "--limit",
      "2",
    ]
  )
  assert parsed.subprocess is True
  assert parsed.workers == 2
  assert parsed.check_fold_parity is True
  assert parsed.parity_max_layers == 16

  # Run 2 real lightweight vision archs end-to-end in isolated child processes with fold parity.
  out_json = tmp_path / "sweep.json"
  out_md = tmp_path / "sweep.md"
  rc = sweep.main(
    [
      "--family",
      "vision",
      "--granularity",
      "module",
      "--subprocess",
      "--workers",
      "2",
      "--check-fold-parity",
      "--parity-max-layers",
      "12",
      "--limit",
      "2",
      "--report-json",
      str(out_json),
      "--report-md",
      str(out_md),
    ]
  )
  assert rc == 0
  report = json.loads(out_json.read_text(encoding="utf-8"))
  summary = report["summary"]
  assert summary["total"] == 2
  assert summary["crashes"] == 0
  assert summary["fold_parity"]["mismatches"] == 0
  assert summary["fold_parity"]["checked"] >= 1
  for row in report["results"]:
    if row["status"] == "PASS" and row.get("fold_parity_status") == "OK":
      assert row["param_diff"] == 0
      assert row["flops_diff"] == 0

  # Reverse-validate crash classification and fold-parity mismatch markdown rendering.
  crash_row, crash_cluster = sweep._parse_worker_subprocess_result(
    "mock_crash", "MockCrashModel", returncode=-5, stdout="", elapsed_s=0.12
  )
  assert crash_row["status"] == "UNSUPPORTED_OP"
  assert crash_row["crashed"] is True
  assert "-5" in crash_row["error"]
  assert crash_cluster == "SubprocessCrash: worker exited with code -5"

  fake_report = {
    "summary": {
      "family": "causal-lm",
      "mode": "prefill",
      "component": "auto",
      "granularity": "module",
      "fold_layers": True,
      "seq_len": 8,
      "transformers_version": "5.0",
      "torch_version": "2.0",
      "total": 1,
      "pass": 1,
      "export_non_strict": 1,
      "draft_export": 0,
      "dynamic_dims": 0,
      "need_config_field": 0,
      "unsupported_op": 0,
      "crashes": 0,
      "unique_ops": 1,
      "elapsed_s": 0.5,
      "fold_parity": {"checked": 1, "ok": 0, "mismatches": 1, "errors": 0, "skipped": 0},
    },
    "failure_clusters": [],
    "op_distribution": [{"op": "nn.Linear", "arch_count": 1, "total_nodes": 4}],
    "results": [
      {
        "model_type": "mock_drift",
        "class_name": "MockDriftModel",
        "status": "PASS",
        "folded": True,
        "original_num_layers": 4,
        "traced_num_layers": 1,
        "fold_parity_status": "MISMATCH",
        "param_diff": 64,
        "flops_diff": -1024,
      }
    ],
  }
  md = sweep.render_markdown(fake_report)
  assert "Fold Parity" in md
  assert "`mock_drift`" in md
  assert "+64" in md and "-1024" in md

  # T89: inventory helpers dynamically include all SUPPORTED_LEROBOT_POLICIES and aten.lstm.input.
  from llm_dag_tracer.lerobot_loader import SUPPORTED_LEROBOT_POLICIES

  lerobot_md = sweep._format_lerobot_policies_md()
  for policy in SUPPORTED_LEROBOT_POLICIES:
    assert f"`{policy}`" in lerobot_md
  assert sweep._has_analytic_flops("aten.lstm.input") == "Yes"
  assert sweep._classify_op("aten.lstm.input") != "Other"


def test_offline_real_style_config_fixtures_fold_parity_and_invariants() -> None:
  from llm_dag_tracer.meta_loader import resolve_builtin_arch_config

  fixtures_dir = Path(__file__).resolve().parent / "fixtures" / "configs"
  cases: list[tuple[str, str, tuple[str, ...]]] = [
    ("deepseek_v2.json", "causal-lm", ("prefill", "decode")),
    ("lfm2_moe.json", "causal-lm", ("prefill", "decode")),
    ("nemotron.json", "causal-lm", ("prefill", "decode")),
    ("dots1.json", "causal-lm", ("prefill", "decode")),
    ("esm.json", "masked-lm", ("prefill",)),
    ("glm4v.json", "vlm", ("prefill", "decode")),
    ("glm4v_moe.json", "vlm", ("prefill", "decode")),
    ("qwen3_omni_moe_thinker.json", "vlm", ("prefill", "decode")),
  ]
  assert {p.name for p in fixtures_dir.glob("*.json")} == {c[0] for c in cases}

  for fname, family, modes in cases:
    cfg_path = fixtures_dir / fname
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    mt = raw["model_type"]

    # Confirm the fixture exists specifically for an upstream zero-arg Config() omission.
    with pytest.raises(Exception):  # noqa: B017
      default_cfg, _ = resolve_builtin_arch_config(mt, family=family)  # type: ignore[arg-type]
      trace_model(default_cfg, component="auto", mode="prefill", seq_len=8, enrich=False)

    for mode in modes:
      ir_folded = trace_model(
        cfg_path,
        component="auto",
        mode=mode,  # type: ignore[arg-type]
        seq_len=8,
        cache_len=8,
        fold_layers=True,
        enrich=False,
      )
      ir_unfolded = trace_model(
        cfg_path,
        component="auto",
        mode=mode,  # type: ignore[arg-type]
        seq_len=8,
        cache_len=8,
        fold_layers=False,
        enrich=False,
      )
      assert ir_folded.trace.export_strategy == "export_non_strict", f"{fname}:{mode}"
      assert not any(-1 in t.shape for n in ir_folded.nodes for t in n.outputs), f"{fname}:{mode}"
      assert ir_folded.layer_folding.folded is True, f"{fname}:{mode} expected layer folding"
      assert ir_folded.summary.full_param_count == ir_unfolded.summary.full_param_count, (
        f"{fname}:{mode} param drift"
      )
      assert ir_folded.summary.full_flops == ir_unfolded.summary.full_flops, (
        f"{fname}:{mode} flops drift"
      )
      assert ir_folded.summary.full_flops > 0, f"{fname}:{mode} zero flops"
      pb = ir_folded.summary.param_breakdown
      assert pb is not None and pb.total() == ir_folded.summary.full_param_count, f"{fname}:{mode}"
      assert all(n.repeat_count is None or n.repeat_count >= 1 for n in ir_folded.nodes)
      assert (
        sum(n.flops * (n.repeat_count or 1) for n in ir_folded.nodes)
        == ir_folded.summary.full_flops
      ), f"{fname}:{mode} repeat_count FLOPs conservation"
      if mode == "decode":
        assert ir_folded.summary.kv_cache is not None, f"{fname}:decode missing kv_cache"
