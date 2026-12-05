"""Tests for zero-weight Diffusers pipeline loading, folding, and multi-modality tracing."""

from __future__ import annotations

import json
from pathlib import Path

from llm_dag_tracer.diffusers_loader import (
  list_diffusers_traceable_components,
  plan_diffusers_layer_folding,
  prepare_diffusers_config_dict,
  prepare_diffusers_model,
)
from llm_dag_tracer.repo_probe import (
  RepoProbeResult,
  format_missing_diffusers_error,
  probe_repository,
)
from llm_dag_tracer.schema import GraphIR
from llm_dag_tracer.tracer import _export_program, _extract_graph_ir


def _run_prepared(prepared, *, seq_len: int = 8, fold_layers: bool = True) -> GraphIR:
  ep, strategy, warnings = _export_program(prepared)
  return _extract_graph_ir(
    ep,
    prepared,
    mode="prefill",
    granularity="module",
    batch_size=1,
    seq_len=seq_len,
    cache_len=0,
    fold_layers=fold_layers,
    export_strategy=strategy,
    warnings=warnings,
  )


def _assert_all_static_shapes(ir: GraphIR) -> None:
  for node in ir.nodes:
    for t in (*node.inputs, *node.outputs):
      assert all(d >= 0 for d in t.shape), f"Dynamic dim in {node.label}: {t}"


def test_list_components_and_missing_diffusers_hint() -> None:
  comps = {
    "scheduler": "diffusers.FlowMatchEulerDiscreteScheduler",
    "tokenizer": "transformers.CLIPTokenizer",
    "tokenizer_2": "transformers.T5TokenizerFast",
    "text_encoder": "transformers.CLIPTextModel",
    "text_encoder_2": "transformers.T5EncoderModel",
    "transformer": "diffusers.FluxTransformer2DModel",
    "vae": "diffusers.AutoencoderKL",
  }
  assert list_diffusers_traceable_components(comps) == [
    "text_encoder",
    "text_encoder_2",
    "transformer",
    "vae_encoder",
    "vae_decoder",
  ]
  probe = RepoProbeResult(
    repo_kind="diffusers",
    source="org/fake-flux",
    is_local=False,
    local_dir=None,
    files=frozenset({"model_index.json"}),
    pipeline_class="FluxPipeline",
    diffusers_components=comps,
  )
  msg = format_missing_diffusers_error(probe)
  assert "FluxPipeline" in msg
  assert "llm-dag-tracer[diffusers]" in msg


def test_flux_dual_stream_mmdit_exact_folding_parity() -> None:
  cfg = {
    "patch_size": 1,
    "in_channels": 64,
    "out_channels": 64,
    "num_layers": 3,
    "num_single_layers": 5,
    "attention_head_dim": 16,
    "num_attention_heads": 4,
    "joint_attention_dim": 64,
    "pooled_projection_dim": 64,
    "guidance_embeds": True,
    "axes_dims_rope": [4, 6, 6],
  }
  folded_ir = _run_prepared(
    prepare_diffusers_config_dict(
      cfg,
      cls_name="FluxTransformer2DModel",
      height=128,
      width=128,
      seq_len=8,
      fold_layers=True,
    ),
    seq_len=8,
    fold_layers=True,
  )
  unfolded_ir = _run_prepared(
    prepare_diffusers_config_dict(
      cfg,
      cls_name="FluxTransformer2DModel",
      height=128,
      width=128,
      seq_len=8,
      fold_layers=False,
    ),
    seq_len=8,
    fold_layers=False,
  )
  assert folded_ir.trace.export_strategy == "export_non_strict"
  assert folded_ir.layer_folding.folded is True
  assert folded_ir.layer_folding.original_num_layers == 8
  assert folded_ir.layer_folding.traced_num_layers == 2
  assert [m.repeat_count for m in folded_ir.layer_folding.mappings] == [3, 5]
  assert folded_ir.inputs[0].shape == [1, 64, 64]
  assert folded_ir.summary.full_param_count == unfolded_ir.summary.full_param_count
  assert folded_ir.summary.full_flops == unfolded_ir.summary.full_flops
  assert folded_ir.summary.full_flops > 0
  _assert_all_static_shapes(folded_ir)


def test_sd3_dual_attention_and_final_layer_exact_folding_parity() -> None:
  cfg = {
    "sample_size": 16,
    "patch_size": 2,
    "in_channels": 16,
    "out_channels": 16,
    "num_layers": 6,
    "attention_head_dim": 16,
    "num_attention_heads": 4,
    "joint_attention_dim": 64,
    "caption_projection_dim": 64,
    "pooled_projection_dim": 64,
    "dual_attention_layers": [0, 1, 2],
  }
  traced_cfg, folding = plan_diffusers_layer_folding(
    cfg, "SD3Transformer2DModel", fold_layers=True
  )
  # 3 dual + 2 joint + 1 final (context_pre_only=True) -> 3 representative layers.
  assert traced_cfg["num_layers"] == 3
  assert traced_cfg["dual_attention_layers"] == [0]
  assert [m.repeat_count for m in folding.mappings] == [3, 2, 1]

  folded_ir = _run_prepared(
    prepare_diffusers_config_dict(
      cfg, cls_name="SD3Transformer2DModel", seq_len=8, fold_layers=True
    ),
    fold_layers=True,
  )
  unfolded_ir = _run_prepared(
    prepare_diffusers_config_dict(
      cfg, cls_name="SD3Transformer2DModel", seq_len=8, fold_layers=False
    ),
    fold_layers=False,
  )
  assert folded_ir.trace.export_strategy == "export_non_strict"
  assert folded_ir.summary.full_param_count == unfolded_ir.summary.full_param_count
  assert folded_ir.summary.full_flops == unfolded_ir.summary.full_flops
  _assert_all_static_shapes(folded_ir)


def test_image_diffusion_unet_dit_vae_controlnet_and_hw_sizing() -> None:
  # SDXL UNet with custom height/width (256x192 -> 32x24 latent).
  sdxl_cfg = {
    "sample_size": 16,
    "in_channels": 4,
    "out_channels": 4,
    "block_out_channels": [32, 64],
    "down_block_types": ["DownBlock2D", "CrossAttnDownBlock2D"],
    "up_block_types": ["CrossAttnUpBlock2D", "UpBlock2D"],
    "layers_per_block": 1,
    "cross_attention_dim": 64,
    "attention_head_dim": [4, 8],
    "addition_embed_type": "text_time",
    "addition_time_embed_dim": 16,
    "projection_class_embeddings_input_dim": 128,
  }
  sdxl_ir = _run_prepared(
    prepare_diffusers_config_dict(
      sdxl_cfg,
      cls_name="UNet2DConditionModel",
      component="unet",
      height=256,
      width=192,
      seq_len=8,
    )
  )
  assert sdxl_ir.inputs[0].shape == [1, 4, 32, 24]
  assert sdxl_ir.outputs[0].shape == [1, 4, 32, 24]
  assert sdxl_ir.summary.op_counts.get("nn.Conv2d", 0) > 0
  assert sdxl_ir.summary.full_flops > 0
  _assert_all_static_shapes(sdxl_ir)

  # Sana, PixArt, QwenImage DiTs.
  sana_cfg = {
    "in_channels": 32,
    "out_channels": 32,
    "num_attention_heads": 4,
    "attention_head_dim": 16,
    "num_layers": 3,
    "num_cross_attention_heads": 4,
    "cross_attention_head_dim": 16,
    "cross_attention_dim": 64,
    "caption_channels": 64,
    "sample_size": 8,
    "patch_size": 1,
  }
  sana_f = _run_prepared(
    prepare_diffusers_config_dict(sana_cfg, cls_name="SanaTransformer2DModel", fold_layers=True)
  )
  sana_u = _run_prepared(
    prepare_diffusers_config_dict(sana_cfg, cls_name="SanaTransformer2DModel", fold_layers=False),
    fold_layers=False,
  )
  assert sana_f.summary.full_param_count == sana_u.summary.full_param_count
  assert sana_f.summary.full_flops == sana_u.summary.full_flops
  _assert_all_static_shapes(sana_f)

  pix_cfg = {
    "num_attention_heads": 4,
    "attention_head_dim": 16,
    "in_channels": 4,
    "out_channels": 8,
    "num_layers": 2,
    "caption_channels": 64,
    "cross_attention_dim": 64,
    "sample_size": 8,
    "patch_size": 2,
  }
  pix_ir = _run_prepared(
    prepare_diffusers_config_dict(pix_cfg, cls_name="PixArtTransformer2DModel", fold_layers=True)
  )
  assert pix_ir.layer_folding.original_num_layers == 2
  assert pix_ir.outputs[0].shape == [1, 8, 8, 8]
  _assert_all_static_shapes(pix_ir)

  qi_cfg = {
    "patch_size": 2,
    "in_channels": 64,
    "out_channels": 16,
    "num_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 4,
    "joint_attention_dim": 64,
    "axes_dims_rope": [4, 6, 6],
  }
  qi_ir = _run_prepared(
    prepare_diffusers_config_dict(
      qi_cfg, cls_name="QwenImageTransformer2DModel", height=64, width=64, seq_len=8
    )
  )
  assert qi_ir.inputs[0].shape == [1, 16, 64]
  assert qi_ir.layer_folding.original_num_layers == 2
  _assert_all_static_shapes(qi_ir)

  # AutoencoderKL encode/decode + ControlNetModel.
  vae_cfg = {
    "in_channels": 3,
    "out_channels": 3,
    "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
    "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
    "block_out_channels": [32, 64],
    "layers_per_block": 1,
    "latent_channels": 4,
    "norm_num_groups": 8,
    "sample_size": 64,
  }
  vae_enc = _run_prepared(
    prepare_diffusers_config_dict(
      vae_cfg, cls_name="AutoencoderKL", component="vae_encoder", vae_role="encode"
    )
  )
  vae_dec = _run_prepared(
    prepare_diffusers_config_dict(
      vae_cfg, cls_name="AutoencoderKL", component="vae_decoder", vae_role="decode"
    )
  )
  assert vae_enc.inputs[0].shape == [1, 3, 64, 64]
  assert vae_enc.outputs[0].shape == [1, 8, 32, 32]
  assert vae_dec.inputs[0].shape == [1, 4, 32, 32]
  assert vae_dec.outputs[0].shape == [1, 3, 64, 64]
  _assert_all_static_shapes(vae_enc)
  _assert_all_static_shapes(vae_dec)

  cn_cfg = {
    "in_channels": 4,
    "block_out_channels": [32, 64],
    "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
    "layers_per_block": 1,
    "cross_attention_dim": 64,
    "attention_head_dim": 8,
    "conditioning_embedding_out_channels": [16, 32],
    "sample_size": 16,
  }
  cn_ir = _run_prepared(
    prepare_diffusers_config_dict(cn_cfg, cls_name="ControlNetModel", component="controlnet")
  )
  assert cn_ir.outputs[0].shape == [1, 64, 8, 8]
  _assert_all_static_shapes(cn_ir)


def test_local_diffusers_pipeline_dir_text_encoder_and_unet(tmp_path: Path) -> None:
  (tmp_path / "model_index.json").write_text(
    json.dumps({
      "_class_name": "StableDiffusionPipeline",
      "scheduler": ["diffusers", "PNDMScheduler"],
      "tokenizer": ["transformers", "CLIPTokenizer"],
      "text_encoder": ["transformers", "CLIPTextModel"],
      "unet": ["diffusers", "UNet2DConditionModel"],
      "vae": ["diffusers", "AutoencoderKL"],
    }),
    encoding="utf-8",
  )
  (tmp_path / "text_encoder").mkdir()
  (tmp_path / "text_encoder" / "config.json").write_text(
    json.dumps({
      "model_type": "clip_text_model",
      "hidden_size": 64,
      "intermediate_size": 128,
      "num_hidden_layers": 3,
      "num_attention_heads": 4,
      "vocab_size": 256,
      "max_position_embeddings": 77,
    }),
    encoding="utf-8",
  )
  (tmp_path / "unet").mkdir()
  (tmp_path / "unet" / "config.json").write_text(
    json.dumps({
      "sample_size": 16,
      "in_channels": 4,
      "out_channels": 4,
      "block_out_channels": [32, 64],
      "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
      "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
      "layers_per_block": 1,
      "cross_attention_dim": 64,
      "attention_head_dim": 8,
    }),
    encoding="utf-8",
  )
  probe = probe_repository(tmp_path)
  assert probe.repo_kind == "diffusers"
  assert probe.pipeline_class == "StableDiffusionPipeline"

  te_prep, te_sub = prepare_diffusers_model(probe, component="text_encoder", seq_len=16)
  assert te_sub == "text_encoder"
  te_ir = _run_prepared(te_prep, seq_len=16)
  assert te_ir.layer_folding.original_num_layers == 3
  assert te_ir.layer_folding.traced_num_layers == 1
  assert te_ir.outputs[0].shape == [1, 16, 64]
  _assert_all_static_shapes(te_ir)

  un_prep, un_sub = prepare_diffusers_model(probe, component="auto", seq_len=16)
  assert un_sub == "unet"
  un_ir = _run_prepared(un_prep, seq_len=16)
  assert un_ir.outputs[0].shape == [1, 4, 16, 16]
  _assert_all_static_shapes(un_ir)
