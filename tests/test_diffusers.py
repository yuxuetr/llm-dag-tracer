"""Tests for zero-weight Diffusers pipeline loading, folding, and multi-modality tracing."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest
from diffusion_numerics import AUDIO_CONFIG, WAN_IMAGE

from llm_dag_tracer import (
  diffusers_loader,
  extract_components,
  extract_graph,
)
from llm_dag_tracer.cli import main as cli_main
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


def _run_prepared(
  prepared, *, batch_size: int = 1, seq_len: int = 8, fold_layers: bool = True
) -> GraphIR:
  ep, strategy, warnings = _export_program(prepared)
  return _extract_graph_ir(
    ep,
    prepared,
    mode="prefill",
    granularity="module",
    batch_size=batch_size,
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


def test_layer_counts_and_method_binding():
  import torch

  for key in ("num_layers", "num_single_layers"):
    with pytest.raises(TypeError, match=key):
      plan_diffusers_layer_folding({key: True}, "FluxTransformer2DModel", fold_layers=True)
  _, plan = plan_diffusers_layer_folding(
    {"num_single_layers": 3}, "FluxTransformer2DModel", fold_layers=True
  )
  assert plan.original_num_layers == 3 and plan.mappings[0].repeat_count == 3
  module = torch.nn.Module()
  with pytest.raises(TypeError, match="decode"):
    diffusers_loader._KwargsForwardWrapper(module, ["x"], method="decode")(torch.ones(1))
  module.register_buffer("encode", torch.ones(1))
  with pytest.raises(TypeError, match="encode"):
    diffusers_loader._KwargsForwardWrapper(module, ["x"], method="encode")(torch.ones(1))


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
  traced_cfg, folding = plan_diffusers_layer_folding(cfg, "SD3Transformer2DModel", fold_layers=True)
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


@pytest.mark.parametrize(
  "size,flag,enabled,dtype",
  [
    (128, None, True, "float32"),
    (8, True, True, "bfloat16"),
    (128, False, False, "float32"),
    (8, None, False, "float32"),
  ],
)
def test_pixart_size_conditions(size, flag, enabled, dtype):
  import torch
  from diffusion_numerics import CONFIG

  from llm_dag_tracer.semantics import check_paths

  diffusers = pytest.importorskip("diffusers")
  cfg = dict(CONFIG, sample_size=size, num_attention_heads=6, cross_attention_dim=48)
  if flag is not None:
    cfg["use_additional_conditions"] = flag
  with torch.device("meta"):
    reference = diffusers.PixArtTransformer2DModel(**cfg).eval()
    if dtype == "bfloat16":
      reference.bfloat16()
    assert reference.use_additional_conditions is enabled
    shapes = {"hidden_states": [2, 4, 8, 12], "encoder_hidden_states": [2, 5, 24], "timestep": [2]}
    if enabled:
      shapes.update(resolution=[2, 2], aspect_ratio=[2, 1])
    inputs = {k: torch.empty(s, dtype=getattr(torch, dtype)) for k, s in shapes.items()}
    extra = {k: inputs.pop(k) for k in ("resolution", "aspect_ratio")} if enabled else None
    output = reference(**inputs, added_cond_kwargs=extra).sample
  count = sum(p.numel() for p in reference.parameters())
  graphs = []
  for fold in (True, False):
    prepared = prepare_diffusers_config_dict(
      dict(cfg, _class_name="PixArtTransformer2DModel"),
      cls_name="Transformer2DModel",
      batch_size=2,
      seq_len=5,
      height=64,
      width=96,
      dtype_override=dtype,
      fold_layers=fold,
    )
    assert prepared.input_names == list(shapes)
    graph = _run_prepared(prepared, batch_size=2, seq_len=5, fold_layers=fold)
    assert graph.layer_folding.folded is fold
    assert graph.trace.export_strategy == "export_non_strict"
    assert {t.name: t.shape for t in graph.inputs} == shapes
    assert all(t.dtype == dtype for t in graph.inputs)
    assert graph.outputs[0].shape == list(output.shape) == [2, 8, 8, 12]
    assert graph.summary.full_param_count == count
    assert check_paths(graph)["diffusion_conditioning"] == "match"
    graphs.append(graph)
  assert graphs[0].summary.full_flops == graphs[1].summary.traced_flops > 0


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
  from llm_dag_tracer import verify

  (tmp_path / "model_index.json").write_text(
    json.dumps(
      {
        "_class_name": "StableDiffusionPipeline",
        "scheduler": ["diffusers", "PNDMScheduler"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "unet": ["diffusers", "UNet2DConditionModel"],
        "vae": ["diffusers", "AutoencoderKL"],
      }
    ),
    encoding="utf-8",
  )
  (tmp_path / "text_encoder").mkdir()
  (tmp_path / "text_encoder" / "config.json").write_text(
    json.dumps(
      {
        "model_type": "clip_text_model",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "vocab_size": 256,
        "max_position_embeddings": 77,
      }
    ),
    encoding="utf-8",
  )
  (tmp_path / "unet").mkdir()
  (tmp_path / "unet" / "config.json").write_text(
    json.dumps(
      {
        "sample_size": 16,
        "in_channels": 4,
        "out_channels": 4,
        "block_out_channels": [32, 64],
        "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
        "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
        "layers_per_block": 1,
        "cross_attention_dim": 64,
        "attention_head_dim": 8,
      }
    ),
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

  (tmp_path / "vae").mkdir()
  (tmp_path / "vae/config.json").write_text(
    json.dumps(
      {
        "_class_name": "AutoencoderKL",
        "block_out_channels": [32],
        "sample_size": 32,
      }
    )
  )
  graphs = [te_ir, un_ir]
  for role in ("vae_encoder", "vae_decoder"):
    prep, _ = prepare_diffusers_model(probe, component=role, height=32, width=32)
    graphs.append(_run_prepared(prep))
  files = {
    str(p.relative_to(tmp_path)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in tmp_path.rglob("*.json")
  }
  assert un_ir.model.resolved_class == "UNet2DConditionModel"
  assert te_ir.model.resolved_class == "CLIPTextModel"
  assert verify.diffusers_inventory(tmp_path, graphs, files)["status"] == "match"
  missing = verify.diffusers_inventory(tmp_path, graphs[1:], files)
  assert missing["differences"] == ["text_encoder"]
  un_ir.model.resolved_class = "FluxTransformer2DModel"
  assert verify.diffusers_inventory(tmp_path, graphs, files)["differences"] == ["unet"]
  un_ir.model.resolved_class = "UNet2DConditionModel"
  graphs[-1].summary.full_param_count += 1
  assert verify.diffusers_inventory(tmp_path, graphs, files)["differences"] == ["vae_decoder"]
  with pytest.raises(ValueError, match="model_index"):
    verify.diffusers_inventory(tmp_path / "unet", [un_ir], files)
  (tmp_path / "unet/config.json").write_text('{"_class_name": "FluxTransformer2DModel"}')
  with pytest.raises(ValueError, match="unet/config"):
    verify.diffusers_inventory(tmp_path, graphs, files)


@pytest.mark.parametrize(
  "requested,effective", [(1, 1), (3, 1), (4, 5), (5, 5), (7, 5), (8, 9), (9, 9)]
)
def test_wan_frame_rounding(requested, effective):
  cfg = {
    "num_attention_heads": 2,
    "attention_head_dim": 24,
    "text_dim": 64,
    "freq_dim": 32,
    "ffn_dim": 128,
    "num_layers": 2,
    "rope_max_seq_len": 128,
  }
  vae = {"base_dim": 16, "num_res_blocks": 1, "temperal_downsample": [False, True, True]}
  latent = (effective - 1) // 4 + 1
  for cls, config, role, count in (
    ("WanTransformer3DModel", cfg, "default", latent),
    ("AutoencoderKLWan", vae, "encode", effective),
    ("AutoencoderKLWan", vae, "decode", latent),
  ):
    assert role in ("default", "encode", "decode")
    prepared = prepare_diffusers_config_dict(
      config, cls_name=cls, num_frames=requested, vae_role=role, height=64, width=96
    )
    assert prepared.example_inputs[0].shape[2] == count
    expected = (
      []
      if requested == effective
      else [f"Wan adjusted {requested} requested frames to {effective}"]
    )
    assert prepared.warnings == expected


@pytest.mark.parametrize("length", [5, 496, 508, 511, 513, 520])
def test_wan_wrong_text_split(length):
  with pytest.raises(ValueError, match="512"):
    prepare_diffusers_config_dict(WAN_IMAGE, cls_name="WanTransformer3DModel", seq_len=length)


@pytest.mark.parametrize(
  "key,value",
  [
    ("image_dim", None),
    ("image_dim", 0),
    ("added_kv_proj_dim", 0),
    ("added_kv_proj_dim", 16),
    ("pos_embed_seq_len", 0),
    ("pos_embed_seq_len", 15),
  ],
)
def test_wan_incompatible_image_config(key, value):
  with pytest.raises(ValueError, match=key):
    prepare_diffusers_config_dict(
      {**WAN_IMAGE, key: value},
      cls_name="WanTransformer3DModel",
      seq_len=512,
    )


@pytest.mark.parametrize("field", ["pos_embed_seq_len", "image_dim", "added_kv_proj_dim"])
def test_wan_rejects_ignored_conditioning(monkeypatch, field):
  instantiate = diffusers_loader.instantiate_diffusers_model

  def ignored(cls, cfg, **kwargs):
    return instantiate(cls, {k: v for k, v in cfg.items() if k != field}, **kwargs)

  monkeypatch.setattr(diffusers_loader, "instantiate_diffusers_model", ignored)
  with pytest.raises(ValueError, match=field):
    prepare_diffusers_config_dict(
      dict(WAN_IMAGE, pos_embed_seq_len=14),
      cls_name="WanTransformer3DModel",
      seq_len=512,
    )


@pytest.mark.parametrize("batch,positions", [(1, None), (2, None), (1, 14), (2, 14)])
def test_wan_image_split(batch, positions):
  import torch

  diffusers = pytest.importorskip("diffusers")
  cfg = dict(WAN_IMAGE, pos_embed_seq_len=positions)
  image_shape = [2 * batch, 7, 20] if positions else [batch, 16, 20]
  with torch.device("meta"):
    reference = diffusers.WanTransformer3DModel(**cfg).eval()
  count = sum(p.numel() for p in reference.parameters())
  graphs = []
  for fold in (True, False):
    prepared = prepare_diffusers_config_dict(
      cfg,
      cls_name="WanTransformer3DModel",
      batch_size=batch,
      seq_len=512,
      height=32,
      width=48,
      num_frames=9,
      fold_layers=fold,
      dtype_override="float32",
    )
    assert prepared.input_names[-1] == "encoder_hidden_states_image"
    assert list(prepared.example_inputs[-1].shape) == image_shape
    assert any("16 synthetic image tokens" in w for w in prepared.warnings) is (positions is None)
    graph = _run_prepared(prepared, batch_size=batch, seq_len=512, fold_layers=fold)
    assert graph.trace.export_strategy == "export_non_strict"
    assert graph.summary.full_param_count == count
    assert graph.outputs[0].shape == [batch, 4, 3, 4, 6]
    assert graph.inputs[-1].shape == image_shape
    assert graph.layer_folding.folded is fold
    _assert_all_static_shapes(graph)
    for i in range(1 if fold else 2):
      for role in ("k", "v"):
        for key, tokens in [(f"to_{role}", 512), (f"add_{role}_proj", positions or 16)]:
          (node,) = [
            n for n in graph.nodes if n.namespace == f"blocks.{i}/attn2" and n.label == key
          ]
          assert node.inputs[0].shape == [batch, tokens, 32]
    graphs.append(graph)
  assert graphs[0].summary.full_flops == graphs[1].summary.traced_flops > 0


@pytest.mark.parametrize("image", [True, False])
def test_wan_without_added_kv_keeps_short_text(image):
  cfg = dict(WAN_IMAGE, image_dim=20 if image else None, added_kv_proj_dim=None)
  prepared = prepare_diffusers_config_dict(
    cfg, cls_name="WanTransformer3DModel", seq_len=5, height=32, width=48
  )
  assert len(prepared.example_inputs) == (4 if image else 3)
  assert prepared.example_inputs[2].shape == (1, 5, 24)
  assert prepared.wrapper(*prepared.example_inputs).shape == (1, 4, 2, 4, 6)


def test_video_diffusion_transformers_and_3d_vaes_with_folding_parity() -> None:
  # Wan 2.1 5D spacetime latent + 3D RoPE + exact folding parity.
  wan_cfg = {
    "patch_size": [1, 2, 2],
    "num_attention_heads": 4,
    "attention_head_dim": 24,
    "in_channels": 16,
    "out_channels": 16,
    "text_dim": 64,
    "freq_dim": 32,
    "ffn_dim": 128,
    "num_layers": 3,
    "rope_max_seq_len": 128,
  }
  wan_f = _run_prepared(
    prepare_diffusers_config_dict(
      wan_cfg,
      cls_name="WanTransformer3DModel",
      num_frames=9,
      height=64,
      width=64,
      seq_len=8,
      fold_layers=True,
    ),
    fold_layers=True,
  )
  wan_u = _run_prepared(
    prepare_diffusers_config_dict(
      wan_cfg,
      cls_name="WanTransformer3DModel",
      num_frames=9,
      height=64,
      width=64,
      seq_len=8,
      fold_layers=False,
    ),
    fold_layers=False,
  )
  assert wan_f.inputs[0].shape == [1, 16, 3, 8, 8]
  assert wan_f.outputs[0].shape == [1, 16, 3, 8, 8]
  assert wan_f.summary.full_param_count == wan_u.summary.full_param_count
  assert wan_f.summary.full_flops == wan_u.summary.full_flops
  assert wan_f.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(wan_f)

  # Wan 3D VAE encode/decode.
  wvae_cfg = {
    "base_dim": 16,
    "z_dim": 16,
    "dim_mult": [1, 2],
    "num_res_blocks": 1,
    "temperal_downsample": [True],
  }
  wvae_enc = _run_prepared(
    prepare_diffusers_config_dict(
      wvae_cfg,
      cls_name="AutoencoderKLWan",
      component="vae_encoder",
      vae_role="encode",
      num_frames=3,
      height=16,
      width=16,
    )
  )
  wvae_dec = _run_prepared(
    prepare_diffusers_config_dict(
      wvae_cfg,
      cls_name="AutoencoderKLWan",
      component="vae_decoder",
      vae_role="decode",
      num_frames=3,
      height=16,
      width=16,
    )
  )
  assert wvae_enc.inputs[0].shape == [1, 3, 3, 16, 16]
  assert wvae_dec.inputs[0].shape == [1, 16, 2, 8, 8]
  assert (
    wvae_dec.summary.op_counts.get("nn.Conv3d", 0)
    + wvae_dec.summary.op_counts.get("aten.conv3d.default", 0)
  ) > 0
  assert wvae_dec.summary.full_flops > 0
  _assert_all_static_shapes(wvae_enc)
  _assert_all_static_shapes(wvae_dec)

  # CogVideoX 3D RoPE + 3D VAE.
  cog_cfg = {
    "num_attention_heads": 4,
    "attention_head_dim": 16,
    "in_channels": 16,
    "out_channels": 16,
    "flip_sin_to_cos": True,
    "time_embed_dim": 32,
    "text_embed_dim": 64,
    "num_layers": 2,
    "sample_width": 8,
    "sample_height": 8,
    "sample_frames": 9,
    "patch_size": 2,
    "temporal_compression_ratio": 4,
    "max_text_seq_length": 8,
    "use_rotary_positional_embeddings": True,
  }
  cog_ir = _run_prepared(
    prepare_diffusers_config_dict(
      cog_cfg, cls_name="CogVideoXTransformer3DModel", seq_len=8, fold_layers=True
    )
  )
  assert cog_ir.inputs[0].shape == [1, 3, 16, 8, 8]
  assert cog_ir.layer_folding.original_num_layers == 2
  assert cog_ir.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(cog_ir)

  # HunyuanVideo dual-stream + single-stream exact folding parity!
  hy_cfg = {
    "in_channels": 16,
    "out_channels": 16,
    "num_attention_heads": 4,
    "attention_head_dim": 16,
    "num_layers": 2,
    "num_single_layers": 3,
    "num_refiner_layers": 1,
    "patch_size": 2,
    "patch_size_t": 1,
    "text_embed_dim": 64,
    "pooled_projection_dim": 64,
    "guidance_embeds": True,
    "rope_axes_dim": [4, 6, 6],
  }
  hy_f = _run_prepared(
    prepare_diffusers_config_dict(
      hy_cfg, cls_name="HunyuanVideoTransformer3DModel", seq_len=8, fold_layers=True
    ),
    fold_layers=True,
  )
  hy_u = _run_prepared(
    prepare_diffusers_config_dict(
      hy_cfg, cls_name="HunyuanVideoTransformer3DModel", seq_len=8, fold_layers=False
    ),
    fold_layers=False,
  )
  assert [m.repeat_count for m in hy_f.layer_folding.mappings] == [2, 3]
  assert hy_f.summary.full_param_count == hy_u.summary.full_param_count
  assert hy_f.summary.full_flops == hy_u.summary.full_flops
  _assert_all_static_shapes(hy_f)

  # LTXVideo packed 3D tokens.
  ltx_cfg = {
    "in_channels": 16,
    "out_channels": 16,
    "num_attention_heads": 4,
    "attention_head_dim": 16,
    "cross_attention_dim": 64,
    "num_layers": 2,
    "caption_channels": 64,
    "patch_size": 1,
    "patch_size_t": 1,
  }
  ltx_ir = _run_prepared(
    prepare_diffusers_config_dict(
      ltx_cfg,
      cls_name="LTXVideoTransformer3DModel",
      num_frames=9,
      height=128,
      width=128,
      seq_len=8,
    )
  )
  assert ltx_ir.inputs[0].shape == [1, 32, 16]
  assert ltx_ir.layer_folding.original_num_layers == 2
  _assert_all_static_shapes(ltx_ir)


@pytest.mark.parametrize(
  "size,frames,length",
  [
    (17.0, None, 17),
    (1024.0, None, 1024),
    (17, None, 17),
    (17.0, 11, 11),
  ],
)
def test_stable_audio_latent_size(size, frames, length):
  cfg = dict(AUDIO_CONFIG, sample_size=size, num_key_value_attention_heads=2)
  prepared = prepare_diffusers_config_dict(cfg, cls_name="StableAudioDiTModel", num_frames=frames)
  assert prepared.example_inputs[0].shape == (1, 8, length)
  assert prepared.wrapper(*prepared.example_inputs).shape == (1, 8, length)


def test_stable_audio_effective_defaults():
  import torch

  diffusers = pytest.importorskip("diffusers")
  cfg = dict(AUDIO_CONFIG, num_key_value_attention_heads=2)
  del cfg["sample_size"], cfg["cross_attention_input_dim"]
  with torch.device("meta"):
    reference = diffusers.StableAudioDiTModel(**cfg)
  prepared = prepare_diffusers_config_dict(cfg, cls_name="StableAudioDiTModel")
  assert reference.cross_attention_proj[0].out_features == 32
  assert reference.cross_attention_proj[0].in_features == 768
  assert reference.sample_size == 1024
  assert prepared.example_inputs[0].shape == (1, 8, reference.sample_size)
  assert prepared.example_inputs[2].shape == (1, 16, reference.cross_attention_proj[0].in_features)
  assert prepared.wrapper(*prepared.example_inputs).shape == prepared.example_inputs[0].shape


@pytest.mark.parametrize("size", [None, 0, -1, True, 12.5, float("nan"), float("inf"), "17", [17]])
def test_stable_audio_invalid_size(size):
  with pytest.raises(ValueError, match="sample_size"):
    prepare_diffusers_config_dict(
      dict(AUDIO_CONFIG, sample_size=size, num_key_value_attention_heads=2),
      cls_name="StableAudioDiTModel",
    )


@pytest.mark.parametrize("frames", [0, -1, True, 12.5])
def test_stable_audio_invalid_frames(frames):
  with pytest.raises(ValueError, match="num_frames"):
    prepare_diffusers_config_dict(
      dict(AUDIO_CONFIG, num_key_value_attention_heads=2),
      cls_name="StableAudioDiTModel",
      num_frames=frames,
    )


@pytest.mark.parametrize(
  "name", ["sample_size", "cross_attention_input_dim", "in_channels", "global_states_input_dim"]
)
def test_stable_audio_ignored_declaration(monkeypatch, name):
  instantiate = diffusers_loader.instantiate_diffusers_model

  def omit(cls, cfg, **kwargs):
    return instantiate(cls, {k: v for k, v in cfg.items() if k != name}, **kwargs)

  monkeypatch.setattr(diffusers_loader, "instantiate_diffusers_model", omit)
  with pytest.raises(ValueError, match=name):
    prepare_diffusers_config_dict(
      dict(AUDIO_CONFIG, num_key_value_attention_heads=2), cls_name="StableAudioDiTModel"
    )


@pytest.mark.parametrize("width", [64, 32])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_stable_audio_projection_outputs(width, dtype):
  import torch

  diffusers = pytest.importorskip("diffusers")
  cfg = {"text_encoder_dim": 64, "conditioning_dim": width, "min_value": 0, "max_value": 512}
  prepared = prepare_diffusers_config_dict(
    cfg,
    cls_name="StableAudioProjectionModel",
    component="projection_model",
    dtype_override=dtype,
    batch_size=2,
    seq_len=5,
  )
  with torch.device("meta"):
    model = diffusers.StableAudioProjectionModel(**cfg)
    torch.nn.Module.to(model, getattr(torch, dtype))
    expected = model(**dict(zip(prepared.input_names, prepared.example_inputs, strict=True)))
  graph = _run_prepared(prepared, batch_size=2, seq_len=5)
  assert (
    [t.name for t in graph.outputs]
    == list(expected.keys())
    == ["text_hidden_states", "seconds_start_hidden_states", "seconds_end_hidden_states"]
  )
  assert [t.shape for t in graph.outputs] == [[2, 5, width], [2, 1, width], [2, 1, width]]
  nodes = {n.id: n for n in graph.nodes}
  for output, label in zip(graph.outputs, prepared.input_names, strict=True):
    assert output.shape == list(expected[output.name].shape)
    assert output.dtype == dtype
    pending = [next(n for n in graph.nodes if n.kind == "output" and n.label == output.name)]
    sources = set()
    while pending:
      node = pending.pop()
      if node.kind == "input":
        sources.add(node.label)
      pending.extend(nodes[t.source_node_id] for t in node.inputs if t.source_node_id)
    assert sources == {label}
  assert graph.summary.full_param_count == sum(p.numel() for p in model.parameters())
  # Two 257-wide time embeddings plus the optional text projection.
  text_macs = 0 if width == 64 else 2 * 5 * 64 * width
  assert graph.summary.full_flops == 2 * (2 * 2 * 257 * width + text_macs)
  _assert_all_static_shapes(graph)


@pytest.mark.parametrize(
  "field,value",
  [
    ("min_value", 512),
    ("max_value", -1),
    ("max_value", float("inf")),
    ("min_value", float("nan")),
    ("text_encoder_dim", 0),
    ("conditioning_dim", 0),
  ],
)
def test_stable_audio_projection_invalid(field, value):
  cfg = {"text_encoder_dim": 64, "conditioning_dim": 32, "min_value": 0, "max_value": 512}
  cfg[field] = value
  with pytest.raises(ValueError, match=field):
    prepare_diffusers_config_dict(cfg, cls_name="StableAudioProjectionModel")


def test_audio_diffusion_stable_audio_oobleck_and_audioldm_unet() -> None:
  sa_cfg = {
    "sample_size": 32,
    "in_channels": 64,
    "num_layers": 3,
    "attention_head_dim": 16,
    "num_attention_heads": 4,
    "num_key_value_attention_heads": 4,
    "out_channels": 64,
    "cross_attention_dim": 64,
    "time_proj_dim": 32,
    "global_states_input_dim": 64,
    "cross_attention_input_dim": 64,
  }
  sa_f = _run_prepared(
    prepare_diffusers_config_dict(sa_cfg, cls_name="StableAudioDiTModel", fold_layers=True),
    fold_layers=True,
  )
  sa_u = _run_prepared(
    prepare_diffusers_config_dict(sa_cfg, cls_name="StableAudioDiTModel", fold_layers=False),
    fold_layers=False,
  )
  assert sa_f.inputs[0].shape == [1, 64, 32]
  assert sa_f.summary.full_param_count == sa_u.summary.full_param_count
  assert sa_f.summary.full_flops == sa_u.summary.full_flops
  _assert_all_static_shapes(sa_f)

  proj_cfg = {"text_encoder_dim": 64, "conditioning_dim": 64, "min_value": 0, "max_value": 512}
  proj_ir = _run_prepared(
    prepare_diffusers_config_dict(
      proj_cfg,
      cls_name="StableAudioProjectionModel",
      component="projection_model",
      seq_len=8,
    )
  )
  assert proj_ir.outputs[0].shape == [1, 8, 64]
  _assert_all_static_shapes(proj_ir)

  oob_cfg = {
    "encoder_hidden_size": 16,
    "downsampling_ratios": [2, 4],
    "channel_multiples": [1, 2],
    "decoder_channels": 16,
    "decoder_input_channels": 16,
    "audio_channels": 2,
  }
  oob_enc = _run_prepared(
    prepare_diffusers_config_dict(
      oob_cfg,
      cls_name="AutoencoderOobleck",
      component="vae_encoder",
      vae_role="encode",
      num_frames=16,
    )
  )
  oob_dec = _run_prepared(
    prepare_diffusers_config_dict(
      oob_cfg,
      cls_name="AutoencoderOobleck",
      component="vae_decoder",
      vae_role="decode",
      num_frames=16,
    )
  )
  assert oob_enc.inputs[0].shape == [1, 2, 128]
  assert oob_dec.outputs[0].shape == [1, 2, 128]
  _assert_all_static_shapes(oob_enc)
  _assert_all_static_shapes(oob_dec)
  # Legacy weight_norm assigns a derived weight in a hook. A collapsed
  # convolution must retain both trained inputs from its own module.
  for ir in (oob_enc, oob_dec):
    params = {w.id: w.fqn for w in ir.weights if w.kind == "param"}
    convs = [n for n in ir.nodes if n.op in ("nn.Conv1d", "nn.ConvTranspose1d")]
    assert len(convs) == 16
    for node in convs:
      prefix = f"{node.namespace.replace('/', '.')}.{node.label}"
      inputs = {params[t.weight_id] for t in node.inputs if t.weight_id}
      assert {f"{prefix}.weight_g", f"{prefix}.weight_v"} <= inputs

  # AudioLDM-style UNet with class_embed_type="projection".
  aldm_cfg = {
    "sample_size": 16,
    "in_channels": 8,
    "out_channels": 8,
    "block_out_channels": [32, 64],
    "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"],
    "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
    "layers_per_block": 1,
    "cross_attention_dim": 64,
    "attention_head_dim": 8,
    "class_embed_type": "projection",
    "projection_class_embeddings_input_dim": 64,
  }
  aldm_ir = _run_prepared(
    prepare_diffusers_config_dict(aldm_cfg, cls_name="UNet2DConditionModel", component="unet")
  )
  assert aldm_ir.outputs[0].shape == [1, 8, 16, 16]
  _assert_all_static_shapes(aldm_ir)


def _write_fake_safetensors_header(
  path: Path, tensors: dict[str, tuple[str, list[int], int]]
) -> None:
  header: dict[str, object] = {"__metadata__": {"format": "pt"}}
  cursor = 0
  for name, (dtype, shape, nbytes) in tensors.items():
    header[name] = {
      "dtype": dtype,
      "shape": shape,
      "data_offsets": [cursor, cursor + nbytes],
    }
    cursor += nbytes
  hb = json.dumps(header).encode("utf-8")
  with path.open("wb") as fh:
    fh.write(struct.pack("<Q", len(hb)))
    fh.write(hb)


def test_diffusers_pipeline_component_all_cli_and_subdir_safetensors_audit(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  pipe_dir = tmp_path / "mini_flux"
  out_dir = tmp_path / "out"
  pipe_dir.mkdir()
  (pipe_dir / "model_index.json").write_text(
    json.dumps(
      {
        "_class_name": "FluxPipeline",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
      }
    ),
    encoding="utf-8",
  )
  (pipe_dir / "text_encoder").mkdir()
  (pipe_dir / "text_encoder" / "config.json").write_text(
    json.dumps(
      {
        "model_type": "clip_text_model",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "vocab_size": 128,
        "max_position_embeddings": 77,
      }
    ),
    encoding="utf-8",
  )
  (pipe_dir / "transformer").mkdir()
  (pipe_dir / "transformer" / "config.json").write_text(
    json.dumps(
      {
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
    ),
    encoding="utf-8",
  )
  (pipe_dir / "vae").mkdir()
  (pipe_dir / "vae" / "config.json").write_text(
    json.dumps(
      {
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
    ),
    encoding="utf-8",
  )

  # Capture exact param keys first, then write sharded transformer + single-file vae headers.
  raw_irs = extract_components(pipe_dir, height=128, width=128, seq_len=8, enrich=False)
  assert [ir.model.component for ir in raw_irs] == [
    "text_encoder",
    "transformer",
    "vae_encoder",
    "vae_decoder",
  ]
  tx_ir = raw_irs[1]
  tx_params = [w for w in tx_ir.weights if w.kind == "param"]
  mid = max(1, len(tx_params) // 2)
  shard1 = {w.fqn: ("BF16", list(w.shape), w.numel * 2) for w in tx_params[:mid]}
  shard2 = {w.fqn: ("BF16", list(w.shape), w.numel * 2) for w in tx_params[mid:]}
  # Include an extra single_transformer_blocks.2 weight (within num_single_layers=3) to verify no false extra!
  shard2["single_transformer_blocks.2.norm.linear.weight"] = ("BF16", [1, 1], 2)
  _write_fake_safetensors_header(
    pipe_dir / "transformer" / "diffusion_pytorch_model-00001-of-00002.safetensors",
    shard1,
  )
  _write_fake_safetensors_header(
    pipe_dir / "transformer" / "diffusion_pytorch_model-00002-of-00002.safetensors",
    shard2,
  )
  weight_map = {
    **{k: "diffusion_pytorch_model-00001-of-00002.safetensors" for k in shard1},
    **{k: "diffusion_pytorch_model-00002-of-00002.safetensors" for k in shard2},
  }
  (pipe_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json").write_text(
    json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
    encoding="utf-8",
  )

  vae_params = {
    w.fqn: ("F32", list(w.shape), w.bytes)
    for ir in (raw_irs[2], raw_irs[3])
    for w in ir.weights
    if w.kind == "param"
  }
  _write_fake_safetensors_header(
    pipe_dir / "vae" / "diffusion_pytorch_model.safetensors", vae_params
  )

  rc = cli_main(
    [
      "extract",
      str(pipe_dir),
      "-o",
      str(out_dir),
      "--component",
      "all",
      "--height",
      "128",
      "--width",
      "128",
      "--seq-len",
      "8",
      "--with-node-data",
    ]
  )
  assert rc == 0
  for name in ("text_encoder", "transformer", "vae_encoder", "vae_decoder"):
    assert (out_dir / f"graph_ir_{name}.json").is_file()
  me = json.loads((out_dir / "model_explorer.json").read_text(encoding="utf-8"))
  assert [g["id"] for g in me["graphs"]] == [
    "text_encoder_module",
    "transformer_module",
    "vae_encoder_module",
    "vae_decoder_module",
  ]
  nd_flops = json.loads((out_dir / "node_data_flops.json").read_text(encoding="utf-8"))
  assert set(nd_flops.keys()) == {
    "text_encoder_module",
    "transformer_module",
    "vae_encoder_module",
    "vae_decoder_module",
  }

  audited_tx = GraphIR.model_validate_json(
    (out_dir / "graph_ir_transformer.json").read_text(encoding="utf-8")
  )
  assert audited_tx.enrichment is not None
  assert audited_tx.enrichment.repo_kind == "diffusers"
  assert audited_tx.enrichment.pipeline_class == "FluxPipeline"
  assert audited_tx.enrichment.safetensors is not None
  assert audited_tx.enrichment.safetensors.sharded is True
  assert audited_tx.enrichment.safetensors.num_shards == 2
  assert audited_tx.enrichment.safetensors.missing_traced_weights == []
  assert audited_tx.enrichment.safetensors.extra_layer_indices == []

  audited_vae = GraphIR.model_validate_json(
    (out_dir / "graph_ir_vae_decoder.json").read_text(encoding="utf-8")
  )
  assert audited_vae.enrichment is not None
  assert audited_vae.enrichment.safetensors is not None
  assert audited_vae.enrichment.safetensors.missing_traced_weights == []

  # Verify actionable install hint when optional `diffusers` extra is absent.
  monkeypatch.setattr(diffusers_loader, "is_diffusers_available", lambda: False)
  with pytest.raises(ImportError, match=r"llm-dag-tracer\[diffusers\]"):
    extract_graph(pipe_dir, component="transformer")
