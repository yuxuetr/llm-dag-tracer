"""Tests for zero-weight embodied AI / VLA and LeRobot PyTorch robot policy tracing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from transformers import GemmaConfig, PaliGemmaConfig, SiglipVisionConfig, SmolVLMConfig
from transformers.models.pi0.configuration_pi0 import PI0Config

from llm_dag_tracer import (
  extract_components,
  extract_graph,
  lerobot_loader,
  probe_repository,
)
from llm_dag_tracer.schema import GraphIR


def _assert_all_static_shapes(ir: GraphIR) -> None:
  for node in ir.nodes:
    for t in (*node.inputs, *node.outputs):
      assert all(d >= 0 for d in t.shape), f"Dynamic dim in {node.label}: {t}"


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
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


def test_transformers_paligemma_and_pi0_vla_components() -> None:
  pg = PaliGemmaConfig(
    vision_config=SiglipVisionConfig(
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=2,
      num_attention_heads=4,
      image_size=64,
      patch_size=16,
    ).to_dict(),
    text_config=GemmaConfig(
      vocab_size=256,
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=2,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=16,
    ).to_dict(),
  )
  pg_irs = extract_components(pg)
  assert [ir.model.component for ir in pg_irs] == ["text", "vision"]
  for ir in pg_irs:
    assert ir.trace.export_strategy == "export_non_strict"
    _assert_all_static_shapes(ir)

  pi0_cfg = PI0Config(
    vlm_config=pg.to_dict(),
    dit_config=GemmaConfig(
      vocab_size=256,
      hidden_size=48,
      intermediate_size=96,
      num_hidden_layers=3,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=12,
    ).to_dict(),
  )
  pi0_irs = extract_components(pi0_cfg)
  assert [ir.model.component for ir in pi0_irs] == ["text", "vision", "action_expert"]
  assert pi0_irs[2].layer_folding.original_num_layers == 3
  assert pi0_irs[2].layer_folding.traced_num_layers == 1
  for ir in pi0_irs:
    assert ir.trace.export_strategy == "export_non_strict"
    _assert_all_static_shapes(ir)


def test_inline_custom_vla_fallback_and_jax_only_diagnostics(tmp_path: Path) -> None:
  vla_dir = tmp_path / "custom_vla"
  vla_dir.mkdir()
  (vla_dir / "config.json").write_text(
    json.dumps(
      {
        "model_type": "mock_custom_prismatic_vla",
        "architectures": ["MockVLAForActionPrediction"],
        "torch_dtype": "bfloat16",
        "text_config": {
          "model_type": "gemma",
          "vocab_size": 256,
          "hidden_size": 64,
          "intermediate_size": 128,
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 16,
        },
        "vision_config": {
          "model_type": "siglip_vision_model",
          "hidden_size": 64,
          "intermediate_size": 128,
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "image_size": 64,
          "patch_size": 16,
        },
      }
    ),
    encoding="utf-8",
  )
  irs = extract_components(vla_dir, enrich=False)
  assert [ir.model.component for ir in irs] == ["text", "vision"]
  assert any("auto_map" in w for w in irs[0].trace.warnings)
  _assert_all_static_shapes(irs[0])
  _assert_all_static_shapes(irs[1])

  jax_dir = tmp_path / "octo_jax"
  jax_dir.mkdir()
  (jax_dir / "config.json").write_text(
    json.dumps(
      {
        "model": {"observation_tokenizers": {}, "heads": {"action": {}}},
      }
    ),
    encoding="utf-8",
  )
  (jax_dir / "example_batch.msgpack").write_bytes(b"stub")
  jax_probe = probe_repository(jax_dir)
  assert jax_probe.repo_kind == "unknown"
  assert jax_probe.is_jax_only is True
  with pytest.raises(ValueError, match="JAX/Flax/Orbax-only"):
    extract_graph(jax_dir)


def test_lerobot_act_diffusion_vqbet_and_missing_extra_hint(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  # 1. ACT policy with exact unfolded param count + safetensors audit.
  act_dir = tmp_path / "act_policy"
  act_dir.mkdir()
  (act_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "act",
        "chunk_size": 10,
        "n_action_steps": 10,
        "n_obs_steps": 1,
        "vision_backbone": "resnet18",
        "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "dim_model": 64,
        "n_heads": 4,
        "dim_feedforward": 128,
        "n_encoder_layers": 3,
        "n_decoder_layers": 2,
        "n_vae_encoder_layers": 1,
        "input_features": {
          "observation.images.top": {"type": "VISUAL", "shape": [3, 96, 96]},
          "observation.state": {"type": "STATE", "shape": [14]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [14]},
        },
      }
    ),
    encoding="utf-8",
  )
  probe = probe_repository(act_dir)
  assert probe.repo_kind == "lerobot"
  assert probe.lerobot_policy_type == "act"

  act_f = extract_graph(act_dir, fold_layers=True, enrich=False)
  act_u = extract_graph(act_dir, fold_layers=False, enrich=False)
  assert act_f.model.model_type == "lerobot_act"
  assert act_f.model.component == "policy"
  assert act_f.inputs[0].shape == [1, 3, 96, 96]
  assert act_f.inputs[1].shape == [1, 14]
  assert act_f.outputs[0].shape == [1, 10, 14]
  assert act_f.layer_folding.original_num_layers == 5
  assert act_f.layer_folding.traced_num_layers == 2
  assert act_f.summary.full_param_count == act_u.summary.full_param_count
  assert act_f.summary.full_flops > 0
  assert act_f.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(act_f)

  fake_sf = {w.fqn: ("F32", list(w.shape), w.bytes) for w in act_f.weights if w.kind == "param"}
  _write_fake_safetensors(act_dir / "model.safetensors", fake_sf)
  act_audited = extract_graph(act_dir, fold_layers=True, enrich=True)
  assert act_audited.enrichment is not None
  assert act_audited.enrichment.repo_kind == "lerobot"
  assert act_audited.enrichment.pipeline_class == "lerobot.act"
  assert act_audited.enrichment.safetensors is not None
  assert act_audited.enrichment.safetensors.missing_traced_weights == []

  # 2. Diffusion Policy (single denoising step of RGB encoder + 1D Conditional U-Net).
  diff_dir = tmp_path / "diff_policy"
  diff_dir.mkdir()
  (diff_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "diffusion",
        "horizon": 16,
        "n_obs_steps": 2,
        "n_action_steps": 8,
        "crop_shape": [84, 84],
        "down_dims": [64, 128],
        "pretrained_backbone_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "input_features": {
          "observation.image": {"type": "VISUAL", "shape": [3, 96, 96]},
          "observation.state": {"type": "STATE", "shape": [2]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [2]},
        },
      }
    ),
    encoding="utf-8",
  )
  diff_ir = extract_graph(diff_dir, enrich=False)
  assert diff_ir.inputs[0].shape == [1, 16, 2]
  assert diff_ir.outputs[0].shape == [1, 16, 2]
  assert diff_ir.trace.export_strategy == "export_non_strict"
  assert diff_ir.summary.full_flops > 0
  _assert_all_static_shapes(diff_ir)

  # 3. VQ-BeT policy with GPT layer folding.
  vq_dir = tmp_path / "vqbet_policy"
  vq_dir.mkdir()
  (vq_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "vqbet",
        "n_obs_steps": 5,
        "crop_shape": [84, 84],
        "gpt_n_layer": 3,
        "gpt_n_head": 4,
        "gpt_hidden_dim": 64,
        "gpt_input_dim": 64,
        "gpt_output_dim": 64,
        "vqvae_enc_hidden_dim": 64,
        "vqvae_embedding_dim": 32,
        "input_features": {
          "observation.image": {"type": "VISUAL", "shape": [3, 96, 96]},
          "observation.state": {"type": "STATE", "shape": [2]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [2]},
        },
      }
    ),
    encoding="utf-8",
  )
  vq_f = extract_graph(vq_dir, fold_layers=True, enrich=False)
  vq_u = extract_graph(vq_dir, fold_layers=False, enrich=False)
  assert vq_f.layer_folding.original_num_layers == 3
  assert vq_f.layer_folding.traced_num_layers == 1
  assert vq_f.summary.full_param_count == vq_u.summary.full_param_count
  assert vq_f.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(vq_f)

  # Verify install hint when optional lerobot extra is unavailable.
  monkeypatch.setattr(lerobot_loader, "is_lerobot_available", lambda: False)
  with pytest.raises(ImportError, match=r"llm-dag-tracer\[lerobot\]"):
    extract_graph(act_dir)


def test_lerobot_smolvla_pi0_and_pi05_offline(tmp_path: Path) -> None:
  # Local tiny SmolVLM config so SmolVLA runs 100% offline with zero network calls.
  vlm_dir = tmp_path / "tiny_smolvlm"
  vlm_cfg = SmolVLMConfig(
    vision_config={
      "hidden_size": 64,
      "intermediate_size": 128,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "image_size": 64,
      "patch_size": 16,
    },
    text_config={
      "vocab_size": 256,
      "hidden_size": 64,
      "intermediate_size": 128,
      "num_hidden_layers": 4,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 16,
    },
    scale_factor=2,
  )
  vlm_cfg.save_pretrained(vlm_dir)

  smol_dir = tmp_path / "smolvla"
  smol_dir.mkdir()
  (smol_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "smolvla",
        "vlm_model_name": str(vlm_dir),
        "load_vlm_weights": True,
        "num_vlm_layers": 4,
        "num_expert_layers": 4,
        "chunk_size": 10,
        "n_action_steps": 10,
        "resize_imgs_with_padding": [64, 64],
        "max_state_dim": 16,
        "max_action_dim": 16,
        "input_features": {
          "observation.images.camera1": {"type": "VISUAL", "shape": [3, 64, 64]},
          "observation.state": {"type": "STATE", "shape": [6]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [6]},
        },
      }
    ),
    encoding="utf-8",
  )
  smol_ir = extract_graph(smol_dir, seq_len=8, fold_layers=True, enrich=False)
  assert smol_ir.model.model_type == "lerobot_smolvla"
  assert smol_ir.outputs[0].shape == [1, 10, 16]
  assert smol_ir.layer_folding.folded is True
  assert smol_ir.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(smol_ir)

  # Pi0 and Pi0.5 zero-weight offline meta tracing with layer folding.
  for pol_type in ("pi0", "pi05"):
    p_dir = tmp_path / pol_type
    p_dir.mkdir()
    (p_dir / "config.json").write_text(
      json.dumps(
        {
          "type": pol_type,
          "chunk_size": 10,
          "n_action_steps": 10,
          "compile_model": True,
          "input_features": {
            "observation.images.base_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.state": {"type": "STATE", "shape": [14]},
          },
          "output_features": {
            "action": {"type": "ACTION", "shape": [14]},
          },
        }
      ),
      encoding="utf-8",
    )
    ir = extract_graph(p_dir, seq_len=8, fold_layers=True, enrich=False)
    assert ir.model.model_type == f"lerobot_{pol_type}"
    assert ir.outputs[0].shape == [1, 10, 32]
    assert ir.layer_folding.folded is True
    assert ir.summary.full_param_count > 3_000_000_000
    assert ir.trace.export_strategy == "export_non_strict"
    _assert_all_static_shapes(ir)


def test_lerobot_tdmpc(tmp_path: Path) -> None:
  # 1. TD-MPC TOLD world model & policy heads + safetensors header audit.
  td_dir = tmp_path / "tdmpc_policy"
  td_dir.mkdir()
  (td_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "tdmpc",
        "n_obs_steps": 1,
        "horizon": 5,
        "n_action_steps": 1,
        "image_encoder_hidden_dim": 16,
        "state_encoder_hidden_dim": 32,
        "latent_dim": 32,
        "q_ensemble_size": 3,
        "mlp_dim": 64,
        "use_mpc": False,
        "input_features": {
          "observation.image": {"type": "VISUAL", "shape": [3, 64, 64]},
          "observation.state": {"type": "STATE", "shape": [8]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [4]},
        },
      }
    ),
    encoding="utf-8",
  )
  td_ir = extract_graph(td_dir, enrich=False)
  assert td_ir.model.model_type == "lerobot_tdmpc"
  assert td_ir.model.component == "policy"
  assert td_ir.trace.export_strategy == "export_non_strict"
  assert [o.name for o in td_ir.outputs] == [
    "action",
    "next_latent",
    "reward",
    "q_values",
    "value",
  ]
  assert td_ir.outputs[0].shape == [1, 4]
  assert td_ir.outputs[3].shape == [3, 1]
  assert td_ir.summary.full_flops > 0
  _assert_all_static_shapes(td_ir)


def test_vision_folding_requires_a_layer_stack() -> None:
  import torch

  tower = torch.nn.Module()
  tower.vision_model = torch.nn.Module()
  tower.vision_model.encoder = torch.zeros(1)
  lookup = lerobot_loader._find_vision_encoder_layers_owner
  assert lookup(tower) is None
  tower.vision_model.encoder = torch.nn.Module()
  assert lookup(tower) is None
  tower.encoder = torch.nn.Module()
  tower.encoder.layers = torch.nn.ModuleList([torch.nn.Identity()])
  assert lookup(tower) is tower.encoder
  tower.vision_model.encoder.layers = torch.nn.ModuleList([torch.nn.Identity()])
  assert lookup(tower) is tower.vision_model.encoder


def test_xvla_action_prediction(tmp_path: Path) -> None:
  from typing import cast

  import torch
  from lerobot.policies.xvla.configuration_xvla import XVLAConfig
  from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
  from test_semantics import parent, rewire

  from llm_dag_tracer.semantics import check_paths

  xvla_dir = tmp_path / "xvla_policy"
  xvla_dir.mkdir()
  (xvla_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "xvla",
        "chunk_size": 6,
        "n_action_steps": 4,
        "hidden_size": 64,
        "depth": 3,
        "num_heads": 4,
        "num_domains": 4,
        "len_soft_prompts": 4,
        "max_len_seq": 256,
        "max_state_dim": 20,
        "max_action_dim": 20,
        "action_mode": "ee6d",
        "num_image_views": 2,
        "resize_imgs_with_padding": [64, 64],
        "florence_config": {
          "vision_config": {
            "model_type": "davit",
            "in_chans": 3,
            "embed_dim": [16, 32],
            "num_heads": [2, 4],
            "num_groups": [2, 4],
            "depths": [1, 1],
            "patch_size": [7, 3],
            "patch_stride": [4, 2],
            "patch_padding": [3, 1],
            "patch_prenorm": [False, True],
            "window_size": 4,
            "projection_dim": 64,
            "image_feature_source": ["spatial_avg_pool", "temporal_avg_pool"],
          },
          "text_config": {
            "model_type": "bart",
            "vocab_size": 128,
            "d_model": 64,
            "encoder_layers": 2,
            "decoder_layers": 1,
            "encoder_attention_heads": 4,
            "decoder_attention_heads": 4,
            "encoder_ffn_dim": 128,
            "decoder_ffn_dim": 128,
            "max_position_embeddings": 128,
          },
        },
        "input_features": {
          "observation.images.cam0": {"type": "VISUAL", "shape": [3, 64, 64]},
          "observation.images.cam1": {"type": "VISUAL", "shape": [3, 64, 64]},
          "observation.state": {"type": "STATE", "shape": [8]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [8]},
        },
      }
    ),
    encoding="utf-8",
  )
  xv_f = extract_graph(xvla_dir, seq_len=8, fold_layers=True, enrich=False)
  xv_u = extract_graph(xvla_dir, seq_len=8, fold_layers=False, enrich=False)
  assert xv_f.model.model_type == "lerobot_xvla"
  assert xv_f.model.resolved_class == XVLAPolicy.__name__
  assert xv_f.model.component == "policy"
  assert xv_f.layer_folding.folded is True
  assert xv_f.layer_folding.original_num_layers == 5
  assert xv_f.layer_folding.traced_num_layers == 2
  # The policy executes four steps, but its denoiser predicts the whole chunk.
  config = XVLAConfig.from_pretrained(str(xvla_dir))
  policy = XVLAPolicy(config).eval()
  with torch.no_grad():
    ids = cast(torch.LongTensor, torch.zeros(1, 8, dtype=torch.long))
    pixels = cast(torch.FloatTensor, torch.zeros(1, 2, 3, 64, 64))
    domain = cast(torch.LongTensor, torch.zeros(1, dtype=torch.long))
    mask = torch.ones(1, 2, dtype=torch.bool)
    context = policy.model.forward_vlm(ids, pixels, mask)
    predicted = policy.model.generate_actions(
      ids, pixels, mask, domain, torch.zeros(1, 20), steps=1
    )
    # Numerically replay a masked camera and three updates on the small CPU policy.
    masked = torch.tensor([[True, False]])
    pixels[:, 1].fill_(7.0)
    features = policy.model.forward_vlm(ids, pixels, masked)
    torch.testing.assert_close(features["vlm_features"], context["vlm_features"])
    assert not features["aux_visual_inputs"].any()
    noise = torch.linspace(-1.0, 1.0, 120).reshape(1, 6, 20)
    state = torch.arange(20).float().view(1, 20)
    actual = policy.model.generate_actions(ids, pixels, masked, domain, state, steps=3, noise=noise)
    prior = torch.zeros_like(noise)
    masked_state = state.clone()
    masked_state[:, [9, 19]] = 0
    for fraction in (1.0, 2 / 3, 1 / 3):
      t = torch.tensor([fraction])
      mixed = t * noise + (1 - t) * prior
      mixed[..., [9, 19]] = 0
      prior = policy.model.transformer(
        domain_id=domain, action_with_noise=mixed, proprio=masked_state, t=t, **features
      )
    prior[..., [9, 19]] = prior[..., [9, 19]].sigmoid()
    torch.testing.assert_close(actual, prior, atol=0, rtol=0)
  assert predicted.shape == (1, 6, 20)
  assert context["vlm_features"].shape == (1, 73, 64)
  assert context["aux_visual_inputs"].shape == (1, 65, 64)
  for graph in (xv_f, xv_u):
    assert graph.summary.full_param_count == sum(p.numel() for p in policy.parameters())
    assert graph.outputs[0].shape == list(predicted.shape)
    join = next(
      n
      for n in graph.nodes
      if n.op == "aten.cat.default"
      and n.namespace == "model/transformer"
      and len(n.inputs) == 3
      and n.attrs["arg_1"] == "1"
    )
    assert [t.shape for t in join.inputs] == [[1, 6, 64], [1, 73, 64], [1, 65, 64]]
  assert xv_f.summary.full_flops == xv_u.summary.traced_flops > 0
  assert xv_f.summary.full_activation_bytes == xv_u.summary.traced_activation_bytes
  assert xv_f.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(xv_f)
  assert check_paths(xv_f)["action_prediction"] == "match"
  assert check_paths(xv_u)["action_prediction"] == "match"
  head = next(
    n
    for n in xv_u.nodes
    if n.namespace.endswith("/action_decoder") and n.op == "aten.matmul.default"
  )
  hidden = parent(xv_u, head)
  rewire(xv_u, head, 0, parent(xv_u, join))
  assert check_paths(xv_u)["action_prediction"] == "mismatch"
  rewire(xv_u, head, 0, hidden)
  head.inputs[1].shape = [1, 20, 64]
  assert check_paths(xv_u)["action_prediction"] == "mismatch"
  xv_u.outputs[0].shape = [1, 4, 20]
  head.inputs[1].shape = [1, 64, 20]
  assert check_paths(xv_u)["action_prediction"] == "mismatch"
  noisy = next(n for n in xv_u.nodes if n.label == "action_with_noise")
  noisy.outputs.clear()
  assert check_paths(xv_u)["action_prediction"] == "unsupported"
  xv_f.model.model_type = "lerobot_custom"
  assert check_paths(xv_f)["action_prediction"] == "unsupported"


def test_lerobot_v07_policy_diagnostics(tmp_path: Path) -> None:
  for pol, expected_msg in (
    ("groot", "trust_remote_code"),
    ("wall_x", r"lerobot\[wallx\]"),
    ("molmoact2", "not yet supported"),
  ):
    d = tmp_path / f"diag_{pol}"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"type": pol}), encoding="utf-8")
    p = probe_repository(d)
    assert p.repo_kind == "lerobot"
    assert p.lerobot_policy_type == pol
    with pytest.raises(ValueError, match=expected_msg):
      extract_graph(d, enrich=False)


def test_lerobot_lingbot_va_and_pi0_fast_offline_folding_parity(tmp_path: Path) -> None:
  """Covers T96 zero-weight loaders & exact param/FLOPs folding parity for lingbot_va and pi0_fast."""
  # 1. LingBot-VA (dual-stream WanTransformer3DModel: video + action) with exact 0-diff parity.
  lva_dir = tmp_path / "lingbot_va_policy"
  lva_dir.mkdir()
  (lva_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "lingbot_va",
        "patch_size": [1, 2, 2],
        "num_attention_heads": 4,
        "attention_head_dim": 36,
        "in_channels": 8,
        "out_channels": 8,
        "action_dim": 12,
        "text_dim": 64,
        "freq_dim": 32,
        "ffn_dim": 128,
        "num_layers": 3,
        "cross_attn_norm": True,
        "attn_mode": "flex",
        "dtype": "bfloat16",
        "height": 64,
        "width": 64,
        "frame_chunk_size": 2,
        "action_per_frame": 2,
        "input_features": {
          "observation.images.image": {"type": "VISUAL", "shape": [3, 64, 64]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [7]},
        },
      }
    ),
    encoding="utf-8",
  )
  lva_probe = probe_repository(lva_dir)
  assert lva_probe.repo_kind == "lerobot"
  assert lva_probe.lerobot_policy_type == "lingbot_va"

  lva_f = extract_graph(lva_dir, seq_len=8, fold_layers=True, enrich=False)
  lva_u = extract_graph(lva_dir, seq_len=8, fold_layers=False, enrich=False)
  assert lva_f.model.model_type == "lerobot_lingbot_va"
  assert lva_f.model.component == "policy"
  assert lva_f.layer_folding.folded is True
  assert lva_f.layer_folding.original_num_layers == 3
  assert lva_f.layer_folding.traced_num_layers == 1
  assert lva_f.summary.full_param_count == lva_u.summary.full_param_count
  assert lva_f.summary.full_flops == lva_u.summary.full_flops
  assert lva_f.summary.full_flops > 0
  assert [o.name for o in lva_f.outputs] == ["video_velocity", "action_velocity"]
  assert lva_f.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(lva_f)

  # 2. PI0-FAST (PaliGemma SigLIP + Gemma 2B autoregressive FAST action tokens) with zero downloads.
  p0f_dir = tmp_path / "pi0_fast_policy"
  p0f_dir.mkdir()
  (p0f_dir / "config.json").write_text(
    json.dumps(
      {
        "type": "pi0_fast",
        "paligemma_variant": "gemma_2b",
        "dtype": "bfloat16",
        "chunk_size": 10,
        "n_action_steps": 10,
        "max_action_tokens": 16,
        "image_resolution": [224, 224],
        "gradient_checkpointing": True,
        "compile_model": True,
        "input_features": {
          "observation.images.base_0_rgb": {"type": "VISUAL", "shape": [3, 224, 224]},
          "observation.state": {"type": "STATE", "shape": [14]},
        },
        "output_features": {
          "action": {"type": "ACTION", "shape": [14]},
        },
      }
    ),
    encoding="utf-8",
  )
  p0f_probe = probe_repository(p0f_dir)
  assert p0f_probe.repo_kind == "lerobot"
  assert p0f_probe.lerobot_policy_type == "pi0_fast"

  p0f_f = extract_graph(p0f_dir, seq_len=8, fold_layers=True, enrich=False)
  assert p0f_f.model.model_type == "lerobot_pi0_fast"
  assert p0f_f.model.resolved_class == "PI0FastPytorch"
  assert p0f_f.model.component == "policy"
  assert p0f_f.layer_folding.folded is True
  assert p0f_f.layer_folding.original_num_layers == 45  # 27 SigLIP + 18 Gemma
  assert p0f_f.layer_folding.traced_num_layers == 2
  assert p0f_f.summary.full_param_count > 2_500_000_000
  assert p0f_f.summary.full_flops > 0
  assert p0f_f.trace.export_strategy == "export_non_strict"
  _assert_all_static_shapes(p0f_f)
  # Verify vision_tower nodes get repeat_count=27 while language_model nodes get repeat_count=18.
  vis_repeats = {
    n.repeat_count
    for n in p0f_f.nodes
    if n.kind == "op" and "vision_tower" in n.namespace and "layers.0" in n.namespace
  }
  lm_repeats = {
    n.repeat_count
    for n in p0f_f.nodes
    if n.kind == "op" and "language_model" in n.namespace and "layers.0" in n.namespace
  }
  assert vis_repeats == {27}
  assert lm_repeats == {18}

  # Model Explorer groupNodeAttributes must annotate BOTH vision_tower and language_model stacks.
  from llm_dag_tracer.exporter import ir_to_model_explorer_graph

  me_graph = ir_to_model_explorer_graph(p0f_f)
  group_attrs = me_graph["groupNodeAttributes"]
  vis_groups = {
    ns: attrs
    for ns, attrs in group_attrs.items()
    if "vision_tower" in ns and ns.endswith("layers.0")
  }
  lm_groups = {
    ns: attrs
    for ns, attrs in group_attrs.items()
    if "language_model" in ns and ns.endswith("layers.0")
  }
  assert len(vis_groups) == 1
  assert len(lm_groups) == 1
  vis_attr = next(iter(vis_groups.values()))
  lm_attr = next(iter(lm_groups.values()))
  assert vis_attr["repeat_count"] == "27"
  assert vis_attr["original_layers"] == "0..26"
  assert lm_attr["repeat_count"] == "18"
  assert lm_attr["original_layers"] == "0..17"
