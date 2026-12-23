"""Pinned Microsoft declarations and separate built-in Phi MoE controls."""

import json
from pathlib import Path

import pytest
import torch
from test_sharded_headers import unpack_pair
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.models.phimoe.modeling_phimoe import sparsemixer

from llm_dag_tracer import verify
from llm_dag_tracer.meta_loader import _text_auto_order

PHI = "microsoft/Phi-3.5-MoE-instruct"
DECLARED = "PhiMoEForCausalLM"
BUILTIN = "PhimoeForCausalLM"


def phi_pair(root: Path):
  raw, index, lock = unpack_pair(root, PHI)
  cfg = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(
      cfg, trust_remote_code=False, attn_implementation="eager", experts_implementation="batched_mm"
    ).eval()
    model.tie_weights()
  assert model.config.architectures == json.loads(raw)["architectures"] == [DECLARED]
  assert type(model).__name__ == BUILTIN
  lock["header"]["tensors"] = verify.phimoe_inventory(model)
  return model, index, lock


def test_phi_full_inventory(tmp_path):
  model, index, lock = phi_pair(tmp_path)
  assert len(model.model.layers) == 32
  assert len(list(model.parameters())) == 485
  assert model.lm_head.weight is not model.model.embed_tokens.weight
  assert model.lm_head.bias.shape == (32064,)
  assert all(layer.mlp.router.top_k == 2 for layer in model.model.layers)
  assert all(
    layer.mlp.experts.gate_up_proj.shape == (16, 12800, 4096) for layer in model.model.layers
  )
  matched = verify._pinned_inventory(index, lock, "text")
  assert matched["issues"] == {} and matched["shards"] == 17
  assert matched["matched"] == 1957
  routed = 32 * 16 * 3 * 6400 * 4096
  attention = (2 * 4096 + 2 * 1024) * (4096 + 1)
  other = 32 * (attention + (16 + 4) * 4096) + 2 * 4096 + 32064 * (2 * 4096 + 1)
  assert matched["unique_params"] == routed + other == 41_873_153_344
  assert sum(p.numel() for p in model.parameters()) == matched["unique_params"]
  assert matched["storage_bytes"] == 2 * (routed + other)
  tensors = lock["header"]["tensors"]
  for key in ("lm_head.bias", "model.layers.31.self_attn.v_proj.bias"):
    bias = tensors.pop(key)
    result = verify._pinned_inventory(index, lock, "text")
    assert result["issues"] == {key: ["unexpected"]} and result["unique_params"] is None
    tensors[key] = bias
  key = "model.layers.31.block_sparse_moe.experts.15.w2.weight"
  tensors[key][0].reverse()
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["shape"]}


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_phi_class_identity(tmp_path, mode):
  model, _, _ = phi_pair(tmp_path)
  cfg = model.config
  for name in (DECLARED, "PhiMoeForCausalLM", "PhimoeForCausalLm"):
    cfg.architectures = [name]
    with pytest.raises(ValueError, match=f"Unsupported text architecture '{name}'"):
      _text_auto_order(cfg, mode, False, [])
    if name != DECLARED:
      with pytest.raises(ValueError, match=DECLARED):
        verify.phimoe_inventory(model)
  cfg.architectures = [BUILTIN]
  assert _text_auto_order(cfg, mode, False, []) == (AutoModelForCausalLM,)
  cfg.architectures = [DECLARED]
  cfg.auto_map = {}
  with pytest.raises(ValueError, match="auto_map"):
    verify.phimoe_inventory(model)
  with pytest.raises(ValueError, match=BUILTIN):
    verify.phimoe_inventory(model.model)


def test_phi_reject_late_changes(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  block = model.model.layers[-1].mlp
  block.router.top_k = 1
  with pytest.raises(ValueError, match=r"layers.31.*top"):
    verify.phimoe_inventory(model)
  block.router.top_k = 2
  attn = model.model.layers[-1].self_attn
  attn.layer_idx = 0
  with pytest.raises(ValueError, match=r"layers.31.*cache"):
    verify.phimoe_inventory(model)
  attn.layer_idx = 31
  block.experts.down_proj = torch.nn.Parameter(block.experts.down_proj.transpose(1, 2))
  with pytest.raises(ValueError, match=r"layers.31.*down_proj"):
    verify.phimoe_inventory(model)


def test_phi_cache_and_routing(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  cache = DynamicCache(config=model.config)
  attn = model.model.layers[0].self_attn
  for length, total in [(8, 8), (1, 9)]:
    hidden = torch.empty(1, length, 4096, dtype=model.dtype, device="meta")
    pos = torch.empty(1, length, 128, dtype=model.dtype, device="meta")
    out, _ = attn(hidden, position_embeddings=(pos, pos), cache=cache)
    assert out.shape == hidden.shape and out.is_meta
    slot = cache.layers[0]
    for field in ("keys", "values"):
      tensor = getattr(slot, field)
      assert tensor.is_meta and tensor.shape == (1, 8, total, 128)
  # Two close leaders share the first softmax. The second excludes the winner.
  scores = torch.tensor([[0.0, 1.0, 0.99] + [-1.0] * 13])
  weights, selected = sparsemixer(
    scores, jitter_eps=model.config.router_jitter_noise, training=False
  )
  assert selected.tolist() == [[1, 2]]
  torch.testing.assert_close(weights, torch.tensor([[0.50249998, 1.0]]))


def test_phi_packing_order():
  # Shapes alone cannot distinguish w1 (SiLU gate) from w3 (up).
  mapping = get_checkpoint_conversion_mapping("phimoe")
  assert mapping is not None
  gate_up = next(op for op in mapping if op.target_patterns == [".experts.gate_up_proj"])
  matrices = {
    ".experts.*.w3.weight": [torch.full((3, 4), i + 30) for i in range(2)],
    ".experts.*.w1.weight": [torch.full((3, 4), i + 10) for i in range(2)],
  }
  for op in gate_up.operations:
    matrices = op.convert(matrices, gate_up.source_patterns, gate_up.target_patterns)
  packed = matrices[".experts.gate_up_proj"]
  assert isinstance(packed, torch.Tensor)
  assert packed.shape == (2, 6, 4)
  assert packed[:, :, 0].tolist() == [[10] * 3 + [30] * 3, [11] * 3 + [31] * 3]
