"""Pinned Microsoft declarations and separate built-in Phi MoE controls."""

import json
from pathlib import Path

import pytest
import torch
from test_sharded_headers import unpack_pair
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache, PhimoeConfig
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.models.phimoe.modeling_phimoe import PhimoeRotaryEmbedding, sparsemixer

from llm_dag_tracer import meta_loader, trace_model, verify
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


@pytest.mark.parametrize("total", [4095, 4096, 4097])
@pytest.mark.parametrize("cached", [False, True])
def test_longrope_cpu_boundary(tmp_path, total, cached):
  _, index, _ = unpack_pair(tmp_path, PHI)
  cfg = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  assert isinstance(cfg, PhimoeConfig)
  settings = dict(cfg.rope_parameters or {})
  # The release values coincide. Make a wrong branch observable independently of frequency.
  assert settings["short_mscale"] == settings["long_mscale"]
  settings.update(short_mscale=1.25, long_mscale=1.5)
  cfg.rope_parameters = settings
  offset = total - 1 if cached else 0
  positions = torch.arange(offset, total)[None]
  x = torch.empty(1, total - offset, 128)
  native = PhimoeRotaryEmbedding(cfg)
  expected = native(x, positions)
  rotary = PhimoeRotaryEmbedding(cfg)
  meta_loader._specialize_phimoe_longrope(rotary, offset, total - offset)
  actual = rotary(x, positions)
  # Independent release formula, with the same FP32 order as Microsoft's outer product.
  scale = 1.5 if total > 4096 else 1.25
  powers = 10_000.0 ** (torch.arange(64).float() / 64)
  for branch in ("short", "long"):
    inv = 1 / (powers * torch.tensor(settings[branch + "_factor"]))
    angles = torch.outer(positions.flatten().float(), inv).repeat(1, 2)[None]
    reference = (angles.cos() * scale, angles.sin() * scale)
    if branch == ("long" if total > 4096 else "short"):
      torch.testing.assert_close(native.inv_freq, inv)
    if branch == "short":
      torch.testing.assert_close(actual, reference)
    else:
      assert not torch.allclose(actual[0], reference[0])
  torch.testing.assert_close(actual, expected)
  torch.testing.assert_close(rotary.inv_freq, native.inv_freq)
  with pytest.raises(ValueError, match="position"):
    rotary(x, positions + 1)
  with pytest.raises(ValueError, match="position"):
    rotary(x, None)


@pytest.mark.parametrize("offset,length", [(None, 1), (-1, 1), (0, 0), (True, 1), (131072, 1)])
def test_longrope_unknown_position(tmp_path, offset, length):
  _, index, _ = unpack_pair(tmp_path, PHI)
  cfg = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  assert isinstance(cfg, PhimoeConfig)
  with pytest.raises(ValueError, match="position"):
    meta_loader._specialize_phimoe_longrope(PhimoeRotaryEmbedding(cfg), offset, length)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("total", [4095, 4096, 4097])
def test_longrope_builtin_trace(tmp_path, mode, total):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  config = json.loads(raw)
  with pytest.raises(ValueError, match=DECLARED):
    trace_model(config, mode=mode, enrich=False)
  config["architectures"] = [BUILTIN]
  graph = trace_model(config, mode=mode, seq_len=total, cache_len=total - 1, enrich=False)
  assert graph.trace.export_strategy == "export_non_strict"
  assert graph.model.resolved_class == BUILTIN
  assert graph.summary.full_param_count == 41_873_153_344
  assert graph.outputs[0].shape == [1, total if mode == "prefill" else 1, 32064]
  assert graph.outputs[0].dtype == "bfloat16"
  if mode == "decode":
    assert [t.shape for t in graph.outputs[1:]] == [[1, 8, total, 128]] * 2
  notes = " ".join(graph.trace.warnings)
  assert f"length {total}" in notes and "short_factor" in notes
  assert ("long_mscale" if total > 4096 else "short_mscale") in notes
  assert ("rebuild" in notes) == (mode == "decode" and total == 4097)


def test_phi_generation_rebuilds_cache_once(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  for offset in (4095, 4096, 4097):
    cache = DynamicCache(config=model.config)
    state = torch.empty(1, 8, offset, 128, device="meta")
    cache.update(state, state, 0)
    inputs = model.prepare_inputs_for_generation(
      torch.empty(1, offset + 1, dtype=torch.long, device="meta"),
      cache=cache,
      next_sequence_length=1,
    )
    assert inputs["input_ids"].shape == (1, 4097 if offset == 4096 else 1)
    assert inputs.get("cache") is (None if offset == 4096 else cache)


def test_phi_longrope_base_model(tmp_path):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  graph = trace_model(dict(json.loads(raw), architectures=["PhimoeModel"]), enrich=False)
  assert graph.model.resolved_class == "PhimoeModel"
  assert graph.outputs[0].shape == [1, 16, 4096]


@pytest.mark.parametrize(
  "field,bad",
  [
    ("short_factor", [1.0]),
    ("long_factor", [0.0] * 64),
    ("short_mscale", -1.0),
    ("long_mscale", 0.0),
  ],
)
def test_longrope_invalid_rescaling(tmp_path, field, bad):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  config = dict(json.loads(raw), architectures=[BUILTIN])
  config["rope_scaling"][field] = bad
  with pytest.raises(ValueError, match=field):
    meta_loader.prepare_meta_model(config)


def test_phi_rejects_inconsistent_routing_and_position_limit(tmp_path):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  config = dict(json.loads(raw), architectures=[BUILTIN])
  for field, value in (("num_experts_per_tok", 1), ("original_max_position_embeddings", 4095)):
    with pytest.raises(ValueError, match=field):
      meta_loader.prepare_meta_model({**config, field: value})


def test_longrope_release_at_limit_and_return_to_short(tmp_path):
  _, index, _ = unpack_pair(tmp_path, PHI)
  cfg = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  assert isinstance(cfg, PhimoeConfig)
  settings = json.loads((index.parent / "config.json").read_bytes())["rope_scaling"]
  module = PhimoeRotaryEmbedding(cfg)
  powers = 10000.0 ** (torch.arange(0, 128, 2).float() / 128)
  for total in (4096, 4097, 131072, 4096):
    ids = torch.tensor([[total - 1]])
    x = torch.empty(1, 1, 128)
    native = module(x, ids)
    traced = PhimoeRotaryEmbedding(cfg)
    meta_loader._specialize_phimoe_longrope(traced, total - 1, 1)
    torch.testing.assert_close(traced(x, ids), native)
    branch = "long" if total > 4096 else "short"
    inv = 1 / (powers * torch.tensor(settings[branch + "_factor"]))
    angle = torch.outer(ids.flatten().float(), inv).repeat(1, 2)[None]
    reference = (
      angle.cos() * settings[branch + "_mscale"],
      angle.sin() * settings[branch + "_mscale"],
    )
    torch.testing.assert_close(module.inv_freq, inv)
    for actual, author in zip(native, reference, strict=True):
      assert torch.allclose(actual, author) == (total <= 4096)
