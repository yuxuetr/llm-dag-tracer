"""Pinned Microsoft declarations and separate built-in Phi MoE controls."""

import json
import math
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pytest
import torch
from test_sharded_headers import unpack_pair
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache, PhimoeConfig
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.models.phimoe.modeling_phimoe import (
  PhimoeRotaryEmbedding,
  PhimoeSparseMoeBlock,
  apply_rotary_pos_emb,
  sparsemixer,
)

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


@pytest.mark.parametrize("target", [None, "configuration_phimoe.PhimoeConfig"])
def test_phi_config_identity(tmp_path, target):
  model, _, _ = phi_pair(tmp_path)
  mapping = model.config.auto_map
  if target is None:
    del mapping["AutoConfig"]
  else:
    mapping["AutoConfig"] = target
  with pytest.raises(ValueError, match="auto_map.*PhiMoEConfig"):
    verify.phimoe_inventory(model)


def test_phi_task_head_and_affine_norms_match_the_declared_config(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  for obj, field, bad, reason in (
    (model.config, "lm_head_bias", False, "head"),
    (model.config, "tie_word_embeddings", True, "head"),
    (model, "vocab_size", 1, "head"),
    (model.lm_head, "bias", None, "head"),
    (model.lm_head, "weight", model.model.embed_tokens.weight, "head"),
    (model.lm_head, "weight", torch.nn.Parameter(model.model.embed_tokens.weight), "head"),
    (model.model.norm, "eps", 2e-5, "model.norm"),
    (model.model.layers[0].input_layernorm, "bias", None, "layers.0.input_layernorm"),
    (model.model.layers[31].post_attention_layernorm, "eps", 1e-6, "layers.31.post_attention"),
  ):
    old = getattr(obj, field)
    setattr(obj, field, bad)
    with pytest.raises(ValueError, match=reason):
      verify.phimoe_inventory(model)
    setattr(obj, field, old)
  assert len(verify.phimoe_inventory(model)) == 1957


def test_phi_inference_uses_the_declared_sparse_experts(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  block = model.model.layers[-1].mlp
  for obj, field, bad, location in (
    (model, "num_experts_per_tok", 1, "task"),
    (model, "num_experts", 15, "task"),
    (model.config, "hidden_act", "relu", "SiLU"),
    (block, "top_k", 1, "layers.31"),
    (block, "training", True, "layers.31"),
    (block, "ffn_dim", 6399, "layers.31"),
    (block.experts, "act_fn", torch.nn.ReLU(), "layers.31"),
    (block.experts, "intermediate_dim", 6399, "layers.31"),
  ):
    saved = getattr(obj, field)
    setattr(obj, field, bad)
    with pytest.raises(ValueError, match=location):
      verify.phimoe_inventory(model)
    setattr(obj, field, saved)
  assert len(verify.phimoe_inventory(model)) == 1957


def test_phi_reject_late_changes(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  block = model.model.layers[-1].mlp
  block.router.top_k = 1
  with pytest.raises(ValueError, match=r"layers.31.*top"):
    verify.phimoe_inventory(model)
  block.router.top_k = 2
  for field, bad in (
    ("num_experts", 15),
    ("weight", torch.nn.Parameter(torch.empty(15, 4096, device="meta"))),
  ):
    old = getattr(block.router, field)
    setattr(block.router, field, bad)
    with pytest.raises(ValueError, match=r"layers.31.*router"):
      verify.phimoe_inventory(model)
    setattr(block.router, field, old)
  block.router.train()
  with pytest.raises(ValueError, match=r"layers.31.*router"):
    verify.phimoe_inventory(model)
  block.router.eval()
  attn = model.model.layers[-1].self_attn
  attn.layer_idx = 0
  with pytest.raises(ValueError, match=r"layers.31.*cache"):
    verify.phimoe_inventory(model)
  attn.layer_idx = 31
  block.experts.down_proj = torch.nn.Parameter(block.experts.down_proj.transpose(1, 2))
  with pytest.raises(ValueError, match=r"layers.31.*down_proj"):
    verify.phimoe_inventory(model)


@pytest.mark.parametrize("implementation", ["eager", "batched_mm"])
@torch.no_grad()
def test_expert_dispatch(tmp_path, implementation):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  cfg = PhimoeConfig.from_dict(json.loads(raw))
  cfg.hidden_size, cfg.intermediate_size = 16, 7
  cfg._experts_implementation = implementation
  block = PhimoeSparseMoeBlock(cfg).float().eval()
  gen = torch.Generator().manual_seed(399)
  logits = torch.tensor(
    [[1.0, 0.99, 0.975], [-1.03, -1.0, -1.01], [0.0, 0.0, 0.0], [1.0, 0.98, 0.98]]
  )
  scores = torch.stack(
    [row.roll(5 * i) for i, row in enumerate(torch.nn.functional.pad(logits, (0, 13), value=-2))]
  )
  block.router.weight[:, :4].copy_(scores.T)
  hidden = torch.eye(16)[:4]
  gate, up, down = (
    torch.randn(16, *shape, generator=gen) * 0.2 for shape in [(7, 16), (7, 16), (16, 7)]
  )
  packed = block.get_parameter("experts.gate_up_proj")
  packed.copy_(torch.cat((gate, up), 1))
  block.get_parameter("experts.down_proj").copy_(down)
  _, weights, ids = block.router(hidden)
  outputs = []
  for token, row in enumerate(scores.tolist()):
    candidates = list(range(len(row)))
    out = torch.zeros(16)
    for rank in range(2):
      winner = max(candidates, key=row.__getitem__)
      peak = row[winner]
      kept = [
        row[j]
        for j in candidates
        if peak - row[j] <= 2 * cfg.router_jitter_noise * max(peak, abs(row[j]))
      ]
      weight = 1 / sum(math.exp(x - peak) for x in kept)
      assert ids[token, rank].item() == winner
      assert weights[token, rank].item() == pytest.approx(weight)
      active = torch.nn.functional.silu(gate[winner] @ hidden[token]) * (up[winner] @ hidden[token])
      out += weight * (down[winner] @ active)
      candidates.remove(winner)
    outputs.append(out)
  expected = torch.stack(outputs).view(2, 2, 16)
  torch.testing.assert_close(block(hidden.view(2, 2, 16)), expected)
  packed.copy_(torch.cat((up, gate), 1))
  assert not torch.allclose(block(hidden.view(2, 2, 16)), expected)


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
    trace_model(config, mode=mode, seq_len=total, cache_len=total - 1, enrich=False)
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


@torch.no_grad()
def test_longrope_attention_rebuild(tmp_path):
  raw, index, _ = unpack_pair(tmp_path, PHI)
  cfg = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  assert isinstance(cfg, PhimoeConfig)
  rope = json.loads(raw)["rope_scaling"]
  native = PhimoeRotaryEmbedding(cfg)
  gen = torch.Generator().manual_seed(399)
  q, k, v = torch.randn(3, 1, 1, 4098, 128, generator=gen)
  powers = 10000.0 ** (torch.arange(64).float() / 64)
  previous = None
  for end in (4096, 4097, 4098):
    pos = torch.arange(end)[None]
    cos, sin = native(k[:, :, :end], pos)
    query, keys = apply_rotary_pos_emb(q[:, :, :end], k[:, :, :end], cos, sin)
    observed = torch.nn.functional.scaled_dot_product_attention(
      query[:, :, -1:], keys, v[:, :, :end]
    )
    branch = "long" if end > 4096 else "short"
    angle = torch.outer(pos[0].float(), 1 / (powers * torch.tensor(rope[branch + "_factor"])))
    phase = torch.polar(torch.full_like(angle, rope[branch + "_mscale"]), angle)

    def rotate(x, phase=phase):
      x = torch.complex(*x[:, :, : phase.size(0)].chunk(2, dim=-1)) * phase
      return torch.cat((x.real, x.imag), -1)

    final = rotate(q)[:, :, -1:] / math.sqrt(128)
    rebuilt = rotate(k)

    def read(cache, final=final):
      return (final @ cache.transpose(-1, -2)).softmax(-1) @ v[:, :, : cache.size(2)]

    if end == 4096:
      torch.testing.assert_close(observed, read(rebuilt))
    else:
      assert not torch.allclose(observed, read(rebuilt), atol=1e-5)
      assert previous is not None
      mixed = torch.cat((previous, rebuilt[:, :, -1:]), 2)
      assert torch.allclose(read(mixed), read(rebuilt), atol=1e-5) == (end == 4098)
    previous = rebuilt


@pytest.mark.parametrize("bad", [None, 4095, 4096.0, True])
def test_phi_generation_and_rotary_limits_must_agree(tmp_path, bad):
  model, index, _ = phi_pair(tmp_path)
  key = "original_max_position_embeddings"
  config = dict(json.loads((index.parent / "config.json").read_bytes()), architectures=[BUILTIN])
  with pytest.raises(ValueError, match=key):
    meta_loader.prepare_meta_model({**config, key: bad})
  setattr(model.config, key, bad)
  with pytest.raises(ValueError, match=key):
    verify.phimoe_inventory(model)
  with pytest.raises(ValueError, match=key):
    meta_loader._specialize_phimoe_longrope(model.model.rotary_emb, 4096, 1)


def test_phi_requires_the_live_rotary_settings(tmp_path):
  model, index, _ = phi_pair(tmp_path)
  rotary = model.model.rotary_emb
  cfg = PhimoeConfig.from_dict(json.loads((index.parent / "config.json").read_bytes()))
  assert cfg.rope_parameters is not None
  cfg.rope_parameters["original_max_position_embeddings"] = 4095
  rotary.config = cfg
  with pytest.raises(ValueError, match="generation config"):
    verify.phimoe_inventory(model)
  rotary.config = model.config
  rotary.inv_freq = None
  with pytest.raises(ValueError, match="inv_freq"):
    meta_loader._specialize_phimoe_longrope(rotary, 4095, 1)


@pytest.mark.parametrize("field", ["original_inv_freq", "long_inv_freq"])
def test_phi_specialization_checks_live_rotary_grids(tmp_path, field):
  model, _, _ = phi_pair(tmp_path)
  rotary = PhimoeRotaryEmbedding(model.config)
  x, pos = torch.empty(1, 1, 128), torch.tensor([[4096]])
  expected = rotary(x, pos)
  buffer = getattr(rotary, field)
  saved = buffer.clone()
  buffer[1] = 0
  with pytest.raises(ValueError, match=field):
    meta_loader._specialize_phimoe_longrope(rotary, 4096, 1)
  buffer.copy_(saved)
  meta_loader._specialize_phimoe_longrope(rotary, 4096, 1)
  torch.testing.assert_close(rotary(x, pos), expected)
  with pytest.raises(ValueError, match="position"):
    rotary(x, pos.float())


def test_phi_generation_handoffs_reject_same_shape_substitutions(tmp_path):
  model, index, _ = phi_pair(tmp_path)
  raw = (index.parent / "config.json").read_bytes()
  rotary = model.model.rotary_emb

  def detach_phase(_, args, kwargs):
    cos, sin = kwargs["position_embeddings"]
    return args, dict(kwargs, position_embeddings=(cos.clone(), sin))

  def first_token(_, args):
    x = args[0]
    return (x.as_strided(x.size(), x.stride(), storage_offset=0),)

  for module, hook, kwargs, reason in (
    (model.model.layers[31].self_attn, detach_phase, True, "layer 31"),
    (
      model.model.layers[31].mlp.experts,
      lambda _, args: (args[0], args[1].clone(), args[2]),
      False,
      "SparseMixer.*31",
    ),
    (
      model.model.layers[0].mlp.experts,
      lambda _, args: (args[0], args[1], args[2].clone()),
      False,
      "SparseMixer.*0",
    ),
    (model.lm_head, lambda _, args: (args[0].clone(),), False, "head"),
    (model.lm_head, first_token, False, "head"),
  ):
    with (
      module.register_forward_pre_hook(hook, with_kwargs=kwargs),
      pytest.raises(AssertionError, match=reason),
    ):
      phi_generation_control(model, raw)
    assert model.model.rotary_emb is rotary


@torch.no_grad()
def phi_generation_control(model, raw: bytes) -> list[dict]:
  """Compare generation on the built-in task with the pinned Microsoft formula."""
  config = json.loads(raw)
  rope = config["rope_scaling"]
  assert type(model).__name__ == BUILTIN
  assert model.config.architectures == config["architectures"] == [DECLARED]
  assert (
    config["auto_map"]
    == model.config.auto_map
    == {
      "AutoConfig": "configuration_phimoe.PhiMoEConfig",
      "AutoModelForCausalLM": f"modeling_phimoe.{DECLARED}",
    }
  )
  # Only the parameter-free rotary module needs real positions and CPU data.
  rotary = PhimoeRotaryEmbedding(model.config)
  phases, attention, norms, heads = [], [], [], []
  routes, slots = {}, []

  def route(module, args, result, i):
    scores, weights, ids = result
    assert i not in routes and scores.shape == (total - start, 16)
    assert weights.shape == ids.shape == (total - start, 2)
    assert ids.dtype == torch.long and weights.dtype == scores.dtype == model.dtype
    routes[i] = (args[0], ids, weights)

  def dispatch(module, args, i):
    assert i == len(slots) and i in routes, f"missing SparseMixer result at layer {i}"
    assert all(a is b for a, b in zip(args, routes.pop(i), strict=True)), (
      f"unrelated SparseMixer input at layer {i}"
    )
    slots.append(args[1].numel())

  def capture(module, args, result):
    meta = tuple(t.to("meta") for t in result)
    phases.append((result, meta))
    return meta

  def check_attention(module, args, kwargs):
    attention.append(module.layer_idx)
    for actual, expected in zip(kwargs["position_embeddings"], phases[-1][1], strict=True):
      assert actual is expected, f"unrelated rotary input at layer {module.layer_idx}"

  with ExitStack() as hooks:
    hooks.callback(setattr, model.model, "rotary_emb", model.model.rotary_emb)
    model.model.rotary_emb = rotary
    hooks.enter_context(
      rotary.register_forward_pre_hook(lambda _, args: (torch.empty(1, dtype=args[0].dtype),))
    )
    hooks.enter_context(rotary.register_forward_hook(capture))
    for i, layer in enumerate(model.model.layers):
      hooks.enter_context(
        layer.self_attn.register_forward_pre_hook(check_attention, with_kwargs=True)
      )
      hooks.enter_context(layer.mlp.router.register_forward_hook(partial(route, i=i)))
      hooks.enter_context(layer.mlp.experts.register_forward_pre_hook(partial(dispatch, i=i)))
    hooks.enter_context(
      model.model.norm.register_forward_hook(lambda _, args, out: norms.append(out))
    )
    hooks.enter_context(
      model.lm_head.register_forward_hook(lambda _, args, out: heads.append((args[0], out)))
    )
    cache = None
    steps = []
    powers = config["rope_theta"] ** (torch.arange(64).float() / 64)
    for total, start in ((4095, 0), (4096, 4095), (4097, 0), (4098, 4097), (8193, 4098)):
      positions = torch.arange(total)[None]
      inputs = model.prepare_inputs_for_generation(
        positions,
        position_ids=positions,
        cache=cache,
        next_sequence_length=total - cache.get_seq_length() if cache else None,
        logits_to_keep=1,
      )
      for key in ("input_ids", "position_ids"):
        assert torch.equal(inputs[key], positions[:, start:])
      inputs["input_ids"] = inputs["input_ids"].to("meta")
      output = model(**inputs)
      assert output.logits.is_meta and output.logits.shape == (1, 1, 32064)
      assert attention == list(range(32))
      attention.clear()
      assert len(slots) == 32 and not routes
      (hidden,), ((projected, logits),) = norms, heads
      norms.clear()
      heads.clear()
      last = hidden[:, -1:]
      assert (
        projected.untyped_storage() == last.untyped_storage()
        and projected.storage_offset() == last.storage_offset()
        and projected.stride() == last.stride()
        and projected.shape == last.shape
        and projected.dtype == last.dtype
      ), "LM head lost the final normalized token"
      assert output.logits is logits and logits.dtype == model.dtype, "LM head output changed"
      assert (output.cache is cache) == bool(start)
      if total == 4097:
        assert cache is not None and cache.get_seq_length() == 4096
      cache = output.cache
      assert len(cache.layers) == 32
      tensors = [t for layer in cache.layers for t in (layer.keys, layer.values)]
      assert all(t.is_meta and t.shape == (1, 8, total, 128) for t in tensors)
      assert len({t.untyped_storage() for t in tensors}) == 64

      ((observed, _),) = phases
      expected = "long" if total > rope["original_max_position_embeddings"] else "short"
      differences = {}
      phases.clear()
      for branch in ("short", "long"):
        inv = 1 / (powers * torch.tensor(rope[branch + "_factor"]))
        assert torch.equal(rotary.inv_freq, inv) == (branch == expected)
        differences[branch] = []
        angle = torch.outer(positions[0, start:].float(), inv).repeat(1, 2)[None]
        for actual, trig in zip(observed, (angle.cos(), angle.sin()), strict=True):
          reference = (trig * rope[branch + "_mscale"]).to(model.dtype)
          differences[branch].append(int(torch.count_nonzero(actual != reference)))
      matches = [branch for branch, counts in differences.items() if counts == [0, 0]]
      steps.append(
        {
          "length": total,
          "tokens": total - start,
          "cache": "append" if start else ("new" if len(steps) == 0 else "rebuild"),
          "selected_buffer": expected,
          "emitted_grid": matches[0] if len(matches) == 1 else "unknown",
          "elements_per_phase": observed[0].numel(),
          "cosine_differences": differences[expected][0],
          "sine_differences": differences[expected][1],
          "logits_dtype": str(logits.dtype).removeprefix("torch."),
          "matches_publisher_logits_dtype": logits.dtype == torch.float32,
          "sparsemixer_slots": sum(slots),
        }
      )
      slots.clear()
    return steps


def test_phi_generation_crosses_boundary_with_full_meta_cache(tmp_path):
  model, index, _ = phi_pair(tmp_path)
  steps = phi_generation_control(model, (index.parent / "config.json").read_bytes())
  assert [step["tokens"] for step in steps] == [4095, 1, 4097, 1, 4095]
  assert [step["cache"] for step in steps] == ["new", "append", "rebuild", "append", "append"]
  for step in steps:
    long = step["length"] > 4096
    assert step["selected_buffer"] == ("long" if long else "short")
    assert step["emitted_grid"] == "short"
    assert step["logits_dtype"] == "bfloat16"
    assert step["matches_publisher_logits_dtype"] is False
    assert step["sparsemixer_slots"] == 32 * step["tokens"] * 2
    assert step["elements_per_phase"] == 128 * step["tokens"]
    for key in ("cosine_differences", "sine_differences"):
      assert (step[key] > 0) == long


@torch.no_grad()
def test_builtin_phi_sparsemixer_and_logits_across_longrope(tmp_path):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  config = json.loads(raw)
  rope = config["rope_scaling"]
  # Keep the 128-channel rotary grid and all 16 experts. Only the built-in
  # control runs here, with a small vocabulary and one synthetic layer.
  cfg = PhimoeConfig.from_dict(
    dict(
      config,
      vocab_size=128,
      eos_token_id=2,
      num_hidden_layers=1,
      num_attention_heads=1,
      num_key_value_heads=1,
      hidden_size=128,
      intermediate_size=32,
    )
  )
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(724)
    model = AutoModelForCausalLM.from_config(
      cfg, trust_remote_code=False, attn_implementation="sdpa", experts_implementation="eager"
    ).eval()
    ids = torch.randint(0, 128, (1, 4098))
  assert cfg.architectures == [DECLARED] and type(model).__name__ == BUILTIN
  block = model.model.layers[0].mlp
  scores, dispatched = [], []

  def check_dispatch(_, args):
    hidden, indices, weights = args
    row = scores.pop()
    assert row.shape == (length, 16)
    assert hidden.shape == (length, 128)
    assert indices.shape == weights.shape == (hidden.size(0), 2)
    assert indices.dtype == torch.long and weights.dtype == row.dtype == torch.bfloat16
    dispatched.append(indices.numel())
    # Stable ordering breaks ties by expert index. Each pass has its own
    # eligible set and softmax denominator, without top-two renormalization.
    ranking = row.argsort(dim=-1, descending=True, stable=True)
    assert torch.equal(indices, ranking[:, :2])
    ordered = row.gather(1, ranking)
    for rank in (0, 1):
      remaining = ordered[:, rank:]
      best = remaining[:, :1]
      relative = (best - remaining) / torch.maximum(best, remaining.abs())
      eligible = ~(relative > 2 * config["router_jitter_noise"])
      mass = (remaining.double() - best.double()).exp().masked_fill(~eligible, 0).sum(-1)
      torch.testing.assert_close(weights[:, rank].double(), 1 / mass, atol=0, rtol=2**-8)

  def reference_phase(_, args, result):
    positions = inputs["position_ids"].float()
    branch = "long" if total > rope["original_max_position_embeddings"] else "short"
    powers = config["rope_theta"] ** (torch.arange(64).float() / 64)
    inverse = 1 / (powers * torch.tensor(rope[branch + "_factor"]))
    angle = (positions[..., None] * inverse).repeat(1, 1, 2)
    return tuple(
      (trig(angle) * rope[branch + "_mscale"]).to(model.dtype) for trig in (torch.cos, torch.sin)
    )

  # Keep each run's own cache. Changing phases does not change the class
  # or turn the second run into publisher execution.
  caches = [None, None]
  calls = []
  with (
    block.router.register_forward_hook(lambda _, args, out: scores.append(out[0])),
    block.experts.register_forward_pre_hook(check_dispatch),
    model.lm_head.register_forward_hook(lambda _, args, out: calls.append(out)),
  ):
    for total, length in ((4095, 4095), (4096, 1), (4097, 4097), (4098, 1)):
      rows = []
      for use_reference, cache in enumerate(caches):
        inputs = model.prepare_inputs_for_generation(
          ids[:, :total],
          position_ids=torch.arange(total)[None],
          cache=cache,
          next_sequence_length=total - cache.get_seq_length() if cache else None,
          logits_to_keep=1,
        )
        assert inputs["input_ids"].shape == (1, length)
        with ExitStack() as hooks:
          if use_reference:
            hooks.enter_context(model.model.rotary_emb.register_forward_hook(reference_phase))
          result = model(**inputs)
        caches[use_reference] = result.cache
        assert result.cache.get_seq_length() == total
        assert dispatched == [2 * length] and not scores
        dispatched.clear()
        assert len(calls) == 1 and result.logits is calls.pop()
        assert result.logits.dtype == torch.bfloat16 and result.logits.isfinite().all()
        rows.append(result.logits)
      # The publisher's final float() widens the computed values exactly.
      assert torch.equal(rows[1].float().bfloat16(), rows[1])
      assert torch.equal(rows[0].float(), rows[1].float()) == (total <= 4096)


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


def test_phi_cache_layout_is_bound_to_each_attention_layer(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  for i, layer in enumerate(model.model.layers):
    attn = layer.self_attn
    attn.num_key_value_groups = 2
    with pytest.raises(ValueError, match=rf"layers\.{i}\.self_attn.*cache"):
      verify.phimoe_inventory(model)
    attn.num_key_value_groups = 4
  attn = model.model.layers[-1].self_attn
  for name, bad in (("head_dim", 64), ("scaling", 1.0), ("k_proj", attn.q_proj)):
    saved = getattr(attn, name)
    setattr(attn, name, bad)
    with pytest.raises(ValueError, match=r"layers\.31\.self_attn.*cache"):
      verify.phimoe_inventory(model)
    setattr(attn, name, saved)
  bias = attn.v_proj.bias
  attn.v_proj.bias = None
  with pytest.raises(ValueError, match=r"layers\.31\.self_attn.*cache"):
    verify.phimoe_inventory(model)
  attn.v_proj.bias = bias
  assert len(verify.phimoe_inventory(model)) == 1957


@torch.no_grad()
def test_phi_multi_token_cache_crossing(tmp_path):
  model, _, _ = phi_pair(tmp_path)
  cfg = model.config
  cache = DynamicCache(config=cfg)
  for start, end in ((0, 4093), (4093, 4095), (4095, 4098), (4098, 4100)):
    ids = torch.arange(end).unsqueeze(0)
    if start:
      inputs = model.prepare_inputs_for_generation(
        ids, cache=cache, next_sequence_length=end - start
      )
      rebuild = start <= 4096 < end
      assert torch.equal(inputs["input_ids"], ids if rebuild else ids[:, start:])
      assert inputs.get("cache") is (None if rebuild else cache)
      positions = ids[:, start:]
      rows = _phi_port_rows(positions, 4096, cfg.max_position_embeddings)
      expected = positions + (4096 if end > 4096 else 0)
      assert torch.equal(rows["mlx_vlm"], expected)
      assert torch.equal(rows["sglang"], expected)
    # Direct attention appends even on the call that generation would rebuild.
    hidden = torch.empty(1, end - start, 4096, device="meta", dtype=model.dtype)
    phase = hidden.new_empty(1, end - start, 128)
    for i, layer in enumerate(model.model.layers):
      layer.self_attn(hidden, position_embeddings=(phase, phase), cache=cache)
      slot = cache.layers[i]
      key, value = (getattr(slot, field) for field in ("keys", "values"))
      assert key.is_meta and value.is_meta
      assert key.shape == value.shape == (1, 8, end, 128)
      assert key.untyped_storage() != value.untyped_storage()
    assert cache.get_seq_length() == end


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


@pytest.mark.parametrize(
  "field,bad",
  [
    ("short_factor", [1e40] * 64),
    ("long_factor", [1.0] * 63 + [1e-45]),
    ("long_factor", [1e40] * 64),
    ("rope_theta", math.inf),
    ("long_mscale", 1e40),
    ("short_mscale", 1e-50),
  ],
)
def test_longrope_fp32_limits(tmp_path, field, bad):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  cfg = PhimoeConfig.from_dict(json.loads(raw))
  rotary = PhimoeRotaryEmbedding(cfg)
  assert rotary.config.rope_parameters is not None
  rotary.config.rope_parameters[field] = bad
  with pytest.raises(ValueError, match=field):
    meta_loader._specialize_phimoe_longrope(rotary, 4096, 1)


def test_longrope_equal_tables_do_not_prove_branch_selection(tmp_path):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  cfg = PhimoeConfig.from_dict(json.loads(raw))
  settings = dict(cfg.rope_parameters or {})
  settings["long_factor"] = settings["short_factor"]
  cfg.rope_parameters = settings
  rotary = PhimoeRotaryEmbedding(cfg)
  note = meta_loader._specialize_phimoe_longrope(rotary, 4096, 1)
  assert "identical" in note and "uses long_factor" not in note
  x, ids = torch.empty(1, 1, 128), torch.tensor([[4096]])
  torch.testing.assert_close(rotary(x, ids), PhimoeRotaryEmbedding(cfg)(x, ids))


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
  for total in (4096, 4097, 4098, 131072, 4096):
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


def _phi_port_rows(ids: torch.Tensor, k: int, runtime_limit: int):
  """Reviewed source equations, with the long table represented at offset k."""
  if not ids.numel() or ids.min() < 0:
    raise ValueError("missing or invalid positions")
  if ids.max() >= runtime_limit:
    raise ValueError("position outside runtime limit")
  return {
    "vllm": ids + k if runtime_limit > k else ids,
    "sglang": ids + k if torch.any(ids > k) else ids,
    "mlx": ids + k,
    # Contiguous queries or one token per row. The largest offset plus
    # the query length is the maximum zero-based position plus one.
    "mlx_vlm": ids + k if ids.max() + 1 > k else ids,
  }


@pytest.mark.parametrize("cached", [False, True])
def test_phi_port_rows(tmp_path, cached):
  raw, index, _ = unpack_pair(tmp_path, PHI)
  cfg = json.loads(raw)
  assert cfg["architectures"] == [DECLARED]
  native = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  assert isinstance(native, PhimoeConfig)
  settings = dict(native.rope_parameters or {})
  assert settings["rope_type"] == cfg["rope_scaling"]["type"] == "longrope"
  k = cfg["original_max_position_embeddings"]
  limit = cfg["max_position_embeddings"]
  assert settings["original_max_position_embeddings"] == k == 4096
  assert limit == 131072
  rope = cfg["rope_scaling"]
  assert rope["short_mscale"] == rope["long_mscale"]
  powers = cfg["rope_theta"] ** (torch.arange(64).float() / 64)
  inv = {b: 1 / (powers * torch.tensor(rope[b + "_factor"])) for b in ("short", "long")}

  # Reconstruct the concatenated tables only at the rows under test.
  for end in (4096, 4097, 4098, 131072, 4096):
    ids = torch.tensor([end - 1]) if cached else torch.arange(end)
    rows = _phi_port_rows(ids, k, limit)
    expected = ids + (k if end > k else 0)
    assert torch.equal(rows.pop("mlx_vlm"), expected)
    for port, indices in rows.items():
      assert torch.equal(indices, expected) == (end != 4097 if port == "sglang" else end > 4096)
      row = indices[-1].item()
      angle = (row - k) * inv["long"] if row >= k else row * inv["short"]
      reference = (end - 1) * inv["long" if end > k else "short"]
      assert torch.allclose(angle.cos(), reference.cos()) == torch.equal(indices, expected)
    if end == 4097:
      assert rows["sglang"][-1] == k  # First long row, phase zero.
    if end == k:
      assert torch.equal(_phi_port_rows(ids, k, k)["vllm"], ids)

  # The SGLang decision covers the entire packed call. It cannot rewrite old keys.
  short = torch.tensor([9])
  mixed = _phi_port_rows(torch.tensor([9, 4097]), k, limit)
  # A new call can switch the table for every row without rotating old cached keys.
  crossing = _phi_port_rows(torch.tensor([9, k]), k, limit)
  assert crossing["mlx_vlm"].tolist() == [9 + k, 2 * k]
  assert crossing["sglang"].tolist() == [9, k]
  assert _phi_port_rows(short, k, limit)["mlx_vlm"][0] == 9
  assert mixed["sglang"][0] == 9 + k
  assert _phi_port_rows(short, k, limit)["sglang"][0] == 9
  for port in ("mlx", "vllm"):
    assert _phi_port_rows(short, k, limit)[port][0] == mixed[port][0]
  with pytest.raises(ValueError, match="limit"):
    _phi_port_rows(torch.tensor([k]), k, k)
  with pytest.raises(ValueError, match="positions"):
    _phi_port_rows(torch.tensor([]), k, limit)


def test_phi_port_sparsemixer(tmp_path):
  raw, _, _ = unpack_pair(tmp_path, PHI)
  cfg = json.loads(raw)
  assert cfg["router_jitter_noise"] == 0.01
  assert cfg["num_experts_per_tok"] == 2
  scores = torch.tensor([[1.0, 0.99, 0.975], [-1.03, -1.0, -1.01]])
  scores = torch.nn.functional.pad(scores, (0, cfg["num_local_experts"] - 3), value=-2.0)
  weights, ids = sparsemixer(scores, jitter_eps=cfg["router_jitter_noise"], training=False)
  # Each pass admits a different runner-up. No final top-two renormalization.
  assert ids.tolist() == [[0, 1], [1, 2]]
  expected = torch.sigmoid(torch.tensor([[0.01, 0.015], [0.01, 0.02]]))
  torch.testing.assert_close(weights, expected)
  assert not torch.allclose(weights, weights / weights.sum(dim=-1, keepdim=True))
  # MLX uses the configured epsilon. The two serving callbacks use the fixed default.
  narrow, _ = sparsemixer(scores, jitter_eps=0.001, training=False)
  torch.testing.assert_close(narrow, torch.ones_like(weights))
