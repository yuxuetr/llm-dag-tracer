"""End-to-end tracer tests across GQA, Decode KV Cache, Hybrid, MoE, MLA, and Vision."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from transformers import (
  DeepseekV3Config,
  Gemma3TextConfig,
  Qwen2_5_VLVisionConfig,
  Qwen2Config,
  Qwen3_5TextConfig,
  Qwen3_5VisionConfig,
  Qwen3MoeConfig,
  SiglipVisionConfig,
)

from llm_dag_tracer.schema import GraphIR, TraceMode
from llm_dag_tracer.tracer import trace_model


def _assert_dag_invariants(ir: GraphIR) -> None:
  """Verifies strict DAG, edge, port, shape, and weight integrity invariants."""
  node_by_id = {n.id: n for n in ir.nodes}
  weight_by_id = {w.id: w for w in ir.weights}
  assert len(node_by_id) == len(ir.nodes)
  assert ir.summary.num_nodes == len(ir.nodes)
  assert ir.summary.num_edges == len(ir.edges)

  # Check every edge matches producer output and consumer input shapes/dtypes.
  edge_keys: set[tuple[str, int, str, int]] = set()
  for edge in ir.edges:
    assert edge.src_node in node_by_id
    assert edge.dst_node in node_by_id
    src = node_by_id[edge.src_node]
    dst = node_by_id[edge.dst_node]
    assert 0 <= edge.src_port < len(src.outputs)
    assert 0 <= edge.dst_port < len(dst.inputs)
    src_out = src.outputs[edge.src_port]
    dst_in = dst.inputs[edge.dst_port]
    assert src_out.shape == dst_in.shape == edge.shape
    assert src_out.dtype == dst_in.dtype == edge.dtype
    assert dst_in.role == "activation"
    assert dst_in.source_node_id == edge.src_node
    assert dst_in.source_output_index == edge.src_port
    edge_keys.add((edge.src_node, edge.src_port, edge.dst_node, edge.dst_port))

  # Check every node input is either backed by a valid weight_id or a matching edge.
  for node in ir.nodes:
    for port_idx, inp in enumerate(node.inputs):
      if inp.role == "activation":
        assert inp.source_node_id is not None
        assert inp.source_output_index is not None
        assert (
          inp.source_node_id,
          inp.source_output_index,
          node.id,
          port_idx,
        ) in edge_keys
      else:
        assert inp.weight_id is not None
        assert inp.weight_id in weight_by_id
        w = weight_by_id[inp.weight_id]
        assert inp.shape == w.shape
        assert inp.dtype == w.dtype

  # Verify topological ordering (acyclic DAG): every edge goes forward in node list.
  order = {n.id: i for i, n in enumerate(ir.nodes)}
  for edge in ir.edges:
    assert order[edge.src_node] < order[edge.dst_node]


def test_qwen2_7b_prefill_module_and_aten_granularities() -> None:
  cfg = Qwen2Config(
    hidden_size=3584,
    intermediate_size=18944,
    num_hidden_layers=28,
    num_attention_heads=28,
    num_key_value_heads=4,
    vocab_size=152064,
    dtype="bfloat16",
  )
  ir_mod = trace_model(cfg, mode="prefill", seq_len=16, granularity="module")
  _assert_dag_invariants(ir_mod)

  assert ir_mod.model.dtype == "bfloat16"
  assert ir_mod.layer_folding.folded is True
  assert ir_mod.layer_folding.original_num_layers == 28
  assert ir_mod.layer_folding.traced_num_layers == 1
  assert ir_mod.inputs[0].shape == [1, 16]
  assert ir_mod.outputs[0].shape == [1, 16, 152064]
  assert ir_mod.outputs[0].dtype == "bfloat16"

  # Module granularity collapses Linear and Embedding leaves with clean labels.
  linear_nodes = [n for n in ir_mod.nodes if n.op == "nn.Linear"]
  embed_nodes = [n for n in ir_mod.nodes if n.op == "nn.Embedding"]
  assert len(embed_nodes) == 1
  assert embed_nodes[0].label == "embed_tokens"
  linear_labels = {n.label for n in linear_nodes}
  assert {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "lm_head",
  }.issubset(linear_labels)
  q_proj = next(n for n in linear_nodes if n.label == "q_proj")
  assert q_proj.namespace == "model/layers.0/self_attn"
  assert "modeling_qwen2.py" in q_proj.source_file
  assert q_proj.source_line > 0
  assert q_proj.inputs[0].shape == [1, 16, 3584]
  assert q_proj.inputs[1].shape == [3584, 3584]
  assert q_proj.inputs[1].role == "weight"
  assert q_proj.outputs[0].shape == [1, 16, 3584]

  # Full 7B parameter count (~7.6B for Qwen2-7B).
  assert 7_000_000_000 < ir_mod.summary.full_param_count < 8_000_000_000

  # ATen granularity preserves raw aten.linear.default ops.
  ir_aten = trace_model(cfg, mode="prefill", seq_len=16, granularity="aten")
  _assert_dag_invariants(ir_aten)
  assert any(n.op == "aten.linear.default" for n in ir_aten.nodes)
  assert not any(n.op == "nn.Linear" for n in ir_aten.nodes)


def test_qwen2_7b_decode_kv_cache_shapes() -> None:
  cfg = Qwen2Config(
    hidden_size=3584,
    intermediate_size=18944,
    num_hidden_layers=28,
    num_attention_heads=28,
    num_key_value_heads=4,
    vocab_size=152064,
    dtype="bfloat16",
  )
  ir = trace_model(cfg, mode="decode", cache_len=128, fold_layers=True)
  _assert_dag_invariants(ir)

  assert ir.trace.mode == "decode"
  assert ir.trace.seq_len == 1
  assert ir.trace.cache_len == 128
  in_by_name = {t.name: t for t in ir.inputs}
  out_by_name = {t.name: t for t in ir.outputs}
  assert in_by_name["input_ids"].shape == [1, 1]
  assert in_by_name["past_key_0"].shape == [1, 4, 128, 128]
  assert in_by_name["past_value_0"].shape == [1, 4, 128, 128]
  assert out_by_name["logits"].shape == [1, 1, 152064]
  assert out_by_name["present_key_0"].shape == [1, 4, 129, 128]
  assert out_by_name["present_value_0"].shape == [1, 4, 129, 128]


def test_gemma3_hybrid_sliding_and_full() -> None:
  cfg = Gemma3TextConfig(
    hidden_size=2560,
    intermediate_size=10240,
    num_hidden_layers=12,
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=256,
    vocab_size=262208,
    layer_types=["sliding_attention"] * 5
    + ["full_attention"]
    + ["sliding_attention"] * 5
    + ["full_attention"],
    dtype="bfloat16",
  )
  ir = trace_model(cfg, mode="prefill", seq_len=16, fold_layers=True)
  _assert_dag_invariants(ir)
  assert ir.layer_folding.traced_num_layers == 2
  assert ir.outputs[0].shape == [1, 16, 262208]


def test_qwen3_moe_128_experts_full_width() -> None:
  cfg = Qwen3MoeConfig(
    hidden_size=2048,
    intermediate_size=6144,
    moe_intermediate_size=768,
    num_hidden_layers=48,
    num_attention_heads=32,
    num_key_value_heads=4,
    num_experts=128,
    num_experts_per_tok=8,
    decoder_sparse_step=1,
    vocab_size=151936,
    dtype="bfloat16",
  )
  ir = trace_model(cfg, mode="prefill", seq_len=16, fold_layers=True)
  _assert_dag_invariants(ir)
  assert ir.layer_folding.traced_num_layers == 1
  assert ir.layer_folding.original_num_layers == 48
  # Verify 128-expert batched weight tensors appear in weights table.
  assert any(128 in w.shape for w in ir.weights)


def test_deepseek_v3_671b_mla_moe_full_width() -> None:
  cfg = DeepseekV3Config(
    hidden_size=7168,
    intermediate_size=18432,
    moe_intermediate_size=2048,
    num_hidden_layers=61,
    first_k_dense_replace=3,
    num_attention_heads=128,
    num_key_value_heads=128,
    kv_lora_rank=512,
    q_lora_rank=1536,
    qk_rope_head_dim=64,
    v_head_dim=128,
    qk_nope_head_dim=128,
    n_routed_experts=256,
    num_experts_per_tok=8,
    n_shared_experts=1,
    vocab_size=129280,
    dtype="bfloat16",
  )
  ir = trace_model(cfg, mode="prefill", seq_len=8, fold_layers=True)
  _assert_dag_invariants(ir)
  assert ir.layer_folding.traced_num_layers == 2
  assert [m.repeat_count for m in ir.layer_folding.mappings] == [3, 58]
  assert ir.outputs[0].shape == [1, 8, 129280]
  # Full DeepSeek-V3 parameter count is ~671B.
  assert 650_000_000_000 < ir.summary.full_param_count < 700_000_000_000


def test_siglip_vision_tower_trace() -> None:
  vc = SiglipVisionConfig(
    hidden_size=1152,
    intermediate_size=4304,
    num_hidden_layers=27,
    num_attention_heads=16,
    image_size=384,
    patch_size=14,
    dtype="float16",
  )
  ir = trace_model(vc, component="vision", fold_layers=True)
  _assert_dag_invariants(ir)
  assert ir.model.component == "vision"
  assert ir.inputs[0].shape == [1, 3, 384, 384]
  # 384 // 14 = 27 -> 27 * 27 = 729 patches
  assert ir.outputs[0].shape == [1, 729, 1152]
  assert ir.outputs[0].dtype == "float16"


def test_qwen3_5_hybrid_linear_attention_decode_states() -> None:
  cfg = Qwen3_5TextConfig(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    layer_types=[
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
    ],
    vocab_size=1024,
    dtype="bfloat16",
  )
  ir = trace_model(cfg, mode="decode", cache_len=64, fold_layers=True)
  _assert_dag_invariants(ir)

  assert ir.trace.mode == "decode"
  assert ir.layer_folding.folded is True
  assert ir.layer_folding.traced_num_layers == 2
  assert [m.archetype for m in ir.layer_folding.mappings] == [
    "linear_attention|dense",
    "full_attention|dense",
  ]
  assert [m.repeat_count for m in ir.layer_folding.mappings] == [6, 2]

  in_by_name = {t.name: t for t in ir.inputs}
  out_by_name = {t.name: t for t in ir.outputs}
  # Layer 0 is linear_attention (GatedDeltaNet): conv_dim = 2*32*2 + 4*32 = 256, kernel = 4
  assert in_by_name["past_conv_0"].shape == [1, 256, 4]
  assert in_by_name["past_conv_0"].dtype == "bfloat16"
  assert in_by_name["past_recurrent_0"].shape == [1, 4, 32, 32]
  assert in_by_name["past_recurrent_0"].dtype == "float32"
  assert out_by_name["present_conv_0"].shape == [1, 256, 4]
  assert out_by_name["present_recurrent_0"].shape == [1, 4, 32, 32]
  # Layer 1 is full_attention: standard KV cache [B, num_kv_heads, cache_len, head_dim]
  assert in_by_name["past_key_1"].shape == [1, 2, 64, 64]
  assert in_by_name["past_value_1"].shape == [1, 2, 64, 64]
  assert out_by_name["present_key_1"].shape == [1, 2, 65, 64]
  assert out_by_name["present_value_1"].shape == [1, 2, 65, 64]
  assert out_by_name["logits"].shape == [1, 1, 1024]


def test_deepseek_v3_mla_decode_compressed_cache() -> None:
  cfg = DeepseekV3Config(
    hidden_size=256,
    intermediate_size=512,
    moe_intermediate_size=128,
    num_hidden_layers=5,
    first_k_dense_replace=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    kv_lora_rank=64,
    q_lora_rank=96,
    qk_rope_head_dim=32,
    v_head_dim=64,
    qk_nope_head_dim=32,
    n_routed_experts=8,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=2,
    n_shared_experts=1,
    vocab_size=1024,
    dtype="bfloat16",
  )
  ir = trace_model(cfg, mode="decode", cache_len=64, fold_layers=True)
  _assert_dag_invariants(ir)

  assert ir.trace.mode == "decode"
  assert ir.layer_folding.traced_num_layers == 2
  in_by_name = {t.name: t for t in ir.inputs}
  out_by_name = {t.name: t for t in ir.outputs}
  for layer_idx in (0, 1):
    assert in_by_name[f"past_kv_latent_{layer_idx}"].shape == [1, 1, 64, 64]
    assert in_by_name[f"past_k_rope_{layer_idx}"].shape == [1, 1, 64, 32]
    assert out_by_name[f"present_kv_latent_{layer_idx}"].shape == [1, 1, 65, 64]
    assert out_by_name[f"present_k_rope_{layer_idx}"].shape == [1, 1, 65, 32]
  assert out_by_name["logits"].shape == [1, 1, 1024]


def test_qwen2_5_vl_navit_vision_tower_trace() -> None:
  vc = Qwen2_5_VLVisionConfig(
    depth=8,
    hidden_size=256,
    intermediate_size=512,
    num_heads=4,
    in_channels=3,
    patch_size=14,
    temporal_patch_size=2,
    spatial_merge_size=2,
    window_size=112,
    fullatt_block_indexes=[3, 7],
    out_hidden_size=512,
    dtype="bfloat16",
  )
  ir = trace_model(vc, component="vision", fold_layers=True)
  _assert_dag_invariants(ir)

  assert ir.model.component == "vision"
  assert ir.model.dtype == "bfloat16"
  assert ir.layer_folding.folded is True
  assert ir.layer_folding.original_num_layers == 8
  assert ir.layer_folding.traced_num_layers == 2
  assert [m.archetype for m in ir.layer_folding.mappings] == [
    "window_attention|dense",
    "full_attention|dense",
  ]
  assert [m.repeat_count for m in ir.layer_folding.mappings] == [6, 2]
  # Default grid [1, 16, 16] -> 256 patches, patch_dim = 3 * 2 * 14 * 14 = 1176
  assert ir.inputs[0].name == "hidden_states"
  assert ir.inputs[0].shape == [256, 1176]
  # Spatial merge 2x2 reduces 256 patches to 64 merged visual tokens of dim out_hidden_size=512
  assert ir.outputs[0].shape == [64, 512]
  assert any(n.op == "nn.Conv3d" for n in ir.nodes)


def test_qwen3_5_navit_vision_tower_trace() -> None:
  vc = Qwen3_5VisionConfig(
    depth=6,
    hidden_size=256,
    intermediate_size=512,
    num_heads=4,
    in_channels=3,
    patch_size=16,
    temporal_patch_size=2,
    spatial_merge_size=2,
    out_hidden_size=512,
    num_position_embeddings=2304,
    dtype="bfloat16",
  )
  ir = trace_model(vc, component="vision", fold_layers=True)
  _assert_dag_invariants(ir)

  assert ir.model.component == "vision"
  assert ir.layer_folding.original_num_layers == 6
  assert ir.layer_folding.traced_num_layers == 1
  # Default grid [1, 16, 16] -> 256 patches, patch_dim = 3 * 2 * 16 * 16 = 1536
  assert ir.inputs[0].shape == [256, 1536]
  assert ir.outputs[0].shape == [64, 512]
  assert any(n.op == "nn.Conv3d" for n in ir.nodes)


def test_static_flops_and_activation_bytes_accounting() -> None:
  cfg = Qwen2Config(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=1024,
    dtype="bfloat16",
  )
  ir_folded = trace_model(cfg, mode="prefill", seq_len=16, fold_layers=True)
  ir_full = trace_model(cfg, mode="prefill", seq_len=16, fold_layers=False)
  _assert_dag_invariants(ir_folded)

  q_proj = next(n for n in ir_folded.nodes if n.label == "q_proj")
  # [1, 16, 256] x [256, 256]^T -> 2 * 1 * 16 * 256 * 256
  assert q_proj.flops == 2 * 16 * 256 * 256
  # bfloat16 output [1, 16, 256] -> 16 * 256 * 2 bytes
  assert q_proj.activation_bytes == 16 * 256 * 2

  sdpa = next(n for n in ir_folded.nodes if "scaled_dot_product_attention" in n.op)
  # 2 * B(1) * H_q(4) * L_q(16) * L_kv(16) * (D_qk(64) + D_v(64))
  assert sdpa.flops == 2 * 1 * 4 * 16 * 16 * (64 + 64)

  # Folded full_flops must match unfolded traced_flops exactly!
  assert ir_folded.summary.traced_flops < ir_folded.summary.full_flops
  assert ir_folded.summary.full_flops == ir_full.summary.traced_flops
  assert ir_folded.summary.traced_activation_bytes > 0
  assert ir_folded.summary.full_activation_bytes >= ir_folded.summary.traced_activation_bytes


def test_trace_model_is_thread_safe_under_concurrent_calls() -> None:
  cfg = Qwen2Config(
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=512,
    dtype="bfloat16",
  )

  def _run(mode: TraceMode) -> GraphIR:
    return trace_model(cfg, mode=mode, seq_len=8, cache_len=16, fold_layers=True)

  modes: list[TraceMode] = ["prefill", "decode", "prefill", "decode"]
  with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(_run, modes))

  assert len(results) == 4
  for mode, ir in zip(modes, results, strict=True):
    _assert_dag_invariants(ir)
    assert ir.trace.mode == mode


def test_inlines_wrap_with_set_grad_enabled_subgraphs() -> None:
  import torch
  from torch import nn
  from torch.utils.flop_counter import FlopCounterMode
  from transformers import DeepseekV32Config, ReformerConfig

  from llm_dag_tracer.meta_loader import PreparedModel
  from llm_dag_tracer.schema import LayerFoldingInfo, ModelMetadata
  from llm_dag_tracer.tracer import _export_program, _extract_graph_ir

  # 1. Custom module with nested torch.no_grad() + torch.enable_grad() blocks.
  class _NestedGradBlock(nn.Module):
    def __init__(self) -> None:
      super().__init__()
      self.outer_proj = nn.Linear(16, 16, bias=False)
      self.inner_proj = nn.Linear(16, 8, bias=False)
      self.out_proj = nn.Linear(8, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      with torch.no_grad():
        h = self.outer_proj(x)
        with torch.enable_grad():
          h = self.inner_proj(h)
      return self.out_proj(h)

  mod = _NestedGradBlock()
  x_cpu = torch.randn(2, 4, 16)
  with FlopCounterMode(display=False) as counter:
    mod(x_cpu)
  expected_flops = int(counter.get_total_flops())

  mod_meta = _NestedGradBlock().to("meta")
  prep = PreparedModel(
    wrapper=mod_meta,
    root_config=None,
    example_inputs=(torch.empty(2, 4, 16, device="meta"),),
    input_names=["x"],
    output_names=["y"],
    metadata=ModelMetadata(
      model_id="nested-grad",
      model_type="custom",
      architectures=["_NestedGradBlock"],
      component="text",
      dtype="float32",
    ),
    folding=LayerFoldingInfo(
      folded=False,
      original_num_layers=1,
      traced_num_layers=1,
      mappings=[],
    ),
    full_param_count=sum(p.numel() for p in mod_meta.parameters()),
    full_param_bytes=sum(p.numel() * 4 for p in mod_meta.parameters()),
    traced_param_count=sum(p.numel() for p in mod_meta.parameters()),
    traced_param_bytes=sum(p.numel() * 4 for p in mod_meta.parameters()),
    estimated_quantized_param_bytes=None,
    warnings=[],
  )

  # Confirm torch.export actually emits wrap_with_set_grad_enabled before inlining
  # (reverse-validating the test cannot pass vacuously).
  ep_raw, _, _ = _export_program(prep)
  assert any(
    "wrap_with_set_grad_enabled" in str(n.target)
    for n in ep_raw.graph.nodes
    if n.op == "call_function"
  )

  for gran in ("module", "aten"):
    ep, strategy, warns = _export_program(prep)
    ir = _extract_graph_ir(
      ep,
      prep,
      mode="prefill",
      granularity=gran,
      batch_size=2,
      seq_len=4,
      cache_len=0,
      fold_layers=False,
      export_strategy=strategy,
      warnings=warns,
    )
    _assert_dag_invariants(ir)
    assert not any("wrap_with_set_grad_enabled" in n.op for n in ir.nodes)
    assert ir.summary.full_flops == expected_flops
    if gran == "module":
      labels = {n.label for n in ir.nodes if n.op == "nn.Linear"}
      assert {"outer_proj", "inner_proj", "out_proj"} == labels

  # 2. ReformerForMaskedLM previously produced 23 ops and full_flops=0.
  ref_cfg = ReformerConfig(architectures=["ReformerForMaskedLM"])
  ref_mod = trace_model(ref_cfg, component="auto", granularity="module", seq_len=8, enrich=False)
  ref_aten = trace_model(ref_cfg, component="auto", granularity="aten", seq_len=8, enrich=False)
  _assert_dag_invariants(ref_mod)
  _assert_dag_invariants(ref_aten)
  assert not any("wrap_with_set_grad_enabled" in n.op for n in ref_mod.nodes)
  assert not any("wrap_with_set_grad_enabled" in n.op for n in ref_aten.nodes)
  assert ref_mod.summary.full_flops > 0
  assert ref_mod.summary.full_flops == ref_aten.summary.full_flops

  # 3. DeepSeek-V3.2 Lightning Indexer (wrapped in torch.no_grad) is now exposed.
  ds_cfg = DeepseekV32Config(architectures=["DeepseekV32ForCausalLM"])
  ds_mod = trace_model(ds_cfg, component="auto", granularity="module", seq_len=8, enrich=False)
  ds_aten = trace_model(ds_cfg, component="auto", granularity="aten", seq_len=8, enrich=False)
  _assert_dag_invariants(ds_mod)
  _assert_dag_invariants(ds_aten)
  assert not any("wrap_with_set_grad_enabled" in n.op for n in ds_mod.nodes)
  assert any("indexer" in n.namespace and n.op == "nn.Linear" for n in ds_mod.nodes)
  assert ds_mod.summary.full_flops == ds_aten.summary.full_flops


def test_param_breakdown_and_active_param_counts() -> None:
  """Verifies exact param_breakdown conservation, norm/router attribution, tie dedup, and folding parity."""
  from transformers import Qwen3_5MoeTextConfig, Qwen3Config, T5Config

  from llm_dag_tracer.tracer import _compute_active_param_counts

  # 1. Dense untied Qwen3 (includes q_norm / k_norm deterministically in `norm`).
  q3_cfg = Qwen3Config(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=256,
    tie_word_embeddings=False,
    dtype="bfloat16",
  )
  q3_fold = trace_model(q3_cfg, seq_len=8, fold_layers=True)
  q3_full = trace_model(q3_cfg, seq_len=8, fold_layers=False)
  assert q3_fold.summary.param_breakdown is not None
  assert q3_fold.summary.param_breakdown == q3_full.summary.param_breakdown
  pb_q3 = q3_fold.summary.param_breakdown
  assert pb_q3.total() == q3_fold.summary.full_param_count
  assert pb_q3.embedding == 256 * 64
  assert pb_q3.output_head == 256 * 64
  assert pb_q3.norm == 4 * (16 + 16 + 64 + 64) + 64
  assert pb_q3.moe_routed == 0
  assert pb_q3.moe_shared == 0
  assert pb_q3.router == 0
  assert pb_q3.other == 0
  assert q3_fold.summary.active_param_count_incl_embedding == q3_fold.summary.full_param_count
  assert (
    q3_fold.summary.active_param_count_excl_embedding
    == q3_fold.summary.full_param_count - pb_q3.embedding
  )

  # 2. Dense tied Qwen2: shared embed_tokens/lm_head counted once in `embedding`, `output_head == 0`.
  q2_tied = trace_model(
    Qwen2Config(
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=3,
      num_attention_heads=4,
      num_key_value_heads=2,
      vocab_size=256,
      tie_word_embeddings=True,
      dtype="bfloat16",
    ),
    seq_len=8,
    fold_layers=True,
  )
  pb_q2 = q2_tied.summary.param_breakdown
  assert pb_q2 is not None
  assert pb_q2.total() == q2_tied.summary.full_param_count
  assert pb_q2.embedding == 256 * 64
  assert pb_q2.output_head == 0
  assert q2_tied.summary.active_param_count_incl_embedding == q2_tied.summary.full_param_count
  assert (
    q2_tied.summary.active_param_count_excl_embedding == q2_tied.summary.full_param_count - 256 * 64
  )

  # 3. Pure MoE Qwen3-MoE (folded vs unfolded exact 0-diff parity).
  q3_moe_cfg = Qwen3MoeConfig(
    hidden_size=64,
    intermediate_size=128,
    moe_intermediate_size=32,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_experts=8,
    num_experts_per_tok=2,
    decoder_sparse_step=1,
    vocab_size=256,
    dtype="bfloat16",
  )
  q3m_fold = trace_model(q3_moe_cfg, seq_len=8, fold_layers=True)
  q3m_full = trace_model(q3_moe_cfg, seq_len=8, fold_layers=False)
  assert q3m_fold.summary.param_breakdown is not None
  assert q3m_fold.summary.param_breakdown == q3m_full.summary.param_breakdown
  pb_q3m = q3m_fold.summary.param_breakdown
  assert pb_q3m.total() == q3m_fold.summary.full_param_count
  assert pb_q3m.dense_ffn == 0
  assert pb_q3m.moe_shared == 0
  assert pb_q3m.router == 4 * 8 * 64
  assert pb_q3m.moe_routed == 4 * 8 * 3 * 64 * 32
  expected_inactive = pb_q3m.moe_routed * (8 - 2) // 8
  assert (
    q3m_fold.summary.active_param_count_incl_embedding
    == q3m_fold.summary.full_param_count - expected_inactive
  )
  assert q3m_fold.summary.active_param_count_excl_embedding == (
    q3m_fold.summary.full_param_count - expected_inactive - pb_q3m.embedding
  )
  assert (
    q3m_fold.summary.active_param_count_incl_embedding
    == q3m_full.summary.active_param_count_incl_embedding
  )

  # 4. DeepSeek-V3 mini (mixed dense + MoE + shared expert + MLA sub-layer norms, folded vs unfolded).
  ds_mini_cfg = DeepseekV3Config(
    hidden_size=64,
    intermediate_size=128,
    moe_intermediate_size=32,
    num_hidden_layers=5,
    first_k_dense_replace=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    kv_lora_rank=16,
    q_lora_rank=24,
    qk_rope_head_dim=8,
    v_head_dim=16,
    qk_nope_head_dim=8,
    n_routed_experts=8,
    n_group=2,
    topk_group=1,
    num_experts_per_tok=2,
    n_shared_experts=1,
    vocab_size=256,
    dtype="bfloat16",
  )
  ds_fold = trace_model(ds_mini_cfg, seq_len=8, fold_layers=True)
  ds_full = trace_model(ds_mini_cfg, seq_len=8, fold_layers=False)
  assert ds_fold.summary.param_breakdown is not None
  assert ds_fold.summary.param_breakdown == ds_full.summary.param_breakdown
  pb_ds = ds_fold.summary.param_breakdown
  assert pb_ds.total() == ds_fold.summary.full_param_count
  assert pb_ds.dense_ffn == 2 * 3 * 64 * 128
  assert pb_ds.moe_shared == 3 * 3 * 64 * 32
  assert pb_ds.moe_routed == 3 * 8 * 3 * 64 * 32
  assert pb_ds.router == 3 * 8 * 64
  assert pb_ds.norm == 5 * (24 + 16 + 64 + 64) + 64
  assert pb_ds.other == 0

  # 5. DeepSeek-V3 671B exact reference numbers.
  ds_671b = trace_model(
    DeepseekV3Config(
      hidden_size=7168,
      intermediate_size=18432,
      moe_intermediate_size=2048,
      num_hidden_layers=61,
      first_k_dense_replace=3,
      num_attention_heads=128,
      num_key_value_heads=128,
      kv_lora_rank=512,
      q_lora_rank=1536,
      qk_rope_head_dim=64,
      v_head_dim=128,
      qk_nope_head_dim=128,
      n_routed_experts=256,
      num_experts_per_tok=8,
      n_shared_experts=1,
      vocab_size=129280,
      dtype="bfloat16",
    ),
    seq_len=8,
    fold_layers=True,
  )
  assert ds_671b.summary.full_param_count == 671_026_404_352
  assert ds_671b.summary.active_param_count_excl_embedding == 36_625_603_584
  assert ds_671b.summary.active_param_count_incl_embedding == 37_552_282_624
  pb_671b = ds_671b.summary.param_breakdown
  assert pb_671b is not None
  assert pb_671b.total() == 671_026_404_352
  assert pb_671b.embedding == 926_679_040
  assert pb_671b.output_head == 926_679_040
  assert pb_671b.attention_or_ssm == 11_413_422_080
  assert pb_671b.dense_ffn == 1_189_085_184
  assert pb_671b.moe_routed == 653_908_770_816
  assert pb_671b.moe_shared == 2_554_331_136
  assert pb_671b.router == 106_430_464
  assert pb_671b.norm == 1_006_592
  assert pb_671b.other == 0

  # 6. Hybrid GDN Qwen3.5 (dense + MoE with shared_expert_gate attributed to moe_shared).
  q35 = trace_model(
    Qwen3_5TextConfig(
      hidden_size=64,
      intermediate_size=128,
      num_hidden_layers=4,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=16,
      linear_num_key_heads=2,
      linear_num_value_heads=4,
      linear_key_head_dim=16,
      linear_value_head_dim=16,
      linear_conv_kernel_dim=4,
      layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
      vocab_size=256,
      dtype="bfloat16",
    ),
    seq_len=8,
    fold_layers=True,
  )
  assert q35.summary.param_breakdown is not None
  assert q35.summary.param_breakdown.total() == q35.summary.full_param_count
  assert q35.summary.param_breakdown.other == 0
  assert q35.summary.param_breakdown.attention_or_ssm > 0

  q35m = trace_model(
    Qwen3_5MoeTextConfig(
      hidden_size=64,
      moe_intermediate_size=32,
      shared_expert_intermediate_size=32,
      num_hidden_layers=2,
      num_attention_heads=4,
      num_key_value_heads=2,
      head_dim=16,
      num_experts=4,
      num_experts_per_tok=2,
      linear_num_key_heads=2,
      linear_num_value_heads=4,
      linear_key_head_dim=16,
      linear_value_head_dim=16,
      linear_conv_kernel_dim=4,
      layer_types=["linear_attention", "full_attention"],
      vocab_size=256,
      dtype="bfloat16",
    ),
    seq_len=8,
    fold_layers=True,
  )
  pb_q35m = q35m.summary.param_breakdown
  assert pb_q35m is not None
  assert pb_q35m.total() == q35m.summary.full_param_count
  assert pb_q35m.moe_shared == 2 * (3 * 64 * 32 + 64)
  assert pb_q35m.router == 2 * 4 * 64
  assert pb_q35m.other == 0

  # 7. Untied Seq2Seq decoder classifies standalone lm_head as output_head (not other).
  # Note: T5Config.__init__ resets tie_word_embeddings=True unless mutated on the instance.
  t5_cfg = T5Config(
    vocab_size=256,
    d_model=64,
    d_kv=16,
    d_ff=128,
    num_layers=2,
    num_decoder_layers=2,
    num_heads=4,
  )
  t5_cfg.tie_word_embeddings = False
  t5_dec = trace_model(
    t5_cfg,
    component="decoder",
    seq_len=8,
    fold_layers=True,
  )
  pb_t5 = t5_dec.summary.param_breakdown
  assert pb_t5 is not None
  assert pb_t5.total() == t5_dec.summary.full_param_count
  assert pb_t5.embedding == 256 * 64
  assert pb_t5.output_head == 256 * 64
  assert pb_t5.other == 0

  # 8. Missing top-k on an MoE model yields None instead of guessing active params.
  assert _compute_active_param_counts(1000, pb_q3m, 8, None) == (None, None)
  assert _compute_active_param_counts(1000, pb_q3m, None, 2) == (None, None)
  assert _compute_active_param_counts(1000, pb_q3m, 4, 8) == (None, None)


def test_context_rope_and_kv_cache_summaries() -> None:
  """Verifies max_position_embeddings, rope_theta/rope_scaling, and decode KvCacheSummary."""
  from transformers import AutoConfig, GPT2Config, Qwen3Config

  from llm_dag_tracer.schema import LayerFoldingInfo, TensorSpec
  from llm_dag_tracer.tracer import _compute_kv_cache_summary

  # 1. GQA Qwen3: unscaled default RoPE omits rope_scaling; prefill has kv_cache=None;
  #    decode matches folded vs unfolded and stays batch-1 normalized when batch_size=2.
  q3_cfg = Qwen3Config(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=32768,
    vocab_size=256,
    dtype="bfloat16",
  )
  q3_pre = trace_model(q3_cfg, mode="prefill", seq_len=8, fold_layers=True)
  assert q3_pre.model.max_position_embeddings == 32768
  assert q3_pre.model.rope_theta == 10000.0
  assert q3_pre.model.rope_scaling is None
  assert q3_pre.summary.kv_cache is None

  q3_dec_fold = trace_model(q3_cfg, mode="decode", cache_len=64, fold_layers=True)
  q3_dec_full = trace_model(q3_cfg, mode="decode", cache_len=64, fold_layers=False)
  q3_dec_b2 = trace_model(q3_cfg, mode="decode", batch_size=2, cache_len=64, fold_layers=True)
  kv_q3 = q3_dec_fold.summary.kv_cache
  assert kv_q3 is not None
  assert kv_q3 == q3_dec_full.summary.kv_cache
  assert kv_q3 == q3_dec_b2.summary.kv_cache
  assert kv_q3.cache_kind == "standard_kv"
  assert kv_q3.per_layer_elems_per_token == [64, 64, 64, 64]
  assert kv_q3.total_elems_per_token == 256
  assert kv_q3.total_bytes_per_token == 512
  assert kv_q3.fixed_state_bytes == 0

  # 2. MLA DeepSeek-V3 (full 61 layers + YaRN scaling): 576 elems/L/tok, 8.58 GiB @ 128K.
  ds_cfg = DeepseekV3Config.from_dict(
    {
      "hidden_size": 7168,
      "intermediate_size": 18432,
      "moe_intermediate_size": 2048,
      "num_hidden_layers": 61,
      "first_k_dense_replace": 3,
      "num_attention_heads": 128,
      "num_key_value_heads": 128,
      "kv_lora_rank": 512,
      "q_lora_rank": 1536,
      "qk_rope_head_dim": 64,
      "v_head_dim": 128,
      "qk_nope_head_dim": 128,
      "n_routed_experts": 256,
      "num_experts_per_tok": 8,
      "n_shared_experts": 1,
      "max_position_embeddings": 163840,
      "rope_scaling": {
        "type": "yarn",
        "factor": 40,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32,
        "beta_slow": 1,
      },
      "vocab_size": 129280,
      "dtype": "bfloat16",
    }
  )
  ds_dec = trace_model(ds_cfg, mode="decode", cache_len=128, fold_layers=True)
  assert ds_dec.model.max_position_embeddings == 163840
  assert ds_dec.model.rope_theta == 10000.0
  assert ds_dec.model.rope_scaling is not None
  assert ds_dec.model.rope_scaling["rope_type"] == "yarn"
  assert ds_dec.model.rope_scaling["factor"] == 40
  assert ds_dec.model.rope_scaling["mscale"] == 1.0
  kv_ds = ds_dec.summary.kv_cache
  assert kv_ds is not None
  assert kv_ds.cache_kind == "mla_compressed"
  assert kv_ds.per_layer_elems_per_token == [576] * 61
  assert kv_ds.total_elems_per_token == 61 * 576
  assert kv_ds.total_bytes_per_token == 61 * 576 * 2
  assert kv_ds.fixed_state_bytes == 0
  gib_128k = (kv_ds.total_bytes_per_token * 131072) / (1024**3)
  assert abs(gib_128k - 8.578125) < 1e-9

  # 3. Hybrid GDN Qwen3.5: partial_rotary_factor kept in rope_scaling, hybrid fixed + KV cache.
  q35_cfg = Qwen3_5TextConfig(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    layer_types=[
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
      "linear_attention",
      "linear_attention",
      "linear_attention",
      "full_attention",
    ],
    vocab_size=1024,
    dtype="bfloat16",
  )
  q35_fold = trace_model(q35_cfg, mode="decode", cache_len=64, fold_layers=True)
  q35_full = trace_model(q35_cfg, mode="decode", cache_len=64, fold_layers=False)
  assert q35_fold.model.rope_theta == 10000.0
  assert q35_fold.model.rope_scaling is not None
  assert q35_fold.model.rope_scaling["partial_rotary_factor"] == 0.25
  kv_q35 = q35_fold.summary.kv_cache
  assert kv_q35 is not None
  assert kv_q35 == q35_full.summary.kv_cache
  assert kv_q35.cache_kind == "hybrid"
  assert kv_q35.per_layer_elems_per_token == [0, 0, 0, 256, 0, 0, 0, 256]
  assert kv_q35.total_elems_per_token == 512
  assert kv_q35.total_bytes_per_token == 1024
  assert kv_q35.fixed_state_bytes == 6 * (256 * 4 * 2 + 4 * 32 * 32 * 4)

  # 4. Heterogeneous Gemma4: nested rope_scaling, distinct sliding vs full head dims, and KV sharing.
  g4_cfg = AutoConfig.for_model(
    "gemma4_text",
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=4,
    num_kv_shared_layers=0,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_global_key_value_heads=1,
    head_dim=32,
    global_head_dim=64,
    sliding_window=32,
    layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
    vocab_size=256,
    dtype="bfloat16",
  )
  g4_dec = trace_model(g4_cfg, mode="decode", cache_len=64, fold_layers=True)
  assert g4_dec.model.max_position_embeddings == 131072
  assert g4_dec.model.rope_theta == 1_000_000.0
  assert g4_dec.model.rope_scaling is not None
  assert set(g4_dec.model.rope_scaling.keys()) >= {"sliding_attention", "full_attention"}
  assert g4_dec.model.rope_scaling["full_attention"]["rope_type"] == "proportional"
  kv_g4 = g4_dec.summary.kv_cache
  assert kv_g4 is not None
  assert kv_g4.cache_kind == "standard_kv"
  assert kv_g4.per_layer_elems_per_token == [128, 128, 128, 256]
  assert kv_g4.total_elems_per_token == 640
  assert kv_g4.total_bytes_per_token == 1280

  g4_shared_cfg = AutoConfig.for_model(
    "gemma4_text",
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=4,
    num_kv_shared_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_global_key_value_heads=1,
    head_dim=32,
    global_head_dim=64,
    sliding_window=32,
    layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    vocab_size=256,
    dtype="bfloat16",
  )
  g4_shared = trace_model(g4_shared_cfg, mode="decode", cache_len=64, fold_layers=True)
  assert g4_shared.summary.kv_cache is not None
  assert g4_shared.summary.kv_cache.per_layer_elems_per_token == [128, 256, 0, 0]
  assert g4_shared.summary.kv_cache.total_elems_per_token == 384

  # 5. Non-RoPE GPT-2 (`n_positions`) and pure linear-state decode helper check.
  gpt2_pre = trace_model(
    GPT2Config(n_embd=64, n_layer=2, n_head=4, n_positions=1024, vocab_size=256),
    mode="prefill",
    seq_len=8,
  )
  assert gpt2_pre.model.max_position_embeddings == 1024
  assert gpt2_pre.model.rope_theta is None
  assert gpt2_pre.model.rope_scaling is None

  lin_kv = _compute_kv_cache_summary(
    "decode",
    [
      TensorSpec(name="past_conv_0", shape=[2, 64, 4], dtype="bfloat16"),
      TensorSpec(name="past_recurrent_0", shape=[2, 4, 16, 16], dtype="float32"),
    ],
    LayerFoldingInfo(folded=False, original_num_layers=1, traced_num_layers=1, mappings=[]),
  )
  assert lin_kv is not None
  assert lin_kv.cache_kind == "linear_state"
  assert lin_kv.total_elems_per_token == 0
  assert lin_kv.total_bytes_per_token == 0
  assert lin_kv.per_layer_elems_per_token == [0]
  assert lin_kv.fixed_state_bytes == 64 * 4 * 2 + 4 * 16 * 16 * 4


def test_trace_nn_module_with_folding_and_safetensors_audit(tmp_path: Path) -> None:
  import json
  import struct

  from torch import nn

  from llm_dag_tracer import (
    LayerFoldingInfo,
    LayerGroupMapping,
    ParamBreakdown,
    init_params_on_meta,
    trace_nn_module,
  )

  class _ToyBlock(nn.Module):
    def __init__(self, width: int) -> None:
      super().__init__()
      self.norm = nn.RMSNorm(width)
      self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      return x + self.proj(self.norm(x))

  class _ToyMultiBlock(nn.Module):
    def __init__(self, width: int, depth: int) -> None:
      super().__init__()
      self.in_proj = nn.Linear(16, width)
      self.blocks = nn.ModuleList([_ToyBlock(width) for _ in range(depth)])
      self.out_proj = nn.Linear(width, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      h = self.in_proj(x)
      for blk in self.blocks:
        h = blk(h)
      return self.out_proj(h)

  with init_params_on_meta():
    full_mod = _ToyMultiBlock(32, 4).to(torch.bfloat16)
    folded_mod = _ToyMultiBlock(32, 1).to(torch.bfloat16)

  # Build stub checkpoint matching the full 4-layer model (zero payload bytes written beyond header).
  ckpt_dir = tmp_path / "toy_ckpt"
  ckpt_dir.mkdir()
  (ckpt_dir / "config.json").write_text(json.dumps({"width": 32, "depth": 4}), encoding="utf-8")
  header: dict[str, object] = {"__metadata__": {"format": "pt"}}
  offset = 0
  for name, param in full_mod.named_parameters():
    nbytes = param.numel() * 2
    header[name] = {
      "dtype": "BF16",
      "shape": list(param.shape),
      "data_offsets": [offset, offset + nbytes],
    }
    offset += nbytes
  raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
  (ckpt_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr)

  x_meta = torch.empty((1, 6, 16), dtype=torch.bfloat16, device="meta")
  ir_full = trace_nn_module(
    full_mod,
    (x_meta,),
    model_id="org/toy-custom",
    model_type="toy_custom",
    input_names=["x"],
    output_names=["y"],
    checkpoint_source=ckpt_dir,
  )
  folding = LayerFoldingInfo(
    folded=True,
    original_num_layers=4,
    traced_num_layers=1,
    mappings=[
      LayerGroupMapping(
        traced_layer_idx=0,
        archetype="blocks|uniform",
        original_layer_indices=[0, 1, 2, 3],
        repeat_count=4,
      )
    ],
  )
  ir_folded = trace_nn_module(
    folded_mod,
    (x_meta,),
    model_id="org/toy-custom",
    model_type="toy_custom",
    input_names=["x"],
    output_names=["y"],
    folding=folding,
    checkpoint_source=ckpt_dir,
  )
  assert ir_full.trace.export_strategy == "export_non_strict"
  assert ir_folded.trace.export_strategy == "export_non_strict"
  assert ir_folded.summary.full_param_count == ir_full.summary.full_param_count
  assert ir_folded.summary.full_flops == ir_full.summary.full_flops
  assert ir_folded.summary.param_breakdown is not None
  assert ir_folded.summary.param_breakdown.total() == ir_folded.summary.full_param_count
  assert (
    sum(n.flops * (n.repeat_count or 1) for n in ir_folded.nodes if n.kind == "op")
    == ir_folded.summary.full_flops
  )
  assert ir_folded.enrichment is not None
  assert ir_folded.enrichment.safetensors is not None
  assert ir_folded.enrichment.safetensors.missing_traced_weights == []
  assert ir_folded.enrichment.safetensors.total_bytes == offset

  with pytest.raises(ValueError, match="param_breakdown"):
    trace_nn_module(
      folded_mod,
      (x_meta,),
      model_id="org/toy-custom",
      full_param_count=999,
      param_breakdown=ParamBreakdown(other=1),
    )
