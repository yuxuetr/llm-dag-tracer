"""Rewire real exported operators without changing dimensions or operator counts."""

import pytest
from transformers import Qwen3Config

from llm_dag_tracer import extract_graph
from llm_dag_tracer.semantics import check_paths


@pytest.fixture(scope="module")
def dense():
  cfg = Qwen3Config(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=256,
  )
  return extract_graph(cfg, seq_len=8, fold_layers=False, enrich=False)


def rewire(ir, node, port, source, output=0):
  edge = next(e for e in ir.edges if (e.dst_node, e.dst_port) == (node.id, port))
  assert node.inputs[port].shape == source.outputs[output].shape
  node.inputs[port].source_node_id = edge.src_node = source.id
  node.inputs[port].source_output_index = edge.src_port = output


def find(ir, suffix):
  wid = next(w.id for w in ir.weights if w.fqn.endswith(suffix))
  return next(n for n in ir.nodes if any(t.weight_id == wid for t in n.inputs))


def parent(ir, node, port=0):
  return next(n for n in ir.nodes if n.id == node.inputs[port].source_node_id)


def test_qkv_and_rope(dense):
  assert check_paths(dense)["qkv_rope"] == "match"
  ir = dense.model_copy(deep=True)
  attention = next(n for n in ir.nodes if "scaled_dot_product_attention" in n.op)
  k, v = parent(ir, attention, 1), parent(ir, attention, 2)
  rewire(ir, attention, 1, v)
  rewire(ir, attention, 2, k)
  assert check_paths(ir)["qkv_rope"] == "mismatch"
  rewire(ir, attention, 1, k)
  rewire(ir, attention, 2, v)
  q = parent(ir, attention)
  rewire(ir, attention, 0, parent(ir, parent(ir, q)))
  assert check_paths(ir)["qkv_rope"] == "mismatch"
  ir.nodes.clear()
  assert check_paths(ir)["qkv_rope"] == "unsupported"


def test_residual_and_norm(dense):
  ir = dense.model_copy(deep=True)
  for n in ir.nodes:
    n.id = "renumbered_" + n.id
    for t in n.inputs:
      if t.source_node_id:
        t.source_node_id = "renumbered_" + t.source_node_id
  for e in ir.edges:
    e.src_node = "renumbered_" + e.src_node
    e.dst_node = "renumbered_" + e.dst_node
  assert check_paths(ir)["pre_norm_residual"] == "match"
  out = find(ir, "0.self_attn.o_proj.weight")
  add = next(n for n in ir.nodes if any(t.source_node_id == out.id for t in n.inputs))
  norm = find(ir, "0.input_layernorm.weight")
  rewire(ir, add, 0, norm)
  assert check_paths(ir)["pre_norm_residual"] == "mismatch"
  ir = dense.model_copy(deep=True)
  rewire(ir, find(ir, "0.mlp.up_proj.weight"), 0, find(ir, "0.input_layernorm.weight"))
  assert check_paths(ir)["pre_norm_residual"] == "mismatch"


def test_swiglu(dense):
  ir = dense.model_copy(deep=True)
  assert check_paths(ir)["swiglu"] == "match"
  gate, up, down = [find(ir, "1.mlp." + role + "_proj.weight") for role in ("gate", "up", "down")]
  product = parent(ir, down)
  silu = parent(ir, product)
  rewire(ir, silu, 0, up)
  rewire(ir, product, 1, gate)
  assert check_paths(ir)["swiglu"] == "mismatch"
  rewire(ir, silu, 0, gate)
  rewire(ir, product, 1, up)
  rewire(ir, down, 0, up)
  assert check_paths(ir)["swiglu"] == "mismatch"


def test_expert_ports_and_aggregation():
  from transformers import Qwen3MoeConfig

  cfg = Qwen3MoeConfig(
    hidden_size=64,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=48,
    vocab_size=256,
  )
  ir = extract_graph(cfg, seq_len=8, enrich=False)
  assert check_paths(ir)["expert_routing"] == "match"
  top = next(n for n in ir.nodes if n.op == "aten.topk.default")
  indices = parent(ir, find(ir, "experts.down_proj"), 1)
  rewire(ir, indices, 0, top, 0)
  assert check_paths(ir)["expert_routing"] == "mismatch"
  rewire(ir, indices, 0, top, 1)
  total = next(n for n in ir.nodes if n.op == "aten.sum.dim_IntList" and "experts" in n.namespace)
  product = parent(ir, total)
  rewire(ir, total, 0, parent(ir, product))
  assert check_paths(ir)["expert_routing"] == "mismatch"
  rewire(ir, total, 0, product)
  top.op = "custom.opaque"
  assert check_paths(ir)["expert_routing"] == "unsupported"
