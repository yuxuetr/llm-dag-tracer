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
