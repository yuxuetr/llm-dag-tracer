"""Tests for GraphIR schema serialization and tensor size helpers."""

import json

from llm_dag_tracer.schema import (
  SCHEMA_VERSION,
  Edge,
  GraphIR,
  GraphSummary,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  OpNode,
  TensorSpec,
  TraceConfig,
  WeightSpec,
  normalize_dtype,
  tensor_bytes,
  tensor_numel,
)


def test_dtype_and_byte_helpers() -> None:
  assert normalize_dtype("torch.bfloat16") == "bfloat16"
  assert normalize_dtype("float16") == "float16"
  assert tensor_numel([]) == 1
  assert tensor_numel([2, 4, 8]) == 64
  assert tensor_numel([1, -1, 64]) == 0
  assert tensor_bytes([1024, 2048], "bfloat16") == 1024 * 2048 * 2
  assert tensor_bytes([1024, 2048], "float32") == 1024 * 2048 * 4
  assert tensor_bytes([1024, 2048], "float8_e4m3fn") == 1024 * 2048
  assert tensor_bytes([1024, 2048], "int4") == 1024 * 1024


def test_graph_ir_json_roundtrip() -> None:
  ir = GraphIR(
    model=ModelMetadata(
      model_id="test/qwen-mock",
      model_type="qwen2",
      architectures=["Qwen2ForCausalLM"],
      dtype="bfloat16",
      hidden_size=4096,
      num_hidden_layers=32,
    ),
    trace=TraceConfig(mode="prefill", granularity="module", seq_len=16),
    layer_folding=LayerFoldingInfo(
      folded=True,
      original_num_layers=32,
      traced_num_layers=1,
      mappings=[
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="full_attention|dense",
          original_layer_indices=list(range(32)),
          repeat_count=32,
        )
      ],
    ),
    summary=GraphSummary(
      num_nodes=3,
      num_ops=1,
      num_edges=2,
      traced_param_count=16_777_216,
      traced_param_bytes=33_554_432,
      full_param_count=536_870_912,
      full_param_bytes=1_073_741_824,
      op_counts={"nn.Linear": 1},
    ),
    inputs=[TensorSpec(name="hidden_states", shape=[1, 16, 4096], dtype="bfloat16")],
    outputs=[TensorSpec(name="out", shape=[1, 16, 4096], dtype="bfloat16")],
    weights=[
      WeightSpec(
        id="w_0",
        fqn="model.layers.0.self_attn.q_proj.weight",
        kind="param",
        shape=[4096, 4096],
        dtype="bfloat16",
        numel=16_777_216,
        bytes=33_554_432,
      )
    ],
    nodes=[
      OpNode(
        id="input_0",
        kind="input",
        op="Placeholder",
        label="hidden_states",
        outputs=[TensorSpec(name="hidden_states", shape=[1, 16, 4096], dtype="bfloat16")],
      ),
      OpNode(
        id="op_0",
        kind="op",
        op="nn.Linear",
        label="q_proj",
        namespace="model/layers.0/self_attn",
        module_class="Linear",
        inputs=[
          TensorSpec(
            name="hidden_states",
            shape=[1, 16, 4096],
            dtype="bfloat16",
            role="activation",
            source_node_id="input_0",
            source_output_index=0,
          ),
          TensorSpec(
            name="model.layers.0.self_attn.q_proj.weight",
            shape=[4096, 4096],
            dtype="bfloat16",
            role="weight",
            weight_id="w_0",
          ),
        ],
        outputs=[TensorSpec(name="q_proj", shape=[1, 16, 4096], dtype="bfloat16")],
      ),
      OpNode(
        id="output_0",
        kind="output",
        op="Output",
        label="out",
        inputs=[
          TensorSpec(
            name="q_proj",
            shape=[1, 16, 4096],
            dtype="bfloat16",
            role="activation",
            source_node_id="op_0",
            source_output_index=0,
          )
        ],
        outputs=[TensorSpec(name="out", shape=[1, 16, 4096], dtype="bfloat16")],
      ),
    ],
    edges=[
      Edge(
        src_node="input_0",
        src_port=0,
        dst_node="op_0",
        dst_port=0,
        shape=[1, 16, 4096],
        dtype="bfloat16",
      ),
      Edge(
        src_node="op_0",
        src_port=0,
        dst_node="output_0",
        dst_port=0,
        shape=[1, 16, 4096],
        dtype="bfloat16",
      ),
    ],
  )

  raw = ir.model_dump_json()
  parsed = json.loads(raw)
  assert parsed["schema_version"] == SCHEMA_VERSION
  restored = GraphIR.model_validate_json(raw)
  assert restored == ir
