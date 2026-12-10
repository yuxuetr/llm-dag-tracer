"""Tests for GraphIR schema serialization and tensor size helpers."""

import json

from llm_dag_tracer.exporter import ir_to_model_explorer_graph
from llm_dag_tracer.repo_probe import _remap_folded_fqn
from llm_dag_tracer.schema import (
  SCHEMA_VERSION,
  Edge,
  GenerationInfo,
  GraphIR,
  GraphSummary,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  OpNode,
  PreprocessorInfo,
  RepoEnrichment,
  SafetensorsAudit,
  SafetensorsDtypeStat,
  TensorSpec,
  TokenizerInfo,
  TraceConfig,
  WeightSpec,
  lookup_folded_origin,
  lookup_folded_repeat,
  normalize_dtype,
  normalize_safetensors_dtype,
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


def test_enrichment_models_and_safetensors_dtype_normalization() -> None:
  assert normalize_safetensors_dtype("BF16") == "bfloat16"
  assert normalize_safetensors_dtype("F8_E4M3") == "float8_e4m3fn"
  assert normalize_safetensors_dtype("F32") == "float32"
  assert normalize_safetensors_dtype("I32") == "int32"

  enrichment = RepoEnrichment(
    repo_kind="transformers",
    source="deepseek-ai/DeepSeek-V3",
    files_loaded=["model.safetensors.index.json", "generation_config.json"],
    safetensors=SafetensorsAudit(
      sharded=True,
      num_shards=163,
      parsed_shards=163,
      all_shards_parsed=True,
      total_tensors=91991,
      total_params=684_531_386_000,
      total_bytes=688_574_839_360,
      index_total_size=1_369_062_772_000,
      dtype_breakdown=[
        SafetensorsDtypeStat(
          dtype="float8_e4m3fn",
          tensor_count=45808,
          param_count=680_571_043_840,
          bytes=680_571_043_840,
        )
      ],
      extra_layer_indices=[61],
      extra_key_prefixes={"model.layers.61": 1564},
    ),
    preprocessor=PreprocessorInfo(
      source_file="preprocessor_config.json",
      min_pixels=3136,
      max_pixels=12845056,
    ),
    generation=GenerationInfo(temperature=0.6, top_p=0.95, eos_token_id=[1, 2]),
    tokenizer=TokenizerInfo(
      tokenizer_class="LlamaTokenizerFast",
      added_tokens_count=33,
      special_tokens_count=27,
      has_chat_template=True,
    ),
  )
  encoded = enrichment.model_dump_json()
  assert RepoEnrichment.model_validate_json(encoded) == enrichment


def test_multi_stack_folded_origin_and_group_attrs() -> None:
  """Multi-stack path-qualified folding disambiguates origin remapping and group attributes."""
  folding = LayerFoldingInfo(
    folded=True,
    original_num_layers=45,
    traced_num_layers=4,
    mappings=[
      LayerGroupMapping(
        traced_layer_idx=0,
        archetype="vision_tower/layers|vision_encoder",
        original_layer_indices=list(range(26)),
        repeat_count=26,
      ),
      LayerGroupMapping(
        traced_layer_idx=1,
        archetype="vision_tower/layers|vision_encoder_last",
        original_layer_indices=[26],
        repeat_count=1,
      ),
      LayerGroupMapping(
        traced_layer_idx=0,
        archetype="language_model/layers|vlm_language_model",
        original_layer_indices=list(range(17)),
        repeat_count=17,
      ),
      LayerGroupMapping(
        traced_layer_idx=1,
        archetype="language_model/layers|vlm_language_model_last",
        original_layer_indices=[17],
        repeat_count=1,
      ),
    ],
  )

  # Path-qualified lookup_folded_repeat & lookup_folded_origin must resolve distinct stacks.
  assert (
    lookup_folded_repeat(
      folding, "layers", 0, namespace="model/vision_tower/encoder/layers.0"
    )
    == 26
  )
  assert (
    lookup_folded_repeat(
      folding, "layers", 0, namespace="model/language_model/layers.0"
    )
    == 17
  )
  assert (
    lookup_folded_origin(
      folding, "layers", 1, namespace="model/vision_tower/encoder/layers.1"
    )
    == 26
  )
  assert (
    lookup_folded_origin(
      folding, "layers", 1, namespace="model/language_model/layers.1"
    )
    == 17
  )
  assert (
    _remap_folded_fqn(
      "model.vision_tower.encoder.layers.1.self_attn.q_proj.weight", folding
    )
    == "model.vision_tower.encoder.layers.26.self_attn.q_proj.weight"
  )
  assert (
    _remap_folded_fqn(
      "model.language_model.layers.1.self_attn.q_proj.weight", folding
    )
    == "model.language_model.layers.17.self_attn.q_proj.weight"
  )

  # Model Explorer export must annotate BOTH stacks without overwriting layers.0.
  ir = GraphIR(
    model=ModelMetadata(
      model_id="test/multi-stack",
      model_type="lerobot_pi0_fast",
      dtype="bfloat16",
    ),
    trace=TraceConfig(mode="prefill", granularity="module", seq_len=8),
    layer_folding=folding,
    summary=GraphSummary(
      num_nodes=4,
      num_ops=4,
      num_edges=0,
      traced_param_count=0,
      traced_param_bytes=0,
      full_param_count=0,
      full_param_bytes=0,
    ),
    nodes=[
      OpNode(
        id="op_v0",
        kind="op",
        op="nn.Linear",
        label="q_proj",
        namespace="model/vision_tower/encoder/layers.0/self_attn",
      ),
      OpNode(
        id="op_v1",
        kind="op",
        op="nn.Linear",
        label="q_proj",
        namespace="model/vision_tower/encoder/layers.1/self_attn",
      ),
      OpNode(
        id="op_l0",
        kind="op",
        op="nn.Linear",
        label="q_proj",
        namespace="model/language_model/layers.0/self_attn",
      ),
      OpNode(
        id="op_l1",
        kind="op",
        op="nn.Linear",
        label="q_proj",
        namespace="model/language_model/layers.1/self_attn",
      ),
    ],
  )
  me = ir_to_model_explorer_graph(ir)
  grp = me["groupNodeAttributes"]
  assert grp["model/vision_tower/encoder/layers.0"] == {
    "archetype": "vision_tower/layers|vision_encoder",
    "repeat_count": "26",
    "original_layers": "0..25",
  }
  assert grp["model/vision_tower/encoder/layers.1"] == {
    "archetype": "vision_tower/layers|vision_encoder_last",
    "repeat_count": "1",
    "original_layers": "26",
  }
  assert grp["model/language_model/layers.0"] == {
    "archetype": "language_model/layers|vlm_language_model",
    "repeat_count": "17",
    "original_layers": "0..16",
  }
  assert grp["model/language_model/layers.1"] == {
    "archetype": "language_model/layers|vlm_language_model_last",
    "repeat_count": "1",
    "original_layers": "17",
  }
