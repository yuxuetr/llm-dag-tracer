"""Check the OpenELM release without trusting repository code."""

import hashlib
import json
import math
from pathlib import Path

import pytest
import torch
from generative_cohort import load_pins
from transformers import AutoConfig, LlamaConfig

from llm_dag_tracer.meta_loader import classify_param_bucket, plan_layer_folding
from llm_dag_tracer.openelm import _Attention, _Block, check_graph, compare_release, trace

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = FIXTURES / "upstream/openelm-270m"
RAW = (ROOT / "config.json").read_bytes()
HEADER = (FIXTURES / "headers/openelm-270m.json").read_bytes()
PIN = next(p for p in load_pins(expansion=True) if p["repo"] == "apple/OpenELM-270M")
REV = PIN["revision"]
KV = [3] * 5 + [4] * 7 + [5] * 4
FFN = [
  768,
  1024,
  1280,
  1536,
  1792,
  2048,
  2560,
  2816,
  3072,
  3328,
  3584,
  3840,
  4352,
  4608,
  4864,
  5120,
]


def test_official_mapping():
  with pytest.raises(ValueError, match="custom code"):
    AutoConfig.from_pretrained(ROOT, local_files_only=True, trust_remote_code=False)


def test_release():
  result = compare_release(REV, RAW, HEADER)
  assert result["status"] == "match" and result["issues"] == {}
  assert result["sha256"] == PIN["sha256"] == hashlib.sha256(RAW).hexdigest()
  assert result["revision"] == REV and result["repo"] == PIN["repo"]
  assert result["raw_header_sha256"] == hashlib.sha256(HEADER).hexdigest()
  assert result["shared_embedding"] is True
  layers = result["layers"]
  assert [p["query_heads"] for p in layers] == [4 * h for h in KV]
  assert [p["kv_heads"] for p in layers] == KV
  assert [p["qkv_rows"] for p in layers] == [1152] * 5 + [1536] * 7 + [1920] * 4
  assert [p["ffn_width"] for p in layers] == FFN
  counts = [1280 * (640 * h + 3 * w + 2) + 128 for h, w in zip(KV, FFN, strict=True)]
  assert [p["parameters"] for p in layers] == counts
  inv = result["inventory"]
  assert inv["matched"] == 130 and inv["issues"] == {}
  assert inv["unique_params"] == 271_527_168 == sum(counts) + 32001 * 1280
  assert inv["storage_bytes"] == 1_086_108_672
  assert inv["buffer_bytes"] == inv["quant_aux_bytes"] == 0


@pytest.mark.parametrize("key", ["num_query_heads", "num_kv_heads", "ffn_multipliers"])
def test_positional_declarations(key):
  cfg = json.loads(RAW)
  values = cfg[key]
  values[4], values[12] = values[12], values[4]
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["status"] == "conflict"
  assert set(report["issues"]) == {"config.json/sha256", f"/{key}/4", f"/{key}/12"}
  assert report["issues"][f"/{key}/4"] == {
    "status": "conflict",
    "observed": values[4],
    "expected": values[12],
  }
  values[4], values[12] = values[12], values[4]
  values.pop()
  issues = compare_release(REV, json.dumps(cfg).encode(), HEADER)["issues"]
  assert issues[f"/{key}/15"]["status"] == "unknown"
  cfg[key] = values + values[:2]
  assert f"/{key}/16" in compare_release(REV, json.dumps(cfg).encode(), HEADER)["issues"]


@pytest.mark.parametrize(
  "field,wrong",
  [
    ("num_query_heads", 16),
    ("num_kv_heads", [4] * 16),
    ("ffn_multipliers", 4.0),
    ("share_input_output_layers", False),
    ("normalize_qk_projections", 1),
    ("num_gqa_groups", 2),
    ("head_dim", 128),
    ("ffn_dim_divisor", 128),
    ("qkv_multipliers", [0.5, True]),
    ("architectures", ["LlamaForCausalLM"]),
    (
      "auto_map",
      {
        "AutoConfig": "configuration_openelm.OpenELMConfig",
        "AutoModelForCausalLM": "modeling_openelm.OpenELMDecoderReplay",
      },
    ),
    ("model_type", "llama"),
    ("num_transformer_layers", 15),
  ],
)
def test_release_edit(field, wrong):
  cfg = json.loads(RAW)
  del cfg[field]
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["issues"]["/" + field]["status"] == "unknown"
  cfg[field] = wrong
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["status"] == "conflict" and "layers" not in report
  assert any(p.split("/")[1] == field for p in report["issues"])


@pytest.mark.parametrize("key", ["AutoConfig", "AutoModelForCausalLM"])
def test_parent_mapping_evidence(key):
  cfg = json.loads(RAW)
  expected = cfg["auto_map"].pop(key)
  path = "/auto_map/" + key
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["issues"][path] == {"status": "unknown", "expected": expected}
  cfg["auto_map"][key] = expected.lower()
  cfg["auto_map"]["AutoModel"] = expected
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["issues"][path]["status"] == "conflict"
  assert report["issues"]["/auto_map/AutoModel"]["status"] == "conflict"
  assert "layers" not in report and report["inventory"]["matched"] == 130


def test_missing_or_mixed_sources():
  for raw, header in ((None, HEADER), (RAW, None), (None, None)):
    assert compare_release(REV, raw, header)["status"] == "unknown"
  assert compare_release("0" * 40, RAW, HEADER)["status"] == "conflict"
  assert compare_release(REV, RAW, HEADER + b" ")["status"] == "conflict"
  with pytest.raises(ValueError, match="duplicate"):
    compare_release(REV, b'{"vocab_size":1,' + RAW[1:], HEADER)


def test_swapped_stored_projections():
  tensors = json.loads(HEADER)
  a, b = (f"transformer.layers.{i}.attn.qkv_proj.weight" for i in (4, 5))
  tensors[a], tensors[b] = tensors[b], tensors[a]
  report = compare_release(REV, RAW, json.dumps(tensors).encode())
  assert report["status"] == "conflict"
  inv = report["inventory"]
  assert inv["issues"] == {a: ["shape"], b: ["shape"]}
  assert inv["storage_bytes"] == 1_086_108_672 and inv["unique_params"] is None


def port_inventory(cfg, header):
  """Compare the MLX packed matrices and llama.cpp GGML axes with the Apple header."""
  shapes = {k: v["shape"] for k, v in header.items() if k != "__metadata__"}
  h, d, divisor = cfg["model_dim"], cfg["head_dim"], cfg["ffn_dim_divisor"]
  if not cfg["share_input_output_layers"] or "lm_head.weight" in shapes:
    raise ValueError("expected one shared token table")
  if not cfg["normalize_qk_projections"] or not cfg["ffn_with_glu"]:
    raise ValueError("expected Q/K norms and gated FFN")
  ggml = [(h, cfg["vocab_size"]), (h,)]
  for i, (q, kv, factor) in enumerate(
    zip(cfg["num_query_heads"], cfg["num_kv_heads"], cfg["ffn_multipliers"], strict=True)
  ):
    if (q, kv) != (4 * KV[i], KV[i]):
      raise ValueError(f"wrong QKV split at layer {i}")
    requested = h * factor
    width = max(1, math.floor(requested / divisor + 0.5)) * divisor
    if width < 0.9 * requested:
      width += divisor
    if width != FFN[i]:
      raise ValueError(f"wrong FFN width at layer {i}")
    # GGML puts input features first and separates the gate and up projections.
    prefix = f"transformer.layers.{i}."
    matrices = {
      "attn.qkv_proj": (h, (q + 2 * kv) * d),
      "attn.out_proj": (q * d, h),
      "attn.q_norm": (d,),
      "attn.k_norm": (d,),
      "attn_norm": (h,),
      "ffn_norm": (h,),
      "ffn.proj_2": (width, h),
    }
    ggml.extend(matrices.values())
    ggml.extend([(h, width), (h, width)])
    matrices["ffn.proj_1"] = (h, 2 * width)
    for name, axes in matrices.items():
      key = prefix + name + ".weight"
      if shapes.pop(key, None) != list(reversed(axes)):
        raise ValueError(f"incompatible projection {key}")
  if shapes != {
    "transformer.token_embeddings.weight": [cfg["vocab_size"], h],
    "transformer.norm.weight": [h],
  }:
    raise ValueError("wrong global tensors")
  return len(header) - 1, len(ggml), sum(map(math.prod, ggml))


def test_openelm_port_inventory():
  cfg = json.loads(RAW)
  header = json.loads(HEADER)
  assert port_inventory(cfg, header) == (130, 146, 271_527_168)
  # Preserve packed rows while changing the final Q/K/V split.
  cfg["num_query_heads"][-1] -= 2
  cfg["num_kv_heads"][-1] += 1
  with pytest.raises(ValueError, match="layer 15"):
    port_inventory(cfg, header)
  cfg = json.loads(RAW)
  header["lm_head.weight"] = header["transformer.token_embeddings.weight"]
  with pytest.raises(ValueError, match="shared"):
    port_inventory(cfg, header)
  del header["lm_head.weight"]
  del header["transformer.layers.15.attn.q_norm.weight"]
  with pytest.raises(ValueError, match="q_norm"):
    port_inventory(cfg, header)


def test_embedding_bucket():
  assert classify_param_bucket("transformer.token_embeddings.weight") == "embedding"
  assert classify_param_bucket("transformer.token_embeddings_aux.weight") == "other"


@pytest.fixture(scope="module", params=["prefill", "decode"])
def graphs(request):
  return tuple(
    trace(REV, RAW, HEADER, request.param, attention_only=part) for part in (False, True)
  )


def test_full_and_folded(graphs):
  full, attn = graphs
  assert not full.layer_folding.folded and full.layer_folding.traced_num_layers == 16
  assert attn.layer_folding.folded
  assert [m.original_layer_indices for m in attn.layer_folding.mappings] == [
    list(range(5)),
    list(range(5, 12)),
    list(range(12, 16)),
  ]
  assert attn.summary.full_param_count == 51_609_600 + 16 * 128
  assert full.summary.traced_param_count == full.summary.full_param_count == 271_527_168
  b = full.summary.param_breakdown
  assert (b.embedding, b.output_head, b.attention_or_ssm, b.dense_ffn, b.norm, b.other) == (
    40_960_000,
    0,
    51_609_600,
    178_913_280,
    44_288,
    0,
  )
  length = 8 if full.trace.mode == "prefill" else 14
  assert full.outputs[0].shape == [1, full.trace.seq_len, 32000]
  for graph in graphs:
    assert graph.model.source_revision is graph.model.config_sha256 is None
    assert graph.model.num_attention_heads is graph.model.num_key_value_heads is None
    assert graph.model.intermediate_size is None
    assert graph.summary.op_counts["aten.linear.default"] == (65 if graph is full else 6)
    for m in graph.layer_folding.mappings:
      j = m.traced_layer_idx
      for i in m.original_layer_indices:
        for k in (1, 2):
          actual = graph.outputs[2 * j + k]
          assert actual.shape == full.outputs[2 * i + k].shape == [1, KV[i], length, 64]
          assert actual.dtype == "float32"
    cache = graph.summary.kv_cache
    if length == 8:
      assert cache is None and len(graph.inputs) == 1
    else:
      assert cache.per_layer_elems_per_token == [128 * h for h in KV]
      assert cache.total_bytes_per_token == 32_256 and cache.fixed_state_bytes == 0
  keys = [t for t in full.outputs if t.name.startswith("present_key_")]
  assert len(keys) == 16


@pytest.mark.parametrize(
  "field,value",
  [
    ("num_attention_heads", 16),
    ("num_key_value_heads", 4),
    ("intermediate_size", 2048),
    ("source_revision", REV),
    ("resolved_class", "OpenELMForCausalLM"),
  ],
)
def test_scalar_or_official_identity_rejected(graphs, field, value):
  graph = graphs[0].model_copy(deep=False)
  graph.model = graph.model.model_copy(update={field: value})
  with pytest.raises(ValueError, match="metadata"):
    check_graph(graph)


def test_mutations(graphs):
  full, folded = graphs
  for graph in graphs:
    if graph.summary.kv_cache:
      edited = graph.model_copy(deep=False)
      edited.summary = graph.summary.model_copy(deep=True)
      elems = edited.summary.kv_cache.per_layer_elems_per_token
      elems[4], elems[5] = elems[5], elems[4]
      with pytest.raises(ValueError, match="cache summary"):
        check_graph(edited, attention_only=graph is folded)
    for side in ["outputs"] + (["inputs"] if graph.trace.mode == "decode" else []):
      edited = graph.model_copy(deep=False)
      items = [t.model_copy(deep=True) for t in getattr(graph, side)]
      setattr(edited, side, items)
      items[1].shape[1], items[-1].shape[1] = items[-1].shape[1], items[1].shape[1]
      with pytest.raises(ValueError, match="key_0"):
        check_graph(edited, attention_only=graph is folded)
  edited = folded.model_copy(deep=False)
  edited.layer_folding = folded.layer_folding.model_copy(deep=True)
  a, b, _ = edited.layer_folding.mappings
  a.original_layer_indices[4], b.original_layer_indices[0] = 5, 4
  with pytest.raises(ValueError, match="fold"):
    check_graph(edited, attention_only=True)
  edited = full.model_copy(deep=False)
  edited.nodes = list(full.nodes)
  idx = next(
    i
    for i, n in enumerate(full.nodes)
    if n.op == "aten.linear.default" and n.inputs[1].name.endswith("token_embeddings.weight")
  )
  edited.nodes[idx] = full.nodes[idx].model_copy(deep=True)
  edited.nodes[idx].inputs[1].weight_id = "untied"
  with pytest.raises(ValueError, match="weight"):
    check_graph(edited)


def reject_layout(graph, node, port, wrong, reason):
  nodes = {node.id: node for node in graph.nodes}
  out = node.outputs[port]
  edges = [e for e in graph.edges if e.src_node == node.id and e.src_port == port]
  assert edges or node.kind == "output"
  assert math.prod(wrong) == math.prod(out.shape) and wrong != out.shape
  # Preserve element count and agreement at both ends of every edge.
  for shape in (wrong, out.shape):
    out.shape = shape
    for edge in edges:
      edge.shape = shape
      nodes[edge.dst_node].inputs[edge.dst_port].shape = shape
    if shape == wrong:
      with pytest.raises(ValueError, match=reason):
        check_graph(graph, attention_only=graph.layer_folding.folded)


def test_layer_layouts_reject_coordinated_split_edits(graphs):
  for original in graphs:
    graph = original.model_copy(deep=True)
    folded = graph.layer_folding.folded
    for node in graph.nodes:
      if node.op not in ("aten.split_with_sizes.default", "aten.chunk.default"):
        continue
      layer = int(node.namespace.split("layers.")[1].split("/")[0])
      index = graph.layer_folding.mappings[layer].original_layer_indices[0]
      n = graph.trace.seq_len
      if node.op == "aten.chunk.default":
        expected = [[1, n, FFN[index]]] * 2
      else:
        expected = [[1, group * KV[index], n, 64] for group in (4, 1, 1)]
      assert [out.shape for out in node.outputs] == expected
      for port, out in enumerate(node.outputs):
        wrong = [1, n, math.prod(out.shape) // n, 1]
        reject_layout(graph, node, port, wrong, rf"layer {layer}\b")
    check_graph(graph, attention_only=folded)


def test_attention_widths_follow_each_profile_through_the_cache(graphs):
  for original in graphs:
    graph = original.model_copy(deep=True)
    nodes = {node.id: node for node in graph.nodes}
    checked = 0
    for node in graph.nodes:
      if node.kind in ("input", "output") and node.label.startswith(("past_", "present_")):
        layer = int(node.label.rsplit("_", 1)[1])
      elif (
        (
          node.op == "aten.mul.Tensor"
          and node.inputs[0].weight_id
          and node.namespace.endswith(("/q_norm", "/k_norm"))
        )
        or (node.op == "aten.add.Tensor" and node.namespace.endswith("/attn"))
        or (
          node.op == "aten.transpose.int"
          and nodes[node.inputs[0].source_node_id].op == "aten.scaled_dot_product_attention.default"
        )
      ):
        layer = int(node.namespace.split("layers.")[1].split("/")[0])
      else:
        continue
      wrong = node.outputs[0].shape.copy()
      head_axis = 2 if node.op == "aten.transpose.int" else 1
      assert wrong[-1] == 64
      wrong[head_axis] *= 2
      wrong[-1] //= 2
      reject_layout(graph, node, 0, wrong, rf"layer {layer}\b")
      checked += 1
    assert checked == (9 if graph.trace.cache_len else 7) * graph.layer_folding.traced_num_layers
    check_graph(graph, attention_only=graph.layer_folding.folded)


def test_openelm_mask_rotary_and_swish_intermediates_preserve_rank(graphs):
  for original in graphs:
    graph = original.model_copy(deep=True)
    checked = 0
    for node in graph.nodes:
      if (
        node.op
        in {
          "aten.arange.default",
          "aten.outer.default",
          "aten.repeat.default",
          "aten.cos.default",
          "aten.sin.default",
          "aten.neg.default",
          "aten.silu.default",
        }
        or (node.op == "aten.slice.Tensor" and node.attrs["arg_1"] != "3")
        or (node.op == "aten.to.dtype" and node.namespace == "transformer")
      ):
        reject_layout(graph, node, 0, [1, *node.outputs[0].shape], "OpenELM decoder")
        checked += 1
    assert checked == (
      3 + 9 * graph.layer_folding.traced_num_layers + (0 if graph.layer_folding.folded else 16)
    )
    positions = next(node for node in graph.nodes if node.op == "aten.arange.default")
    positions.attrs["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="OpenELM decoder rotary"):
      check_graph(graph, attention_only=graph.layer_folding.folded)
    positions.attrs["dtype"] = "float32"
    check_graph(graph, attention_only=graph.layer_folding.folded)


def test_value_expansion_and_append_need_live_edges(graphs):
  for original in graphs:
    graph = original.model_copy(deep=True)
    nodes = {node.id: node for node in graph.nodes}
    for i in range(graph.layer_folding.traced_num_layers):
      out = next(n for n in graph.nodes if n.label == f"present_value_{i}")
      value = nodes[out.inputs[0].source_node_id]
      expand = next(
        n
        for n in graph.nodes
        if n.op == "aten.repeat_interleave.self_int" and n.inputs[0] == out.inputs[0]
      )
      for node, port in [(expand, 0)] + ([(value, 1)] if graph.trace.cache_len else []):
        edge = next(e for e in graph.edges if (e.dst_node, e.dst_port) == (node.id, port))
        graph.edges.remove(edge)
        with pytest.raises(ValueError, match=rf"layer {i}\b"):
          check_graph(graph, attention_only=graph.layer_folding.folded)
        graph.edges.append(edge)
    check_graph(graph, attention_only=graph.layer_folding.folded)


def test_rotary_table_requires_its_layer_buffer(graphs):
  for original in graphs:
    graph = original.model_copy(deep=True)
    tables = [node for node in graph.nodes if node.op == "aten.outer.default"]
    first, last = tables[0].inputs[1], tables[-1].inputs[1]
    for replacement in (first.weight_id, None):
      last.weight_id = replacement
      with pytest.raises(ValueError, match="rotary"):
        check_graph(graph, attention_only=graph.layer_folding.folded)


@pytest.mark.parametrize("fault", ["alpha", "axis", "missing_axis"])
def test_rotary_terms_at_each_layer(graphs, fault):
  for original in graphs:
    graph = original.model_copy(deep=True)
    folded = graph.layer_folding.folded
    op = "aten.add.Tensor" if fault == "alpha" else "aten.cat.default"
    terms = [
      node
      for node in graph.nodes
      if node.namespace.endswith("/attn") and node.op == op and node.attrs.get("arg_1") != "2"
    ]
    assert len(terms) == 2 * graph.layer_folding.traced_num_layers
    for term in terms:
      saved = term.attrs
      term.attrs = (
        {"alpha": "0"} if fault == "alpha" else ({"arg_1": "2"} if fault == "axis" else {})
      )
      with pytest.raises(ValueError, match="rotary"):
        check_graph(graph, attention_only=folded)
      term.attrs = {"alpha": "1.0"} if fault == "alpha" else saved
    check_graph(graph, attention_only=folded)


def test_rotary_edges(graphs):
  for graph in graphs:
    for fault in ("swap", "missing", "rotated_cache", "offset", "value_port", "wrong_half"):
      edited = graph.model_copy(deep=True)
      nodes = {n.id: n for n in edited.nodes}
      sdpa = next(n for n in edited.nodes if "scaled_dot_product" in n.op)
      key = next(n for n in edited.nodes if n.label == "present_key_0")
      value = next(n for n in edited.nodes if n.label == "present_value_0")
      if fault == "swap":
        sdpa.inputs[1], sdpa.inputs[2] = sdpa.inputs[2], sdpa.inputs[1]
      elif fault == "missing":
        edited.nodes.remove(key)
      elif fault == "rotated_cache":
        key.inputs[0] = nodes[sdpa.inputs[1].source_node_id].inputs[0]
      elif fault == "offset":
        suffix = next(
          n
          for n in edited.nodes
          if n.op == "aten.slice.Tensor" and n.attrs.get("arg_2") == str(-graph.trace.seq_len)
        )
        suffix.attrs["arg_2"] = str(-graph.trace.seq_len - 1)
      elif fault == "value_port":
        edge = value.inputs[0]
        if graph.trace.cache_len:
          edge = nodes[edge.source_node_id].inputs[1]
        edge.source_output_index = 1
      else:
        half = next(n for n in edited.nodes if n.op == "aten.neg.default")
        nodes[half.inputs[0].source_node_id].attrs["arg_2"] = "0"
      with pytest.raises(ValueError, match="rotary"):
        check_graph(edited, attention_only=graph.layer_folding.folded)


@pytest.mark.parametrize(
  "fault",
  [
    "gate",
    "up",
    "missing_silu",
    "wrong_activation",
    "chunk_axis",
    "skip_ffn",
    "residual",
    "skip_block",
    "rms_epsilon",
    "rms_axis",
    "embedding",
    "head",
    "mask_row",
    "mask_value",
    "mask_input",
    "packed_heads",
    "transpose",
    "attention_out",
    "query_norm",
    "output",
  ],
)
def test_decoder_path(graphs, fault):
  common = {
    "mask_row",
    "mask_value",
    "mask_input",
    "packed_heads",
    "transpose",
    "attention_out",
    "query_norm",
    "output",
  }
  for graph in graphs if fault in common else graphs[:1]:
    edited = graph.model_copy(deep=True)
    nodes = {node.id: node for node in edited.nodes}
    local = "transformer/layers.1"

    def find(namespace, op, graph_nodes=edited.nodes):
      return next(n for n in graph_nodes if n.namespace == namespace and n.op == op)

    if fault in {"gate", "up", "missing_silu", "wrong_activation", "chunk_axis"}:
      gate = find(local + "/ffn", "aten.silu.default")
      if fault == "gate":
        gate.inputs[0].source_output_index = 1
      elif fault == "up":
        find(local + "/ffn", "aten.mul.Tensor").inputs[1].source_output_index = 0
      elif fault == "missing_silu":
        edited.nodes.remove(gate)
      elif fault == "wrong_activation":
        gate.op = "aten.sigmoid.default"
      else:
        nodes[gate.inputs[0].source_node_id].attrs["arg_2"] = "1"
    elif fault in {"skip_ffn", "residual", "skip_block"}:
      first, second = [
        n for n in edited.nodes if n.namespace == local and n.op == "aten.add.Tensor"
      ]
      if fault == "skip_ffn":
        second.inputs[1] = first.inputs[1]
      elif fault == "residual":
        second.inputs[0] = first.inputs[0]
      else:
        start = nodes[first.inputs[0].source_node_id]
        start.inputs[0] = find("transformer/layers.0/attn_norm", "aten.to.dtype").inputs[0]
    elif fault == "rms_epsilon":
      find("transformer/norm", "aten.add.Tensor").attrs["arg_1"] = "1e-05"
    elif fault == "rms_axis":
      find(local + "/ffn_norm", "aten.mean.dim").attrs["arg_1"] = "[1]"
    elif fault == "embedding":
      find("transformer/token_embeddings", "aten.embedding.default").inputs[1].source_node_id = None
    elif fault == "head":
      head = find("", "aten.linear.default")
      head.inputs[0] = find("transformer/norm", "aten.to.dtype").inputs[0]
    elif fault == "mask_row":
      find("transformer", "aten.slice.Tensor").attrs["arg_2"] = "1"
    elif fault == "mask_value":
      find("transformer", "aten.mul.Tensor").attrs["arg_1"] = "0.0"
    elif fault == "mask_input":
      sdpa = find(local + "/attn", "aten.scaled_dot_product_attention.default")
      sdpa.inputs[3] = find("transformer", "aten.mul.Tensor").inputs[0]
    elif fault == "packed_heads":
      find(local + "/attn", "aten.split_with_sizes.default").attrs["arg_1"] = "[11, 4, 3]"
    elif fault == "transpose":
      find(local + "/attn", "aten.transpose.int").attrs["arg_1"] = "0"
    elif fault == "attention_out":
      find(local + "/attn", "aten.reshape.default").inputs[0].source_node_id = None
    elif fault == "query_norm":
      find(local + "/attn/q_norm", "aten.add.Tensor").attrs["arg_1"] = "0"
    else:
      next(n for n in edited.nodes if n.kind == "output").inputs[0].source_node_id = None
    with pytest.raises(ValueError, match="OpenELM decoder"):
      check_graph(edited, attention_only=graph.layer_folding.folded)


@torch.no_grad()
def test_apple_block_equations_across_all_profiles_and_cached_suffix():
  # One synthetic block at a time. The independent stream uses full causal
  # attention in FP64, grouping Q without expanding or caching K and V.
  cfg = json.loads(RAW)
  profiles = compare_release(REV, RAW, HEADER)["layers"]
  batch, length, prefix = 2, 10, 7
  pos = torch.arange(length)
  future = pos[:, None] < pos[None, :]
  mask = future.float() * torch.finfo(torch.float32).min
  angles = pos[:, None] / cfg["rope_freq_constant"] ** (torch.arange(32).double() / 32)
  phase = torch.polar(torch.ones_like(angles), angles)

  def rotate(x):
    z = torch.complex(x[..., :32], x[..., 32:]) * phase
    return torch.cat((z.real, z.imag), -1)

  def normalize(x, norm):
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6) * norm.weight.double()

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(578)
    hidden = torch.randn(batch, length, 1280)
    reference = hidden.double()
    for profile, heads, width in zip(profiles, KV, FFN, strict=True):
      block = _Block(profile, False).eval()
      attn = block.attn
      for norm in (attn.q_norm, attn.k_norm, block.attn_norm, block.ffn_norm):
        norm.weight.uniform_(0.75, 1.25)
      first, past_k, past_v = block(hidden[:, :prefix], mask[:prefix, :prefix], ())
      last, keys, values = block(hidden[:, prefix:], mask[prefix:], (past_k, past_v))
      hidden = torch.cat((first, last), 1)

      packed = normalize(reference, block.attn_norm) @ attn.qkv_proj.weight.double().T
      packed = packed.reshape(batch, length, 6 * heads, 64).transpose(1, 2)
      query = normalize(packed[:, : 4 * heads], attn.q_norm)
      key = normalize(packed[:, 4 * heads : 5 * heads], attn.k_norm)
      value = packed[:, 5 * heads :]
      grouped = rotate(query).reshape(batch, heads, 4, length, 64)
      scores = grouped @ rotate(key)[:, :, None].transpose(-1, -2) / 8
      probs = scores.masked_fill(future, -torch.inf).softmax(-1)
      context = (probs @ value[:, :, None]).permute(0, 3, 1, 2, 4).flatten(2)
      reference = reference + context @ attn.out_proj.weight.double().T
      packed = normalize(reference, block.ffn_norm) @ block.ffn.proj_1.weight.double().T
      gate, up = packed[..., :width], packed[..., width:]
      reference = reference + (gate * gate.sigmoid() * up) @ block.ffn.proj_2.weight.double().T
      for actual, expected in ((keys, key), (values, value), (hidden, reference)):
        torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)


def rotated_cache_step(layer, fused, offset):
  """Replay MLX's rotate-before-append convention using synthetic projections."""

  def rotate(x, start, weight):
    x = torch.nn.functional.rms_norm(x, (64,), weight, eps=1e-6)
    pos = torch.arange(start, start + x.shape[2])
    angle = pos[:, None] * (10000.0 ** (-torch.arange(32) / 32))
    left, right = x.chunk(2, dim=-1)
    return torch.cat(
      (left * angle.cos() - right * angle.sin(), right * angle.cos() + left * angle.sin()), dim=-1
    )

  q, k, v = fused.split((layer.q, layer.kv, layer.kv), dim=1)
  past = rotate(k[:, :, :-1], 0, layer.k_norm.weight)
  keys = torch.cat((past, rotate(k[:, :, -1:], offset, layer.k_norm.weight)), dim=2)
  query = rotate(q[:, :, -1:], offset, layer.q_norm.weight)
  scores = (query @ keys.repeat_interleave(4, 1).transpose(-1, -2)) / 8
  output = scores.softmax(-1) @ v.repeat_interleave(4, 1)
  return layer.out_proj(output.transpose(1, 2).flatten(2))


@pytest.mark.parametrize("kv", [3, 4, 5])
@torch.no_grad()
def test_apple_fp32_frequency_order(kv):
  cfg = json.loads(RAW)
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(500)
    layer = _Attention(4 * kv, kv)
    x = torch.randn(1, 1, cfg["model_dim"])
    past = tuple(torch.randn(1, kv, cfg["max_context_length"] - 1, 64) for _ in range(2))
  exponent = torch.arange(0, cfg["head_dim"], 2).float() / cfg["head_dim"]
  reference = 1.0 / (cfg["rope_freq_constant"] ** exponent)
  assert torch.equal(layer.inv_freq, reference)
  output, keys, values = layer(x, None, past)
  pos = torch.arange(cfg["max_context_length"]).float()
  angles = torch.outer(pos, reference)
  phase = torch.polar(torch.ones_like(angles), angles)

  def rotate(t, rows):
    z = torch.complex(*t.chunk(2, dim=-1)) * rows
    return torch.cat((z.real, z.imag), dim=-1)

  q = layer.qkv_proj(x).view(1, 6 * kv, 1, 64)[:, : 4 * kv]
  query = rotate(layer.q_norm(q), phase[-1:])
  scores = query @ rotate(keys, phase).repeat_interleave(4, 1).transpose(-1, -2)
  last = (scores / 8).softmax(-1) @ values.repeat_interleave(4, 1)
  torch.testing.assert_close(output, layer.out_proj(last.transpose(1, 2).flatten(2)))


@pytest.mark.parametrize("kv", [3, 4, 5])
def test_unrotated_cache_and_query_suffix(kv):
  # Synthetic projections exercise cache semantics that shape equality cannot distinguish.
  with torch.random.fork_rng(devices=[]), torch.no_grad():
    torch.default_generator.manual_seed(320)
    layer = _Attention(4 * kv, kv).float().eval()
    layer.q_norm.weight.copy_(torch.linspace(0.5, 1.5, 64))
    layer.k_norm.weight.copy_(torch.linspace(1.7, 0.3, 64))
    x = torch.randn(2, 17, 1280)
    mask = torch.full((17, 17), float("-inf")).triu(1)
    full, k, v = layer(x, mask, ())
    fused = layer.qkv_proj(x).reshape(2, 17, 6 * kv, 64).transpose(1, 2)
    raw_k = fused[:, 4 * kv : 5 * kv]
    expected = raw_k * torch.rsqrt(raw_k.square().mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(k, expected * layer.k_norm.weight)
    torch.testing.assert_close(v, fused[:, 5 * kv :])
    _, keys, values = layer(x[:, :13], mask[:13, :13], ())
    for offset in range(13, 17):
      end = offset + 1
      last, keys, values = layer(x[:, offset:end], mask[offset:end, :end], (keys, values))
      torch.testing.assert_close(last, full[:, offset:end], rtol=1e-5, atol=5e-6)
      torch.testing.assert_close(keys, k[:, :, :end], rtol=1e-5, atol=5e-6)
      torch.testing.assert_close(values, v[:, :, :end], rtol=1e-5, atol=5e-6)
      rotated = rotated_cache_step(layer, fused[:, :, :end], offset)
      torch.testing.assert_close(rotated, last, rtol=1e-5, atol=5e-6)
      wrong = rotated_cache_step(layer, fused[:, :, :end], offset - 1)
      assert not torch.allclose(wrong, last, rtol=1e-5, atol=5e-6)


def test_no_unverified_replay():
  with pytest.raises(ValueError, match="revision"):
    trace("1" * 40, RAW, HEADER, "decode")
  with pytest.raises(ValueError, match="header"):
    trace(REV, RAW, None, "prefill")


def test_uniform_gqa():
  cfg = LlamaConfig(
    num_hidden_layers=16,
    hidden_size=1024,
    num_attention_heads=16,
    num_key_value_heads=4,
    intermediate_size=2048,
  )
  small, info = plan_layer_folding(cfg)
  assert info.folded and info.traced_num_layers == 1 and info.mappings[0].repeat_count == 16
  assert small.num_attention_heads == 16 and small.num_key_value_heads == 4
