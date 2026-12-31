"""Rewire real exported operators without changing dimensions or operator counts."""

import pytest
from transformers import Qwen3Config

from llm_dag_tracer import extract_graph
from llm_dag_tracer.schema import Granularity, TraceMode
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


def test_recurrent_sample_preserves_evidence():
  from generative_cohort import activation_ports
  from recurrent_mutations import mutations, sites
  from transformers import RwkvConfig

  from llm_dag_tracer import trace_model

  cfg = RwkvConfig(hidden_size=32, num_hidden_layers=2, intermediate_size=64, vocab_size=64)
  graph = trace_model(cfg, seq_len=3, enrich=False)
  original = graph.model_dump_json()
  sample = list(sites(graph))
  assert sample and all(n.namespace.endswith("/attention") and not n.attrs for n in sample)
  assert len({n.id for n in sample}) == len(sample)
  edits = mutations(graph)
  changed, kind, _ = next(edits)
  assert kind == "history"
  for expected, (altered, kind, site) in zip(sample, edits, strict=True):
    assert kind == "rwkv" and site == expected.id
    assert [n.id for n in altered.nodes if n.attrs.get("alpha") == "0"] == [site]
  assert activation_ports(changed) == activation_ports(graph)
  assert changed.summary == graph.summary
  (edit,) = [n for n, old in zip(changed.nodes, graph.nodes, strict=True) if n != old]
  assert edit.op == "aten.mul.Tensor"
  assert parent(changed, parent(changed, edit, 1), 1).op == "aten.exp.default"
  assert graph.model_dump_json() == original


def test_residual_controls_change_only_the_target(dense):
  from generative_cohort import activation_ports
  from residual_mutations import mutations

  original = dense.model_dump_json()
  cases = list(mutations(dense, control=True))
  assert [kind for kind, _ in cases] == ["dense_skip", "dense_gate"]
  for kind, graph in cases:
    assert activation_ports(graph) == activation_ports(dense)
    assert graph.summary == dense.summary
    positions = {n.id: i for i, n in enumerate(graph.nodes)}
    assert all(positions[e.src_node] < positions[e.dst_node] for e in graph.edges)
    paths = check_paths(graph)
    assert paths["pre_norm_residual"] == ("mismatch" if kind == "dense_skip" else "match")
    assert paths["swiglu"] == ("mismatch" if kind == "dense_gate" else "match")
  assert dense.model_dump_json() == original


def test_final_epsilon_mutation_requires_one_site(dense):
  from normalization_mutations import final_mutation, internal_sites

  sites = internal_sites(dense)
  assert len(sites) == 8
  assert all(n.namespace.startswith("model/layers.") and key == "arg_1" for n, key in sites)

  node, changed = final_mutation(dense)
  original = next(n for n in dense.nodes if n.id == node)
  assert original.namespace == "model/norm"
  assert original.attrs == {"arg_1": str(dense.model.norm_eps)}
  edited = next(n for n in changed.nodes if n.id == node)
  assert edited.attrs == {"arg_1": "0.25"}
  edited.attrs = original.attrs.copy()
  assert dense == changed
  changed.nodes.append(edited.model_copy(update={"id": "duplicate"}))
  with pytest.raises(ValueError, match="found 2"):
    final_mutation(changed)
  changed.nodes.pop()
  edited.attrs.clear()
  with pytest.raises(ValueError, match="found 0"):
    final_mutation(changed)
  changed.nodes.append(
    edited.model_copy(
      update={
        "namespace": "model/layers.0/input_layernorm",
        "attrs": {"arg_1": "1.0"},
      }
    )
  )
  assert len(internal_sites(changed)) == 8


@pytest.mark.parametrize("family", ["qwen3_moe", "granitemoe"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_routed_attention_residual(family, mode):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import verify

  options = (
    {"num_local_experts": 4, "residual_multiplier": 0.22, "embedding_multiplier": 3.0}
    if family == "granitemoe"
    else {"num_experts": 4, "moe_intermediate_size": 16}
  )
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=2,
    vocab_size=64,
    intermediate_size=48,
    num_experts_per_tok=2,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = extract_graph(cfg, seq_len=4, mode=mode, cache_len=3, fold_layers=False, enrich=False)
  expected = verify.normalization_paths(model, graph)
  add = next(
    n for n in graph.nodes if n.namespace == "model/layers.1" and n.op == "aten.add.Tensor"
  )
  error = f"{mode} attention residual.*layers.1"
  add.attrs["alpha"] = "0"
  with pytest.raises(ValueError, match=error):
    verify.normalization_paths(model, graph)
  add.attrs.clear()
  query = find(graph, "1.self_attn.q_proj.weight")
  for node, port in ((add, 0), (add, 1), (query, 0)):
    original = parent(graph, node, port)
    rewire(graph, node, port, find(graph, "0.input_layernorm.weight"))
    # Replacing the projection also disconnects the entire input norm from logits.
    with pytest.raises(
      ValueError, match=f"{mode} invalid normalization.*layers.1" if port else error
    ):
      verify.normalization_paths(model, graph)
    rewire(graph, node, port, original)
  edge = next(e for e in graph.edges if e.dst_node == add.id and e.dst_port == 0)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=mode):
    verify.normalization_paths(model, graph)
  graph.edges.append(edge)
  if family == "granitemoe":
    scale = parent(graph, add, 1)
    scale.attrs["arg_1"] = "0.12"
    with pytest.raises(ValueError, match=error):
      verify.normalization_paths(model, graph)
    scale.attrs["arg_1"] = "0.22"
  graph.nodes.reverse()
  assert verify.normalization_paths(model, graph) == expected


@pytest.mark.parametrize("family", ["qwen3_moe", "olmoe", "mixtral"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_routed_normalization(family, mode):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import verify

  options = {"num_local_experts": 4} if family == "mixtral" else {"num_experts": 4}
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=3,
    vocab_size=64,
    intermediate_size=48,
    moe_intermediate_size=16,
    num_experts_per_tok=2,
    rms_norm_eps=3e-5,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = extract_graph(cfg, seq_len=5, mode=mode, cache_len=7, fold_layers=True, enrich=False)
  per_layer = 2 if family == "mixtral" else 4
  expected = {"modules": 3 * per_layer + 1, "calls": per_layer + 1}
  assert verify.normalization_paths(model, graph) == expected
  additions = [n for n in graph.nodes if n.op == "aten.add.Tensor" and n.namespace.endswith("norm")]
  assert len(additions) == expected["calls"]
  for add in additions:
    site = add.namespace.split("/")[-1]
    mean = parent(graph, add)
    for node, value in ((add, "0.25"), (mean, "[0]")):
      old = node.attrs["arg_1"]
      node.attrs["arg_1"] = value
      with pytest.raises(ValueError, match=site):
        verify.normalization_paths(model, graph)
      node.attrs["arg_1"] = old
    edge = next(e for e in graph.edges if e.dst_node == add.id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="normalization"):
      verify.normalization_paths(model, graph)
    graph.edges.append(edge)
  scale = find(graph, "0.input_layernorm.weight").inputs[0]
  original = scale.weight_id
  scale.weight_id = find(graph, "0.post_attention_layernorm.weight").inputs[0].weight_id
  with pytest.raises(ValueError, match="input_layernorm"):
    verify.normalization_paths(model, graph)
  scale.weight_id = original
  late = model.model.layers[-1].input_layernorm
  late.variance_epsilon = 0.25
  with pytest.raises(ValueError, match="layers.2.input_layernorm"):
    verify.normalization_paths(model, graph)
  late.variance_epsilon = cfg.rms_norm_eps
  assert verify.normalization_paths(model, graph) == expected
  graph.model.norm_eps = 0.25
  with pytest.raises(ValueError, match=mode):
    verify.normalization_paths(model, graph)


@pytest.mark.parametrize("family", ["dots1", "deepseek_v2", "deepseek_v3", "deepseek_v32"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_mixed_dense_swiglu(family, mode):
  import torch
  from residual_mutations import mutations
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import verify

  options = {}
  if family != "dots1":
    options.update(
      kv_lora_rank=8, q_lora_rank=16, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8
    )
  if family == "deepseek_v32":
    options.update(index_topk=3, index_n_heads=2, index_head_dim=8)
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=4,
    intermediate_size=64,
    vocab_size=64,
    first_k_dense_replace=2,
    n_routed_experts=8,
    n_shared_experts=1,
    moe_intermediate_size=16,
    num_experts_per_tok=2,
    n_group=2,
    topk_group=1,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = extract_graph(cfg, seq_len=4, mode=mode, cache_len=5, fold_layers=True, enrich=False)
  assert graph.layer_folding.traced_num_layers == 2
  expected = verify.normalization_paths(model, graph)
  (swapped,) = (g for kind, g in mutations(graph) if kind == "gate")
  error = f"{mode} dense SwiGLU.*layers.0"
  with pytest.raises(ValueError, match=error):
    verify.normalization_paths(model, swapped)
  gate = find(graph, "0.mlp.gate_proj.weight")
  original = parent(graph, gate)
  rewire(graph, gate, 0, find(graph, "0.input_layernorm.weight"))
  with pytest.raises(ValueError, match=error):
    verify.normalization_paths(model, graph)
  rewire(graph, gate, 0, original)
  down = find(graph, "0.mlp.down_proj.weight")
  weight = down.inputs[1].weight_id
  down.inputs[1].weight_id = None
  with pytest.raises(ValueError, match=error):
    verify.normalization_paths(model, graph)
  down.inputs[1].weight_id = weight
  group = graph.layer_folding.mappings[0]
  saved = group.archetype
  group.archetype = graph.layer_folding.mappings[1].archetype
  with pytest.raises(ValueError, match=error + " owners"):
    verify.normalization_paths(model, graph)
  group.archetype = saved
  assert verify.normalization_paths(model, graph) == expected


@pytest.mark.parametrize(
  "family,rank", [("deepseek_v2", None), ("deepseek_v3", 8), ("deepseek_v32", 8)]
)
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_mla_normalization(family, rank, mode):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import verify

  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_hidden_layers=1,
    first_k_dense_replace=1,
    intermediate_size=64,
    vocab_size=64,
    kv_lora_rank=8,
    q_lora_rank=rank,
    qk_rope_head_dim=8,
    qk_nope_head_dim=8,
    v_head_dim=8,
    index_head_dim=16,
    index_n_heads=2,
    index_topk=3,
    rms_norm_eps=3e-5,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = extract_graph(cfg, seq_len=5, mode=mode, cache_len=7, fold_layers=False, enrich=False)
  count = 4 + int(rank is not None) + int(family == "deepseek_v32")
  expected = {"modules": count, "calls": count}
  assert verify.normalization_paths(model, graph) == expected
  kv = next(n for n in graph.nodes if n.namespace.endswith("/kv_a_layernorm"))
  split = parent(graph, kv)
  rewire(graph, kv, 0, split, 1)
  with pytest.raises(ValueError, match="kv_a_layernorm"):
    verify.normalization_paths(model, graph)
  rewire(graph, kv, 0, split)
  if rank:
    query = find(graph, "q_a_proj.weight")
    for suffix in (
      ("q_b_proj.weight", "indexer.wq_b.weight")
      if family == "deepseek_v32"
      else ("q_b_proj.weight",)
    ):
      expand = find(graph, suffix)
      old = parent(graph, expand)
      rewire(graph, expand, 0, query)
      with pytest.raises(ValueError, match="q_a_layernorm"):
        verify.normalization_paths(model, graph)
      rewire(graph, expand, 0, old)
  for n in graph.nodes:
    if "/self_attn/" not in n.namespace or not n.namespace.endswith("norm"):
      continue
    if n.op not in ("aten.add.Tensor", "aten.layer_norm.default"):
      continue
    key = "arg_1" if n.op == "aten.add.Tensor" else "arg_4"
    assert n.attrs[key] == "1e-06"
    n.attrs[key] = str(cfg.rms_norm_eps)
    with pytest.raises(ValueError, match=n.namespace.split("/")[-1]):
      verify.normalization_paths(model, graph)
    n.attrs[key] = "1e-06"
  if mode == "decode":
    join = parent(graph, find(graph, "kv_b_proj.weight"))
    edge = next(e for e in graph.edges if e.dst_node == join.id and e.dst_port == 0)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="kv_a_layernorm"):
      verify.normalization_paths(model, graph)
    graph.edges.append(edge)
  assert verify.normalization_paths(model, graph) == expected


@pytest.mark.parametrize("family", ["rwkv", "mamba", "qwen3"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_token_embedding_source(family, mode):
  import torch
  from residual_mutations import redirect
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import GraphIR, verify

  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  raw = extract_graph(cfg, seq_len=3, mode=mode, cache_len=5, enrich=False).model_dump_json()
  graph = GraphIR.model_validate_json(raw)
  expected = verify.output_projection(model, graph)
  lookup = next(n for n in graph.nodes if n.op == "nn.Embedding")
  tokens = parent(graph, lookup, 1)
  error = f"{mode}.*embedding source"
  if mode == "prefill" or family != "rwkv":
    label = "attention_mask" if mode == "prefill" else "position_ids"
    other = next(n for n in graph.nodes if n.kind == "input" and n.label == label)
    redirect(graph, lookup, 1, other)
    with pytest.raises(ValueError, match=error):
      verify.output_projection(model, graph)
    redirect(graph, lookup, 1, tokens)
  graph.inputs.append(graph.inputs[0])
  with pytest.raises(ValueError, match=error):
    verify.output_projection(model, graph)
  graph.inputs.pop()
  graph.inputs[0].dtype = "float32"
  with pytest.raises(ValueError, match=error):
    verify.output_projection(model, graph)
  graph.inputs[0].dtype = "int64"
  edge = next(e for e in graph.edges if e.dst_node == lookup.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=error):
    verify.output_projection(model, graph)
  graph.edges.append(edge)
  assert verify.output_projection(model, graph) == expected


@pytest.mark.parametrize(
  "family,tied", [("granite", True), ("qwen3_moe", False), ("mamba", True), ("phi", False)]
)
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_output_projection(family, tied, mode):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import verify

  options = {"logits_scaling": 4.0} if family == "granite" else {}
  if family == "qwen3_moe":
    options.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16)
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=2,
    vocab_size=64,
    tie_word_embeddings=tied,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  graph = extract_graph(cfg, seq_len=5, mode=mode, cache_len=7, enrich=False)
  assert verify.output_projection(model, graph) is tied
  output = next(n for n in graph.nodes if n.kind == "output" and n.label == "logits")
  head = parent(graph, output)
  if family in ("granite", "mamba"):
    saved = head.attrs["arg_1"]
    head.attrs["arg_1"] = "2.0" if family == "granite" else "float16"
    with pytest.raises(ValueError, match=mode):
      verify.output_projection(model, graph)
    head.attrs["arg_1"] = saved
    head = parent(graph, head)
  embedding = next(n for n in graph.nodes if n.op == "nn.Embedding")
  norm = parent(graph, head)
  rewire(graph, head, 0, embedding)
  with pytest.raises(ValueError, match="output projection"):
    verify.output_projection(model, graph)
  rewire(graph, head, 0, norm)
  edge = next(e for e in graph.edges if e.dst_node == head.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=mode):
    verify.output_projection(model, graph)
  graph.edges.append(edge)
  weight = next(w for w in graph.weights if w.id == head.inputs[1].weight_id)
  if tied:
    saved_names = weight.tied_aliases
    weight.tied_aliases = []
    with pytest.raises(ValueError, match="output projection"):
      verify.output_projection(model, graph)
    weight.tied_aliases = saved_names
  else:
    head.inputs[1].weight_id = embedding.inputs[0].weight_id
    with pytest.raises(ValueError, match="output projection"):
      verify.output_projection(model, graph)
    head.inputs[1].weight_id = weight.id
  if family == "phi":
    bias = head.inputs.pop()
    with pytest.raises(ValueError, match="output projection"):
      verify.output_projection(model, graph)
    head.inputs.append(bias)
  assert verify.output_projection(model, graph) is tied
  model.get_output_embeddings().weight = (
    torch.nn.Parameter(model.lm_head.weight.clone())
    if tied
    else model.get_input_embeddings().weight
  )
  with pytest.raises(ValueError, match="output projection"):
    verify.output_projection(model, graph)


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


def reject_rewire(graph, path, node, port, replacement, output=0):
  old, index = parent(graph, node, port), node.inputs[port].source_output_index
  assert index is not None
  rewire(graph, node, port, replacement, output)
  assert check_paths(graph)[path] == "mismatch"
  rewire(graph, node, port, old, index)


def assert_renumbering_preserves_paths(graph, **kwargs):
  ir = graph.model_copy(deep=True)
  ids = {n.id: f"node_{i}" for i, n in enumerate(reversed(ir.nodes))}
  tensors = ir.inputs + ir.outputs
  for node in ir.nodes:
    node.id = ids[node.id]
    tensors.extend(node.inputs + node.outputs)
  for tensor in tensors:
    if tensor.source_node_id:
      tensor.source_node_id = ids[tensor.source_node_id]
  for edge in ir.edges:
    edge.src_node, edge.dst_node = ids[edge.src_node], ids[edge.dst_node]
  assert check_paths(ir, **kwargs) == check_paths(graph, **kwargs)


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_selective_coefficients(family, mode, dtype):
  from transformers import AutoConfig

  from llm_dag_tracer import trace_model

  cfg = AutoConfig.for_model(
    family, hidden_size=32, num_hidden_layers=2, state_size=8, vocab_size=128, dtype=dtype
  )
  graph = trace_model(cfg, mode=mode, seq_len=3, cache_len=5, enrich=False)
  path = "selective_state"
  adds = [n for n in graph.nodes if n.namespace.endswith("/mixer") and n.op == "aten.add.Tensor"]
  assert len(adds) == (3 if mode == "decode" else 5)
  for node in adds:
    for alpha in ("0", "-1", "1", "1.0"):
      node.attrs["alpha"] = alpha
      assert check_paths(graph)[path] == ("match" if alpha in ("1", "1.0") else "mismatch")
    node.attrs.clear()
  if mode == "decode":
    skip = parent(graph, adds[-1], 1)
    reject_rewire(graph, path, skip, 0, parent(graph, adds[0]))
    reject_rewire(graph, path, adds[-1], 1, parent(graph, adds[-1]))
  assert check_paths(graph)[path] == "match"


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("granularity,fold", [("module", True), ("aten", False)])
def test_selective_state_paths(family, granularity, fold):
  from transformers import AutoConfig

  from llm_dag_tracer import trace_model

  cfg = AutoConfig.for_model(
    family, hidden_size=32, num_hidden_layers=2, state_size=8, conv_kernel=4, vocab_size=128
  )
  graph = trace_model(
    cfg, mode="decode", cache_len=5, fold_layers=fold, granularity=granularity, enrich=False
  )
  assert check_paths(graph)["selective_state"] == "match"
  assert_renumbering_preserves_paths(graph)
  owner = 0 if fold else 1
  prefix = f"backbone/layers.{owner}/mixer"
  local = [n for n in graph.nodes if n.namespace == prefix]
  io = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
  conv, rec = (io[f"past_{k}_{owner}"] for k in ("conv", "recurrent"))
  tail, state = (io[f"present_{k}_{owner}"] for k in ("conv", "recurrent"))

  def reject(node, port, source, output=0):
    reject_rewire(graph, "selective_state", node, port, source, output)

  cat = next(n for n in local if n.op == "aten.cat.default")
  reject(cat, 1, parent(graph, cat, 1), 1)
  chunk = parent(graph, cat, 1)
  gate = next(n for n in local if n.op == "aten.select.int" and parent(graph, n) == chunk)
  reject(gate, 0, chunk)
  last = next(
    n for n in local if n.op == "aten.slice.Tensor" and parent(graph, n).op == "aten.conv1d.default"
  )
  last.attrs["arg_2"] = "0"
  assert check_paths(graph)["selective_state"] == "mismatch"
  last.attrs["arg_2"] = "-1"
  reject(tail, 0, conv)
  reject(state, 0, rec)
  reject(parent(graph, state), 1, rec)
  update = next(
    n for n in local if n.op == "aten.add.Tensor" and n.outputs[0].shape == rec.outputs[0].shape
  )
  reject(update, 1, parent(graph, update))
  update.op = "aten.sub.Tensor"
  assert check_paths(graph)["selective_state"] == "mismatch"
  update.op = "aten.add.Tensor"
  split = next(n for n in local if n.op == "aten.split_with_sizes.default")
  b = next(
    n
    for n in graph.nodes
    if any(t.source_node_id == split.id and t.source_output_index == 1 for t in n.inputs)
  )
  reject(b, 0, split, 2)
  if not fold:
    reject(cat, 0, io["past_conv_0"])
    project = find(graph, "layers.1.mixer.in_proj.weight")
    reject(project, 0, parent(graph, find(graph, "layers.0.mixer.in_proj.weight")))
    reject(state, 0, parent(graph, io["present_recurrent_0"]))
    reject(parent(graph, state), 0, io["past_recurrent_0"])
  assert check_paths(graph)["selective_state"] == "match"
  graph.nodes.remove(state)
  assert check_paths(graph)["selective_state"] == "unsupported"


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("granularity,fold", [("module", True), ("aten", False)])
def test_selective_prefill_follows_the_ordered_scan(family, granularity, fold):
  from transformers import AutoConfig

  from llm_dag_tracer import trace_model

  cfg = AutoConfig.for_model(
    family, hidden_size=32, num_hidden_layers=2, state_size=8, conv_kernel=4, vocab_size=128
  )
  g = trace_model(
    cfg, seq_len=5, batch_size=2, granularity=granularity, fold_layers=fold, enrich=False
  )
  path = "selective_state"
  assert check_paths(g)[path] == "match"
  assert_renumbering_preserves_paths(g)
  prefix = f"backbone/layers.{0 if fold else 1}/mixer"
  local = [n for n in g.nodes if n.namespace == prefix]
  stack = next(n for n in local if n.op == "aten.stack.default")
  reads = [parent(g, parent(g, stack, i)) for i in range(5)]
  updates = [parent(g, parent(g, n)) for n in reads]
  initial = parent(g, parent(g, updates[0]), 1)
  reject_rewire(g, path, stack, 1, parent(g, stack, 0))
  reject_rewire(g, path, parent(g, updates[3]), 1, parent(g, reads[0]))
  reject_rewire(g, path, reads[2], 0, parent(g, reads[1]))
  reject_rewire(g, path, updates[2], 1, parent(g, updates[1], 1))
  conv = next(n for n in local if n.op == "aten.conv1d.default")
  split = next(n for n in local if n.op == "aten.split_with_sizes.default")
  reject_rewire(g, path, parent(g, conv), 0, parent(g, parent(g, conv)), 1)
  b, c = [n for n in local if n.op == "aten.tensor_split.indices" and n.attrs["arg_2"] == "1"]
  assert c.inputs[0].source_output_index is not None
  reject_rewire(g, path, b, 0, parent(g, c), c.inputs[0].source_output_index)
  if not fold:
    previous = next(n for n in g.nodes if n.op == stack.op)
    reject_rewire(g, path, stack, 2, parent(g, previous, 2))
  for node, key, value in (
    (initial, "op", "aten.ones.default"),
    (conv, "attrs", {**conv.attrs, "arg_4": "[0]"}),
    (split, "attrs", {**split.attrs, "arg_1": "[8, 8, 2]"}),
    (b, "attrs", {"arg_1": "[3]", "arg_2": "1"}),
    (parent(g, parent(g, reads[4], 1)), "attrs", {"arg_1": "1", "arg_2": "0"}),
    (parent(g, parent(g, updates[1])), "attrs", {"arg_1": "2", "arg_2": "0"}),
    (updates[2], "op", "aten.sub.Tensor"),
    (reads[1], "op", "aten.mul.Tensor"),
    (next(n for n in local if n.op == "aten.softplus.default"), "op", "aten.relu.default"),
    (next(n for n in reversed(local) if n.op == "aten.silu.default"), "op", "aten.relu.default"),
    (g.trace, "seq_len", 4),
  ):
    original = getattr(node, key)
    setattr(node, key, value)
    assert check_paths(g)[path] == "mismatch", node
    setattr(node, key, original)
  assert check_paths(g)[path] == "match"
  stack.op = "opaque_scan"
  assert check_paths(g)[path] == "unsupported"


@pytest.mark.parametrize("granularity,fold", [("module", True), ("aten", False)])
def test_grouped_state_paths(granularity, fold):
  from transformers import BambaConfig

  from llm_dag_tracer import trace_model

  cfg = BambaConfig(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    attn_layer_indices=[1, 3],
    mamba_n_heads=8,
    mamba_d_head=16,
    mamba_d_state=8,
    mamba_n_groups=2,
  )
  graph = trace_model(
    cfg, mode="decode", cache_len=5, fold_layers=fold, granularity=granularity, enrich=False
  )
  assert check_paths(graph)["grouped_state"] == "match"
  assert_renumbering_preserves_paths(graph)
  assert check_paths(trace_model(cfg, enrich=False))["grouped_state"] == "unsupported"
  i = 0 if fold else 2
  local = [n for n in graph.nodes if n.namespace == f"model/layers.{i}/mamba"]
  io = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
  state, saved = io[f"past_recurrent_{i}"], io[f"present_recurrent_{i}"]
  conv, tail = io[f"past_conv_{i}"], io[f"present_conv_{i}"]
  packed, split = [n for n in local if n.op == "aten.split_with_sizes.default"]
  read = next(n for n in local if n.op == "aten.bmm.default")
  write = parent(graph, parent(graph, saved), 1)
  update = parent(graph, parent(graph, write, 1))
  assert update.op == "aten.add.Tensor"

  def reject(node, port, replacement, output=0):
    reject_rewire(graph, "grouped_state", node, port, replacement, output)

  reject(saved, 0, state)
  reject(write, 1, state)
  reject(tail, 0, conv)
  reject(update, 1, parent(graph, update))
  reject(parent(graph, parent(graph, read)), 0, state)
  b, c = [
    n
    for n in local
    if n.inputs and n.inputs[0].source_node_id == split.id and n.inputs[0].source_output_index
  ]
  reject(b, 0, split, 2)
  reject(c, 0, split, 1)
  if not fold:
    reject(write, 0, io["past_recurrent_0"])
    reject(saved, 0, parent(graph, io["present_recurrent_0"]))
    reject(packed, 0, find(graph, "layers.0.mamba.in_proj.weight"))
  b.outputs[0].shape[1:] = [1, 16]
  assert check_paths(graph)["grouped_state"] == "mismatch"
  b.outputs[0].shape[1:] = [2, 8]
  dt = next(n for n in local if n.op == "aten.softplus.default")
  dt.op = "aten.relu.default"
  assert check_paths(graph)["grouped_state"] == "unsupported"
  dt.op = "aten.softplus.default"
  shape = split.outputs[1].shape
  shape[-1] += 1
  assert check_paths(graph)["grouped_state"] == "mismatch"
  shape[-1] -= 1
  assert check_paths(graph)["grouped_state"] == "match"
  graph.nodes.remove(tail)
  assert check_paths(graph)["grouped_state"] == "unsupported"


@pytest.mark.parametrize(
  "path,op",
  [("qkv_rope", "aten.scaled_dot_product_attention.default"), ("swiglu", "aten.silu.default")],
)
def test_paths_require_bound_activation_ports(dense, path, op):
  graph = dense.model_copy(deep=True)
  node = next(n for n in graph.nodes if n.op == op)
  tensor = node.inputs[0]
  result = parent(graph, node).outputs[0]
  edge = next(e for e in graph.edges if e.dst_node == node.id and e.dst_port == 0)
  neighbor = "swiglu" if path == "qkv_rope" else "qkv_rope"
  for target, key, wrong in (
    (tensor, "role", "constant"),
    (tensor, "weight_id", graph.weights[0].id),
    (tensor, "source_output_index", None),
    (tensor, "source_output_index", -1),
    (tensor, "shape", [99, 99]),
    (tensor, "dtype", "int8"),
    (result, "role", "weight"),
    (edge, "src_node", node.id),
    (edge, "src_port", 9),
    (edge, "dtype", "int8"),
    (graph, "edges", [*graph.edges, edge]),
    (graph, "edges", [e for e in graph.edges if e is not edge]),
  ):
    original = getattr(target, key)
    setattr(target, key, wrong)
    status = check_paths(graph)
    assert status[path] != "match", key
    assert status[neighbor] == "match"
    setattr(target, key, original)
  assert check_paths(graph)[path] == "match"


def test_projection_identity_requires_a_matching_parameter(dense):
  graph = dense.model_copy(deep=True)
  projection = find(graph, "1.self_attn.q_proj.weight")
  t = next(t for t in projection.inputs if t.role == "weight")
  for key, wrong in (("role", "constant"), ("shape", [1]), ("dtype", "int8")):
    original = getattr(t, key)
    setattr(t, key, wrong)
    assert check_paths(graph)["qkv_rope"] != "match"
    setattr(t, key, original)
  assert check_paths(graph)["qkv_rope"] == "match"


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


@pytest.mark.parametrize("family", ["granite", "qwen3", "olmo2", "phi3", "falcon"])
def test_equal_token_and_head_axes(family):
  from attention_mutations import mutations
  from transformers import AutoConfig

  from llm_dag_tracer import trace_model

  options = (
    {"num_kv_heads": 4, "new_decoder_architecture": True}
    if family == "falcon"
    else {"num_key_value_heads": 4, "head_dim": 8}
  )
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=4,
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    **options,
  )
  ir = trace_model(cfg, batch_size=2, seq_len=4, enrich=False)
  path = "qkv_rope"
  assert check_paths(ir)[path] == "match"
  sdpa = next(n for n in ir.nodes if n.op == "aten.scaled_dot_product_attention.default")
  context = next(n for n in ir.nodes if n.inputs and n.inputs[0].source_node_id == sdpa.id)
  axes = [(i, g) for kind, i, g in mutations(ir) if kind == "axis"]
  assert len(axes) == 4
  for i, edited in axes:
    assert check_paths(edited)[path] == "mismatch", i
    edge = next(e for e in ir.edges if e.dst_node == i)
    ir.edges.remove(edge)
    assert check_paths(ir)[path] != "match"
    ir.edges.append(edge)
  flat = (
    parent(ir, find(ir, "o_proj.weight"))
    if family != "falcon"
    else parent(
      ir,
      next(n for n in ir.nodes if n.namespace.endswith("/dense") and n.op == "aten.matmul.default"),
    )
  )
  for target, wrong in ((context, "[2, 4, -1, 8]"), (flat, "[2, -1, 4]")):
    original = target.attrs["arg_1"]
    target.attrs["arg_1"] = wrong
    assert check_paths(ir)[path] == "mismatch"
    target.attrs["arg_1"] = original
  views = [n for n in ir.nodes if n.namespace == sdpa.namespace and n.op == "aten.view.default"]
  assert len(views) == (2 if family == "falcon" else 3)
  for view in views:
    original = view.attrs
    view.attrs = {"arg_1": "[2, -1, 4, 8]"}
    assert check_paths(ir)[path] == "mismatch"
    view.attrs = original
  assert check_paths(ir)[path] == "match"
  assert_renumbering_preserves_paths(ir)


@pytest.mark.parametrize(
  "family,kv",
  [
    ("llama", 4),
    ("qwen2", 1),
    ("qwen3", 2),
    ("mistral", 2),
    ("granite", 2),
    ("olmo", 4),
    ("olmo2", 2),
    ("starcoder2", 2),
  ],
)
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_split_half_rotation_on_both_live_ports(family, kv, mode):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import GraphIR, trace_model, verify

  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    head_dim=8,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=kv,
    vocab_size=64,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  ir = trace_model(cfg, mode=mode, batch_size=2, seq_len=5, cache_len=3, enrich=False)
  assert verify.attention_geometry(model, ir) == {4: "mha", 2: "gqa", 1: "mqa"}[kv]
  path = "qkv_rope"
  joins = [n for n in ir.nodes if n.namespace.endswith("/self_attn") and n.op == "aten.add.Tensor"]
  assert len(joins) == 2
  for join in joins:
    plain, rotated = (parent(ir, join, port) for port in (0, 1))
    x, cos = (parent(ir, plain, port) for port in (0, 1))
    cat, sin = (parent(ir, rotated, port) for port in (0, 1))
    neg, left = (parent(ir, cat, port) for port in (0, 1))
    right = parent(ir, neg)
    for alpha in ("1", "1.0"):
      join.attrs = {"alpha": alpha}
      assert check_paths(ir)[path] == "match"
    join.attrs.clear()
    for target, key, wrong in (
      (join, "attrs", {"alpha": "0"}),
      (join, "attrs", {"alpha": "-1"}),
      (rotated, "op", "aten.div.Tensor"),
      (plain, "op", "aten.add.Tensor"),
      (cat, "attrs", {"arg_1": "1"}),
      (neg, "op", "aten.abs.default"),
      (right, "attrs", left.attrs),
      (left, "attrs", {**left.attrs, "arg_1": "2"}),
      (right, "attrs", {**right.attrs, "arg_4": "2"}),
      (x, "attrs", {"arg_1": "2", "arg_2": "3"}),
      (sin, "attrs", {"arg_1": "0"}),
      (parent(ir, cos), "attrs", {"arg_1": "int64"}),
    ):
      original = getattr(target, key)
      setattr(target, key, wrong)
      edited = GraphIR.model_validate_json(ir.model_dump_json())
      assert check_paths(edited)[path] == "mismatch", (target.id, wrong)
      with pytest.raises(ValueError, match="rotary"):
        verify.attention_geometry(model, edited)
      setattr(target, key, original)
    reject_rewire(ir, path, cat, 1, right)
    reject_rewire(ir, path, neg, 0, left)
    reject_rewire(ir, path, rotated, 0, x)
    rewire(ir, plain, 1, sin)
    rewire(ir, rotated, 1, cos)
    assert check_paths(ir)[path] == "mismatch"
    rewire(ir, plain, 1, cos)
    rewire(ir, rotated, 1, sin)
    edge = next(e for e in ir.edges if e.dst_node == right.id)
    ir.edges.remove(edge)
    assert check_paths(ir)[path] != "match"
    ir.edges.append(edge)
    assert check_paths(ir)[path] == "match"
  assert_renumbering_preserves_paths(ir)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "family,options",
  [
    ("granite", {}),
    ("qwen3_moe", {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 16}),
    ("phi", {"qk_layernorm": True}),
    ("olmo3", {"layer_types": ["full_attention", "sliding_attention"], "sliding_window": 4}),
    ("bamba", {"attn_layer_indices": [1], "mamba_n_heads": 8}),
  ],
)
def test_split_half_frequency_source(family, options, mode, monkeypatch):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = AutoConfig.for_model(
    family,
    hidden_size=64,
    num_hidden_layers=2,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, batch_size=2, seq_len=5, cache_len=8, enrich=False)
  assert verify.attention_geometry(model, graph) == "gqa"
  if mode == "decode" and family != "bamba":
    check_decode_positions(model, graph, "qkv_rope")
  grids = [w for w in graph.weights if w.fqn.endswith("inv_freq")]
  assert len(grids) == (2 if family == "olmo3" else 1)
  for grid in grids:
    (port,) = [t for n in graph.nodes for t in n.inputs if t.weight_id == grid.id]
    assert grid.dtype == port.dtype == "float32"
    # A consistent declared table and consumer can still disagree with the model.
    for dtype in ("bfloat16", "float16"):
      with monkeypatch.context() as patch:
        patch.setattr(grid, "dtype", dtype)
        patch.setattr(grid, "bytes", 2 * grid.numel)
        patch.setattr(port, "dtype", dtype)
        with pytest.raises(ValueError, match="rotary"):
          verify.attention_geometry(model, graph)
    with monkeypatch.context() as patch:
      patch.setattr(port, "weight_id", None)
      with pytest.raises(ValueError, match="rotary"):
        verify.attention_geometry(model, graph)
  cosines = [
    n for n in graph.nodes if n.op == "aten.cos.default" and n.namespace.endswith("rotary_emb")
  ]
  assert len(cosines) == len(grids)
  for cosine in cosines:
    product = parent(graph, parent(graph, cosine))
    assert product.op == "aten.mul.Tensor"
    with monkeypatch.context() as patch:
      patch.setattr(product, "op", "aten.add.Tensor")
      with pytest.raises(ValueError, match="rotary"):
        verify.attention_geometry(model, graph)
    if family == "bamba" and mode == "prefill":
      position = parent(graph, parent(graph, product))
      start = parent(graph, parent(graph, position))
      assert start.op == "aten.arange.default"
      with monkeypatch.context() as patch:
        patch.setitem(start.attrs, "arg_0", "6")
        with pytest.raises(ValueError, match="rotary"):
          verify.attention_geometry(model, graph)
  assert verify.attention_geometry(model, graph) == "gqa"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("target", ["graph", "owner", "gain"])
def test_rotary_evidence_types(mode, target, monkeypatch):
  from copy import deepcopy

  import torch
  from attention_numerics import config
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = config("llama3_scaled")
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  ir = trace_model(cfg, mode=mode, seq_len=3, cache_len=8192, enrich=False)
  rotary = model.model.rotary_emb
  # Isolate the rotary owner's copy from the decoder's reference configuration.
  monkeypatch.setattr(rotary, "config", deepcopy(model.config))

  def check(value):
    with monkeypatch.context() as patch:
      if target == "gain":
        patch.setattr(rotary, "attention_scaling", value)
      else:
        table = ir.model.rope_scaling if target == "graph" else rotary.config.rope_parameters
        assert table is not None
        patch.setitem(table, "low_freq_factor", value)
      return verify.attention_geometry(model, ir)

  assert check(1) == "gqa"
  for wrong in (None, True):
    with pytest.raises(ValueError, match=f"{mode} wrong rotary"):
      check(wrong)
  assert verify.attention_geometry(model, ir) == "gqa"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("kind", ["default", "llama3"])
def test_rotary_angles_follow_positions_and_frequencies(mode, kind, monkeypatch):
  import torch
  from transformers import AutoModelForCausalLM, LlamaConfig
  from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

  from llm_dag_tracer import trace_model, verify

  params = {"rope_type": kind, "rope_theta": 10000.0}
  if kind == "llama3":
    params.update(
      factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=128
    )
  cfg = LlamaConfig(
    hidden_size=64,
    head_dim=16,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    rope_parameters=params,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  ir = trace_model(cfg, mode=mode, batch_size=2, seq_len=5, cache_len=129, enrich=False)
  assert verify.attention_geometry(model, ir) == "gqa"
  trig = next(n for n in ir.nodes if n.op == "aten.cos.default")
  angles = parent(ir, trig)
  product = parent(ir, angles)
  cast, freq = (parent(ir, product, i) for i in (0, 1))
  position = parent(ir, cast)
  edits = [
    (angles, "attrs", {"arg_1": "1"}),
    (product, "op", "aten.add.Tensor"),
    (cast, "attrs", {"arg_1": "float16"}),
    (position, "attrs", {"arg_1": "0"}),
    (freq.inputs[0], "weight_id", None),
    (freq.inputs[0], "name", "model.rotary_emb.original_inv_freq"),
  ]
  for n in ir.nodes:
    if n.namespace == "model/rotary_emb" and n.op == "aten.mul.Tensor" and len(n.inputs) == 1:
      edits.append((n, "attrs", {"arg_1": "0.0"}))
  if mode == "prefill":
    offset = parent(ir, parent(ir, position))
    edits.append((offset, "attrs", {"arg_1": "1"}))
    start = parent(ir, offset)
    edits.append((start, "attrs", {**start.attrs, "arg_0": "6"}))
  else:
    tokens = next(n for n in ir.nodes if n.kind == "input" and n.label == "input_ids")
    reject_rewire(ir, "qkv_rope", position, 0, tokens)
  for target, key, wrong in edits:
    saved = getattr(target, key)
    setattr(target, key, wrong)
    assert check_paths(ir)["qkv_rope"] != "match", wrong
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, ir)
    setattr(target, key, saved)
  rotary = model.model.rotary_emb
  if kind == "llama3":
    assert ir.model.rope_scaling is not None
    assert cfg.rope_parameters is not None
    high = cfg.rope_parameters.pop("high_freq_factor")
    original = ir.model.rope_scaling.pop("high_freq_factor")
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, ir)
    cfg.rope_parameters["high_freq_factor"] = high
    ir.model.rope_scaling["high_freq_factor"] = original
  for target, key, wrong in (
    (ir.model, "rope_theta", 10001.0),
    (ir.model, "rope_scaling", {**params, "factor": 3.0}),
    (rotary, "attention_scaling", 0.0),
    (rotary, "inv_freq", torch.zeros(8)),
  ):
    saved = getattr(target, key)
    setattr(target, key, wrong)
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, ir)
    setattr(target, key, saved)
  assert verify.attention_geometry(model, ir) == "gqa"
  init = LlamaRotaryEmbedding.__init__

  def changed_grid(self, config):
    init(self, config)
    self.inv_freq[1] *= 0.5

  with monkeypatch.context() as patch:
    patch.setattr(type(rotary), "__init__", changed_grid)
    with pytest.raises(ValueError, match="rotary inverse frequencies"):
      verify.attention_geometry(model, ir)
  original = type(rotary).forward

  def shifted(self, x, position_ids):
    assert position_ids[0, -1].item() == (129 if mode == "decode" else 4)
    return original(self, x, position_ids + 1)

  monkeypatch.setattr(type(rotary), "forward", shifted)
  with pytest.raises(ValueError, match="rotary"):
    verify.attention_geometry(model, ir)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("kind", ["yarn", "longrope", "dynamic"])
@pytest.mark.parametrize("total", [7, 8, 9])
@pytest.mark.filterwarnings("error:The tensor attribute .*long_inv_freq was assigned during export")
def test_long_context_rotary_paths(kind, total, mode, monkeypatch):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  params = {"rope_type": kind, "factor": 2.0, "rope_theta": 10000.0}
  if kind != "dynamic":
    params.update(original_max_position_embeddings=8)
  if kind == "longrope":
    params.update(short_factor=[1.0] * 8, long_factor=[1.5 + i / 4 for i in range(8)])
    if total == 9:
      params.update(rope_theta=10000)
      params.pop("factor")
  if kind == "yarn":
    params.update(beta_fast=1.0, beta_slow=0.1)
    if total == 7:
      params.update(attention_factor=1.25)
    elif total == 8:
      params.update(mscale=1.5, mscale_all_dim=0.5, truncate=False)
  cfg = Qwen3Config(
    hidden_size=64,
    head_dim=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=128,
    num_hidden_layers=2,
    vocab_size=64,
    max_position_embeddings=8 if kind == "dynamic" else 16,
    rope_parameters=params,
    use_sliding_window=True,
    sliding_window=4,
    layer_types=["sliding_attention", "full_attention"],
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  ir = trace_model(cfg, mode=mode, seq_len=total, cache_len=total - 1, enrich=False)
  assert verify.attention_geometry(model, ir) == "gqa"
  changed = mode == "decode" and total > 8 and kind in ("dynamic", "longrope")
  assert any("cached keys" in w for w in ir.trace.warnings) == changed
  if mode == "decode":
    past = {t.name: t.shape for t in ir.inputs}
    assert [past[f"past_key_{i}"][2] for i in (0, 1)] == [3, total - 1]

  nodes = [n for n in ir.nodes if n.namespace == "model/rotary_emb"]
  angles = parent(ir, next(n for n in nodes if n.op == "aten.sin.default"))
  product = parent(ir, angles)
  edits = [(n, {"arg_1": "0.0"}) for n in nodes if n.op == "aten.mul.Tensor" and len(n.inputs) == 1]
  assert len(edits) == (3 if kind == "longrope" else 2)
  edits.append((angles, {"arg_1": "1"}))
  if kind == "longrope":
    select = next(n for n in nodes if n.op == "aten.where.self")
    edits.append((parent(ir, select), {"arg_1": "7"}))
    edits.append((next(n for n in nodes if n.op == "aten.pow.Scalar"), {"arg_0": "9999.0"}))
    reject_rewire(ir, "qkv_rope", select, 1, parent(ir, select, 2))
  for node, wrong in edits:
    original = node.attrs
    node.attrs = wrong
    assert check_paths(ir)["qkv_rope"] == "mismatch", node.id
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, ir)
    node.attrs = original
  edge = next(e for e in ir.edges if e.dst_node == product.id and e.dst_port == 1)
  ir.edges.remove(edge)
  assert check_paths(ir)["qkv_rope"] != "match"
  ir.edges.append(edge)
  assert verify.attention_geometry(model, ir) == "gqa"
  saved = ir.model.max_position_embeddings
  ir.model.max_position_embeddings = None
  with pytest.raises(ValueError, match="rotary"):
    verify.attention_geometry(model, ir)
  ir.model.max_position_embeddings = saved

  cls = type(model.model.rotary_emb)
  forward = cls.forward

  def wrong_table(self, x, position_ids):
    out = forward(self, x, position_ids)
    assert position_ids.max().item() == total - 1
    self.inv_freq[1] *= 0.5
    return out

  monkeypatch.setattr(cls, "forward", wrong_table)
  with pytest.raises(ValueError, match="rotary inverse frequencies"):
    verify.attention_geometry(model, ir)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("total", [7, 8, 9])
@pytest.mark.filterwarnings("error:The tensor attribute .*long_inv_freq was assigned during export")
@pytest.mark.parametrize("scale", [None, 1.25])
def test_partial_longrope_frequency_switch(total, mode, monkeypatch, scale):
  import torch
  from transformers import AutoModelForCausalLM, Phi3Config

  from llm_dag_tracer import trace_model, verify

  cfg = Phi3Config(
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    num_hidden_layers=1,
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    max_position_embeddings=16,
    original_max_position_embeddings=8,
    rope_parameters={
      "rope_type": "longrope",
      "partial_rotary_factor": 0.5,
      "original_max_position_embeddings": 8,
      "factor": 2.0,
      **({} if scale is None else {"attention_factor": scale}),
      "short_factor": [1.0, 1.25],
      "long_factor": [2.0, 3.0],
    },
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=total, cache_len=total - 1, enrich=False)
  assert verify.attention_geometry(model, graph) == "gqa"
  assert any("cached keys" in w for w in graph.trace.warnings) == (mode == "decode" and total > 8)
  for bad in (10, None, 8.0):
    # Inject inconsistent live state without triggering the configuration setter.
    vars(model.config)["original_max_position_embeddings"] = bad
    with pytest.raises(ValueError, match="LongRoPE generation limit"):
      verify.attention_geometry(model, graph)
    assert model.config.rope_parameters["original_max_position_embeddings"] == 8
  model.config.original_max_position_embeddings = 8
  selector = next(
    n for n in graph.nodes if n.namespace == "model/rotary_emb" and n.op == "aten.gt.Scalar"
  )
  selector.attrs["arg_1"] = "7"
  with pytest.raises(ValueError, match="rotary"):
    verify.attention_geometry(model, graph)
  selector.attrs["arg_1"] = "8"
  rotary = model.model.rotary_emb
  saved = rotary.inv_freq
  rotary.inv_freq = torch.zeros(2)
  with pytest.raises(ValueError, match="rotary inverse frequencies"):
    verify.attention_geometry(model, graph)
  rotary.inv_freq = saved
  assert verify.attention_geometry(model, graph) == "gqa"
  original = type(rotary).forward

  def shifted(self, x, position_ids):
    cos, sin = original(self, x, position_ids)
    assert position_ids.max().item() == total - 1
    assert cos.shape[-1] == 4
    return cos, -sin

  monkeypatch.setattr(type(rotary), "forward", shifted)
  with pytest.raises(ValueError, match="rotary angles"):
    verify.attention_geometry(model, graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("family,factor", [("phi", 0.5), ("phi3", 0.75), ("phi3", 1.0)])
def test_partial_rotation_bounds_and_tail(family, factor, mode):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    num_hidden_layers=2,
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    rope_parameters={"rope_type": "default", "partial_rotary_factor": factor},
    **({"qk_layernorm": True} if family == "phi" else {}),
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, batch_size=2, seq_len=5, cache_len=3, mode=mode, enrich=False)
  assert verify.attention_geometry(model, graph) == "gqa"
  cats = [
    n
    for n in graph.nodes
    if n.namespace.endswith("/self_attn")
    and n.op == "aten.cat.default"
    and parent(graph, n).op == "aten.add.Tensor"
  ]
  assert len(cats) == 2
  for cat in cats:
    tail = parent(graph, cat, 1)
    join = parent(graph, cat)
    neg = parent(graph, parent(graph, parent(graph, join, 1)))
    assert neg.op == "aten.neg.default"
    # A shifted slice has the right width but copies a rotated channel into the tail.
    shifted = {**tail.attrs, "arg_2": str(int(8 * factor) - 1), "arg_3": "7"}
    for node, key, wrong in (
      (neg, "op", "aten.abs.default"),
      (tail, "attrs", {**tail.attrs, "arg_2": "0"}),
      (tail, "attrs", shifted),
      (cat, "attrs", {"arg_1": "1"}),
    ):
      original = getattr(node, key)
      setattr(node, key, wrong)
      assert check_paths(graph)["qkv_rope"] == "mismatch"
      setattr(node, key, original)
    edge = next(e for e in graph.edges if e.dst_node == tail.id)
    graph.edges.remove(edge)
    assert check_paths(graph)["qkv_rope"] != "match"
    graph.edges.append(edge)
  params = graph.model.rope_scaling
  assert params is not None
  for wrong in (None, True, 0, 0.375, 1.5, factor - 0.01):
    params["partial_rotary_factor"] = wrong
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
  params["partial_rotary_factor"] = factor
  assert verify.attention_geometry(model, graph) == "gqa"
  if family == "phi":
    model.model.layers[-1].self_attn.rotary_ndims += 2
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("kv", [1, 2, 4])
def test_kv_head_repetition_order(mode, kv):
  from transformers import GraniteConfig

  from llm_dag_tracer import trace_model

  cfg = GraniteConfig(
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=kv,
    intermediate_size=64,
    num_hidden_layers=1,
    vocab_size=64,
  )
  graph = trace_model(cfg, batch_size=2, seq_len=4, cache_len=3, mode=mode, enrich=False)
  attn = next(n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default")
  path = "qkv_rope"
  assert check_paths(graph)[path] == "match"
  for port in (1, 2):
    update = parent(graph, attn, port)
    if kv != 4:
      expand = parent(graph, update)
      insert = parent(graph, expand)
      for node, wrong in (
        (insert, "1"),
        (expand, str([2, kv, 1, 4, 8])),
        (update, str([2, 4, 8, 4])),
      ):
        original = node.attrs["arg_1"]
        node.attrs["arg_1"] = wrong
        assert check_paths(graph)[path] == "mismatch", node.id
        node.attrs["arg_1"] = original
      update = parent(graph, insert)
    if mode == "decode":
      update.attrs["arg_1"] = "1"
      assert check_paths(graph)[path] == "mismatch"
      update.attrs["arg_1"] = "-2"
      past = parent(graph, update)
      label = past.label
      past.label = "past_key_9"
      assert check_paths(graph)[path] == "mismatch"
      past.label = label
    edge = next(e for e in graph.edges if e.dst_node == attn.id and e.dst_port == port)
    graph.edges.remove(edge)
    assert check_paths(graph)[path] == "mismatch"
    graph.edges.append(edge)
  assert check_paths(graph)[path] == "match"


@pytest.mark.parametrize("past,kv", [(2, 4), (3, 1), (8, 2)])
def test_retained_kv_must_match_the_live_attention_update(past, kv):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = Qwen3Config(
    hidden_size=32,
    head_dim=8,
    num_attention_heads=4,
    num_key_value_heads=kv,
    intermediate_size=64,
    num_hidden_layers=2,
    vocab_size=64,
    use_sliding_window=True,
    sliding_window=4,
    layer_types=["sliding_attention", "full_attention"],
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  ir = trace_model(cfg, mode="decode", cache_len=past, batch_size=2, enrich=False)
  io = {n.label: n for n in ir.nodes if n.kind in ("input", "output")}
  expected = {4: "mha", 1: "mqa", 2: "gqa"}[kv]
  assert verify.attention_geometry(model, ir) == expected

  def reject(target, other):
    saved = parent(ir, target)
    rewire(ir, target, 0, other)
    with pytest.raises(ValueError, match="retained"):
      verify.attention_geometry(model, ir)
    rewire(ir, target, 0, saved)

  for name, other in (("key", "value"), ("value", "key")):
    for i in (0, 1):
      save = io[f"present_{name}_{i}"]
      reject(save, parent(ir, io[f"present_{other}_{i}"]))
      edge = next(e for e in ir.edges if e.dst_node == save.id)
      ir.edges.remove(edge)
      with pytest.raises(ValueError, match="retained"):
        verify.attention_geometry(model, ir)
      ir.edges.append(edge)
    save = io[f"present_{name}_0"]
    tail = parent(ir, save)
    if past < 3:
      reject(save, parent(ir, io[f"present_{name}_1"]))
      reject(save, parent(ir, tail))
    else:
      reject(save, io[f"past_{name}_0"])
    tail.attrs["arg_2"] = "-2"
    with pytest.raises(ValueError, match="retained"):
      verify.attention_geometry(model, ir)
    tail.attrs["arg_2"] = "-3"
    slot = next(t for t in ir.outputs if t.name == save.label)
    slot.shape[2] += 1
    with pytest.raises(ValueError, match="retained"):
      verify.attention_geometry(model, ir)
    slot.shape[2] -= 1
  assert verify.attention_geometry(model, ir) == expected


@pytest.mark.parametrize(
  "family",
  ["granite", "olmo", "olmo2", "olmo3", "phi", "starcoder2", "phi3", "smollm3", "nemotron"],
)
def test_dense_variant_residual_order_and_normalization(family):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  options = {}
  if family == "granite":
    options.update(embedding_multiplier=12.0, residual_multiplier=0.22, logits_scaling=8.0)
  if family == "olmo3":
    options.update(layer_types=["sliding_attention", "full_attention"], sliding_window=4)
  if family == "smollm3":
    options.update(no_rope_layers=[1, 0])
  if family == "phi3":
    options.update(resid_pdrop=0.125)
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  pair = [
    trace_model(cfg, mode=m, seq_len=5, cache_len=6, fold_layers=m == "decode", enrich=False)
    for m in ("prefill", "decode")
  ]
  gelu = family in ("starcoder2", "phi")
  post = family in ("olmo2", "olmo3")
  count = 9 if post else 3 if family == "phi" else 5
  kind = "relu2_layers" if family == "nemotron" else "gelu_layers" if gelu else "gated_layers"
  expected = {"norm_sites": count, kind: 2}
  assert verify.dense_decoder_paths(model, pair) == expected
  for ir in pair:
    joins = [n for n in ir.nodes if n.op == "aten.add.Tensor" and n.namespace == "model/layers.0"]
    assert len(joins) == 2
    edits: list[tuple[object, str, object]] = [(join, "attrs", {"alpha": "0"}) for join in joins]
    for node in ir.nodes:
      if node.op == "aten.layer_norm.default":
        edits.append((node, "attrs", {**node.attrs, "arg_4": "0.5"}))
        if gelu:
          x, weight, bias = node.inputs
          edits.append((node, "inputs", [x, bias, weight]))
          edits.append((weight, "weight_id", None))
      elif node.op == "aten.add.Tensor" and node.namespace.endswith("norm"):
        edits.append((node, "attrs", {"arg_1": "0.5"}))
      elif node.op == "aten.dropout.default":
        edits.append((node, "attrs", {**node.attrs, "arg_2": "True"}))
      elif node.op in (
        "aten.tanh.default",
        "aten.silu.default",
        "aten.gelu.default",
        "aten.relu.default",
        "aten.square.default",
      ):
        edits.append((node, "op", "aten.abs.default"))
      elif family == "phi3" and node.op == "aten.chunk.default":
        edits.append((node, "attrs", {**node.attrs, "arg_2": "0"}))
      elif (
        family == "granite"
        and node.namespace in ("model", "model/layers.0", "")
        and node.op in ("aten.div.Tensor", "aten.mul.Tensor")
      ):
        edits.append((node, "attrs", {"arg_1": "3.5"}))
    for target, key, wrong in edits:
      saved = getattr(target, key)
      setattr(target, key, wrong)
      with pytest.raises(ValueError, match=ir.trace.mode):
        verify.dense_decoder_paths(model, pair)
      setattr(target, key, saved)
    # Feed the MLP from the raw skip, preserving widths and the other branch.
    role = {"phi": "fc1", "starcoder2": "c_fc", "phi3": "gate_up_proj", "nemotron": "up_proj"}.get(
      family, "gate_proj"
    )
    first = find(ir, f"0.mlp.{role}.weight")
    if family == "phi3":
      product = parent(ir, find(ir, "0.mlp.down_proj.weight"))
      split, act = parent(ir, product), parent(ir, product, 1)
      for consumer, port in ((product, 1), (act, 0)):
        rewire(ir, consumer, 0, split, 1 - port)
        with pytest.raises(ValueError, match=ir.trace.mode):
          verify.dense_decoder_paths(model, pair)
        rewire(ir, consumer, 0, split, port)
    if family == "nemotron":
      norm = parent(ir, first)
      offset = parent(ir, norm, 1)
      original = offset.inputs[0].weight_id
      offset.inputs[0].weight_id = norm.inputs[2].weight_id
      with pytest.raises(ValueError, match=ir.trace.mode):
        verify.dense_decoder_paths(model, pair)
      offset.inputs[0].weight_id = original
    old = parent(ir, first)
    skip = parent(ir, joins[1], 1) if family == "phi" else parent(ir, joins[0])
    assert skip is not old
    rewire(ir, first, 0, skip)
    with pytest.raises(ValueError, match=ir.trace.mode):
      verify.dense_decoder_paths(model, pair)
    rewire(ir, first, 0, old)
    edge = next(e for e in ir.edges if e.dst_node == joins[1].id)
    ir.edges.remove(edge)
    with pytest.raises(ValueError, match=ir.trace.mode):
      verify.dense_decoder_paths(model, pair)
    ir.edges.append(edge)
  assert verify.dense_decoder_paths(model, pair) == expected
  last = model.model.layers[-1]
  if gelu:
    saved = last.input_layernorm.bias
    last.input_layernorm.bias = torch.nn.Parameter(torch.empty(1, device="meta"))
    with pytest.raises(ValueError, match="LayerNorm"):
      verify.dense_decoder_paths(model, pair)
    last.input_layernorm.bias = saved
  if family == "granite":
    last.residual_multiplier = 0.0
  elif family == "olmo":
    last.input_layernorm = torch.nn.Identity()
  elif post:
    last.self_attn.k_norm.variance_epsilon *= 2
  elif family == "phi3":
    last.resid_mlp_dropout.p = 0.5
  elif family in ("smollm3", "nemotron"):
    last.mlp.act_fn = torch.nn.ReLU()
  else:
    last.input_layernorm.eps *= 2
  with pytest.raises(ValueError, match="layer|norm"):
    verify.dense_decoder_paths(model, pair)


def test_falcon_parallel_dense_path():
  import torch
  from transformers import AutoModelForCausalLM, FalconConfig

  from llm_dag_tracer import trace_model, verify

  cfg = FalconConfig(
    vocab_size=64,
    hidden_size=32,
    num_attention_heads=4,
    num_kv_heads=2,
    num_hidden_layers=2,
    new_decoder_architecture=True,
    hidden_dropout=0.125,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  pair = [
    trace_model(cfg, mode=m, seq_len=5, cache_len=6, fold_layers=m == "decode", enrich=False)
    for m in ("prefill", "decode")
  ]
  expected = {"norm_sites": 5, "gelu_layers": 2}
  assert verify.dense_decoder_paths(model, pair) == expected
  for ir in pair:
    mlp = find(ir, "0.ln_mlp.weight")
    attn = find(ir, "0.ln_attn.weight")
    residual = next(
      n for n in ir.nodes if n.namespace == "transformer/h.0" and n.op == "aten.add.Tensor"
    )
    drop = parent(ir, residual, 1)
    combined = parent(ir, drop)
    gelu = parent(ir, parent(ir, combined))
    for node, attrs in (
      (residual, {"alpha": "0"}),
      (combined, {"alpha": "0"}),
      (drop, {**drop.attrs, "arg_2": "True"}),
      (gelu, {"approximate": "'tanh'"}),
      (attn, {**attn.attrs, "arg_4": "1e-2"}),
    ):
      old = node.attrs
      node.attrs = attrs
      with pytest.raises(ValueError, match=ir.trace.mode):
        verify.dense_decoder_paths(model, pair)
      node.attrs = old
    for node, alternate in (
      (parent(ir, gelu), attn),
      (combined, parent(ir, combined, 1)),
      (residual, mlp),
    ):
      old = parent(ir, node)
      rewire(ir, node, 0, alternate)
      with pytest.raises(ValueError, match=ir.trace.mode):
        verify.dense_decoder_paths(model, pair)
      rewire(ir, node, 0, old)
    edge = next(e for e in ir.edges if e.dst_node == combined.id)
    ir.edges.remove(edge)
    with pytest.raises(ValueError, match=ir.trace.mode):
      verify.dense_decoder_paths(model, pair)
    ir.edges.append(edge)
  assert verify.dense_decoder_paths(model, pair) == expected
  model.transformer.h[-1].ln_mlp.eps *= 2
  with pytest.raises(ValueError, match="LayerNorm"):
    verify.dense_decoder_paths(model, pair)


def test_attention_output_must_reach_its_own_projection(dense):
  ir = dense.model_copy(deep=True)
  out = find(ir, "1.self_attn.o_proj.weight")
  previous = find(ir, "0.self_attn.o_proj.weight")
  rewire(ir, out, 0, parent(ir, previous))
  assert check_paths(ir)["qkv_rope"] == "mismatch"
  rewire(ir, out, 0, find(ir, "1.self_attn.q_proj.weight"))
  assert check_paths(ir)["qkv_rope"] == "mismatch"
  ir = dense.model_copy(deep=True)
  parent(ir, find(ir, "0.self_attn.o_proj.weight")).op = "fused"
  assert check_paths(ir)["qkv_rope"] == "unsupported"


@pytest.mark.parametrize("destination", ["model/layers.1/input_layernorm", "model/norm"])
def test_residual_must_feed_the_next_norm(dense, destination):
  ir = dense.model_copy(deep=True)
  # Leave the original join intact. Rewire its consumers, including the
  # second block's skip, so both local residual additions still agree.
  incoming = next(n for n in ir.nodes if n.namespace == destination)
  join = parent(ir, incoming)
  assert join.op == "aten.add.Tensor"
  for node in ir.nodes:
    for port, tensor in enumerate(node.inputs):
      if tensor.source_node_id == join.id:
        rewire(ir, node, port, find(ir, "embed_tokens.weight"))
  assert check_paths(ir)["pre_norm_residual"] == "mismatch"
  assert_renumbering_preserves_paths(ir)


def test_residual_addition_requires_two_unscaled_terms(dense):
  ir = dense.model_copy(deep=True)
  joins = [
    n
    for n in ir.nodes
    if n.op == "aten.add.Tensor" and n.namespace in ("model/layers.0", "model/layers.1")
  ]
  assert len(joins) == 4
  for join in joins:
    for alpha in ("1", "1.0"):
      join.attrs["alpha"] = alpha
      assert check_paths(ir)["pre_norm_residual"] == "match"
    for alpha in ("0", "-1", "0.5", "nan"):
      join.attrs["alpha"] = alpha
      assert check_paths(ir)["pre_norm_residual"] == "mismatch"
    join.attrs.clear()
    edge = next(e for e in ir.edges if e.dst_node == join.id and e.dst_port == 1)
    join.inputs.append(join.inputs[1].model_copy())
    ir.edges.append(edge.model_copy(update={"dst_port": 2}))
    assert check_paths(ir)["pre_norm_residual"] == "mismatch"
    ir.edges.pop()
    join.inputs.pop()
  assert check_paths(ir)["pre_norm_residual"] == "match"


def test_residual_and_norm(dense):
  ir = dense.model_copy(deep=True)
  assert_renumbering_preserves_paths(ir)
  assert check_paths(ir)["pre_norm_residual"] == "match"
  out = find(ir, "0.self_attn.o_proj.weight")
  add = next(n for n in ir.nodes if any(t.source_node_id == out.id for t in n.inputs))
  norm = find(ir, "0.input_layernorm.weight")
  rewire(ir, add, 0, norm)
  assert check_paths(ir)["pre_norm_residual"] == "mismatch"
  ir = dense.model_copy(deep=True)
  rewire(ir, find(ir, "0.mlp.up_proj.weight"), 0, find(ir, "0.input_layernorm.weight"))
  assert check_paths(ir)["pre_norm_residual"] == "mismatch"


@pytest.mark.parametrize("granularity", ["module", "aten"])
def test_dense_norm_equations_and_gate(granularity):
  cfg = Qwen3Config(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    vocab_size=64,
    rms_norm_eps=1e-5,
  )
  graph = extract_graph(cfg, seq_len=5, fold_layers=False, granularity=granularity, enrich=False)
  assert check_paths(graph)["rms_norm"] == check_paths(graph)["swiglu"] == "match"
  for op, key, value in (
    ("aten.pow.Tensor_Scalar", "arg_1", "3"),
    ("aten.mean.dim", "arg_1", "[1]"),
    ("aten.mean.dim", "arg_2", "False"),
    ("aten.add.Tensor", "arg_1", "1e-06"),
  ):
    sites = [n for n in graph.nodes if n.namespace.endswith("norm") and n.op == op]
    assert len(sites) == 9
    for node in sites:
      old = node.attrs[key]
      node.attrs[key] = value
      assert check_paths(graph)["rms_norm"] == "mismatch"
      node.attrs[key] = old
  norm = find(graph, "1.input_layernorm.weight")
  factor = parent(graph, parent(graph, norm, 1))
  assert factor.op == "aten.mul.Tensor"
  factor.op = "aten.div.Tensor"
  assert check_paths(graph)["rms_norm"] == "mismatch"
  factor.op = "aten.mul.Tensor"
  power = next(n for n in graph.nodes if n.op == "aten.pow.Tensor_Scalar")
  # A second, shape-compatible cast cannot replace the numerator in the variance.
  replacement = next(
    n
    for n in graph.nodes
    if n.namespace.endswith("post_attention_layernorm") and n.op == "aten.to.dtype"
  )
  reject_rewire(graph, "rms_norm", power, 0, replacement)
  graph.model.norm_eps = None
  assert check_paths(graph)["rms_norm"] == "unsupported"
  graph.model.norm_eps = cfg.rms_norm_eps
  for role in ("gate", "up", "down"):
    projection = find(graph, f"1.mlp.{role}_proj.weight")
    op = projection.op
    projection.op = "aten.neg.default"
    assert check_paths(graph)["swiglu"] == "mismatch"
    projection.op = op
  graph.model.activation = "gelu"
  assert check_paths(graph)["swiglu"] == "mismatch"
  graph.model.activation = None
  assert check_paths(graph)["swiglu"] == "unsupported"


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


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "family,interleave", [("deepseek_v2", None), ("deepseek_v3", True), ("deepseek_v3", False)]
)
def test_mla_uses_normalized_latent_and_rotated_key(family, interleave, mode):
  from transformers import AutoConfig

  cfg = AutoConfig.for_model(
    family,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    first_k_dense_replace=1,
    kv_lora_rank=16,
    q_lora_rank=32,
    qk_rope_head_dim=8,
    qk_nope_head_dim=16,
    v_head_dim=16,
    vocab_size=256,
    **({} if interleave is None else {"rope_interleave": interleave}),
  )
  ir = extract_graph(cfg, seq_len=8, mode=mode, cache_len=5, fold_layers=False, enrich=False)

  def status():
    return check_paths(ir)["mla_latent_rope"]

  assert status() == "match"
  assert_renumbering_preserves_paths(ir)
  attn = next(n for n in ir.nodes if n.op == "aten.scaled_dot_product_attention.default")
  target, wrong = {
    None: ("aten.view_as_real.default", "aten.abs.default"),
    True: ("aten.sub.Tensor", "aten.add.Tensor"),
    False: ("aten.neg.default", "aten.abs.default"),
  }[interleave]
  terms = [n for n in ir.nodes if n.namespace == attn.namespace and n.op == target]
  assert len(terms) == 2
  for term in terms:
    term.op = wrong
    assert status() == "mismatch"
    term.op = target
    edge = next(e for e in ir.edges if e.dst_node == term.id)
    ir.edges.remove(edge)
    assert status() != "match"
    ir.edges.append(edge)
  if interleave:
    pairs = [n for n in ir.nodes if n.op == "aten.slice.Tensor" and n.attrs.get("arg_4") == "2"]
    assert len(pairs) == 4
    for pair in pairs:
      pair.attrs["arg_4"] = "1"
      assert status() == "mismatch"
      pair.attrs["arg_4"] = "2"
  assert status() == "match"
  values = parent(ir, attn, 2)
  rewire(ir, attn, 2, values, 0)
  assert status() == "mismatch"
  rewire(ir, attn, 2, values, 1)
  projection = find(ir, "kv_a_proj_with_mqa.weight")
  out = find(ir, "self_attn.o_proj.weight")
  context = parent(ir, out)
  # The residual and the merged context have the same width in this control.
  rewire(ir, out, 0, parent(ir, projection))
  assert status() == "mismatch"
  rewire(ir, out, 0, context)
  assert status() == "match"
  split = next(n for n in ir.nodes if n.inputs and n.inputs[0].source_node_id == projection.id)
  raw = next(
    n
    for n in ir.nodes
    if n.inputs and n.inputs[0].source_node_id == split.id and n.inputs[0].source_output_index == 1
  )
  expand = next(
    n for n in ir.nodes if n.op == "aten.expand.default" and n.namespace.endswith("self_attn")
  )
  dst, port = (parent(ir, expand), 1) if mode == "decode" else (expand, 0)
  rotated = parent(ir, dst, port)
  rewire(ir, dst, port, raw)
  assert status() == "mismatch"
  rewire(ir, dst, port, rotated)
  assert status() == "match"
  norm = find(ir, "kv_a_layernorm.weight")
  view = next(n for n in ir.nodes if n.inputs and n.inputs[0].source_node_id == norm.id)
  rewire(ir, view, 0, split, 0)
  assert status() == "mismatch"


@pytest.fixture(
  params=[("deepseek_v2", 8), ("deepseek_v3", None), ("deepseek_v3", 8), ("deepseek_v32", 8)]
)
def mla_axes(request):
  return mla_model(*request.param)


def mla_model(family, rank, **options):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_hidden_layers=2,
    first_k_dense_replace=2,
    intermediate_size=64,
    vocab_size=64,
    kv_lora_rank=8,
    q_lora_rank=rank,
    qk_rope_head_dim=8,
    qk_nope_head_dim=6,
    v_head_dim=10,
    index_head_dim=16,
    index_n_heads=2,
    index_topk=3,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  return model


def mla_graph(model, mode):
  from llm_dag_tracer import verify

  graph = extract_graph(
    model.config, seq_len=4, mode=mode, batch_size=2, cache_len=3, fold_layers=False, enrich=False
  )
  ir = type(graph).model_validate_json(graph.model_dump_json())
  assert verify.attention_geometry(model, ir) == "mla"
  attn = [n for n in ir.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  return ir, attn


def reject_mla_attr(model, ir, node, key, value):
  from llm_dag_tracer import verify

  saved = node.attrs.copy()
  node.attrs[key] = value
  assert check_paths(ir)["mla_latent_rope"] == "mismatch", node.id
  with pytest.raises(ValueError):
    verify.attention_geometry(model, ir)
  node.attrs = saved


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_mla_complex_phase(mode):
  model = mla_model("deepseek_v2", None)
  ir, _ = mla_graph(model, mode)
  path = "mla_latent_rope"
  original = ir.model_dump_json()
  (polar,) = [n for n in ir.nodes if n.op == "aten.polar.default"]
  (scaled,) = [n for n in ir.nodes if n.inputs and n.inputs[0].source_node_id == polar.id]
  reject_mla_attr(model, ir, scaled, "arg_1", "0.0")
  radius, angle = parent(ir, polar), parent(ir, polar, 1)
  reject_rewire(ir, path, polar, 0, angle)
  reject_rewire(ir, path, polar, 1, radius)
  radius.op = "aten.zeros_like.default"
  assert check_paths(ir)[path] == "mismatch"
  radius.op = "aten.ones_like.default"
  check_mla_grid(model, ir, angle)
  assert ir.model_dump_json() == original


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "family,rank", [("deepseek_v3", None), ("deepseek_v3", 8), ("deepseek_v32", 8)]
)
def test_mla_interleaved_grid(family, rank, mode):
  model = mla_model(family, rank)
  ir, _ = mla_graph(model, mode)
  original = ir.model_dump_json()
  local = [n for n in ir.nodes if n.namespace == "model/rotary_emb"]
  (angles,) = [n for n in local if n.op == "aten.cat.default"]
  cos, sin = [n for n in local if n.op == "aten.mul.Tensor" and len(n.inputs) == 1]
  for scaled in (cos, sin):
    reject_mla_attr(model, ir, scaled, "arg_1", "0.0")
  reject_mla_attr(model, ir, angles, "arg_1", "1")
  check_mla_grid(model, ir, parent(ir, angles))
  assert ir.model_dump_json() == original


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "family,rank",
  [
    ("deepseek_v2", None),
    ("deepseek_v2", 8),
    ("deepseek_v3", None),
    ("deepseek_v3", 8),
    ("deepseek_v32", 8),
  ],
)
def test_mla_layer_dimensions(family, rank, mode, monkeypatch):
  from llm_dag_tracer import verify

  model = mla_model(family, rank)
  ir, _ = mla_graph(model, mode)
  attn = model.model.layers[1].self_attn
  fields = [
    (attn, key, key)
    for key in ("qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim", "q_lora_rank", "kv_lora_rank")
  ]
  if family == "deepseek_v32":
    indexer = attn.indexer
    selector = getattr(indexer, "selector", indexer)
    for key in ("layer_idx", "q_lora_rank", "qk_rope_head_dim", "head_dim", "n_heads"):
      fields.append((indexer, key, f"indexer.{key}"))
    if selector is not indexer:
      fields.append((selector, "n_heads", "selector.n_heads"))
    fields.append((selector, "index_topk", "index_topk"))

  for owner, name, label in fields:
    value = getattr(owner, name)
    # A direct Q projection has an explicit None rank. Absence is different.
    for bad in (None, 8 if value is None else float(value)):
      with monkeypatch.context() as patch:
        if bad is None:
          patch.delattr(owner, name)
        else:
          patch.setattr(owner, name, bad)
        with pytest.raises(ValueError, match=f"layer 1: wrong .*{label}"):
          verify.attention_geometry(model, ir)
  assert verify.attention_geometry(model, ir) == "mla"


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_mla_combined_width(family, mode, monkeypatch):
  from llm_dag_tracer import verify

  model = mla_model(family, 8)
  ir, _ = mla_graph(model, mode)
  assert model.config.head_dim == 8 and ir.model.head_dim == 14
  for owner, label in (
    (model.config, "config"),
    (model.model.layers[1].self_attn, "layer 1"),
  ):
    assert owner.qk_head_dim == 14
    for wrong in (8, 14.0, None):
      with monkeypatch.context() as patch:
        if wrong is None:
          patch.delattr(owner, "qk_head_dim")
        else:
          patch.setattr(owner, "qk_head_dim", wrong)
        with pytest.raises(ValueError, match=f"{label}: wrong MLA qk_head_dim"):
          verify.attention_geometry(model, ir)
      assert verify.attention_geometry(model, ir) == "mla"


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("yarn", [False, True])
def test_mla_score_scale(family, mode, yarn):
  import math

  from llm_dag_tracer import verify

  params = {"rope_type": "default", "rope_theta": 10000.0}
  gain = 0.707 if family == "deepseek_v2" else 1.0
  if yarn:
    params.update(
      rope_type="yarn",
      factor=40.0,
      original_max_position_embeddings=4096,
      mscale=gain,
      mscale_all_dim=gain,
    )
  model = mla_model(family, 8, rope_parameters=params, max_position_embeddings=163840)
  ir, (_, last) = mla_graph(model, mode)
  attn = model.model.layers[1].self_attn
  original = attn.scaling
  multiplier = 1 + gain * math.log(40) / 10 if yarn else 1.0
  assert original == pytest.approx(multiplier**2 / math.sqrt(6 + 8), rel=1e-14)
  # A shared bug in the framework can affect both independently loaded copies.
  attn.scaling = 14**-0.5 if yarn else 8**-0.5
  last.attrs["scale"] = str(attn.scaling)
  with pytest.raises(ValueError, match="layer 1: wrong MLA SDPA scale"):
    verify.attention_geometry(model, ir)
  attn.scaling = original
  with pytest.raises(ValueError, match="representative 1: wrong SDPA scale"):
    verify.attention_geometry(model, ir)
  last.attrs["scale"] = str(original)
  if yarn:
    for bad in (True, -1.0, float("nan"), float("inf"), "1"):
      model.config.rope_parameters["mscale_all_dim"] = bad
      with pytest.raises(ValueError, match="mscale_all_dim"):
        verify.attention_geometry(model, ir)
    model.config.rope_parameters["mscale_all_dim"] = gain
    factor = model.config.rope_parameters.pop("factor")
    with pytest.raises(ValueError, match="invalid MLA scaling factor"):
      verify.attention_geometry(model, ir)
    model.config.rope_parameters["factor"] = factor
  settings = model.config.rope_parameters
  model.config.rope_parameters = None
  with pytest.raises(ValueError, match="invalid MLA rotary"):
    verify.attention_geometry(model, ir)
  model.config.rope_parameters = settings
  assert verify.attention_geometry(model, ir) == "mla"


@pytest.mark.parametrize("key", ["mscale", "mscale_all_dim"])
def test_yarn_gain_fallback(key):
  import math

  from llm_dag_tracer.semantics import rotary_factors

  params = {"rope_type": "yarn", "factor": 40.0, "original_max_position_embeddings": 4096}
  for override in (None, 1.125):
    params["attention_factor"] = override
    for value in (None, 0, 0.0, 0.5):
      params[key] = value
      assert rotary_factors(params, 163840) == (40, override or 1 + 0.1 * math.log(40))
    for bad in (False, True, "", [], -1, math.nan, math.inf):
      params[key] = bad
      with pytest.raises(ValueError, match=key):
        rotary_factors(params, 163840)


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
def test_mla_yarn_zero_gain(family):
  from llm_dag_tracer import verify

  params = {
    "rope_type": "yarn",
    "rope_theta": 10000.0,
    "factor": 40.0,
    "original_max_position_embeddings": 4096,
    "mscale": 0.0,
    "mscale_all_dim": 1.0,
  }
  model = mla_model(family, 8, rope_parameters=params, max_position_embeddings=163840)
  ir, _ = mla_graph(model, "prefill")
  # Python compares False and 0.0 as equal even inside the two config dicts.
  model.config.rope_parameters["mscale"] = False
  with pytest.raises(ValueError, match="mscale"):
    verify.attention_geometry(model, ir)
  model.config.rope_parameters["mscale"] = 0.0
  assert ir.model.rope_scaling is not None
  ir.model.rope_scaling["mscale"] = False
  assert check_paths(ir)["mla_latent_rope"] == "mismatch"
  path = "indexer rotary path" if family == "deepseek_v32" else "mla_latent_rope"
  with pytest.raises(ValueError, match=path):
    verify.attention_geometry(model, ir)
  ir.model.rope_scaling["mscale"] = 0.0
  assert verify.attention_geometry(model, ir) == "mla"


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_static_yarn_frequency_drift(family, mode, monkeypatch):
  import torch

  from llm_dag_tracer import verify

  model = mla_model(
    family,
    8,
    max_position_embeddings=163840,
    rope_parameters={
      "rope_type": "yarn",
      "rope_theta": 10000.0,
      "factor": 40.0,
      "original_max_position_embeddings": 4096,
      "mscale": 1.0,
      "mscale_all_dim": 1.0,
    },
  )
  ir, _ = mla_graph(model, mode)
  rotary = model.model.rotary_emb
  cls = type(rotary)
  assert rotary.inv_freq.is_meta
  live = cls(model.config).inv_freq
  original = live.clone()

  def edit(grid):
    grid[2] = torch.nextafter(grid[2], torch.tensor(1.0))

  with monkeypatch.context() as patch:
    patch.setitem(rotary._buffers, "inv_freq", live)
    assert verify.attention_geometry(model, ir) == "mla"
    edit(live)
    assert torch.allclose(live, original, rtol=1e-6, atol=0)
    with pytest.raises(ValueError, match=f"{mode} wrong rotary inverse frequencies.*live"):
      verify.attention_geometry(model, ir)
    live.copy_(original)
    assert verify.attention_geometry(model, ir) == "mla"

  forward = cls.forward

  def mutate_after_read(self, *args):
    output = forward(self, *args)
    edit(self.inv_freq)
    return output

  with monkeypatch.context() as patch:
    patch.setattr(cls, "forward", mutate_after_read)
    with pytest.raises(ValueError, match=f"{mode} wrong rotary inverse frequencies.*replay"):
      verify.attention_geometry(model, ir)
  assert verify.attention_geometry(model, ir) == "mla"


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
def test_mla_yarn_amplitude(family):
  model = mla_model(
    family,
    8,
    max_position_embeddings=2048,
    rope_parameters={
      "rope_type": "yarn",
      "rope_theta": 10000.0,
      "factor": 4.0,
      "original_max_position_embeddings": 512,
      "attention_factor": 1.125,
    },
  )
  ir, _ = mla_graph(model, "prefill")
  scales = [
    n
    for n in ir.nodes
    if n.namespace == "model/rotary_emb" and n.op == "aten.mul.Tensor" and n.attrs
  ]
  assert len(scales) == (1 if family == "deepseek_v2" else 2)
  for scaled in scales:
    assert scaled.attrs["arg_1"] == "1.125"
    reject_mla_attr(model, ir, scaled, "arg_1", "1.0")


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3", "mistral"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_dense_score_scale(family, mode):
  import torch
  from attention_numerics import config
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import verify

  cfg = config(family)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  ir = extract_graph(
    cfg, seq_len=4, mode=mode, batch_size=2, cache_len=3, fold_layers=False, enrich=False
  )
  assert verify.attention_geometry(model, ir) == "gqa"
  _, last = (n for n in ir.nodes if n.op == "aten.scaled_dot_product_attention.default")
  attn = model.model.layers[1].self_attn
  original = attn.scaling
  assert original == (12 if family == "qwen2" else 16) ** -0.5
  attn.scaling *= 2
  last.attrs["scale"] = str(attn.scaling)
  with pytest.raises(ValueError, match="layer 1: wrong SDPA scale"):
    verify.attention_geometry(model, ir)
  attn.scaling = original
  last.attrs["scale"] = str(original)
  assert verify.attention_geometry(model, ir) == "gqa"


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3", "mistral"])
def test_rotary_decode_position_boundary(family):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.schema import GraphIR

  cfg = AutoConfig.for_model(
    family,
    hidden_size=64,
    head_dim=16,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", batch_size=2, cache_len=9, enrich=False)
  # Mutate only the public descriptor, independently of the placeholder.
  ir = GraphIR.model_validate_json(graph.model_dump_json())
  check_decode_positions(model, ir, "qkv_rope")
  assert verify.attention_geometry(model, ir) == "gqa"


def check_decode_positions(model, ir, path):
  from llm_dag_tracer import verify

  original = ir.model_dump_json()
  assert check_paths(ir)[path] == "match"
  i = next(i for i, t in enumerate(ir.inputs) if t.name == "position_ids")
  pos = ir.inputs.pop(i)
  assert check_paths(ir)[path] == "unsupported"
  with pytest.raises(ValueError):
    verify.attention_geometry(model, ir)
  ir.inputs.insert(i, pos)
  for change in ({"shape": [1, 1]}, {"dtype": "float32"}, {"role": "constant"}):
    ir.inputs[i] = pos.model_copy(update=change)
    assert check_paths(ir)[path] == "mismatch"
    with pytest.raises(ValueError):
      verify.attention_geometry(model, ir)
  ir.inputs[i] = pos
  ir.inputs.append(pos.model_copy())
  assert check_paths(ir)[path] == "mismatch"
  ir.inputs.pop()
  ir.inputs[0], ir.inputs[i] = ir.inputs[i], ir.inputs[0]
  assert check_paths(ir)[path] == "mismatch"
  with pytest.raises(ValueError):
    verify.attention_geometry(model, ir)
  ir.inputs[0], ir.inputs[i] = ir.inputs[i], ir.inputs[0]
  assert ir.model_dump_json() == original
  assert check_paths(ir)[path] == "match"


def test_mla_decode_position_boundary(mla_axes):
  from llm_dag_tracer import verify

  ir, _ = mla_graph(mla_axes, "decode")
  path = "mla_latent_rope"
  check_decode_positions(mla_axes, ir, path)
  original = ir.model_dump_json()
  params = ir.model.rope_scaling
  for gain in (False, 0.0, -1.0, float("nan"), float("inf"), 1.125):
    ir.model.rope_scaling = {
      "rope_type": "yarn",
      "original_max_position_embeddings": 512,
      "factor": 4.0,
      "attention_factor": gain,
    }
    assert check_paths(ir)[path] == "mismatch"
  ir.model.rope_scaling = {"rope_type": "unknown"}
  assert check_paths(ir)[path] == "unsupported"
  ir.model.rope_scaling = params
  assert ir.model_dump_json() == original
  assert check_paths(ir)[path] == "match"
  assert verify.attention_geometry(mla_axes, ir) == "mla"


def check_mla_grid(model, ir, product):
  path = "mla_latent_rope"
  cast, freq = parent(ir, product), parent(ir, product, 1)
  reject_mla_attr(model, ir, freq, "arg_1", "cpu")
  reject_mla_attr(model, ir, freq, "arg_2", "float16")
  reject_mla_attr(model, ir, parent(ir, cast), "arg_1", "1")
  pos = parent(ir, parent(ir, cast))
  if ir.trace.mode == "decode":
    reject_rewire(
      ir, path, parent(ir, cast), 0, next(n for n in ir.nodes if n.label == "input_ids")
    )
  else:
    reject_mla_attr(model, ir, parent(ir, pos), "arg_1", "1")
  idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == product.id and e.dst_port == 1)
  edge = ir.edges.pop(idx)
  assert check_paths(ir)[path] == "unsupported"
  ir.edges.insert(idx, edge)
  assert check_paths(ir)[path] == "match"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_mla_query_axes(mla_axes, mode):
  ir, (first, second) = mla_graph(mla_axes, mode)
  split = parent(ir, parent(ir, second))
  swap = parent(ir, split)
  view = parent(ir, swap)
  if mode == "prefill":
    assert swap.inputs[0].shape == swap.outputs[0].shape
  reject_mla_attr(mla_axes, ir, swap, "arg_2", "1")
  reject_mla_attr(mla_axes, ir, view, "arg_1", "[2, -1, 4, 14]")
  reject_mla_attr(mla_axes, ir, split, "arg_2", "1")
  previous = parent(ir, parent(ir, parent(ir, parent(ir, first))))
  reject_rewire(ir, "mla_latent_rope", view, 0, parent(ir, previous))
  edge = next(e for e in ir.edges if e.dst_node == swap.id)
  ir.edges.remove(edge)
  assert check_paths(ir)["mla_latent_rope"] == "unsupported"
  ir.edges.append(edge)
  assert check_paths(ir)["mla_latent_rope"] == "match"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_mla_kv_axes_and_writes(mla_axes, mode):
  ir, (_, attn) = mla_graph(mla_axes, mode)
  key, split = parent(ir, attn, 1), parent(ir, attn, 2)
  swap = parent(ir, split)
  assert swap.inputs[0].shape == swap.outputs[0].shape
  plain, rope = [
    n for n in ir.nodes if n.op == "aten.copy_.default" and parent(ir, parent(ir, n)) is key
  ]
  expand = parent(ir, rope, 1)
  for node, field, wrong in (
    (swap, "arg_2", "1"),
    (parent(ir, swap), "arg_1", "[2, -1, 4, 16]"),
    (split, "arg_1", "[10, 6]"),
    (split, "arg_2", "1"),
    (key, "arg_1", "[2, 4, 4, 13]"),
    (parent(ir, plain), "arg_3", "5"),
    (parent(ir, rope), "arg_3", "13"),
    (parent(ir, rope), "arg_4", "2"),
    (expand, "arg_1", "[-1, 1, -1, -1]"),
    (plain, "arg_2", "True"),
  ):
    reject_mla_attr(mla_axes, ir, node, field, wrong)
  edge = next(e for e in ir.edges if e.dst_node == swap.id)
  ir.edges.remove(edge)
  assert check_paths(ir)["mla_latent_rope"] == "unsupported"
  ir.edges.append(edge)
  assert check_paths(ir)["mla_latent_rope"] == "match"


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
def test_mla_retains_live_compressed_updates(family):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import verify

  # Equal widths let both role and layer swaps survive shape-only validation.
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_hidden_layers=2,
    first_k_dense_replace=2,
    intermediate_size=64,
    vocab_size=64,
    kv_lora_rank=8,
    q_lora_rank=8,
    qk_rope_head_dim=8,
    qk_nope_head_dim=8,
    v_head_dim=8,
    index_head_dim=16,
    index_n_heads=2,
    index_topk=3,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = extract_graph(
    cfg, mode="decode", batch_size=2, cache_len=5, fold_layers=False, enrich=False
  )
  ir = type(graph).model_validate_json(graph.model_dump_json())
  assert verify.attention_geometry(model, ir) == "mla"
  key = "mla_latent_rope"
  io = {n.label: n for n in ir.nodes if n.kind in ("input", "output")}
  for role, other in (("kv_latent", "k_rope"), ("k_rope", "kv_latent")):
    output = io[f"present_{role}_0"]
    update = parent(ir, output)
    for wrong in (f"present_{other}_0", f"present_{role}_1"):
      rewire(ir, output, 0, parent(ir, io[wrong]))
      assert check_paths(ir)[key] == "mismatch"
      with pytest.raises(ValueError, match=key):
        verify.attention_geometry(model, ir)
      rewire(ir, output, 0, update)
    update.attrs["arg_1"] = "1"
    assert check_paths(ir)[key] == "mismatch"
    update.attrs["arg_1"] = "-2"
    for name in (f"past_{role}_0", output.label):
      spec = next(t for t in ir.inputs + ir.outputs if t.name == name)
      for axis in (0, 2):
        spec.shape[axis] += 1
        assert check_paths(ir)[key] == "mismatch"
        spec.shape[axis] -= 1
      spec.dtype = "float16"
      assert check_paths(ir)[key] == "mismatch"
      spec.dtype = "float32"
    edge = next(e for e in ir.edges if e.dst_node == output.id)
    ir.edges.remove(edge)
    assert check_paths(ir)[key] == "unsupported"
    ir.edges.append(edge)
  assert verify.attention_geometry(model, ir) == "mla"


@pytest.mark.parametrize("normalize", [False, True])
def test_expert_ports_and_aggregation(normalize):
  from transformers import Qwen3MoeConfig

  cfg = Qwen3MoeConfig(
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_experts=4,
    num_experts_per_tok=2,
    norm_topk_prob=normalize,
    moe_intermediate_size=48,
    vocab_size=256,
  )
  ir = extract_graph(cfg, seq_len=8, fold_layers=False, enrich=False)
  assert check_paths(ir)["expert_routing"] == "match"
  partial = ir.model_copy(deep=True)
  find(partial, "1.mlp.gate.weight").inputs[1].weight_id = None
  assert check_paths(partial)["expert_routing"] == "unsupported"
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


@pytest.mark.parametrize(
  "family",
  [
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "dots1",
    "qwen2_moe",
    "qwen3_moe",
    "mixtral",
    "olmoe",
    "qwen3_next",
  ],
)
@pytest.mark.parametrize("normalize", [False, True])
def test_router_policy_matches_official_cpu_block(family, normalize):
  import torch
  from transformers import AutoConfig, AutoModel

  grouped = family.startswith("deepseek") or family == "dots1"
  sigmoid = grouped and family != "deepseek_v2"
  options: dict = {"num_experts": 8, "shared_expert_intermediate_size": 16}
  if family == "mixtral":
    options = {"num_local_experts": 8}
  elif family == "olmoe":
    options = {"num_experts": 8}
  elif family == "qwen3_next":
    options.update(head_dim=8, layer_types=["full_attention"])
  if grouped:
    options = {
      "first_k_dense_replace": 0,
      "n_routed_experts": 8,
      "n_shared_experts": 1,
      "n_group": 2,
      "topk_group": 1,
      "routed_scaling_factor": 1.5,
    }
    if family.startswith("deepseek"):
      options.update(
        kv_lora_rank=8, q_lora_rank=16, qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8
      )
    if not sigmoid:
      options["topk_method"] = "group_limited_greedy"
    if family == "deepseek_v32":
      options.update(index_topk=3, index_n_heads=2, index_head_dim=8)
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_hidden_layers=1,
    intermediate_size=64,
    vocab_size=64,
    moe_intermediate_size=16,
    num_experts_per_tok=2,
    norm_topk_prob=normalize,
    **options,
  )
  block = AutoModel.from_config(cfg, experts_implementation="eager").eval().layers[0].mlp
  with torch.no_grad():
    block.gate.weight.copy_(torch.eye(8, 32))
    for corrected in (False, True) if sigmoid else (False,):
      if corrected:
        block.gate.e_score_correction_bias[1] = 0.8
      # Group 0 wins by maximum, group 1 by the sum of its two best scores.
      logits = torch.tensor([5.0, -1.0, -4.0, -5.0, 3.0, 2.0, -3.0, -6.0])
      x = torch.nn.functional.pad(logits, (0, 24))[None, None]
      _, weights, indices = block.gate(x)
      selected = [0, 4] if not grouped else [4, 5] if sigmoid and not corrected else [0, 1]
      assert sorted(indices[0].tolist()) == selected
      scores = logits.sigmoid() if sigmoid else logits.softmax(0)
      expected = scores[indices[0]]
      if family == "mixtral" or (normalize and family != "deepseek_v2"):
        expected /= expected.sum()
      expected *= 1.5 if grouped else 1
      torch.testing.assert_close(weights[0], expected)
      out = torch.zeros_like(x)
      for i, w in zip(indices[0], expected, strict=True):
        gate, up = (x @ block.experts.gate_up_proj[i].T).chunk(2, dim=-1)
        out += w * ((torch.nn.functional.silu(gate) * up) @ block.experts.down_proj[i].T)
      if grouped:
        out += block.shared_experts(x)
      elif family in ("qwen2_moe", "qwen3_next"):
        out += block.shared_expert_gate(x).sigmoid() * block.shared_expert(x)
      torch.testing.assert_close(block(x), out)

  graph = extract_graph(cfg, seq_len=4, enrich=False)

  def status():
    return check_paths(graph, router_config=cfg)["expert_routing"]

  assert status() == "match"
  if family not in ("qwen3_moe", "mixtral", "olmoe"):
    assert check_paths(graph)["shared_expert_aggregation"] == "match"
  key = (
    "shared_expert_aggregation"
    if grouped or family in ("qwen2_moe", "qwen3_next")
    else "expert_routing"
  )
  residual = next(
    n
    for n in reversed(graph.nodes)
    if n.namespace == "model/layers.0" and n.op == "aten.add.Tensor"
  )
  residual.attrs["alpha"] = "0"
  assert check_paths(graph, router_config=cfg)[key] == "mismatch"
  residual.attrs.clear()
  edge = next(e for e in graph.edges if e.dst_node == residual.id and e.dst_port == 0)
  graph.edges.remove(edge)
  assert check_paths(graph, router_config=cfg)[key] != "match"
  graph.edges.append(edge)
  for node in graph.nodes:
    if node.namespace.endswith("mlp/experts") and node.op == "aten.to.dtype":
      old = node.attrs.copy()
      node.attrs["arg_1"] = "float64"
      assert check_paths(graph, router_config=cfg)[key] == "mismatch"
      node.attrs = old
  if grouped:
    split = next(
      n for n in graph.nodes if n.namespace.endswith("mlp/experts") and n.op == "aten.chunk.default"
    )
    gate = next(
      n
      for n in graph.nodes
      if n.op == "aten.silu.default" and n.inputs[0].source_node_id == split.id
    )
    rewire(graph, gate, 0, split, 1)
    assert status() == "mismatch"
    rewire(graph, gate, 0, split, 0)
    projection = next(
      n for n in graph.nodes if n.namespace.endswith("mlp/gate") and n.op == "aten.linear.default"
    )
    source = parent(graph, projection)
    source.attrs["arg_1"] = "float16"
    assert status() == "mismatch"
    source.attrs["arg_1"] = "float32"
    shared = find(graph, "shared_experts.gate_proj.weight")
    saved = parent(graph, shared)
    rewire(graph, shared, 0, parent(graph, residual))
    assert check_paths(graph, router_config=cfg)[key] != "match"
    rewire(graph, shared, 0, saved)
  assert check_paths(graph, router_config=cfg)[key] == "match"
  if sigmoid:
    correction = find(graph, "gate.e_score_correction_bias")
    correction.attrs["alpha"] = "0"
    assert status() == "mismatch"
    correction.attrs.clear()
    bias = correction.inputs[1]
    saved = bias.weight_id
    bias.weight_id = None
    assert status() != "match"
    bias.weight_id = saved
    for node in graph.nodes:
      if node.namespace.endswith("mlp/gate") and node.op in (
        "aten.gather.default",
        "aten.expand.default",
        "aten.unsqueeze.default",
      ):
        original = node.attrs.copy()
        node.attrs["arg_1"] = "0"
        assert status() == "mismatch", node.id
        node.attrs = original
    assert status() == "match"
  if family in ("mixtral", "olmoe") or grouped:
    cfg.num_experts_per_tok = 1
    assert status() == "mismatch"
    cfg.num_experts_per_tok = 2
    for node in graph.nodes:
      if (
        not grouped
        and node.namespace.endswith("mlp/gate")
        and node.op in ("aten.to.dtype", "aten.softmax.int")
      ):
        original = node.attrs.copy()
        node.attrs["arg_1" if node.op == "aten.to.dtype" else "arg_2"] = "float16"
        assert status() == "mismatch"
        node.attrs = original
      if node.namespace.endswith("mlp/experts") and node.op == "aten.sum.dim_IntList":
        node.attrs["arg_1"] = "[0]"
        assert status() == "mismatch"
        node.attrs["arg_1"] = "[1]"
    for node in graph.nodes:
      if "/mlp/experts" not in node.namespace:
        continue
      if node.op in (
        "aten.unsqueeze.default",
        "aten.squeeze.dim",
        "aten.chunk.default",
        "aten.repeat_interleave.self_int",
      ):
        original = node.attrs.copy()
        node.attrs["arg_1"] = "0"
        assert status() == "mismatch", node.id
        node.attrs = original
      if node.op == "aten.bmm.default":
        node.op = "aten.add.Tensor"
        assert status() == "mismatch", node.id
        node.op = "aten.bmm.default"
  if family == "dots1":
    cast = find(graph, "gate.weight")
    cast.attrs["arg_1"] = "float16"
    assert status() == "mismatch"
    cast.attrs["arg_1"] = "float32"
  if grouped:
    cfg.topk_group = 2
    assert status() == "mismatch"
    cfg.topk_group = 1
    cfg.routed_scaling_factor = 1.0
    assert status() == "mismatch"
    cfg.routed_scaling_factor = 1.5
  if family != "deepseek_v2":
    cfg.norm_topk_prob = not normalize
    assert status() == ("match" if family == "mixtral" else "mismatch")
    cfg.norm_topk_prob = normalize
  assert status() == "match"
  for node in graph.nodes:
    if not node.namespace.endswith("mlp/gate"):
      continue
    for op, key, bad in (
      ("aten.topk.default", "arg_3", "False"),
      ("aten.sum.dim_IntList", "arg_1", "[0]"),
      ("aten.scatter_.value", "arg_3", "0"),
      ("aten.softmax.int", "arg_1", "0"),
    ):
      if node.op == op:
        original = node.attrs.copy()
        node.attrs[key] = bad
        assert status() == "mismatch", node.op
        node.attrs = original
  score = next(
    n
    for n in graph.nodes
    if n.namespace.endswith("mlp/gate") and n.op in ("aten.softmax.int", "aten.sigmoid.default")
  )
  score.op = "aten.sigmoid.default" if not sigmoid else "aten.softmax.int"
  assert status() == "mismatch"


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_lfm2_router_selects_before_normalizing(bias, normalize):
  import torch
  from transformers import AutoConfig, AutoModel

  cfg = AutoConfig.for_model(
    "lfm2_moe",
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    num_hidden_layers=2,
    layer_types=["conv", "full_attention"],
    num_dense_layers=0,
    intermediate_size=64,
    vocab_size=64,
    moe_intermediate_size=16,
    num_experts=4,
    num_experts_per_tok=2,
    norm_topk_prob=normalize,
    use_expert_bias=bias,
    routed_scaling_factor=1.5,
  )
  block = AutoModel.from_config(cfg, experts_implementation="eager").eval().layers[0].feed_forward
  with torch.no_grad():
    block.gate.weight.copy_(torch.eye(4, 32))
    if bias:
      block.expert_bias[1] = 0.8
    logits = torch.tensor([3.0, -1.0, 2.0, -3.0])
    x = torch.nn.functional.pad(logits, (0, 28))[None]
    _, weights, indices = block.gate(x, block.expert_bias if bias else None)
    assert indices[0].tolist() == ([1, 0] if bias else [0, 2])
    expected = logits.sigmoid()[indices[0]]
    if normalize:
      expected /= expected.sum() + 1e-6
    torch.testing.assert_close(weights[0], expected * 1.5)
    out = torch.zeros_like(x)
    for i, w in zip(indices[0], expected * 1.5, strict=True):
      gate, up = (x @ block.experts.gate_up_proj[i].T).chunk(2, dim=-1)
      out += w * ((torch.nn.functional.silu(gate) * up) @ block.experts.down_proj[i].T)
    torch.testing.assert_close(block(x[None])[0], out)

  graph = extract_graph(cfg, seq_len=4, enrich=False)

  def status():
    return check_paths(graph, router_config=cfg)["expert_routing"]

  assert status() == "match"
  cfg.use_expert_bias = not bias
  assert status() != "match"
  cfg.use_expert_bias = bias
  residual = next(
    n
    for n in reversed(graph.nodes)
    if n.namespace == "model/layers.0" and n.op == "aten.add.Tensor"
  )
  residual.attrs["alpha"] = "0"
  assert status() == "mismatch"
  residual.attrs.clear()
  for node in graph.nodes:
    if node.namespace.endswith("feed_forward/gate"):
      if node.op == "aten.gather.default":
        saved = parent(graph, node)
        corrected = parent(graph, parent(graph, node, 1))
        rewire(graph, node, 0, corrected)
        assert status() == "mismatch"
        rewire(graph, node, 0, saved)
      if node.op in ("aten.add.Tensor", "aten.topk.default", "aten.mul.Tensor"):
        original = node.attrs.copy()
        node.attrs["arg_1" if original else "alpha"] = "0"
        assert status() == "mismatch"
        node.attrs = original
    if node.namespace.endswith("feed_forward/experts") and node.op == "aten.chunk.default":
      node.attrs["arg_2"] = "0"
      assert status() == "mismatch"
      node.attrs["arg_2"] = "-1"
  assert status() == "match"


def check_shared_projections(graph, config):
  def status():
    return check_paths(graph, router_config=config)["shared_expert_aggregation"]

  weights = {w.id for w in graph.weights if ".shared_expert" in w.fqn or ".shared_mlp." in w.fqn}
  nodes = [n for n in graph.nodes if any(t.weight_id in weights for t in n.inputs)]
  assert nodes and status() == "match"
  for node in nodes:
    (edge,) = (e for e in graph.edges if e.dst_node == node.id)
    assert edge.dst_port == 0 and len(node.inputs) == 2
    node.inputs.reverse()
    edge.dst_port = 1
    assert status() == "mismatch"
    node.inputs.reverse()
    edge.dst_port = 0
    graph.edges.remove(edge)
    assert status() != "match"
    graph.edges.append(edge)
    op = node.op
    node.op = "aten.matmul.default"
    assert status() == "mismatch"
    node.op = op
    namespace = node.namespace
    node.namespace = "model/layers.99/mlp/shared_expert"
    assert status() == "mismatch"
    node.namespace = namespace
    assert status() == "match"


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "qwen3_next", "qwen2_moe"])
@pytest.mark.parametrize("fold,granularity", [(True, "aten"), (False, "module")])
def test_shared_expert_aggregation_and_routing_weights(family, fold, granularity):
  from transformers import AutoConfig

  cfg = AutoConfig.for_model(
    family,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2 if fold else 1,
    num_attention_heads=4,
    num_key_value_heads=4,
    **({"head_dim": 16} if family == "qwen3_next" else {}),
    first_k_dense_replace=0,
    kv_lora_rank=16,
    q_lora_rank=32,
    qk_rope_head_dim=8,
    qk_nope_head_dim=16,
    v_head_dim=16,
    vocab_size=256,
    num_experts=8,
    n_routed_experts=8,
    n_shared_experts=2,
    num_experts_per_tok=2,
    n_group=2,
    topk_group=1,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=64,
    layer_types=["full_attention"] * (2 if fold else 1),
  )
  ir = extract_graph(cfg, seq_len=8, fold_layers=fold, granularity=granularity, enrich=False)

  def status():
    return check_paths(ir)["shared_expert_aggregation"]

  assert status() == "match"
  check_shared_projections(ir, cfg)
  assert_renumbering_preserves_paths(ir)
  merge = next(
    n
    for n in ir.nodes
    if n.op == "aten.add.Tensor"
    and n.namespace.endswith("/mlp")
    and len(n.outputs[0].shape) >= 2
    and n.outputs[0].shape[-1] == 64
  )
  shared = parent(ir, merge, 1)
  rewire(ir, merge, 1, parent(ir, merge))
  assert status() == "mismatch"
  assert check_paths(ir)["expert_routing"] == "match"
  rewire(ir, merge, 1, shared)
  if family == "deepseek_v3":
    gather = next(n for n in ir.nodes if n.op == "aten.gather.default")
    clean = parent(ir, gather)
    biased = parent(ir, parent(ir, gather, 1))
    rewire(ir, gather, 0, biased)
    assert status() == check_paths(ir)["expert_routing"] == "mismatch"
    rewire(ir, gather, 0, clean)
  elif family in ("qwen3_next", "qwen2_moe"):
    gate = find(ir, "shared_expert_gate.weight")
    sigmoid = parent(ir, shared)
    rewire(ir, shared, 0, gate)
    assert status() == "mismatch"
    rewire(ir, shared, 0, sigmoid)
    merge.attrs["alpha"] = "0"
    assert status() == "mismatch"
    merge.attrs.clear()
    for branch in (
      gate,
      find(ir, "shared_expert.up_proj.weight"),
      find(ir, "shared_expert.gate_proj.weight"),
    ):
      reject_rewire(ir, "shared_expert_aggregation", branch, 0, parent(ir, merge))
  assert status() == "match"
  residual = next(
    n for n in reversed(ir.nodes) if n.op == "aten.add.Tensor" and n.namespace.endswith("/layers.0")
  )
  if family in ("qwen3_next", "qwen2_moe"):
    logits = next(n for n in ir.nodes if n.kind == "output" and n.label == "logits")
    logits.label = "missing"
    assert status() == "unsupported"
    logits.label = "logits"
    residual.attrs["alpha"] = "-1"
    assert status() == "mismatch"
    residual.attrs.clear()
    reject_rewire(ir, "shared_expert_aggregation", residual, 0, parent(ir, residual, 1))
  rewire(ir, residual, 1, parent(ir, residual))
  assert status() == "mismatch"
  find(ir, "experts.down_proj").op = "custom.opaque"
  assert status() == "unsupported"


@pytest.mark.parametrize("hybrid", [False, True])
def test_granite_selects_logits_before_softmax(hybrid):
  import torch
  from generative_cohort import expert_activity
  from transformers import AutoConfig, AutoModelForCausalLM

  family = "granitemoehybrid" if hybrid else "granitemoe"
  options = (
    {"layer_types": ["mamba", "attention"], "mamba_n_heads": 4, "shared_intermediate_size": 24}
    if hybrid
    else {}
  )
  cfg = AutoConfig.for_model(
    family,
    num_hidden_layers=2,
    hidden_size=64,
    intermediate_size=48,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    num_local_experts=4,
    num_experts_per_tok=2,
    residual_multiplier=0.22,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  gate = model.model.layers[0].block_sparse_moe.router
  x = torch.nn.functional.pad(torch.tensor([[3.0, 1.0, 4.0, -2.0]]), (0, 60))
  _, weights, ids = torch.func.functional_call(gate, {"weight": torch.eye(4, 64)}, (x,))
  assert ids.tolist() == [[2, 0]]
  torch.testing.assert_close(weights, torch.tensor([[4.0, 3.0]]).softmax(-1))
  graph = extract_graph(cfg, seq_len=5, fold_layers=False, enrich=False)

  def check():
    return check_paths(graph, router_config=cfg)

  assert check()["expert_routing"] == "match"
  activity = expert_activity(model, graph)
  residual = next(
    n
    for n in reversed(graph.nodes)
    if n.namespace == "model/layers.1" and n.op == "aten.add.Tensor"
  )
  key = "shared_expert_aggregation" if hybrid else "expert_routing"
  if hybrid:
    check_shared_projections(graph, cfg)
  residual.attrs["alpha"] = "0"
  assert check()[key] == "mismatch"
  residual.attrs.clear()
  scale = parent(graph, residual, 1)
  scale.attrs["arg_1"] = "1.0"
  assert check()[key] == "mismatch"
  scale.attrs["arg_1"] = "0.22"
  for row in activity["layers"]:
    assert row["moe_shared"] == (3 * 24 * 64 if hybrid else 0)
    assert row["moe_routed"] == 4 * 3 * 48 * 64
    assert row["selected"] == 2
  for node in graph.nodes:
    if node.namespace.endswith("/router") and node.op in (
      "aten.topk.default",
      "aten.softmax.int",
      "aten.to.dtype",
    ):
      old = node.attrs["arg_1"]
      node.attrs["arg_1"] = "0"
      assert check()["expert_routing"] == "mismatch"
      node.attrs["arg_1"] = old
  if hybrid:
    assert check()["shared_expert_aggregation"] == "match"
    shared = find(graph, "1.shared_mlp.output_linear.weight")
    merge = next(n for n in graph.nodes if any(t.source_node_id == shared.id for t in n.inputs))
    merge.attrs["alpha"] = "0"
    assert check()["shared_expert_aggregation"] == "mismatch"
    merge.attrs.clear()
    for node in graph.nodes:
      if node.namespace.endswith("/shared_mlp") and node.op == "aten.chunk.default":
        node.attrs["arg_2"] = "0"
        assert check()["shared_expert_aggregation"] == "mismatch"
        node.attrs["arg_2"] = "-1"
    assert check()["shared_expert_aggregation"] == "match"
  assert check()["expert_routing"] == "match"


def test_cross_attention():
  from transformers import WhisperConfig

  cfg = WhisperConfig(
    encoder_layers=2,
    decoder_layers=2,
    d_model=64,
    encoder_attention_heads=4,
    decoder_attention_heads=4,
    encoder_ffn_dim=128,
    decoder_ffn_dim=128,
    max_source_positions=8,
    vocab_size=256,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=1,
  )
  ir = extract_graph(cfg, component="decoder", seq_len=8, enrich=False)
  assert check_paths(ir)["cross_attention"] == "match"
  assert_renumbering_preserves_paths(ir)
  q, k = [find(ir, "encoder_attn." + r + "_proj.weight") for r in "qk"]
  rewire(ir, k, 0, parent(ir, q))
  assert check_paths(ir)["cross_attention"] == "mismatch"


@pytest.mark.parametrize("family", ["bart", "whisper", "marian"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("folded", [True, False])
def test_learned_decoder_positions(family, mode, folded):
  import torch
  from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    WhisperConfig,
    WhisperForConditionalGeneration,
  )

  from llm_dag_tracer.meta_loader import prepare_meta_model

  limit = "max_target_positions" if family == "whisper" else "max_position_embeddings"
  cfg = AutoConfig.for_model(
    family,
    encoder_layers=1,
    decoder_layers=2,
    d_model=32,
    encoder_attention_heads=2,
    decoder_attention_heads=4,
    encoder_ffn_dim=48,
    decoder_ffn_dim=64,
    vocab_size=128,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=1,
    **{limit: 8},
  )
  model = (
    WhisperForConditionalGeneration(cfg)
    if isinstance(cfg, WhisperConfig)
    else AutoModelForSeq2SeqLM.from_config(cfg)
  ).eval()
  memory = torch.zeros(2, 4, 32)
  ids = torch.ones(2, 9, dtype=torch.long)

  def cpu(end):
    if mode == "decode":
      past = model(encoder_outputs=(memory,), decoder_input_ids=ids[:, : end - 1], use_cache=True)
      return model(
        encoder_outputs=(memory,),
        decoder_input_ids=ids[:, end - 1 : end],
        cache=past.cache,
        use_cache=True,
      )
    return model(encoder_outputs=(memory,), decoder_input_ids=ids[:, :end], use_cache=False)

  def meta(end):
    return prepare_meta_model(
      cfg,
      component="decoder",
      mode=mode,
      batch_size=2,
      fold_layers=folded,
      seq_len=end if mode == "prefill" else 4,
      cache_len=end - 1 if mode == "decode" else 128,
    )

  assert cpu(8).logits.shape == (2, 1 if mode == "decode" else 8, 128)
  assert meta(8).example_inputs[0].shape == (2, 1 if mode == "decode" else 8)
  with pytest.raises(IndexError):
    cpu(9)
  with pytest.raises(ValueError, match=limit):
    meta(9)


def t5_graph(
  family,
  component,
  mode: TraceMode = "prefill",
  *,
  folded=False,
  dtype="float32",
  length=2,
  granularity: Granularity = "module",
  **options,
):
  from transformers import AutoConfig

  cfg = AutoConfig.for_model(
    family,
    d_model=32,
    d_kv=8,
    num_heads=2,
    num_layers=3,
    num_decoder_layers=3,
    d_ff=64,
    vocab_size=128,
    decoder_start_token_id=0,
    **options,
  )
  return extract_graph(
    cfg,
    component=component,
    mode=mode,
    batch_size=2,
    seq_len=length,
    cache_len=3,
    fold_layers=folded,
    dtype=dtype,
    granularity=granularity,
    enrich=False,
  )


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
@pytest.mark.parametrize("component", ["text_encoder", "decoder"])
@pytest.mark.parametrize("folded", [True, False])
def test_t5_self_attention(family, component, folded):
  decoder = component == "decoder"
  path = "decoder_self_attention" if decoder else "encoder_self_attention"
  ir = t5_graph(
    family,
    component,
    folded=folded,
    dtype="bfloat16" if folded else "float32",
    granularity="module" if folded else "aten",
  )
  if not decoder and family == "longt5":
    assert check_paths(ir)[path] == "unsupported"
    return
  assert check_paths(ir)[path] == "match"
  softmax = [
    n for n in ir.nodes if n.op == "aten.softmax.int" and n.namespace.endswith("/SelfAttention")
  ][-1]
  masked = parent(ir, softmax)
  scores = parent(ir, parent(ir, masked))
  product = parent(ir, scores)
  query = parent(ir, product)
  key = parent(ir, parent(ir, product, 1))
  reject_rewire(ir, path, product, 0, key)
  mask = parent(ir, masked, 1)
  comparison = next(
    n for n in ir.nodes if n.op == ("aten.le.Tensor" if decoder else "aten.ge.Scalar")
  )
  for node, key_name, wrong in (
    (scores, "attrs", {"arg_1": "0.3535533905932738"}),
    (softmax, "attrs", {"arg_1": "2"}),
    (query, "attrs", {"arg_1": "0", "arg_2": "1"}),
    (mask, "attrs", {"arg_2": "0.0"}),
    (comparison, "op", "aten.lt.Tensor" if decoder else "aten.gt.Scalar"),
  ):
    saved = getattr(node, key_name)
    setattr(node, key_name, wrong)
    assert check_paths(ir)[path] == "mismatch"
    setattr(node, key_name, saved)
  edge = next(e for e in ir.edges if e.dst_node == softmax.id)
  ir.edges.remove(edge)
  assert check_paths(ir)[path] != "match"
  ir.edges.append(edge)
  assert check_paths(ir)[path] == "match"


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("folded", [True, False])
def test_t5_decoder_handoffs(family, mode, folded):
  ir = t5_graph(
    family, "decoder", mode, folded=folded, dtype="bfloat16" if folded else "float32", length=4
  )
  self_path, cross_path = "decoder_self_attention", "cross_attention"
  status = check_paths(ir)
  assert status[self_path] == status[cross_path] == "match"
  cross = next(
    n for n in ir.nodes if n.op == "aten.softmax.int" and n.namespace.endswith("/EncDecAttention")
  )
  biased = parent(ir, cross)
  if family != "longt5":
    mask = parent(ir, biased, 1)
    mask.attrs["arg_2"] = "0.0"
    assert check_paths(ir)[cross_path] == "mismatch"
    mask.attrs["arg_2"] = "-3.3895313892515355e+38" if folded else "-3.4028234663852886e+38"
    biased = parent(ir, biased)
  scale = parent(ir, biased)
  scale.attrs["arg_1"] = "0.5"
  assert check_paths(ir)[cross_path] == "mismatch"
  scale.attrs["arg_1"] = "1.0"
  if mode == "prefill":
    key = find(ir, "block.0.layer.1.EncDecAttention.k.weight")
    query = find(ir, "block.0.layer.1.EncDecAttention.q.weight")
    reject_rewire(ir, cross_path, key, 0, parent(ir, query))
  else:

    def slot(name):
      return next(n for n in ir.nodes if n.kind in ("input", "output") and n.label == name)

    present = slot("present_key_0")
    update = parent(ir, present)
    seed = parent(ir, update)
    reject_rewire(ir, self_path, seed, 1, slot("past_value_0"))
    reject_rewire(ir, self_path, present, 0, parent(ir, slot("present_value_0")))
    cross_k = parent(ir, parent(ir, parent(ir, scale), 1))
    reject_rewire(ir, cross_path, cross_k, 1, slot("past_cross_value_0"))
    # The four memory keys have the same axes as the updated history.
    reject_rewire(ir, cross_path, parent(ir, parent(ir, scale), 1), 0, update)
    reject_rewire(ir, self_path, present, 0, cross_k)
    offset = next(
      n
      for n in ir.nodes
      if n.namespace == "decoder" and n.attrs == {"arg_1": "3"} and n.op == "aten.add.Tensor"
    )
    offset.attrs["arg_1"] = "2"
    assert check_paths(ir)[self_path] == "mismatch"
    offset.attrs["arg_1"] = "3"
  assert check_paths(ir) == status


def longt5_encoder(length, folded, mode="local"):
  from transformers import LongT5Config

  options = {"local_radius": 3, "global_block_size": 3, "encoder_attention_type": mode}
  cfg = LongT5Config(
    d_model=32, d_kv=8, num_heads=2, num_layers=3, d_ff=64, vocab_size=128, **options
  )
  graph = t5_graph(
    "longt5",
    "text_encoder",
    length=length,
    folded=folded,
    dtype="bfloat16" if folded else "float32",
    granularity="module" if folded else "aten",
    **options,
  )
  return type(graph).model_validate_json(graph.model_dump_json()), cfg


@pytest.mark.parametrize("length", [3, 4, 5, 9])
@pytest.mark.parametrize("folded", [True, False])
def test_longt5_local_attention(length, folded):
  ir, cfg = longt5_encoder(length, folded)
  original = ir.model_dump_json()
  path = "encoder_self_attention"

  def status():
    return check_paths(ir, t5_config=cfg)[path]

  assert check_paths(ir)[path] == "unsupported"
  assert status() == "match"
  assert_renumbering_preserves_paths(ir, t5_config=cfg)
  cfg.local_radius = 2
  assert status() == "mismatch"
  cfg.local_radius = 3
  # Same-shape substitution in every mask, K and V window.
  windows = [n for n in ir.nodes if n.op == "aten.cat.default"]
  assert len(windows) == 1 + 2 * ir.layer_folding.traced_num_layers
  for window in windows:
    before = parent(ir, window)
    rewire(ir, window, 0, parent(ir, window, 1))
    assert status() == "mismatch"
    rewire(ir, window, 0, before)
  local = [n for n in ir.nodes if n.namespace.endswith("/LocalSelfAttention")]
  (cutoff,) = [n for n in ir.nodes if n.namespace == "encoder" and n.op == "aten.lt.Scalar"]
  (mask,) = [n for n in local if n.op == "aten.where.Scalar"]
  (bucket,) = [n for n in local if n.op == "aten.lt.Scalar"]
  last = [n for n in local if n.op == "aten.softmax.int"][-1]
  score = [n for n in local if n.op == "aten.einsum.default"][-2]
  for node, attr, wrong in (
    (cutoff, "arg_1", "3"),
    (mask, "arg_2", "0.0"),
    (bucket, "arg_1", "7"),
    (last, "arg_1", "-2"),
    (score, "arg_0", "'...qhd,...khd->...hkq'"),
  ):
    saved = node.attrs[attr]
    node.attrs[attr] = wrong
    assert status() == "mismatch"
    node.attrs[attr] = saved
  if length % 4:
    pad = parent(ir, parent(ir, score))
    assert pad.op == "aten.pad.default"
    pad.attrs["arg_3"] = "1.0"
    assert status() == "mismatch"
    pad.attrs["arg_3"] = "0.0"
  idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == last.id)
  edge = ir.edges.pop(idx)
  assert status() == "unsupported"
  ir.edges.insert(idx, edge)
  assert ir.model_dump_json() == original and status() == "match"


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
@pytest.mark.parametrize("component,mode", [("text_encoder", "prefill"), ("decoder", "decode")])
@pytest.mark.parametrize("folded", [False, True])
def test_t5_relative_position_bias(family, component, mode, folded):
  from transformers import AutoConfig

  ir = t5_graph(
    family,
    component,
    mode,
    folded=folded,
    length=17,
    relative_attention_num_buckets=24,
    relative_attention_max_distance=96,
  )
  cfg = AutoConfig.for_model(
    family,
    num_layers=3,
    num_decoder_layers=3,
    num_heads=2,
    d_model=32,
    d_kv=8,
    relative_attention_num_buckets=24,
    relative_attention_max_distance=96,
  )

  def status():
    return check_paths(ir, t5_config=cfg)["relative_position_bias"]

  assert check_paths(ir)["relative_position_bias"] == "unsupported"
  assert status() == "match"
  for key, wrong in (
    ("relative_attention_max_distance", 128),
    ("relative_attention_num_buckets", 32),
  ):
    saved = getattr(cfg, key)
    setattr(cfg, key, wrong)
    assert status() == "mismatch"
    setattr(cfg, key, saved)
  local = [n for n in ir.nodes if n.namespace.endswith(("/SelfAttention", "/LocalSelfAttention"))]
  for op, key, wrong in (
    ("lt.Scalar", "arg_1", "4"),
    ("full_like.default", "arg_1", "42"),
    ("arange.default", "arg_0", "128"),
    ("div.Tensor", "arg_1", "1.0"),
  ):
    node = [n for n in local if n.op == "aten." + op][-1]
    saved = node.attrs[key]
    node.attrs[key] = wrong
    assert status() == "mismatch"
    node.attrs[key] = saved
  if folded:
    group = ir.layer_folding.mappings[-1]
    group.original_layer_indices[-1] = 0
    assert status() == "mismatch"
    group.original_layer_indices[-1] = 2
  if family == "umt5" and not folded:
    softmaxes = [n for n in local if n.op == "aten.softmax.int"]
    first, last = (parent(ir, parent(ir, n)) for n in (softmaxes[0], softmaxes[-1]))
    saved = parent(ir, last, 1)
    rewire(ir, last, 1, parent(ir, first, 1))
    assert status() == "mismatch"
    rewire(ir, last, 1, saved)
  assert status() == "match"


@pytest.mark.parametrize("family", ["t5", "mt5", "umt5", "longt5"])
@pytest.mark.parametrize(
  "component,mode", [("text_encoder", "prefill"), ("decoder", "prefill"), ("decoder", "decode")]
)
@pytest.mark.parametrize("folded", [False, True])
def test_t5_block_path(family, component, mode, folded):
  from transformers import AutoConfig

  ir = t5_graph(family, component, mode, folded=folded, dtype="bfloat16" if folded else "float32")
  cfg = AutoConfig.for_model(
    family,
    d_model=32,
    d_kv=8,
    num_heads=2,
    num_layers=3,
    num_decoder_layers=3,
    d_ff=64,
    vocab_size=128,
  )

  def status():
    return check_paths(ir, t5_config=cfg)["t5_block"]

  assert check_paths(ir)["t5_block"] == "unsupported"
  assert status() == "match"
  shift = next(
    n for n in ir.nodes if n.namespace.endswith("final_layer_norm") and n.op == "aten.add.Tensor"
  )
  shift.attrs["arg_1"] = "0.001"
  assert status() == "mismatch"
  shift.attrs["arg_1"] = "1e-06"
  residual = next(
    n for n in ir.nodes if n.namespace.endswith("block.0/layer.0") and n.op == "aten.add.Tensor"
  )
  skip = parent(ir, residual)
  rewire(ir, residual, 0, parent(ir, residual, 1))
  assert status() == "mismatch"
  rewire(ir, residual, 0, skip)
  if cfg.is_gated_act:
    gate = next(n for n in ir.nodes if n.attrs == {"arg_1": "0.044715"})
    gate.attrs["arg_1"] = "0.04"
    assert status() == "mismatch"
    gate.attrs["arg_1"] = "0.044715"
  else:
    relu = next(n for n in ir.nodes if n.op == "aten.relu.default")
    relu.op = "aten.silu.default"
    assert status() == "mismatch"
    relu.op = "aten.relu.default"
  if component == "decoder" and family != "mt5":
    scale = next(n for n in ir.nodes if n.namespace == "" and n.op == "aten.mul.Tensor")
    scale.attrs["arg_1"] = "1.0"
    assert status() == "mismatch"
    scale.attrs["arg_1"] = str(32**-0.5)
    cfg.scale_decoder_outputs = False
    assert status() == "mismatch"
    cfg.scale_decoder_outputs = True
  if family == "longt5":
    stack = "decoder" if component == "decoder" else "encoder"
    view = next(n for n in ir.nodes if n.namespace == stack and n.op == "aten.view.default")
    saved = view.attrs
    view.attrs = {"arg_1": "[2, -1]"}
    assert status() == "mismatch"
    view.attrs = saved
  assert status() == "match"


@pytest.mark.parametrize("cls", ["T5Model", "T5ForConditionalGeneration"])
def test_t5_block_base_and_unscaled_head(cls):
  from transformers import AutoConfig

  cfg = AutoConfig.for_model(
    "t5",
    d_model=32,
    d_kv=8,
    num_heads=2,
    num_layers=2,
    d_ff=48,
    vocab_size=96,
    tie_word_embeddings=False,
    architectures=[cls],
    feed_forward_proj="gated-silu",
  )
  assert not cfg.scale_decoder_outputs
  ir = extract_graph(cfg, component="decoder", mode="decode", granularity="aten", enrich=False)
  assert check_paths(ir, t5_config=cfg)["t5_block"] == "match"
  cfg.scale_decoder_outputs = True
  assert check_paths(ir, t5_config=cfg)["t5_block"] == ("match" if cls == "T5Model" else "mismatch")


def whisper_decoder(
  mode: TraceMode = "prefill",
  *,
  tokens=4,
  memory=4,
  folded=False,
  dtype="float32",
  granularity: Granularity = "module",
):
  from transformers import WhisperConfig

  cfg = WhisperConfig(
    encoder_layers=2,
    decoder_layers=2,
    d_model=32,
    encoder_attention_heads=2,
    decoder_attention_heads=4,
    encoder_ffn_dim=64,
    decoder_ffn_dim=64,
    max_source_positions=memory,
    vocab_size=128,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=1,
    dropout=0.1,
  )
  graph = extract_graph(
    cfg,
    component="decoder",
    batch_size=2,
    seq_len=tokens,
    cache_len=4,
    mode=mode,
    dtype=dtype,
    fold_layers=folded,
    granularity=granularity,
    enrich=False,
  )
  return type(graph).model_validate_json(graph.model_dump_json())


@pytest.mark.parametrize(
  "tokens,memory,folded,granularity",
  [(4, 4, False, "module"), (3, 5, True, "aten"), (1, 1, True, "module")],
)
def test_whisper_cross_attention_layout(tokens, memory, folded, granularity):
  graph = whisper_decoder(tokens=tokens, memory=memory, folded=folded, granularity=granularity)
  original = graph.model_dump_json()
  path = "cross_attention"
  assert check_paths(graph)[path] == "match"
  assert_renumbering_preserves_paths(graph)
  for i in range(1 if folded else 2):
    prefix = f"layers.{i}.encoder_attn"
    local = [n for n in graph.nodes if n.namespace.endswith(f"layers.{i}/encoder_attn")]
    swaps = [n for n in local if n.op == "aten.transpose.int"]
    assert len(swaps) == 4
    (scale,) = [n for n in local if n.op == "aten.mul.Tensor"]
    (call,) = [n for n in local if n.op == "aten.scaled_dot_product_attention.default"]
    views = [n for n in local if n.op == "aten.view.default"]
    assert len(views) == 3
    residual = parent(graph, find(graph, f"layers.{i}.final_layer_norm.weight"))
    for node, key, value in [
      *((n, "arg_2", "1") for n in swaps),
      *((n, "arg_1", "[2, -1, 8, 4]") for n in views),
      (scale, "arg_1", "0.0"),
      (call, "scale", "0.0"),
      (residual, "alpha", "0"),
      (parent(graph, residual, 1), "arg_2", "True"),
    ]:
      old = node.attrs.copy()
      node.attrs[key] = value
      assert check_paths(graph)[path] == "mismatch", node.id
      node.attrs = old
    q = find(graph, prefix + ".q_proj.weight")
    reject_rewire(graph, path, q, 0, parent(graph, parent(graph, q)))
    reject_rewire(graph, path, call, 1, parent(graph, call, 2))
    reject_rewire(graph, path, residual, 1, parent(graph, residual))
    if tokens == memory:
      reject_rewire(graph, path, find(graph, prefix + ".v_proj.weight"), 0, parent(graph, q))
    op = call.op
    call.op = "opaque"
    assert check_paths(graph)[path] == "unsupported"
    call.op = op
  memory_port = graph.inputs.pop(1)
  assert check_paths(graph)[path] == "unsupported"
  graph.inputs.insert(1, memory_port)
  assert graph.model_dump_json() == original
  assert check_paths(graph)[path] == "match"


@pytest.mark.parametrize(
  "folded,memory,granularity,dtype", [(True, 5, "aten", "float16"), (False, 4, "module", "float32")]
)
def test_whisper_cross_attention_decode(folded, memory, granularity, dtype):
  graph = whisper_decoder(
    "decode", memory=memory, folded=folded, granularity=granularity, dtype=dtype
  )
  path = "cross_attention"
  original = graph.model_dump_json()
  assert check_paths(graph)[path] == "match"
  assert_renumbering_preserves_paths(graph)
  inputs = {n.label: n for n in graph.nodes if n.kind == "input"}
  calls = [
    n
    for n in graph.nodes
    if n.namespace.endswith("/encoder_attn") and n.op == "aten.scaled_dot_product_attention.default"
  ]
  assert len(calls) == (1 if folded else 2)
  for i, call in enumerate(calls):
    call.attrs["scale"] = "0.5"
    assert check_paths(graph)[path] == "mismatch"
    call.attrs["scale"] = "1.0"
    for port, role in ((1, "key"), (2, "value")):
      name = f"past_cross_{role}_{i}"
      cache = parent(graph, call, port)
      assert parent(graph, cache, 1) is inputs[name]
      reject_rewire(graph, path, call, port, parent(graph, call, 3 - port))
      reject_rewire(graph, path, cache, 1, parent(graph, parent(graph, call, 3 - port), 1))
      if memory == graph.trace.cache_len:
        reject_rewire(graph, path, cache, 1, inputs[f"past_{role}_{i}"])
      if i:
        reject_rewire(graph, path, call, port, parent(graph, calls[0], port))
      cache.attrs["arg_1"] = "-1"
      assert check_paths(graph)[path] == "mismatch"
      cache.attrs["arg_1"] = "-2"
      empty = parent(graph, cache)
      empty.inputs[0].shape = [1]
      assert check_paths(graph)[path] == "mismatch"
      empty.inputs[0].shape = [0]
      boundary = next(t for t in graph.inputs if t.name == name)
      boundary.dtype = "bfloat16"
      assert check_paths(graph)[path] == "mismatch"
      boundary.dtype = dtype
      inputs[name].outputs[0].shape[2] += 1
      assert check_paths(graph)[path] == "mismatch"
      inputs[name].outputs[0].shape[2] -= 1
      idx = next(j for j, e in enumerate(graph.edges) if e.dst_node == cache.id and e.dst_port == 1)
      edge = graph.edges.pop(idx)
      assert check_paths(graph)[path] == "unsupported"
      graph.edges.insert(idx, edge)
  assert graph.model_dump_json() == original
  assert check_paths(graph)[path] == "match"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_whisper_cross_attention_norms(mode):
  ir = whisper_decoder(mode)
  path = "cross_attention"
  original = ir.model_dump_json()
  norms = [n for n in ir.nodes if n.op == "aten.layer_norm.default"]
  assert len(norms) == 7
  for norm in norms:
    norm.attrs["arg_4"] = "0.01"
    assert check_paths(ir)[path] == "mismatch"
    norm.attrs["arg_4"] = "1e-05"
    norm.inputs[1], norm.inputs[2] = norm.inputs[2], norm.inputs[1]
    assert check_paths(ir)[path] == "mismatch"
    norm.inputs[1], norm.inputs[2] = norm.inputs[2], norm.inputs[1]
  for norm in norms[1:]:
    join = parent(ir, norm)
    reject_rewire(ir, path, join, 0, parent(ir, join, 1))
    join.attrs["alpha"] = "0"
    assert check_paths(ir)[path] == "mismatch"
    del join.attrs["alpha"]
  edge_id = next(i for i, e in enumerate(ir.edges) if e.dst_node == norms[1].id)
  edge = ir.edges.pop(edge_id)
  assert check_paths(ir)[path] == "unsupported"
  ir.edges.insert(edge_id, edge)
  assert ir.model_dump_json() == original
  assert check_paths(ir)[path] == "match"


@pytest.mark.parametrize(
  "tokens,folded,granularity", [(1, True, "module"), (3, True, "aten"), (4, False, "module")]
)
def test_whisper_self_attention(tokens, folded, granularity):
  ir = whisper_decoder(tokens=tokens, folded=folded, granularity=granularity)
  path = "decoder_self_attention"
  original = ir.model_dump_json()
  assert check_paths(ir)[path] == "match"
  assert_renumbering_preserves_paths(ir)
  for i in range(1 if folded else 2):
    local = [n for n in ir.nodes if n.namespace.endswith(f"layers.{i}/self_attn")]
    (call,) = [n for n in local if n.op == "aten.scaled_dot_product_attention.default"]
    (gain,) = [n for n in local if n.op == "aten.mul.Tensor"]
    edits = [(n, "arg_2", "1") for n in local if n.op == "aten.transpose.int"]
    assert len(edits) == 4
    for node, key, wrong in [*edits, (gain, "arg_1", "0.0"), (call, "scale", "0.0")]:
      saved = node.attrs[key]
      node.attrs[key] = wrong
      assert check_paths(ir)[path] == "mismatch"
      node.attrs[key] = saved
    reject_rewire(ir, path, call, 1, parent(ir, call, 2))
    q = find(ir, f"layers.{i}.self_attn.q_proj.weight")
    reject_rewire(ir, path, q, 0, parent(ir, parent(ir, q)))
  for op, wrong_op in [
    ("le.Tensor", "ge.Tensor"),
    ("eq.Tensor", "ne.Tensor"),
    ("ne.Scalar", "eq.Scalar"),
    ("new_ones.default", "new_zeros.default"),
  ]:
    (node,) = [n for n in ir.nodes if n.op == "aten." + op]
    node.op = "aten." + wrong_op
    assert check_paths(ir)[path] == "mismatch"
    assert check_paths(ir)["cross_attention"] == "match"
    node.op = "aten." + op
  (diff,) = [n for n in ir.nodes if n.op == "aten.diff.default"]
  diff.attrs["arg_2"] = "0"
  assert check_paths(ir)[path] == "mismatch"
  diff.attrs["arg_2"] = "-1"
  call = next(n for n in ir.nodes if n.op == "aten.scaled_dot_product_attention.default")
  idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == call.id and e.dst_port == 3)
  edge = ir.edges.pop(idx)
  assert check_paths(ir)[path] == "unsupported"
  ir.edges.insert(idx, edge)
  assert ir.model_dump_json() == original
  assert check_paths(ir)[path] == "match"


@pytest.mark.parametrize("folded,dtype", [(False, "float32"), (True, "float16")])
def test_whisper_self_attention_cache(folded, dtype):
  ir = whisper_decoder("decode", folded=folded, dtype=dtype)
  check_self_cache(ir, folded)


@pytest.mark.parametrize("folded,dtype", [(False, "float32"), (True, "float16")])
def test_bart_self_attention_cache(folded, dtype):
  from transformers import BartConfig

  cfg = BartConfig(
    d_model=32,
    decoder_layers=2,
    encoder_layers=1,
    decoder_attention_heads=4,
    encoder_attention_heads=2,
    decoder_ffn_dim=64,
    encoder_ffn_dim=48,
    vocab_size=128,
  )
  ir = extract_graph(
    cfg,
    component="decoder",
    batch_size=2,
    mode="decode",
    seq_len=4,
    cache_len=4,
    fold_layers=folded,
    dtype=dtype,
    enrich=False,
  )
  check_self_cache(ir, folded)
  table = find(ir, "decoder.embed_positions.weight")
  offset = parent(ir, parent(ir, parent(ir, table, 1)))
  assert offset.attrs["arg_1"] == "4"
  offset.attrs["arg_1"] = "0"
  assert check_paths(ir)["decoder_self_attention"] == "mismatch"
  offset.attrs["arg_1"] = "4"
  assert check_paths(ir)["decoder_self_attention"] == "match"


def check_self_cache(ir, folded):
  original = ir.model_dump_json()
  path = "decoder_self_attention"
  assert check_paths(ir)[path] == "match"
  assert_renumbering_preserves_paths(ir)
  calls = [
    n
    for n in ir.nodes
    if n.namespace.endswith("/self_attn") and n.op == "aten.scaled_dot_product_attention.default"
  ]
  slots = {n.label: n for n in ir.nodes if n.kind in ("input", "output")}
  assert len(calls) == (1 if folded else 2)
  for i, call in enumerate(calls):
    for port, role in ((1, "key"), (2, "value")):
      update, other = parent(ir, call, port), parent(ir, call, 3 - port)
      present = slots[f"present_{role}_{i}"]
      assert parent(ir, present) is update
      reject_rewire(ir, path, present, 0, other)
      reject_rewire(ir, path, call, port, other)
      reject_rewire(ir, path, update, 0, parent(ir, other))
      reject_rewire(ir, path, update, 1, parent(ir, other, 1))
      reject_rewire(ir, path, parent(ir, update), 1, slots[f"past_cross_{role}_{i}"])
      if i:
        reject_rewire(ir, path, update, 0, parent(ir, parent(ir, calls[0], port)))
      update.attrs["arg_1"] = "-1"
      assert check_paths(ir)[path] == "mismatch"
      update.attrs["arg_1"] = "-2"
      idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == present.id)
      edge = ir.edges.pop(idx)
      assert check_paths(ir)[path] == "unsupported"
      ir.edges.insert(idx, edge)
  (order,) = [n for n in ir.nodes if n.op == "aten.le.Tensor"]
  offset = parent(ir, parent(ir, parent(ir, parent(ir, order, 1))))
  assert offset.attrs["arg_1"] == "4"
  offset.attrs["arg_1"] = "0"
  assert check_paths(ir)[path] == "mismatch"
  offset.attrs["arg_1"] = "4"
  assert ir.model_dump_json() == original
  assert check_paths(ir)[path] == "match"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "cls,folded", [("BartModel", False), ("BartForConditionalGeneration", True)]
)
def test_bart_cross_attention(cls, folded, mode):
  from test_upstream import public_config

  cfg = public_config("bart-base")
  cfg["architectures"] = [cls]
  graph = extract_graph(
    cfg,
    component="decoder",
    mode=mode,
    batch_size=2,
    seq_len=12,
    cache_len=12,
    fold_layers=folded,
    granularity="aten" if folded else "module",
    enrich=False,
  )
  ir = type(graph).model_validate_json(graph.model_dump_json())
  original = ir.model_dump_json()
  path = "cross_attention"
  assert ir.outputs[0].shape == [
    2,
    1 if mode == "decode" else 12,
    768 if cls == "BartModel" else 50265,
  ]
  if mode == "decode":
    cache = ir.summary.kv_cache
    assert cache is not None and cache.fixed_state_bytes == 2 * 6 * 12 * 768 * 4
    assert len(ir.inputs) == 2 + 4 * ir.layer_folding.traced_num_layers
  assert check_paths(ir)[path] == "match"
  assert check_paths(ir)["decoder_self_attention"] == "match"
  assert_renumbering_preserves_paths(ir)
  calls = [
    n
    for n in ir.nodes
    if n.namespace.endswith("/encoder_attn") and n.op == "aten.scaled_dot_product_attention.default"
  ]
  assert len(calls) == (1 if folded else 6)
  for i in [0] if folded else [0, 5]:
    call = calls[i]
    assert call.attrs == {"scale": "0.125"}
    call.attrs["scale"] = "1.0"
    assert check_paths(ir)[path] == "mismatch"
    call.attrs["scale"] = "0.125"
    norm = find(ir, f"layers.{i}.encoder_attn_layer_norm.weight")
    reject_rewire(ir, path, parent(ir, norm), 0, parent(ir, parent(ir, norm), 1))
    reject_rewire(ir, path, call, 1, parent(ir, call, 2))
    q = find(ir, f"layers.{i}.encoder_attn.q_proj.weight")
    reject_rewire(ir, path, q, 0, parent(ir, parent(ir, q)))
    if mode == "decode":
      self_k = next(n for n in ir.nodes if n.label == f"past_key_{i}")
      reject_rewire(ir, path, parent(ir, call, 1), 1, self_k)
    else:
      k = find(ir, f"layers.{i}.encoder_attn.k_proj.weight")
      reject_rewire(ir, path, k, 0, parent(ir, q))
    mask = parent(ir, parent(ir, call, 3))
    mask.attrs["arg_1"] = "1"
    assert check_paths(ir)[path] == "mismatch"
    mask.attrs["arg_1"] = "0"
  idx = next(i for i, e in enumerate(ir.edges) if e.dst_node == calls[0].id and e.dst_port == 3)
  edge = ir.edges.pop(idx)
  assert check_paths(ir)[path] == "unsupported"
  ir.edges.insert(idx, edge)
  assert ir.model_dump_json() == original and check_paths(ir)[path] == "match"


@pytest.mark.parametrize("tokens, folded", [(1, True), (12, False)])
def test_bart_self_attention(tokens, folded):
  from test_upstream import public_config

  ir = extract_graph(
    public_config("bart-base"),
    component="decoder",
    seq_len=tokens,
    batch_size=2,
    fold_layers=folded,
    enrich=False,
  )
  original = ir.model_dump_json()
  path = "decoder_self_attention"
  assert check_paths(ir)[path] == "match"
  calls = [
    n
    for n in ir.nodes
    if n.namespace.endswith("/self_attn") and n.op == "aten.scaled_dot_product_attention.default"
  ]
  for i in {0, len(calls) - 1}:
    call = calls[i]
    reject_rewire(ir, path, call, 1, parent(ir, call, 2))
    join = parent(ir, find(ir, f"layers.{i}.self_attn_layer_norm.weight"))
    reject_rewire(ir, path, join, 0, parent(ir, join, 1))
    q = find(ir, f"layers.{i}.self_attn.q_proj.weight")
    reject_rewire(ir, path, q, 0, next(n for n in ir.nodes if n.label == "encoder_hidden_states"))
    for node, key, value in [(call, "scale", "1.0"), (parent(ir, call), "arg_2", "1")]:
      saved = node.attrs[key]
      node.attrs[key] = value
      assert check_paths(ir)[path] == "mismatch"
      node.attrs[key] = saved
  order = parent(ir, parent(ir, calls[0], 3))
  assert order.op == "aten.le.Tensor"
  order.op = "aten.ge.Tensor"
  assert check_paths(ir)[path] == "mismatch"
  assert check_paths(ir)["cross_attention"] == "match"
  order.op = "aten.le.Tensor"
  idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == order.id)
  edge = ir.edges.pop(idx)
  assert check_paths(ir)[path] == "unsupported"
  ir.edges.insert(idx, edge)
  assert ir.model_dump_json() == original and check_paths(ir)[path] == "match"


def translation_decoder(family, mode, folded, *, history=4):
  from transformers import AutoConfig

  cfg = AutoConfig.for_model(
    family,
    d_model=32,
    encoder_layers=1,
    decoder_layers=2,
    encoder_attention_heads=2,
    decoder_attention_heads=4,
    encoder_ffn_dim=48,
    decoder_ffn_dim=64,
    vocab_size=128,
    pad_token_id=0,
    decoder_start_token_id=1,
  )
  if not folded:
    cfg.architectures = [
      {
        "bart": "BartModel",
        "marian": "MarianModel",
        "m2m_100": "M2M100Model",
        "pegasus_x": "PegasusXModel",
      }[family]
    ]
  graph = extract_graph(
    cfg,
    component="decoder",
    batch_size=2,
    mode=mode,
    seq_len=4,
    cache_len=history,
    fold_layers=folded,
    granularity="module" if folded else "aten",
    dtype="bfloat16" if folded else "float32",
    enrich=False,
  )
  return type(graph).model_validate_json(graph.model_dump_json())


def translation_scores(ir, layer, path):
  local = [n for n in ir.nodes if n.namespace.endswith(f"/layers.{layer}/{path}")]
  if ir.model.model_type == "pegasus_x":
    (softmax,) = [n for n in local if n.op == "aten.softmax.int"]
    return parent(ir, parent(ir, softmax)), "arg_1", softmax
  (sdpa,) = [n for n in local if n.op == "aten.scaled_dot_product_attention.default"]
  return sdpa, "scale", sdpa


@pytest.mark.parametrize("family", ["marian", "m2m_100", "pegasus_x"])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("folded", [False, True])
def test_translation_self_attention(family, mode, folded):
  ir = translation_decoder(family, mode, folded)
  original = ir.model_dump_json()
  path = "decoder_self_attention"
  assert check_paths(ir)[path] == "match"
  assert_renumbering_preserves_paths(ir)
  slots = {n.label: n for n in ir.nodes if n.kind in ("input", "output")}
  for i in range(1 if folded else 2):
    scale, key, call = translation_scores(ir, i, "self_attn")
    saved = scale.attrs[key]
    assert saved == str(8**-0.5)
    scale.attrs[key] = "1.0"
    assert check_paths(ir)[path] == "mismatch"
    scale.attrs[key] = saved
    if family == "pegasus_x":
      call.attrs["arg_1"] = "1"
      assert check_paths(ir)[path] == "mismatch"
      call.attrs["arg_1"] = "-1"
      mask = parent(ir, parent(ir, call), 1)
      floor = mask.attrs["arg_2"]
      mask.attrs["arg_2"] = "0.0"
      assert check_paths(ir)[path] == "mismatch"
      mask.attrs["arg_2"] = floor
    q, k, v = [find(ir, f"layers.{i}.self_attn.{role}_proj.weight") for role in "qkv"]
    for projection, wrong in ((q, k), (k, v), (v, q)):
      view = next(n for n in ir.nodes if n.inputs and n.inputs[0].source_node_id == projection.id)
      reject_rewire(ir, path, view, 0, wrong)
      swap = next(n for n in ir.nodes if n.inputs and n.inputs[0].source_node_id == view.id)
      swap.attrs["arg_2"] = "1"
      assert check_paths(ir)[path] == "mismatch"
      swap.attrs["arg_2"] = "2"
    reject_rewire(ir, path, q, 0, parent(ir, parent(ir, q)))
    if mode == "decode":
      for role, other in (("key", "value"), ("value", "key")):
        present = slots[f"present_{role}_{i}"]
        update = parent(ir, present)
        wrong = parent(ir, slots[f"present_{other}_{i}"])
        reject_rewire(ir, path, present, 0, wrong)
        reject_rewire(ir, path, update, 0, parent(ir, wrong))
        reject_rewire(ir, path, update, 1, parent(ir, wrong, 1))
        reject_rewire(ir, path, parent(ir, update), 1, slots[f"past_cross_{role}_{i}"])
        update.attrs["arg_1"] = "-1"
        assert check_paths(ir)[path] == "mismatch"
        update.attrs["arg_1"] = "-2"
    idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == call.id and e.dst_port == 0)
    edge = ir.edges.pop(idx)
    assert check_paths(ir)[path] == "unsupported"
    ir.edges.insert(idx, edge)
  (order,) = [n for n in ir.nodes if n.op == "aten.le.Tensor"]
  order.op = "aten.ge.Tensor"
  assert check_paths(ir)[path] == "mismatch"
  order.op = "aten.le.Tensor"
  if family == "marian":
    ids = parent(ir, find(ir, "decoder.embed_positions.weight"), 1)
    saved = ids.attrs["arg_1"]
    ids.attrs["arg_1"] = "2"
    assert check_paths(ir)[path] == "mismatch"
    ids.attrs["arg_1"] = saved
  assert ir.model_dump_json() == original and check_paths(ir)[path] == "match"


@pytest.mark.parametrize("family", ["bart", "marian", "m2m_100", "pegasus_x"])
@pytest.mark.parametrize("mode,history", [("prefill", 0), ("decode", 4), ("decode", 3)])
@pytest.mark.parametrize("folded", [False, True])
def test_translation_cross_attention(family, mode, history, folded):
  ir = translation_decoder(family, mode, folded, history=history)
  original = ir.model_dump_json()
  path = "cross_attention"
  assert check_paths(ir)[path] == check_paths(ir)["decoder_self_attention"] == "match"
  slots = {n.label: n for n in ir.nodes if n.kind == "input"}
  for i in range(1 if folded else 2):
    scale, key, _ = translation_scores(ir, i, "encoder_attn")
    saved = scale.attrs[key]
    scale.attrs[key] = "1.0"
    assert check_paths(ir)[path] == "mismatch"
    assert check_paths(ir)["decoder_self_attention"] == "match"
    scale.attrs[key] = saved
    q = find(ir, f"layers.{i}.encoder_attn.q_proj.weight")
    reject_rewire(ir, path, q, 0, parent(ir, parent(ir, q)))
    if mode == "prefill":
      for role in "kv":
        proj = find(ir, f"layers.{i}.encoder_attn.{role}_proj.weight")
        assert parent(ir, proj) is slots["encoder_hidden_states"]
        reject_rewire(ir, path, proj, 0, parent(ir, q))
        wrong = find(ir, f"layers.{i}.self_attn.{role}_proj.weight")
        view = next(n for n in ir.nodes if n.inputs and n.inputs[0].source_node_id == proj.id)
        reject_rewire(ir, path, view, 0, wrong)
    else:
      for role, other in (("key", "value"), ("value", "key")):
        bank = slots[f"past_cross_{role}_{i}"]
        (cache,) = [n for n in ir.nodes if n.op == "aten.cat.default" and parent(ir, n, 1) is bank]
        reject_rewire(ir, path, cache, 1, slots[f"past_cross_{other}_{i}"])
        if history == 4:
          reject_rewire(ir, path, cache, 1, slots[f"past_{role}_{i}"])
        if i:
          reject_rewire(ir, path, cache, 1, slots[f"past_cross_{role}_0"])
        cache.attrs["arg_1"] = "-1"
        assert check_paths(ir)[path] == "mismatch"
        cache.attrs["arg_1"] = "-2"
        idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == cache.id and e.dst_port == 1)
        edge = ir.edges.pop(idx)
        assert check_paths(ir)[path] == "unsupported"
        ir.edges.insert(idx, edge)
      j = 4 + 4 * i
      ir.inputs[j], ir.inputs[j + 1] = ir.inputs[j + 1], ir.inputs[j]
      assert check_paths(ir)[path] == "mismatch"
      ir.inputs[j], ir.inputs[j + 1] = ir.inputs[j + 1], ir.inputs[j]
      ir.inputs[j], ir.inputs[j - 2] = ir.inputs[j - 2], ir.inputs[j]
      changed = check_paths(ir)
      assert changed[path] == changed["decoder_self_attention"] == "mismatch"
      ir.inputs[j], ir.inputs[j - 2] = ir.inputs[j - 2], ir.inputs[j]
  (mask,) = [n for n in ir.nodes if n.op == "aten.ge.Scalar"]
  mask.attrs["arg_1"] = "1"
  assert check_paths(ir)[path] == "mismatch"
  mask.attrs["arg_1"] = "0"
  memory = ir.inputs.pop(1)
  assert check_paths(ir)[path] == "unsupported"
  ir.inputs.insert(1, memory)
  memory.shape[1] += 1
  assert check_paths(ir)[path] == "mismatch"
  memory.shape[1] -= 1
  assert ir.model_dump_json() == original and check_paths(ir)[path] == "match"


@pytest.mark.parametrize("length", [2, 5, 6, 8, 9])
@pytest.mark.parametrize("folded", [True, False])
def test_longt5_transient_global(length, folded):
  ir, cfg = longt5_encoder(length, folded, "transient-global")
  original = ir.model_dump_json()
  path = "encoder_self_attention"

  def status():
    return check_paths(ir, t5_config=cfg)[path]

  assert check_paths(ir)[path] == "unsupported"
  if length < cfg.global_block_size:
    # The side bias never reaches a live key in this case.
    assert status() == "unsupported"
    return
  paths = check_paths(ir, t5_config=cfg)
  assert paths[path] == paths["relative_position_bias"] == paths["t5_block"] == "match"
  assert_renumbering_preserves_paths(ir, t5_config=cfg)
  cfg.global_block_size = 4
  assert status() == "mismatch"
  cfg.global_block_size = 3
  joint = [
    n
    for n in ir.nodes
    if n.op == "aten.cat.default" and len(n.inputs) == 2 and n.attrs["arg_1"] == "2"
  ]
  assert len(joint) == ir.layer_folding.traced_num_layers * 2
  for k, v in zip(joint[::2], joint[1::2], strict=True):
    old = parent(ir, v, 1)
    rewire(ir, v, 1, parent(ir, k, 1))
    assert status() == "mismatch"
    rewire(ir, v, 1, old)
    k.attrs["arg_1"] = "1"
    assert status() == "mismatch"
    k.attrs["arg_1"] = "2"
  (side_mask,) = [n for n in ir.nodes if n.op == "aten.eq.Tensor"]
  valid = parent(ir, parent(ir, side_mask, 1))
  rank_test = parent(ir, parent(ir, valid))
  repeat = parent(ir, parent(ir, rank_test, 1))
  maximum = parent(ir, repeat)
  # torch.max returns values and indices with identical shapes and dtypes.
  assert maximum.op == "aten.max.dim"
  rewire(ir, repeat, 0, maximum, 1)
  assert status() == "mismatch"
  rewire(ir, repeat, 0, maximum)
  for reduction in [
    n for n in ir.nodes if n.op == "aten.einsum.default" and "ng" in n.attrs["arg_0"]
  ]:
    slots = parent(ir, parent(ir, reduction, 1))
    slots.attrs["arg_3"] = "-2"
    assert status() == "mismatch"
    slots.attrs["arg_3"] = "-1"
    encoded = parent(ir, slots)
    old = parent(ir, encoded)
    rewire(ir, encoded, 0, next(n for n in ir.nodes if n.label == "attention_mask"))
    assert status() == "mismatch"
    rewire(ir, encoded, 0, old)
  side_mask.op = "aten.ne.Tensor"
  assert status() == "mismatch"
  side_mask.op = "aten.eq.Tensor"
  joint_bias = next(n for n in ir.nodes if n.op == "aten.cat.default" and n.attrs["arg_1"] == "-1")
  joint_bias.attrs["arg_1"] = "-2"
  assert status() == "mismatch"
  joint_bias.attrs["arg_1"] = "-1"
  for node in ir.nodes:
    if (
      node.op
      in {
        "aten.one_hot.default",
        "aten.remainder.Scalar",
        "aten.repeat.default",
        "aten.full_like.default",
      }
      or node.namespace.endswith("/global_input_layer_norm")
      and node.op == "aten.add.Tensor"
    ):
      field = "arg_1"
    elif node.op == "aten.einsum.default" and "ng" in node.attrs["arg_0"]:
      field = "arg_0"
    else:
      continue
    if node.op == "aten.repeat.default" and len(node.outputs[0].shape) == 2:
      # The independent bucket branch also computes an unused segment mask.
      continue
    saved = node.attrs[field]
    node.attrs[field] = "0"
    assert status() == "mismatch", (node.op, node.namespace)
    node.attrs[field] = saved
  idx = next(j for j, e in enumerate(ir.edges) if e.dst_node == joint_bias.id and e.dst_port == 1)
  edge = ir.edges.pop(idx)
  assert status() == "unsupported"
  ir.edges.insert(idx, edge)
  assert ir.model_dump_json() == original and status() == "match"


def test_official_visual_merger_reaches_text_positions():
  import torch
  from transformers import PreTrainedConfig, Qwen2_5_VLConfig, Qwen2_5_VLModel
  from transformers.modeling_outputs import BaseModelOutputWithPooling

  from llm_dag_tracer.meta_loader import NaViTVisionWrapper
  from llm_dag_tracer.tracer import trace_nn_module

  class Joint(torch.nn.Module):
    def __init__(self):
      super().__init__()
      cfg = Qwen2_5_VLConfig(
        text_config={
          "bos_token_id": 1,
          "eos_token_id": 2,
          "vocab_size": 128,
          "hidden_size": 64,
          "intermediate_size": 128,
          "num_hidden_layers": 1,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 3, 3],
          },
        },
        vision_config={
          "depth": 1,
          "hidden_size": 32,
          "intermediate_size": 64,
          "num_heads": 4,
          "out_hidden_size": 64,
          "patch_size": 2,
          "temporal_patch_size": 1,
          "spatial_merge_size": 2,
          "window_size": 8,
          "fullatt_block_indexes": [0],
        },
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
      )
      with torch.device("meta"):
        self.m = Qwen2_5_VLModel(cfg).eval()
      assert isinstance(cfg.vision_config, PreTrainedConfig)
      self.vision = NaViTVisionWrapper(self.m.visual, cfg.vision_config, torch.tensor([[1, 2, 4]]))

    def forward(self, input_ids, pixel_values, position_ids):
      # A static grid avoids data-dependent splits. Both the vision forward and
      # the parent's actual placeholder mask and scatter stay in the export.
      merged = self.vision(pixel_values)
      image = BaseModelOutputWithPooling()
      image["pooler_output"] = (merged,)
      return self.m(
        input_ids=input_ids,
        position_ids=position_ids,
        mm_encoder_outputs={"image": image},
        use_cache=False,
      ).last_hidden_state

  m = Joint()
  with torch.device("meta"):
    inputs = (
      torch.empty((1, 6), dtype=torch.long),
      torch.empty((8, 12)),
      torch.empty((3, 1, 6), dtype=torch.long),
    )
  ir = trace_nn_module(
    m,
    inputs,
    model_id="test/mini",
    model_type="qwen2_5_vl",
    input_names=["input_ids", "pixel_values", "position_ids"],
    seq_len=6,
    granularity="aten",
  )

  def status():
    return check_paths(ir, image_token_id=120)["visual_injection"]

  assert ir.outputs[0].shape == [1, 6, 64]
  assert status() == "match"
  assert_renumbering_preserves_paths(ir, image_token_id=120)
  assert check_paths(ir)["visual_injection"] == "unsupported"
  assert check_paths(ir, image_token_id=121)["visual_injection"] == "mismatch"
  separate = trace_nn_module(
    m.vision, (inputs[1],), model_id="test/vision", input_names=["pixel_values"], granularity="aten"
  )
  assert check_paths(separate, image_token_id=120)["visual_injection"] == "unsupported"
  scatter = next(n for n in ir.nodes if n.op == "aten.masked_scatter.default")
  assert scatter.inputs[2].shape == [2, 64]
  mask = parent(ir, scatter, 1)
  other = next(
    n
    for n in ir.nodes
    if n.op == mask.op and n.id != mask.id and n.outputs[0].shape == mask.outputs[0].shape
  )
  rewire(ir, scatter, 1, other)
  assert status() == "mismatch"
  rewire(ir, scatter, 1, mask)
  text = parent(ir, scatter)
  consumers = [
    (n, i) for n in ir.nodes for i, t in enumerate(n.inputs) if t.source_node_id == scatter.id
  ]
  assert consumers
  for node, port in consumers:
    rewire(ir, node, port, text)
  assert status() == "mismatch"
  for node, port in consumers:
    rewire(ir, node, port, scatter)
  merger = next(n for n in ir.nodes if n.namespace.endswith("merger/mlp.2"))
  first = next(n for n in ir.nodes if n.namespace.endswith("merger/mlp.0"))
  rewire(ir, merger, 0, parent(ir, first))
  assert status() == "mismatch"


@pytest.mark.parametrize("name", ["qwen2-5-vl-72b", "qwen2-5-omni-7b"])
def test_pinned_multimodal_injection(name):
  import torch
  from test_upstream import SOURCES, public_config
  from transformers import PreTrainedConfig, Qwen2_5_VLConfig, Qwen2_5_VLModel
  from transformers.modeling_outputs import BaseModelOutputWithPooling
  from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniThinkerConfig
  from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerModel

  from llm_dag_tracer.meta_loader import NaViTVisionWrapper, PackedAudioWrapper, plan_layer_folding
  from llm_dag_tracer.tracer import trace_nn_module

  omni = name == "qwen2-5-omni-7b"
  raw = public_config(name)
  cfg = (
    Qwen2_5OmniThinkerConfig.from_dict(raw["thinker_config"])
    if omni
    else Qwen2_5_VLConfig.from_dict(raw)
  )
  assert isinstance(cfg.text_config, PreTrainedConfig)
  assert isinstance(cfg.vision_config, PreTrainedConfig)
  cfg.text_config, _ = plan_layer_folding(cfg.text_config)
  cfg.vision_config, _ = plan_layer_folding(cfg.vision_config)
  if isinstance(cfg, Qwen2_5OmniThinkerConfig):
    assert isinstance(cfg.audio_config, PreTrainedConfig)
    cfg.audio_config, _ = plan_layer_folding(cfg.audio_config, layer_attr="encoder_layers")

  class StaticThinker(Qwen2_5OmniThinkerModel):
    packed: PackedAudioWrapper

    # Replace the data-dependent padding and splits for one full audio chunk.
    # The actual tower, projection, placeholder masks and scatters stay in the graph.
    def get_audio_features(self, input_features, *args, **kwargs):
      return BaseModelOutputWithPooling(last_hidden_state=self.packed(input_features))

  class Joint(torch.nn.Module):
    def __init__(self):
      super().__init__()
      with torch.device("meta"):
        self.m = (
          StaticThinker(cfg) if isinstance(cfg, Qwen2_5OmniThinkerConfig) else Qwen2_5_VLModel(cfg)
        ).eval()
      assert isinstance(cfg.vision_config, PreTrainedConfig)
      self.vision = NaViTVisionWrapper(
        self.m.visual, cfg.vision_config, torch.tensor([[1, 10, 20]])
      )
      if isinstance(self.m, StaticThinker):
        self.m.packed = PackedAudioWrapper(
          self.m.audio_tower, batch_size=1, feature_size=128, num_frames=200, n_window=100
        )

    def forward(self, input_ids, pixel_values, position_ids, input_features=None):
      image = BaseModelOutputWithPooling()
      image["pooler_output"] = (self.vision(pixel_values),)
      audio = {"input_features": input_features} if omni else {}
      return self.m(
        input_ids=input_ids,
        position_ids=position_ids,
        mm_encoder_outputs={"image": image},
        use_cache=False,
        **audio,
      ).last_hidden_state

  with torch.device("meta"):
    values = {
      "input_ids": torch.empty((1, 104), dtype=torch.long),
      "pixel_values": torch.empty((200, 1176)),
      "position_ids": torch.empty((3, 1, 104), dtype=torch.long),
    }
    if omni:
      values["input_features"] = torch.empty((1, 128, 200))
  ir = trace_nn_module(
    Joint(),
    tuple(values.values()),
    model_id=SOURCES[name][0],
    model_type=cfg.model_type,
    input_names=list(values),
    seq_len=104,
    granularity="aten",
  )
  assert ir.outputs[0].shape == [1, 104, 3584 if omni else 8192]
  audio_id = 151646 if omni else None

  def status():
    return check_paths(ir, image_token_id=151655, audio_token_id=audio_id)

  paths = status()
  assert paths["visual_injection"] == "match"
  assert_renumbering_preserves_paths(ir, image_token_id=151655, audio_token_id=audio_id)
  if not omni:
    return
  assert paths["audio_injection"] == "match"
  assert check_paths(ir)["audio_injection"] == "unsupported"
  assert check_paths(ir, audio_token_id=151655)["audio_injection"] == "mismatch"
  audio, image = [n for n in ir.nodes if n.op == "aten.masked_scatter.default"]
  assert audio.inputs[2].shape == image.inputs[2].shape == [50, 3584]
  original = parent(ir, audio, 2)
  rewire(ir, audio, 2, parent(ir, image, 2))
  assert status()["audio_injection"] == "mismatch"
  rewire(ir, audio, 2, original)
  rewire(ir, image, 0, parent(ir, audio))
  bypass = status()
  assert bypass["audio_injection"] == bypass["visual_injection"] == "mismatch"
  rewire(ir, image, 0, audio)
  rewire(ir, image, 2, original)
  assert status()["visual_injection"] == "mismatch"


def test_observed_injection_boundary(dense):
  from llm_dag_tracer.schema import Edge, OpNode, TensorSpec

  ir = dense.model_copy(deep=True)

  def add(name, op, *parents):
    node = OpNode(
      id=name,
      kind="op" if parents else "input",
      op=op,
      label=name,
      outputs=[TensorSpec(name=name, shape=[1, 8, 64], dtype="float32")],
      inputs=[
        TensorSpec(
          name=p, shape=[1, 8, 64], dtype="float32", source_node_id=p, source_output_index=0
        )
        for p in parents
      ],
    )
    for port, source in enumerate(parents):
      ir.edges.append(
        Edge(
          src_node=source,
          src_port=0,
          dst_node=name,
          dst_port=port,
          shape=[1, 8, 64],
          dtype="float32",
        )
      )
    ir.nodes.append(node)
    return node

  for role in ("image_embeds", "inputs_embeds", "image_mask"):
    add(role, "input")
  assert check_paths(ir)["visual_injection"] == "unsupported"
  join = add("join", "aten.masked_scatter.default", "inputs_embeds", "image_mask", "image_embeds")
  assert check_paths(ir)["visual_injection"] == "unsupported"
  rewire(ir, find(ir, "0.self_attn.q_proj.weight"), 0, join)
  assert check_paths(ir)["visual_injection"] == "match"
  rewire(ir, join, 2, next(n for n in ir.nodes if n.id == "inputs_embeds"))
  assert check_paths(ir)["visual_injection"] == "mismatch"


@pytest.mark.parametrize("family", ["llama", "qwen2"])
def test_independent_dense_families(family):
  from transformers import AutoConfig

  cfg = AutoConfig.for_model(
    family,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    vocab_size=256,
  )
  ir = extract_graph(cfg, seq_len=8, enrich=False)
  result = check_paths(ir)
  for role in ("pre_norm_residual", "swiglu", "qkv_rope"):
    assert result[role] == "match", role
  for n in ir.nodes:
    if n.op == "aten.scaled_dot_product_attention.default":
      n.op = "fused"
  assert check_paths(ir)["qkv_rope"] == "unsupported"


def test_tied_table_uses_the_embedding_consumer():
  from test_upstream import public_config

  ir = extract_graph(public_config("qwen2.5-0.5b"), seq_len=8, enrich=False)
  assert check_paths(ir)["pre_norm_residual"] == "match"
  embedding = next(n for n in ir.nodes if n.op == "nn.Embedding")
  weight = next(t for t in embedding.inputs if t.weight_id)
  weight.weight_id = None
  assert check_paths(ir)["pre_norm_residual"] == "unsupported"


@pytest.mark.parametrize(
  "family", ["FluxTransformer2DModel", "WanTransformer3DModel", "StableAudioDiTModel"]
)
@pytest.mark.parametrize("large", [False, True])
def test_diffusion_conditioning(family, large):
  import torch
  from test_diffusers import _run_prepared

  from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

  diffusers = pytest.importorskip("diffusers")
  cfg: dict = {
    "num_layers": 2,
    "num_attention_heads": 4,
    "attention_head_dim": 16,
    "in_channels": 64,
  }
  size: dict
  if family == "FluxTransformer2DModel":
    cfg.update(
      num_single_layers=2,
      joint_attention_dim=64,
      pooled_projection_dim=64,
      axes_dims_rope=[4, 6, 6],
    )
    size = {"height": 64, "width": 64 if large else 32}
    shape = [1, 16 if large else 8, 64]
    namespace = "transformer_blocks.1/attn"
  elif family == "WanTransformer3DModel":
    cfg.update(
      attention_head_dim=24,
      in_channels=16,
      out_channels=16,
      text_dim=64,
      freq_dim=32,
      ffn_dim=128,
      rope_max_seq_len=128,
    )
    size = {"height": 64, "width": 64, "num_frames": 9 if large else 5}
    shape = [1, 16, 3 if large else 2, 8, 8]
    namespace = "blocks.1/attn2"
  else:
    cfg.update(
      num_key_value_attention_heads=4,
      out_channels=64,
      cross_attention_dim=64,
      time_proj_dim=32,
      global_states_input_dim=64,
      cross_attention_input_dim=64,
    )
    size = {"num_frames": 32 if large else 16}
    shape = [1, 64, 32 if large else 16]
    namespace = "transformer_blocks.1/attn2"

  with torch.device("meta"):
    reference = getattr(diffusers, family)(**cfg)
  folded, full = (
    _run_prepared(
      prepare_diffusers_config_dict(cfg, cls_name=family, seq_len=8, fold_layers=fold, **size),
      fold_layers=fold,
    )
    for fold in (True, False)
  )
  assert folded.layer_folding.folded
  assert folded.summary.full_flops == full.summary.traced_flops > 0
  for graph in (folded, full):
    assert graph.inputs[0].shape == graph.outputs[0].shape == shape
    assert graph.summary.full_param_count == sum(p.numel() for p in reference.parameters())
    assert check_paths(graph)["diffusion_conditioning"] == "match"

  attention = next(n for n in full.nodes if n.namespace == namespace and "scaled_dot" in n.op)
  key, value = parent(full, attention, 1), parent(full, attention, 2)
  rewire(full, attention, 1, value)
  rewire(full, attention, 2, key)
  assert check_paths(full)["diffusion_conditioning"] == "mismatch"
  rewire(full, attention, 1, key)
  rewire(full, attention, 2, value)
  # Feeding the projected key to V retains encoder ancestry and the same width.
  prefix = namespace.replace("/", ".")
  roles = ("add_k_proj", "add_v_proj") if family == "FluxTransformer2DModel" else ("to_k", "to_v")
  k, v = (find(full, f"{prefix}.{role}.weight") for role in roles)
  rewire(full, v, 0, k)
  assert check_paths(full)["diffusion_conditioning"] == "mismatch"
  if family == "FluxTransformer2DModel" and not large:
    embed = find(folded, "context_embedder.weight")
    rewire(folded, embed, 0, next(n for n in folded.nodes if n.label == "hidden_states"))
    assert check_paths(folded)["diffusion_conditioning"] == "mismatch"
  else:
    next(n for n in folded.nodes if n.label == "encoder_hidden_states").label = "unknown"
    assert check_paths(folded)["diffusion_conditioning"] == "unsupported"


@pytest.fixture(scope="module", params=[True, False])
def audio_graph(request):
  pytest.importorskip("diffusers")
  from diffusion_numerics import AUDIO_CONFIG
  from test_diffusers import _run_prepared

  from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

  fold = request.param
  args = {"batch_size": 2, "seq_len": 7, "fold_layers": fold}
  prepared = prepare_diffusers_config_dict(
    dict(AUDIO_CONFIG, num_key_value_attention_heads=2),
    cls_name="StableAudioDiTModel",
    dtype_override="bfloat16" if fold else "float32",
    **args,
  )
  return _run_prepared(prepared, **args)


def test_audio_prefix_path(audio_graph):
  assert check_paths(audio_graph)["diffusion_conditioning"] == "match"
  assert_renumbering_preserves_paths(audio_graph)


@pytest.mark.parametrize(
  "edit",
  [
    "time",
    "global",
    "alpha",
    "fourier",
    "frequency",
    "phase",
    "prefix_axis",
    "cross_attention_proj",
    "global_proj",
    "timestep_proj",
    "crop",
    "skip",
    "global_shape",
    "missing_edge",
    "missing_time",
  ],
)
def test_audio_prefix_corruption(audio_graph, edit):
  graph = audio_graph.model_copy(deep=True)
  prefix = parent(graph, find(graph, "transformer_blocks.0.norm1.weight"))
  add = parent(graph, prefix)
  fourier = parent(graph, find(graph, "timestep_proj.0.weight"))
  crop = parent(graph, find(graph, "postprocess_conv.weight"))
  if edit in ("time", "global"):
    port = int(edit == "time")
    rewire(graph, add, port, parent(graph, add, 1 - port))
  elif edit == "alpha":
    add.attrs["alpha"] = "0"
  elif edit == "fourier":
    cos, sin = parent(graph, fourier), parent(graph, fourier, 1)
    rewire(graph, fourier, 0, sin)
    rewire(graph, fourier, 1, cos)
  elif edit == "frequency":
    parent(graph, parent(graph, parent(graph, fourier))).attrs["arg_1"] = "1"
  elif edit == "phase":
    parent(graph, parent(graph, fourier)).op = "aten.mul.Tensor"
  elif edit == "prefix_axis":
    prefix.attrs["arg_1"] = "-1"
  elif edit.endswith("_proj"):
    rewire(graph, find(graph, edit + ".2.weight"), 0, find(graph, edit + ".0.weight"))
  elif edit == "crop":
    crop.attrs.update(arg_2="0", arg_3=str(crop.outputs[0].shape[-1]))
  elif edit == "skip":
    output = next(n for n in graph.nodes if n.kind == "output")
    rewire(
      graph, parent(graph, output), 1, next(n for n in graph.nodes if n.label == "hidden_states")
    )
  elif edit == "global_shape":
    next(t for t in graph.inputs if t.name == "global_hidden_states").shape[1] = 2
  elif edit == "missing_edge":
    graph.edges = [e for e in graph.edges if (e.dst_node, e.dst_port) != (add.id, 1)]
  else:
    next(n for n in graph.nodes if n.label == "timestep").label = "unknown"
  verdict = check_paths(graph)["diffusion_conditioning"]
  if edit.startswith("missing"):
    assert verdict != "match"
  else:
    assert verdict == "mismatch"


def wan_graph(profile, fold=False):
  pytest.importorskip("diffusers")
  from diffusion_numerics import wan_config
  from test_diffusers import _run_prepared

  from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

  # Equal token lengths make a silent text-for-image substitution possible.
  cfg = wan_config("image" if profile == "shared" else profile)
  if profile == "shared":
    cfg["added_kv_proj_dim"] = None
  args: dict = {"batch_size": 2, "seq_len": 16 if profile == "shared" else 512, "fold_layers": fold}
  prepared = prepare_diffusers_config_dict(
    cfg, cls_name="WanTransformer3DModel", height=32, width=48, num_frames=9, **args
  )
  return _run_prepared(prepared, **args)


@pytest.mark.parametrize("profile", ["shared", "image", "paired"])
@pytest.mark.parametrize("fold", [True, False])
def test_wan_image_conditioning(profile, fold):
  graph = wan_graph(profile, fold)
  key = "diffusion_conditioning"
  assert check_paths(graph)[key] == "match"
  assert_renumbering_preserves_paths(graph)
  if profile == "shared":
    join = parent(graph, find(graph, "blocks.0.attn2.to_k.weight"))
    reject_rewire(graph, key, join, 0, parent(graph, join, 1))
    reject_rewire(graph, key, join, 1, parent(graph, join))
  graph.inputs.pop()
  assert check_paths(graph)[key] == "unsupported"


@pytest.fixture(scope="module")
def wan_paired():
  return wan_graph("paired")


@pytest.mark.parametrize(
  "edit",
  [
    "image_port",
    "pairing",
    "positions",
    "position_bypass",
    "norm",
    "join_axis",
    "image_end",
    "text_start",
    "image_kv",
    "text_kv",
    "query",
    "key_axes",
    "repeated",
    "scaling",
    "wrong_layer",
    "q_origin",
    "wrong_projection",
    "wrong_norm",
    "value_origin",
    "causal",
    "missing",
  ],
)
def test_wan_image_operands(wan_paired, edit):
  graph = wan_paired.model_copy(deep=True)
  prefix = "blocks.1.attn2."
  positions = find(graph, "image_embedder.pos_embed")
  image = parent(graph, find(graph, prefix + "add_k_proj.weight"))
  text = parent(graph, find(graph, prefix + "to_k.weight"))
  total = parent(graph, find(graph, prefix + "to_out.0.weight"))

  def attention(port):
    node = parent(graph, total, port)
    for _ in range(3):
      node = parent(graph, node)
    return node

  if edit == "image_port":
    graph.inputs[-1].shape = [2, 14, 20]
  elif edit == "pairing":
    parent(graph, positions).attrs["arg_1"] = "[2, 20, 14]"
  elif edit == "positions":
    positions.attrs["alpha"] = "0"
  elif edit == "position_bypass":
    cast = next(n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == positions.id)
    rewire(graph, cast, 0, parent(graph, positions))
  elif edit == "norm":
    join = parent(graph, image)
    rewire(graph, join, 0, find(graph, "image_embedder.ff.net.2.weight"))
  elif edit == "join_axis":
    parent(graph, text).attrs["arg_1"] = "0"
  elif edit == "image_end":
    image.attrs["arg_3"] = "13"
  elif edit == "text_start":
    text.attrs["arg_2"] = "15"
  elif edit in ("image_kv", "text_kv"):
    sdpa = attention(int(edit == "image_kv"))
    rewire(graph, sdpa, 2, parent(graph, sdpa, 1))
  elif edit == "query":
    q = parent(graph, attention(1))
    previous = parent(graph, find(graph, "blocks.0.attn2.to_out.0.weight"))
    rewire(graph, q, 0, parent(graph, parent(graph, previous), 1))
  elif edit == "key_axes":
    parent(graph, attention(1), 1).attrs["arg_1"] = "[0, 1, 2, 3]"
  elif edit == "repeated":
    rewire(graph, total, 1, parent(graph, total))
  elif edit == "scaling":
    total.attrs["alpha"] = "0"
  elif edit == "wrong_layer":
    rewire(
      graph,
      total,
      1,
      parent(graph, parent(graph, find(graph, "blocks.0.attn2.to_out.0.weight")), 1),
    )
  elif edit == "q_origin":
    rewire(
      graph,
      find(graph, prefix + "to_q.weight"),
      0,
      parent(graph, find(graph, "blocks.0.attn2.to_q.weight")),
    )
  elif edit == "wrong_projection":
    find(graph, prefix + "add_v_proj.weight").op = "identity"
  elif edit == "wrong_norm":
    find(graph, prefix + "norm_added_k.weight").op = "identity"
  elif edit == "value_origin":
    rewire(
      graph, find(graph, prefix + "add_v_proj.weight"), 0, find(graph, prefix + "add_k_proj.weight")
    )
  elif edit == "causal":
    attention(0).attrs["is_causal"] = "True"
  else:
    attention(1).op = "opaque"
  expected = "unsupported" if edit == "missing" else "mismatch"
  assert check_paths(graph)["diffusion_conditioning"] == expected


@pytest.fixture(scope="module")
def pixart_graph():
  pytest.importorskip("diffusers")
  from diffusion_numerics import SIZE_CONFIG
  from test_diffusers import _run_prepared

  from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

  prepared = prepare_diffusers_config_dict(
    SIZE_CONFIG.copy(),
    cls_name="PixArtTransformer2DModel",
    batch_size=2,
    seq_len=8,
    fold_layers=False,
  )
  graph = _run_prepared(prepared, batch_size=2, fold_layers=False)
  assert check_paths(graph)["diffusion_conditioning"] == "match"
  assert_renumbering_preserves_paths(graph)
  return graph


@pytest.mark.parametrize("name", ["resolution", "aspect_ratio", "timestep"])
def test_pixart_condition_ports(pixart_graph, name):
  graph = pixart_graph.model_copy(deep=True)
  key = "diffusion_conditioning"
  port = next(t for t in graph.inputs if t.name == name)
  shape, dtype = port.shape, port.dtype
  port.shape = [2, 5]
  assert check_paths(graph)[key] == "mismatch"
  port.shape, port.dtype = shape, "int64"
  assert check_paths(graph)[key] == "mismatch"
  port.dtype = dtype
  assert check_paths(graph)[key] == "match"
  graph.inputs.remove(port)
  assert check_paths(graph)[key] == "unsupported"


@pytest.mark.parametrize(
  "edit",
  [
    "origin",
    "activation",
    "order",
    "axis",
    "layout",
    "alpha",
    "bypass",
    "block",
    "swap_tables",
    "swap_weights",
    "output",
    "projection",
    "missing",
  ],
)
def test_pixart_condition_path(pixart_graph, edit):
  graph = pixart_graph.model_copy(deep=True)
  key = "diffusion_conditioning"
  time = find(graph, "timestep_embedder.linear_2.weight")
  modulation = find(graph, "adaln_single.linear.weight")
  total = parent(graph, parent(graph, modulation))
  join = parent(graph, total, 1)
  if edit == "origin":
    # The ratio and timestep project the same [batch, 256] feature shape.
    ratio = find(graph, "aspect_ratio_embedder.linear_1.weight")
    rewire(graph, ratio, 0, parent(graph, find(graph, "timestep_embedder.linear_1.weight")))
  elif edit == "activation":
    second = find(graph, "resolution_embedder.linear_2.weight")
    rewire(graph, second, 0, parent(graph, parent(graph, second)))
  elif edit == "order":
    # Reverse both edge ports and tensor descriptors to keep the graph consistent.
    join.inputs.reverse()
    for edge in graph.edges:
      if edge.dst_node == join.id:
        edge.dst_port = 1 - edge.dst_port
  elif edit == "axis":
    join.attrs["arg_1"] = "0"
  elif edit == "layout":
    parent(graph, join).attrs["arg_1"] = "[1, -1]"
  elif edit == "alpha":
    total.attrs["alpha"] = "0"
  elif edit == "bypass":
    rewire(graph, parent(graph, modulation), 0, time)
  elif edit in ("block", "swap_tables", "swap_weights"):
    first, second = (find(graph, f"transformer_blocks.{i}.scale_shift_table") for i in range(2))
    if edit == "swap_weights":
      a, b = first.inputs[0], second.inputs[0]
      a.weight_id, b.weight_id = b.weight_id, a.weight_id
    else:
      adds = {parent(graph, n).id: n for n in graph.nodes if n.op == "aten.add.Tensor"}
      if edit == "block":
        adds[second.id].attrs["alpha"] = "0"
      else:
        rewire(graph, adds[second.id], 0, first)
        rewire(graph, adds[first.id], 0, second)
  elif edit == "output":
    scale = find(graph, "scale_shift_table")
    final = next(
      n for n in graph.nodes if n.op == "aten.add.Tensor" and parent(graph, n).id == scale.id
    )
    rewire(graph, parent(graph, parent(graph, final, 1)), 0, time)
  elif edit == "projection":
    find(graph, "aspect_ratio_embedder.linear_2.weight").op = "aten.relu.default"
  else:
    next(n for n in graph.nodes if n.label == "resolution").label = "unknown"
  assert check_paths(graph)[key] == ("unsupported" if edit == "missing" else "mismatch")


@pytest.mark.parametrize("model", ["pixart_graph", "wan_paired"])
@pytest.mark.parametrize("edit", ["bypass", "approximation", "activation", "missing"])
def test_caption_operands(request, model, edit):
  graph = request.getfixturevalue(model).model_copy(deep=True)
  prefix = "caption_projection" if model == "pixart_graph" else "text_embedder"
  last = find(graph, prefix + ".linear_2.weight")
  act = parent(graph, last)
  if edit == "bypass":
    rewire(graph, last, 0, parent(graph, act))
  elif edit == "activation":
    act.op = "aten.relu.default"
  elif edit == "approximation":
    act.attrs["approximate"] = "'none'"
  else:
    last.inputs[1].weight_id = None
  assert check_paths(graph)["diffusion_conditioning"] == (
    "unsupported" if edit == "missing" else "mismatch"
  )


@pytest.fixture(scope="module", params=[True, False])
def flux_graph(request):
  pytest.importorskip("diffusers")
  from diffusion_numerics import FLUX_CONFIG
  from test_diffusers import _run_prepared

  from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

  # Eight image patches and eight text tokens have interchangeable shapes.
  args: dict = {"batch_size": 2 if request.param else 1, "seq_len": 8, "fold_layers": request.param}
  prepared = prepare_diffusers_config_dict(
    dict(FLUX_CONFIG, guidance_embeds=request.param),
    cls_name="FluxTransformer2DModel",
    height=32,
    width=64,
    **args,
  )
  return _run_prepared(prepared, **args)


def test_flux_paths(flux_graph):
  assert check_paths(flux_graph)["diffusion_conditioning"] == "match"
  assert_renumbering_preserves_paths(flux_graph)


@pytest.mark.parametrize("edit", ["q", "k", "v", "axis", "ids", "out", "pooled", "time", "missing"])
def test_flux_operands(flux_graph, edit):
  graph = flux_graph.model_copy(deep=True)
  layer = graph.layer_folding.traced_num_layers // 2 - 1
  prefix = f"transformer_blocks.{layer}.attn"
  if edit in {"q", "k", "v", "axis", "ids"}:
    joins = [
      n
      for n in graph.nodes
      if n.op == "aten.cat.default" and n.namespace.replace("/", ".") == prefix
    ]
    if edit == "ids":
      join = next(n for n in graph.nodes if n.op == "aten.cat.default" and not n.namespace)
    else:
      join = joins[0 if edit == "axis" else "qkv".index(edit)]
    if edit == "axis":
      join.attrs["arg_1"] = "2"
    else:
      a, b = parent(graph, join), parent(graph, join, 1)
      rewire(graph, join, 0, b)
      rewire(graph, join, 1, a)
  elif edit == "out":
    out = find(graph, prefix + ".to_out.0.weight")
    if parent(graph, out).op == "aten.contiguous.default":
      out = parent(graph, out)
    rewire(graph, out, 0, parent(graph, out), 0)
  elif edit == "pooled":
    last = find(graph, "time_text_embed.text_embedder.linear_2.weight")
    rewire(graph, last, 0, parent(graph, parent(graph, last)))
  elif edit == "time":
    scale = next(
      n for n in graph.nodes if n.op == "aten.mul.Tensor" and n.attrs.get("arg_1") == "1000"
    )
    if any(n.label == "guidance" for n in graph.nodes):
      rewire(graph, parent(graph, scale), 0, next(n for n in graph.nodes if n.label == "guidance"))
    else:
      scale.attrs["arg_1"] = "1"
  else:
    next(n for n in graph.nodes if n.label == "timestep").label = "missing"
  assert check_paths(graph)["diffusion_conditioning"] == (
    "unsupported" if edit == "missing" else "mismatch"
  )


def test_missing_block_is_not_a_pass(dense):
  ir = dense.model_copy(deep=True)
  find(ir, "1.self_attn.q_proj.weight").inputs[1].weight_id = None
  assert check_paths(ir)["qkv_rope"] == "unsupported"


@pytest.mark.parametrize(
  "kv,length,kind,count", [(4, 4, "mha", 4), (2, 2, "gqa", 2), (2, 4, "gqa", 2), (1, 4, "mqa", 2)]
)
def test_equal_axes_across_head_groups(kv, length, kind, count):
  import torch
  from attention_mutations import mutations
  from transformers import AutoModelForCausalLM, LlamaConfig

  from llm_dag_tracer import verify

  cfg = LlamaConfig(
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=kv,
    intermediate_size=64,
    num_hidden_layers=1,
    vocab_size=64,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = extract_graph(cfg, batch_size=2, seq_len=length, enrich=False)
  assert verify.attention_geometry(model, graph) == kind
  axes = [(i, g) for fault, i, g in mutations(graph) if fault == "axis"]
  assert len(axes) == count
  for site, changed in axes:
    assert changed.summary == graph.summary
    assert check_paths(changed)["qkv_rope"] == "mismatch", site
    with pytest.raises(ValueError, match="qkv_rope"):
      verify.attention_geometry(model, changed)
    swap = next(n for n in changed.nodes if n.id == site)
    swap.attrs["arg_2"] = "2"
    assert verify.attention_geometry(model, changed) == kind


@pytest.mark.parametrize("fixture", ["pixart_graph", "wan_paired"])
def test_conditioning_phase_operands(request, fixture):
  check_phase_edits(request.getfixturevalue(fixture))


def test_flux_conditioning_phase(flux_graph):
  check_phase_edits(flux_graph)


def test_audio_conditioning_phase(audio_graph):
  check_phase_edits(audio_graph)


def check_phase_edits(original):
  graph = original.model_copy(deep=True)
  key = "diffusion_conditioning"
  assert check_paths(graph)[key] == "match"
  terms = [
    n
    for n in graph.nodes
    if n.op == "aten.sin.default"
    and n.namespace.endswith(("time_proj", "timesteps_proj", "additional_condition_proj"))
  ]
  assert terms
  for term in terms:
    term.op = "aten.cos.default"
    assert check_paths(graph)[key] == "mismatch"
    term.op = "aten.sin.default"
    phase = parent(graph, term)
    saved = phase.attrs.copy()
    phase.attrs["arg_1"] = "0"
    assert check_paths(graph)[key] == "mismatch"
    phase.attrs = saved
    if graph.model.model_type != "StableAudioDiTModel":
      pair = next(n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == term.id)
      reject_rewire(graph, key, pair, 0, parent(graph, pair, 1))
      frequency = parent(graph, parent(graph, phase), 1)
      exponent = parent(graph, parent(graph, frequency))
      args = exponent.attrs.copy()
      exponent.attrs["arg_1"] = "1"
      assert check_paths(graph)[key] == "mismatch"
      exponent.attrs = args
    assert check_paths(graph)[key] == "match"


def test_wan_time_modulation(wan_paired):
  graph = wan_paired.model_copy(deep=True)
  key = "diffusion_conditioning"
  last = find(graph, "time_embedder.linear_2.weight")
  proj = find(graph, "condition_embedder.time_proj.weight")
  for node in (last, proj):
    reject_rewire(graph, key, node, 0, parent(graph, parent(graph, node)))
  table = find(graph, "blocks.1.scale_shift_table")
  vectors = parent(graph, parent(graph, find(graph, "blocks.0.scale_shift_table"), 1))
  for node, field, wrong in ((vectors, "arg_2", "[-1, 6]"), (table, "alpha", "0")):
    saved = node.attrs.copy()
    node.attrs[field] = wrong
    assert check_paths(graph)[key] == "mismatch"
    node.attrs = saved
  graph.inputs[1].dtype = "float32"
  assert check_paths(graph)[key] == "mismatch"
  graph.inputs[1].dtype = "int64"
  assert check_paths(graph)[key] == "match"
  graph.edges.remove(next(e for e in graph.edges if e.dst_node == last.id))
  assert check_paths(graph)[key] == "unsupported"


def test_wan_odd_time_features():
  pytest.importorskip("diffusers")
  from diffusion_numerics import wan_config
  from test_diffusers import _run_prepared

  from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

  prepared = prepare_diffusers_config_dict(
    dict(wan_config("paired"), freq_dim=33),
    cls_name="WanTransformer3DModel",
    height=32,
    width=48,
    num_frames=9,
    seq_len=512,
    dtype_override="bfloat16",
    fold_layers=False,
  )
  graph = _run_prepared(prepared, seq_len=512, fold_layers=False)
  assert check_paths(graph)["diffusion_conditioning"] == "match"
  pad = parent(graph, parent(graph, find(graph, "time_embedder.linear_1.weight")))
  assert pad.op == "aten.pad.default"
  pad.attrs["arg_1"] = "[1, 0, 0, 0]"
  assert check_paths(graph)["diffusion_conditioning"] == "mismatch"


@pytest.mark.parametrize("family", ["olmo", "olmoe"])
@pytest.mark.parametrize("limit", [0.0, 1.25])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_clip_qkv_follows_each_projection(family, limit, mode, monkeypatch):
  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.causal_inventory import full_model

  raw = dict(
    model_type=family,
    architectures=["OlmoForCausalLM" if family == "olmo" else "OlmoeForCausalLM"],
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    clip_qkv=limit,
    **({"num_experts": 4, "num_experts_per_tok": 2} if family == "olmoe" else {}),
  )
  model = full_model(raw).eval()
  graph = trace_model(raw, mode=mode, seq_len=3, cache_len=5, enrich=False)
  clamps = [node for node in graph.nodes if node.op == "aten.clamp_.default"]
  assert len(clamps) == 3
  assert verify.attention_geometry(model, graph) == "gqa"
  assert check_paths(graph)["qkv_rope"] != "match"
  for stale in (None, limit + 1.0, False, -1.0):
    with monkeypatch.context() as patch:
      patch.setitem(vars(model.config), "clip_qkv", stale)
      with pytest.raises(ValueError, match="qkv_rope|clip_qkv"):
        verify.attention_geometry(model, graph)
  with monkeypatch.context() as patch:
    cfg = model.config.__class__.from_dict(dict(raw, clip_qkv=None))
    patch.setattr(model.model.layers[-1].self_attn, "config", cfg)
    with pytest.raises(ValueError, match="clip_qkv"):
      verify.attention_geometry(model, graph)
  for node in clamps:
    view = next(n for n in graph.nodes if any(t.source_node_id == node.id for t in n.inputs))
    for key in ("arg_1", "arg_2"):
      with monkeypatch.context() as patch:
        patch.setitem(node.attrs, key, "9.0")
        with pytest.raises(ValueError, match="qkv_rope"):
          verify.attention_geometry(model, graph)
    rewire(graph, view, 0, parent(graph, node))
    with pytest.raises(ValueError, match="qkv_rope"):
      verify.attention_geometry(model, graph)
    rewire(graph, view, 0, node)
    if family == "olmoe" and parent(graph, node).namespace.endswith("_norm"):
      norm = parent(graph, node)
      projection = find(graph, norm.namespace.split("/")[-1].replace("_norm", "_proj.weight"))
      rewire(graph, node, 0, projection)
      with pytest.raises(ValueError, match="qkv_rope|sources"):
        verify.attention_geometry(model, graph)
      rewire(graph, node, 0, norm)
  assert verify.attention_geometry(model, graph) == "gqa"
  plain = trace_model(dict(raw, clip_qkv=None), mode=mode, seq_len=3, cache_len=5, enrich=False)
  with pytest.raises(ValueError, match="qkv_rope"):
    verify.attention_geometry(model, plain)
  with monkeypatch.context() as patch:
    patch.setattr(model.config, "clip_qkv", None)
    assert verify.attention_geometry(model, plain) == "gqa"
    for node in clamps:
      view = next(n for n in graph.nodes if any(t.source_node_id == node.id for t in n.inputs))
      rewire(graph, view, 0, parent(graph, node))
    # No view consumes a clamp result, but the in-place writes still run.
    with pytest.raises(ValueError, match="qkv_rope"):
      verify.attention_geometry(model, graph)


@pytest.mark.parametrize("family", ["olmo", "olmoe"])
def test_clip_qkv_standalone_rejects_matching_invalid_limits(family):
  from llm_dag_tracer import trace_model

  options = {"num_experts": 4, "num_experts_per_tok": 2} if family == "olmoe" else {}
  graph = trace_model(
    {
      "model_type": family,
      "clip_qkv": 1.0,
      "hidden_size": 32,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "num_hidden_layers": 2,
      "intermediate_size": 64,
      "vocab_size": 64,
      **options,
    },
    seq_len=3,
    enrich=False,
  )
  assert check_paths(graph, clip_qkv=1.0)["qkv_rope"] == "match"
  invalid: tuple = (
    (-1.0, "1.0"),
    (float("inf"), "-inf"),
    (float("nan"), "nan"),
    (True, "-1"),
    (1, "-1"),
    ("1", "-1"),
  )
  for bad, lower in invalid:
    for node in graph.nodes:
      if node.op == "aten.clamp_.default":
        node.attrs.update(arg_1=lower, arg_2=str(bad))
    assert check_paths(graph, clip_qkv=bad)["qkv_rope"] == "mismatch"


@pytest.mark.parametrize(
  "dtype,kernel,fold,granularity",
  [("float32", 4, False, "aten"), ("bfloat16", 2, True, "module"), ("float16", 1, False, "module")],
)
def test_gemma_state_paths(dtype, kernel, fold, granularity):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("recurrent_gemma")
  cfg.conv1d_width, cfg.lru_width = kernel, 48
  graph = trace_model(
    cfg,
    mode="decode",
    batch_size=2,
    cache_len=5,
    dtype=dtype,
    granularity=granularity,
    fold_layers=fold,
    enrich=False,
  )
  path = "recurrent_gemma_state"
  assert check_paths(graph).get(path) == "match"
  assert_renumbering_preserves_paths(graph)
  slots = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}

  def local(op):
    return next(
      n
      for n in graph.nodes
      if n.namespace.startswith("model/layers.0/temporal_block") and n.op == "aten." + op
    )

  cat = local("cat.default")
  reset = local("eq.Scalar")
  state = local("add_.Tensor")
  out = find(graph, "0.temporal_block.linear_out.weight")
  read = parent(graph, out)
  reject_rewire(graph, path, parent(graph, reset), 0, slots["input_ids"])
  keep = parent(graph, parent(graph, parent(graph, state)))
  reject_rewire(graph, path, keep, 1, local("bitwise_not.default"))
  reject_rewire(
    graph, path, parent(graph, cat, 1), 0, find(graph, "0.temporal_block.linear_y.weight")
  )
  reject_rewire(graph, path, state, 1, parent(graph, state))
  reject_rewire(graph, path, read, 0, parent(graph, read, 1))
  reject_rewire(graph, path, read, 1, parent(graph, read))
  reject_rewire(graph, path, local("exp.default"), 0, local("sigmoid.default"))
  reject_rewire(graph, path, slots["present_conv_0"], 0, slots["past_conv_0"])
  reject_rewire(graph, path, slots["present_recurrent_0"], 0, slots["past_recurrent_0"])
  skip = next(n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == out.id)
  reject_rewire(graph, path, skip, 0, parent(graph, skip, 1))
  if not fold:
    past = parent(graph, parent(graph, parent(graph, state), 1))
    second = next(
      n
      for n in graph.nodes
      if n.namespace == "model/layers.1/temporal_block/rg_lru" and n.op == "aten.eq.Scalar"
    )
    reject_rewire(graph, path, second, 0, parent(graph, reset))
    reject_rewire(graph, path, past, 0, slots["past_recurrent_1"])
    reject_rewire(graph, path, cat, 0, slots["past_conv_1"])
    for role in ("conv", "recurrent"):
      reject_rewire(
        graph, path, slots[f"present_{role}_1"], 0, parent(graph, slots[f"present_{role}_0"])
      )
  for node, key, bad in (
    (reset, "arg_1", "1"),
    (local("permute.default"), "arg_1", "[0, 1, 2]"),
    (parent(graph, slots["present_conv_0"]), "arg_2", "0"),
    (parent(graph, state, 1), "arg_1", "float16"),
  ):
    old = node.attrs[key]
    node.attrs[key] = bad
    assert check_paths(graph)[path] == "mismatch"
    node.attrs[key] = old
  edge = next(e for e in graph.edges if e.dst_node == cat.id)
  graph.edges.remove(edge)
  assert check_paths(graph)[path] == "unsupported"
  graph.edges.append(edge)
  assert check_paths(graph)[path] == "match"
  graph.trace.mode = "prefill"
  assert check_paths(graph)[path] == "unsupported"


@pytest.mark.parametrize(
  "dtype,kernel,length,fold",
  [
    ("float32", 4, 3, False),
    ("bfloat16", 2, 6, True),
    ("float16", 1, 3, True),
    ("float32", 1, 1, False),
    ("bfloat16", 4, 1, True),
  ],
)
def test_gemma_prefill_paths(dtype, kernel, length, fold, monkeypatch):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("recurrent_gemma")
  cfg.conv1d_width, cfg.lru_width = kernel, 48
  graph = trace_model(
    cfg,
    seq_len=length,
    batch_size=2,
    dtype=dtype,
    granularity="module" if fold else "aten",
    fold_layers=fold,
    enrich=False,
  )
  path = "recurrent_gemma_prefill"
  assert check_paths(graph).get(path) == "match"
  assert check_paths(graph)["recurrent_gemma_state"] == "unsupported"
  assert_renumbering_preserves_paths(graph)
  site = "model/layers.0/temporal_block/rg_lru"
  local = [n for n in graph.nodes if n.namespace == site]
  reset = next(n for n in local if n.op == "aten.eq.Scalar")
  offset = parent(graph, parent(graph, parent(graph, reset)))
  conv = find(graph, "0.temporal_block.conv_1d.weight")
  y = find(graph, "0.temporal_block.linear_y.weight")
  join = parent(graph, find(graph, "0.temporal_block.linear_out.weight"))
  gates = [n for n in local if n.op == "aten.sigmoid.default"]
  reject_rewire(graph, path, parent(graph, conv), 0, y)
  reject_rewire(graph, path, gates[1], 0, parent(graph, gates[0]))
  reject_rewire(graph, path, join, 0, y)
  edits = [
    (conv, "arg_6", "1"),
    (conv, "arg_4", "[9]"),
    (offset, "arg_1", "1"),
    (reset, "arg_1", "1"),
  ]
  if kernel > 1:
    crop = next(
      n
      for n in graph.nodes
      if n.op == "aten.slice.Tensor" and n.inputs[0].source_node_id == conv.id
    )
    edits.append((crop, "arg_2", "1"))
  writes = [n for n in local if n.op == "aten.copy_.default"]
  if length == 1:
    assert not writes
    reject_rewire(graph, path, join, 0, parent(graph, parent(graph, join)))
    state = next(n for n in local if n.op == "aten.select.int")
    decay = [n for n in local if n.op == "aten.mul.Tensor"][-1]
    reject_rewire(graph, path, state, 0, decay)
    reject_rewire(graph, path, decay, 0, parent(graph, join))
    edge = next(e for e in graph.edges if e.src_node == state.id)
    graph.edges.remove(edge)
    assert check_paths(graph)[path] == "unsupported"
    graph.edges.append(edge)
  else:
    assert len(writes) == length
    shape_source = next(n for n in local if n.op == "aten.select.int")
    reject_rewire(graph, path, shape_source, 0, y)
    first, second = writes[:2]
    reject_rewire(graph, path, second, 1, parent(graph, first, 1))
    reject_rewire(graph, path, second, 0, parent(graph, first))

    def prior(write):
      return parent(graph, parent(graph, parent(graph, parent(graph, write, 1))), 1)

    reject_rewire(graph, path, prior(second), 0, parent(graph, prior(first)))
    reject_rewire(graph, path, prior(writes[-1]), 0, parent(graph, prior(second)))
    update = parent(graph, parent(graph, second, 1))
    edits += [
      (parent(graph, parent(graph, update, 1)), "arg_2", "0"),
      (prior(first), "dtype", "float16"),
    ]
    if dtype == "float32":
      reject_rewire(graph, path, prior(second), 0, parent(graph, first))
    with monkeypatch.context() as change:
      change.setattr(graph, "nodes", [n for n in graph.nodes if n is not second])
      assert check_paths(graph)[path] != "match"
    with monkeypatch.context() as change:
      change.setattr(graph, "nodes", [n for n in graph.nodes if n is not second] + [second])
      assert check_paths(graph)[path] != "match"
    edge = next(e for e in graph.edges if e.dst_node == second.id and e.dst_port == 1)
    graph.edges.remove(edge)
    assert check_paths(graph)[path] == "unsupported"
    graph.edges.append(edge)
  for node, key, bad in edits:
    with monkeypatch.context() as change:
      change.setitem(node.attrs, key, bad)
      assert check_paths(graph)[path] == "mismatch"
  edge = next(e for e in graph.edges if e.dst_node == conv.id)
  graph.edges.remove(edge)
  assert check_paths(graph)[path] == "unsupported"
  graph.edges.append(edge)
  assert check_paths(graph)[path] == "match"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("fold,dtype", [(True, "float16"), (False, "float32"), (True, "bfloat16")])
def test_gemma_residual_paths(mode, fold, dtype, monkeypatch):
  import torch
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.causal_inventory import full_model

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["recurrent", "attention"]
  cfg.intermediate_size = 96
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(
    cfg,
    mode=mode,
    batch_size=2,
    seq_len=6,
    cache_len=3,
    dtype=dtype,
    fold_layers=fold,
    granularity="module" if fold else "aten",
    enrich=False,
  )
  expected = {"modules": 9, "calls": 5 if fold else 9}
  assert verify.normalization_paths(model, graph) == expected

  def reject(node, port, bad):
    original = parent(graph, node, port)
    rewire(graph, node, port, bad)
    with pytest.raises(ValueError, match="normalization|residual"):
      verify.normalization_paths(model, graph)
    rewire(graph, node, port, original)

  table = next(n for n in graph.nodes if "embedding" in n.op.lower())
  scale = find(graph, "model.normalizer")
  first = next(
    n for n in graph.nodes if len(n.inputs) == 2 and n.inputs[1].source_node_id == scale.id
  )
  cast = next(n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == first.id)
  reject(cast, 0, table)
  for i, role in ((0, "linear_x"), (1, "q_proj")):
    temporal, channel = [
      n for n in graph.nodes if n.namespace == f"model/layers.{i}" and n.op == "aten.add.Tensor"
    ]
    reject(temporal, 1, parent(graph, temporal))
    with monkeypatch.context() as change:
      change.setattr(parent(graph, temporal), "op", "opaque")
      with pytest.raises(ValueError, match="residual"):
        verify.normalization_paths(model, graph)
    reject(channel, 1, parent(graph, temporal, 1))
    reject(channel, 0, parent(graph, temporal))
    reject(find(graph, f"{i}.temporal_block.{role}.weight"), 0, first)
    down = find(graph, f"{i}.mlp_block.down_proj.weight")
    product = parent(graph, down)
    act = parent(graph, product)
    reject(product, 1, parent(graph, act))
    reject(act, 0, parent(graph, product, 1))
    reject(parent(graph, act), 0, temporal)
    with monkeypatch.context() as change:
      change.setitem(act.attrs, "approximate", "'none'")
      with pytest.raises(ValueError, match="residual"):
        verify.normalization_paths(model, graph)
  layer = model.model.layers[-1]
  for obj, name, bad in (
    (layer.channel_pre_norm, "eps", 0.01),
    (layer.mlp_block._modules, "act_fn", torch.nn.SiLU()),
    (model.model._buffers, "normalizer", torch.tensor(1.0, dtype=torch.bfloat16)),
    (graph.model, "intermediate_size", 97),
    (graph.layer_folding.mappings[0], "archetype", "sliding_attention|dense"),
  ):
    with monkeypatch.context() as change:
      if isinstance(obj, dict):
        change.setitem(obj, name, bad)
      else:
        change.setattr(obj, name, bad)
      with pytest.raises(ValueError):
        verify.normalization_paths(model, graph)
  edge = next(e for e in graph.edges if e.src_node == scale.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError):
    verify.normalization_paths(model, graph)
  graph.edges.append(edge)
  assert verify.normalization_paths(model, graph) == expected


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "cap,tied,dtype,granularity",
  [
    (30.0, True, "bfloat16", "module"),
    (7.5, False, "float32", "aten"),
    (4.0, True, "float16", "module"),
  ],
)
def test_recurrent_gemma_output_projection(mode, cap, tied, dtype, granularity):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.causal_inventory import full_model

  cfg = tiny_config("recurrent_gemma")
  cfg.tie_word_embeddings, cfg.logits_soft_cap = tied, cap
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(
    cfg, mode=mode, seq_len=5, cache_len=3, dtype=dtype, granularity=granularity, enrich=False
  )
  assert verify.output_projection(model, graph) is tied

  def reject():
    with pytest.raises(ValueError, match=mode + " wrong output projection"):
      verify.output_projection(model, graph)

  logits = next(n for n in graph.nodes if n.label == "logits" and n.kind == "output")
  scaled = parent(graph, logits)
  tanh = parent(graph, scaled)
  divided = parent(graph, tanh)
  head = parent(graph, divided)
  norm = parent(graph, head)
  offset = parent(graph, parent(graph, norm), 1)
  for node in (scaled, divided, offset):
    original = node.attrs["arg_1"]
    node.attrs["arg_1"] = "0.5"
    reject()
    node.attrs["arg_1"] = original
  for node, substitute in ((logits, head), (scaled, divided), (tanh, head)):
    original = parent(graph, node)
    rewire(graph, node, 0, substitute)
    reject()
    rewire(graph, node, 0, original)
  edge = next(e for e in graph.edges if e.dst_node == tanh.id)
  graph.edges.remove(edge)
  reject()
  graph.edges.append(edge)
  for bad in (0.0, -1.0, float("inf"), float("nan"), cap + 1):
    model.config.logits_soft_cap = bad
    reject()
  model.config.logits_soft_cap = cap
  original = model.model.final_norm.eps
  model.model.final_norm.eps = 0.1
  reject()
  model.model.final_norm.eps = original
  final = model.model.final_norm
  model.model.final_norm = None
  reject()
  model.model.final_norm = final
  scale = final.weight
  final.weight = None
  reject()
  final.weight = scale
  weight = next(w for w in graph.weights if w.id == head.inputs[1].weight_id)
  aliases = weight.tied_aliases
  weight.tied_aliases = [] if tied else ["model.embed_tokens.weight"]
  reject()
  weight.tied_aliases = aliases
  if norm.op == "aten.type_as.default":
    previous = parent(graph, norm, 1)
    embedding = next(n for n in graph.nodes if n.op in ("aten.embedding.default", "nn.Embedding"))
    rewire(graph, norm, 1, embedding)
    reject()
    rewire(graph, norm, 1, previous)
  else:
    norm.attrs["arg_1"] = "float64"
    reject()
    norm.attrs["arg_1"] = dtype
  assert verify.output_projection(model, graph) is tied


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("kv,fold,dtype", [(2, True, "bfloat16"), (4, False, "float32")])
def test_gemma_attention_paths(mode, kv, fold, dtype, monkeypatch):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["attention", "recurrent"]
  cfg.num_key_value_heads, cfg.attention_window_size = kv, 6
  graph = trace_model(
    cfg,
    mode=mode,
    batch_size=2,
    seq_len=7,
    cache_len=8,
    dtype=dtype,
    granularity="module" if fold else "aten",
    fold_layers=fold,
    enrich=False,
  )
  path = "qkv_rope"
  assert check_paths(graph)[path] == "match"
  assert_renumbering_preserves_paths(graph)
  slots = {n.label: n for n in graph.nodes if n.kind == "input"}
  call = next(n for n in graph.nodes if "scaled_dot_product_attention" in n.op)
  query = parent(graph, call)
  join = parent(graph, query)
  rotated = parent(graph, join, 1)
  plain = parent(graph, join)
  reject_rewire(graph, path, call, 1, parent(graph, call, 2))
  reject_rewire(graph, path, rotated, 1, parent(graph, plain, 1))
  reject_rewire(graph, path, join, 1, plain)
  reject_rewire(graph, path, query, 1, parent(graph, plain))
  if kv == 4:
    key = parent(graph, call, 1)
    if mode == "prefill":
      reject_rewire(graph, path, call, 0, key)
    else:
      key = parent(graph, key, 1)
    reject_rewire(graph, path, query, 1, parent(graph, key, 1))
  freq = find(graph, "0.temporal_block.rotary_emb.inv_freq")
  phase = next(n for n in graph.nodes if any(t.source_node_id == freq.id for t in n.inputs))
  position = parent(graph, parent(graph, phase))
  if mode == "decode":
    reject_rewire(graph, path, position, 0, slots["input_ids"])
    update = next(
      n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == slots["past_key_0"].id
    )
    reject_rewire(graph, path, update, 0, slots["past_value_0"])
    if not fold:
      reject_rewire(graph, path, update, 0, slots["past_key_2"])
  else:
    with monkeypatch.context() as change:
      change.setitem(parent(graph, parent(graph, position)).attrs, "arg_1", "1")
      assert check_paths(graph)[path] == "mismatch"
  if not fold:
    reject_rewire(graph, path, phase, 1, find(graph, "2.temporal_block.rotary_emb.inv_freq"))
  with monkeypatch.context() as change:
    change.setitem(graph.model.rope_scaling, "partial_rotary_factor", 0.25)
    assert check_paths(graph)[path] == "mismatch"
  with monkeypatch.context() as change:
    change.setattr(graph.layer_folding.mappings[0], "repeat_count", 0)
    assert check_paths(graph)[path] != "match"
  edge = next(e for e in graph.edges if e.src_node == freq.id)
  graph.edges.remove(edge)
  assert check_paths(graph)[path] != "match"
  graph.edges.append(edge)
  assert check_paths(graph)[path] == "match"
