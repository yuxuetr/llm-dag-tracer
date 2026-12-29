"""Independent release, native-only and recurrent controls for NX-AI/xLSTM-7b."""

import json
from copy import copy

import pytest
import torch
from huggingface_hub.errors import StrictDataclassFieldValidationError
from test_sharded_headers import BAMBA, unpack_pair
from transformers import AutoConfig, xLSTMConfig
from transformers.models.xlstm.modeling_xlstm import xLSTMCache

from llm_dag_tracer.meta_loader import classify_param_bucket, plan_layer_folding
from llm_dag_tracer.xlstm import NativeControl, compare_release

REPO = "NX-AI/xLSTM-7b"
REQUESTED = {
  "chunkwise_kernel": "chunkwise--triton_xl_chunk",
  "sequence_kernel": "native_sequence__triton",
  "step_kernel": "triton",
}
NATIVE = {
  "chunkwise_kernel": "chunkwise--native_autograd",
  "sequence_kernel": "native_sequence__native",
  "step_kernel": "native",
}


@pytest.fixture()
def pair(tmp_path):
  return unpack_pair(tmp_path, REPO)


def test_native_config_rejects_all_requested_kernels(pair):
  raw, index, _ = pair
  with pytest.raises(StrictDataclassFieldValidationError, match="chunkwise_kernel"):
    AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  for field, value in REQUESTED.items():
    assert json.loads(raw)[field] == value
    with pytest.raises(StrictDataclassFieldValidationError, match=field):
      xLSTMConfig.from_dict({field: value})


@pytest.mark.parametrize(
  "field,wrong",
  [
    ("head_dim", 256),
    ("num_heads", 16),
    ("num_blocks", 31),
    ("qk_dim_factor", 1.0),
    ("ffn_proj_factor", 2.66),
    ("gate_soft_cap", 30.0),
    ("use_bias", 0),
    ("chunk_size", 32),
    ("weight_mode", "fused"),
    ("inference_state_dtype", "bfloat16"),
    *NATIVE.items(),
  ],
)
def test_release_edits(pair, field, wrong):
  raw, _, lock = pair
  cfg = json.loads(raw)
  original = cfg.pop(field)
  for status in ("unknown", "conflict"):
    edited = json.dumps(cfg).encode()
    result = compare_release(lock["revision"], edited)
    assert set(result["issues"]) == {"config.json/sha256", "/" + field}
    issue = result["issues"]["/" + field]
    assert issue["status"] == status and issue["expected"] == original
    if status == "conflict":
      assert issue["observed"] == wrong
    with pytest.raises(ValueError, match=field):
      NativeControl(lock["revision"], edited)
    cfg[field] = wrong


def test_release_identity(pair, tmp_path):
  raw, _, lock = pair
  revision = lock["revision"]
  assert compare_release(revision, None)["status"] == "unknown"
  with pytest.raises(ValueError, match="revision"):
    NativeControl("a" * 40, raw)
  with pytest.raises(ValueError, match="num_hidden_layers"):
    NativeControl(revision, json.dumps(dict(json.loads(raw), num_hidden_layers=1)).encode())
  neighbor, other, _ = unpack_pair(tmp_path, BAMBA)
  with pytest.raises(ValueError, match="model_type"):
    NativeControl(revision, neighbor)
  control = NativeControl(revision, raw)
  with pytest.raises(ValueError, match="index digest"):
    control.inventory(other)
  assert control.inventory(None)["status"] == "unknown"


def test_native_full_inventory(pair):
  raw, index, lock = pair
  control = NativeControl(lock["revision"], raw)
  report = control.report
  assert report["status"] == "match" and report["issues"] == {}
  assert report["sha256"] == lock["raw_sha256"]
  assert report["requested_kernels"] == REQUESTED and report["native_kernels"] == NATIVE
  assert report["requested_backend_verified"] is False
  assert report["paper_vocab_size"] == 50257 and report["vocab_size"] == 50304
  assert (report["qk_head_dim"], report["v_head_dim"], report["ffn_width"]) == (256, 512, 10944)
  assert (index.parent / "config.json").read_bytes() == raw
  model = control.model
  assert type(model).__name__ == "xLSTMForCausalLM"
  assert model.lm_head.weight is not model.backbone.embeddings.weight
  assert all(t.is_meta and t.dtype == torch.float32 for t in model.parameters())
  assert len(model.backbone.blocks) == 32
  for block in model.backbone.blocks:
    layer = block.mlstm_layer
    assert layer.q.weight.shape == layer.k.weight.shape == (2048, 4096)
    assert layer.v.weight.shape == layer.ogate_preact.weight.shape == (4096, 4096)
    assert layer.igate_preact.bias.shape == layer.fgate_preact.bias.shape == (8,)
    assert layer.ogate_preact.bias is None
    assert isinstance(layer.ogate_act_fn, torch.nn.Sigmoid)
    assert isinstance(block.ffn.act_fn, torch.nn.SiLU)
    assert block.ffn.proj_up_gate.weight.shape == (10944, 4096)
  result = control.inventory(index)
  assert result["status"] == "matched_inventory" and result["issues"] == {}
  assert result["shards"] == 6 and result["matched"] == 483
  assert result["index_sha256"] == lock["header"]["sha256"]
  assert result["unique_params"] == sum(p.numel() for p in model.parameters()) == 6_865_424_896
  assert result["storage_bytes"] == 27_461_699_584
  layer = model.backbone.blocks[31].mlstm_layer
  layer.fgate_preact.bias = None
  with pytest.raises(ValueError, match=r"blocks\.31\.mlstm_layer\.fgate_preact.bias"):
    control.inventory(index)


def test_wrong_header(pair):
  raw, index, lock = pair
  shard = index.parent / max(lock["header"]["shards"])
  data = shard.read_bytes()
  shard.write_bytes(data.replace(b'"F32"', b'"F16"', 1))
  with pytest.raises(ValueError, match="digest"):
    NativeControl(lock["revision"], raw).inventory(index)


@pytest.fixture()
def native(pair):
  raw, _, lock = pair
  return NativeControl(lock["revision"], raw)


def test_native_binding_is_independent_of_report_labels(native):
  graph = native.trace("decode")
  for field, value in (
    ("resolved_class", "Other"),
    ("architectures", ["Other"]),
    ("model_type", "other"),
  ):
    altered = graph.model_copy(update={"model": graph.model.model_copy(update={field: value})})
    with pytest.raises(ValueError, match="identity"):
      native.check_graph(altered)
  bound = native.model.backbone.blocks[-1].mlstm_layer.mlstm_backend._inference_fn.keywords
  for name in (
    "mlstm_step_kernel",
    "mlstm_sequence_kernel",
    "mlstm_chunkwise_kernel",
    "chunk_size",
    "eps",
    "return_last_states",
  ):
    old, bound[name] = bound[name], None
    with pytest.raises(ValueError, match="block 31"):
      native.check_graph(graph)
    bound[name] = old
  settings = bound["mlstm_step_kernel"].keywords
  settings["dtype_state"] = torch.bfloat16
  with pytest.raises(ValueError, match="block 31"):
    native.check_graph(graph)
  settings["dtype_state"] = torch.float32
  native.check_graph(graph)
  native.report["native_kernels"]["step_kernel"] = "triton"
  graph.model.config_sources["step_kernel"] = "triton"
  with pytest.raises(ValueError, match="identity"):
    native.check_graph(graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_native_control_matches_full_inventory(native, mode):
  graph = native.trace(mode)
  for field, bad in (
    ("num_hidden_layers", 31),
    ("intermediate_size", 1),
    ("norm_eps", 1e-2),
    ("layer_types", ["full_attention"] * 32),
    ("num_attention_heads", 8),
    ("dtype", "bfloat16"),
  ):
    edited = graph.model_copy(update={"model": graph.model.model_copy(update={field: bad})})
    with pytest.raises(ValueError, match="identity"):
      native.check_graph(edited)
  projections = {
    n.inputs[1].name.split(".")[-2]: n for n in graph.nodes if n.op == "aten.linear.default"
  }
  q = projections["q"].inputs[1]
  gate = projections["igate_preact"]
  counts = graph.summary.param_breakdown
  assert counts
  for target, field, wrong in (
    (graph.trace, "batch_size", 2),
    (graph.trace, "fold_layers", False),
    (graph.layer_folding.mappings[0], "traced_layer_idx", 1),
    (graph.summary, "traced_param_count", 1),
    (graph.summary, "active_param_count_excl_embedding", 1),
    (graph.weights[0], "bytes", 1),
    (graph.weights[1], "dtype", "float16"),
    (graph.weights[-2], "tied_aliases", [graph.weights[0].fqn]),
    (q, "weight_id", projections["k"].inputs[1].weight_id),
    (q, "weight_id", None),
    (gate, "inputs", [*gate.inputs, gate.inputs[0]]),
    (gate.outputs[0], "shape", [1, graph.trace.seq_len, 7]),
    (gate, "inputs", gate.inputs[:2]),
    (gate, "inputs", [*gate.inputs[:2], projections["fgate_preact"].inputs[2]]),
    (projections["q"], "namespace", projections["k"].namespace),
    (graph.inputs[0], "dtype", "int32"),
  ):
    original = getattr(target, field)
    setattr(target, field, wrong)
    with pytest.raises(ValueError, match="xLSTM"):
      native.check_graph(graph)
    setattr(target, field, original)
  counts.dense_ffn -= 1
  counts.attention_or_ssm += 1
  with pytest.raises(ValueError, match="inventory"):
    native.check_graph(graph)
  counts.dense_ffn += 1
  counts.attention_or_ssm -= 1
  native.check_graph(graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_native_operands_require_their_original_roles(native, mode):
  graph = native.trace(mode)
  for fault in ("substitute", "producer", "unbound", "source", "inventory", "duplicate"):
    edited = graph.model_copy(deep=True)
    forget = next(n for n in edited.nodes if n.op == "aten.log_sigmoid.default")
    counter = next(n for n in edited.nodes if n.op == "aten.detach_.default").inputs[0]
    if fault == "substitute":
      edge = forget.inputs[0]
      edge.role = "constant"
      edge.name = "@" + edge.source_node_id
      edge.source_node_id = edge.source_output_index = None
      edited.edges = [e for e in edited.edges if e.dst_node != forget.id]
    elif fault == "producer":
      forget.outputs[0].role = "constant"
    elif fault == "unbound":
      counter.weight_id = None
    elif fault == "source":
      counter.source_node_id, counter.source_output_index = forget.id, 0
    elif fault == "inventory":
      next(w for w in edited.weights if w.id == counter.weight_id).dtype = "int32"
    else:
      edited.weights.append(edited.weights[-1].model_copy(update={"id": "orphan"}))
    with pytest.raises(ValueError, match="xLSTM"):
      native.check_graph(type(graph).model_validate_json(edited.model_dump_json()))
  native.check_graph(graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_native_intermediate_metadata_follows_the_equations(native, mode):
  graph = native.trace(mode)
  for op in ("log_sigmoid.default", "matmul.default", "mean.dim", "reshape.default", "add_.Tensor"):
    for field, wrong in (("shape", [99, 99]), ("dtype", "float16")):
      edited = graph.model_copy(deep=True)
      node = next(n for n in edited.nodes if n.op == "aten." + op)
      # Keep every occurrence consistent so only independent inference can reject the edit.
      setattr(node.outputs[0], field, wrong)
      for consumer in edited.nodes:
        for t in consumer.inputs:
          if t.source_node_id == node.id:
            setattr(t, field, wrong)
      for edge in edited.edges:
        if edge.src_node == node.id:
          setattr(edge, field, wrong)
      with pytest.raises(ValueError, match=f"result at {node.id}"):
        native.check_graph(edited)
  native.check_graph(graph)


def test_decode_state_sources(native):
  graph = native.trace("decode")
  for fault in ("C", "n", "m", "query", "forget", "epsilon", "missing"):
    edited = graph.model_copy(deep=True)
    nodes = {n.id: n for n in edited.nodes}
    if fault in ("C", "n", "m", "missing"):
      index = ("C", "n", "m", "missing").index(fault) % 3
      output = next(n for n in edited.nodes if n.label == f"present_recurrent_0_{index}")
      if fault == "missing":
        edited.nodes.remove(output)
      else:
        write = nodes[output.inputs[0].source_node_id]
        write.inputs[1] = write.inputs[0]
    elif fault == "query":
      q, k = [n for n in edited.nodes if n.op == "aten.squeeze.dim"][:2]
      q.inputs, k.inputs = k.inputs, q.inputs
    elif fault == "epsilon":
      denom = next(
        n
        for n in edited.nodes
        if n.op == "aten.add.Tensor"
        and nodes[n.inputs[0].source_node_id].op == "aten.maximum.default"
      )
      denom.attrs["arg_1"] = "0"
    else:
      forget = next(n for n in edited.nodes if n.op == "aten.log_sigmoid.default")
      update = next(n for n in edited.nodes if n.op == "aten.max.other")
      forget.inputs[0] = update.inputs[1]
    with pytest.raises(ValueError, match="state path"):
      native.check_graph(edited)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_native_recurrence_follows_each_token(native, mode):
  graph = native.trace(mode)

  def nodes(op):
    return [n for n in graph.nodes if n.op == "aten." + op]

  def reject(target, key, change):
    before = getattr(target, key)
    setattr(target, key, change)
    with pytest.raises(ValueError, match="state path"):
      native.check_graph(graph)
    setattr(target, key, before)

  for op in (
    "log_sigmoid.default",
    "max.other",
    "abs.default",
    "tanh.default",
    "silu.default",
    "sigmoid.default",
  ):
    for node in nodes(op):
      reject(node, "op", "aten.neg.default")
  for node in nodes("mul.Tensor"):
    if node.attrs.get("arg_1") in ("0.0625", "15.0", "30.0"):
      reject(node, "attrs", {"arg_1": "1.0"})
  for node in nodes("add.Tensor"):
    if node.attrs.get("arg_1") == "1e-06":
      reject(node, "attrs", {"arg_1": "0"})
  for node in nodes("sub.Tensor"):
    reject(node, "inputs", node.inputs[::-1])
  for node in nodes("copy_.default"):
    reject(node, "inputs", [node.inputs[0]] * 2)
  reject(nodes("matmul.default")[0].inputs[0], "source_output_index", 1)
  reject(nodes("log_sigmoid.default")[0], "repeat_count", 1)
  reject(nodes("add_.Tensor")[0], "attrs", {"arg_1": "0"})
  if mode == "decode":
    reject(nodes("fill_.Scalar")[0], "attrs", {"arg_1": "12"})
  duplicate = nodes("copy_.default")[0].model_copy(update={"id": "extra_write"})
  reject(graph, "nodes", [*graph.nodes, duplicate])
  if mode == "prefill":
    for node in nodes("select.int"):
      reject(node, "attrs", {"arg_1": "2", "arg_2": str((int(node.attrs["arg_2"]) + 1) % 8)})
    (stack,) = nodes("stack.default")
    reject(stack, "inputs", stack.inputs[::-1])
    # Carrying the previous stabilizer skips the actual final update.
    updates = nodes("max.other")
    final = next(n for n in nodes("to.dtype") if n.inputs[0].source_node_id == updates[-1].id)
    reject(final.inputs[0], "source_node_id", updates[-2].id)
    reject(nodes("zeros.default")[0], "op", "aten.ones.default")
  native.check_graph(graph)


def test_native_states_across_boundary(native):
  errors = native.compare_steps()
  assert set(errors) == {63, 64, 65, 127, 128, 129}
  for case in errors.values():
    assert set(case) == {"output", "C", "n", "m"}
    assert max(case.values()) < 1e-6


def test_every_native_backend_resumes_against_the_fp64_recurrence(native):
  errors = native.compare_continuation()
  assert set(errors) == {63, 64, 129}
  for case in errors.values():
    assert set(case) == {"output", "C", "n", "m"}
    assert max(case.values()) < 1e-6
  assert native.report["requested_backend_verified"] is False


def test_padded_batch_reports_live_backend_and_carried_states(native):
  backend = native.model.backbone.blocks[-1].mlstm_layer.mlstm_backend
  seen = []

  def observe(module, args, result):
    output, state = result
    q, k, v, put, forget, *initial = args
    if seen:
      assert all(x is y for x, y in zip(initial, seen[-1][1], strict=True))
    used = (62, 1, 1, 65)[len(seen)]
    for x in (q, k, v):
      assert not x[:, :, used:].count_nonzero()
    assert (put[:, :, used:] == -25).all() and (forget[:, :, used:] == 25).all()
    seen.append((tuple(output.shape), state))

  with backend.register_forward_hook(observe):
    report = native.compare_padded_batch()
  assert [shape for shape, _ in seen] == [(2, 8, n, 512) for n in (64, 1, 1, 128)]
  assert report["backend"] == "transformers.models.xlstm.modeling_xlstm.xLSTMBackend"
  assert report["block"] == 31 and report["batch"] == 2 and report["device"] == "cpu"
  assert not native.report["requested_backend_verified"]
  assert [(c["tokens"], c["padded_tokens"]) for c in report["calls"]] == [
    (62, 64),
    (1, 1),
    (1, 1),
    (65, 128),
  ]
  for call in report["calls"]:
    assert call["dtypes"] == dict.fromkeys(("output", "C", "n", "m"), "float32")
    assert call["max_abs_error"].keys() == call["dtypes"].keys()
    assert max(call["max_abs_error"].values()) < 1e-6


@pytest.mark.parametrize(
  "fault,site",
  [
    ("rows", "n at 62"),
    ("precision", "C at 62"),
    ("missing", "state at 62"),
    ("padding", "m at 62"),
  ],
)
def test_padded_batch_rejects_bad_handoffs(native, fault, site):
  backend = native.model.backbone.blocks[-1].mlstm_layer.mlstm_backend

  def damage(module, args, result):
    output, (c, n, m) = result
    if fault == "rows":
      return output, (c, n.flip(0), m)
    if fault == "precision":
      return output, (c.half(), n, m)
    return output, (c, n)

  def erase_padding(module, args):
    # Two zero forget logits subtract 2 log(2) from m while C and n remain normalized.
    args[4][:, :, 62:] = 0

  handle = (
    backend.register_forward_pre_hook(erase_padding)
    if fault == "padding"
    else backend.register_forward_hook(damage)
  )
  with handle, pytest.raises(ValueError, match=f"block 31 {site}"):
    native.compare_padded_batch()


@pytest.mark.parametrize(
  "block,port,length", [(1, "output", 63), (2, "C", 1), (3, "n", 65), (31, "m", 65)]
)
def test_native_continuation_checks_late_state_damage(native, block, port, length):
  backend = native.model.backbone.blocks[block].mlstm_layer.mlstm_backend

  def damage(module, args, result):
    output, state = result
    if output.size(2) == length:
      fields = dict(zip(("output", "C", "n", "m"), (output, *state), strict=True))
      if port == "output":
        fields[port][0, 0, 0, 0] = torch.nan
      else:
        fields[port] += 0.01
    return output, state

  with (
    backend.register_forward_hook(damage),
    pytest.raises(ValueError, match=f"block {block} {port}"),
  ):
    native.compare_continuation()


def test_native_kernel_selector_cannot_contradict_the_bound_chunk_function(native):
  backend = native.model.backbone.blocks[-1].mlstm_layer.mlstm_backend
  backend.config = copy(backend.config)
  backend.config.chunkwise_kernel = "parallel--native_autograd"
  with pytest.raises(ValueError, match="block 31.*chunkwise_kernel"):
    native.compare_steps()
  backend.config.chunkwise_kernel = NATIVE["chunkwise_kernel"]
  native.model.config.chunkwise_kernel = "parallel--native_autograd"
  native.report["native_kernels"]["chunkwise_kernel"] = native.model.config.chunkwise_kernel
  with pytest.raises(ValueError, match="block 0.*chunkwise_kernel"):
    native.compare_continuation()


def test_native_steps_require_the_actual_chunk_schedule(native):
  bound = native.model.backbone.blocks[0].mlstm_layer.mlstm_backend._inference_fn.keywords
  bound["chunk_size"] = 32
  with pytest.raises(ValueError, match="block 0"):
    native.compare_steps()
  del bound["chunk_size"]
  with pytest.raises(ValueError, match="block 0"):
    native.compare_steps()
  bound["chunk_size"] = 64
  native.model.config.chunk_size = 32
  with pytest.raises(ValueError, match="chunk_size"):
    native.compare_steps()


@pytest.mark.parametrize(
  "field,bad",
  [
    ("mode", "train"),
    ("inference_state_dtype", "bfloat16"),
    ("autocast_kernel_dtype", "float32"),
    ("eps", 1e-3),
    ("return_last_states", False),
    ("chunk_size", 32),
  ],
)
def test_last_backend_must_match_live_inference_settings(native, field, bad):
  backend = native.model.backbone.blocks[-1].mlstm_layer.mlstm_backend
  backend.config = copy(backend.config)
  setattr(backend.config, field, bad)
  with pytest.raises(ValueError, match=rf"block 31.*{field}"):
    native.compare_steps()


def test_native_step_comparison_requires_full_stack(native):
  del native.model.backbone.blocks[-1]
  with pytest.raises(ValueError, match="32 blocks"):
    native.compare_steps()


def test_native_folding_labels(native):
  _, fold = plan_layer_folding(native.model.config)
  assert fold.mappings[0].archetype == "mlstm|dense"
  assert classify_param_bucket("backbone.blocks.0.mlstm_layer.q.weight") == "attention_or_ssm"
  assert classify_param_bucket("backbone.blocks.0.mlstm_layer.multihead_norm.weight") == "norm"
  assert classify_param_bucket("backbone.blocks.0.ffn.proj_up.weight") == "dense_ffn"


def test_native_cache_needs_independently_writable_state(native):
  cache = xLSTMCache(native.model.config, 2, dtype=torch.float32, device="meta")
  states: dict = cache.rnn_state
  saved = states[31]
  for port, tensor in enumerate(saved):
    for axis, size in enumerate(tensor.shape):
      if size == 1:
        continue
      shape = list(tensor.shape)
      shape[axis] = 1
      broadcast = tensor.new_empty(shape).expand_as(tensor)
      states[31] = (*saved[:port], broadcast, *saved[port + 1 :])
      with pytest.raises(ValueError, match=rf"state 31\.{('C', 'n', 'm')[port]}"):
        native.state_bytes(cache, 2)
    # A contiguous slice may also understate the backing allocation.
    extra = tensor.new_empty((3, *tensor.shape[1:]))[:2]
    states[31] = (*saved[:port], extra, *saved[port + 1 :])
    with pytest.raises(ValueError, match="state 31"):
      native.state_bytes(cache, 2)
  states[31] = saved
  assert native.state_bytes(cache, 2) == 268_961_792


@torch.no_grad()
def test_native_blocks_resume_and_copy_their_own_states(native):
  from torch.utils._python_dispatch import TorchDispatchMode

  cache = xLSTMCache(native.model.config, 2, dtype=torch.float32, device="meta")
  cache.seqlen_offset = torch.zeros(1, dtype=torch.long)
  owners = {t: (i, j) for i, group in cache.rnn_state.items() for j, t in enumerate(group)}
  pending = {}
  writes = []

  class StateWrites(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      if func == torch.ops.aten.copy_.default and args[0] in owners:
        owner = owners[args[0]]
        assert args[1] is pending.pop(owner)
        writes.append(owner)
      return func(*args, **(kwargs or {}))

  def observe(module, args, kwargs, result):
    layer = layers[module]
    for j, (key, state) in enumerate(
      zip(("c_initial", "n_initial", "m_initial"), result[1], strict=True)
    ):
      owner = (layer, j)
      assert owners[kwargs[key]] == owner and owner not in pending
      pending[owner] = state

  layers = {b.mlstm_layer.mlstm_backend: i for i, b in enumerate(native.model.backbone.blocks)}
  assert len(layers) == 32 and len(owners) == 96
  for backend in layers:
    backend.register_forward_hook(observe, with_kwargs=True)
  with StateWrites():
    for length, end in ((63, 63), (1, 64), (65, 129)):
      tokens = torch.empty(2, length, dtype=torch.long, device="meta")
      out = native.model(tokens, cache=cache, use_cache=True)
      assert out.cache is cache and cache.seqlen_offset.item() == end
      assert writes == list(owners.values()) and not pending
      assert native.state_bytes(cache, 2) == 268_961_792
      writes.clear()
  assert native.report["requested_backend_verified"] is False


def test_full_states_and_geometry(native):
  for batch in (1, 2):
    ids = torch.zeros(batch, 8, device="meta", dtype=torch.long)
    first = native.model(ids, use_cache=True)
    assert native.state_bytes(first.cache, batch) == 134_480_896 * batch
    nxt = native.model(ids[:, :1], cache=first.cache, use_cache=True)
    assert nxt.cache is first.cache
    assert native.state_bytes(nxt.cache, batch) == 134_480_896 * batch
    assert nxt.logits.shape == (batch, 1, 50304)
    assert nxt.cache.seqlen_offset.nbytes == 8


@pytest.mark.parametrize(
  "change", ["missing", "dtype", "axis", "shared", "view", "incomplete", "absent"]
)
def test_reject_state_damage(native, change):
  cache = xLSTMCache(native.model.config, 1, dtype=torch.float32, device="meta")
  states: dict = cache.rnn_state
  c, n, m = states[31]
  if change == "missing":
    del states[31]
  elif change == "dtype":
    states[31] = (c, n.bfloat16(), m)
  elif change == "axis":
    states[31] = (c.unsqueeze(2), n, m)
  elif change == "shared":
    states[31] = (c, n, states[0][2])
  elif change == "view":
    states[31] = (c, n, states[0][2].view_as(m))
  elif change == "incomplete":
    states[31] = (c, n)
  else:
    states[31] = (c, None, m)
  with pytest.raises(ValueError, match=r"state.*31"):
    native.state_bytes(cache, 1)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_folded_projections_and_state(native, mode):
  graph = native.trace(mode)
  assert graph.model.model_id == "local/xlstm-7b-native-control"
  assert graph.model.source_revision is None and graph.model.config_sha256 is None
  assert graph.model.config_sources["step_kernel"] == "native"
  assert graph.model.num_key_value_heads is None and graph.model.num_attention_heads is None
  assert graph.trace.mode == mode and graph.trace.export_strategy != "draft_export"
  fold = graph.layer_folding
  assert fold.folded and fold.traced_num_layers == 1 and fold.original_num_layers == 32
  assert fold.mappings[0].archetype == "mlstm|dense"
  assert fold.mappings[0].original_layer_indices == list(range(32))
  linear = [node for node in graph.nodes if node.op == "aten.linear.default"]
  assert len(linear) == 11
  assert sum(node.repeat_count or 1 for node in linear) == 321
  # Two half-width projections, three full-width projections, two scalar gates and SwiGLU.
  projection = 4 * 4096**2 + 16 * (4096 + 1) + 3 * 10944 * 4096
  fixed = 2 * 50304 * 4096 + 4096
  assert graph.summary.traced_param_count == fixed + projection + 3 * 4096
  assert graph.summary.full_param_count == fixed + 32 * (projection + 3 * 4096) == 6_865_424_896
  assert graph.summary.full_param_bytes == 27_461_699_584
  assert graph.summary.param_breakdown.attention_or_ssm == 32 * (4 * 4096**2 + 16 * (4096 + 1))
  assert graph.summary.param_breakdown.other == 0
  assert [o.shape for o in graph.outputs[1:]] == [[1, 8, 256, 512], [1, 8, 256], [1, 8, 1]]
  assert all(o.dtype == "float32" for o in graph.outputs)
  cache = graph.summary.kv_cache
  if mode == "decode":
    assert graph.trace.cache_len == 13 and graph.trace.seq_len == 1
    assert cache and cache.cache_kind == "linear_state"
    assert cache.fixed_state_bytes == 134_480_896
    assert cache.total_bytes_per_token == cache.total_elems_per_token == 0
    assert cache.per_layer_elems_per_token == [0] * 32
    assert [s.shape for s in graph.inputs[1:]] == [s.shape for s in graph.outputs[1:]]
    cache.total_bytes_per_token = 1
    with pytest.raises(ValueError, match="cache"):
      native.check_graph(graph)
    cache.total_bytes_per_token = 0
    graph.inputs[2].dtype = "bfloat16"
    with pytest.raises(ValueError, match="past_recurrent_0_1"):
      native.check_graph(graph)
    graph.inputs[2].dtype = "float32"
  else:
    assert cache is None and len(graph.inputs) == 1 and graph.trace.seq_len == 8
  linear[1].repeat_count = 1
  with pytest.raises(ValueError, match="projection"):
    native.check_graph(graph)
  linear[1].repeat_count = 32
  graph.model.config_sources["step_kernel"] = "triton"
  with pytest.raises(ValueError, match="native"):
    native.check_graph(graph)
  graph.model.config_sources["step_kernel"] = "native"
  graph.trace.cache_len += 1
  with pytest.raises(ValueError, match="length"):
    native.check_graph(graph)
  graph.trace.cache_len -= 1
  graph.outputs.pop()
  with pytest.raises(ValueError, match="state"):
    native.check_graph(graph)


@pytest.mark.parametrize(
  "length,dispatch",
  [
    (1, [("step", 1)]),
    (63, [("sequence", 63)]),
    (64, [("chunkwise", 64)]),
    (65, [("chunkwise", 64), ("sequence", 1)]),
    (127, [("chunkwise", 64), ("sequence", 63)]),
    (128, [("chunkwise", 128)]),
    (129, [("chunkwise", 128), ("sequence", 1)]),
  ],
)
def test_inference_dispatch_and_padding(native, length, dispatch):
  backend = native.model.backbone.blocks[-1].mlstm_layer.mlstm_backend
  bound = backend._inference_fn.keywords
  calls = []

  def observe(kind, kernel):
    def run(**inputs):
      calls.append((kind, inputs["igate"].shape[-1]))
      return kernel(**inputs)

    return run

  for kind in ("chunkwise", "sequence", "step"):
    name = f"mlstm_{kind}_kernel"
    bound[name] = observe(kind, bound[name])

  rng = torch.Generator().manual_seed(172)

  def draw(*dims):
    return torch.randn(1, 2, *dims, generator=rng) * 0.1

  q, k, v = draw(length, 4), draw(length, 4), draw(length, 3)
  i, f = draw(length), draw(length) + 2
  initial = (draw(4, 3), draw(4), draw(1))
  actual, state = backend(q, k, v, i, f, *initial)
  assert calls == dispatch

  # Independent scalar-gate recurrence with Metal's [B,H] stabilizer and FP64 accumulators.
  c, n, m = (t.double() for t in initial)
  m = m.squeeze(-1)
  outputs = []
  for t in range(length):
    query, key, value = (x[:, :, t].double() for x in (q, k, v))
    log_keep = m - torch.log1p(torch.exp(-f[:, :, t].double()))
    incoming = i[:, :, t].double()
    m = torch.maximum(log_keep, incoming)
    keep, put = ((x - m).exp().unsqueeze(-1) for x in (log_keep, incoming))
    n = keep * n + put * key
    c = keep[..., None] * c + (put * key)[..., None] * value[..., None, :]
    query = query / query.size(-1) ** 0.5
    norm = torch.maximum((query * n).sum(-1).abs(), (-m).exp()) + 1e-6
    outputs.append((query[..., None] * c).sum(-2) / norm[..., None])
  reference = (torch.stack(outputs, 2), c, n, m[..., None])
  for result, expected in zip((actual, *state), reference, strict=True):
    torch.testing.assert_close(result, expected.float(), rtol=0, atol=1e-6)

  # The pinned NX-AI wrapper instead sends one padded call for all lengths > 1.
  if length > 1:
    calls.clear()
    pad = (-length) % 64
    padded = [torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (q, k, v)]
    padded.extend(
      torch.nn.functional.pad(x, (0, pad), value=gate) for x, gate in ((i, -25), (f, 25))
    )
    full, final = backend(*padded, *initial)
    assert calls == [("chunkwise", length + pad)]
    for result, expected in zip((full[:, :, :length], *final), reference, strict=True):
      torch.testing.assert_close(result, expected.float(), rtol=0, atol=1e-6)

  assert native.report["requested_backend_verified"] is False
  if length == 129:
    for fill in (None, 25):
      resumed = _resume(backend, (q, k, v, i, f), initial, fill)
      for observed, expected in zip(resumed, reference, strict=True):
        torch.testing.assert_close(observed, expected.float(), rtol=0, atol=1e-6)


def _resume(backend, inputs, initial, fill, *, reset=False):
  carry = initial
  chunks = []
  for left, right in ((0, 63), (63, 64), (64, 129)):
    fields = [x[:, :, left:right] for x in inputs]
    if fill is not None and right - left > 1:
      pad = (left - right) % 64
      q, k, v, i, f = fields
      fields = [torch.nn.functional.pad(x, (0, 0, 0, pad)) for x in (q, k, v)]
      fields.extend(
        torch.nn.functional.pad(x, (0, pad), value=g) for x, g in ((i, -fill), (f, fill))
      )
    if reset and left == 64:
      carry = initial
    result, carry = backend(*fields, *carry)
    chunks.append(result[:, :, : right - left])
  return torch.cat(chunks, 2), *carry


def test_release_width_continuation_against_author_padding(native):
  blocks = native.model.backbone.blocks
  first = blocks[0].mlstm_layer.mlstm_backend
  last = blocks[-1].mlstm_layer.mlstm_backend
  rng = torch.Generator().manual_seed(731)

  def draw(*shape):
    return torch.randn(1, 8, *shape, generator=rng) * 0.1

  inputs = (draw(129, 256), draw(129, 256), draw(129, 512), draw(129), draw(129) + 2)
  initial = (draw(256, 512), draw(256), draw(1))
  output, final = first(*inputs, *initial)
  for fill in (None, 25):
    resumed = _resume(last, inputs, initial, fill)
    for actual, expected in zip(resumed, (output, *final), strict=True):
      torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
  damaged = _resume(last, inputs, initial, 0)
  for actual, expected in zip(damaged, (output, *final), strict=True):
    assert (actual - expected).abs().max() > 1e-6
  restarted = _resume(last, inputs, initial, 25, reset=True)
  assert not torch.allclose(restarted[0][:, :, 64], output[:, :, 64], rtol=0, atol=1e-6)
  assert not native.report["requested_backend_verified"]
