"""Pinned NX-AI/xLSTM-7b declarations and a separate Transformers native control."""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import torch
import transformers
from transformers import AutoModelForCausalLM, xLSTMConfig
from transformers.models.xlstm.configuration_xlstm import external_xlstm
from transformers.models.xlstm.modeling_xlstm import xLSTMCache

from llm_dag_tracer.meta_loader import plan_layer_folding
from llm_dag_tracer.repo_probe import read_indexed_safetensors
from llm_dag_tracer.schema import GraphIR, ModelMetadata, ParamBreakdown, read_json_unique
from llm_dag_tracer.semantics import _Paths
from llm_dag_tracer.tracer import trace_nn_module
from llm_dag_tracer.verify import _compare_inventory

_REPO = "NX-AI/xLSTM-7b"
_REVISION = "9dc507bd0939cf372a4a4f667335651d8e49dddb"
_CONFIG = "e076b6652be700ebedc6a51090eb68b1e19be3db7d6dd62da92b326d9c432f88"
_INDEX = "62aa087973913f6b2d5fb86d8895213d0873167f7fc3f9da68a2fd81589e816a"
_SHARDS = {
  "model-00001-of-00006.safetensors": "9dcd961397fcca3be4f4f47cb8f6cbc355dceca76eb151893efa0a66a1493934",
  "model-00002-of-00006.safetensors": "21e01d4d5a9e95ed3c461da00e0115efc2082a9f0a193f6d0b90326de56eb7be",
  "model-00003-of-00006.safetensors": "24a9199101d443cc807da3a4d7fceef7440785afe5ae5743be1f8ae4aeb1e420",
  "model-00004-of-00006.safetensors": "2a63a18bb97c66f595bdc30a7835904420978ea8e6f5de9ec677bf6ed1bb0f47",
  "model-00005-of-00006.safetensors": "00ea0e04f0f1b5d00939a22e68f5b1edddce86defb4bf6406ebe9a920a5a1301",
  "model-00006-of-00006.safetensors": "804b48417252732a17308c166d6d476f7728331cd9bbf2351e87bde3252771be",
}
_KERNELS = {
  "chunkwise_kernel": "chunkwise--triton_xl_chunk",
  "sequence_kernel": "native_sequence__triton",
  "step_kernel": "triton",
}
_DECLARED = {
  "model_type": "xlstm",
  "architectures": ["xLSTMForCausalLM"],
  "num_blocks": 32,
  "embedding_dim": 4096,
  "num_heads": 8,
  "head_dim": 512,
  "qk_dim_factor": 0.5,
  "v_dim_factor": 1.0,
  "ffn_proj_factor": 2.667,
  "ffn_round_up_to_multiple_of": 64,
  "use_bias": False,
  "add_out_norm": True,
  "weight_mode": "single",
  "gate_soft_cap": 15.0,
  "output_logit_soft_cap": 30.0,
  "norm_eps": 1e-6,
  "eps": 1e-6,
  "tie_word_embeddings": False,
  "vocab_size": 50304,
  "mode": "inference",
  "use_cache": True,
  "return_last_states": True,
  "chunk_size": 64,
  "torch_dtype": "float32",
  "autocast_kernel_dtype": "bfloat16",
  "inference_state_dtype": "float32",
  **_KERNELS,
}


def compare_release(revision: str, raw: bytes | None) -> dict:
  """Locate edits before allowing any defaults from the installed configuration."""
  cfg = read_json_unique(raw) if raw is not None else {}
  if not isinstance(cfg, dict):
    raise TypeError("expected config.json object")
  digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
  issues = {}
  for field, expected in {
    **_DECLARED,
    "hidden_size": _DECLARED["embedding_dim"],
    "num_hidden_layers": _DECLARED["num_blocks"],
  }.items():
    if field not in cfg:
      if field in _DECLARED:
        issues["/" + field] = {"status": "unknown", "expected": expected}
    elif type(cfg[field]) is not type(expected) or cfg[field] != expected:
      issues["/" + field] = {"status": "conflict", "expected": expected, "observed": cfg[field]}
  for name, expected, actual in (("revision", _REVISION, revision), ("sha256", _CONFIG, digest)):
    if actual != expected:
      issues["config.json/" + name] = {
        "status": "unknown" if actual is None else "conflict",
        "expected": expected,
        "observed": actual,
      }
  status = "unknown" if issues else "match"
  if any(i["status"] == "conflict" for i in issues.values()):
    status = "conflict"
  result: dict = {
    "repo": _REPO,
    "revision": revision,
    "sha256": digest,
    "status": status,
    "issues": issues,
    "requested_backend_verified": False,
    "requested_kernels": {k: cfg.get(k) for k in _KERNELS},
  }
  if not issues:
    # mLSTMLayer truncates projected widths. Only FeedForward uses the rounding helper.
    d, h = cfg["embedding_dim"], cfg["num_heads"]
    multiple = cfg["ffn_round_up_to_multiple_of"]
    result.update(
      qk_head_dim=int(d * cfg["qk_dim_factor"]) // h,
      v_head_dim=int(d * cfg["v_dim_factor"]) // h,
      ffn_width=int((d * cfg["ffn_proj_factor"] + multiple - 1) // multiple) * multiple,
      paper_vocab_size=50257,
      vocab_size=cfg["vocab_size"],
    )
  return result


def _layout(cfg, width: int) -> dict[str, tuple[int, ...]]:
  """Single-weight layout in checkpoint names, including both unconditional biases."""
  d, h = cfg.embedding_dim, cfg.num_heads
  q, v = int(d * cfg.qk_dim_factor), int(d * cfg.v_dim_factor)
  block = {
    "norm_mlstm.weight": (d,),
    "norm_ffn.weight": (d,),
    "mlstm_layer.multihead_norm.weight": (v,),
    "mlstm_layer.q.weight": (q, d),
    "mlstm_layer.k.weight": (q, d),
    "mlstm_layer.v.weight": (v, d),
    "mlstm_layer.ogate_preact.weight": (v, d),
    "mlstm_layer.igate_preact.weight": (h, d),
    "mlstm_layer.fgate_preact.weight": (h, d),
    "mlstm_layer.igate_preact.bias": (h,),
    "mlstm_layer.fgate_preact.bias": (h,),
    "mlstm_layer.out_proj.weight": (d, v),
    "ffn.proj_up.weight": (width, d),
    "ffn.proj_up_gate.weight": (width, d),
    "ffn.proj_down.weight": (d, width),
  }
  return {
    "backbone.embeddings.weight": (cfg.vocab_size, d),
    "backbone.out_norm.weight": (d,),
    "lm_head.weight": (cfg.vocab_size, d),
    **{
      f"backbone.blocks.{i}.{name}": shape
      for i in range(cfg.num_blocks)
      for name, shape in block.items()
    },
  }


def _decode_state(paths: _Paths) -> bool:
  """Match the native update and its readout before expanding the folded block."""
  source = paths.source
  prefix = "model.backbone.blocks.0.mlstm_layer."
  q, k, v, incoming, forget, out = (
    paths.by_weight[prefix + name + ".weight"]
    for name in ("q", "k", "v", "igate_preact", "fgate_preact", "out_proj")
  )
  past = [paths.slot("input", f"past_recurrent_0_{i}") for i in range(3)]
  roots = {node.id for node in (q, k, v, incoming, forget, *past)}
  updates = []
  for i, (op, inputs) in enumerate(
    (
      ("aten.add.Tensor", (past[0], past[2], k, v, incoming, forget)),
      ("aten.add.Tensor", (past[1], past[2], k, incoming, forget)),
      ("aten.max.other", (past[2], incoming, forget)),
    )
  ):
    write = source(paths.slot("output", f"present_recurrent_0_{i}"))
    if write.op != "aten.copy_.default" or source(source(write)) is not past[i]:
      return False
    update = source(write, 1)
    # C is also cast for the readout. n and m only have the state cast.
    for _ in range(2 if i == 0 else 1):
      if update.op != "aten.to.dtype":
        return False
      update = source(update)
    if update.op != op or paths.ancestors(update, roots) & roots != {node.id for node in inputs}:
      return False
    updates.append(update)

  # The query must read the same C, n and stabilizer m that the cache receives.
  c, n, m = updates
  read = paths.ancestors(out, roots)
  divide = paths.unique(
    paths.nodes[i]
    for i in read
    if paths.nodes[i].op == "aten.div.Tensor" and len(paths.nodes[i].inputs) == 2
  )
  denom = source(source(divide, 1))
  if denom.op != "aten.add.Tensor" or denom.attrs != {"arg_1": "1e-06"}:
    return False
  maximum = source(denom)
  stops = roots | {node.id for node in updates}
  return (
    maximum.op == "aten.maximum.default"
    and paths.ancestors(source(divide), stops) & stops == {q.id, c.id}
    and paths.ancestors(source(maximum), stops) & stops == {q.id, n.id}
    and source(maximum, 1).op == "aten.exp.default"
    and source(source(maximum, 1)).op == "aten.neg.default"
    and source(source(source(maximum, 1))) is m
    and all(m.id in paths.ancestors(node, roots) for node in (c, n))
  )


class NativeControl:
  """The alternate kernel selection never enters the strict config resolution path."""

  def __init__(self, revision: str, raw: bytes):
    self.report = compare_release(revision, raw)
    if self.report["status"] != "match":
      raise ValueError(f"{_REPO} config.json: {self.report['issues']}")
    if external_xlstm:
      raise ValueError("requires the native Transformers xLSTM backend")
    cfg = xLSTMConfig.from_dict({k: v for k, v in json.loads(raw).items() if k not in _KERNELS})
    if (
      cfg.hidden_size != cfg.embedding_dim
      or cfg.num_hidden_layers != cfg.num_blocks
      or cfg.qk_head_dim != self.report["qk_head_dim"]
      or cfg.v_head_dim != self.report["v_head_dim"]
    ):
      raise ValueError("native xLSTM block or head geometry differs from the release")
    with torch.device("meta"):
      self.model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False).eval()
    task = type(self.model).__name__
    if [task] != cfg.architectures:
      raise ValueError(f"unexpected xLSTM task {task}")
    self.report.update(
      task_class=task,
      transformers=transformers.__version__,
      native_kernels={k: getattr(cfg, k) for k in _KERNELS},
    )
    self._expected = _layout(cfg, self.report["ffn_width"])
    h, q, v = cfg.num_heads, self.report["qk_head_dim"], self.report["v_head_dim"]
    self._states = ((h, q, v), (h, q), (h, 1))
    self._check_parameters()

  def _check_parameters(self):
    params = dict(self.model.named_parameters())
    if set(params) != set(self._expected):
      raise ValueError(
        f"native parameter names differ: {sorted(params.keys() ^ self._expected.keys())}"
      )
    for name, p in params.items():
      if not p.is_meta or p.dtype != torch.float32 or tuple(p.shape) != self._expected[name]:
        raise ValueError(f"native {name}: expected meta FP32 {self._expected[name]}, got {p}")

  def inventory(self, index: Path | None) -> dict:
    if index is None:
      return {"status": "unknown"}
    self._check_parameters()
    data = read_indexed_safetensors(index, index_sha256=_INDEX, shard_digests=_SHARDS)
    tensors = {k: [list(shape), "F32"] for k, shape in self._expected.items()}
    matched = _compare_inventory(data.tensors, tensors, None, None)
    if matched["storage_bytes"] != data.index_total_size:
      raise ValueError("wrong xLSTM index total_size")
    return dict(
      matched,
      index_sha256=_INDEX,
      shards=data.parsed_shards,
      status="mismatch" if matched["issues"] else "matched_inventory",
    )

  def state_bytes(self, cache, batch: int) -> int:
    """Measure C, n and m for every block. The position counter is separate."""
    states = getattr(cache, "rnn_state", None)
    expected = set(range(self.model.config.num_blocks))
    if not isinstance(states, dict) or type(batch) is not int or batch < 1:
      raise ValueError("expected xLSTM state and a positive batch")
    if states.keys() != expected:
      raise ValueError(f"state layer mismatch {sorted(states.keys() ^ expected)}")
    seen = set()
    total = 0
    for layer, group in states.items():
      if not isinstance(group, tuple) or len(group) != 3:
        raise ValueError(f"state {layer} requires C, n and m")
      for name, t, shape in zip(("C", "n", "m"), group, self._states, strict=True):
        if (
          not isinstance(t, torch.Tensor)
          or t.shape != (batch, *shape)
          or t.dtype != torch.float32
          or t.untyped_storage() in seen
        ):
          raise ValueError(f"state {layer}.{name} requires independent FP32 {(batch, *shape)}")
        seen.add(t.untyped_storage())
        total += t.nbytes
    return total

  def _metadata(self) -> ModelMetadata:
    cfg = self.model.config
    return ModelMetadata(
      model_id="local/xlstm-7b-native-control",
      model_type=cfg.model_type,
      architectures=[type(self.model).__name__],
      resolved_class=type(self.model).__name__,
      dtype="float32",
      hidden_size=cfg.hidden_size,
      vocab_size=cfg.vocab_size,
      num_hidden_layers=cfg.num_blocks,
      intermediate_size=self._expected["backbone.blocks.0.ffn.proj_up.weight"][0],
      norm_eps=cfg.norm_eps,
      config_sources={
        **{k: getattr(cfg, k) for k in _KERNELS},
        "tie_word_embeddings": "distinct_parameters",
        "intermediate_size": "derived",
        "hidden_size": "config",
        "num_hidden_layers": "config",
        "vocab_size": "config",
        "norm_eps": "config",
        "dtype": "config",
      },
      layer_types=["mlstm"] * cfg.num_blocks,
    )

  def _check_inventory(self, graph: GraphIR) -> None:
    """Each FP32 parameter of the single-weight block must be consumed exactly once."""
    self._check_parameters()
    depth = len(self.model.backbone.blocks)
    expected = {
      "model." + name: shape
      for name, shape in self._expected.items()
      if not name.startswith("backbone.blocks.") or name.startswith("backbone.blocks.0.")
    }
    weights = {p.id: p for p in graph.weights if p.kind == "param"}
    if len(weights) != len(expected) or len({p.id for p in graph.weights}) != len(graph.weights):
      raise ValueError("wrong xLSTM parameter inventory")
    summary = graph.summary
    hidden = self.model.config.embedding_dim
    table = hidden * self.model.config.vocab_size
    total = sum(math.prod(shape) for shape in self._expected.values())
    traced = sum(math.prod(shape) for shape in expected.values())
    norm = (3 * depth + 1) * hidden
    ffn = 3 * depth * hidden * self._expected["backbone.blocks.0.ffn.proj_up.weight"][0]
    if (
      (summary.full_param_count, summary.full_param_bytes) != (total, total * 4)
      or (summary.traced_param_count, summary.traced_param_bytes) != (traced, traced * 4)
      or summary.active_param_count_incl_embedding != total
      or summary.active_param_count_excl_embedding != total - table
      or summary.param_breakdown
      != ParamBreakdown(
        embedding=table,
        output_head=table,
        norm=norm,
        dense_ffn=ffn,
        attention_or_ssm=total - 2 * table - norm - ffn,
      )
    ):
      raise ValueError("wrong xLSTM folded inventory")
    extent = [1, graph.trace.seq_len]
    for node in graph.nodes:
      owner = node.namespace.replace("/", ".")
      if node.op == "aten.linear.default":
        matrix = expected.get(owner + ".weight")
        if (
          not matrix
          or len(matrix) != 2
          or len(node.inputs) != 2 + (owner + ".bias" in expected)
          or node.inputs[0].shape != [*extent, matrix[1]]
          or len(node.outputs) != 1
          or node.outputs[0].shape != [*extent, matrix[0]]
          or node.inputs[0].dtype != "float32"
          or node.outputs[0].dtype != "float32"
        ):
          raise ValueError(f"invalid xLSTM projection at {owner}")
      for port, t in enumerate(node.inputs):
        if t.role != "weight" and t.weight_id not in weights:
          continue
        p = weights.pop(t.weight_id, None) if t.weight_id is not None else None
        name = owner + (".bias" if port == 2 else ".weight")
        shape = expected.pop(name, None)
        embedding = owner == "model.backbone.embeddings"
        op = (
          "embedding.default"
          if embedding
          else "mul.Tensor"
          if "norm" in owner
          else "linear.default"
        )
        if (
          p is None
          or shape is None
          or p.fqn != name
          or t.name != name
          or p.tied_aliases
          or t.role != "weight"
          or t.source_node_id is not None
          or t.source_output_index is not None
          or t.shape != list(shape)
          or p.shape != t.shape
          or p.numel != math.prod(shape)
          or p.bytes != 4 * p.numel
          or p.dtype != "float32"
          or t.dtype != p.dtype
          or node.op != f"aten.{op}"
          or (port != 0 if embedding else port not in (1, 2))
          or node.repeat_count != (depth if owner.startswith("model.backbone.blocks.") else 1)
        ):
          raise ValueError(f"invalid xLSTM projection or parameter at {name}")
    if weights or expected:
      raise ValueError(f"missing xLSTM projection or parameter {sorted(expected)}")

  def trace(self, mode: Literal["prefill", "decode"]) -> GraphIR:
    """Trace the native control and check it against a full zero-weight forward."""
    if mode not in ("prefill", "decode"):
      raise ValueError("expected prefill or decode")
    self._check_parameters()
    cfg, folding = plan_layer_folding(self.model.config)
    if not folding.folded or len(folding.mappings) != 1:
      raise ValueError("expected one mLSTM block profile")
    n, offset = (8, 0) if mode == "prefill" else (1, 13)
    ids = torch.empty(1, n, dtype=torch.long, device="meta")
    inputs = [ids]
    names = ["input_ids"]
    cache = None
    if offset:
      prompt = torch.empty(1, offset, dtype=torch.long, device="meta")
      cache = self.model(prompt, use_cache=True).cache
      self.state_bytes(cache, 1)
      inputs.extend(t.clone() for t in cache.rnn_state[0])
      names.extend(f"past_recurrent_0_{i}" for i in range(3))
    out = self.model(ids, cache=cache, use_cache=True)
    size = self.state_bytes(out.cache, 1)
    if out.logits.shape != (1, n, cfg.vocab_size) or out.logits.dtype != torch.float32:
      raise ValueError("invalid full native logits")
    metadata = self._metadata()
    graph = trace_nn_module(
      _Folded(cfg, offset),
      tuple(inputs),
      model_id=metadata.model_id,
      metadata=metadata,
      folding=folding,
      mode=mode,
      granularity="aten",
      seq_len=n,
      cache_len=offset,
      input_names=names,
      output_names=["logits", *(f"present_recurrent_0_{i}" for i in range(3))],
    )
    self.check_graph(graph)
    if graph.summary.kv_cache and graph.summary.kv_cache.fixed_state_bytes != size:
      raise ValueError("folded cache differs from full state")
    return graph

  def check_graph(self, graph: GraphIR) -> None:
    """Expand actual linear calls by path and compare them to the full module tree."""
    from transformers.models.xlstm import modeling_xlstm as native

    fold = graph.layer_folding
    cfg = self.model.config
    depth = cfg.num_blocks
    if (
      graph.model != self._metadata()
      or self.report["native_kernels"] != {k: getattr(cfg, k) for k in _KERNELS}
      or graph.trace.transformers_version != transformers.__version__
    ):
      raise ValueError("invalid native xLSTM control identity")
    # Inference captures its callables in partials. Later attribute changes need not affect them.
    for i, block in enumerate(self.model.backbone.blocks):
      dispatch = block.mlstm_layer.mlstm_backend._inference_fn
      args = getattr(dispatch, "keywords", {})
      step = args.get("mlstm_step_kernel")
      sequence = args.get("mlstm_sequence_kernel")
      if (
        getattr(dispatch, "func", None) is not native.wrap_chunkwise_arbitrary_sequence_length
        or args.get("mlstm_chunkwise_kernel") is not native.mlstm_chunkwise_native_autograd
        or getattr(sequence, "func", None) is not native.mlstm_recurrent_sequence_native
        or getattr(step, "func", None) is not native.mlstm_recurrent_step_native
        or any(
          getattr(fn, "keywords", {}).get("dtype_state") != torch.float32 for fn in (step, sequence)
        )
        or args.get("chunk_size") != 64
        or args.get("eps") != _DECLARED["eps"]
        or args.get("return_last_states") is not True
        or args.get("autocast_kernel_dtype") != torch.bfloat16
      ):
        raise ValueError(f"unexpected xLSTM inference kernel at block {i}")
    lengths = {"prefill": (8, 0), "decode": (1, 13)}
    if (graph.trace.seq_len, graph.trace.cache_len) != lengths.get(graph.trace.mode):
      raise ValueError("invalid xLSTM trace lengths")
    if (
      graph.trace.export_strategy == "draft_export"
      or graph.trace.batch_size != 1
      or not graph.trace.fold_layers
      or not fold.folded
      or fold.original_num_layers != depth
      or fold.traced_num_layers != 1
      or len(fold.mappings) != 1
      or fold.mappings[0].traced_layer_idx != 0
      or fold.mappings[0].archetype != "mlstm|dense"
      or fold.mappings[0].repeat_count != depth
      or fold.mappings[0].original_layer_indices != list(range(depth))
    ):
      raise ValueError("invalid native xLSTM folding")
    self._check_inventory(graph)
    summary = graph.summary
    decode = graph.trace.mode == "decode"
    if len(graph.outputs) != 4 or len(graph.inputs) != (4 if decode else 1):
      raise ValueError("wrong xLSTM state count")
    if (
      graph.inputs[0].name != "input_ids"
      or graph.inputs[0].shape != [1, graph.trace.seq_len]
      or graph.inputs[0].dtype != "int64"
      or graph.outputs[0].name != "logits"
      or graph.outputs[0].shape != [1, graph.trace.seq_len, self.model.config.vocab_size]
      or graph.outputs[0].dtype != "float32"
    ):
      raise ValueError("invalid native xLSTM input or logits")
    for prefix, items in (("present", graph.outputs[1:]), ("past", graph.inputs[1:])):
      for i, t in enumerate(items):
        name = f"{prefix}_recurrent_0_{i}"
        if t.name != name or t.shape != [1, *self._states[i]] or t.dtype != "float32":
          raise ValueError(f"invalid state {name}")
    cache = summary.kv_cache
    fixed = depth * 4 * sum(math.prod(s) for s in self._states)
    if decode:
      try:
        valid = _decode_state(_Paths(graph))
      except (KeyError, IndexError):
        valid = False
      if not valid:
        raise ValueError("invalid native xLSTM decode state path")
      if (
        cache is None
        or cache.cache_kind != "linear_state"
        or cache.fixed_state_bytes != fixed
        or cache.total_bytes_per_token
        or cache.total_elems_per_token
        or cache.per_layer_elems_per_token != [0] * depth
      ):
        raise ValueError("expected a fixed xLSTM cache with no token growth")
    elif cache is not None:
      raise ValueError("unexpected prefill cache summary")

  def compare_steps(self) -> dict[int, dict[str, float]]:
    """Compare the native CPU backend on synthetic FP32 projections at the true head widths."""
    backend = self.model.backbone.blocks[0].mlstm_layer.mlstm_backend
    rng = torch.Generator(device="cpu").manual_seed(731)
    chunk = self.model.config.chunk_size
    length = chunk + 1
    h, q, v = self._states[0]

    def draw(*shape):
      return torch.randn(1, h, *shape, generator=rng, dtype=torch.float32, device="cpu") * 0.1

    inputs = (draw(length, q), draw(length, q), draw(length, v), draw(length), draw(length) + 2)
    initial = (draw(q, v), draw(q), draw(1))
    state = initial
    outputs = []
    errors = {}
    for end in range(1, length + 1):
      step, state = backend(*(x[:, :, end - 1 : end] for x in inputs), *state)
      outputs.append(step)
      if end < chunk - 1:
        continue
      seq, final = backend(*(x[:, :, :end] for x in inputs), *initial)
      errors[end] = {}
      for name, a, b in zip(
        ("output", "C", "n", "m"), (seq, *final), (torch.cat(outputs, 2), *state), strict=True
      ):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6, msg=f"native {name} at {end} tokens")
        errors[end][name] = (a - b).abs().max().item()
    return errors


class _Folded(torch.nn.Module):
  """Expose the native cache tensors explicitly at the GraphIR boundary."""

  def __init__(self, cfg, offset: int):
    super().__init__()
    self.offset = offset
    with torch.device("meta"):
      self.model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False).eval()

  def forward(self, ids, *state):
    cache = None
    if self.offset:
      cache = xLSTMCache(self.model.config, 1, dtype=torch.float32, device="meta")
      cache.seqlen_offset.fill_(self.offset)
      # The installed model updates the tuple members in place.
      cache.rnn_state[0] = tuple(t.clone() for t in state)
    out = self.model(ids, cache=cache, use_cache=True)
    return out.logits, *out.cache.rnn_state[0]
