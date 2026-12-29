"""Pinned NX-AI/xLSTM-7b declarations and a separate Transformers native control."""

import hashlib
import json
import math
from collections import defaultdict, deque
from functools import lru_cache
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
_NATIVE_KERNELS = {
  "chunkwise_kernel": "chunkwise--native_autograd",
  "sequence_kernel": "native_sequence__native",
  "step_kernel": "native",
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


@lru_cache(maxsize=256)
def _native_result(name: str, specs: tuple, **attrs) -> tuple[torch.Size, str]:
  """Replay one local equation on meta. Never dispatch an operator named by the report."""
  dtypes = {"float32": torch.float32, "int64": torch.int64}
  tensors = [torch.empty(shape, dtype=dtypes[dtype], device="meta") for shape, dtype in specs]
  args: list = [tensors] if name in ("stack.default", "concatenate.default") else tensors
  kwargs = {}
  for key, value in attrs.items():
    if value == "float32":
      value = torch.float32
    if key.startswith("arg_"):
      args.append(value)
    else:
      kwargs[key] = value
  packet, overload = name.split(".")
  result = getattr(getattr(torch.ops.aten, packet), overload)(*args, **kwargs)
  return result.shape, str(result.dtype).removeprefix("torch.")


def _native_path(graph: GraphIR, cfg) -> None:
  """Follow the native equations by operand, including repeated calls with equal inputs."""
  paths = _Paths(graph)
  calls = defaultdict(deque)
  if len(paths.nodes) != len(graph.nodes):
    raise ValueError("duplicate node")
  # The in-place sequence counter is the only lifted tensor in either export.
  (counter,) = (w for w in graph.weights if w.kind != "param")
  if (
    counter.kind != "constant"
    or counter.shape != [1]
    or counter.dtype != "int64"
    or counter.numel != 1
    or counter.bytes != 8
    or counter.tied_aliases
  ):
    raise ValueError("invalid sequence counter")
  for node in graph.nodes:
    (out,) = node.outputs
    if out.role != "activation" or any(
      x is not None for x in (out.weight_id, out.source_node_id, out.source_output_index)
    ):
      raise ValueError(f"invalid result at {node.id}")
    operands = []
    for port, t in enumerate(node.inputs):
      if t.role == "weight":
        operands.append(t.name)
        continue
      if t.role == "constant":
        if (
          t.weight_id != counter.id
          or t.name != counter.fqn
          or t.dtype != counter.dtype
          or t.shape != counter.shape
          or t.source_node_id is not None
          or t.source_output_index is not None
        ):
          raise ValueError(f"invalid counter at {node.id}")
        operands.append(("constant", t.name))
        continue
      operands.append(("activation", paths.source(node, port).id))
    if node.kind == "op":
      calls[node.op, tuple(operands)].append(node)

  def op(name, *inputs, **attrs):
    matches = calls["aten." + name, inputs]
    if not matches:
      raise ValueError(f"missing {name} on {inputs}")
    node = matches.popleft()
    if node.attrs != {k: str(v) for k, v in attrs.items()}:
      raise ValueError(f"wrong arguments at {node.id}")
    if node.repeat_count != (
      cfg.num_blocks if node.namespace.startswith("model/backbone/blocks.") else 1
    ):
      raise ValueError(f"wrong repeat at {node.id}")
    # The equations consume only checked inputs, parameters and earlier results.
    shape, dtype = _native_result(
      name,
      tuple((tuple(t.shape), t.dtype) for t in node.inputs),
      **{k: tuple(v) if isinstance(v, list) else v for k, v in attrs.items()},
    )
    result = node.outputs[0]
    if tuple(result.shape) != shape or result.dtype != dtype:
      raise ValueError(f"wrong {name} result at {node.id}, expected {list(shape)} {dtype}")
    return ("activation", node.id)

  def cast(x):
    return op("to.dtype", x, arg_1="float32")

  def expand(x, axis):
    return op("unsqueeze.default", x, arg_1=axis)

  def soft_cap(x, limit):
    scaled = op("div.Tensor", x, arg_1=limit)
    return op("mul.Tensor", op("tanh.default", scaled), arg_1=limit)

  def rms(x, weight):
    squared = op("pow.Tensor_Scalar", x, arg_1=2)
    mean = op("mean.dim", squared, arg_1=[-1], arg_2=True)
    inv = op("rsqrt.default", op("add.Tensor", mean, arg_1=cfg.norm_eps))
    return op("mul.Tensor", cast(op("mul.Tensor", x, inv)), weight + ".weight")

  def linear(x, name, *, bias=False):
    weights = [name + ".weight"]
    if bias:
      weights.append(name + ".bias")
    return op("linear.default", x, *weights)

  decode = graph.trace.mode == "decode"
  length = graph.trace.seq_len
  # The sequence counter is mutated in place and is not one of the three returned states.
  name = "lifted_tensor_0" if decode else "model.backbone.lifted_tensor_0"
  offset = op("detach_.default", ("constant", name))
  if decode:
    offset = op("fill_.Scalar", offset, arg_1=graph.trace.cache_len)
  op("add_.Tensor", offset, arg_1=length)
  block = "model.backbone.blocks.0."
  layer = block + "mlstm_layer."
  ports = []
  for t in graph.inputs:
    node = paths.slot("input", t.name)
    if node.outputs != [t] or node.inputs:
      raise ValueError(f"invalid input {t.name}")
    ports.append(("activation", node.id))
  residual = cast(op("embedding.default", "model.backbone.embeddings.weight", ports[0]))
  x = rms(residual, block + "norm_mlstm")

  def heads(name, gate=False):
    proj = linear(x, layer + name, bias=gate)
    if gate:
      proj = soft_cap(proj, cfg.gate_soft_cap)
    else:
      proj = op("reshape.default", proj, arg_1=[1, length, cfg.num_heads, -1])
    split = op("transpose.int", proj, arg_1=1, arg_2=2)
    return split if decode else op("contiguous.default", split)

  qkv = [heads(name) for name in ("q", "k", "v")]
  gates = [heads(name, True) for name in ("igate_preact", "fgate_preact")]
  initial = [
    op("zeros.default", arg_0=t.shape, dtype="float32", device="meta", pin_memory=False)
    for t in graph.outputs[1:]
  ]
  states = ports[1:] if decode else [cast(zero) for zero in initial]
  destinations = [cast(state) for state in states]
  reads = []
  for time in range(length):
    if decode:
      q, k, v = (op("squeeze.dim", s, arg_1=2) for s in qkv)
      incoming, forget = gates
    else:
      q, k, v = (op("select.int", s, arg_1=2, arg_2=time) for s in qkv)
      incoming, forget = (expand(op("select.int", s, arg_1=2, arg_2=time), 2) for s in gates)
    c, n, m = map(cast, states) if time else destinations
    log_f = op("log_sigmoid.default", forget)
    peak = op("max.other", op("add.Tensor", log_f, m), incoming)
    keep = op("exp.default", op("sub.Tensor", op("add.Tensor", log_f, m), peak))
    put = op("exp.default", op("sub.Tensor", incoming, peak))
    query = op("mul.Tensor", q, arg_1=cfg.qk_head_dim**-0.5)
    outer = op("matmul.default", expand(k, 3), expand(v, 2))
    c = cast(
      op(
        "add.Tensor", op("mul.Tensor", expand(keep, 3), c), op("mul.Tensor", expand(put, 3), outer)
      )
    )
    n = op("add.Tensor", op("mul.Tensor", keep, n), op("mul.Tensor", put, k))
    numerator = op("squeeze.dim", op("matmul.default", expand(query, 2), c), arg_1=2)
    dot = op("squeeze.dim", op("matmul.default", expand(query, 2), cast(expand(n, 3))), arg_1=2)
    floor = op("exp.default", op("neg.default", peak))
    scale = op("maximum.default", op("abs.default", dot), floor)
    denominator = op("add.Tensor", scale, arg_1=cfg.eps)
    reads.append(cast(op("div.Tensor", cast(numerator), cast(denominator))))
    states = [cast(c), cast(n), cast(peak)]

  if decode:
    h = expand(reads[0], 2)
  else:
    h = op("concatenate.default", op("stack.default", *reads, arg_1=-2), arg_1=2)
  h = cast(op("transpose.int", h, arg_1=1, arg_2=2))
  centered = op("sub.Tensor", h, op("mean.dim", h, arg_1=[-1], arg_2=True))
  variance = op("var.dim", h, arg_1=[-1], arg_2=False, arg_3=True)
  inv = op("rsqrt.default", op("add.Tensor", variance, arg_1=cfg.norm_eps))
  normalized = op("reshape.default", cast(op("mul.Tensor", centered, inv)), arg_1=[1, length, -1])
  weighted = op("mul.Tensor", normalized, layer + "multihead_norm.weight")
  gate = op("sigmoid.default", linear(x, layer + "ogate_preact"))
  gated = op("mul.Tensor", gate, op("reshape.default", weighted, arg_1=[1, length, -1]))
  residual = cast(op("add.Tensor", residual, linear(gated, layer + "out_proj")))
  ff = rms(residual, block + "norm_ffn")
  up = linear(ff, block + "ffn.proj_up")
  activated = op("silu.default", linear(ff, block + "ffn.proj_up_gate"))
  down = linear(op("mul.Tensor", activated, up), block + "ffn.proj_down")
  tail = rms(cast(op("add.Tensor", residual, down)), "model.backbone.out_norm")
  logits = soft_cap(cast(linear(cast(tail), "model.lm_head")), cfg.output_logit_soft_cap)
  writes = [op("copy_.default", dst, src) for dst, src in zip(destinations, states, strict=True)]
  if any(calls.values()):
    raise ValueError("unexpected native operation")
  for t, expected in zip(graph.outputs, (logits, *writes), strict=True):
    node = paths.slot("output", t.name)
    if (
      node.outputs != [t]
      or len(node.inputs) != 1
      or ("activation", paths.source(node).id) != expected
    ):
      raise ValueError(f"wrong output {t.name}")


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
    """Measure the native cache's compact C, n and m allocations, excluding the counter."""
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
          # In-place updates need a writable slot per element. nbytes alone
          # counts broadcasts repeatedly and omits unused storage in slices.
          or not t.is_contiguous()
          or t.untyped_storage().nbytes() != t.nbytes
          or t.untyped_storage() in seen
        ):
          raise ValueError(
            f"state {layer}.{name} requires independent compact FP32 {(batch, *shape)}"
          )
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
    self._check_dispatch()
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

  def _check_dispatch(self) -> None:
    from transformers.models.xlstm import modeling_xlstm as native

    cfg = self.model.config
    blocks = self.model.backbone.blocks
    depth = _DECLARED["num_blocks"]
    if len(blocks) != depth or cfg.num_blocks != depth or cfg.num_hidden_layers != depth:
      raise ValueError(f"native xLSTM requires {depth} blocks")
    settings = {
      field: _DECLARED[field]
      for field in (
        "mode",
        "chunk_size",
        "return_last_states",
        "eps",
        "inference_state_dtype",
        "autocast_kernel_dtype",
      )
    }
    settings.update(_NATIVE_KERNELS)
    # Inference captures its callables in partials. Later attribute changes need not affect them.
    for i, block in enumerate(blocks):
      backend = block.mlstm_layer.mlstm_backend
      # The backend reads its own mode before deciding whether to use the partial.
      for field, expected in settings.items():
        for config in (cfg, backend.config):
          observed = getattr(config, field, None)
          if type(observed) is not type(expected) or observed != expected:
            raise ValueError(f"unexpected xLSTM block {i} {field}")
      dispatch = backend._inference_fn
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
        or type(args.get("chunk_size")) is not int
        or args["chunk_size"] != cfg.chunk_size
        or args.get("eps") != _DECLARED["eps"]
        or args.get("return_last_states") is not True
        or args.get("autocast_kernel_dtype") != torch.bfloat16
      ):
        raise ValueError(f"unexpected xLSTM inference kernel at block {i}")

  def check_graph(self, graph: GraphIR) -> None:
    """Expand actual linear calls by path and compare them to the full module tree."""
    fold = graph.layer_folding
    cfg = self.model.config
    depth = cfg.num_blocks
    if (
      graph.model != self._metadata()
      or self.report["native_kernels"] != {k: getattr(cfg, k) for k in _KERNELS}
      or graph.trace.transformers_version != transformers.__version__
    ):
      raise ValueError("invalid native xLSTM control identity")
    self._check_dispatch()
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
    try:
      _native_path(graph, cfg)
    except (KeyError, IndexError, ValueError) as exc:
      raise ValueError(f"invalid native xLSTM {graph.trace.mode} state path: {exc}") from exc
    if decode:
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

  def _cpu_inputs(self, batch: int = 1):
    self._check_dispatch()
    rng = torch.Generator(device="cpu").manual_seed(731)
    chunk = self.model.config.chunk_size
    length = 2 * chunk + 1
    h, q, v = self._states[0]

    def draw(*shape):
      return torch.randn(batch, h, *shape, generator=rng, dtype=torch.float32, device="cpu") * 0.1

    inputs = (draw(length, q), draw(length, q), draw(length, v), draw(length), draw(length) + 2)
    initial = (draw(q, v), draw(q), draw(1))
    return inputs, initial

  def compare_steps(self) -> dict[int, dict[str, float]]:
    """Compare the first native CPU backend with its own token-by-token execution."""
    inputs, initial = self._cpu_inputs()
    backend = self.model.backbone.blocks[0].mlstm_layer.mlstm_backend
    chunk = self.model.config.chunk_size
    length = inputs[0].size(2)
    state = initial
    outputs = []
    errors = {}
    for end in range(1, length + 1):
      step, state = backend(*(x[:, :, end - 1 : end] for x in inputs), *state)
      outputs.append(step)
      if abs(end - chunk) > 1 and abs(end - 2 * chunk) > 1:
        continue
      seq, final = backend(*(x[:, :, :end] for x in inputs), *initial)
      errors[end] = {}
      for name, a, b in zip(
        ("output", "C", "n", "m"), (seq, *final), (torch.cat(outputs, 2), *state), strict=True
      ):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6, msg=f"native {name} at {end} tokens")
        errors[end][name] = (a - b).abs().max().item()
    return errors

  @staticmethod
  def _reference(inputs, initial, ends):
    q, k, v, incoming, forget = (x.double() for x in inputs)
    c, n, m = (x.double() for x in initial)
    reference = {}
    start = 0
    for end in ends:
      rows = []
      for t in range(start, end):
        # Log-domain gates keep the recurrent update stable without a kernel call.
        keep_log = m - torch.log1p(torch.exp(-forget[:, :, t, None]))
        put_log = incoming[:, :, t, None]
        m = torch.maximum(keep_log, put_log)
        keep = (keep_log - m).exp()
        key = (put_log - m).exp() * k[:, :, t]
        c = keep[..., None] * c + key[..., None] * v[:, :, t, None, :]
        n = keep * n + key
        query = q[:, :, t] / math.sqrt(q.size(-1))
        scale = torch.maximum((query * n).sum(-1, keepdim=True).abs(), (-m).exp())
        rows.append((query[..., None] * c).sum(-2) / (scale + _DECLARED["eps"]))
      reference[end] = (torch.stack(rows, dim=2), c, n, m)
      start = end
    return reference

  @staticmethod
  def _errors(block, end, output, carry, expected, padding=0) -> dict[str, float]:
    if not isinstance(carry, (tuple, list)) or len(carry) != 3:
      raise ValueError(f"xLSTM block {block} state at {end} tokens requires C, n and m")
    errors = {}
    for name, actual, target in zip(
      ("output", "C", "n", "m"), (output, *carry), expected, strict=True
    ):
      site = f"xLSTM block {block} {name} at {end} tokens"
      shape = list(target.shape)
      if name == "output":
        shape[2] += padding
      if (
        not isinstance(actual, torch.Tensor)
        or actual.device != target.device
        or list(actual.shape) != shape
        or actual.dtype != torch.float32
      ):
        raise ValueError(f"{site} requires CPU FP32 {shape}")
      if name == "output" and padding:
        actual = actual[:, :, :-padding]
      delta = (actual.double() - target).abs().max().item()
      if not math.isfinite(delta) or delta > 1e-6:
        raise ValueError(f"{site} differs from FP64 recurrence by {delta}")
      errors[name] = delta
    return errors

  def compare_continuation(self) -> dict[int, dict[str, float]]:
    """Compare each native backend with the same FP64 recurrence, including resumed states."""
    inputs, initial = self._cpu_inputs()
    chunk = self.model.config.chunk_size
    reference = self._reference(inputs, initial, (chunk - 1, chunk, inputs[0].size(2)))

    errors = {end: {} for end in reference}
    for i, block in enumerate(self.model.backbone.blocks):
      backend = block.mlstm_layer.mlstm_backend
      carry = initial
      start = 0
      for end, expected in reference.items():
        output, carry = backend(*(x[:, :, start:end] for x in inputs), *carry)
        for name, delta in self._errors(i, end, output, carry, expected).items():
          errors[end][name] = max(errors[end].get(name, 0.0), delta)
        start = end
    return errors

  def compare_padded_batch(self) -> dict:
    """Emulate the publisher's padding with the native CPU backend, never the Triton kernels."""
    inputs, carry = self._cpu_inputs(batch=2)
    block = len(self.model.backbone.blocks) - 1
    backend = self.model.backbone.blocks[block].mlstm_layer.mlstm_backend
    chunk = self.model.config.chunk_size
    ends = (chunk - 2, chunk - 1, chunk, inputs[0].size(2))
    calls = []
    start = 0
    for end, expected in self._reference(inputs, carry, ends).items():
      length = end - start
      padding = 0 if length == 1 else -length % chunk
      fields = [x[:, :, start:end] for x in inputs]
      if padding:
        pad = torch.nn.functional.pad
        fields = [pad(x, (0, 0, 0, padding)) for x in fields[:3]] + [
          pad(fields[3], (0, padding), value=-25),
          pad(fields[4], (0, padding), value=25),
        ]
      output, carry = backend(*fields, *carry)
      # The wrapper trims output positions but carries the state after the entire padded call.
      errors = self._errors(block, end, output, carry, expected, padding)
      calls.append(
        {
          "tokens": length,
          "padded_tokens": output.size(2),
          "dtypes": {
            name: str(t.dtype).removeprefix("torch.")
            for name, t in zip(errors, (output, *carry), strict=True)
          },
          "max_abs_error": errors,
        }
      )
      start = end
    return {
      "backend": f"{type(backend).__module__}.{type(backend).__name__}",
      "block": block,
      "batch": inputs[0].size(0),
      "device": str(inputs[0].device),
      "calls": calls,
    }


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
