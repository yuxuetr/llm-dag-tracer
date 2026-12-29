"""Independent checks for the pinned Apple OpenELM-270M release."""

import hashlib
import math
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm, rotate_half

from llm_dag_tracer.schema import (
  GraphIR,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  OpNode,
  TraceMode,
  read_json_unique,
)
from llm_dag_tracer.semantics import _Paths
from llm_dag_tracer.tracer import trace_nn_module
from llm_dag_tracer.verify import compare_header

_REPO = "apple/OpenELM-270M"
_REVISION = "e2b9003235d55a404567faf06e74883081c65e65"
_CONFIG = "5b3dc45252114c1917555f89b0870000b5741d4a022c747a6861e8c296b279df"
_HEADER = "7a104a07e135459f3d09191db9afb13ebb639030903bb3166997be1536ee62ce"
_DEPTH, _DIM, _HEAD, _GROUPS, _VOCAB = 16, 1280, 64, 4, 32000
_DIVISOR, _CONTEXT = 256, 2048


def _width(value: float, divisor: int) -> int:
  # Apple's make_divisible rounds ties up and limits the loss to 10%.
  nearest = max(1, int(value + divisor / 2) // divisor) * divisor
  return nearest + divisor if nearest < 0.9 * value else nearest


def _preset() -> dict:
  # Equation 1, with the 270M endpoints and the author's two-decimal interpolation.
  factors = [round(0.5 + 0.5 * i / (_DEPTH - 1), 2) for i in range(_DEPTH)]
  queries = [_width(m * _DIM, _HEAD * _GROUPS) // _HEAD for m in factors]
  return {
    "model_type": "openelm",
    "architectures": ["OpenELMForCausalLM"],
    "auto_map": {
      "AutoConfig": "configuration_openelm.OpenELMConfig",
      "AutoModelForCausalLM": "modeling_openelm.OpenELMForCausalLM",
    },
    "num_transformer_layers": _DEPTH,
    "model_dim": _DIM,
    "vocab_size": _VOCAB,
    "num_gqa_groups": _GROUPS,
    "head_dim": _HEAD,
    "qkv_multipliers": [0.5, 1.0],
    "num_query_heads": queries,
    "num_kv_heads": [q // _GROUPS for q in queries],
    "ffn_multipliers": [round(0.5 + 3.5 * i / (_DEPTH - 1), 2) for i in range(_DEPTH)],
    "ffn_dim_divisor": _DIVISOR,
    "ffn_with_glu": True,
    "normalize_qk_projections": True,
    "normalization_layer_name": "rms_norm",
    "activation_fn_name": "swish",
    "share_input_output_layers": True,
    "rope_freq_constant": 10000,
    "rope_max_length": 4096,
    "max_context_length": _CONTEXT,
    "torch_dtype": "float32",
    "use_cache": True,
  }


def _layout(cfg: dict) -> tuple[list[dict], dict[str, tuple[list[int], str]]]:
  layers = []
  # OpenELMForCausalLM applies F.linear with the input table. There is no lm_head tensor.
  tensors = {
    "transformer.token_embeddings.weight": ([_VOCAB, _DIM], "F32"),
    "transformer.norm.weight": ([_DIM], "F32"),
  }
  for i, (q, kv, multiplier) in enumerate(
    zip(cfg["num_query_heads"], cfg["num_kv_heads"], cfg["ffn_multipliers"], strict=True)
  ):
    rows = (q + 2 * kv) * _HEAD
    width = _width(multiplier * _DIM, _DIVISOR)
    shapes = {
      "attn.qkv_proj": [rows, _DIM],
      "attn.out_proj": [_DIM, q * _HEAD],
      "attn.q_norm": [_HEAD],
      "attn.k_norm": [_HEAD],
      "ffn.proj_1": [2 * width, _DIM],
      "ffn.proj_2": [_DIM, width],
      "attn_norm": [_DIM],
      "ffn_norm": [_DIM],
    }
    for key, shape in shapes.items():
      tensors[f"transformer.layers.{i}.{key}.weight"] = (shape, "F32")
    layers.append(
      {
        "query_heads": q,
        "kv_heads": kv,
        "qkv_rows": rows,
        "ffn_width": width,
        "parameters": sum(map(math.prod, shapes.values())),
      }
    )
  return layers, tensors


def compare_release(revision: str, raw: bytes | None, header: bytes | None) -> dict:
  """Check raw declarations by position and the unprefixed JSON header independently."""
  cfg = read_json_unique(raw) if raw is not None else {}
  if not isinstance(cfg, dict):
    raise TypeError("expected config.json object")
  digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
  header_digest = hashlib.sha256(header).hexdigest() if header is not None else None
  issues = {}
  missing = object()

  def check(path, expected, actual):
    if actual is missing:
      issues[path] = {"status": "unknown", "expected": expected}
    elif isinstance(expected, dict) and isinstance(actual, dict):
      for key, value in expected.items():
        check(f"{path}/{key}", value, actual.get(key, missing))
      for key in sorted(actual.keys() - expected.keys()):
        issues[f"{path}/{key}"] = {"status": "conflict", "observed": actual[key]}
    elif isinstance(expected, list) and isinstance(actual, list):
      for i in range(max(len(expected), len(actual))):
        if i >= len(expected):
          issues[f"{path}/{i}"] = {"status": "conflict", "observed": actual[i]}
        else:
          check(f"{path}/{i}", expected[i], actual[i] if i < len(actual) else missing)
    elif type(actual) is not type(expected) or actual != expected:
      issues[path] = {"status": "conflict", "expected": expected, "observed": actual}

  check("config.json/revision", _REVISION, revision)
  check("config.json/sha256", _CONFIG, digest or missing)
  check("model.safetensors/header_sha256", _HEADER, header_digest or missing)
  preset = _preset()
  for field, value in preset.items():
    check("/" + field, value, cfg.get(field, missing))
  # An edited config must not redefine the reference for the checkpoint.
  layers, tensors = _layout(preset if issues else cfg)
  inventory = compare_header(header, tensors) if header is not None else None
  status = "unknown" if issues else "match"
  if any(i["status"] == "conflict" for i in issues.values()) or (inventory and inventory["issues"]):
    status = "conflict"
  result = {
    "repo": _REPO,
    "revision": revision,
    "sha256": digest,
    "raw_header_sha256": header_digest,
    "issues": issues,
    "status": status,
    "inventory": inventory,
  }
  if status == "match":
    result.update(layers=layers, shared_embedding=cfg["share_input_output_layers"])
  return result


class _Attention(nn.Module):
  inv_freq: torch.Tensor

  def __init__(self, q: int, kv: int):
    super().__init__()
    self.q, self.kv = q, kv
    self.qkv_proj = nn.Linear(_DIM, (q + 2 * kv) * _HEAD, bias=False)
    self.out_proj = nn.Linear(q * _HEAD, _DIM, bias=False)
    self.q_norm = LlamaRMSNorm(_HEAD, eps=1e-6)
    self.k_norm = LlamaRMSNorm(_HEAD, eps=1e-6)
    # Apple's FP32 reciprocal order matters at long positions.
    freq = 1.0 / (10000 ** (torch.arange(0, _HEAD, 2, dtype=torch.float32) / _HEAD))
    self.register_buffer("inv_freq", freq, persistent=False)

  def forward(self, x, mask, past):
    b, n, _ = x.shape
    fused = self.qkv_proj(x).view(b, n, -1, _HEAD).transpose(1, 2)
    q, k, v = fused.split((self.q, self.kv, self.kv), dim=1)
    q, k = self.q_norm(q), self.k_norm(k)
    if past:
      k = torch.cat((past[0], k), dim=2)
      v = torch.cat((past[1], v), dim=2)
    # Apple caches normalized keys before RoPE and before GQA expansion.
    positions = torch.arange(k.shape[2], device=k.device, dtype=k.dtype)
    angles = torch.outer(positions, self.inv_freq).repeat(1, 2)
    cos, sin = angles.cos(), angles.sin()
    q = q * cos[-n:] + rotate_half(q) * sin[-n:]
    rotated = k * cos + rotate_half(k) * sin
    out = F.scaled_dot_product_attention(
      q, rotated.repeat_interleave(_GROUPS, 1), v.repeat_interleave(_GROUPS, 1), attn_mask=mask
    )
    return self.out_proj(out.transpose(1, 2).reshape(b, n, -1)), k, v


class _FFN(nn.Module):
  def __init__(self, width):
    super().__init__()
    self.proj_1 = nn.Linear(_DIM, 2 * width, bias=False)
    self.proj_2 = nn.Linear(width, _DIM, bias=False)

  def forward(self, x):
    gate, up = self.proj_1(x).chunk(2, dim=-1)
    return self.proj_2(F.silu(gate) * up)


class _Block(nn.Module):
  def __init__(self, profile, attention_only):
    super().__init__()
    self.attn = _Attention(profile["query_heads"], profile["kv_heads"])
    self.attention_only = attention_only
    if not attention_only:
      self.attn_norm = LlamaRMSNorm(_DIM, eps=1e-6)
      self.ffn_norm = LlamaRMSNorm(_DIM, eps=1e-6)
      self.ffn = _FFN(profile["ffn_width"])

  def forward(self, x, mask, past):
    if self.attention_only:
      return self.attn(x, mask, past)
    y, k, v = self.attn(self.attn_norm(x), mask, past)
    x = x + y
    return x + self.ffn(self.ffn_norm(x)), k, v


class _Decoder(nn.Module):
  causal_mask: torch.Tensor

  def __init__(self, profiles, attention_only):
    super().__init__()
    self.attention_only = attention_only
    self.layers = nn.ModuleList(_Block(p, attention_only) for p in profiles)
    if not attention_only:
      self.token_embeddings = nn.Embedding(_VOCAB, _DIM)
      self.norm = LlamaRMSNorm(_DIM, eps=1e-6)
    self.register_buffer(
      "causal_mask", torch.ones(_CONTEXT, _CONTEXT, dtype=torch.bool).triu(1), persistent=False
    )

  def forward(self, tokens, *past):
    if past and len(past) != 2 * len(self.layers):
      raise ValueError("invalid OpenELM decoder cache count")
    x = tokens if self.attention_only else self.token_embeddings(tokens)
    start = 0
    for port, state in enumerate(past):
      layer = port // 2
      role = "value" if port % 2 else "key"
      if not isinstance(state, torch.Tensor) or state.ndim != 4:
        raise ValueError(f"expected 4D OpenELM past {role} at layer {layer}")
      if port == 0:
        start = state.shape[2]
      heads = cast(_Block, self.layers[layer]).attn.kv
      # Concatenation would silently promote a reduced-precision history.
      if state.shape != (x.shape[0], heads, start, _HEAD) or state.dtype != x.dtype:
        raise ValueError(f"invalid OpenELM past {role} at layer {layer}")
    end = start + x.shape[1]
    mask = self.causal_mask[start:end, :end].to(x.dtype) * torch.finfo(x.dtype).min
    present = []
    for i, block in enumerate(self.layers):
      x, k, v = block(x, mask, past[2 * i : 2 * i + 2])
      present.extend((k, v))
    return (x if self.attention_only else self.norm(x)), present


class _Replay(nn.Module):
  def __init__(self, profiles, attention_only):
    super().__init__()
    self.transformer = _Decoder(profiles, attention_only)

  def forward(self, tokens, *past):
    hidden, present = self.transformer(tokens, *past)
    if not self.transformer.attention_only:
      hidden = F.linear(hidden, self.transformer.token_embeddings.weight)
    return (hidden, *present)


def _plan(layers, attention_only):
  groups: dict[str, list[int]] = {}
  for i, p in enumerate(layers):
    key = f"full_attention:q={p['query_heads']}:kv={p['kv_heads']}"
    if not attention_only:
      key += f"|dense:{p['ffn_width']}"
    groups.setdefault(key, []).append(i)
  return LayerFoldingInfo(
    folded=len(groups) < len(layers),
    original_num_layers=len(layers),
    traced_num_layers=len(groups),
    mappings=[
      LayerGroupMapping(
        traced_layer_idx=j,
        archetype=key,
        original_layer_indices=positions,
        repeat_count=len(positions),
      )
      for j, (key, positions) in enumerate(groups.items())
    ],
  )


def _metadata(attention_only):
  model = ModelMetadata(
    model_id="local/openelm-270m-" + ("attention" if attention_only else "replay"),
    model_type="openelm",
    component="attention" if attention_only else "text",
    architectures=["OpenELMAttentionReplay" if attention_only else "OpenELMDecoderReplay"],
    dtype="float32",
    hidden_size=_DIM,
    head_dim=_HEAD,
    num_hidden_layers=_DEPTH,
    rope_theta=10000.0,
    norm_eps=1e-6,
    layer_types=["full_attention"] * _DEPTH,
    config_sources={
      "head_dim": "config",
      "hidden_size": "config",
      "num_hidden_layers": "config",
      "rope_theta": "config",
      "norm_eps": "default",
    },
  )
  if not attention_only:
    model.activation = "swish"
    model.vocab_size = _VOCAB
    model.max_position_embeddings = _CONTEXT
    model.config_sources.update(
      activation="config",
      vocab_size="config",
      max_position_embeddings="config",
      tie_word_embeddings="shared_parameter",
    )
  return model


def trace(
  revision: str, raw: bytes, header: bytes | None, mode: TraceMode, *, attention_only: bool = False
) -> GraphIR:
  """Trace the local decoder or its separate attention-only folding control."""
  report = compare_release(revision, raw, header)
  if report["status"] != "match":
    raise ValueError(f"{_REPO} release mismatch: {report['issues']}")
  if mode not in ("decode", "prefill"):
    raise ValueError("expected prefill or decode")
  layers = report["layers"]
  plan = _plan(layers, attention_only)
  profiles = [layers[m.original_layer_indices[0]] for m in plan.mappings]
  n, start = (8, 0) if mode == "prefill" else (1, 13)
  names = ["hidden_states" if attention_only else "input_ids"]
  outputs = ["attention_output" if attention_only else "logits"]
  with torch.device("meta"):
    model = _Replay(profiles, attention_only).float().eval()

    def tokens(length):
      if attention_only:
        return torch.empty(1, length, _DIM, dtype=torch.float32)
      return torch.empty(1, length, dtype=torch.long)

    inputs = [tokens(n)]
    if start:
      with torch.no_grad():
        inputs.extend(t.clone() for t in model(tokens(start))[1:])
    for i in range(len(profiles)):
      for kind in ("key", "value"):
        outputs.append(f"present_{kind}_{i}")
        if start:
          names.append(f"past_{kind}_{i}")
  metadata = _metadata(attention_only)
  graph = trace_nn_module(
    model,
    tuple(inputs),
    model_id=metadata.model_id,
    metadata=metadata,
    mode=mode,
    granularity="aten",
    folding=plan,
    seq_len=n,
    cache_len=start,
    input_names=names,
    output_names=outputs,
  )
  check_graph(graph, attention_only=attention_only)
  return graph


def _fp32_output(node: OpNode, shape: list[int]) -> bool:
  return (
    len(node.outputs) == 1 and node.outputs[0].shape == shape and node.outputs[0].dtype == "float32"
  )


def _rotary_path(paths: _Paths, sdpa: OpNode, layer: int, n: int, start: int) -> bool:
  source = paths.source
  prefix = f"transformer.layers.{layer}.attn."
  split = paths.unique(
    node
    for node in paths.nodes.values()
    if node.namespace == sdpa.namespace and node.op == "aten.split_with_sizes.default"
  )
  q, k = (paths.by_weight[prefix + role + "_norm.weight"] for role in "qk")
  heads = sdpa.inputs[0].shape[1]
  groups = [heads, heads // _GROUPS, heads // _GROUPS]
  query_shape = [1, heads, n, _HEAD]
  cache_shape = [1, groups[1], n + start, _HEAD]
  transpose = source(split)
  packed = source(transpose)
  if (
    split.attrs != {"arg_1": str(groups), "arg_2": "1"}
    or [t.shape for t in split.outputs] != [[1, group, n, _HEAD] for group in groups]
    or any(t.dtype != "float32" for t in split.outputs)
    or transpose.op != "aten.transpose.int"
    or transpose.outputs[0].shape != [1, sum(groups), n, _HEAD]
    or transpose.attrs != {"arg_1": "1", "arg_2": "2"}
    or packed.op != "aten.view.default"
    or packed.outputs[0].shape != [1, n, sum(groups), _HEAD]
    or packed.attrs != {"arg_1": str([1, n, -1, _HEAD])}
    or source(packed) is not paths.by_weight[prefix + "qkv_proj.weight"]
    or not _fp32_output(q, query_shape)
    or not _fp32_output(k, [1, groups[1], n, _HEAD])
    or paths.ports(q, split) != {0}
    or paths.ports(k, split) != {1}
  ):
    return False

  key_out, value_out = (
    paths.slot("output", f"present_{role}_{layer}") for role in ("key", "value")
  )
  key, value = source(key_out), source(value_out)
  for output in (key_out, value_out):
    if (
      not _fp32_output(output, cache_shape)
      or len(output.inputs) != 1
      or output.inputs[0].shape != cache_shape
      or output.inputs[0].dtype != "float32"
    ):
      return False
  if start:
    for cache, role in ((key, "key"), (value, "value")):
      if (
        cache.op != "aten.cat.default"
        or len(cache.inputs) != 2
        or cache.attrs != {"arg_1": "2"}
        or source(cache) is not paths.slot("input", f"past_{role}_{layer}")
        or not _fp32_output(source(cache), [1, groups[1], start, _HEAD])
      ):
        return False
  # The V split port must reach both the returned cache and the expanded SDPA input.
  sink, port = (value, 1) if start else (value_out, 0)
  if (
    (source(key, 1) if start else key) is not k
    or source(sink, port) is not split
    or sink.inputs[port].source_output_index != 2
  ):
    return False
  keys, values = source(sdpa, 1), source(sdpa, 2)
  if (
    any(
      node.op != "aten.repeat_interleave.self_int" or node.attrs != {"arg_1": "4", "arg_2": "1"}
      for node in (keys, values)
    )
    or source(values) is not value
    or values.inputs[0] != value_out.inputs[0]
  ):
    return False

  # Q uses the suffix of the same angle table that rotates the entire normalized K cache.
  table = paths.unique(
    node
    for node in paths.nodes.values()
    if node.namespace == sdpa.namespace and node.op == "aten.outer.default"
  )
  positions = source(table)
  length = n + start
  if (
    table.inputs[1].name != prefix + "inv_freq"
    or paths.by_weight.get(prefix + "inv_freq") is not table
    or table.inputs[1].shape != [_HEAD // 2]
    or table.inputs[1].dtype != "float32"
    or not _fp32_output(table, [length, _HEAD // 2])
    or positions.op != "aten.arange.default"
    or positions.attrs.get("arg_0") != str(length)
    or positions.attrs.get("dtype") != "float32"
    or not _fp32_output(positions, [length])
  ):
    return False
  stop = str(2**63 - 1)
  for addition, raw in ((source(sdpa), q), (source(keys), key)):
    shape = query_shape if raw is q else cache_shape
    if not paths.unit_add(addition) or not _fp32_output(addition, shape):
      return False
    for port, fn in enumerate(("cos", "sin")):
      product = source(addition, port)
      phase = source(product, 1)
      if raw is q:
        if (
          not _fp32_output(phase, [n, _HEAD])
          or phase.op != "aten.slice.Tensor"
          or phase.attrs
          != {
            "arg_1": "0",
            "arg_2": str(-n),
            "arg_3": stop,
          }
        ):
          return False
        phase = source(phase)
      if (
        product.op != "aten.mul.Tensor"
        or not _fp32_output(product, shape)
        or phase.op != f"aten.{fn}.default"
        or not _fp32_output(phase, [length, _HEAD])
        or source(phase).op != "aten.repeat.default"
        or not _fp32_output(source(phase), [length, _HEAD])
        or source(phase).attrs != {"arg_1": "[1, 2]"}
        or source(source(phase)) is not table
      ):
        return False
    if source(source(addition)) is not raw:
      return False
    halves = source(source(addition, 1))
    if (
      halves.op != "aten.cat.default"
      or not _fp32_output(halves, shape)
      or halves.attrs != {"arg_1": "-1"}
      or len(halves.inputs) != 2
      or source(halves).op != "aten.neg.default"
      or not _fp32_output(source(halves), [*shape[:-1], _HEAD // 2])
    ):
      return False
    for part, lo, hi in ((source(source(halves)), "32", stop), (source(halves, 1), "0", "32")):
      if (
        part.op != "aten.slice.Tensor"
        or not _fp32_output(part, [*shape[:-1], _HEAD // 2])
        or source(part) is not raw
        or part.attrs != {"arg_1": "3", "arg_2": lo, "arg_3": hi}
      ):
        return False
  return True


def _decoder_path(
  paths: _Paths, attention: list[OpNode], n: int, start: int, attention_only: bool
) -> None:
  """Walk backwards from the exported result, preserving the two residual branches."""
  source = paths.source
  weights = paths.by_weight

  def rms_cast(norm: OpNode, name: str) -> OpNode:
    # Torch reuses the FP32 input cast as the residual. Both branches must use it.
    scaled = source(norm, 1)
    product = source(scaled)
    cast, rsqrt = source(product), source(product, 1)
    eps = source(rsqrt)
    mean = source(eps)
    square = source(mean)
    shape = norm.outputs[0].shape
    if (
      norm is not weights[name + ".weight"]
      or not all(_fp32_output(node, shape) for node in (cast, square, product, scaled))
      or not all(_fp32_output(node, [*shape[:-1], 1]) for node in (mean, eps, rsqrt))
      or norm.op != "aten.mul.Tensor"
      or norm.inputs[0].name != name + ".weight"
      or any(
        node.op != "aten.to.dtype" or node.attrs != {"arg_1": "float32"} for node in (cast, scaled)
      )
      or product.op != "aten.mul.Tensor"
      or rsqrt.op != "aten.rsqrt.default"
      or eps.op != "aten.add.Tensor"
      or eps.attrs != {"arg_1": "1e-06"}
      or mean.op != "aten.mean.dim"
      or mean.attrs != {"arg_1": "[-1]", "arg_2": "True"}
      or square.op != "aten.pow.Tensor_Scalar"
      or square.attrs != {"arg_1": "2"}
      or source(square) is not cast
    ):
      raise ValueError(f"invalid OpenELM decoder RMS path at {name}")
    return cast

  mask = source(attention[0], 3)
  cast = source(mask)
  columns = source(cast)
  rows = source(columns)
  end = str(start + n)
  if (
    mask.op != "aten.mul.Tensor"
    or mask.attrs != {"arg_1": str(torch.finfo(torch.float32).min)}
    or cast.op != "aten.to.dtype"
    or cast.attrs != {"arg_1": "float32"}
    or not _fp32_output(cast, [n, start + n])
    or columns.op != "aten.slice.Tensor"
    or columns.attrs != {"arg_1": "1", "arg_2": "0", "arg_3": end}
    or columns.outputs[0].shape != [n, start + n]
    or columns.outputs[0].dtype != "bool"
    or rows.op != "aten.slice.Tensor"
    or rows.attrs != {"arg_1": "0", "arg_2": str(start), "arg_3": end}
    or rows is not weights["transformer.causal_mask"]
    or rows.inputs[0].shape != [_CONTEXT, _CONTEXT]
    or rows.inputs[0].dtype != "bool"
    or rows.outputs[0].shape != [n, _CONTEXT]
    or rows.outputs[0].dtype != "bool"
    or any(source(node, 3) is not mask or node.attrs for node in attention)
  ):
    raise ValueError("invalid OpenELM decoder mask")

  tokens = paths.slot("input", "hidden_states" if attention_only else "input_ids")
  result = paths.slot("output", "attention_output" if attention_only else "logits")
  entry, output = paths.graph.inputs[0], paths.graph.outputs[0]
  if (
    entry.name != tokens.label
    or tokens.outputs != [entry]
    or output.name != result.label
    or result.outputs != [output]
    or len(result.inputs) != 1
  ):
    raise ValueError("invalid OpenELM decoder input or output")
  x = source(result)
  if not attention_only:
    if x is not weights["transformer.token_embeddings.weight"]:
      raise ValueError("invalid OpenELM decoder head")
    x = source(rms_cast(source(x), "transformer.norm"))

  for i in reversed(range(len(attention))):
    prefix = f"transformer.layers.{i}."
    out = weights[prefix + "attn.out_proj.weight"]
    qkv = weights[prefix + "attn.qkv_proj.weight"]
    flat = source(out)
    transpose = source(flat)
    if (
      flat.op != "aten.reshape.default"
      or flat.attrs != {"arg_1": str([1, n, -1])}
      or transpose.op != "aten.transpose.int"
      or transpose.attrs != {"arg_1": "1", "arg_2": "2"}
      or source(transpose) is not attention[i]
      or not _fp32_output(transpose, [1, n, attention[i].inputs[0].shape[1], _HEAD])
    ):
      raise ValueError(f"invalid OpenELM decoder attention output at layer {i}")
    for role in ("q", "k"):
      name = prefix + f"attn.{role}_norm"
      rms_cast(weights[name + ".weight"], name)
    if attention_only:
      if x is not out:
        raise ValueError(f"invalid OpenELM decoder folded path at layer {i}")
      x = source(qkv)
      continue

    packed = weights[prefix + "ffn.proj_1.weight"]
    down = weights[prefix + "ffn.proj_2.weight"]
    product = source(down)
    gate, chunk = source(product), source(product, 1)
    width = down.inputs[1].shape[1]
    if (
      product.op != "aten.mul.Tensor"
      or gate.op != "aten.silu.default"
      or not _fp32_output(gate, [1, n, width])
      or source(gate) is not chunk
      or gate.inputs[0].source_output_index != 0
      or product.inputs[1].source_output_index != 1
      or chunk.op != "aten.chunk.default"
      or chunk.attrs != {"arg_1": "2", "arg_2": "-1"}
      or [t.shape for t in chunk.outputs] != [[1, n, width]] * 2
      or any(t.dtype != "float32" for t in chunk.outputs)
      or source(chunk) is not packed
    ):
      raise ValueError(f"invalid OpenELM decoder gate at layer {i}")
    for branch, projection, norm in ((down, packed, "ffn_norm"), (out, qkv, "attn_norm")):
      skip = rms_cast(source(projection), prefix + norm)
      if (
        x.op != "aten.add.Tensor"
        or x.attrs
        or len(x.inputs) != 2
        or not _fp32_output(x, [1, n, _DIM])
        or source(x) is not skip
        or source(x, 1) is not branch
      ):
        raise ValueError(f"invalid OpenELM decoder residual at {prefix}{norm}")
      x = source(skip)

  if attention_only:
    valid = x is tokens
  else:
    valid = (
      x is paths.tables["transformer.token_embeddings.weight"]
      and not x.attrs
      and len(x.inputs) == 2
      and _fp32_output(x, [1, n, _DIM])
      and source(x, 1) is tokens
    )
  if not valid:
    raise ValueError("invalid OpenELM decoder input")


def check_graph(graph: GraphIR, *, attention_only: bool = False) -> None:
  """Expand each representative to its release positions before comparing shapes."""
  if graph.model != _metadata(attention_only):
    raise ValueError("invalid OpenELM local metadata")
  trace_cfg = graph.trace
  lengths = {"prefill": (8, 0), "decode": (1, 13)}
  n, start = trace_cfg.seq_len, trace_cfg.cache_len
  if (
    (n, start) != lengths.get(trace_cfg.mode)
    or trace_cfg.batch_size != 1
    or trace_cfg.export_strategy == "draft_export"
  ):
    raise ValueError("unexpected OpenELM trace")
  layers, layout = _layout(_preset())
  fold = graph.layer_folding
  if fold != _plan(layers, attention_only) or trace_cfg.fold_layers != fold.folded:
    raise ValueError("invalid OpenELM folding")
  if attention_only:
    layout = {name: t for name, t in layout.items() if ".attn." in name}
  summary = graph.summary
  total = sum(math.prod(shape) for shape, _ in layout.values())
  params = [p for p in graph.weights if p.kind == "param"]
  weights = {p.fqn: p for p in params}
  traced = sum(math.prod(p.shape) for p in params)
  if (
    len(weights) != len(params)
    or len({p.id for p in params}) != len(params)
    or (summary.full_param_count, summary.full_param_bytes) != (total, 4 * total)
    or (summary.traced_param_count, summary.traced_param_bytes) != (traced, 4 * traced)
  ):
    raise ValueError("OpenELM parameter count mismatch")
  repeats = {}
  origins = {str(m.traced_layer_idx): m.original_layer_indices for m in fold.mappings}
  for name, p in weights.items():
    names = [name]
    if name.startswith("transformer.layers."):
      _, _, idx, suffix = name.split(".", 3)
      if idx not in origins:
        raise ValueError(f"unknown OpenELM layer {idx}")
      names = [f"transformer.layers.{i}.{suffix}" for i in origins[idx]]
    repeats[name] = len(names)
    for target in names:
      if (
        layout.pop(target, None) != (p.shape, "F32")
        or p.dtype != "float32"
        or p.numel != math.prod(p.shape)
        or p.bytes != 4 * p.numel
      ):
        raise ValueError(f"invalid OpenELM weight {target}")
  if layout:
    raise ValueError(f"missing OpenELM weights {sorted(layout)}")

  projections = {name for name, p in weights.items() if len(p.shape) == 2}
  for node in graph.nodes:
    if node.op != "aten.linear.default":
      continue
    x, w = node.inputs
    if (
      w.name not in projections
      or w.weight_id != weights[w.name].id
      or w.shape != weights[w.name].shape
      or w.dtype != "float32"
      or x.dtype != "float32"
      or node.outputs[0].dtype != "float32"
      or x.shape != [1, n, w.shape[1]]
      or node.outputs[0].shape != [1, n, w.shape[0]]
      or node.repeat_count != repeats[w.name]
    ):
      raise ValueError(f"invalid projection weight or shape {w.name}")
    projections.remove(w.name)
  if projections:
    raise ValueError(f"missing OpenELM projections {sorted(projections)}")
  embeddings = [
    node.inputs[0].weight_id for node in graph.nodes if node.op == "aten.embedding.default"
  ]
  if embeddings != ([] if attention_only else [weights["transformer.token_embeddings.weight"].id]):
    raise ValueError("input and output must use one weight")
  if len(graph.outputs) != 1 + 2 * fold.traced_num_layers or len(graph.inputs) != (
    len(graph.outputs) if start else 1
  ):
    raise ValueError("invalid OpenELM cache count")
  if (
    graph.inputs[0].shape != ([1, n, _DIM] if attention_only else [1, n])
    or graph.inputs[0].dtype != ("float32" if attention_only else "int64")
    or graph.outputs[0].shape != [1, n, _DIM if attention_only else _VOCAB]
    or graph.outputs[0].dtype != "float32"
  ):
    raise ValueError("invalid OpenELM output")
  sdpa = [node for node in graph.nodes if node.op == "aten.scaled_dot_product_attention.default"]
  paths = _Paths(graph)
  for m, node in zip(fold.mappings, sdpa, strict=True):
    j = m.traced_layer_idx
    for i in m.original_layer_indices:
      heads = layers[i]["query_heads"]
      q = [1, heads, n, _HEAD]
      kv = [1, heads, n + start, _HEAD]
      if (
        [t.shape for t in node.inputs] != [q, kv, kv, [n, n + start]]
        or any(t.dtype != "float32" for t in node.inputs + node.outputs)
        or node.outputs[0].shape != q
        or node.repeat_count != m.repeat_count
        or node.namespace != f"transformer/layers.{j}/attn"
      ):
        raise ValueError(f"invalid attention at traced layer {j}, original layer {i}")
      for prefix, items, length in (
        ("past", graph.inputs, start),
        ("present", graph.outputs, n + start),
      ):
        if not length:
          continue
        for k, kind in enumerate(("key", "value"), 1):
          t = items[2 * j + k]
          name = f"{prefix}_{kind}_{j}"
          if (
            t.name != name
            or t.shape != [1, layers[i]["kv_heads"], length, _HEAD]
            or t.dtype != "float32"
          ):
            raise ValueError(f"invalid {name} at traced layer {j}, original layer {i}")
    try:
      valid = _rotary_path(paths, node, j, n, start)
    except (KeyError, IndexError):
      valid = False
    if not valid:
      raise ValueError(
        f"invalid OpenELM decoder rotary or cache path at traced layer {j}, "
        f"original layers {m.original_layer_indices}"
      )
  try:
    _decoder_path(paths, sdpa, n, start, attention_only)
  except (KeyError, IndexError) as exc:
    raise ValueError(f"missing OpenELM decoder edge: {exc}") from exc
  cache = summary.kv_cache
  elems = [2 * p["kv_heads"] * _HEAD for p in layers]
  if start:
    if (
      cache is None
      or cache.cache_kind != "standard_kv"
      or cache.fixed_state_bytes != 0
      or cache.per_layer_elems_per_token != elems
      or cache.total_elems_per_token != sum(elems)
      or cache.total_bytes_per_token != 4 * sum(elems)
    ):
      raise ValueError("invalid OpenELM cache summary")
  elif cache is not None:
    raise ValueError("unexpected prefill cache summary")
