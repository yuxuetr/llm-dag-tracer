"""Distinguish a decoder setting from a retained, equal-valued extra."""

from copy import deepcopy

import torch
from generative_cohort import PUBLIC_REQUESTS
from position_fields import position_fields
from torch.overrides import TorchFunctionMode

from llm_dag_tracer import GraphIR, trace_model, verify
from llm_dag_tracer.causal_inventory import full_model
from llm_dag_tracer.schema import check_config_scalars, granite_routing_disabled
from llm_dag_tracer.semantics import HYBRID_ATTENTION_TYPES, _Paths

ATTENTION_EXTRAS = {
  "Qwen2ForCausalLM": {"use_mrope": "rotary_emb"},
  "LlamaForCausalLM": {
    "is_llama_config": "architectures/0",
    "rope_interleaved": "rotary_emb",
    "activation": "hidden_act",
  },
  "Phi3ForCausalLM": {
    "full_attn_mod": "sliding_window",
    "interpolate_factor": "rotary_emb",
    "lm_head_bias": "lm_head.bias",
  },
  "NemotronForCausalLM": {"kv_channels": "self_attn.head_dim"},
}
FALCON_SWITCHES = {
  "alibi": False,
  "new_decoder_architecture": True,
  "parallel_attn": True,
  "apply_residual_connection_post_layernorm": False,
}
LFM2_EXTRAS = {
  "block_dim": "hidden_size",
  "conv_dim": "conv.in_proj",
  "conv_dim_out": "conv.out_proj",
  "num_heads": "num_attention_heads",
  "block_norm_eps": "norm_eps",
  "block_use_swiglu": "feed_forward",
  "use_pos_enc": "rotary_emb",
  "theta": "rope_theta",
}
STAR_EXTRAS = {
  "mlp_type": "mlp",
  "norm_type": "normalization",
  "activation_function": "hidden_act",
  "layer_norm_epsilon": "norm_epsilon",
  "attention_softmax_in_fp32": "softmax",
  "scale_attention_softmax_in_fp32": "scores_and_softmax",
  "scale_attn_weights": "self_attn.scaling",
}
MAMBA_EXTRAS = {
  "rms_norm": "backbone.norm_f",
  "fused_add_norm": "residual",
  "pad_vocab_size_multiple": "vocab_size",
  "ssm_cfg": "state_size",
}
MIXER_EXTRAS = {
  "use_mamba_kernels": "meta",
  "num_query_groups": "num_key_value_heads",
  "rms_norm_eps": "layer_norm_epsilon",
}


def selector(raw, key, observed, scope, effective, control, control_effective, **evidence) -> dict:
  if not verify._same_value(raw[key], observed, "") or verify._same_value(raw[key], control, ""):
    raise ValueError(f"wrong /{key} declaration or control")
  changed = not verify._same_value(effective, control_effective, "")
  if changed != (scope in ("inference", "generation")):
    raise ValueError(f"inconclusive /{key} control")
  return dict(
    source="/" + key,
    expected=raw[key],
    observed=observed,
    status="verified",
    scope=scope,
    effective=effective,
    control=control,
    control_effective=control_effective,
    **evidence,
  )


def control_value(key, value, effective=None):
  if key == "kv_channels":
    if type(value) is not int or value <= 1 or value % 2:
      raise ValueError("invalid kv_channels")
    return value // 2
  if key == "activation":
    return "relu"
  if key == "ssm_cfg":
    if value != {} or type(effective) is not int or effective <= 0:
      raise ValueError("expected empty ssm_cfg and a positive state width")
    return {"d_state": 2 * effective}
  if key == "pad_vocab_size_multiple":
    if type(value) is not int or value <= 0 or type(effective) is not int or effective <= 0:
      raise ValueError("invalid pad_vocab_size_multiple or vocabulary")
    # A second divisor would also fit a constructor that rounds the table up.
    multiple = 2 * value
    while effective % multiple == 0:
      multiple *= 2
    return multiple
  if key in ("fused_add_norm", "rms_norm", "use_mamba_kernels") and type(value) is not bool:
    raise ValueError(f"invalid {key}")
  if isinstance(value, str):
    return {"mlp_type": "gated", "norm_type": "rms_norm", "activation_function": "relu"}[key]
  return not value if type(value) is bool else value * 2


def control_graphs(raw, graphs):
  return [
    trace_model(
      deepcopy(raw),
      mode=g.trace.mode,
      batch_size=g.trace.batch_size,
      seq_len=g.trace.seq_len,
      cache_len=g.trace.cache_len,
      dtype=g.model.dtype,
      enrich=False,
    )
    for g in graphs
  ]


def unchanged_graphs(key, graphs, pair):
  for before, after in zip(graphs, pair, strict=True):
    if before.edges != after.edges or any(
      (a.op, a.namespace, a.attrs, a.outputs) != (b.op, b.namespace, b.attrs, b.outputs)
      for a, b in zip(before.nodes, after.nodes, strict=True)
    ):
      raise ValueError(f"unexpected graph change for /{key}")


def retained(raw, model, graphs, names, observe):
  original = observe(raw, model, graphs)
  rows = {}
  for key, consumer in names.items():
    if key not in raw:
      continue
    value = raw[key]
    if not verify._same_value(value, getattr(model.config, key, None), ""):
      raise ValueError(f"wrong /{key} value")
    control = control_value(key, value, original[key])
    changed = dict(raw, **{key: control})
    alternate = full_model(changed).eval()
    if not verify._same_value(control, getattr(alternate.config, key, None), ""):
      raise ValueError(f"wrong /{key} control")
    compare = key in MIXER_EXTRAS or type(model).__name__ in ATTENTION_EXTRAS
    pair = control_graphs(changed, graphs) if key in MAMBA_EXTRAS or compare else graphs
    if compare:
      unchanged_graphs(key, graphs, pair)
    actual = observe(changed, alternate, pair)
    if not verify._same_value(original, actual, ""):
      raise ValueError(f"unexpected effect of /{key}")
    rows[key] = selector(
      raw,
      key,
      getattr(model.config, key),
      "stored_only",
      original[key],
      control,
      actual[key],
      consumer=consumer,
    )
  return rows


def lfm2_consumers(raw, model, graphs):
  cfg, stack = model.config, model.model
  (grid,) = position_fields(raw, model, graphs)["grids"]
  for graph in graphs:
    verify.normalization_paths(model, graph)
    verify.recurrent_geometry(model, graph)
  conv = [layer.conv for layer in stack.layers if hasattr(layer, "conv")]
  if not conv or any(
    c.in_proj.in_features != cfg.hidden_size or c.out_proj.out_features != cfg.hidden_size
    for c in conv
  ):
    raise ValueError("wrong convolution width")
  return {
    "block_dim": cfg.hidden_size,
    "conv_dim": conv[0].in_proj.in_features,
    "conv_dim_out": conv[0].out_proj.out_features,
    "num_heads": cfg.num_attention_heads,
    "block_norm_eps": cfg.norm_eps,
    "block_use_swiglu": verify._ffn_activation(stack, cfg, cfg.num_hidden_layers) == "silu",
    "use_pos_enc": bool(grid["layers"]),
    "theta": grid["parameters"]["rope_theta"],
  }


def expected_width(raw):
  size = raw["block_ff_dim"]
  if raw["block_auto_adjust_ff_dim"]:
    size = int((size * 2 // 3) * raw["block_ffn_dim_multiplier"])
    size += -size % raw["block_multiple_of"]
  return size


def lfm2_width(raw, model):
  cfg = model.config
  if cfg.intermediate_size != raw["block_ff_dim"]:
    raise ValueError("wrong block_ff_dim")
  for key in ("block_auto_adjust_ff_dim", "block_multiple_of", "block_ffn_dim_multiplier"):
    if not verify._same_value(raw[key], getattr(cfg, key), ""):
      raise ValueError(f"wrong /{key}")
  size = expected_width(raw)
  verify._dense_ffn_elements(model.model, cfg, cfg.num_hidden_layers, True)
  widths = [layer.feed_forward.w2.in_features for layer in model.model.layers]
  if size <= 0 or any(w != size for w in widths):
    raise ValueError("wrong adjusted MLP width")
  return widths[0]


def lfm2_fields(raw, model, graphs):
  cfg = model.config
  width = lfm2_width(raw, model)
  if any(g.model.intermediate_size != width for g in graphs):
    raise ValueError("wrong graph width")
  tied = model.lm_head.weight is model.model.embed_tokens.weight
  for graph in graphs:
    if verify.output_projection(model, graph) is not tied:
      raise ValueError("wrong output projection sharing")
  rows = retained(raw, model, graphs, LFM2_EXTRAS, lfm2_consumers)

  def rebuild(**edits):
    changed = dict(raw, **edits)
    return lfm2_width(changed, full_model(changed))

  switch = "block_auto_adjust_ff_dim"
  adjust = raw[switch]
  alternate = rebuild(block_auto_adjust_ff_dim=not adjust)
  rows[switch] = selector(
    raw, switch, cfg.block_auto_adjust_ff_dim, "inference", width, not adjust, alternate
  )
  if not adjust:
    for key, control in (("block_multiple_of", width * 2), ("block_ffn_dim_multiplier", 2.0)):
      changed = rebuild(**{key: control})
      enabled = rebuild(block_auto_adjust_ff_dim=True, **{key: control})
      if enabled == alternate:
        raise ValueError(f"insensitive enabled control for {key}")
      rows[key] = selector(
        raw, key, getattr(cfg, key), "inactive", width, control, changed, enabled_control=enabled
      )
  if "intermediate_size" in raw:
    # Deliberately feed contradictory aliases only to the upstream constructor.
    control = raw["block_ff_dim"] * 2
    block = rebuild(block_ff_dim=control)
    if block == width:
      raise ValueError("insensitive block_ff_dim control")
    rows["intermediate_size"] = selector(
      raw,
      "intermediate_size",
      cfg.intermediate_size,
      "overridden",
      width,
      control,
      rebuild(intermediate_size=control),
      block_control=block,
    )
  if "tie_embedding" in raw:
    other = full_model(dict(raw, tie_embedding=not tied))
    rows["tie_embedding"] = selector(
      raw,
      "tie_embedding",
      cfg.tie_word_embeddings,
      "inference",
      tied,
      not tied,
      other.lm_head.weight is other.model.embed_tokens.weight,
    )
  return {
    "checks": {"width": {"observed": width, "status": "verified"}},
    "selectors": rows,
  }


def star_attention(model, graphs, scale):
  """Observe the Python boundary. Fused SDPA does not expose its accumulation dtype."""
  calls = []

  class Observe(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      opts = kwargs or {}
      out = func(*args, **opts)
      if func is torch.nn.functional.scaled_dot_product_attention:
        calls.append(("sdpa", args[0].dtype, opts.get("scale"), args[1].shape[-2]))
      elif func is torch.nn.functional.softmax:
        calls.append(("softmax", args[0].dtype, out.dtype, tuple(out.shape)))
      elif func is torch.Tensor.mul and type(args[1]) is float and args[0].ndim == 4:
        calls.append(("scale", args[0].dtype, args[1], tuple(out.shape)))
      return out

  dtype = getattr(torch, graphs[0].model.dtype)
  if graphs[0].model.dtype != graphs[1].model.dtype:
    raise ValueError("mixed StarCoder2 precision")
  task = deepcopy(model).eval().to(dtype=dtype)
  with torch.device("meta"), torch.no_grad():
    for backend in ("sdpa", "eager"):
      task.set_attn_implementation(backend)
      for graph in graphs:
        request = graph.trace
        batch, length = request.batch_size, request.seq_len
        history = request.cache_len or 0
        ids = torch.ones((batch, length), dtype=torch.long)
        kwargs = {}
        if history:
          context = torch.ones((batch, history), dtype=torch.long)
          kwargs["cache"] = task(input_ids=context, use_cache=True).cache
          kwargs["position_ids"] = torch.full_like(ids, history)
        calls.clear()
        with Observe():
          task(input_ids=ids, use_cache=True, **kwargs)
        shape = (batch, task.config.num_attention_heads, length, history + length)
        expected = (
          [("sdpa", dtype, scale, history + length)]
          if backend == "sdpa"
          else [("scale", dtype, scale, shape), ("softmax", dtype, torch.float32, shape)]
        )
        if calls != expected * task.config.num_hidden_layers:
          raise ValueError(f"wrong {backend} scale or softmax for {request.mode}: {calls[:2]}")


def star_consumers(raw, model, graphs):
  cfg = model.config
  verify.dense_decoder_paths(model, graphs)
  verify._dense_ffn_elements(model.model, cfg, cfg.num_hidden_layers, True)
  scale = (cfg.hidden_size // cfg.num_attention_heads) ** -0.5
  for i, layer in enumerate(model.model.layers):
    if layer.self_attn.scaling != scale:
      raise ValueError(f"wrong StarCoder2 scaling at layer {i}")
    if type(layer.mlp).__name__ != "Starcoder2MLP":
      raise ValueError(f"wrong StarCoder2 MLP at layer {i}")
  for graph in graphs:
    verify.layer_structure(model, graph)
    verify.attention_geometry(model, graph)
  observed = {
    "mlp_type": type(model.model.layers[0].mlp).__name__,
    "norm_type": type(model.model.norm).__name__,
    "activation_function": cfg.hidden_act,
    "layer_norm_epsilon": cfg.norm_epsilon,
  }
  if any(k in raw for k in STAR_EXTRAS.keys() - observed.keys()):
    star_attention(model, graphs, scale)
    observed.update(
      scale_attn_weights=scale,
      attention_softmax_in_fp32={"eager": "float32", "sdpa": "unknown"},
      scale_attention_softmax_in_fp32={
        "eager_scores": graphs[0].model.dtype,
        "eager_softmax": "float32",
        "sdpa": "unknown",
      },
    )
  return observed


def mamba_consumers(raw, model, graphs):
  stack = model.backbone
  for graph in graphs:
    # Walk each residual add from the final norm back to the input table.
    verify.recurrent_geometry(model, graph)
    verify.normalization_paths(model, graph)
    verify.output_projection(model, graph)
  vocab = stack.embeddings.weight.shape[0]
  state = stack.layers[0].mixer.A_log.shape[1]
  for key, observed in (("vocab_size", vocab), ("state_size", state)):
    if not verify._same_value(raw.get(key), observed, ""):
      raise ValueError(f"wrong /{key}")
  return {
    "rms_norm": type(stack.norm_f).__name__,
    "fused_add_norm": "separate_add",
    "pad_vocab_size_multiple": vocab,
    "ssm_cfg": state,
  }


def granite_widths(raw, model):
  cfg = model.config
  for key in (
    "intermediate_size",
    "shared_intermediate_size",
    "num_local_experts",
    "num_experts_per_tok",
  ):
    if not verify._same_value(raw.get(key), getattr(cfg, key), ""):
      raise ValueError(f"wrong /{key}")
  routed = not granite_routing_disabled(cfg.model_type, raw)
  if routed and not 0 < cfg.num_experts_per_tok <= cfg.num_local_experts:
    raise ValueError("invalid Granite routing")
  layers = model.model.layers
  for i, layer in enumerate(layers):
    expected = verify._hybrid_ffn_shapes(cfg, layer.block_type)
    actual = {
      k: tuple(p.shape)
      for k, p in layer.named_parameters(remove_duplicate=False)
      if k.startswith(("shared_mlp.", "block_sparse_moe."))
    }
    if (
      layer.has_experts is not routed
      or (layer.block_sparse_moe is not None) != routed
      or actual != {k: v for group in expected.values() for k, v in group.items()}
    ):
      raise ValueError(f"wrong Granite projections at layer {i}")
  shared = layers[0].shared_mlp.output_linear.weight.shape[1]
  experts = layers[0].block_sparse_moe.experts.down_proj.shape[-1] if routed else None
  return shared, experts


def granite_fields(raw, model, graphs):
  cfg = model.config
  position, norm = "position_embedding_type", "normalization_function"
  theta, width = "rope_theta", "intermediate_size"
  check_config_scalars(raw)
  if raw.get(position) != "nope" or cfg.position_embedding_type != "nope":
    raise ValueError("expected Granite position_embedding_type=nope")
  if raw.get(norm) != "rmsnorm" or getattr(cfg, norm, None) != raw[norm]:
    raise ValueError("wrong /normalization_function")
  shared, experts = granite_widths(raw, model)
  if any(g.model.intermediate_size != (experts or shared) for g in graphs):
    raise ValueError("wrong Granite graph width")

  def profile(data, task, pair):
    config = task.config
    base = config.rope_parameters[theta]
    if not verify._same_value(data.get(theta), base, ""):
      raise ValueError("wrong /rope_theta")
    for graph in pair:
      verify.normalization_paths(task, graph)
    result = position_fields(data, task, pair)
    active = data[position] == "rope"
    if config.position_embedding_type != data[position] or bool(result["grids"]) != active:
      raise ValueError("wrong Granite rotary selection")
    owners = result["grids"][0]["layers"] if active else result["unrotated_layers"]
    if not owners or any(g.model.rope_theta != (base if active else None) for g in pair):
      raise ValueError("wrong Granite rotary metadata")
    return owners, type(task.model.norm).__name__, base if active else "disabled"

  def rerun(**edits):
    data = dict(raw, **edits)
    task = full_model(data).eval()
    if getattr(task.config, norm, None) != data[norm]:
      raise ValueError("wrong /normalization_function control")
    return profile(data, task, control_graphs(data, graphs))

  owners, observed, disabled = profile(raw, model, graphs)
  doubled = 2 * raw[theta]
  rotated, same_norm, enabled = rerun(position_embedding_type="rope")
  changed, other_norm, enabled_control = rerun(position_embedding_type="rope", rope_theta=doubled)
  original, retained_norm, unchanged = rerun(rope_theta=doubled)
  plain, alternate_norm, off = rerun(normalization_function="layernorm")
  if (
    not owners == rotated == changed == original == plain
    or not observed == same_norm == other_norm == retained_norm
    or off != disabled
    or enabled == enabled_control
  ):
    raise ValueError("inconsistent Granite rotary controls")
  rows = {
    position: selector(
      raw, position, cfg.position_embedding_type, "inference", [], "rope", rotated
    ),
    theta: selector(
      raw,
      theta,
      cfg.rope_parameters[theta],
      "inactive",
      disabled,
      doubled,
      unchanged,
      enabled=enabled,
      enabled_control=enabled_control,
    ),
    norm: selector(
      raw,
      norm,
      getattr(cfg, norm),
      "stored_only",
      observed,
      "layernorm",
      alternate_norm,
      consumer="model.norm",
    ),
  }
  if experts is None:

    def widths(**edits):
      data = dict(raw, **edits)
      return granite_widths(data, full_model(data))

    control = raw[width] * 2
    alternative, _ = widths(intermediate_size=control)
    shifted, _ = widths(shared_intermediate_size=shared * 2)
    # Introduce a synthetic bank on both sides so only its width varies.
    gate = {"num_local_experts": 2, "num_experts_per_tok": 1}
    _, left = widths(**gate)
    _, right = widths(**gate, intermediate_size=control)
    if left == right or shifted == shared:
      raise ValueError("inconclusive Granite width control")
    rows[width] = selector(
      raw,
      width,
      cfg.intermediate_size,
      "inactive",
      shared,
      control,
      alternative,
      enabled=left,
      enabled_control=right,
      shared_control=shifted,
    )
  return {
    "selectors": rows,
    "checks": {"layers": {"observed": len(model.model.layers), "status": "verified"}},
  }


def generation_lengths(model, graphs, count, caller):
  cfg = model.config
  if not verify._same_value(count, cfg.num_logits_to_keep, ""):
    raise ValueError("wrong num_logits_to_keep")
  kind = HYBRID_ATTENTION_TYPES[cfg.model_type]
  owners = {i for i, name in enumerate(cfg.layer_types) if name == kind}
  lengths = []
  cache_lengths = []

  def measure(cache, expected):
    # get_seq_length() can be a scalar meta tensor. Inspect every K/V pair instead.
    if cache is None or len(cache.layers) != len(cfg.layer_types):
      raise ValueError("incomplete generation cache")
    layers = {
      i: layer for i, layer in enumerate(cache.layers) if getattr(layer, "keys", None) is not None
    }
    if (
      not owners
      or layers.keys() != owners
      or any(
        t is None or t.ndim != 4 or t.shape[-2] != expected
        for layer in layers.values()
        for t in (layer.keys, layer.values)
      )
    ):
      raise ValueError("wrong generation cache length or owners")
    cache_lengths.append(next(iter(layers.values())).keys.shape[-2])

  with torch.device("meta"):
    model = deepcopy(model).eval().to(dtype=getattr(torch, graphs[0].model.dtype))
    for graph in graphs:
      n, history = graph.trace.seq_len, graph.trace.cache_len
      ids = torch.ones(1, history + n, dtype=torch.long)
      cache = None
      if history:
        cache = model(input_ids=ids[:, :history], use_cache=True).cache
        measure(cache, history)
      data = model.prepare_inputs_for_generation(
        ids,
        next_sequence_length=n,
        cache=cache,
        use_cache=True,
        is_first_iteration=not history,
        logits_to_keep=caller,
      )
      if (
        data.get("cache") is not cache
        or data.get("input_ids") is None
        or data["input_ids"].shape != (1, n)
        or "logits_to_keep" not in data
        or not verify._same_value(data["logits_to_keep"], count, "")
      ):
        raise ValueError("wrong generation inputs")
      head = []
      with model.lm_head.register_forward_hook(
        lambda _, args, out, seen=head: seen.append((list(args[0].shape), list(out.shape)))
      ):
        result = model(**data)
      kept = min(count or n, n)
      logits = [1, kept, cfg.vocab_size]
      if (
        head != [([1, kept, cfg.hidden_size], logits)]
        or list(result.logits.shape) != logits
        or result.logits.dtype
        != getattr(torch, next(t.dtype for t in graph.outputs if t.name == "logits"))
        or (history and result.cache is not cache)
      ):
        raise ValueError("wrong generation head, logits or cache")
      lengths.append(result.logits.shape[1])
      measure(result.cache, history + n)
  return lengths, cache_lengths


def zamba_schedule(raw, model, graphs):
  keys = ("attn_layer_period", "attn_layer_offset")
  if not all(key in raw for key in keys) or raw.get("layers_block_type") is None:
    return {}
  depth = raw["num_hidden_layers"]
  period, offset = (raw[key] for key in keys)
  for key in keys:
    if type(raw[key]) is not int or raw[key] != getattr(model.config, key):
      raise ValueError(f"wrong /{key}")
  if not 0 <= offset < period or "layer_types" in raw:
    raise ValueError("ambiguous Zamba schedule")
  for graph in graphs:
    if not verify.attention_geometry(model, graph):
      raise ValueError("missing Zamba attention")

  def owners(data, reference=None):
    current = full_model(data) if reference is None else reference
    cfg = current.config
    _, schedule = verify._declared_schedule(data)
    if schedule is None:
      p, start = (data[key] for key in keys)
      schedule = [
        "hybrid" if i == 2 or (i >= 3 and (i - 3) % p == start) else "linear_attention"
        for i in range(depth)
      ]
    if cfg.layer_types != schedule or any(getattr(cfg, k) != data[k] for k in keys):
      raise ValueError("wrong Zamba schedule")
    verify._zamba_ffn(current.model, cfg, depth)
    return [i for i, block in enumerate(current.model.layers) if hasattr(block, "shared_transf")]

  original = owners(raw, model)
  implicit = {k: v for k, v in raw.items() if k != "layers_block_type"}
  enabled = owners(implicit)
  rows = {}
  for key, control in zip(keys, (period + 1, (offset + 1) % period), strict=True):
    alternate = owners(dict(raw, **{key: control}))
    changed = owners(dict(implicit, **{key: control}))
    if changed == enabled:
      raise ValueError(f"inconclusive /{key} schedule")
    rows[key] = selector(
      raw,
      key,
      getattr(model.config, key),
      "overridden",
      original,
      control,
      alternate,
      enabled=enabled,
      enabled_control=changed,
    )
  return rows


def mixer_fields(raw, model, graphs):
  family = raw["model_type"]
  nemotron = family == "nemotron_h"
  extras = MIXER_EXTRAS if nemotron else {"use_mamba_kernels": "meta"}
  key = "mamba_hidden_act" if nemotron else "hidden_mamba_act"

  def observe(data, current, pair):
    cfg = current.config
    values = {}
    for graph in pair:
      verify.layer_structure(current, graph)
      verify.recurrent_geometry(current, graph)
      conv = next((n for n in graph.nodes if n.op == "aten.conv1d.default"), None)
      if conv is None:
        raise ValueError("missing mixer convolution")
      values["use_mamba_kernels"] = conv.op
      if nemotron and (
        not verify.attention_geometry(current, graph)
        or not verify.normalization_paths(current, graph)
      ):
        raise ValueError("missing Nemotron H projections or norms")
    if nemotron:
      for name in ("num_query_groups", "rms_norm_eps"):
        canonical = extras[name]
        actual = getattr(cfg, canonical)
        if not verify._same_value(actual, data[canonical], ""):
          raise ValueError(f"wrong /{canonical}")
        values[name] = actual
    return values

  rows = retained(raw, model, graphs, extras, observe)
  if family != "bamba" and key in raw:
    if raw[key] != "silu" or getattr(model.config, key) != raw[key]:
      raise ValueError(f"wrong /{key}")
    data = dict(raw, **{key: "relu"})
    alternate = full_model(data).eval()
    observe(data, alternate, control_graphs(data, graphs))
    if getattr(alternate.config, key) != "relu":
      raise ValueError(f"wrong /{key} control")

    def activation(current):
      # recurrent_geometry checked every owner against the live convolution on both paths.
      i = current.config.layer_types.index("linear_attention")
      layer = current.model.layers[i]
      return (layer.mixer if nemotron else layer.mamba).activation

    rows[key] = selector(
      raw,
      key,
      getattr(model.config, key),
      "inference",
      activation(model),
      data[key],
      activation(alternate),
    )
  return rows


def hybrid_fields(raw, model, graphs):
  check_config_scalars(raw)
  forward = []
  for request, graph in zip(PUBLIC_REQUESTS, graphs, strict=True):
    if graph.model.dtype != graphs[0].model.dtype or any(
      not verify._same_value(getattr(graph.trace, k), v, "") for k, v in request.items()
    ):
      raise ValueError("wrong generation request")
    verify.output_projection(model, graph)
    forward.append(next(t.shape[1] for t in graph.outputs if t.name == "logits"))
  rows = zamba_schedule(raw, model, graphs) if raw["model_type"] == "zamba" else {}
  rows.update(mixer_fields(raw, model, graphs))
  key = "num_logits_to_keep"
  if key in raw:
    caller = 5
    control = 2 if raw[key] == 1 else 1
    original, cache = generation_lengths(model, graphs, raw[key], caller)
    changed = full_model(dict(raw, num_logits_to_keep=control))
    alternate, other_cache = generation_lengths(changed, graphs, control, caller)
    if cache != other_cache:
      raise ValueError("generation cache drift")
    rows[key] = selector(
      raw,
      key,
      model.config.num_logits_to_keep,
      "generation",
      original,
      control,
      alternate,
      caller=caller,
      forward=forward,
      cache_lengths=cache,
    )
  return {
    "selectors": rows,
    "checks": {"layers": {"observed": len(model.model.layers), "status": "verified"}},
  }


def falcon_norms(model):
  names = {
    tuple(name for name, module in layer.named_children() if isinstance(module, torch.nn.LayerNorm))
    for layer in model.transformer.h
  }
  if len(names) != 1:
    raise ValueError("inconsistent Falcon layer norms")
  return sorted(names.pop())


def falcon_profile(raw, model, graphs):
  cfg = model.config
  modern, parallel, alibi = (raw[k] for k in ("new_decoder_architecture", "parallel_attn", "alibi"))
  for key in FALCON_SWITCHES:
    if getattr(cfg, key, None) is not raw[key]:
      raise ValueError(f"wrong Falcon /{key}")
  n, h = raw["num_attention_heads"], raw["hidden_size"]
  kv = raw["num_kv_heads"] if modern else 1
  width = h // n
  rows = (n + 2 * kv) * width
  layers = model.transformer.h
  norms = falcon_norms(model)
  expected = ["ln_attn", "ln_mlp"] if modern else ["input_layernorm"]
  if not parallel:
    expected.append("post_attention_layernorm")
  if (
    norms != expected
    or len(layers) != raw["num_hidden_layers"]
    or model.transformer.use_alibi is not alibi
    or cfg.num_key_value_heads != kv
  ):
    raise ValueError("wrong Falcon stack")
  for i, layer in enumerate(layers):
    a = layer.self_attention
    if (
      a.layer_idx != i
      or a.new_decoder_architecture is not modern
      or a.num_heads != n
      or a.num_kv_heads != kv
      or a.head_dim != width
      or a.query_key_value.weight.shape != (rows, h)
    ):
      raise ValueError(f"wrong Falcon projection at layer {i}")
  for request, graph in zip(PUBLIC_REQUESTS, graphs, strict=True):
    mode = graph.trace.mode
    if (
      graph.model.dtype != graphs[0].model.dtype
      or graph.model.num_key_value_heads != kv
      or any(not verify._same_value(getattr(graph.trace, k), v, "") for k, v in request.items())
    ):
      raise ValueError(f"{mode} Falcon request or geometry")
    verify.layer_structure(model, graph)
    if modern and not alibi and verify.attention_geometry(model, graph) != "gqa":
      raise ValueError(f"{mode} Falcon grouping")
    paths = _Paths(graph)
    try:
      if not modern or alibi:
        paths.dense_variant(cfg)
      for i in range(paths.depth):
        prefix = f"transformer.h.{i}.self_attention."
        call = paths.unique(
          node
          for node in graph.nodes
          if node.namespace.replace("/", ".") == prefix[:-1]
          and node.op == "aten.scaled_dot_product_attention.default"
        )
        packed = paths.falcon_linear(prefix + "query_key_value")
        if (
          packed is None
          or packed.outputs[0].shape[-1] != rows
          or (not modern and paths.attention_output(prefix, call) is not True)
          or (alibi and paths.attention(prefix, use_rope=False) is not True)
          or not paths.causal_mask(graph, call, None, alibi=alibi)
        ):
          raise ValueError("attention or mask")
    except (KeyError, ValueError) as exc:
      raise ValueError(f"{mode} Falcon path: {exc}") from exc
  if modern and not alibi:
    verify.dense_decoder_paths(model, graphs)
  heads, lengths = live_cache(model, graphs[0].model.dtype, kv, width)
  return {
    "new_decoder_architecture": {
      "qkv_rows": layers[0].self_attention.query_key_value.weight.shape[0],
      "kv_heads": heads,
    },
    "parallel_attn": norms,
    "alibi": "alibi" if alibi else "rope",
    "apply_residual_connection_post_layernorm": "pre_norm_skip",
    "cache_lengths": lengths,
  }


def live_cache(model, precision, kv, width):
  cfg = model.config
  dtype = getattr(torch, precision)
  lengths = []
  with torch.device("meta"), torch.no_grad():
    task = deepcopy(model).eval().to(dtype=dtype)
    cache = None
    for length in (8, 13, 1):
      ids = torch.ones(1, length, dtype=torch.long)
      previous = cache if length == 1 else None
      out = task(input_ids=ids, use_cache=True, cache=previous)
      cache = out.cache
      end = length if previous is None else 14
      if (
        cache is None
        or (previous is not None and cache is not previous)
        or len(cache.layers) != cfg.num_hidden_layers
        or out.logits.shape != (1, length, cfg.vocab_size)
        or any(
          t is None or t.shape != (1, kv, end, width) or t.dtype != dtype
          for owner in cache.layers
          for t in (owner.keys, owner.values)
        )
      ):
        raise ValueError(f"wrong {cfg.model_type} cache or logits")
      lengths.append(cache.layers[0].keys.shape[-2])
  return cache.layers[0].keys.shape[1], lengths


def falcon_fields(raw, model, graphs):
  for key, value in FALCON_SWITCHES.items():
    if raw.get(key) is not value:
      raise ValueError(f"expected pinned Falcon /{key}")
  original = falcon_profile(raw, model, graphs)

  def rerun(**changes):
    data = dict(raw, **changes)
    return falcon_profile(data, full_model(data).eval(), control_graphs(data, graphs))

  rows = {}
  controls = {
    "new_decoder_architecture": rerun(new_decoder_architecture=False),
    "alibi": rerun(alibi=True),
    "apply_residual_connection_post_layernorm": rerun(
      apply_residual_connection_post_layernorm=True
    ),
  }
  for key, changed in controls.items():
    scope = "stored_only" if key == "apply_residual_connection_post_layernorm" else "inference"
    if scope == "stored_only" and changed != original:
      raise ValueError("unexpected Falcon residual control effect")
    rows[key] = selector(
      raw,
      key,
      getattr(model.config, key),
      scope,
      original[key],
      not raw[key],
      changed[key],
      cache_lengths=original["cache_lengths"],
    )

  # Observe only the constructor for the incompatible combination. A valid
  # serial forward is possible on the old architecture with the same widths.
  key = "parallel_attn"
  alternate = full_model(dict(raw, parallel_attn=False))
  legacy = rerun(new_decoder_architecture=False, parallel_attn=False)
  if (
    alternate.config.parallel_attn is not False
    or controls["new_decoder_architecture"][key] != ["input_layernorm"]
    or len(alternate.transformer.h) != len(model.transformer.h)
    or falcon_norms(alternate) != ["input_layernorm", "post_attention_layernorm"]
    or legacy[key] != ["input_layernorm", "post_attention_layernorm"]
  ):
    raise ValueError("wrong Falcon parallel control")
  rows[key] = selector(
    raw,
    key,
    model.config.parallel_attn,
    "inference",
    original[key],
    False,
    falcon_norms(alternate),
    legacy=["parallel", "serial"],
  )
  return {
    "selectors": rows,
    "checks": {"layers": {"observed": len(model.transformer.h), "status": "verified"}},
  }


def attention_consumers(raw, model, graphs):
  # position_fields checks the live split-half paths and probes the official
  # rotary helper at the configured boundaries, including the LongRoPE switch.
  (grid,) = position_fields(raw, model, graphs)["grids"]
  verify.dense_decoder_paths(model, graphs)
  layers = model.model.layers
  family = model.config.model_type
  if family == "phi3":
    for graph in graphs:
      verify.output_projection(model, graph)
    kinds = {verify.framework_layer_type(layer, i) for i, layer in enumerate(layers)}
    if kinds != {"sliding_attention"} or model.lm_head.bias is not None:
      raise ValueError("unexpected Phi mask or head bias")
    return {
      "full_attn_mod": {"mask": kinds.pop(), "window": model.config.sliding_window},
      "interpolate_factor": {
        "rope_type": grid["parameters"]["rope_type"],
        "boundaries": [p["boundary"] for p in grid["probes"]],
      },
      "lm_head_bias": model.lm_head.bias is not None,
    }
  if family == "nemotron":
    return {"kv_channels": layers[0].self_attn.head_dim}
  if grid["unrotated"] or grid["parameters"]["rope_type"] != "default":
    raise ValueError("unexpected rotary layout")
  if family == "qwen2":
    return {"use_mrope": "split_half"}
  return {
    "rope_interleaved": "split_half",
    "is_llama_config": type(model).__name__,
    "activation": model.config.hidden_act,
  }


def null_attention(raw, model, graphs, key):
  phi = key == "num_key_value_heads"
  n, hidden = raw["num_attention_heads"], raw["hidden_size"]
  if phi and (type(n) is not int or n < 2 or n % 2 or hidden % n):
    raise ValueError("invalid Phi head split")
  control = n // 2 if phi else 1.0

  def measure(task, pair, value):
    expected = n if phi and value is None else value
    cfg = task.config
    if not verify._same_value(getattr(cfg, key), expected, "") or (
      cfg.hidden_size,
      cfg.num_attention_heads,
      cfg.num_hidden_layers,
    ) != (hidden, n, raw["num_hidden_layers"]):
      raise ValueError(f"wrong /{key} or decoder dimensions")
    for request, graph in zip(PUBLIC_REQUESTS, pair, strict=True):
      if graph.model.dtype != graphs[0].model.dtype or any(
        not verify._same_value(getattr(graph.trace, k), v, "") for k, v in request.items()
      ):
        raise ValueError(f"wrong {graph.trace.mode} /{key} profile")
      verify.layer_structure(task, graph)
      if not verify.attention_geometry(task, graph):
        raise ValueError(f"missing /{key} geometry")
    if not phi:
      return [] if value is None else [-cfg.clip_qkv, cfg.clip_qkv]
    heads, lengths = live_cache(task, graphs[0].model.dtype, expected, hidden // n)
    rows = task.model.layers[0].self_attn.k_proj.weight.shape[0]
    return {"kv_heads": heads, "kv_rows": rows, "cache_lengths": lengths}

  def rerun(data):
    return measure(full_model(data).eval(), control_graphs(data, graphs), data.get(key))

  effective = measure(model, graphs, None)
  omitted = rerun({k: v for k, v in raw.items() if k != key})
  alternate = rerun(dict(raw, **{key: control}))
  if not verify._same_value(omitted, effective, "") or effective == alternate:
    raise ValueError(f"inconclusive /{key} control")
  item = {
    "source": "/" + key,
    "expected": raw[key],
    "observed": getattr(model.config, key),
    "status": "verified",
    "scope": "inference",
    "effective": effective,
    "omitted": omitted,
    "control": control,
    "control_effective": alternate,
  }
  if not phi:
    item["zero_limits"] = rerun(dict(raw, clip_qkv=0.0))
  return {
    "selectors": {key: item},
    "checks": {"layers": {"observed": len(model.model.layers), "status": "verified"}},
  }


def decoder_fields(raw: dict, model, graphs: list[GraphIR]) -> dict:
  if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
    raise ValueError("expected prefill and decode")
  if raw["model_type"] != model.config.model_type:
    raise ValueError("wrong decoder family")
  family = raw["model_type"]
  names = ATTENTION_EXTRAS.get(type(model).__name__, {})
  if names.keys() & raw.keys():
    return {
      "selectors": retained(raw, model, graphs, names, attention_consumers),
      "checks": {"layers": {"observed": len(model.model.layers), "status": "verified"}},
    }
  key = "num_key_value_heads" if family == "phi" else "clip_qkv"
  if family in ("olmo", "olmoe", "phi") and key in raw and raw[key] is None:
    return null_attention(raw, model, graphs, key)
  if raw["model_type"] == "falcon":
    return falcon_fields(raw, model, graphs)
  if raw["model_type"] in ("bamba", "nemotron_h", "zamba"):
    return hybrid_fields(raw, model, graphs)
  if raw["model_type"] == "granitemoehybrid":
    return granite_fields(raw, model, graphs)
  if raw["model_type"] == "lfm2":
    check_config_scalars(raw)
    return lfm2_fields(raw, model, graphs)
  if raw["model_type"] == "mamba":
    return {
      "selectors": retained(raw, model, graphs, MAMBA_EXTRAS, mamba_consumers),
      "checks": {"layers": {"observed": len(model.backbone.layers), "status": "verified"}},
    }
  if raw["model_type"] == "starcoder2":
    return {
      "selectors": retained(raw, model, graphs, STAR_EXTRAS, star_consumers),
      "checks": {"layers": {"observed": len(model.model.layers), "status": "verified"}},
    }
  return {"checks": {}, "selectors": {}}


def parallel_plans(model, key: str) -> tuple[dict, dict]:
  from transformers.distributed.configuration_utils import DistributedConfig

  def plans(tp, ep):
    return model._resolve_parallel_plans(DistributedConfig(tp_size=tp, ep_size=ep))

  if any(plans(1, 1)):
    raise ValueError("unexpected single-rank sharding")
  tp, ep, fsdp = plans(2, 1)
  layers = model.model.layers
  if ep or fsdp or not layers or len(layers) != model.config.num_hidden_layers:
    raise ValueError("wrong TP model or plan")
  for i, layer in enumerate(layers):
    query = "q_proj" if getattr(layer.self_attn, "q_proj", None) is not None else "q_b_proj"
    for name, style in ((query, "colwise"), ("o_proj", "rowwise")):
      owner = f"model.layers.{i}.self_attn.{name}"
      if tp.get(owner) != style or tp.get(owner + ".weight") != style:
        raise ValueError(f"wrong tensor parallel plan for {owner}")
  if key == "ep_size":
    dense, ep, fsdp = plans(2, 2)
    expected = {}
    for i in range(model.config.first_k_dense_replace, len(layers)):
      owner = f"model.layers.{i}.mlp.experts"
      expected[owner] = "ep_dispatch_experts"
      for proj in ("gate_up_proj", "down_proj"):
        expected[f"{owner}.{proj}"] = "grouped_gemm"
    if dense != tp or not expected or ep != expected or fsdp:
      raise ValueError("incomplete expert parallel plan")
  return tp, ep


def parallel_fields(raw: dict, model, graphs: list[GraphIR]) -> dict:
  """Compare two explicit planning inputs without inferring a historical world size."""
  checks = {}
  for key in ("pretraining_tp", "ep_size"):
    if key not in raw:
      continue
    value = raw[key]
    if (
      type(value) is not int
      or value not in (1, 2)
      or not verify._same_value(value, getattr(model.config, key, None), "")
    ):
      raise ValueError(f"unexpected /{key} declaration")
    if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
      raise ValueError("missing parallel control graph")
    control = 3 - value
    edited = dict(raw, **{key: control})
    alternate = full_model(edited).eval()
    if not verify._same_value(control, getattr(alternate.config, key, None), ""):
      raise ValueError(f"lost /{key} control")
    tp, ep = parallel_plans(model, key)
    if (tp, ep) != parallel_plans(alternate, key):
      raise ValueError(f"parallel plan changed with /{key}")

    def parameters(task):
      return {k: (v.shape, v.dtype) for k, v in task.named_parameters()}

    if parameters(model) != parameters(alternate):
      raise ValueError(f"parameter layout changed with /{key}")
    unchanged_graphs(key, graphs, control_graphs(edited, graphs))
    checks[key] = {
      "source": "/" + key,
      "status": "unresolved",
      "value": value,
      "control": control,
      "tp_rules": len(tp),
      "ep_rules": len(ep),
      "reason": "training_partition_unknown"
      if key == "pretraining_tp"
      else "deployment_topology_unknown",
    }
  return {"checks": checks}
