"""Compare recurrent settings with every original mixer and the two live state paths."""

from copy import copy, deepcopy
from math import isfinite, prod

import torch
from generative_cohort import check_cache_step

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.semantics import HYBRID_ATTENTION_TYPES

TIME_STEPS = ("time_step_min", "time_step_max", "time_step_floor")


def time_step_fields(raw: dict, model, mixer) -> dict:
  """Replay one official mixer initializer with only the target bias materialized."""
  cfg = model.config
  for key in TIME_STEPS:
    value = raw.get(key)
    if (
      not isinstance(value, (float, int))
      or isinstance(value, bool)
      or not isfinite(value)
      or not verify._same_value(value, getattr(cfg, key, None), "")
    ):
      raise ValueError(f"invalid {key}")
  low, high, floor = (raw[k] for k in TIME_STEPS)
  if not 0 < low < high or not 0 <= floor < high:
    raise ValueError("unsupported time_step_min, time_step_max or time_step_floor")

  # Isolate both config consumers. Mamba reads the mixer, Zamba and Nemotron the task.
  task = copy(model)
  probe = deepcopy(mixer)
  task.config = probe.config = deepcopy(cfg)
  if cfg.model_type == "zamba":
    owner, name = probe, "dt_proj_bias"
  elif cfg.model_type == "nemotron_h":
    owner, name = probe, "dt_bias"
  else:
    owner, name = probe.dt_proj, "bias"
  shape = getattr(owner, name).shape
  if not shape.numel():
    raise ValueError("missing time step bias")
  rng = torch.Generator().manual_seed(782)
  seed_state = rng.get_state()
  u = torch.rand(shape, generator=rng, dtype=torch.float32, device="cpu").double()

  def check(a, b, bound, field):
    task.config.time_step_min = a
    task.config.time_step_max = b
    task.config.time_step_floor = bound
    bias = torch.nn.Parameter(torch.full(shape, torch.nan, dtype=torch.float32))
    setattr(owner, name, bias)
    torch.set_rng_state(seed_state)
    task._init_weights(probe)
    # Recover positive steps instead of duplicating the inverse-softplus implementation.
    steps = torch.nn.functional.softplus(bias.double())
    reference = a * (b / a) ** u
    if not torch.allclose(steps, reference.clamp_min(bound), rtol=2e-6, atol=0):
      raise ValueError(f"wrong initialized bias for {field}")
    return int((reference < bound).sum())

  with torch.no_grad(), torch.device("cpu"), torch.random.fork_rng(devices=[]):
    clamped = check(low, high, floor, "pinned time steps")
    check(low / 2, high, floor, "time_step_min")
    check(low, high * 2, floor, "time_step_max")
    control = check(low, high, high, "time_step_floor")
    if clamped == control or control != shape.numel():
      raise ValueError("inconclusive time_step_floor control")
  result = {
    key: {
      "source": "/" + key,
      "scope": "initialization",
      "status": "verified",
      "expected": raw[key],
      "observed": getattr(cfg, key),
      "samples": shape.numel(),
    }
    for key in TIME_STEPS
  }
  result["time_step_floor"].update(clamped=clamped, control_clamped=control)
  return result


def recurrent_fields(raw: dict, model, graphs: list[GraphIR]) -> dict:
  if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
    raise ValueError("expected prefill and decode")
  cfg = model.config
  family = cfg.model_type
  if family != raw["model_type"]:
    raise ValueError("wrong recurrent family")
  prefill, decode = graphs
  (stack,) = {verify.layer_structure(model, graph)["stack"] for graph in graphs}
  cache = decode.summary.kv_cache
  if cache is None or prefill.model.dtype != decode.model.dtype:
    raise ValueError("missing cache or mixed graph precision")
  states = verify._fixed_states(raw, decode.model.dtype)
  if not states:
    if cache.fixed_state_bytes or any(
      t.name.startswith(("past_conv_", "past_recurrent_")) for t in decode.inputs
    ):
      raise ValueError("unrecognized fixed states")
    return {"excluded": "no fixed state", "checks": {}, "selectors": {}}

  verify.recurrent_geometry(model, prefill)
  # Rechecks decode edges and matches ports to real meta tensors before and after the update.
  live = check_cache_step(model, decode)
  layers = model.get_submodule(stack)
  checks = {}
  selectors = {}

  def compare(key, expected, observed, source, *, scope="inference", missing=False):
    match = verify._same_value(expected, observed, "")
    checks[key] = {
      "expected": expected,
      "observed": observed,
      "source": source,
      "scope": scope,
      "status": "unknown" if missing else "verified" if match else "mismatch",
    }

  selective = family in ("mamba", "falcon_mamba")
  short = family in ("lfm2", "lfm2_moe")
  nemotron = family == "nemotron_h"
  delta = family == "qwen3_next"
  zamba = family == "zamba"
  if family in HYBRID_ATTENTION_TYPES:
    interval = raw.get("full_attention_interval", 1)
    if delta and (type(interval) is not int or interval <= 0):
      raise ValueError("invalid full_attention_interval")
    key, schedule = verify._declared_schedule(raw)
    compare("layer_types", schedule, cfg.layer_types, "/" + key, missing=schedule is None)
    owners = [
      i for i, kind in enumerate(cfg.layer_types) if kind in ("conv", "linear_attention", "hybrid")
    ]
  else:
    owners = list(range(len(layers)))
  if not owners:
    raise ValueError("missing recurrent owners")

  def mixer(block):
    if family == "rwkv":
      return block.attention
    if selective or nemotron:
      return block.mixer
    if short:
      return block.conv
    if delta:
      return block.linear_attn
    return getattr(block, "mamba_decoder", block).mamba

  modules = [mixer(layers[i]) for i in owners]

  def declared(key, observe, scope="inference"):
    values = [observe(m) for m in modules]
    observed = values[0]
    if any(not verify._same_value(observed, v, "") for v in values):
      observed = dict(zip(map(str, owners), values, strict=True))
    expected = raw.get(key)
    if expected == "auto" and key in ("time_step_rank", "mamba_dt_rank") and scope == "inference":
      expected = (raw["hidden_size"] + 15) // 16
    compare(key, expected, observed, "/" + key, scope=scope, missing=key not in raw)
    if key in raw and not verify._same_value(expected, getattr(cfg, key, None), ""):
      checks[key]["status"] = "mismatch"

  def bias(m):
    if (m.in_proj.bias is None) != (m.out_proj.bias is None):
      raise ValueError("mixed recurrent projection bias")
    return m.in_proj.bias is not None

  def legacy(key, canonical, effective):
    if key not in raw:
      return
    value = raw[key]
    # Equal values alone cannot distinguish a working alias from a retained extra.
    if key == "mamba_proj_bias" and type(value) is bool:
      changed = not value
    elif key == "dt_rank" and value == "auto":
      changed = 3
    elif key != "mamba_proj_bias" and type(value) is int and value > 0:
      changed = value + 1
    else:
      raise ValueError(f"invalid {key}")
    alternative = type(cfg).from_dict(deepcopy({**raw, key: changed}))
    observed = getattr(cfg, key, None)
    proposed = value
    if key == "expand":
      proposed = value * cfg.hidden_size
    if key == "dt_rank" and value == "auto":
      proposed = (cfg.hidden_size + 15) // 16
    matched = (
      verify._same_value(value, observed, "")
      and verify._same_value(changed, getattr(alternative, key, None), "")
      and verify._same_value(effective, getattr(alternative, canonical), "")
      and verify._same_value(effective, getattr(cfg, canonical), "")
    )
    selectors[key] = {
      "source": "/" + key,
      "expected": value,
      "observed": observed,
      "scope": "overridden" if key == "expand" else "stored_only",
      "canonical": canonical,
      "effective": effective,
      "matches_effective": verify._same_value(proposed, effective, ""),
      "status": "verified" if matched else "mismatch",
    }

  if family == "rwkv":
    declared("attention_hidden_size", lambda m: m.time_decay.numel())
    declared("rescale_every", lambda m: cfg.rescale_every)
  elif short:
    declared("conv_L_cache", lambda m: m.conv.weight.shape[-1])
    declared("conv_bias", lambda m: m.conv.bias is not None)
  elif delta:
    declared("linear_num_key_heads", lambda m: m.num_k_heads)
    declared("linear_num_value_heads", lambda m: m.num_v_heads)
    declared("linear_key_head_dim", lambda m: m.head_k_dim)
    declared("linear_value_head_dim", lambda m: m.head_v_dim)
    declared("linear_conv_kernel_dim", lambda m: m.conv1d.weight.shape[-1])
    # The native chunked delta rule uses a fixed triangular system on prefill.
    widths = [
      int(n.attrs["arg_0"])
      for n in prefill.nodes
      if n.namespace.endswith("/linear_attn") and n.op == "aten.eye.default"
    ]
    if not widths or len(set(widths)) != 1:
      raise ValueError("missing or inconsistent delta chunk widths")
    compare("chunk_size", 64, widths[0], "torch_chunk_gated_delta_rule", scope="prefill")
  else:
    plain = selective or nemotron
    declared("conv_kernel" if plain else "mamba_d_conv", lambda m: m.conv1d.weight.shape[-1])
    declared("use_conv_bias" if plain else "mamba_conv_bias", lambda m: m.conv1d.bias is not None)
    declared("use_bias" if plain else "mamba_proj_bias", bias)
    declared(
      "state_size" if selective else "ssm_state_size" if nemotron else "mamba_d_state",
      lambda m: m.ssm_state_size,
    )
    if selective:
      declared("time_step_rank", lambda m: m.dt_proj.weight.shape[-1])
      declared("residual_in_fp32", lambda m: layers[m.layer_idx].residual_in_fp32)
      legacy("n_layer", "num_hidden_layers", len(layers))
      legacy("d_model", "hidden_size", modules[0].in_proj.weight.shape[1])
      legacy("dt_rank", "time_step_rank", checks["time_step_rank"]["observed"])
      width = modules[0].out_proj.weight.shape[1]
      legacy("d_inner", "intermediate_size", width)
      if "intermediate_size" in raw:
        declared("intermediate_size", lambda m: m.out_proj.weight.shape[1])
        declared("expand", lambda m: cfg.expand, "overridden")
        legacy("expand", "intermediate_size", width)
      else:
        factor, remainder = divmod(width, cfg.hidden_size)
        declared("expand", lambda m: factor if not remainder else None)
        if "expand" in raw:
          selectors["expand"] = checks["expand"]
    else:
      if not nemotron:
        declared("mamba_expand", lambda m: m.out_proj.weight.shape[1] // cfg.hidden_size)
      if zamba:
        declared("mamba_dt_rank", lambda m: m.dt_proj_weight.shape[-1])
        declared("n_mamba_heads", lambda m: m.A_log.shape[0])
      else:
        declared("mamba_num_heads" if nemotron else "mamba_n_heads", lambda m: m.dt_bias.numel())
        declared("mamba_head_dim" if nemotron else "mamba_d_head", lambda m: m.head_dim)
        declared("n_groups" if nemotron else "mamba_n_groups", lambda m: m.n_groups)
        chunk = "chunk_size" if nemotron else "mamba_chunk_size"
        declared(chunk, lambda m: m.chunk_size, "prefill")
        if chunk in raw:
          selectors[chunk] = checks[chunk]
        if nemotron:
          for key, canonical in (
            ("mamba_num_groups", "n_groups"),
            ("mamba_state_dim", "ssm_state_size"),
            ("mamba_proj_bias", "use_bias"),
          ):
            legacy(key, canonical, checks[canonical]["observed"])
        # These mixers project one time step per head directly. There is no dt_proj rank.
        for key in ("mamba_dt_rank", "time_step_rank", "residual_in_fp32"):
          if key in raw:
            compare(key, raw[key], getattr(cfg, key), "/" + key, scope="stored_only")
            selectors[key] = checks[key]

  # Each fixed plane is checked per original owner, not just by the aggregate size.
  representatives = {
    i: group.traced_layer_idx
    for group in decode.layer_folding.mappings
    for i in group.original_layer_indices
  }
  ports = {t.name: t for t in decode.inputs}
  expected = {}
  observed = {}
  for name, dtype, axes in states:
    for i in owners:
      port = ports["past_" + name.format(representatives[i])]
      slot = name.format(i)
      expected[slot] = [dtype, axes]
      observed[slot] = [port.dtype, port.shape[1:]]
  missing = any(None in axes for _, _, axes in states)
  compare(
    "state_layout", expected, observed, "declared state dimensions + trace dtype", missing=missing
  )
  size = (
    None
    if missing
    else len(owners)
    * sum(
      prod(axes) * {"float32": 4, "float16": 2, "bfloat16": 2}[dtype] for _, dtype, axes in states
    )
  )
  compare(
    "fixed_state_bytes", size, live["fixed_state_bytes"], "state planes per sample", missing=missing
  )
  initialization = {
    k: v
    for k, v in raw.items()
    if k
    in (
      "time_step_scale",
      "time_step_floor",
      "time_step_min",
      "time_step_max",
      "time_step_init_scheme",
      "rescale_prenorm_residual",
      "conv_use_xavier_init",
    )
  }
  if (selective or zamba or nemotron) and any(key in raw for key in TIME_STEPS):
    selectors.update(time_step_fields(raw, model, modules[0]))
  return {
    "owners": owners,
    "checks": checks,
    "selectors": selectors,
    "initialization": initialization,
  }
