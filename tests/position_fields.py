"""Exercise the local rotary implementations at explicitly labelled position IDs."""

import sys
from copy import deepcopy

import torch
from transformers import DynamicCache
from verification_matrix import check_non_rotary

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.schema import check_smollm3_schedule
from llm_dag_tracer.semantics import HYBRID_ATTENTION_TYPES, rotary_factors


def probe(rotary, cfg, layer_type, owner, params, width, head, boundary):
  """Keep four tiny keys at absolute positions. Never allocate a context-sized model."""
  family = cfg.model_type
  implementation = sys.modules[type(rotary).__module__]
  table = type(rotary)(deepcopy(cfg))
  name = f"{layer_type}_inv_freq" if layer_type else "inv_freq"
  complex_pairs = family == "deepseek_v2"
  interleave = family == "deepseek_v32" or (family == "deepseek_v3" and cfg.rope_interleave)
  # Phi and MLA slice off the non-rotary block before calling the helper.
  size = width if family == "phi" or family.startswith("deepseek_") else head
  q = torch.linspace(-1.0, 0.75, size).view(1, 1, 1, size)
  k = q.flip(-1) + 0.125
  cache = DynamicCache(config=cfg)
  previous = None
  changes, history = [], []
  positions = list(range(max(0, boundary - 2), boundary + 2))
  for pos in positions:
    ids = torch.tensor([[pos]])
    embeddings = table(q, ids, layer_type) if layer_type else table(q, ids)
    grid = getattr(table, name)
    _, expected, scale = verify._rotary_grid(
      params, width, cfg.max_position_embeddings, pos + 1, "position probe"
    )
    if (
      grid.dtype != torch.float32
      or grid.shape != expected.shape
      or not torch.allclose(grid.double(), expected, rtol=1e-6, atol=0)
    ):
      raise ValueError(f"wrong rotary frequencies at position {pos}")
    if previous is not None and not torch.equal(previous, grid):
      changes.append(pos)
    previous = grid.clone()
    # Use the checked FP32 operands for the phase, then independent complex multiplication.
    phase = (grid * pos).double()
    unit = torch.polar(torch.full_like(phase, scale), phase)

    def rotate(x, unit=unit):
      part = x[..., :width].double()
      a, b = (part[..., ::2], part[..., 1::2]) if complex_pairs or interleave else part.chunk(2, -1)
      y = torch.complex(a, b) * unit
      out = torch.view_as_real(y).flatten(-2) if complex_pairs else torch.cat((y.real, y.imag), -1)
      return torch.cat((out.float(), x[..., width:]), -1)

    expected_q, expected_k = rotate(q), rotate(k)
    if complex_pairs:
      query, key = implementation.apply_rotary_emb(q, k, embeddings)
    elif interleave:
      query, key = implementation.apply_rotary_pos_emb_interleave(q, k, *embeddings)
    else:
      query, key = implementation.apply_rotary_pos_emb(q, k, *embeddings)
    history.append(expected_k)
    retained, _ = cache.update(key, key, owner)
    for observed, target in ((query, expected_q), (retained, torch.cat(history, 2))):
      if (
        observed.shape != target.shape
        or observed.dtype != target.dtype
        or not torch.allclose(observed, target, atol=1e-6, rtol=1e-6)
      ):
        raise ValueError(f"wrong rotation or retained keys at position {pos}")
  return {"boundary": boundary, "positions": positions, "changes": changes, "cache_layer": owner}


def phi_rebuild(model, original: int) -> list[int]:
  """Use the generation hook with a minimal cache of the requested length."""
  rebuild = []
  for length in range(original, original + 3):
    cache = DynamicCache(config=model.config)
    plane = torch.empty(1, 1, length - 1, 1, device="meta")
    cache.update(plane, plane, 0)
    ids = torch.ones(1, length, dtype=torch.long, device="meta")
    prepared = model.prepare_inputs_for_generation(
      ids, cache=cache, attention_mask=ids, next_sequence_length=1
    )
    if prepared.get("cache") is None and prepared["input_ids"].shape == ids.shape:
      rebuild.append(length)
    elif prepared.get("cache") is not cache or prepared["input_ids"].shape != (1, 1):
      raise ValueError(f"invalid Phi generation handoff at {length}")
  if rebuild != [original + 1]:
    raise ValueError("wrong Phi cache rebuild boundary")
  return rebuild


@torch.no_grad()
def position_fields(raw: dict, model, graphs: list[GraphIR]) -> dict:
  if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
    raise ValueError("expected prefill and decode")
  cfg = model.config
  family = cfg.model_type
  if raw["model_type"] != family:
    raise ValueError("wrong decoder family")
  key = "context_length" if family == "rwkv" else "max_position_embeddings"
  limit = raw.get(key)
  source = "/" + key
  if family == "falcon" and key not in raw:
    limit = type(cfg).__dataclass_fields__[key].default
    source = f"{type(cfg).__name__}.{key}"
  if (limit is not None and (type(limit) is not int or not 0 < limit < 2**63)) or any(
    not verify._same_value(limit, value, "")
    for value in (
      getattr(cfg, "max_position_embeddings", None),
      *(g.model.max_position_embeddings for g in graphs),
    )
  ):
    raise ValueError("unproven context limit")
  for graph in graphs:
    verify.layer_structure(model, graph)
    verify.attention_geometry(model, graph)
    if family in ("mamba", "falcon_mamba", "rwkv", "zamba", "nemotron_h"):
      verify.recurrent_geometry(model, graph)
      check_non_rotary(model, graph)
  checks = {
    "max_position_embeddings": {
      "source": source,
      "expected": limit,
      "observed": graphs[0].model.max_position_embeddings,
      "status": "verified" if limit is not None else "unknown",
    }
  }
  selectors = {}

  def bind(name, expected, observed, scope="inference", **details):
    if not verify._same_value(expected, observed, ""):
      raise ValueError(f"wrong /{name}")
    selectors[name] = dict(
      source="/" + name,
      expected=expected,
      observed=observed,
      status="verified",
      scope=scope,
      **details,
    )

  result = {
    "checks": checks,
    "selectors": selectors,
    "grids": [],
    "unrotated_layers": [],
    "other_layers": [],
    "generation_max_length": getattr(model.generation_config, "max_length", None),
    "original_max_position_embeddings": getattr(cfg, "original_max_position_embeddings", None),
    "sliding_window": getattr(cfg, "sliding_window", None),
    "rebuild_at_lengths": [],
  }
  stack = model.transformer if family == "falcon" else getattr(model, "model", None)
  rotary = getattr(stack, "rotary_emb", None)
  active = HYBRID_ATTENTION_TYPES.get(family)
  if family == "smollm3":
    check_smollm3_schedule(raw, type(cfg), "")
    flags = raw.get("no_rope_layers")
    interval = raw.get("no_rope_layer_interval", type(cfg).no_rope_layer_interval)
    if "no_rope_layer_interval" in raw:
      scope = "overridden" if flags is not None else "inference"
      bind("no_rope_layer_interval", interval, cfg.no_rope_layer_interval, scope)
    owners = {
      g.trace.mode: {
        i: m.traced_layer_idx for m in g.layer_folding.mappings for i in m.original_layer_indices
      }
      for g in graphs
    }
    for i, layer in enumerate(model.model.layers):
      if flags is None:
        if layer.self_attn.use_rope != int((i + 1) % interval != 0):
          raise ValueError(f"wrong no_rope_layer_interval at layer {i}")
      else:
        bind(
          f"no_rope_layers/{i}",
          flags[i],
          layer.self_attn.use_rope,
          owners={mode: mapping[i] for mode, mapping in owners.items()},
        )
  groups = {}
  for i in range(cfg.num_hidden_layers):
    if family in ("mamba", "falcon_mamba", "rwkv") or (active and cfg.layer_types[i] != active):
      result["other_layers"].append(i)
    elif rotary is None or (family == "smollm3" and not cfg.no_rope_layers[i]):
      result["unrotated_layers"].append(i)
    else:
      layer_type = cfg.layer_types[i] if family == "olmo3" else None
      groups.setdefault(layer_type, []).append(i)
  if not groups:
    if family not in ("mamba", "falcon_mamba", "rwkv", "granitemoehybrid", "nemotron_h", "zamba"):
      raise ValueError("missing rotary layers")
    result["excluded"] = "no active rotary attention"
    return result

  if limit is None:
    raise ValueError("missing rotary context")
  original = "original_max_position_embeddings"
  if original in raw and not verify._same_value(raw[original], getattr(cfg, original, None), ""):
    raise ValueError(f"wrong {original}")
  for layer_type, layers in groups.items():
    params = cfg.rope_parameters[layer_type] if layer_type else cfg.rope_parameters
    if layer_type != "sliding_attention":
      for k in ("rope_theta", "partial_rotary_factor"):
        if k in raw and not verify._same_value(raw[k], params[k], "settings", k):
          raise ValueError(f"wrong {k}")
    for name in ("rope_scaling", "rope_parameters"):
      supplied = raw.get(name) or {}
      if layer_type:
        supplied = supplied.get(
          layer_type, supplied if name == "rope_scaling" and layer_type == "full_attention" else {}
        )
      for k, v in supplied.items():
        if v is not None and not verify._same_value(v, params.get(k), "settings", k):
          raise ValueError(f"wrong {name}/{k}")
    head = graphs[0].model.head_dim
    if not head:
      raise ValueError("missing head width")
    width = getattr(cfg, "qk_rope_head_dim", None) or int(
      head * params.get("partial_rotary_factor", 1)
    )
    for field in ("attn_rotary_emb", "qk_rope_head_dim"):
      if field in raw and not verify._same_value(raw[field], width, ""):
        raise ValueError(f"wrong {field}")
    boundaries = {limit}
    if params.get(original) is not None:
      boundaries.add(params[original])
    probes = [
      probe(rotary, cfg, layer_type, layers[0], params, width, head, b) for b in sorted(boundaries)
    ]
    if family == "phi3" and (original in raw or params["rope_type"] == "longrope"):
      # The generation hook checks the original limit even on an unchanged grid.
      result["rebuild_at_lengths"] = phi_rebuild(model, cfg.original_max_position_embeddings)
      if original in raw:
        bind(original, raw[original], result["rebuild_at_lengths"][0] - 1)
    if "partial_rotary_factor" in raw:
      bind(
        "partial_rotary_factor",
        raw["partial_rotary_factor"],
        params["partial_rotary_factor"],
        width=width,
      )
    if family == "bamba" and "attn_rotary_emb" in raw:
      # Bamba sets its own factor of 0.5 regardless of this legacy width.
      bind(
        "attn_rotary_emb", raw["attn_rotary_emb"], cfg.attn_rotary_emb, "stored_only", width=width
      )
    _, scale = rotary_factors(params, limit)
    result["grids"].append(
      {
        "layers": layers,
        "layer_type": layer_type,
        "width": width,
        "unrotated": head - width,
        "attention_scale": scale,
        "parameters": params,
        "probes": probes,
      }
    )
    checks["rotation/" + (layer_type or "shared")] = {
      "source": type(rotary).__name__,
      "status": "verified",
      "positions": sum(len(p["positions"]) for p in probes),
    }
  return result
