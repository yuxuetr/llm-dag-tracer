"""Compare a validated Model Evidence document with independent, unmodified inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from collections.abc import Iterable
from functools import partial
from itertools import pairwise, zip_longest
from pathlib import Path
from typing import Any

from transformers.models.auto.configuration_auto import CONFIG_MAPPING, AutoConfig

from llm_dag_tracer import arithmetic, deepseek_fp8, indexed_attention
from llm_dag_tracer.schema import (
  DEEPSEEK_EXPERT_KEYS,
  NON_ROTARY_TEXT_FAMILIES,
  ROTARY_ARRAYS,
  ROTARY_NUMBERS,
  SCHEMA_VERSION,
  GraphIR,
  ParamBreakdown,
  TensorSpec,
  _mapping_token_prefix,
  check_config_scalars,
  check_recurrent_gemma_groups,
  check_smollm3_schedule,
  check_zamba_schedule,
  declared_label_count,
  granite_routing_disabled,
  is_legacy_umt5,
  phimoe_longrope_limit,
  read_json_unique,
  tensor_bytes,
)
from llm_dag_tracer.semantics import (
  DENSE_DECODER_FAMILIES,
  DENSE_ROTARY_FAMILIES,
  HYBRID_ATTENTION_TYPES,
  PARTIAL_ROTARY_FAMILIES,
  ROTARY_GRIDS,
  SEPARATE_QKV_FAMILIES,
  _Paths,
  attention_module,
  attention_output_name,
  check_paths,
  gemma_rotary_span,
  rotary_factors,
  weight_at_call,
)

_T5_FAMILIES = {"t5": "T5", "mt5": "MT5", "umt5": "UMT5", "longt5": "LongT5"}
_TEXT_ENCODERS = {"bart": "BartEncoder", **{k: v + "EncoderModel" for k, v in _T5_FAMILIES.items()}}
_TRANSLATION_FAMILIES = {
  "bart": "Bart",
  "m2m_100": "M2M100",
  "marian": "Marian",
  "pegasus_x": "PegasusX",
}
_CACHE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}

# Read the source directly. A faulty export must not choose its own expected key.
_DECLARATIONS = {
  "hidden_size": ("channels", "hidden_size", "n_embd", "n_embed", "d_model", "dim"),
  "num_hidden_layers": (
    "layers",
    "num_hidden_layers",
    "n_layer",
    "num_layers",
    "n_layers",
    "depth",
  ),
  "num_attention_heads": ("heads", "num_attention_heads", "n_head", "num_heads", "n_heads"),
  "num_key_value_heads": ("heads", "num_key_value_heads", "num_kv_heads"),
  "head_dim": ("channels", "head_dim", "d_kv"),
  "intermediate_size": ("channels", "intermediate_size", "ffn_dim", "d_ff", "n_inner"),
  "num_experts": (
    "experts",
    "num_experts",
    "n_routed_experts",
    "num_local_experts",
    "moe_num_experts",
  ),
  "num_experts_per_tok": (
    "experts",
    "num_experts_per_tok",
    "num_experts_per_token",
    "experts_per_token",
    "moe_topk",
    "router_topk",
    "num_selected_experts",
    "moe_k",
  ),
  "vocab_size": ("tokens", "vocab_size"),
  "max_position_embeddings": (
    "positions",
    "max_position_embeddings",
    "n_positions",
    "max_sequence_length",
    "seq_length",
  ),
  "activation": (
    "function",
    "hidden_act",
    "activation_function",
    "dense_act_fn",
    "hidden_activation",
  ),
  "norm_eps": ("epsilon", "rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_eps"),
}


def _field_evidence(doc: dict, pointer: str, observed: Any) -> dict:
  # A covering source applies to present descendants. A null needs its own reason.
  target = pointer
  while observed is not None and target and target not in doc["evidence"]:
    target = target.rpartition("/")[0]
  return doc["evidence"].get(target, {})


def _same_value(expected: Any, observed: Any, unit: str, key: str = "") -> bool:
  """Preserve numeric RoPE conversions without letting True stand in for 1."""
  if type(expected) is not type(observed):
    numeric = unit in ("base", "epsilon") or (
      unit == "settings" and (key in ROTARY_NUMBERS or key in ROTARY_ARRAYS)
    )
    return (
      numeric
      and type(expected) in (float, int)
      and type(observed) in (float, int)
      and expected == observed
    )
  nested = unit if unit == "settings" else ""
  if isinstance(expected, dict):
    return expected.keys() == observed.keys() and all(
      _same_value(v, observed[k], nested, k) for k, v in expected.items()
    )
  if isinstance(expected, (list, tuple)):
    return len(expected) == len(observed) and all(
      _same_value(a, b, nested, key) for a, b in zip(expected, observed)
    )
  return expected == observed


def _row(
  doc: dict, field: str, pointer: str, observed: Any, expected: Any, source: str | None, unit: str
) -> dict:
  entry = _field_evidence(doc, pointer, observed)
  state = entry.get("state")
  if state in {"conflict", "unsupported", "not_applicable"}:
    status, reason = state, entry.get("reason", state)
  elif expected is None:
    status, reason = "unknown", "missing_declaration"
  elif observed is None or state != "known" or not entry.get("sources"):
    status, reason = "unknown", entry.get("reason", "missing_observation")
  else:
    equal = _same_value(expected, observed, unit)
    status, reason = ("match", "exact") if equal else ("mismatch", "different_value")
  return {
    "field": field,
    "pointer": pointer,
    "unit": unit,
    "source": source,
    "expected": expected,
    "observed": observed,
    "status": status,
    "reason": reason,
  }


def _config_scope(config: dict, component: str) -> tuple[dict, str]:
  # The loader looks for each key at the root and then in either
  # wrapper before considering the next key. A sibling never selects scope.
  keys = (f"{component}_config",)
  if component == "text":
    keys = ("text_config", "language_config", "llm_config")
  elif component == "text_encoder":
    keys = ("text_encoder", "text_encoder_config")
  elif component in ("audio", "audio_encoder", "encoder"):
    keys = ("audio_config", "audio_encoder")
    if component != "audio":
      keys += (f"{component}_config",)
  for key in keys:
    for wrapper in ("", "thinker_config", "vlm_config"):
      parent = config.get(wrapper) if wrapper else config
      if isinstance(parent, dict) and isinstance(parent.get(key), dict):
        return parent[key], f"/{wrapper}/{key}" if wrapper else f"/{key}"
  return config, ""


def _decoder_vocab_key(cfg: dict) -> str:
  if (
    cfg.get("model_type") == "marian"
    and cfg.get("share_encoder_decoder_embeddings") is False
    and cfg.get("decoder_vocab_size") is not None
  ):
    return "decoder_vocab_size"
  return "vocab_size"


def _declarations(config: dict, prefix: str) -> dict[str, tuple[str, ...]]:
  """Resolve names from the raw path and local class metadata, never from an export."""
  family = config.get("model_type")
  cls = CONFIG_MAPPING[family] if isinstance(family, str) and family in CONFIG_MAPPING else None
  for key in prefix.split("/")[1:]:
    config = config[key]
    child = getattr(cls, "sub_configs", {}).get(key)
    if child is None or child is AutoConfig:
      family = config.get("model_type")
      if family is None and child is AutoConfig:
        spec = getattr(cls, "sub_configs_defaults", {}).get(key)
        family = getattr(spec, "model_type", None)
      child = (
        CONFIG_MAPPING[family] if isinstance(family, str) and family in CONFIG_MAPPING else None
      )
    cls = child

  declarations = _DECLARATIONS.copy()
  if cls is None:
    return declarations
  # Apart from attribute_map, some dimensions are native fields (e.g. OPT ffn_dim).
  # Retain the legacy keys in the pinned BLOOM, T5 and LongT5 configs.
  native = getattr(cls, "__dataclass_fields__", {})
  legacy = {"bloom": "n_embed", "t5": "n_positions", "longt5": "n_positions"}.get(cls.model_type)
  for field, (unit, key, *aliases) in _DECLARATIONS.items():
    if unit in {"channels", "layers", "heads", "positions"}:
      target = cls.attribute_map.get(field)
      names = (k for k in aliases if k == target or k in native or k == legacy)
      declarations[field] = (unit, key, *names)
    elif unit == "experts":
      keys = (key, *aliases)
      official = {cls.attribute_map.get(k, k) for k in keys if k in native}
      declarations[field] = (unit, *(k for k in keys if cls.attribute_map.get(k, k) in official))
  if cls.model_type in DEEPSEEK_EXPERT_KEYS:
    declarations["num_experts"] = ("experts", *DEEPSEEK_EXPERT_KEYS[cls.model_type])
  elif cls.model_type == "distilbert":
    declarations["intermediate_size"] = ("channels", "hidden_dim")
    declarations["activation"] = ("function", "activation")
  elif cls.model_type in _T5_FAMILIES:
    declarations["intermediate_size"] = ("channels", "d_ff")
    declarations["activation"] = ("function", "feed_forward_proj", "dense_act_fn")
  elif cls.model_type in ("gpt2", "gptj"):
    declarations["intermediate_size"] = ("channels", "n_inner")
  elif cls.model_type == "falcon":
    declarations["intermediate_size"] = ("channels", "ffn_hidden_size")
    declarations["activation"] = ("function", "activation")
  elif cls.model_type == "bloom":
    declarations["intermediate_size"] = ("channels",)
  elif cls.model_type == "lfm2":
    declarations["intermediate_size"] = ("channels", "block_ff_dim", "intermediate_size")
  elif cls.model_type == "rwkv":
    declarations["max_position_embeddings"] = (
      "positions",
      "max_position_embeddings",
      "context_length",
    )
  elif cls.model_type == "qwen4_moe_text":
    declarations["intermediate_size"] = ("channels",)
    declarations["moe_intermediate_size"] = ("channels", "moe_intermediate_size")
    declarations["shared_intermediate_size"] = ("channels", "shared_expert_intermediate_size")
  elif cls.model_type == "starcoder2":
    # Starcoder2MLP and both layer norms read only these two attributes.
    declarations["activation"] = ("function", "hidden_act")
    declarations["norm_eps"] = ("epsilon", "norm_epsilon")
  elif cls.model_type == "zamba":
    declarations["head_dim"] = ("channels", "head_dim", "attention_head_dim")
  elif cls.model_type == "nemotron_h":
    declarations["activation"] = ("function", "mlp_hidden_act")
    declarations["norm_eps"] = ("epsilon", "layer_norm_epsilon")
  if cls.model_type in ("bloom", "rwkv", "lfm2", "lfm2_moe"):
    declarations["activation"] = ("function",)
  if cls.model_type in ("bart", "distilbert", "olmo", "opt"):
    declarations["norm_eps"] = ("epsilon",)
  return declarations


def _declared_schedule(scope: dict) -> tuple[str, list[str] | None]:
  """Expand only consumed raw declarations, without inferring depth from the graph."""
  family = scope.get("model_type")
  key = "layer_types"
  if family == "recurrent_gemma":
    pattern, depth = scope.get("block_types"), scope.get("num_hidden_layers")
    if pattern is None or depth is None:
      return "block_types", None
    if type(depth) is not int or not 0 < depth <= 100_000:
      raise ValueError("invalid num_hidden_layers for schedule expansion")
    kinds = {"recurrent": "linear_attention", "attention": "sliding_attention"}
    return "block_types", [kinds[pattern[i % len(pattern)]] for i in range(depth)]
  if family == "gpt_neo" and key not in scope:
    key = "attention_layers"
  if family in ("nemotron_h", "zamba") and scope.get(key) is None:
    key = "layers_block_type"
  if family == "nemotron_h" and scope.get(key) is None and "hybrid_override_pattern" in scope:
    kinds = {"M": "linear_attention", "*": "full_attention", "-": "mlp", "E": "moe"}
    key = "hybrid_override_pattern"
    return key, [kinds[c] for c in scope[key]]
  if family == "bamba" or (family in ("lfm2", "qwen3_next") and scope.get(key) is None):
    key = {
      "bamba": "attn_layer_indices",
      "lfm2": "full_attn_idxs",
      "qwen3_next": "full_attention_interval",
    }[family]
    depth = scope.get("num_hidden_layers")
    if depth is None or scope.get(key) is None:
      return key, None
    # Match the native export limit for expansion from a scalar alone.
    if type(depth) is not int or not 0 < depth <= 100_000:
      raise ValueError("invalid num_hidden_layers for schedule expansion")
    if family == "qwen3_next":
      interval = scope[key]
      return key, [
        "linear_attention" if (i + 1) % interval else "full_attention" for i in range(depth)
      ]
    full = set(scope[key])
    other = "conv" if family == "lfm2" else "linear_attention"
    return key, ["full_attention" if i in full else other for i in range(depth)]

  declared: list[str] | None = scope.get(key)
  if declared is None:
    return key, None
  if not isinstance(declared, list) or not all(isinstance(x, str) for x in declared):
    raise ValueError(f"invalid {key}")
  if key == "attention_layers":
    mapping = {"global": "full_attention", "local": "sliding_attention"}
    declared = [mapping.get(x) or x for x in declared]
  elif family in ("granitemoehybrid", "zamba", "nemotron_h"):
    mapping = {"mamba": "linear_attention", "attention": "full_attention"}
    declared = [mapping.get(x) or x for x in declared]
    if family == "nemotron_h" and (
      not declared or set(declared) - {"full_attention", "linear_attention", "moe", "mlp"}
    ):
      raise ValueError(f"invalid {key}")
  elif family == "qwen4_moe_text":
    # Qwen4MoeTextConfig.__post_init__ enables the indexer on these positions.
    declared = ["indexed_attention" if x == "full_attention" else x for x in declared]
  return key, declared


def _schedule_row(
  doc: dict, item: dict, path: str, declared: list | None, source: str | None
) -> dict:
  layers = item.get("layers", [])
  ordered = [layer.get("type") for layer in layers]
  row = _row(
    doc,
    "layer_types",
    path + "/layers",
    ordered or None,
    declared,
    source,
    "schedule",
  )
  if declared is not None and row["status"] in ("match", "mismatch"):
    if len({layer.get("stack") for layer in layers}) != 1:
      row.update(status="unsupported", reason="multiple_stacks")
    else:
      entries = [
        _field_evidence(doc, f"{path}/layers/{i}/type", kind) for i, kind in enumerate(ordered)
      ]
      indices = [
        i
        for i, kind in enumerate(ordered)
        if i >= len(declared)
        or type(layers[i].get("index")) is not int
        or layers[i].get("index") != i
        or (kind is not None and kind != declared[i])
      ]
      indices.extend(range(len(ordered), len(declared)))
      if any(entry.get("state") == "conflict" for entry in entries):
        row.update(status="conflict", reason="conflicting_layer_type")
      elif indices:
        row.update(status="mismatch", reason="different_schedule", indices=indices)
      elif None in ordered or any(
        entry.get("state") != "known" or not entry.get("sources") for entry in entries
      ):
        row.update(status="unknown", reason="missing_layer_type")
  return row


def _indexed_mlp_partition(doc: dict, item: dict, path: str, kinds: list, source: str) -> dict:
  # V3.2 blocks share indexed attention. The folded map can establish the
  # partition, but cannot distinguish a global exchange of the two MLP labels.
  groups = {}
  expected = [groups.setdefault(kind, len(groups)) for kind in kinds]
  layers = item.get("layers", [])
  observed = [layer.get("representative") for layer in layers]
  row = _row(doc, "mlp_partition", path, observed or None, expected, source, "indices")
  if not layers or None in observed:
    return dict(row, status="unknown", reason="missing_folded_partition")
  traces = item.get("traces", [])
  missing = not traces
  for i, trace in enumerate(traces):
    pointer = f"{path.removesuffix('/layers')}/traces/{i}/folded"
    folded = trace.get("folded")
    proof = _field_evidence(doc, pointer, folded)
    if proof.get("state") == "conflict":
      return dict(row, status="conflict", reason="conflicting_layer_folding")
    if folded is None or proof.get("state") != "known" or not proof.get("sources"):
      missing = True
    elif folded is not True:
      return dict(row, status="mismatch", reason="inconsistent_layer_folding")
  if missing:
    return dict(row, status="unknown", reason="missing_folding_evidence")
  return _check_layer_map(doc, layers, row, ["indexed_attention"] * len(kinds), "representative")


def compare_config(config: dict, doc: dict, component: str) -> list[dict]:
  """Compare a selected component without promoting framework defaults to declarations."""
  found = [(i, c) for i, c in enumerate(doc["components"]) if c["id"] == component]
  if len(found) != 1:
    raise ValueError(f"expected exactly one component {component!r}")
  index, item = found[0]
  path = f"/components/{index}"
  architecture = item.get("architecture", {})
  scope, prefix = _config_scope(config, component)
  check_config_scalars(scope, prefix + "/")
  if scope.get("model_type") == "recurrent_gemma":
    check_recurrent_gemma_groups(scope, CONFIG_MAPPING["recurrent_gemma"], prefix + "/")
  if scope.get("model_type") == "smollm3":
    check_smollm3_schedule(scope, CONFIG_MAPPING["smollm3"], prefix + "/")
  if scope.get("model_type") == "zamba":
    check_zamba_schedule(scope, CONFIG_MAPPING["zamba"], prefix + "/")
  rows = []
  for key in ("model_type", "architectures"):
    source = scope.get(key)
    location = f"{prefix}/{key}"
    if key == "architectures" and not source:
      source, location = config.get(key), "/architectures"
    if key == "model_type" and component == "text" and not prefix and "vision_config" in config:
      # Flattened VLMs declare the parent type only.
      source = None
    expected = source
    if (
      key == "model_type"
      and prefix == "/vision_config"
      and source == config.get("model_type")
      and source in ("qwen3_5", "qwen3_5_moe")
    ):
      # Both official parents correct the legacy tower type during initialization.
      expected = source + "_vision"
    row = _row(
      doc, key, f"{path}/{key}", item.get(key), expected, location if source else None, "class"
    )
    if expected != source:
      row["declared"] = source
    rows.append(row)
  # Use the built-in aliases and ports only after recording the absent raw family.
  if not prefix and is_legacy_umt5(config) and component in ("text_encoder", "decoder"):
    config = scope = config.copy()
    config["model_type"] = "umt5"
  declarations = _declarations(config, prefix)
  family = scope.get("model_type")
  # The OCR and SVG releases select LlamaAttention at both declaration
  # levels. Their zero MLA widths are inactive, never the MHA head size.
  vl_mha = (
    config.get("model_type") == "deepseek_vl_v2"
    and config.get("architectures")
    in (
      ["DeepseekOCRForCausalLM"],
      ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"],
    )
    and component in ("model", "text")
    and scope.get("use_mla") is False
  )
  if vl_mha:
    if any(k not in scope or scope[k] is not None for k in ("q_lora_rank", "kv_lora_rank")) or any(
      type(scope.get(k)) is not int or scope[k] != 0
      for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    ):
      raise ValueError("inconsistent disabled MLA declarations")
    # The built-in composite class omits the custom root router fields.
    declarations["num_experts"] = _DECLARATIONS["num_experts"]
    declarations["num_experts_per_tok"] = _DECLARATIONS["num_experts_per_tok"]
  dense_granite = granite_routing_disabled(family, scope)
  schedule_key, schedule = _declared_schedule(scope)
  dense_nemotron = family == "nemotron_h" and schedule is not None and "moe" not in schedule
  if dense_nemotron and schedule and "mlp" not in schedule:
    declarations["activation"] = ("function",)
  concatenated = family in {"deepseek_v2", "deepseek_v3", "deepseek_v32", "dots1"}
  if dense_granite:
    declarations["intermediate_size"] = ("channels", "shared_intermediate_size")
    declarations["shared_intermediate_size"] = ("channels", "shared_intermediate_size")
  elif family == "nemotron_h" and schedule and "moe" in schedule:
    declarations["moe_intermediate_size"] = ("channels", "moe_intermediate_size")
    declarations["shared_intermediate_size"] = ("channels", "moe_shared_expert_intermediate_size")
  elif family in {"mixtral", "olmoe", "phimoe", "granitemoe", "granitemoehybrid"}:
    declarations["moe_intermediate_size"] = ("channels", "intermediate_size")
    if family == "granitemoehybrid":
      declarations["shared_intermediate_size"] = ("channels", "shared_intermediate_size")
  elif concatenated or family in {"qwen2_moe", "qwen3_moe", "qwen3_next", "lfm2_moe"}:
    declarations["moe_intermediate_size"] = ("channels", "moe_intermediate_size")
    if concatenated:
      declarations["num_shared_experts"] = ("experts", "n_shared_experts")
      declarations["shared_intermediate_size"] = ("channels",)
    elif family in {"qwen2_moe", "qwen3_next"}:
      declarations["shared_intermediate_size"] = ("channels", "shared_expert_intermediate_size")
  if component in ("audio", "audio_encoder", "encoder", "text_encoder", "decoder"):
    decoder = component == "decoder"
    if decoder:
      declarations["vocab_size"] = ("tokens", _decoder_vocab_key(scope))
    side = "decoder" if decoder else "encoder"
    scoped = {
      "num_attention_heads": (side + "_attention_heads",),
      "num_key_value_heads": (side + "_key_value_heads",),
      "intermediate_size": (side + "_ffn_dim",),
      "num_hidden_layers": (
        side + "_layers",
        "num_" + side + "_layers",
        side + "_num_hidden_layers",
      ),
      "max_position_embeddings": ("max_target_positions" if decoder else "max_source_positions",),
    }
    for name, candidates in scoped.items():
      unit = declarations[name][0]
      if decoder and (family in _TRANSLATION_FAMILIES or family == "whisper"):
        # Generic layer and head counts are encoder aliases.
        if family == "whisper" or name != "max_position_embeddings":
          declarations[name] = (unit, candidates[0])
      elif any(scope.get(k) is not None for k in candidates):
        if not decoder and name in (
          "num_hidden_layers",
          "num_attention_heads",
          "intermediate_size",
        ):
          candidates += (name,)
        declarations[name] = (unit, *candidates)
  dimensions = {}
  for field, (unit, *keys) in declarations.items():
    if keys == ["hidden_dim"] and "hidden_dim" in scope and scope["hidden_dim"] is None:
      raise ValueError(f"invalid dimension {prefix}/hidden_dim")
    supplied = {k: scope[k] for k in keys if scope.get(k) is not None}
    disabled = (dense_granite or dense_nemotron) and field in ("num_experts", "num_experts_per_tok")
    if unit in {"channels", "layers", "heads", "tokens", "positions", "experts"}:
      for name, value in supplied.items():
        if type(value) is not int or (value <= 0 and not (disabled and dense_granite)):
          raise ValueError(f"invalid dimension {name}")
    key = next(iter(supplied), None)
    expected, source = scope.get(key), f"{prefix}/{key}" if key else None
    if disabled and dense_nemotron:
      expected, source = 0, f"derived:{prefix}/{schedule_key}"
    width, heads = dimensions.get("hidden_size"), dimensions.get("num_attention_heads")
    if field == "head_dim":
      if family == "zamba":
        # Zamba concatenates two residual-width streams before attention.
        if key is None and width and heads and (2 * width) % heads == 0:
          expected, source = 2 * width // heads, "derived:2*hidden_size/num_attention_heads"
      elif family == "recurrent_gemma":
        # Native config uses floor division, then applies an explicit override.
        if key is None and heads and width and width >= heads:
          expected, source = width // heads, "derived:hidden_size//num_attention_heads"
      elif not vl_mha and all(
        scope.get(k) is not None for k in ("qk_nope_head_dim", "qk_rope_head_dim")
      ):
        nope, rotary = scope["qk_nope_head_dim"], scope["qk_rope_head_dim"]
        if type(nope) is not int or type(rotary) is not int or nope < 0 or rotary <= 0:
          raise ValueError("invalid MLA head dimensions")
        supplied = {}
        expected, source = nope + rotary, "derived:qk_nope_head_dim+qk_rope_head_dim"
      elif key is None and family not in _T5_FAMILIES and width and heads and width % heads == 0:
        expected, source = width // heads, "derived:hidden_size/num_attention_heads"
    if key == "feed_forward_proj":
      if not isinstance(expected, str) or not re.fullmatch(r"(?:gated-)?[^\s-]+", expected):
        raise ValueError(f"invalid {source}")
      expected = "gelu_new" if expected == "gated-gelu" else expected.removeprefix("gated-")
    alias_target = expected
    if field == "intermediate_size" and family == "lfm2" and key:
      adjust = scope.get("block_auto_adjust_ff_dim")
      multiple = scope.get("block_multiple_of")
      scale = scope.get("block_ffn_dim_multiplier")
      if adjust is True and multiple and scale:
        # Lfm2MLP truncates twice before rounding up to the alignment.
        scaled = int((2 * supplied[key] // 3) * scale)
        if scaled <= 0:
          raise ValueError(f"invalid LFM2 width from {source}")
        expected = (scaled + multiple - 1) // multiple * multiple
        source = f"derived:{source}*2/3,block_ffn_dim_multiplier,block_multiple_of"
      elif adjust is not False:
        expected = None
    if field == "intermediate_size" and key is None and width and scope.get("model_type") == "gpt2":
      expected, source = 4 * width, "derived:4*hidden_size"
    if field == "shared_intermediate_size" and concatenated:
      shared = dimensions.get("num_shared_experts")
      routed_width = dimensions.get("moe_intermediate_size")
      if shared and routed_width:
        expected, source = shared * routed_width, "derived:n_shared_experts*moe_intermediate_size"
    row = _row(
      doc,
      field,
      f"{path}/architecture/{field}",
      architecture.get(field),
      expected,
      source,
      unit,
    )
    if key == "feed_forward_proj" or (family == "lfm2" and field == "intermediate_size" and key):
      row["declared"] = supplied[key]
    if family in ("starcoder2", "nemotron_h") and field in ("activation", "norm_eps"):
      extras = {k: scope[k] for k in _DECLARATIONS[field][1:] if k not in keys and k in scope}
      if extras:
        row["unused_declarations"] = extras
    if disabled and row["status"] == "unknown":
      # Portable router dimensions are positive or null. A null alone cannot
      # establish that the bank is absent, so check the inventory separately.
      counts = item.get("parameters", {}).get("breakdown", {})
      parts = [
        _row(doc, k, f"{path}/parameters/breakdown/{k}", counts.get(k), 0, None, "parameters")
        for k in ("router", "moe_routed")
      ]
      if row["observed"] is not None or any(p["status"] == "mismatch" for p in parts):
        row.update(status="mismatch", reason="unexpected_routing")
      elif all(p["status"] == "match" for p in parts):
        row.update(status="not_applicable", reason="routing_disabled")
    if disabled and dense_nemotron:
      if supplied:
        row["unused_declarations"] = supplied
    elif any(v != alias_target for k, v in supplied.items() if k != "feed_forward_proj"):
      row.update(status="conflict", reason="conflicting_aliases", declarations=supplied)
    else:
      dimensions[field] = expected
    rows.append(row)
  if (
    dimensions.get("num_experts")
    and (dimensions.get("num_experts_per_tok") or 0) > dimensions["num_experts"]
  ):
    raise ValueError("num_experts_per_tok exceeds num_experts")
  key, declared = schedule_key, schedule
  source = f"{prefix}/{key}" if declared is not None else None
  row = _schedule_row(doc, item, path, declared, source)
  if declared != scope.get(key):
    row["declared"] = scope[key]
  rows.append(row)
  skip_rotary = (
    family in NON_ROTARY_TEXT_FAMILIES
    or family in ("gptj", "nemotron_h")
    or (family == "granitemoehybrid" and scope.get("position_embedding_type") != "rope")
  )
  rotary_scope = {} if skip_rotary else scope
  rows.extend(_rope_rows(doc, rotary_scope, prefix, architecture, path + "/architecture"))
  if component == "text" and family == "deepseek_v32":
    kinds = scope.get("mlp_layer_types")
    depth = scope.get("num_hidden_layers")
    dense = scope.get("first_k_dense_replace")
    source = f"{prefix}/mlp_layer_types"
    if kinds is None and depth is not None and dense is not None:
      if type(dense) is not int or dense < 0 or depth > 100_000:
        raise ValueError("invalid first_k_dense_replace or depth for MLP schedule")
      kinds = ["dense"] * min(depth, dense) + ["sparse"] * (depth - dense)
      source = f"{prefix}/first_k_dense_replace"
    if kinds is not None:
      if (
        not isinstance(kinds, list)
        or not kinds
        or (depth is not None and len(kinds) != depth)
        or any(kind not in ("dense", "sparse") for kind in kinds)
      ):
        raise ValueError("invalid mlp_layer_types")
      rows.append(_indexed_mlp_partition(doc, item, path + "/layers", kinds, source))
  if component == "text":
    primary = (scope.get("architectures") or [""])[0]
    resolved = item.get("resolved_class")
    causal = any(
      isinstance(cls, str) and (cls.endswith("ForCausalLM") or cls == "GPT2LMHeadModel")
      for cls in (primary, resolved)
    )
    # A sentence pipeline can load the base model from a causal checkpoint.
    pooled = (
      item.get("pooling") in ("lasttoken", "cls_token")
      and isinstance(resolved, str)
      and resolved.endswith("Model")
      and resolved != "GPT2LMHeadModel"
    )
    for i, trace in enumerate(item.get("traces", [])):
      decode = trace["mode"] == "decode"
      location = f"{path}/traces/{i}"
      if causal and (decode or not pooled):
        rows.extend(_causal_rows(doc, trace, location, scope, prefix))
      if decode and family == "deepseek_v32":
        rows.append(_indexed_cache_row(doc, scope, item, trace, location))
      elif decode and (
        family in SEPARATE_QKV_FAMILIES
        or family in ("qwen4_moe_text", "recurrent_gemma")
        or family in HYBRID_ATTENTION_TYPES
        or family
        in ("phi3", "falcon", "gpt2", "deepseek_v2", "deepseek_v3", "mamba", "falcon_mamba", "rwkv")
      ):
        rows.extend(_cache_rows(doc, scope, dimensions, declared, item, trace, location))
  if component in ("audio", "audio_encoder", "encoder") and (
    family in ("whisper", "qwen2_audio_encoder")
    or (family is None and prefix == "/audio_config" and config.get("model_type") == "qwen2_audio")
  ):
    rows.extend(_mel_rows(doc, scope, prefix, item, path))
  if component in ("vision", "audio", "audio_encoder", "encoder", "text_encoder", "audio_decoder"):
    for i, trace in enumerate(item.get("traces", [])):
      if trace.get("mode") == "decode":
        rows.append(
          _row(
            doc,
            "trace_mode",
            f"{path}/traces/{i}/mode",
            trace["mode"],
            "prefill",
            "derived:component",
            "mode",
          )
        )
  if component == "text_encoder" and family in _TEXT_ENCODERS:
    for i, trace in enumerate(item.get("traces", [])):
      axes = [trace.get("batch_size"), trace.get("seq_len")]
      for side, ports in (
        ("inputs", [("input_ids", "int64", axes), ("attention_mask", "int64", axes)]),
        ("outputs", [("last_hidden_state", trace.get("dtype"), [*axes, scope.get("d_model")])]),
      ):
        row = _ordered_ports(
          doc,
          "encoder_" + side[:-1],
          f"{path}/traces/{i}/{side}",
          trace.get(side) or [],
          ports,
          "derived:sequence,/d_model",
        )
        if trace.get("mode") != "prefill":
          row.update(status="mismatch", reason="invalid_encoder_mode")
        rows.append(row)
  if component == "decoder" and (
    family in _T5_FAMILIES or family in _TRANSLATION_FAMILIES or family == "whisper"
  ):
    rows.extend(_seq2seq_decoder_rows(doc, scope, item, path))
  elif component == "decoder":
    for i, trace in enumerate(item.get("traces", [])):
      if trace.get("mode") != "decode":
        continue
      location = f"{path}/traces/{i}"
      # A one-token prompt can look like a step. A cache declaration alone
      # cannot establish the storage and state layout of an unknown decoder.
      cache = trace.get("cache")
      row = _row(doc, "cache_storage", location + "/cache", cache, None, None, "cache")
      if row["status"] == "unknown":
        if cache is None:
          row.update(reason="missing_cache")
        else:
          row.update(status="unsupported", reason="unsupported_decoder_cache")
      rows.append(row)
      for side in ("inputs", "outputs"):
        for j, tensor in enumerate(trace.get(side) or []):
          if tensor.get("name") not in (
            "input_ids",
            "decoder_input_ids",
            "logits",
            "last_hidden_state",
          ):
            continue
          shape = tensor.get("shape") or []
          if len(shape) >= 2 and shape[1] not in (1, -1):
            rows.append(
              _row(
                doc,
                "decoder_" + side[:-1],
                f"{location}/{side}/{j}/shape/1",
                shape[1],
                1,
                "derived:decode",
                "tokens",
              )
            )
  return rows


def _module_kv_heads(stack, family: str, depth: int) -> int:
  """Recover K/V head counts from every self-attention projection in the selected stack."""
  counts = []
  for name, module in stack.named_modules():
    if name.endswith(("encoder_attn", "EncDecAttention")) or getattr(
      module, "is_cross_attention", False
    ):
      continue
    dim = next(
      (
        getattr(module, k)
        for k in ("head_dim", "attention_head_size", "head_size", "key_value_proj_dim")
        if hasattr(module, k)
      ),
      None,
    )
    if not dim:
      continue
    if hasattr(module, "query_key_value"):
      packed = module.query_key_value.weight.shape[0]
      if family == "falcon":
        if packed != (module.num_heads + 2 * module.num_kv_heads) * dim:
          raise ValueError(f"wrong packed KV width at {name}")
        counts.append((module.num_kv_heads, 0))
      elif family in ("gpt_neox", "bloom"):
        counts.append(divmod(packed, 3 * dim))
    elif family == "gpt2" and hasattr(module, "c_attn"):
      # GPT-2 stores its Conv1D projection with output channels last.
      counts.append(divmod(module.c_attn.weight.shape[1], 3 * dim))
    else:
      for key, value in (("k_proj", "v_proj"), ("key", "value"), ("k_lin", "v_lin"), ("k", "v")):
        if hasattr(module, key) and hasattr(module, value):
          k, v = getattr(module, key), getattr(module, value)
          if k.weight.shape != v.weight.shape:
            raise ValueError(f"unequal KV widths at {name}")
          counts.append(divmod(k.weight.shape[0], dim))
          break
  if len(counts) != depth or len(set(counts)) != 1 or counts[0][0] <= 0 or counts[0][1]:
    raise ValueError("incomplete or inconsistent KV projections")
  return counts[0][0]


_ENCODER_BLOCKS = {
  "bert": "Bert",
  "roberta": "Roberta",
  "xlm-roberta": "XLMRoberta",
  "electra": "Electra",
  "distilbert": "DistilBert",
}


# Only audited full-depth layouts. A zero router count alone cannot establish inactivity.
_DENSE_PROJECTIONS = {
  **dict.fromkeys(_ENCODER_BLOCKS, ("intermediate.dense", "output.dense")),
  "distilbert": ("ffn.lin1", "ffn.lin2"),
  **dict.fromkeys(
    ("llama", "mistral", "qwen2", "qwen3", "granite", "olmo", "olmo2", "olmo3", "smollm3", "bamba"),
    ("gate_proj", "up_proj", "down_proj"),
  ),
  "phi3": ("gate_up_proj", "down_proj"),
  "recurrent_gemma": ("gate_proj", "up_proj", "down_proj"),
  "phi": ("fc1", "fc2"),
  "nemotron": ("up_proj", "down_proj"),
  "starcoder2": ("c_fc", "c_proj"),
  "lfm2": ("w1", "w3", "w2"),
  **dict.fromkeys(("bloom", "falcon", "gpt_neox"), ("dense_h_to_4h", "dense_4h_to_h")),
  "gpt_neo": ("c_fc", "c_proj"),
  "gpt2": ("c_fc", "c_proj"),
  "opt": ("fc1", "fc2"),
  "bart": ("fc1", "fc2"),
  "t5": ("wi", "wo"),
  "gptj": ("fc_in", "fc_out"),
  "qwen2_5_vl_text": ("gate_proj", "up_proj", "down_proj"),
  "qwen2_5_omni_text": ("gate_proj", "up_proj", "down_proj"),
}
_INACTIVE_EXPERT_FIELDS = (
  "num_experts",
  "num_experts_per_tok",
  "moe_intermediate_size",
  "num_shared_experts",
  "shared_intermediate_size",
)


_STACK_ATTRS = {
  "t5": "block",
  "bloom": "h",
  "falcon": "h",
  "gpt2": "h",
  "gpt_neo": "h",
  "gptj": "h",
  "rwkv": "blocks",
}


def _has_expert_branch(stack) -> bool:
  return any(
    name.rsplit(".", 1)[-1]
    in ("router", "gate", "experts", "shared_expert", "shared_experts", "shared_mlp")
    for name, _ in stack.named_modules(remove_duplicate=False)
  )


def _dense_ffn_elements(stack, cfg, depth: int, decoder: bool) -> int:
  from torch import nn

  family = cfg.model_type
  projections = _DENSE_PROJECTIONS[family]
  layers = getattr(stack, _STACK_ATTRS.get(family, "layers"), ())
  linear = nn.Linear
  biased = True if family in ("bloom", "gpt_neo", "gpt_neox", "gptj") else None
  if family in _ENCODER_BLOCKS:
    layers = stack.get_submodule("transformer.layer" if family == "distilbert" else "encoder.layer")
    biased = True
    expected_width = cfg.hidden_dim if family == "distilbert" else cfg.intermediate_size
  elif family == "falcon":
    from transformers.models.falcon.modeling_falcon import FalconLinear

    linear = FalconLinear
    biased = cfg.bias
    expected_width = cfg.ffn_hidden_size
  elif family == "bloom":
    expected_width = 4 * cfg.hidden_size
  elif family == "recurrent_gemma":
    # The declared width covers both branches, including odd values rounded down.
    expected_width = cfg.intermediate_size // 2
    biased = True
  elif family == "gpt2":
    from transformers.pytorch_utils import Conv1D

    linear = Conv1D
    biased = True
    expected_width = 4 * cfg.hidden_size if cfg.n_inner is None else cfg.n_inner
  elif family == "opt":
    biased = cfg.enable_bias
    expected_width = cfg.ffn_dim
  elif family == "bart":
    biased = True
    expected_width = cfg.decoder_ffn_dim if decoder else cfg.encoder_ffn_dim
  elif family == "t5":
    biased = False
    expected_width = cfg.d_ff
    if cfg.is_gated_act:
      projections = ("wi_0", "wi_1", "wo")
  elif family in ("gpt_neo", "gptj"):
    inner = cfg.n_inner if family == "gptj" else cfg.intermediate_size
    expected_width = 4 * cfg.hidden_size if inner is None else inner
  else:
    expected_width = cfg.intermediate_size
  if not layers or len(layers) != depth:
    raise ValueError("incomplete dense stack")
  if _has_expert_branch(stack):
    raise ValueError("unexpected expert branch in dense stack")
  branch = "feed_forward" if family in ("lfm2", "bamba") else "mlp"
  seen = set()
  for i, layer in enumerate(layers):
    if family in _ENCODER_BLOCKS:
      prefix = _ENCODER_BLOCKS[family]
      layer_class, owners = (
        ("TransformerBlock", {"ffn": "FFN"})
        if family == "distilbert"
        else (
          prefix + "Layer",
          {"intermediate": prefix + "Intermediate", "output": prefix + "Output"},
        )
      )
      if type(layer).__name__ != layer_class or any(
        type(getattr(layer, key, None)).__name__ != cls for key, cls in owners.items()
      ):
        raise ValueError(f"wrong dense encoder layer {i}")
      block = layer
    elif family == "recurrent_gemma":
      block = getattr(layer, "mlp_block", None)
      if block is None or type(block).__name__ != "RecurrentGemmaMlp":
        raise ValueError(f"missing dense RecurrentGemma MLP at layer {i}")
    elif family in ("opt", "bart"):
      if type(layer).__name__ not in ("OPTDecoderLayer", "BartDecoderLayer", "BartEncoderLayer"):
        raise ValueError(f"wrong dense layer {i}")
      block = layer
    elif family == "t5":
      block = getattr(layer.layer[-1], "DenseReluDense", None)
      expected_class = "T5DenseGatedActDense" if cfg.is_gated_act else "T5DenseActDense"
      if block is None or type(block).__name__ != expected_class:
        raise ValueError(f"wrong dense T5 layer {i}")
    else:
      block = getattr(layer, branch, None)
      if block is None or not type(block).__name__.endswith("MLP"):
        raise ValueError(f"missing dense MLP at layer {i}")
    modules = (
      dict(block.named_modules()) if family in _ENCODER_BLOCKS else dict(block.named_children())
    )
    if any(type(modules.get(k)) is not linear for k in projections):
      raise ValueError(f"missing dense projection at layer {i}")
    # LFM2 adjusts the declared width before constructing the linear layers.
    down = modules[projections[-1]]
    width = down.weight.shape[0] if family == "gpt2" else down.in_features
    if width <= 0 or (family != "lfm2" and width != expected_width):
      raise ValueError(f"wrong dense width at layer {i}")
    shapes = {}
    up = 2 * width if family == "phi3" else width
    for name in projections:
      shape = (cfg.hidden_size, width) if name == projections[-1] else (up, cfg.hidden_size)
      if (family in _ENCODER_BLOCKS or family == "recurrent_gemma") and (
        modules[name].out_features,
        modules[name].in_features,
      ) != shape:
        raise ValueError(f"wrong dense width at layer {i} {name}")
      # Transformers Conv1D stores [in, out]. Its bias still uses the output width.
      shapes[f"{name}.weight"] = shape[::-1] if family == "gpt2" else shape
      has_bias = modules[name].bias is not None if biased is None else biased
      if has_bias:
        shapes[f"{name}.bias"] = (shape[0],)
    params = dict(block.named_parameters(remove_duplicate=False))
    if family in _ENCODER_BLOCKS:
      excluded = (
        ("attention.", "sa_layer_norm.", "output_layer_norm.")
        if family == "distilbert"
        else ("attention.", "output.LayerNorm.")
      )
      params = {k: v for k, v in params.items() if not k.startswith(excluded)}
    elif block is layer:
      excluded = ("self_attn.", "self_attn_layer_norm.", "final_layer_norm.")
      if family == "bart" and decoder:
        excluded += ("encoder_attn.", "encoder_attn_layer_norm.")
      params = {k: v for k, v in params.items() if not k.startswith(excluded)}
    if {k: tuple(p.shape) for k, p in params.items()} != shapes:
      raise ValueError(f"wrong dense projections at layer {i}")
    if seen.intersection(params.values()) or len(set(params.values())) != len(params):
      raise ValueError(f"shared dense projection at layer {i}")
    seen.update(params.values())
  if (family in _ENCODER_BLOCKS or family == "recurrent_gemma") and sum(
    p in seen for _, p in stack.named_parameters(remove_duplicate=False)
  ) != len(seen):
    kind = "encoder" if family in _ENCODER_BLOCKS else "RecurrentGemma"
    raise ValueError(f"shared dense {kind} parameters outside the FFN")
  return sum(p.numel() for p in seen)


_CAUSAL_BLOCKS = {
  "GPT2Block": ("attn", "GPT2Attention"),
  "GPTJBlock": ("attn", "GPTJAttention"),
  "GPTNeoXLayer": ("attention", "GPTNeoXAttention"),
  "OPTDecoderLayer": ("self_attn", "OPTAttention"),
}
_SCHEDULE_FAMILIES = (
  SEPARATE_QKV_FAMILIES
  | NON_ROTARY_TEXT_FAMILIES
  | {
    "gptj",
    "gpt_neox",
    "qwen2_5_vl_text",
    "qwen2_5_omni_text",
    "falcon",
    "phi3",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "recurrent_gemma",
    "mamba",
    "falcon_mamba",
    "rwkv",
  }
)


def _smollm3_flag(attn, cfg, i: int) -> int:
  observed = getattr(attn, "use_rope", None)
  flags = getattr(cfg, "no_rope_layers", None)
  if (
    type(observed) is not int
    or observed not in (0, 1)
    or not isinstance(flags, list)
    or len(flags) != cfg.num_hidden_layers
    or not 0 <= i < len(flags)
    or not _same_value(flags[i], observed, "")
  ):
    raise ValueError(f"layer {i}: inconsistent rotary selector")
  return observed


def framework_layer_type(block, i: int) -> str | None:
  """Read one official block's attention or state type and check its mask selector."""
  if selector := _CAUSAL_BLOCKS.get(type(block).__name__):
    name, cls = selector
    attn = getattr(block, name, None)
    if attn is None or type(attn).__name__ != cls:
      return None
    if attn.layer_idx != i or not attn.is_causal or getattr(attn, "is_cross_attention", False):
      raise ValueError(f"layer {i}: inconsistent causal self-attention")
    return "full_attention"
  expected = None
  attn = getattr(block, "self_attn", None)
  if type(block).__name__ == "FalconDecoderLayer":
    attn = block.self_attention
  kind = type(attn).__name__
  mixer = type(getattr(block, "mixer", None)).__name__
  if type(block).__name__ == "RecurrentGemmaDecoderLayer":
    temporal = type(getattr(block, "temporal_block", None)).__name__
    return {
      "RecurrentGemmaAttention": "sliding_attention",
      "RecurrentGemmaRecurrentBlock": "linear_attention",
    }.get(temporal)
  if attn is not None and kind in (
    "MistralAttention",
    "MixtralAttention",
    "Phi3Attention",
    "Starcoder2Attention",
  ):
    # The eager CPU mask controls exercise this branch with and without a window.
    expected = "sliding_attention" if attn.config.sliding_window is not None else "full_attention"
  elif attn is not None and kind in (
    "Qwen2Attention",
    "Qwen2_5_VLAttention",
    "Qwen2_5OmniAttention",
    "Qwen3Attention",
    "Qwen3MoeAttention",
    "Qwen2MoeAttention",
    "Dots1Attention",
    "SmolLM3Attention",
  ):
    # Qwen2 MoE only creates the window attribute for sliding layers.
    if kind in ("Qwen2_5_VLAttention", "Qwen2_5OmniAttention", "SmolLM3Attention") and (
      attn.layer_idx != i or not attn.is_causal or len(attn.config.layer_types) <= i
    ):
      raise ValueError(f"layer {i}: inconsistent text attention")
    window = getattr(attn, "sliding_window", None)
    if window is not None and (type(window) is not int or window <= 0):
      raise ValueError(f"layer {i}: invalid sliding window")
    expected = "sliding_attention" if window is not None else "full_attention"
    if (kind == "Qwen3MoeAttention" or window is not None) and window != attn.config.sliding_window:
      raise ValueError(f"layer {i}: inconsistent stack window")
    if kind != "Qwen3MoeAttention" and attn.config.layer_types[attn.layer_idx] != expected:
      raise ValueError(f"layer {i}: inconsistent mask selector")
    if (
      kind
      in (
        "Qwen2Attention",
        "Qwen2_5_VLAttention",
        "Qwen2_5OmniAttention",
        "Qwen3Attention",
        "Dots1Attention",
      )
      and attn.layer_type != expected
    ):
      raise ValueError(f"layer {i}: inconsistent mask selector")
    if kind == "SmolLM3Attention":
      _smollm3_flag(attn, attn.config, i)
  elif attn is not None and kind == "Olmo3Attention":
    expected = attn.attention_type
  elif attn is not None and kind in (
    "GraniteAttention",
    "GraniteMoeAttention",
    "OlmoAttention",
    "Olmo2Attention",
    "OlmoeAttention",
    "FalconAttention",
    "NemotronAttention",
    "PhiAttention",
  ):
    # The fixed decoder mask is separate from DynamicCache retention.
    if not attn.is_causal:
      raise ValueError(f"layer {i}: expected causal attention")
    expected = "full_attention"
  elif (
    kind
    in (
      "Lfm2Attention",
      "Lfm2MoeAttention",
      "LlamaAttention",
      "Qwen3NextAttention",
      "BambaAttention",
      "GraniteMoeHybridAttention",
    )
    or mixer == "NemotronHAttention"
  ):
    expected = "full_attention"
  elif type(getattr(block, "conv", None)).__name__ in ("Lfm2ShortConv", "Lfm2MoeShortConv"):
    expected = "conv"
  elif type(block).__name__ == "RwkvBlock" and hasattr(block.attention, "time_decay"):
    expected = "linear_attention_layer0" if hasattr(block, "pre_ln") else "linear_attention"
  elif type(block).__name__ == "ZambaHybridLayer":
    expected = "hybrid"
  elif mixer == "NemotronHMLP":
    expected = "mlp"
  elif (
    mixer in ("MambaMixer", "FalconMambaMixer", "NemotronHMamba2Mixer")
    or type(getattr(block, "mamba", None)).__name__
    in ("BambaMixer", "GraniteMoeHybridMambaLayer", "ZambaMambaMixer")
    or type(getattr(block, "linear_attn", None)).__name__ == "Qwen3NextGatedDeltaNet"
  ):
    expected = "linear_attention"
  elif attn is not None and kind in ("DeepseekV2Attention", "DeepseekV3Attention"):
    if not attn.is_causal or hasattr(attn, "indexer"):
      raise ValueError(f"layer {i}: inconsistent MLA attention")
    expected = "full_attention"
  elif attn is not None and kind == "DeepseekV32Attention":
    if type(getattr(attn, "indexer", None)).__name__ != "DeepseekV32Indexer":
      raise ValueError(f"layer {i}: missing MLA indexer")
    expected = "indexed_attention"
  return expected


def _seq2seq_layer_type(block, i: int, cfg, decoder: bool) -> str:
  """Distinguish self-attention from cross-attention and the T5 position-bias owner."""
  if cfg.model_type == "bart":
    expected = "BartDecoderLayer" if decoder else "BartEncoderLayer"
    if type(block).__name__ != expected:
      raise ValueError(f"layer {i}: wrong BART attention tower")
    attn = block.self_attn
    cross = getattr(block, "encoder_attn", None)
    cls = "BartAttention"
  else:
    if (
      type(block).__name__ != "T5Block"
      or block.is_decoder != decoder
      or len(block.layer) != 2 + decoder
    ):
      raise ValueError(f"layer {i}: wrong T5 attention tower")
    attn = block.layer[0].SelfAttention
    cross = getattr(block.layer[1], "EncDecAttention", None)
    cls = "T5Attention"
  if (
    type(attn).__name__ != cls
    or attn.layer_idx != i
    or attn.is_decoder != decoder
    or attn.is_causal != decoder
    or (cross is not None) != decoder
    or (
      cross is not None
      and (
        type(cross).__name__ != cls
        or cross.layer_idx != i
        or not cross.is_decoder
        or cross.is_causal
        or getattr(cross, "has_relative_attention_bias", False)
        or hasattr(cross, "relative_attention_bias")
      )
    )
  ):
    raise ValueError(f"layer {i}: inconsistent self or cross attention")
  if cfg.model_type == "t5":
    bias = getattr(attn, "relative_attention_bias", None)
    if (
      attn.has_relative_attention_bias != (i == 0)
      or (bias is not None) != (i == 0)
      or (
        bias is not None
        and tuple(bias.weight.shape) != (cfg.relative_attention_num_buckets, cfg.num_heads)
      )
    ):
      raise ValueError(f"layer {i}: invalid T5 relative bias")
    if i == 0:
      return "relative_bias_attention"
  return "full_attention"


_RECURRENT_FAMILIES = {"mamba", "falcon_mamba", "rwkv"}
_INACTIVE_ATTENTION_FIELDS = (
  "num_attention_heads",
  "num_key_value_heads",
  "head_dim",
  "rope_theta",
)


def _mamba_inventory(stack, cfg, depth: int) -> dict[str, int]:
  """Count only the verified selective-state projections, including the channel biases."""
  from torch import nn

  # An explicit intermediate_size overrides expand * hidden_size in Falcon-Mamba-7B.
  h, w, s, r, k = (
    cfg.hidden_size,
    cfg.intermediate_size,
    cfg.state_size,
    cfg.time_step_rank,
    cfg.conv_kernel,
  )
  falcon = cfg.model_type == "falcon_mamba"
  prefix = "FalconMamba" if falcon else "Mamba"
  if (
    any(type(v) is not int or v <= 0 for v in (h, w, s, r, k))
    or type(stack).__name__ != prefix + "Model"
    or set(dict(stack.named_children())) != {"embeddings", "layers", "norm_f"}
    or len(stack.layers) != depth
    or type(stack.norm_f).__name__ != prefix + "RMSNorm"
    or tuple(stack.norm_f.weight.shape) != (h,)
    or stack.norm_f.variance_epsilon != cfg.layer_norm_epsilon
  ):
    raise ValueError("invalid Mamba backbone")
  shapes = {
    "mixer.in_proj.weight": (2 * w, h),
    "mixer.out_proj.weight": (h, w),
    "mixer.conv1d.weight": (w, 1, k),
    "mixer.x_proj.weight": (r + 2 * s, w),
    "mixer.dt_proj.weight": (w, r),
    "mixer.dt_proj.bias": (w,),
    "mixer.A_log": (w, s),
    "mixer.D": (w,),
  }
  if cfg.use_bias:
    shapes.update({"mixer.in_proj.bias": (2 * w,), "mixer.out_proj.bias": (h,)})
  if cfg.use_conv_bias:
    shapes["mixer.conv1d.bias"] = (w,)
  buffers = {"dt_layernorm": w, "b_layernorm": s, "c_layernorm": s} if falcon else {}
  linear = {"in_proj", "out_proj", "x_proj", "dt_proj"}
  for i, block in enumerate(stack.layers):
    m = getattr(block, "mixer", None)
    if (
      type(block).__name__ != prefix + "Block"
      or m is None
      or type(m).__name__ != prefix + "Mixer"
      or set(dict(block.named_children())) != {"mixer", "norm"}
      or type(block.norm).__name__ != prefix + "RMSNorm"
      or block.norm.variance_epsilon != cfg.layer_norm_epsilon
      or block.residual_in_fp32 != cfg.residual_in_fp32
      or block.layer_idx != i
      or m.layer_idx != i
      or m.layer_type != "linear_attention"
    ):
      raise ValueError(f"invalid Mamba block at layer {i}")
    if (
      (
        m.hidden_size,
        m.intermediate_size,
        m.ssm_state_size,
        m.time_step_rank,
        m.conv_kernel_size,
      )
      != (h, w, s, r, k)
      or (m.use_bias, m.use_conv_bias) != (cfg.use_bias, cfg.use_conv_bias)
      or set(dict(m.named_children())) != linear | {"conv1d", "act", *buffers}
      or any(type(getattr(m, name)) is not nn.Linear for name in linear)
      or type(m.conv1d) is not nn.Conv1d
      or m.conv1d.groups != w
      or m.conv1d.padding != (k - 1,)
      or {n: tuple(p.shape) for n, p in block.named_parameters(remove_duplicate=False)}
      != {**shapes, "norm.weight": (h,)}
    ):
      raise ValueError(f"invalid Mamba layer {i}")
    # Both Falcon implementations keep the unweighted norms as non-persistent buffers.
    if {n: tuple(b.shape) for n, b in block.named_buffers(remove_duplicate=False)} != {
      f"mixer.{name}.weight": (size,) for name, size in buffers.items()
    } or any(
      "weight" not in getattr(m, name)._non_persistent_buffers_set
      or getattr(m, name).variance_epsilon != cfg.mixer_rms_eps
      for name in buffers
    ):
      raise ValueError(f"invalid Mamba buffers at layer {i}")
  return {
    "attention_or_ssm": depth * sum(math.prod(v) for v in shapes.values()),
    "dense_ffn": 0,
    "norm": (depth + 1) * h,
  }


def _qwen4_expert_inventory(stack, cfg, depth: int) -> dict[str, int]:
  """Every text block must have exactly the routed and shared FFNs, with separate gates."""
  h, e = cfg.hidden_size, cfg.num_experts
  r, s = cfg.moe_intermediate_size, cfg.shared_expert_intermediate_size
  if any(type(v) is not int or v <= 0 for v in (h, e, r, s)):
    raise ValueError("invalid Qwen4 expert widths")
  shapes = {
    "gate.weight": (e, h),
    "experts.gate_up_proj": (e, 2 * r, h),
    "experts.down_proj": (e, h, r),
    "shared_expert.gate_proj.weight": (s, h),
    "shared_expert.up_proj.weight": (s, h),
    "shared_expert.down_proj.weight": (h, s),
    "shared_expert_gate.weight": (1, h),
  }
  seen = set()
  for i, layer in enumerate(stack.layers):
    block = layer.mlp
    params = dict(block.named_parameters(remove_duplicate=False))
    if (
      type(block).__name__ != "Qwen4MoeTextSparseMoeBlock"
      or {name: tuple(p.shape) for name, p in params.items()} != shapes
      or len(set(params.values())) != len(shapes)
      or seen.intersection(params.values())
    ):
      raise ValueError(f"invalid Qwen4 expert projections at layer {i}")
    seen.update(params.values())
  return {
    "dense_ffn": 0,
    "router": depth * e * h,
    "moe_routed": depth * 3 * e * r * h,
    "moe_shared": depth * (3 * s + 1) * h,
  }


def _rwkv_inventory(stack, cfg, depth: int) -> dict[str, int]:
  """Time mixing has its own channel count. Only channel mixing owns the dense FFN."""
  from torch import nn

  h, a, f = cfg.hidden_size, cfg.attention_hidden_size, cfg.intermediate_size
  if (
    any(type(n) is not int or n <= 0 for n in (h, a, f))
    or type(stack).__name__ != "RwkvModel"
    or set(dict(stack.named_children())) != {"embeddings", "blocks", "ln_out"}
    or len(stack.blocks) != depth
    or type(stack.ln_out) is not nn.LayerNorm
    or stack.ln_out.normalized_shape != (h,)
  ):
    raise ValueError("invalid RWKV backbone")
  time = {
    "time_decay": (a,),
    "time_first": (a,),
    "time_mix_key": (1, 1, h),
    "time_mix_value": (1, 1, h),
    "time_mix_receptance": (1, 1, h),
    "key.weight": (a, h),
    "value.weight": (a, h),
    "receptance.weight": (a, h),
    "output.weight": (h, a),
  }
  channel = {
    "time_mix_key": (1, 1, h),
    "time_mix_receptance": (1, 1, h),
    "key.weight": (f, h),
    "value.weight": (h, f),
    "receptance.weight": (h, h),
  }
  for i, block in enumerate(stack.blocks):
    norms = {"ln1", "ln2", "pre_ln"} if i == 0 else {"ln1", "ln2"}
    if (
      type(block).__name__ != "RwkvBlock"
      or block.layer_id != i
      or set(dict(block.named_children())) != norms | {"attention", "feed_forward"}
      or any(
        type(getattr(block, n)) is not nn.LayerNorm
        or getattr(block, n).eps != cfg.layer_norm_epsilon
        for n in norms
      )
      or type(block.attention).__name__ != "RwkvSelfAttention"
      or block.attention.attention_hidden_size != a
      or type(block.feed_forward).__name__ != "RwkvFeedForward"
    ):
      raise ValueError(f"invalid RWKV layer {i}")
    expected = {f"{n}.{role}": (h,) for n in norms for role in ("weight", "bias")}
    for name, shapes in (("attention", time), ("feed_forward", channel)):
      mix = getattr(block, name)
      projections = {key.split(".")[0] for key in shapes if key.endswith(".weight")}
      if (
        mix.layer_id != i
        or set(dict(mix.named_children())) != projections | {"time_shift"}
        or type(mix.time_shift) is not nn.ZeroPad2d
        or mix.time_shift.padding != (0, 0, 1, -1)
        or any(type(getattr(mix, p)) is not nn.Linear for p in projections)
      ):
        raise ValueError(f"invalid RWKV {name} at layer {i}")
      expected.update({f"{name}.{k}": shape for k, shape in shapes.items()})
    if {n: tuple(p.shape) for n, p in block.named_parameters(remove_duplicate=False)} != expected:
      raise ValueError(f"invalid RWKV parameters at layer {i}")
  return {
    "attention_or_ssm": depth * sum(math.prod(v) for v in time.values()),
    "dense_ffn": depth * sum(math.prod(v) for v in channel.values()),
    "norm": (4 * depth + 4) * h,
  }


def _ffn_activation(stack, cfg, depth: int | None) -> str:
  """Probe the gate at each layer, including FFNs with no activation submodule."""
  from copy import copy

  import torch
  from transformers.activations import ACT2FN

  family = cfg.model_type
  blocks = getattr(stack, _STACK_ATTRS.get(family, "layers"))
  if type(depth) is not int or not blocks or len(blocks) != depth:
    raise ValueError("incomplete FFN activation stack")
  x = torch.tensor([[[-2.0, -0.5, 0.5, 2.0]]], device="cpu", dtype=torch.float32)
  eye = torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
  name = {"falcon": getattr(cfg, "activation", None), "bloom": "bloom_gelu", "rwkv": "relu2"}.get(
    family, "silu"
  )
  if family == "falcon" and name not in ACT2FN:
    raise ValueError("unknown Falcon activation")
  if family == "recurrent_gemma":
    name = cfg.hidden_activation
  for i, block in enumerate(blocks):
    if family == "recurrent_gemma":
      reference = ACT2FN[name]
      branches = [block.mlp_block]
      if cfg.layer_types[i] == "linear_attention":
        branches.append(block.temporal_block)
      for branch in branches:
        fn = getattr(branch, "act_fn", None)
        if fn is None or type(fn) is not type(reference) or not torch.equal(fn(x), reference(x)):
          raise ValueError(f"wrong RecurrentGemma activation at layer {i}")
      weights = {
        k: x.new_zeros(x.size(-1)) if k.endswith("bias") else eye
        for k, _ in block.mlp_block.named_parameters()
      }
      weights["up_proj.weight"] = -eye
      actual = torch.func.functional_call(block.mlp_block, weights, (x,), strict=True)
      expected = -x * reference(x)
    elif family in ("falcon", "bloom"):
      # Disable BLOOM's functional dropout without changing the reference model.
      mlp = copy(block.mlp)
      mlp.training = False
      if family == "falcon":
        reference = ACT2FN[name]
        if type(getattr(mlp, "act", None)) is not type(reference):
          raise ValueError(f"wrong Falcon activation at layer {i}")
        args, expected = (x,), reference(x)
      else:
        if type(getattr(mlp, "gelu_impl", None)).__name__ != "BloomGelu":
          raise ValueError(f"wrong BLOOM activation at layer {i}")
        args = (x, torch.zeros_like(x))
        expected = torch.nn.functional.gelu(x, approximate="tanh")
      weights = {
        k: eye if k.endswith("weight") else x.new_zeros(x.size(-1))
        for k, _ in mlp.named_parameters()
      }
      actual = torch.func.functional_call(mlp, weights, args, strict=True)
    elif family == "rwkv":
      # Neutral time mixing and a zero receptance logit leave half the activated key.
      weights = {
        "key.weight": eye,
        "value.weight": eye,
        "receptance.weight": torch.zeros_like(eye),
        "time_mix_key": torch.ones_like(x),
        "time_mix_receptance": torch.ones_like(x),
      }
      actual, _ = torch.func.functional_call(block.feed_forward, weights, (x,), strict=True)
      expected = torch.relu(x).square() / 2
    else:
      ffn = block.feed_forward
      if family == "lfm2_moe" and i >= cfg.num_dense_layers:
        experts = getattr(ffn, "experts", None)
        if experts is None or getattr(experts, "act_fn", None) is not torch.nn.functional.silu:
          raise ValueError(f"wrong expert activation at layer {i}")
        # Exercise the packed gate and up projections through one selected expert.
        weights = {
          "gate_up_proj": torch.cat((eye, -eye)).expand(cfg.num_experts, -1, -1),
          "down_proj": eye.expand(cfg.num_experts, -1, -1),
        }
        args = (x[0], x.new_zeros((1, 1), dtype=torch.long), x.new_ones((1, 1)))
        actual = torch.func.functional_call(experts, weights, args, strict=True)
        expected = -x[0].square() * torch.sigmoid(x[0])
      else:
        # Opposite signs distinguish the activated projection from its multiplier.
        if type(ffn).__name__ not in ("Lfm2MLP", "Lfm2MoeMLP"):
          raise ValueError(f"missing dense activation at layer {i}")
        weights = {"w1.weight": eye, "w2.weight": eye, "w3.weight": -eye}
        actual = torch.func.functional_call(ffn, weights, (x,), strict=True)
        expected = -x.square() * torch.sigmoid(x)
    if actual.shape != expected.shape or not torch.allclose(actual, expected):
      raise ValueError(f"wrong FFN activation at layer {i}")
  return name


def _stack_norm_eps(stack, cfg, depth: int | None, decoder: bool) -> float:
  """Require the complete set of norm sites for this tower, including optional final norms."""
  import torch

  family = cfg.model_type
  if type(depth) is not int or depth <= 0:
    raise ValueError("missing normalization stack depth")
  prefix = "layers"
  roles = ["self_attn_layer_norm", "final_layer_norm"]
  sites = set()
  if family == "distilbert":
    prefix = "transformer.layer"
    roles = ["sa_layer_norm", "output_layer_norm"]
    sites.add("embeddings.LayerNorm")
  elif family == "bart":
    sites.add("layernorm_embedding")
    if decoder:
      roles.append("encoder_attn_layer_norm")
  elif family == "opt":
    if cfg.do_layer_norm_before and not cfg._remove_final_layer_norm:
      sites.add("final_layer_norm")
  elif family == "olmo":
    roles = ["input_layernorm", "post_attention_layernorm"]
    sites.add("norm")
  elif family == "recurrent_gemma":
    roles = ["temporal_pre_norm", "channel_pre_norm"]
    sites.add("final_norm")
  sites.update(f"{prefix}.{i}.{role}" for i in range(depth) for role in roles)
  suffix = "RMSNorm" if family == "recurrent_gemma" else "LayerNorm"
  norms = {name: mod for name, mod in stack.named_modules() if type(mod).__name__.endswith(suffix)}
  if norms.keys() != sites:
    raise ValueError(f"incomplete {family} normalization sites")
  width = cfg.hidden_size
  if family == "recurrent_gemma":
    for path, norm in norms.items():
      if (
        type(norm).__name__ != "RecurrentGemmaRMSNorm"
        or norm.eps != cfg.rms_norm_eps
        or norm.weight.shape != (width,)
      ):
        raise ValueError(f"wrong normalization at {path}")
    return cfg.rms_norm_eps
  if family == "olmo":
    # OLMo passes epsilon directly to functional layer_norm. Low variance exposes the difference.
    if width < 2:
      raise ValueError("insufficient OLMo normalization width")
    x = torch.linspace(-0.003, 0.003, width, device="cpu", dtype=torch.float32)
    ref = torch.nn.functional.layer_norm(x, (width,), eps=1e-5)
    for path, norm in norms.items():
      if type(norm).__name__ != "OlmoLayerNorm" or not torch.equal(norm(x), ref):
        raise ValueError(f"wrong normalization at {path}")
    return 1e-5
  eps = 1e-12 if family == "distilbert" else 1e-5
  for path, norm in norms.items():
    if type(norm) is not torch.nn.LayerNorm or norm.normalized_shape != (width,) or norm.eps != eps:
      raise ValueError(f"wrong normalization at {path}")
  return eps


def _position_layer_type(block, i: int, cfg) -> str:
  family = cfg.model_type
  if family == "gpt_neo":
    outer = block.attn
    attn = outer.attention
    if (
      type(attn).__name__ != "GPTNeoSelfAttention"
      or outer.layer_id != i
      or attn.layer_id != i
      or not attn.is_causal
      or attn.attention_type not in ("global", "local")
      or attn.attention_type != outer.attention_type
      or len(cfg.attention_layers) != cfg.num_hidden_layers
      or attn.attention_type != cfg.attention_layers[i]
    ):
      raise ValueError(f"layer {i}: inconsistent GPT-Neo attention selector")
    return "sliding_attention" if attn.attention_type == "local" else "full_attention"
  if family == "bloom":
    attn = block.self_attention
    # The older eager BloomAttention receives its causal mask from the parent.
    valid = (
      type(attn).__name__ == "BloomAttention"
      and attn.layer_idx == i
      and attn.num_heads == cfg.num_attention_heads
      and getattr(attn, "is_causal", True)
    )
  else:
    distil = family == "distilbert"
    attn = block.attention if distil else block.attention.self
    valid = (
      type(attn).__name__ == _ENCODER_BLOCKS[family] + "SelfAttention"
      and not attn.is_causal
      and (distil or (attn.layer_idx == i and not attn.is_decoder and not block.is_decoder))
      and not hasattr(block, "crossattention")
    )
  if not valid:
    raise ValueError(f"layer {i}: inconsistent {family} self-attention")
  return "full_attention"


def _position_inventory(stack, cfg, depth: int, decoder: bool) -> tuple[str, dict[str, int]]:
  """Establish a non-rotary mechanism and bind its table to the relevant parameter role."""
  import torch

  family = cfg.model_type
  if any(hasattr(m, "rotary_emb") for m in stack.modules()):
    raise ValueError("unexpected rotary position module")
  tables = {
    name: m
    for name, m in stack.named_modules()
    if isinstance(m, torch.nn.Embedding) and not name.endswith("relative_attention_bias")
  }
  required = {"embedding": sum(m.weight.numel() for m in tables.values())}
  if family == "t5":
    # The bias is counted with attention, once per tower. The schedule checks its owner.
    required["attention_or_ssm"] = cfg.num_heads * (
      cfg.relative_attention_num_buckets
      + 4 * cfg.d_model * cfg.d_kv * depth * (2 if decoder else 1)
    )
    return "relative_attention_bias", required
  if family == "bloom":
    heads = cfg.num_attention_heads
    mask = torch.tensor([[0, 1, 1, 1]], device="cpu")
    bias = stack.build_alibi_tensor(mask, heads, torch.float32)
    power = 1 << (heads.bit_length() - 1)
    slopes = [2 ** (-8 * (j + 1) / power) for j in range(power)]
    slopes += [2 ** (-4 * (2 * j + 1) / power) for j in range(heads - power)]
    expected = torch.tensor(slopes, device="cpu", dtype=torch.float32)[
      :, None, None
    ] * mask.new_tensor([0, 0, 1, 2])
    if bias.shape != expected.shape or not torch.allclose(bias, expected):
      raise ValueError("inconsistent padded BLOOM ALiBi")
    return "alibi", required
  width = cfg.hidden_size
  offset = 0
  if family in ("bart", "opt"):
    key, offset = "embed_positions", 2
  elif family in _ENCODER_BLOCKS:
    key = "embeddings.position_embeddings"
    if family == "electra":
      width = cfg.embedding_size
  else:
    key = "wpe"
  table = tables.get(key)
  if (
    table is None
    or getattr(table, "offset", 0) != offset
    or tuple(table.weight.shape) != (cfg.max_position_embeddings + offset, width)
    or any(m is not table and m.weight is table.weight for m in tables.values())
  ):
    raise ValueError(f"invalid absolute position table {key}")
  return "absolute_positions", required


def _gptj_rotary_base(stack, cfg) -> float | None:
  """The meta buffer has no values. Rebuild four rows with the original rotary class."""
  from copy import copy

  import torch

  rotary = getattr(stack, "rotary_emb", None)
  dim = cfg.rotary_dim
  if (
    rotary is None
    or type(rotary).__name__ != "GPTJRotaryEmbedding"
    or getattr(rotary, "embed_positions", None) is None
    or tuple(rotary.embed_positions.shape) != (cfg.max_position_embeddings, dim or cfg.hidden_size)
    or any(b.attn.rotary_dim != dim for b in stack.h)
  ):
    raise ValueError("inconsistent GPT-J rotary positions")
  if not dim or dim <= 2 or dim % 2 or dim > cfg.hidden_size // cfg.num_attention_heads:
    return None
  small = copy(cfg)
  small.n_positions = 4
  with torch.device("cpu"):
    ids = torch.tensor([[0, 1, 3]])
    table = type(rotary)(small).embed_positions
    sin, cos = torch.func.functional_call(
      rotary, {"embed_positions": table}, (torch.ones(1), ids), strict=True
    )
    angles = ids.unsqueeze(-1) * 10_000.0 ** (-torch.arange(0, dim, 2) / dim)
  if (
    sin.shape != angles.shape
    or cos.shape != angles.shape
    or not torch.allclose(sin, angles.sin())
    or not torch.allclose(cos, angles.cos())
  ):
    raise ValueError("wrong GPT-J rotary frequencies")
  return 10_000.0


def _inventory_rows(doc, index, stack, fields, required, kind, reason, aliases=None):
  """Require a complete inventory before confirming a value or its inapplicability."""
  item = doc["components"][index]
  counts = item.get("parameters", {}).get("breakdown", {})
  rows = []
  status = "match"
  for key, n in required.items():
    value = counts.get(key)
    evidence = _field_evidence(doc, f"/components/{index}/parameters/breakdown/{key}", value)
    if evidence.get("state") == "conflict":
      status, reason = "conflict", f"conflicting_{kind}_inventory"
      break
    if type(value) is int and value != n:
      status, reason = "mismatch", f"wrong_{kind}_inventory"
      break
    if (
      type(value) is not int
      or evidence.get("state") != "known"
      or {s.get("kind") for s in evidence.get("sources", [])} != {"framework_model"}
    ):
      status, reason = "unknown", f"missing_{kind}_inventory"
  if aliases is not None:
    groups = item.get("parameters", {}).get("aliases")
    evidence = _field_evidence(doc, f"/components/{index}/parameters/aliases", groups)
    if evidence.get("state") == "conflict":
      status, reason = "conflict", "conflicting_zamba_aliases"
    elif status == "match":
      if aliases and (
        groups is None
        or evidence.get("state") != "known"
        or {s.get("kind") for s in evidence.get("sources", [])} != {"framework_model"}
      ):
        status, reason = "unknown", "missing_zamba_aliases"
      elif (
        sorted(
          sorted(g) for g in groups or [] if any(name.startswith("model.layers.") for name in g)
        )
        != aliases
      ):
        status, reason = "mismatch", "wrong_zamba_aliases"
  architecture = item.get("architecture", {})
  for field, expected in fields.items():
    value = architecture.get(field)
    unit = _DECLARATIONS.get(field, ("channels",))[0]
    if field == "rope_theta":
      unit = "base"
    elif field == "num_shared_experts":
      unit = "experts"
    row = _row(
      doc,
      field,
      f"/components/{index}/architecture/{field}",
      value,
      expected,
      f"framework_model:{type(stack).__name__}",
      unit,
    )
    if row["status"] not in ("conflict", "unsupported"):
      if expected is not None:
        if row["status"] == "not_applicable":
          row.update(status="mismatch", reason="active_expert_field")
        elif status != "match" and row["status"] == "match":
          row.update(status=status, reason=reason)
      elif not architecture:
        row.update(status="unknown", reason="missing_observation")
      elif value is not None:
        reason_key = "expert" if field in _INACTIVE_EXPERT_FIELDS else "attention"
        if field == "intermediate_size":
          reason_key = "dense"
        row.update(status="mismatch", reason=f"unexpected_{reason_key}_field")
      else:
        row.update(status="not_applicable" if status == "match" else status, reason=reason)
    rows.append(row)
  return rows


def _hybrid_sequence_elements(mixer, cfg, i: int, kind: str) -> int:
  """Count only attention and state weights. Gated RMSNorm has its own bucket."""
  h = cfg.hidden_size
  granite = cfg.model_type == "granitemoehybrid"
  shapes: dict[str, tuple[int, ...]]
  if kind == "full_attention":
    dim = getattr(cfg, "head_dim", h // cfg.num_attention_heads)
    q, kv = cfg.num_attention_heads * dim, cfg.num_key_value_heads * dim
    if (
      type(mixer).__name__ != ("GraniteMoeHybridAttention" if granite else "NemotronHAttention")
      or not mixer.is_causal
      or mixer.head_dim != dim
      or min(q, kv) <= 0
      or q % kv
      or mixer.num_key_value_groups != q // kv
    ):
      raise ValueError(f"invalid hybrid attention at layer {i}")
    shapes = {
      "q_proj.weight": (q, h),
      "k_proj.weight": (kv, h),
      "v_proj.weight": (kv, h),
      "o_proj.weight": (h, q),
    }
    if granite and cfg.attention_bias:
      shapes.update({name.replace("weight", "bias"): (s[0],) for name, s in shapes.items()})
  else:
    if type(mixer).__name__ != (
      "GraniteMoeHybridMambaLayer" if granite else "NemotronHMamba2Mixer"
    ):
      raise ValueError(f"invalid hybrid state mixer at layer {i}")
    (channels, kernel), (heads, dim, _) = _grouped_widths(cfg, mixer, i)
    width = heads * dim
    shapes = {
      "in_proj.weight": (width + channels + heads, h),
      "conv1d.weight": (channels, 1, kernel),
      "out_proj.weight": (h, width),
      "dt_bias": (heads,),
      "D": (heads,),
      "A_log": (heads,),
      "norm.weight": (width,),
    }
    proj_bias = cfg.mamba_proj_bias if granite else cfg.use_bias
    conv_bias = cfg.mamba_conv_bias if granite else cfg.use_conv_bias
    if proj_bias:
      shapes.update({"in_proj.bias": (width + channels + heads,), "out_proj.bias": (h,)})
    if conv_bias:
      shapes["conv1d.bias"] = (channels,)
  if (
    mixer.layer_idx != i
    or _has_expert_branch(mixer)
    or {k: tuple(p.shape) for k, p in mixer.named_parameters(remove_duplicate=False)} != shapes
  ):
    raise ValueError(f"wrong hybrid sequence projections at layer {i}")
  return sum(math.prod(shape) for k, shape in shapes.items() if k != "norm.weight")


def _hybrid_ffn_shapes(cfg, kind: str) -> dict[str, dict[str, tuple[int, ...]]]:
  """Expected FFN parameter axes by role, relative to a Granite layer or a Nemotron mixer."""
  h, n = cfg.hidden_size, cfg.num_local_experts
  if cfg.model_type == "granitemoehybrid":
    s, w = cfg.shared_intermediate_size, cfg.intermediate_size
    shared = {
      "shared_mlp.input_linear.weight": (2 * s, h),
      "shared_mlp.output_linear.weight": (h, s),
    }
    if not n:
      return {"moe_shared": shared}
    return {
      "moe_shared": shared,
      "router": {"block_sparse_moe.router.weight": (n, h)},
      "moe_routed": {
        "block_sparse_moe.experts.gate_up_proj": (n, 2 * w, h),
        "block_sparse_moe.experts.down_proj": (n, h, w),
      },
    }

  def pair(up, down, width):
    shapes = {up + ".weight": (width, h), down + ".weight": (h, width)}
    if cfg.mlp_bias:
      shapes.update({up + ".bias": (width,), down + ".bias": (h,)})
    return shapes

  if kind == "mlp":
    return {"dense_ffn": pair("up_proj", "down_proj", cfg.intermediate_size)}
  w, latent = cfg.moe_intermediate_size, cfg.moe_latent_size
  inner = h if latent is None else latent
  return {
    "moe_shared": pair(
      "shared_experts.up_proj", "shared_experts.down_proj", cfg.moe_shared_expert_intermediate_size
    ),
    "router": {"gate.weight": (n, h)},
    "moe_routed": {"experts.up_proj": (n, w, inner), "experts.down_proj": (n, inner, w)},
    "dense_ffn": {} if latent is None else pair("fc1_latent_proj", "fc2_latent_proj", inner),
  }


def _hybrid_expert_rows(doc, index, stack, cfg):
  """Granite has an FFN on each layer. Nemotron selects a single mixer per layer."""
  from torch import nn

  granite = cfg.model_type == "granitemoehybrid"
  schedule = cfg.layer_types
  depth = cfg.num_hidden_layers
  if not schedule or len(schedule) != depth or len(stack.layers) != depth:
    raise ValueError("incomplete hybrid layer schedule")
  routed = not granite_routing_disabled(cfg.model_type, vars(cfg)) if granite else "moe" in schedule
  fields: dict[str, int | None] = dict.fromkeys(_INACTIVE_EXPERT_FIELDS)
  if routed:
    n, top = cfg.num_local_experts, cfg.num_experts_per_tok
    if type(top) is not int or type(n) is not int or not 0 < top <= n:
      raise ValueError("invalid hybrid router dimensions")
    fields.update(
      num_experts=n,
      num_experts_per_tok=top,
      moe_intermediate_size=cfg.intermediate_size if granite else cfg.moe_intermediate_size,
    )
  if granite or routed:
    shared = cfg.shared_intermediate_size if granite else cfg.moe_shared_expert_intermediate_size
    fields.update(num_shared_experts=1, shared_intermediate_size=shared)
  counts: dict[str, int] = dict.fromkeys(("dense_ffn", "router", "moe_routed", "moe_shared"), 0)
  seen = set()
  sequence = 0
  for i, (kind, block) in enumerate(zip(schedule, stack.layers)):
    if block.block_type != kind:
      raise ValueError(f"wrong hybrid selector at layer {i}")
    params = dict(block.named_parameters(remove_duplicate=False))
    if len(set(params.values())) != len(params) or seen.intersection(params.values()):
      raise ValueError(f"shared hybrid parameters at layer {i}")
    seen.update(params.values())
    if granite:
      state = kind == "linear_attention"
      sparse = block.block_sparse_moe
      if (
        kind not in ("linear_attention", "full_attention")
        or type(block).__name__ != "GraniteMoeHybridDecoderLayer"
        or (block.self_attn if state else block.mamba) is not None
        or block.has_experts is not routed
        or (sparse is not None) != routed
        or (routed and type(sparse).__name__ != "GraniteMoeHybridMoE")
        or type(block.shared_mlp).__name__ != "GraniteMoeHybridMLP"
      ):
        raise ValueError(f"invalid Granite hybrid branches at layer {i}")
      sequence += _hybrid_sequence_elements(block.mamba if state else block.self_attn, cfg, i, kind)
      excluded = ("mamba.", "self_attn.", "input_layernorm.", "post_attention_layernorm.")
      params = {k: p for k, p in params.items() if not k.startswith(excluded)}
    else:
      mixer = block.mixer
      if (
        type(block).__name__ != "NemotronHBlock"
        or block.layer_idx != i
        or set(dict(block.named_children())) != {"mixer", "norm"}
      ):
        raise ValueError(f"wrong Nemotron-H owner at layer {i}")
      if kind in ("linear_attention", "full_attention"):
        sequence += _hybrid_sequence_elements(mixer, cfg, i, kind)
        continue
      sparse = mixer if kind == "moe" else None
      if (
        kind not in ("mlp", "moe")
        or type(mixer).__name__ != ("NemotronHMLP" if kind == "mlp" else "NemotronHMoE")
        or (kind == "mlp" and _has_expert_branch(mixer))
        or (
          kind == "moe"
          and cfg.moe_latent_size is None
          and not all(
            type(m) is nn.Identity for m in (mixer.fc1_latent_proj, mixer.fc2_latent_proj)
          )
        )
      ):
        raise ValueError(f"wrong Nemotron-H mixer at layer {i}")
      params = dict(mixer.named_parameters(remove_duplicate=False))
    if sparse is not None:
      router = sparse.router if granite else sparse.gate
      if (
        router.top_k != cfg.num_experts_per_tok
        or router.num_experts != cfg.num_local_experts
        or sparse.experts.num_experts != cfg.num_local_experts
      ):
        raise ValueError(f"wrong hybrid routing at layer {i}")
      if not granite and (
        router.num_group != cfg.n_group
        or router.topk_group != cfg.topk_group
        or router.num_group <= 0
        or router.num_experts % router.num_group
        or router.num_experts // router.num_group < 2
        or not 0 < router.topk_group <= router.num_group
        or router.top_k > router.topk_group * (router.num_experts // router.num_group)
        or dict(router.named_buffers()).get("e_score_correction_bias") is None
        or router.e_score_correction_bias.shape != (router.num_experts,)
      ):
        raise ValueError(f"wrong Nemotron-H router groups or correction bias at layer {i}")
    groups = _hybrid_ffn_shapes(cfg, kind)
    shapes = {k: s for group in groups.values() for k, s in group.items()}
    if (
      any(min(shape) <= 0 for shape in shapes.values())
      or {k: tuple(p.shape) for k, p in params.items()} != shapes
    ):
      raise ValueError(f"wrong hybrid projections at layer {i}")
    for role, group in groups.items():
      counts[role] += sum(math.prod(shape) for shape in group.values())

  if not any(counts.values()):
    # A sequence-only stack has no positive FFN count to corroborate the four zeros.
    counts["attention_or_ssm"] = sequence
  rows = _inventory_rows(doc, index, stack, fields, counts, "expert", "hybrid_feed_forward")
  rotary = granite and cfg.position_embedding_type == "rope"
  if (getattr(stack, "rotary_emb", None) is not None) != rotary:
    raise ValueError("wrong hybrid rotary selection")
  if not rotary and "full_attention" in schedule:
    if any(getattr(m, "rotary_emb", None) is not None for m in stack.modules()):
      raise ValueError("unexpected hybrid rotary module")
    rows.extend(
      _inventory_rows(
        doc,
        index,
        stack,
        {"rope_theta": None},
        {"attention_or_ssm": sequence},
        "position",
        "non_rotary_attention",
      )
    )
  return rows


def _gemma_attention_fields(stack, cfg) -> dict:
  """Each sliding block owns its projections and its own partial frequency grid."""
  import torch

  heads, kv, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
  owners = set()
  params = cfg.rope_parameters
  for i, (kind, layer) in enumerate(zip(cfg.layer_types, stack.layers, strict=True)):
    if framework_layer_type(layer, i) != kind:
      raise ValueError(f"layer {i}: wrong RecurrentGemma temporal block")
    if kind != "sliding_attention":
      continue
    attn = layer.temporal_block
    rotary = getattr(attn, "rotary_emb", None)
    factor = params.get("partial_rotary_factor", 1.0)
    if type(dim) is not int or type(factor) not in (int, float) or not 0 < factor <= 1:
      raise ValueError(f"layer {i}: invalid RecurrentGemma rotary dimensions")
    denominator = int(dim * factor)
    width = gemma_rotary_span(denominator, dim)
    if (
      type(heads) is not int
      or type(kv) is not int
      or not 0 < kv <= heads
      or heads % kv
      or type(cfg.hidden_size) is not int
      or attn.is_causal is not True
      or type(cfg.sliding_window) is not int
      or cfg.sliding_window <= 0
      or type(cfg.attention_bias) is not bool
      or attn.scaling != dim**-0.5
      or rotary is None
      or rotary in owners
      or type(rotary).__name__ != "RecurrentGemmaRotaryEmbedding"
      or rotary.config.rope_parameters != params
      or rotary.rope_type != "default"
      or params["rope_type"] != "default"
      or rotary.attention_scaling != 1.0
    ):
      raise ValueError(f"layer {i}: wrong RecurrentGemma heads or rotary grid")
    for name, expected_value in (
      ("hidden_size", cfg.hidden_size),
      ("sliding_window", cfg.sliding_window),
      ("layer_idx", i),
      ("num_attention_heads", heads),
      ("num_key_value_heads", kv),
      ("num_key_value_groups", heads // kv),
      ("head_dim", dim),
    ):
      if not _same_value(expected_value, getattr(attn, name, None), ""):
        raise ValueError(f"layer {i}: wrong RecurrentGemma {name}")
    owners.add(rotary)
    error = f"layer {i}: wrong RecurrentGemma rotary"
    initial, _, _ = _rotary_grid(params, width, None, 0, error, denominator=denominator)
    # Meta tables establish layout and ownership only. Check any materialized
    # values independently, including the original table used for resets.
    for name in ("inv_freq", "original_inv_freq"):
      grid = getattr(rotary, name, None)
      if (
        not isinstance(grid, torch.Tensor)
        or grid in owners
        or grid.shape != initial.shape
        or grid.dtype != torch.float32
        or (
          not grid.is_meta and not torch.allclose(grid.cpu().double(), initial, rtol=1e-6, atol=0)
        )
      ):
        raise ValueError(f"{error} inverse frequencies in {name}")
      owners.add(grid)
    for role, count in (("q_proj", heads), ("k_proj", kv), ("v_proj", kv), ("o_proj", heads)):
      proj = getattr(attn, role, None)
      shape = (count * dim, cfg.hidden_size)
      if role == "o_proj":
        shape = shape[::-1]
      if type(proj) is not torch.nn.Linear or (proj.out_features, proj.in_features) != shape:
        raise ValueError(f"layer {i}: wrong RecurrentGemma {role}")
      expected: dict[str, tuple[int, ...]] = {"weight": shape}
      if role == "o_proj" or cfg.attention_bias:
        expected["bias"] = shape[:1]
      tensors = dict(proj.named_parameters(remove_duplicate=False))
      if tensors.keys() != expected.keys():
        raise ValueError(f"layer {i}: wrong RecurrentGemma {role} parameters")
      for name, param in tensors.items():
        if param.shape != expected[name] or param in owners:
          raise ValueError(f"layer {i}: wrong RecurrentGemma {role}.{name}")
        owners.add(param)
  if not owners:
    return {}
  return {
    "num_attention_heads": (heads, "heads"),
    "num_key_value_heads": (kv, "heads"),
    "head_dim": (dim, "channels"),
    "rope_theta": (params["rope_theta"], "base"),
  }


def compare_framework_fields(model, doc: dict, component: str) -> list[dict]:
  """Supplement raw declarations with an independent full Transformers meta backbone."""
  import transformers
  from transformers.activations import ACT2FN

  if doc.get("provenance", {}).get("transformers_version") != transformers.__version__:
    raise ValueError("wrong Transformers version for module comparison")
  cfg = model.config
  family = cfg.model_type
  matches = [(i, c) for i, c in enumerate(doc["components"]) if c["id"] == component]
  if (
    len(matches) != 1
    or matches[0][1]["model_type"] != family
    or any(not p.is_meta for p in model.parameters())
  ):
    raise ValueError("expected a matching full meta backbone")
  index, item = matches[0]
  stack = model.base_model
  depth = getattr(cfg, "num_hidden_layers", None)
  if family in ("bart", "t5"):
    if component not in ("text_encoder", "decoder"):
      return []
    # Token tables can be tied. The audited encoder and decoder blocks own distinct weights.
    attr = _STACK_ATTRS.get(family, "layers")
    enc = getattr(stack.encoder, attr)
    dec = getattr(stack.decoder, attr)
    if not set(enc.parameters()).isdisjoint(dec.parameters()):
      raise ValueError("shared encoder and decoder block parameters")
    stack = stack.decoder if component == "decoder" else stack.encoder
    if family == "bart":
      depth = cfg.decoder_layers if component == "decoder" else cfg.encoder_layers
    else:
      depth = cfg.num_decoder_layers if component == "decoder" else cfg.num_layers
  elif component != "text":
    return []
  elif family == "opt":
    stack = stack.decoder
  expected = {}
  if family in (
    "bart",
    "bert",
    "bloom",
    "distilbert",
    "electra",
    "falcon",
    "gpt2",
    "gpt_neo",
    "gpt_neox",
    "gptj",
    "opt",
    "phi",
    "roberta",
    "t5",
    "xlm-roberta",
  ):
    if not isinstance(depth, int) or depth <= 0:
      raise ValueError("missing stack depth for KV projections")
    expected["num_key_value_heads"] = (_module_kv_heads(stack, family, depth), "heads")
  if family == "t5":
    layers = [m for name, m in stack.named_modules() if name.endswith(".DenseReluDense.act")]
    if len(layers) != depth or any(type(m) != type(ACT2FN[cfg.dense_act_fn]) for m in layers):
      raise ValueError("wrong T5 activation")
    expected["activation"] = (cfg.dense_act_fn, "function")
  if family in ("gpt_neox", "falcon", "bamba") and not getattr(cfg, "alibi", False):
    rotary = getattr(stack, "rotary_emb", None)
    active = family != "bamba" or any(hasattr(layer, "self_attn") for layer in stack.layers)
    if active and rotary is not None and rotary.rope_type == "default" and rotary.inv_freq.numel():
      expected["rope_theta"] = (rotary.config.rope_parameters["rope_theta"], "base")
      if family == "falcon":
        expected["max_position_embeddings"] = (rotary.max_seq_len_cached, "positions")
  if family == "olmoe":
    norms = {m.variance_epsilon for m in stack.modules() if hasattr(m, "variance_epsilon")}
    if norms != {cfg.rms_norm_eps}:
      raise ValueError("inconsistent OLMoE normalization")
    expected["norm_eps"] = (cfg.rms_norm_eps, "epsilon")
  if family in ("lfm2_moe", "mixtral", "qwen3_moe", "olmoe", "granitemoe"):
    if len(stack.layers) != depth or not any(hasattr(m, "experts") for m in stack.modules()):
      raise ValueError("missing routed expert modules")
    if any(
      name.rsplit(".", 1)[-1] in ("shared_mlp", "shared_expert", "shared_experts")
      for name, _ in stack.named_modules()
    ):
      raise ValueError("unexpected shared expert")
    expected["num_shared_experts"] = (0, "experts")
    expected["shared_intermediate_size"] = (0, "channels")
  elif family in ("granitemoehybrid", "nemotron_h"):
    return _hybrid_expert_rows(doc, index, stack, cfg)
  elif family in ("qwen2_moe", "qwen3_next", "qwen4_moe_text"):
    blocks = [b.mlp for b in stack.layers if hasattr(b.mlp, "experts")]
    shared = [getattr(b, "shared_expert", None) for b in blocks]
    if len(stack.layers) != depth or not shared or any(m is None for m in shared):
      raise ValueError("missing shared expert")
    expected["num_shared_experts"] = (1, "experts")
  inactive_rows = []
  recurrent = family in _RECURRENT_FAMILIES
  if recurrent or family in _DENSE_PROJECTIONS or family in ("zamba", "qwen4_moe_text"):
    if type(depth) is not int or depth <= 0:
      raise ValueError("invalid recurrent or dense stack depth")
    inactive = _INACTIVE_EXPERT_FIELDS
    kind, reason = "dense", "dense_feed_forward"
    aliases = None
    if recurrent:
      kind, reason = "recurrent", "recurrent_stack"
      params = [p for _, p in stack.named_parameters(remove_duplicate=False)]
      if len(params) != len(set(params)):
        raise ValueError("shared recurrent parameters")
      required = (
        _rwkv_inventory(stack, cfg, depth)
        if family == "rwkv"
        else _mamba_inventory(stack, cfg, depth)
      )
      if (
        sum(p.numel() for p in params) != sum(required.values()) + cfg.vocab_size * cfg.hidden_size
      ):
        raise ValueError("unexpected recurrent backbone parameters")
      inactive += _INACTIVE_ATTENTION_FIELDS
    elif family == "zamba":
      total, aliases = _zamba_ffn(stack, cfg, depth)
      required = {"dense_ffn": total}
    elif family == "qwen4_moe_text":
      required = _qwen4_expert_inventory(stack, cfg, depth)
      kind, reason = "expert", "all_sparse_feed_forward"
      inactive = ("intermediate_size",)
    else:
      required = {"dense_ffn": _dense_ffn_elements(stack, cfg, depth, component == "decoder")}
      if family in ("bloom", "falcon", "gpt_neo", "gptj"):
        # All original up/down projections have been checked against the constructor.
        down = _DENSE_PROJECTIONS[family][-1]
        expected["intermediate_size"] = (
          stack.h[0].mlp.get_submodule(down).weight.shape[1],
          "channels",
        )
    if kind != "expert":
      required.update(router=0, moe_routed=0, moe_shared=0)
    inactive_rows = _inventory_rows(
      doc, index, stack, dict.fromkeys(inactive), required, kind, reason, aliases
    )
  if family == "gptj" and (base := _gptj_rotary_base(stack, cfg)):
    expected["rope_theta"] = (base, "base")
  if family == "recurrent_gemma":
    vocab, hidden = stack.embed_tokens.weight.shape
    if (vocab, hidden) != (cfg.vocab_size, cfg.hidden_size):
      raise ValueError("wrong RecurrentGemma embedding dimensions")
    _gemma_state_owners(model)
    expected.update(_gemma_attention_fields(stack, cfg))
    expected.update(
      vocab_size=(vocab, "tokens"),
      hidden_size=(hidden, "channels"),
      intermediate_size=(cfg.intermediate_size, "channels"),
      num_hidden_layers=(len(stack.layers), "layers"),
    )
  if family in ("bloom", "falcon", "lfm2", "lfm2_moe", "rwkv", "recurrent_gemma"):
    expected["activation"] = (_ffn_activation(stack, cfg, depth), "function")
  if family in ("bart", "distilbert", "olmo", "opt", "recurrent_gemma"):
    expected["norm_eps"] = (_stack_norm_eps(stack, cfg, depth, component == "decoder"), "epsilon")
  rows = [
    _row(
      doc,
      field,
      f"/components/{index}/architecture/{field}",
      item.get("architecture", {}).get(field),
      value,
      f"framework_model:{type(stack).__name__}",
      unit,
    )
    for field, (value, unit) in expected.items()
  ]
  rows.extend(inactive_rows)
  if family in _SCHEDULE_FAMILIES:
    attr = _STACK_ATTRS.get(family, "layers")
    if family in _ENCODER_BLOCKS:
      attr = "transformer.layer" if family == "distilbert" else "encoder.layer"
    blocks = stack.get_submodule(attr) if "." in attr else getattr(stack, attr, ())
    if not depth or len(blocks) != depth:
      raise ValueError("incomplete framework layer schedule")
    kinds = [
      _seq2seq_layer_type(block, i, cfg, component == "decoder")
      if family in ("bart", "t5")
      else _position_layer_type(block, i, cfg)
      if family in _ENCODER_BLOCKS or family in ("gpt_neo", "bloom")
      else framework_layer_type(block, i)
      for i, block in enumerate(blocks)
    ]
    origin = f"framework_model:{type(stack).__name__}.{attr}"
    row = _schedule_row(doc, item, f"/components/{index}", None if None in kinds else kinds, origin)
    if None in kinds and row["status"] == "unknown":
      row.update(reason="unknown_framework_layer")
    if row["status"] == "match" and item["layers"][0].get("stack") != "layers":
      row.update(status="mismatch", reason="wrong_layer_stack")
    rows.append(row)
    if family == "deepseek_v32":
      mlps = [type(block.mlp).__name__ for block in blocks]
      if any(name not in ("DeepseekV32MLP", "DeepseekV32MoE") for name in mlps):
        raise ValueError("unknown DeepSeek V3.2 MLP")
      rows.append(_indexed_mlp_partition(doc, item, f"/components/{index}/layers", mlps, origin))
    if family in NON_ROTARY_TEXT_FAMILIES and None not in kinds:
      reason, required = _position_inventory(stack, cfg, depth, component == "decoder")
      rows.extend(
        _inventory_rows(doc, index, stack, {"rope_theta": None}, required, "position", reason)
      )
  return rows


def _check_trace_sources(doc: dict, row: dict, trace: dict, path: str, keys: Iterable[str]) -> None:
  if row["status"] != "match":
    return
  for key in keys:
    pointer = f"{path}/{key}"
    if not _known_field(doc, pointer, trace.get(key)):
      row.update(status="unknown", reason="missing_trace_evidence", missing=pointer)
      return


def _causal_rows(doc: dict, trace: dict, path: str, scope: dict, prefix: str) -> list[dict]:
  """The prompt predicts every position. A cached step predicts exactly one."""
  mode = trace["mode"]
  decode = mode == "decode"
  batch = trace.get("batch_size")
  length = 1 if decode else trace.get("seq_len")
  vocab = scope.get("vocab_size")
  source = "derived:single_token" if decode else "derived:batch_size,seq_len"
  inputs = [("input", "input_ids", [batch, length], source)]
  if not decode:
    inputs.append(("mask", "attention_mask", [batch, length], source))
  elif scope.get("model_type") != "rwkv":
    history = trace.get("cache_len")
    span = history + 1 if history is not None else None
    inputs.append(("mask", "attention_mask", [batch, span], "derived:cache_len+1"))
    inputs.append(("position", "position_ids", [batch, 1], source))
  outputs = [("output", "logits", [batch, length, vocab], f"{prefix}/vocab_size")]
  rows = []
  for key, ports, cache_prefix in (("inputs", inputs, "past_"), ("outputs", outputs, "present_")):
    tensors = trace.get(key) or []
    names = [t["name"] for t in tensors]
    if decode:
      # Only trailing state ports belong to the separate cache comparison.
      while names and names[-1].startswith(cache_prefix):
        names.pop()
    order = [name for _, name, _, _ in ports]
    if len(names) < len(order):
      # An omitted argument does not contradict the relative order of the others.
      order = [name for name in order if name in names]
    # Some causal heads promote reduced-precision activations to FP32.
    allowed = ("int64",) if key == "inputs" else ("float16", "bfloat16", "float32", "float64")
    for role, name, shape, source in ports:
      tensor = tensors[names.index(name)] if name in names else {}
      observed = tensor.get("shape")
      row = _row(
        doc,
        f"{mode}_{role}",
        f"{path}/{key}",
        observed,
        shape if None not in shape else None,
        source,
        "shape",
      )
      if (
        decode
        and trace.get("seq_len") is not None
        and (type(trace["seq_len"]) is not int or trace["seq_len"] != 1)
      ):
        row.update(status="mismatch", reason="not_single_token")
      elif any(axis is not None and (type(axis) is not int or axis < 1) for axis in shape):
        row.update(status="mismatch", reason="invalid_request_dimension")
      elif len(names) > len(order):
        row.update(status="mismatch", reason="unexpected_tensor")
      elif name in order and name not in names:
        row.update(status="mismatch", reason="wrong_role")
      elif tensor and (names.count(name) != 1 or names.index(name) != order.index(name)):
        row.update(status="mismatch", reason="invalid_tensor_order")
      elif tensor and tensor.get("dtype") not in allowed:
        row.update(status="mismatch", reason="wrong_dtype")
      elif observed is not None and (
        len(observed) != len(shape)
        or any(
          type(got) is not int or (want is not None and got not in (want, -1))
          for got, want in zip(observed, shape, strict=True)
        )
      ):
        row.update(status="mismatch", reason="wrong_shape")
      elif row["status"] == "mismatch" and observed and -1 in observed:
        row.update(status="unknown", reason="dynamic_axis")
      elif row["status"] == "match" and trace.get("seq_len") is None:
        row.update(status="unknown", reason="missing_step_length")
      if tensor:
        _check_port_sources(doc, row, [(names.index(name), tensor)])
      keys = ("mode", "batch_size", "seq_len")
      if decode and role == "mask":
        keys += ("cache_len",)
      _check_trace_sources(doc, row, trace, path, keys)
      rows.append(row)
  return rows


def _attention_schedule(cfg: dict, depth: int) -> tuple[list[str], int | None]:
  """Resolve effective windows from the installed config class, independent of reported labels."""
  family = cfg["model_type"]
  cls = CONFIG_MAPPING[family]
  if family in ("qwen2", "qwen3", "qwen2_moe", "dots1", "smollm3", "olmo3", "recurrent_gemma"):
    # Only pass keys that select cache geometry. Bound expansion by the actual layer table.
    keys = (
      "layer_types",
      "sliding_window",
      "use_sliding_window",
      "max_window_layers",
      "no_rope_layers",
      "no_rope_layer_interval",
    )
    if family == "recurrent_gemma":
      keys = ("block_types", "attention_window_size", "sliding_window")
    try:
      args = {k: cfg[k] for k in keys if k in cfg}
      args["num_hidden_layers"] = depth
      effective = cls(**args)
    except (IndexError, TypeError, ZeroDivisionError) as exc:
      raise ValueError(f"invalid {family} attention schedule") from exc
    kinds, window = effective.layer_types, effective.sliding_window
    if family == "recurrent_gemma" and "sliding_attention" in kinds and window == 1:
      raise ValueError("invalid recurrent_gemma attention_window_size for decode")
  else:
    window = None
    if family in ("mistral", "mixtral", "starcoder2", "phi3") or (
      family == "qwen3_moe" and cfg.get("use_sliding_window")
    ):
      window = cfg.get("sliding_window", getattr(cls, "sliding_window", None))
    kinds = ["full_attention" if window is None else "sliding_attention"] * depth
  if "sliding_attention" in kinds and (type(window) is not int or window < 1):
    raise ValueError(f"invalid {family} sliding_window")
  return kinds, window


def _fixed_states(cfg: dict, dtype: str | None) -> list[tuple]:
  """Fixed planes per recurrent block, without the batch axis."""
  family = cfg["model_type"]

  def dim(key: str) -> int | None:
    value = cfg.get(key)
    if value is not None and (type(value) is not int or value <= 0):
      raise ValueError(f"invalid {family} state dimension {key}")
    return value

  if family == "rwkv":
    return [
      (f"recurrent_{{}}_{j}", dtype if j < 2 else "float32", [dim("hidden_size")]) for j in range(5)
    ]
  if family in ("lfm2", "lfm2_moe"):
    return [("conv_{}", dtype, [dim("hidden_size"), dim("conv_L_cache")])]
  if family == "recurrent_gemma":
    channels = dim("lru_width") or dim("hidden_size")
    width = dim("conv1d_width") or getattr(CONFIG_MAPPING[family], "conv1d_width", None)
    kernel = width - 1 if width else None
    state = [channels]
  elif family in ("mamba", "falcon_mamba"):
    # A serialized intermediate_size overrides expand, e.g. Falcon Mamba.
    channels = dim("intermediate_size")
    if channels is None and dim("hidden_size") and dim("expand"):
      channels = cfg["hidden_size"] * cfg["expand"]
    kernel, state = dim("conv_kernel"), [channels, dim("state_size")]
  elif family == "zamba":
    heads, kernel = dim("n_mamba_heads"), dim("mamba_d_conv")
    hidden, expand = dim("hidden_size"), dim("mamba_expand")
    channels = hidden * expand if hidden and expand else None
    if heads and channels and channels % heads:
      raise ValueError("invalid Zamba head grouping")
    state = [heads, channels // heads if heads and channels else None, dim("mamba_d_state")]
  elif family in ("qwen3_next", "qwen4_moe_text"):
    keys, values = dim("linear_num_key_heads"), dim("linear_num_value_heads")
    k, v = dim("linear_key_head_dim"), dim("linear_value_head_dim")
    if keys and values and values % keys:
      raise ValueError(f"invalid {family} head grouping")
    channels = 2 * keys * k + values * v if keys and values and k and v else None
    kernel, state = dim("linear_conv_kernel_dim"), [values, k, v]
  elif family in ("bamba", "granitemoehybrid", "nemotron_h"):
    if family == "nemotron_h":
      heads, width, size = dim("mamba_num_heads"), dim("mamba_head_dim"), dim("ssm_state_size")
      groups, kernel = dim("n_groups"), dim("conv_kernel")
    else:
      heads, width, size = dim("mamba_n_heads"), dim("mamba_d_head"), dim("mamba_d_state")
      groups, kernel = dim("mamba_n_groups"), dim("mamba_d_conv")
    if heads and groups and heads % groups:
      raise ValueError("invalid recurrent grouping")
    channels = heads * width + 2 * groups * size if heads and width and groups and size else None
    state = [heads, width, size]
  else:
    return []
  return [("conv_{}", dtype, [channels, kernel]), ("recurrent_{}", "float32", state)]


def _qwen4_states(cfg: dict, schedule: list[str], dtype: str | None) -> tuple | None:
  """Reconstruct grouped key, unpooled tail and optional PLE planes from raw dimensions."""

  def dim(name):
    value = cfg.get(name)
    if value is not None and (type(value) is not int or value < 1):
      raise ValueError(f"invalid Qwen4 cache dimension {name}")
    return value

  group, width, head = dim("indexer_compress_ratio"), dim("indexer_head_dim"), dim("head_dim")
  factor = (cfg.get("rope_parameters") or {}).get(
    "partial_rotary_factor", cfg.get("partial_rotary_factor")
  )
  if not (group and width and head and dim("indexer_kv_heads") == 1 and factor is not None):
    return None
  if type(factor) not in (float, int) or not 0 < factor <= 1 or width % group:
    raise ValueError("invalid Qwen4 indexer geometry")
  rotary = 2 * ((int(head * factor) + 1) // 2)
  if not 0 < rotary <= width:
    raise ValueError("invalid Qwen4 rotary width")
  schedule = schedule.copy()
  ple = []
  ids = cfg.get("ple_layer_ids")
  if ids:
    if not isinstance(ids, list) or any(type(i) is not int for i in ids):
      raise ValueError("invalid Qwen4 PLE layer IDs")
    streams, hidden, ngram, kernel = map(
      dim, ("hc_count", "hidden_size", "ngram_size", "ple_conv_kernel_size")
    )
    if not (streams and hidden and ngram and kernel) or ngram < 2 or kernel < 2:
      return None
    for layer in set(ids):
      if not 1 <= layer <= len(schedule) or schedule[layer - 1] != "linear_attention":
        raise ValueError("invalid Qwen4 PLE owner")
      schedule[layer - 1] = "ple"
    ple = [
      ("conv_{}_1", dtype, [hidden * streams, (kernel - 1) * ngram]),
      ("conv_{}_2", "int64", [ngram - 1]),
    ]
  return schedule, group, width, ("compression_tail_{}", dtype, [group, width + 2 * rotary]), ple


def _cache_rows(
  doc: dict, cfg: dict, dims: dict, declared: list[str] | None, item: dict, trace: dict, path: str
) -> list[dict]:
  """Reconstruct the state ports from source dimensions and original layer ownership."""
  family = cfg["model_type"]
  heads, width = dims.get("num_key_value_heads"), dims.get("head_dim")
  if (
    family == "falcon" and not cfg.get("new_decoder_architecture") and cfg.get("multi_query", True)
  ):
    heads = 1
  elif heads is None and family in ("phi", "llama", "gpt2", "falcon", "recurrent_gemma"):
    heads = dims.get("num_attention_heads")
  depth = dims.get("num_hidden_layers")
  layers = item.get("layers") or []
  folded = trace.get("folded")
  owners = {}
  missing = not layers or folded is None or depth is None
  invalid = bool(layers and depth and len(layers) != depth)
  window = None
  grouped = family == "qwen4_moe_text"
  if family in HYBRID_ATTENTION_TYPES or grouped:
    if declared is None:
      return [_row(doc, "cache_storage", path + "/cache", trace.get("cache"), None, None, "cache")]
    schedule = declared
  elif family in ("mamba", "falcon_mamba", "rwkv"):
    schedule = ["linear_attention"] * len(layers)
    if family == "rwkv" and schedule:
      schedule[0] = "linear_attention_layer0"
  else:
    schedule, window = (
      _attention_schedule(cfg, len(layers)) if layers and not invalid else ([], None)
    )
  invalid |= len(schedule) != len(layers)
  invalid |= declared is not None and schedule != declared
  growing = {"full_attention", "sliding_attention", "hybrid"}
  recurrent = {"linear_attention", "linear_attention_layer0", "conv", "hybrid"}
  batch, past, dtype = trace.get("batch_size"), trace.get("cache_len"), trace.get("dtype")
  states = _fixed_states(cfg, dtype)
  fixed_states = dict.fromkeys(recurrent, states)
  group = index_width = 0
  if grouped:
    layout = _qwen4_states(cfg, schedule, dtype)
    if layout is None:
      return [_row(doc, "cache_storage", path + "/cache", trace.get("cache"), None, None, "cache")]
    schedule, group, index_width, tail, ple = layout
    growing.add("indexed_attention")
    recurrent.add("ple")
    fixed_states["indexed_attention"] = [tail]
    fixed_states["ple"] = [("conv_{}_0", dtype, states[0][2]), *ple, states[1]]
  for i, layer in enumerate(layers):
    owner = layer.get("representative") if folded else i
    if (
      type(layer.get("index")) is not int
      or layer.get("index") != i
      or layer.get("stack") != "layers"
      or (folded is False and layer.get("representative") is not None)
    ):
      invalid = True
    if owner is None:
      missing = True
      continue
    if type(owner) is not int:
      invalid = True
      continue
    kind = schedule[i] if i < len(schedule) else None
    if kind not in growing | recurrent | {"moe", "mlp"}:
      invalid = True
    # Explicit label edits are diagnosed once by layer_types. In its absence
    # check the observed label here against the effective source schedule.
    if declared is None:
      if layer.get("type") is None:
        missing = True
      elif layer["type"] != kind:
        invalid = True
    if kind == "ple" and owner in owners:
      invalid = True
    if owners.setdefault(owner, kind) != kind:
      invalid = True
  if list(owners) != list(range(len(owners))):
    invalid = True

  rows = []
  mla = family in ("deepseek_v2", "deepseek_v3")
  pairs = {"key": width, "value": width}
  if mla:
    heads = 1
    pairs = {"kv_latent": cfg.get("kv_lora_rank"), "k_rope": cfg.get("qk_rope_head_dim")}
    if any(v is not None and (type(v) is not int or v <= 0) for v in pairs.values()):
      raise ValueError("invalid compressed cache width")
  source = f"derived:{family} state dimensions,batch_size,cache_len,dtype,layer ownership"
  request = ("mode", "batch_size", "dtype", "folded")
  if any(k in growing for k in schedule):
    request += ("cache_len",)
  for side, prefix, step in (("inputs", "past_", 0), ("outputs", "present_", 1)):
    ports = []
    for owner, kind in owners.items():
      length = past + step if past is not None else None
      if kind == "sliding_attention" and length is not None and window and window > 1:
        length = min(length, window - 1)
      if kind in growing:
        for role, dim in pairs.items():
          ports.append((f"{prefix}{role}_{owner}", dtype, [batch, heads, length, dim]))
      if grouped and kind == "indexed_attention":
        capacity = (length + group - 1) // group if length is not None else None
        ports.append((f"{prefix}indexer_{owner}", dtype, [batch, capacity, index_width]))
      for role, precision, axes in fixed_states.get(kind, []):
        ports.append((prefix + role.format(owner), precision, [batch, *axes]))
    # Evidence pointers index the full argument list, including logits and request ports.
    indexed = [(j, t) for j, t in enumerate(trace.get(side) or []) if t["name"].startswith(prefix)]
    tensors = [t for _, t in indexed]
    row = _ordered_ports(doc, "cache_" + side[:-1], f"{path}/{side}", tensors, ports, source)
    _check_port_sources(doc, row, indexed)
    _check_trace_sources(doc, row, trace, path, request)
    if invalid:
      row.update(status="mismatch", reason="invalid_cache_owner")
    elif missing and (row["status"] == "match" or not owners and row["status"] == "mismatch"):
      row.update(status="unknown", reason="missing_decode_layout")
    rows.append(row)
  # Slopes are per sequence and expand the original layers even in a folded graph.
  first, second = pairs.values()
  rate = heads * (first + second) if heads and first and second else None
  if grouped and rate:
    rate += index_width // group
  rates = [rate if k in growing else 0 for k in schedule]
  known = len(rates) == depth and None not in rates
  total = sum(r for r in rates if r is not None) if known else None
  count = sum(k in recurrent for k in schedule)
  fixed = 0
  for label in schedule:
    for _, precision, axes in fixed_states.get(label, []):
      size = 8 if precision == "int64" else _CACHE_BYTES.get(precision)
      if None in axes or not size:
        fixed = None
        break
      fixed += math.prod(axes) * size
    if fixed is None:
      break
  kind = "mla_compressed" if mla else "standard_kv"
  if count:
    kind = "hybrid" if any(k in growing for k in schedule) else "linear_state"
  size = _CACHE_BYTES.get(dtype or "")
  expected = {
    "cache_kind": kind,
    # A recurrent layer has zero growth even if the KV width or full depth is absent.
    "per_layer_elems_per_token": rates or None,
    "total_elems_per_token": total,
    "total_bytes_per_token": total * size if total is not None and size else None,
    # Reported owners alone cannot establish a full-stack recurrent total.
    "fixed_state_bytes": None if count and len(schedule) != depth else fixed,
  }
  origin = f"derived:{family} per-layer growth and fixed states,dtype_bytes"
  row = _row(doc, "cache_storage", path + "/cache", trace.get("cache"), expected, origin, "cache")
  storage = _cache_measurements(doc, row)
  _check_trace_sources(doc, storage, trace, path, ("mode", "dtype"))
  rows.append(storage)
  return rows


def _indexed_cache_row(doc: dict, cfg: dict, item: dict, trace: dict, path: str) -> dict:
  """Check V3.2 decode evidence even when only the portable report survives."""
  depth = cfg.get("num_hidden_layers")
  widths: list[int] = []
  for key in ("kv_lora_rank", "qk_rope_head_dim", "index_head_dim"):
    value = cfg.get(key)
    if value is not None:
      if type(value) is not int or value <= 0:
        raise ValueError(f"invalid indexed cache dimension {key}")
      widths.append(value)
  cache = trace.get("cache") or {}
  dtype = trace.get("dtype", "")
  size = _CACHE_BYTES.get(dtype)
  width = sum(widths)
  expected = depth * width * size if depth and len(widths) == 3 and size else None
  row = _row(
    doc,
    "indexed_cache",
    path + "/cache/total_bytes_per_token",
    cache.get("total_bytes_per_token"),
    expected,
    "derived:num_hidden_layers*(kv_lora_rank+qk_rope_head_dim+index_head_dim)*dtype_bytes",
    "bytes/token/sequence",
  )
  if row["status"] != "match" or depth is None:
    return row
  layers = item.get("layers", [])
  batch, past, step = trace.get("batch_size"), trace.get("cache_len"), trace.get("seq_len")
  if (
    len(layers) != depth
    or past is None
    or step is None
    or batch is None
    or trace.get("folded") is None
  ):
    return dict(row, status="unknown", reason="missing_decode_layout")
  owners = set()
  for i, layer in enumerate(layers):
    owner = layer.get("representative") if trace["folded"] else i
    if (
      type(layer.get("index")) is not int
      or layer.get("index") != i
      or type(owner) is not int
      or not 0 <= owner <= len(owners)
      or (not trace["folded"] and layer.get("representative") is not None)
    ):
      return dict(row, status="mismatch", reason="invalid_cache_owner")
    owners.add(owner)
  if (
    cache.get("cache_kind") != "mla_compressed"
    or not _cache_value_matches(cache.get("fixed_state_bytes"), 0)
    or not _cache_value_matches(cache.get("total_elems_per_token"), depth * width)
    or not _cache_value_matches(cache.get("per_layer_elems_per_token"), [width] * depth)
  ):
    return dict(row, status="mismatch", reason="wrong_cache_growth")

  latent, rotary, index = widths
  for key, prefix, length in (("inputs", "past_", past), ("outputs", "present_", past + step)):
    if not trace.get(key):
      return dict(row, status="unknown", reason="missing_" + key)
    slots = [t for t in trace[key] if t["name"].startswith(prefix)]
    actual = {t["name"]: (t["shape"], t["dtype"]) for t in slots}
    required = {
      f"{prefix}{kind}_{i}": (shape, dtype)
      for i in owners
      for kind, shape in (
        ("kv_latent", [batch, 1, length, latent]),
        ("k_rope", [batch, 1, length, rotary]),
        ("indexer", [batch, length, index]),
      )
    }
    observed = _row(
      doc, "indexed_cache", f"{path}/{key}", actual, required, row["source"], "tensors"
    )
    if observed["status"] not in ("match", "mismatch"):
      return observed
    if len(actual) != len(slots) or actual != required:
      return dict(observed, status="mismatch", reason="wrong_cache_" + key)
  return row


def _ordered_ports(
  doc: dict, field: str, path: str, tensors: list[dict], ports: list[tuple], source: str
) -> dict:
  """Compare ordered wrapper arguments, retaining contradictions beside dynamic axes."""
  expected = [{"name": name, "dtype": dtype, "shape": shape} for name, dtype, shape in ports]
  row = _row(doc, field, path, tensors, expected, source, "tensors")
  if row["status"] not in ("match", "mismatch"):
    return row
  if len(tensors) > len(ports):
    return dict(row, status="mismatch", reason="unexpected_tensor")
  missing = len(tensors) < len(ports)
  if missing:
    supplied = {t["name"] for t in tensors}
    ports = [port for port in ports if port[0] in supplied]
    if len(ports) != len(tensors):
      return dict(row, status="mismatch", reason="wrong_role")
  for tensor, (name, dtype, shape) in zip(tensors, ports):
    if tensor.get("name") != name:
      return dict(row, status="mismatch", reason="wrong_role", tensor=name)
    actual = tensor.get("dtype")
    allowed = (
      ("int64",)
      if name in ("input_ids", "attention_mask", "decoder_input_ids")
      or (dtype == "int64" and re.fullmatch(r"(past|present)_conv_\d+_2", name))
      else ("float16", "bfloat16", "float32", "float64")
    )
    if actual is not None and (actual not in allowed or dtype is not None and actual != dtype):
      return dict(row, status="mismatch", reason="wrong_dtype", tensor=name)
    axes = tensor.get("shape")
    missing |= not dtype or actual is None or axes is None
    if axes is None:
      continue
    if (
      not isinstance(axes, list)
      or len(axes) != len(shape)
      or any(
        type(got) is not int or (want is not None and got not in (want, -1))
        for got, want in zip(axes, shape)
      )
    ):
      return dict(row, status="mismatch", reason="wrong_shape", tensor=name)
    missing |= -1 in axes or None in shape
  if missing:
    return dict(row, status="unknown", reason="incomplete_ports")
  return dict(row, status="match", reason="exact")


def _seq2seq_cache_row(
  doc: dict, cfg: dict, item: dict, trace: dict, path: str, positions: int | None
) -> dict:
  """Count self K/V per new token and cross K/V once per sequence over the full depth."""
  family = cfg["model_type"]
  separate_bias = family in ("t5", "mt5", "longt5")
  if family in _T5_FAMILIES:
    depth = cfg.get("num_decoder_layers") or cfg.get("num_layers")
    heads, head = cfg.get("num_heads"), cfg.get("d_kv")
    width = heads * head if heads and head else None
    formula = "2*num_heads*d_kv*decoder_depth"
  else:
    depth, width = cfg.get("decoder_layers"), cfg.get("d_model")
    formula = "2*d_model*decoder_layers"
  size = _CACHE_BYTES.get(trace.get("dtype", ""))
  growth = 2 * width * depth if width and depth else None
  layers = item.get("layers") or []
  folded = trace.get("folded")
  expected = {
    "cache_kind": "standard_kv",
    "per_layer_elems_per_token": [2 * width for _ in layers] if width and layers else None,
    "total_elems_per_token": growth,
    "total_bytes_per_token": growth * size if growth and size else None,
    "fixed_state_bytes": growth * positions * size if growth and positions and size else None,
  }
  cache = trace.get("cache")
  speech = cfg["model_type"] == "whisper"
  extent = "max_source_positions" if speech else "encoder_hidden_states.shape[1]"
  source = f"derived:{formula}, {extent}, dtype"
  field = "whisper_cache" if speech else "cache_storage"
  row = _row(doc, field, path + "/cache", cache, expected, source, "cache")
  if cache is None or row["status"] not in ("match", "mismatch"):
    return row
  missing = not layers or folded is None or depth is None
  if layers and depth and len(layers) != depth:
    return dict(row, status="mismatch", reason="wrong_decoder_depth")
  for i, layer in enumerate(layers):
    owner = layer.get("representative")
    kind = "relative_bias_attention" if separate_bias and i == 0 else "full_attention"
    representative = int(separate_bias and i > 0)
    if (
      type(layer.get("index")) is not int
      or layer.get("index") != i
      or layer.get("stack") != "layers"
      or layer.get("type") not in (kind, None)
      or (folded and owner is not None and (type(owner) is not int or owner != representative))
      or (folded is False and owner is not None)
    ):
      return dict(row, status="mismatch", reason="invalid_cache_owner", layer=i)
    if layer.get("type") is None or (folded and owner is None):
      missing = True
  return _cache_measurements(doc, row, missing)


def _cache_value_matches(got, want) -> bool:
  # Zero growth is common for recurrent layers. False and 0.0 are not counts.
  return (
    type(got) is type(want)
    and got == want
    and (not isinstance(want, list) or all(type(n) is int for n in got))
  )


def _cache_measurements(doc: dict, row: dict, missing: bool = False) -> dict:
  """Compare each measurement so a missing value cannot hide a contradiction."""
  if row["status"] not in ("match", "mismatch"):
    return row
  cache = row["observed"]
  for key, want in row["expected"].items():
    got = cache.get(key)
    pointer = f"{row['pointer']}/{key}"
    if got is None or want is None:
      missing = True
    elif isinstance(want, list) and isinstance(got, list) and len(got) == len(want):
      missing |= not _known_field(doc, pointer, got)
      for i, (rate, expected) in enumerate(zip(got, want, strict=True)):
        if rate is None:
          missing = True
        elif type(rate) is not int or rate < 0 or (expected is not None and rate != expected):
          return dict(
            row, status="mismatch", reason="wrong_cache_storage", measurement=key, layer=i
          )
        else:
          missing |= expected is None or not _known_field(doc, f"{pointer}/{i}", rate)
    elif not _cache_value_matches(got, want):
      return dict(row, status="mismatch", reason="wrong_cache_storage", measurement=key)
    else:
      missing |= not _known_field(doc, pointer, got)
  if missing:
    return dict(row, status="unknown", reason="incomplete_cache")
  return dict(row, status="match", reason="exact")


def _decoder_selection(cfg: dict) -> tuple[str | None, bool]:
  """Return the official decoder class and whether its output is a hidden state."""
  from transformers.models.auto import modeling_auto as mappings

  family = cfg["model_type"]
  generation = (
    mappings.MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES.get("whisper")
    if family == "whisper"
    else mappings.MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES.get(family)
  )
  declared = cfg.get("architectures")
  if not declared or declared == [generation]:
    return generation, False
  base = mappings.MODEL_MAPPING_NAMES.get(family)
  if family != "whisper" and base and declared == [base]:
    return base, True
  return None, False


def _seq2seq_decoder_rows(doc: dict, cfg: dict, item: dict, path: str) -> list[dict]:
  """Check the decoder step, growing self cache and fixed encoder memory separately."""
  family = cfg["model_type"]
  speech = family == "whisper"
  t5 = family in _T5_FAMILIES
  width = cfg.get("d_model")
  positions = cfg.get("max_source_positions") if speech else None
  limit = cfg.get("max_target_positions") if speech else None
  if family in ("bart", "marian"):
    limit = cfg.get("max_position_embeddings")
  if positions is not None and (type(positions) is not int or positions <= 0):
    raise ValueError("invalid dimension max_source_positions")
  cls = item.get("resolved_class")
  expected_class, base = _decoder_selection(cfg)
  vocab_key = _decoder_vocab_key(cfg)
  role, channels = ("last_hidden_state", width) if base else ("logits", cfg.get(vocab_key))
  rows = []
  for i, trace in enumerate(item.get("traces", [])):
    location = f"{path}/traces/{i}"
    batch, dtype = trace.get("batch_size"), trace.get("dtype")
    decode = trace.get("mode") == "decode"
    step = trace.get("seq_len")
    tokens = 1 if decode else step
    past = trace.get("cache_len") if decode else 0
    if not speech:
      # The prompt wrapper uses equal lengths. In decode the memory has
      # its own observed length, shared with all cross K/V and fixed bytes.
      positions = step
      if decode:
        memory = next(
          (t for t in trace.get("inputs") or [] if t.get("name") == "encoder_hidden_states"), {}
        )
        shape = memory.get("shape") or []
        positions = shape[1] if len(shape) == 3 and type(shape[1]) is int and shape[1] > 0 else None
    inputs = [
      ("decoder_input_ids", "int64", [batch, tokens]),
      ("encoder_hidden_states", dtype, [batch, positions, width]),
    ]
    outputs = [(role, dtype, [batch, tokens, channels])]
    if decode:
      rows.append(_seq2seq_cache_row(doc, cfg, item, trace, location, positions))
      heads = cfg.get("num_heads" if t5 else "decoder_attention_heads")
      if not t5 and width and heads and width % heads:
        raise ValueError("decoder_attention_heads must divide d_model")
      head = cfg.get("d_kv") if t5 else (width // heads if width and heads else None)
      present = past + 1 if past is not None else None
      # The first T5 block can own the relative bias for the entire stack.
      count = len(item.get("layers") or [])
      if trace.get("folded"):
        count = 2 if family in ("t5", "mt5", "longt5") and count > 1 else 1
      for j in range(count):
        for kind in ("key", "value", "cross_key", "cross_value"):
          length = positions if kind.startswith("cross_") else past
          inputs.append((f"past_{kind}_{j}", dtype, [batch, heads, length, head]))
        for kind in ("key", "value"):
          outputs.append((f"present_{kind}_{j}", dtype, [batch, heads, present, head]))
    for side, ports, source in (
      (
        "inputs",
        inputs,
        "derived:/max_source_positions,/d_model" if speech else "derived:memory,/d_model",
      ),
      ("outputs", outputs, "/d_model" if base else "/" + vocab_key),
    ):
      row = _ordered_ports(
        doc,
        ("speech_" if speech else "decoder_") + side[:-1],
        f"{location}/{side}",
        trace.get(side) or [],
        ports,
        source,
      )
      if decode and step not in (1, None):
        row.update(status="mismatch", reason="not_single_token")
      elif limit and past is not None and tokens is not None and past + tokens > limit:
        row.update(status="mismatch", reason="position_limit_exceeded")
      elif side == "outputs" and cls and cls != expected_class:
        row.update(status="mismatch", reason="wrong_decoder_class")
      elif side == "outputs" and not cls and row["status"] == "match":
        row.update(status="unknown", reason="missing_decoder_class")
      elif step is None and row["status"] == "match":
        row.update(status="unknown", reason="missing_step_length")
      rows.append(row)
  return rows


def _mel_rows(doc: dict, scope: dict, prefix: str, item: dict, path: str) -> list[dict]:
  """Check fixed Mel features and encoded states without assuming processor defaults."""
  bins = scope.get("num_mel_bins")
  if "num_mel_bins" in scope and (type(bins) is not int or bins <= 0):
    raise ValueError(f"invalid dimension {prefix}/num_mel_bins")
  positions = scope.get("max_source_positions")
  frames = 2 * positions if positions is not None else None
  # Qwen2-Audio pools pairs after the stride-two convolution. Whisper stops before pooling.
  pooled = scope.get("model_type") != "whisper"
  length = positions // 2 if pooled and positions is not None else positions
  source = f"derived:{prefix}/max_source_positions" + ("//2" if pooled else "")
  rows = []
  for i, trace in enumerate(item.get("traces", [])):
    location = f"{path}/traces/{i}"
    path_in = location + "/inputs"
    batch, dtype = trace.get("batch_size"), trace.get("dtype")
    features = [("input_features", dtype, [batch, bins, frames])]
    hidden = [("last_hidden_state", dtype, [batch, length, scope.get("d_model")])]
    entry = _ordered_ports(
      doc,
      "speech_input",
      path_in,
      trace.get("inputs") or [],
      features,
      f"derived:2*{prefix}/max_source_positions",
    )
    if trace.get("mode") == "decode":
      entry.update(status="mismatch", reason="encoder_requires_prefill")
    rows.append(entry)
    rows.append(
      _ordered_ports(
        doc, "speech_output", location + "/outputs", trace.get("outputs") or [], hidden, source
      )
    )
    inputs = trace.get("inputs", [])
    found = [j for j, t in enumerate(inputs) if t["name"] == "input_features"]
    shape = inputs[found[0]]["shape"] if len(found) == 1 else []
    for axis, field, expected, origin, unit in (
      (1, "num_mel_bins", bins, f"{prefix}/num_mel_bins", "channels"),
      (2, "input_frames", frames, f"derived:2*{prefix}/max_source_positions", "frames"),
    ):
      pointer, value = path_in, None
      if len(shape) == 3:
        pointer = f"{path_in}/{found[0]}/shape/{axis}"
        value = shape[axis] if shape[axis] != -1 else None
      row = _row(doc, field, pointer, value, expected, origin if expected else None, unit)
      if expected is not None and found and len(shape) != 3:
        reason = "duplicate_input_features" if len(found) > 1 else "invalid_input_rank"
        row.update(status="mismatch", reason=reason)
      rows.append(row)
  return rows


def _rope_rows(doc: dict, scope: dict, prefix: str, arch: dict, path: str) -> list[dict]:
  origins = {}
  if scope.get("rope_theta") is not None:
    origins[prefix + "/rope_theta"] = scope["rope_theta"]
  groups = ("full_attention", "sliding_attention", "global", "local")
  settings = []
  for name in ("rope_parameters", "rope_scaling"):
    data = scope.get(name)
    if not data:
      continue
    if not isinstance(data, dict):
      raise TypeError(f"invalid {name}")
    location = prefix + "/" + name
    for base, section in (
      (location, data),
      (location + "/full_attention", data.get("full_attention", {})),
    ):
      if isinstance(section, dict) and section.get("rope_theta") is not None:
        origins[base + "/rope_theta"] = section["rope_theta"]
    settings.append((location, data))
  origin = next(iter(origins), None)
  theta = _row(
    doc,
    "rope_theta",
    path + "/rope_theta",
    arch.get("rope_theta"),
    origins.get(origin),
    origin,
    "base",
  )
  if any(value != theta["expected"] for value in origins.values()):
    theta.update(status="conflict", reason="conflicting_bases", declarations=origins)

  def project(declared: dict, actual: dict) -> tuple[dict, dict]:
    # Framework defaults may add keys. Only compare the parameters explicitly supplied.
    expected, observed = {}, {}
    for k, v in declared.items():
      if v is None:
        continue
      if k in groups and isinstance(v, dict):
        child = actual.get(k)
        keys, values = project(v, child if isinstance(child, dict) else {})
        if keys:
          expected[k], observed[k] = keys, values
      elif k in {
        "rope_type",
        "type",
        *ROTARY_NUMBERS,
        *ROTARY_ARRAYS,
        "mrope_interleaved",
      }:
        expected[k], observed[k] = v, actual.get(k)
    return expected, observed

  def agrees_where_present(expected: dict, observed: dict) -> bool:
    return all(
      agrees_where_present(expected[k], v) if isinstance(expected[k], dict) else v == expected[k]
      for k, v in observed.items()
      if v is not None
    )

  rows = [theta]
  for location, data in settings or [(None, {})]:
    actual = arch.get("rope_scaling")
    pointer = path + "/rope_scaling"
    # Olmo3Config merges the legacy declaration into the full-attention
    # table only. It can overwrite an explicit value in that table.
    conflict = False
    if (
      scope.get("model_type") == "olmo3"
      and location == prefix + "/rope_scaling"
      and not any(k in data for k in groups)
    ):
      pointer += "/full_attention"
      if isinstance(actual, dict):
        actual = actual.get("full_attention")
      aliases = (scope.get("rope_parameters") or {}).get("full_attention") or {}
      kinds = [d[k] for d in (data, aliases) for k in ("type", "rope_type") if d.get(k) is not None]
      conflict = any(kind != kinds[0] for kind in kinds) or any(
        aliases[k] != v for k, v in data.items() if v is not None and aliases.get(k) is not None
      )
    exp, obs = project(data, actual if isinstance(actual, dict) else {})
    scaling = _row(
      doc,
      "rope_scaling",
      pointer,
      obs if actual is not None and obs else None,
      exp or None,
      location,
      "settings",
    )
    if conflict:
      scaling.update(
        status="conflict",
        reason="conflicting_aliases",
        declarations={prefix + "/rope_parameters": scope.get("rope_parameters"), location: data},
      )
    elif scaling["status"] in {"match", "mismatch"}:
      # Python dictionary equality treats True as 1, including inside arrays.
      try:
        if not isinstance(actual, dict):
          raise TypeError("invalid rotary settings")
        legacy, kind = actual.get("type"), actual.get("rope_type")
        # Qwen2_5_VLTextConfig preserves the legacy selector while assigning
        # the default frequency grid to its multimodal sections.
        converted = (
          scope.get("model_type") in ("qwen2_5_vl", "qwen2_5_vl_text")
          and exp.get("type") == legacy == "mrope"
          and "rope_type" not in exp
          and kind == "default"
        )
        if legacy is not None and kind is not None and legacy != kind and not converted:
          raise ValueError("invalid rotary aliases")
        check_config_scalars({"rope_scaling": obs})
      except (TypeError, ValueError):
        scaling.update(status="mismatch", reason="invalid_rope_setting", observed=actual)
      else:
        if scaling["status"] == "mismatch" and agrees_where_present(exp, obs):
          scaling.update(status="unknown", reason="missing_rope_setting")
    rows.append(scaling)
  return rows


def bind_config(raw: bytes, doc: dict, raw_sha256: str | None = None) -> dict:
  """Require the normalized declaration and any independently pinned original bytes."""
  cfg = read_json_unique(raw)
  if not isinstance(cfg, dict):
    raise TypeError("config root must be an object")
  identity = doc["identity"]
  if identity.get("config_origin") != "declared":
    raise ValueError("expected declared config digest")
  original = hashlib.sha256(raw).hexdigest()
  for expected in (raw_sha256, identity.get("raw_config_sha256")):
    if expected is not None and original != expected:
      raise ValueError("wrong raw config digest")
  normalized = {k: v for k, v in cfg.items() if k not in {"_name_or_path", "_commit_hash"}}
  data = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  if hashlib.sha256(data).hexdigest() != identity.get("config_sha256"):
    raise ValueError("wrong normalized config digest")
  return cfg


def bind_source(raw: bytes, doc: dict, lock: dict | None = None) -> tuple[dict, str]:
  """Pin a config independently. An archive cannot supply an observed graph revision."""
  identity = doc["identity"]
  revision = identity.get("source_revision")
  model_id = identity.get("model_id")
  if model_id and identity.get("source", model_id) != model_id:
    raise ValueError("source repository disagrees with model_id")
  if lock is not None:
    if not model_id or model_id != lock.get("model_id"):
      raise ValueError("source lock model_id mismatch")
    if not isinstance(lock.get("raw_sha256"), str) or not re.fullmatch(
      "[0-9a-f]{64}", lock["raw_sha256"]
    ):
      raise ValueError("source lock requires raw_sha256")
    if not isinstance(lock.get("revision"), str) or not re.fullmatch(
      "[0-9a-f]{40}", lock["revision"]
    ):
      raise ValueError("source lock requires an immutable revision")
    if revision is not None and revision != lock["revision"]:
      raise ValueError("source revision mismatch")
  cfg = bind_config(raw, doc, lock["raw_sha256"] if lock else None)
  if revision and model_id:
    status = "captured" if re.fullmatch("[0-9a-f]{40}", revision) else "mutable"
  else:
    status = "archived" if lock else "missing"
  return cfg, status


def compare_header(
  raw: bytes,
  expected: dict[str, tuple[list[int], str]],
  *,
  aliases: dict[str, str] | None = None,
  buffers: set[str] | None = None,
) -> dict:
  """Check one archived JSON header against an independent stored tensor inventory."""
  from llm_dag_tracer.repo_probe import (
    _MAX_SAFETENSORS_HEADER_BYTES,
    _parse_safetensors_header_bytes,
  )

  if not 0 < len(raw) <= _MAX_SAFETENSORS_HEADER_BYTES:
    raise ValueError("invalid header length")
  tensors, _ = _parse_safetensors_header_bytes(raw, shard_name="archive", label="archive")
  return _compare_inventory(tensors, expected, aliases, buffers)


def _compare_inventory(
  tensors: dict, expected: dict, aliases: dict | None, buffers: set | None
) -> dict:
  from llm_dag_tracer.repo_probe import _is_quant_aux_key, header_inventory_sha256
  from llm_dag_tracer.schema import _DTYPE_BYTES, normalize_safetensors_dtype, tensor_numel

  if aliases is not None and not isinstance(aliases, dict):
    raise TypeError("expected alias map")
  aliases = aliases or {}
  buffers = buffers or set()
  aux = {name for name in expected if _is_quant_aux_key(name)}
  if not buffers <= expected.keys() or aux & buffers:
    raise ValueError("invalid buffer scope")
  parameters = expected.keys() - buffers - aux
  for name, target in aliases.items():
    if (
      name not in parameters
      or target not in parameters
      or target in aliases
      or expected[name] != expected[target]
    ):
      raise ValueError("invalid parameter alias")

  issues = {}
  dtype_mismatches = {}
  matched = 0
  for key in sorted(expected.keys() | tensors.keys()):
    if key not in expected:
      issues[key] = ["unexpected"]
    elif key not in tensors:
      issues[key] = ["missing"]
    else:
      shape, dtype = expected[key]
      actual = tensors[key]
      differences = []
      if actual.shape != shape:
        differences.append("shape")
      expected_dtype = normalize_safetensors_dtype(dtype)
      if actual.dtype != expected_dtype:
        differences.append("dtype")
        group = dtype_mismatches.setdefault(
          (expected_dtype, actual.dtype), {"tensor_count": 0, "storage_bytes": 0}
        )
        group["tensor_count"] += 1
        group["storage_bytes"] += actual.nbytes
      width = _DTYPE_BYTES.get(actual.dtype)
      if width is None:
        differences.append("unknown_storage_type")
      elif tensor_numel(actual.shape) * int(width * 8) != actual.nbytes * 8:
        differences.append("bytes")
      if differences:
        issues[key] = differences
      else:
        matched += 1
  complete = not issues and matched > 0
  # Physical totals include stored aliases, buffers and scales even when the
  # independent parameter inventory cannot establish a unique count.
  storage = {}
  for t in tensors.values():
    row = storage.setdefault(
      t.dtype, {"dtype": t.dtype, "tensor_count": 0, "param_count": 0, "bytes": 0}
    )
    row["tensor_count"] += 1
    row["param_count"] += tensor_numel(t.shape)
    row["bytes"] += t.nbytes
  result = {
    "matched": matched,
    "header_sha256": header_inventory_sha256(tensors),
    "issues": issues,
    "storage_bytes": sum(t.nbytes for t in tensors.values()),
    "storage_bytes_by_role": None,
    "dtype_breakdown": [storage[k] for k in sorted(storage)],
    "unique_params": sum(tensor_numel(tensors[k].shape) for k in parameters - aliases.keys())
    if complete
    else None,
    "buffer_bytes": sum(tensors[k].nbytes for k in buffers) if complete else None,
    "quant_aux_bytes": sum(tensors[k].nbytes for k in aux) if complete else None,
  }
  if complete:
    result["storage_bytes_by_role"] = {
      "parameters": sum(tensors[k].nbytes for k in parameters - aliases.keys()),
      "stored_aliases": sum(tensors[k].nbytes for k in aliases),
      "buffers": result["buffer_bytes"],
      "quant_aux": result["quant_aux_bytes"],
      "mtp_parameters": 0,
    }
  if dtype_mismatches:
    result["dtype_mismatches"] = [
      {"expected": requested, "stored": stored, **counts}
      for (requested, stored), counts in sorted(dtype_mismatches.items())
    ]
  if complete and aux:
    result["quant_aux_tensor_count"] = len(aux)
    result["quant_aux_elements"] = sum(tensor_numel(tensors[k].shape) for k in aux)
  return result


def bind_layer_rows(doc: dict, graphs: list[GraphIR]) -> None:
  """Bind a validated single-stack text report to both original causal graphs."""
  (item,) = doc["components"]
  profiles = {t["mode"]: t for t in item["traces"]}
  if (
    len(item["traces"]) != 2
    or profiles.keys() != {"prefill", "decode"}
    or sorted(g.trace.mode for g in graphs) != ["decode", "prefill"]
  ):
    raise ValueError("expected one prefill and one decode mode")
  first, second = graphs
  model, folding = first.model, first.layer_folding
  if model != second.model or folding != second.layer_folding:
    raise ValueError("model or layer mapping differs between modes")
  if item["id"] != "text" or model.component != "text":
    raise ValueError("expected a text stack")
  for key in ("model_type", "resolved_class"):
    if item.get(key) != getattr(model, key):
      raise ValueError(f"wrong layer component {key}")
  for key in ("model_id", "source_revision", "config_sha256"):
    if doc["identity"].get(key) != getattr(model, key):
      raise ValueError(f"wrong layer source {key}")
  for graph in graphs:
    trace = graph.trace
    if profiles[trace.mode].get("folded") is not folding.folded:
      raise ValueError(f"wrong {trace.mode} folded flag")
    if profiles[trace.mode].get("dtype") != model.dtype:
      raise ValueError(f"wrong {trace.mode} dtype")
    for key in ("batch_size", "seq_len", "cache_len"):
      actual = profiles[trace.mode].get(key)
      if type(actual) is not int or actual != getattr(trace, key):
        raise ValueError(f"wrong {trace.mode} {key}")

  rows = item["layers"]
  labels = model.layer_types
  if not rows or len(rows) != folding.original_num_layers or (labels and len(labels) != len(rows)):
    raise ValueError("inconsistent layer count")
  seen = set()
  for group in folding.mappings:
    prefix, _, suffix = group.archetype.partition("|")
    explicit = _mapping_token_prefix(group.archetype) is not None
    for i in group.original_layer_indices:
      if not 0 <= i < len(rows) or i in seen:
        raise ValueError(f"invalid layer mapping at {i}")
      seen.add(i)
      kind = suffix if explicit else (labels[i] if labels else prefix)
      expected = {"stack": prefix if explicit else "layers", "index": i, "type": kind}
      if folding.folded:
        expected["representative"] = group.traced_layer_idx
      elif "representative" in rows[i]:
        raise ValueError(f"layer {i}: unexpected representative")
      for key, value in expected.items():
        actual = rows[i].get(key)
        if type(actual) is not type(value) or actual != value:
          raise ValueError(f"layer {i}: wrong {key}, expected {value}, observed {actual}")
  if len(seen) != len(rows):
    raise ValueError("incomplete layer mapping")


def _parameter_layout(model, graph: GraphIR, stack: str) -> dict:
  """Project full parameter identities onto the validated representatives before casting."""
  from llm_dag_tracer.schema import normalize_dtype

  width = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}.get(graph.model.dtype)
  if width is None:
    raise ValueError("unsupported graph parameter dtype")
  representatives = {
    min(group.original_layer_indices): group.traced_layer_idx
    for group in graph.layer_folding.mappings
  }
  expected, aliases = {}, {}
  elements = Counter()
  seen = set()
  native_bytes = names = 0
  for name, param in model.named_parameters(remove_duplicate=False):
    names += 1
    if param not in seen:
      if not param.is_floating_point():
        raise ValueError(f"unsupported non-floating parameter {name}")
      seen.add(param)
      elements[normalize_dtype(param.dtype)] += param.numel()
      native_bytes += param.nbytes
    if name.startswith(stack + "."):
      layer, _, suffix = name[len(stack) + 1 :].partition(".")
      if int(layer) not in representatives:
        continue
      name = f"{stack}.{representatives[int(layer)]}.{suffix}"
    expected[name] = param
    aliases.setdefault(param, set()).add(name)
  for weight in graph.weights:
    if weight.kind != "param":
      continue
    param = expected.pop(weight.fqn, None)
    if (
      param is None
      or weight.shape != list(param.shape)
      or weight.numel != param.numel()
      or weight.dtype != graph.model.dtype
      or weight.bytes != width * param.numel()
      or weight.tied_aliases != sorted(aliases[param] - {weight.fqn})
    ):
      raise ValueError(f"invalid parameter layout at {weight.fqn}")
  if expected:
    raise ValueError(f"missing graph parameter {min(expected)}")
  unique = elements.total()
  traced = sum(p.numel() for p in aliases)
  for key, value in (
    ("traced_param_count", traced),
    ("traced_param_bytes", width * traced),
    ("full_param_count", unique),
    ("full_param_bytes", width * unique),
  ):
    if getattr(graph.summary, key) != value:
      raise ValueError(f"incorrect {key}")
  return {
    "unique": unique,
    "aliases": names - len(seen),
    "framework_elements": dict(elements),
    "framework_bytes": native_bytes,
    "graph_bytes": width * unique,
  }


def _decoder_layout(model, depth: int) -> tuple[str, list[dict], list[int]]:
  """Number distinct full-model blocks in order of first appearance."""
  from torch.nn import ModuleList

  stacks = [
    (k, v) for k, v in model.named_modules() if isinstance(v, ModuleList) and len(v) == depth
  ]
  if len(stacks) != 1 or depth <= 0:
    raise ValueError("expected one full decoder stack")
  stack, blocks = stacks[0]
  signatures = {}
  layouts = []
  ranks = []
  for block in blocks:
    shapes = {k: tuple(p.shape) for k, p in block.named_parameters()}
    # Shape alone cannot distinguish alternating window and rotary behavior.
    modules = tuple(
      (k, type(m), getattr(m, "sliding_window", None), getattr(m, "use_rope", None))
      for k, m in block.named_modules()
    )
    signature = modules, tuple(shapes.items())
    ranks.append(signatures.setdefault(signature, len(signatures)))
    layouts.append(shapes)
  return stack, layouts, ranks


def layer_structure(model, graph: GraphIR) -> dict:
  """Verify one causal stack against the original, full-depth meta modules."""
  folding = graph.layer_folding
  depth = folding.original_num_layers
  if (
    graph.model.component != "text"
    or graph.model.resolved_class != type(model).__name__
    or graph.model.model_type != model.config.model_type
    or graph.model.num_hidden_layers != depth
    or model.config.num_hidden_layers != depth
    or depth <= 0
    or any(not p.is_meta for p in model.parameters())
  ):
    raise ValueError("expected the full causal meta model for this graph")
  stack, layouts, ranks = _decoder_layout(model, depth)
  representatives = {}
  for group in folding.mappings:
    if not group.original_layer_indices or group.repeat_count != len(group.original_layer_indices):
      raise ValueError(f"invalid mapping multiplicity for {stack}")
    for i in group.original_layer_indices:
      if i in representatives or not 0 <= i < depth:
        raise ValueError(f"invalid mapping at {stack}.{i}")
      representatives[i] = group.traced_layer_idx
  count = folding.traced_num_layers
  if (
    len(folding.mappings) != count
    or len(representatives) != depth
    or sorted(set(representatives.values())) != list(range(count))
  ):
    raise ValueError(f"incomplete layer mapping for {stack}")

  traced = [{} for _ in range(count)]
  for w in graph.weights:
    if w.kind != "param" or not w.fqn.startswith(stack + "."):
      continue
    layer, _, key = w.fqn[len(stack) + 1 :].partition(".")
    if not layer.isdecimal() or int(layer) >= count or not key or key in traced[int(layer)]:
      raise ValueError(f"invalid layer parameter {w.fqn}")
    traced[int(layer)][key] = tuple(w.shape)

  for i, shapes in enumerate(layouts):
    observed = traced[representatives[i]]
    if not shapes or shapes != observed:
      key = next(
        (k for k in sorted(shapes.keys() | observed.keys()) if shapes.get(k) != observed.get(k)), ""
      )
      raise ValueError(f"parameter mismatch at {stack}.{i}.{key}")
    expected = ranks[i] if folding.folded else i
    if representatives[i] != expected:
      raise ValueError(
        f"wrong representative at {stack}.{i}: expected {expected}, got {representatives[i]}"
      )
  return {
    "stack": stack,
    "layers": depth,
    "signatures": len(set(ranks)),
    "representatives": count,
    "parameters": _parameter_layout(model, graph, stack),
  }


def _hybrid_attention_owners(model, graph: GraphIR) -> dict[int, bool]:
  """Bind each traced SDPA call to its original layers and effective rotary policy."""
  cfg = model.config
  family = cfg.model_type
  active = HYBRID_ATTENTION_TYPES[family]
  schedule = cfg.layer_types
  folding = graph.layer_folding
  if (
    graph.model.layer_types != schedule
    or len(schedule) != cfg.num_hidden_layers
    or len(model.model.layers) != len(schedule)
    or folding.original_num_layers != len(schedule)
  ):
    raise ValueError("wrong hybrid attention schedule")
  for i, (kind, block) in enumerate(zip(schedule, model.model.layers)):
    if family == "nemotron_h":
      present = type(block.mixer).__name__ == "NemotronHAttention"
    elif family == "zamba":
      present = hasattr(getattr(block, "shared_transf", None), "self_attn")
    else:
      present = getattr(block, "self_attn", None) is not None
    if (
      present != (kind == active)
      or getattr(block, "is_attention_layer", present) != present
      or getattr(block, "block_type", kind) != kind
    ):
      raise ValueError(f"layer {i}: wrong hybrid attention owner")

  rotary = family not in ("nemotron_h", "zamba")
  if family == "granitemoehybrid":
    rotary = cfg.position_embedding_type == "rope"
    if rotary != (model.model.rotary_emb is not None):
      raise ValueError("wrong hybrid rotary selection")
  owners = {}
  seen = set()
  for group in folding.mappings:
    kind = group.archetype.partition("|")[0]
    indices = group.original_layer_indices
    if not indices or len(indices) != group.repeat_count:
      raise ValueError("invalid hybrid layer multiplicity")
    if not folding.folded and indices != [group.traced_layer_idx]:
      raise ValueError("wrong unfolded hybrid layer mapping")
    for i in indices:
      if i in seen or not 0 <= i < len(schedule) or schedule[i] != kind:
        raise ValueError(f"layer {i}: wrong hybrid schedule mapping")
      seen.add(i)
    if kind == active:
      owners[group.traced_layer_idx] = rotary
  if len(seen) != len(schedule):
    raise ValueError("incomplete hybrid schedule")
  module = attention_module(family).replace(".", "/")
  expected = sorted(f"model/layers.{i}/{module}" for i in owners)
  calls = sorted(
    n.namespace for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"
  )
  if calls != expected:
    raise ValueError("wrong hybrid SDPA owners")
  return owners


_ZAMBA_SHARED = (
  *(f"self_attn.{role}_proj.weight" for role in "qkvo"),
  *(f"feed_forward.{role}_proj.weight" for role in ("gate", "up", "down")),
  "input_layernorm.weight",
  "pre_ff_layernorm.weight",
)


def _zamba_owners(params: dict, owners: set[int]) -> list[set[str]]:
  by_param: dict[Any, set[str]] = {}
  for name, p in params.items():
    by_param.setdefault(p, set()).add(name)
  groups = []
  for suffix in _ZAMBA_SHARED:
    names = {f"model.layers.{i}.shared_transf.{suffix}" for i in owners}
    actual = by_param.get(params.get(min(names)), set())
    if actual != names:
      raise ValueError(f"expected shared Zamba {suffix}, differing name {min(actual ^ names)}")
    groups.append(names)
  # Only the transformer is tied. Each hybrid position projects its output separately.
  for i in owners:
    name = f"model.layers.{i}.linear.weight"
    if by_param.get(params.get(name)) != {name}:
      raise ValueError(f"expected private Zamba bridge at {name}")
  return groups


def _zamba_ffn(stack, cfg, depth: int) -> tuple[int, list[list[str]]]:
  from torch import nn

  h, f = cfg.hidden_size, cfg.intermediate_size
  if (
    type(stack).__name__ != "ZambaModel"
    or len(stack.layers) != depth
    or len(cfg.layer_types) != depth
    or any(type(n) is not int or n <= 0 for n in (h, f))
    or _has_expert_branch(stack)
  ):
    raise ValueError("invalid Zamba dense stack")
  owners = set()
  shapes = {"gate_proj.weight": (f, h), "up_proj.weight": (f, h), "down_proj.weight": (h, f)}
  for i, (layer, kind) in enumerate(zip(stack.layers, cfg.layer_types)):
    if kind == "hybrid":
      if type(layer).__name__ != "ZambaHybridLayer" or set(dict(layer.named_children())) != {
        "shared_transf",
        "linear",
        "mamba_decoder",
      }:
        raise ValueError(f"invalid Zamba hybrid layer {i}")
      mlp = getattr(layer.shared_transf, "feed_forward", None)
      if (
        mlp is None
        or type(mlp).__name__ != "ZambaMLP"
        or {k: tuple(p.shape) for k, p in mlp.named_parameters(remove_duplicate=False)} != shapes
        or any(
          type(getattr(mlp, n)) is not nn.Linear for n in ("gate_proj", "up_proj", "down_proj")
        )
        or type(layer.linear) is not nn.Linear
        or tuple(layer.linear.weight.shape) != (h, h)
      ):
        raise ValueError(f"invalid Zamba feed-forward layer {i}")
      owners.add(i)
      layer = layer.mamba_decoder
    elif kind != "linear_attention":
      raise ValueError(f"unknown Zamba layer {i}")
    if (
      type(layer).__name__ != "ZambaMambaDecoderLayer"
      or set(dict(layer.named_children())) != {"mamba", "input_layernorm"}
      or layer.layer_idx != i
      or layer.mamba.layer_idx != i
    ):
      raise ValueError(f"invalid Zamba state layer {i}")
  if not owners:
    raise ValueError("missing Zamba shared transformer")
  params = dict(stack.named_parameters(prefix="model", remove_duplicate=False))
  groups = _zamba_owners(params, owners)
  return 3 * h * f, sorted(sorted(g) for g in groups if len(g) > 1)


def _check_zamba_sharing(model, graph: GraphIR, owners: dict[int, bool]) -> None:
  if (
    graph.layer_folding.folded or model.config.attention_hidden_size != 2 * model.config.hidden_size
  ):
    raise ValueError("expected unfolded Zamba calls with doubled input width")
  weights = {w.fqn: w for w in graph.weights if w.kind == "param"}
  params = dict(model.named_parameters(remove_duplicate=False))
  for names in _zamba_owners(params, set(owners)):
    for name in names:
      weight = weights.get(name)
      if weight is None or sorted(weight.tied_aliases) != sorted(names - {name}):
        raise ValueError(f"wrong Zamba aliases for {name}")
  for i in owners:
    name = f"model.layers.{i}.linear.weight"
    if name not in weights or weights[name].tied_aliases:
      raise ValueError(f"expected private Zamba bridge at {name}")


def _grouped_widths(cfg, module, i: int) -> tuple[list[int], list[int]]:
  nemotron = cfg.model_type == "nemotron_h"
  if nemotron:
    heads, dim, size, groups = (
      cfg.mamba_num_heads,
      cfg.mamba_head_dim,
      cfg.ssm_state_size,
      cfg.n_groups,
    )
  else:
    heads, dim, size, groups = (
      cfg.mamba_n_heads,
      cfg.mamba_d_head,
      cfg.mamba_d_state,
      cfg.mamba_n_groups,
    )
  kernel = cfg.conv_kernel if nemotron else cfg.mamba_d_conv
  width = heads * dim
  channels = width + 2 * groups * size
  if min(heads, dim, size, groups, kernel) <= 0 or heads % groups:
    raise ValueError("invalid recurrent grouping")
  if (
    (module.num_heads, module.head_dim, module.ssm_state_size, module.n_groups)
    != (heads, dim, size, groups)
    or module.intermediate_size != width
    or module.conv_dim != channels
    or module.conv1d.groups != channels
    or tuple(module.conv1d.weight.shape) != (channels, 1, kernel)
    or tuple(module.in_proj.weight.shape) != (width + channels + heads, cfg.hidden_size)
    or tuple(module.out_proj.weight.shape) != (cfg.hidden_size, width)
  ):
    raise ValueError(f"layer {i}: wrong grouped state width")
  return [channels, kernel], [heads, dim, size]


def _delta_widths(cfg, module, i: int) -> tuple[list[int], list[int]]:
  keys, values = cfg.linear_num_key_heads, cfg.linear_num_value_heads
  k, v = cfg.linear_key_head_dim, cfg.linear_value_head_dim
  channels = 2 * keys * k + values * v
  kernel = cfg.linear_conv_kernel_dim
  if (
    min(keys, values, k, v, kernel) <= 0
    or values % keys
    or (module.num_k_heads, module.num_v_heads, module.head_k_dim, module.head_v_dim)
    != (keys, values, k, v)
    or module.conv_dim != channels
    or module.conv1d.groups != channels
    or tuple(module.conv1d.weight.shape) != (channels, 1, kernel)
    or tuple(module.in_proj_qkvz.weight.shape) != (channels + values * v, cfg.hidden_size)
    or tuple(module.in_proj_ba.weight.shape) != (2 * values, cfg.hidden_size)
    or tuple(module.out_proj.weight.shape) != (cfg.hidden_size, values * v)
    or tuple(module.A_log.shape) != (values,)
    or tuple(module.dt_bias.shape) != (values,)
  ):
    raise ValueError(f"layer {i}: wrong delta state width")
  return [channels, kernel], [values, k, v]


def _short_conv_widths(cfg, module, i: int) -> tuple[list[int], list[int]]:
  width, kernel = cfg.hidden_size, cfg.conv_L_cache
  if (
    module.conv_kernel_size != kernel
    or module.conv.groups != width
    or tuple(module.conv.weight.shape) != (width, 1, kernel)
    or tuple(module.in_proj.weight.shape) != (3 * width, width)
    or tuple(module.out_proj.weight.shape) != (width, width)
  ):
    raise ValueError(f"layer {i}: wrong short convolution width")
  return [width, kernel], []


def _check_state_owners(model, graph: GraphIR) -> str:
  """Only the shared Zamba transformer may tie parameters across decoder positions."""
  zamba = model.config.model_type == "zamba"
  if zamba:
    owners = _hybrid_attention_owners(model, graph)
    if owners:
      _check_zamba_sharing(model, graph, owners)
  blocks = model.model.layers if zamba else model.rwkv.blocks
  seen = set()
  if len(blocks) != graph.layer_folding.original_num_layers:
    raise ValueError("wrong recurrent depth")
  for i, block in enumerate(blocks):
    if zamba:
      module = getattr(block, "mamba_decoder", block).mamba
      if module.layer_idx != i:
        raise ValueError(f"layer {i}: wrong Zamba owner")
    else:
      module = block
      if block.attention.layer_id != i or block.feed_forward.layer_id != i:
        raise ValueError(f"layer {i}: wrong RWKV owner")
    for name, parameter in module.named_parameters(remove_duplicate=False):
      if id(parameter) in seen:
        raise ValueError(f"layer {i}: unexpected recurrent alias at {name}")
      seen.add(id(parameter))
  return "zamba_state" if zamba else "rwkv_state"


def _mamba_states(model, graph: GraphIR) -> None:
  cfg = model.config
  layer_structure(model, graph)
  _mamba_inventory(model.backbone, cfg, cfg.num_hidden_layers)
  for side, node_kind, boundary in (
    ("past_", "input", graph.inputs),
    ("present_", "output", graph.outputs),
  ):
    ports = [t for t in boundary if t.name.startswith(side)]
    nodes = [n for n in graph.nodes if n.kind == node_kind and n.label.startswith(side)]
    # A logits-only prefill exports neither state. Decode carries FP32
    # recurrence even when the convolution history uses lower precision.
    count = graph.layer_folding.traced_num_layers if graph.trace.mode == "decode" else 0
    slots = {n.label: n.outputs for n in nodes}
    specs = {t.name: t for t in ports}
    for i in range(count):
      for kind, width, dtype in (
        ("conv", cfg.conv_kernel, graph.model.dtype),
        ("recurrent", cfg.state_size, "float32"),
      ):
        name = f"{side}{kind}_{i}"
        expected = TensorSpec(
          name=name, shape=[graph.trace.batch_size, cfg.intermediate_size, width], dtype=dtype
        )
        if specs.get(name) != expected or slots.get(name) != [expected]:
          raise ValueError(f"wrong Mamba state {name}")
    if len(ports) != 2 * count or len(nodes) != 2 * count:
      raise ValueError(f"unexpected or duplicate Mamba {side} state")


def _recurrent_gemma_owners(model, graph: GraphIR) -> bool:
  cfg = model.config
  layers = model.model.layers
  schedule = cfg.layer_types
  if (
    graph.model.layer_types != schedule
    or len(layers) != len(schedule)
    or graph.model.num_attention_heads != cfg.num_attention_heads
    or graph.model.hidden_size != cfg.hidden_size
    or graph.model.activation != cfg.hidden_activation
  ):
    raise ValueError("wrong RecurrentGemma schedule or dimensions")
  recurrent = _gemma_state_owners(model)
  # Compare each original parameter layout with the actual representative.
  layer_structure(model, graph)
  for group in graph.layer_folding.mappings:
    if any(group.archetype != schedule[i] + "|dense" for i in group.original_layer_indices):
      raise ValueError(f"wrong RecurrentGemma layer type at {group.traced_layer_idx}")
  return recurrent


def _gemma_state_owners(model) -> bool:
  from torch import nn

  cfg = model.config
  width, heads, kernel = cfg.lru_width, cfg.num_attention_heads, cfg.conv1d_width
  hidden = cfg.hidden_size
  owners = {}
  schedule = cfg.layer_types
  for i, (layer, kind) in enumerate(zip(model.base_model.layers, schedule, strict=True)):
    block = getattr(layer, "temporal_block", None)
    lru = getattr(block, "rg_lru", None)
    if kind == "sliding_attention":
      if block is None or lru is not None or getattr(block, "layer_idx", None) != i:
        raise ValueError(f"layer {i}: wrong RecurrentGemma attention owner")
      for name, param in block.named_parameters(remove_duplicate=False):
        owners[param] = (i, name)
      continue
    conv = getattr(block, "conv_1d", None)
    if (
      block is None
      or lru is None
      or type(conv) is not nn.Conv1d
      or getattr(block, "hidden_size", None) != hidden
      or getattr(block, "lru_width", None) != width
      or getattr(block, "conv1d_width", None) != kernel
      or conv.groups != width
      or conv.in_channels != width
      or conv.out_channels != width
      or conv.kernel_size != (kernel,)
      or conv.stride != (1,)
      or conv.dilation != (1,)
      or conv.padding != (kernel - 1,)
      or conv.padding_mode != "zeros"
      or lru.num_attention_heads != heads
      or lru.block_width * heads != width
    ):
      raise ValueError(f"layer {i}: wrong RecurrentGemma convolution or RG-LRU owner")
    shapes = {
      "conv_1d.weight": (width, 1, kernel),
      "conv_1d.bias": (width,),
      "rg_lru.recurrent_param": (width,),
    }
    for gate in ("input_gate", "recurrent_gate"):
      shapes[f"rg_lru.{gate}_weight"] = (heads, lru.block_width, lru.block_width)
      shapes[f"rg_lru.{gate}_bias"] = (heads, lru.block_width)
    for role in ("linear_x", "linear_y", "linear_out"):
      proj = getattr(block, role, None)
      shape = (hidden, width) if role == "linear_out" else (width, hidden)
      if type(proj) is not nn.Linear or (proj.out_features, proj.in_features) != shape:
        raise ValueError(f"layer {i}: wrong RecurrentGemma {role}")
      shapes[role + ".weight"] = shape
      shapes[role + ".bias"] = shape[:1]
    params = dict(block.named_parameters(remove_duplicate=False))
    if params.keys() != shapes.keys():
      raise ValueError(
        f"layer {i}: unexpected RecurrentGemma parameters {sorted(params.keys() ^ shapes.keys())}"
      )
    for name, param in params.items():
      if param.shape != shapes[name]:
        raise ValueError(f"layer {i}: wrong RecurrentGemma {name}")
      owners[param] = (i, name)
  # Temporal parameters cannot alias another role, including a norm
  # or the output head. Tied embeddings are valid.
  if owners:
    counts = Counter(p for _, p in model.named_parameters(remove_duplicate=False))
    for param, (i, name) in owners.items():
      if counts[param] != 1:
        raise ValueError(f"layer {i}: shared RecurrentGemma {name}")
  return "linear_attention" in schedule


def recurrent_geometry(model, graph: GraphIR) -> str | None:
  """Check effective state widths and each full-depth owner before scoring recurrent paths."""
  cfg = model.config
  family = cfg.model_type
  selective = family in ("mamba", "falcon_mamba")
  if family in HYBRID_ATTENTION_TYPES:
    _hybrid_attention_owners(model, graph)
    conv_activation = None
    if family in ("bamba", "nemotron_h", "zamba"):
      key = {"bamba": "hidden_act", "nemotron_h": "mamba_hidden_act", "zamba": "hidden_mamba_act"}[
        family
      ]
      conv_activation = getattr(cfg, key)
      for i, block in enumerate(model.model.layers):
        if cfg.layer_types[i] not in ("linear_attention", "hybrid"):
          continue
        mixer = (
          block.mixer if family == "nemotron_h" else getattr(block, "mamba_decoder", block).mamba
        )
        if mixer.activation != conv_activation:
          raise ValueError(f"layer {i}: wrong convolution activation for {key}")
    if family in ("bamba", "granitemoehybrid", "nemotron_h"):
      nemotron = family == "nemotron_h"
      chunk = cfg.chunk_size if nemotron else cfg.mamba_chunk_size
      for i, block in enumerate(model.model.layers):
        if cfg.layer_types[i] == "linear_attention":
          mixer = block.mixer if nemotron else block.mamba
          if (
            type(chunk) is not int
            or chunk < 1
            or not _same_value(chunk, getattr(mixer, "chunk_size", None), "")
          ):
            raise ValueError(f"layer {i}: wrong scan chunk size")
    try:
      _Paths(graph).hybrid_handoffs(cfg, graph.layer_folding.mappings, conv_activation)
    except (KeyError, IndexError, ValueError) as exc:
      raise ValueError(f"{graph.trace.mode} hybrid handoff: {exc}") from exc
  if not selective and family not in ("rwkv", "recurrent_gemma") and graph.trace.mode != "decode":
    return None
  if selective or family in ("zamba", "rwkv", "recurrent_gemma"):
    if family == "recurrent_gemma":
      if not _recurrent_gemma_owners(model, graph):
        return None
      path = "recurrent_gemma_state" if graph.trace.mode == "decode" else "recurrent_gemma_prefill"
    elif selective:
      _mamba_states(model, graph)
      try:
        _Paths(graph).selective_residuals(cfg)
      except (KeyError, ValueError) as exc:
        raise ValueError(f"{graph.trace.mode} selective residual: {exc}") from exc
      path = "selective_state"
    else:
      path = _check_state_owners(model, graph)
      if family == "rwkv":
        try:
          _Paths(graph).rwkv_residuals(cfg)
        except (KeyError, IndexError, ValueError) as exc:
          raise ValueError(f"{graph.trace.mode} RWKV residual: {exc}") from exc
        if graph.trace.mode != "decode":
          return None
    status = check_paths(graph)[path]
    if status != "match":
      raise ValueError(f"{path}: {status}")
    return path
  if family in ("lfm2", "lfm2_moe"):
    path, attr, widths = "short_conv", "conv", _short_conv_widths
  elif family == "qwen3_next":
    path, attr, widths = "delta_state", "linear_attn", _delta_widths
  elif family in ("bamba", "granitemoehybrid", "nemotron_h"):
    path, attr, widths = (
      "grouped_state",
      "mixer" if family == "nemotron_h" else "mamba",
      _grouped_widths,
    )
  else:
    return None
  active_type, kernel = ("conv", "conv") if path == "short_conv" else ("linear_attention", "conv1d")
  slots = {n.label: n for n in graph.nodes if n.kind == "input"}
  batch = graph.trace.batch_size
  active = False
  for group in graph.layer_folding.mappings:
    owner = group.traced_layer_idx
    for i in group.original_layer_indices:
      block = model.model.layers[i]
      module = getattr(block, attr, None)
      if cfg.layer_types[i] != active_type:
        if hasattr(module, kernel):
          raise ValueError(f"layer {i}: unexpected recurrent owner")
        continue
      active = True
      if module is None or getattr(module, "layer_idx", None) != i or not hasattr(module, kernel):
        raise ValueError(f"layer {i}: wrong recurrent owner")
      conv, state = widths(cfg, module, i)
      for kind, axes in (("conv", conv), ("recurrent", state)):
        if not axes:
          continue
        name = f"past_{kind}_{owner}"
        node = slots.get(name)
        if not node or not node.outputs or node.outputs[0].shape != [batch, *axes]:
          raise ValueError(f"layer {i}: wrong {name} axes")
  if not active:
    return None
  status = check_paths(graph)[path]
  if status != "match":
    raise ValueError(f"{path}: {status}")
  return path


def _check_olmo3_rotary(model, graph: GraphIR) -> None:
  """Follow live Q/K products. OLMo 3 can export the two frequency tables in either order."""
  paths = _Paths(graph)
  layers = model.model.layers
  for group in graph.layer_folding.mappings:
    idx = group.traced_layer_idx
    error = f"representative {idx}: wrong OLMo 3 rotary branch"
    owners = group.original_layer_indices
    if not owners or any(not 0 <= i < len(layers) for i in owners):
      raise ValueError(error)
    kinds = {layers[i].self_attn.attention_type for i in owners}
    if len(kinds) != 1 or kinds != {model.config.layer_types[i] for i in owners}:
      raise ValueError(error)
    kind = kinds.pop()
    scale = getattr(model.model.rotary_emb, f"{kind}_attention_scaling", None)
    freq = paths.by_weight.get(f"model.rotary_emb.{kind}_inv_freq")
    if freq is None or scale is None:
      raise ValueError(error)
    scope = f"model/layers.{idx}/self_attn"
    local = [node for node in graph.nodes if node.namespace == scope]
    sdpa = [n for n in local if n.op == "aten.scaled_dot_product_attention.default"]
    if len(sdpa) != 1:
      raise ValueError(error)
    stops = {n.id for n in local if n.op in ("nn.Linear", "aten.linear.default")}
    for port in (0, 1):
      source = paths.links.get((sdpa[0].id, port))
      live = paths.ancestors(source, stops) if source else set()
      found = set()
      for product in local:
        if product.id not in live or product.op != "aten.mul.Tensor":
          continue
        data, shift = (paths.links.get((product.id, i)) for i in (0, 1))
        if not data or not shift or shift.op != "aten.unsqueeze.default":
          continue
        mul = paths.links.get((shift.id, 0))
        if not mul or mul.op != "aten.mul.Tensor" or mul.attrs.get("arg_1") != str(scale):
          raise ValueError(error)
        trig = paths.links.get((mul.id, 0))
        if not trig or freq.id not in paths.ancestors(trig, set()):
          raise ValueError(error)
        found.add((data.op, trig.op))
      if found != {
        ("aten.transpose.int", "aten.cos.default"),
        ("aten.cat.default", "aten.sin.default"),
      }:
        raise ValueError(error)


def _rotary_grid(
  params: dict,
  width: int,
  limit: int | None,
  end: int,
  error: str,
  *,
  denominator: int | None = None,
):
  """Compute the initial and effective grids independently of the framework buffers."""
  import torch

  kind = params["rope_type"]
  if kind not in ROTARY_GRIDS or width <= 0 or width % 2:
    raise ValueError(f"{error} grid")
  if denominator is not None and (kind != "default" or denominator not in (width, width - 1)):
    raise ValueError(f"{error} frequency denominator")
  ratio, scale = rotary_factors(params, limit)

  def number(key: str) -> float:
    value = params.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0 < value < math.inf:
      raise ValueError(f"{error} {key}")
    return float(value)

  theta = number("rope_theta")
  with torch.device("cpu"):
    bins = torch.arange(width // 2, dtype=torch.float64)
    frequencies = theta ** (-bins * (2 / (denominator or width)))
    if kind == "llama3":
      low, high = number("low_freq_factor"), number("high_freq_factor")
      factor, context = number("factor"), params.get("original_max_position_embeddings")
      if type(context) is not int or context <= 0 or low >= high or factor < 1:
        raise ValueError(f"{error} frequency thresholds")
      cycles = frequencies * (context / math.tau)
      blend = ((cycles - low) / (high - low)).clamp(0, 1)
      frequencies *= blend + (1 - blend) / factor
    elif kind == "yarn":
      fast = number("beta_fast") if params.get("beta_fast") is not None else 32
      slow = number("beta_slow") if params.get("beta_slow") is not None else 1
      truncate = params.get("truncate", True)
      if theta <= 1 or fast <= slow or type(truncate) is not bool:
        raise ValueError(f"{error} YaRN thresholds")
      # Solve for the frequency bins making fast and slow complete rotations.
      cycles = params["original_max_position_embeddings"] / math.tau
      step = 2 * math.log(theta) / width
      left, right = math.log(cycles / fast) / step, math.log(cycles / slow) / step
      if truncate:
        left, right = math.floor(left), math.ceil(right)
      left, right = max(0, left), min(width - 1, right)
      ramp = ((bins - left) / ((right - left) or 0.001)).clamp(0, 1)
      frequencies *= 1 - ramp + ramp / ratio
    # Static policies already use the final grid at initialization.
    initial = frequencies
    if kind == "dynamic":
      if width <= 2 or limit is None:
        raise ValueError(f"{error} dynamic width")
      stretch = 1 + ratio * max(0, end - limit) / limit
      frequencies = initial * stretch ** (-2 * bins / (width - 2))
    elif kind == "longrope":
      for key in ("short_factor", "long_factor"):
        table = params.get(key)
        if (
          not isinstance(table, list)
          or len(table) != width // 2
          or any(type(x) not in (int, float) or not 0 < x < math.inf for x in table)
        ):
          raise ValueError(f"{error} {key}")
      initial = frequencies / torch.tensor(params["short_factor"], dtype=torch.float64)
      if end > params["original_max_position_embeddings"]:
        frequencies = frequencies / torch.tensor(params["long_factor"], dtype=torch.float64)
      else:
        frequencies = initial
    return initial, frequencies, scale


def _check_rotary_reference(
  model, graph: GraphIR, width: int, layer_type: str | None = None, *, owner=None
) -> None:
  """Check a weight-free CPU rotary module against the independent frequency grid."""
  import torch

  cfg = model.config
  error = f"{graph.trace.mode} wrong rotary"
  tables = getattr(cfg, "rope_parameters", None)
  params = tables.get(layer_type) if layer_type and isinstance(tables, dict) else tables
  if not isinstance(params, dict) or not params.get("rope_type"):
    raise ValueError(f"{error} parameters")
  kind = params.get("rope_type")
  if kind not in ROTARY_GRIDS:
    return

  theta = params.get("rope_theta")
  # RecurrentGemma has a fixed frequency grid without a maximum position field.
  limit = getattr(cfg, "max_position_embeddings", None)
  if kind == "longrope" and cfg.model_type == "phi3":
    # Generation reads the top-level limit. Constructing the CPU reference can
    # overwrite the nested selector, so compare them before that construction.
    generation_limit = getattr(cfg, "original_max_position_embeddings", None)
    if type(generation_limit) is not int or generation_limit != params.get(
      "original_max_position_embeddings"
    ):
      raise ValueError(f"{error} LongRoPE generation limit")
  length = graph.trace.seq_len
  end = graph.trace.cache_len + 1 if graph.trace.mode == "decode" else length
  denominator = None
  if cfg.model_type == "recurrent_gemma":
    denominator = width
    width = gemma_rotary_span(denominator, cfg.head_dim)
  initial, frequencies, scale = _rotary_grid(
    params, width, limit, end, error, denominator=denominator
  )
  scaling = {k: v for k, v in params.items() if v is not None}
  if not layer_type and kind == "default" and scaling.keys() <= {"rope_type", "type", "rope_theta"}:
    scaling = None
  if owner is None:
    owner = model.transformer if cfg.model_type == "falcon" else model.model
  rotary = getattr(owner, "rotary_emb", None)
  prefix = f"{layer_type}_" if layer_type else ""
  name = prefix + "inv_freq"
  buffer = getattr(rotary, name, None)
  observed = graph.model.rope_scaling
  policy = getattr(rotary, "rope_type", None)
  if layer_type:
    observed = (observed or {}).get(layer_type)
    policy = policy.get(layer_type) if isinstance(policy, dict) else None
  owner_tables = getattr(getattr(rotary, "config", None), "rope_parameters", None)
  gain = getattr(rotary, prefix + "attention_scaling", None)
  if (
    (
      layer_type in (None, "full_attention")
      and not _same_value(theta, graph.model.rope_theta, "base")
    )
    or not _same_value(scaling, observed, "settings")
    or graph.model.max_position_embeddings != limit
    or rotary is None
    or not _same_value(tables, owner_tables, "settings")
    or policy != kind
    or not _same_value(scale, gain, "settings", "attention_factor")
    or buffer is None
    or buffer.shape != (width // 2,)
    or buffer.dtype != torch.float32
    or width <= 0
    or width % 2
  ):
    raise ValueError(f"{error} configuration or buffer")

  with torch.device("cpu"), torch.no_grad():
    reference = type(rotary)(cfg)

    def check_grid(actual, expected):
      if (
        actual.shape != expected.shape
        or actual.dtype != torch.float32
        or not torch.allclose(actual.cpu().double(), expected, rtol=1e-6, atol=0)
      ):
        raise ValueError(f"{error} inverse frequencies")

    declared = getattr(reference, name)
    check_grid(declared, initial)
    # YaRN is static. Same-backend tables must agree even when a one-step
    # change would fit the tolerance for the independent FP64 calculation.
    yarn = declared.clone() if kind == "yarn" else None
    if not buffer.is_meta:
      check_grid(buffer, initial)
      if yarn is not None and buffer.device == yarn.device and not torch.equal(buffer, yarn):
        raise ValueError(f"{error} inverse frequencies in live YaRN table")
    # Meta inputs have no values. Exercise the declared contiguous range separately.
    positions = (
      [graph.trace.cache_len] if graph.trace.mode == "decode" else [0, length // 2, length - 1]
    )
    ids = torch.tensor([positions])
    x = torch.empty(1, len(positions), width)
    output = reference(x, ids, layer_type) if layer_type else reference(x, ids)
    grid = getattr(reference, name)
    check_grid(grid, frequencies)
    if yarn is not None and not torch.equal(grid, yarn):
      raise ValueError(f"{error} inverse frequencies after YaRN replay")
    # Use the checked float32 grid to avoid magnifying ULP differences at long offsets.
    phase = torch.outer(ids[0].float(), grid).unsqueeze(0)
    if cfg.model_type == "deepseek_v2":
      if not isinstance(output, torch.Tensor) or output.dtype != torch.complex64:
        raise ValueError(f"{error} complex phase")
      cos, sin = output.real, output.imag
    else:
      cos, sin = output
      phase = phase.repeat(1, 1, 2)
    for actual, expected in ((cos, phase.cos() * scale), (sin, phase.sin() * scale)):
      if actual.shape != expected.shape or not torch.allclose(actual, expected, atol=1e-6):
        raise ValueError(f"{error} angles")


def _block_norm_widths(cfg, i: int) -> dict[str, int]:
  family, h = cfg.model_type, cfg.hidden_size
  if family == "recurrent_gemma":
    return {"temporal_pre_norm": h, "channel_pre_norm": h}
  kind = cfg.layer_types[i] if family in HYBRID_ATTENTION_TYPES else None
  if family == "rwkv":
    return {"ln1": h, "ln2": h, **({"pre_ln": h} if i == 0 else {})}
  if family in ("mamba", "falcon_mamba", "nemotron_h"):
    widths = {"norm": h}
    if family == "falcon_mamba":
      # These buffers imitate kernel weights but the executed reductions are weightless.
      widths.update(
        {
          "mixer.dt_layernorm": cfg.intermediate_size,
          "mixer.b_layernorm": cfg.state_size,
          "mixer.c_layernorm": cfg.state_size,
        }
      )
    if family == "nemotron_h" and kind == "linear_attention":
      widths["mixer.norm"] = cfg.mamba_num_heads * cfg.mamba_head_dim
    return widths
  if family == "zamba":
    if kind != "hybrid":
      return {"input_layernorm": h}
    return {
      "mamba_decoder.input_layernorm": h,
      "shared_transf.input_layernorm": 2 * h,
      "shared_transf.pre_ff_layernorm": h,
    }
  if family in ("lfm2", "lfm2_moe"):
    widths = {"operator_norm": h, "ffn_norm": h}
    if kind == "full_attention":
      widths["self_attn.q_layernorm"] = widths["self_attn.k_layernorm"] = (
        h // cfg.num_attention_heads
      )
    return widths
  second = "pre_ff_layernorm" if family == "bamba" else "post_attention_layernorm"
  widths = {"input_layernorm": h, second: h}
  if family in ("granitemoehybrid", "bamba") and kind == "linear_attention":
    widths["mamba.norm"] = cfg.mamba_n_heads * cfg.mamba_d_head
  if family == "qwen3_next" and kind == "linear_attention":
    widths["linear_attn.norm"] = cfg.linear_value_head_dim
  elif family in ("qwen3_next", "qwen3_moe", "dots1", "olmoe"):
    width = getattr(cfg, "head_dim", None) or h // cfg.num_attention_heads
    for role, heads in (("q", cfg.num_attention_heads), ("k", cfg.num_key_value_heads)):
      widths[f"self_attn.{role}_norm"] = width * heads if family == "olmoe" else width
  if family in ("deepseek_v2", "deepseek_v3", "deepseek_v32"):
    widths["self_attn.kv_a_layernorm"] = cfg.kv_lora_rank
    if cfg.q_lora_rank is not None:
      widths["self_attn.q_a_layernorm"] = cfg.q_lora_rank
    if family == "deepseek_v32":
      widths["self_attn.indexer.k_norm"] = cfg.index_head_dim
  return widths


def _final_norm_site(family: str) -> str:
  return {
    "recurrent_gemma": "model.final_norm",
    "rwkv": "rwkv.ln_out",
    "falcon": "transformer.ln_f",
    "nemotron_h": "model.norm_f",
    "mamba": "backbone.norm_f",
    "falcon_mamba": "backbone.norm_f",
    "lfm2": "model.embedding_norm",
    "lfm2_moe": "model.embedding_norm",
    "phi": "model.final_layernorm",
    "bamba": "model.final_layernorm",
    "zamba": "model.final_layernorm",
  }.get(family, "model.norm")


def normalization_paths(model, graph: GraphIR) -> dict[str, int] | None:
  """Check full decoder norms and the calls retained after layer_structure validation."""
  import torch

  cfg, mode = model.config, graph.trace.mode
  family, hidden = cfg.model_type, cfg.hidden_size
  mla = family in ("deepseek_v2", "deepseek_v3", "deepseek_v32")
  stack, final = "model.layers", _final_norm_site(family)
  if family in ("mamba", "falcon_mamba"):
    stack, eps = "backbone.layers", cfg.layer_norm_epsilon
  elif family == "rwkv":
    stack, eps = "rwkv.blocks", cfg.layer_norm_epsilon
  elif family == "nemotron_h":
    eps = cfg.layer_norm_epsilon
  elif family in ("lfm2", "lfm2_moe"):
    eps = cfg.norm_eps
  elif mla or family in (
    "recurrent_gemma",
    "bamba",
    "zamba",
    "qwen2_moe",
    "qwen3_moe",
    "qwen3_next",
    "mixtral",
    "granitemoe",
    "granitemoehybrid",
    "dots1",
    "olmoe",
  ):
    eps = cfg.rms_norm_eps
  else:
    return None
  layers = model.get_submodule(stack)
  folding = graph.layer_folding
  if (
    not folding.traced_num_layers
    or len(layers) != cfg.num_hidden_layers
    or graph.model.model_type != family
    or graph.model.num_hidden_layers != len(layers)
    or graph.model.hidden_size != hidden
    or graph.model.norm_eps != eps
    or type(eps) not in (float, int)
    or not 0 < eps < math.inf
  ):
    raise ValueError(f"{mode} wrong normalization configuration")
  if family in HYBRID_ATTENTION_TYPES:
    _hybrid_attention_owners(model, graph)
  if family == "recurrent_gemma":
    from transformers.activations import ACT2FN

    _recurrent_gemma_owners(model, graph)
    scale = getattr(model.model, "normalizer", None)
    if (
      graph.model.intermediate_size != cfg.intermediate_size
      or cfg.hidden_activation != "gelu_pytorch_tanh"
      or scale is None
      or scale.shape != ()
      or scale.dtype != torch.bfloat16
      or (
        not scale.is_meta
        and scale.item() != torch.tensor(hidden**0.5, dtype=scale.dtype, device="cpu").item()
      )
    ):
      raise ValueError(f"{mode} wrong RecurrentGemma scale or MLP configuration")
    for i, layer in enumerate(layers):
      if type(getattr(layer.mlp_block, "act_fn", None)) is not type(ACT2FN[cfg.hidden_activation]):
        raise ValueError(f"{mode} layer {i}: wrong RecurrentGemma MLP activation")
  sites = {final: hidden}
  calls = {final: hidden}
  blocks = [_block_norm_widths(cfg, i) for i in range(len(layers))]
  for i, widths in enumerate(blocks):
    for role, width in widths.items():
      sites[f"{stack}.{i}.{role}"] = width
  owners = set()
  for group in folding.mappings:
    indices = group.original_layer_indices
    if not indices or any(i in owners or not 0 <= i < len(layers) for i in indices):
      raise ValueError(f"{mode} invalid normalization owners")
    owners.update(indices)
    widths = blocks[indices[0]]
    if any(blocks[i] != widths for i in indices):
      raise ValueError(f"{mode} mixed normalization layout")
    for role, width in widths.items():
      calls[f"{stack}.{group.traced_layer_idx}.{role}"] = width
  if len(owners) != len(layers):
    raise ValueError(f"{mode} incomplete normalization owners")

  def epsilon(site):
    # These sites use separate defaults even when the block epsilon changes.
    if mla and ".self_attn." in site:
      return 1e-6
    if site == "rwkv.ln_out":
      return 1e-5
    if family == "falcon_mamba" and ".mixer." in site:
      return cfg.mixer_rms_eps
    return eps

  modules = dict(model.named_modules(remove_duplicate=False))
  for site, width in sites.items():
    norm = modules.get(site)
    expected = epsilon(site)
    if family == "rwkv" or site.endswith(".indexer.k_norm"):
      if (
        type(norm) is not torch.nn.LayerNorm
        or norm.normalized_shape != (width,)
        or norm.eps != expected
        or norm.weight is None
        or norm.weight.shape != (width,)
        or norm.bias is None
        or norm.bias.shape != (width,)
      ):
        raise ValueError(f"{mode} wrong normalization module at {site}")
      continue
    gated = site.endswith((".linear_attn.norm", ".mamba.norm", ".mixer.norm"))
    field = (
      "eps" if family in ("qwen3_next", "recurrent_gemma") and not gated else "variance_epsilon"
    )
    if (
      not type(norm).__name__.endswith("RMSNormGated" if gated else "RMSNorm")
      or getattr(norm, field, None) != expected
      or (weight := getattr(norm, "weight", None)) is None
      or weight.shape != (width,)
    ):
      raise ValueError(f"{mode} wrong normalization module at {site}")

  paths = _Paths(graph)
  sources = {}
  for site, width in calls.items():
    try:
      if family == "rwkv" or site.endswith(".indexer.k_norm"):
        source = paths.layer_norm(site, width, epsilon(site))
      elif (
        family in ("qwen3_next", "nemotron_h", "recurrent_gemma")
        or site.endswith(".mamba.norm")
        or (family == "falcon_mamba" and ".mixer." in site)
      ):
        source = paths.recurrent_norm(site, width, epsilon(site), cfg)
        if source is None:
          continue
      else:
        source = paths.rms_norm(site, width, epsilon(site))
      sources[site] = source
      if mla and ".self_attn." in site:
        paths.mla_norm(site, source, cfg)
    except (ValueError, KeyError) as exc:
      raise ValueError(f"{mode} invalid normalization at {site}") from exc
  if family == "recurrent_gemma":
    try:
      paths.gemma_handoffs(cfg, sources)
    except (KeyError, IndexError, ValueError) as exc:
      raise ValueError(f"{mode} RecurrentGemma residual: {exc}") from exc
  elif stack == "model.layers" and family not in HYBRID_ATTENTION_TYPES:
    for group in folding.mappings:
      i = group.traced_layer_idx
      try:
        result = paths.routed_handoffs(i, cfg, sources)
      except (KeyError, ValueError) as exc:
        raise ValueError(f"{mode} attention residual at model.layers.{i}: {exc}") from exc
      if not (mla or family == "dots1"):
        continue
      # Read the actual MLPs. V3.2 can override the dense prefix per layer.
      dense = group.archetype.endswith("|dense")
      error = f"{mode} dense SwiGLU at model.layers.{i}"
      if any(hasattr(layers[j].mlp, "gate_proj") != dense for j in group.original_layer_indices):
        raise ValueError(error + " owners")
      if dense:
        prefix = f"model.layers.{i}.mlp."
        post = paths.by_weight[f"model.layers.{i}.post_attention_layernorm.weight"]
        if (
          cfg.hidden_act != "silu"
          or not paths.swiglu(prefix, dense=True)
          or paths.by_weight[prefix + "down_proj.weight"] is not result
          or any(
            paths.parents(paths.by_weight[prefix + role + "_proj.weight"]) != [post]
            for role in ("gate", "up")
          )
        ):
          raise ValueError(error)
  return {"modules": len(sites), "calls": len(calls)}


def output_projection(model, graph: GraphIR) -> bool:
  """Check token lookup and norm-to-logits paths and return whether their weights are shared."""
  import torch

  cfg, mode = model.config, graph.trace.mode
  family, dtype = cfg.model_type, graph.model.dtype
  shape = [graph.trace.batch_size, graph.trace.seq_len]
  size = [cfg.vocab_size, cfg.hidden_size]
  table, linear = model.get_input_embeddings(), model.get_output_embeddings()
  name = "head" if family == "rwkv" else "lm_head"
  error = f"{mode} wrong output projection"
  if (
    family != graph.model.model_type
    or not isinstance(linear, torch.nn.Linear)
    or linear is not getattr(model, name, None)
    or not isinstance(table, torch.nn.Embedding)
    or list(table.weight.shape) != size
    or list(linear.weight.shape) != size
    or (linear.bias is not None and list(linear.bias.shape) != size[:1])
  ):
    raise ValueError(error)
  tied = table.weight is linear.weight
  if tied != cfg.tie_word_embeddings:
    raise ValueError(error + " sharing")
  names = {
    k: p
    for k, p in model.named_parameters(remove_duplicate=False)
    if p is table.weight or p is linear.weight or p is linear.bias
  }
  paths = _Paths(graph)

  def parameter(node, port, expected):
    tensor = node.inputs[port]
    weight = paths.weights[tensor.weight_id or ""]
    if (
      tensor.role != "weight"
      or tensor.dtype != dtype
      or tensor.shape != list(expected.shape)
      or tensor.source_node_id is not None
      or tensor.source_output_index is not None
      or weight.kind != "param"
      or weight.dtype != dtype
      or weight.shape != tensor.shape
      or weight.fqn not in names
      or names[weight.fqn] is not expected
      or weight.tied_aliases
      != sorted(k for k, p in names.items() if p is expected and k != weight.fqn)
    ):
      raise ValueError(error + " weight")

  try:
    output = paths.slot("output", "logits")
    head = paths.source(output)
    mamba = family in ("mamba", "falcon_mamba")
    fp32 = mamba or family == "nemotron_h"
    if fp32:
      head = paths.unary(head, "to.dtype", "float32")
    elif family in ("granite", "granitemoe", "granitemoehybrid"):
      head = paths.unary(head, "div.Tensor", cfg.logits_scaling)
    elif family == "recurrent_gemma":
      cap = cfg.logits_soft_cap
      if type(cap) is not float or not 0 < cap < math.inf:
        raise ValueError("invalid logits_soft_cap")
      for op, args in (("mul.Tensor", (cap,)), ("tanh.default", ()), ("div.Tensor", (cap,))):
        paths.require_activation(head, [*shape, cfg.vocab_size])
        head = paths.unary(head, op, *args)
    (logits,) = (t for t in graph.outputs if t.name == "logits")
    if (
      len(output.inputs) != 1
      or len(output.outputs) != 1
      or any(
        t.shape != shape + size[:1] or t.dtype != ("float32" if fp32 else dtype)
        for t in (logits, output.inputs[0], output.outputs[0])
      )
      or (head.op, head.attrs)
      not in (("nn.Linear", {"aten_op": "aten.linear.default"}), ("aten.linear.default", {}))
      or len(head.inputs) != 2 + int(linear.bias is not None)
      or len(head.outputs) != 1
      or head.outputs[0].shape != logits.shape
      or head.outputs[0].dtype != dtype
      or head.inputs[0].shape != shape + size[1:]
      or head.inputs[0].dtype != dtype
    ):
      raise ValueError(error + " shape or dtype")
    parameter(head, 1, linear.weight)
    if linear.bias is not None:
      parameter(head, 2, linear.bias)
    embedding = paths.unique(
      n
      for n in graph.nodes
      if n.id in paths.logits_path and n.op in ("nn.Embedding", "aten.embedding.default")
    )
    tokens = paths.slot("input", "input_ids")
    expected = TensorSpec(name="input_ids", shape=shape, dtype="int64")
    if (
      graph.inputs[:1] != [expected]
      or any(t.name == expected.name for t in graph.inputs[1:])
      or tokens.outputs != [expected]
      or len(embedding.inputs) != 2
      or paths.links.get((embedding.id, 1)) is not tokens
      or embedding.inputs[1].name != expected.name
      or len(embedding.outputs) != 1
      or embedding.outputs[0].shape != shape + size[1:]
      or embedding.outputs[0].dtype != dtype
    ):
      raise ValueError("wrong embedding source or layout")
    parameter(embedding, 0, table.weight)

    norm = paths.source(head)
    if mamba:
      norm = paths.unary(norm, "to.dtype", dtype)
    site = _final_norm_site(family)
    if norm.namespace.replace("/", ".") != site:
      raise ValueError(error + " normalization")
    if family in ("olmo", "olmo2", "olmo3"):
      norm = paths.unary(norm, "to.dtype", dtype)
    if family == "olmo":
      if norm.op != "aten.layer_norm.default":
        raise ValueError(error)
    elif family in ("qwen3_next", "nemotron_h", "recurrent_gemma"):
      if norm is not paths.norm_result(site):
        raise ValueError(error)
      if family == "recurrent_gemma":
        eps = cfg.rms_norm_eps
        final = getattr(model.model, "final_norm", None)
        if (
          type(eps) not in (float, int)
          or not 0 < eps < math.inf
          or graph.model.norm_eps != eps
          or not type(final).__name__.endswith("RMSNorm")
          or getattr(final, "eps", None) != eps
          or (weight := getattr(final, "weight", None)) is None
          or weight.shape != (cfg.hidden_size,)
        ):
          raise ValueError("invalid final RMSNorm")
        paths.recurrent_norm(site, cfg.hidden_size, eps, cfg)
    elif norm is not paths.by_weight[site + (".bias" if family == "nemotron" else ".weight")]:
      raise ValueError(error)
  except (KeyError, ValueError) as exc:
    raise ValueError(f"{error} for {family} ({exc})") from exc
  return tied


def dense_decoder_paths(model, graphs: list[GraphIR]) -> dict[str, int]:
  """Check both modes against the original dense decoder after layer and attention checks."""
  import torch

  cfg = model.config
  family = cfg.model_type
  falcon, nemotron = family == "falcon", family == "nemotron"
  if falcon and (
    not cfg.new_decoder_architecture
    or not cfg.parallel_attn
    or cfg.num_ln_in_parallel_attn != 2
    or cfg.bias
    or cfg.alibi
  ):
    raise ValueError("unsupported Falcon dense layout")
  stack = model.transformer if falcon else model.model
  layers = stack.h if falcon else stack.layers
  phi, star = family == "phi", family == "starcoder2"
  post = family in ("olmo2", "olmo3")
  act = {
    "phi": "gelu_new",
    "starcoder2": "gelu_pytorch_tanh",
    "nemotron": "relu2",
    "falcon": "gelu",
  }.get(family, "silu")
  if family not in DENSE_DECODER_FAMILIES or (cfg.activation if falcon else cfg.hidden_act) != act:
    raise ValueError("unsupported dense activation or family")
  if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
    raise ValueError("expected prefill and decode modes")
  if len(layers) != cfg.num_hidden_layers or not layers:
    raise ValueError("incomplete dense decoder")
  sites = {"ln_f" if falcon else "final_layernorm" if phi else "norm": cfg.hidden_size}
  if family == "olmo":
    eps = _stack_norm_eps(stack, cfg, len(layers), True)
  elif falcon or nemotron:
    eps = cfg.layer_norm_epsilon if falcon else cfg.norm_eps
  elif phi or star:
    eps = cfg.layer_norm_eps if phi else cfg.norm_epsilon
    if phi and (cfg.qk_layernorm or stack.embed_dropout.p != cfg.embd_pdrop):
      raise ValueError("unsupported Phi normalization or embedding dropout")
    if star and stack.embedding_dropout != cfg.embedding_dropout:
      raise ValueError("wrong embedding dropout")
  else:
    eps = cfg.rms_norm_eps
  if family == "granite" and stack.embedding_multiplier != cfg.embedding_multiplier:
    raise ValueError("wrong embedding multiplier")
  # Distinguish a changed activation module from an unchanged configuration.
  # ReLU and squared ReLU agree at every nonpositive number and at one.
  probe = torch.tensor([-2.0, -0.5, 0.0, 1.0, 2.0], device="cpu")
  if phi or star or falcon:
    expected = torch.nn.functional.gelu(probe, approximate="none" if falcon else "tanh")
  elif nemotron:
    expected = probe.relu().square()
  else:
    expected = probe * probe.sigmoid()
  key = "activation_fn" if phi or family == "phi3" else "act" if star or falcon else "act_fn"
  for i, layer in enumerate(layers):
    activation = getattr(layer.mlp, key, None)
    if activation is None or not torch.allclose(activation(probe.clone()), expected):
      raise ValueError(f"wrong activation at layer {i}")
    if falcon:
      sites[f"h.{i}.ln_attn"] = sites[f"h.{i}.ln_mlp"] = cfg.hidden_size
      if layer.hidden_dropout != cfg.hidden_dropout:
        raise ValueError(f"wrong residual dropout at layer {i}")
      continue
    first = "post_feedforward_layernorm" if post else "input_layernorm"
    sites[f"layers.{i}.{first}"] = cfg.hidden_size
    if not phi:
      sites[f"layers.{i}.post_attention_layernorm"] = cfg.hidden_size
    if family == "qwen3":
      for role in ("q_norm", "k_norm"):
        sites[f"layers.{i}.self_attn.{role}"] = cfg.head_dim
    if post:
      for role, heads in (("q", cfg.num_attention_heads), ("k", cfg.num_key_value_heads)):
        sites[f"layers.{i}.self_attn.{role}_norm"] = layer.self_attn.head_dim * heads
    if family == "granite" and layer.residual_multiplier != cfg.residual_multiplier:
      raise ValueError(f"wrong residual multiplier at layer {i}")
    if (phi and layer.resid_dropout.p != cfg.resid_pdrop) or (
      star and any(m.residual_dropout != cfg.residual_dropout for m in (layer.self_attn, layer.mlp))
    ):
      raise ValueError(f"wrong residual dropout at layer {i}")
    if family == "phi3" and any(
      m.p != cfg.resid_pdrop for m in (layer.resid_attn_dropout, layer.resid_mlp_dropout)
    ):
      raise ValueError(f"wrong residual dropout at layer {i}")
  norms = dict(stack.named_modules())
  for site, width in sites.items():
    norm = norms.get(site)
    if family == "olmo":
      continue  # The parameter-free modules were exercised by _stack_norm_eps.
    if phi or star or falcon or nemotron:
      if (
        not isinstance(norm, torch.nn.LayerNorm)
        or (
          type(norm).__name__ != "NemotronLayerNorm1P"
          if nemotron
          else type(norm) is not torch.nn.LayerNorm
        )
        or norm.eps != eps
        or norm.normalized_shape != (width,)
        or norm.weight is None
        or norm.bias is None
        or norm.weight.shape != (width,)
        or norm.bias.shape != (width,)
      ):
        raise ValueError(f"wrong LayerNorm at {site}")
      continue
    if (
      not type(norm).__name__.endswith("RMSNorm")
      or getattr(norm, "variance_epsilon", None) != eps
      or (weight := getattr(norm, "weight", None)) is None
      or weight.shape != (width,)
    ):
      raise ValueError(f"wrong RMSNorm at {site}")
  for graph in graphs:
    mode = graph.trace.mode
    if (
      graph.model.model_type != cfg.model_type
      or graph.model.num_hidden_layers != cfg.num_hidden_layers
    ):
      raise ValueError(f"{mode} wrong dense stack")
    if graph.model.activation != act:
      raise ValueError(f"{mode} activation mismatch")
    if graph.model.norm_eps != eps:
      raise ValueError(f"{mode} epsilon mismatch")
    if family not in DENSE_ROTARY_FAMILIES:
      try:
        _Paths(graph).dense_variant(cfg)
      except (KeyError, ValueError) as exc:
        raise ValueError(f"{mode} {family} dense path: {exc}") from exc
      continue
    paths = check_paths(graph)
    for key in ("pre_norm_residual", "rms_norm", "swiglu"):
      if paths[key] != "match":
        raise ValueError(f"{mode} {key}: {paths[key]}")
  kind = "relu2_layers" if nemotron else "gelu_layers" if phi or star or falcon else "gated_layers"
  return {"norm_sites": len(sites), kind: len(layers)}


def _mla_score_scale(width: int, params: dict | None) -> float:
  """DeepSeek applies the all-dimension gain to both Q and K, separately from RoPE."""
  if not isinstance(params, dict) or not params.get("rope_type") or width <= 0:
    raise ValueError("invalid MLA rotary parameters or width")
  scale = width**-0.5
  if params["rope_type"] == "default":
    return scale
  coefficient = params.get("mscale_all_dim")
  if coefficient is None:
    return scale
  if type(coefficient) not in (int, float) or not 0 <= coefficient < math.inf:
    raise ValueError("invalid MLA mscale_all_dim")
  if not coefficient:
    return scale
  factor = params.get("factor", 0)
  if type(factor) not in (int, float) or not 1 <= factor < math.inf:
    raise ValueError("invalid MLA scaling factor")
  gain = 1 + 0.1 * coefficient * math.log(factor)
  return scale * gain * gain


def attention_geometry(model, graph: GraphIR) -> str | None:
  """Check the full projections and their folded SDPA inputs for supported causal stacks."""
  cfg = model.config
  family = cfg.model_type
  indexed = family == "deepseek_v32"
  mla = indexed or family in ("deepseek_v2", "deepseek_v3")
  clips = family in ("olmo", "olmoe")
  limit = cfg.clip_qkv if clips else None
  falcon = family == "falcon"
  if falcon and (not cfg.new_decoder_architecture or cfg.alibi or cfg.bias):
    return None
  active = HYBRID_ATTENTION_TYPES.get(family)
  rotary = {}
  gemma = family == "recurrent_gemma"
  if gemma:
    active = "sliding_attention"
    _recurrent_gemma_owners(model, graph)
    if active not in cfg.layer_types:
      return None
    _gemma_attention_fields(model.base_model, cfg)
    if graph.trace.mode == "decode" and cfg.sliding_window < 2:
      raise ValueError("wrong RecurrentGemma decode window")
    rotary = {
      m.traced_layer_idx: True
      for m in graph.layer_folding.mappings
      if cfg.layer_types[m.original_layer_indices[0]] == active
    }
  elif active:
    rotary = _hybrid_attention_owners(model, graph)
    if not rotary:
      return None
    if family == "zamba":
      _check_zamba_sharing(model, graph, rotary)
  elif not mla and family not in ("phi3", "falcon") and family not in SEPARATE_QKV_FAMILIES:
    return None
  h, n, kv = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
  if type(n) is not int or type(kv) is not int or min(n, kv) <= 0 or n % kv:
    raise ValueError("invalid attention head grouping")
  bias = getattr(cfg, "attention_bias", False)
  output = attention_output_name(family)
  shapes: dict[str, tuple[int, ...]] = {}

  def linear(name: str, rows: int, cols: int, biased: bool) -> None:
    shapes[name + ".weight"] = (rows, cols)
    if biased:
      shapes[name + ".bias"] = (rows,)

  if mla:
    rope, plain, v = cfg.qk_rope_head_dim, cfg.qk_nope_head_dim, cfg.v_head_dim
    width = rope + plain
    # Transformers uses head_dim for the rotary part and qk_head_dim for the query view.
    if not _same_value(width, getattr(cfg, "qk_head_dim", None), ""):
      raise ValueError("config: wrong MLA qk_head_dim")
    rank, latent = cfg.q_lora_rank, cfg.kv_lora_rank
    if rank is None:
      linear("q_proj", n * width, h, False)
    else:
      linear("q_a_proj", rank, h, bias)
      shapes["q_a_layernorm.weight"] = (rank,)
      linear("q_b_proj", n * width, rank, False)
    linear("kv_a_proj_with_mqa", latent + rope, h, bias)
    shapes["kv_a_layernorm.weight"] = (latent,)
    linear("kv_b_proj", n * (plain + v), latent, False)
    slots = {"kv_latent": (1, latent), "k_rope": (1, rope)}
    if indexed:
      if rank is None:
        raise ValueError("missing indexer query rank")
      heads, dim = cfg.index_n_heads, cfg.index_head_dim
      linear("indexer.wq_b", heads * dim, rank, False)
      linear("indexer.wk", dim, h, False)
      shapes["indexer.k_norm.weight"] = shapes["indexer.k_norm.bias"] = (dim,)
      # The source build moved scoring into a selector submodule.
      first = getattr(model.model.layers[0].self_attn, "indexer", None)
      owner = "indexer.selector" if hasattr(first, "selector") else "indexer"
      linear(owner + ".weights_proj", heads, h, False)
  elif family in ("phi3", "falcon"):
    width = v = getattr(cfg, "head_dim", None) or h // n
    bias = False
    linear("query_key_value" if falcon else "qkv_proj", (n + 2 * kv) * width, h, bias)
    slots = {"key": (kv, width), "value": (kv, width)}
  else:
    width = v = getattr(cfg, "head_dim", None) or h // n
    if family in (
      "qwen2",
      "qwen2_moe",
      "mistral",
      "mixtral",
      "lfm2",
      "lfm2_moe",
      "nemotron_h",
      "zamba",
    ):
      bias = False
    elif family == "starcoder2":
      bias = cfg.use_bias
    elif family == "phi":
      bias = True
    qkv_bias = cfg.qkv_bias if family == "qwen2_moe" else family == "qwen2" or bias
    q_width = 2 * width if family == "qwen3_next" else width
    inputs = 2 * h if family == "zamba" else h
    linear("q_proj", n * q_width, inputs, qkv_bias)
    for key in ("k", "v"):
      linear(f"{key}_proj", kv * width, inputs, qkv_bias)
    if family in ("qwen3", "qwen3_moe", "qwen3_next", "dots1"):
      shapes["q_norm.weight"] = shapes["k_norm.weight"] = (width,)
    elif family in ("olmo2", "olmo3", "olmoe"):
      # OLMo normalizes before splitting into heads.
      shapes["q_norm.weight"] = (n * width,)
      shapes["k_norm.weight"] = (kv * width,)
    elif family in ("lfm2", "lfm2_moe"):
      shapes["q_layernorm.weight"] = shapes["k_layernorm.weight"] = (width,)
    elif family == "phi" and cfg.qk_layernorm:
      for name in ("q_layernorm", "k_layernorm"):
        shapes[name + ".weight"] = shapes[name + ".bias"] = (width,)
    slots = {"key": (kv, width), "value": (kv, width)}
  linear(output, h, n * v, gemma or bias)
  for key in (
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_size",
    "num_hidden_layers",
    "model_type",
  ):
    if getattr(graph.model, key) != getattr(cfg, key):
      raise ValueError(f"wrong attention {key}")
  layers = model.transformer.h if falcon else model.model.layers
  if (
    type(width) is not int
    or width <= 0
    or graph.model.head_dim != width
    or len(layers) != cfg.num_hidden_layers
  ):
    raise ValueError("wrong head_dim or incomplete attention stack")
  rotary_width = cfg.qk_rope_head_dim if mla else width
  if mla:
    score_scale = _mla_score_scale(width, cfg.rope_parameters)
  elif family in ("granite", "granitemoe", "granitemoehybrid"):
    score_scale = getattr(cfg, "attention_multiplier", None)
    if (
      not isinstance(score_scale, int | float)
      or isinstance(score_scale, bool)
      or not 0 < score_scale < math.inf
    ):
      raise ValueError("invalid Granite attention_multiplier")
  elif falcon:
    # Falcon takes the reciprocal after sqrt, which can round differently from pow.
    score_scale = 1.0 / math.sqrt(width)
  elif family == "zamba":
    score_scale = (width / 2) ** -0.5
  else:
    score_scale = width**-0.5
  if family in PARTIAL_ROTARY_FAMILIES:
    factor = (cfg.rope_parameters or {}).get("partial_rotary_factor")
    if (
      factor is None
      or type(factor) not in (int, float)
      or not 0 < factor <= 1
      or (graph.model.rope_scaling or {}).get("partial_rotary_factor") != factor
    ):
      raise ValueError("wrong partial rotary factor")
    rotary_width = int(width * factor)
    freq = getattr(getattr(model.model, "rotary_emb", None), "inv_freq", None)
    if (
      not rotary_width
      or (not gemma and rotary_width % 2)
      or (not gemma and (freq is None or freq.shape != (rotary_width // 2,)))
    ):
      raise ValueError("wrong partial rotary width or frequency buffer")
  for i, layer in enumerate(layers):
    if active and cfg.layer_types[i] != active:
      continue
    attn = layer.get_submodule(attention_module(family))
    if gemma:
      _check_rotary_reference(model, graph, rotary_width, owner=attn)
    if clips and not _same_value(getattr(attn.config, "clip_qkv", ...), limit, ""):
      raise ValueError(f"layer {i}: wrong clip_qkv")
    if falcon and (
      not attn.new_decoder_architecture
      or attn.num_heads != n
      or attn.num_kv_heads != kv
      or cfg.num_kv_heads != kv
    ):
      raise ValueError(f"layer {i}: wrong Falcon head grouping")
    # Zamba passes the owner on each call and leaves the module's layer_idx unset.
    owner = layer.mamba_decoder.layer_idx if family == "zamba" else attn.layer_idx
    if owner != i or attn.num_key_value_groups != n // kv:
      raise ValueError(f"layer {i}: wrong cache owner or head grouping")
    if family == "phi3" and attn.num_key_value_heads != kv:
      raise ValueError(f"layer {i}: wrong packed KV head count")
    if family == "phi" and attn.rotary_ndims != rotary_width:
      raise ValueError(f"layer {i}: wrong partial rotary width")
    if indexed:
      indexer = getattr(attn, "indexer", None)
      selector = getattr(indexer, "selector", indexer)
      for module, key, expected in (
        (indexer, "layer_idx", i),
        (indexer, "q_lora_rank", cfg.q_lora_rank),
        (indexer, "qk_rope_head_dim", cfg.qk_rope_head_dim),
        (indexer, "head_dim", cfg.index_head_dim),
        (indexer, "n_heads", cfg.index_n_heads),
        (selector, "n_heads", cfg.index_n_heads),
        (selector, "index_topk", cfg.index_topk),
      ):
        if not _same_value(expected, getattr(module, key, ...), ""):
          path = "indexer" if module is indexer else "indexer.selector"
          raise ValueError(f"layer {i}: wrong {path}.{key}")
      if getattr(selector, "softmax_scale", None) != cfg.index_head_dim**-0.5:
        raise ValueError(f"layer {i}: wrong indexer softmax_scale")
    if mla:
      if not _same_value(width, getattr(attn, "qk_head_dim", None), ""):
        raise ValueError(f"layer {i}: wrong MLA qk_head_dim")
      if getattr(attn, "scaling", None) != score_scale:
        raise ValueError(f"layer {i}: wrong MLA SDPA scale")
      for key in (
        "qk_rope_head_dim",
        "qk_nope_head_dim",
        "v_head_dim",
        "q_lora_rank",
        "kv_lora_rank",
      ):
        # Direct Q has a declared None rank. A missing field cannot confirm it.
        if not _same_value(getattr(cfg, key), getattr(attn, key, ...), ""):
          raise ValueError(f"layer {i}: wrong {key}")
    elif attn.head_dim != width:
      raise ValueError(f"layer {i}: wrong head_dim")
    elif getattr(attn, "scaling", None) != score_scale:
      raise ValueError(f"layer {i}: wrong SDPA scale")
    actual = {k: tuple(p.shape) for k, p in attn.named_parameters()}
    if actual != shapes:
      mismatch = next(
        k for k in sorted(shapes.keys() | actual.keys()) if shapes.get(k) != actual.get(k)
      )
      raise ValueError(f"layer {i}: wrong {mismatch}")

  if family == "smollm3":
    for group in graph.layer_folding.mappings:
      if any(not 0 <= i < cfg.num_hidden_layers for i in group.original_layer_indices):
        raise ValueError(f"representative {group.traced_layer_idx}: invalid rotary layer")
      flags = {_smollm3_flag(layers[i].self_attn, cfg, i) for i in group.original_layer_indices}
      if len(flags) != 1:
        raise ValueError(f"representative {group.traced_layer_idx}: inconsistent rotary selection")
      rotary[group.traced_layer_idx] = bool(flags.pop())
  if family == "olmo3":
    _check_olmo3_rotary(model, graph)
  _check_sdpa_sources(graph, cfg, shapes, slots, output, rotary.keys() if active else None, layers)
  branch = "mla_latent_rope" if mla else "qkv_rope"
  if check_paths(graph, rotary_by_layer=rotary, clip_qkv=limit)[branch] != "match":
    raise ValueError(f"unverified rotary or split path in {branch}")
  if family == "olmo3":
    for layer_type in sorted(set(cfg.layer_types)):
      _check_rotary_reference(model, graph, rotary_width, layer_type)
  elif not gemma and (not rotary or any(rotary.values())):
    _check_rotary_reference(model, graph, rotary_width)
  if mla:
    return "mla"
  if n == kv:
    return "mha"
  return "mqa" if kv == 1 else "gqa"


def _check_indexer(graph, cfg, idx, root, local, shapes, origins, sdpa, paths: _Paths) -> None:
  """Check the scoring operands and follow selected indices into this block's mask."""
  nodes = paths.nodes
  error = f"representative {idx}: wrong indexer"
  batch, length = graph.trace.batch_size, graph.trace.seq_len
  keys = length
  queries = {root + k for k in shapes if k.startswith(("q_a_", "indexer.wq_b."))}
  history = {root + k for k in shapes if k.startswith(("indexer.wk.", "indexer.k_norm."))}
  selector = {root + k for k in shapes if k.endswith(".weights_proj.weight")}
  if graph.trace.mode == "decode":
    keys += graph.trace.cache_len
    name = f"past_indexer_{idx}"
    history.add(name)
    if [t.shape for t in graph.inputs if t.name == name] != [
      [batch, keys - length, cfg.index_head_dim]
    ]:
      raise ValueError(f"{error} history")

  def unique(op):
    found = [n for n in local.values() if n.op == op and "/indexer" in n.namespace]
    if len(found) != 1:
      raise ValueError(f"{error} operation {op}")
    return found[0]

  products = [
    n
    for n in local.values()
    if "/indexer" in n.namespace and n.op in ("aten.matmul.default", "aten.einsum.default")
  ]
  if len(products) != 2:
    raise ValueError(f"{error} products")
  score, reduce_heads = products
  axes = [batch, length, cfg.index_n_heads, cfg.index_head_dim]
  right = (
    [batch, 1, cfg.index_head_dim, keys]
    if score.op == "aten.matmul.default"
    else [batch, keys, cfg.index_head_dim]
  )
  if (
    [t.shape for t in score.inputs] != [axes, right]
    or reduce_heads.op != "aten.matmul.default"
    or [origins.get(t.source_node_id) for t in score.inputs] != [queries, history]
    or [origins.get(t.source_node_id) for t in reduce_heads.inputs] != [selector, queries | history]
    or [t.shape for t in reduce_heads.inputs]
    != [[batch, length, 1, cfg.index_n_heads], [batch, length, cfg.index_n_heads, keys]]
  ):
    raise ValueError(f"{error} scoring axes or sources")
  top = unique("aten.topk.default")
  budget = min(keys, cfg.index_topk)
  if (
    [t.shape for t in top.inputs] != [[batch, length, keys]]
    or top.attrs.get("arg_1") != str(budget)
    or [t.shape for t in top.outputs] != [[batch, length, budget]] * 2
    or len(sdpa.inputs) != 4
    or sdpa.inputs[3].shape != [batch, 1, length, keys]
    or origins.get(sdpa.inputs[3].source_node_id) != queries | history | selector
  ):
    raise ValueError(f"{error} budget or mask")

  search = unique("aten.searchsorted.Tensor")
  writes = [
    n
    for n in local.values()
    if n.namespace == sdpa.namespace
    and n.op in ("aten.scatter_add_.default", "aten.scatter_.value")
  ]
  if len(writes) != 1:
    raise ValueError(f"{error} mask writes")
  compact = unique("aten.scatter_add_.default")
  try:
    scored_keys = indexed_attention.check_scoring(local, score, reduce_heads, cfg)
  except ValueError as exc:
    raise ValueError(f"{error} scoring path: {exc}") from exc
  try:
    prefix = indexed_attention.check_selection(
      local, sdpa.inputs[3], top, reduce_heads, cfg.index_topk, search, writes[0]
    )
    if indexed_attention.check_compaction(graph, nodes, compact) != prefix:
      raise ValueError("inconsistent cumulative counts")
  except ValueError as exc:
    raise ValueError(f"{error} mask path: {exc}") from exc

  try:
    indexed_attention.check_key_history(graph, nodes, idx, scored_keys, compact, prefix)
  except ValueError as exc:
    raise ValueError(f"{error} cache path: {exc}") from exc

  # The selector rotates the leading coordinates with contiguous halves.
  # MLA instead rotates trailing coordinates in interleaved pairs.
  try:
    query = paths.unary(paths.source(score), "to.dtype", "float32")
    masked = paths.source(compact, 2)
    key = paths.unary(paths.source(masked), "squeeze.dim", 2)
    width = cfg.qk_rope_head_dim
    sizes = [width, cfg.index_head_dim - width]
    for join, heads in ((query, cfg.index_n_heads), (key, 1)):
      rotated, split = paths.parents(join)
      if (
        join.op != "aten.cat.default"
        or join.attrs != {"arg_1": "-1"}
        or len(join.inputs) != 2
        or join.inputs[1].source_output_index != 1
        or split.op != "aten.split_with_sizes.default"
        or split.attrs != {"arg_1": str(sizes), "arg_2": "-1"}
        or [o.shape for o in split.outputs] != [[batch, length, heads, size] for size in sizes]
        or not paths.split_half_rotation(rotated, split, axis=2)
      ):
        raise ValueError("wrong rotated prefix")
  except (KeyError, ValueError) as exc:
    raise ValueError(f"{error} rotary path") from exc


def _check_sdpa_sources(
  graph: GraphIR, cfg, shapes: dict, slots: dict, output: str, owners, layers
) -> None:
  """Follow local parameter and cache origins, even when K and V have equal widths."""
  mla = "kv_latent" in slots
  n, width = cfg.num_attention_heads, graph.model.head_dim
  v = cfg.v_head_dim if mla else width
  weights = {w.id: w.fqn for w in graph.weights if w.kind == "param"}
  inputs = {t.name: t.shape for t in graph.inputs}
  folding = graph.layer_folding
  if (
    not folding.mappings
    or len(folding.mappings) != folding.traced_num_layers
    or sorted(g.traced_layer_idx for g in folding.mappings) != list(range(len(folding.mappings)))
  ):
    raise ValueError("missing attention representative")
  scopes = {}
  origins = {}
  paths = _Paths(graph)
  if cfg.model_type == "deepseek_v32":
    indexed_attention.check_kernel_owners(
      graph, paths, nested_selector="indexer.selector.weights_proj.weight" in shapes
    )
  falcon = cfg.model_type == "falcon"
  stack = "transformer/h" if falcon else "model/layers"
  module = attention_module(cfg.model_type)
  marker_path = "/" + module.replace(".", "/")
  shared = {w.id: w for w in graph.weights if w.tied_aliases} if cfg.model_type == "zamba" else {}
  for node in graph.nodes:
    if node.kind == "input" and node.label.startswith("past_"):
      origins[node.id] = {node.label}
    scope, marker, tail = node.namespace.partition(marker_path)
    if marker and (not tail or tail.startswith("/")):
      scopes.setdefault(scope, {})[node.id] = node
  for group in graph.layer_folding.mappings:
    idx = group.traced_layer_idx
    if owners is not None and idx not in owners:
      continue
    scope = f"{stack}.{idx}"
    root = f"{scope.replace('/', '.')}.{module}."
    local = scopes.get(scope, {})
    if shared:
      for node in local.values():
        for t in node.inputs:
          if t.weight_id in shared:
            weights[t.weight_id] = weight_at_call(shared[t.weight_id], node.namespace)
    # A flat projection and a per-head view have the same element count.
    for role, heads in (("q", n), ("k", cfg.num_key_value_heads)):
      lfm = cfg.model_type in ("lfm2", "lfm2_moe")
      norm = f"{role}_layernorm.weight" if lfm else f"{role}_norm.weight"
      if norm not in shapes:
        continue
      if cfg.model_type == "qwen3_next":
        # RMSNorm casts its weight separately. Read the input at the module
        # boundary, including builds that also reuse it for type_as.
        incoming = {
          (t.source_node_id, tuple(t.shape[2:]))
          for op in local.values()
          if op.namespace == f"{scope}/{module}/{role}_norm"
          for t in op.inputs
          if t.source_node_id in local and local[t.source_node_id].namespace != op.namespace
        }
        if len(incoming) != 1 or next(iter(incoming))[1] != (heads, width):
          raise ValueError(f"representative {idx}: wrong {norm} activation axes")
        continue
      axes = [
        t.shape[2:]
        for op in local.values()
        if any(weights.get(p.weight_id) == root + norm for p in op.inputs)
        for t in op.inputs
        if t.weight_id is None
      ]
      expected_axes = (
        [heads, width]
        if lfm or cfg.model_type in ("qwen3", "qwen3_moe", "dots1")
        else [heads * width]
      )
      if axes != [expected_axes]:
        raise ValueError(f"representative {idx}: wrong {norm} activation axes")
    output_params = [root + k for k in shapes if k.startswith(output + ".")]
    uses = [
      op
      for op in local.values()
      if any(weights.get(t.weight_id) == output_params[0] for t in op.inputs)
    ]
    output_ops = ("aten.numpy_T.default",) if falcon else ("nn.Linear", "aten.linear.default")
    if (
      len(uses) != 1
      or uses[0].op not in output_ops
      or [weights.get(t.weight_id) for t in uses[0].inputs[0 if falcon else 1 :]] != output_params
    ):
      raise ValueError(f"representative {idx}: wrong output projection parameters")
    decode = graph.trace.mode == "decode"
    if decode:
      for slot, (heads, dim) in slots.items():
        name = f"past_{slot}_{idx}"
        shape = inputs.get(name, [])
        if len(shape) != 4 or (shape[1], shape[-1]) != (heads, dim):
          raise ValueError(f"wrong {name} axes")
    found = 0
    for op in local.values():
      sources = [
        {weights[t.weight_id]}
        if t.weight_id in weights
        else origins.get(t.source_node_id or "", set())
        for t in op.inputs
      ]
      origins[op.id] = set().union(*sources)
      if op.op != "aten.scaled_dot_product_attention.default":
        continue
      found += 1
      if len(op.inputs) < 3:
        raise ValueError(f"representative {idx}: missing attention inputs")
      if cfg.model_type == "deepseek_v3":
        query = paths.links.get((op.id, 0))
        rotated = paths.links.get((query.id, 1)) if query else None
        expected_op = "aten.cat.default" if cfg.rope_interleave else "aten.add.Tensor"
        if rotated is None or rotated.op != expected_op:
          raise ValueError(f"representative {idx}: wrong MLA rotary layout")
      # Granite multipliers and YaRN can differ from the default inverse root width.
      if not group.original_layer_indices or any(
        not 0 <= i < len(layers)
        or not isinstance(
          scale := getattr(layers[i].get_submodule(module), "scaling", None), int | float
        )
        or isinstance(scale, bool)
        or not 0 < scale < math.inf
        or op.attrs.get("scale") != str(scale)
        for i in group.original_layer_indices
      ):
        raise ValueError(f"representative {idx}: wrong SDPA scale")
      # These exports pass an explicit causal mask and already expand KV heads.
      attrs = op.attrs
      if (
        attrs.keys() - {"scale", "arg_4", "arg_5", "dropout_p", "is_causal", "enable_gqa"}
        or ("arg_4" in attrs and "dropout_p" in attrs)
        or ("arg_5" in attrs and "is_causal" in attrs)
        or attrs.get("arg_4", attrs.get("dropout_p", "0.0")) not in ("0", "0.0")
        or attrs.get("arg_5", attrs.get("is_causal", "False")) != "False"
        or attrs.get("enable_gqa", "False") != "False"
      ):
        raise ValueError(f"representative {idx}: wrong SDPA arguments")
      window = None
      if cfg.model_type == "deepseek_v32":
        _check_indexer(graph, cfg, idx, root, local, shapes, origins, op, paths)
        if (op.id, 3) not in paths.links:
          raise ValueError(f"representative {idx}: missing indexer mask edge")
      else:
        kinds = {framework_layer_type(layers[i], i) for i in group.original_layer_indices}
        window = (
          (getattr(cfg, "sliding_window", None) or 0) if "sliding_attention" in kinds else None
        )
        if len(kinds) != 1 or None in kinds or not paths.causal_mask(graph, op, window):
          raise ValueError(f"representative {idx}: wrong SDPA mask")
      for port, role in enumerate(("query", "key", "value")):
        prefix = "kv_" if mla and port else role[0] + "_"
        if cfg.model_type == "phi3":
          prefix = "qkv_proj."
        elif falcon:
          prefix = "query_key_value."
        expected = {root + k for k in shapes if k.startswith(prefix)}
        if decode and port:
          expected.add(f"past_{'kv_latent' if mla else role}_{idx}")
        shape = op.inputs[port].shape
        if (
          len(shape) != 4
          or shape[1] != n
          or shape[-1] != (v if port == 2 else width)
          or sources[port] != expected
        ):
          raise ValueError(f"representative {idx}: wrong {role} axes or sources")
      if (
        decode
        and not mla
        and not paths.retained_kv(graph, op, idx, cfg.num_key_value_heads, window)
      ):
        raise ValueError(f"representative {idx}: wrong retained KV update")
    if found != 1:
      raise ValueError(f"representative {idx}: expected one SDPA")

  # After a GraphIR round trip the boundary and placeholder are independent objects.
  # A broadcastable mask or position row can silently change the other examples.
  batch = graph.trace.batch_size
  decode = graph.trace.mode == "decode"
  length = 1 if decode else graph.trace.seq_len
  span = graph.trace.cache_len + 1 if decode else length
  ports = [
    TensorSpec(name="input_ids", shape=[batch, length], dtype="int64"),
    TensorSpec(name="attention_mask", shape=[batch, span], dtype="int64"),
  ]
  if decode:
    ports.append(TensorSpec(name="position_ids", shape=[batch, 1], dtype="int64"))
  if graph.inputs[: len(ports)] != ports or any(
    not t.name.startswith("past_") for t in graph.inputs[len(ports) :]
  ):
    raise ValueError("wrong attention input order, shape or dtype")
  try:
    for spec in ports:
      if paths.slot("input", spec.name).outputs != [spec]:
        raise ValueError(f"wrong attention input placeholder: {spec.name}")
    table = {
      "falcon": "transformer.word_embeddings.weight",
      "nemotron_h": "model.embeddings.weight",
    }.get(cfg.model_type, "model.embed_tokens.weight")
    lookup = paths.tables[table]
    if (
      paths.source(lookup, 1) is not paths.slot("input", "input_ids")
      or lookup.id not in paths.logits_path
    ):
      raise ValueError("wrong attention input embedding source")
  except KeyError as exc:
    raise ValueError(f"missing attention input: {exc}") from exc


def _qwen4_ngram(paths: _Paths, cfg, prefix, mix, size):
  """Undo one hash chain, checking the shift and multiplier at each position."""
  unary, source = paths.unary, paths.source
  history = None
  for pos in reversed(range(size)):
    term = mix
    if pos:
      if mix.op != "aten.bitwise_xor.Tensor":
        raise ValueError("PLE hash mixture")
      mix, term = paths.parents(mix)
    shifted, coefficient = paths.parents(term)
    if (
      term.op != "aten.mul.Tensor"
      or coefficient.op != "aten.select.int"
      or coefficient.attrs != {"arg_1": "0", "arg_2": str(pos)}
      or paths.weights[coefficient.inputs[0].weight_id or ""].fqn != prefix + "layer_multipliers"
    ):
      raise ValueError("PLE hash multiplier")
    if pos:
      allowed, gather, padding = paths.parents(shifted)
      tokens, indices = paths.parents(gather)
      row = unary(indices, "expand.default", [paths.trace.batch_size, -1])
      shift = unary(unary(row, "unsqueeze.default", 0), "clamp_min.default", 0)
      if (
        shifted.op != "aten.where.self"
        or gather.op != "aten.gather.default"
        or gather.attrs != {"arg_1": "1"}
        or padding.attrs.get("arg_2") != str(cfg.eos_token_id)
        or allowed.op != "aten.__and__.Tensor"
        or source(allowed).attrs != {"arg_1": str(pos)}
        or shift.op != "aten.sub.Tensor"
        or shift.attrs != {"arg_1": str(pos)}
      ):
        raise ValueError("PLE token shift")
    else:
      tokens = shifted
    if history is not None and tokens is not history:
      raise ValueError("PLE mixed token histories")
    history = tokens
  return history


def _qwen4_ple(paths: _Paths, graph, cfg, i, residual, incoming):
  """Both PLE branches must use the current lookup and the same residual stream."""
  source, unary = paths.source, paths.unary
  prefix = f"model.layers.{i}.ple."
  batch, length = graph.trace.batch_size, graph.trace.seq_len
  decode = graph.trace.mode == "decode"
  context = cfg.ngram_size - 1
  delay = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size
  dtype = graph.model.dtype

  def history(slot, x, width):
    name = f"conv_{i}_{slot}"
    old = paths.slot("input", "past_" + name)
    new = paths.slot("output", "present_" + name)
    write = source(new)
    updated = unary(
      source(write, 1), "slice.Tensor", len(x.outputs[0].shape) - 1, -width, 2**63 - 1
    )
    if (
      old.outputs != [t for t in graph.inputs if t.name == old.label]
      or new.outputs != [t for t in graph.outputs if t.name == new.label]
      or write.op != "aten.copy_.default"
      or source(write) is not old
      or updated.op != "aten.cat.default"
      or updated.attrs != {"arg_1": "-1"}
      or paths.parents(updated) != [old, x]
    ):
      raise ValueError(name)
    return old, updated

  lookup = paths.tables[prefix + "ple_embedding.ngram_embedding.weight"]
  columns = unary(source(lookup, 1), "slice.Tensor", 1, -length, 2**63 - 1)
  tokens = paths.slot("input", "input_ids")
  ids = paths.unique(
    n
    for n in paths.nodes.values()
    if n.namespace.replace("/", ".") == prefix + "ple_embedding" and n.op == "aten.to.dtype"
  )
  current = unary(ids, "to.dtype", "int64")
  mask = None
  if decode:
    old, _ = history(2, ids, context)
    if current is not tokens:
      raise ValueError("PLE input IDs")
  else:
    mask = unary(source(current), "to.dtype", "bool")
    old = None
    if (
      current.op != "aten.where.ScalarOther"
      or current.attrs != {"arg_2": str(cfg.eos_token_id)}
      or source(current, 1) is not tokens
      or paths.slot("input", "attention_mask").id not in paths.ancestors(mask, set())
    ):
      raise ValueError("PLE padded input IDs")
  if (
    columns.op != "aten.cat.default"
    or columns.attrs != {"arg_1": "-1"}
    or len(columns.inputs) != context
    or lookup.outputs[0].shape
    != [
      batch,
      length,
      context * cfg.heads_per_ngram,
      cfg.ple_embed_dim // (context * cfg.heads_per_ngram),
    ]
  ):
    raise ValueError("PLE lookup")
  for j, block in enumerate(paths.parents(columns)):
    remainder, offset = paths.parents(block)
    mixed, sizes = paths.parents(remainder)
    if not paths.unit_add(block) or remainder.op != "aten.remainder.Tensor":
      raise ValueError("PLE n-gram hash")
    for view, name in ((sizes, "vocab_sizes"), (offset, "offsets")):
      part = unary(view, "view.default", [1, 1, -1])
      heads = cfg.heads_per_ngram
      if (
        part.op != "aten.slice.Tensor"
        or part.attrs != {"arg_1": "0", "arg_2": str(j * heads), "arg_3": str((j + 1) * heads)}
        or paths.weights[part.inputs[0].weight_id or ""].fqn
        != prefix + "ple_embedding.ngram_heads_" + name
      ):
        raise ValueError("PLE n-gram head ownership")
    mix = unary(mixed, "unsqueeze.default", -1)
    history_node = _qwen4_ngram(paths, cfg, prefix + "ple_embedding.", mix, j + 2)
    if (
      history_node is None
      or history_node.op != "aten.cat.default"
      or history_node.attrs != {"arg_1": "-1"}
    ):
      raise ValueError("PLE history order")
    prev, now = paths.parents(history_node)
    if (
      now is not ids
      or (decode and prev is not old)
      or (
        not decode
        and (
          prev.op != "aten.new_full.default"
          or prev.attrs.get("arg_2") != str(cfg.eos_token_id)
          or prev.outputs[0].shape != [batch, context]
        )
      )
    ):
      raise ValueError("PLE token history")

  key, value = (paths.by_weight[prefix + role + "_proj.weight"] for role in ("key", "value"))
  flattened = source(key)
  cast = unary(flattened, "flatten.using_ints", -2)
  if (
    cast.op != "aten.to.dtype_layout"
    or source(cast) is not lookup
    or source(value) is not flattened
  ):
    raise ValueError("PLE key and value")
  output = source(residual, 1)
  if output.op == "aten.to.dtype":
    output = unary(output, "to.dtype", dtype)
  if not paths.unit_add(output):
    raise ValueError("PLE addition")
  direct, short = paths.parents(output)
  cropped = unary(short, "transpose.int", 1, 2)
  if decode:
    cropped = unary(cropped, "slice.Tensor", 2, -length, 2**63 - 1)
  active = unary(cropped, "to.dtype", dtype)
  conv = unary(
    unary(active, "silu.default"), "slice.Tensor", 2, 0, length + (delay if decode else 0)
  )
  signal = unary(source(conv), "to.dtype", dtype)
  weight = unary(source(conv, 1), "unsqueeze.default", 1)
  if (
    conv.op != "aten.conv1d.default"
    or conv.attrs
    != {
      "arg_3": "[1]",
      "arg_4": str([delay]),
      "arg_5": str([cfg.ngram_size]),
      "arg_6": str(cfg.hidden_size * cfg.hc_count),
    }
    or weight is not paths.by_weight[prefix + "conv1d.weight"]
    or weight.op != "aten.squeeze.dim"
    or weight.attrs != {"arg_1": "1"}
  ):
    raise ValueError("PLE depthwise convolution")
  if decode:
    x = source(signal, 1)
    if history(1, x, delay)[1] is not signal:
      raise ValueError("PLE convolution history")
    signal = x
  normalized = unary(signal, "transpose.int", 1, 2)
  if not decode:

    def unmask(node):
      product = unary(node, "to.dtype", dtype)
      if (
        product.op != "aten.mul.Tensor"
        or unary(source(product, 1), "unsqueeze.default", 2) is not mask
      ):
        raise ValueError("PLE padding mask")
      return source(product)

    direct, normalized = unmask(direct), unmask(normalized)
  product = unary(direct, "flatten.using_ints", -2)
  gate, projected = paths.parents(product)
  signed = unary(gate, "sigmoid.default")
  root, sign = paths.parents(signed)
  magnitude = unary(unary(root, "sqrt.default"), "clamp_min.default", 1e-6)
  scale = unary(sign, "sign.default")
  total = unary(scale, "div.Tensor", math.sqrt(cfg.hidden_size))
  dot = unary(total, "sum.dim_IntList", [-1], True)
  if (
    product.op != "aten.mul.Tensor"
    or signed.op != "aten.mul.Tensor"
    or dot.op != "aten.mul.Tensor"
    or unary(magnitude, "abs.default") is not scale
    or unary(projected, "unsqueeze.default", -2) is not value
  ):
    raise ValueError("PLE signed gate")
  for role, norm, origin in (
    ("key", source(dot), key),
    ("query", source(dot, 1), incoming),
    ("conv", normalized, product),
  ):
    data = source(norm) if norm.op == "aten.type_as.default" else norm
    live = paths.ancestors(data, {key.id, incoming.id, product.id})
    if origin.id not in live or paths.by_weight[prefix + "norm_" + role + ".weight"].id not in live:
      raise ValueError("PLE " + role + " normalization")


def _qwen4_experts(paths: _Paths, cfg, prefix, mixed, result, local) -> int:
  source, unary = paths.source, paths.unary
  mlp = prefix + "mlp."
  shared = mlp + "shared_expert."
  gate = paths.by_weight[mlp + "shared_expert_gate.weight"]
  tokens = source(gate)
  shape = [paths.trace.batch_size, paths.trace.seq_len, cfg.hidden_size]
  merge = unary(result, "reshape.default", shape)
  routed, gated = paths.parents(merge)
  total = unary(unary(routed, "to.dtype", paths.model.dtype), "to.dtype", paths.model.dtype)
  if (
    not paths.unit_add(merge)
    or gated.op != "aten.mul.Tensor"
    or unary(source(gated), "sigmoid.default") is not gate
    or source(gated, 1) is not paths.by_weight[shared + "down_proj.weight"]
    or not paths.swiglu(shared, dense=True)
    or unary(tokens, "view.default", [-1, cfg.hidden_size]) is not mixed
    or any(
      source(paths.by_weight[shared + role + "_proj.weight"]) is not tokens
      for role in ("gate", "up")
    )
    or unary(source(paths.by_weight[mlp + "gate.weight"]), "reshape.default", [-1, cfg.hidden_size])
    is not tokens
    or total.op != "aten.sum.dim_IntList"
    or not paths.routing(mlp, total, cfg)
  ):
    raise ValueError("expert routing or shared gate")
  # Count only the two packed products and the three shared projections.
  rows = shape[0] * shape[1]
  routed_macs = rows * cfg.num_experts_per_tok * cfg.hidden_size * cfg.moe_intermediate_size
  shared_macs = rows * cfg.hidden_size * cfg.shared_expert_intermediate_size
  products = [
    n for n in local if n.op == "aten.bmm.default" and n.namespace.endswith("/mlp/experts")
  ]
  if (
    len(products) != 2
    or any(n.flops != 2 * routed_macs * factor for n, factor in zip(products, (2, 1)))
    or any(
      paths.by_weight[shared + role + "_proj.weight"].flops != 2 * shared_macs
      for role in ("gate", "up", "down")
    )
  ):
    raise ValueError("expert projection work")
  return 3 * (routed_macs + shared_macs)


def _qwen4_injection(paths: _Paths, cfg, prefix, residual):
  """Follow both the mixed inputs and the injection weights back to the same streams."""
  source, unary = paths.source, paths.unary
  incoming, update = paths.parents(residual)
  product = unary(update, "flatten.using_ints", -2)
  branch, weights = paths.parents(product)
  result = unary(branch, "unsqueeze.default", -2)
  scaled = unary(weights, "unsqueeze.default", -1)
  sigmoid = unary(scaled, "mul.Tensor", 2)
  projection = unary(unary(sigmoid, "sigmoid.default"), "div.Tensor", cfg.hc_count)
  normalized = source(projection)
  down, up = (
    paths.by_weight[prefix + "input_mix_weight_" + role + ".weight"] for role in ("down", "up")
  )
  mean = paths.unique(
    n
    for n in paths.nodes.values()
    if n.namespace.replace("/", ".") == prefix.rstrip(".") and n.op == "aten.mean.dim"
  )
  mixture = unary(mean, "mean.dim", [-2])
  gate, states = paths.parents(mixture)
  dims = [cfg.hc_count, cfg.hidden_size]
  data = source(normalized) if normalized.op == "aten.type_as.default" else normalized
  origins = paths.ancestors(data, {incoming.id})
  if (
    not paths.unit_add(residual)
    or product.op != "aten.mul.Tensor"
    or residual.id not in paths.logits_path
    or projection is not paths.by_weight[prefix + "block_inject_weight.weight"]
    or mixture.op != "aten.mul.Tensor"
    or unary(states, "unflatten.int", -1, dims) is not normalized
    or unary(unary(gate, "unflatten.int", -1, dims), "sigmoid.default") is not up
    or unary(unary(source(up), "silu.default"), "div.Tensor", cfg.hc_count) is not down
    or source(down) is not normalized
    or incoming.id not in origins
    or paths.by_weight[prefix + "hc_norm.weight"].id not in origins
  ):
    raise ValueError(prefix + "stream ownership")
  return mean, result


def qwen4_hybrid_paths(model, graph: GraphIR) -> dict[str, int]:
  """Check the Qwen4 text selector, lexical injection and expert projections on one trace."""
  cfg = model.config
  if cfg.model_type != "qwen4_moe_text" or type(model).__name__ != "Qwen4MoeForCausalLM":
    raise ValueError("expected the original Qwen4 text model")
  stage = "layer inventory"
  try:
    layout = layer_structure(model, graph)
    _qwen4_expert_inventory(model.model, cfg, layout["layers"])
    owners = []
    for index, block in enumerate(model.model.layers):
      stage = f"layer {index}"
      indexed = cfg.layer_types[index] == "indexed_attention"
      attn = block.self_attn if indexed else block.linear_attn
      if indexed:
        # 5.26 selects groups inline. Newer builds use a selector module.
        indexer = attn.indexer
        selector = getattr(indexer, "selector", indexer)
        if (
          indexer.layer_idx != index
          or indexer.compress_ratio != cfg.indexer_compress_ratio
          or selector.compress_ratio != cfg.indexer_compress_ratio
          or selector.token_budget != cfg.indexer_budget
          or selector.index_head_dim != cfg.indexer_head_dim
          or indexer.index_n_heads != cfg.indexer_n_heads
          or indexer.index_kv_heads != cfg.indexer_kv_heads
        ):
          raise ValueError("indexer settings")
      if block.ple is not None:
        owners.append(index + 1)
        if block.ple.layer_idx != index or block.ple.ple_embedding.layer_idx != index:
          raise ValueError("PLE owner")
      if (
        block.layer_type != cfg.layer_types[index]
        or attn.layer_idx != index
        or block.mlp.gate.top_k != cfg.num_experts_per_tok
        or block.mlp.gate.norm_topk_prob != cfg.norm_topk_prob
      ):
        raise ValueError("attention or router settings")
    if owners != cfg.ple_layer_ids:
      raise ValueError("PLE schedule")
    stage = "grouped attention"
    paths = _Paths(graph)
    if paths.broken or len(paths.nodes) != len(graph.nodes):
      raise ValueError("incomplete operator edges")
    count = indexed_attention.check_grouped_attention(graph, cfg.to_dict())
    state = paths.unique(
      n for n in graph.nodes if n.namespace == "model" and n.op == "aten.repeat.default"
    )
    if (
      paths.unary(state, "repeat.default", [1, 1, cfg.hc_count])
      is not paths.tables["model.embed_tokens.weight"]
    ):
      raise ValueError("initial streams")
    work = 0
    for mapping in sorted(graph.layer_folding.mappings, key=lambda m: m.traced_layer_idx):
      i = mapping.traced_layer_idx
      stage = f"representative {i}"
      scope = f"model/layers.{i}"
      prefix = scope.replace("/", ".") + "."
      local = [
        n for n in graph.nodes if n.namespace == scope or n.namespace.startswith(scope + "/")
      ]
      if any(n.repeat_count != mapping.repeat_count for n in local):
        raise ValueError("repetition")
      joins = [n for n in local if n.namespace == scope and paths.unit_add(n)]
      if mapping.original_layer_indices[0] + 1 in owners:
        lexical = joins.pop(0)
        if paths.source(lexical) is not state:
          raise ValueError("PLE residual")
        _qwen4_ple(paths, graph, cfg, i, lexical, state)
        state = lexical
      attention, mlp = joins
      if paths.source(attention) is not state or paths.source(mlp) is not attention:
        raise ValueError("residual chain")
      mixed, output = _qwen4_injection(paths, cfg, prefix + "attn_hyper_connection.", attention)
      if cfg.layer_types[mapping.original_layer_indices[0]] == "indexed_attention":
        key = prefix + "self_attn."
        (sdpa,) = [n for n in local if n.op == "aten.scaled_dot_product_attention.default"]
        qk = paths.by_weight[key + "indexer.index_qk_proj.weight"]
        (split,) = [
          n for n in local if n.op == "aten.split_with_sizes.default" and paths.parents(n) == [qk]
        ]
        width = cfg.indexer_head_dim
        if split.attrs != {"arg_1": str([cfg.indexer_n_heads * width, width]), "arg_2": "-1"}:
          raise ValueError("indexer query/key split")
        (score,) = [
          n
          for n in local
          if "/indexer" in n.namespace and n.op in ("aten.matmul.default", "aten.einsum.default")
        ]
        if (
          output is not paths.by_weight[key + "o_proj.weight"]
          or sdpa.id not in paths.ancestors(output, {mixed.id})
          or any(
            paths.source(paths.by_weight[key + name + ".weight"]) is not mixed
            for name in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
          )
          or [paths.ports(n, split) for n in paths.parents(score)] != [{0}, {1}]
        ):
          raise ValueError("indexed attention inputs")
      elif output is not paths.by_weight[
        prefix + "linear_attn.out_proj.weight"
      ] or mixed.id not in paths.ancestors(output, {mixed.id}):
        raise ValueError("linear attention inputs")
      mixed, result = _qwen4_injection(paths, cfg, prefix + "mlp_hyper_connection.", mlp)
      work += mapping.repeat_count * _qwen4_experts(paths, cfg, prefix, mixed, result, local)
      state = mlp
    return {
      "indexed_layers": count,
      "ple_layers": len(owners),
      "expert_layers": layout["layers"],
      "expert_projection_macs": work,
    }
  except (ValueError, AttributeError, KeyError, IndexError, TypeError) as exc:
    raise ValueError(f"Qwen4 {stage}: {exc}") from exc


def qwen3_moe_inventory(model) -> dict[str, list]:
  """Reverse the official stacked expert layout for a full-depth Qwen3 MoE meta model."""
  from transformers import Qwen3MoeForCausalLM

  if type(model) is not Qwen3MoeForCausalLM:
    raise ValueError("expected Qwen3MoeForCausalLM")
  cfg = model.config
  if len(model.model.layers) != cfg.num_hidden_layers:
    raise ValueError("expected full Qwen3 MoE depth")
  return _unpack_experts(
    model, cfg.num_experts, cfg.moe_intermediate_size, ("gate_proj", "up_proj", "down_proj")
  )


def qwen3_moe_layout(graph: GraphIR, config: dict, tensors: dict) -> dict:
  """Compare all-routed Qwen3 graph banks to parsed headers. Callers bind source pins."""
  if (
    graph.model.model_type != "qwen3_moe"
    or type(config.get("decoder_sparse_step")) is not int
    or config.get("decoder_sparse_step") != 1
    or config.get("mlp_only_layers") != []
  ):
    raise ValueError("expected all-routed Qwen3MoeForCausalLM")
  return _expert_layout(graph, config, tensors, "Qwen3MoeForCausalLM", "num_experts", 0)


def deepseek_v2_layout(graph: GraphIR, config: dict, tensors: dict) -> dict:
  """Check DeepSeek V2 banks after the initial dense layers, with one MoE per layer."""
  dense = config.get("first_k_dense_replace")
  if (
    graph.model.model_type != "deepseek_v2"
    or type(dense) is not int
    or not 0 <= dense < graph.layer_folding.original_num_layers
    or type(config.get("moe_layer_freq")) is not int
    or config.get("moe_layer_freq") != 1
  ):
    raise ValueError("expected DeepseekV2ForCausalLM with a routed suffix")
  return _expert_layout(graph, config, tensors, "DeepseekV2ForCausalLM", "n_routed_experts", dense)


def _dots1_projections(graph: GraphIR, config: dict, tensors: dict, layout: dict) -> None:
  """Check the dense prefix and the projections outside the packed banks."""
  n, h = config["n_routed_experts"], config["hidden_size"]
  top = config.get("num_experts_per_tok")
  if type(top) is not int or not 0 < top <= n or top != graph.model.num_experts_per_tok:
    raise ValueError("Dots1 top-k disagrees with graph")
  shared = config.get("n_shared_experts")
  dense_width = config.get("intermediate_size")
  if type(shared) is not int or shared <= 0 or type(dense_width) is not int or dense_width <= 0:
    raise ValueError("invalid Dots1 FFN dimensions")
  shared_width = shared * config["moe_intermediate_size"]
  dense = config["first_k_dense_replace"]
  counts = graph.summary.param_breakdown
  if (
    counts is None
    or counts.router != n * h * layout["layers"]
    or counts.moe_shared != 3 * shared_width * h * layout["layers"]
    or counts.dense_ffn != 3 * dense_width * h * dense
  ):
    raise ValueError("wrong Dots1 router or FFN totals")
  dtype = layout["storage_dtype"]
  remaining = {
    k for k in tensors if ".mlp." in k and ".experts." not in k and k.endswith(".weight")
  }

  def require(key: str, shape: list[int]) -> None:
    t = tensors.get(key)
    if t is None or (t.shape, t.dtype, t.nbytes) != (shape, dtype, tensor_bytes(shape, dtype)):
      raise ValueError(f"missing or incompatible projection {key}")
    remaining.remove(key)

  for i in range(config["num_hidden_layers"]):
    prefix = f"model.layers.{i}.mlp."
    width = dense_width
    if i >= dense:
      require(prefix + "gate.weight", [n, h])
      prefix += "shared_experts."
      width = shared_width
    require(prefix + "gate_proj.weight", [width, h])
    require(prefix + "up_proj.weight", [width, h])
    require(prefix + "down_proj.weight", [h, width])
  if remaining:
    raise ValueError(f"unexpected Dots1 projection {min(remaining)}")


def _qwen3_next_layout(graph: GraphIR, cfg: dict, tensors: dict) -> dict:
  """Bind the hybrid decoder and independent predictor to disjoint storage."""
  decoder = {}
  predictor = {}
  for name, t in tensors.items():
    if name.startswith("mtp."):
      if t.nbytes != tensor_bytes(t.shape, t.dtype):
        raise ValueError(f"invalid MTP byte span {name}")
      predictor[name] = (t.shape, t.dtype)
    else:
      decoder[name] = t
  layout = _expert_layout(graph, cfg, decoder, "Qwen3NextForCausalLM", "num_experts", 0)
  _, schedule = _declared_schedule(cfg)
  if (
    not schedule
    or schedule != graph.model.layer_types
    or len(schedule) != layout["layers"]
    or set(schedule) - {"linear_attention", "full_attention"}
    or any(
      group.archetype != schedule[i] + "|moe"
      for group in graph.layer_folding.mappings
      for i in group.original_layer_indices
    )
    or type(cfg.get("decoder_sparse_step")) is not int
    or cfg["decoder_sparse_step"] != 1
    or cfg.get("mlp_only_layers") != []
  ):
    raise ValueError("wrong Qwen3 Next expert schedule")
  for field in ("num_attention_heads", "num_key_value_heads", "head_dim"):
    if type(cfg.get(field)) is not int or cfg[field] != getattr(graph.model, field):
      raise ValueError(f"Qwen3 Next {field} disagrees with graph")
  n, h = cfg["num_experts"], cfg["hidden_size"]
  top = cfg.get("num_experts_per_tok")
  shared = cfg.get("shared_expert_intermediate_size", 0)
  if type(top) is not int or not 0 < top <= n or top != graph.model.num_experts_per_tok:
    raise ValueError("Qwen3 Next top-k disagrees with graph")
  if type(shared) is not int or shared <= 0:
    raise ValueError("invalid Qwen3 Next shared expert width")
  dtype = layout["storage_dtype"]
  shapes = {
    "gate": [n, h],
    "shared_expert_gate": [1, h],
    "shared_expert.gate_proj": [shared, h],
    "shared_expert.up_proj": [shared, h],
    "shared_expert.down_proj": [h, shared],
  }
  remaining = {k for k in decoder if ".mlp." in k and ".experts." not in k}
  for i in range(layout["layers"]):
    for part, shape in shapes.items():
      name = f"model.layers.{i}.mlp.{part}.weight"
      t = decoder.get(name)
      if t is None or (t.shape, t.dtype, t.nbytes) != (shape, dtype, tensor_bytes(shape, dtype)):
        raise ValueError(f"missing or incompatible projection {name}")
      remaining.remove(name)
  if remaining:
    raise ValueError(f"unexpected Qwen3 Next projection {min(remaining)}")
  mtp = _qwen3_next_mtp(cfg, predictor)
  if mtp:
    layout["mtp"] = mtp
  return layout


def stacked_expert_layout(graph: GraphIR, config: dict, tensors: dict) -> dict:
  """Check the original matrices behind the supported Transformers expert banks."""
  family = graph.model.model_type
  if family == "qwen3_moe":
    return qwen3_moe_layout(graph, config, tensors)
  if family == "qwen3_next":
    return _qwen3_next_layout(graph, config, tensors)
  if family == "deepseek_v2":
    return deepseek_v2_layout(graph, config, tensors)
  if family in deepseek_fp8.TASKS:
    if config.get("model_type") != family:
      raise ValueError("wrong DeepSeek FP8 model family")
    storage = deepseek_fp8.verify_storage(config, tensors)
    prefix = f"model.layers.{config['num_hidden_layers']}."
    decoder = {
      k: v for k, v in tensors.items() if not k.startswith(prefix) and not k.endswith("_scale_inv")
    }
    layout = _expert_layout(
      graph,
      config,
      decoder,
      deepseek_fp8.TASKS[family],
      deepseek_fp8.expert_count_key(config),
      config["first_k_dense_replace"],
    )
    return {**layout, **storage}
  if family == "qwen2_moe":
    # Earlier Qwen releases omit the empty list of dense exceptions.
    step = config.get("decoder_sparse_step")
    if type(step) is not int or step != 1 or config.get("mlp_only_layers", []) != []:
      raise ValueError("expected all-routed Qwen2MoeForCausalLM")
    return _expert_layout(graph, config, tensors, "Qwen2MoeForCausalLM", "num_experts", 0)
  if family == "olmoe":
    return _expert_layout(graph, config, tensors, "OlmoeForCausalLM", "num_experts", 0)
  if family == "mixtral":
    return _expert_layout(graph, config, tensors, "MixtralForCausalLM", "num_local_experts", 0)
  if family == "dots1":
    dense = config.get("first_k_dense_replace")
    if (
      type(dense) is not int
      or not 0 <= dense < graph.layer_folding.original_num_layers
      or type(config.get("moe_layer_freq")) is not int
      or config["moe_layer_freq"] != 1
    ):
      raise ValueError("expected a Dots1 routed suffix")
    layout = _expert_layout(graph, config, tensors, "Dots1ForCausalLM", "n_routed_experts", dense)
    _dots1_projections(graph, config, tensors, layout)
    n = config["n_routed_experts"]
    dtype = layout["storage_dtype"]
    suffix = "mlp.gate.e_score_correction_bias"
  elif family == "lfm2_moe":
    dense = config.get("num_dense_layers")
    if (
      type(dense) is not int
      or not 0 <= dense < graph.layer_folding.original_num_layers
      or config.get("use_expert_bias") is not True
    ):
      raise ValueError("expected an LFM2 routed suffix with expert_bias")
    layout = _expert_layout(graph, config, tensors, "Lfm2MoeForCausalLM", "num_experts", dense)
    n = config["num_experts"]
    dtype = "float32"
    suffix = "feed_forward.expert_bias"
  else:
    raise ValueError(f"unsupported expert layout for {family}")

  # Both routers keep FP32 correction buffers in memory. Their release dtypes differ.
  elements = n * layout["layers"]
  stats = graph.summary.buffers
  if stats is None or (stats.persistent_elements, stats.persistent_bytes) != (
    elements,
    4 * elements,
  ):
    raise ValueError(f"wrong {family} persistent buffer totals")
  leaf = suffix.split(".")[-1]
  biases = [w for w in graph.weights if w.fqn.endswith("." + leaf)]
  expected = {
    f"model.layers.{g.traced_layer_idx}.{suffix}"
    for g in graph.layer_folding.mappings
    if g.archetype.endswith("|moe")
  }
  if len(biases) != len(expected) or {w.fqn for w in biases} != expected:
    raise ValueError(f"wrong {family} {leaf} representatives")
  for w in biases:
    if (w.kind, w.shape, w.dtype, w.numel, w.bytes) != ("buffer", [n], "float32", n, 4 * n):
      raise ValueError(f"invalid buffer {w.fqn}")
  stored = {k for k in tensors if k.endswith("." + leaf)}
  span = tensor_bytes([n], dtype)
  for i in range(dense, config["num_hidden_layers"]):
    key = f"model.layers.{i}.{suffix}"
    t = tensors.get(key)
    if t is None or (t.shape, t.dtype, t.nbytes) != ([n], dtype, span):
      raise ValueError(f"missing or incompatible buffer {key}")
    stored.remove(key)
  if stored:
    raise ValueError(f"unexpected {leaf} {min(stored)}")
  return dict(layout, buffers=layout["layers"], buffer_bytes=span * layout["layers"])


def _expert_layout(
  graph: GraphIR, config: dict, tensors: dict, task: str, count_key: str, dense: int
) -> dict:
  from llm_dag_tracer.schema import tensor_numel

  model, folding = graph.model, graph.layer_folding
  check_config_scalars(config)
  if (
    config.get("model_type") != model.model_type
    or config.get("architectures") != [task]
    or model.architectures != [task]
    or model.resolved_class != task
    or model.component != "text"
  ):
    raise ValueError(f"expected {task}")
  fp8 = model.model_type in deepseek_fp8.TASKS
  if fp8:
    from llm_dag_tracer.repo_probe import parse_quantization_dict

    expected = parse_quantization_dict(config["quantization_config"])
    if (
      model.quantization is None
      or expected is None
      or not _same_value(expected.model_dump(), model.quantization.model_dump(), "")
    ):
      raise ValueError("DeepSeek quantization disagrees with graph")
    if model.num_experts_per_tok != config["num_experts_per_tok"]:
      raise ValueError("DeepSeek top-k disagrees with graph")
  elif model.quantization is not None or config.get("quantization_config") is not None:
    raise ValueError(f"expected unquantized {task}")

  width_key = (
    "intermediate_size" if model.model_type in ("olmoe", "mixtral") else "moe_intermediate_size"
  )
  dims = [config.get(k, 0) for k in ("num_hidden_layers", count_key, "hidden_size", width_key)]
  if any(type(x) is not int or x <= 0 for x in dims):
    raise ValueError("invalid expert dimensions")
  depth, n, h, width = dims
  if (model.num_hidden_layers, model.num_experts, model.hidden_size) != (depth, n, h):
    raise ValueError("graph and config disagree on expert dimensions")
  storage = config.get("dtype", config.get("torch_dtype"))
  floats = ("float16", "bfloat16", "float32")
  if (
    model.dtype not in floats
    or storage not in floats
    or config.get("torch_dtype", storage) != storage
  ):
    raise ValueError("unsupported or ambiguous expert dtype")

  groups = folding.mappings
  routed = "|sparse" if model.model_type == "deepseek_v32" else "|moe"
  origins = sorted(i for group in groups for i in group.original_layer_indices)
  if (
    folding.original_num_layers != depth
    or len(origins) != depth
    or any(i != index for i, index in enumerate(origins))
    or len(groups) != folding.traced_num_layers
    or sorted(g.traced_layer_idx for g in groups) != list(range(len(groups)))
    or any(
      not g.original_layer_indices
      or g.repeat_count != len(g.original_layer_indices)
      or any(
        not g.archetype.endswith("|dense" if i < dense else routed)
        for i in g.original_layer_indices
      )
      or (not folding.folded and g.original_layer_indices != [g.traced_layer_idx])
      for g in groups
    )
  ):
    raise ValueError(f"invalid {task} expert layer partition")

  if fp8:
    storage = "float8_e4m3fn"
  groups = [g for g in groups if g.archetype.endswith(routed)]
  banks = [w for w in graph.weights if ".experts." in w.fqn]
  by_name = {w.fqn: w for w in banks}
  if len(banks) != len(by_name) or len(banks) != 2 * len(groups):
    raise ValueError("expected two unique expert banks per representative")
  remaining = {k for k in tensors if ".experts." in k}
  matrices = len(remaining)
  elements = size = 0
  module = "feed_forward" if model.model_type == "lfm2_moe" else "mlp"
  stored_module = "block_sparse_moe" if model.model_type == "mixtral" else module
  if model.model_type in ("lfm2_moe", "mixtral"):
    gate_up, down = ("w1", "w3"), "w2"
  else:
    gate_up, down = ("gate_proj", "up_proj"), "down_proj"
  for group in groups:
    stem = f"model.layers.{group.traced_layer_idx}.{module}.experts"
    for bank, parts, shape in (
      ("gate_up_proj", gate_up, [width, h]),
      ("down_proj", (down,), [h, width]),
    ):
      name = f"{stem}.{bank}"
      weight = by_name.get(name)
      # Stack along the expert axis, then concatenate gate and up on axis one.
      packed = [n, len(parts) * shape[0], shape[1]]
      if (
        weight is None
        or weight.kind != "param"
        or weight.tied_aliases
        or weight.shape != packed
        or weight.dtype != model.dtype
        or weight.numel != tensor_numel(packed)
        or weight.bytes != tensor_bytes(packed, model.dtype)
      ):
        raise ValueError(f"invalid expert bank {name}")
      span = tensor_bytes(shape, storage)
      for layer in group.original_layer_indices:
        elements += weight.numel
        for expert in range(n):
          for part in parts:
            key = f"model.layers.{layer}.{stored_module}.experts.{expert}.{part}.weight"
            t = tensors.get(key)
            if t is None or t.shape != shape or t.dtype != storage or t.nbytes != span:
              raise ValueError(f"missing or incompatible matrix {key}")
            remaining.remove(key)
            size += t.nbytes
  if remaining:
    raise ValueError(f"unexpected expert tensor {min(remaining)}")
  counts = graph.summary.param_breakdown
  if counts is None or counts.moe_routed != elements:
    raise ValueError("routed parameter total disagrees with expert banks")
  return {
    "layers": depth - dense,
    "banks": 2 * (depth - dense),
    "matrices": matrices,
    "elements": elements,
    "storage_bytes": size,
    "storage_dtype": storage,
  }


def phimoe_inventory(model) -> dict[str, list]:
  """Map a full built-in meta model to Microsoft's storage names, preserving task identity."""
  from torch import nn
  from transformers import PhimoeConfig, PhimoeForCausalLM
  from transformers.activations import SiLUActivation
  from transformers.models.phimoe.modeling_phimoe import (
    PhimoeAttention,
    PhimoeDecoderLayer,
    PhimoeExperts,
    PhimoeModel,
    PhimoeRotaryEmbedding,
    PhimoeSparseMoeBlock,
    PhimoeTopKRouter,
  )

  if type(model) is not PhimoeForCausalLM:
    raise ValueError("expected PhimoeForCausalLM")
  cfg = model.config
  declared = "PhiMoEForCausalLM"
  if (
    type(cfg) is not PhimoeConfig
    or type(model.model) is not PhimoeModel
    or model.model.config is not cfg
  ):
    raise ValueError("expected the built-in Phi MoE decoder and task to share one config")
  if cfg.model_type != "phimoe" or cfg.architectures != [declared]:
    raise ValueError(f"expected phimoe declaration {declared}")
  mapping = getattr(cfg, "auto_map", None)
  if (
    not isinstance(mapping, dict)
    or mapping.get("AutoModelForCausalLM") != f"modeling_phimoe.{declared}"
  ):
    raise ValueError(f"expected {declared} in auto_map")
  if mapping.get("AutoConfig") != "configuration_phimoe.PhiMoEConfig":
    raise ValueError("expected auto_map.AutoConfig to select configuration_phimoe.PhiMoEConfig")
  phimoe_longrope_limit(cfg)
  rotary = model.model.rotary_emb
  if (
    type(rotary) is not PhimoeRotaryEmbedding
    or rotary.config is not cfg
    or rotary.rope_type != "longrope"
  ):
    raise ValueError("expected Phi MoE LongRoPE to use the generation config")
  if len(model.model.layers) != cfg.num_hidden_layers:
    raise ValueError("expected full Phi MoE depth")
  if cfg.hidden_act != "silu":
    raise ValueError("expected Phi MoE SiLU experts")
  if model.num_experts != cfg.num_local_experts or not (
    model.num_experts_per_tok == cfg.num_experts_per_tok == 2
  ):
    raise ValueError("Phi MoE task requires top-2 routing over the configured experts")
  h, heads, kv = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
  if any(type(x) is not int or x <= 0 for x in (h, heads, kv)) or heads % kv or h % heads:
    raise ValueError("invalid Phi MoE cache head grouping")
  embed, head = model.model.embed_tokens, model.lm_head
  vocab = cfg.vocab_size
  if (
    type(embed) is not nn.Embedding
    or type(head) is not nn.Linear
    or model.vocab_size != vocab
    or model.model.vocab_size != vocab
    or head.out_features != vocab
    or embed.num_embeddings != vocab
    or head.in_features != h
    or embed.embedding_dim != h
    or not isinstance(head.weight, nn.Parameter)
    or not isinstance(embed.weight, nn.Parameter)
    or head.weight.shape != (vocab, h)
    or embed.weight.shape != (vocab, h)
    or cfg.tie_word_embeddings is not False
    or head.weight.untyped_storage() == embed.weight.untyped_storage()
    or cfg.lm_head_bias is not True
    or head.bias is None
    or head.bias.shape != (vocab,)
  ):
    raise ValueError("expected the released Phi MoE vocabulary and untied biased LM head")

  def check_norm(norm, name):
    # The release uses affine LayerNorm despite the config field's name.
    if (
      type(norm) is not nn.LayerNorm
      or norm.normalized_shape != (h,)
      or norm.eps != cfg.rms_norm_eps
      or not norm.elementwise_affine
      or norm.weight is None
      or norm.weight.shape != (h,)
      or norm.bias is None
      or norm.bias.shape != (h,)
    ):
      raise ValueError(f"{name} must match the released affine LayerNorm")

  check_norm(model.model.norm, "model.norm")
  dim = h // heads
  # The cache stores K/V before query-group expansion. Compare all four affine maps.
  shapes: dict[str, tuple[int, ...]] = {
    "q_proj.weight": (h, h),
    "k_proj.weight": (kv * dim, h),
    "v_proj.weight": (kv * dim, h),
    "o_proj.weight": (h, h),
  }
  if cfg.attention_bias:
    shapes.update({name.replace("weight", "bias"): (size[0],) for name, size in shapes.items()})
  for i, layer in enumerate(model.model.layers):
    if type(layer) is not PhimoeDecoderLayer:
      raise ValueError(f"model.layers.{i} must be a PhimoeDecoderLayer")
    for field in ("input_layernorm", "post_attention_layernorm"):
      check_norm(getattr(layer, field), f"model.layers.{i}.{field}")
    mlp = layer.mlp
    if (
      type(mlp) is not PhimoeSparseMoeBlock
      or mlp.training
      or mlp.top_k != cfg.num_experts_per_tok
      or mlp.num_experts != cfg.num_local_experts
      or mlp.hidden_dim != h
      or mlp.ffn_dim != cfg.intermediate_size
      or type(mlp.experts) is not PhimoeExperts
      or mlp.experts.hidden_dim != h
      or mlp.experts.intermediate_dim != cfg.intermediate_size
      or mlp.experts.num_experts != cfg.num_local_experts
      or type(mlp.experts.act_fn) is not SiLUActivation
    ):
      raise ValueError(f"model.layers.{i}.mlp requires the configured top-2 SiLU expert bank")
    router = mlp.router
    if (
      type(router) is not PhimoeTopKRouter
      or router.training
      or router.bias is not None
      or router.weight is None
      or router.weight.shape != (cfg.num_local_experts, cfg.hidden_size)
      or router.num_experts != cfg.num_local_experts
    ):
      raise ValueError(f"model.layers.{i}.mlp.router requires one inference score per expert")
    # Microsoft's inference code selects two experts even if a config says otherwise.
    if router.top_k != mlp.top_k:
      raise ValueError(f"model.layers.{i}.mlp.router requires top-2 routing")
    if router.router_jitter_noise != cfg.router_jitter_noise:
      raise ValueError(f"model.layers.{i}.mlp.router jitter differs from config")
    attn = layer.self_attn
    if (
      type(attn) is not PhimoeAttention
      or attn.layer_idx != i
      or not attn.is_causal
      or attn.head_dim != dim
      or attn.num_key_value_groups != heads // kv
      or attn.scaling != dim**-0.5
      or {key: tuple(p.shape) for key, p in attn.named_parameters()} != shapes
    ):
      raise ValueError(f"model.layers.{i}.self_attn cache owner or projection layout mismatch")
  tensors = _unpack_experts(model, cfg.num_local_experts, cfg.intermediate_size, ("w1", "w3", "w2"))
  return {
    key.replace(".mlp.", ".block_sparse_moe.").replace(".router.weight", ".gate.weight"): value
    for key, value in tensors.items()
  }


def _unpack_experts(
  model, n: int, width: int, projections: tuple[str, str, str]
) -> dict[str, list]:
  """Undo MergeModulelist(dim=0) and Concatenate(dim=1) from conversion_mapping."""
  h = model.config.hidden_size
  result = {}
  for key, p in model.named_parameters():
    if not p.is_meta:
      raise ValueError("expected meta parameters")
    dtype = str(p.dtype).removeprefix("torch.")
    if ".mlp.experts." not in key and ".feed_forward.experts." not in key:
      result[key] = [list(p.shape), dtype]
      continue
    prefix, kind = key.rsplit(".", 1)
    if kind == "gate_up_proj" and tuple(p.shape) == (n, 2 * width, h):
      names, shape = projections[:2], (width, h)
    elif kind == "down_proj" and tuple(p.shape) == (n, h, width):
      names, shape = projections[2:], (h, width)
    else:
      raise ValueError(f"unexpected expert bank {key} {tuple(p.shape)}")
    for i in range(n):
      for proj in names:
        result[f"{prefix}.{i}.{proj}.weight"] = [list(shape), dtype]
  return result


def _parent_inventory(
  model, towers: dict, doc: dict, *, head_component: str | None, projector: int = 0
) -> dict:
  """Count one full parent, then compare each independently traced component."""
  sizes = {id(p): p.numel() for p in model.parameters()}
  head = model.get_output_embeddings()
  # Marian can use a different target vocabulary. Base classes have no LM head.
  inputs = towers["decoder"].embed_tokens if "decoder" in towers else model.get_input_embeddings()
  groups = {key: {id(p) for p in module.parameters()} for key, module in towers.items()}
  head_ids = {id(p) for p in head.parameters()} if head is not None else set()
  extra_head = head_ids - set.union(*groups.values())
  # A language trace can end at hidden states or include the output projection.
  if head_component:
    groups[head_component].update(head_ids)
  covered = set.union(*groups.values())
  membership = Counter(i for group in groups.values() for i in group)
  shared = {i for i, count in membership.items() if count > 1}

  def total(ids: set) -> int:
    return sum(sizes[i] for i in ids)

  # M2M100 creates its non-persistent sinusoid in the trace's default dtype.
  # The two components can come from separate exports. Other buffers, such as
  # FP32 rotary frequencies, keep their official dtype.
  position_bytes = {}
  if getattr(getattr(model, "config", None), "model_type", None) == "m2m_100":
    for item in doc["components"]:
      if item["id"] not in towers:
        continue
      table = towers[item["id"]].embed_positions.weights
      dtypes = {trace.get("dtype") for trace in item.get("traces", [])}
      size = _CACHE_BYTES.get(dtypes.pop()) if len(dtypes) == 1 else None
      position_bytes[id(table)] = table.numel() * size if size else None

  def buffers(module) -> dict:
    persistent = {id(v) for v in module.state_dict(keep_vars=True).values()}
    values = {}
    for kind in ("persistent", "non_persistent"):
      selected = [v for v in module.buffers() if (id(v) in persistent) == (kind == "persistent")]
      values[kind + "_elements"] = sum(v.numel() for v in selected)
      lengths = [position_bytes.get(id(v), v.nbytes) for v in selected]
      values[kind + "_bytes"] = None if None in lengths else sum(lengths)
    return values

  counts = {key: total(ids) for key, ids in groups.items()}
  params = {c["id"]: c["parameters"] for c in doc["components"] if c.get("parameters")}
  observed = {key: p.get("unique") for key, p in params.items()}
  differences = {}
  complete = True
  buffer_complete = True

  def check(path, actual, expected) -> bool:
    if actual is None or expected is None:
      return False
    if type(actual) is not int:
      differences[path] = "invalid_count"
    elif actual != expected:
      differences[path] = actual - expected
    return True

  for key, module in towers.items():
    complete &= check(key + ".unique", observed.get(key), counts[key])
    measured = params.get(key, {}).get("buffers") or {}
    for name, expected in buffers(module).items():
      buffer_complete &= check(f"{key}.buffers.{name}", measured.get(name), expected)
  parent = sum(sizes.values())
  parent_only = total(sizes.keys() - covered)
  # Position tables can be parameters, non-persistent buffers or computed values.
  language = "decoder" if "decoder" in groups else "text"
  embedding = inputs.weight.numel()
  tied = inputs.weight is head.weight if head is not None else None
  measured_roles = params.get(language, {})
  breakdown = measured_roles.get("breakdown") or {}
  expected_roles = {"embedding": embedding, "output_head": 0}
  observed_tie = measured_roles.get("tie_word_embeddings")
  role_complete = True
  if language == "decoder":
    positions = getattr(towers[language], "embed_positions", None)
    if positions is not None:
      expected_roles["embedding"] += sum(p.numel() for p in positions.parameters())
  if head_component:
    expected_roles["output_head"] = total(extra_head)
    role_complete &= observed_tie is not None
    if observed_tie is not None and observed_tie is not tied:
      differences[f"{language}.tie_word_embeddings"] = "different_identity"
  elif observed_tie is not None:
    differences[f"{language}.tie_word_embeddings"] = "head_not_traced"
  for role, count in expected_roles.items():
    role_complete &= check(f"{language}.{role}", breakdown.get(role), count)
  role_error = any(
    f"{language}.{role}" in differences for role in (*expected_roles, "tie_word_embeddings")
  )
  if "decoder" in groups:
    measured = doc.get("parent_parameters") or {}
    expected_parent = dict(counts, unique=parent, parent_only=parent_only, shared=total(shared))
    if "text_encoder" in expected_parent:
      expected_parent["encoder"] = expected_parent.pop("text_encoder")
    for key, expected in expected_parent.items():
      complete &= check("parent." + key, measured.get(key), expected)
    names = measured.get("shared_names")
    aliases = sorted(
      name for name, p in model.named_parameters(remove_duplicate=False) if id(p) in shared
    )
    if names is None:
      complete = False
    elif (
      not isinstance(names, list)
      or not all(isinstance(n, str) for n in names)
      or sorted(names) != aliases
    ):
      differences["parent.shared_names"] = "different_aliases"
    complete &= breakdown.get("output_head") is not None
  else:
    check("parent.unassigned", parent_only, projector if head_component else total(extra_head))
  buffer_error = any(".buffers." in key for key in differences)
  return {
    **counts,
    "parent": parent,
    "parent_only": parent_only,
    "shared": total(shared),
    "output_head": total(extra_head),
    "token_embedding": embedding,
    "tie_word_embeddings": tied,
    "role_status": "mismatch" if role_error else "match" if role_complete else "unknown",
    "observed": observed,
    "missing_components": sorted(key for key in towers if observed.get(key) is None),
    "buffers": buffers(model),
    "buffer_status": "mismatch" if buffer_error else "match" if buffer_complete else "unknown",
    "status": "mismatch" if differences else "match" if complete else "unknown",
    "differences": differences,
  }


def seq2seq_inventory(config: dict, doc: dict) -> dict:
  """Rebuild the declared full parent without using the archive's layer or class choices."""
  import torch
  from transformers import AutoModel, AutoModelForSeq2SeqLM

  family = config["model_type"]
  if family not in _T5_FAMILIES and family not in _TRANSLATION_FAMILIES:
    raise ValueError("expected a supported text encoder-decoder")
  expected, base = _decoder_selection(config)
  if not expected:
    return {"status": "unsupported", "reason": "unresolved_task_class"}
  cfg = CONFIG_MAPPING[family].from_dict(config.copy())
  with torch.device("meta"):
    model = (AutoModel if base else AutoModelForSeq2SeqLM).from_config(cfg, trust_remote_code=False)
    model.tie_weights()
  if type(model).__name__ != expected or not all(p.is_meta for p in model.parameters()):
    raise ValueError("expected the official seq2seq parent on meta")
  return _parent_inventory(
    model,
    {"text_encoder": model.get_encoder(), "decoder": model.get_decoder()},
    doc,
    head_component=None if base else "decoder",
  )


def whisper_inventory(config: dict, doc: dict) -> dict:
  import torch
  from transformers import WhisperConfig, WhisperForConditionalGeneration

  if config.get("model_type") != "whisper":
    raise ValueError("expected Whisper")
  with torch.device("meta"):
    model = WhisperForConditionalGeneration(WhisperConfig.from_dict(config.copy()))
    model.tie_weights()
  return _parent_inventory(
    model,
    {"encoder": model.get_encoder(), "decoder": model.get_decoder()},
    doc,
    head_component="decoder",
  )


def _projection_width(doc: dict, tower: str, width: int, differences: dict) -> str:
  states = set()
  for i, item in enumerate(doc["components"]):
    if item["id"] != tower:
      continue
    for j, trace in enumerate(item.get("traces", [])):
      outputs = trace.get("outputs") or []
      shape = outputs[0].get("shape") if len(outputs) == 1 else None
      if not shape or shape[-1] == -1 or not doc.get("evidence"):
        states.add("unknown")
        continue
      path = f"/components/{i}/traces/{j}/outputs/0/shape/{len(shape) - 1}"
      state = _row(doc, tower, path, shape[-1], width, None, "channels")["status"]
      if state == "mismatch":
        differences[f"{tower}.output_width"] = shape[-1] - width
        return "mismatch"
      states.add(state)
  return "match" if states == {"match"} else "unknown"


def qwen_audio_inventory(config: dict, doc: dict) -> dict:
  """The text trace includes the LM head. The audio-to-text projection is parent-only."""
  import torch
  from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration

  if config.get("model_type") != "qwen2_audio":
    raise ValueError("expected Qwen2-Audio")
  with torch.device("meta"):
    model = Qwen2AudioForConditionalGeneration(Qwen2AudioConfig.from_dict(config.copy()))
    model.tie_weights()
  towers = {"text": model.model.language_model, "audio": model.model.audio_tower}
  bridge = model.model.multi_modal_projector
  projector = sum(p.numel() for p in bridge.parameters())
  result = _parent_inventory(model, towers, doc, head_component="text", projector=projector)
  # The audio trace ends before the parent projection, unlike the Omni tower.
  source = model.model.audio_tower.layer_norm.weight.shape[0]
  target = model.get_input_embeddings().get_parameter("weight").shape[1]
  linear = bridge.linear
  if (
    linear.weight.shape != (target, source) or linear.bias is None or linear.bias.shape != (target,)
  ):
    result["differences"]["audio.projector_shape"] = "incompatible_ports"
    state = "mismatch"
  else:
    state = _projection_width(doc, "audio", source, result["differences"])
  if state == "mismatch":
    result["status"] = state
  return {
    **result,
    "projector": projector,
    "projection_widths": {"audio": state},
    "text_dimensions": {"hidden_size": target, "num_hidden_layers": len(towers["text"].layers)},
  }


def _qwen_vl_parent(config: dict):
  """Build the official Qwen2.5-VL or Omni Thinker with its own text configuration."""
  import torch
  from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

  omni = config.get("model_type") == "qwen2_5_omni"
  with torch.device("meta"):
    if omni:
      from transformers import Qwen2_5OmniThinkerForConditionalGeneration
      from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniThinkerConfig,
      )

      thinker = config.get("thinker_config")
      if not isinstance(thinker, dict):
        raise ValueError("expected Qwen2.5-Omni thinker_config")
      model = Qwen2_5OmniThinkerForConditionalGeneration(
        Qwen2_5OmniThinkerConfig.from_dict(thinker.copy())
      )
    elif config.get("model_type") == "qwen2_5_vl":
      model = Qwen2_5_VLForConditionalGeneration(Qwen2_5_VLConfig.from_dict(config.copy()))
    else:
      raise ValueError("expected Qwen2.5-VL or Qwen2.5-Omni")
    model.tie_weights()
  return model


def _qwen_tower_roles(key: str, tower) -> dict[str, int]:
  """Partition a full Qwen2.5 tower independently of the exporter's name classifier."""
  groups = {role: set() for role in ParamBreakdown.model_fields}

  def add(role, *modules):
    for module in modules:
      groups[role].update(module.parameters())

  if key == "vision":
    add("embedding", tower.patch_embed)
    add("dense_ffn", tower.merger.mlp)
    add("norm", tower.merger.ln_q)
    for block in tower.blocks:
      add("attention_or_ssm", block.attn)
      add("dense_ffn", block.mlp)
      add("norm", block.norm1, block.norm2)
  elif key == "audio":
    # v1 groups audio delimiters and the output projection with the convolutions.
    add("other", tower.conv1, tower.conv2, tower.audio_bos_eos_token, tower.proj)
    add("norm", tower.ln_post)
    for block in tower.layers:
      add("attention_or_ssm", block.self_attn)
      add("dense_ffn", block.fc1, block.fc2)
      add("norm", block.self_attn_layer_norm, block.final_layer_norm)
  elif key == "text":
    add("embedding", tower.embed_tokens)
    add("norm", tower.norm)
    for block in tower.layers:
      add("attention_or_ssm", block.self_attn)
      add("dense_ffn", block.mlp)
      add("norm", block.input_layernorm, block.post_attention_layernorm)
  owned = set()
  for role, objects in groups.items():
    if owned & objects:
      raise ValueError(f"ambiguous {key} ownership in {role}")
    owned.update(objects)
  if owned != set(tower.parameters()):
    raise ValueError(f"unassigned {key} parameters")
  return {role: sum(p.numel() for p in objects) for role, objects in groups.items()}


def qwen_vl_inventory(config: dict, doc: dict) -> dict:
  """Reconcile the full Qwen2.5-VL parent or the Omni Thinker, excluding speech synthesis."""
  import torch

  model = _qwen_vl_parent(config)
  omni = config.get("model_type") == "qwen2_5_omni"
  towers: dict[str, Any] = {"text": model.model.language_model, "vision": model.model.visual}
  projections: dict[str, torch.nn.Module] = {"vision": towers["vision"].merger.mlp[-1]}
  if omni:
    towers["audio"] = model.model.get_submodule("audio_tower")
    projections["audio"] = towers["audio"].get_submodule("proj")
  result = _parent_inventory(model, towers, doc, head_component=None)
  breakdown_status = {}
  for i, component in enumerate(doc["components"]):
    key = component["id"]
    if key not in towers:
      continue
    if key in breakdown_status:
      raise ValueError(f"duplicate Qwen2.5 tower: {key}")
    observed = (component.get("parameters") or {}).get("breakdown") or {}
    try:
      expected = _qwen_tower_roles(key, towers[key])
    except (AttributeError, ValueError) as error:
      breakdown_status[key] = "unsupported"
      result.setdefault("breakdown_errors", {})[key] = str(error)
      continue
    status = "match"
    for role, count in expected.items():
      value = observed.get(role)
      if value is not None and (type(value) is not int or value != count):
        result["differences"][f"{key}.{role}"] = (
          value - count if type(value) is int else "invalid_count"
        )
        status = "mismatch"
      elif status == "match":
        path = f"/components/{i}/parameters/breakdown/{role}"
        proof = _field_evidence(doc, path, value) if doc.get("evidence") else {}
        if value is None or proof.get("state") != "known" or not proof.get("sources"):
          status = "unknown"
    breakdown_status[key] = status
  result["breakdown_status"] = breakdown_status
  # A tower total already includes its projection. Compare the final port
  # with both the projector and the receiving table, even on partial reports.
  width = towers["text"].embed_tokens.weight.shape[1]
  widths = dict.fromkeys(projections, "unknown")
  for key, projection in projections.items():
    if not isinstance(projection, torch.nn.Linear):
      raise TypeError(f"expected linear Qwen2.5 {key} projection")
    if projection.out_features != width:
      widths[key] = "mismatch"
      result["differences"][f"{key}.projector_width"] = projection.out_features - width
    else:
      widths[key] = _projection_width(doc, key, width, result["differences"])
  if result["differences"]:
    result["status"] = "mismatch"
  if omni:
    result["audio_projector"] = sum(p.numel() for p in projections["audio"].parameters())
  # The text tower caches uncompressed K and V. Its output says nothing
  # about visual token placement or whether the parent LM head ran.
  text_cache = {"status": "unknown"}
  for component in doc["components"]:
    if component["id"] != "text":
      continue
    for trace in component.get("traces", []):
      if trace["mode"] != "decode":
        continue
      cache = trace.get("cache") or {}
      ordered = cache.get("per_layer_elems_per_token")
      expected = []
      for layer in model.model.language_model.layers:
        key = layer.get_submodule("self_attn.k_proj")
        value = layer.get_submodule("self_attn.v_proj")
        if not isinstance(key, torch.nn.Linear) or not isinstance(value, torch.nn.Linear):
          raise TypeError("expected linear Qwen2.5 key and value projections")
        expected.append(key.out_features + value.out_features)
      indices = []
      if ordered is not None:
        indices = [i for i, (e, o) in enumerate(zip_longest(expected, ordered)) if e != o]
      fixed = cache.get("fixed_state_bytes")
      state = "unknown" if fixed is None else "match" if fixed == 0 else "mismatch"
      outcome = "mismatch" if indices or state == "mismatch" else state if ordered else "unknown"
      text_cache = {"status": outcome, "indices": indices, "fixed_state": state}
  return {
    **result,
    "scope": "thinker" if omni else "qwen2_5_vl",
    "projection_widths": widths,
    "text_cache": text_cache,
    "projector": sum(p.numel() for p in towers["vision"].merger.parameters()),
    "untraced_lm_head": result["output_head"],
  }


def _qwen_vl_config(config: dict):
  from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
  from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLTextConfig,
    Qwen2_5_VLVisionConfig,
  )

  if config.get("model_type") != "qwen2_5_vl" or config.get("architectures", [])[:1] != [
    Qwen2_5_VLForConditionalGeneration.__name__
  ]:
    raise ValueError("expected a Qwen2.5-VL conditional generation parent")
  if not isinstance(config.get("vision_config"), dict) or not config["vision_config"]:
    raise ValueError("expected an explicit vision_config for the image probe")
  cfg = Qwen2_5_VLConfig.from_dict(config.copy())
  vision, text = cfg.vision_config, cfg.text_config
  if not isinstance(vision, Qwen2_5_VLVisionConfig) or not isinstance(text, Qwen2_5_VLTextConfig):
    raise TypeError("expected Qwen2.5-VL vision and text configs")
  return cfg, vision, text


def _vision_windows(layout: list[tuple[int, int, int]], window: int, merge: int):
  """Enumerate merged token order and unmerged patch boundaries per packed frame."""
  order, cuts, frames = [], [0], [0]
  for count, rows, cols in layout:
    for _ in range(count):
      base = len(order)
      for row in range(0, rows, window):
        for col in range(0, cols, window):
          for y in range(row, min(row + window, rows)):
            offset = base + y * cols
            order.extend(range(offset + col, offset + min(col + window, cols)))
          cuts.append(len(order) * merge**2)
      frames.append(len(order) * merge**2)
  return order, cuts, frames


def qwen_vl_forward(config: dict, *, height: int, width: int, left_padding: int = 0) -> dict:
  """Measure an image and one continuation on a BF16 Qwen2.5-VL or Omni Thinker meta parent."""
  import torch
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers import Qwen2_5_VLForConditionalGeneration

  omni = config.get("model_type") == "qwen2_5_omni"
  cfg: Any
  if omni:
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
      Qwen2_5OmniThinkerConfig,
    )

    thinker = config.get("thinker_config")
    if not isinstance(thinker, dict) or thinker.get("model_type") != "qwen2_5_omni_thinker":
      raise ValueError("expected Qwen2.5-Omni thinker_config")
    for key in ("vision_config", "audio_config", "text_config"):
      if not isinstance(thinker.get(key), dict) or not thinker[key]:
        raise ValueError(f"expected an explicit Thinker {key}")
    cfg = Qwen2_5OmniThinkerConfig.from_dict(thinker.copy())
    task = Qwen2_5OmniThinkerForConditionalGeneration
    vision, text = cfg.vision_config, cfg.text_config
  else:
    task = Qwen2_5_VLForConditionalGeneration
    cfg, vision, text = _qwen_vl_config(config)
  if vision.out_hidden_size != text.hidden_size:
    raise ValueError("vision projector width differs from the text embedding width")
  # Meta embeddings can accept out-of-range indices. Check the concrete prompt first.
  ordinary = 7
  markers = (cfg.vision_start_token_id, cfg.image_token_id, cfg.vision_end_token_id)
  if any(type(i) is not int or not 0 <= i < text.vocab_size for i in (*markers, ordinary)):
    raise ValueError("prompt token outside the text vocabulary")
  if len(set(markers)) != 3 or ordinary in markers or cfg.video_token_id in (*markers, ordinary):
    raise ValueError("ambiguous vision markers in the image prompt")
  if omni and any(
    i in (*markers, ordinary)
    for i in (cfg.audio_token_id, cfg.audio_start_token_id, cfg.audio_end_token_id)
  ):
    raise ValueError("ambiguous audio markers in the image prompt")
  patch, merge = vision.patch_size, vision.spatial_merge_size
  temporal = vision.temporal_patch_size
  if (
    type(patch) is not int
    or type(temporal) is not int
    or any(type(v) is not int or v <= 0 for v in (patch, temporal, merge, height, width))
    or height % (patch * merge)
    or width % (patch * merge)
  ):
    raise ValueError("image grid must contain complete spatial merge groups")
  h, w = height // patch, width // patch
  rows, cols = h // merge, w // merge
  tokens = rows * cols
  if type(left_padding) is not int or left_padding < 0:
    raise ValueError("expected nonnegative integer left padding")
  length = tokens + 3 + left_padding
  if length + 1 > text.max_position_embeddings:
    raise ValueError("image prompt plus continuation exceeds the context")
  if type(vision.window_size) is not int or vision.window_size < patch * merge:
    raise ValueError("vision window cannot hold a merged patch")
  window = vision.window_size // (patch * merge)
  order, cuts, _ = _vision_windows([(1, rows, cols)], window, merge)
  permutation = torch.tensor(order)
  inverse = permutation.argsort()
  if left_padding:
    # SDPA asks for a concrete all-ones decision on the meta padding mask.
    text._attn_implementation = "eager"
  with torch.device("meta"):
    parent: Any = task(cfg).eval().bfloat16()
    pixels = torch.empty(h * w, vision.in_channels * temporal * patch**2, dtype=torch.bfloat16)
  # Grid metadata must stay concrete for window lengths and the placeholder check.
  grid = torch.tensor([[1, h, w]])
  ids = torch.tensor(
    [
      [
        *([ordinary] * left_padding),
        cfg.vision_start_token_id,
        *([cfg.image_token_id] * tokens),
        cfg.vision_end_token_id,
        ordinary,
      ]
    ]
  )
  types = (ids == cfg.image_token_id).long()
  extra = {} if omni else {"mm_token_type_ids": types}
  mask = torch.ones((1, length + 1), dtype=torch.long)
  mask[:, :left_padding] = 0
  pos, delta = parent.model.get_rope_index(
    input_ids=ids, image_grid_thw=grid, attention_mask=mask[:, :-1], **extra
  )
  # Padding occupies KV slots but does not advance the multimodal positions.
  image = torch.arange(tokens)
  positions = torch.zeros(3, tokens + 3, dtype=torch.long)
  positions[:, 1:-2] = torch.stack((torch.ones_like(image), 1 + image // cols, 1 + image % cols))
  positions[:, -2:] = max(rows, cols) + torch.tensor([1, 2])
  if (
    not torch.equal(pos[:, 0, left_padding:], positions) or delta.item() != max(rows, cols) - tokens
  ):
    raise ValueError("unexpected Qwen2.5 image positions or rope delta")
  next_pos = (tokens + 3 + delta).view(1, 1, 1).expand(3, 1, 1)
  tower = parent.model.visual

  def rotary(_, args):
    # Patch rows are packed within each spatial merge group before windowing.
    p = torch.arange(h * w)
    group, offset = p // merge**2, p % merge**2
    y = group // cols * merge + offset // merge
    x = group % cols * merge + offset % merge
    if not torch.equal(args[1], torch.stack((y, x), dim=1)):
      raise ValueError("unexpected Qwen2.5 patch positions")
    return args[0], args[1].to(args[0].device)

  blocks = 0

  def attention(_, args, kwargs, *, index):
    nonlocal blocks
    boundaries = [0, h * w] if index in vision.fullatt_block_indexes else cuts
    if index != blocks or kwargs["cu_seqlens"].tolist() != boundaries:
      raise ValueError(f"unexpected Qwen2.5 window boundaries at block {index}")
    blocks += 1

  tower.rotary_emb.register_forward_pre_hook(rotary)
  for index, block in enumerate(tower.blocks):
    block.register_forward_pre_hook(partial(attention, index=index), with_kwargs=True)
  head = parent.get_output_embeddings()
  body = {id(p) for p in parent.model.parameters()}
  observed: dict[str, Any] = {
    "scope": "thinker" if omni else "qwen2_5_vl",
    "resolved_class": type(parent).__name__,
    "tie_word_embeddings": head.weight is parent.get_input_embeddings().weight,
    "parent_unique": sum(p.numel() for p in parent.parameters()),
    "head_only": sum(p.numel() for p in head.parameters() if id(p) not in body),
    "image_tokens": int(types.sum()),
    "rope_delta": int(delta.item()),
    "next_position": int(next_pos[0, 0, 0]),
    "window_patch_counts": [b - a for a, b in pairwise(cuts)],
    "decoder_inputs": [],
    "logits": [],
    "cache_bytes": [],
  }

  class ImageInsertion(TorchDispatchMode):
    # Keep actual tensors alive. Shape and even reused Python IDs cannot identify a producer.
    feature = mask = merged = None
    gathers = 0
    restored = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      if func is torch.ops.aten.index.Tensor and args[0].is_meta:
        tensor, indices = args
        if tensor.ndim == 3 and tensor.shape[:2] == (tokens, merge**2):
          if len(indices) != 1 or indices[0] is None or not torch.equal(indices[0], permutation):
            raise ValueError("unexpected Qwen2.5 vision window order")
          self.gathers += 1
        elif tensor is self.feature:
          if (
            self.restored
            or len(indices) != 1
            or indices[0] is None
            or not torch.equal(indices[0], inverse)
          ):
            raise ValueError("unexpected Qwen2.5 inverse window order")
          self.restored = True
          self.feature = out
      if self.feature is None:
        return out
      if func is torch.ops.aten.split_with_sizes.default and args[0] is self.feature:
        (self.feature,) = out
      elif func is torch.ops.aten.cat.default and len(args[0]) == 1 and args[0][0] is self.feature:
        self.feature = out
      elif (
        func is torch.ops.aten._to_copy.default
        and args[0].device.type == "cpu"
        and args[0].dtype == torch.bool
      ):
        if torch.equal(args[0], expected_mask):
          self.mask = out
      elif func is torch.ops.aten.masked_scatter.default:
        if (
          not self.restored
          or args[2] is not self.feature
          or args[1] is not self.mask
          or self.merged is not None
        ):
          raise ValueError("unexpected image source or placeholder mask")
        self.merged = out
        observed["image_span"] = [left_padding + 1, left_padding + 1 + tokens]
      return out

  expected_mask = (ids == cfg.image_token_id).unsqueeze(-1)
  insertion = ImageInsertion()

  def projected(_, args, out):
    insertion.feature = out
    observed["projector_input"] = list(args[0].shape)
    observed["image_features"] = list(out.shape)

  def patches(_, args, out):
    observed["patch_embeddings"] = list(out.shape)

  def decode(_, args, kwargs):
    if kwargs["position_ids"] is not current_pos or kwargs["attention_mask"] is not current_mask:
      raise ValueError("unexpected Qwen2.5 decoder positions or padding mask")
    if not observed["decoder_inputs"] and kwargs["inputs_embeds"] is not insertion.merged:
      raise ValueError("missing image insertion at the decoder")
    observed["decoder_inputs"].append(list(kwargs["inputs_embeds"].shape))

  tower.patch_embed.register_forward_hook(patches)
  tower.merger.mlp.register_forward_hook(projected)
  parent.model.language_model.register_forward_pre_hook(decode, with_kwargs=True)
  with torch.no_grad(), insertion:
    current_pos = pos.to("meta")
    current_mask = mask[:, :-1].to("meta") if left_padding else None
    out = parent(
      input_ids=ids,
      pixel_values=pixels,
      image_grid_thw=grid,
      position_ids=current_pos,
      attention_mask=current_mask,
      use_cache=True,
    )
    if blocks != vision.depth or insertion.gathers != 3:
      raise ValueError("missing Qwen2.5 vision blocks or patch and rotary window gathers")
    for step in (0, 1):
      if step:
        current_pos = next_pos.to("meta")
        current_mask = mask.to("meta") if left_padding else None
        out = parent(
          input_ids=ids[:, -1:],
          position_ids=current_pos,
          attention_mask=current_mask,
          cache=out.cache,
          use_cache=True,
        )
      observed["logits"].append(list(out.logits.shape))
      shape = (
        1,
        text.num_key_value_heads,
        length + step,
        text.hidden_size // text.num_attention_heads,
      )
      cached = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
      if len(cached) != 2 * text.num_hidden_layers or any(
        t.shape != shape or t.dtype != torch.bfloat16 for t in cached
      ):
        raise ValueError("unexpected Qwen2.5 parent cache")
      observed["cache_bytes"].append(sum(t.nbytes for t in cached))
  expected = {
    "tie_word_embeddings": cfg.tie_word_embeddings,
    "head_only": 0 if cfg.tie_word_embeddings else text.vocab_size * text.hidden_size,
    "image_tokens": tokens,
    "patch_embeddings": [h * w, vision.hidden_size],
    "projector_input": [tokens, vision.hidden_size * merge**2],
    "image_features": [tokens, text.hidden_size],
    "decoder_inputs": [[1, n, text.hidden_size] for n in (length, 1)],
    "logits": [[1, n, text.vocab_size] for n in (length, 1)],
  }
  for name, value in expected.items():
    if observed.get(name) != value:
      raise ValueError(f"Qwen2.5 {name} expected {value}, got {observed.get(name)}")
  return observed


def _scout_experts(ops, block, cfg, norm, result):
  """Recover the live Scout router, pre-scaled expert inputs and residual by identity."""
  import torch
  from torch.nn.functional import linear, silu

  tensor = torch.Tensor
  mlp = block.feed_forward
  experts, shared = mlp.experts, mlp.shared_expert
  h, e, k = cfg.hidden_size, cfg.num_local_experts, cfg.num_experts_per_tok
  stage = "router"

  def call(fn, *operands, **attrs):
    matches = [
      out
      for args, kw, out in ops.get(fn, ())
      if kw == attrs
      and len(args) == len(operands)
      and all(
        a is b if torch.is_tensor(a) or torch.is_tensor(b) else a == b
        for a, b in zip(args, operands)
      )
    ]
    if len(matches) != 1:
      raise ValueError(f"Scout layer {block.layer_idx} {stage} {fn.__name__}")
    return matches[0]

  residual, normalized = norm
  x = call(tensor.reshape, normalized, -1, h)
  logits = call(linear, x, mlp.router.weight, None)
  stage = "topk"
  values, indices = call(torch.topk, logits, k, dim=1)
  blank = call(torch.full_like, logits, -math.inf)
  ranked = call(tensor.scatter_, blank, 1, indices, values)
  stage = "scores"
  probabilities = call(tensor.sigmoid, call(tensor.float, ranked))
  scores = call(tensor.to, probabilities, logits.dtype)
  column = call(tensor.reshape, call(tensor.transpose, scores, 0, 1), -1, 1)
  routed = call(tensor.mul, call(tensor.repeat, x, e, 1), column)
  stage = "expert"
  bank = call(tensor.view, routed, e, -1, h)
  first = call(torch.bmm, bank, experts.gate_up_proj)
  gate, up = call(tensor.chunk, first, 2, dim=-1)
  activated = call(tensor.mul, up, call(silu, gate, inplace=False))
  last = call(torch.bmm, activated, experts.down_proj)
  rows = call(tensor.reshape, call(tensor.view, last, -1, h), e, -1, h)
  reduced = call(tensor.sum, rows, dim=0)
  stage = "shared"
  gate = call(linear, x, shared.gate_proj.weight, None)
  up = call(linear, x, shared.up_proj.weight, None)
  features = call(tensor.mul, call(silu, gate, inplace=False), up)
  common = call(linear, features, shared.down_proj.weight, None)
  stage = "residual"
  merged = call(tensor.add_, common, reduced)
  if call(tensor.add, residual, call(tensor.view, merged, residual.shape)) is not result:
    raise ValueError(f"Scout residual output at layer {block.layer_idx}")
  tokens = residual.shape[1]
  if (
    logits.shape != (tokens, e)
    or indices.shape != (tokens, k)
    or bank.shape != (e, tokens, h)
    or first.shape != (e, tokens, 2 * cfg.intermediate_size)
    or last.shape != bank.shape
    or activated.shape != (e, tokens, cfg.intermediate_size)
    or features.shape != (tokens, cfg.intermediate_size)
  ):
    raise ValueError(f"Scout expert axes at layer {block.layer_idx}")
  return logits, indices.numel(), bank.shape[0] * bank.shape[1]


def scout_forward(config: dict) -> dict:
  """Run two single-tile images and one cached text token through the all-MoE Scout parent."""
  from copy import deepcopy

  import torch
  from torch.overrides import TorchFunctionMode
  from transformers import Llama4Config, Llama4ForConditionalGeneration

  if (
    config.get("model_type") != "llama4"
    or config.get("architectures") != ["Llama4ForConditionalGeneration"]
    or not all(isinstance(config.get(k), dict) for k in ("text_config", "vision_config"))
  ):
    raise ValueError("missing Scout parent declaration")
  cfg: Any = Llama4Config.from_dict(deepcopy(config))
  text, vision = cfg.text_config, cfg.vision_config
  h, depth = text.hidden_size, text.num_hidden_layers
  if (
    depth < 1
    or text.moe_layers != list(range(depth))
    or text.num_experts_per_tok != 1
    or text.num_local_experts != 16
    or text.hidden_act != "silu"
  ):
    raise ValueError("expected Scout all-MoE schedule")
  if (
    any(type(v) is not int or v <= 0 for v in (vision.image_size, vision.patch_size))
    or vision.image_size % (vision.patch_size * 2)
    or vision.pixel_shuffle_ratio != 0.5
    or vision.projector_output_dim != vision.vision_output_dim
  ):
    raise ValueError("invalid Scout image grid or adapter")
  rows = (vision.image_size // (vision.patch_size * 2)) ** 2
  markers = (cfg.image_token_id, cfg.boi_token_id, cfg.eoi_token_id, 7, 8, 9, 10, 11)
  if (
    len(set(markers)) != len(markers)
    or any(type(n) is not int or not 0 <= n < text.vocab_size for n in markers)
    or 2 * rows + 9 > text.max_position_embeddings
  ):
    raise ValueError("invalid Scout image markers or context")
  tile = [cfg.boi_token_id, *([cfg.image_token_id] * rows), cfg.eoi_token_id]
  ids = torch.tensor([[7, *tile, 8, 9, *tile, 10]])
  spans = [[2, 2 + rows], [6 + rows, 6 + 2 * rows]]
  mask = torch.zeros((*ids.shape, 1), dtype=torch.bool)
  for start_id, end_id in spans:
    mask[:, start_id:end_id] = True
  with torch.device("meta"):
    parent: Any = Llama4ForConditionalGeneration(cfg).eval().bfloat16()
    parent.tie_weights()
    pixels = torch.empty(
      (2, vision.num_channels, vision.image_size, vision.image_size), dtype=torch.bfloat16
    )
  decoder = parent.language_model.model
  projected_shape = [2, rows, h]
  selected, products, lengths = [], [], []
  cache = None
  ops = {}

  class ScoutPath(TorchFunctionMode):
    tower = projected = flat = placeholders = words = state = None
    adapter = mixed = attention = residual = None
    norm: tuple | None = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
      kw = kwargs or {}
      out = func(*args, **kw)
      if self.norm is not None:
        # Keep one block only. Include the final add, which happens outside the MoE.
        if torch.is_tensor(out) or func in (torch.topk, torch.Tensor.chunk):
          ops.setdefault(func, []).append((args, kw, out))
      elif (
        func is torch.Tensor.add
        and self.state is not None
        and args[0] is self.state
        and args[1] is self.attention
        and not kw
      ):
        self.residual = out
      elif (
        func is torch.nn.functional.linear
        and args[1] is parent.multi_modal_projector.linear_1.weight
      ):
        if (
          args[0] is not self.tower
          or list(out.shape) != projected_shape
          or self.projected is not None
        ):
          raise ValueError("wrong Scout projection source")
        self.projected = out
      elif func is torch.Tensor.reshape and args[0] is self.projected and args[1:] == (-1, h):
        self.flat = out
      elif (
        func is torch.Tensor.to
        and args[0].device.type == "cpu"
        and args[0].dtype == torch.bool
        and torch.equal(args[0], mask)
      ):
        self.placeholders = out
      elif func is torch.Tensor.masked_scatter:
        if args[1] is not self.placeholders:
          raise ValueError("wrong Scout image mask")
        if args[0] is not self.words or args[2] is not self.flat or self.state is not None:
          raise ValueError("wrong Scout projection order at fusion")
        self.state = out
      return out

  path = ScoutPath()

  def patch(_, args):
    if args[0] is not pixels:
      raise ValueError("wrong Scout tower patch order")

  def tower(_, args, out):
    if (
      args[0] is not pixels
      or path.tower is not None
      or out.last_hidden_state.shape != (2, rows, vision.vision_output_dim)
    ):
      raise ValueError("wrong Scout tower inputs or outputs")
    if out.last_hidden_state is not path.adapter:
      raise ValueError("wrong Scout adapter order")
    path.tower = out.last_hidden_state

  def start(block, args):
    if block.layer_idx != len(logits) or args[0] is not path.state:
      raise ValueError(f"wrong Scout fusion or residual at layer {block.layer_idx}")
    path.residual = path.attention = path.mixed = None

  def normalize(_, args, out):
    if args[0] is not path.state:
      raise ValueError("wrong Scout attention input")
    path.mixed = out

  def attend(module, args, kw, out):
    if module.layer_idx != len(logits) or kw["hidden_states"] is not path.mixed:
      raise ValueError("wrong Scout attention owner")
    path.attention = out[0]

  def begin_experts(_, args, out):
    if args[0] is not path.residual:
      raise ValueError("wrong Scout attention residual")
    path.norm = (args[0], out)

  def finish(block, args, out):
    if path.norm is None:
      raise ValueError(f"missing Scout expert input at layer {block.layer_idx}")
    raw, chosen, bank_rows = _scout_experts(ops, block, text, path.norm, out)
    logits.append(raw)
    selected[-1] += chosen
    products[-1] += bank_rows
    path.state = out
    path.norm = None
    ops.clear()

  def words(_, args, out):
    path.words = out
    if cache is not None:
      path.state = out

  def last(_, args):
    if args[0] is not path.state:
      raise ValueError("wrong Scout final residual")

  parent.vision_model.patch_embedding.register_forward_pre_hook(patch)
  parent.vision_model.vision_adapter.register_forward_hook(
    lambda _, a, o: setattr(path, "adapter", o)
  )
  parent.vision_model.register_forward_hook(tower)
  decoder.embed_tokens.register_forward_hook(words)
  decoder.norm.register_forward_pre_hook(last)
  for block in decoder.layers:
    block.register_forward_pre_hook(start)
    block.input_layernorm.register_forward_hook(normalize)
    block.self_attn.register_forward_hook(attend, with_kwargs=True)
    block.post_attention_layernorm.register_forward_hook(begin_experts)
    block.register_forward_hook(finish)
  for step in (0, 1):
    selected.append(0)
    products.append(0)
    logits = []
    with torch.no_grad(), path:
      out = parent(
        input_ids=ids if not step else torch.tensor([[11]]),
        pixel_values=pixels if not step else None,
        use_cache=True,
        cache=cache,
        output_router_logits=True,
        logits_to_keep=1,
      )
    if (
      out.router_logits is None
      or len(logits) != depth
      or len(out.router_logits) != depth
      or any(a is not b for a, b in zip(logits, out.router_logits))
      or out.logits.shape != (1, 1, text.vocab_size)
    ):
      raise ValueError("wrong Scout router logits or language head")
    if (
      out.cache is None
      or (step and out.cache is not cache)
      or out.cache.get_seq_length() != ids.shape[1] + step
    ):
      raise ValueError("wrong Scout continuation cache")
    cache = out.cache
    lengths.append(cache.get_seq_length())
  return {
    "image_spans": spans,
    "projected_shape": projected_shape,
    "routed_layers": depth,
    "selected_routes": selected,
    "expert_rows_per_product": products,
    "cache_lengths": lengths,
    "logits": [1, 1, text.vocab_size],
  }


def _gemma3_masks(parent, types, cache):
  """Compare the official generation masks with physical query and key positions."""
  import torch

  window = parent.config.text_config.sliding_window
  prompt = types.shape[1]
  total = prompt + int(cache is not None)
  length = prompt if cache is None else 1
  padding = torch.ones((1, total), dtype=torch.long)
  padding[:, 0] = 0
  # The SDPA fast path reads a scalar from the padding mask. Only lengths and
  # metadata are needed here, so construct the masks before moving them to meta.
  masks = parent.create_masks_for_generate(
    config=parent.config,
    inputs_embeds=torch.empty(1, length, 1, dtype=torch.bfloat16),
    attention_mask=padding,
    cache=cache,
    position_ids=None,
    token_type_ids=types if cache is None else None,
  )
  result, entries = {}, {}
  for kind in ("full_attention", "sliding_attention"):
    local = kind == "sliding_attention"
    width = window if local and cache is not None else total
    keys = torch.arange(total - width, total)
    queries = torch.arange(total - length, total)[:, None]
    visible = keys <= queries
    if cache is None:
      image = types[0].bool()
      visible |= image[:, None] & image
    visible &= keys > 0
    if local:
      visible &= keys > queries - window
    mask = masks.get(kind)
    if mask is None or mask.dtype != torch.bool or not torch.equal(mask, visible[None, None]):
      raise ValueError(f"wrong Gemma 3 {kind} mask")
    result[kind] = mask.to("meta")
    entries[kind] = int(visible.sum(dtype=torch.int32))
  return result, entries


def gemma3_forward(config: dict) -> dict:
  """Run one image across the local attention boundary and append a text token."""
  from copy import deepcopy

  import torch
  from torch.overrides import TorchFunctionMode
  from transformers import Gemma3Config, Gemma3ForConditionalGeneration

  if (
    config.get("model_type") != "gemma3"
    or config.get("architectures") != ["Gemma3ForConditionalGeneration"]
    or not all(isinstance(config.get(k), dict) for k in ("text_config", "vision_config"))
  ):
    raise ValueError("missing Gemma 3 parent declaration")
  cfg: Any = Gemma3Config.from_dict(deepcopy(config))
  text, vision = cfg.text_config, cfg.vision_config
  window, schedule = text.sliding_window, text.layer_types
  count = cfg.mm_tokens_per_image
  # Bound the quadratic CPU comparison to one 4,096-position window plus
  # the left pad and the extra query that actually distinguishes both masks.
  if (
    type(count) is not int
    or count <= 0
    or type(window) is not int
    or not count + 2 <= window <= 4096
    or text.max_position_embeddings < window + 3
    or text.use_bidirectional_attention
    or len(schedule) != text.num_hidden_layers
    or set(schedule) != {"sliding_attention", "full_attention"}
  ):
    raise ValueError("unsupported Gemma 3 grid, window or layer schedule")
  side = math.isqrt(count)
  if any(type(n) is not int or n <= 0 for n in (vision.image_size, vision.patch_size)):
    raise ValueError("invalid Gemma 3 image grid dimensions")
  patches, remainder = divmod(vision.image_size, vision.patch_size)
  if remainder or side**2 != count or patches % side:
    raise ValueError("invalid Gemma 3 image grid")
  length = window + 2
  markers = (text.pad_token_id, cfg.boi_token_id, cfg.eoi_token_id, 7, 9)
  if (
    type(cfg.image_token_id) is not int
    or cfg.image_token_id < 0
    or len({*markers, cfg.image_token_id}) != 6
    or any(type(n) is not int or not 0 <= n < text.vocab_size for n in markers)
  ):
    raise ValueError("invalid Gemma 3 image markers")
  ids = torch.tensor(
    [
      [
        text.pad_token_id,
        cfg.boi_token_id,
        *([cfg.image_token_id] * count),
        cfg.eoi_token_id,
        *([7] * (length - count - 3)),
      ]
    ]
  )
  types = (ids == cfg.image_token_id).long()
  placeholders = types.bool().unsqueeze(-1)
  with torch.device("meta"):
    parent: Any = Gemma3ForConditionalGeneration(cfg).eval().bfloat16()
    parent.tie_weights()
    pixels = torch.empty(
      (1, vision.num_channels, vision.image_size, vision.image_size), dtype=torch.bfloat16
    )
  decoder = parent.model.language_model
  projector = parent.model.multi_modal_projector
  kernel = patches // side
  projected_shape = [1, count, text.hidden_size]
  cache_bytes, mask_entries = [], []
  cache = None
  history, updates = {}, {}
  # The two transposes bracket the spatial pooling. A square grid can
  # silently swap row and column order without changing any shapes.
  pooling = [
    (torch.Tensor.transpose, (1, 2)),
    (torch.Tensor.reshape, (1, vision.hidden_size, patches, patches)),
    (torch.Tensor.contiguous, ()),
    (torch.nn.functional.avg_pool2d, (kernel, kernel, 0, False, True, None)),
    (torch.Tensor.flatten, (2,)),
    (torch.Tensor.transpose, (1, 2)),
  ]

  class JointPath(TorchFunctionMode):
    feature = words = mask = fused = None
    normalized = projected = False
    attention = None
    calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
      kw = kwargs or {}
      out = func(*args, **kw)
      if func is torch.cat and args[0][0] in history:
        owner, role = key = history[args[0][0]]
        if owner != self.attention or key in updates or len(args[0]) != 2 or kw.get("dim") != -2:
          raise ValueError(f"wrong Gemma 3 {role} cache append at layer {owner}")
        updates[key] = out
      elif func is torch.nn.functional.scaled_dot_product_attention and self.attention is not None:
        i = self.attention
        expected = masks[schedule[i]]
        if (
          kw.get("attn_mask") is not expected
          or kw.get("is_causal")
          or kw.get("dropout_p")
          or args[1].shape != args[2].shape
          or args[1].shape[-2:] != (expected.shape[-1], text.head_dim)
          or args[0].numel() != text.num_attention_heads * expected.shape[-2] * text.head_dim
        ):
          raise ValueError(f"wrong Gemma 3 SDPA mask or heads at layer {i}")
        if kw.get("scale") != text.query_pre_attn_scalar**-0.5:
          raise ValueError(f"wrong Gemma 3 attention scale at layer {i}")
        self.calls += 1
        self.attention = None
      elif func is torch.Tensor.masked_scatter:
        if (
          args[0] is not self.words
          or args[1] is not self.mask
          or args[2] is not self.feature
          or self.fused is not None
          or not self.projected
        ):
          raise ValueError("wrong Gemma 3 image fusion")
        self.fused = out
      elif (
        func is torch.Tensor.to
        and args[0].dtype == torch.bool
        and args[0].device.type == "cpu"
        and torch.equal(args[0], placeholders)
      ):
        self.mask = out
      elif self.feature is not None and args and args[0] is self.feature:
        if pooling and func is pooling[0][0]:
          if args[1:] != pooling.pop(0)[1]:
            raise ValueError("wrong Gemma 3 projection pooling")
          self.feature = out
        elif func is torch.matmul and args[1] is projector.mm_input_projection_weight:
          if not self.normalized:
            raise ValueError("missing Gemma 3 projection normalization")
          self.feature = out
          self.projected = True
      return out

  path = JointPath()

  def tower(_, args, out):
    if path.feature is not None or out.last_hidden_state.shape != (
      1,
      patches**2,
      vision.hidden_size,
    ):
      raise ValueError("wrong Gemma 3 vision output")
    path.feature = out.last_hidden_state

  def norm(_, args, out):
    if pooling or args[0] is not path.feature or out.shape != (1, count, vision.hidden_size):
      raise ValueError("wrong Gemma 3 projection normalization")
    path.feature = out
    path.normalized = True

  def project(_, args, out):
    if out is not path.feature or not path.projected or list(out.shape) != projected_shape:
      raise ValueError("wrong Gemma 3 projection output")

  def first(_, args):
    expected = path.fused if cache is None else path.words
    if expected is None or args[0] is not expected:
      raise ValueError("wrong Gemma 3 fusion at first decoder block")

  def attention(module, args, kw):
    i = module.layer_idx
    kind = schedule[i]
    if (
      i != path.calls
      or module.layer_type != kind
      or module.sliding_window != (window if kind == "sliding_attention" else None)
      or kw.get("attention_mask") is not masks[kind]
    ):
      raise ValueError(f"wrong Gemma 3 mask owner at layer {i}")
    if kind not in rotations or kw.get("position_embeddings") is not rotations[kind]:
      raise ValueError(f"wrong Gemma 3 rotary owner at layer {i}")
    owners.append(kw["cache"])
    path.attention = i

  parent.model.vision_tower.register_forward_hook(tower)
  projector.mm_soft_emb_norm.register_forward_hook(norm)
  projector.register_forward_hook(project)
  decoder.embed_tokens.register_forward_hook(lambda _, a, o: setattr(path, "words", o))
  decoder.layers[0].register_forward_pre_hook(first)
  decoder.rotary_emb.register_forward_hook(lambda _, a, o: rotations.update({a[2]: o}))
  for block in decoder.layers:
    block.self_attn.register_forward_pre_hook(attention, with_kwargs=True)

  for step in (0, 1):
    masks, entries = _gemma3_masks(parent, types, cache)
    mask_entries.append(entries)
    owners, rotations = [], {}
    path.calls = 0
    with torch.no_grad(), path:
      out = parent(
        input_ids=ids if not step else torch.tensor([[9]]),
        pixel_values=pixels if not step else None,
        token_type_ids=types if not step else None,
        attention_mask=masks.copy(),
        cache=cache,
        use_cache=True,
        logits_to_keep=1,
      )
    if (
      path.calls != len(schedule)
      or len(owners) != len(schedule)
      or out.cache is None
      or any(owner is not out.cache for owner in owners)
      or (step and cache is not out.cache)
      or out.cache.get_seq_length() != length + step
    ):
      raise ValueError("wrong Gemma 3 cache owner or depth")
    if out.logits.shape != (1, 1, text.vocab_size):
      raise ValueError("wrong Gemma 3 logits")
    cache = out.cache
    size = 0
    for i, (layer, kind) in enumerate(zip(cache.layers, schedule, strict=True)):
      width = window - 1 if kind == "sliding_attention" else length + step
      for role, state in (("key", layer.keys), ("value", layer.values)):
        if (
          state is None
          or state.shape != (1, text.num_key_value_heads, width, text.head_dim)
          or state.dtype != torch.bfloat16
        ):
          raise ValueError(f"wrong Gemma 3 retained cache at layer {i}")
        # Equal-length slices can retain a stale prefix of the right update.
        base = state
        if kind == "sliding_attention":
          base = state._base
          if (
            base is None
            or base.shape[-2] != (window if step else length)
            or state.stride() != base.stride()
            or state.storage_offset()
            != base.storage_offset() + (base.shape[-2] - width) * base.stride(-2)
          ):
            raise ValueError(f"Gemma 3 stale cache at layer {i}")
        if not step:
          history[state] = (i, role)
        elif updates.get((i, role)) is not base:
          raise ValueError(f"Gemma 3 swapped cache at layer {i}")
        size += state.nbytes
    cache_bytes.append(size)
  return {
    "vision_patches": patches**2,
    "projected_shape": projected_shape,
    "sliding_layers": schedule.count("sliding_attention"),
    "full_layers": schedule.count("full_attention"),
    "prompt_length": length,
    "mask_entries": mask_entries,
    "cache_bytes": cache_bytes,
    "logits": [1, 1, text.vocab_size],
  }


def qwen35_forward(config: dict) -> dict:
  """Run a rectangular image prompt and one cached token on the original Qwen3.5 parent."""
  from copy import deepcopy

  import torch
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration
  from transformers.vision_utils import get_vision_interpolation_indices_and_weights

  task = {
    "qwen3_5": Qwen3_5ForConditionalGeneration,
    "qwen3_5_moe": Qwen3_5MoeForConditionalGeneration,
  }.get(config.get("model_type", ""))
  if (
    task is None
    or config.get("architectures") != [task.__name__]
    or not isinstance(config.get("text_config"), dict)
    or not isinstance(config.get("vision_config"), dict)
  ):
    raise ValueError("expected the Qwen3.5 conditional generation declaration")
  # Transformers rewrites vision_config.model_type in place on both releases.
  cfg = task.config_class.from_dict(deepcopy(config))
  text, vision = cfg.text_config, cfg.vision_config
  schedule = text.layer_types
  if (
    config["text_config"].get("layer_types") != schedule
    or len(schedule) != text.num_hidden_layers
    or set(schedule) != {"linear_attention", "full_attention"}
  ):
    raise ValueError("expected a Qwen3.5 hybrid schedule")
  markers = (
    cfg.vision_start_token_id,
    cfg.image_token_id,
    cfg.vision_end_token_id,
    cfg.video_token_id,
    7,
  )
  if len(set(markers)) != len(markers) or any(
    type(i) is not int or not 0 <= i < text.vocab_size for i in markers
  ):
    raise ValueError("invalid Qwen3.5 image markers")
  merge = vision.spatial_merge_size
  if (
    type(merge) is not int
    or merge <= 0
    or vision.out_hidden_size != text.hidden_size
    or text.max_position_embeddings < 10
  ):
    raise ValueError("invalid Qwen3.5 image grid, width or context")
  grid = torch.tensor([[1, 2 * merge, 3 * merge]])
  ids = torch.tensor([[markers[0], *([markers[1]] * 6), markers[2], 7]])
  mask = (ids == cfg.image_token_id).unsqueeze(-1)
  with torch.device("meta"):
    parent: Any = task(cfg).eval().bfloat16()
    parent.tie_weights()
    pixels = torch.empty(
      6 * merge**2,
      vision.in_channels * vision.temporal_patch_size * vision.patch_size**2,
      dtype=torch.bfloat16,
    )
  tower, decoder = parent.model.visual, parent.model.language_model
  indices, weights = get_vision_interpolation_indices_and_weights(
    grid,
    tower.num_grid_per_side,
    mode=tower.interpolation_mode,
    align_corners=tower.interpolation_align_corners,
    spatial_merge_size=merge,
  )
  # Keep grid lengths and token indices concrete until the actual embedding lookup.
  tower.rotary_emb.register_forward_pre_hook(lambda _, a: (a[0], a[1].to(a[0].device)))
  calls = []
  history = {}
  reads = set()
  updates = {}

  class JointPath(TorchDispatchMode):
    feature = placeholders = fused = words = rotation = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      aten = torch.ops.aten
      if history:
        if func not in (aten.cat.default, aten.mul.Tensor, aten.copy_.default):
          return out
        source = args[0][0] if func is aten.cat.default else args[0]
        if source not in history:
          return out
        owner, role = key = history[source]
        if owner != len(calls) - 1 or key in updates:
          raise ValueError(f"wrong {role} cache owner at layer {owner}")
        if role in ("key", "value"):
          if func is not aten.cat.default or len(args[0]) != 2 or args[1:] != (-2,):
            raise ValueError(f"wrong {role} append at layer {owner}")
          updates[key] = out
        elif func is aten.copy_.default:
          if key not in reads or args[1] is source:
            raise ValueError(f"missing {role} read at layer {owner}")
          updates[key] = out
        elif func is (aten.cat.default if role == "conv" else aten.mul.Tensor):
          reads.add(key)
      elif func is aten.split_with_sizes.default and args[0] is self.feature:
        (self.feature,) = out
      elif func is aten.cat.default and len(args[0]) == 1 and args[0][0] is self.feature:
        self.feature = out
      elif (
        func is aten._to_copy.default
        and args[0].device.type == "cpu"
        and args[0].dtype == torch.bool
        and torch.equal(args[0], mask)
      ):
        self.placeholders = out
      elif func is aten.masked_scatter.default:
        if args[0] is not self.words or args[2] is not self.feature or self.fused is not None:
          raise ValueError("wrong Qwen3.5 image or token source")
        if args[1] is not self.placeholders:
          raise ValueError("wrong Qwen3.5 placeholder mask")
        self.fused = out
      return out

  path = JointPath()

  def merge_image(_, args, out):
    if (
      path.feature is not None
      or args[0].shape != (6 * merge**2, vision.hidden_size)
      or out.shape != (6, text.hidden_size)
    ):
      raise ValueError("wrong Qwen3.5 image merger")
    path.feature = out

  def decode(_, args, kwargs):
    if not history and (path.fused is None or kwargs["inputs_embeds"] is not path.fused):
      raise ValueError("missing Qwen3.5 image insertion")
    pos = kwargs.get("position_ids")
    if pos is None or not torch.equal(pos, positions):
      raise ValueError("wrong Qwen3.5 image positions")
    kwargs["position_ids"] = pos.to("meta")
    return args, kwargs

  def first_block(_, args):
    expected = path.words if history else path.fused
    if not args or args[0] is not expected:
      raise ValueError("wrong Qwen3.5 fusion input at first block")

  def mixer(module, args, kwargs):
    if module.layer_idx != len(calls) or kwargs["hidden_states"].shape != (
      1,
      positions.shape[-1],
      text.hidden_size,
    ):
      raise ValueError("wrong Qwen3.5 mixer owner or input")
    if schedule[module.layer_idx] == "full_attention":
      if module.scaling != text.head_dim**-0.5:
        raise ValueError(f"wrong Qwen3.5 attention scale at layer {module.layer_idx}")
      if path.rotation is None or kwargs.get("position_embeddings") is not path.rotation:
        raise ValueError(f"wrong Qwen3.5 rotary positions at layer {module.layer_idx}")
    calls.append(kwargs.get("cache"))

  tower.merger.register_forward_hook(merge_image)
  parent.get_input_embeddings().register_forward_hook(lambda _, a, out: setattr(path, "words", out))
  decoder.register_forward_pre_hook(decode, with_kwargs=True)
  decoder.rotary_emb.register_forward_hook(lambda _, a, out: setattr(path, "rotation", out))
  decoder.layers[0].register_forward_pre_hook(first_block)
  heads, k, v = text.linear_num_value_heads, text.linear_key_head_dim, text.linear_value_head_dim
  channels = 2 * text.linear_num_key_heads * k + heads * v
  q, kv = text.num_attention_heads * text.head_dim, text.num_key_value_heads * text.head_dim
  for block, kind in zip(decoder.layers, schedule, strict=True):
    if kind == "linear_attention":
      module = block.linear_attn
      widths = {
        "in_proj_qkv": channels,
        "in_proj_z": heads * v,
        "in_proj_b": heads,
        "in_proj_a": heads,
      }
    else:
      module = block.self_attn
      widths = {"q_proj": 2 * q, "k_proj": kv, "v_proj": kv}
    for name, width in widths.items():
      if getattr(module, name).weight.shape != (width, text.hidden_size):
        raise ValueError(f"wrong Qwen3.5 {name} at layer {module.layer_idx}")
    module.register_forward_pre_hook(mixer, with_kwargs=True)

  cache_bytes, logits = [], []
  positions = torch.tensor(
    [[[0, 1, 1, 1, 1, 1, 1, 4, 5]], [[0, 1, 1, 1, 2, 2, 2, 4, 5]], [[0, 1, 2, 3, 1, 2, 3, 4, 5]]]
  )

  def check_step(out, cache, total):
    length = positions.shape[-1]
    if (
      cache is None
      or out.cache is not cache
      or len(calls) != len(schedule)
      or any(c is not cache for c in calls)
    ):
      raise ValueError("wrong Qwen3.5 cache owner or layer count")
    if out.logits.shape != (1, length, text.vocab_size):
      raise ValueError("wrong Qwen3.5 logits")
    logits.append(list(out.logits.shape))
    tensors = {}
    for i, (kind, layer) in enumerate(zip(schedule, cache.layers, strict=True)):
      if kind == "linear_attention":
        states = (
          (
            "conv",
            layer.conv_states.get(0),
            (1, channels, text.linear_conv_kernel_dim),
            torch.bfloat16,
          ),
          ("recurrent", layer.recurrent_states.get(0), (1, heads, k, v), torch.float32),
        )
      else:
        shape = (1, text.num_key_value_heads, total, text.head_dim)
        states = (
          ("key", layer.keys, shape, torch.bfloat16),
          ("value", layer.values, shape, torch.bfloat16),
        )
      for role, tensor, axes, dtype in states:
        if tensor is None or tensor.shape != axes or tensor.dtype != dtype or tensor in tensors:
          raise ValueError(f"wrong {role} state at layer {i}")
        if history and updates.get((i, role)) is not tensor:
          raise ValueError(f"missing {role} update at layer {i}")
        tensors[tensor] = (i, role)
    cache_bytes.append(sum(t.nbytes for t in tensors))
    calls.clear()
    return tensors

  with torch.no_grad(), path:
    prefill = parent(
      input_ids=ids,
      pixel_values=pixels,
      image_grid_thw=grid,
      mm_token_type_ids=mask.squeeze(-1).long(),
      interp_indices=indices.to("meta"),
      interp_weights=weights.to("meta"),
      use_cache=True,
    )
    history = check_step(prefill, prefill.cache, 9)
    path.rotation = None
    delta = parent.model.rope_deltas
    if delta is None or delta.shape != (1, 1) or delta.item() != -3:
      raise ValueError("wrong Qwen3.5 positions delta")
    # The linear layers' cumulative length is on meta. Use the known prompt length instead.
    positions = (9 + delta).expand(3, 1, 1)
    step = parent(
      input_ids=ids[:, -1:], cache=prefill.cache, position_ids=positions, use_cache=True
    )
    check_step(step, prefill.cache, 10)
  return {
    "resolved_class": type(parent).__name__,
    "image_features": [6, text.hidden_size],
    "rope_delta": delta.item(),
    "next_position": positions[0, 0, 0].item(),
    "linear_attention": schedule.count("linear_attention"),
    "full_attention": schedule.count("full_attention"),
    "logits": logits,
    "cache_bytes": cache_bytes,
  }


def _qwen_vl_raw_batch(settings, vision, seconds):
  """Compare the Qwen2.5-VL processor with explicit crops of five CPU controls."""
  import torch
  from tokenizers import Tokenizer, models
  from transformers import (
    PreTrainedTokenizerFast,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
  )
  from transformers.video_utils import VideoMetadata

  # These controls assume the released 28-pixel merge cells and two-frame patches.
  geometry = {
    "patch_size": 14,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "min_pixels": 3136,
    "max_pixels": 12845056,
  }
  if (
    settings.get("processor_class") != "Qwen2_5_VLProcessor"
    or settings.get("image_processor_type") != "Qwen2VLImageProcessor"
    or (
      vision.in_channels,
      vision.patch_size,
      vision.temporal_patch_size,
      vision.spatial_merge_size,
    )
    != (3, 14, 2, 2)
    or any(type(settings.get(k)) is not int or settings[k] != v for k, v in geometry.items())
  ):
    raise ValueError("Qwen2.5-VL preprocessor class or patch geometry")
  for key in ("image_mean", "image_std"):
    values = settings.get(key)
    if (
      not isinstance(values, list)
      or len(values) != 3
      or any(
        type(v) not in (int, float) or not math.isfinite(v) or (key == "image_std" and v <= 0)
        for v in values
      )
    ):
      raise ValueError(f"Qwen2.5-VL preprocessor {key}")
  if settings.keys() != geometry.keys() | {
    "image_mean",
    "image_std",
    "processor_class",
    "image_processor_type",
  }:
    raise ValueError("unexpected Qwen2.5-VL preprocessor settings")
  options: dict[str, Any] = {
    **geometry,
    "image_mean": settings["image_mean"][:],
    "image_std": settings["image_std"][:],
  }
  # Only exercise marker expansion. No checkpoint vocabulary or chat template is required.
  words = ["<pad>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "x"]
  tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)})),
    pad_token=words[0],
    additional_special_tokens=words[1:-1],
    padding_side="left",
  )
  processor = Qwen2_5_VLProcessor(
    image_processor=Qwen2VLImageProcessor(**options),
    video_processor=Qwen2VLVideoProcessor(**options, cap_pixels_per_frame=True),
    tokenizer=tokenizer,
  )
  generator = torch.Generator().manual_seed(572)
  images = [
    torch.randint(256, (3, h, w), generator=generator, dtype=torch.uint8)
    for h, w in ((84, 140), (137, 83), (112, 56))
  ]
  videos = [
    torch.randint(256, (n, 3, h, w), generator=generator, dtype=torch.uint8)
    for n, h, w in ((5, 56, 84), (4, 84, 84))
  ]
  image, video = (words[1] + t + words[2] for t in words[3:5])
  batch = processor(
    text=[image + image + video + "x", image + video + "x"],
    # Keep the pixel reference independent even if preprocessing writes in place.
    images=[x.clone() for x in images],
    videos=[x.clone() for x in videos],
    text_kwargs={"padding": True, "return_tensors": "pt"},
    videos_kwargs={
      "video_metadata": [
        VideoMetadata(total_num_frames=len(v), fps=2 / s)
        for v, s in zip(videos, seconds, strict=True)
      ]
    },
  )
  mean = torch.tensor(settings["image_mean"])[:, None, None]
  std = torch.tensor(settings["image_std"])[:, None, None]
  for key, clips in (("pixel_values", [x[None] for x in images]), ("pixel_values_videos", videos)):
    rows = []
    for frames in clips:
      if frames.shape[-2:] == (137, 83):
        frames = torch.nn.functional.interpolate(
          frames, size=(140, 84), mode="bicubic", align_corners=False, antialias=True
        )
      frames = (frames.float() / 255 - mean) / std
      n, _, height, width = frames.shape
      for t in range(0, n, 2):
        pair = frames[[t, min(t + 1, n - 1)]].transpose(0, 1)
        for y in range(0, height, 28):
          for x in range(0, width, 28):
            for dy, dx in ((0, 0), (0, 14), (14, 0), (14, 14)):
              rows.append(pair[:, :, y + dy : y + dy + 14, x + dx : x + dx + 14].flatten())
    actual = batch.get(key)
    expected = torch.stack(rows)
    if (
      not isinstance(actual, torch.Tensor)
      or actual.shape != expected.shape
      or actual.dtype != torch.float32
      or not torch.allclose(actual, expected, rtol=0, atol=1e-6)
    ):
      raise ValueError(f"unexpected Qwen2.5-VL preprocessor {key}")
  ids = batch.get("input_ids")
  if (
    not isinstance(ids, torch.Tensor)
    or ids.dtype != torch.long
    or not ((ids >= 0) & (ids < len(words))).all()
  ):
    raise ValueError("unexpected Qwen2.5-VL preprocessor input_ids")
  # Marker IDs from the pinned tokenizer_config.json, independent of the parent config.
  batch["input_ids"] = torch.tensor([0, 151652, 151653, 151655, 151656, 7])[ids]
  return batch


def qwen_vl_batch(
  config: dict,
  *,
  seconds_per_grid: tuple[float, float] = (0.5, 1.0),
  preprocessor: dict | None = None,
) -> dict:
  """Probe three images and two videos across two left-padded Qwen2.5-VL prompts."""
  import torch
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers import Qwen2_5_VLForConditionalGeneration

  cfg, vision, text = _qwen_vl_config(config)
  start, end = cfg.vision_start_token_id, cfg.vision_end_token_id
  markers = (cfg.image_token_id, cfg.video_token_id)
  ids_used = (start, end, *markers, 7)
  if len(set(ids_used)) != 5 or any(
    type(i) is not int or not 0 <= i < text.vocab_size for i in ids_used
  ):
    raise ValueError("invalid Qwen2.5-VL batch markers")
  if len(seconds_per_grid) != 2 or any(
    type(v) not in (int, float) or not 0 < v <= torch.finfo(torch.float32).max
    for v in (*seconds_per_grid, vision.tokens_per_second)
  ):
    raise ValueError("invalid Qwen2.5-VL video time intervals")
  # The processor hands FP32 seconds to the model. Round before scaling or
  # flooring near an integer tick can move an entire group by one position.
  seconds = torch.tensor(seconds_per_grid, dtype=torch.float32)
  intervals = (seconds * float(vision.tokens_per_second)).tolist()
  if seconds.eq(0).any() or any(not 0 < dt < math.inf for dt in intervals):
    raise ValueError("invalid Qwen2.5-VL FP32 video time intervals")
  patch, temporal, merge = vision.patch_size, vision.temporal_patch_size, vision.spatial_merge_size
  if type(patch) is not int or type(temporal) is not int or min(patch, temporal, merge) <= 0:
    raise ValueError("invalid Qwen2.5-VL patch or merge size")
  window = vision.window_size // (patch * merge)
  if window < 1 or vision.out_hidden_size != text.hidden_size:
    raise ValueError("invalid Qwen2.5-VL vision window or projector")

  # Shapes are (temporal groups, merged rows, merged columns). Equal areas hide swaps.
  layouts = ([(1, 3, 5), (1, 5, 3), (1, 4, 2)], [(3, 2, 3), (2, 3, 3)])
  windows = [_vision_windows(items, window, merge) for items in layouts]
  orders = [torch.tensor(order) for order, _, _ in windows]
  grids = [torch.tensor([[t, h * merge, w * merge] for t, h, w in items]) for items in layouts]
  sizes = [[math.prod(item) for item in items] for items in layouts]
  spans: list[list[list[int]]] = [[], []]
  ids = torch.full((2, 55), 7, dtype=torch.long)
  mask = torch.ones_like(ids)
  mask[1, :24] = 0
  expected = torch.zeros(3, 2, 55, dtype=torch.long)
  following, times = [], []
  for row, sequence in enumerate((((0, 0), (0, 1), (1, 0)), ((0, 2), (1, 1)))):
    index, logical = 24 * row, 0
    for kind, item in sequence:
      frames, height, width = layouts[kind][item]
      ids[row, index] = start
      expected[:, row, index] = logical
      index += 1
      logical += 1
      spans[kind].append([row, index, index + sizes[kind][item]])
      interval = intervals[row] if kind else 1
      if interval * (frames - 1) + logical >= text.max_position_embeddings:
        raise ValueError("video time exceeds the text context")
      time = [logical + math.floor(t * interval) for t in range(frames)]
      if kind:
        times.append(time)
      for stamp in time:
        for y in range(height):
          for x in range(width):
            ids[row, index] = markers[kind]
            expected[:, row, index] = torch.tensor([stamp, logical + y, logical + x])
            index += 1
      logical = max(time[-1] + 1, logical + height, logical + width)
      ids[row, index] = end
      expected[:, row, index] = logical
      index += 1
      logical += 1
    expected[:, row, index] = logical
    following.append(logical + 1)
  if max(56, max(following) + 1) > text.max_position_embeddings:
    raise ValueError("batch continuation exceeds the text context")

  text._attn_implementation = "eager"
  with torch.device("meta"):
    parent: Any = Qwen2_5_VLForConditionalGeneration(cfg).eval().bfloat16()
  media = {
    "image_grid_thw": grids[0].clone(),
    "video_grid_thw": grids[1].clone(),
    "second_per_grid_ts": seconds,
    "mm_token_type_ids": (ids == markers[0]).long() + 2 * (ids == markers[1]).long(),
  }
  if preprocessor is None:
    pixels = [
      torch.empty(
        sum(parts) * merge**2,
        vision.in_channels * temporal * patch**2,
        dtype=torch.bfloat16,
        device="meta",
      )
      for parts in sizes
    ]
  else:
    batch = _qwen_vl_raw_batch(preprocessor, vision, seconds_per_grid)
    ids[mask == 0] = 0
    for key, want in dict(media, input_ids=ids, attention_mask=mask).items():
      value = batch.get(key)
      if (
        not isinstance(value, torch.Tensor)
        or value.dtype != want.dtype
        or not torch.equal(value, want)
      ):
        raise ValueError(f"unexpected Qwen2.5-VL preprocessor {key}")
    ids, mask = batch["input_ids"], batch["attention_mask"]
    media = {k: batch[k] for k in media}
    pixels = [batch[k].to("meta", torch.bfloat16) for k in ("pixel_values", "pixel_values_videos")]
  prepare = parent._prepare_position_ids_for_generation
  pos = prepare(ids, dict(attention_mask=mask, **media))
  if pos.shape != (4, 2, 55) or pos.dtype != torch.long:
    raise ValueError("unexpected Qwen2.5-VL generation positions")
  for row in range(2):
    if not torch.equal(pos[0, row, 24 * row :], torch.arange(55 - 24 * row)):
      raise ValueError(f"unexpected Qwen2.5-VL text positions in row {row}")
    want, actual = expected[:, row], pos[1:, row]
    difference = ((want != actual) & mask[row].bool()).nonzero()
    if difference.numel():
      axis, col = difference[0].tolist()
      raise ValueError(
        f"Qwen2.5-VL positions row {row} column {col} axis {axis} expected {want[axis, col].item()}, observed {actual[axis, col].item()}"
      )

  # Bind each split to the actual tower output, including the order within equal-sized pairs.
  tower = parent.model.visual
  projected, features, parts = [], [], []
  gathers, blocks = [[], []], [0, 0]
  masks = [(ids == token).unsqueeze(-1) for token in markers]
  calls = rotations = layers = 0
  views, sources = {}, []

  def vision_input(_, args, kwargs):
    i = len(features)
    if i >= 2 or args[0] is not pixels[i] or not torch.equal(kwargs["grid_thw"], grids[i]):
      raise ValueError("unexpected Qwen2.5-VL pixel owner or grid")
    views.clear()
    sources.clear()

  def patch_projection(_, args, out):
    if views.get(args[0]) is not pixels[len(features)] or args[0].shape[1:] != (
      vision.in_channels,
      temporal,
      patch,
      patch,
    ):
      raise ValueError("unexpected Qwen2.5-VL patch order")
    sources.append(out)

  def spatial(_, args):
    view = len(features)
    coords = torch.tensor(
      [
        (row * merge + y, col * merge + x)
        for frames, height, width in layouts[view]
        for _ in range(frames)
        for row in range(height)
        for col in range(width)
        for y in range(merge)
        for x in range(merge)
      ]
    )
    if (
      len(gathers[view]) != 1
      or views.get(args[0]) is not gathers[view][0]
      or len(args) != 2
      or not isinstance(args[1], torch.Tensor)
      or args[1].dtype != torch.long
      or not torch.equal(args[1], coords)
    ):
      raise ValueError("unexpected Qwen2.5-VL patch positions")
    return args[0], args[1].to(args[0].device)

  def attention(_, args, kwargs, *, index):
    view = len(features)
    _, local, full = windows[view]
    boundaries = full if index in vision.fullatt_block_indexes else local
    if index != blocks[view] or kwargs["cu_seqlens"].tolist() != boundaries:
      raise ValueError(f"unexpected Qwen2.5-VL window boundaries in view {view} block {index}")
    tables = kwargs.get("position_embeddings") or ()
    if (
      len(gathers[view]) != 3
      or len(tables) != 2
      or any(views.get(t) is not g for t, g in zip(tables, gathers[view][1:]))
      or (views.get(args[0]) is not gathers[view][0] if not index else args[0] is not track.hidden)
    ):
      raise ValueError(f"unexpected Qwen2.5-VL block {index} patch or rotary order")
    blocks[view] += 1

  def merge_norm(_, args, out):
    if args[0] is not track.hidden:
      raise ValueError("unexpected Qwen2.5-VL merge source")
    track.normalized = out

  def merge_output(_, args, out):
    if (
      track.normalized is None
      or views.get(args[0]) is not track.normalized
      or args[0].shape != (sum(sizes[len(features)]), vision.hidden_size * merge**2)
    ):
      raise ValueError("unexpected Qwen2.5-VL merge rows")
    projected.append(out)

  def decoder(_, args, kwargs):
    nonlocal calls
    if kwargs["position_ids"] is not positions or kwargs["attention_mask"] is not padding:
      raise ValueError("unexpected Qwen2.5-VL decoder positions or mask")
    if track.count != 2 or kwargs["inputs_embeds"] is not track.merged:
      raise ValueError("unexpected Qwen2.5-VL decoder media owner")
    calls += 1

  def text_rotary(_, args, out):
    nonlocal rotations
    expected_ids = track.axes if calls == 1 else positions
    if expected_ids is None or args[1] is not expected_ids or args[0] is not track.merged:
      raise ValueError("unexpected Qwen2.5-VL decoder rotary positions")
    track.tables = out
    rotations += 1

  def first_layer(_, args, kwargs):
    nonlocal layers
    if args[0] is not track.merged or kwargs.get("position_embeddings") is not track.tables:
      raise ValueError("unexpected Qwen2.5-VL decoder layer input")
    layers += 1

  class MediaInsertion(TorchDispatchMode):
    count = 0
    merged = joined = slot = None
    hidden = normalized = axes = tables = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      i = self.count
      view = len(features)
      if func is torch.ops.aten.view.default and view < 2 and args[0].is_meta:
        views[out] = args[0]
      if (
        func is torch.ops.aten.slice.Tensor
        and args[0] is positions
        and args[1:3] == (0, 1)
        and out.shape == (3, 2, 55)
      ):
        self.axes = out
      if func is torch.ops.aten.index.Tensor and view < 2 and args[0].is_meta:
        tensor, indices = args
        if tensor.ndim == 3 and tensor.shape[:2] == (sum(sizes[view]), merge**2):
          if len(indices) != 1 or indices[0] is None or not torch.equal(indices[0], orders[view]):
            raise ValueError("unexpected Qwen2.5-VL vision window order")
          n = len(gathers[view])
          source = views.get(tensor)
          if n == 0:
            source = views.get(source)  # Flatten the output of the patch convolution.
          if n >= len(sources) or source is not sources[n]:
            raise ValueError("unexpected Qwen2.5-VL patch window source")
          gathers[view].append(out)
        elif view < len(projected) and tensor is projected[view]:
          if (
            len(gathers[view]) != 3
            or blocks[view] != vision.depth
            or len(indices) != 1
            or indices[0] is None
            or not torch.equal(indices[0], orders[view].argsort())
          ):
            raise ValueError("unexpected Qwen2.5-VL inverse window order")
          features.append(out)
      if (
        func is torch.ops.aten.split_with_sizes.default
        and len(parts) < len(features)
        and args[0] is features[len(parts)]
      ):
        if list(args[1]) != sizes[len(parts)]:
          raise ValueError("unexpected Qwen2.5-VL media owner split")
        parts.append(out)
      elif func is torch.ops.aten.cat.default and i < len(parts):
        if len(args[0]) == len(parts[i]) and all(
          a is b for a, b in zip(args[0], parts[i], strict=True)
        ):
          self.joined = out
      elif (
        func is torch.ops.aten._to_copy.default
        and i < 2
        and args[0].device.type == "cpu"
        and args[0].dtype == torch.bool
      ):
        if torch.equal(args[0], masks[i]):
          self.slot = out
      elif func is torch.ops.aten.masked_scatter.default:
        if (
          i >= 2
          or args[2] is not self.joined
          or args[1] is not self.slot
          or args[0] is not self.merged
        ):
          raise ValueError("unexpected Qwen2.5-VL media owner or placeholder mask")
        self.count += 1
        self.merged = out
        self.joined = self.slot = None
      return out

  track = MediaInsertion()
  tower.register_forward_pre_hook(vision_input, with_kwargs=True)
  tower.patch_embed.proj.register_forward_hook(patch_projection)
  tower.rotary_emb.register_forward_pre_hook(spatial)
  tower.rotary_emb.register_forward_hook(lambda _, a, out: sources.extend(out))
  for index, block in enumerate(tower.blocks):
    block.register_forward_pre_hook(partial(attention, index=index), with_kwargs=True)
    block.register_forward_hook(lambda _, a, out: setattr(track, "hidden", out))
  tower.merger.ln_q.register_forward_hook(merge_norm)
  tower.merger.mlp.register_forward_hook(merge_output)
  language = parent.model.language_model
  language.embed_tokens.register_forward_hook(lambda _, a, out: setattr(track, "merged", out))
  language.register_forward_pre_hook(decoder, with_kwargs=True)
  language.rotary_emb.register_forward_hook(text_rotary)
  language.layers[0].register_forward_pre_hook(first_layer, with_kwargs=True)
  logits, cache_bytes = [], []
  with torch.no_grad(), track:
    positions, padding = pos.to("meta"), mask.to("meta")
    out = parent(
      input_ids=ids,
      position_ids=positions,
      attention_mask=padding,
      **media,
      pixel_values=pixels[0],
      pixel_values_videos=pixels[1],
      use_cache=True,
    )
    for step in (0, 1):
      if step:
        extended = torch.nn.functional.pad(mask, (0, 1), value=1)
        next_pos = prepare(ids[:, -1:], {"cache": out.cache, "attention_mask": extended})[:, :, -1:]
        if next_pos.tolist() != [[[p] for p in following]]:
          raise ValueError("unexpected Qwen2.5-VL continuation positions")
        positions, padding = next_pos.to("meta"), extended.to("meta")
        out = parent(
          input_ids=ids[:, -1:],
          position_ids=positions,
          attention_mask=padding,
          cache=out.cache,
          use_cache=True,
        )
      shape = (2, text.num_key_value_heads, 55 + step, text.hidden_size // text.num_attention_heads)
      states = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
      if len(states) != 2 * text.num_hidden_layers or any(
        t.shape != shape or t.dtype != torch.bfloat16 for t in states
      ):
        raise ValueError("unexpected Qwen2.5-VL batch cache")
      if not calls == rotations == layers == step + 1 or out.logits.shape != (
        2,
        1 if step else 55,
        text.vocab_size,
      ):
        raise ValueError("unexpected Qwen2.5-VL batch decoder output")
      logits.append(list(out.logits.shape))
      cache_bytes.append(sum(t.nbytes for t in states))
  return {
    "image_spans": spans[0],
    "video_spans": spans[1],
    "video_positions": times,
    "next_positions": following,
    "logits": logits,
    "cache_bytes": cache_bytes,
  }


def _trace_conditions(graph: GraphIR) -> dict:
  return {
    "config_sha256": graph.model.config_sha256,
    "component": graph.model.component,
    "mode": graph.trace.mode,
    "granularity": graph.trace.granularity,
    "batch_size": graph.trace.batch_size,
    "seq_len": graph.trace.seq_len,
    "cache_len": graph.trace.cache_len,
    "fold_layers": graph.trace.fold_layers,
    "dtype": graph.model.dtype,
  }


def sdpa_work(graph: GraphIR) -> dict:
  """Report matched dense attention work separately from explicit operators."""
  counts = {"match": 0, "mismatch": 0, "unknown": 0}
  traced: Counter[str] = Counter()
  expanded: Counter[str] = Counter()
  rows = []
  paths = None
  for node in graph.nodes:
    if node.kind != "op" or node.op != "aten.scaled_dot_product_attention.default":
      continue
    recorded = node.flops if "flops" in node.model_fields_set else None
    row: dict[str, Any] = arithmetic.sdpa(node)
    if row["status"] == "match":
      if paths is None:
        paths = _Paths(graph)
      if not _bound_operator_inputs(paths, node):
        row = {"status": "unknown", "reason": "unverified_sdpa_input"}
    row.update(node_id=node.id, recorded_flops=recorded)
    counts[row["status"]] += 1
    if row["status"] == "match" and node.repeat_count:
      row["expanded"] = {k: v * node.repeat_count for k, v in row["traced"].items()}
      traced.update(row["traced"])
      expanded.update(row["expanded"])
    rows.append(row)
  return {
    **_trace_conditions(graph),
    "counts": counts,
    "traced": dict(traced),
    "expanded": dict(expanded),
    "rows": rows,
  }


def _bound_operator_input(paths: _Paths, node, port: int) -> bool:
  operand = node.inputs[port]
  if operand.role == "activation":
    source = paths.links.get((node.id, port))
    return source is not None and source is not node and source.kind in ("input", "op")
  # Lifted weights and constants have no activation edge.
  weight = paths.weights.get(operand.weight_id) if operand.weight_id is not None else None
  return (
    weight is not None
    and operand.source_node_id is operand.source_output_index is None
    and operand.role == ("weight" if weight.kind == "param" else weight.kind)
    and operand.dtype == weight.dtype
    and operand.shape == weight.shape
  )


def _bound_operator_inputs(paths: _Paths, node) -> bool:
  return (
    len(paths.nodes) == len(paths.graph.nodes)
    and len(paths.weights) == len(paths.graph.weights)
    and all(_bound_operator_input(paths, node, i) for i in range(len(node.inputs)))
  )


def _operator_report(graph: GraphIR, *, elementwise_only: bool) -> dict:
  from llm_dag_tracer.schema import tensor_numel

  operations = arithmetic.ELEMENTWISE
  require_inputs = arithmetic.BIASED | {
    "aten.add_.Tensor",
    "aten.layer_norm.default",
    "aten.softmax.int",
    "aten.gelu.default",
    "aten.silu.default",
    "aten.sigmoid.default",
    "aten.relu.default",
    "aten.tanh.default",
    "aten.softplus.default",
  }
  if not elementwise_only:
    operations = (
      set(arithmetic.BINARY)
      | arithmetic.REDUCTIONS
      | arithmetic.UNARY_AND_NORMS
      | arithmetic.BIASED
      | {"aten.scatter_add_.default"}
    )
  counts = {"counted": 0, "non_floating": 0, "unknown": 0, "already_counted": 0}
  traced_other: Counter[str] = Counter()
  expanded_other: Counter[str] = Counter()
  rows = []
  traced = expanded = 0
  sources = {n.id: n for n in graph.nodes}
  paths = None
  for node in graph.nodes:
    if node.kind != "op" or node.op not in operations:
      continue
    if len(node.inputs) == 2 and (node.op in arithmetic.LINEAR or node.op in arithmetic.CONV1D):
      continue
    destination = None
    if node.op in ("aten.add_.Tensor", "aten.div_.Tensor") and node.inputs:
      candidate = sources.get(node.inputs[0].source_node_id or "")
      if candidate is not None and candidate.kind == "op":
        destination = candidate
    if node.op == "aten.scatter_add_.default":
      if not node.outputs or not node.outputs[0].dtype.startswith(("float", "bfloat")):
        continue
      try:
        indexed_attention.check_compaction(graph, sources, node)
        result = "requires_binary_attention_mask"
      except ValueError:
        result = "unverified_compaction"
    else:
      result = arithmetic.count(node, destination=destination)
      if isinstance(result, tuple) and node.op in require_inputs:
        if paths is None:
          paths = _Paths(graph)
        if not _bound_operator_inputs(paths, node) or (
          destination is not None and not _bound_operator_inputs(paths, destination)
        ):
          result = f"unverified_{node.op.split('.')[1]}_input"
    if isinstance(result, str):
      status = result if result in counts else "unknown"
      value, other = (0 if status == "non_floating" else None), {}
    else:
      value, other = result
      status = "counted" if value is not None else "unknown"
    counts[status] += 1
    total = None
    if value is not None and node.repeat_count is not None:
      total = value * node.repeat_count
      traced += value
      expanded += total
    row = {
      "node_id": node.id,
      "op": node.op,
      "status": status,
      "traced_flops": value,
      "expanded_flops": total,
    }
    if status == "unknown":
      row["reason"] = result if isinstance(result, str) else "data_dependent_softplus"
      if row["reason"] == "data_dependent_softplus" and node.repeat_count:
        # Reuse beta*x for the threshold and the exponential. Only the
        # nonlinear branch divides by beta. Omit both identity scalings.
        scale = read_json_unique(node.attrs.get("arg_1", "1")) != 1
        n = other["comparisons"]
        row["softplus_bounds"] = {
          mode: {
            "scalar_flops": [size, 2 * size] if scale else [0, 0],
            "exp": [0, size],
            "log1p": [0, size],
          }
          for mode, size in (("traced", n), ("expanded", n * node.repeat_count))
        }
    if result == "requires_binary_attention_mask" and node.repeat_count:
      # Padded and repeated indices still add once per source element.
      size = tensor_numel(node.inputs[2].shape)
      row["if_binary_attention_mask"] = {
        "traced_flops": size,
        "expanded_flops": size * node.repeat_count,
      }
    if other and node.repeat_count is not None:
      scaled = {k: v * node.repeat_count for k, v in other.items()}
      traced_other.update(other)
      expanded_other.update(scaled)
      row.update(traced_other=other, expanded_other=scaled)
    rows.append(row)
  report = {
    **_trace_conditions(graph),
    "counts": counts,
    "traced_subtotal": traced,
    "expanded_subtotal": expanded,
    "rows": rows,
  }
  if not elementwise_only:
    report.update(traced_other=dict(traced_other), expanded_other=dict(expanded_other))
  return report


def elementwise_flops(graph: GraphIR) -> dict:
  """Audit explicit ATen additions and products separately from the MAC counters."""
  return _operator_report(graph, elementwise_only=True)


def operator_work(graph: GraphIR) -> dict:
  """Audit visible arithmetic, including explicit additions and products."""
  return _operator_report(graph, elementwise_only=False)


def compare_flops(reference: dict, component: dict, mode: str) -> dict:
  """Compare expanded FLOPs only for the same task and concrete trace boundaries."""
  trace = next((t for t in component["traces"] if t["mode"] == mode), {})
  compute = trace.get("compute", {})
  conditions = {
    "component": component["id"],
    "resolved_class": component.get("resolved_class"),
    "coverage": compute.get("coverage"),
    "flops_per_mac": compute.get("flops_per_mac"),
  }
  for key in (
    "mode",
    "batch_size",
    "seq_len",
    "cache_len",
    "dtype",
    "granularity",
    "inputs",
    "outputs",
  ):
    conditions[key] = trace.get(key)
  if "pooling" in component or "pooling" in reference:
    conditions["pooling"] = component.get("pooling")
  missing = [k for k, v in conditions.items() if v is None or reference.get(k) is None]
  for key in ("inputs", "outputs"):
    for boundary in (conditions[key], reference.get(key)):
      if (
        not isinstance(boundary, list)
        or not boundary
        or any(
          not isinstance(t, dict)
          or not t.get("name")
          or not t.get("dtype")
          or not isinstance(t.get("shape"), list)
          or any(type(d) is not int or d < 0 for d in t["shape"])
          for t in boundary
        )
      ):
        missing.append(key)
  different = [
    k
    for k, v in conditions.items()
    if type(v) is not type(reference.get(k)) or reference.get(k) != v
  ]
  if conditions["coverage"] != "complete":
    different.append("coverage")
  expected, observed = reference.get("full_flops"), compute.get("full_flops")
  if missing or any(type(v) is not int or not 0 <= v < 2**64 for v in (expected, observed)):
    status = "unknown"
  elif different:
    status = "scope_mismatch"
  else:
    status = "match" if expected == observed else "mismatch"
  return {
    "status": status,
    "conditions": sorted(set(missing or different)),
    "expected": expected,
    "observed": observed,
    "unit": "FLOPs",
  }


def diffusers_inventory(snapshot: Path, graphs: list[GraphIR], files: dict[str, str]) -> dict:
  """Compare the traced SD 1.x or FLUX model components with pinned full-depth modules."""
  import torch
  from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
  from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
  from diffusers.models.unets.unet_2d_condition import UNet2DConditionModel
  from transformers import CLIPTextModel, T5EncoderModel

  def pinned(name):
    path = snapshot / name
    if not path.is_file():
      raise ValueError(f"Missing pipeline file {name}")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != files.get(name):
      raise ValueError(f"Unpinned or changed pipeline file {name}")
    return read_json_unique(raw)

  index = pinned("model_index.json")
  roles = {"text_encoder": CLIPTextModel, "vae": AutoencoderKL}
  if index.get("_class_name") == "StableDiffusionPipeline":
    roles["unet"] = UNet2DConditionModel
  elif index.get("_class_name") == "FluxPipeline":
    roles.update(text_encoder_2=T5EncoderModel, transformer=FluxTransformer2DModel)
  else:
    raise ValueError("Unsupported model_index.json pipeline")
  expected = {}
  for role, cls in roles.items():
    library = "transformers" if role.startswith("text_encoder") else "diffusers"
    if index.get(role) != [library, cls.__name__]:
      raise ValueError(f"Missing or incompatible {role} in model_index.json")
    config = pinned(f"{role}/config.json")
    with torch.device("meta"):
      if library == "transformers":
        model = cls(cls.config_class.from_dict(config))
        model.tie_weights()
      else:
        model = cls.from_config(config)
    counts = {role: sum(p.numel() for p in model.parameters())}
    if role == "vae":
      # Partition the single upstream VAE by ownership, including both quantization projections.
      encoder = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith(("encoder.", "quant_conv."))
      )
      counts = {"vae_encoder": encoder, "vae_decoder": counts["vae"] - encoder}
    for component, count in counts.items():
      expected[component] = {"class": type(model).__name__, "parameters": count}

  observed = {}
  for ir in graphs:
    component = ir.model.component
    if component in observed:
      raise ValueError(f"Duplicate component {component}")
    observed[component] = {
      "class": ir.model.resolved_class,
      "parameters": ir.summary.full_param_count,
    }
  differences = sorted(
    k for k in expected.keys() | observed.keys() if expected.get(k) != observed.get(k)
  )
  return {
    "status": "mismatch" if differences else "match",
    "differences": differences,
    "expected": expected,
    "observed": observed,
  }


def task_status(config: dict, item: dict, task: str, *, pin: dict | None = None) -> str:
  """Check a text task against the resolved class and both sides of prefill."""
  component = item.get("id", "text")
  if component != "text" and (component, task) != ("text_encoder", "encoder"):
    return "mismatch"
  cls = item.get("resolved_class")
  traces = [t for t in item["traces"] if t["mode"] == "prefill"]
  if not cls or not traces:
    return "unknown"
  if pin and (task != pin["name"] or cls != pin["resolved_class"]):
    return "mismatch"
  scope, prefix = _config_scope(config, component)
  width = labels = None
  if task in ("encoder", "embedding"):
    for key in _declarations(config, prefix)["hidden_size"][1:]:
      value = scope.get(key)
      if value is not None:
        if type(value) is not int or value <= 0 or width not in (None, value):
          return "mismatch"
        width = value
  elif task in ("classifier", "reranker"):
    labels = declared_label_count(scope, prefix + "/")
  if task == "reranker" and labels not in (None, 1):
    return "mismatch"
  contracts = {
    "encoder": ("Model", "last_hidden_state", 3, width),
    "embedding": ("Model", "sentence_embedding", 2, width),
    "masked_lm": ("ForMaskedLM", "logits", 3, scope.get("vocab_size")),
    "classifier": ("ForSequenceClassification", "logits", 2, labels),
    "reranker": ("ForSequenceClassification", "logits", 2, 1),
  }
  if task not in contracts:
    raise ValueError("unknown task")
  suffix, role, rank, width = contracts[task]
  # BART exposes get_encoder() while T5 uses its standalone encoder wrapper.
  # The parent can share the output width and the generic Model suffix.
  if component == "text_encoder" and scope.get("model_type") in _TEXT_ENCODERS:
    expected = _TEXT_ENCODERS[scope["model_type"]]
    if cls != expected:
      return "mismatch"
  elif not cls.endswith(suffix):
    return "mismatch"
  incomplete = width is None or (task == "reranker" and labels is None)
  for trace in traces:
    # A pooled vector or classification score has no sequence axis. Validate
    # the original token and mask tensors even when the output width agrees.
    axes = [trace.get("batch_size"), trace.get("seq_len")]
    inputs = trace.get("inputs", [])
    outputs = trace.get("outputs", [])
    names = {t["name"] for t in inputs}
    if len(names) != len(inputs) or not names <= {"input_ids", "attention_mask"}:
      return "mismatch"
    if len(outputs) > 1 or (outputs and outputs[0]["name"] != role):
      return "mismatch"
    if len(inputs) < 2 or not outputs or None in axes:
      incomplete = True
    for tensors, shape, dtypes in (
      (inputs, axes, ("int64",)),
      (outputs, [*axes[: rank - 1], width], ("float16", "bfloat16", "float32", "float64")),
    ):
      for tensor in tensors:
        if tensor["dtype"] not in dtypes or len(tensor["shape"]) != len(shape):
          return "mismatch"
        for observed, expected in zip(tensor["shape"], shape, strict=True):
          if observed == -1:
            incomplete = True
          elif expected is not None and observed != expected:
            return "mismatch"
  if task == "embedding":
    if not item.get("pooling"):
      return "unknown"
    if pin and item["pooling"] != pin["pooling"]:
      return "mismatch"
  return "unknown" if incomplete else "match"


def _pinned_inventory(header: bytes | Path, lock: dict, component: str) -> dict:
  """Bind the index or archived header before comparing any tensor geometry."""
  spec = lock.get("header")
  if not isinstance(spec, dict) or not re.fullmatch("[0-9a-f]{64}", str(spec.get("sha256"))):
    raise ValueError("missing or wrong pinned header digest")
  if spec.get("component") != component:
    raise ValueError("header component mismatch")
  for key in ("model_id", "revision"):
    if key in spec and spec[key] != lock[key]:
      raise ValueError(f"header {key} mismatch")
  expected = spec.get("tensors")
  if not isinstance(expected, dict) or not expected:
    raise ValueError("expected stored tensor inventory")
  for tensor in expected.values():
    if not (
      isinstance(tensor, list)
      and len(tensor) == 2
      and isinstance(tensor[0], list)
      and all(type(i) is int and i >= 0 for i in tensor[0])
      and isinstance(tensor[1], str)
    ):
      raise ValueError("invalid tensor inventory")
  names = spec.get("buffers", [])
  if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
    raise ValueError("invalid buffer names")
  aliases, buffers = spec.get("aliases"), set(names)
  if "shards" in spec:
    from llm_dag_tracer.repo_probe import read_indexed_safetensors

    if not isinstance(header, Path) or not header.name.endswith(".safetensors.index.json"):
      raise ValueError("expected a Safetensors index path")
    if not isinstance(spec["shards"], dict) or not spec["shards"]:
      raise ValueError("expected a pinned shard set")
    digests = {}
    for name, pin in spec["shards"].items():
      if not isinstance(pin, dict) or pin.get("revision") != lock["revision"]:
        raise ValueError(f"wrong shard revision for {name}")
      if pin.get("model_id", lock["model_id"]) != lock["model_id"]:
        raise ValueError(f"wrong shard model_id for {name}")
      if not re.fullmatch("[0-9a-f]{64}", str(pin.get("sha256"))):
        raise ValueError(f"invalid shard digest for {name}")
      digests[name] = pin["sha256"]
    archive = read_indexed_safetensors(header, index_sha256=spec["sha256"], shard_digests=digests)
    checkpoint = _compare_inventory(archive.tensors, expected, aliases, buffers)
    checkpoint["shards"] = archive.parsed_shards
    if (
      archive.index_total_size is not None
      and archive.index_total_size != checkpoint["storage_bytes"]
    ):
      checkpoint["index_total_size"] = archive.index_total_size
      # This ratio describes the index arithmetic, never the mixed storage dtypes.
      elements = sum(row["param_count"] for row in checkpoint["dtype_breakdown"])
      if not checkpoint["issues"] and elements and archive.index_total_size > 0:
        width, remainder = divmod(archive.index_total_size, elements)
        if not remainder:
          checkpoint["index_bytes_per_element"] = width
    return checkpoint

  if isinstance(header, Path):
    from llm_dag_tracer.repo_probe import _MAX_SAFETENSORS_HEADER_BYTES

    if header.suffix == ".safetensors" or header.name.endswith(".safetensors.index.json"):
      raise ValueError("expected archived JSON header or pinned shards")
    with header.open("rb") as file:
      header = file.read(_MAX_SAFETENSORS_HEADER_BYTES + 1)
  if hashlib.sha256(header).hexdigest() != spec["sha256"]:
    raise ValueError("wrong pinned header digest")
  return compare_header(header, expected, aliases=aliases, buffers=buffers)


def _qwen3_next_mtp(cfg: dict, mtp: dict) -> dict | None:
  """Consume the exact set of stored tensors for one vLLM-style predictor."""
  from llm_dag_tracer.schema import normalize_safetensors_dtype, tensor_numel

  declared = cfg.get("num_nextn_predict_layers", 0)
  if not mtp and type(declared) is int and declared == 0:
    return None
  depth = cfg.get("num_nextn_predict_layers", 1)
  dtype = cfg.get("dtype", cfg.get("torch_dtype"))
  if (
    cfg.get("architectures") != ["Qwen3NextForCausalLM"]
    or type(depth) is not int
    or depth != 1
    or type(cfg.get("decoder_sparse_step")) is not int
    or cfg["decoder_sparse_step"] != 1
    or cfg.get("mlp_only_layers") != []
    or cfg.get("attention_bias", False) is not False
    or cfg.get("quantization_config") is not None
    or cfg.get("tie_word_embeddings") is not False
    or dtype != "bfloat16"
    or cfg.get("torch_dtype", dtype) != dtype
  ):
    raise ValueError("unsupported Qwen3 Next MTP scope")
  dims = [
    cfg.get(k, 0)
    for k in (
      "hidden_size",
      "head_dim",
      "num_attention_heads",
      "num_key_value_heads",
      "num_experts",
      "moe_intermediate_size",
      "shared_expert_intermediate_size",
    )
  ]
  if any(type(x) is not int or x <= 0 for x in dims):
    raise ValueError("invalid Qwen3 Next MTP dimensions")
  h, d, q, kv, n, width, shared = dims
  top = cfg.get("num_experts_per_tok")
  if q % kv or type(top) is not int or not 0 < top <= n:
    raise ValueError("invalid Qwen3 Next MTP head grouping or routing")
  count = len(mtp)
  elements = 0

  def require(name: str, shape: list[int]) -> None:
    nonlocal elements
    key = f"mtp.{name}.weight"
    entry = mtp.pop(key, None)
    if not entry or entry[0] != shape or normalize_safetensors_dtype(entry[1]) != dtype:
      raise ValueError(f"missing or incompatible MTP tensor {key}")
    elements += tensor_numel(shape)

  require("fc", [h, 2 * h])
  for norm in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
    require(norm, [h])
  require("layers.0.input_layernorm", [h])
  require("layers.0.post_attention_layernorm", [h])
  for role in ("q", "k"):
    require(f"layers.0.self_attn.{role}_norm", [d])
  # Each query head also has an output gate. The predictor always uses full attention.
  require("layers.0.self_attn.q_proj", [2 * q * d, h])
  for role in ("k", "v"):
    require(f"layers.0.self_attn.{role}_proj", [kv * d, h])
  require("layers.0.self_attn.o_proj", [h, q * d])
  require("layers.0.mlp.gate", [n, h])
  require("layers.0.mlp.shared_expert_gate", [1, h])
  for i in range(n + 1):
    path, size = ("shared_expert", shared) if i == n else (f"experts.{i}", width)
    for role in ("gate", "up"):
      require(f"layers.0.mlp.{path}.{role}_proj", [size, h])
    require(f"layers.0.mlp.{path}.down_proj", [h, size])
  if mtp:
    raise ValueError(f"unexpected MTP tensor {min(mtp)}")
  return {"tensors": count, "elements": elements, "storage_bytes": tensor_bytes([elements], dtype)}


def _locked_text_class(
  cfg: dict, scope: dict, prefix: str, doc: dict, item: dict, task: str | None
) -> dict | None:
  """Resolve a declared head independently of the archive's class and architecture list."""
  from transformers.models.auto import modeling_auto as mappings

  names = scope.get("architectures")
  if not names:
    return None
  if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
    raise ValueError(f"invalid {prefix}/architectures")
  family = scope.get("model_type")
  base = mappings.MODEL_MAPPING_NAMES.get(family)
  causal = mappings.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(family)
  primary = names[0]
  if primary not in (base, causal, "GPT2LMHeadModel") and not primary.endswith("ForCausalLM"):
    return None
  expected = primary
  source = f"{prefix}/architectures/0"
  if primary == causal and (
    task == "embedding"
    or (
      item.get("pooling") in ("lasttoken", "cls_token")
      and all(t["mode"] == "prefill" for t in item["traces"])
      and task_status(cfg, item, "embedding") == "match"
    )
  ):
    expected, source = base, "derived:AutoModel,pooling"
  path = f"/components/{doc['components'].index(item)}/resolved_class"
  row = _row(doc, "resolved_class", path, item.get("resolved_class"), expected, source, "class")
  if len(set(names)) != 1 or not expected or primary not in (base, causal):
    row.update(status="unsupported", reason="unresolved_task_class")
  else:
    row["mapping"] = "AutoModelForCausalLM" if expected == causal else "AutoModel"
  return row


def _representative_row(model, doc, layers, path, folded, source):
  try:
    stack, _, ranks = _decoder_layout(model, model.config.num_hidden_layers)
    labels = [framework_layer_type(block, i) for i, block in enumerate(model.get_submodule(stack))]
  except (AttributeError, TypeError, ValueError) as error:
    row = _row(doc, "representative", path, None, None, source, "indices")
    return dict(row, status="unsupported", reason="unresolved_decoder_stack", detail=str(error))
  expected = ranks if folded else list(range(len(ranks)))
  key = "representative" if folded else "index"
  observed = [layer.get(key) for layer in layers]
  row = _row(doc, "representative", path, observed or None, expected, source, "indices")
  if not layers or folded is None:
    return dict(row, status="unknown", reason="missing_layer_map")
  return _check_layer_map(doc, layers, row, labels, key)


def _check_layer_map(doc: dict, layers: list, row: dict, labels: list, key: str) -> dict:
  expected, observed, path = row["expected"], row["observed"], row["pointer"]
  indices = []
  wrong_types = {}
  missing = False
  for i, layer in enumerate(layers):
    if i < len(labels) and labels[i] is not None and layer.get("type") not in (None, labels[i]):
      wrong_types[i] = labels[i]
    if (
      i >= len(expected)
      or i in wrong_types
      or layer.get("stack") != "layers"
      or type(layer.get("index")) is not int
      or layer["index"] != i
      or type(observed[i]) is not int
      or observed[i] != expected[i]
    ):
      indices.append(i)
    for name in {"stack", "index", "type", key}:
      entry = _field_evidence(doc, f"{path}/{i}/{name}", layer.get(name))
      if entry.get("state") == "conflict":
        return dict(row, status="conflict", reason="conflicting_layer_map", indices=[i])
      missing |= (
        layer.get(name) is None or entry.get("state") != "known" or not entry.get("sources")
      )
  indices.extend(range(len(layers), len(expected)))
  if wrong_types:
    return dict(
      row, status="mismatch", reason="wrong_layer_type", indices=indices, wrong_types=wrong_types
    )
  if indices:
    return dict(row, status="mismatch", reason="wrong_representative", indices=indices)
  if None in labels:
    return dict(row, status="unsupported", reason="unresolved_layer_type")
  if missing:
    return dict(row, status="unknown", reason="missing_layer_evidence")
  return row


def _qwen4_ple_rows(doc: dict, item: dict, scope: dict, index: int) -> list[dict]:
  """The published conditional parent selects a causal text submodel."""
  import torch

  from llm_dag_tracer.causal_inventory import sparse_ple_params

  base = f"/components/{index}"
  source = "framework:AutoModelForCausalLM"
  key = "sparse_ple_params"
  path = f"{base}/parameters/{key}"
  observed = (item.get("parameters") or {}).get(key)
  try:
    from transformers import AutoModelForCausalLM

    with torch.device("meta"):
      config = CONFIG_MAPPING[scope["model_type"]].from_dict(scope)
      model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    total = sparse_ple_params(model)
  except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
    row = _row(doc, key, path, observed, None, source, "parameters")
    return [dict(row, status="unsupported", reason="unresolved_ple_tables", detail=str(error))]
  cls = type(model).__name__
  rows = []
  if scope.get("architectures") != [cls]:
    key_class = "resolved_class"
    rows.append(
      _row(doc, key_class, f"{base}/{key_class}", item.get(key_class), cls, source, "class")
    )
  if total or observed is not None:
    rows.append(_row(doc, key, path, observed, total, source, "parameters"))
  return rows


def _gemma_trace_defaults(model, doc: dict, gaps: set[str], references: dict) -> list[dict]:
  """Replay only the affected contracts, without filling in the raw declaration."""
  logits = "vocab_size" in gaps
  cache = bool(gaps & {"num_hidden_layers", "hidden_size", "num_attention_heads"})
  if not logits and not cache:
    return []
  dims = {key: row["expected"] for key, row in references.items()}
  if logits and tuple(model.get_output_embeddings().weight.shape) != (
    dims["vocab_size"],
    dims["hidden_size"],
  ):
    raise ValueError("wrong RecurrentGemma output head")
  cfg = model.config.to_dict()
  index, item = next((i, c) for i, c in enumerate(doc["components"]) if c["id"] == "text")
  rows = []
  for i, trace in enumerate(item["traces"]):
    path = f"/components/{index}/traces/{i}"
    if logits:
      rows.extend(
        r for r in _causal_rows(doc, trace, path, cfg, "") if r["field"].endswith("_output")
      )
    if cache and trace["mode"] == "decode":
      rows.extend(_cache_rows(doc, cfg, dims, dims["layer_types"], item, trace, path))
  return [
    dict(
      row,
      field="effective." + row["field"],
      source=references["hidden_size"]["source"],
      resolution="framework_default",
    )
    for row in rows
  ]


def _effective_causal_rows(model, doc: dict, declarations: list[dict]) -> list[dict]:
  """Keep the declaration unknown when the local implementation supplies the value."""
  family = model.config.model_type
  fields = {
    "phi": {"num_key_value_heads"},
    "olmo": {"norm_eps"},
    "olmoe": {"norm_eps"},
    "lfm2": {"activation"},
    "lfm2_moe": {"activation"},
    "rwkv": {"activation"},
    "bamba": {"rope_theta"},
    "falcon": {"activation", "intermediate_size", "max_position_embeddings", "rope_theta"},
  }.get(family, set())
  if family == "falcon" and model.config.alibi:
    fields -= {"max_position_embeddings", "rope_theta"}
  if family == "bamba" and not any(hasattr(b, "self_attn") for b in model.base_model.layers):
    return []
  if family == "recurrent_gemma":
    fields = {
      "hidden_size",
      "intermediate_size",
      "num_hidden_layers",
      "vocab_size",
      "activation",
      "norm_eps",
      "layer_types",
    }
    if "sliding_attention" in model.config.layer_types:
      fields.update(
        ("num_attention_heads", "num_key_value_heads", "head_dim", "rope_theta", "rope_scaling")
      )
  gaps = [
    r
    for r in declarations
    if r["field"] in fields and r["expected"] is None and r["source"] is None
  ]
  if not gaps:
    return []
  origin = "module" if family in ("lfm2", "lfm2_moe", "rwkv", "olmo") else "framework_default"
  rows = []
  try:
    references = {r["field"]: r for r in compare_framework_fields(model, doc, "text")}
    if family == "recurrent_gemma":
      rows = _gemma_trace_defaults(model, doc, {gap["field"] for gap in gaps}, references)
    reason = "unresolved_framework_field"
  except (ValueError, AttributeError, TypeError, KeyError) as error:
    references = {}
    reason = str(error)
  for gap in gaps:
    key = gap["field"]
    row = references.get(key)
    if key == "rope_scaling" and "rope_theta" in references:
      # This is a module setting. The matrix independently requires both
      # measured graph paths before crediting the effective rotation.
      pointer = gap["pointer"]
      text = next(c for c in doc["components"] if c["id"] == "text")
      observed = text.get("architecture", {}).get(key)
      params = model.config.rope_parameters
      row = _row(
        doc, key, pointer, observed, params, references["rope_theta"]["source"], "settings"
      )
      if row["status"] == "match" and any(
        not _known_field(doc, f"{pointer}/{k}", v) for k, v in params.items()
      ):
        row.update(status="unknown", reason="missing_rotary_evidence")
    if row is None:
      row = dict(gap, status="unsupported", reason=reason)
    rows.append(dict(row, field="effective." + key, resolution=origin))
  return rows


def _causal_inventory_rows(
  cfg: dict, doc: dict, item: dict, declarations: list[dict]
) -> list[dict]:
  from llm_dag_tracer.causal_inventory import (
    active_inventory,
    full_model,
    parameter_inventory,
    parameter_ownership,
    sparse_ple_params,
  )

  base = f"/components/{doc['components'].index(item)}"
  path = base + "/parameters"
  counts = item.get("parameters") or {}
  source = "framework:AutoModelForCausalLM"
  rows = []
  # Both modes share a single layer map. Neither trace can vouch for the other.
  layers = item.get("layers") or []
  flags = {layer.get("representative") is not None for layer in layers}
  proof = _field_evidence(doc, base + "/layers", layers)
  folded = next(iter(flags)) if len(flags) == 1 else None
  for i, trace in enumerate(item["traces"]):
    pointer = f"{base}/traces/{i}/folded"
    row = _row(doc, "folded", pointer, trace.get("folded"), folded, base + "/layers", "boolean")
    if len(flags) > 1:
      row.update(status="mismatch", reason="mixed_layer_folding")
    elif not layers or proof.get("state") != "known" or not proof.get("sources"):
      row.update(status="unknown", reason="missing_layer_map")
    rows.append(row)
  try:
    model = full_model(cfg)
    expected = parameter_inventory(model)
  except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
    row = _row(doc, "unique", path + "/unique", counts.get("unique"), None, source, "parameters")
    row.update(status="unsupported", reason="meta_inventory_unavailable", detail=str(error))
    return [*rows, row]
  rows.append(_representative_row(model, doc, layers, base + "/layers", folded, source))
  rows.extend(_effective_causal_rows(model, doc, declarations))
  key = "sparse_ple_params"
  if key in counts or getattr(model.config, "ple_layer_ids", None):
    rows.append(
      _row(
        doc, key, f"{path}/{key}", counts.get(key), sparse_ple_params(model), source, "parameters"
      )
    )
  for key, unit in (
    ("unique", "parameters"),
    ("tie_word_embeddings", "boolean"),
    ("aliases", "names"),
  ):
    value = counts.get(key)
    if key == "aliases":
      if value is None and not expected[key]:
        continue
      if value is not None:
        value = sorted(sorted(group) for group in value)
    rows.append(_row(doc, key, f"{path}/{key}", value, expected[key], source, unit))
  buffers = counts.get("buffers") or {}
  for key, size in expected["buffers"].items():
    unit = "bytes" if key.endswith("_bytes") else "elements"
    rows.append(_row(doc, key, f"{path}/buffers/{key}", buffers.get(key), size, source, unit))
  base = path + "/breakdown"
  groups = counts.get("breakdown") or {}
  try:
    owners = parameter_ownership(model)
  except ValueError as error:
    row = _row(doc, "breakdown", base, groups, None, source, "parameters")
    row.update(status="unsupported", reason="unresolved_parameter_ownership", detail=str(error))
    return [*rows, row]
  for key, total in owners.items():
    rows.append(_row(doc, key, f"{base}/{key}", groups.get(key), total, source, "parameters"))
  try:
    active, geometry = active_inventory(model, owners)
  except (AttributeError, KeyError, TypeError, ValueError) as error:
    for key in ("active_incl_embedding", "active_excl_embedding"):
      row = _row(doc, key, f"{path}/{key}", counts.get(key), None, source, "parameters")
      row.update(status="unsupported", reason="unresolved_expert_layout", detail=str(error))
      rows.append(row)
    return rows
  for key, value in active.items():
    rows.append(_row(doc, key, f"{path}/{key}", counts.get(key), value, source, "parameters"))
  arch = item.get("architecture") or {}
  for key, value in geometry.items():
    unit = "experts" if key.startswith("num_") else "channels"
    pointer = f"{path.rpartition('/')[0]}/architecture/{key}"
    rows.append(_row(doc, key, pointer, arch.get(key), value, source, unit))
  return rows


_TRACE_REQUIREMENTS = {
  "folded",
  "indexed_cache",
  "resolved_class",
  "cache_len",
  "prefill_state",
  "decode_history",
  "cache_input",
  "cache_output",
  "cache_storage",
  "trace_mode",
  "prefill_input",
  "prefill_mask",
  "prefill_output",
  "decode_input",
  "decode_mask",
  "decode_position",
  "decode_output",
  "speech_input",
  "speech_output",
  "decoder_input",
  "decoder_output",
  "encoder_input",
  "encoder_output",
  "whisper_cache",
}


def _bind_archive_graphs(doc: dict, lock: dict, graphs: dict[str, bytes] | None) -> list[GraphIR]:
  pins = lock.get("graph_sha256")
  modes = {"prefill", "decode"}
  if not isinstance(pins, dict) or pins.keys() != modes or not graphs or graphs.keys() != modes:
    raise ValueError("expected pinned prefill and decode graphs")
  profiles = {t["mode"]: t for t in doc["components"][0]["traces"]}
  if len(doc["components"][0]["traces"]) != 2 or profiles.keys() != modes:
    raise ValueError("expected one prefill and one decode mode")
  versions = doc.get("provenance", {})
  pair = []
  for mode, data in graphs.items():
    if hashlib.sha256(data).hexdigest() != pins[mode]:
      raise ValueError(f"wrong {mode} graph digest")
    graph = GraphIR.model_validate(read_json_unique(data), strict=True)
    if "dtype" not in graph.model.model_fields_set:
      raise ValueError(f"missing {mode} graph dtype")
    trace = graph.trace
    if trace.mode != mode or mode not in profiles:
      raise ValueError(f"wrong {mode} graph mode")
    sources = graph.model.config_sources
    if (
      sources.get("config_sha256") != "declared"
      or sources.get("raw_config_sha256") != lock["raw_sha256"]
    ):
      raise ValueError(f"wrong {mode} graph source")
    if (
      "schema_version" not in graph.model_fields_set
      or graph.schema_version != SCHEMA_VERSION
      or versions.get("graph_ir_version") != graph.schema_version
    ):
      raise ValueError("wrong graph_ir_version")
    for key in ("tracer_version", "torch_version", "transformers_version"):
      if not versions.get(key) or versions[key] != getattr(trace, key):
        raise ValueError(f"wrong {mode} graph {key}")
    for key in ("mode", "granularity", "export_strategy", "batch_size", "seq_len", "cache_len"):
      if key not in trace.model_fields_set or profiles[mode].get(key) != getattr(trace, key):
        raise ValueError(f"wrong {mode} graph {key}")
    pair.append(graph)
  return pair


def _bind_parent_graphs(
  raw: bytes, cfg: dict, lock: dict, pair: list[GraphIR], doc: dict
) -> list[dict]:
  """Check the release example, independently of the other valid local prompt layouts."""
  from llm_dag_tracer.deepseek_ocr import ParentReplay

  (item,) = doc["components"]
  by_mode = {g.trace.mode: g for g in pair}
  prompt, step = by_mode["prefill"], by_mode["decode"]
  mapping = cfg["auto_map"]
  task = mapping.get("AutoModelForCausalLM", mapping["AutoModel"]).rsplit(".", 1)[1]
  model = ParentReplay(
    lock["model_id"], lock["revision"], raw, task_class=task, release_prompt=True
  )
  model.check_boundary(step, previous=prompt)
  layers = item.get("layers") or []
  if len(layers) != cfg["num_hidden_layers"] or any(
    layer.get("stack") != "layers"
    or type(layer.get("index")) is not int
    or layer["index"] != i
    or layer.get("type") is not None
    or "representative" in layer
    for i, layer in enumerate(layers)
  ):
    raise ValueError("wrong unfolded parent layer map")
  for section, keys in (
    ("layers", ("index", "stack")),
    ("traces", ("granularity", "export_strategy")),
  ):
    for i, entry in enumerate(item[section]):
      for key in keys:
        path = f"/components/0/{section}/{i}/{key}"
        if not _known_field(doc, path, entry.get(key)):
          raise ValueError(f"missing parent graph evidence at {path}")
  params = item.get("parameters") or {}
  return [
    _row(
      doc,
      f"graph_{key}",
      f"/components/0/parameters/{key}",
      params.get(key),
      expected,
      "GraphIR",
      unit,
    )
    for key, expected, unit in (
      ("unique", prompt.summary.full_param_count, "parameters"),
      ("tie_word_embeddings", False, "boolean"),
    )
  ]


def _known_field(doc: dict, path: str, value: Any) -> bool:
  proof = _field_evidence(doc, path, value)
  return value is not None and proof.get("state") == "known" and bool(proof.get("sources"))


def _check_port_sources(doc: dict, row: dict, ports: Iterable[tuple[int, dict]]) -> None:
  if row["status"] != "match":
    return
  for j, port in ports:
    pointer = f"{row['pointer']}/{j}"
    if any(
      not _known_field(doc, f"{pointer}/{key}", port[key]) for key in ("name", "shape", "dtype")
    ) or any(
      not _known_field(doc, f"{pointer}/shape/{i}", axis) for i, axis in enumerate(port["shape"])
    ):
      row.update(status="unknown", reason="missing_port_evidence", index=j)
      return


def _graph_rows(doc: dict, item: dict, graph: GraphIR) -> list[dict]:
  mode = graph.trace.mode
  i = next(i for i, t in enumerate(item["traces"]) if t["mode"] == mode)
  trace = item["traces"][i]
  path = f"/components/0/traces/{i}"
  coverage = arithmetic.graph_coverage(graph)
  compute = trace.get("compute") or {}
  rows = [
    _row(
      doc,
      f"graph_{mode}_coverage",
      path + "/compute/coverage",
      compute.get("coverage"),
      coverage,
      "GraphIR",
      "coverage",
    ),
    _row(
      doc,
      f"graph_{mode}_dtype",
      path + "/dtype",
      trace.get("dtype"),
      graph.model.dtype,
      "GraphIR",
      "dtype",
    ),
  ]
  for key, value in {**arithmetic.graph_totals(graph), "flops_per_mac": 2}.items():
    unit = "bytes" if key.endswith("_bytes") else "FLOPs/MAC" if key == "flops_per_mac" else "FLOPs"
    rows.append(
      _row(
        doc,
        f"graph_{mode}_{key}",
        f"{path}/compute/{key}",
        compute.get(key),
        value,
        "GraphIR",
        unit,
      )
    )
  for side, kind, edge in (("inputs", "input", "outputs"), ("outputs", "output", "inputs")):
    ports = getattr(graph, side)
    boundary = [p for node in graph.nodes if node.kind == kind for p in getattr(node, edge)]
    if (
      not ports
      or len(ports) != len(boundary)
      or any((p.shape, p.dtype) != (b.shape, b.dtype) for p, b in zip(ports, boundary, strict=True))
    ):
      raise ValueError(f"inconsistent {mode} graph {side}")
    keys = ("name", "shape", "dtype")
    expected = [p.model_dump(include=set(keys)) for p in ports]
    observed = [{k: p.get(k) for k in keys} for p in trace.get(side) or []]
    pointer = f"{path}/{side}"
    row = _row(
      doc, f"graph_{mode}_{side}", pointer, observed or None, expected, "GraphIR", "tensors"
    )
    if row["status"] == "mismatch":
      row["indices"] = [j for j, (a, b) in enumerate(zip_longest(observed, expected)) if a != b]
    _check_port_sources(doc, row, enumerate(observed))
    rows.append(row)
  return rows


def _ocr_replay_rows(doc: dict, cfg: dict, index: int) -> list[dict]:
  """Both pinned local parents return the prompt KV without consuming history."""
  item = doc["components"][index]
  base = f"/components/{index}"
  source = "derived:ParentReplay"
  name = "resolved_class"
  rows = [_row(doc, name, f"{base}/{name}", item.get(name), "ParentReplay", source, "class")]
  depth, heads = cfg["num_hidden_layers"], cfg["num_key_value_heads"]
  width = cfg["hidden_size"] // cfg["num_attention_heads"]
  dtype = cfg["torch_dtype"]
  rate = 2 * heads * width
  svg = cfg["architectures"][0] == "UnlimitedSVGForCausalLM"
  # Enumerate legal lengths for both the four-token control and the release prompt.
  layouts: dict[int, tuple[int, int]] = {}
  canvas = 2048 if svg else 1024
  patches = canvas // 64
  for text in (4, 3 if svg else 5):
    layouts[text + patches * (patches + 1) + 1] = (canvas, 0)
    for tiles in range(2, 10):
      for height in range(1, tiles + 1):
        if tiles % height == 0:
          layouts[text + 273 + 100 * tiles + 10 * height] = (1024, tiles)
  prompt = next((t for t in item["traces"] if t["mode"] == "prefill"), None)
  for i, trace in enumerate(item["traces"]):
    path = f"{base}/traces/{i}"
    mode = trace["mode"]
    decode = mode == "decode"
    n = 1 if decode else trace.get("seq_len")
    past = trace.get("cache_len") if decode else 0
    inputs = [("input_ids", "int64", [1, n])]
    outputs = [("logits", "float32", [1, n, cfg["vocab_size"]])]
    if decode:
      valid = (
        None
        if past is None
        else (
          type(past) is int
          and 0 < past < cfg["max_position_embeddings"]
          and (prompt is None or past == prompt.get("seq_len"))
        )
      )
      rows.append(_row(doc, "decode_history", path + "/cache_len", valid, True, source, "boolean"))
      storage = {
        "cache_kind": "standard_kv",
        "fixed_state_bytes": 0,
        "per_layer_elems_per_token": [rate] * depth,
        "total_elems_per_token": rate * depth,
        "total_bytes_per_token": rate * depth * _CACHE_BYTES[dtype],
      }
      cache = trace.get("cache") or {}
      cache_row = _row(
        doc, "cache_storage", path + "/cache", cache or None, storage, source, "cache"
      )
      rows.append(_cache_measurements(doc, cache_row))
    else:
      pixels, tiles = layouts.get(n, (None, 0))
      inputs.append(("global_image", dtype, [1, 3, pixels, pixels]))
      if tiles:
        inputs.append(("tiles", dtype, [tiles, 3, 640, 640]))
    total = past + n if past is not None and n is not None else None
    for layer in range(depth):
      for role in ("key", "value"):
        if decode:
          inputs.append((f"past_{role}_{layer}", dtype, [1, heads, past, width]))
        outputs.append((f"present_{role}_{layer}", dtype, [1, heads, total, width]))
    rows.append(
      _row(doc, "folded", path + "/folded", trace.get("folded"), False, source, "boolean")
    )
    for side, ports in (("inputs", inputs), ("outputs", outputs)):
      row = _ordered_ports(
        doc, mode + "_" + side[:-1], path + "/" + side, trace.get(side) or [], ports, source
      )
      if side == "inputs":
        fields = {
          "mode": "decode" if decode else "prefill",
          "batch_size": 1,
          "dtype": dtype,
          "seq_len": n,
        }
        if any(
          trace.get(key) is not None and not _cache_value_matches(trace[key], expected)
          for key, expected in fields.items()
        ) or (
          not decode and ((n is not None and n not in layouts) or trace.get("cache") is not None)
        ):
          row.update(status="mismatch", reason="invalid_parent_trace")
        _check_trace_sources(doc, row, trace, path, fields)
      _check_port_sources(doc, row, enumerate(row["observed"]))
      rows.append(row)
  return rows


def verify_sources(
  raw: bytes,
  doc: dict,
  component: str,
  lock: dict | None = None,
  header: bytes | Path | None = None,
  task: str | None = None,
  *,
  graphs: dict[str, bytes] | None = None,
) -> dict:
  """Reconcile validated evidence and optional validated graph bytes against original sources."""
  import transformers

  cfg, identity = bind_source(raw, doc, lock)
  replay = False
  if (
    component == "model"
    and cfg.get("model_type") == "deepseek_vl_v2"
    and lock
    and identity == "captured"
  ):
    from llm_dag_tracer.deepseek_ocr import _RELEASES

    release = _RELEASES.get(lock["model_id"])
    replay = release is not None and release[:2] == (lock["revision"], lock["raw_sha256"])
  pair = []
  if graphs is not None or (lock and "graph_sha256" in lock):
    if (
      (component != "text" and not replay)
      or len(doc["components"]) != 1
      or identity != "captured"
      or not lock
    ):
      raise ValueError("graph replay requires one supported captured component and a source lock")
    pair = _bind_archive_graphs(doc, lock, graphs)
    if not replay:
      bind_layer_rows(doc, pair)
  pin = None
  if lock is not None and "task" in lock:
    pin = lock["task"]
    if (
      not isinstance(pin, dict)
      or pin.get("name") not in _TASKS
      or not isinstance(pin.get("resolved_class"), str)
      or not pin["resolved_class"].strip()
      or (pin["name"] == "embedding" and pin.get("pooling") not in ("lasttoken", "cls_token"))
      or (pin["name"] != "embedding" and "pooling" in pin)
    ):
      raise ValueError("invalid source lock task")
    if task is None:
      task = pin["name"]
  rows = compare_config(cfg, doc, component)
  item = next(c for c in doc["components"] if c["id"] == component)
  index = doc["components"].index(item)
  same_version = doc.get("provenance", {}).get("transformers_version") == transformers.__version__
  effective_digest = None
  if is_legacy_umt5(cfg) and component in ("text_encoder", "decoder"):
    normalized = CONFIG_MAPPING["umt5"].from_dict(cfg.copy())
    cfg = dict(cfg, model_type=normalized.model_type)
    if lock:
      row = _row(
        doc,
        "effective.model_type",
        f"/components/{index}/model_type",
        item.get("model_type"),
        normalized.model_type,
        "framework:UMT5Config",
        "class",
      )
      if same_version:
        effective = normalized.to_dict()
        for key in ("_name_or_path", "_commit_hash"):
          effective.pop(key, None)
        canonical = json.dumps(effective, sort_keys=True, separators=(",", ":"), allow_nan=False)
        effective_digest = hashlib.sha256(canonical.encode()).hexdigest()
      else:
        row.update(status="unsupported", reason="transformers_version_mismatch")
      rows.append(dict(row, resolution="framework_default"))
  if replay and lock:
    for row in rows:
      if row["field"] in ("model_type", "architectures"):
        row["required"] = True
      if (
        row["field"] == "architectures"
        and row["status"] == "match"
        and any(
          not _known_field(doc, f"{row['pointer']}/{i}", value)
          for i, value in enumerate(row["observed"])
        )
      ):
        row.update(status="unknown", reason="missing_task_evidence")
    if pair:
      rows.extend(_bind_parent_graphs(raw, cfg, lock, pair, doc))
    rows.extend(_ocr_replay_rows(doc, cfg, index))
  for graph in pair:
    rows.extend(_graph_rows(doc, item, graph))
  for i, trace in enumerate(item["traces"]):
    location = f"/components/{index}/traces/{i}"
    path = location + "/cache_len"
    length = trace.get("cache_len")
    if trace["mode"] == "prefill":
      rows.append(_row(doc, "cache_len", path, length, 0, "derived:prefill", "tokens"))
      if replay:
        continue
      # Even a report without a declared head must not relabel a cached step as a prompt.
      for side in ("inputs", "outputs"):
        states = [
          t["name"] for t in trace.get(side) or [] if t["name"].startswith(("past_", "present_"))
        ]
        if states:
          rows.append(
            _row(doc, "prefill_state", f"{location}/{side}", states, [], "derived:prefill", "names")
          )
    elif not replay:
      # A fixed state (e.g. RWKV) cannot establish how many tokens preceded this step.
      valid = None if length is None else type(length) is int and length >= 0
      rows.append(_row(doc, "decode_history", path, valid, True, "derived:nonnegative", "boolean"))
  scope, prefix = _config_scope(cfg, component)
  family = scope.get("model_type")
  expected_class = sequence_task = None
  if component == "text_encoder" and family in _TEXT_ENCODERS:
    expected_class, sequence_task = _TEXT_ENCODERS[family], "encoder"
  elif component == "encoder" and family == "whisper":
    expected_class, sequence_task = "WhisperEncoder", "encoder"
  elif component == "decoder" and (
    family in _T5_FAMILIES or family in _TRANSLATION_FAMILIES or family == "whisper"
  ):
    expected_class, _ = _decoder_selection(scope)
    sequence_task = "decoder"
  if sequence_task:
    path = f"/components/{index}/resolved_class"
    row = _row(
      doc,
      "resolved_class",
      path,
      item.get("resolved_class"),
      expected_class,
      f"derived:{family}/{component}",
      "class",
    )
    if not expected_class:
      row.update(status="unsupported", reason="unresolved_task_class")
    rows.append(row)
  if component in ("text", "decoder"):
    if component == "text" and lock is not None:
      selected = _locked_text_class(cfg, scope, prefix, doc, item, task)
      if pair and (prefix or not selected or selected.get("mapping") != "AutoModelForCausalLM"):
        raise ValueError("graph replay requires a declared standalone causal task")
      if selected:
        rows.append(selected)
        if not prefix and selected.get("mapping") == "AutoModelForCausalLM":
          rows.extend(_causal_inventory_rows(cfg, doc, item, rows))
      if (
        family == "qwen4_moe_text"
        and prefix == "/text_config"
        and cfg.get("model_type") == "qwen4_moe"
        and cfg.get("architectures") == ["Qwen4MoeForConditionalGeneration"]
      ):
        rows.extend(_qwen4_ple_rows(doc, item, scope, index))
    key = "tie_word_embeddings"
    # LFM2 consumes this alias in __post_init__, outside the class attribute map.
    alias = family in ("lfm2", "lfm2_moe") and "tie_embedding" in scope
    declared_key = "tie_embedding" if alias else key
    expected = scope.get(declared_key)
    path = f"/components/{doc['components'].index(item)}/parameters/{key}"
    observed = item.get("parameters", {}).get(key)
    source = f"{prefix}/{declared_key}" if expected is not None else None
    # T5 variants force sharing even when older configs serialize false.
    # The observed value still requires an actual input/output weight pair.
    normalized = (
      component == "decoder" and scope.get("model_type") in _T5_FAMILIES and expected is False
    )
    row = _row(doc, key, path, observed, True if normalized else expected, source, "boolean")
    if normalized:
      row["declared"] = expected
    rows.append(row)
  checkpoint: dict = {"status": "absent"}
  if header is not None:
    checkpoint = _pinned_inventory(header, lock or {}, component)
    if cfg.get("model_type") in deepseek_fp8.TASKS and lock and not checkpoint["issues"]:
      spec = lock["header"]
      quant = cfg.get("quantization_config")
      if (isinstance(quant, dict) and quant.get("quant_method") == "fp8") or any(
        k.endswith(".weight_scale_inv") for k in spec["tensors"]
      ):
        storage = deepseek_fp8.verify_storage(cfg, spec["tensors"])
        buffers = {k for k in spec["tensors"] if k.endswith(".mlp.gate.e_score_correction_bias")}
        if (
          component != "text"
          or item["model_type"] != cfg["model_type"]
          or item["resolved_class"] != deepseek_fp8.TASKS[cfg["model_type"]]
          or spec.get("aliases")
          or set(spec.get("buffers", [])) != buffers
        ):
          raise ValueError("incompatible DeepSeek FP8 ownership")
        checkpoint["mtp"] = storage["mtp"]
    if cfg.get("model_type") == "qwen3_next" and lock and not checkpoint["issues"]:
      spec = lock["header"]
      mtp = _qwen3_next_mtp(cfg, {k: v for k, v in spec["tensors"].items() if k.startswith("mtp.")})
      if mtp:
        if (
          component != "text"
          or item["model_type"] != "qwen3_next"
          or item["resolved_class"] != "Qwen3NextForCausalLM"
          or spec.get("aliases")
          or spec.get("buffers")
        ):
          raise ValueError("incompatible Qwen3 Next MTP ownership")
        checkpoint["mtp"] = mtp
    if mtp := checkpoint.get("mtp"):
      # The predictor span includes its own scales and buffers, already counted archive-wide.
      size = mtp["storage_bytes"] - mtp.get("quant_aux_bytes", 0) - mtp.get("buffer_bytes", 0)
      roles = checkpoint["storage_bytes_by_role"]
      if not 0 < size <= roles["parameters"]:
        raise ValueError("inconsistent MTP parameter storage")
      roles["parameters"] -= size
      roles["mtp_parameters"] = size
      checkpoint["unique_params"] -= mtp["elements"]
    if "dtype_mismatches" in checkpoint:
      # A config default or a trace override cannot establish the on-disk dtype.
      scope, prefix = _config_scope(cfg, component)
      checkpoint["declared_dtypes"] = {
        f"{path}/{key}": obj[key]
        for path, obj in (("", cfg), (prefix, scope))
        for key in ("dtype", "torch_dtype")
        if key in obj
      }
      checkpoint["trace_dtypes"] = {t["mode"]: t.get("dtype") for t in item["traces"]}
    unique = item.get("parameters", {}).get("unique")
    checkpoint["framework_unique"] = unique
    checkpoint["status"] = "unknown"
    if checkpoint["issues"]:
      checkpoint["status"] = "mismatch"
    elif "index_total_size" in checkpoint:
      checkpoint["status"] = "conflict"
    elif unique is not None:
      checkpoint["status"] = (
        "matched_inventory" if unique == checkpoint["unique_params"] else "conflict"
      )
  # Partial inventories may differ legitimately. Complete observations of the
  # same component must agree across modes, even without an external lock.
  expected_digest = checkpoint.get("header_sha256")
  native_digests = []
  for trace in item["traces"]:
    weights = trace.get("weights", {})
    if header is not None and weights.get("all_shards_parsed"):
      # The inventory digest does not authenticate the report's summary fields.
      stats = checkpoint["dtype_breakdown"]
      totals = {
        "num_shards": checkpoint.get("shards", 1),
        "parsed_shards": checkpoint.get("shards", 1),
        "total_bytes": checkpoint["storage_bytes"],
        "total_tensors": sum(row["tensor_count"] for row in stats),
        "total_params": sum(row["param_count"] for row in stats),
        "dtype_breakdown": stats,
      }
      if not checkpoint["issues"]:
        for key in ("quant_aux_tensor_count", "quant_aux_elements", "quant_aux_bytes"):
          totals[key] = checkpoint.get(key, 0)
      for field, expected in totals.items():
        if field not in weights:
          continue
        observed = weights[field]
        if field == "dtype_breakdown":
          observed = sorted(observed, key=lambda row: row["dtype"])
        if observed != expected:
          raise ValueError(f"header storage mismatch for {component}/{trace['mode']}/{field}")
    digest = weights.get("header_sha256") if weights.get("all_shards_parsed") else None
    if digest is not None:
      if expected_digest is not None and digest != expected_digest:
        raise ValueError(f"header inventory mismatch for {component}/{trace['mode']}")
      expected_digest = digest
      native_digests.append(digest)
  inventory = None
  if cfg.get("model_type") in ("qwen2_5_vl", "qwen2_5_omni"):
    inventory = qwen_vl_inventory(cfg, doc)
  elif cfg.get("model_type") == "qwen2_audio" and cfg.get("architectures") == [
    "Qwen2AudioForConditionalGeneration"
  ]:
    inventory = qwen_audio_inventory(cfg, doc)
    if lock and component == "text" and prefix == "/text_config" and family == "qwen2":
      dimensions = inventory["text_dimensions"]
      for gap in [r for r in rows if r["field"] in dimensions and r["source"] is None]:
        key = gap["field"]
        row = _row(
          doc,
          "effective." + key,
          gap["pointer"],
          gap["observed"],
          dimensions[key],
          "framework:Qwen2AudioForConditionalGeneration",
          gap["unit"],
        )
        if not same_version:
          row.update(status="unsupported", reason="transformers_version_mismatch")
        rows.append(dict(row, resolution="module"))
  elif cfg.get("model_type") == "whisper" and (
    cfg.get("architectures") == ["WhisperForConditionalGeneration"]
    or any(c["id"] == "decoder" for c in doc["components"])
  ):
    inventory = whisper_inventory(cfg, doc)
  elif cfg.get("model_type") in (*_T5_FAMILIES, *_TRANSLATION_FAMILIES) and (
    "parent_parameters" in doc or any(c.get("parameters") for c in doc["components"])
  ):
    inventory = seq2seq_inventory(cfg, doc)
  selected_task = None
  if task:
    if sequence_task:
      states = {r["status"] for r in rows if r["field"] in _TRACE_REQUIREMENTS}
      if (
        task != sequence_task
        or states & {"mismatch", "conflict"}
        or (pin and (task != pin["name"] or pin["resolved_class"] != expected_class))
      ):
        status = "mismatch"
      else:
        status = "match" if item["traces"] and states == {"match"} else "unknown"
    elif task == "decoder":
      status = "mismatch"
    else:
      status = task_status(cfg, item, task, pin=pin)
    selected_task = {"requested": task, "status": status}
  return {
    "component": component,
    "task": selected_task,
    **({"graph_sha256": dict(lock["graph_sha256"])} if pair and lock else {}),
    "multimodal": inventory,
    "identity": identity,
    "pinned": lock is not None,
    "config_sha256": doc["identity"]["config_sha256"],
    **({"effective_config_sha256": effective_digest} if effective_digest else {}),
    "conflicts": sorted(
      path for path, entry in doc["evidence"].items() if entry["state"] == "conflict"
    ),
    "model_id": doc["identity"].get("model_id"),
    "rows": rows,
    "checkpoint": checkpoint,
    "native_header_sha256": (
      expected_digest if native_digests and len(native_digests) == len(item["traces"]) else None
    ),
    "traces": {t["mode"]: t.get("weights", {}).get("status", "absent") for t in item["traces"]},
  }


def evaluate(
  result: dict,
  *,
  strict: bool = False,
  fields: tuple[str, ...] = (),
  modes: tuple[str, ...] = (),
  identity: str | None = None,
  checkpoint: str | None = None,
) -> dict:
  """Apply caller requirements separately from document validation."""
  if identity not in (None, "captured", "pinned") or checkpoint not in (
    None,
    "complete",
    "inventory",
  ):
    raise ValueError("invalid verification requirement")
  if not strict and (identity or checkpoint):
    raise ValueError("requirements need strict mode")
  failures = {"conflict:" + p for p in result["conflicts"]}
  statuses = {}
  for row in result["rows"]:
    statuses.setdefault(row["field"], set()).add(row["status"])
    if row["status"] in {"mismatch", "conflict"}:
      failures.add("field:" + row["field"])
    if (
      strict
      and (
        row["field"] in _TRACE_REQUIREMENTS
        or row.get("required")
        or row["field"].startswith("effective.")
        or row.get("source") in ("framework:AutoModelForCausalLM", "GraphIR")
      )
      and row["status"] != "match"
    ):
      failures.add("field:" + row["field"])
  if result.get("task") and result["task"]["status"] != "match":
    failures.add("task:" + result["task"]["requested"])
  if (result.get("multimodal") or {}).get("status") == "mismatch":
    failures.add("component_inventory")
  if strict and result.get("pinned"):
    for tower, status in (result.get("multimodal") or {}).get("breakdown_status", {}).items():
      if status in ("unknown", "unsupported"):
        failures.add("breakdown:" + tower)
  widths = (result.get("multimodal") or {}).get("projection_widths", {})
  component = result.get("component")
  if strict and component in widths and widths[component] != "match":
    failures.add("projection_width")
  cache = (result.get("multimodal") or {}).get("text_cache")
  if cache and (
    cache["status"] == "mismatch"
    or (strict and "decode" in modes and component == "text" and cache["status"] != "match")
  ):
    failures.add("text_cache")
  if result["checkpoint"]["status"] in {"conflict", "mismatch"}:
    failures.add("checkpoint")
  if strict:
    if "cache_input" in statuses and any(
      r["field"] == "layer_types" and r["expected"] is not None and r["status"] != "match"
      for r in result["rows"]
    ):
      failures.add("field:layer_types")
    if not result["traces"]:
      failures.add("no_traces")
    if identity == "pinned" and not result["pinned"]:
      failures.add("identity:pinned")
    if identity == "captured" and result["identity"] != "captured":
      failures.add("identity:captured")
    if checkpoint == "complete" and (
      set(result["traces"].values()) != {"complete"}
      or (identity == "captured" and not result.get("native_header_sha256"))
    ):
      failures.add("checkpoint:complete")
    if checkpoint == "inventory" and result["checkpoint"]["status"] != "matched_inventory":
      failures.add("checkpoint:inventory")
    for field in fields or ("hidden_size", "num_hidden_layers"):
      if statuses.get(field) != {"match"}:
        failures.add("field:" + field)
    failures.update("mode:" + mode for mode in modes if mode not in result["traces"])
  return {**result, "strict": strict, "passed": not failures, "failures": sorted(failures)}


def coverage(reports: list[dict], planned: set[str]) -> dict:
  """Count distinct model/component/field combinations and model-level source availability."""
  sources = {key: set() for key in ("config", "pinned", "captured", "checkpoint")}
  applicable, compared = set(), set()
  for report in reports:
    model = report["model_id"] or report["config_sha256"]
    if model not in planned:
      raise ValueError("unexpected model in verification results")
    sources["config"].add(model)
    if report["pinned"]:
      sources["pinned"].add(model)
    if report["identity"] == "captured":
      sources["captured"].add(model)
    if report["checkpoint"]["status"] == "matched_inventory" or set(report["traces"].values()) == {
      "complete"
    }:
      sources["checkpoint"].add(model)
    for row in report["rows"]:
      key = (model, report["component"], row["field"])
      if row["status"] != "not_applicable":
        applicable.add(key)
      if row["status"] in {"match", "mismatch"}:
        compared.add(key)
  return {
    "models": {"planned": len(planned), "compared": len({key[0] for key in compared})},
    "fields": {"applicable": len(applicable), "compared": len(compared)},
    "sources": {key: len(models) for key, models in sources.items()},
  }


_TASKS = ("encoder", "decoder", "masked_lm", "embedding", "classifier", "reranker")


def _verify_files(args: argparse.Namespace) -> dict:
  data = args.report.read_bytes()
  subprocess.run(
    [args.tracer, "evidence", "validate", "-"],
    input=data,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
    check=True,
  )
  doc = read_json_unique(data)
  if not any(c["id"] == args.component for c in doc["components"]):
    raise LookupError("unsupported component")
  lock = read_json_unique(args.lock.read_bytes()) if args.lock else None
  if args.lock and not isinstance(lock, dict):
    raise TypeError("invalid source lock")
  graphs = {}
  for mode, path in (("prefill", args.prefill_graph), ("decode", args.decode_graph)):
    if path:
      graphs[mode] = path.read_bytes()
      # Use the pinned bytes throughout. Do not reopen a mutable path for validation.
      subprocess.run(
        [args.tracer, "evidence", "export", "-"],
        input=graphs[mode],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=True,
      )
  result = verify_sources(
    args.config.read_bytes(),
    doc,
    args.component,
    lock,
    args.header,
    args.task,
    graphs=graphs or None,
  )
  report = evaluate(
    result,
    strict=args.strict,
    fields=tuple(args.require_field),
    modes=tuple(args.require_mode),
    identity=args.require_identity,
    checkpoint=args.require_checkpoint,
  )
  report["coverage"] = coverage([report], {report["model_id"] or report["config_sha256"]})
  return report


def _batch(args: argparse.Namespace) -> dict:
  entries = read_json_unique(args.batch.read_bytes())
  if not isinstance(entries, list) or not entries:
    raise ValueError("batch requires a nonempty array")
  items = []
  paths = {"report", "config", "lock", "header", "prefill_graph", "decode_graph"}
  for index, entry in enumerate(entries):
    item: dict[str, Any] = {"index": index}
    items.append(item)
    if (
      not isinstance(entry, dict)
      or not {"report", "config", "component"} <= entry.keys()
      or entry.keys() - paths - {"task", "component"}
      or not all(isinstance(v, str) and v.strip() for v in entry.values())
    ):
      item.update(status="invalid", reason="manifest_entry")
      continue
    if "task" in entry and entry["task"] not in _TASKS:
      item.update(status="unsupported", reason="task")
      continue
    request = argparse.Namespace(**vars(args))
    for key, value in entry.items():
      setattr(request, key, args.batch.parent / value if key in paths else value)
    try:
      result = _verify_files(request)
    except FileNotFoundError as error:
      if error.filename == str(args.tracer) or error.filename == args.tracer:
        raise
      item.update(status="missing", reason="input_file")
    except subprocess.CalledProcessError as error:
      if error.returncode != 1:
        raise
      item.update(status="invalid", reason="evidence")
    except LookupError:
      item.update(status="unsupported", reason="component")
    except (TypeError, ValueError, OSError):
      item.update(status="invalid", reason="source")
    else:
      item.update(status="passed" if result["passed"] else "failed", result=result)
  return {"passed": all(i["status"] == "passed" for i in items), "items": items}


def main(argv: list[str] | None = None) -> int:
  """Offline configuration check. Use native validation before interpreting measurements."""

  parser = argparse.ArgumentParser(description=main.__doc__)
  parser.add_argument("--batch", type=Path)
  parser.add_argument("report", type=Path, nargs="?")
  parser.add_argument("config", type=Path, nargs="?")
  parser.add_argument("--tracer", required=True, type=Path, help="Native llm-dag-tracer executable")
  parser.add_argument("--component")
  parser.add_argument("--task", choices=_TASKS)
  parser.add_argument("--lock", type=Path)
  parser.add_argument("--prefill-graph", type=Path)
  parser.add_argument("--decode-graph", type=Path)
  parser.add_argument(
    "--header", type=Path, help="Archived JSON header or pinned Safetensors index"
  )
  parser.add_argument("--strict", action="store_true")
  parser.add_argument("--require-field", action="append", default=[])
  parser.add_argument("--require-mode", action="append", choices=("prefill", "decode"), default=[])
  parser.add_argument("--require-identity", choices=("pinned", "captured"))
  parser.add_argument("--require-checkpoint", choices=("inventory", "complete"))
  args = parser.parse_args(argv)
  if not args.strict and (
    args.require_field or args.require_mode or args.require_identity or args.require_checkpoint
  ):
    parser.error("requirements need --strict")
  try:
    if args.batch:
      if any(
        x is not None
        for x in (
          args.report,
          args.config,
          args.component,
          args.lock,
          args.header,
          args.task,
          args.prefill_graph,
          args.decode_graph,
        )
      ):
        parser.error("put per-input options in the batch manifest")
      report = _batch(args)
    else:
      if not args.report or not args.config or not args.component:
        parser.error("report, config and --component are required")
      report = _verify_files(args)
  except (TypeError, ValueError, LookupError, OSError, subprocess.CalledProcessError) as error:
    parser.error(str(error))
  print(json.dumps(report, sort_keys=True, allow_nan=False))
  return 0 if report["passed"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
