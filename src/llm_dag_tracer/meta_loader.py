"""Zero-weight Hugging Face config loader, meta-device instantiator, and wrappers."""

from __future__ import annotations

import contextlib
import copy
import difflib
import hashlib
import importlib
import inspect
import json
import math
import types
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from transformers import (
  AutoConfig,
  AutoModel,
  AutoModelForCausalLM,
  AutoModelForImageClassification,
  AutoModelForImageTextToText,
  AutoModelForMaskedLM,
  AutoModelForPreTraining,
  AutoModelForSeq2SeqLM,
  AutoModelForSequenceClassification,
  AutoModelForSpeechSeq2Seq,
  LongT5Config,
  LongT5EncoderModel,
  MT5Config,
  MT5EncoderModel,
  MusicgenDecoderConfig,
  MusicgenForCausalLM,
  PretrainedConfig,
  PreTrainedModel,
  T5Config,
  T5EncoderModel,
  UMT5Config,
  UMT5EncoderModel,
)
from transformers.cache_utils import (
  CacheLayerMixin,
  DynamicCache,
  DynamicLayer,
  DynamicSlidingWindowLayer,
  EncoderDecoderCache,
  LinearAttentionCacheLayerMixin,
  LinearAttentionLayer,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.utils import hub

from llm_dag_tracer.repo_probe import (
  SentencePooling,
  _active_repo_session,
  _resolve_hf_revision,
  parse_quantization_dict,
  resolve_hf_token,
)
from llm_dag_tracer.schema import (
  _FOLDABLE_LAYER_TOKENS,
  DEEPSEEK_EXPERT_KEYS,
  NON_ROTARY_TEXT_FAMILIES,
  BufferStats,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  ParamBreakdown,
  QuantizationInfo,
  Seq2SeqParams,
  TraceMode,
  check_config_scalars,
  check_falcon_layout,
  check_generation_count,
  check_granite_position,
  check_qkv_clip,
  check_recurrent_gemma_groups,
  check_smollm3_schedule,
  check_zamba_schedule,
  declared_label_count,
  find_folded_layer_segment,
  granite_routing_disabled,
  is_legacy_umt5,
  lookup_folded_repeat,
  normalize_dtype,
  phimoe_longrope_limit,
  read_json_unique,
  tensor_bytes,
  tensor_numel,
)
from llm_dag_tracer.semantics import (
  DENSE_ROTARY_FAMILIES,
  HYBRID_ATTENTION_TYPES,
  SEPARATE_QKV_FAMILIES,
)

ComponentKind = Literal[
  "text",
  "vision",
  "audio",
  "encoder",
  "decoder",
  "text_encoder",
  "audio_encoder",
  "audio_decoder",
  "action_expert",
  "auto",
]

BuiltinArchFamily = Literal[
  "causal-lm",
  "seq2seq",
  "masked-lm",
  "vlm",
  "speech",
  "vision",
  "all",
]

_BUILTIN_FAMILY_ORDER: tuple[str, ...] = (
  "causal-lm",
  "vlm",
  "seq2seq",
  "speech",
  "masked-lm",
  "vision",
)


def _iter_mapping_class_names(raw: Any) -> list[str]:
  if isinstance(raw, str):
    return [raw] if raw else []
  if isinstance(raw, (tuple, list)):
    return [item for item in raw if isinstance(item, str) and item]
  return []


def _builtin_family_mappings() -> dict[str, dict[str, Any]]:
  from transformers.models.auto.modeling_auto import (
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES,
    MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
    MODEL_FOR_MASKED_LM_MAPPING_NAMES,
    MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES,
    MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES,
  )

  return {
    "causal-lm": dict(MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.items()),
    "vlm": dict(MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES.items()),
    "seq2seq": dict(MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES.items()),
    "speech": dict(MODEL_FOR_SPEECH_SEQ_2_SEQ_MAPPING_NAMES.items()),
    "masked-lm": dict(MODEL_FOR_MASKED_LM_MAPPING_NAMES.items()),
    "vision": dict(MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING_NAMES.items()),
  }


def list_builtin_architectures(
  family: BuiltinArchFamily = "all",
) -> list[dict[str, Any]]:
  """Lists built-in `transformers` architectures without importing modeling modules."""
  from transformers.models.auto.auto_mappings import CONFIG_MAPPING_NAMES

  mappings = _builtin_family_mappings()
  if family != "all" and family not in mappings:
    valid = ", ".join((*_BUILTIN_FAMILY_ORDER, "all"))
    raise ValueError(f"Unsupported architecture family {family!r}. Choose from: {valid}.")

  selected_families = _BUILTIN_FAMILY_ORDER if family == "all" else (family,)
  entries: dict[tuple[str, str], list[str]] = {}
  for fam in selected_families:
    for model_type, raw_cls in mappings[fam].items():
      for cls_name in _iter_mapping_class_names(raw_cls):
        key = (str(model_type), cls_name)
        fams = entries.setdefault(key, [])
        if fam not in fams:
          fams.append(fam)

  result: list[dict[str, Any]] = []
  for (model_type, cls_name), fams in sorted(entries.items()):
    cfg_cls = CONFIG_MAPPING_NAMES.get(model_type)
    if cfg_cls is None and model_type in CONFIG_MAPPING:
      # AutoConfig adds compatibility names such as gpt-sw3 to the generated table.
      cfg_cls = CONFIG_MAPPING[model_type].__name__
    result.append(
      {
        "model_type": model_type,
        "class_name": cls_name,
        "config_class": cfg_cls if isinstance(cfg_cls, str) else None,
        "families": fams,
      }
    )
  return result


def resolve_builtin_arch_config(
  name: str,
  *,
  model_id: str | None = None,
  family: BuiltinArchFamily | None = None,
) -> tuple[PretrainedConfig, str]:
  """Instantiates a default built-in `transformers` config from `model_type` or class name."""
  from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

  query = name.strip()
  if not query:
    raise ValueError("Built-in architecture name must be non-empty.")
  query_low = query.lower()

  mappings = _builtin_family_mappings()
  base_map = dict(MODEL_MAPPING_NAMES)
  if family is not None and family != "all":
    if family not in mappings:
      valid = ", ".join((*_BUILTIN_FAMILY_ORDER, "all"))
      raise ValueError(f"Unsupported architecture family {family!r}. Choose from: {valid}.")
    search_maps: list[dict[str, Any]] = [
      mappings[family],
      *(mappings[f] for f in _BUILTIN_FAMILY_ORDER if f != family),
    ]
  else:
    search_maps = [mappings[f] for f in _BUILTIN_FAMILY_ORDER]
  search_maps.append(base_map)

  matched_model_type: str | None = None
  matched_class_name: str | None = None

  # 1. Exact or case-insensitive match on registered model class name (e.g. LlamaForCausalLM).
  # Multiple model_types can alias the same class (e.g. exaone -> LlamaForCausalLM in transformers v5);
  # prefer the canonical model_type whose normalized name is a prefix of the class name.
  def _pick_class_match(*, exact: bool) -> tuple[str, str] | None:
    hits: list[tuple[int, int, int, str, str]] = []
    for map_idx, mapping in enumerate(search_maps):
      for mt, raw_cls in mapping.items():
        mt_str = str(mt)
        mt_norm = mt_str.replace("_", "").replace("-", "").lower()
        for cls_name in _iter_mapping_class_names(raw_cls):
          matched = (cls_name == query) if exact else (cls_name.lower() == query_low)
          if not matched:
            continue
          cls_norm = cls_name.replace("_", "").lower()
          prefix_hit = 1 if cls_norm.startswith(mt_norm) else 0
          hits.append((-prefix_hit, -len(mt_norm) if prefix_hit else 0, map_idx, mt_str, cls_name))
    if not hits:
      return None
    hits.sort()
    _, _, _, best_mt, best_cls = hits[0]
    return best_mt, best_cls

  hit = _pick_class_match(exact=True) or _pick_class_match(exact=False)
  if hit is not None:
    matched_model_type, matched_class_name = hit

  # 2. Match on model_type (e.g. "llama", "qwen2", "deepseek_v3").
  if matched_model_type is None:
    if query in CONFIG_MAPPING:
      matched_model_type = query
    else:
      for mt in CONFIG_MAPPING:
        if mt.lower() == query_low:
          matched_model_type = mt
          break
    if matched_model_type is not None:
      for mapping in search_maps:
        if matched_model_type in mapping:
          names = _iter_mapping_class_names(mapping[matched_model_type])
          if names:
            matched_class_name = names[0]
            break

  if matched_model_type is None:
    candidates: set[str] = set(CONFIG_MAPPING)
    for mapping in search_maps:
      for raw_cls in mapping.values():
        candidates.update(_iter_mapping_class_names(raw_cls))
    close = difflib.get_close_matches(query, sorted(candidates), n=5, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(
      f"Unknown built-in transformers architecture {name!r}.{hint} "
      "Run `llm-dag-tracer archs` to list available architectures, or pass a local/HF repo "
      "(with --trust-remote-code for custom modeling_*.py)."
    )

  cfg = AutoConfig.for_model(matched_model_type)
  if matched_class_name:
    cfg.architectures = [matched_class_name]
  resolved_id = model_id or f"transformers/{matched_class_name or matched_model_type}"
  cfg._name_or_path = resolved_id
  return cfg, resolved_id


_DTYPE_MAP: dict[str, torch.dtype] = {
  "float32": torch.float32,
  "float": torch.float32,
  "float16": torch.float16,
  "half": torch.float16,
  "bfloat16": torch.bfloat16,
  "float64": torch.float64,
}


@contextlib.contextmanager
def init_params_on_meta() -> Iterator[None]:
  """Constructs module parameters and buffers directly on the meta device.

  `torch.device("meta")` intercepts default-device tensor constructors before CPU
  allocation (avoiding Linux `ENOMEM` on huge weights such as DeepSeek-V3.2's
  28 GiB `gate_up_proj`), while the `register_parameter` hook still moves any
  parameter constructed with an explicit non-meta `device` onto `meta`.
  """
  original_register_parameter = nn.Module.register_parameter

  def register_meta_parameter(self: nn.Module, name: str, param: nn.Parameter | None) -> None:
    original_register_parameter(self, name, param)
    if param is not None and param.device.type != "meta":
      self._parameters[name] = nn.Parameter(param.to("meta"), requires_grad=param.requires_grad)

  nn.Module.register_parameter = register_meta_parameter
  try:
    with torch.device("meta"):
      yield
  finally:
    nn.Module.register_parameter = original_register_parameter


def move_buffers_to_meta(module: nn.Module) -> None:
  """Moves all module buffers to meta right before symbolic tracing."""
  for sub in module.modules():
    for name, buf in list(sub._buffers.items()):
      if buf is not None and buf.device.type != "meta":
        sub._buffers[name] = buf.to("meta")


def _embedding_identity(model: nn.Module) -> str | None:
  """Inspect the registered parameters before casting, counting or alias removal."""
  get_head = getattr(model, "get_output_embeddings", None)
  get_inputs = getattr(model, "get_input_embeddings", None)
  if not callable(get_head) or not callable(get_inputs):
    return None
  try:
    head = get_head()
    if head is None:
      return None
    inputs = get_inputs()
  except (AttributeError, NotImplementedError):
    return None
  if not isinstance(inputs, nn.Embedding) or not isinstance(head, nn.Linear):
    return None
  left, right = inputs._parameters.get("weight"), head._parameters.get("weight")
  if left is None or right is None or left.shape != right.shape:
    return None
  # Meta tensors have no storage address to compare.
  return "shared_parameter" if left is right else "distinct_parameters"


def _cast_floating_params_inplace(module: nn.Module, dtype: torch.dtype) -> None:
  """Casts floating-point meta parameters without altering buffers like inv_freq."""
  seen: dict[int, nn.Parameter] = {}
  for sub in module.modules():
    for name, param in list(sub._parameters.items()):
      if param is None or not param.is_floating_point() or param.dtype == dtype:
        continue
      pid = id(param)
      if pid not in seen:
        seen[pid] = nn.Parameter(param.to(dtype=dtype), requires_grad=param.requires_grad)
      sub._parameters[name] = seen[pid]


def resolve_config_dtype(
  config: PretrainedConfig, dtype_override: str | None = None
) -> torch.dtype:
  """Resolves the model's native floating-point dtype from config or override."""
  raw: Any = dtype_override
  if raw is None:
    raw = getattr(config, "dtype", None)
  if raw is None:
    raw = config.__dict__.get("torch_dtype")
  if isinstance(raw, torch.dtype) and raw.is_floating_point:
    return raw
  if isinstance(raw, str):
    key = normalize_dtype(raw).lower()
    if key in _DTYPE_MAP:
      return _DTYPE_MAP[key]
  if raw is not None:
    raise ValueError(f"Unsupported dtype {raw!r}.")
  return torch.float32


def config_dict_from_json(config_json: str, model_id: str | None = None) -> dict[str, Any]:
  """Keep original fields available to the raw JSON extraction APIs."""
  data = read_json_unique(config_json)
  _model_type(data)
  if model_id:
    data["_name_or_path"] = model_id
  return data


def load_config_json(
  config_json: str,
  *,
  model_id: str | None = None,
) -> tuple[PretrainedConfig, str]:
  """Parses a raw Hugging Face config.json string in memory without temp files."""
  return _config_from_dict(config_dict_from_json(config_json, model_id))


def _model_type(data: Any) -> str:
  if not isinstance(data, dict):
    raise TypeError("Config JSON root must be a JSON object.")
  if is_legacy_umt5(data):
    return UMT5Config.model_type
  model_type = data.get("model_type")
  if not isinstance(model_type, str) or not model_type.strip():
    raise ValueError("Config JSON must include a non-empty 'model_type' string.")
  return model_type


_DIMENSIONS = (
  "hidden_size",
  "num_attention_heads",
  "num_key_value_heads",
  "head_dim",
  "num_hidden_layers",
  "intermediate_size",
  "max_position_embeddings",
  "vocab_size",
)

_STACK_DIMENSIONS = (
  "encoder_layers",
  "decoder_layers",
  "num_encoder_layers",
  "num_decoder_layers",
  "encoder_num_hidden_layers",
  "decoder_num_hidden_layers",
  "encoder_attention_heads",
  "decoder_attention_heads",
  "encoder_key_value_heads",
  "decoder_key_value_heads",
  "encoder_ffn_dim",
  "decoder_ffn_dim",
  "max_source_positions",
  "max_target_positions",
)


_FIXED_MEL_ENCODERS = ("whisper", "qwen2_audio_encoder")
_QWEN_SPARSE_STEPS = (
  "qwen2_moe",
  "qwen3_moe",
  "qwen3_next",
  "qwen3_vl_moe_text",
  "qwen3_omni_moe_text",
  "qwen3_omni_moe_talker_text",
)
_EXPERT_COUNTS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
_ROUTING_COUNTS = (
  "num_experts_per_tok",
  "num_experts_per_token",
  "experts_per_token",
  "moe_topk",
  "router_topk",
  "num_selected_experts",
  "moe_k",
)


def _routing_keys(cls: type | None, candidates: tuple[str, ...]) -> tuple[str, ...]:
  # Transformers retains arbitrary extra fields. Only native fields and their
  # aliases can describe the router. Qwen3 MoE maps a native field *to* an alias.
  aliases = getattr(cls, "attribute_map", {})
  native = getattr(cls, "__dataclass_fields__", {})
  targets = {aliases.get(k, k) for k in candidates if k in native}
  return tuple(k for k in candidates if aliases.get(k, k) in targets)


def _check_effective_config(config: PretrainedConfig) -> None:
  if config.model_type == "recurrent_gemma":
    data = config.to_dict()
    check_config_scalars(data)
    check_recurrent_gemma_groups(data, type(config))
  if config.model_type == "falcon":
    check_falcon_layout(vars(config))
  if hasattr(config, "clip_qkv"):
    check_qkv_clip(config.model_type, config.clip_qkv)
  if hasattr(config, "num_logits_to_keep"):
    check_generation_count(config.model_type, config.num_logits_to_keep)
  if config.model_type == "granitemoehybrid":
    check_granite_position(config.position_embedding_type)
  # Bamba derives layer_types from indices, Nemotron H can decode a pattern,
  # and legacy Granite names only become comparable after config construction.
  active = HYBRID_ATTENTION_TYPES.get(config.model_type)
  if active and active in (config.layer_types or ()):
    n, kv = config.num_attention_heads, config.num_key_value_heads
    if type(n) is not int or type(kv) is not int or min(n, kv) <= 0 or n % kv:
      raise ValueError(
        f"num_attention_heads={n!r} must be a multiple of num_key_value_heads={kv!r}."
      )


def _check_attention_groups(data: dict, family: str | None, prefix: str) -> None:
  # Only apply the rule to implementations that expand KV by integer repetition.
  hybrid = family in ("qwen3_next", "qwen3_5_text", "qwen3_5_moe_text")
  if not hybrid and family not in ("phi3", "falcon") and family not in SEPARATE_QKV_FAMILIES:
    return

  def check_ratio(total: str, groups: str) -> None:
    n, g = data.get(total), data.get(groups)
    if n is None or g is None:
      return
    if type(n) is not int or type(g) is not int or g <= 0 or n <= 0 or n % g:
      raise ValueError(f"{prefix}{total}={n!r} must be a multiple of {prefix}{groups}={g!r}.")

  if family == "falcon":
    if data.get("new_decoder_architecture"):
      check_ratio("num_attention_heads", "num_kv_heads")
    return
  if hybrid:
    schedule = data.get("layer_types")
    if schedule is None:
      # The first block is linear unless every block is full. Check the actual
      # full attention positions once Transformers has expanded the interval.
      interval = data.get("full_attention_interval", 4)
      if type(interval) is not int or interval <= 0:
        raise ValueError(f"Invalid {prefix}full_attention_interval={interval!r}.")
      schedule = ["full_attention" if interval == 1 else "linear_attention"]
    if not isinstance(schedule, (list, tuple)) or any(
      kind not in ("linear_attention", "full_attention") for kind in schedule
    ):
      raise ValueError(f"Invalid {prefix}layer_types for {family}.")
    if "linear_attention" in schedule:
      for key in (
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
      ):
        if key in data and (type(data[key]) is not int or data[key] <= 0):
          raise ValueError(f"Invalid {prefix}{key}={data[key]!r}.")
      check_ratio("linear_num_value_heads", "linear_num_key_heads")
    if "full_attention" not in schedule:
      return
  check_ratio("num_attention_heads", "num_key_value_heads")


def _check_dimensions(
  data: dict[str, Any], cls: type | None, prefix: str = "", *, raw: bool
) -> None:
  aliases = getattr(cls, "attribute_map", {})
  family = getattr(cls, "model_type", None)
  _check_attention_groups(data, family, prefix)
  if family == "smollm3" and cls is not None:
    check_smollm3_schedule(data, cls, prefix)
  if family == "zamba" and cls is not None:
    check_zamba_schedule(data, cls, prefix)
  if cls is not None and family == "mamba2":
    for key in ("num_heads", "head_dim", "n_groups", "state_size", "conv_kernel", "chunk_size"):
      value = data.get(key, getattr(cls, key, None))
      if type(value) is not int or value <= 0:
        raise ValueError(f"Invalid {prefix}{key}={value!r}.")
    if data.get("num_heads", cls.num_heads) % data.get("n_groups", cls.n_groups):
      raise ValueError(f"{prefix}n_groups must divide num_heads for the Mamba2 scan.")
  if family in _QWEN_SPARSE_STEPS:
    for key in ("decoder_sparse_step", "moe_intermediate_size", "shared_expert_intermediate_size"):
      if key in data and hasattr(cls, key) and (type(data[key]) is not int or data[key] <= 0):
        raise ValueError(f"Invalid {prefix}{key}={data[key]!r}.")
    dense = data.get("mlp_only_layers")
    depth = data.get("num_hidden_layers", getattr(cls, "num_hidden_layers", None))
    if dense is not None and (
      not isinstance(dense, (list, tuple))
      or any(type(i) is not int or i < 0 or (type(depth) is int and i >= depth) for i in dense)
    ):
      raise ValueError(f"Invalid {prefix}mlp_only_layers={dense!r} for {depth!r} layers.")
  if family in _FIXED_MEL_ENCODERS and "num_mel_bins" in data:
    bins = data["num_mel_bins"]
    if type(bins) is not int or bins <= 0:
      raise ValueError(f"Invalid {prefix}num_mel_bins={bins!r}. Expected a positive dimension.")
  if family == "bloom":
    # BloomConfig consumes this legacy width in __post_init__, outside attribute_map.
    aliases = {**aliases, "hidden_size": "n_embed"}
  elif family == "lfm2":
    aliases = {**aliases, "intermediate_size": "block_ff_dim"}
  if family == "distilbert" and "hidden_dim" in data:
    # The FFN reads this scalar directly, even when intermediate_size is present.
    width = data["hidden_dim"]
    if type(width) is not int or width <= 0:
      raise ValueError(f"Invalid {prefix}hidden_dim={width!r}. Expected a positive dimension.")
  # A zero decoder depth would otherwise fall through to the encoder's layer count.
  for field in _STACK_DIMENSIONS:
    value = data.get(field)
    if value is not None and (type(value) is not int or value <= 0):
      raise ValueError(f"Invalid {prefix}{field}={value!r}. Expected a positive dimension.")
  declared: dict[str, str] = {}
  native = getattr(cls, "__dataclass_fields__", {})
  extra = (k for k in ("n_inner", "d_ff", "d_kv", "ffn_dim", "ffn_hidden_size") if k in native)
  routing = _routing_keys(cls, _EXPERT_COUNTS) + _routing_keys(cls, _ROUTING_COUNTS)
  if raw and family == "deepseek_v32":
    # __post_init__ copies this legacy input once. It is not a live router attribute.
    aliases = {**aliases, "num_experts": "n_routed_experts"}
    routing += ("num_experts",)
  if granite_routing_disabled(family, data):
    routing = ()
  if family == "granitemoehybrid" and "shared_intermediate_size" in data:
    width = data["shared_intermediate_size"]
    if type(width) is not int or width <= 0:
      raise ValueError(f"Invalid {prefix}shared_intermediate_size={width!r}.")
  for key in (*_DIMENSIONS, *extra, *routing):
    target = aliases.get(key, key)
    for field in (key, target) if target != key else (key,):
      value = data.get(field)
      if value is None:
        continue
      # SegFormer and Gemma3n can declare per-stage or per-layer dimensions.
      values = value if key not in routing and isinstance(value, (list, tuple)) else [value]
      if not values or any(type(v) is not int or v <= 0 for v in values):
        alias = f" ({key})" if key != field else ""
        raise ValueError(
          f"Invalid {prefix}{field}={value!r}{alias}. Expected a positive dimension."
        )
      # Two standard names can map to the same attribute even if that attribute
      # is absent in the input (Whisper's query and KV head counts).
      previous = declared.setdefault(target, field)
      if data[previous] != value:
        raise ValueError(
          f"Conflicting dimensions {prefix}{previous}={data[previous]!r} and {prefix}{field}={value!r}."
        )


_TEXT_CONFIG_KEYS = ("text_config", "language_config", "llm_config")


def _check_declarations(data: dict, cls: type | None, prefix: str = "") -> None:
  _check_dimensions(data, cls, prefix, raw=True)
  check_config_scalars(data, prefix)
  if cls is not None and cls.model_type == "recurrent_gemma":
    check_recurrent_gemma_groups(data, cls, prefix)
  names = _iter_mapping_class_names(data.get("architectures"))
  if any(name.endswith("ForSequenceClassification") for name in names):
    declared_label_count(data, prefix)
  for key in (
    "thinker_config",
    "vlm_config",
    *_TEXT_CONFIG_KEYS,
    "vision_config",
    "audio_config",
    "audio_encoder",
    "text_encoder",
    "encoder",
    "decoder",
    "encoder_config",
    "decoder_config",
  ):
    child = data.get(key)
    if isinstance(child, dict):
      family = child.get("model_type")
      child_cls = getattr(cls, "sub_configs", {}).get(key)
      if child_cls is AutoConfig or child_cls is None:
        if family is None and child_cls is AutoConfig:
          spec = getattr(cls, "sub_configs_defaults", {}).get(key)
          family = getattr(spec, "model_type", None)
        if isinstance(family, str) and family in CONFIG_MAPPING:
          child_cls = CONFIG_MAPPING[family]
      _check_declarations(child, child_cls, f"{prefix}{key}.")


def _config_from_dict(
  data: dict[str, Any], model_id: str | None = None
) -> tuple[PretrainedConfig, str]:
  model_type = _model_type(data)
  # Preserve the pre-normalization fields for provenance and protect caller objects.
  data = copy.deepcopy(data)
  resolved_id = model_id or str(data.get("_name_or_path") or model_type)
  # AutoConfig.from_pretrained applies this compatibility rule before dispatch.
  if model_type == "mistral" and "layer_types" in data:
    model_type = "ministral"
    data["model_type"] = model_type
  if model_type in CONFIG_MAPPING:
    # Validation failures in a registered class must never trigger partial discovery.
    config_cls = CONFIG_MAPPING[model_type]
    _check_declarations(data, config_cls)
    cfg = config_cls.from_dict(data)
  else:
    cfg = _inline_vla_config(data, model_type)
  cfg._name_or_path = resolved_id
  return cfg, resolved_id


def _inline_vla_config(data: dict[str, Any], model_type: str) -> PretrainedConfig:
  """Use only recognized embedded backbones when the parent has no local class."""
  sub_objs: dict[str, PretrainedConfig] = {}
  skipped: list[str] = []
  # The aliases describe one tower. Never substitute a lower-priority
  # backbone when the declared primary class is unsupported.
  text_key = next((k for k in _TEXT_CONFIG_KEYS if isinstance(data.get(k), dict)), "text_config")
  for key in (text_key, "vision_config", "audio_config", "dit_config"):
    if key not in data:
      continue
    sub = data[key]
    sub_type = sub.get("model_type") if isinstance(sub, dict) else None
    if not isinstance(sub_type, str) or sub_type not in CONFIG_MAPPING:
      skipped.append(key)
      continue
    sub_objs[key], _ = _config_from_dict(sub)
  if not sub_objs:
    raise ValueError(f"Unknown model_type '{model_type}' with no recognized inline components.")
  cfg = PretrainedConfig(
    architectures=data.get("architectures"),
    dtype=data.get("dtype") or data.get("torch_dtype"),
  )
  cfg.update({"model_type": model_type})
  for key, sub_cfg in sub_objs.items():
    setattr(cfg, key, sub_cfg)
  message = (
    f"Partial discovery for '{model_type}' using inline sub-configs without executing "
    "auto_map code. Custom parent modules and projectors are omitted."
  )
  if skipped:
    message += f" Unrecognized sub-configs omitted: {', '.join(skipped)}."
  cfg._inline_subconfig_warning = message
  return cfg


def load_config(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  trust_remote_code: bool = False,
) -> tuple[PretrainedConfig, str]:
  """Loads a Hugging Face PretrainedConfig without downloading model weights."""
  cfg, model_id, *_ = _load_config_with_source(model_source, trust_remote_code)
  _check_effective_config(cfg)
  return cfg, model_id


def _load_config_with_source(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  trust_remote_code: bool,
) -> tuple[PretrainedConfig, str, dict[str, Any] | None, str | None, str | None]:
  if isinstance(model_source, PretrainedConfig):
    model_id = getattr(model_source, "name_or_path", "") or getattr(
      model_source, "model_type", "in_memory_config"
    )
    return copy.deepcopy(model_source), model_id, None, None, None

  if isinstance(model_source, dict):
    return (*_config_from_dict(model_source), model_source, None, None)

  source_str = str(model_source)
  session = _active_repo_session()
  cfg_cache_key = (source_str, trust_remote_code)
  if session is not None and cfg_cache_key in session.configs:
    return copy.deepcopy(session.configs[cfg_cache_key])

  def _store_cfg(
    cfg_obj: PretrainedConfig,
    res_id: str,
    raw: dict[str, Any] | None = None,
    content: bytes | None = None,
    revision: str | None = None,
  ) -> tuple[PretrainedConfig, str, dict[str, Any] | None, str | None, str | None]:
    digest = hashlib.sha256(content).hexdigest() if content is not None else None
    result = (cfg_obj, res_id, raw, digest, revision)
    if session is not None:
      session.configs[cfg_cache_key] = copy.deepcopy(result)
    return result

  path = Path(source_str).expanduser()
  config_path = path / "config.json" if path.is_dir() else path
  resolved_id = source_str
  if config_path.is_file() and config_path.suffix == ".json":
    if path.is_file():
      resolved_id = path.parent.name or path.stem
    content = config_path.read_bytes()
    data = read_json_unique(content)
    _model_type(data)
    # Keep upstream dispatch for versioned config files and explicit remote-code opt-in.
    if not trust_remote_code and "configuration_files" not in data:
      return _store_cfg(*_config_from_dict(data, resolved_id), data, content)

  kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
  hf_token = resolve_hf_token()
  if hf_token is not None and not path.exists():
    kwargs["token"] = hf_token
  # Only bind a revision resolved by the Hub for this load. Config values,
  # including _commit_hash on a caller-supplied object, are declarations.
  revision = None if path.exists() else _resolve_hf_revision(source_str)
  if revision:
    kwargs["revision"] = revision
  try:
    cfg = AutoConfig.from_pretrained(source_str, **kwargs)
  except ValueError as error:
    if trust_remote_code or path.exists():
      raise
    from huggingface_hub import hf_hub_download

    try:
      local_cfg = hf_hub_download(
        repo_id=source_str, filename="config.json", token=hf_token, revision=revision
      )
    except OSError:
      raise error from None
    content = Path(local_cfg).read_bytes()
    data = read_json_unique(content)
    if _model_type(data) in CONFIG_MAPPING and not is_legacy_umt5(data):
      raise
    return _store_cfg(*_config_from_dict(data, resolved_id), data, content, revision)
  if revision and not trust_remote_code:
    # Read the exact bytes from the pinned cache entry used by AutoConfig.
    local_cfg = hub.cached_file(
      source_str, "config.json", revision=revision, token=hf_token, local_files_only=True
    )
    if local_cfg:
      content = Path(local_cfg).read_bytes()
      data = read_json_unique(content)
      if "configuration_files" not in data:
        _check_declarations(data, type(cfg))
        return _store_cfg(cfg, resolved_id, data, content, revision)
  return _store_cfg(cfg, resolved_id, revision=revision)


_IMAGE_CLS_NON_PIXEL_MODEL_TYPES: frozenset[str] = frozenset(
  {
    "imagegpt",
    "perceiver",
  }
)


def _is_image_classification_arch(cfg: PretrainedConfig) -> bool:
  model_type = str(getattr(cfg, "model_type", ""))
  if model_type in _IMAGE_CLS_NON_PIXEL_MODEL_TYPES:
    return False
  archs = getattr(cfg, "architectures", None)
  return isinstance(archs, (list, tuple)) and any(
    isinstance(a, str) and a.endswith("ForImageClassification") for a in archs
  )


def _text_auto_order(
  cfg: PretrainedConfig, mode: TraceMode, trust_remote_code: bool, warnings: list[str]
) -> tuple[Any, ...]:
  """Resolve a declared text class only through the framework's own task mappings."""
  from transformers.models.auto import modeling_auto as mappings

  mt = cfg.model_type
  declared = _iter_mapping_class_names(cfg.architectures)
  if len(set(declared)) > 1:
    raise ValueError(f"Ambiguous architectures for {mt}: {declared}")
  if not declared:
    if mt in mappings.MODEL_FOR_MASKED_LM_MAPPING_NAMES:
      warnings.append(f"No architectures declared for {mt}. The inferred text head is unverified.")
    return AutoModelForCausalLM, AutoModel

  name = declared[0]
  # Some seq2seq classes also appear in the pretraining table (BART and T5Gemma).
  # Their text component uses the existing encoder extraction path.
  seq2seq = mappings.MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES
  if cfg.is_encoder_decoder and name in _iter_mapping_class_names(dict.get(seq2seq, mt)):
    return AutoModelForCausalLM, AutoModel

  for auto, mapping in (
    (AutoModelForCausalLM, mappings.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES),
    (AutoModelForMaskedLM, mappings.MODEL_FOR_MASKED_LM_MAPPING_NAMES),
    (AutoModelForSequenceClassification, mappings.MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES),
    (AutoModel, mappings.MODEL_MAPPING_NAMES),
    (AutoModelForImageTextToText, mappings.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES),
    (AutoModelForPreTraining, mappings.MODEL_FOR_PRETRAINING_MAPPING_NAMES),
  ):
    if name not in _iter_mapping_class_names(dict.get(mapping, mt)):
      continue
    encoder_only = (
      auto is AutoModel
      and mt in mappings.MODEL_FOR_MASKED_LM_MAPPING_NAMES
      and not getattr(cfg, "is_decoder", False)
    )
    if mode == "decode" and (
      encoder_only or auto not in (AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel)
    ):
      raise ValueError(f"{name} does not have a generative decode head.")
    if auto is AutoModelForPreTraining and name not in (
      "BertForPreTraining",
      "ElectraForPreTraining",
    ):
      raise ValueError(f"Unsupported pretraining outputs for {name}.")
    return (auto,)

  # Preserve the opt-in custom loader and the existing encoder-only component path.
  if (trust_remote_code and getattr(cfg, "auto_map", None)) or cfg.is_encoder_decoder:
    return AutoModelForCausalLM, AutoModel
  raise ValueError(f"Unsupported text architecture {name!r} for model_type {mt!r}.")


def _is_standalone_vision_config(cfg: PretrainedConfig) -> bool:
  if _is_standalone_audio_config(cfg):
    return False
  if _is_image_classification_arch(cfg):
    return _find_nested_subconfig(cfg, "vision_config") is None
  return (
    hasattr(cfg, "image_size") or hasattr(cfg, "patch_size") or hasattr(cfg, "num_channels")
  ) and not hasattr(cfg, "vocab_size")


_MEL_AUDIO_MODEL_TYPES: frozenset[str] = frozenset(
  {
    "ast",
    "audio_spectrogram_transformer",
    "clap_audio_model",
    "parakeet_ctc",
    "parakeet_encoder",
    "qwen2_5_omni_audio_encoder",
    "qwen2_audio_encoder",
    "qwen3_asr_encoder",
    "qwen3_omni_moe_audio_encoder",
    "seamless_m4t",
    "seamless_m4t_v2",
    "speech_to_text",
    "voxtral_encoder",
    "whisper",
  }
)

_WAVEFORM_CODEC_MODEL_TYPES: frozenset[str] = frozenset(
  {
    "dac",
    "encodec",
    "mimi",
    "mimi_decoder",
    "mimi_encoder",
    "xcodec",
    "xcodec2",
  }
)

_DIRECT_AUDIO_MODEL_CLASSES: dict[str, tuple[str, str]] = {
  "qwen2_5_omni_audio_encoder": (
    "transformers.models.qwen2_5_omni.modeling_qwen2_5_omni",
    "Qwen2_5OmniAudioEncoder",
  ),
  "qwen3_omni_moe_audio_encoder": (
    "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe",
    "Qwen3OmniMoeAudioEncoder",
  ),
}


def _is_mel_audio_config(cfg: PretrainedConfig) -> bool:
  model_type = str(getattr(cfg, "model_type", ""))
  if hasattr(cfg, "num_mel_bins") or model_type in _MEL_AUDIO_MODEL_TYPES:
    return True
  return hasattr(cfg, "max_source_positions") and hasattr(cfg, "encoder_layers")


def _is_waveform_codec_config(cfg: PretrainedConfig) -> bool:
  model_type = str(getattr(cfg, "model_type", ""))
  if model_type in _WAVEFORM_CODEC_MODEL_TYPES:
    return True
  return (
    hasattr(cfg, "upsampling_ratios")
    and hasattr(cfg, "audio_channels")
    and hasattr(cfg, "codebook_size")
  )


def _is_waveform_encoder_config(cfg: PretrainedConfig) -> bool:
  if str(getattr(cfg, "model_type", "")) == "moonshine":
    return True
  return hasattr(cfg, "conv_dim") and hasattr(cfg, "conv_kernel") and hasattr(cfg, "conv_stride")


def _find_audio_subconfig(root_config: PretrainedConfig) -> PretrainedConfig | None:
  for attr in ("audio_config", "audio_encoder"):
    sub = _find_nested_subconfig(root_config, attr)
    if sub is not None:
      return sub
  if not _is_waveform_codec_config(root_config):
    enc = getattr(root_config, "encoder_config", None)
    if isinstance(enc, PretrainedConfig) and _is_standalone_audio_config(enc):
      return enc
  return None


def _is_standalone_audio_config(cfg: PretrainedConfig) -> bool:
  return (
    _is_mel_audio_config(cfg) or _is_waveform_codec_config(cfg) or _is_waveform_encoder_config(cfg)
  )


def _inherit_root_dtype(sub_cfg: PretrainedConfig, root_cfg: PretrainedConfig) -> PretrainedConfig:
  """Preserves top-level dtype when a multimodal sub-config leaves dtype unset."""
  copied = copy.deepcopy(sub_cfg)
  if getattr(copied, "dtype", None) is None and copied.__dict__.get("torch_dtype") is None:
    top_dtype = getattr(root_cfg, "dtype", None) or root_cfg.__dict__.get("torch_dtype")
    if top_dtype is not None:
      copied.dtype = top_dtype
  return copied


def _find_nested_subconfig(root_config: PretrainedConfig, attr: str) -> PretrainedConfig | None:
  sub = getattr(root_config, attr, None)
  if isinstance(sub, PretrainedConfig):
    return sub
  for parent_attr in ("thinker_config", "vlm_config"):
    parent = getattr(root_config, parent_attr, None)
    if isinstance(parent, PretrainedConfig):
      nested = getattr(parent, attr, None)
      if isinstance(nested, PretrainedConfig):
        return nested
  return None


def _is_audio_seq2seq_config(cfg: PretrainedConfig) -> bool:
  enc = getattr(cfg, "encoder_layers", None)
  dec = getattr(cfg, "decoder_layers", None)
  return (
    _is_mel_audio_config(cfg)
    and isinstance(enc, int)
    and enc > 0
    and isinstance(dec, int)
    and dec > 0
  )


def _is_composite_audio_gen_config(cfg: PretrainedConfig) -> bool:
  return isinstance(getattr(cfg, "audio_encoder", None), PretrainedConfig) and isinstance(
    getattr(cfg, "decoder", None), PretrainedConfig
  )


_TRANSLATION_DECODERS = frozenset({"bart", "m2m_100", "marian", "pegasus_x"})


def _is_t5_family_config(cfg: PretrainedConfig) -> bool:
  return str(getattr(cfg, "model_type", "")) in ("t5", "mt5", "umt5", "longt5")


def _is_encoder_only_arch(cfg: PretrainedConfig) -> bool:
  archs = getattr(cfg, "architectures", None)
  return (
    isinstance(archs, (list, tuple))
    and bool(archs)
    and all(isinstance(a, str) and a.endswith("EncoderModel") for a in archs)
  )


def _is_generic_seq2seq_config(cfg: PretrainedConfig) -> bool:
  if (
    _is_composite_audio_gen_config(cfg)
    or _is_audio_seq2seq_config(cfg)
    or _is_waveform_codec_config(cfg)
    or _is_encoder_only_arch(cfg)
  ):
    return False
  return bool(getattr(cfg, "is_encoder_decoder", False))


def _find_composite_seq2seq_pair(
  cfg: PretrainedConfig,
) -> tuple[PretrainedConfig, PretrainedConfig, str, str] | None:
  for enc_attr, dec_attr in (("encoder", "decoder"), ("encoder_config", "decoder_config")):
    enc = getattr(cfg, enc_attr, None)
    dec = getattr(cfg, dec_attr, None)
    if isinstance(enc, PretrainedConfig) and isinstance(dec, PretrainedConfig):
      return enc, dec, enc_attr, dec_attr
  return None


def _seq2seq_decoder_layer_attr(cfg: PretrainedConfig) -> str | None:
  for attr in ("decoder_layers", "num_decoder_layers", "decoder_num_hidden_layers"):
    val = _safe_cfg_int(cfg, attr)
    if val is not None and val > 0:
      return attr
  return None


def _seq2seq_encoder_layer_attr(cfg: PretrainedConfig) -> str | None:
  for attr in (
    "speech_encoder_layers",
    "encoder_layers",
    "num_encoder_layers",
    "encoder_num_hidden_layers",
    "num_layers",
  ):
    val = _safe_cfg_int(cfg, attr)
    if val is not None and val > 0:
      return attr
  return None


def list_traceable_components(root_config: PretrainedConfig) -> list[str]:
  """Returns ordered sub-component names for multi-graph `--component all` export."""
  if _is_composite_audio_gen_config(root_config):
    comps: list[str] = []
    if isinstance(getattr(root_config, "text_encoder", None), PretrainedConfig):
      comps.append("text_encoder")
    comps.append("decoder")
    comps.append("audio_encoder")
    audio_enc = getattr(root_config, "audio_encoder", None)
    if isinstance(audio_enc, PretrainedConfig) and _is_waveform_codec_config(audio_enc):
      comps.append("audio_decoder")
    return comps

  if _is_audio_seq2seq_config(root_config) or _is_generic_seq2seq_config(root_config):
    return ["encoder", "decoder"]

  if _is_waveform_codec_config(root_config):
    return ["audio_encoder", "audio_decoder"]

  multi: list[str] = []
  for attr in _TEXT_CONFIG_KEYS:
    if _find_nested_subconfig(root_config, attr) is not None:
      multi.append("text")
      break
  if _find_nested_subconfig(root_config, "vision_config") is not None:
    multi.append("vision")
  if _find_audio_subconfig(root_config) is not None:
    multi.append("audio")
  if isinstance(getattr(root_config, "dit_config", None), PretrainedConfig):
    multi.append("action_expert")
  if multi:
    return multi

  return ["auto"]


def select_component_config(
  root_config: PretrainedConfig, component: ComponentKind = "text"
) -> tuple[PretrainedConfig, str]:
  """Selects text, vision, audio, encoder, or decoder sub-config from root_config."""
  if component == "vision":
    sub = _find_nested_subconfig(root_config, "vision_config")
    if sub is not None:
      return _inherit_root_dtype(sub, root_config), "vision"
    enc = getattr(root_config, "encoder", None)
    if isinstance(enc, PretrainedConfig):
      enc_vis = getattr(enc, "vision_config", None)
      if isinstance(enc_vis, PretrainedConfig):
        return _inherit_root_dtype(enc_vis, root_config), "vision"
      if _is_standalone_vision_config(enc):
        return _inherit_root_dtype(enc, root_config), "vision"
    if _is_standalone_vision_config(root_config):
      return copy.deepcopy(root_config), "vision"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no vision_config."
    )

  if component in ("audio", "audio_encoder"):
    sub = _find_audio_subconfig(root_config)
    if sub is not None:
      return _inherit_root_dtype(sub, root_config), component
    if _is_standalone_audio_config(root_config):
      return copy.deepcopy(root_config), component
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no audio_config or audio_encoder."
    )

  if component == "audio_decoder":
    sub = _find_nested_subconfig(root_config, "audio_encoder")
    if sub is not None and _is_waveform_codec_config(sub):
      return _inherit_root_dtype(sub, root_config), "audio_decoder"
    if _is_waveform_codec_config(root_config):
      return copy.deepcopy(root_config), "audio_decoder"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no audio codec decoder."
    )

  if component == "encoder":
    if _is_audio_seq2seq_config(root_config) or _is_standalone_audio_config(root_config):
      return copy.deepcopy(root_config), "encoder"
    if _is_t5_family_config(root_config):
      return copy.deepcopy(root_config), "text_encoder"
    audio_sub = _find_audio_subconfig(root_config)
    if audio_sub is not None:
      return _inherit_root_dtype(audio_sub, root_config), "encoder"
    if isinstance(getattr(root_config, "text_encoder", None), PretrainedConfig):
      return _inherit_root_dtype(root_config.text_encoder, root_config), "text_encoder"
    pair = _find_composite_seq2seq_pair(root_config)
    if pair is not None:
      from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

      enc_mt = str(getattr(pair[0], "model_type", ""))
      if enc_mt in MODEL_MAPPING_NAMES:
        enc_sub = _inherit_root_dtype(pair[0], root_config)
        if _is_standalone_vision_config(enc_sub):
          return enc_sub, "vision"
        if _is_standalone_audio_config(enc_sub):
          return enc_sub, "encoder"
        return enc_sub, "text_encoder"
    if _is_generic_seq2seq_config(root_config):
      return copy.deepcopy(root_config), "text_encoder"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no encoder component."
    )

  if component == "decoder":
    if _is_composite_audio_gen_config(root_config):
      return _inherit_root_dtype(root_config.decoder, root_config), "decoder"
    if _is_audio_seq2seq_config(root_config) or _is_generic_seq2seq_config(root_config):
      return copy.deepcopy(root_config), "decoder"
    if _is_waveform_codec_config(root_config):
      return copy.deepcopy(root_config), "audio_decoder"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no decoder component."
    )

  if component in ("action_expert", "dit"):
    sub = getattr(root_config, "dit_config", None)
    if isinstance(sub, PretrainedConfig):
      return _inherit_root_dtype(sub, root_config), "action_expert"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no dit_config (action expert)."
    )

  if component == "text_encoder":
    sub = _find_nested_subconfig(root_config, "text_encoder")
    if sub is not None:
      return _inherit_root_dtype(sub, root_config), "text_encoder"
    if _is_t5_family_config(root_config):
      return copy.deepcopy(root_config), "text_encoder"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no text_encoder."
    )

  if component in ("text", "auto"):
    if _is_composite_audio_gen_config(root_config):
      if component == "text" and isinstance(
        getattr(root_config, "text_encoder", None), PretrainedConfig
      ):
        return _inherit_root_dtype(root_config.text_encoder, root_config), "text_encoder"
      return _inherit_root_dtype(root_config.decoder, root_config), "decoder"
    if component == "auto" and _is_image_classification_arch(root_config):
      vis_sub = _find_nested_subconfig(root_config, "vision_config")
      if vis_sub is not None:
        return _inherit_root_dtype(vis_sub, root_config), "vision"
    for attr in _TEXT_CONFIG_KEYS:
      sub = _find_nested_subconfig(root_config, attr)
      if sub is not None:
        return _inherit_root_dtype(sub, root_config), "text"
    if component == "text" and _is_audio_seq2seq_config(root_config):
      return copy.deepcopy(root_config), "decoder"
    if component == "auto" and _is_standalone_vision_config(root_config):
      return copy.deepcopy(root_config), "vision"
    if component == "auto" and not _is_waveform_codec_config(root_config):
      enc_sub = getattr(root_config, "encoder_config", None)
      if isinstance(enc_sub, PretrainedConfig) and _is_standalone_audio_config(enc_sub):
        return _inherit_root_dtype(enc_sub, root_config), "audio"
    if component == "auto" and _is_standalone_audio_config(root_config):
      return copy.deepcopy(root_config), "audio"
    if component == "auto":
      enc_sub = getattr(root_config, "encoder", None)
      dec_sub = getattr(root_config, "decoder", None)
      if isinstance(enc_sub, PretrainedConfig) and isinstance(dec_sub, PretrainedConfig):
        from transformers.models.auto.modeling_auto import MODEL_MAPPING_NAMES

        enc_mt = str(getattr(enc_sub, "model_type", ""))
        if enc_mt in MODEL_MAPPING_NAMES:
          inherited = _inherit_root_dtype(enc_sub, root_config)
          if _is_standalone_vision_config(inherited):
            return inherited, "vision"
          if _is_standalone_audio_config(inherited):
            return inherited, "audio"
          return inherited, "text"
    if _is_t5_family_config(root_config):
      return copy.deepcopy(root_config), "text_encoder"
    return copy.deepcopy(root_config), "text"

  raise ValueError(f"Unsupported component: {component}")


def _safe_cfg_getattr(config: PretrainedConfig, attr: str, default: Any = None) -> Any:
  """Reads a config attribute safely on transformers v5 heterogeneous per-layer configs."""
  try:
    return getattr(config, attr, default)
  except Exception as exc:
    if type(exc).__name__ == "AmbiguousGlobalPerLayerAttributeError":
      return default
    raise


def _safe_cfg_int(config: PretrainedConfig, attr: str) -> int | None:
  """Returns an integer config attribute, or None for missing / per-layer list values."""
  val = _safe_cfg_getattr(config, attr, None)
  if isinstance(val, int) and not isinstance(val, bool):
    return int(val)
  return None


def _is_readonly_property(obj: Any, attr: str) -> bool:
  desc = inspect.getattr_static(type(obj), attr, None)
  return isinstance(desc, property) and desc.fset is None


def _try_set_layer_sequence(config: PretrainedConfig, attr: str, expected: list[str]) -> bool:
  """Updates a per-layer sequence attribute if writable and verifies it matches `expected`."""
  current = _safe_cfg_getattr(config, attr, None)
  if not isinstance(current, list):
    return True
  if [str(x) for x in current] == expected:
    return True
  if _is_readonly_property(config, attr):
    return False
  try:
    setattr(config, attr, expected)
  except (AttributeError, NotImplementedError, TypeError, ValueError):
    return False
  updated = _safe_cfg_getattr(config, attr, None)
  return isinstance(updated, list) and [str(x) for x in updated] == expected


def _get_num_layers(config: PretrainedConfig) -> int:
  # Prefer concrete instance attributes over computed @property aliases
  # (e.g. LongcatFlashConfig exposes num_hidden_layers = num_layers * 2 as a property).
  for attr in ("num_hidden_layers", "num_layers", "n_layer"):
    if attr in config.__dict__:
      val = config.__dict__[attr]
      if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return int(val)
  fallback = 0
  for attr in ("num_hidden_layers", "num_layers", "n_layer"):
    val = _safe_cfg_int(config, attr)
    if val is not None and val > 0:
      if not _is_readonly_property(config, attr):
        return val
      if fallback == 0:
        fallback = val
  return fallback


def _get_num_experts(config: PretrainedConfig) -> int | None:
  if config.model_type == "nemotron_h" and "moe" not in config.layer_types:
    return None
  for attr in _routing_keys(type(config), _EXPERT_COUNTS):
    val = _safe_cfg_int(config, attr)
    if val is not None and val > 0:
      return val
  return None


def _get_num_experts_per_tok(config: PretrainedConfig) -> int | None:
  if config.model_type == "nemotron_h" and "moe" not in config.layer_types:
    return None
  if granite_routing_disabled(config.model_type, vars(config)):
    return None
  for attr in _routing_keys(type(config), _ROUTING_COUNTS):
    val = _safe_cfg_int(config, attr)
    if val is not None:
      # SparseMixer always concatenates two selections, regardless of top_k.
      if config.model_type == "phimoe" and val != 2:
        raise ValueError("Phi MoE requires num_experts_per_tok=2.")
      experts = _get_num_experts(config)
      if val <= 0 or (experts is not None and val > experts):
        raise ValueError(f"Invalid {attr}={val} for num_experts={experts}.")
      return val
  return None


def _check_sparse_schedule(config: PretrainedConfig, depth: int) -> None:
  family = config.model_type
  v2 = family == "deepseek_v2"

  def dimension(name: str, minimum: int = 1) -> int:
    value = _safe_cfg_int(config, name)
    if value is None or value < minimum:
      raise ValueError(f"Invalid {family} {name}={getattr(config, name, None)!r}.")
    return value

  if family == "lfm2_moe":
    if dimension("num_dense_layers", 0) < depth:
      dimension("moe_intermediate_size")
    return
  if family not in ("dots1", "nemotron_h"):
    dimension("kv_lora_rank")
    if config.q_lora_rank is not None:
      dimension("q_lora_rank")
    dimension("v_head_dim")
    dimension("qk_nope_head_dim", 0)
    if dimension("qk_rope_head_dim") % 2:
      raise ValueError(f"{family} qk_rope_head_dim must contain complete rotary pairs.")
  if family == "nemotron_h":
    if "moe" not in config.layer_types:
      return
    dimension("moe_shared_expert_intermediate_size")
    if config.moe_latent_size is not None:
      dimension("moe_latent_size")
  elif family == "deepseek_v32":
    dimension("index_n_heads")
    dimension("index_head_dim", config.qk_rope_head_dim)
    dimension("index_topk")
    schedule = config.mlp_layer_types
    if (
      not isinstance(schedule, list)
      or len(schedule) != depth
      or any(kind not in ("dense", "sparse") for kind in schedule)
    ):
      raise ValueError(f"Invalid {family} mlp_layer_types for {depth} layers.")
    if "sparse" not in schedule:
      return
  elif dimension("first_k_dense_replace", 0) >= depth:
    return

  dimension("moe_intermediate_size")
  if family != "nemotron_h":
    dimension("n_shared_experts")
  experts = dimension("n_routed_experts")
  top_k = dimension("num_experts_per_tok")
  if v2:
    if config.topk_method == "greedy":
      if top_k > experts:
        raise ValueError("num_experts_per_tok exceeds n_routed_experts.")
      return
    if config.topk_method != "group_limited_greedy":
      raise ValueError(f"Unsupported DeepSeek-V2 topk_method={config.topk_method!r}.")
  groups = dimension("n_group")
  selected = dimension("topk_group")
  # V2 selects groups by maximum score. The other routers sum the best two.
  minimum = 1 if v2 else 2
  if experts % groups or experts // groups < minimum:
    raise ValueError(
      f"n_group={groups} must split {experts} experts evenly with at least {minimum} each."
    )
  if selected > groups:
    raise ValueError(f"topk_group={selected} exceeds n_group={groups}.")
  if top_k > selected * (experts // groups):
    raise ValueError("num_experts_per_tok exceeds the selected groups' capacity.")


_UNIFORM_WINDOW_FAMILIES = ("mistral", "mixtral", "phi3", "starcoder2", "qwen3_moe")
_FULL_ATTENTION_FAMILIES = (
  "llama",
  "deepseek_v2",
  "deepseek_v3",
  "granite",
  "granitemoe",
  "olmo",
  "olmo2",
  "olmoe",
  "falcon",
  "nemotron",
  "phi",
)


def _layer_attn_kind(config: PretrainedConfig, idx: int, layer_attr: str | None = None) -> str:
  model_type = str(_safe_cfg_getattr(config, "model_type", ""))
  # Standard T5/mT5/LongT5/Pop2Piano instantiate relative_attention_bias exclusively on block 0.
  if model_type in ("t5", "mt5", "longt5", "pop2piano"):
    return "relative_bias_attention" if idx == 0 else "full_attention"
  if model_type == "rwkv":
    # Every block uses recurrent WKV. Only the first has an extra pre_ln.
    return "linear_attention_layer0" if idx == 0 else "linear_attention"
  if model_type in _FULL_ATTENTION_FAMILIES:
    return "full_attention"
  if model_type == "deepseek_v32":
    return "indexed_attention"
  if model_type in ("qwen2", "qwen3", "qwen2_moe", "dots1", "smollm3"):
    # The decoder dispatches per layer. A sliding layer needs an effective window.
    if not isinstance(config.layer_types, list):
      raise ValueError(f"Invalid {model_type} layer_types")
    kind = config.layer_types[idx]
    if kind == "sliding_attention":
      if type(config.sliding_window) is not int or config.sliding_window <= 0:
        raise ValueError(f"Invalid {model_type} sliding_window for layer {idx}")
      if model_type == "smollm3" and not config.use_sliding_window:
        raise ValueError(f"SmolLM3 layer {idx} conflicts with use_sliding_window=False")
    elif kind != "full_attention":
      raise ValueError(f"Invalid {model_type} layer_types[{idx}]={kind!r}")
    if model_type == "smollm3" and len(set(config.no_rope_layers)) > 1:
      return f"{kind}:rope={config.no_rope_layers[idx]}"
    return kind
  if model_type in _UNIFORM_WINDOW_FAMILIES:
    # These decoders select one mask for the whole stack from the effective window.
    window = getattr(config, "sliding_window", None)
    if window is not None and (type(window) is not int or window <= 0):
      raise ValueError(f"Invalid {model_type} sliding_window={window!r}")
    return "sliding_attention" if window is not None else "full_attention"
  base_kind: str | None = None
  for seq_attr in ("layer_types", "layers_block_type", "attn_layers"):
    seq = _safe_cfg_getattr(config, seq_attr, None)
    if isinstance(seq, (list, tuple)) and idx < len(seq):
      base_kind = str(seq[idx])
      break
  if base_kind is None:
    cross_layers = _safe_cfg_getattr(config, "cross_attention_layers", None)
    if isinstance(cross_layers, (list, tuple, set)) and cross_layers:
      base_kind = "cross_attention" if idx in cross_layers else "self_attention"
  if base_kind is None:
    for fullatt_attr in ("fullatt_block_indexes", "global_attn_indexes"):
      fullatt_indexes = _safe_cfg_getattr(config, fullatt_attr, None)
      if isinstance(fullatt_indexes, (list, tuple, set)) and fullatt_indexes:
        base_kind = "full_attention" if idx in fullatt_indexes else "window_attention"
        break
  if base_kind is None and model_type == "xlstm":
    base_kind = "mlstm"
  if base_kind is None:
    if _safe_cfg_getattr(config, "use_sliding_window", False):
      max_window_layers = _safe_cfg_int(config, "max_window_layers")
      if max_window_layers is not None:
        base_kind = "sliding_attention" if idx >= max_window_layers else "full_attention"
      else:
        base_kind = "sliding_attention"
    else:
      base_kind = "full_attention"
  indexer_types = _safe_cfg_getattr(config, "indexer_types", None)
  if (
    isinstance(indexer_types, (list, tuple))
    and idx < len(indexer_types)
    and len({str(x) for x in indexer_types}) > 1
  ):
    base_kind = f"{base_kind}:idx={indexer_types[idx]}"
  no_rope_layers = _safe_cfg_getattr(config, "no_rope_layers", None)
  if (
    isinstance(no_rope_layers, (list, tuple))
    and idx < len(no_rope_layers)
    and len({int(bool(x)) for x in no_rope_layers}) > 1
  ):
    base_kind = f"{base_kind}:rope={int(bool(no_rope_layers[idx]))}"
  attn_win = _safe_cfg_getattr(config, "attention_window", None)
  if (
    isinstance(attn_win, (list, tuple))
    and idx < len(attn_win)
    and len({int(x) for x in attn_win if isinstance(x, int)}) > 1
  ):
    base_kind = f"{base_kind}:win={attn_win[idx]}"
  # Pegasus-X staggers the encoder's local windows only.
  if (
    layer_attr != "decoder_layers"
    and _safe_cfg_getattr(config, "stagger_local_blocks", False)
    and idx % 2 == 1
  ):
    base_kind = f"{base_kind}:staggered"
  ple_ids = _safe_cfg_getattr(config, "ple_layer_ids", None)
  if isinstance(ple_ids, (list, tuple)) and (idx + 1) in ple_ids:
    # `ple_layer_ids` is 1-indexed (`layer_idx + 1`) in qwen4_moe / qwen4_exp, and each
    # entry can instantiate a distinct hashed n-gram embedding table & multiplier seed.
    ple_pos = list(ple_ids).index(idx + 1)
    base_kind = f"{base_kind}:ple={ple_pos}"
  # ModernBERT omits attn_norm on layer 0. Stacked-frame ASR expands the layer-0 input dim.
  # Zaya omits router_states_scale (`use_eda`) on layer 0; Inkling2 omits `attention_input` on layer 0;
  # GraniteSpeech runs a mid-stack CTC auxiliary head at `idx == num_layers // 2` (skipped if folded to 1 layer).
  if idx == 0 and (
    model_type
    in (
      "modernbert",
      "modernvbert",
      "modernbert-decoder",
      "zaya",
      "inkling2",
      "inkling2_text",
      "granite_speech_encoder",
      "granite_speech_plus_encoder",
    )
    or (_safe_cfg_int(config, "num_stacked_frames") or 1) > 1
  ):
    return f"{base_kind}_layer0"
  # Fun-ASR-Nano adds final_layernorm only on the last transcription layer and final encoder layer.
  ts_layers = _safe_cfg_int(config, "num_timestamp_prediction_layers")
  total_layers = _safe_cfg_int(config, "num_hidden_layers")
  if (
    ts_layers is not None
    and total_layers is not None
    and idx in (total_layers - ts_layers - 1, total_layers - 1)
  ):
    return f"{base_kind}_final_norm"
  # GPTNeoXJapanese activates attention.dense_bias exclusively on the last layer (`layer_number == num_hidden_layers - 1`).
  if model_type == "gpt_neox_japanese" and total_layers is not None and idx == total_layers - 1:
    return f"{base_kind}_last_layer"
  return base_kind


def _layer_ffn_kind(config: PretrainedConfig, idx: int) -> str:
  family = getattr(config, "model_type", None)
  if family == "nemotron_h":
    return "moe" if config.layer_types[idx] == "moe" else "dense"
  # Extra schedule keys can survive deserialization without selecting a block.
  if family in ("deepseek_v2", "deepseek_v3", "dots1"):
    return "dense" if idx < config.first_k_dense_replace else "moe"
  if family == "lfm2_moe":
    return "dense" if idx < config.num_dense_layers else "moe"
  if family in ("granitemoe", "granitemoehybrid", "mixtral", "olmoe", "phimoe", "qwen4_moe_text"):
    return "dense" if granite_routing_disabled(family, vars(config)) else "moe"
  if family in _QWEN_SPARSE_STEPS:
    # These decoders instantiate a router even for one expert. Other families'
    # schedule keys can survive deserialization but never select a Qwen block.
    sparse = idx not in config.mlp_only_layers and (idx + 1) % config.decoder_sparse_step == 0
    return "moe" if sparse else "dense"
  mlp_layer_types = _safe_cfg_getattr(config, "mlp_layer_types", None)
  if isinstance(mlp_layer_types, (list, tuple)) and idx < len(mlp_layer_types):
    return str(mlp_layer_types[idx])
  num_experts = _get_num_experts(config)
  if not num_experts or num_experts <= 1:
    return "dense"
  for dense_prefix_attr in ("first_k_dense_replace", "num_dense_layers"):
    first_k_dense = _safe_cfg_int(config, dense_prefix_attr)
    if first_k_dense is not None and idx < first_k_dense:
      return "dense"
  moe_start = _safe_cfg_int(config, "moe_layer_start_index")
  if moe_start is not None:
    moe_end = _safe_cfg_int(config, "moe_layer_end_index")
    moe_interval = _safe_cfg_int(config, "moe_layer_interval") or 1
    in_range = idx >= moe_start and (moe_end is None or idx <= moe_end)
    if not in_range or (moe_interval > 1 and (idx - moe_start) % moe_interval != 0):
      return "dense"
    return "moe"
  mlp_only = _safe_cfg_getattr(config, "mlp_only_layers", None)
  if isinstance(mlp_only, (list, tuple, set)) and idx in mlp_only:
    return "dense"
  sparse_step = _safe_cfg_int(config, "decoder_sparse_step")
  if sparse_step is not None and sparse_step > 1:
    return "moe" if (idx + 1) % sparse_step == 0 else "dense"
  return "moe"


def _has_kv_sharing(config: PretrainedConfig) -> bool:
  val = _safe_cfg_int(config, "num_kv_shared_layers")
  if val is not None and val > 0:
    return True
  kv_sources = _safe_cfg_getattr(config, "kv_source_layers", None)
  if isinstance(kv_sources, (list, tuple)) and kv_sources:
    return any(isinstance(src, int) and src != idx for idx, src in enumerate(kv_sources))
  return False


def _is_non_uniform_layer_stack(
  config: PretrainedConfig, *, layer_attr: str | None, num_layers: int = 0
) -> bool:
  """Returns True for hierarchical, weight-shared, looped, or dual unsplit stacks."""
  # A two-block RWKV representative skips periodic divisions of the hidden state.
  if (
    config.model_type == "rwkv" and 0 < (_safe_cfg_int(config, "rescale_every") or 0) <= num_layers
  ):
    return True
  hidden_sizes = _safe_cfg_getattr(config, "hidden_sizes", None)
  if (
    isinstance(hidden_sizes, (list, tuple)) and len(hidden_sizes) > 1 and len(set(hidden_sizes)) > 1
  ):
    return True
  depths = _safe_cfg_getattr(config, "depths", None)
  if isinstance(depths, (list, tuple)) and len(depths) > 1:
    return True
  if _safe_cfg_getattr(config, "width_coefficient", None) is not None:
    return True
  # Hierarchical recurrent stack configs (e.g. hrm_text) repeat sub-stacks independent of num_hidden_layers.
  if _safe_cfg_int(config, "num_layers_per_stack") is not None:
    return True
  # Cross-layer weight sharing (e.g. ALBERT: num_hidden_groups < num_hidden_layers)
  # loops over shared layer groups, so shrinking num_hidden_layers drops forward FLOPs.
  num_hidden_groups = _safe_cfg_int(config, "num_hidden_groups")
  if num_hidden_groups is not None and 0 < num_hidden_groups < num_layers:
    return True
  # Looped transformer stacks (e.g. inkling2_loop) repeat an inner layer span with extra loop gates.
  loop_passes = _safe_cfg_int(config, "loop_num_passes")
  if loop_passes is not None and loop_passes > 1:
    return True
  # Periodic extra cross-attention aligner blocks (e.g. evolla) break uniform layer folding.
  aligner_layers = _safe_cfg_int(config, "aligner_num_add_layers")
  if aligner_layers is not None and aligner_layers > 0:
    return True
  # Shared-transformer hybrid blocks (e.g. Zamba) tie one transformer across all `hybrid` layers.
  block_types = _safe_cfg_getattr(config, "layers_block_type", None)
  if (
    isinstance(block_types, (list, tuple))
    and _safe_cfg_int(config, "attn_layer_period") is not None
    and sum(1 for x in block_types if x == "hybrid") > 1
  ):
    return True
  if layer_attr is None:
    for enc_attr, dec_attr in (
      ("encoder_layers", "decoder_layers"),
      ("encoder_num_hidden_layers", "decoder_num_hidden_layers"),
    ):
      enc_l = _safe_cfg_int(config, enc_attr)
      dec_l = _safe_cfg_int(config, dec_attr)
      if enc_l is not None and enc_l > 0 and dec_l is not None and dec_l > 0:
        return True
    if _safe_cfg_int(config, "speech_encoder_layers") is not None:
      return True
  return False


def _gpt_neo_layer_types(config: PretrainedConfig) -> list[str]:
  # Older GPT-Neo blocks select attention directly from attention_layers.
  # Newer releases also use layer_types to choose the mask for each block.
  kinds = {"global": "full_attention", "local": "sliding_attention"}
  layers = config.attention_layers
  if any(t not in kinds for t in layers):
    raise ValueError("Unknown GPT-Neo attention_layers entry.")
  expected = [kinds[t] for t in layers]
  if getattr(config, "layer_types", expected) != expected:
    raise ValueError("GPT-Neo layer_types disagrees with attention_layers.")
  return expected


def plan_layer_folding(
  config: PretrainedConfig,
  fold_layers: bool = True,
  *,
  layer_attr: str | None = None,
) -> tuple[PretrainedConfig, LayerFoldingInfo]:
  """Folds repeated identical layers into unique representative archetypes.

  Keeps all width dimensions (hidden_size, heads, intermediate_size, vocab_size,
  num_experts) 100% intact while reducing layer count to unique layer archetypes.
  When `layer_attr` is provided (e.g. `"encoder_layers"` or `"decoder_layers"` on
  Whisper), only that specific stack attribute is read and folded.
  """
  _check_dimensions(vars(config), type(config), raw=False)
  _check_effective_config(config)
  if getattr(config, "model_type", None) == "gpt_neo":
    config = copy.copy(config)
    config.layer_types = _gpt_neo_layer_types(config)
  traced_cfg = copy.deepcopy(config)
  if layer_attr is not None:
    raw_count = getattr(config, layer_attr, None)
    num_layers = raw_count if isinstance(raw_count, int) and raw_count > 0 else 0
  else:
    num_layers = _get_num_layers(config)
  # Reject inconsistent original schedules before a representative can hide the error.
  if getattr(config, "model_type", None) in (
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "dots1",
    "lfm2_moe",
    "nemotron_h",
  ):
    _check_sparse_schedule(config, num_layers)
  if layer_attr is None:
    schedule = _safe_cfg_getattr(config, "layer_types")
    if isinstance(schedule, (list, tuple)) and num_layers and len(schedule) != num_layers:
      raise ValueError(f"layer_types has {len(schedule)} entries for {num_layers} layers.")
    # These forwards never dispatch on layer_types, but a supplied list would
    # override the observed per-layer label in the evidence export.
    if (
      schedule is not None
      and config.model_type
      in (*_UNIFORM_WINDOW_FAMILIES, *_FULL_ATTENTION_FAMILIES, "deepseek_v32", "rwkv")
      and (
        not isinstance(schedule, (list, tuple))
        or any(label != _layer_attn_kind(config, i) for i, label in enumerate(schedule))
      )
    ):
      raise ValueError(f"{config.model_type} layer_types disagrees with the executed attention.")
  _get_num_experts_per_tok(config)
  if num_layers <= 0:
    return traced_cfg, LayerFoldingInfo(
      folded=False, original_num_layers=0, traced_num_layers=0, mappings=[]
    )

  def _unfolded_result() -> tuple[PretrainedConfig, LayerFoldingInfo]:
    unfolded_mappings = [
      LayerGroupMapping(
        traced_layer_idx=i,
        archetype=f"{_layer_attn_kind(config, i, layer_attr)}|{_layer_ffn_kind(config, i)}",
        original_layer_indices=[i],
        repeat_count=1,
      )
      for i in range(num_layers)
    ]
    return copy.deepcopy(config), LayerFoldingInfo(
      folded=False,
      original_num_layers=num_layers,
      traced_num_layers=num_layers,
      mappings=unfolded_mappings,
    )

  if (
    not fold_layers
    or num_layers == 1
    or _has_kv_sharing(config)
    or bool(_safe_cfg_getattr(config, "is_heterogeneous", False))
    or _is_non_uniform_layer_stack(config, layer_attr=layer_attr, num_layers=num_layers)
  ):
    return _unfolded_result()

  groups: dict[str, list[int]] = {}
  order: list[str] = []
  attn_by_key: dict[str, str] = {}
  ffn_by_key: dict[str, str] = {}
  for idx in range(num_layers):
    attn_kind = _layer_attn_kind(config, idx, layer_attr)
    ffn_kind = _layer_ffn_kind(config, idx)
    key = f"{attn_kind}|{ffn_kind}"
    if key not in groups:
      groups[key] = []
      order.append(key)
      attn_by_key[key] = attn_kind
      ffn_by_key[key] = ffn_kind
    groups[key].append(idx)

  if len(order) == num_layers:
    mappings = [
      LayerGroupMapping(
        traced_layer_idx=i,
        archetype=order[i],
        original_layer_indices=groups[order[i]],
        repeat_count=1,
      )
      for i in range(num_layers)
    ]
    return traced_cfg, LayerFoldingInfo(
      folded=False,
      original_num_layers=num_layers,
      traced_num_layers=num_layers,
      mappings=mappings,
    )

  mappings = [
    LayerGroupMapping(
      traced_layer_idx=traced_idx,
      archetype=key,
      original_layer_indices=groups[key],
      repeat_count=len(groups[key]),
    )
    for traced_idx, key in enumerate(order)
  ]
  traced_num = len(mappings)

  try:
    if layer_attr is not None:
      setattr(traced_cfg, layer_attr, traced_num)
    else:
      dict_attrs = [
        attr
        for attr in ("num_hidden_layers", "num_layers", "n_layer")
        if attr in traced_cfg.__dict__
        and isinstance(traced_cfg.__dict__[attr], int)
        and not isinstance(traced_cfg.__dict__[attr], bool)
      ]
      target_attrs = dict_attrs or [
        attr
        for attr in ("num_hidden_layers", "num_layers", "n_layer")
        if _safe_cfg_int(traced_cfg, attr) is not None
        and not _is_readonly_property(traced_cfg, attr)
      ]
      for attr in target_attrs:
        setattr(traced_cfg, attr, traced_num)
      if _safe_cfg_int(traced_cfg, "num_blocks") == num_layers and not _is_readonly_property(
        traced_cfg, "num_blocks"
      ):
        traced_cfg.num_blocks = traced_num
    if _safe_cfg_int(
      config, "num_timestamp_prediction_layers"
    ) is not None and not _is_readonly_property(traced_cfg, "num_timestamp_prediction_layers"):
      traced_cfg.num_timestamp_prediction_layers = 0
  except (AttributeError, NotImplementedError, TypeError, ValueError):
    return _unfolded_result()

  orig_attn_indices = _safe_cfg_getattr(config, "attn_layer_indices", None)
  if isinstance(orig_attn_indices, list) and not _is_readonly_property(
    traced_cfg, "attn_layer_indices"
  ):
    traced_cfg.attn_layer_indices = [
      i for i, k in enumerate(order) if groups[k][0] in orig_attn_indices
    ]

  orig_layer_types = _safe_cfg_getattr(config, "layer_types", None)
  if getattr(config, "model_type", None) == "gpt_neo":
    selected = [config.attention_layers[groups[k][0]] for k in order]
    traced_cfg.attention_layers = selected
    traced_cfg.attention_types = [[selected, 1]]
  if isinstance(orig_layer_types, list) and len(orig_layer_types) == num_layers:
    expected_lt = [str(orig_layer_types[groups[k][0]]) for k in order]
    if not _try_set_layer_sequence(traced_cfg, "layer_types", expected_lt):
      return _unfolded_result()

  orig_block_types = _safe_cfg_getattr(config, "layers_block_type", None)
  if isinstance(orig_block_types, list) and len(orig_block_types) == num_layers:
    expected_lbt = [str(orig_block_types[groups[k][0]]) for k in order]
    if not _try_set_layer_sequence(traced_cfg, "layers_block_type", expected_lbt):
      return _unfolded_result()

  orig_attn_layers = _safe_cfg_getattr(config, "attn_layers", None)
  if (
    isinstance(orig_attn_layers, (list, tuple))
    and len(orig_attn_layers) == num_layers
    and not _is_readonly_property(traced_cfg, "attn_layers")
  ):
    expected_al = [str(orig_attn_layers[groups[k][0]]) for k in order]
    traced_cfg.attn_layers = (
      tuple(expected_al) if isinstance(orig_attn_layers, tuple) else expected_al
    )

  orig_mlp_types = _safe_cfg_getattr(config, "mlp_layer_types", None)
  if isinstance(orig_mlp_types, list) and len(orig_mlp_types) == num_layers:
    expected_mlt = [str(orig_mlp_types[groups[k][0]]) for k in order]
    if not _try_set_layer_sequence(traced_cfg, "mlp_layer_types", expected_mlt):
      return _unfolded_result()

  orig_indexer_types = _safe_cfg_getattr(config, "indexer_types", None)
  if isinstance(orig_indexer_types, list) and len(orig_indexer_types) == num_layers:
    expected_it = [str(orig_indexer_types[groups[k][0]]) for k in order]
    if not _try_set_layer_sequence(traced_cfg, "indexer_types", expected_it):
      return _unfolded_result()

  orig_no_rope = _safe_cfg_getattr(config, "no_rope_layers", None)
  if (
    isinstance(orig_no_rope, (list, tuple))
    and len(orig_no_rope) == num_layers
    and not _is_readonly_property(traced_cfg, "no_rope_layers")
  ):
    expected_nr = [orig_no_rope[groups[k][0]] for k in order]
    traced_cfg.no_rope_layers = (
      tuple(expected_nr) if isinstance(orig_no_rope, tuple) else expected_nr
    )

  orig_attn_win = _safe_cfg_getattr(config, "attention_window", None)
  if (
    isinstance(orig_attn_win, (list, tuple))
    and len(orig_attn_win) == num_layers
    and not _is_readonly_property(traced_cfg, "attention_window")
  ):
    expected_aw = [orig_attn_win[groups[k][0]] for k in order]
    traced_cfg.attention_window = (
      tuple(expected_aw) if isinstance(orig_attn_win, tuple) else expected_aw
    )

  orig_hybrid_ids = _safe_cfg_getattr(config, "hybrid_layer_ids", None)
  if (
    isinstance(orig_hybrid_ids, list)
    and orig_hybrid_ids
    and not _is_readonly_property(traced_cfg, "hybrid_layer_ids")
  ):
    # Shared-weight hybrid architectures (e.g. Zamba/Zamba2) map original layer IDs
    # into fixed tie_weights_keys / layer_dic lookup tables; preserve unfolded layers
    # unless hybrid indices remain trivially consistent.
    return _unfolded_result()

  for fullatt_attr in ("fullatt_block_indexes", "global_attn_indexes"):
    orig_fullatt = _safe_cfg_getattr(config, fullatt_attr, None)
    if isinstance(orig_fullatt, (list, tuple)) and not _is_readonly_property(
      traced_cfg, fullatt_attr
    ):
      remapped_fullatt = [i for i, k in enumerate(order) if groups[k][0] in orig_fullatt]
      setattr(
        traced_cfg,
        fullatt_attr,
        tuple(remapped_fullatt) if isinstance(orig_fullatt, tuple) else remapped_fullatt,
      )

  if isinstance(_safe_cfg_getattr(traced_cfg, "cross_attention_layers", None), list):
    traced_cfg.cross_attention_layers = [
      i for i, k in enumerate(order) if attn_by_key[k] == "cross_attention"
    ]

  orig_ple_ids = _safe_cfg_getattr(config, "ple_layer_ids", None)
  if (
    isinstance(orig_ple_ids, (list, tuple))
    and orig_ple_ids
    and not _is_readonly_property(traced_cfg, "ple_layer_ids")
  ):
    orig_to_traced_1b = {groups[k][0] + 1: i + 1 for i, k in enumerate(order)}
    remapped_ple = [orig_to_traced_1b[lid] for lid in orig_ple_ids if lid in orig_to_traced_1b]
    traced_cfg.ple_layer_ids = (
      tuple(remapped_ple) if isinstance(orig_ple_ids, tuple) else remapped_ple
    )

  # Align MoE vs dense layer assignment flags to the folded representative indices.
  dense_indices = [i for i, k in enumerate(order) if ffn_by_key[k] == "dense"]
  moe_indices = [i for i, k in enumerate(order) if ffn_by_key[k] != "dense"]
  if moe_indices:
    leading_dense = 0
    for i, k in enumerate(order):
      if ffn_by_key[k] == "dense":
        leading_dense = i + 1
      else:
        break
    if _safe_cfg_getattr(
      traced_cfg, "decoder_sparse_step", None
    ) is not None and not _is_readonly_property(traced_cfg, "decoder_sparse_step"):
      traced_cfg.decoder_sparse_step = 1
    if _safe_cfg_getattr(
      traced_cfg, "mlp_only_layers", None
    ) is not None and not _is_readonly_property(traced_cfg, "mlp_only_layers"):
      traced_cfg.mlp_only_layers = dense_indices
    for dense_prefix_attr in ("first_k_dense_replace", "num_dense_layers"):
      if _safe_cfg_getattr(
        traced_cfg, dense_prefix_attr, None
      ) is not None and not _is_readonly_property(traced_cfg, dense_prefix_attr):
        setattr(traced_cfg, dense_prefix_attr, leading_dense)
    if _safe_cfg_int(traced_cfg, "moe_layer_start_index") is not None and not _is_readonly_property(
      traced_cfg, "moe_layer_start_index"
    ):
      traced_cfg.moe_layer_start_index = moe_indices[0]
      if _safe_cfg_int(traced_cfg, "moe_layer_end_index") is not None and not _is_readonly_property(
        traced_cfg, "moe_layer_end_index"
      ):
        traced_cfg.moe_layer_end_index = moe_indices[-1]
      if _safe_cfg_int(traced_cfg, "moe_layer_interval") is not None and not _is_readonly_property(
        traced_cfg, "moe_layer_interval"
      ):
        traced_cfg.moe_layer_interval = 1

  return traced_cfg, LayerFoldingInfo(
    folded=True,
    original_num_layers=num_layers,
    traced_num_layers=traced_num,
    mappings=mappings,
  )


_UNQUANTIZED_MODULE_TOKENS = (
  "embed_tokens",
  "word_embeddings",
  "wte",
  "wpe",
  "lm_head",
)


def _extract_raw_quantization_dict(config: PretrainedConfig) -> dict[str, Any] | None:
  raw = getattr(config, "quantization_config", None)
  if raw is None:
    return None
  if isinstance(raw, dict):
    return copy.deepcopy(raw)
  to_dict = getattr(raw, "to_dict", None)
  if callable(to_dict):
    data = to_dict()
    if isinstance(data, dict):
      return data
  return None


def extract_quantization_info(
  original_config: PretrainedConfig,
  root_config: PretrainedConfig | None = None,
) -> QuantizationInfo | None:
  """Parses Hugging Face quantization_config into structured QuantizationInfo."""
  raw = _extract_raw_quantization_dict(original_config)
  if raw is None and root_config is not None:
    raw = _extract_raw_quantization_dict(root_config)
  return parse_quantization_dict(raw)


def _is_quantized_param(fqn: str, shape: list[int], quantization: QuantizationInfo) -> bool:
  if len(shape) < 2:
    return False
  if any(tok in fqn for tok in _UNQUANTIZED_MODULE_TOKENS):
    return False
  return not any(skip and skip in fqn for skip in quantization.modules_to_not_convert)


_MOE_PARENT_TOKENS: frozenset[str] = frozenset(
  {
    "mlp",
    "moe",
    "block_sparse_moe",
    "sparse_moe",
    "feed_forward",
    "ffn",
    "moe_block",
    "sparse_moe_block",
    "experts_layer",
  }
)

_EMBEDDING_TOKENS: frozenset[str] = frozenset(
  {
    "embed_tokens",
    "embed_tokens_per_layer",
    "embed_positions",
    "embeddings",
    "word_embeddings",
    "token_embeddings",
    "position_embeddings",
    "token_type_embeddings",
    "tok_embeddings",
    "wte",
    "wpe",
    "embed_in",
    "patch_embed",
    "patch_embedding",
    "patch_embeddings",
    "patch_projection",
    "pos_embed",
    "position_embedding",
    "positional_embedding",
    "shared",
    "shared_embedding",
    "embed_scale",
    "embed_vision",
    "embed_audio",
    "ple_embedding",
    "ngram_embedding",
  }
)

_EMBEDDING_LEAF_TOKENS: frozenset[str] = frozenset(
  {
    "position_embeddings",
    "positional_embedding",
    "pos_embed",
    "cls_token",
    "mask_token",
    "dist_token",
    "class_embedding",
    "register_tokens",
  }
)

_OUTPUT_HEAD_EXACT_TOKENS: frozenset[str] = frozenset(
  {
    "lm_head",
    "embed_out",
    "proj_out",
    "logits_dense",
    "classifier",
    "ctc_head",
  }
)

_OUTPUT_HEAD_SOFT_TOKENS: frozenset[str] = frozenset(
  {
    "head",
    "score",
    "cls",
    "predictions",
    "output_projection",
    "decoder_head",
    "action_head",
  }
)

_ATTN_SSM_TOKENS: frozenset[str] = frozenset(
  {
    "self_attn",
    "attn",
    "attention",
    "selfattention",
    "encdecattention",
    "cross_attn",
    "encoder_attn",
    "attn1",
    "attn2",
    "linear_attn",
    "mamba",
    "mamba2",
    "mlstm_layer",
    "ssm",
    "temporal_mixer",
    "spatial_attn",
    "time_mix",
    "gated_delta_net",
    "delta_net",
    "gla",
    "retnet",
    "hyena",
    "conv_mixer",
    "short_conv",
    "long_conv",
    "recurrent",
    "indexer",
  }
)

_DENSE_FFN_TOKENS: frozenset[str] = frozenset(
  {
    "mlp",
    "ffn",
    "ff",
    "feed_forward",
    "feedforward",
    "densereludense",
    "densegatedactdense",
    "intermediate",
    "channel_mix",
    "pwff",
    "positionwise_feed_forward",
    "pointwise_conv",
    "feed_forward_1",
    "feed_forward_2",
    "residual_mlp",
  }
)

_DENSE_FFN_PROJ_TOKENS: frozenset[str] = frozenset(
  {
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "fc1",
    "fc2",
    "wi",
    "wo",
    "wi_0",
    "wi_1",
    "w1",
    "w2",
    "w3",
    "dense_h_to_4h",
    "dense_4h_to_h",
    "c_fc",
  }
)


def _is_norm_segment(seg: str) -> bool:
  if seg in (
    "norm",
    "ln",
    "pre_ln",
    "ln_f",
    "ln_in",
    "ln_out",
    "ln_attn",
    "ln_mlp",
    "ln_q",
    "ln_k",
  ):
    return True
  if (
    "layernorm" in seg
    or "layer_norm" in seg
    or "rmsnorm" in seg
    or "rms_norm" in seg
    or "group_norm" in seg
    or "groupnorm" in seg
    or "batch_norm" in seg
    or "batchnorm" in seg
  ):
    return True
  if seg.endswith("_norm") or seg.startswith("norm_"):
    return True
  if seg.startswith("norm") and len(seg) > 4 and seg[4:].isdigit():
    return True
  return seg.startswith("ln") and len(seg) > 2 and (seg[2] == "_" or seg[2:].isdigit())


def classify_param_bucket(fqn: str) -> str:
  """Maps a parameter FQN deterministically into one of the 9 `ParamBreakdown` buckets."""
  parts = [p.lower() for p in fqn.split(".") if p]
  if not parts:
    return "other"
  mod_parts = parts[:-1]
  leaf = parts[-1]
  last_mod = mod_parts[-1] if mod_parts else ""

  if last_mod and _is_norm_segment(last_mod):
    return "norm"
  if any(
    p in ("shared_expert", "shared_experts", "shared_expert_gate", "shared_mlp", "shared_ffn")
    or p.startswith("shared_expert")
    for p in mod_parts
  ):
    return "moe_shared"
  if any(p in ("experts", "local_experts", "routed_experts", "switch_mlp") for p in mod_parts):
    return "moe_routed"
  if any(p in ("router", "gate_network", "moe_gate") or p.endswith("_router") for p in mod_parts):
    return "router"
  if last_mod in ("gate", "wg") and any(p in _MOE_PARENT_TOKENS for p in mod_parts[:-1]):
    return "router"
  if any(p in _EMBEDDING_TOKENS for p in mod_parts) or leaf in _EMBEDDING_LEAF_TOKENS:
    return "embedding"
  if any(p in _OUTPUT_HEAD_EXACT_TOKENS for p in mod_parts):
    return "output_head"
  if any(
    p in _ATTN_SSM_TOKENS
    or p.endswith(("_attn", "_attention"))
    or "self_attention" in p
    or "cross_attention" in p
    for p in mod_parts
  ):
    return "attention_or_ssm"
  if "mixer" in mod_parts and last_mod not in _DENSE_FFN_PROJ_TOKENS:
    return "attention_or_ssm"
  if (
    any(
      p in _DENSE_FFN_TOKENS or p.startswith("ffn_") or p.endswith(("_mlp", "_ffn"))
      for p in mod_parts
    )
    or last_mod in _DENSE_FFN_PROJ_TOKENS
    or (len(mod_parts) >= 2 and mod_parts[-2] == "output" and last_mod == "dense")
  ):
    return "dense_ffn"
  if any(p in _OUTPUT_HEAD_SOFT_TOKENS for p in mod_parts):
    return "output_head"
  return "other"


def _named_targets(
  model: nn.Module | Sequence[nn.Module | tuple[str, nn.Module]],
) -> list[tuple[str, nn.Module]]:
  return (
    [("", model)]
    if isinstance(model, nn.Module)
    else [item if isinstance(item, tuple) else ("", item) for item in model]
  )


def _unfolded_prefixes(targets: list[tuple[str, nn.Module]], folding: LayerFoldingInfo) -> set[str]:
  # Skip embedded auxiliary layer stacks that were not shrunk during folding
  # (e.g. image_encoder / audio_embed / protein_encoder kept inside a text model).
  unfolded_prefixes: set[str] = set()
  if folding.folded:
    traced_per_token: dict[str | None, int] = {}
    for m in folding.mappings:
      tok = m.archetype.split("|", 1)[0] if "|" in m.archetype else None
      if tok not in _FOLDABLE_LAYER_TOKENS:
        tok = None
      traced_per_token[tok] = traced_per_token.get(tok, 0) + 1
    for root, mod in targets:
      for fqn, _ in mod.named_modules(prefix=root):
        seg = find_folded_layer_segment(fqn)
        if seg is None:
          continue
        prefix, layer_idx, token, _ = seg
        expected = traced_per_token.get(
          token, traced_per_token.get(None, folding.traced_num_layers)
        )
        if layer_idx >= expected:
          unfolded_prefixes.add(prefix)
  return unfolded_prefixes


def _tensor_repeat(fqn: str, folding: LayerFoldingInfo, unfolded_prefixes: set[str]) -> int:
  seg = find_folded_layer_segment(fqn) if folding.folded else None
  if seg is None or seg[0] in unfolded_prefixes:
    return 1
  return lookup_folded_repeat(folding, seg[2], seg[1], namespace=fqn.replace(".", "/"))


def compute_buffer_stats(
  model: nn.Module | Sequence[nn.Module | tuple[str, nn.Module]],
  folding: LayerFoldingInfo,
) -> BufferStats:
  """Count registered buffers in the same scope as the parameters, before export."""
  # An alias registered as persistent anywhere belongs to the persistent total once.
  unique: dict[int, tuple[str, torch.Tensor, bool]] = {}
  targets = _named_targets(model)
  unfolded_prefixes = _unfolded_prefixes(targets, folding)
  for prefix, target in targets:
    for path, module in target.named_modules(prefix=prefix):
      for name, buf in module.named_buffers(recurse=False, remove_duplicate=False):
        persistent = name not in module._non_persistent_buffers_set
        previous = unique.get(id(buf))
        if previous is None or (persistent and not previous[2]):
          unique[id(buf)] = (f"{path}.{name}" if path else name, buf, persistent)

  elements = {True: 0, False: 0}
  sizes = {True: 0, False: 0}
  for fqn, buf, persistent in unique.values():
    repeat = _tensor_repeat(fqn, folding, unfolded_prefixes)
    elements[persistent] += buf.numel() * repeat
    sizes[persistent] += buf.nbytes * repeat
  return BufferStats(
    persistent_elements=elements[True],
    persistent_bytes=sizes[True],
    non_persistent_elements=elements[False],
    non_persistent_bytes=sizes[False],
  )


def compute_param_stats(
  model: nn.Module | Sequence[nn.Module | tuple[str, nn.Module]],
  folding: LayerFoldingInfo,
  quantization: QuantizationInfo | None = None,
) -> tuple[int, int, int, int, int | None, ParamBreakdown]:
  """Computes exact traced, full, optional quantized param stats, and functional breakdown.

  Deduplicates shared/tied parameters (e.g. embed_tokens & lm_head, crediting tied pairs to
  `embedding` regardless of module traversal order) while scaling each traced representative
  layer by its exact repeat_count. Guarantees `breakdown.total() == full_param_count`.
  """
  targets = _named_targets(model)
  seen_bucket: dict[int, tuple[str, int]] = {}
  buckets: dict[str, int] = {
    "embedding": 0,
    "attention_or_ssm": 0,
    "dense_ffn": 0,
    "moe_routed": 0,
    "moe_shared": 0,
    "router": 0,
    "norm": 0,
    "output_head": 0,
    "other": 0,
  }
  traced_count = 0
  traced_bytes = 0
  full_count = 0
  full_bytes = 0
  quant_bytes_acc = 0
  quant_bits = quantization.bits if quantization is not None else None

  unfolded_prefixes = _unfolded_prefixes(targets, folding)
  for fqn_prefix, mod in targets:
    for raw_fqn, param in mod.named_parameters(remove_duplicate=False):
      fqn = f"{fqn_prefix}.{raw_fqn}" if fqn_prefix else raw_fqn
      bucket = classify_param_bucket(fqn)
      # Both RG-LRU and sliding attention live under a generic temporal_block.
      if bucket == "other" and "temporal_block." in raw_fqn:
        owner = raw_fqn.rsplit(".", 2)[0]
        if owner.rpartition(".")[2] == "temporal_block" and type(
          mod.get_submodule(owner)
        ).__name__ in ("RecurrentGemmaAttention", "RecurrentGemmaRecurrentBlock"):
          bucket = "attention_or_ssm"
      if bucket == "attention_or_ssm" and ".mixer." in raw_fqn:
        # Nemotron-H uses "mixer" for attention, SSM, dense and sparse blocks.
        # The latent projections run once per token, outside the top-k bank.
        owner, _, projection = raw_fqn.rpartition(".")[0].rpartition(".")
        if (
          projection in ("gate", "fc1_latent_proj", "fc2_latent_proj")
          and type(mod.get_submodule(owner)).__name__ == "NemotronHMoE"
        ):
          bucket = "router" if projection == "gate" else "dense_ffn"
      # LFM2 calls its sequence mixer "conv". Only its kernel and projections
      # belong with short_conv, not an arbitrary convolution or linear bridge.
      if bucket == "other" and raw_fqn.endswith((".weight", ".bias")):
        parent, _, child = raw_fqn.rpartition(".")[0].rpartition(".")
        if child in ("conv", "in_proj", "out_proj") and type(
          mod.get_submodule(parent)
        ).__name__ in ("Lfm2ShortConv", "Lfm2MoeShortConv"):
          bucket = "attention_or_ssm"
      pid = id(param)
      prev = seen_bucket.get(pid)
      if prev is not None:
        if prev[0] == "output_head" and bucket == "embedding":
          buckets["output_head"] -= prev[1]
          buckets["embedding"] += prev[1]
          seen_bucket[pid] = ("embedding", prev[1])
        continue
      shape = list(param.shape)
      dtype = normalize_dtype(param.dtype)
      numel = tensor_numel(shape)
      nbytes = tensor_bytes(shape, dtype)
      traced_count += numel
      traced_bytes += nbytes

      scale = _tensor_repeat(fqn, folding, unfolded_prefixes)
      scaled_numel = numel * scale
      full_count += scaled_numel
      full_bytes += nbytes * scale
      buckets[bucket] += scaled_numel
      seen_bucket[pid] = (bucket, scaled_numel)

      if quantization is not None and quant_bits is not None:
        if _is_quantized_param(fqn, shape, quantization):
          param_q_bytes = int(numel * quant_bits / 8)
        else:
          param_q_bytes = nbytes
        quant_bytes_acc += param_q_bytes * scale

  estimated_quant_bytes = quant_bytes_acc if quant_bits is not None else None
  return (
    traced_count,
    traced_bytes,
    full_count,
    full_bytes,
    estimated_quant_bytes,
    ParamBreakdown(**buckets),
  )


def _seq2seq_params(
  parent: PreTrainedModel,
  decoder_targets: Sequence[nn.Module | tuple[str, nn.Module]],
  traced_count: int,
  full_count: int,
) -> Seq2SeqParams:
  # BART and T5 keep the full encoder when only the decoder depth is reduced.
  # Inspect aliases within that one parent. IDs from a separate trace cannot match.
  sizes = {id(p): p.numel() for p in parent.parameters()}
  encoder = {id(p) for p in parent.get_encoder().parameters()}
  decoder = {id(p) for _, m in _named_targets(decoder_targets) for p in m.parameters()}
  shared = encoder & decoder
  return Seq2SeqParams(
    encoder=sum(sizes[i] for i in encoder),
    decoder=full_count,
    shared=sum(sizes[i] for i in shared),
    shared_names=sorted(
      name for name, p in parent.named_parameters(remove_duplicate=False) if id(p) in shared
    ),
    parent_only=sum(sizes[i] for i in sizes.keys() - encoder - decoder),
    unique=sum(sizes.values()) + full_count - traced_count,
  )


def _to_json_primitive(val: Any) -> Any:
  if val is None or isinstance(val, (bool, int, float, str)):
    return val
  if isinstance(val, dict):
    return {str(k): _to_json_primitive(v) for k, v in val.items()}
  if isinstance(val, (list, tuple)):
    return [_to_json_primitive(v) for v in val]
  return str(val)


def _extract_numeric_float(val: Any) -> float | None:
  if isinstance(val, bool) or not isinstance(val, (int, float)):
    return None
  return float(val)


def _normalize_single_rope_dict(raw: dict[str, Any]) -> dict[str, Any]:
  out = {str(k): _to_json_primitive(v) for k, v in raw.items() if v is not None}
  if "rope_type" not in out and isinstance(out.get("type"), str):
    out["rope_type"] = out["type"]
  return out


def _extract_rope_metadata(
  config: PretrainedConfig,
) -> tuple[float | None, dict[str, Any] | None]:
  """Extracts (rope_theta, normalized rope_scaling) across transformers v4/v5 configs."""
  top_theta = _extract_numeric_float(_safe_cfg_getattr(config, "rope_theta", None))
  raw = _safe_cfg_getattr(config, "rope_parameters", None)
  if not isinstance(raw, dict) or not raw:
    raw = _safe_cfg_getattr(config, "rope_scaling", None)
  if not isinstance(raw, dict) or not raw:
    return top_theta, None

  if all(isinstance(v, dict) for v in raw.values()):
    nested = {str(k): _normalize_single_rope_dict(v) for k, v in raw.items()}
    theta = top_theta
    if theta is None:
      full_sub = nested.get("full_attention")
      if isinstance(full_sub, dict):
        theta = _extract_numeric_float(full_sub.get("rope_theta"))
    if theta is None:
      for sub in nested.values():
        cand = _extract_numeric_float(sub.get("rope_theta"))
        if cand is not None:
          theta = cand
          break
    return theta, nested

  norm = _normalize_single_rope_dict(raw)
  theta = top_theta if top_theta is not None else _extract_numeric_float(norm.get("rope_theta"))
  rope_type = norm.get("rope_type")
  extra_keys = set(norm.keys()) - {"rope_theta", "rope_type", "type"}
  if rope_type in (None, "default") and not extra_keys:
    return theta, None
  return theta, norm


_ACTIVATION_KEYS = ("hidden_act", "activation_function", "dense_act_fn", "hidden_activation")
_NORM_KEYS = ("rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_eps")


def _config_sources(
  metadata: ModelMetadata,
  cfg: PretrainedConfig,
  raw: dict[str, Any] | None,
  dtype_override: str | None,
  root: PretrainedConfig | None,
) -> dict[str, str]:
  """Attribute only fields with an effective scalar or structured value."""
  aliases = {
    "activation": (*_ACTIVATION_KEYS, "feed_forward_proj"),
    "norm_eps": _NORM_KEYS,
    "dtype": ("torch_dtype",),
    "head_dim": ("d_kv",),
    "intermediate_size": ("n_inner", "d_ff", "encoder_ffn_dim", "ffn_dim"),
    "max_position_embeddings": ("n_positions", "max_sequence_length", "seq_length"),
    "quantization": ("quantization_config",),
    "rope_scaling": ("rope_parameters",),
  }
  if cfg.model_type == "bloom":
    aliases["hidden_size"] = ("n_embed",)
  prefix = ""
  parent = raw
  if raw is not None and root is not None and type(root) is not type(cfg):
    # Select an unambiguous nested scope. Never attribute a child default to a sibling.
    matches = []
    legacy = {"unlimited_ocr": "language_config", "nemotron_h_omni": "llm_config"}
    for container in ("", "thinker_config", "vlm_config"):
      obj = getattr(root, container, None) if container else root
      data = raw.get(container) if container else raw
      if not isinstance(obj, PretrainedConfig) or not isinstance(data, dict):
        continue
      # These framework configs consume the old key in __post_init__.
      # Keep the original source path even after the attribute is renamed.
      for name, sub in data.items():
        attr = name
        if name == legacy.get(obj.model_type) and data.get("text_config") is None:
          attr = "text_config"
        if isinstance(sub, dict) and type(vars(obj).get(attr)) is type(cfg):
          matches.append((f"{container + '.' if container else ''}{name}.", sub))
    prefix, raw = matches[0] if len(matches) == 1 else ("", None)

  scoped: dict[str, tuple[str, ...]] = {
    "num_experts": _routing_keys(type(cfg), _EXPERT_COUNTS),
    "num_experts_per_tok": _routing_keys(type(cfg), _ROUTING_COUNTS),
  }
  if cfg.model_type in DEEPSEEK_EXPERT_KEYS:
    scoped["num_experts"] = DEEPSEEK_EXPERT_KEYS[cfg.model_type]
  elif cfg.model_type == "distilbert":
    scoped["intermediate_size"] = ("hidden_dim",)
    scoped["activation"] = ("activation",)
  elif _is_t5_family_config(cfg):
    scoped["intermediate_size"] = ("d_ff",)
    scoped["activation"] = ("dense_act_fn", "feed_forward_proj")
  elif cfg.model_type in ("gpt2", "gptj"):
    scoped["intermediate_size"] = ("n_inner",)
  elif cfg.model_type == "gpt_neo":
    scoped["intermediate_size"] = ("intermediate_size",)
  elif cfg.model_type == "falcon":
    scoped["intermediate_size"] = ("ffn_hidden_size",)
    scoped["activation"] = ("activation",)
  elif cfg.model_type == "lfm2":
    scoped["intermediate_size"] = ("block_ff_dim", "intermediate_size")
  elif cfg.model_type == "rwkv":
    scoped["max_position_embeddings"] = ("max_position_embeddings", "context_length")
  elif cfg.model_type == "starcoder2":
    scoped["activation"] = ("hidden_act",)
    scoped["norm_eps"] = ("norm_epsilon",)
  elif cfg.model_type == "nemotron_h":
    scoped["activation"] = ("mlp_hidden_act",)
    scoped["norm_eps"] = ("layer_norm_epsilon",)
  elif granite_routing_disabled(cfg.model_type, vars(cfg)):
    scoped["intermediate_size"] = ("shared_intermediate_size",)
  if metadata.component == "decoder":
    if cfg.model_type == "marian" and not cfg.share_encoder_decoder_embeddings:
      scoped["vocab_size"] = ("decoder_vocab_size", "vocab_size")
    if _safe_cfg_int(cfg, "decoder_attention_heads") is not None:
      scoped["num_attention_heads"] = ("decoder_attention_heads",)
      scoped["num_key_value_heads"] = ("decoder_key_value_heads", "decoder_attention_heads")
    if _safe_cfg_int(cfg, "decoder_ffn_dim") is not None:
      scoped["intermediate_size"] = ("decoder_ffn_dim",)
    if attr := _seq2seq_decoder_layer_attr(cfg):
      scoped["num_hidden_layers"] = (attr,)
  aliases["max_position_embeddings"] += (
    "max_target_positions" if metadata.component == "decoder" else "max_source_positions",
  )
  sources: dict[str, str] = {}
  for field in (
    *_DIMENSIONS,
    "num_experts",
    "num_experts_per_tok",
    "activation",
    "norm_eps",
    "dtype",
    "quantization",
    "rope_theta",
    "rope_scaling",
  ):
    if getattr(metadata, field) is None:
      continue
    source = "config"
    if raw is not None:
      keys = (field, cfg.attribute_map.get(field, field), *aliases.get(field, ()))
      keys = scoped.get(field, keys)
      key = next((k for k in keys if raw.get(k) is not None), None)
      source = f"declared:{prefix}{key}" if key else "default"
      if prefix and parent and not key and field in ("dtype", "quantization"):
        inherited = next((k for k in keys if parent.get(k) is not None), None)
        if inherited:
          source = f"declared:{inherited}"
      if field == "rope_theta":
        for group in ("rope_parameters", "rope_scaling"):
          values = raw.get(group)
          if isinstance(values, dict) and values.get("rope_theta") == metadata.rope_theta:
            source = f"declared:{prefix}{group}.rope_theta"
            break
    sources[field] = source
  if dtype_override is not None:
    sources["dtype"] = "override"
  elif getattr(cfg, "dtype", None) is None and cfg.__dict__.get("torch_dtype") is None:
    sources["dtype"] = "fallback"
  return sources


def build_model_metadata(
  model_id: str,
  original_config: PretrainedConfig,
  component: str,
  resolved_dtype: torch.dtype,
  root_config: PretrainedConfig | None = None,
  quantization: QuantizationInfo | None = None,
  *,
  is_decoder_subcomponent: bool = False,
  raw_config: dict[str, Any] | None = None,
  dtype_override: str | None = None,
) -> ModelMetadata:
  """Extracts structured ModelMetadata from the original unfolded config."""
  archs = list(getattr(original_config, "architectures", None) or [])
  if not archs and root_config is not None:
    archs = list(getattr(root_config, "architectures", None) or [])

  hidden_size = _safe_cfg_int(original_config, "hidden_size") or _safe_cfg_int(
    original_config, "d_model"
  )
  dec_heads = _safe_cfg_int(original_config, "decoder_attention_heads")
  if is_decoder_subcomponent and dec_heads is not None:
    num_heads: int | None = dec_heads
  else:
    num_heads = _safe_cfg_int(original_config, "num_attention_heads")
  head_dim = _safe_cfg_int(original_config, "head_dim")
  if head_dim is None and hasattr(type(original_config), "d_kv"):
    head_dim = _safe_cfg_int(original_config, "d_kv")
  derived: set[str] = set()
  # MLA stores only the rotary width in head_dim. Query projections span both portions.
  nope = _safe_cfg_int(original_config, "qk_nope_head_dim")
  rotary = _safe_cfg_int(original_config, "qk_rope_head_dim")
  if nope is not None and rotary is not None:
    head_dim = nope + rotary
    derived.add("head_dim")
  if head_dim is None and hidden_size and num_heads and hidden_size % num_heads == 0:
    head_dim = hidden_size // num_heads
    derived.add("head_dim")

  num_kv_heads = (
    (_safe_cfg_int(original_config, "decoder_key_value_heads") or num_heads)
    if is_decoder_subcomponent and dec_heads is not None
    else _safe_cfg_int(original_config, "num_key_value_heads")
  )
  if num_kv_heads is None and num_heads is not None:
    num_kv_heads = num_heads
    derived.add("num_key_value_heads")

  dec_layers = (
    _safe_cfg_int(original_config, "decoder_layers")
    or _safe_cfg_int(original_config, "num_decoder_layers")
    or _safe_cfg_int(original_config, "decoder_num_hidden_layers")
  )
  if is_decoder_subcomponent and dec_layers is not None:
    num_layers: int | None = dec_layers
  else:
    num_layers = _get_num_layers(original_config) or None
  raw_layer_types = _safe_cfg_getattr(original_config, "layer_types", None)
  if original_config.model_type == "gpt_neo":
    raw_layer_types = _gpt_neo_layer_types(original_config)
  layer_types = [str(x) for x in raw_layer_types] if isinstance(raw_layer_types, list) else []
  if quantization is None:
    quantization = extract_quantization_info(original_config, root_config)

  dec_ffn = _safe_cfg_int(original_config, "decoder_ffn_dim")
  if is_decoder_subcomponent and dec_ffn is not None:
    intermediate_size: int | None = dec_ffn
  else:
    intermediate_size = (
      _safe_cfg_int(original_config, "intermediate_size")
      or _safe_cfg_int(original_config, "encoder_ffn_dim")
      or _safe_cfg_int(original_config, "ffn_dim")
      or _safe_cfg_int(original_config, "d_ff")
    )

  if original_config.model_type == "distilbert":
    intermediate_size = _safe_cfg_int(original_config, "hidden_dim")
  elif original_config.model_type == "qwen4_moe_text":
    # Every block uses explicit routed and shared widths, even with one expert.
    intermediate_size = None
  elif original_config.model_type == "lfm2" and original_config.block_auto_adjust_ff_dim:
    # The config retains the input to the adjustment. Only the model has the final width.
    intermediate_size = None
  elif granite_routing_disabled(original_config.model_type, vars(original_config)):
    intermediate_size = _safe_cfg_int(original_config, "shared_intermediate_size")
  elif _is_t5_family_config(original_config):
    intermediate_size = _safe_cfg_int(original_config, "d_ff")
  elif original_config.model_type == "falcon":
    intermediate_size = _safe_cfg_int(original_config, "ffn_hidden_size")
  elif original_config.model_type in ("gpt2", "gptj", "gpt_neo", "bloom"):
    # BLOOM fixes the expansion in the MLP. Other families read exactly one optional key.
    family = original_config.model_type
    key = "intermediate_size" if family == "gpt_neo" else "n_inner"
    intermediate_size = None if family == "bloom" else _safe_cfg_int(original_config, key)
    if intermediate_size is None and hidden_size:
      intermediate_size = 4 * hidden_size
      derived.add("intermediate_size")

  family = original_config.model_type
  max_pos = _safe_cfg_int(original_config, "max_position_embeddings")
  # ALiBi and these recurrent backbones do not use generic sequence lengths as position limits.
  if max_pos is None and family not in ("bloom", "mamba", "falcon_mamba"):
    max_pos = (
      _safe_cfg_int(original_config, "n_positions")
      or _safe_cfg_int(original_config, "max_sequence_length")
      or _safe_cfg_int(original_config, "seq_length")
      or _safe_cfg_int(
        original_config,
        "max_target_positions" if is_decoder_subcomponent else "max_source_positions",
      )
    )
  rope_theta, rope_scaling = _extract_rope_metadata(original_config)

  if (
    family in NON_ROTARY_TEXT_FAMILIES
    or family in ("gptj", "nemotron_h")
    or (family == "granitemoehybrid" and original_config.position_embedding_type != "rope")
  ):
    rope_theta, rope_scaling = None, None
    if family == "gptj":
      # GPT-J fixes the base in create_sinusoidal_positions. A single frequency is base-independent.
      rotary = _safe_cfg_int(original_config, "rotary_dim")
      if rotary and head_dim and 2 < rotary <= head_dim and rotary % 2 == 0:
        rope_theta = 10_000.0
        derived.add("rope_theta")
  activation_keys = ("activation",) if family in ("distilbert", "falcon") else _ACTIVATION_KEYS
  norm_keys = _NORM_KEYS
  if original_config.model_type == "starcoder2":
    activation_keys = ("hidden_act",)
    norm_keys = ("norm_epsilon",)
  elif original_config.model_type == "nemotron_h":
    activation_keys = ("mlp_hidden_act",) if {"moe", "mlp"}.intersection(layer_types) else ()
    norm_keys = ("layer_norm_epsilon",)
  elif _is_t5_family_config(original_config):
    activation_keys = ("dense_act_fn",)
  activation = next(
    (v for k in activation_keys if isinstance(v := _safe_cfg_getattr(original_config, k), str)),
    None,
  )
  norm_eps = next(
    (
      v
      for k in norm_keys
      if (v := _extract_numeric_float(_safe_cfg_getattr(original_config, k))) is not None
    ),
    None,
  )
  # These implementations hard-code the operation, ignoring similarly named config extras.
  if family in ("bloom", "rwkv", "lfm2", "lfm2_moe"):
    activation = {"bloom": "bloom_gelu", "rwkv": "relu2"}.get(family, "silu")
    derived.add("activation")
  if family in ("bart", "distilbert", "olmo", "opt"):
    norm_eps = 1e-12 if family == "distilbert" else 1e-5
    derived.add("norm_eps")
  vocab_key = "vocab_size"
  if (
    is_decoder_subcomponent
    and family == "marian"
    and not original_config.share_encoder_decoder_embeddings
  ):
    vocab_key = "decoder_vocab_size"
  metadata = ModelMetadata(
    model_id=model_id,
    activation=activation,
    norm_eps=norm_eps,
    model_type=str(_safe_cfg_getattr(original_config, "model_type", "unknown")),
    architectures=archs,
    component=component,
    dtype=normalize_dtype(resolved_dtype),
    vocab_size=_safe_cfg_int(original_config, vocab_key),
    hidden_size=hidden_size,
    num_hidden_layers=num_layers,
    num_attention_heads=num_heads,
    num_key_value_heads=num_kv_heads,
    head_dim=head_dim,
    intermediate_size=intermediate_size,
    num_experts=_get_num_experts(original_config),
    num_experts_per_tok=_get_num_experts_per_tok(original_config),
    max_position_embeddings=max_pos,
    rope_theta=rope_theta,
    rope_scaling=rope_scaling,
    layer_types=layer_types,
    quantization=quantization,
  )
  metadata.config_sources = _config_sources(
    metadata, original_config, raw_config, dtype_override, root_config
  )
  for key in derived:
    metadata.config_sources[key] = "derived"
  return metadata


def _extract_primary_output_tensor(out: Any) -> torch.Tensor:
  """Returns the primary logits or hidden-state tensor from a transformers model output."""
  for attr in ("logits", "last_hidden_state"):
    val = getattr(out, attr, None)
    if isinstance(val, torch.Tensor):
      return val
  if isinstance(out, torch.Tensor):
    return out
  return out[0]


def _pool_sentence(
  states: torch.Tensor, mask: torch.Tensor, pooling: SentencePooling
) -> torch.Tensor:
  if pooling.mode == "cls_token":
    vector = states[:, 0]
  else:
    # The last valid token works with both left and right padding.
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = (positions * mask.bool()).amax(dim=1)
    index = last[:, None, None].expand(-1, 1, states.shape[-1])
    vector = states.gather(1, index).squeeze(1)
    vector = vector.masked_fill(~mask.bool().any(dim=1, keepdim=True), 0)
  if not pooling.normalize:
    return vector
  # The default normalization epsilon underflows in float16 on empty sequences.
  work = vector.float() if vector.dtype == torch.float16 else vector
  return nn.functional.normalize(work, dim=-1).to(vector.dtype)


def _recurrent_gemma_forward(model: Any, kwargs: dict, cache=None):
  """Expose module-owned histories through the same slots as cache-owned histories."""
  saved = []
  try:
    for i, layer in enumerate(model.base_model.layers):
      block = layer.temporal_block
      if not hasattr(block, "rg_lru"):
        continue
      saved.append((i, block, block.conv1d_state, block.rg_lru.recurrent_states))
      if cache is None:
        block.conv1d_state = block.rg_lru.recurrent_states = None
      else:
        slot = cache.layers[i]
        block.conv1d_state = slot.conv_states[0]
        block.rg_lru.recurrent_states = slot.recurrent_states[0]
    if cache is not None and saved and len(saved) == len(model.base_model.layers):
      # No block consumes a mask and a purely linear cache cannot supply KV mask sizes.
      kwargs = dict(kwargs, attention_mask={"sliding_attention": None})
    result = model(**kwargs)
    if cache is not None:
      for i, block, _, _ in saved:
        slot = cache.layers[i]
        if (
          block.conv1d_state is slot.conv_states[0]
          or block.rg_lru.recurrent_states is slot.recurrent_states[0]
        ):
          raise ValueError(f"RecurrentGemma layer {i} did not update both states.")
        slot.conv_states[0] = block.conv1d_state
        slot.recurrent_states[0] = block.rg_lru.recurrent_states
    return result
  finally:
    for _, block, conv, recurrent in saved:
      block.conv1d_state = conv
      block.rg_lru.recurrent_states = recurrent


class PrefillWrapper(nn.Module):
  """Explicit tensor-in, tensor-out prefill wrapper for upstream text models."""

  def __init__(self, model: nn.Module, pooling: SentencePooling | None = None) -> None:
    super().__init__()
    self.m = model
    self.pooling = pooling
    self._bert_pretraining = type(model).__name__ == "BertForPreTraining"
    self._recurrent_gemma = (
      getattr(getattr(model, "config", None), "model_type", None) == "recurrent_gemma"
    )
    sig_params = inspect.signature(model.forward).parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    self._accepts_attention_mask = "attention_mask" in sig_params or has_var_kw
    self._accepts_use_cache = "use_cache" in sig_params or has_var_kw

  def forward(
    self, input_ids: torch.Tensor, attention_mask: torch.Tensor
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if self._accepts_attention_mask:
      kwargs["attention_mask"] = attention_mask
    if self._accepts_use_cache:
      kwargs["use_cache"] = False
    output = _recurrent_gemma_forward(self.m, kwargs) if self._recurrent_gemma else self.m(**kwargs)
    if self.pooling is not None:
      return _pool_sentence(output.last_hidden_state, attention_mask, self.pooling)
    if self._bert_pretraining:
      return output.prediction_logits, output.seq_relationship_logits
    return _extract_primary_output_tensor(output)


@dataclass(frozen=True)
class _DecodeCacheSlot:
  """Single cache state slot bound into a DecodeWrapper DynamicCache layer."""

  layer_idx: int
  kind: Literal["kv", "indexer", "compression_tail", "conv", "recurrent"]
  state_idx: int = 0
  state_dims: tuple[int, ...] | None = None  # Fixed linear state dimensions after the batch axis.


def _present_kv(layer: object, index: int) -> tuple[torch.Tensor, torch.Tensor]:
  if not isinstance(layer, CacheLayerMixin) or layer.keys is None or layer.values is None:
    raise ValueError(f"Missing key/value cache for layer {index}.")
  return layer.keys, layer.values


def _decode_window(layer: object, index: int) -> int | None:
  window = getattr(layer, "sliding_window", None) if getattr(layer, "is_sliding", False) else None
  if window == 1:
    # Transformers keeps keys[:, :, 1 - window:] but advertises no history to the mask.
    raise ValueError(
      f"Cannot verify sliding_window=1 decode at layer {index}: inconsistent KV history."
    )
  return window if isinstance(window, int) and window > 1 else None


class DecodeWrapper(nn.Module):
  """Explicit single-step decode wrapper supporting KV, sliding, and linear-attention caches."""

  def __init__(
    self,
    model: nn.Module,
    traced_cfg: PretrainedConfig,
    cache_slots: list[_DecodeCacheSlot],
    cache_len: int,
  ) -> None:
    super().__init__()
    self.m = model
    self.traced_cfg = traced_cfg
    self.cache_slots = cache_slots
    self._state_count = sum(2 if slot.kind == "kv" else 1 for slot in cache_slots)
    self.cache_len = cache_len
    sig_params = inspect.signature(model.forward).parameters
    self._cache_kwarg = "cache" if "cache" in sig_params else "past_key_values"

  def forward(
    self,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    *state_tensors: torch.Tensor,
  ) -> tuple[torch.Tensor, ...]:
    if input_ids.ndim != 2 or input_ids.shape[1] != 1:
      raise ValueError("Decode requires a single token per batch row.")
    # Position zero resets the RG-LRU independently for each sequence.
    if self.traced_cfg.model_type == "recurrent_gemma" and (
      not isinstance(position_ids, torch.Tensor)
      or position_ids.shape != input_ids.shape
      or position_ids.dtype != torch.int64
    ):
      raise ValueError("RecurrentGemma decode requires int64 position_ids of shape [batch, 1].")
    if len(state_tensors) != self._state_count:
      raise ValueError(
        f"Expected {self._state_count} cache state tensors, got {len(state_tensors)}."
      )
    # Mamba generation drops the mask after prefill. Passing it would broadcast
    # the new token across the entire cached sequence.
    if self.traced_cfg.model_type in ("mamba", "falcon_mamba"):
      attention_mask = None
    elif attention_mask is not None and attention_mask.shape != (
      input_ids.shape[0],
      self.cache_len + 1,
    ):
      raise ValueError("Decode attention mask must cover the full history and token in each row.")
    cache = DynamicCache(config=self.traced_cfg)
    if not cache.layers:
      # Fallback for custom configs where DynamicCache(config=...) stays lazy.
      if any(slot.kind != "kv" for slot in self.cache_slots):
        raise ValueError("A lazy cache requires key/value pairs.")
      kv_pairs = [
        (state_tensors[2 * i], state_tensors[2 * i + 1]) for i in range(len(self.cache_slots))
      ]
      cache = DynamicCache(ddp_cache_data=kv_pairs)
    else:
      cursor = 0
      for slot in self.cache_slots:
        layer = cache.layers[slot.layer_idx]
        if slot.state_dims is not None:
          expected = (input_ids.shape[0], *slot.state_dims)
          if state_tensors[cursor].shape != expected:
            raise ValueError(
              f"Invalid {slot.kind} state {slot.state_idx} for layer {slot.layer_idx}. "
              f"Expected shape {expected}, got {tuple(state_tensors[cursor].shape)}."
            )
        if slot.kind == "kv":
          if not isinstance(layer, DynamicLayer):
            raise ValueError(f"Cache layer {slot.layer_idx} cannot bind kv tensors.")
          _decode_window(layer, slot.layer_idx)
          k = state_tensors[cursor]
          v = state_tensors[cursor + 1]
          cursor += 2
          layer.keys = k
          layer.values = v
          layer.is_initialized = True
          layer.device = k.device
          if isinstance(layer, DynamicSlidingWindowLayer):
            layer.cumulative_length = self.cache_len
            layer._sliding_window_tensor = layer._sliding_window_tensor.to(k.device)
        elif slot.kind in ("indexer", "compression_tail"):
          attr = "compressed_states" if slot.kind == "indexer" else "compression_tails"
          states = getattr(layer, attr, None)
          if states is None:
            raise ValueError(f"Cache layer {slot.layer_idx} cannot bind {slot.kind}.")
          states["indexer"] = state_tensors[cursor].clone()
          cursor += 1
        elif not isinstance(layer, LinearAttentionLayer):
          raise ValueError(f"Cache layer {slot.layer_idx} cannot bind {slot.kind} tensors.")
        elif slot.kind == "conv":
          conv_t = state_tensors[cursor]
          cursor += 1
          # Clone so in-place copy_() inside causal_conv1d_update does not mutate graph input.
          layer.conv_states[slot.state_idx] = conv_t.clone()
          layer.is_conv_states_initialized[slot.state_idx] = True
          layer.has_previous_state[slot.state_idx] = True
          layer.conv_kernel_size[slot.state_idx] = int(conv_t.shape[-1])
          layer.device = conv_t.device
          if slot.state_idx == 0:
            layer.dtype = conv_t.dtype
            layer.cumulative_length_linear = torch.tensor(
              self.cache_len, dtype=torch.long, device=conv_t.device
            )
        elif slot.kind == "recurrent":
          rec_t = state_tensors[cursor]
          cursor += 1
          # Clone so in-place copy_() inside update_recurrent_state does not mutate graph input.
          layer.recurrent_states[slot.state_idx] = rec_t.clone()
          layer.is_recurrent_states_initialized[slot.state_idx] = True
          layer.has_previous_state[slot.state_idx] = True
          if layer.device is None:
            layer.device = rec_t.device
          if layer.dtype is None:
            layer.dtype = rec_t.dtype

    call_kwargs: dict[str, Any] = {
      "input_ids": input_ids,
      "attention_mask": attention_mask,
      "position_ids": position_ids,
      self._cache_kwarg: cache,
      "use_cache": True,
    }
    if self.traced_cfg.model_type == "recurrent_gemma":
      out = _recurrent_gemma_forward(self.m, call_kwargs, cache)
    else:
      out = self.m(**call_kwargs)
    outputs: list[torch.Tensor] = [_extract_primary_output_tensor(out)]
    past = getattr(out, "cache", None)
    if past is None:
      past = getattr(out, "past_key_values", None)
    if past is None:
      past = cache

    if isinstance(past, (tuple, list)):
      if len(past) != len(self.cache_slots) or any(slot.kind != "kv" for slot in self.cache_slots):
        raise ValueError("Expected one legacy cache pair per key/value layer.")
      for k, v in past:
        if not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
          raise TypeError("Expected two tensors per legacy cache pair.")
        outputs.extend((k, v))
    else:
      for slot in self.cache_slots:
        layer = past.layers[slot.layer_idx]
        if slot.kind == "kv":
          outputs.extend(_present_kv(layer, slot.layer_idx))
          continue
        if slot.kind in ("indexer", "compression_tail"):
          attr = "compressed_states" if slot.kind == "indexer" else "compression_tails"
          keys = getattr(layer, attr, {}).get("indexer")
          if keys is None:
            raise ValueError(f"Missing {slot.kind} state for layer {slot.layer_idx}.")
          outputs.append(keys)
          continue
        if not isinstance(layer, LinearAttentionCacheLayerMixin):
          raise TypeError(f"Cache layer {slot.layer_idx} has no {slot.kind} state.")
        states = layer.conv_states if slot.kind == "conv" else layer.recurrent_states
        state = states.get(slot.state_idx)
        if state is None:
          raise ValueError(
            f"Missing {slot.kind} state {slot.state_idx} for layer {slot.layer_idx}."
          )
        outputs.append(state)

    cursor = 0
    for slot in self.cache_slots:
      if slot.kind == "indexer":
        source, result = state_tensors[cursor], outputs[cursor + 1]
        batch = input_ids.shape[0]
        group = 1
        if self.traced_cfg.model_type == "qwen4_moe_text":
          group = self.traced_cfg.indexer_compress_ratio
          width = self.traced_cfg.indexer_head_dim
        else:
          width = self.traced_cfg.index_head_dim
        if (
          source.shape != (batch, (self.cache_len + group - 1) // group, width)
          or result.shape != (batch, self.cache_len // group + 1, width)
          or result.dtype != source.dtype
        ):
          raise ValueError(f"Invalid indexer cache step for layer {slot.layer_idx}.")
        cursor += 1
        continue
      if slot.kind != "kv":
        source, result = state_tensors[cursor], outputs[cursor + 1]
        if result.shape != source.shape or result.dtype != source.dtype:
          raise ValueError(f"Invalid {slot.kind} state step for layer {slot.layer_idx}.")
        cursor += 1
        continue
      layer = cache.layers[slot.layer_idx]
      before, after = self.cache_len, self.cache_len + 1
      window = _decode_window(layer, slot.layer_idx)
      if window is not None:
        limit = window - 1
        before, after = min(before, limit), min(after, limit)
      for member in ("key", "value"):
        source, result = state_tensors[cursor], outputs[cursor + 1]
        cursor += 1
        if (
          source.ndim != 4
          or source.shape[0] != input_ids.shape[0]
          or source.shape[2] != before
          or result is source
          or result.shape != (source.shape[0], source.shape[1], after, source.shape[3])
          or result.dtype != source.dtype
        ):
          raise ValueError(
            f"Invalid {member} cache step for layer {slot.layer_idx}. "
            f"Expected lengths {before} -> {after} with stable batch, heads, width and dtype."
          )
    return tuple(outputs)


class _RwkvDecodeWrapper(nn.Module):
  """Bind RWKV's two shifts and three FP32 accumulators to per-layer graph slots."""

  def __init__(self, model: nn.Module, layers: int, width: int, dtype: torch.dtype):
    super().__init__()
    self.m = model
    self.layers = layers
    self.width = width
    self.dtypes = (dtype, dtype, torch.float32, torch.float32, torch.float32)

  def forward(self, input_ids: torch.Tensor, *slots: torch.Tensor) -> tuple[torch.Tensor, ...]:
    shape = (input_ids.shape[0], self.width)
    if len(slots) != 5 * self.layers or any(
      x.shape != shape or x.dtype != self.dtypes[i % 5] for i, x in enumerate(slots)
    ):
      raise ValueError("Expected five RWKV state tensors per layer with matching width and dtype.")
    # The official blocks update slices in-place. Stack into private storage.
    state = [torch.stack(slots[i::5], dim=-1) for i in range(5)]
    out = self.m(input_ids=input_ids, state=state, use_cache=True)
    result = getattr(out, "state", None)
    if (
      result is None
      or len(result) != 5
      or any(
        x.shape != (*shape, self.layers) or x.dtype != self.dtypes[i] for i, x in enumerate(result)
      )
    ):
      raise ValueError("Invalid RWKV output state.")
    return (
      _extract_primary_output_tensor(out),
      *(plane[:, :, i] for i in range(self.layers) for plane in result),
    )


class VisionWrapper(nn.Module):
  """Explicit tensor-in, tensor-out wrapper for fixed-resolution and patchified vision towers."""

  def __init__(
    self,
    model: nn.Module,
    *,
    input_kwarg: str = "pixel_values",
    extra_buffers: dict[str, torch.Tensor] | None = None,
  ) -> None:
    super().__init__()
    self.m = model
    self._input_kwarg = input_kwarg
    self._buffer_keys: list[str] = []
    if extra_buffers:
      for key, tensor in extra_buffers.items():
        buf_name = f"_vis_buf_{key}"
        self.register_buffer(buf_name, tensor.to("meta"), persistent=False)
        self._buffer_keys.append(key)

  def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
    call_kwargs: dict[str, Any] = {self._input_kwarg: pixel_values}
    for key in self._buffer_keys:
      call_kwargs[key] = getattr(self, f"_vis_buf_{key}")
    out = self.m(**call_kwargs)
    for attr in ("last_hidden_state", "pooler_output", "logits"):
      val = getattr(out, attr, None)
      if isinstance(val, torch.Tensor):
        return val
    feature_maps = getattr(out, "feature_maps", None)
    if isinstance(feature_maps, (tuple, list)) and feature_maps:
      last_fm = feature_maps[-1]
      if isinstance(last_fm, torch.Tensor):
        return last_fm
    if isinstance(out, torch.Tensor):
      return out
    return out[0]


class PatchifiedVisionWrapper(nn.Module):
  """Wrapper for patchified NaFlex vision towers (e.g. SigLIP2) requiring mask & spatial shapes."""

  def __init__(self, model: nn.Module, grid_h: int, grid_w: int) -> None:
    super().__init__()
    self.m = model
    self._grid_h = grid_h
    self._grid_w = grid_w

  def forward(
    self,
    pixel_values: torch.Tensor,
    pixel_attention_mask: torch.Tensor,
  ) -> torch.Tensor:
    spatial_shapes = torch.tensor(
      [[self._grid_h, self._grid_w]] * pixel_values.shape[0],
      dtype=torch.long,
      device=pixel_values.device,
    )
    out = self.m(
      pixel_values=pixel_values,
      pixel_attention_mask=pixel_attention_mask,
      spatial_shapes=spatial_shapes,
    )
    for attr in ("last_hidden_state", "pooler_output", "logits"):
      val = getattr(out, attr, None)
      if isinstance(val, torch.Tensor):
        return val
    return out if isinstance(out, torch.Tensor) else out[0]


def _scalar_int(val: Any, default: int) -> int:
  if isinstance(val, (list, tuple)) and val:
    return int(val[0])
  if isinstance(val, int):
    return val
  return default


class _StaticCuSeqlens:
  """Constant int sequence for packed vision cu_seqlens so torch.export stays 100% static."""

  def __init__(self, values: list[int], *, device: torch.device | None = None) -> None:
    self._values = values
    self._device = device or torch.device("meta")

  @property
  def shape(self) -> tuple[int, ...]:
    return (len(self._values),)

  @property
  def dtype(self) -> torch.dtype:
    return torch.int32

  @property
  def device(self) -> torch.device:
    return self._device

  def __len__(self) -> int:
    return len(self._values)

  def __getitem__(self, idx: slice | int) -> Any:
    if isinstance(idx, slice):
      return _StaticCuSeqlens(self._values[idx], device=self._device)
    return self._values[idx]

  def __sub__(self, other: _StaticCuSeqlens) -> _StaticCuSeqlens:
    return _StaticCuSeqlens(
      [a - b for a, b in zip(self._values, other._values, strict=True)],
      device=self._device,
    )

  def __add__(self, other: Any) -> Any:
    if isinstance(other, int):
      return _StaticCuSeqlens([a + other for a in self._values], device=self._device)
    if isinstance(other, _StaticCuSeqlens):
      return _StaticCuSeqlens(
        [a + b for a, b in zip(self._values, other._values, strict=True)],
        device=self._device,
      )
    if isinstance(other, torch.Tensor):
      return torch.tensor(self._values, dtype=other.dtype, device=other.device) + other
    return NotImplemented

  def cumsum(self, dim: int = 0) -> torch.Tensor:
    _ = dim
    acc: list[int] = []
    running = 0
    for v in self._values:
      running += int(v)
      acc.append(running)
    return torch.tensor(acc, dtype=torch.long, device=self._device)

  def tolist(self) -> list[int]:
    return list(self._values)


def _infer_navit_temporal_patch_size(model: nn.Module, traced_cfg: PretrainedConfig) -> int:
  """Infers temporal patch size without wrongly assuming 2 for 2D image-only NaViT models."""
  for attr in ("temporal_patch_size", "patch_temporal"):
    val = _safe_cfg_int(traced_cfg, attr)
    if val is not None and val > 0:
      return val
  for sub_attr in ("patch_embed", "patch_embedder", "embeddings"):
    sub = getattr(model, sub_attr, None)
    if isinstance(sub, nn.Module):
      for mod in sub.modules():
        if isinstance(mod, nn.Conv3d):
          return int(mod.kernel_size[0])
  return 1


def _find_vision_interp_owner(model: nn.Module) -> tuple[nn.Module, int] | None:
  """Finds the module holding `num_grid_per_side` (root or patch-embedding submodule)."""
  for cand in (
    model,
    getattr(model, "embeddings", None),
    getattr(model, "patch_embedder", None),
    getattr(model, "patch_embed", None),
  ):
    if isinstance(cand, nn.Module):
      ng = getattr(cand, "num_grid_per_side", None)
      if type(ng) is int and ng > 0:
        return cand, ng
  return None


def _build_pixel_shuffle_index(grid_thw_cpu: torch.Tensor, merge_size: int) -> torch.Tensor:
  """Precomputes raster-to-block gather indices for `pixel_shuffle` (e.g. MuseGlimmer)."""
  indices: list[torch.Tensor] = []
  offset = 0
  for frames, height, width in grid_thw_cpu.tolist():
    f_i, h_i, w_i = int(frames), int(height), int(width)
    perm = torch.arange(h_i * w_i, dtype=torch.long)
    perm = (
      perm.view(h_i // merge_size, merge_size, w_i // merge_size, merge_size)
      .permute(0, 2, 1, 3)
      .reshape(-1)
    )
    if f_i > 1:
      frame_offsets = (torch.arange(f_i, dtype=torch.long) * (h_i * w_i)).view(f_i, 1)
      perm = (perm.unsqueeze(0) + frame_offsets).reshape(-1)
    indices.append(perm + offset)
    offset += f_i * h_i * w_i
  return torch.cat(indices, dim=0)


class NaViTVisionWrapper(nn.Module):
  """Explicit wrapper for dynamic-resolution NaViT vision towers (Qwen2.5-VL/3-VL/3.5/GLM4V/Ovis2.5)."""

  def __init__(
    self,
    model: nn.Module,
    traced_cfg: PretrainedConfig,
    grid_thw_cpu: torch.Tensor,
    *,
    grid_kwarg: str = "grid_thw",
    patch_grid_thw_cpu: torch.Tensor | None = None,
  ) -> None:
    super().__init__()
    self.m = model
    self._grid_kwarg = grid_kwarg
    self._grid_on_meta = hasattr(getattr(model, "embeddings", None), "interpolated_method")
    self._grid_thw_cpu = grid_thw_cpu
    self.register_buffer("_grid_thw_meta", grid_thw_cpu.to("meta"), persistent=False)
    eff_grid = patch_grid_thw_cpu if patch_grid_thw_cpu is not None else grid_thw_cpu
    sig_params = inspect.signature(model.forward).parameters
    self._input_kwarg = (
      "pixel_values"
      if ("pixel_values" in sig_params and "hidden_states" not in sig_params)
      else "hidden_states"
    )
    self._wants_merge_sizes = "merge_sizes" in sig_params

    from transformers.vision_utils import (
      get_vision_attention_seqlens,
      get_vision_interpolation_indices_and_weights,
      get_vision_position_ids,
      get_vision_window_index,
    )

    mod_merge = getattr(model, "spatial_merge_size", None)
    spatial_merge_size = (
      int(mod_merge)
      if isinstance(mod_merge, int) and mod_merge > 0
      else _scalar_int(getattr(traced_cfg, "spatial_merge_size", 2), 2)
    )
    patch_size = _scalar_int(getattr(traced_cfg, "patch_size", 14), 14)
    self._merge_sizes_cpu = (
      torch.full((grid_thw_cpu.shape[0],), spatial_merge_size, dtype=torch.long)
      if self._wants_merge_sizes
      else None
    )

    pos_ids = get_vision_position_ids(eff_grid, spatial_merge_size)
    self.register_buffer("_pos_ids", pos_ids.to("meta"), persistent=False)

    cu_seqlens, _ = get_vision_attention_seqlens(eff_grid, traced_cfg)
    self._cu_seqlens = _StaticCuSeqlens([int(x) for x in cu_seqlens.tolist()])

    if hasattr(model, "cls_embeddings"):
      self._frame_lengths: list[int] | None = [
        int(h * w) for t, h, w in eff_grid.tolist() for _ in range(int(t))
      ]
    else:
      self._frame_lengths = None

    window_size = getattr(model, "window_size", None)
    if isinstance(window_size, int) and window_size > 0:
      win_idx, cu_win_seqlens = get_vision_window_index(
        eff_grid,
        spatial_merge_size=spatial_merge_size,
        window_size=window_size,
        patch_size=patch_size,
      )
      self.register_buffer("_window_index", win_idx.to("meta"), persistent=False)
      self._cu_window_seqlens: _StaticCuSeqlens | None = _StaticCuSeqlens(
        [int(x) for x in cu_win_seqlens.tolist()]
      )
    else:
      self._window_index = None
      self._cu_window_seqlens = None

    interpolation = _find_vision_interp_owner(model)
    if interpolation is not None:
      interp_owner, grid_side = interpolation
      owner_merge = getattr(interp_owner, "spatial_merge_size", None)
      interp_merge = (
        int(owner_merge) if isinstance(owner_merge, int) and owner_merge > 0 else spatial_merge_size
      )
      interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        eff_grid,
        num_grid_per_side=grid_side,
        mode=str(getattr(interp_owner, "interpolation_mode", "bilinear")),
        align_corners=bool(getattr(interp_owner, "interpolation_align_corners", True)),
        spatial_merge_size=interp_merge,
        padding=str(getattr(interp_owner, "interpolation_padding", "border")),
      )
      self.register_buffer("_interp_indices", interp_indices.to("meta"), persistent=False)
      self.register_buffer("_interp_weights", interp_weights.to("meta"), persistent=False)
    else:
      self._interp_indices = None
      self._interp_weights = None

    shuffle_factor = getattr(model, "merge_size", None)
    if hasattr(model, "pixel_shuffle") and isinstance(shuffle_factor, int) and shuffle_factor > 1:
      shuffle_idx = _build_pixel_shuffle_index(eff_grid, shuffle_factor)
      self.register_buffer("_pixel_shuffle_index", shuffle_idx.to("meta"), persistent=False)
    else:
      self._pixel_shuffle_index = None

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    kwargs: dict[str, Any] = {
      "position_ids": self._pos_ids,
      "cu_seqlens": self._cu_seqlens,
    }
    if self._frame_lengths is not None:
      kwargs["frame_lengths"] = self._frame_lengths
    if self._window_index is not None and self._cu_window_seqlens is not None:
      kwargs["window_index"] = self._window_index
      kwargs["cu_window_seqlens"] = self._cu_window_seqlens
    if self._interp_indices is not None and self._interp_weights is not None:
      kwargs["interp_indices"] = self._interp_indices
      kwargs["interp_weights"] = self._interp_weights
    if self._pixel_shuffle_index is not None:
      kwargs["pixel_shuffle_index"] = self._pixel_shuffle_index
    if self._merge_sizes_cpu is not None:
      kwargs["merge_sizes"] = self._merge_sizes_cpu

    grid_arg = self._grid_thw_meta if self._grid_on_meta else self._grid_thw_cpu
    out = self.m(
      **{
        self._input_kwarg: hidden_states,
        self._grid_kwarg: grid_arg,
      },
      **kwargs,
    )
    if getattr(out, "pooler_output", None) is not None:
      return out.pooler_output
    if hasattr(out, "last_hidden_state"):
      return out.last_hidden_state
    if isinstance(out, torch.Tensor):
      return out
    return out[0]


def _specialize_qwen3_dynamic(rotary: nn.Module, offset: int, length: int) -> str:
  """Resolve the upstream data-dependent frequency update for one fresh contiguous trace."""
  from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

  if type(rotary) is not Qwen3RotaryEmbedding or rotary.rope_type != "dynamic":
    raise ValueError("Expected the built-in Qwen3 dynamic RoPE module.")
  if type(offset) is not int or offset < 0 or type(length) is not int or length < 1:
    raise ValueError("Qwen3 dynamic RoPE requires known positions.")
  end = offset + length
  rotate = getattr(Qwen3RotaryEmbedding.forward, "__wrapped__", None)
  if rotate is None:
    raise ValueError("Unsupported Qwen3 dynamic RoPE implementation.")
  # Only max(position_ids) selects the frequency table. Exercise the original
  # decorator on CPU, then trace the same underlying rotation with that table.
  with torch.device("cpu"), torch.no_grad():
    reference = Qwen3RotaryEmbedding(rotary.config)
    reference(torch.empty(1, 1, 1), torch.tensor([[end - 1]]))
    rotary.register_buffer("inv_freq", reference.inv_freq, persistent=False)
    rotary.attention_scaling = reference.attention_scaling

  def forward(self, x, position_ids=None):
    if position_ids is None or position_ids.ndim != 2 or position_ids.shape[-1] != length:
      raise ValueError("Missing or inconsistent Qwen3 position_ids.")
    if not position_ids.is_meta:
      expected = torch.arange(offset, end, device=position_ids.device)
      if not torch.equal(position_ids, expected.expand_as(position_ids)):
        raise ValueError("Qwen3 position_ids differ from the trace range.")
    return rotate(self, x, position_ids)

  rotary.forward = types.MethodType(forward, rotary)
  return f"Qwen3 dynamic RoPE assumes fresh state and contiguous positions [{offset}, {end})."


def _specialize_phimoe_longrope(rotary: nn.Module, offset: int, length: int) -> str:
  """Specialize the built-in forward for a contiguous, unpadded trace."""
  from transformers.modeling_rope_utils import dynamic_rope_update
  from transformers.models.phimoe.modeling_phimoe import PhimoeRotaryEmbedding

  if type(rotary) is not PhimoeRotaryEmbedding or rotary.rope_type != "longrope":
    raise ValueError("Expected the built-in Phi MoE LongRoPE module.")
  cfg = rotary.config
  if (
    type(offset) is not int
    or offset < 0
    or type(length) is not int
    or length < 1
    or offset + length > cfg.max_position_embeddings
  ):
    raise ValueError("Phi MoE requires known in-range positions.")
  end = offset + length
  settings: dict[str, Any] = dict(cfg.rope_parameters or {})
  threshold = phimoe_longrope_limit(cfg)
  width = (getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads) // 2
  active = getattr(rotary, "inv_freq", None)
  if (
    not isinstance(active, torch.Tensor)
    or active.shape != (width,)
    or active.dtype != torch.float32
  ):
    raise ValueError("Invalid Phi MoE LongRoPE inv_freq buffer.")
  for key in ("short_factor", "long_factor"):
    factors = settings.get(key)
    if (
      not isinstance(factors, list)
      or len(factors) != width
      or any(type(f) not in (int, float) or not math.isfinite(f) or f <= 0 for f in factors)
    ):
      raise ValueError(f"Invalid Phi MoE LongRoPE {key}.")
  for key in ("rope_theta", "short_mscale", "long_mscale"):
    value = _extract_numeric_float(settings.get(key))
    if (
      value is None
      or not 0 < torch.tensor(value, device="cpu", dtype=torch.float32).item() < math.inf
    ):
      raise ValueError(f"Invalid Phi MoE LongRoPE {key}.")
  scale_key = "long_mscale" if end > threshold else "short_mscale"
  scale = settings[scale_key]

  def rotate(positions, inv_freq):
    phases = positions[..., None].float() * inv_freq.float()
    phases = torch.cat((phases, phases), dim=-1)
    return phases.cos() * scale, phases.sin() * scale

  # The decorator updates inv_freq, but some built-in forwards reinitialize
  # frequencies without a length. Check the actual output before tracing.
  with torch.device("cpu"), torch.no_grad():
    powers = settings["rope_theta"] ** (torch.arange(width).float() / width)
    tables = {}
    for key, size in (("short_factor", 1), ("long_factor", threshold + 1)):
      inv = 1 / (powers * torch.tensor(settings[key], dtype=torch.float32))
      actual, _ = rotary.rope_init_fn(cfg, seq_len=size)
      if not (torch.isfinite(inv).all() and (inv > 0).all() and torch.equal(actual, inv)):
        raise ValueError(f"Invalid Phi MoE LongRoPE {key} frequencies.")
      tables[key] = inv
    # The decorator reuses these two grids even when the config has changed.
    # Its writable inv_freq can legitimately hold either grid from a previous call.
    for name, key in (("original_inv_freq", "short_factor"), ("long_inv_freq", "long_factor")):
      live = getattr(rotary, name, None)
      if name == "long_inv_freq" and live is None:
        continue
      if (
        not isinstance(live, torch.Tensor)
        or live.shape != tables[key].shape
        or live.dtype != tables[key].dtype
        or (not live.is_meta and not torch.equal(live.cpu(), tables[key]))
      ):
        raise ValueError(f"Phi MoE LongRoPE {name} differs from {key}.")
    ids = torch.tensor([[0, min(1, end - 1), end - 1]])
    native = PhimoeRotaryEmbedding(cfg)
    reference = native(torch.empty(1, ids.size(1), 1), ids)
    selected = "long_factor" if end > threshold else "short_factor"
    if not torch.equal(native.inv_freq, tables[selected]):
      raise ValueError(f"Phi MoE LongRoPE buffer differs from {selected}.")
    matches = [
      key
      for key, inv in tables.items()
      if all(torch.equal(a, b) for a, b in zip(reference, rotate(ids, inv), strict=True))
    ]
    identical = torch.equal(tables["short_factor"], tables["long_factor"])
    if (
      not matches
      or (end <= threshold and selected not in matches)
      or (end > threshold and len(matches) > 1 and not identical)
    ):
      raise ValueError("Unsupported Phi MoE LongRoPE CPU behavior.")
    factor = selected if selected in matches else matches[0]
    frequency_length = end if factor == "long_factor" else 1

  @dynamic_rope_update
  def scaled(self, x, position_ids):
    inv, _ = self.rope_init_fn(self.config, device=x.device, seq_len=frequency_length)
    cos, sin = rotate(position_ids, inv)
    return cos.to(x.dtype), sin.to(x.dtype)

  def forward(self, x, position_ids=None):
    if (
      position_ids is None
      or position_ids.ndim != 2
      or position_ids.shape[-1] != length
      or position_ids.dtype not in (torch.int32, torch.int64)
    ):
      raise ValueError("Missing or inconsistent Phi MoE position_ids.")
    if not position_ids.is_meta:
      expected = torch.arange(offset, end, device=position_ids.device)
      if not torch.equal(position_ids, expected.expand_as(position_ids)):
        raise ValueError("Phi MoE position_ids differ from the trace range.")
    return scaled(self, x, position_ids)

  # The upstream decorator lazily assigns this tensor during the first forward.
  cached = getattr(rotary, "long_inv_freq", None)
  if hasattr(rotary, "long_inv_freq"):
    del rotary.long_inv_freq
  rotary.register_buffer("long_inv_freq", cached, persistent=False)
  rotary.forward = types.MethodType(forward, rotary)
  if identical:
    factor = "identical short_factor/long_factor tables"
  note = f"Phi MoE LongRoPE at contiguous length {end} uses {factor} and {scale_key}."
  if end > threshold and factor == "short_factor":
    note += " Microsoft selects long_factor at this length."
  if 0 < offset <= threshold < end:
    note += " Direct cached forward only. Generation would rebuild the cache."
  return note


def _freeze_static_conv_padding(model: nn.Module) -> None:
  """Converts 0-d scalar integer conv padding buffers (EnCodec/Mimi) to Python ints.

  Audio codecs like EnCodec and Mimi register `stride`, `kernel_size`, and
  `padding_total` as 0-d int64 buffers. Moving those to `meta` makes `torch.export`
  treat padding math as unbacked symbolic expressions (`Sym(u0)`). Replacing them
  with exact Python ints keeps every conv/attention shape 100% static.
  """
  padding_attrs = (
    "stride",
    "kernel_size",
    "padding_total",
    "padding_left",
    "padding_right",
  )
  for sub in model.modules():
    if hasattr(sub, "_get_extra_padding_for_conv1d"):
      raw_stride = getattr(sub, "stride", None)
      raw_kernel = getattr(sub, "kernel_size", None)
      raw_padding = getattr(sub, "padding_total", None)
      if raw_stride is None or raw_kernel is None or raw_padding is None:
        continue
      conv = getattr(sub, "conv", None)
      if (
        isinstance(raw_stride, torch.Tensor)
        and raw_stride.device.type == "meta"
        and isinstance(conv, nn.Conv1d)
      ):
        stride_val = int(conv.stride[0])
        kernel_val = (int(conv.kernel_size[0]) - 1) * int(conv.dilation[0]) + 1
        padding_val = kernel_val - stride_val
      else:
        stride_val = (
          int(raw_stride.item()) if isinstance(raw_stride, torch.Tensor) else int(raw_stride)
        )
        kernel_val = (
          int(raw_kernel.item()) if isinstance(raw_kernel, torch.Tensor) else int(raw_kernel)
        )
        padding_val = (
          int(raw_padding.item()) if isinstance(raw_padding, torch.Tensor) else int(raw_padding)
        )
      pad_right = padding_val // 2
      derived = {
        "stride": stride_val,
        "kernel_size": kernel_val,
        "padding_total": padding_val,
        "padding_left": padding_val - pad_right,
        "padding_right": pad_right,
      }
      for attr in padding_attrs:
        buf = sub._buffers.get(attr)
        if buf is not None and buf.ndim == 0 and not buf.is_floating_point():
          sub._buffers.pop(attr)
          setattr(sub, attr, derived[attr] if buf.device.type == "meta" else int(buf.item()))
          continue
        raw_attr = getattr(sub, attr, None)
        if (
          isinstance(raw_attr, torch.Tensor)
          and raw_attr.ndim == 0
          and not raw_attr.is_floating_point()
        ):
          setattr(
            sub, attr, derived[attr] if raw_attr.device.type == "meta" else int(raw_attr.item())
          )

      def _static_extra_padding(
        _self: nn.Module,
        hidden_states: torch.Tensor,
        _s: int = stride_val,
        _k: int = kernel_val,
        _p: int = padding_val,
      ) -> int:
        length = int(hidden_states.shape[-1])
        n_frames = math.ceil((length - _k + _p) / _s + 1) - 1
        ideal_length = n_frames * _s + _k - _p
        return ideal_length - length

      sub._get_extra_padding_for_conv1d = types.MethodType(  # type: ignore[method-assign]
        _static_extra_padding, sub
      )
    elif type(sub).__name__.endswith("ConvTranspose1d"):
      conv = getattr(sub, "conv", None)
      derived_t: dict[str, int] = {}
      if isinstance(conv, nn.ConvTranspose1d):
        s_t = int(conv.stride[0])
        k_t = int(conv.kernel_size[0])
        p_t = k_t - s_t
        pr_t = (
          math.ceil(p_t * float(getattr(sub, "trim_right_ratio", 1.0)))
          if getattr(sub, "causal", False)
          else p_t // 2
        )
        derived_t = {
          "stride": s_t,
          "kernel_size": k_t,
          "padding_total": p_t,
          "padding_left": p_t - pr_t,
          "padding_right": pr_t,
        }
      for attr in padding_attrs:
        buf = sub._buffers.get(attr)
        if buf is not None and buf.ndim == 0 and not buf.is_floating_point():
          if buf.device.type == "meta" and attr not in derived_t:
            continue
          sub._buffers.pop(attr)
          setattr(sub, attr, derived_t[attr] if buf.device.type == "meta" else int(buf.item()))


def _call_from_config_with_attn_fallback(
  auto_cls: Any,
  traced_cfg: PretrainedConfig,
  *,
  trust_remote_code: bool = False,
) -> nn.Module:
  """Calls `auto_cls.from_config`, falling back to `eager` if the model lacks SDPA support."""
  try:
    return auto_cls.from_config(traced_cfg, trust_remote_code=trust_remote_code).eval()
  except ValueError as exc:
    msg = str(exc)
    if (
      "does not support an attention implementation" in msg
      and getattr(traced_cfg, "_attn_implementation", None) != "eager"
    ):
      traced_cfg._attn_implementation = "eager"
      return auto_cls.from_config(traced_cfg, trust_remote_code=trust_remote_code).eval()
    raise


_ROLE_CLASS_SUFFIXES: dict[str, tuple[str, ...]] = {
  "text": (
    "ForCausalLM",
    "LMHeadModel",
    "ForMaskedLM",
    "TextModel",
    "Model",
    "ForConditionalGeneration",
  ),
  "vision": (
    "ForImageClassification",
    "VisionModel",
    "VisionTransformer",
    "VisionTransformerPretrainedModel",
    "VisionEncoder",
    "VisionBackbone",
    "Backbone",
    "Model",
  ),
  "audio": (
    "ForSpeechSeq2Seq",
    "AudioEncoder",
    "Encoder",
    "Model",
    "ForConditionalGeneration",
  ),
}


def _instantiate_cls_with_attn_fallback(
  model_cls: type[PreTrainedModel],
  traced_cfg: PretrainedConfig,
) -> nn.Module:
  try:
    return model_cls(traced_cfg).eval()
  except ValueError as exc:
    if (
      "does not support an attention implementation" in str(exc)
      and getattr(traced_cfg, "_attn_implementation", None) != "eager"
    ):
      traced_cfg._attn_implementation = "eager"
      return model_cls(traced_cfg).eval()
    raise


def _instantiate_from_config_package(
  traced_cfg: PretrainedConfig,
  *,
  role: Literal["text", "vision", "audio"],
  exact_name: str | None = None,
) -> nn.Module | None:
  """Resolves a built-in `PreTrainedModel` from the config's own `transformers.models.*` package.

  Handles nested sub-configs (e.g. `BlipTextConfig`, `MllamaTextConfig`, `PaddleOCRTextConfig`,
  `Qwen2_5OmniTextConfig`, `PPLCNetConfig`) that are not registered in `AutoModel`.
  """
  cfg_cls = traced_cfg.__class__
  mod_name = cfg_cls.__module__
  if not mod_name.startswith("transformers.models.") or "." not in mod_name:
    return None
  pkg_name = mod_name.rsplit(".", 1)[0]
  try:
    pkg = importlib.import_module(pkg_name)
  except ImportError:
    return None

  suffixes = _ROLE_CLASS_SUFFIXES[role]
  search_modules = [pkg]
  if ".configuration_" in mod_name:
    modeling_name = mod_name.replace(".configuration_", ".modeling_", 1)
    try:
      modeling_mod = importlib.import_module(modeling_name)
    except ImportError:
      modeling_mod = None
    if modeling_mod is not None:
      search_modules.append(modeling_mod)

  candidates: list[tuple[int, str, type[PreTrainedModel]]] = []
  seen_classes: set[type] = set()
  for mod in search_modules:
    for attr in dir(mod):
      if attr.startswith("_") or attr.endswith("PreTrainedModel"):
        continue
      if exact_name is not None:
        rank = 0 if attr == exact_name else None
      else:
        rank = next((i for i, suf in enumerate(suffixes) if attr.endswith(suf)), None)
      if rank is None:
        continue
      obj = getattr(mod, attr, None)
      if (
        isinstance(obj, type)
        and obj not in seen_classes
        and issubclass(obj, PreTrainedModel)
        and not inspect.isabstract(obj)
        and getattr(obj, "config_class", None) is cfg_cls
      ):
        seen_classes.add(obj)
        candidates.append((rank, attr, obj))
    if candidates:
      break

  if not candidates:
    return None
  candidates.sort(key=lambda item: (item[0], item[1]))
  _, _, best_cls = candidates[0]
  return _instantiate_cls_with_attn_fallback(best_cls, traced_cfg)


def _instantiate_audio_model(
  traced_cfg: PretrainedConfig,
  *,
  trust_remote_code: bool = False,
) -> nn.Module:
  """Instantiates an audio model config on meta, including non-AutoModel omni towers."""
  for auto_cls in (AutoModel, AutoModelForSpeechSeq2Seq):
    try:
      return _call_from_config_with_attn_fallback(
        auto_cls, traced_cfg, trust_remote_code=trust_remote_code
      )
    except ValueError as exc:
      if "Unrecognized configuration class" not in str(exc):
        raise

  model_type = str(getattr(traced_cfg, "model_type", ""))
  direct = _DIRECT_AUDIO_MODEL_CLASSES.get(model_type)
  if direct is not None:
    mod_path, cls_name = direct
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, cls_name)
    return _instantiate_cls_with_attn_fallback(cls, traced_cfg)

  pkg_model = _instantiate_from_config_package(traced_cfg, role="audio")
  if pkg_model is not None:
    return pkg_model

  raise ValueError(
    f"Unsupported audio config '{type(traced_cfg).__name__}' (model_type='{model_type}')."
  )


def _positive_int_from_dict(data: dict[str, Any] | None, key: str) -> int | None:
  if not isinstance(data, dict):
    return None
  val = data.get(key)
  if isinstance(val, int) and not isinstance(val, bool) and val > 0:
    return val
  return None


class AudioWrapper(nn.Module):
  """Explicit tensor-in, tensor-out wrapper for Mel spectrogram and raw waveform models."""

  def __init__(
    self,
    model: nn.Module,
    *,
    input_kwarg: Literal["input_features", "input_values", "hidden_states"],
    call_method: Literal["forward", "encode"] = "forward",
    mask_kwarg: str | None = None,
  ) -> None:
    super().__init__()
    self.m = model
    self._input_kwarg = input_kwarg
    self._encode = getattr(model, "encode", None) if call_method == "encode" else None
    if call_method == "encode" and not callable(self._encode):
      raise TypeError("Audio model requires an encode method.")
    self._mask_kwarg = mask_kwarg

  def forward(
    self, audio_input: torch.Tensor, audio_mask: torch.Tensor | None = None
  ) -> torch.Tensor:
    target = self._encode if self._encode is not None else self.m
    call_kwargs: dict[str, Any] = {self._input_kwarg: audio_input}
    if self._mask_kwarg is not None and audio_mask is not None:
      call_kwargs[self._mask_kwarg] = audio_mask
    out = target(**call_kwargs)
    for attr in (
      "last_hidden_state",
      "audio_codes",
      "latents",
      "audio_values",
      "pooler_output",
    ):
      val = getattr(out, attr, None)
      if isinstance(val, torch.Tensor):
        return val
    if isinstance(out, torch.Tensor):
      return out
    return out[0]


class PackedAudioWrapper(nn.Module):
  """Static-shape wrapper for chunk-packed audio encoders (e.g. Qwen2.5-Omni audio tower)."""

  def __init__(
    self,
    model: nn.Module,
    *,
    batch_size: int,
    feature_size: int,
    num_frames: int,
    n_window: int,
  ) -> None:
    super().__init__()
    self.m = model
    chunk_len = min(num_frames, n_window * 2)
    chunks_per_item = (num_frames + chunk_len - 1) // chunk_len
    self._pad = chunks_per_item * chunk_len - num_frames
    self._chunk_len = chunk_len
    self._feature_size = feature_size
    self._total_chunks = batch_size * chunks_per_item

    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
      get_audio_cu_seqlens,
      get_pool_indices,
      get_valid_indices,
    )

    feature_lens_cpu = torch.full((batch_size,), num_frames, dtype=torch.long)
    chunk_lengths_cpu = torch.full((batch_size, chunks_per_item), chunk_len, dtype=torch.long)
    chunk_lengths_cpu[:, -1] -= self._pad
    chunk_lengths_cpu = chunk_lengths_cpu.flatten()
    valid_indices_cpu = get_valid_indices(chunk_lengths_cpu)
    pool_indices_cpu = get_pool_indices(feature_lens_cpu)
    cu_seqlens_cpu = get_audio_cu_seqlens(chunk_lengths_cpu)

    self.register_buffer("_feature_lens", feature_lens_cpu.to("meta"), persistent=False)
    self.register_buffer("_chunk_lengths", chunk_lengths_cpu.to("meta"), persistent=False)
    self.register_buffer("_valid_indices", valid_indices_cpu.to("meta"), persistent=False)
    self.register_buffer("_pool_indices", pool_indices_cpu.to("meta"), persistent=False)
    self._cu_seqlens = _StaticCuSeqlens([int(x) for x in cu_seqlens_cpu.tolist()])
    after_conv1 = (chunk_len - 1) // 2 + 1
    self._max_seqlen = int(after_conv1)

  def forward(self, input_features: torch.Tensor) -> torch.Tensor:
    # Pad each item separately so a short final chunk never consumes the next item.
    packed = nn.functional.pad(input_features, (0, self._pad)) if self._pad else input_features
    padded_feature = (
      packed.transpose(1, 2)
      .reshape(self._total_chunks, self._chunk_len, self._feature_size)
      .transpose(1, 2)
    )
    out = self.m(
      input_features=input_features,
      feature_lens=self._feature_lens,
      padded_feature=padded_feature,
      chunk_lengths=self._chunk_lengths,
      valid_indices=self._valid_indices,
      pool_indices=self._pool_indices,
      cu_seqlens=self._cu_seqlens,
      max_seqlen=self._max_seqlen,
    )
    if hasattr(out, "last_hidden_state"):
      return out.last_hidden_state
    return out[0]


def _build_audio_wrapper_and_inputs(
  model: nn.Module,
  traced_cfg: PretrainedConfig,
  *,
  batch_size: int,
  target_dtype: torch.dtype,
  preprocessor_config: dict[str, Any] | None = None,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  """Constructs explicit tensor-in/out wrapper and meta inputs for audio encoders/codecs."""
  sig_params = inspect.signature(model.forward).parameters

  if "feature_lens" in sig_params and hasattr(model, "n_window"):
    feature_size = _scalar_int(getattr(traced_cfg, "num_mel_bins", 128), 128)
    n_window = max(1, _scalar_int(getattr(model, "n_window", 100), 100))
    metadata = preprocessor_config or {}
    if (
      "feature_size" in metadata
      and _positive_int_from_dict(metadata, "feature_size") != feature_size
    ):
      raise ValueError(f"Expected preprocessor feature_size={feature_size}")
    num_frames = metadata.get("nb_max_frames", 4 * n_window)
    if type(num_frames) is not int or num_frames < 3:
      raise ValueError("Expected integer nb_max_frames producing at least one pooled audio token")
    input_features = torch.empty(
      (batch_size, feature_size, num_frames), dtype=target_dtype, device="meta"
    )
    wrapper: nn.Module = PackedAudioWrapper(
      model,
      batch_size=batch_size,
      feature_size=feature_size,
      num_frames=num_frames,
      n_window=n_window,
    )
    return wrapper, (input_features,), ["input_features"], ["last_hidden_state"]

  if (
    _is_waveform_codec_config(traced_cfg)
    or (
      hasattr(traced_cfg, "downsampling_ratios")
      and _safe_cfg_int(traced_cfg, "channels") is not None
    )
  ) and hasattr(model, "encode"):
    sampling_rate = _positive_int_from_dict(preprocessor_config, "sampling_rate") or _scalar_int(
      getattr(traced_cfg, "sampling_rate", 24000), 24000
    )
    channels = _scalar_int(
      getattr(traced_cfg, "audio_channels", getattr(traced_cfg, "channels", 1)), 1
    )
    input_values = torch.empty(
      (batch_size, channels, sampling_rate), dtype=target_dtype, device="meta"
    )
    return (
      AudioWrapper(model, input_kwarg="input_values", call_method="encode"),
      (input_values,),
      ["input_values"],
      ["audio_codes"],
    )

  if "input_values" in sig_params or _is_waveform_encoder_config(traced_cfg):
    sampling_rate = _positive_int_from_dict(preprocessor_config, "sampling_rate") or _scalar_int(
      getattr(traced_cfg, "sampling_rate", 16000), 16000
    )
    # Direct Conv1d subsampling encoders (e.g. OmniASR) take [B, C, T] without internal unsqueeze.
    expects_3d = isinstance(getattr(model, "subsampling", None), nn.Module) and (
      "padding_mask" in sig_params
    )
    wave_shape = (batch_size, 1, sampling_rate) if expects_3d else (batch_size, sampling_rate)
    input_values = torch.empty(wave_shape, dtype=target_dtype, device="meta")
    return (
      AudioWrapper(model, input_kwarg="input_values"),
      (input_values,),
      ["input_values"],
      ["last_hidden_state"],
    )

  # Mel spectrogram audio encoders (Whisper, Qwen2-Audio, Voxtral, Speech2Text, SeamlessM4T, AST).
  stacked_frames = _safe_cfg_int(traced_cfg, "num_stacked_frames")
  stacked_input_size = (
    _safe_cfg_int(traced_cfg, "input_size")
    if stacked_frames is not None and stacked_frames > 1
    else None
  )
  asr_sub_cfg = getattr(traced_cfg, "asr_config", None)
  asr_mel_bins = (
    _safe_cfg_int(asr_sub_cfg, "num_mel_bins")
    if isinstance(asr_sub_cfg, PretrainedConfig)
    else None
  )
  feature_size = (
    _positive_int_from_dict(preprocessor_config, "feature_size")
    or stacked_input_size
    or _safe_cfg_int(traced_cfg, "feature_projection_input_dim")
    or _safe_cfg_int(traced_cfg, "num_mel_bins")
    or asr_mel_bins
    or _safe_cfg_int(traced_cfg, "input_feat_per_channel")
    or _safe_cfg_int(traced_cfg, "input_dim")
    or 80
  )
  max_src = getattr(traced_cfg, "max_source_positions", None)
  default_frames = int(max_src) * 2 if isinstance(max_src, int) and max_src > 0 else 3000
  if stacked_frames is not None and stacked_frames > 1:
    max_pos = _safe_cfg_int(traced_cfg, "max_position_embeddings")
    if max_pos is not None and max_pos > 1:
      default_frames = min(default_frames, max_pos - 1)
  nb_frames = _positive_int_from_dict(preprocessor_config, "nb_max_frames") or default_frames
  subsample_factor = _safe_cfg_int(traced_cfg, "subsampling_factor")
  if subsample_factor is not None and subsample_factor > 1:
    nb_frames = max(subsample_factor, (nb_frames // subsample_factor) * subsample_factor)
  if "input_features" in sig_params:
    # Conformer/Parakeet (2D conv), Speech2Text, SeamlessM4T, stacked-frame and subsampling encoders
    # take [B, T, feature_size]; Whisper / Qwen2-Audio (1D conv) take [B, feature_size, T].
    time_first = (
      hasattr(traced_cfg, "subsampling_conv_channels")
      or hasattr(traced_cfg, "input_feat_per_channel")
      or hasattr(traced_cfg, "feature_projection_input_dim")
      or hasattr(traced_cfg, "subsampling_factor")
      or (stacked_frames is not None and stacked_frames > 1)
    )
    feat_shape = (
      (batch_size, nb_frames, feature_size) if time_first else (batch_size, feature_size, nb_frames)
    )
    input_features = torch.empty(feat_shape, dtype=target_dtype, device="meta")
    if "input_features_mask" in sig_params:
      input_features_mask = torch.empty((batch_size, nb_frames), dtype=torch.long, device="meta")
      return (
        AudioWrapper(
          model,
          input_kwarg="input_features",
          mask_kwarg="input_features_mask",
        ),
        (input_features, input_features_mask),
        ["input_features", "input_features_mask"],
        ["last_hidden_state"],
      )
    return (
      AudioWrapper(model, input_kwarg="input_features"),
      (input_features,),
      ["input_features"],
      ["last_hidden_state"],
    )

  # Fallback for spectrogram encoders taking `hidden_states` (e.g. GraniteSpeech) or `input_values` (e.g. AST).
  fallback_kwarg: Literal["hidden_states", "input_values"] = (
    "hidden_states"
    if ("hidden_states" in sig_params and "input_values" not in sig_params)
    else "input_values"
  )
  input_values = torch.empty(
    (batch_size, nb_frames, feature_size), dtype=target_dtype, device="meta"
  )
  return (
    AudioWrapper(model, input_kwarg=fallback_kwarg),
    (input_values,),
    [fallback_kwarg],
    ["last_hidden_state"],
  )


def _encoder_module(model: nn.Module) -> nn.Module:
  get_encoder = getattr(model, "get_encoder", None)
  if not callable(get_encoder):
    return model
  encoder = get_encoder()
  return encoder.eval() if isinstance(encoder, nn.Module) else model


def _decoder_module(model: nn.Module) -> nn.Module:
  get_decoder = getattr(model, "get_decoder", None)
  decoder = get_decoder() if callable(get_decoder) else getattr(model, "decoder", model)
  if not isinstance(decoder, nn.Module):
    raise TypeError("Expected a decoder module.")
  return decoder


def _decoder_output(model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
  if (
    isinstance(model, PreTrainedModel)
    and type(model).__name__
    in (
      "T5ForConditionalGeneration",
      "UMT5ForConditionalGeneration",
      "LongT5ForConditionalGeneration",
    )
    and model.config.scale_decoder_outputs
  ):
    # The parent applies this after the decoder stack and before the LM head.
    hidden = hidden * (model.config.d_model**-0.5)
  proj = (
    getattr(model, "proj_out", None)
    or getattr(model, "lm_head", None)
    or getattr(model, "logits_dense", None)
  )
  output = proj(hidden) if callable(proj) else hidden
  if not isinstance(output, torch.Tensor):
    raise TypeError("Expected a tensor from the decoder projection.")
  if type(model).__name__ in ("BartForConditionalGeneration", "MarianMTModel"):
    output = output + model.get_buffer("final_logits_bias").to(output.device)
  return output


class Seq2SeqDecoderWrapper(nn.Module):
  """Explicit wrapper for encoder-decoder decoders (Whisper, T5, BART, composite seq2seq)."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.m = model
    decoder = _decoder_module(model)
    sig_params = inspect.signature(decoder.forward).parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
    self._accepts_use_cache = "use_cache" in sig_params or has_var_kw
    self._enc_kwarg = (
      "encoder_hidden_states"
      if "encoder_hidden_states" in sig_params or has_var_kw
      else ("cross_attention_states" if "cross_attention_states" in sig_params else None)
    )

  def forward(
    self,
    decoder_input_ids: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
  ) -> torch.Tensor:
    decoder = _decoder_module(self.m)
    kwargs: dict[str, Any] = {"input_ids": decoder_input_ids}
    if self._enc_kwarg is not None:
      kwargs[self._enc_kwarg] = encoder_hidden_states
    if self._accepts_use_cache:
      kwargs["use_cache"] = False
    dec_out = decoder(**kwargs)
    if hasattr(dec_out, "logits") and isinstance(dec_out.logits, torch.Tensor):
      return dec_out.logits
    hidden = (
      dec_out.last_hidden_state
      if hasattr(dec_out, "last_hidden_state")
      else (dec_out if isinstance(dec_out, torch.Tensor) else dec_out[0])
    )
    return _decoder_output(self.m, hidden)


class Seq2SeqDecodeWrapper(nn.Module):
  """One decoder step with fixed cross-attention K/V."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    if not isinstance(model, PreTrainedModel):
      raise TypeError("Unsupported cached seq2seq decoder.")
    if _is_t5_family_config(model.config):
      self.cache_config = model.get_decoder().config
    elif (
      model.config.model_type in _TRANSLATION_DECODERS
      or type(model).__name__ == "WhisperForConditionalGeneration"
    ):
      # The generic num_hidden_layers alias points to the encoder.
      self.cache_config = copy.deepcopy(model.config)
      self.cache_config.num_hidden_layers = model.config.decoder_layers
    else:
      raise TypeError("Unsupported cached seq2seq decoder.")
    self.m = model

  def forward(
    self, decoder_input_ids: torch.Tensor, encoder_hidden_states: torch.Tensor, *past: torch.Tensor
  ) -> tuple[torch.Tensor, ...]:
    self_kv = DynamicCache(config=self.cache_config)
    cross_kv = DynamicCache(config=self.cache_config)
    if len(past) != 4 * len(self_kv.layers):
      raise ValueError(
        f"{type(self.m).__name__} requires self and cross attention cache pairs for every layer."
      )
    for i in range(len(past) // 4):
      k, v, cross_k, cross_v = past[4 * i : 4 * i + 4]
      self_kv.update(k, v, i)
      cross_kv.update(cross_k, cross_v, i)
    cache = EncoderDecoderCache(self_kv, cross_kv)
    out = self.m.get_decoder()(
      input_ids=decoder_input_ids,
      encoder_hidden_states=encoder_hidden_states,
      cache=cache,
      use_cache=True,
    )
    output = _decoder_output(self.m, out.last_hidden_state)
    return (output, *(t for i, layer in enumerate(self_kv.layers) for t in _present_kv(layer, i)))


class AudioCodecDecoderWrapper(nn.Module):
  """Explicit wrapper for neural audio codec `.decode(...)` (EnCodec and Mimi)."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.m = model
    decode = getattr(model, "decode", None)
    if not callable(decode):
      raise TypeError("Audio codec requires a decode method.")
    self._decode = decode
    self.expects_scales = "audio_scales" in inspect.signature(decode).parameters

  def forward(
    self,
    audio_codes: torch.Tensor,
    *rest: torch.Tensor,
  ) -> torch.Tensor:
    if self.expects_scales and rest:
      out = self._decode(audio_codes=audio_codes, audio_scales=rest[0])
    else:
      out = self._decode(audio_codes=audio_codes)
    audio = getattr(out, "audio_values", out)
    if isinstance(audio, (tuple, list)) and audio:
      audio = audio[0]
    if not isinstance(audio, torch.Tensor):
      raise TypeError("Expected an audio tensor from the codec decoder.")
    return audio


class TextEncoderWrapper(nn.Module):
  """Explicit wrapper for encoder-only text backbones (e.g. T5EncoderModel in MusicGen)."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.m = model

  def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    out = self.m(input_ids=input_ids, attention_mask=attention_mask)
    if hasattr(out, "last_hidden_state"):
      return out.last_hidden_state
    return out[0]


class MusicgenDecoderWrapper(nn.Module):
  """Explicit wrapper for multi-codebook MusicGen autoregressive decoder."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.m = model

  def forward(
    self,
    input_ids: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
  ) -> torch.Tensor:
    out = self.m(
      input_ids=input_ids,
      encoder_hidden_states=encoder_hidden_states,
      use_cache=False,
    )
    return out.logits if hasattr(out, "logits") else out[0]


def _resolve_codec_frame_count(traced_cfg: PretrainedConfig, sampling_rate: int) -> int:
  cfg_sr = _scalar_int(getattr(traced_cfg, "sampling_rate", sampling_rate), sampling_rate)
  frame_rate = getattr(traced_cfg, "frame_rate", None)
  if isinstance(frame_rate, (int, float)) and frame_rate > 0 and cfg_sr > 0:
    return max(1, math.ceil(sampling_rate * float(frame_rate) / cfg_sr))
  ratios = getattr(traced_cfg, "upsampling_ratios", None)
  if isinstance(ratios, (list, tuple)) and ratios:
    hop = max(1, math.prod(int(r) for r in ratios))
    return max(1, math.ceil(sampling_rate / hop))
  return 75


def _build_codec_decoder_wrapper_and_inputs(
  model: nn.Module,
  traced_cfg: PretrainedConfig,
  *,
  batch_size: int,
  target_dtype: torch.dtype,
  preprocessor_config: dict[str, Any] | None = None,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  sampling_rate = _positive_int_from_dict(preprocessor_config, "sampling_rate") or _scalar_int(
    getattr(traced_cfg, "sampling_rate", 24000), 24000
  )
  num_frames = _resolve_codec_frame_count(traced_cfg, sampling_rate)
  wrapper = AudioCodecDecoderWrapper(model)
  if wrapper.expects_scales:
    # EnCodec decode expects [nb_chunks, batch_size, num_codebooks, frames] + audio_scales [nb_chunks, batch_size].
    num_codebooks = 2
    quantizer = getattr(model, "quantizer", None)
    target_bws = getattr(traced_cfg, "target_bandwidths", None)
    if (
      quantizer is not None
      and hasattr(quantizer, "get_num_quantizers_for_bandwidth")
      and isinstance(target_bws, (list, tuple))
      and target_bws
    ):
      num_codebooks = max(
        1,
        int(quantizer.get_num_quantizers_for_bandwidth(target_bws[0])),
      )
    audio_codes = torch.empty(
      (1, batch_size, num_codebooks, num_frames), dtype=torch.long, device="meta"
    )
    audio_scales = torch.empty((1, batch_size), dtype=target_dtype, device="meta")
    return (
      wrapper,
      (audio_codes, audio_scales),
      ["audio_codes", "audio_scales"],
      ["audio_values"],
    )

  # Mimi decode expects [batch_size, num_quantizers, frames].
  num_quantizers = _scalar_int(
    getattr(traced_cfg, "num_quantizers", getattr(traced_cfg, "num_codebooks", 32)),
    32,
  )
  audio_codes = torch.empty(
    (batch_size, num_quantizers, num_frames), dtype=torch.long, device="meta"
  )
  return (
    wrapper,
    (audio_codes,),
    ["audio_codes"],
    ["audio_values"],
  )


def _codec_param_submodules(
  model: nn.Module, *, role: Literal["encode", "decode"]
) -> Sequence[nn.Module]:
  """Selects only the active codec half + quantizer for exact per-graph parameter counts."""
  sub_name = "encoder" if role == "encode" else "decoder"
  subs: list[nn.Module] = []
  primary = getattr(model, sub_name, None)
  if isinstance(primary, nn.Module):
    subs.append(primary)
  quantizer = getattr(model, "quantizer", None)
  if isinstance(quantizer, nn.Module):
    subs.append(quantizer)
  return subs if subs else [model]


@dataclass
class PreparedModel:
  """Container holding a meta-instantiated model, wrapper, inputs, and metadata."""

  wrapper: nn.Module
  example_inputs: tuple[torch.Tensor, ...]
  input_names: list[str]
  output_names: list[str]
  metadata: ModelMetadata
  folding: LayerFoldingInfo
  traced_param_count: int
  traced_param_bytes: int
  full_param_count: int
  full_param_bytes: int
  estimated_quantized_param_bytes: int | None
  warnings: list[str]
  root_config: PretrainedConfig | None = None
  param_breakdown: ParamBreakdown | None = None
  buffers: BufferStats | None = None
  seq2seq_params: Seq2SeqParams | None = None


def _resolve_kv_head_dims(
  config: PretrainedConfig, layer_idx: int | None = None
) -> tuple[int, int, int, bool]:
  """Returns (num_kv_heads, k_head_dim, v_head_dim, is_mla_compressed) for decode KV cache."""
  per_layer = _safe_cfg_getattr(config, "per_layer_config", None)
  layer_cfg: Any = config
  if layer_idx is not None and per_layer is not None and hasattr(per_layer, "__getitem__"):
    try:
      cand = per_layer[layer_idx]
    except (IndexError, KeyError, AttributeError, TypeError):
      cand = None
    if cand is not None:
      layer_cfg = cand

  def _cfg_int(attr: str) -> int | None:
    if layer_cfg is not config:
      val = _safe_cfg_int(layer_cfg, attr)
      if val is not None:
        return val
    return _safe_cfg_int(config, attr)

  num_heads = _cfg_int("num_attention_heads") or 1
  num_kv_heads = _cfg_int("num_key_value_heads") or num_heads
  hidden_size = _cfg_int("hidden_size") or (num_heads * 64)
  head_dim = _cfg_int("head_dim") or max(1, hidden_size // num_heads)

  # DeepSeek-V2/V3 & MLA variants cache compressed latents before kv_b_proj expansion:
  # keys = [B, 1, cache_len, kv_lora_rank], values = [B, 1, cache_len, qk_rope_head_dim].
  kv_lora_rank = _cfg_int("kv_lora_rank")
  qk_rope = _cfg_int("qk_rope_head_dim")
  if kv_lora_rank is not None and qk_rope is not None:
    return 1, kv_lora_rank, qk_rope, True

  # Non-compressed decoupled K/V head dims fallback.
  qk_nope = _cfg_int("qk_nope_head_dim")
  v_dim = _cfg_int("v_head_dim")
  if qk_nope is not None and qk_rope is not None and v_dim is not None:
    return num_heads, qk_nope + qk_rope, v_dim, False

  return num_kv_heads, head_dim, head_dim, False


def _find_layer_module(model: nn.Module, layer_idx: int) -> nn.Module | None:
  """Locates the decoder layer module at `layer_idx` inside a Hugging Face model."""
  candidates = [model]
  for attr in ("model", "transformer", "backbone", "decoder"):
    sub = getattr(model, attr, None)
    if isinstance(sub, nn.Module):
      candidates.append(sub)
  for container in candidates:
    for list_attr in ("layers", "h", "blocks", "decoder_layers"):
      mod_list = getattr(container, list_attr, None)
      if isinstance(mod_list, nn.ModuleList) and layer_idx < len(mod_list):
        return mod_list[layer_idx]
  return None


def _find_layer_conv1d(model: nn.Module, layer_idx: int) -> nn.Conv1d | None:
  layer_mod = _find_layer_module(model, layer_idx)
  if layer_mod is None:
    return None
  for name, sub in layer_mod.named_modules():
    if isinstance(sub, nn.Conv1d) and not name.startswith("ple."):
      return sub
  return None


def _resolve_linear_state_specs(
  model: nn.Module,
  config: PretrainedConfig,
  layer_idx: int,
  batch_size: int,
  target_dtype: torch.dtype,
) -> tuple[
  tuple[tuple[int, ...], torch.dtype] | None,
  tuple[tuple[int, ...], torch.dtype] | None,
]:
  """Returns ((conv_shape, conv_dtype), (recurrent_shape, recurrent_dtype)) for a linear/SSM layer."""
  n_v = _safe_cfg_int(config, "linear_num_value_heads")
  k_dim = _safe_cfg_int(config, "linear_key_head_dim")
  v_dim = _safe_cfg_int(config, "linear_value_head_dim")
  conv_spec: tuple[tuple[int, ...], torch.dtype] | None = None
  conv1d = _find_layer_conv1d(model, layer_idx)
  if conv1d is not None:
    kernel_size = (
      int(conv1d.kernel_size[0])
      if isinstance(conv1d.kernel_size, tuple)
      else int(conv1d.kernel_size)
    )
    conv_spec = ((batch_size, int(conv1d.in_channels), kernel_size), target_dtype)
  else:
    n_k = _safe_cfg_int(config, "linear_num_key_heads")
    conv_k = _safe_cfg_int(config, "linear_conv_kernel_dim")
    if n_k and n_v and k_dim and v_dim and conv_k:
      conv_dim = n_k * k_dim * 2 + n_v * v_dim
      conv_spec = ((batch_size, conv_dim, conv_k), target_dtype)

  recurrent_spec: tuple[tuple[int, ...], torch.dtype] | None = None
  layer_type = _layer_attn_kind(config, layer_idx)
  if config.model_type == "recurrent_gemma":
    if conv_spec is None or conv_spec[0][1:] != (config.lru_width, config.conv1d_width):
      raise ValueError(f"Invalid RecurrentGemma convolution at layer {layer_idx}.")
    # The block appends the current projection before applying the width-K filter.
    width, kernel = conv_spec[0][1:]
    return ((batch_size, width, kernel - 1), target_dtype), ((batch_size, width), torch.float32)
  if config.model_type in ("mamba", "falcon_mamba") and conv_spec is not None:
    # The reference selective scan accumulates FP32 state even for BF16 convolutions.
    recurrent_spec = ((batch_size, conv_spec[0][1], config.state_size), torch.float32)
  elif config.model_type == "zamba" and conv_spec is not None:
    # Zamba stacks one selective scan per Mamba head, including hybrid blocks.
    heads = config.n_mamba_heads
    width = conv_spec[0][1] // heads
    recurrent_spec = ((batch_size, heads, width, config.mamba_d_state), torch.float32)
  elif config.model_type == "mamba2":
    # The reference chunk scan stores one FP32 state matrix per head.
    shape = (batch_size, config.num_heads, config.head_dim, config.state_size)
    recurrent_spec = (shape, torch.float32)
  elif layer_type != "conv":
    if n_v and k_dim and v_dim:
      # GatedDeltaNet recurrent state is computed and stored in float32.
      recurrent_spec = ((batch_size, n_v, k_dim, v_dim), torch.float32)
    else:
      m_heads = _safe_cfg_int(config, "mamba_num_heads") or _safe_cfg_int(config, "mamba_n_heads")
      m_head_dim = _safe_cfg_int(config, "mamba_head_dim") or _safe_cfg_int(config, "mamba_d_head")
      m_state = (
        _safe_cfg_int(config, "mamba_d_state")
        or _safe_cfg_int(config, "ssm_state_size")
        or _safe_cfg_int(config, "state_size")
      )
      if m_heads and m_head_dim and m_state:
        # These reference chunk scans keep their final state in FP32.
        fp32 = config.model_type in ("bamba", "granitemoehybrid", "nemotron_h")
        recurrent_spec = (
          (batch_size, m_heads, m_head_dim, m_state),
          torch.float32 if fp32 else target_dtype,
        )

  return conv_spec, recurrent_spec


def _build_decode_cache_plan(
  model: nn.Module,
  traced_cfg: PretrainedConfig,
  traced_layers: int,
  batch_size: int,
  cache_len: int,
  target_dtype: torch.dtype,
) -> tuple[list[_DecodeCacheSlot], list[torch.Tensor], list[str], list[str]]:
  """Builds per-layer decode cache slots, meta tensors, and input/output names."""
  slots: list[_DecodeCacheSlot] = []
  state_tensors: list[torch.Tensor] = []
  in_names: list[str] = []
  out_names: list[str] = []

  template = DynamicCache(config=traced_cfg)
  if len(template.layers) != traced_layers:
    if traced_cfg.model_type == "qwen4_moe_text":
      raise ValueError("Expected a Qwen4 cache for every layer.")
    if traced_cfg.model_type == "deepseek_v32":
      raise ValueError("Expected an indexer cache for every DeepSeek-V3.2 layer.")
    for i in range(traced_layers):
      num_kv_heads, k_dim, v_dim, is_mla_compressed = _resolve_kv_head_dims(traced_cfg, layer_idx=i)
      k_prefix = "kv_latent" if is_mla_compressed else "key"
      v_prefix = "k_rope" if is_mla_compressed else "value"
      slots.append(_DecodeCacheSlot(layer_idx=i, kind="kv"))
      state_tensors.append(
        torch.empty(
          (batch_size, num_kv_heads, cache_len, k_dim),
          dtype=target_dtype,
          device="meta",
        )
      )
      state_tensors.append(
        torch.empty(
          (batch_size, num_kv_heads, cache_len, v_dim),
          dtype=target_dtype,
          device="meta",
        )
      )
      in_names.extend([f"past_{k_prefix}_{i}", f"past_{v_prefix}_{i}"])
      out_names.extend([f"present_{k_prefix}_{i}", f"present_{v_prefix}_{i}"])
    return slots, state_tensors, in_names, out_names

  for i, layer in enumerate(template.layers):
    if isinstance(layer, CacheLayerMixin):
      num_kv_heads, k_dim, v_dim, is_mla_compressed = _resolve_kv_head_dims(traced_cfg, layer_idx=i)
      k_prefix = "kv_latent" if is_mla_compressed else "key"
      v_prefix = "k_rope" if is_mla_compressed else "value"
      window = _decode_window(layer, i)
      effective_kv_len = min(cache_len, window - 1) if window is not None else cache_len
      slots.append(_DecodeCacheSlot(layer_idx=i, kind="kv"))
      state_tensors.append(
        torch.empty(
          (batch_size, num_kv_heads, effective_kv_len, k_dim),
          dtype=target_dtype,
          device="meta",
        )
      )
      state_tensors.append(
        torch.empty(
          (batch_size, num_kv_heads, effective_kv_len, v_dim),
          dtype=target_dtype,
          device="meta",
        )
      )
      in_names.extend([f"past_{k_prefix}_{i}", f"past_{v_prefix}_{i}"])
      out_names.extend([f"present_{k_prefix}_{i}", f"present_{v_prefix}_{i}"])

    if traced_cfg.model_type == "deepseek_v32":
      slots.append(_DecodeCacheSlot(layer_idx=i, kind="indexer"))
      state_tensors.append(
        torch.empty(
          (batch_size, cache_len, traced_cfg.index_head_dim), dtype=target_dtype, device="meta"
        )
      )
      in_names.append(f"past_indexer_{i}")
      out_names.append(f"present_indexer_{i}")

    if (
      traced_cfg.model_type == "qwen4_moe_text" and traced_cfg.layer_types[i] == "indexed_attention"
    ):
      # Partial groups retain the unpooled key and both M-RoPE vectors.
      group, width = traced_cfg.indexer_compress_ratio, traced_cfg.indexer_head_dim
      if not group or not width or width % group or traced_cfg.indexer_kv_heads != 1:
        raise ValueError("Unsupported Qwen4 grouped cache dimensions.")
      rotary = model.get_buffer("model.rotary_emb.inv_freq").numel() * 2
      groups = (cache_len + group - 1) // group
      slots.append(_DecodeCacheSlot(layer_idx=i, kind="indexer"))
      slots.append(_DecodeCacheSlot(layer_idx=i, kind="compression_tail"))
      for role, length, dim in (
        ("indexer", groups, width),
        ("compression_tail", group, width + 2 * rotary),
      ):
        state_tensors.append(
          torch.empty((batch_size, length, dim), dtype=target_dtype, device="meta")
        )
        in_names.append(f"past_{role}_{i}")
        out_names.append(f"present_{role}_{i}")

    if isinstance(layer, LinearAttentionCacheLayerMixin):
      conv_spec, rec_spec = _resolve_linear_state_specs(
        model, traced_cfg, i, batch_size, target_dtype
      )
      ple_ids_cfg = _safe_cfg_getattr(traced_cfg, "ple_layer_ids", None)
      if isinstance(ple_ids_cfg, (list, tuple)) and ple_ids_cfg:
        # Qwen4 PLE sets `number_of_conv_states=3` across all linear layers for
        # [0]=GatedDeltaNet conv, [1]=PLE dilated short_conv, [2]=PLE n-gram token history.
        layer_mod = _find_layer_module(model, i)
        ple_mod = getattr(layer_mod, "ple", None) if layer_mod is not None else None
        extra_conv_specs: list[tuple[int, tuple[int, ...], torch.dtype]] = []
        if isinstance(ple_mod, nn.Module):
          ple_conv = getattr(ple_mod, "conv1d", None)
          short_len = getattr(ple_mod, "short_conv_state_len", None)
          if isinstance(ple_conv, nn.Conv1d) and isinstance(short_len, int) and short_len > 0:
            extra_conv_specs.append(
              (1, (batch_size, int(ple_conv.in_channels), int(short_len)), target_dtype)
            )
          ple_emb = getattr(ple_mod, "ple_embedding", None)
          ctx_len = getattr(ple_emb, "context_len", None)
          if isinstance(ctx_len, int) and ctx_len > 0:
            extra_conv_specs.append((2, (batch_size, int(ctx_len)), torch.long))
        if conv_spec is not None:
          c_shape, c_dtype = conv_spec
          c_suffix = "_0" if extra_conv_specs else ""
          slots.append(_DecodeCacheSlot(i, "conv", state_dims=c_shape[1:]))
          state_tensors.append(torch.empty(c_shape, dtype=c_dtype, device="meta"))
          in_names.append(f"past_conv_{i}{c_suffix}")
          out_names.append(f"present_conv_{i}{c_suffix}")
        for s_idx, e_shape, e_dtype in extra_conv_specs:
          slots.append(_DecodeCacheSlot(i, "conv", s_idx, e_shape[1:]))
          state_tensors.append(torch.empty(e_shape, dtype=e_dtype, device="meta"))
          in_names.append(f"past_conv_{i}_{s_idx}")
          out_names.append(f"present_conv_{i}_{s_idx}")
        if rec_spec is not None:
          r_shape, r_dtype = rec_spec
          slots.append(_DecodeCacheSlot(i, "recurrent", state_dims=r_shape[1:]))
          state_tensors.append(torch.empty(r_shape, dtype=r_dtype, device="meta"))
          in_names.append(f"past_recurrent_{i}")
          out_names.append(f"present_recurrent_{i}")
        continue
      num_states = int(getattr(layer, "number_of_states", 1))
      for s in range(num_states):
        suffix = "" if num_states == 1 else f"_{s}"
        if conv_spec is not None:
          c_shape, c_dtype = conv_spec
          slots.append(_DecodeCacheSlot(i, "conv", s, c_shape[1:]))
          state_tensors.append(torch.empty(c_shape, dtype=c_dtype, device="meta"))
          in_names.append(f"past_conv_{i}{suffix}")
          out_names.append(f"present_conv_{i}{suffix}")
        if rec_spec is not None:
          r_shape, r_dtype = rec_spec
          slots.append(_DecodeCacheSlot(i, "recurrent", s, r_shape[1:]))
          state_tensors.append(torch.empty(r_shape, dtype=r_dtype, device="meta"))
          in_names.append(f"past_recurrent_{i}{suffix}")
          out_names.append(f"present_recurrent_{i}{suffix}")

  return slots, state_tensors, in_names, out_names


def prepare_meta_model(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  *,
  mode: TraceMode = "prefill",
  component: ComponentKind = "text",
  batch_size: int = 1,
  seq_len: int = 16,
  cache_len: int = 128,
  fold_layers: bool = True,
  dtype_override: str | None = None,
  attn_implementation: str = "sdpa",
  trust_remote_code: bool = False,
  preprocessor_config: dict[str, Any] | None = None,
  sentence_pooling: SentencePooling | None = None,
) -> PreparedModel:
  """Loads config, folds layers if requested, instantiates on meta, and builds sample inputs."""
  warnings: list[str] = []
  root_cfg, model_id, raw_config, raw_digest, revision = _load_config_with_source(
    model_source, trust_remote_code=trust_remote_code
  )
  # Hash the root before component selection, layer folding or runtime overrides.
  config_sha256 = None
  try:
    source = dict(raw_config) if raw_config is not None else root_cfg.to_dict()
    source.pop("_name_or_path", None)
    source.pop("_commit_hash", None)
    canonical = json.dumps(source, sort_keys=True, separators=(",", ":"))
    config_sha256 = hashlib.sha256(canonical.encode()).hexdigest()
  except (TypeError, ValueError):
    # Custom preconstructed configurations can contain non-JSON objects.
    warnings.append("Could not fingerprint non-JSON model configuration.")
  if warning := getattr(root_cfg, "_inline_subconfig_warning", None):
    warnings.append(warning)
  effective_component: ComponentKind = (
    "decoder"
    if component == "auto" and mode == "decode" and _is_audio_seq2seq_config(root_cfg)
    else component
  )
  comp_cfg, resolved_component = select_component_config(root_cfg, effective_component)
  if resolved_component == "decoder" and comp_cfg.model_type in ("bart", "whisper", "marian"):
    # Meta embedding lookups do not check indices. Decode seq_len describes memory.
    key = "max_target_positions" if comp_cfg.model_type == "whisper" else "max_position_embeddings"
    limit = getattr(comp_cfg, key)
    end = cache_len + 1 if mode == "decode" else seq_len
    if type(limit) is not int or not 0 < end <= limit:
      raise ValueError(f"Invalid {comp_cfg.model_type} decoder length {end} for {key}={limit!r}.")
  if preprocessor_config and comp_cfg.model_type in _FIXED_MEL_ENCODERS:
    # Both encoders use strides 1 and 2 and require the full padded input.
    # Whisper's decoder also derives its cross-attention length from this input.
    for key, expected in (
      ("feature_size", comp_cfg.num_mel_bins),
      ("nb_max_frames", 2 * comp_cfg.max_source_positions),
    ):
      value = preprocessor_config.get(key, expected)
      if type(value) is not int or value != expected:
        raise ValueError(f"Invalid preprocessor {key}={value!r}. Expected {expected}.")
  if mode == "decode" and resolved_component in (
    "vision",
    "audio",
    "audio_encoder",
    "encoder",
    "text_encoder",
  ):
    # These wrappers run a complete encoder forward with no autoregressive state.
    raise ValueError(f"{resolved_component} does not support decode. Use prefill for the encoder.")
  target_dtype = resolve_config_dtype(comp_cfg, dtype_override=dtype_override)

  is_audio_seq2seq_decoder = resolved_component == "decoder" and _is_audio_seq2seq_config(comp_cfg)
  is_seq2seq_decoder = resolved_component == "decoder" and (
    is_audio_seq2seq_decoder or _is_generic_seq2seq_config(comp_cfg)
  )
  if (
    mode == "decode"
    and resolved_component in ("decoder", "audio_decoder")
    and (
      not is_seq2seq_decoder
      or (
        comp_cfg.model_type not in _TRANSLATION_DECODERS
        and comp_cfg.model_type != "whisper"
        and not _is_t5_family_config(comp_cfg)
      )
    )
  ):
    raise ValueError(f"{comp_cfg.model_type} does not support cached decode. Use prefill.")
  is_seq2seq_encoder = resolved_component in ("audio", "audio_encoder", "encoder") and (
    _is_audio_seq2seq_config(comp_cfg) or _is_generic_seq2seq_config(comp_cfg)
  )
  composite_dec_pair = _find_composite_seq2seq_pair(comp_cfg) if is_seq2seq_decoder else None
  composite_enc_pair = (
    _find_composite_seq2seq_pair(comp_cfg)
    if resolved_component == "text_encoder" and _is_generic_seq2seq_config(comp_cfg)
    else None
  )
  layer_attr: str | None = None
  if composite_dec_pair is not None:
    traced_cfg = copy.deepcopy(comp_cfg)
    _, dec_sub_cfg, _, dec_attr_name = composite_dec_pair
    folded_dec_cfg, folding = plan_layer_folding(dec_sub_cfg, fold_layers=fold_layers)
    setattr(traced_cfg, dec_attr_name, folded_dec_cfg)
  elif composite_enc_pair is not None:
    traced_cfg = copy.deepcopy(comp_cfg)
    enc_sub_cfg, _, enc_attr_name, _ = composite_enc_pair
    folded_enc_cfg, folding = plan_layer_folding(enc_sub_cfg, fold_layers=fold_layers)
    setattr(traced_cfg, enc_attr_name, folded_enc_cfg)
  else:
    if is_seq2seq_decoder:
      layer_attr = _seq2seq_decoder_layer_attr(comp_cfg)
    elif is_seq2seq_encoder or (
      resolved_component == "text_encoder" and _is_generic_seq2seq_config(comp_cfg)
    ):
      layer_attr = _seq2seq_encoder_layer_attr(comp_cfg)

    traced_cfg, folding = plan_layer_folding(
      comp_cfg, fold_layers=fold_layers, layer_attr=layer_attr
    )
  if fold_layers and not folding.folded and _has_kv_sharing(comp_cfg):
    warnings.append(
      "Layer folding disabled automatically because config uses num_kv_shared_layers."
    )

  # Configure export-safe attention and MoE implementations.
  traced_cfg._attn_implementation = attn_implementation
  if _get_num_experts(traced_cfg):
    traced_cfg._experts_implementation = "batched_mm"
  traced_cfg.dtype = target_dtype

  # Some transformers v5 configs declare `head_dim = None` explicitly and then compute
  # `self.head_dim**-0.5` without checking `None` (e.g. hunyuan_v1_*, hunyuan_vl, ministral).
  if (
    "head_dim" in traced_cfg.__dict__
    and traced_cfg.__dict__["head_dim"] is None
    and not _is_readonly_property(traced_cfg, "head_dim")
    and _safe_cfg_int(traced_cfg, "kv_lora_rank") is None
  ):
    h_size = _safe_cfg_int(traced_cfg, "hidden_size")
    n_heads = _safe_cfg_int(traced_cfg, "num_attention_heads")
    if h_size is not None and n_heads is not None and n_heads > 0 and h_size % n_heads == 0:
      traced_cfg.head_dim = h_size // n_heads

  param_targets: nn.Module | Sequence[nn.Module | tuple[str, nn.Module]]
  dec_subs: list[nn.Module | tuple[str, nn.Module]] | None = None
  text_output: str | None = None
  with init_params_on_meta():
    if resolved_component in ("text", "action_expert"):
      # ESM sizes its contact head from the original depth. Build that head at
      # full width on meta, then keep only the representative encoder blocks.
      fold_esm = folding.folded and traced_cfg.model_type == "esm"
      if fold_esm:
        traced_cfg.num_hidden_layers = folding.original_num_layers
      auto_order = _text_auto_order(traced_cfg, mode, trust_remote_code, warnings)
      architectures = _iter_mapping_class_names(traced_cfg.architectures)
      if sentence_pooling is not None:
        if mode == "decode":
          raise ValueError("Sentence pooling does not support decode.")
        if sentence_pooling.width != _safe_cfg_int(comp_cfg, "hidden_size"):
          raise ValueError("Pooling word_embedding_dimension disagrees with hidden_size.")
        if auto_order[0] not in (AutoModel, AutoModelForCausalLM):
          raise ValueError("Sentence pooling conflicts with the declared task head.")
        auto_order = (AutoModel,)
      model_opt: nn.Module | None = None
      used_auto_cls: Any = None
      last_exc: ValueError | None = None
      for auto_cls in auto_order:
        try:
          model_opt = _call_from_config_with_attn_fallback(
            auto_cls, traced_cfg, trust_remote_code=trust_remote_code
          )
          used_auto_cls = auto_cls
          break
        except ValueError as exc:
          if "Unrecognized configuration class" not in str(exc):
            raise
          last_exc = exc
      if model_opt is None and sentence_pooling is None:
        # Some published mapping names are absent from the lazy AutoModel registry.
        # A declared task can only fall back to the exact mapped class.
        exact_name = architectures[0] if len(auto_order) == 1 and architectures else None
        model_opt = _instantiate_from_config_package(traced_cfg, role="text", exact_name=exact_name)
      if model_opt is None:
        assert last_exc is not None
        raise last_exc
      if used_auto_cls is AutoModel and traced_cfg.is_encoder_decoder:
        model_opt = _encoder_module(model_opt)
      model = model_opt
      if fold_esm:
        if not isinstance(model, PreTrainedModel):
          raise TypeError("ESM folding requires a Transformers model.")
        encoder = model.base_model.get_submodule("encoder")
        layers = encoder.get_submodule("layer")
        if not isinstance(layers, nn.ModuleList):
          raise TypeError("Expected an ESM encoder layer list.")
        encoder.layer = nn.ModuleList(layers[m.original_layer_indices[0]] for m in folding.mappings)
        model.config.num_hidden_layers = traced_cfg.num_hidden_layers = folding.traced_num_layers
      if (
        sentence_pooling is None
        and len(auto_order) == 1
        and type(model).__name__ not in architectures
      ):
        raise ValueError(
          f"Resolved {type(model).__name__} disagrees with {traced_cfg.architectures}."
        )
      text_output = "last_hidden_state" if used_auto_cls is AutoModel else "logits"
      if used_auto_cls is None and type(model).__name__.endswith("Model"):
        text_output = "last_hidden_state"
      param_targets = model
    elif resolved_component == "text_encoder":
      if _is_t5_family_config(traced_cfg):
        traced_cfg._attn_implementation = "eager"
        if isinstance(traced_cfg, UMT5Config):
          model = UMT5EncoderModel(traced_cfg).eval()
        elif isinstance(traced_cfg, MT5Config):
          model = MT5EncoderModel(traced_cfg).eval()
        elif isinstance(traced_cfg, LongT5Config):
          model = LongT5EncoderModel(traced_cfg).eval()
        elif isinstance(traced_cfg, T5Config):
          model = T5EncoderModel(traced_cfg).eval()
        else:
          raise TypeError(f"Unsupported T5 encoder config {type(traced_cfg).__name__}.")
      else:
        enc_model_opt: nn.Module | None = None
        enc_last_exc: ValueError | None = None
        for auto_cls in (AutoModel, AutoModelForSeq2SeqLM):
          try:
            enc_model_opt = _call_from_config_with_attn_fallback(
              auto_cls, traced_cfg, trust_remote_code=trust_remote_code
            )
            break
          except ValueError as exc:
            if "Unrecognized configuration class" not in str(exc):
              raise
            enc_last_exc = exc
        if enc_model_opt is None:
          enc_model_opt = _instantiate_from_config_package(traced_cfg, role="text")
        if enc_model_opt is None:
          assert enc_last_exc is not None
          raise enc_last_exc
        model = _encoder_module(enc_model_opt) if traced_cfg.is_encoder_decoder else enc_model_opt
      param_targets = model
      if _is_t5_family_config(traced_cfg) and _is_generic_seq2seq_config(root_cfg):
        # An untied wrapper also owns shared.weight outside the encoder stack.
        param_targets = [("encoder", model.get_submodule("encoder"))]
    elif is_seq2seq_decoder:
      if _is_t5_family_config(traced_cfg):
        traced_cfg._attn_implementation = "eager"
      prefer_speech = (
        is_audio_seq2seq_decoder
        or _is_standalone_audio_config(traced_cfg)
        or _find_audio_subconfig(traced_cfg) is not None
      )
      dec_auto_order = (
        (AutoModelForSpeechSeq2Seq, AutoModelForSeq2SeqLM, AutoModel)
        if prefer_speech
        else (AutoModelForSeq2SeqLM, AutoModelForSpeechSeq2Seq, AutoModel)
      )
      if (
        traced_cfg.model_type in _TRANSLATION_DECODERS or _is_t5_family_config(traced_cfg)
      ) and traced_cfg.architectures:
        from transformers.models.auto import modeling_auto as mappings

        mt = traced_cfg.model_type
        declared = set(_iter_mapping_class_names(traced_cfg.architectures))
        if declared == {mappings.MODEL_MAPPING_NAMES[mt]}:
          dec_auto_order = (AutoModel,)
        elif declared == {dict.get(mappings.MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES, mt)}:
          dec_auto_order = (AutoModelForSeq2SeqLM,)
        else:
          raise ValueError(f"Unsupported {mt} decoder architectures: {traced_cfg.architectures}")
      dec_model_opt: nn.Module | None = None
      dec_last_exc: ValueError | None = None
      for auto_cls in dec_auto_order:
        try:
          dec_model_opt = _call_from_config_with_attn_fallback(
            auto_cls, traced_cfg, trust_remote_code=trust_remote_code
          )
          break
        except ValueError as exc:
          if "Unrecognized configuration class" not in str(exc):
            raise
          dec_last_exc = exc
      if dec_model_opt is None:
        dec_model_opt = _instantiate_from_config_package(traced_cfg, role="text")
      if dec_model_opt is None:
        assert dec_last_exc is not None
        raise dec_last_exc
      model = dec_model_opt
      dec_subs = [_decoder_module(model)]
      for proj_attr in ("proj_out", "lm_head", "logits_dense"):
        proj = getattr(model, proj_attr, None)
        if isinstance(proj, nn.Module):
          dec_subs.append((proj_attr, proj))
          break
      param_targets = dec_subs
    elif resolved_component == "decoder":
      if isinstance(traced_cfg, MusicgenDecoderConfig):
        model = MusicgenForCausalLM(traced_cfg).eval()
      else:
        try:
          model = _call_from_config_with_attn_fallback(
            AutoModelForCausalLM, traced_cfg, trust_remote_code=trust_remote_code
          )
        except ValueError as exc:
          if "Unrecognized configuration class" not in str(exc):
            raise
          pkg_dec = _instantiate_from_config_package(traced_cfg, role="text")
          if pkg_dec is None:
            raise
          model = pkg_dec
      param_targets = model
    elif resolved_component in ("audio", "audio_encoder", "audio_decoder", "encoder"):
      model = _instantiate_audio_model(traced_cfg, trust_remote_code=trust_remote_code)
      speech_enc = getattr(model, "speech_encoder", None)
      if isinstance(speech_enc, nn.Module):
        model = speech_enc.eval()
        param_targets = model
      elif (is_seq2seq_encoder or traced_cfg.is_encoder_decoder) and hasattr(model, "get_encoder"):
        model = _encoder_module(model)
        param_targets = model
      elif _is_waveform_codec_config(traced_cfg):
        role: Literal["encode", "decode"] = (
          "decode" if resolved_component == "audio_decoder" else "encode"
        )
        param_targets = _codec_param_submodules(model, role=role)
      else:
        param_targets = model
    else:
      vis_model_opt: nn.Module | None = None
      vis_last_exc: ValueError | None = None
      for auto_cls in (AutoModel, AutoModelForImageClassification):
        try:
          vis_model_opt = _call_from_config_with_attn_fallback(
            auto_cls, traced_cfg, trust_remote_code=trust_remote_code
          )
          break
        except ValueError as exc:
          if "Unrecognized configuration class" not in str(exc):
            raise
          vis_last_exc = exc
      if vis_model_opt is None:
        vis_model_opt = _instantiate_from_config_package(traced_cfg, role="vision")
      if vis_model_opt is None:
        assert vis_last_exc is not None
        raise vis_last_exc
      model = vis_model_opt
      param_targets = model

  identity = _embedding_identity(model) if resolved_component in ("text", "decoder") else None
  _cast_floating_params_inplace(model, target_dtype)
  if traced_cfg.model_type in DENSE_ROTARY_FAMILIES | {"phi3"} and (
    kind := (traced_cfg.rope_parameters or {}).get("rope_type")
  ) in ("longrope", "dynamic"):
    rotary = model.get_submodule("model.rotary_emb" if hasattr(model, "model") else "rotary_emb")
    limit = traced_cfg.max_position_embeddings
    if kind == "longrope":
      limit = traced_cfg.rope_parameters["original_max_position_embeddings"]
      # The official selector initializes this tensor lazily on the first forward.
      if not hasattr(rotary, "long_inv_freq"):
        rotary.register_buffer("long_inv_freq", None, persistent=False)
    elif traced_cfg.model_type == "qwen3":
      offset, length = (cache_len, 1) if mode == "decode" else (0, seq_len)
      warnings.append(_specialize_qwen3_dynamic(rotary, offset, length))
    if mode == "decode" and cache_len >= limit:
      warnings.append(
        f"Direct {kind} decode beyond position limit {limit}. Previously cached keys may use "
        "a different frequency grid from a full prefix replay."
      )
  if traced_cfg.model_type == "phimoe" and traced_cfg.rope_parameters["rope_type"] == "longrope":
    offset, length = (cache_len, 1) if mode == "decode" else (0, seq_len)
    rotary = model.get_submodule("model.rotary_emb" if hasattr(model, "model") else "rotary_emb")
    warnings.append(_specialize_phimoe_longrope(rotary, offset, length))
  if resolved_component in ("audio", "audio_encoder", "audio_decoder", "encoder"):
    _freeze_static_conv_padding(model)
  quantization = extract_quantization_info(comp_cfg, root_cfg)
  (
    traced_count,
    traced_bytes,
    full_count,
    full_bytes,
    estimated_quant_bytes,
    param_breakdown,
  ) = compute_param_stats(param_targets, folding, quantization=quantization)
  buffers = compute_buffer_stats(param_targets, folding)
  move_buffers_to_meta(model)

  if composite_dec_pair is not None:
    metadata_cfg = composite_dec_pair[1]
  elif composite_enc_pair is not None:
    metadata_cfg = composite_enc_pair[0]
  else:
    metadata_cfg = comp_cfg
  metadata = build_model_metadata(
    model_id=model_id,
    original_config=metadata_cfg,
    component=resolved_component,
    resolved_dtype=target_dtype,
    root_config=root_cfg,
    quantization=quantization,
    is_decoder_subcomponent=is_seq2seq_decoder,
    raw_config=raw_config,
    dtype_override=dtype_override,
  )

  if metadata_cfg.model_type == "lfm2" and metadata_cfg.block_auto_adjust_ff_dim:
    widths = set()
    base = getattr(model, "base_model", model)
    for i in range(folding.traced_num_layers):
      ffn = base.get_submodule(f"layers.{i}.feed_forward")
      width, hidden = ffn.get_parameter("w1.weight").shape
      if (
        not width
        or hidden != metadata.hidden_size
        or ffn.get_parameter("w3.weight").shape != (width, hidden)
        or ffn.get_parameter("w2.weight").shape != (hidden, width)
      ):
        raise ValueError("Inconsistent LFM2 feed-forward projections")
      widths.add(width)
    if len(widths) != 1:
      raise ValueError("Expected one LFM2 feed-forward width")
    metadata.intermediate_size = widths.pop()
    metadata.config_sources["intermediate_size"] = "derived"
  metadata.resolved_class = type(model).__name__
  if identity is not None:
    metadata.config_sources["tie_word_embeddings"] = identity
  metadata.config_sha256 = config_sha256
  if config_sha256:
    metadata.config_sources["config_sha256"] = "declared" if raw_config is not None else "effective"
  if raw_digest:
    metadata.config_sources["raw_config_sha256"] = raw_digest
  metadata.source_revision = revision
  if resolved_component == "text":
    if sentence_pooling is not None:
      text_output = "sentence_embedding"
      metadata.config_sources["resolved_class"] = "declared:modules.json"
      metadata.config_sources["sentence_embedding"] = (
        f"1_Pooling/config.json:{sentence_pooling.mode}"
      )
    elif metadata.resolved_class in metadata.architectures:
      metadata.config_sources["resolved_class"] = "declared:architectures"
    else:
      metadata.config_sources["resolved_class"] = "inferred"

  if resolved_component == "audio_decoder":
    wrapper, example_inputs, in_names, out_names = _build_codec_decoder_wrapper_and_inputs(
      model,
      traced_cfg,
      batch_size=batch_size,
      target_dtype=target_dtype,
      preprocessor_config=preprocessor_config,
    )
    return PreparedModel(
      wrapper=wrapper,
      example_inputs=example_inputs,
      input_names=in_names,
      output_names=out_names,
      metadata=metadata,
      folding=folding,
      traced_param_count=traced_count,
      traced_param_bytes=traced_bytes,
      full_param_count=full_count,
      full_param_bytes=full_bytes,
      estimated_quantized_param_bytes=estimated_quant_bytes,
      warnings=warnings,
      root_config=root_cfg,
      param_breakdown=param_breakdown,
      buffers=buffers,
    )

  if resolved_component in ("audio", "audio_encoder", "encoder"):
    wrapper, example_inputs, in_names, out_names = _build_audio_wrapper_and_inputs(
      model,
      traced_cfg,
      batch_size=batch_size,
      target_dtype=target_dtype,
      preprocessor_config=preprocessor_config,
    )
    return PreparedModel(
      wrapper=wrapper,
      example_inputs=example_inputs,
      input_names=in_names,
      output_names=out_names,
      metadata=metadata,
      folding=folding,
      traced_param_count=traced_count,
      traced_param_bytes=traced_bytes,
      full_param_count=full_count,
      full_param_bytes=full_bytes,
      estimated_quantized_param_bytes=estimated_quant_bytes,
      warnings=warnings,
      root_config=root_cfg,
      param_breakdown=param_breakdown,
      buffers=buffers,
    )

  if resolved_component == "text_encoder":
    input_ids = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
    attention_mask = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
    return PreparedModel(
      wrapper=TextEncoderWrapper(model),
      example_inputs=(input_ids, attention_mask),
      input_names=["input_ids", "attention_mask"],
      output_names=["last_hidden_state"],
      metadata=metadata,
      folding=folding,
      traced_param_count=traced_count,
      traced_param_bytes=traced_bytes,
      full_param_count=full_count,
      full_param_bytes=full_bytes,
      estimated_quantized_param_bytes=estimated_quant_bytes,
      warnings=warnings,
      root_config=root_cfg,
      param_breakdown=param_breakdown,
      buffers=buffers,
    )

  if dec_subs is not None:
    parent_counts = None
    decoder_output = "logits"
    if isinstance(model, PreTrainedModel) and (
      traced_cfg.model_type in _TRANSLATION_DECODERS
      or _is_t5_family_config(traced_cfg)
      or type(model).__name__ == "WhisperForConditionalGeneration"
    ):
      parent_counts = _seq2seq_params(model, dec_subs, traced_count, full_count)
      if len(dec_subs) == 1:
        decoder_output = "last_hidden_state"
    if is_audio_seq2seq_decoder:
      max_src = _scalar_int(getattr(traced_cfg, "max_source_positions", 1500), 1500)
      nb_frames = _positive_int_from_dict(preprocessor_config, "nb_max_frames")
      enc_len = max(1, nb_frames // 2) if nb_frames is not None else max_src
    else:
      enc_len = seq_len
    if composite_dec_pair is not None:
      enc_sub_c, dec_sub_c, _, _ = composite_dec_pair
      d_model = (
        _safe_cfg_int(enc_sub_c, "d_model")
        or _safe_cfg_int(enc_sub_c, "hidden_size")
        or _safe_cfg_int(dec_sub_c, "d_model")
        or _safe_cfg_int(dec_sub_c, "hidden_size")
        or 512
      )
    else:
      enc_cfg_sub = getattr(traced_cfg, "encoder_config", None)
      enc_sub_dim = (
        (_safe_cfg_int(enc_cfg_sub, "d_model") or _safe_cfg_int(enc_cfg_sub, "hidden_size"))
        if isinstance(enc_cfg_sub, PretrainedConfig)
        else None
      )
      d_model = enc_sub_dim or _scalar_int(
        getattr(traced_cfg, "d_model", getattr(traced_cfg, "hidden_size", 512)), 512
      )
    t5 = _is_t5_family_config(traced_cfg)
    cached_step = mode == "decode"
    dec_ids = torch.empty(
      (batch_size, 1 if cached_step else seq_len), dtype=torch.long, device="meta"
    )
    enc_states = torch.empty((batch_size, enc_len, d_model), dtype=target_dtype, device="meta")
    inputs = [dec_ids, enc_states]
    names = ["decoder_input_ids", "encoder_hidden_states"]
    outputs = [decoder_output]
    if cached_step:
      heads = traced_cfg.num_heads if t5 else traced_cfg.decoder_attention_heads
      head_width = traced_cfg.d_kv if t5 else d_model // heads
      for i in range(folding.traced_num_layers):
        for state_name in ("key", "value", "cross_key", "cross_value"):
          length = enc_len if state_name.startswith("cross_") else cache_len
          inputs.append(
            torch.empty((batch_size, heads, length, head_width), dtype=target_dtype, device="meta")
          )
          names.append(f"past_{state_name}_{i}")
        outputs.extend([f"present_key_{i}", f"present_value_{i}"])
    return PreparedModel(
      wrapper=Seq2SeqDecodeWrapper(model) if cached_step else Seq2SeqDecoderWrapper(model),
      example_inputs=tuple(inputs),
      input_names=names,
      output_names=outputs,
      seq2seq_params=parent_counts,
      metadata=metadata,
      folding=folding,
      traced_param_count=traced_count,
      traced_param_bytes=traced_bytes,
      full_param_count=full_count,
      full_param_bytes=full_bytes,
      estimated_quantized_param_bytes=estimated_quant_bytes,
      warnings=warnings,
      root_config=root_cfg,
      param_breakdown=param_breakdown,
      buffers=buffers,
    )

  if resolved_component == "decoder":
    num_codebooks = _scalar_int(getattr(traced_cfg, "num_codebooks", 1), 1)
    hidden_size = _scalar_int(getattr(traced_cfg, "hidden_size", 1024), 1024)
    dec_ids = torch.empty((batch_size * num_codebooks, seq_len), dtype=torch.long, device="meta")
    enc_states = torch.empty((batch_size, seq_len, hidden_size), dtype=target_dtype, device="meta")
    return PreparedModel(
      wrapper=MusicgenDecoderWrapper(model),
      example_inputs=(dec_ids, enc_states),
      input_names=["input_ids", "encoder_hidden_states"],
      output_names=["logits"],
      metadata=metadata,
      folding=folding,
      traced_param_count=traced_count,
      traced_param_bytes=traced_bytes,
      full_param_count=full_count,
      full_param_bytes=full_bytes,
      estimated_quantized_param_bytes=estimated_quant_bytes,
      warnings=warnings,
      root_config=root_cfg,
      param_breakdown=param_breakdown,
      buffers=buffers,
    )

  if resolved_component == "vision":
    sig_params = inspect.signature(model.forward).parameters
    if "grid_thw" in sig_params or "image_grid_thw" in sig_params:
      cfg_merge = _scalar_int(
        getattr(
          traced_cfg,
          "spatial_merge_size",
          getattr(traced_cfg, "merge_size", 2),
        ),
        2,
      )
      patch_size = _scalar_int(getattr(traced_cfg, "patch_size", 14), 14)
      temporal_patch_size = _infer_navit_temporal_patch_size(model, traced_cfg)
      in_channels = _scalar_int(
        getattr(traced_cfg, "in_channels", getattr(traced_cfg, "num_channels", 3)),
        3,
      )
      grid_side = 16 if 16 % cfg_merge == 0 else cfg_merge * 8
      if "image_grid_thw" in sig_params and "grid_thw" not in sig_params:
        tok_side = max(1, grid_side // cfg_merge)
        img_grid_cpu = torch.tensor([[1, tok_side, tok_side]] * batch_size, dtype=torch.long)
        patch_grid_cpu = torch.tensor(
          [[1, tok_side * cfg_merge, tok_side * cfg_merge]] * batch_size,
          dtype=torch.long,
        )
        num_img_tokens = batch_size * tok_side * tok_side
        tok_pixels = patch_size * cfg_merge
        pixel_values = torch.empty(
          (num_img_tokens, tok_pixels, tok_pixels, in_channels),
          dtype=target_dtype,
          device="meta",
        )
        # Inkling2-style vision encoders prepend 1 CLS token per image to cu_seqlens.
        wrapper = NaViTVisionWrapper(
          model,
          traced_cfg,
          img_grid_cpu,
          grid_kwarg="image_grid_thw",
          patch_grid_thw_cpu=patch_grid_cpu,
        )
        per_img = tok_side * tok_side * cfg_merge * cfg_merge + 1
        wrapper._cu_seqlens = _StaticCuSeqlens([i * per_img for i in range(batch_size + 1)])
        return PreparedModel(
          wrapper=wrapper,
          example_inputs=(pixel_values,),
          input_names=["pixel_values"],
          output_names=["pooler_output"],
          metadata=metadata,
          folding=folding,
          traced_param_count=traced_count,
          traced_param_bytes=traced_bytes,
          full_param_count=full_count,
          full_param_bytes=full_bytes,
          estimated_quantized_param_bytes=estimated_quant_bytes,
          warnings=warnings,
          root_config=root_cfg,
          param_breakdown=param_breakdown,
          buffers=buffers,
        )

      grid_thw_cpu = torch.tensor([[1, grid_side, grid_side]] * batch_size, dtype=torch.long)
      num_patches = batch_size * grid_side * grid_side
      patch_dim = in_channels * temporal_patch_size * patch_size * patch_size
      hidden_states = torch.empty((num_patches, patch_dim), dtype=target_dtype, device="meta")
      wrapper = NaViTVisionWrapper(model, traced_cfg, grid_thw_cpu)
      return PreparedModel(
        wrapper=wrapper,
        example_inputs=(hidden_states,),
        input_names=["hidden_states"],
        output_names=["pooler_output"],
        metadata=metadata,
        folding=folding,
        traced_param_count=traced_count,
        traced_param_bytes=traced_bytes,
        full_param_count=full_count,
        full_param_bytes=full_bytes,
        estimated_quantized_param_bytes=estimated_quant_bytes,
        warnings=warnings,
        root_config=root_cfg,
        param_breakdown=param_breakdown,
        buffers=buffers,
      )

    if "pixel_attention_mask" in sig_params and "spatial_shapes" in sig_params:
      patch_size = _scalar_int(getattr(traced_cfg, "patch_size", 16), 16)
      channels = _scalar_int(
        getattr(traced_cfg, "num_channels", getattr(traced_cfg, "in_channels", 3)), 3
      )
      num_patches = _scalar_int(getattr(traced_cfg, "num_patches", 256), 256)
      grid_side = max(1, math.isqrt(num_patches))
      if grid_side * grid_side != num_patches:
        num_patches = grid_side * grid_side
      patch_dim = channels * patch_size * patch_size
      pixel_values = torch.empty(
        (batch_size, num_patches, patch_dim), dtype=target_dtype, device="meta"
      )
      pixel_attention_mask = torch.empty((batch_size, num_patches), dtype=torch.long, device="meta")
      return PreparedModel(
        wrapper=PatchifiedVisionWrapper(model, grid_side, grid_side),
        example_inputs=(pixel_values, pixel_attention_mask),
        input_names=["pixel_values", "pixel_attention_mask"],
        output_names=["last_hidden_state"],
        metadata=metadata,
        folding=folding,
        traced_param_count=traced_count,
        traced_param_bytes=traced_bytes,
        full_param_count=full_count,
        full_param_bytes=full_bytes,
        estimated_quantized_param_bytes=estimated_quant_bytes,
        warnings=warnings,
        root_config=root_cfg,
        param_breakdown=param_breakdown,
        buffers=buffers,
      )

    if "flattened_patches" in sig_params and "pixel_values" not in sig_params:
      patch_proj = getattr(getattr(model, "embeddings", model), "patch_projection", None)
      if isinstance(patch_proj, nn.Linear):
        patch_dim = int(patch_proj.in_features)
      else:
        patch_size = _scalar_int(getattr(traced_cfg, "patch_size", 16), 16)
        channels = _scalar_int(
          getattr(traced_cfg, "num_channels", getattr(traced_cfg, "in_channels", 3)), 3
        )
        patch_dim = _scalar_int(
          getattr(traced_cfg, "patch_embed_hidden_size", channels * patch_size * patch_size),
          channels * patch_size * patch_size,
        )
      max_patches = (
        _safe_cfg_int(traced_cfg, "seq_len") or _safe_cfg_int(traced_cfg, "max_patches") or 256
      )
      num_patches = max(1, min(max_patches, 256))
      flattened_patches = torch.empty(
        (batch_size, num_patches, patch_dim + 2), dtype=target_dtype, device="meta"
      )
      return PreparedModel(
        wrapper=VisionWrapper(model, input_kwarg="flattened_patches"),
        example_inputs=(flattened_patches,),
        input_names=["flattened_patches"],
        output_names=["last_hidden_state"],
        metadata=metadata,
        folding=folding,
        traced_param_count=traced_count,
        traced_param_bytes=traced_bytes,
        full_param_count=full_count,
        full_param_bytes=full_bytes,
        estimated_quantized_param_bytes=estimated_quant_bytes,
        warnings=warnings,
        root_config=root_cfg,
        param_breakdown=param_breakdown,
        buffers=buffers,
      )

    image_size = getattr(traced_cfg, "image_size", None)
    if isinstance(image_size, dict):
      h = _scalar_int(image_size.get("height"), 224)
      w = _scalar_int(image_size.get("width"), 224)
    elif isinstance(image_size, (list, tuple)) and len(image_size) >= 2:
      h, w = int(image_size[0]), int(image_size[1])
    elif isinstance(image_size, int) and image_size > 0:
      h = w = int(image_size)
    else:
      h = w = 224
    channels = _scalar_int(
      getattr(traced_cfg, "num_channels", getattr(traced_cfg, "in_channels", 3)), 3
    )
    patch_size = _scalar_int(getattr(traced_cfg, "patch_size", 16), 16)
    linear_patch = getattr(model, "patch_embedding", None)
    vis_extra_buffers: dict[str, torch.Tensor] = {}
    vis_input_kwarg = (
      "hidden_states"
      if ("hidden_states" in sig_params and "pixel_values" not in sig_params)
      else "pixel_values"
    )
    if isinstance(linear_patch, nn.Linear):
      pos_emb = getattr(model, "positional_embedding", None)
      num_patches = (
        int(pos_emb.shape[0])
        if isinstance(pos_emb, torch.Tensor) and pos_emb.ndim >= 2
        else max(1, (h // patch_size) * (w // patch_size))
      )
      pixel_values = torch.empty(
        (batch_size, num_patches, int(linear_patch.in_features)),
        dtype=target_dtype,
        device="meta",
      )
    elif "pixel_position_ids" in sig_params:
      pool_k = max(1, _scalar_int(getattr(traced_cfg, "pooling_kernel_size", 3), 3))
      grid_side = pool_k * 4
      num_patches = grid_side * grid_side
      pixel_values = torch.empty(
        (batch_size, num_patches, channels * patch_size * patch_size),
        dtype=target_dtype,
        device="meta",
      )
      ys = torch.arange(grid_side, dtype=torch.long).repeat_interleave(grid_side)
      xs = torch.arange(grid_side, dtype=torch.long).repeat(grid_side)
      coords = torch.stack((xs, ys), dim=-1).unsqueeze(0).expand(batch_size, -1, -1).contiguous()
      vis_extra_buffers["pixel_position_ids"] = coords
    else:
      pixel_values = torch.empty((batch_size, channels, h, w), dtype=target_dtype, device="meta")
    return PreparedModel(
      wrapper=VisionWrapper(
        model,
        input_kwarg=vis_input_kwarg,
        extra_buffers=vis_extra_buffers or None,
      ),
      example_inputs=(pixel_values,),
      input_names=[vis_input_kwarg],
      output_names=["last_hidden_state"],
      metadata=metadata,
      folding=folding,
      traced_param_count=traced_count,
      traced_param_bytes=traced_bytes,
      full_param_count=full_count,
      full_param_bytes=full_bytes,
      estimated_quantized_param_bytes=estimated_quant_bytes,
      warnings=warnings,
      root_config=root_cfg,
      param_breakdown=param_breakdown,
      buffers=buffers,
    )

  if text_output is None:
    raise ValueError(f"Missing text output for component {resolved_component!r}.")
  if mode == "decode":
    traced_layers = folding.traced_num_layers
    input_ids = torch.empty((batch_size, 1), dtype=torch.long, device="meta")
    if traced_cfg.model_type == "rwkv":
      width = traced_cfg.hidden_size
      if traced_cfg.attention_hidden_size != width:
        raise ValueError("RWKV state requires attention_hidden_size to equal hidden_size.")
      decoder = _RwkvDecodeWrapper(model, traced_layers, width, target_dtype)
      states = [
        torch.empty((batch_size, width), dtype=dtype, device="meta")
        for _ in range(traced_layers)
        for dtype in decoder.dtypes
      ]
      names = [f"recurrent_{i}_{j}" for i in range(traced_layers) for j in range(5)]
      inputs = (input_ids, *states)
      input_names = ["input_ids", *(f"past_{name}" for name in names)]
      output_names = [text_output, *(f"present_{name}" for name in names)]
    else:
      attention_mask = torch.empty((batch_size, cache_len + 1), dtype=torch.long, device="meta")
      position_ids = torch.empty((batch_size, 1), dtype=torch.long, device="meta")
      cache_slots, state_tensors, cache_in_names, cache_out_names = _build_decode_cache_plan(
        model,
        traced_cfg,
        traced_layers,
        batch_size,
        cache_len,
        target_dtype,
      )
      decoder = DecodeWrapper(model, traced_cfg, cache_slots, cache_len)
      inputs = (input_ids, attention_mask, position_ids, *state_tensors)
      input_names = ["input_ids", "attention_mask", "position_ids", *cache_in_names]
      output_names = [text_output, *cache_out_names]
    return PreparedModel(
      wrapper=decoder,
      example_inputs=inputs,
      input_names=input_names,
      output_names=output_names,
      metadata=metadata,
      folding=folding,
      traced_param_count=traced_count,
      traced_param_bytes=traced_bytes,
      full_param_count=full_count,
      full_param_bytes=full_bytes,
      estimated_quantized_param_bytes=estimated_quant_bytes,
      warnings=warnings,
      root_config=root_cfg,
      param_breakdown=param_breakdown,
      buffers=buffers,
    )

  input_ids = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
  attention_mask = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
  return PreparedModel(
    wrapper=PrefillWrapper(model, sentence_pooling),
    example_inputs=(input_ids, attention_mask),
    input_names=["input_ids", "attention_mask"],
    output_names=(
      ["prediction_logits", "seq_relationship_logits"]
      if metadata.resolved_class == "BertForPreTraining"
      else [text_output]
    ),
    metadata=metadata,
    folding=folding,
    traced_param_count=traced_count,
    traced_param_bytes=traced_bytes,
    full_param_count=full_count,
    full_param_bytes=full_bytes,
    estimated_quantized_param_bytes=estimated_quant_bytes,
    warnings=warnings,
    root_config=root_cfg,
    param_breakdown=param_breakdown,
    buffers=buffers,
  )
