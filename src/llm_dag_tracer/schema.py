"""Versioned Graph IR schema for Hugging Face LLM architecture DAGs.

Designed as a clean, language-agnostic JSON contract that can be consumed
directly from Python or deserialized in Rust (`serde`) via PyO3 FFI.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1

TensorRole = Literal["activation", "weight", "buffer", "constant"]
WeightKind = Literal["param", "buffer", "constant"]
NodeKind = Literal["input", "op", "output"]
Granularity = Literal["module", "aten"]
TraceMode = Literal["prefill", "decode"]
ExportStrategy = Literal["export_non_strict", "export_strict", "draft_export"]
RepoKind = Literal[
  "transformers",
  "peft_adapter",
  "diffusers",
  "lerobot",
  "gguf",
  "unknown",
]
CheckpointWeightStatus = Literal["matched", "fused_or_packed", "tied", "missing", "shape_mismatch"]
KvCacheKind = Literal["standard_kv", "mla_compressed", "linear_state", "hybrid"]

_SAFETENSORS_DTYPE_MAP: dict[str, str] = {
  "F64": "float64",
  "F32": "float32",
  "F16": "float16",
  "BF16": "bfloat16",
  "F8_E4M3": "float8_e4m3fn",
  "F8_E8M0": "float8_e8m0fnu",
  "F8_E5M2": "float8_e5m2",
  "F4": "fp4",
  "I64": "int64",
  "I32": "int32",
  "I16": "int16",
  "I8": "int8",
  "U64": "uint64",
  "U32": "uint32",
  "U16": "uint16",
  "U8": "uint8",
  "BOOL": "bool",
  "C64": "complex64",
}

_DTYPE_BYTES: dict[str, float] = {
  "float64": 8,
  "double": 8,
  "complex64": 8,
  "complex128": 16,
  "float32": 4,
  "float": 4,
  "int64": 8,
  "long": 8,
  "uint64": 8,
  "int32": 4,
  "int": 4,
  "uint32": 4,
  "float16": 2,
  "half": 2,
  "bfloat16": 2,
  "int16": 2,
  "short": 2,
  "uint16": 2,
  "int8": 1,
  "uint8": 1,
  "bool": 1,
  "float8_e4m3fn": 1,
  "float8_e8m0fnu": 1,
  "float8_e5m2": 1,
  "float8_e4m3fnuz": 1,
  "float8_e5m2fnuz": 1,
  "int4": 0.5,
  "uint4": 0.5,
}


def is_legacy_umt5(config: dict) -> bool:
  """Older UMT5 releases identify the built-in generation class but omit the family."""
  return (
    "model_type" not in config
    and config.get("architectures") == ["UMT5ForConditionalGeneration"]
    and config.get("is_encoder_decoder") is True
    and "auto_map" not in config
    and "configuration_files" not in config
  )


def read_json_unique(raw: bytes | str) -> Any:
  """Do not let a later member silently overwrite a config, tensor or revision."""

  def unique(items: list[tuple[str, Any]]) -> dict:
    result = dict(items)
    if len(result) != len(items):
      raise ValueError("duplicate JSON key")
    return result

  def invalid(token: str) -> None:
    raise ValueError(f"invalid JSON number {token}")

  def finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
      raise ValueError("invalid JSON number")
    return value

  return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid, parse_float=finite)


def declared_label_count(data: dict[str, Any], prefix: str = "") -> int | None:
  """Reconcile the original classification head declarations before key coercion."""
  count = None
  for key in ("num_labels", "_num_labels"):
    if key not in data:
      continue
    value = data[key]
    if type(value) is not int or value <= 0 or (count is not None and value != count):
      raise ValueError(f"Invalid or conflicting {prefix}{key}")
    count = value

  labels = None
  for key in ("id2label", "label2id"):
    mapping = data.get(key)
    if mapping is None:
      continue
    if not isinstance(mapping, dict) or not mapping or count not in (None, len(mapping)):
      raise ValueError(f"Invalid {prefix}{key} or conflicting num_labels")
    count = len(mapping)
    # Stringifying indices permits integer keys from Python and canonical JSON
    # keys. A collision (1 and "1") or a noncanonical "01" loses a required ID.
    by_id = (
      {str(i): name for i, name in mapping.items()}
      if key == "id2label"
      else {str(i): name for name, i in mapping.items()}
    )
    if any(not isinstance(by_id.get(str(i)), str) for i in range(count)):
      raise ValueError(f"Invalid {prefix}{key} indices or labels")
    if labels is not None and labels != by_id:
      raise ValueError(f"{prefix}label2id does not invert id2label")
    labels = by_id
  # PreTrainedConfig builds the head from num_labels or id2label. With
  # only the auxiliary fields it can silently use its two-label default.
  return count if "num_labels" in data or data.get("id2label") is not None else None


# These text implementations accept arbitrary config extras but never consume RoPE settings.
NON_ROTARY_TEXT_FAMILIES = frozenset(
  {
    "bart",
    "bert",
    "bloom",
    "distilbert",
    "electra",
    "gpt2",
    "gpt_neo",
    "opt",
    "roberta",
    "t5",
    "xlm-roberta",
  }
)


def granite_routing_disabled(family: str | None, data: dict[str, Any]) -> bool:
  """Granite Micro explicitly disables both the routed bank and top-k selection."""
  return family == "granitemoehybrid" and all(
    type(data.get(key)) is int and data[key] == 0
    for key in ("num_local_experts", "num_experts_per_tok")
  )


def phimoe_longrope_limit(config) -> int:
  """Generation reads the root limit while the frequency selector reads the nested one."""
  key = "original_max_position_embeddings"
  generation = getattr(config, key, None)
  params = config.rope_parameters
  rotary = params.get(key) if isinstance(params, dict) else None
  if (
    type(generation) is not int
    or type(rotary) is not int
    or generation != rotary
    or not 0 < rotary <= config.max_position_embeddings
  ):
    raise ValueError(f"Invalid Phi MoE {key} for generation and LongRoPE")
  return rotary


ROTARY_ARRAYS = ("long_factor", "short_factor", "mrope_section")
ROTARY_NUMBERS = (
  "rope_theta",
  "factor",
  "partial_rotary_factor",
  "original_max_position_embeddings",
  "low_freq_factor",
  "high_freq_factor",
  "beta_fast",
  "beta_slow",
  "attention_factor",
  "mscale",
  "mscale_all_dim",
  "short_mscale",
  "long_mscale",
)


def check_smollm3_schedule(data: dict, cls: type, prefix: str) -> None:
  """An explicit mask list can bypass the constructor's per-layer flag lookup."""
  flags = data.get("no_rope_layers")
  depth = data.get("num_hidden_layers", cls.num_hidden_layers)
  if flags is None:
    interval = data.get("no_rope_layer_interval", cls.no_rope_layer_interval)
    if type(interval) is not int or interval <= 0:
      raise ValueError(f"Invalid {prefix}no_rope_layer_interval={interval!r}.")
  elif (
    not isinstance(flags, list)
    or len(flags) != depth
    or any(type(flag) is not int or flag not in (0, 1) for flag in flags)
  ):
    raise ValueError(f"Invalid {prefix}no_rope_layers for {depth} layers.")
  kinds = data.get("layer_types")
  if (
    isinstance(kinds, list)
    and "sliding_attention" in kinds
    and data.get("use_sliding_window", cls.use_sliding_window) is not True
  ):
    raise ValueError(f"Sliding attention conflicts with {prefix}use_sliding_window")


def check_recurrent_gemma_groups(data: dict, cls: type, prefix: str = "") -> None:
  """Only executed blocks need divisible gate or attention groups."""
  from huggingface_hub.errors import StrictDataclassError

  depth = data.get("num_hidden_layers", cls.num_hidden_layers)
  heads = data.get("num_attention_heads", cls.num_attention_heads)
  if type(depth) is not int or not 0 < depth <= 100_000:
    raise ValueError(f"Invalid {prefix}num_hidden_layers")
  if type(heads) is not int or heads < 1:
    raise ValueError(f"Invalid {prefix}num_attention_heads")
  # The official schedule can truncate a long stack even with a valid pattern.
  pattern = data.get("block_types", cls.block_types)
  try:
    active = cls(num_hidden_layers=depth, block_types=pattern).layer_types
  except (StrictDataclassError, ValueError) as exc:
    raise ValueError(f"Invalid {prefix}block_types for {depth} layers") from exc
  if len(active) != depth:
    raise ValueError(f"Incomplete {prefix}block_types for {depth} layers")
  if "linear_attention" in active:
    width = data.get("lru_width")
    if width is None:
      width = data.get("hidden_size", cls.hidden_size)
    if type(width) is not int or width < 1 or width % heads:
      raise ValueError(f"{prefix}lru_width={width!r} must be a multiple of num_attention_heads")
  if "sliding_attention" in active:
    kv = data.get("num_key_value_heads")
    if kv is not None and (type(kv) is not int or kv < 1 or heads % kv):
      raise ValueError(f"{prefix}num_key_value_heads={kv!r} must divide num_attention_heads")


def check_falcon_layout(data: dict, prefix: str = "") -> None:
  for key in ("new_decoder_architecture", "parallel_attn", "alibi"):
    if data.get(key) is not None and type(data[key]) is not bool:
      raise ValueError(f"Invalid {prefix}{key}={data[key]!r}")
  modern = data.get("new_decoder_architecture", False)
  parallel = data.get("parallel_attn", True)
  norms = data.get("num_ln_in_parallel_attn")
  # The constructor chooses norms by parallel_attn, but forward looks them
  # up by architecture. Only the modern decoder defaults to two norms.
  if modern and not parallel:
    raise ValueError(f"{prefix}parallel_attn must be true for new_decoder_architecture")
  if norms is not None and (
    type(norms) is not int
    or (modern and norms not in (1, 2))
    or (not modern and parallel and norms == 2)
  ):
    raise ValueError(f"Invalid {prefix}num_ln_in_parallel_attn={norms!r} for Falcon layout")


def check_zamba_schedule(data: dict, cls: type, prefix: str) -> None:
  # Transformers applies the layer_types alias only after computing the default list.
  if data.get("layers_block_type") is not None:
    return
  period = data.get("attn_layer_period", cls.attn_layer_period)
  offset = data.get("attn_layer_offset", cls.attn_layer_offset)
  if type(period) is not int or period <= 0:
    raise ValueError(f"Invalid {prefix}attn_layer_period={period!r}")
  if data.get("layer_types") is not None:
    return
  if type(offset) is not int or not 0 <= offset < period:
    raise ValueError(f"Invalid {prefix}attn_layer_offset={offset!r} for period {period}")


def check_granite_position(value: Any, prefix: str = "") -> None:
  # Only "rope" enables rotation. Official Hybrid releases also explicitly use "nope".
  if value is not None and (not isinstance(value, str) or value not in ("rope", "nope")):
    raise ValueError(f"Invalid {prefix}position_embedding_type={value!r}")


def check_qkv_clip(family: str | None, value: Any, prefix: str = "") -> None:
  if family not in ("olmo", "olmoe") or value is None:
    return
  # A negative limit reverses clamp(-limit, limit) and collapses all activations.
  if type(value) is not float or not math.isfinite(value) or value < 0:
    raise ValueError(f"Invalid {prefix}clip_qkv={value!r}")


def check_generation_count(family: str | None, value: Any, prefix: str = "") -> None:
  if family not in ("bamba", "nemotron_h", "zamba") or (family == "bamba" and value is None):
    return
  # Zero keeps all positions. Negative counts silently drop the start of the sequence.
  if type(value) is not int or value < 0:
    raise ValueError(f"Invalid {prefix}num_logits_to_keep={value!r}")


# Raw names in provenance order. Only V3.2 consumes num_experts during construction.
DEEPSEEK_EXPERT_KEYS = {
  "deepseek_v3": ("n_routed_experts", "num_local_experts"),
  "deepseek_v32": ("n_routed_experts", "num_local_experts", "num_experts"),
}


def check_expert_groups(
  experts: int | None,
  groups: int,
  selected: int | None,
  top_k: int | None,
  *,
  minimum: int = 2,
  prefix: str = "",
) -> None:
  """Check only the inequalities supported by the available positive dimensions."""
  if experts is not None and (experts % groups or experts // groups < minimum):
    raise ValueError(
      f"{prefix}n_group={groups} must split {experts} experts evenly with at least {minimum} each."
    )
  if selected is None:
    return
  if selected > groups:
    raise ValueError(f"{prefix}topk_group={selected} exceeds n_group={groups}.")
  if experts is not None and top_k is not None and top_k > selected * (experts // groups):
    raise ValueError(f"{prefix}num_experts_per_tok exceeds the selected groups' capacity.")


def _check_deepseek_groups(data: dict, family: str, prefix: str) -> None:
  kinds = data.get("mlp_layer_types") if family == "deepseek_v32" else None
  depth, dense = data.get("num_hidden_layers"), data.get("first_k_dense_replace")
  if kinds is not None:
    if not isinstance(kinds, list) or "sparse" not in kinds:
      return
  elif type(depth) is not int or type(dense) is not int or dense >= depth:
    return
  for key in ("n_group", "topk_group", "num_experts_per_tok"):
    if key in data and (type(data[key]) is not int or data[key] <= 0):
      raise ValueError(f"Invalid {prefix}{key}")
  if "n_group" not in data:
    return
  # A conflicting alias has its own diagnostic. It cannot supply a bank size.
  counts = [data[k] for k in DEEPSEEK_EXPERT_KEYS[family] if data.get(k) is not None]
  experts = counts[0] if counts and all(type(n) is int and n == counts[0] for n in counts) else None
  check_expert_groups(
    experts, data["n_group"], data.get("topk_group"), data.get("num_experts_per_tok"), prefix=prefix
  )


def check_config_scalars(data: dict[str, Any], prefix: str = "") -> None:
  """Check literal declarations before a framework can coerce or discard them."""

  def number(v: Any) -> bool:
    return type(v) is int or (type(v) is float and math.isfinite(v))

  def rotary(settings: dict, path: str) -> None:
    for key, value in settings.items():
      if value is None:
        continue
      if key in ("full_attention", "sliding_attention", "global", "local"):
        if isinstance(value, dict):
          rotary(value, f"{path}{key}.")
          continue
      elif key == "mrope_interleaved":
        if type(value) is bool:
          continue
      elif key in ROTARY_ARRAYS:
        if isinstance(value, (list, tuple)) and all(number(x) for x in value):
          continue
      elif key in ROTARY_NUMBERS:
        if number(value) and (key != "rope_theta" or value > 0):
          continue
      else:
        continue
      raise ValueError(f"Invalid {path}{key}")

  family = data.get("model_type")
  if isinstance(family, str) and family in DEEPSEEK_EXPERT_KEYS:
    # The live attribute alias can erase an otherwise valid routed count.
    for key in ("n_routed_experts", "num_local_experts"):
      if key in data and data[key] is None:
        raise ValueError(f"Invalid {prefix}{key}=None")
    _check_deepseek_groups(data, family, prefix)
  if family == "falcon":
    check_falcon_layout(data, prefix)
  if family == "recurrent_gemma":
    # The official schedule maps every unrecognized label to attention.
    if "block_types" in data:
      pattern = data["block_types"]
      if (
        not isinstance(pattern, (list, tuple))
        or not pattern
        or any(kind not in ("recurrent", "attention") for kind in pattern)
      ):
        raise ValueError(f"Invalid {prefix}block_types")
    for key in ("conv1d_width", "lru_width", "attention_window_size", "sliding_window"):
      if key not in data or (key == "lru_width" and data[key] is None):
        continue
      if type(data[key]) is not int or data[key] < 1:
        raise ValueError(f"Invalid {prefix}{key}")
    if (
      "sliding_window" in data
      and data.get("attention_window_size", data["sliding_window"]) != data["sliding_window"]
    ):
      raise ValueError(f"Conflicting {prefix}sliding_window and attention_window_size")
  if "clip_qkv" in data:
    check_qkv_clip(family, data["clip_qkv"], prefix)
  if "num_logits_to_keep" in data:
    check_generation_count(family, data["num_logits_to_keep"], prefix)
  if family == "granitemoehybrid":
    check_granite_position(data.get("position_embedding_type"), prefix)
  if family in (
    "olmoe",
    "mixtral",
    "qwen2_moe",
    "qwen3_moe",
    "qwen3_next",
    "granitemoe",
    "granitemoehybrid",
  ):
    flag = data.get("output_router_logits", False)
    nullable = family in ("granitemoe", "granitemoehybrid") and flag is None
    if not nullable and type(flag) is not bool:
      raise ValueError(f"Invalid {prefix}output_router_logits")
  if (
    family in ("qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "smollm3")
    and type(data.get("use_sliding_window", False)) is not bool
  ):
    raise ValueError(f"Invalid {prefix}use_sliding_window")
  if family == "rwkv":
    # A null alias can overwrite the native limit during deserialization.
    for key in ("context_length", "max_position_embeddings"):
      if key in data and (type(data[key]) is not int or data[key] <= 0):
        raise ValueError(f"Invalid {prefix}{key}")
  if family == "phimoe":
    # PhimoeConfig copies the nested limit over the root during validation.
    limit = "original_max_position_embeddings"
    if limit in data and (type(data[limit]) is not int or data[limit] <= 0):
      raise ValueError(f"Invalid {prefix}{limit}")
    for key in ("rope_parameters", "rope_scaling"):
      rope = data.get(key)
      if not isinstance(rope, dict) or limit not in rope:
        continue
      if type(rope[limit]) is not int or rope[limit] <= 0:
        raise ValueError(f"Invalid {prefix}{key}.{limit}")
      if limit in data and rope[limit] != data[limit]:
        raise ValueError(f"Conflicting {prefix}{limit} and {prefix}{key}.{limit}")
  if family == "bamba" or (family == "lfm2" and data.get("layer_types") is None):
    key = "attn_layer_indices" if family == "bamba" else "full_attn_idxs"
    indices = data.get(key)
    depth = data.get("num_hidden_layers")
    if indices is not None and (
      not isinstance(indices, list)
      or any(type(i) is not int or i < 0 or (type(depth) is int and i >= depth) for i in indices)
      or len(set(indices)) != len(indices)
    ):
      raise ValueError(f"Invalid {prefix}{key}")
  if family == "qwen3_next" and data.get("layer_types") is None:
    interval = data.get("full_attention_interval", 4)
    if type(interval) is not int or interval <= 0:
      raise ValueError(f"Invalid {prefix}full_attention_interval")
  if (
    family == "nemotron_h"
    and data.get("layer_types") is None
    and data.get("layers_block_type") is None
    and "hybrid_override_pattern" in data
  ):
    pattern = data["hybrid_override_pattern"]
    if not isinstance(pattern, str) or not pattern or set(pattern) - set("ME*-"):
      raise ValueError(f"Invalid {prefix}hybrid_override_pattern")

  if family == "lfm2":
    for key in ("block_ff_dim", "intermediate_size", "block_multiple_of"):
      if key in data and (type(data[key]) is not int or data[key] <= 0):
        raise ValueError(f"Invalid {prefix}{key}")
    if type(data.get("block_auto_adjust_ff_dim", True)) is not bool:
      raise ValueError(f"Invalid {prefix}block_auto_adjust_ff_dim")
    multiplier = data.get("block_ffn_dim_multiplier", 1)
    if not number(multiplier) or multiplier <= 0:
      raise ValueError(f"Invalid {prefix}block_ffn_dim_multiplier")

  eps_keys = ("rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_eps")
  if data.get("model_type") == "starcoder2":
    eps_keys = ("norm_epsilon",)
  elif data.get("model_type") == "nemotron_h":
    eps_keys = ("layer_norm_epsilon",)
  for key in (*eps_keys, "rope_theta"):
    value = data.get(key)
    if value is not None and (not number(value) or value <= 0):
      raise ValueError(f"Invalid {prefix}{key}: expected a positive finite number")
  if data.get("tie_word_embeddings") is not None and type(data["tie_word_embeddings"]) is not bool:
    raise ValueError(f"Invalid {prefix}tie_word_embeddings")
  if family in ("lfm2", "lfm2_moe") and "tie_embedding" in data:
    tied = data["tie_embedding"]
    if type(tied) is not bool:
      raise ValueError(f"Invalid {prefix}tie_embedding")
    if "tie_word_embeddings" in data and data["tie_word_embeddings"] is not tied:
      raise ValueError(f"Conflicting {prefix}tie_embedding and {prefix}tie_word_embeddings")
  for key in ("rope_parameters", "rope_scaling"):
    if data.get(key) is not None:
      if not isinstance(data[key], dict):
        raise ValueError(f"Invalid {prefix}{key}")
      rotary(data[key], f"{prefix}{key}.")


def normalize_dtype(dtype: Any) -> str:
  """Normalizes a torch.dtype or string into a compact dtype label."""
  return str(dtype).removeprefix("torch.")


def normalize_safetensors_dtype(dtype: str) -> str:
  """Normalizes a safetensors header dtype code (e.g. 'F8_E4M3', 'BF16') to GraphIR form."""
  upper = str(dtype).upper()
  return _SAFETENSORS_DTYPE_MAP.get(upper, normalize_dtype(dtype).lower())


def tensor_numel(shape: list[int]) -> int:
  """Returns exact element count for static shapes, or 0 if dynamic/empty."""
  if not shape:
    return 1
  total = 1
  for dim in shape:
    if dim < 0:
      return 0
    total *= dim
  return total


def tensor_bytes(shape: list[int], dtype: str) -> int:
  """Computes byte storage size for a tensor shape and dtype."""
  numel = tensor_numel(shape)
  itemsize = _DTYPE_BYTES.get(normalize_dtype(dtype), 4)
  return int(numel * itemsize)


_FOLDABLE_LAYER_TOKENS: frozenset[str] = frozenset(
  {
    "layers",
    "layer",
    "h",
    "blocks",
    "block",
    "decoder_layers",
    "transformer_blocks",
    "single_transformer_blocks",
    "attentions",
    "ffns",
    "layer_norm1",
    "layer_norm2",
  }
)

_NON_FOLDED_PARENT_MARKERS: tuple[str, ...] = (
  "seanet",
  "quantizer",
  "feature_extractor",
  "conv_layers",
  "subsampling",
  "adapter",
)


def find_folded_layer_segment(fqn: str) -> tuple[str, int, str, int] | None:
  """Returns (prefix_incl_dot, layer_idx, token, segment_end) for a folded Transformer layer.

  Skips non-folded CNN/RVQ containers (e.g. Mimi `encoder_seanet.layers.0`,
  `quantizer.*.layers.0`) and residual `block.<idx>` nested under `layers.<idx>`.
  """
  parts = fqn.split(".")
  saw_layers = False
  pos = 0
  for i in range(len(parts) - 1):
    token = parts[i]
    nxt = parts[i + 1]
    parent = parts[i - 1].lower() if i > 0 else ""
    if token in _FOLDABLE_LAYER_TOKENS and nxt.isdigit():
      if token in ("block", "layer") and saw_layers:
        pos += len(token) + 1
        continue
      if any(marker in parent for marker in _NON_FOLDED_PARENT_MARKERS):
        if token == "layers":
          saw_layers = True
        pos += len(token) + 1
        continue
      prefix_end = pos + len(token) + 1
      seg_end = prefix_end + len(nxt)
      return fqn[:prefix_end], int(nxt), token, seg_end
    pos += len(token) + 1
  return None


def match_folded_layer_namespace(namespace: str) -> tuple[int, str, str] | None:
  """Returns (layer_idx, group_namespace, token) for a slash-separated namespace."""
  if not namespace:
    return None
  parts = namespace.split("/")
  saw_layers = False
  for pos, seg in enumerate(parts):
    if "." not in seg:
      continue
    token, suffix = seg.rsplit(".", 1)
    if token not in _FOLDABLE_LAYER_TOKENS or not suffix.isdigit():
      continue
    if token in ("block", "layer") and saw_layers:
      continue
    parent = parts[pos - 1].lower() if pos > 0 else ""
    if any(marker in parent for marker in _NON_FOLDED_PARENT_MARKERS):
      if token == "layers":
        saw_layers = True
      continue
    return int(suffix), "/".join(parts[: pos + 1]), token
  return None


def _mapping_token_prefix(archetype: str) -> str | None:
  """Extracts an explicit layer-container token prefix (e.g. 'single_transformer_blocks|...')."""
  if "|" not in archetype:
    return None
  head = archetype.split("|", 1)[0]
  tok = head.rsplit("/", 1)[-1]
  return tok if tok in _FOLDABLE_LAYER_TOKENS else None


def _mapping_path_and_token(archetype: str) -> tuple[str | None, str | None]:
  """Extracts optional `(parent_hint, token)` from `'parent/token|...'` or `'token|...'`."""
  if "|" not in archetype:
    return None, None
  head = archetype.split("|", 1)[0]
  if "/" in head:
    parent_hint, tok = head.rsplit("/", 1)
    if tok in _FOLDABLE_LAYER_TOKENS:
      return parent_hint, tok
    return None, None
  if head in _FOLDABLE_LAYER_TOKENS:
    return None, head
  return None, None


def lookup_folded_repeat(
  folding: LayerFoldingInfo,
  token: str,
  layer_idx: int,
  namespace: str = "",
) -> int:
  """Resolves exact repeat_count for (token, layer_idx), supporting multi-stack models."""
  if not folding.folded:
    return 1
  if namespace:
    for m in folding.mappings:
      parent_hint, prefix_tok = _mapping_path_and_token(m.archetype)
      if (
        parent_hint is not None
        and prefix_tok == token
        and m.traced_layer_idx == layer_idx
        and parent_hint in namespace
      ):
        return m.repeat_count
  for m in folding.mappings:
    parent_hint, prefix_tok = _mapping_path_and_token(m.archetype)
    if (
      parent_hint is None
      and prefix_tok is not None
      and prefix_tok == token
      and m.traced_layer_idx == layer_idx
    ):
      return m.repeat_count
  for m in folding.mappings:
    if _mapping_token_prefix(m.archetype) is None and m.traced_layer_idx == layer_idx:
      return m.repeat_count
  return 1


def lookup_folded_origins(
  folding: LayerFoldingInfo,
  token: str,
  layer_idx: int,
  namespace: str = "",
) -> list[int]:
  """Maps a traced (token, layer_idx) to its original checkpoint indices."""
  if not folding.folded:
    return [layer_idx]
  if namespace:
    for m in folding.mappings:
      parent_hint, prefix_tok = _mapping_path_and_token(m.archetype)
      if (
        parent_hint is not None
        and prefix_tok == token
        and m.traced_layer_idx == layer_idx
        and parent_hint in namespace
        and m.original_layer_indices
      ):
        return m.original_layer_indices
  for m in folding.mappings:
    parent_hint, prefix_tok = _mapping_path_and_token(m.archetype)
    if (
      parent_hint is None
      and prefix_tok is not None
      and prefix_tok == token
      and m.traced_layer_idx == layer_idx
      and m.original_layer_indices
    ):
      return m.original_layer_indices
  for m in folding.mappings:
    if (
      _mapping_token_prefix(m.archetype) is None
      and m.traced_layer_idx == layer_idx
      and m.original_layer_indices
    ):
      return m.original_layer_indices
  return [layer_idx]


def lookup_folded_origin(
  folding: LayerFoldingInfo, token: str, layer_idx: int, namespace: str = ""
) -> int:
  return lookup_folded_origins(folding, token, layer_idx, namespace)[0]


class TensorSpec(BaseModel):
  """Exact tensor specification for an operator input/output or graph boundary."""

  name: str
  shape: list[int]
  dtype: str
  role: TensorRole = "activation"
  weight_id: str | None = None
  source_node_id: str | None = None
  source_output_index: int | None = None


class WeightSpec(BaseModel):
  """Parameter, buffer, or constant tensor referenced by the traced graph."""

  id: str
  fqn: str
  kind: WeightKind
  shape: list[int]
  dtype: str
  numel: int
  bytes: int
  checkpoint_dtype: str | None = None
  checkpoint_shape: list[int] | None = None
  checkpoint_bytes: int | None = None
  checkpoint_status: CheckpointWeightStatus | None = None
  tied_aliases: list[str] = Field(default_factory=list)


class OpNode(BaseModel):
  """Single node in the DAG (graph input, operator/collapsed leaf module, or output)."""

  id: str
  kind: NodeKind
  op: str
  label: str
  namespace: str = ""
  module_class: str | None = None
  fx_name: str = ""
  source_file: str = ""
  source_line: int = 0
  inputs: list[TensorSpec] = Field(default_factory=list)
  outputs: list[TensorSpec] = Field(default_factory=list)
  attrs: dict[str, str] = Field(default_factory=dict)
  flops: int = 0
  activation_bytes: int = 0
  repeat_count: int | None = None


class Edge(BaseModel):
  """Directed dataflow edge connecting a producer output port to a consumer input port."""

  src_node: str
  src_port: int
  dst_node: str
  dst_port: int
  shape: list[int]
  dtype: str
  name: str = ""


class LayerGroupMapping(BaseModel):
  """Maps a single traced representative layer back to all matching layers in the full model."""

  traced_layer_idx: int
  archetype: str
  original_layer_indices: list[int]
  repeat_count: int


class LayerFoldingInfo(BaseModel):
  """Describes whether repeated Transformer layers were folded during tracing."""

  folded: bool
  original_num_layers: int
  traced_num_layers: int
  mappings: list[LayerGroupMapping] = Field(default_factory=list)


class QuantizationInfo(BaseModel):
  """Structured summary of Hugging Face quantization_config (FP8/AWQ/GPTQ/BnB/etc.)."""

  quant_method: str
  bits: int | None = None
  fmt: str | None = None
  activation_scheme: str | None = None
  group_size: int | None = None
  weight_block_size: list[int] | None = None
  modules_to_not_convert: list[str] = Field(default_factory=list)
  raw: dict[str, Any] = Field(default_factory=dict)


class ModelMetadata(BaseModel):
  """Architecture summary extracted from Hugging Face config.json."""

  model_id: str
  model_type: str
  architectures: list[str] = Field(default_factory=list)
  component: str = "text"
  dtype: str = "bfloat16"
  vocab_size: int | None = None
  hidden_size: int | None = None
  num_hidden_layers: int | None = None
  num_attention_heads: int | None = None
  num_key_value_heads: int | None = None
  head_dim: int | None = None
  intermediate_size: int | None = None
  num_experts: int | None = None
  num_experts_per_tok: int | None = None
  max_position_embeddings: int | None = None
  rope_theta: float | None = None
  rope_scaling: dict[str, Any] | None = None
  resolved_class: str | None = None
  config_sha256: str | None = None
  source_revision: str | None = None
  activation: str | None = None
  norm_eps: float | None = None
  config_sources: dict[str, str] = Field(default_factory=dict)
  layer_types: list[str] = Field(default_factory=list)
  quantization: QuantizationInfo | None = None


class TraceConfig(BaseModel):
  """Exact tracing parameters and strategy used to capture the DAG."""

  mode: TraceMode = "prefill"
  granularity: Granularity = "module"
  batch_size: int = 1
  seq_len: int = 16
  cache_len: int = 0
  fold_layers: bool = True
  export_strategy: ExportStrategy = "export_non_strict"
  tracer_version: str | None = None
  torch_version: str | None = None
  transformers_version: str | None = None
  warnings: list[str] = Field(default_factory=list)


class SafetensorsDtypeStat(BaseModel):
  """Exact tensor, element, and byte totals grouped by safetensors storage dtype."""

  dtype: str
  tensor_count: int
  param_count: int
  bytes: int


class ExtraLayerStat(BaseModel):
  """Per-extra-layer tensor, parameter, byte, and dtype totals for non-auxiliary weights.

  Excludes quantization auxiliary tensors (e.g. `weight_scale_inv`) to match `extra_key_prefixes`.
  `non_aux_param_count`, `bytes`, and `dtype_breakdown` aggregate parsed safetensors headers.
  """

  layer_index: int
  prefix: str
  tensor_count: int
  non_aux_param_count: int = 0
  bytes: int = 0
  dtype_breakdown: list[SafetensorsDtypeStat] = Field(default_factory=list)


class WeightCoverage(BaseModel):
  """Original parameter names after expansion. Only verified_params deduplicates aliases."""

  expected: int = 0
  verified: int = 0
  verified_params: int = 0
  index_only: int = 0
  unverified_layout: int = 0
  missing: list[str] = Field(default_factory=list)
  shape_mismatches: list[str] = Field(default_factory=list)


class SafetensorsAudit(BaseModel):
  """Zero-weight safetensors header audit cross-checked against traced GraphIR weights."""

  sharded: bool
  num_shards: int
  parsed_shards: int
  all_shards_parsed: bool
  total_tensors: int
  total_params: int
  total_bytes: int
  index_total_size: int | None = None
  index_size_mismatch_ratio: float | None = None
  dtype_breakdown: list[SafetensorsDtypeStat] = Field(default_factory=list)
  matched_traced_weights: int = 0
  fused_or_packed_traced_weights: int = 0
  tied_traced_weights: int = 0
  missing_traced_weights: list[str] = Field(default_factory=list)
  coverage: WeightCoverage | None = None
  header_sha256: str | None = None
  quant_aux_tensor_count: int = 0
  quant_aux_elements: int | None = None
  quant_aux_bytes: int | None = None
  extra_layer_indices: list[int] = Field(default_factory=list)
  extra_layer_stats: list[ExtraLayerStat] = Field(default_factory=list)
  extra_key_prefixes: dict[str, int] = Field(default_factory=dict)
  sample_extra_keys: list[str] = Field(default_factory=list)
  checkpoint_prefix: str = ""
  lm_head_tied: bool | None = None
  format_metadata: dict[str, str] = Field(default_factory=dict)


class PreprocessorInfo(BaseModel):
  """Summary of vision/audio/video preprocessing metadata from preprocessor_config.json."""

  source_file: str
  processor_class: str | None = None
  image_processor_type: str | None = None
  feature_extractor_type: str | None = None
  size: dict[str, int] = Field(default_factory=dict)
  min_pixels: int | None = None
  max_pixels: int | None = None
  patch_size: int | None = None
  temporal_patch_size: int | None = None
  merge_size: int | None = None
  do_normalize: bool | None = None
  image_mean: list[float] = Field(default_factory=list)
  image_std: list[float] = Field(default_factory=list)
  sampling_rate: int | None = None
  feature_size: int | None = None


class GenerationInfo(BaseModel):
  """Default decoding and sampling parameters from generation_config.json."""

  do_sample: bool | None = None
  temperature: float | None = None
  top_p: float | None = None
  top_k: int | None = None
  repetition_penalty: float | None = None
  max_new_tokens: int | None = None
  max_length: int | None = None
  bos_token_id: list[int] = Field(default_factory=list)
  eos_token_id: list[int] = Field(default_factory=list)
  pad_token_id: int | None = None


class TokenizerInfo(BaseModel):
  """Lightweight tokenizer summary from tokenizer_config.json (without tokenizer.json)."""

  tokenizer_class: str | None = None
  model_max_length: int | None = None
  bos_token: str | None = None
  eos_token: str | None = None
  pad_token: str | None = None
  unk_token: str | None = None
  added_tokens_count: int = 0
  special_tokens_count: int = 0
  special_tokens: list[str] = Field(default_factory=list)
  has_chat_template: bool = False


class AdapterInfo(BaseModel):
  """PEFT adapter metadata parsed from adapter_config.json (LoRA / DoRA / etc.)."""

  peft_type: str
  base_model_name_or_path: str | None = None
  task_type: str | None = None
  r: int | None = None
  lora_alpha: float | None = None
  lora_dropout: float | None = None
  bias: str | None = None
  use_rslora: bool = False
  use_dora: bool = False
  target_modules: list[str] = Field(default_factory=list)
  exclude_modules: list[str] = Field(default_factory=list)
  modules_to_save: list[str] = Field(default_factory=list)
  rank_pattern: dict[str, int] = Field(default_factory=dict)
  alpha_pattern: dict[str, float] = Field(default_factory=dict)
  matched_traced_nodes: int = 0
  matched_full_modules: int = 0
  estimated_trainable_params: int = 0
  estimated_trainable_bytes: int = 0
  adapter_safetensors_bytes: int | None = None
  adapter_safetensors_tensors: int | None = None


class RepoEnrichment(BaseModel):
  """Auxiliary repository metadata collected without downloading weight payloads."""

  repo_kind: RepoKind
  source: str
  files_loaded: list[str] = Field(default_factory=list)
  pipeline_class: str | None = None
  diffusers_components: dict[str, str] = Field(default_factory=dict)
  safetensors: SafetensorsAudit | None = None
  preprocessor: PreprocessorInfo | None = None
  video_preprocessor: PreprocessorInfo | None = None
  generation: GenerationInfo | None = None
  tokenizer: TokenizerInfo | None = None
  adapter: AdapterInfo | None = None


class ParamBreakdown(BaseModel):
  """Exact functional breakdown of `full_param_count` (`sum(buckets) == full_param_count`).

  Shared/tied parameters (e.g. `embed_tokens` tied to `lm_head`) are deduplicated once into
  `embedding` (`output_head` stays 0). All normalization weights (including sub-layer norms
  such as `q_norm`/`k_norm` and MLA `q_a_layernorm`/`kv_a_layernorm`) are attributed
  deterministically to `norm`, and MoE gating/router parameters to `router`.
  """

  embedding: int = 0
  attention_or_ssm: int = 0
  dense_ffn: int = 0
  moe_routed: int = 0
  moe_shared: int = 0
  router: int = 0
  norm: int = 0
  output_head: int = 0
  other: int = 0

  def total(self) -> int:
    """Returns the exact sum across all functional parameter buckets."""
    return (
      self.embedding
      + self.attention_or_ssm
      + self.dense_ffn
      + self.moe_routed
      + self.moe_shared
      + self.router
      + self.norm
      + self.output_head
      + self.other
    )


class KvCacheSummary(BaseModel):
  """Per-sequence (`batch_size=1`) decode cache geometry derived from traced `past_*` inputs.

  Token-growing KV counts (`total_elems_per_token`, `total_bytes_per_token`,
  `per_layer_elems_per_token`) capture unclipped per-token storage across all original layers
  expanded via `layer_folding.mappings` (`0` for linear-state-only or KV-shared layers).
  Grouped index keys use their amortized per-token rate. Ports retain rounded group capacity.
  Fixed-size states, including unpooled compression tails, are summed into `fixed_state_bytes`.
  """

  cache_kind: KvCacheKind
  total_elems_per_token: int = 0
  total_bytes_per_token: int = 0
  per_layer_elems_per_token: list[int] = Field(default_factory=list)
  fixed_state_bytes: int = 0


class BufferStats(BaseModel):
  """Full component buffers, deduplicated independently of parameters and file storage."""

  persistent_elements: int
  persistent_bytes: int
  non_persistent_elements: int
  non_persistent_bytes: int


class Seq2SeqParams(BaseModel):
  """Full parent inventory from one decoder trace, independent of execution mode."""

  encoder: int
  decoder: int
  shared: int
  shared_names: list[str]
  parent_only: int
  unique: int


class GraphSummary(BaseModel):
  """Aggregate graph, parameter, and operator statistics."""

  num_nodes: int
  num_ops: int
  num_edges: int
  traced_param_count: int
  traced_param_bytes: int
  full_param_count: int
  full_param_bytes: int
  active_param_count_excl_embedding: int | None = None
  active_param_count_incl_embedding: int | None = None
  # Subset of the embedding bucket, present for lifted PLE n-gram tables.
  sparse_ple_params: int | None = None
  param_breakdown: ParamBreakdown | None = None
  buffers: BufferStats | None = None
  seq2seq_params: Seq2SeqParams | None = None
  kv_cache: KvCacheSummary | None = None
  estimated_quantized_param_bytes: int | None = None
  actual_checkpoint_bytes: int | None = None
  traced_flops: int = 0
  full_flops: int = 0
  traced_activation_bytes: int = 0
  full_activation_bytes: int = 0
  op_counts: dict[str, int] = Field(default_factory=dict)


class GraphIR(BaseModel):
  """Top-level architecture DAG and shape IR produced by llm-dag-tracer."""

  schema_version: int = SCHEMA_VERSION
  model: ModelMetadata
  trace: TraceConfig
  layer_folding: LayerFoldingInfo
  summary: GraphSummary
  enrichment: RepoEnrichment | None = None
  inputs: list[TensorSpec] = Field(default_factory=list)
  outputs: list[TensorSpec] = Field(default_factory=list)
  weights: list[WeightSpec] = Field(default_factory=list)
  nodes: list[OpNode] = Field(default_factory=list)
  edges: list[Edge] = Field(default_factory=list)
