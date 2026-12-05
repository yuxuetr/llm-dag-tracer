"""Zero-weight Hugging Face config loader, meta-device instantiator, and wrappers."""

from __future__ import annotations

import contextlib
import copy
import importlib
import inspect
import json
import math
import re
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import nn
from transformers import (
  AutoConfig,
  AutoModel,
  AutoModelForCausalLM,
  AutoModelForSpeechSeq2Seq,
  PretrainedConfig,
)
from transformers.cache_utils import (
  CacheLayerMixin,
  DynamicCache,
  LinearAttentionCacheLayerMixin,
)

from llm_dag_tracer.schema import (
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  QuantizationInfo,
  TraceMode,
  normalize_dtype,
  tensor_bytes,
  tensor_numel,
)

ComponentKind = Literal["text", "vision", "audio", "auto"]

_DTYPE_MAP: dict[str, torch.dtype] = {
  "float32": torch.float32,
  "float": torch.float32,
  "float16": torch.float16,
  "half": torch.float16,
  "bfloat16": torch.bfloat16,
  "float64": torch.float64,
}

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|decoder_layers)\.(\d+)(?:\.|$)")


@contextlib.contextmanager
def init_params_on_meta() -> Iterator[None]:
  """Places nn.Parameters on the meta device while leaving buffers on CPU.

  Non-persistent buffers (e.g. RoPE inv_freq, causal mask tables) often execute
  small tensor ops during __init__, so keeping buffers on CPU during model
  construction avoids meta-device init failures while allocating zero weight RAM.
  """
  original_register_parameter = nn.Module.register_parameter

  def register_meta_parameter(
    self: nn.Module, name: str, param: nn.Parameter | None
  ) -> None:
    original_register_parameter(self, name, param)
    if param is not None and param.device.type != "meta":
      self._parameters[name] = nn.Parameter(
        param.to("meta"), requires_grad=param.requires_grad
      )

  nn.Module.register_parameter = register_meta_parameter
  try:
    yield
  finally:
    nn.Module.register_parameter = original_register_parameter


def move_buffers_to_meta(module: nn.Module) -> None:
  """Moves all module buffers to meta right before symbolic tracing."""
  for sub in module.modules():
    for name, buf in list(sub._buffers.items()):
      if buf is not None and buf.device.type != "meta":
        sub._buffers[name] = buf.to("meta")


def _cast_floating_params_inplace(module: nn.Module, dtype: torch.dtype) -> None:
  """Casts floating-point meta parameters without altering buffers like inv_freq."""
  seen: dict[int, nn.Parameter] = {}
  for sub in module.modules():
    for name, param in list(sub._parameters.items()):
      if param is None or not param.is_floating_point() or param.dtype == dtype:
        continue
      pid = id(param)
      if pid not in seen:
        seen[pid] = nn.Parameter(
          param.to(dtype=dtype), requires_grad=param.requires_grad
        )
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
  if isinstance(raw, torch.dtype):
    return raw
  if isinstance(raw, str):
    key = normalize_dtype(raw).lower()
    if key in _DTYPE_MAP:
      return _DTYPE_MAP[key]
  return torch.float32


def load_config_json(
  config_json: str,
  *,
  model_id: str | None = None,
) -> tuple[PretrainedConfig, str]:
  """Parses a raw Hugging Face config.json string in memory without temp files."""
  data = json.loads(config_json)
  if not isinstance(data, dict):
    raise TypeError("Config JSON root must be a JSON object.")
  model_type = data.get("model_type")
  if not isinstance(model_type, str) or not model_type:
    raise ValueError("Config JSON must include a non-empty 'model_type' string.")
  resolved_id = model_id or str(data.get("_name_or_path") or model_type)
  cfg = AutoConfig.for_model(
    model_type, **{k: v for k, v in data.items() if k != "model_type"}
  )
  cfg._name_or_path = resolved_id
  return cfg, resolved_id


def load_config(
  model_source: str | Path | dict[str, Any] | PretrainedConfig,
  trust_remote_code: bool = False,
) -> tuple[PretrainedConfig, str]:
  """Loads a Hugging Face PretrainedConfig without downloading model weights."""
  if isinstance(model_source, PretrainedConfig):
    model_id = getattr(model_source, "name_or_path", "") or getattr(
      model_source, "model_type", "in_memory_config"
    )
    return copy.deepcopy(model_source), model_id

  if isinstance(model_source, dict):
    model_type = model_source.get("model_type")
    if not model_type:
      raise ValueError("Inline config dict must include 'model_type'.")
    cfg = AutoConfig.for_model(
      model_type, **{k: v for k, v in model_source.items() if k != "model_type"}
    )
    return cfg, str(model_source.get("_name_or_path") or model_type)

  source_str = str(model_source)
  path = Path(source_str).expanduser()
  if path.is_file() and path.suffix == ".json":
    data = json.loads(path.read_text(encoding="utf-8"))
    if "model_type" not in data:
      raise ValueError(f"Config JSON {path} is missing 'model_type'.")
    cfg = AutoConfig.from_pretrained(
      str(path), trust_remote_code=trust_remote_code
    )
    return cfg, path.parent.name or path.stem

  cfg = AutoConfig.from_pretrained(
    source_str, trust_remote_code=trust_remote_code
  )
  return cfg, source_str


def _is_standalone_vision_config(cfg: PretrainedConfig) -> bool:
  return (hasattr(cfg, "image_size") or hasattr(cfg, "patch_size")) and not hasattr(
    cfg, "vocab_size"
  )


_MEL_AUDIO_MODEL_TYPES: frozenset[str] = frozenset({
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
})

_WAVEFORM_CODEC_MODEL_TYPES: frozenset[str] = frozenset({
  "dac",
  "encodec",
  "mimi",
  "mimi_decoder",
  "mimi_encoder",
  "xcodec",
  "xcodec2",
})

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
  return (
    hasattr(cfg, "conv_dim")
    and hasattr(cfg, "conv_kernel")
    and hasattr(cfg, "conv_stride")
  )


def _is_standalone_audio_config(cfg: PretrainedConfig) -> bool:
  return (
    _is_mel_audio_config(cfg)
    or _is_waveform_codec_config(cfg)
    or _is_waveform_encoder_config(cfg)
  )


def _inherit_root_dtype(
  sub_cfg: PretrainedConfig, root_cfg: PretrainedConfig
) -> PretrainedConfig:
  """Preserves top-level dtype when a multimodal sub-config leaves dtype unset."""
  copied = copy.deepcopy(sub_cfg)
  if getattr(copied, "dtype", None) is None and copied.__dict__.get(
    "torch_dtype"
  ) is None:
    top_dtype = getattr(root_cfg, "dtype", None) or root_cfg.__dict__.get(
      "torch_dtype"
    )
    if top_dtype is not None:
      copied.dtype = top_dtype
  return copied


def _find_nested_subconfig(
  root_config: PretrainedConfig, attr: str
) -> PretrainedConfig | None:
  sub = getattr(root_config, attr, None)
  if isinstance(sub, PretrainedConfig):
    return sub
  thinker = getattr(root_config, "thinker_config", None)
  if isinstance(thinker, PretrainedConfig):
    nested = getattr(thinker, attr, None)
    if isinstance(nested, PretrainedConfig):
      return nested
  return None


def select_component_config(
  root_config: PretrainedConfig, component: ComponentKind = "text"
) -> tuple[PretrainedConfig, str]:
  """Selects text, vision, or audio sub-config from composite multimodal configs."""
  if component == "vision":
    sub = _find_nested_subconfig(root_config, "vision_config")
    if sub is not None:
      return _inherit_root_dtype(sub, root_config), "vision"
    if _is_standalone_vision_config(root_config):
      return copy.deepcopy(root_config), "vision"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no vision_config."
    )

  if component == "audio":
    for attr in ("audio_config", "audio_encoder"):
      sub = _find_nested_subconfig(root_config, attr)
      if sub is not None:
        return _inherit_root_dtype(sub, root_config), "audio"
    if _is_standalone_audio_config(root_config):
      return copy.deepcopy(root_config), "audio"
    raise ValueError(
      f"Config '{getattr(root_config, 'model_type', 'unknown')}' has no audio_config or audio_encoder."
    )

  if component in ("text", "auto"):
    for attr in ("text_config", "language_config", "llm_config"):
      sub = _find_nested_subconfig(root_config, attr)
      if sub is not None:
        return _inherit_root_dtype(sub, root_config), "text"
    if component == "auto" and _is_standalone_vision_config(root_config):
      return copy.deepcopy(root_config), "vision"
    if component == "auto" and _is_standalone_audio_config(root_config):
      return copy.deepcopy(root_config), "audio"
    if component == "auto":
      audio_sub = _find_nested_subconfig(root_config, "audio_encoder")
      if audio_sub is not None:
        return _inherit_root_dtype(audio_sub, root_config), "audio"
    return copy.deepcopy(root_config), "text"

  raise ValueError(f"Unsupported component: {component}")


def _get_num_layers(config: PretrainedConfig) -> int:
  for attr in ("num_hidden_layers", "num_layers", "n_layer"):
    val = getattr(config, attr, None)
    if isinstance(val, int) and val > 0:
      return val
  return 0


def _get_num_experts(config: PretrainedConfig) -> int | None:
  for attr in ("num_experts", "num_local_experts", "n_routed_experts"):
    val = getattr(config, attr, None)
    if isinstance(val, int) and val > 0:
      return val
  return None


def _layer_attn_kind(config: PretrainedConfig, idx: int) -> str:
  layer_types = getattr(config, "layer_types", None)
  if isinstance(layer_types, list) and idx < len(layer_types):
    return str(layer_types[idx])
  fullatt_indexes = getattr(config, "fullatt_block_indexes", None)
  if isinstance(fullatt_indexes, (list, tuple, set)) and fullatt_indexes:
    return "full_attention" if idx in fullatt_indexes else "window_attention"
  if getattr(config, "use_sliding_window", False):
    max_window_layers = getattr(config, "max_window_layers", None)
    if isinstance(max_window_layers, int):
      return "sliding_attention" if idx >= max_window_layers else "full_attention"
    return "sliding_attention"
  return "full_attention"


def _layer_ffn_kind(config: PretrainedConfig, idx: int) -> str:
  num_experts = _get_num_experts(config)
  if not num_experts or num_experts <= 1:
    return "dense"
  first_k_dense = getattr(config, "first_k_dense_replace", None)
  if isinstance(first_k_dense, int) and idx < first_k_dense:
    return "dense"
  mlp_only = getattr(config, "mlp_only_layers", None)
  if isinstance(mlp_only, (list, tuple, set)) and idx in mlp_only:
    return "dense"
  sparse_step = getattr(config, "decoder_sparse_step", 1)
  if isinstance(sparse_step, int) and sparse_step > 1:
    return "moe" if (idx + 1) % sparse_step == 0 else "dense"
  return "moe"


def _has_kv_sharing(config: PretrainedConfig) -> bool:
  val = getattr(config, "num_kv_shared_layers", None)
  return isinstance(val, int) and val > 0


def plan_layer_folding(
  config: PretrainedConfig, fold_layers: bool = True
) -> tuple[PretrainedConfig, LayerFoldingInfo]:
  """Folds repeated identical layers into unique representative archetypes.

  Keeps all width dimensions (hidden_size, heads, intermediate_size, vocab_size,
  num_experts) 100% intact while reducing layer count to unique layer archetypes.
  """
  traced_cfg = copy.deepcopy(config)
  num_layers = _get_num_layers(config)
  if num_layers <= 0:
    return traced_cfg, LayerFoldingInfo(
      folded=False, original_num_layers=0, traced_num_layers=0, mappings=[]
    )

  if not fold_layers or num_layers == 1 or _has_kv_sharing(config):
    mappings = [
      LayerGroupMapping(
        traced_layer_idx=i,
        archetype=f"{_layer_attn_kind(config, i)}|{_layer_ffn_kind(config, i)}",
        original_layer_indices=[i],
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

  groups: dict[str, list[int]] = {}
  order: list[str] = []
  attn_by_key: dict[str, str] = {}
  ffn_by_key: dict[str, str] = {}
  for idx in range(num_layers):
    attn_kind = _layer_attn_kind(config, idx)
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

  for attr in ("num_hidden_layers", "num_layers", "n_layer"):
    if hasattr(traced_cfg, attr) and isinstance(getattr(traced_cfg, attr), int):
      setattr(traced_cfg, attr, traced_num)

  if isinstance(getattr(traced_cfg, "layer_types", None), list):
    traced_cfg.layer_types = [attn_by_key[k] for k in order]

  if isinstance(getattr(traced_cfg, "fullatt_block_indexes", None), list):
    traced_cfg.fullatt_block_indexes = [
      i for i, k in enumerate(order) if attn_by_key[k] == "full_attention"
    ]

  # Align MoE vs dense layer assignment flags to the folded representative indices.
  dense_indices = [i for i, k in enumerate(order) if ffn_by_key[k] == "dense"]
  moe_indices = [i for i, k in enumerate(order) if ffn_by_key[k] == "moe"]
  if moe_indices:
    if hasattr(traced_cfg, "decoder_sparse_step"):
      traced_cfg.decoder_sparse_step = 1
    if hasattr(traced_cfg, "mlp_only_layers"):
      traced_cfg.mlp_only_layers = dense_indices
    if hasattr(traced_cfg, "first_k_dense_replace"):
      # Use contiguous leading dense prefix if dense layers come first.
      leading_dense = 0
      for i, k in enumerate(order):
        if ffn_by_key[k] == "dense":
          leading_dense = i + 1
        else:
          break
      traced_cfg.first_k_dense_replace = leading_dense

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
  if not raw:
    return None

  method = str(raw.get("quant_method") or "unknown").lower()
  bits: int | None = None
  if isinstance(raw.get("bits"), int):
    bits = int(raw["bits"])
  elif raw.get("load_in_4bit") or any(tok in method for tok in ("fp4", "mxfp4", "int4", "4bit")):
    bits = 4
  elif raw.get("load_in_8bit") or any(tok in method for tok in ("fp8", "int8", "8bit")):
    bits = 8
  elif isinstance(raw.get("config_groups"), dict):
    for grp in raw["config_groups"].values():
      if isinstance(grp, dict) and isinstance(grp.get("weights"), dict):
        num_bits = grp["weights"].get("num_bits")
        if isinstance(num_bits, int):
          bits = num_bits
          break

  fmt_raw = raw.get("fmt") or raw.get("bnb_4bit_quant_type")
  fmt = str(fmt_raw) if fmt_raw is not None else None

  act_raw = raw.get("activation_scheme")
  activation_scheme = str(act_raw) if act_raw is not None else None

  group_raw = raw.get("group_size")
  if group_raw is None:
    group_raw = raw.get("q_group_size")
  group_size = int(group_raw) if isinstance(group_raw, int) else None

  block_raw = raw.get("weight_block_size")
  weight_block_size = (
    [int(x) for x in block_raw]
    if isinstance(block_raw, (list, tuple)) and all(isinstance(x, int) for x in block_raw)
    else None
  )

  skip_raw = (
    raw.get("modules_to_not_convert")
    or raw.get("ignore")
    or raw.get("llm_int8_skip_modules")
    or []
  )
  modules_to_not_convert = (
    [str(x) for x in skip_raw] if isinstance(skip_raw, (list, tuple)) else []
  )

  return QuantizationInfo(
    quant_method=method,
    bits=bits,
    fmt=fmt,
    activation_scheme=activation_scheme,
    group_size=group_size,
    weight_block_size=weight_block_size,
    modules_to_not_convert=modules_to_not_convert,
    raw=raw,
  )


def _is_quantized_param(
  fqn: str, shape: list[int], quantization: QuantizationInfo
) -> bool:
  if len(shape) < 2:
    return False
  if any(tok in fqn for tok in _UNQUANTIZED_MODULE_TOKENS):
    return False
  return not any(skip and skip in fqn for skip in quantization.modules_to_not_convert)


def compute_param_stats(
  model: nn.Module,
  folding: LayerFoldingInfo,
  quantization: QuantizationInfo | None = None,
) -> tuple[int, int, int, int, int | None]:
  """Computes exact traced, full, and optional quantized (param_count, param_bytes) on meta.

  Deduplicates shared/tied parameters (e.g. embed_tokens & lm_head) while
  scaling each traced representative layer by its exact repeat_count.
  """
  repeat_by_layer = {m.traced_layer_idx: m.repeat_count for m in folding.mappings}
  seen_ids: set[int] = set()
  traced_count = 0
  traced_bytes = 0
  full_count = 0
  full_bytes = 0
  quant_bytes_acc = 0
  quant_bits = quantization.bits if quantization is not None else None

  for fqn, param in model.named_parameters():
    pid = id(param)
    if pid in seen_ids:
      continue
    seen_ids.add(pid)
    shape = list(param.shape)
    dtype = normalize_dtype(param.dtype)
    numel = tensor_numel(shape)
    nbytes = tensor_bytes(shape, dtype)
    traced_count += numel
    traced_bytes += nbytes

    scale = 1
    if folding.folded:
      match = _LAYER_INDEX_RE.search(fqn)
      if match:
        layer_idx = int(match.group(1))
        scale = repeat_by_layer.get(layer_idx, 1)
    full_count += numel * scale
    full_bytes += nbytes * scale

    if quantization is not None and quant_bits is not None:
      if _is_quantized_param(fqn, shape, quantization):
        param_q_bytes = int(numel * quant_bits / 8)
      else:
        param_q_bytes = nbytes
      quant_bytes_acc += param_q_bytes * scale

  estimated_quant_bytes = quant_bytes_acc if quant_bits is not None else None
  return traced_count, traced_bytes, full_count, full_bytes, estimated_quant_bytes


def build_model_metadata(
  model_id: str,
  original_config: PretrainedConfig,
  component: str,
  resolved_dtype: torch.dtype,
  root_config: PretrainedConfig | None = None,
  quantization: QuantizationInfo | None = None,
) -> ModelMetadata:
  """Extracts structured ModelMetadata from the original unfolded config."""
  archs = list(getattr(original_config, "architectures", None) or [])
  if not archs and root_config is not None:
    archs = list(getattr(root_config, "architectures", None) or [])

  hidden_size = getattr(original_config, "hidden_size", None) or getattr(
    original_config, "d_model", None
  )
  num_heads = getattr(original_config, "num_attention_heads", None)
  head_dim = getattr(original_config, "head_dim", None)
  if head_dim is None and isinstance(hidden_size, int) and isinstance(num_heads, int) and num_heads > 0:
    head_dim = hidden_size // num_heads

  num_kv_heads = getattr(original_config, "num_key_value_heads", None)
  if num_kv_heads is None and isinstance(num_heads, int):
    num_kv_heads = num_heads

  num_layers = _get_num_layers(original_config) or None
  layer_types = list(getattr(original_config, "layer_types", None) or [])
  if quantization is None:
    quantization = extract_quantization_info(original_config, root_config)

  intermediate_size = (
    getattr(original_config, "intermediate_size", None)
    or getattr(original_config, "encoder_ffn_dim", None)
    or getattr(original_config, "ffn_dim", None)
    or getattr(original_config, "d_ff", None)
  )

  return ModelMetadata(
    model_id=model_id,
    model_type=str(getattr(original_config, "model_type", "unknown")),
    architectures=archs,
    component=component,
    dtype=normalize_dtype(resolved_dtype),
    vocab_size=getattr(original_config, "vocab_size", None),
    hidden_size=hidden_size,
    num_hidden_layers=num_layers,
    num_attention_heads=num_heads,
    num_key_value_heads=num_kv_heads,
    head_dim=head_dim,
    intermediate_size=intermediate_size,
    num_experts=_get_num_experts(original_config),
    num_experts_per_tok=getattr(original_config, "num_experts_per_tok", None),
    layer_types=layer_types,
    quantization=quantization,
  )


class PrefillWrapper(nn.Module):
  """Explicit tensor-in, tensor-out prefill wrapper for CausalLM tracing."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.m = model

  def forward(
    self, input_ids: torch.Tensor, attention_mask: torch.Tensor
  ) -> torch.Tensor:
    out = self.m(
      input_ids=input_ids,
      attention_mask=attention_mask,
      use_cache=False,
    )
    if hasattr(out, "logits"):
      return out.logits
    if hasattr(out, "last_hidden_state"):
      return out.last_hidden_state
    return out[0]


@dataclass(frozen=True)
class _DecodeCacheSlot:
  """Single cache state slot bound into a DecodeWrapper DynamicCache layer."""

  layer_idx: int
  kind: Literal["kv", "conv", "recurrent"]
  state_idx: int = 0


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
    self.cache_len = cache_len
    sig_params = inspect.signature(model.forward).parameters
    self._cache_kwarg = "cache" if "cache" in sig_params else "past_key_values"

  def forward(
    self,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    *state_tensors: torch.Tensor,
  ) -> tuple[torch.Tensor, ...]:
    cache = DynamicCache(config=self.traced_cfg)
    if not cache.layers:
      # Fallback for custom configs where DynamicCache(config=...) stays lazy.
      kv_pairs = [
        (state_tensors[2 * i], state_tensors[2 * i + 1])
        for i in range(len(self.cache_slots))
      ]
      cache = DynamicCache(ddp_cache_data=kv_pairs)
    else:
      cursor = 0
      for slot in self.cache_slots:
        layer = cache.layers[slot.layer_idx]
        if slot.kind == "kv":
          k = state_tensors[cursor]
          v = state_tensors[cursor + 1]
          cursor += 2
          layer.keys = k
          layer.values = v
          layer.is_initialized = True
          layer.device = k.device
          if hasattr(layer, "cumulative_length"):
            layer.cumulative_length = self.cache_len
          if hasattr(layer, "_sliding_window_tensor"):
            layer._sliding_window_tensor = layer._sliding_window_tensor.to(
              k.device
            )
        elif slot.kind == "conv":
          conv_t = state_tensors[cursor]
          cursor += 1
          # Clone so in-place copy_() inside causal_conv1d_update does not mutate graph input.
          layer.conv_states[slot.state_idx] = conv_t.clone()
          layer.is_conv_states_initialized[slot.state_idx] = True
          layer.has_previous_state[slot.state_idx] = True
          layer.conv_kernel_size[slot.state_idx] = int(conv_t.shape[-1])
          layer.device = conv_t.device
          layer.dtype = conv_t.dtype
          if slot.state_idx == 0:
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
    out = self.m(**call_kwargs)
    outputs: list[torch.Tensor] = [out.logits]
    past = getattr(out, "cache", None)
    if past is None:
      past = getattr(out, "past_key_values", None)
    if past is None:
      past = cache

    if hasattr(past, "layers") and past.layers:
      for slot in self.cache_slots:
        layer = past.layers[slot.layer_idx]
        if slot.kind == "kv":
          if layer.keys is not None and layer.values is not None:
            outputs.append(layer.keys)
            outputs.append(layer.values)
        elif slot.kind == "conv":
          state = layer.conv_states.get(slot.state_idx)
          if state is not None:
            outputs.append(state)
        elif slot.kind == "recurrent":
          state = layer.recurrent_states.get(slot.state_idx)
          if state is not None:
            outputs.append(state)
    else:
      for k, v in past:
        outputs.append(k)
        outputs.append(v)
    return tuple(outputs)


class VisionWrapper(nn.Module):
  """Explicit tensor-in, tensor-out wrapper for fixed-resolution vision encoder towers."""

  def __init__(self, model: nn.Module) -> None:
    super().__init__()
    self.m = model

  def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
    out = self.m(pixel_values=pixel_values)
    if hasattr(out, "last_hidden_state"):
      return out.last_hidden_state
    if hasattr(out, "pooler_output"):
      return out.pooler_output
    return out[0]


def _scalar_int(val: Any, default: int) -> int:
  if isinstance(val, (list, tuple)) and val:
    return int(val[0])
  if isinstance(val, int):
    return val
  return default


class _StaticCuSeqlens:
  """Constant int sequence for packed vision cu_seqlens so torch.export stays 100% static."""

  def __init__(self, values: list[int]) -> None:
    self._values = values

  def __len__(self) -> int:
    return len(self._values)

  def __getitem__(self, idx: slice | int) -> Any:
    if isinstance(idx, slice):
      return _StaticCuSeqlens(self._values[idx])
    return self._values[idx]

  def __sub__(self, other: _StaticCuSeqlens) -> _StaticCuSeqlens:
    return _StaticCuSeqlens([
      a - b for a, b in zip(self._values, other._values, strict=True)
    ])

  def tolist(self) -> list[int]:
    return list(self._values)


class NaViTVisionWrapper(nn.Module):
  """Explicit wrapper for dynamic-resolution NaViT vision towers (Qwen2.5-VL/3-VL/3.5/4)."""

  def __init__(
    self,
    model: nn.Module,
    traced_cfg: PretrainedConfig,
    grid_thw_cpu: torch.Tensor,
  ) -> None:
    super().__init__()
    self.m = model
    self._grid_thw_cpu = grid_thw_cpu

    from transformers.vision_utils import (
      get_vision_attention_seqlens,
      get_vision_interpolation_indices_and_weights,
      get_vision_position_ids,
      get_vision_window_index,
    )

    spatial_merge_size = _scalar_int(
      getattr(traced_cfg, "spatial_merge_size", 2), 2
    )
    patch_size = _scalar_int(getattr(traced_cfg, "patch_size", 14), 14)

    pos_ids = get_vision_position_ids(grid_thw_cpu, spatial_merge_size)
    self.register_buffer("_pos_ids", pos_ids.to("meta"), persistent=False)

    cu_seqlens, _ = get_vision_attention_seqlens(grid_thw_cpu, traced_cfg)
    self._cu_seqlens = _StaticCuSeqlens([int(x) for x in cu_seqlens.tolist()])

    window_size = getattr(model, "window_size", None)
    if isinstance(window_size, int) and window_size > 0:
      win_idx, cu_win_seqlens = get_vision_window_index(
        grid_thw_cpu,
        spatial_merge_size=spatial_merge_size,
        window_size=window_size,
        patch_size=patch_size,
      )
      self.register_buffer("_window_index", win_idx.to("meta"), persistent=False)
      self._cu_window_seqlens: _StaticCuSeqlens | None = _StaticCuSeqlens([
        int(x) for x in cu_win_seqlens.tolist()
      ])
    else:
      self._window_index = None
      self._cu_window_seqlens = None

    num_grid_per_side = getattr(model, "num_grid_per_side", None)
    if isinstance(num_grid_per_side, int) and num_grid_per_side > 0:
      interp_indices, interp_weights = (
        get_vision_interpolation_indices_and_weights(
          grid_thw_cpu,
          num_grid_per_side=num_grid_per_side,
          mode=str(getattr(model, "interpolation_mode", "bilinear")),
          align_corners=bool(getattr(model, "interpolation_align_corners", True)),
          spatial_merge_size=spatial_merge_size,
        )
      )
      self.register_buffer(
        "_interp_indices", interp_indices.to("meta"), persistent=False
      )
      self.register_buffer(
        "_interp_weights", interp_weights.to("meta"), persistent=False
      )
    else:
      self._interp_indices = None
      self._interp_weights = None

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    kwargs: dict[str, Any] = {
      "position_ids": self._pos_ids,
      "cu_seqlens": self._cu_seqlens,
    }
    if self._window_index is not None and self._cu_window_seqlens is not None:
      kwargs["window_index"] = self._window_index
      kwargs["cu_window_seqlens"] = self._cu_window_seqlens
    if self._interp_indices is not None and self._interp_weights is not None:
      kwargs["interp_indices"] = self._interp_indices
      kwargs["interp_weights"] = self._interp_weights

    out = self.m(hidden_states=hidden_states, grid_thw=self._grid_thw_cpu, **kwargs)
    if getattr(out, "pooler_output", None) is not None:
      return out.pooler_output
    if hasattr(out, "last_hidden_state"):
      return out.last_hidden_state
    return out[0]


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
      stride_val = (
        int(raw_stride.item()) if isinstance(raw_stride, torch.Tensor) else int(raw_stride)
      )
      kernel_val = (
        int(raw_kernel.item()) if isinstance(raw_kernel, torch.Tensor) else int(raw_kernel)
      )
      padding_val = (
        int(raw_padding.item()) if isinstance(raw_padding, torch.Tensor) else int(raw_padding)
      )
      for attr in padding_attrs:
        buf = sub._buffers.get(attr)
        if buf is not None and buf.ndim == 0 and not buf.is_floating_point():
          sub._buffers.pop(attr)
          setattr(sub, attr, int(buf.item()))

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
      for attr in padding_attrs:
        buf = sub._buffers.get(attr)
        if buf is not None and buf.ndim == 0 and not buf.is_floating_point():
          sub._buffers.pop(attr)
          setattr(sub, attr, int(buf.item()))


def _call_from_config_with_attn_fallback(
  auto_cls: Any,
  traced_cfg: PretrainedConfig,
  *,
  trust_remote_code: bool = False,
) -> nn.Module:
  """Calls `auto_cls.from_config`, falling back to `eager` if the model lacks SDPA support."""
  try:
    return auto_cls.from_config(
      traced_cfg, trust_remote_code=trust_remote_code
    ).eval()
  except ValueError as exc:
    msg = str(exc)
    if (
      "does not support an attention implementation" in msg
      and getattr(traced_cfg, "_attn_implementation", None) != "eager"
    ):
      traced_cfg._attn_implementation = "eager"
      return auto_cls.from_config(
        traced_cfg, trust_remote_code=trust_remote_code
      ).eval()
    raise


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
    return cls(traced_cfg).eval()

  raise ValueError(
    f"Unsupported audio config '{type(traced_cfg).__name__}' (model_type='{model_type}')."
  )


def _positive_int_from_dict(
  data: dict[str, Any] | None, key: str
) -> int | None:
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
    input_kwarg: Literal["input_features", "input_values"],
    call_method: Literal["forward", "encode"] = "forward",
  ) -> None:
    super().__init__()
    self.m = model
    self._input_kwarg = input_kwarg
    self._call_method = call_method

  def forward(self, audio_input: torch.Tensor) -> torch.Tensor:
    target = self.m.encode if self._call_method == "encode" else self.m
    out = target(**{self._input_kwarg: audio_input})
    for attr in ("last_hidden_state", "audio_codes", "audio_values", "pooler_output"):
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
    chunk_len = n_window * 2
    chunks_per_item = max(1, num_frames // chunk_len)
    self._chunk_len = chunk_len
    self._feature_size = feature_size
    self._total_chunks = batch_size * chunks_per_item
    effective_frames = chunks_per_item * chunk_len

    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
      get_audio_cu_seqlens,
      get_pool_indices,
      get_valid_indices,
    )

    feature_lens_cpu = torch.full(
      (batch_size,), effective_frames, dtype=torch.long
    )
    chunk_lengths_cpu = torch.full(
      (self._total_chunks,), chunk_len, dtype=torch.long
    )
    valid_indices_cpu = get_valid_indices(chunk_lengths_cpu)
    pool_indices_cpu = get_pool_indices(feature_lens_cpu)
    cu_seqlens_cpu = get_audio_cu_seqlens(chunk_lengths_cpu)

    self.register_buffer(
      "_feature_lens", feature_lens_cpu.to("meta"), persistent=False
    )
    self.register_buffer(
      "_chunk_lengths", chunk_lengths_cpu.to("meta"), persistent=False
    )
    self.register_buffer(
      "_valid_indices", valid_indices_cpu.to("meta"), persistent=False
    )
    self.register_buffer(
      "_pool_indices", pool_indices_cpu.to("meta"), persistent=False
    )
    self._cu_seqlens = _StaticCuSeqlens([int(x) for x in cu_seqlens_cpu.tolist()])
    after_conv1 = (chunk_len - 1) // 2 + 1
    self._max_seqlen = int(after_conv1)

  def forward(self, input_features: torch.Tensor) -> torch.Tensor:
    # input_features: [batch_size, feature_size, total_frames] where total_frames is a multiple of chunk_len.
    padded_feature = (
      input_features.transpose(1, 2)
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
    feature_size = (
      _positive_int_from_dict(preprocessor_config, "feature_size")
      or _scalar_int(getattr(traced_cfg, "num_mel_bins", 128), 128)
    )
    n_window = max(1, _scalar_int(getattr(model, "n_window", 100), 100))
    chunk_len = n_window * 2
    raw_frames = _positive_int_from_dict(preprocessor_config, "nb_max_frames") or (
      chunk_len * 2
    )
    num_frames = max(chunk_len, (raw_frames // chunk_len) * chunk_len)
    # Keep default packed frame count compact if preprocessor sets 3000 (15 chunks) — still exact multiple.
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

  if _is_waveform_codec_config(traced_cfg) and hasattr(model, "encode"):
    sampling_rate = (
      _positive_int_from_dict(preprocessor_config, "sampling_rate")
      or _scalar_int(getattr(traced_cfg, "sampling_rate", 24000), 24000)
    )
    channels = _scalar_int(getattr(traced_cfg, "audio_channels", 1), 1)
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
    sampling_rate = (
      _positive_int_from_dict(preprocessor_config, "sampling_rate")
      or _scalar_int(getattr(traced_cfg, "sampling_rate", 16000), 16000)
    )
    input_values = torch.empty(
      (batch_size, sampling_rate), dtype=target_dtype, device="meta"
    )
    return (
      AudioWrapper(model, input_kwarg="input_values"),
      (input_values,),
      ["input_values"],
      ["last_hidden_state"],
    )

  # Mel spectrogram audio encoders (Whisper, Qwen2-Audio, Voxtral, Speech2Text, AST, etc.).
  feature_size = (
    _positive_int_from_dict(preprocessor_config, "feature_size")
    or _scalar_int(getattr(traced_cfg, "num_mel_bins", 80), 80)
  )
  max_src = getattr(traced_cfg, "max_source_positions", None)
  default_frames = int(max_src) * 2 if isinstance(max_src, int) and max_src > 0 else 3000
  nb_frames = (
    _positive_int_from_dict(preprocessor_config, "nb_max_frames") or default_frames
  )
  if "input_features" in sig_params:
    input_features = torch.empty(
      (batch_size, feature_size, nb_frames), dtype=target_dtype, device="meta"
    )
    return (
      AudioWrapper(model, input_kwarg="input_features"),
      (input_features,),
      ["input_features"],
      ["last_hidden_state"],
    )

  # Fallback for spectrogram encoders taking `input_values` in [B, T, feature_size] (e.g. AST).
  input_values = torch.empty(
    (batch_size, nb_frames, feature_size), dtype=target_dtype, device="meta"
  )
  return (
    AudioWrapper(model, input_kwarg="input_values"),
    (input_values,),
    ["input_values"],
    ["last_hidden_state"],
  )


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


def _resolve_kv_head_dims(config: PretrainedConfig) -> tuple[int, int, int, bool]:
  """Returns (num_kv_heads, k_head_dim, v_head_dim, is_mla_compressed) for decode KV cache."""
  num_heads = getattr(config, "num_attention_heads", 1)
  num_kv_heads = getattr(config, "num_key_value_heads", None) or num_heads
  hidden_size = getattr(config, "hidden_size", num_heads * 64)
  head_dim = getattr(config, "head_dim", None) or (hidden_size // num_heads)

  # DeepSeek-V2/V3 & MLA variants cache compressed latents before kv_b_proj expansion:
  # keys = [B, 1, cache_len, kv_lora_rank], values = [B, 1, cache_len, qk_rope_head_dim].
  kv_lora_rank = getattr(config, "kv_lora_rank", None)
  qk_rope = getattr(config, "qk_rope_head_dim", None)
  if isinstance(kv_lora_rank, int) and isinstance(qk_rope, int):
    return 1, kv_lora_rank, qk_rope, True

  # Non-compressed decoupled K/V head dims fallback.
  qk_nope = getattr(config, "qk_nope_head_dim", None)
  v_dim = getattr(config, "v_head_dim", None)
  if isinstance(qk_nope, int) and isinstance(qk_rope, int) and isinstance(v_dim, int):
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
  for sub in layer_mod.modules():
    if isinstance(sub, nn.Conv1d):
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
    n_k = getattr(config, "linear_num_key_heads", None)
    n_v = getattr(config, "linear_num_value_heads", None)
    k_dim = getattr(config, "linear_key_head_dim", None)
    v_dim = getattr(config, "linear_value_head_dim", None)
    conv_k = getattr(config, "linear_conv_kernel_dim", None)
    if all(isinstance(x, int) for x in (n_k, n_v, k_dim, v_dim, conv_k)):
      conv_dim = int(n_k) * int(k_dim) * 2 + int(n_v) * int(v_dim)
      conv_spec = ((batch_size, conv_dim, int(conv_k)), target_dtype)

  recurrent_spec: tuple[tuple[int, ...], torch.dtype] | None = None
  layer_type = _layer_attn_kind(config, layer_idx)
  if layer_type != "conv":
    n_v = getattr(config, "linear_num_value_heads", None)
    k_dim = getattr(config, "linear_key_head_dim", None)
    v_dim = getattr(config, "linear_value_head_dim", None)
    if all(isinstance(x, int) for x in (n_v, k_dim, v_dim)):
      # GatedDeltaNet recurrent state is computed and stored in float32.
      recurrent_spec = (
        (batch_size, int(n_v), int(k_dim), int(v_dim)),
        torch.float32,
      )
    else:
      m_heads = getattr(config, "mamba_num_heads", None) or getattr(
        config, "mamba_n_heads", None
      )
      m_head_dim = getattr(config, "mamba_head_dim", None) or getattr(
        config, "mamba_d_head", None
      )
      m_state = (
        getattr(config, "mamba_d_state", None)
        or getattr(config, "ssm_state_size", None)
        or getattr(config, "state_size", None)
      )
      if all(isinstance(x, int) for x in (m_heads, m_head_dim, m_state)):
        recurrent_spec = (
          (batch_size, int(m_heads), int(m_head_dim), int(m_state)),
          target_dtype,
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
  num_kv_heads, k_dim, v_dim, is_mla_compressed = _resolve_kv_head_dims(traced_cfg)
  k_prefix = "kv_latent" if is_mla_compressed else "key"
  v_prefix = "k_rope" if is_mla_compressed else "value"
  slots: list[_DecodeCacheSlot] = []
  state_tensors: list[torch.Tensor] = []
  in_names: list[str] = []
  out_names: list[str] = []

  template = DynamicCache(config=traced_cfg)
  if len(template.layers) != traced_layers:
    for i in range(traced_layers):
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
      sliding_win = getattr(layer, "sliding_window", None)
      if (
        getattr(layer, "is_sliding", False)
        and isinstance(sliding_win, int)
        and sliding_win > 1
      ):
        effective_kv_len = min(cache_len, sliding_win - 1)
      else:
        effective_kv_len = cache_len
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

    if isinstance(layer, LinearAttentionCacheLayerMixin):
      conv_spec, rec_spec = _resolve_linear_state_specs(
        model, traced_cfg, i, batch_size, target_dtype
      )
      num_states = int(getattr(layer, "number_of_states", 1))
      for s in range(num_states):
        suffix = "" if num_states == 1 else f"_{s}"
        if conv_spec is not None:
          c_shape, c_dtype = conv_spec
          slots.append(_DecodeCacheSlot(layer_idx=i, kind="conv", state_idx=s))
          state_tensors.append(
            torch.empty(c_shape, dtype=c_dtype, device="meta")
          )
          in_names.append(f"past_conv_{i}{suffix}")
          out_names.append(f"present_conv_{i}{suffix}")
        if rec_spec is not None:
          r_shape, r_dtype = rec_spec
          slots.append(
            _DecodeCacheSlot(layer_idx=i, kind="recurrent", state_idx=s)
          )
          state_tensors.append(
            torch.empty(r_shape, dtype=r_dtype, device="meta")
          )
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
) -> PreparedModel:
  """Loads config, folds layers if requested, instantiates on meta, and builds sample inputs."""
  warnings: list[str] = []
  root_cfg, model_id = load_config(
    model_source, trust_remote_code=trust_remote_code
  )
  comp_cfg, resolved_component = select_component_config(root_cfg, component)
  target_dtype = resolve_config_dtype(comp_cfg, dtype_override=dtype_override)

  traced_cfg, folding = plan_layer_folding(comp_cfg, fold_layers=fold_layers)
  if fold_layers and not folding.folded and _has_kv_sharing(comp_cfg):
    warnings.append(
      "Layer folding disabled automatically because config uses num_kv_shared_layers."
    )

  # Configure export-safe attention and MoE implementations.
  traced_cfg._attn_implementation = attn_implementation
  if _get_num_experts(traced_cfg):
    traced_cfg._experts_implementation = "batched_mm"
  traced_cfg.dtype = target_dtype

  with init_params_on_meta():
    if resolved_component == "text":
      try:
        model = AutoModelForCausalLM.from_config(
          traced_cfg, trust_remote_code=trust_remote_code
        ).eval()
      except ValueError:
        model = AutoModel.from_config(
          traced_cfg, trust_remote_code=trust_remote_code
        ).eval()
    elif resolved_component == "audio":
      model = _instantiate_audio_model(
        traced_cfg, trust_remote_code=trust_remote_code
      )
      if hasattr(traced_cfg, "decoder_layers") and hasattr(model, "get_encoder"):
        enc = model.get_encoder()
        if isinstance(enc, nn.Module):
          model = enc.eval()
    else:
      model = AutoModel.from_config(
        traced_cfg, trust_remote_code=trust_remote_code
      ).eval()

  _cast_floating_params_inplace(model, target_dtype)
  if resolved_component == "audio":
    _freeze_static_conv_padding(model)
  quantization = extract_quantization_info(comp_cfg, root_cfg)
  (
    traced_count,
    traced_bytes,
    full_count,
    full_bytes,
    estimated_quant_bytes,
  ) = compute_param_stats(model, folding, quantization=quantization)
  move_buffers_to_meta(model)

  metadata = build_model_metadata(
    model_id=model_id,
    original_config=comp_cfg,
    component=resolved_component,
    resolved_dtype=target_dtype,
    root_config=root_cfg,
    quantization=quantization,
  )

  if resolved_component == "audio":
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
    )

  if resolved_component == "vision":
    sig_params = inspect.signature(model.forward).parameters
    if "grid_thw" in sig_params:
      spatial_merge_size = _scalar_int(
        getattr(traced_cfg, "spatial_merge_size", 2), 2
      )
      patch_size = _scalar_int(getattr(traced_cfg, "patch_size", 14), 14)
      temporal_patch_size = _scalar_int(
        getattr(traced_cfg, "temporal_patch_size", 2), 2
      )
      in_channels = _scalar_int(
        getattr(traced_cfg, "in_channels", getattr(traced_cfg, "num_channels", 3)),
        3,
      )
      grid_side = 16 if 16 % spatial_merge_size == 0 else spatial_merge_size * 8
      grid_thw_cpu = torch.tensor(
        [[1, grid_side, grid_side]] * batch_size, dtype=torch.long
      )
      num_patches = batch_size * grid_side * grid_side
      patch_dim = in_channels * temporal_patch_size * patch_size * patch_size
      hidden_states = torch.empty(
        (num_patches, patch_dim), dtype=target_dtype, device="meta"
      )
      wrapper: nn.Module = NaViTVisionWrapper(model, traced_cfg, grid_thw_cpu)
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
      )

    image_size = getattr(traced_cfg, "image_size", 224)
    if isinstance(image_size, (list, tuple)):
      h, w = int(image_size[0]), int(image_size[1])
    else:
      h = w = int(image_size)
    channels = int(getattr(traced_cfg, "num_channels", 3))
    pixel_values = torch.empty(
      (batch_size, channels, h, w), dtype=target_dtype, device="meta"
    )
    return PreparedModel(
      wrapper=VisionWrapper(model),
      example_inputs=(pixel_values,),
      input_names=["pixel_values"],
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
    )

  if mode == "decode":
    traced_layers = folding.traced_num_layers
    input_ids = torch.empty((batch_size, 1), dtype=torch.long, device="meta")
    attention_mask = torch.empty(
      (batch_size, cache_len + 1), dtype=torch.long, device="meta"
    )
    position_ids = torch.empty((batch_size, 1), dtype=torch.long, device="meta")
    cache_slots, state_tensors, cache_in_names, cache_out_names = (
      _build_decode_cache_plan(
        model,
        traced_cfg,
        traced_layers,
        batch_size,
        cache_len,
        target_dtype,
      )
    )
    input_names = ["input_ids", "attention_mask", "position_ids", *cache_in_names]
    output_names = ["logits", *cache_out_names]
    return PreparedModel(
      wrapper=DecodeWrapper(model, traced_cfg, cache_slots, cache_len),
      example_inputs=(input_ids, attention_mask, position_ids, *state_tensors),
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
    )

  input_ids = torch.empty((batch_size, seq_len), dtype=torch.long, device="meta")
  attention_mask = torch.empty(
    (batch_size, seq_len), dtype=torch.long, device="meta"
  )
  return PreparedModel(
    wrapper=PrefillWrapper(model),
    example_inputs=(input_ids, attention_mask),
    input_names=["input_ids", "attention_mask"],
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
  )
