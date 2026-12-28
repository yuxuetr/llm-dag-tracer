"""Zero-weight Diffusers multi-component pipeline loader and meta-device wrappers."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import json
import math
from collections.abc import Sequence
from typing import Any, Literal

import torch
import transformers
from torch import nn
from transformers import AutoConfig, AutoModel, PretrainedConfig

from llm_dag_tracer.meta_loader import (
  PreparedModel,
  TextEncoderWrapper,
  _call_from_config_with_attn_fallback,
  _cast_floating_params_inplace,
  _get_num_experts,
  _is_t5_family_config,
  build_model_metadata,
  compute_buffer_stats,
  compute_param_stats,
  init_params_on_meta,
  move_buffers_to_meta,
  plan_layer_folding,
  resolve_config_dtype,
)
from llm_dag_tracer.repo_probe import (
  RepoProbeResult,
  format_missing_diffusers_error,
  read_repo_json,
)
from llm_dag_tracer.schema import (
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  normalize_dtype,
)

# Non-neural pipeline entries in model_index.json skipped during `--component all`.
_NON_MODEL_COMPONENT_NAMES: frozenset[str] = frozenset(
  {
    "scheduler",
    "tokenizer",
    "tokenizer_2",
    "tokenizer_3",
    "feature_extractor",
    "image_processor",
    "video_processor",
    "processor",
    "safety_checker",
    "watermarker",
  }
)

_NON_MODEL_LIBRARIES: frozenset[str] = frozenset(
  {
    "schedulers",
  }
)

_NON_MODEL_CLASS_SUFFIXES: tuple[str, ...] = (
  "Scheduler",
  "Tokenizer",
  "TokenizerFast",
  "FeatureExtractor",
  "ImageProcessor",
  "ImageProcessorFast",
  "VideoProcessor",
  "Processor",
  "SafetyChecker",
  "Watermarker",
)

_PREFERRED_COMPONENT_ORDER: tuple[str, ...] = (
  "text_encoder",
  "text_encoder_2",
  "text_encoder_3",
  "image_encoder",
  "prior",
  "transformer",
  "unet",
  "controlnet",
  "projection_model",
  "vae",
  "vocoder",
)

_DTYPE_MAP: dict[str, torch.dtype] = {
  "float32": torch.float32,
  "float": torch.float32,
  "float16": torch.float16,
  "half": torch.float16,
  "bfloat16": torch.bfloat16,
  "float64": torch.float64,
}

# VAE classes that expose `.encode()` and `.decode()` and split cleanly into two graphs.
_VAE_CLASS_PREFIX = "Autoencoder"

# Default spatial image resolution when caller does not specify --height / --width.
_DEFAULT_IMAGE_SIZE = 1024
_DEFAULT_VAE_SCALE_FACTOR = 8


def is_diffusers_available() -> bool:
  """Returns True when the optional `diffusers` package is importable."""
  return importlib.util.find_spec("diffusers") is not None


def _require_diffusers(probe: RepoProbeResult | None = None) -> Any:
  if not is_diffusers_available():
    if probe is not None:
      raise ImportError(format_missing_diffusers_error(probe))
    raise ImportError(
      "Tracing Diffusers models requires the optional `diffusers` dependency. "
      "Install it with `uv pip install 'llm-dag-tracer[diffusers]'` "
      "(or `pip install 'llm-dag-tracer[diffusers]'`)."
    )
  return importlib.import_module("diffusers")


def _split_lib_class(spec: str) -> tuple[str, str]:
  if "." in spec:
    lib, cls_name = spec.rsplit(".", 1)
    return lib, cls_name
  return "diffusers", spec


def _is_traceable_pipeline_entry(name: str, spec: str) -> bool:
  if name in _NON_MODEL_COMPONENT_NAMES:
    return False
  lib, cls_name = _split_lib_class(spec)
  if lib in _NON_MODEL_LIBRARIES or cls_name.endswith(_NON_MODEL_CLASS_SUFFIXES):
    return False
  return lib in ("diffusers", "transformers")


def is_vae_class_name(cls_name: str) -> bool:
  """Returns True for Diffusers autoencoder classes supporting encode/decode tracing."""
  return cls_name.startswith(_VAE_CLASS_PREFIX) or cls_name in (
    "ConsistencyDecoderVAE",
    "AsymmetricAutoencoderKL",
    "TinyAutoencoderKL",
  )


def list_diffusers_traceable_components(
  components: dict[str, str],
  *,
  expand_vae: bool = True,
) -> list[str]:
  """Returns ordered traceable sub-component names from `model_index.json` entries."""
  traceable = [
    name for name, spec in components.items() if _is_traceable_pipeline_entry(name, spec)
  ]
  order_index = {name: i for i, name in enumerate(_PREFERRED_COMPONENT_ORDER)}
  traceable.sort(key=lambda n: (order_index.get(n, len(_PREFERRED_COMPONENT_ORDER)), n))

  result: list[str] = []
  for name in traceable:
    _, cls_name = _split_lib_class(components[name])
    if expand_vae and name == "vae" and is_vae_class_name(cls_name):
      result.extend(["vae_encoder", "vae_decoder"])
    else:
      result.append(name)
  return result


def resolve_diffusers_component_target(
  components: dict[str, str],
  requested: str,
) -> tuple[str, str, str, Literal["default", "encode", "decode"]]:
  """Resolves a CLI/API component name to (subdir, library, class_name, vae_role).

  Supports aliases:
  - `"auto"`: picks `"transformer"` -> `"unet"` -> `"prior"` -> first traceable component.
  - `"text"`: picks `"text_encoder"`.
  - `"vae"` / `"vae_decoder"`: picks `"vae"` with `vae_role="decode"`.
  - `"vae_encoder"`: picks `"vae"` with `vae_role="encode"`.
  - `"audio_encoder"` / `"audio_decoder"`: maps to `"vae"` when pipeline has audio VAE.
  """
  if requested == "vae_encoder" and "vae" in components:
    lib, cls_name = _split_lib_class(components["vae"])
    return "vae", lib, cls_name, "encode"
  if requested in ("vae", "vae_decoder") and "vae" in components:
    lib, cls_name = _split_lib_class(components["vae"])
    return "vae", lib, cls_name, "decode"
  if requested == "text" and "text_encoder" in components:
    lib, cls_name = _split_lib_class(components["text_encoder"])
    return "text_encoder", lib, cls_name, "default"
  if requested in ("auto", "audio", "vision"):
    if requested == "auto":
      for pref in ("transformer", "unet", "prior", "controlnet", "vae", "text_encoder"):
        if pref in components and _is_traceable_pipeline_entry(pref, components[pref]):
          lib, cls_name = _split_lib_class(components[pref])
          role: Literal["default", "encode", "decode"] = (
            "decode" if pref == "vae" and is_vae_class_name(cls_name) else "default"
          )
          return pref, lib, cls_name, role
    ordered = list_diffusers_traceable_components(components, expand_vae=False)
    if ordered:
      first = ordered[0]
      lib, cls_name = _split_lib_class(components[first])
      return first, lib, cls_name, "default"
  if requested in components and _is_traceable_pipeline_entry(requested, components[requested]):
    lib, cls_name = _split_lib_class(components[requested])
    return requested, lib, cls_name, "default"

  available = list_diffusers_traceable_components(components, expand_vae=True)
  raise ValueError(
    f"Component '{requested}' not found in Diffusers pipeline. "
    f"Available traceable components: {', '.join(available) or '(none)'}."
  )


def load_diffusers_component_config(
  probe: RepoProbeResult,
  subdir: str,
) -> dict[str, Any]:
  """Reads `<subdir>/config.json` from a local directory or Hugging Face repo."""
  rel_path = f"{subdir}/config.json"
  if probe.local_dir is not None:
    cfg_path = probe.local_dir / subdir / "config.json"
    if not cfg_path.is_file():
      raise FileNotFoundError(f"Missing Diffusers component config: {cfg_path}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
  else:
    data = read_repo_json(probe, rel_path)
    if data is None:
      raise FileNotFoundError(
        f"Missing Diffusers component config '{rel_path}' in '{probe.source}'."
      )
  if not isinstance(data, dict):
    raise TypeError(f"Diffusers component config '{rel_path}' must be a JSON object.")
  return data


def _resolve_diffusers_dtype(cfg_dict: dict[str, Any], dtype_override: str | None) -> torch.dtype:
  raw: Any = dtype_override or cfg_dict.get("torch_dtype") or cfg_dict.get("dtype")
  if isinstance(raw, torch.dtype):
    return raw
  if isinstance(raw, str):
    key = normalize_dtype(raw).lower()
    if key in _DTYPE_MAP:
      return _DTYPE_MAP[key]
  return torch.float32


def plan_diffusers_layer_folding(
  cfg_dict: dict[str, Any],
  cls_name: str,
  *,
  fold_layers: bool = True,
) -> tuple[dict[str, Any], LayerFoldingInfo]:
  """Folds repeated DiT / MMDiT transformer blocks while keeping exact width & parity.

  Handles:
  - Dual-stream MMDiTs (`Flux*`, `HunyuanVideo*`): folds BOTH `num_layers`
    (`transformer_blocks`) and `num_single_layers` (`single_transformer_blocks`)
    using token-prefixed archetypes so each stack scales by its own exact repeat count.
  - `SD3Transformer2DModel`: distinguishes `dual_attention_layers` AND the final
    `context_pre_only=True` layer (`num_layers - 1`), guaranteeing exact param & FLOPs parity.
  - Single-stack DiTs (`Wan*`, `CogVideoX*`, `LTXVideo*`, `Sana*`, `PixArt*`,
    `QwenImage*`, `StableAudioDiTModel`): folds `num_layers -> 1`.
  - Heterogeneous UNet / ControlNet / VAE pyramids: left unfolded (`folded=False`).
  """
  traced = copy.deepcopy(cfg_dict)

  def depth(key: str) -> int:
    value = cfg_dict.get(key)
    if isinstance(value, bool):
      raise TypeError(f"{key} must be a layer count, got {value!r}")
    return value if isinstance(value, int) and value > 0 else 0

  orig_joint = depth("num_layers")
  orig_single = depth("num_single_layers")
  if not orig_joint and not orig_single:
    return traced, LayerFoldingInfo(
      folded=False, original_num_layers=0, traced_num_layers=0, mappings=[]
    )

  # Dual-stream + single-stream MMDiT (FLUX.1, FLUX.2, HunyuanVideo).
  if orig_single:
    orig_total = orig_joint + orig_single
    if not fold_layers or (orig_joint <= 1 and orig_single <= 1):
      mappings: list[LayerGroupMapping] = [
        LayerGroupMapping(
          traced_layer_idx=i,
          archetype="transformer_blocks|joint_attention",
          original_layer_indices=[i],
          repeat_count=1,
        )
        for i in range(orig_joint)
      ]
      mappings.extend(
        LayerGroupMapping(
          traced_layer_idx=i,
          archetype="single_transformer_blocks|single_attention",
          original_layer_indices=[i],
          repeat_count=1,
        )
        for i in range(orig_single)
      )
      return traced, LayerFoldingInfo(
        folded=False,
        original_num_layers=orig_total,
        traced_num_layers=orig_total,
        mappings=mappings,
      )

    mappings = []
    if orig_joint > 0:
      traced["num_layers"] = 1
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="transformer_blocks|joint_attention",
          original_layer_indices=list(range(orig_joint)),
          repeat_count=orig_joint,
        )
      )
    if orig_single > 0:
      traced["num_single_layers"] = 1
      mappings.append(
        LayerGroupMapping(
          traced_layer_idx=0,
          archetype="single_transformer_blocks|single_attention",
          original_layer_indices=list(range(orig_single)),
          repeat_count=orig_single,
        )
      )
    return traced, LayerFoldingInfo(
      folded=True,
      original_num_layers=orig_total,
      traced_num_layers=len(mappings),
      mappings=mappings,
    )

  n = orig_joint

  # SD3 / SD3.5: final layer sets context_pre_only=True (drops text FFN & to_add_out),
  # and `dual_attention_layers` add a secondary self-attention branch on image tokens.
  if cls_name == "SD3Transformer2DModel":
    raw_dual = cfg_dict.get("dual_attention_layers") or ()
    dual_set = {int(x) for x in raw_dual if isinstance(x, int)}
    groups: dict[str, list[int]] = {}
    order: list[str] = []
    for idx in range(n):
      is_dual = idx in dual_set
      is_final = idx == n - 1
      if is_final:
        key = "dual_attention_final" if is_dual else "joint_attention_final"
      else:
        key = "dual_attention" if is_dual else "joint_attention"
      if key not in groups:
        groups[key] = []
        order.append(key)
      groups[key].append(idx)

    if not fold_layers or len(order) >= n:
      mappings = [
        LayerGroupMapping(
          traced_layer_idx=i,
          archetype=(
            ("dual_attention_final" if i in dual_set else "joint_attention_final")
            if i == n - 1
            else ("dual_attention" if i in dual_set else "joint_attention")
          ),
          original_layer_indices=[i],
          repeat_count=1,
        )
        for i in range(n)
      ]
      return traced, LayerFoldingInfo(
        folded=False, original_num_layers=n, traced_num_layers=n, mappings=mappings
      )

    # Ensure the final context_pre_only archetype sits at the last traced index (`len(order) - 1`).
    final_keys = [k for k in order if k.endswith("_final")]
    non_final_keys = [k for k in order if not k.endswith("_final")]
    ordered = [*non_final_keys, *final_keys]
    traced["num_layers"] = len(ordered)
    traced["dual_attention_layers"] = [i for i, k in enumerate(ordered) if k.startswith("dual_")]
    mappings = [
      LayerGroupMapping(
        traced_layer_idx=i,
        archetype=k,
        original_layer_indices=groups[k],
        repeat_count=len(groups[k]),
      )
      for i, k in enumerate(ordered)
    ]
    return traced, LayerFoldingInfo(
      folded=True,
      original_num_layers=n,
      traced_num_layers=len(mappings),
      mappings=mappings,
    )

  # Single-stack uniform DiT (Wan, CogVideoX, LTXVideo, Sana, PixArt, QwenImage, StableAudio).
  if not fold_layers or n == 1:
    mappings = [
      LayerGroupMapping(
        traced_layer_idx=i,
        archetype="dit_block",
        original_layer_indices=[i],
        repeat_count=1,
      )
      for i in range(n)
    ]
    return traced, LayerFoldingInfo(
      folded=False, original_num_layers=n, traced_num_layers=n, mappings=mappings
    )

  traced["num_layers"] = 1
  return traced, LayerFoldingInfo(
    folded=True,
    original_num_layers=n,
    traced_num_layers=1,
    mappings=[
      LayerGroupMapping(
        traced_layer_idx=0,
        archetype="dit_block",
        original_layer_indices=list(range(n)),
        repeat_count=n,
      )
    ],
  )


def instantiate_diffusers_model(
  cls_name: str,
  traced_cfg: dict[str, Any],
  *,
  probe: RepoProbeResult | None = None,
) -> nn.Module:
  """Instantiates a Diffusers `ModelMixin` subclass on `meta` via `from_config`."""
  diffusers_mod = _require_diffusers(probe)
  model_cls = getattr(diffusers_mod, cls_name, None)
  if model_cls is None:
    raise ValueError(
      f"Diffusers class '{cls_name}' is not available in diffusers "
      f"{getattr(diffusers_mod, '__version__', 'unknown')}."
    )
  # Strip Diffusers internal serialization keys not accepted if class checks strictly.
  clean_cfg = {k: v for k, v in traced_cfg.items() if not k.startswith("_")}
  with init_params_on_meta():
    if hasattr(model_cls, "from_config"):
      return model_cls.from_config(clean_cfg).eval()
    return model_cls(**clean_cfg).eval()


def build_diffusers_metadata(
  model_id: str,
  cfg_dict: dict[str, Any],
  cls_name: str,
  component: str,
  resolved_dtype: torch.dtype,
  folding: LayerFoldingInfo,
) -> ModelMetadata:
  """Extracts structured ModelMetadata from a Diffusers component config.json dict."""
  num_heads = cfg_dict.get("num_attention_heads")
  if not isinstance(num_heads, int):
    num_heads = None
  head_dim = cfg_dict.get("attention_head_dim")
  if isinstance(head_dim, (list, tuple)):
    head_dim = int(head_dim[0]) if head_dim and isinstance(head_dim[0], int) else None
  elif not isinstance(head_dim, int):
    head_dim = None

  hidden_size: int | None = None
  if isinstance(num_heads, int) and isinstance(head_dim, int):
    hidden_size = num_heads * head_dim
  elif isinstance(cfg_dict.get("block_out_channels"), list) and cfg_dict["block_out_channels"]:
    last_ch = cfg_dict["block_out_channels"][-1]
    if isinstance(last_ch, int):
      hidden_size = last_ch
  elif isinstance(cfg_dict.get("base_dim"), int):
    hidden_size = int(cfg_dict["base_dim"])

  num_kv_heads = cfg_dict.get("num_key_value_attention_heads")
  if not isinstance(num_kv_heads, int):
    num_kv_heads = num_heads

  ffn_dim = cfg_dict.get("ffn_dim")
  intermediate_size = int(ffn_dim) if isinstance(ffn_dim, int) else None

  num_layers = folding.original_num_layers if folding.original_num_layers > 0 else None
  return ModelMetadata(
    model_id=model_id,
    model_type=cls_name,
    architectures=[cls_name],
    resolved_class=cls_name,
    component=component,
    dtype=normalize_dtype(resolved_dtype),
    hidden_size=hidden_size,
    num_hidden_layers=num_layers,
    num_attention_heads=num_heads,
    num_key_value_heads=num_kv_heads,
    head_dim=head_dim,
    intermediate_size=intermediate_size,
  )


class _ClipTextWrapper(nn.Module):
  """Explicit wrapper for CLIP/SigLIP/T5/LLM text encoders inside Diffusers pipelines."""

  def __init__(self, model: nn.Module, *, accepts_attention_mask: bool) -> None:
    super().__init__()
    self.m = model
    self._accepts_mask = accepts_attention_mask

  def forward(self, input_ids: torch.Tensor, *rest: torch.Tensor) -> torch.Tensor:
    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if self._accepts_mask and rest:
      kwargs["attention_mask"] = rest[0]
    out = self.m(**kwargs)
    for attr in ("text_embeds", "last_hidden_state", "pooler_output", "logits"):
      val = getattr(out, attr, None)
      if isinstance(val, torch.Tensor):
        return val
    return out[0]


def prepare_diffusers_transformers_component(
  cfg_dict: dict[str, Any],
  *,
  model_id: str,
  component: str,
  cls_name: str,
  batch_size: int,
  seq_len: int,
  fold_layers: bool,
  dtype_override: str | None,
  attn_implementation: str,
  trust_remote_code: bool,
) -> PreparedModel:
  """Prepares a `transformers` sub-component (e.g. CLIP/T5/UMT5/Llama) of a Diffusers pipeline."""
  warnings: list[str] = []
  model_type = cfg_dict.get("model_type")
  if not isinstance(model_type, str) or not model_type:
    raise ValueError(
      f"Transformers component '{component}' ({cls_name}) config is missing 'model_type'."
    )
  comp_cfg: PretrainedConfig = AutoConfig.for_model(
    model_type, **{k: v for k, v in cfg_dict.items() if k != "model_type"}
  )
  target_dtype = resolve_config_dtype(comp_cfg, dtype_override=dtype_override)
  traced_cfg, folding = plan_layer_folding(comp_cfg, fold_layers=fold_layers)
  traced_cfg._attn_implementation = (
    "eager" if _is_t5_family_config(traced_cfg) else attn_implementation
  )
  if _get_num_experts(traced_cfg):
    traced_cfg._experts_implementation = "batched_mm"
  traced_cfg.dtype = target_dtype

  exact_cls = getattr(transformers, cls_name, None)
  with init_params_on_meta():
    if exact_cls is not None and isinstance(exact_cls, type) and issubclass(exact_cls, nn.Module):
      try:
        model = exact_cls(traced_cfg).eval()
      except ValueError as exc:
        if "does not support an attention implementation" in str(exc):
          traced_cfg._attn_implementation = "eager"
          model = exact_cls(traced_cfg).eval()
        else:
          raise
    else:
      model = _call_from_config_with_attn_fallback(
        AutoModel, traced_cfg, trust_remote_code=trust_remote_code
      )

  _cast_floating_params_inplace(model, target_dtype)
  traced_count, traced_bytes, full_count, full_bytes, est_quant, param_breakdown = (
    compute_param_stats(model, folding)
  )
  move_buffers_to_meta(model)

  metadata = build_model_metadata(
    model_id=model_id,
    original_config=comp_cfg,
    component=component,
    resolved_dtype=target_dtype,
  )
  if not metadata.architectures:
    metadata.architectures = [cls_name]
  metadata.resolved_class = type(model).__name__

  # Respect fixed max_position_embeddings on CLIP/SigLIP text encoders (e.g. 77).
  max_pos = getattr(traced_cfg, "max_position_embeddings", None)
  eff_seq = min(seq_len, int(max_pos)) if isinstance(max_pos, int) and max_pos > 0 else seq_len
  sig_params = inspect.signature(model.forward).parameters
  accepts_mask = "attention_mask" in sig_params
  input_ids = torch.empty((batch_size, eff_seq), dtype=torch.long, device="meta")
  if accepts_mask:
    mask = torch.empty((batch_size, eff_seq), dtype=torch.long, device="meta")
    example_inputs: tuple[torch.Tensor, ...] = (input_ids, mask)
    input_names = ["input_ids", "attention_mask"]
  else:
    example_inputs = (input_ids,)
    input_names = ["input_ids"]

  if _is_t5_family_config(traced_cfg):
    wrapper: nn.Module = TextEncoderWrapper(model)
    out_name = "last_hidden_state"
  else:
    wrapper = _ClipTextWrapper(model, accepts_attention_mask=accepts_mask)
    out_name = "text_embeds" if cls_name.endswith("WithProjection") else "last_hidden_state"

  return PreparedModel(
    wrapper=wrapper,
    example_inputs=example_inputs,
    input_names=input_names,
    output_names=[out_name],
    metadata=metadata,
    folding=folding,
    traced_param_count=traced_count,
    traced_param_bytes=traced_bytes,
    full_param_count=full_count,
    full_param_bytes=full_bytes,
    estimated_quantized_param_bytes=est_quant,
    warnings=warnings,
    root_config=comp_cfg,
    param_breakdown=param_breakdown,
    buffers=compute_buffer_stats(model, folding),
  )


def _vae_param_submodules(
  model: nn.Module, *, role: Literal["encode", "decode"]
) -> Sequence[nn.Module]:
  subs: list[nn.Module] = []
  names = ("encoder", "quant_conv") if role == "encode" else ("post_quant_conv", "decoder")
  for attr in names:
    sub = getattr(model, attr, None)
    if isinstance(sub, nn.Module):
      subs.append(sub)
  return subs if subs else [model]


def _int_val(val: Any, default: int) -> int:
  if isinstance(val, bool):
    return default
  if isinstance(val, int) and val > 0:
    return val
  if isinstance(val, (list, tuple)) and val and isinstance(val[0], int) and val[0] > 0:
    return int(val[0])
  return default


def _resolve_latent_hw(
  cfg_dict: dict[str, Any],
  *,
  height: int | None,
  width: int | None,
  vae_scale_factor: int = _DEFAULT_VAE_SCALE_FACTOR,
  patch_size: int = 1,
) -> tuple[int, int]:
  """Computes spatial latent (H, W) aligned to `patch_size` from pixel H/W or config."""
  if height is not None or width is not None:
    px_h = height if height is not None else (width or _DEFAULT_IMAGE_SIZE)
    px_w = width if width is not None else (height or _DEFAULT_IMAGE_SIZE)
    lat_h = max(patch_size, math.ceil(px_h / vae_scale_factor))
    lat_w = max(patch_size, math.ceil(px_w / vae_scale_factor))
  else:
    sample_size = cfg_dict.get("sample_size")
    if isinstance(sample_size, (list, tuple)) and len(sample_size) >= 2:
      lat_h = _int_val(sample_size[0], 64)
      lat_w = _int_val(sample_size[1], 64)
    elif isinstance(sample_size, int) and sample_size > 0:
      lat_h = lat_w = sample_size
    else:
      lat_h = lat_w = _DEFAULT_IMAGE_SIZE // vae_scale_factor
  if patch_size > 1:
    lat_h = max(patch_size, (lat_h // patch_size) * patch_size)
    lat_w = max(patch_size, (lat_w // patch_size) * patch_size)
  return lat_h, lat_w


def _unwrap_diffusers_output(out: Any) -> torch.Tensor:
  if isinstance(out, torch.Tensor):
    return out
  if hasattr(out, "sample") and isinstance(out.sample, torch.Tensor):
    return out.sample
  if hasattr(out, "text_hidden_states") and isinstance(out.text_hidden_states, torch.Tensor):
    return out.text_hidden_states
  if hasattr(out, "latent_dist") and hasattr(out.latent_dist, "parameters"):
    return out.latent_dist.parameters
  if isinstance(out, (tuple, list)) and out:
    first = out[0]
    if isinstance(first, torch.Tensor):
      return first
    if hasattr(first, "parameters") and isinstance(first.parameters, torch.Tensor):
      return first.parameters
  raise TypeError(f"Unexpected Diffusers output type: {type(out).__name__}")


class _KwargsForwardWrapper(nn.Module):
  """Minimal tensor-in, tensor-out wrapper dispatching named args + static kwargs."""

  def __init__(
    self,
    model: nn.Module,
    arg_names: Sequence[str],
    *,
    static_kwargs: dict[str, Any] | None = None,
    method: Literal["forward", "encode", "decode"] = "forward",
    added_cond_keys: Sequence[str] = (),
    tuple_outputs: dict[str, tuple[str, str]] | None = None,
    output_index: int | None = None,
  ) -> None:
    super().__init__()
    self.m = model
    self._arg_names = tuple(arg_names)
    self._static_kwargs = dict(static_kwargs or {})
    self._method = method
    self._added_cond_keys = tuple(added_cond_keys)
    self._tuple_outputs = dict(tuple_outputs or {})
    self._output_index = output_index

  def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
    bound = dict(zip(self._arg_names, tensors, strict=True))
    kwargs: dict[str, Any] = dict(self._static_kwargs)
    if self._added_cond_keys:
      added: dict[str, Any] = dict(kwargs.get("added_cond_kwargs") or {})
      for k in self._added_cond_keys:
        added[k] = bound.pop(k)
      kwargs["added_cond_kwargs"] = added
    for target_kw, (first_k, second_k) in self._tuple_outputs.items():
      kwargs[target_kw] = (bound.pop(first_k), bound.pop(second_k))
    kwargs.update(bound)
    fn = self.m if self._method == "forward" else getattr(self.m, self._method, None)
    if not callable(fn):
      raise TypeError(f"Diffusers {self._method} must be callable")
    out = fn(**kwargs)
    if self._output_index is not None and isinstance(out, (tuple, list)):
      return _unwrap_diffusers_output(out[self._output_index])
    return _unwrap_diffusers_output(out)


def _vae_spatial_scale(cfg_dict: dict[str, Any]) -> int:
  ratio = cfg_dict.get("spatial_compression_ratio")
  if isinstance(ratio, int) and ratio > 0:
    return ratio
  down = cfg_dict.get("down_block_types")
  if isinstance(down, (list, tuple)) and len(down) > 1:
    return 1 << (len(down) - 1)
  ch = cfg_dict.get("block_out_channels")
  if isinstance(ch, (list, tuple)) and len(ch) > 1:
    return 1 << (len(ch) - 1)
  return _DEFAULT_VAE_SCALE_FACTOR


def _build_image_vae_wrapper(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  *,
  vae_role: Literal["encode", "decode"],
  batch_size: int,
  height: int | None,
  width: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  scale = _vae_spatial_scale(cfg_dict)
  if height is not None or width is not None:
    px_h = height if height is not None else (width or 256)
    px_w = width if width is not None else (height or 256)
  else:
    raw_sz = cfg_dict.get("sample_size")
    px_h = px_w = _int_val(raw_sz, 256)
    # Guard against tiny latent-scale sample_size values; keep pixel grid divisible by scale.
    px_h = max(scale * 4, (px_h // scale) * scale)
    px_w = max(scale * 4, (px_w // scale) * scale)
  lat_h = max(1, math.ceil(px_h / scale))
  lat_w = max(1, math.ceil(px_w / scale))
  if vae_role == "encode":
    in_ch = _int_val(cfg_dict.get("in_channels"), 3)
    sample = torch.empty(
      (batch_size, in_ch, lat_h * scale, lat_w * scale),
      dtype=target_dtype,
      device="meta",
    )
    return (
      _KwargsForwardWrapper(model, ["x"], static_kwargs={"return_dict": False}, method="encode"),
      (sample,),
      ["sample"],
      ["latent_dist_params"],
    )
  lat_ch = _int_val(cfg_dict.get("latent_channels"), 4)
  latents = torch.empty((batch_size, lat_ch, lat_h, lat_w), dtype=target_dtype, device="meta")
  return (
    _KwargsForwardWrapper(model, ["z"], static_kwargs={"return_dict": False}, method="decode"),
    (latents,),
    ["latent_sample"],
    ["sample"],
  )


def _build_unet2d_wrapper(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  *,
  batch_size: int,
  seq_len: int,
  height: int | None,
  width: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  in_ch = _int_val(cfg_dict.get("in_channels"), 4)
  lat_h, lat_w = _resolve_latent_hw(cfg_dict, height=height, width=width)
  sample = torch.empty((batch_size, in_ch, lat_h, lat_w), dtype=target_dtype, device="meta")
  timestep = torch.empty((batch_size,), dtype=torch.long, device="meta")

  raw_cross = cfg_dict.get("cross_attention_dim")
  # AudioLDM passes a heterogeneous per-block cross_attention_dim list matching block_out_channels
  # and runs pure self-attention with encoder_hidden_states=None (conditioned via class_labels).
  per_block_self_attn = (
    isinstance(raw_cross, (list, tuple))
    and len({int(x) for x in raw_cross if isinstance(x, int)}) > 1
  )
  static_kw: dict[str, Any] = {"return_dict": False}
  if raw_cross is None or per_block_self_attn:
    arg_names = ["sample", "timestep"]
    inputs: list[torch.Tensor] = [sample, timestep]
    static_kw["encoder_hidden_states"] = None
  else:
    cross_dim = _int_val(raw_cross, 768)
    enc_states = torch.empty((batch_size, seq_len, cross_dim), dtype=target_dtype, device="meta")
    arg_names = ["sample", "timestep", "encoder_hidden_states"]
    inputs = [sample, timestep, enc_states]
  added_cond_keys: list[str] = []

  class_embed = cfg_dict.get("class_embed_type")
  if class_embed in ("projection", "simple_projection"):
    proj_dim = _int_val(cfg_dict.get("projection_class_embeddings_input_dim"), 512)
    arg_names.append("class_labels")
    inputs.append(torch.empty((batch_size, proj_dim), dtype=target_dtype, device="meta"))
  elif class_embed == "timestep" or (
    isinstance(cfg_dict.get("num_class_embeds"), int) and cfg_dict["num_class_embeds"] > 0
  ):
    arg_names.append("class_labels")
    inputs.append(torch.empty((batch_size,), dtype=torch.long, device="meta"))

  if cfg_dict.get("addition_embed_type") == "text_time":
    add_time_dim = _int_val(cfg_dict.get("addition_time_embed_dim"), 256)
    proj_in_dim = _int_val(cfg_dict.get("projection_class_embeddings_input_dim"), 2816)
    time_id_count = 6
    text_emb_dim = proj_in_dim - time_id_count * add_time_dim
    if text_emb_dim <= 0:
      time_id_count = 5
      text_emb_dim = max(1, proj_in_dim - time_id_count * add_time_dim)
    arg_names.extend(["text_embeds", "time_ids"])
    added_cond_keys.extend(["text_embeds", "time_ids"])
    inputs.append(torch.empty((batch_size, text_emb_dim), dtype=target_dtype, device="meta"))
    inputs.append(torch.empty((batch_size, time_id_count), dtype=target_dtype, device="meta"))

  return (
    _KwargsForwardWrapper(
      model,
      arg_names,
      static_kwargs=static_kw,
      added_cond_keys=added_cond_keys,
    ),
    tuple(inputs),
    arg_names,
    ["sample"],
  )


def _build_controlnet_wrapper(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  *,
  batch_size: int,
  seq_len: int,
  height: int | None,
  width: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  in_ch = _int_val(cfg_dict.get("in_channels"), 4)
  cond_ch = _int_val(cfg_dict.get("conditioning_channels"), 3)
  cond_blocks = cfg_dict.get("conditioning_embedding_out_channels")
  cond_scale = (
    1 << (len(cond_blocks) - 1)
    if isinstance(cond_blocks, (list, tuple)) and len(cond_blocks) > 1
    else _DEFAULT_VAE_SCALE_FACTOR
  )
  lat_h, lat_w = _resolve_latent_hw(cfg_dict, height=height, width=width)
  cross_dim = _int_val(cfg_dict.get("cross_attention_dim"), 768)
  sample = torch.empty((batch_size, in_ch, lat_h, lat_w), dtype=target_dtype, device="meta")
  timestep = torch.empty((batch_size,), dtype=torch.long, device="meta")
  enc_states = torch.empty((batch_size, seq_len, cross_dim), dtype=target_dtype, device="meta")
  cond_img = torch.empty(
    (batch_size, cond_ch, lat_h * cond_scale, lat_w * cond_scale),
    dtype=target_dtype,
    device="meta",
  )
  arg_names = ["sample", "timestep", "encoder_hidden_states", "controlnet_cond"]
  return (
    _KwargsForwardWrapper(
      model,
      arg_names,
      static_kwargs={"return_dict": False},
      output_index=1,
    ),
    (sample, timestep, enc_states, cond_img),
    arg_names,
    ["mid_block_res_sample"],
  )


def _build_image_dit_wrapper(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  cls_name: str,
  *,
  batch_size: int,
  seq_len: int,
  height: int | None,
  width: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]] | None:
  if cls_name == "SD3Transformer2DModel":
    patch = _int_val(cfg_dict.get("patch_size"), 2)
    in_ch = _int_val(cfg_dict.get("in_channels"), 16)
    joint_dim = _int_val(cfg_dict.get("joint_attention_dim"), 4096)
    pooled_dim = _int_val(cfg_dict.get("pooled_projection_dim"), 2048)
    lat_h, lat_w = _resolve_latent_hw(cfg_dict, height=height, width=width, patch_size=patch)
    arg_names = [
      "hidden_states",
      "encoder_hidden_states",
      "pooled_projections",
      "timestep",
    ]
    inputs = (
      torch.empty((batch_size, in_ch, lat_h, lat_w), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, joint_dim), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, pooled_dim), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
    )
    return (
      _KwargsForwardWrapper(model, arg_names, static_kwargs={"return_dict": False}),
      inputs,
      arg_names,
      ["sample"],
    )

  if cls_name in ("FluxTransformer2DModel", "Flux2Transformer2DModel"):
    in_ch = _int_val(cfg_dict.get("in_channels"), 64)
    joint_dim = _int_val(cfg_dict.get("joint_attention_dim"), 4096)
    axes_dims = cfg_dict.get("axes_dims_rope")
    n_axes = len(axes_dims) if isinstance(axes_dims, (list, tuple)) and axes_dims else 3
    # FLUX packs 2x2 latent patches (effective pixel stride = 16).
    packed_h, packed_w = _resolve_latent_hw(
      cfg_dict,
      height=height,
      width=width,
      vae_scale_factor=16,
      patch_size=1,
    )
    if height is None and width is None and "sample_size" not in cfg_dict:
      packed_h = packed_w = 64
    img_seq = packed_h * packed_w
    arg_names = ["hidden_states", "encoder_hidden_states"]
    inputs_list: list[torch.Tensor] = [
      torch.empty((batch_size, img_seq, in_ch), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, joint_dim), dtype=target_dtype, device="meta"),
    ]
    if cls_name == "FluxTransformer2DModel":
      pooled_dim = _int_val(cfg_dict.get("pooled_projection_dim"), 768)
      arg_names.append("pooled_projections")
      inputs_list.append(torch.empty((batch_size, pooled_dim), dtype=target_dtype, device="meta"))
    arg_names.append("timestep")
    inputs_list.append(torch.empty((batch_size,), dtype=target_dtype, device="meta"))
    if cfg_dict.get("guidance_embeds", False):
      arg_names.append("guidance")
      inputs_list.append(torch.empty((batch_size,), dtype=target_dtype, device="meta"))
    arg_names.extend(["img_ids", "txt_ids"])
    inputs_list.append(torch.empty((img_seq, n_axes), dtype=target_dtype, device="meta"))
    inputs_list.append(torch.empty((seq_len, n_axes), dtype=target_dtype, device="meta"))
    return (
      _KwargsForwardWrapper(model, arg_names, static_kwargs={"return_dict": False}),
      tuple(inputs_list),
      arg_names,
      ["sample"],
    )

  if cls_name == "SanaTransformer2DModel":
    patch = _int_val(cfg_dict.get("patch_size"), 1)
    in_ch = _int_val(cfg_dict.get("in_channels"), 32)
    cap_ch = _int_val(cfg_dict.get("caption_channels", cfg_dict.get("cross_attention_dim")), 2304)
    lat_h, lat_w = _resolve_latent_hw(
      cfg_dict, height=height, width=width, vae_scale_factor=32, patch_size=patch
    )
    arg_names = ["hidden_states", "encoder_hidden_states", "timestep"]
    inputs_sana: list[torch.Tensor] = [
      torch.empty((batch_size, in_ch, lat_h, lat_w), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, cap_ch), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
    ]
    if cfg_dict.get("guidance_embeds", False):
      arg_names.append("guidance")
      inputs_sana.append(torch.empty((batch_size,), dtype=target_dtype, device="meta"))
    return (
      _KwargsForwardWrapper(model, arg_names, static_kwargs={"return_dict": False}),
      tuple(inputs_sana),
      arg_names,
      ["sample"],
    )

  if cls_name == "PixArtTransformer2DModel":
    patch = _int_val(cfg_dict.get("patch_size"), 2)
    in_ch = _int_val(cfg_dict.get("in_channels"), 4)
    cap_ch = _int_val(cfg_dict.get("caption_channels", cfg_dict.get("cross_attention_dim")), 4096)
    lat_h, lat_w = _resolve_latent_hw(cfg_dict, height=height, width=width, patch_size=patch)
    arg_names = ["hidden_states", "encoder_hidden_states", "timestep"]
    inputs_pix = [
      torch.empty((batch_size, in_ch, lat_h, lat_w), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, cap_ch), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
    ]
    # The model resolves an omitted flag from sample_size. Sigma can override it.
    size_keys = ("resolution", "aspect_ratio") if model.use_additional_conditions else ()
    if size_keys:
      arg_names.extend(size_keys)
      inputs_pix.append(torch.empty((batch_size, 2), dtype=target_dtype, device="meta"))
      inputs_pix.append(torch.empty((batch_size, 1), dtype=target_dtype, device="meta"))
    return (
      _KwargsForwardWrapper(
        model,
        arg_names,
        static_kwargs={"return_dict": False},
        added_cond_keys=size_keys,
      ),
      tuple(inputs_pix),
      arg_names,
      ["sample"],
    )

  if cls_name == "QwenImageTransformer2DModel":
    in_ch = _int_val(cfg_dict.get("in_channels"), 64)
    joint_dim = _int_val(cfg_dict.get("joint_attention_dim"), 3584)
    packed_h, packed_w = _resolve_latent_hw(
      cfg_dict, height=height, width=width, vae_scale_factor=16, patch_size=1
    )
    if height is None and width is None and "sample_size" not in cfg_dict:
      packed_h = packed_w = 32
    img_seq = packed_h * packed_w
    arg_names = [
      "hidden_states",
      "encoder_hidden_states",
      "encoder_hidden_states_mask",
      "timestep",
    ]
    inputs_qi: list[torch.Tensor] = [
      torch.empty((batch_size, img_seq, in_ch), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, joint_dim), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len), dtype=torch.bool, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
    ]
    if cfg_dict.get("guidance_embeds", False):
      arg_names.append("guidance")
      inputs_qi.append(torch.empty((batch_size,), dtype=target_dtype, device="meta"))
    return (
      _KwargsForwardWrapper(
        model,
        arg_names,
        static_kwargs={
          "return_dict": False,
          "img_shapes": [(1, packed_h, packed_w)] * batch_size,
        },
      ),
      tuple(inputs_qi),
      arg_names,
      ["sample"],
    )

  return None


_VIDEO_VAE_CLASSES: frozenset[str] = frozenset(
  {
    "AutoencoderKLWan",
    "AutoencoderKLCogVideoX",
    "AutoencoderKLHunyuanVideo",
    "AutoencoderKLLTXVideo",
    "AutoencoderKLMochi",
    "AutoencoderKLAllegro",
    "AutoencoderKLCosmos",
  }
)


def _resolve_video_latent_thw(
  cfg_dict: dict[str, Any],
  *,
  num_frames: int | None,
  height: int | None,
  width: int | None,
  spatial_scale: int = _DEFAULT_VAE_SCALE_FACTOR,
  temporal_scale: int = 4,
  patch_t: int = 1,
  patch_h: int = 1,
  patch_w: int = 1,
  default_lat_t: int = 2,
  default_lat_hw: int = 16,
) -> tuple[int, int, int]:
  if num_frames is not None and num_frames > 0:
    lat_t = max(patch_t, (num_frames - 1) // temporal_scale + 1)
  else:
    raw_frames = cfg_dict.get("sample_frames")
    if isinstance(raw_frames, int) and raw_frames > 0:
      lat_t = max(patch_t, (raw_frames - 1) // temporal_scale + 1)
    else:
      lat_t = max(patch_t, default_lat_t)
  if patch_t > 1:
    lat_t = max(patch_t, (lat_t // patch_t) * patch_t)

  if height is not None or width is not None:
    px_h = height if height is not None else (width or default_lat_hw * spatial_scale)
    px_w = width if width is not None else (height or default_lat_hw * spatial_scale)
    lat_h = max(patch_h, math.ceil(px_h / spatial_scale))
    lat_w = max(patch_w, math.ceil(px_w / spatial_scale))
  else:
    raw_h = cfg_dict.get("sample_height")
    raw_w = cfg_dict.get("sample_width")
    lat_h = _int_val(raw_h, default_lat_hw)
    lat_w = _int_val(raw_w, default_lat_hw)
  if patch_h > 1:
    lat_h = max(patch_h, (lat_h // patch_h) * patch_h)
  if patch_w > 1:
    lat_w = max(patch_w, (lat_w // patch_w) * patch_w)
  return lat_t, lat_h, lat_w


def _wan_temporal_scale(config: dict[str, Any]) -> int:
  flags = config.get("temperal_downsample")
  return 1 << sum(bool(flag) for flag in flags) if isinstance(flags, (list, tuple)) else 4


def _build_video_vae_wrapper(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  cls_name: str,
  *,
  vae_role: Literal["encode", "decode"],
  batch_size: int,
  height: int | None,
  width: int | None,
  num_frames: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  if cls_name == "AutoencoderKLWan":
    dim_mult = cfg_dict.get("dim_mult")
    s_scale = (
      1 << max(1, len(dim_mult) - 1) if isinstance(dim_mult, (list, tuple)) and dim_mult else 8
    )
    t_scale = _wan_temporal_scale(cfg_dict)
    lat_ch = _int_val(cfg_dict.get("z_dim"), 16)
    in_ch = 3
  elif cls_name == "AutoencoderKLLTXVideo":
    s_scale = _int_val(cfg_dict.get("spatial_compression_ratio"), 32)
    t_scale = _int_val(cfg_dict.get("temporal_compression_ratio"), 8)
    lat_ch = _int_val(cfg_dict.get("latent_channels"), 128)
    in_ch = _int_val(cfg_dict.get("in_channels"), 3)
  else:
    s_scale = _vae_spatial_scale(cfg_dict)
    t_scale = _int_val(cfg_dict.get("temporal_compression_ratio"), 4)
    lat_ch = _int_val(cfg_dict.get("latent_channels"), 16)
    in_ch = _int_val(cfg_dict.get("in_channels"), 3)

  # Video VAE configs (e.g. AutoencoderKLCogVideoX) store sample_height/sample_width
  # in pixel space rather than latent space (unlike DiT transformer configs).
  eff_h = height
  eff_w = width
  if eff_h is None and eff_w is None:
    raw_h = cfg_dict.get("sample_height")
    raw_w = cfg_dict.get("sample_width")
    if isinstance(raw_h, int) and raw_h > 0:
      eff_h = raw_h
    if isinstance(raw_w, int) and raw_w > 0:
      eff_w = raw_w

  lat_t, lat_h, lat_w = _resolve_video_latent_thw(
    cfg_dict,
    num_frames=num_frames,
    height=eff_h,
    width=eff_w,
    spatial_scale=s_scale,
    temporal_scale=t_scale,
    default_lat_t=2,
    default_lat_hw=8,
  )
  if vae_role == "encode":
    px_t = (lat_t - 1) * t_scale + 1
    sample = torch.empty(
      (batch_size, in_ch, px_t, lat_h * s_scale, lat_w * s_scale),
      dtype=target_dtype,
      device="meta",
    )
    return (
      _KwargsForwardWrapper(model, ["x"], static_kwargs={"return_dict": False}, method="encode"),
      (sample,),
      ["sample"],
      ["latent_dist_params"],
    )

  latents = torch.empty(
    (batch_size, lat_ch, lat_t, lat_h, lat_w), dtype=target_dtype, device="meta"
  )
  arg_names = ["z"]
  in_tensors: list[torch.Tensor] = [latents]
  if cls_name == "AutoencoderKLLTXVideo" and cfg_dict.get("timestep_conditioning", False):
    arg_names.append("temb")
    in_tensors.append(torch.empty((batch_size,), dtype=target_dtype, device="meta"))
  return (
    _KwargsForwardWrapper(model, arg_names, static_kwargs={"return_dict": False}, method="decode"),
    tuple(in_tensors),
    ["latent_sample", *arg_names[1:]],
    ["sample"],
  )


def _build_oobleck_vae_wrapper(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  *,
  vae_role: Literal["encode", "decode"],
  batch_size: int,
  num_frames: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  ratios = cfg_dict.get("downsampling_ratios")
  hop = (
    max(1, math.prod(int(r) for r in ratios if isinstance(r, int) and r > 0))
    if isinstance(ratios, (list, tuple)) and ratios
    else 2048
  )
  lat_len = num_frames if isinstance(num_frames, int) and num_frames > 0 else 32
  if vae_role == "encode":
    audio_ch = _int_val(cfg_dict.get("audio_channels"), 2)
    sample = torch.empty((batch_size, audio_ch, lat_len * hop), dtype=target_dtype, device="meta")
    return (
      _KwargsForwardWrapper(model, ["x"], static_kwargs={"return_dict": False}, method="encode"),
      (sample,),
      ["sample"],
      ["latent_dist_params"],
    )
  lat_ch = _int_val(cfg_dict.get("decoder_input_channels"), 64)
  latents = torch.empty((batch_size, lat_ch, lat_len), dtype=target_dtype, device="meta")
  return (
    _KwargsForwardWrapper(model, ["z"], static_kwargs={"return_dict": False}, method="decode"),
    (latents,),
    ["latent_sample"],
    ["sample"],
  )


def _build_video_and_audio_dit_wrapper(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  cls_name: str,
  *,
  batch_size: int,
  seq_len: int,
  height: int | None,
  width: int | None,
  num_frames: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]] | None:
  if cls_name == "WanTransformer3DModel":
    raw_patch = cfg_dict.get("patch_size", (1, 2, 2))
    if isinstance(raw_patch, (list, tuple)) and len(raw_patch) == 3:
      pt, ph, pw = int(raw_patch[0]), int(raw_patch[1]), int(raw_patch[2])
    else:
      pt, ph, pw = 1, _int_val(raw_patch, 2), _int_val(raw_patch, 2)
    in_ch = _int_val(cfg_dict.get("in_channels"), 16)
    text_dim = _int_val(cfg_dict.get("text_dim"), 4096)
    lat_t, lat_h, lat_w = _resolve_video_latent_thw(
      cfg_dict,
      num_frames=num_frames,
      height=height,
      width=width,
      patch_t=pt,
      patch_h=ph,
      patch_w=pw,
      default_lat_t=2,
      default_lat_hw=16,
    )
    arg_names = ["hidden_states", "timestep", "encoder_hidden_states"]
    inputs_list: list[torch.Tensor] = [
      torch.empty((batch_size, in_ch, lat_t, lat_h, lat_w), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=torch.long, device="meta"),
      torch.empty((batch_size, seq_len, text_dim), dtype=target_dtype, device="meta"),
    ]
    config: Any = model.config
    for key in ("image_dim", "added_kv_proj_dim", "pos_embed_seq_len"):
      if cfg_dict.get(key) != config.get(key):
        raise ValueError(f"Wan effective {key} differs from the requested configuration.")
    image_dim = config.get("image_dim")
    added_dim = config.get("added_kv_proj_dim")
    positions = config.get("pos_embed_seq_len")
    if added_dim is not None:
      if image_dim is None:
        raise ValueError("Wan added K/V projections require image_dim.")
      if added_dim != config.num_attention_heads * config.attention_head_dim:
        raise ValueError("Wan added_kv_proj_dim must equal the projected image width.")
      # WanAttnProcessor reserves the final 512 positions for text. Any
      # other length silently moves tokens across the two K/V branches.
      if seq_len != 512:
        raise ValueError(
          "Wan with added image K/V requires exactly 512 text tokens (--seq-len 512)."
        )
    if image_dim is not None:
      rows, tokens = batch_size, 16
      if positions is not None:
        # WanImageEmbedding joins each consecutive first/last frame pair.
        rows, tokens = 2 * batch_size, positions // 2
      arg_names.append("encoder_hidden_states_image")
      inputs_list.append(torch.empty((rows, tokens, image_dim), dtype=target_dtype, device="meta"))
    return (
      _KwargsForwardWrapper(model, arg_names, static_kwargs={"return_dict": False}),
      tuple(inputs_list),
      arg_names,
      ["sample"],
    )

  if cls_name == "CogVideoXTransformer3DModel":
    ph = pw = _int_val(cfg_dict.get("patch_size"), 2)
    pt = _int_val(cfg_dict.get("patch_size_t"), 1)
    in_ch = _int_val(cfg_dict.get("in_channels"), 16)
    text_dim = _int_val(cfg_dict.get("text_embed_dim"), 4096)
    head_dim = _int_val(cfg_dict.get("attention_head_dim"), 64)
    t_ratio = _int_val(cfg_dict.get("temporal_compression_ratio"), 4)
    lat_t, lat_h, lat_w = _resolve_video_latent_thw(
      cfg_dict,
      num_frames=num_frames,
      height=height,
      width=width,
      temporal_scale=t_ratio,
      patch_t=pt,
      patch_h=ph,
      patch_w=pw,
      default_lat_t=2,
      default_lat_hw=8,
    )
    max_txt = cfg_dict.get("max_text_seq_length")
    eff_seq = min(seq_len, int(max_txt)) if isinstance(max_txt, int) and max_txt > 0 else seq_len
    # CogVideoX expects [B, T, C, H, W].
    arg_names = ["hidden_states", "encoder_hidden_states", "timestep"]
    inputs_cog: list[torch.Tensor] = [
      torch.empty((batch_size, lat_t, in_ch, lat_h, lat_w), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, eff_seq, text_dim), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=torch.long, device="meta"),
    ]
    if isinstance(cfg_dict.get("ofs_embed_dim"), int) and cfg_dict["ofs_embed_dim"] > 0:
      arg_names.append("ofs")
      inputs_cog.append(torch.empty((batch_size,), dtype=target_dtype, device="meta"))
    tuple_outputs: dict[str, tuple[str, str]] = {}
    if cfg_dict.get("use_rotary_positional_embeddings", False):
      vid_tokens = (lat_t // pt) * (lat_h // ph) * (lat_w // pw)
      arg_names.extend(["rope_cos", "rope_sin"])
      inputs_cog.append(torch.empty((vid_tokens, head_dim), dtype=target_dtype, device="meta"))
      inputs_cog.append(torch.empty((vid_tokens, head_dim), dtype=target_dtype, device="meta"))
      tuple_outputs["image_rotary_emb"] = ("rope_cos", "rope_sin")
    return (
      _KwargsForwardWrapper(
        model,
        arg_names,
        static_kwargs={"return_dict": False},
        tuple_outputs=tuple_outputs,
      ),
      tuple(inputs_cog),
      arg_names,
      ["sample"],
    )

  if cls_name == "HunyuanVideoTransformer3DModel":
    ph = pw = _int_val(cfg_dict.get("patch_size"), 2)
    pt = _int_val(cfg_dict.get("patch_size_t"), 1)
    in_ch = _int_val(cfg_dict.get("in_channels"), 16)
    text_dim = _int_val(cfg_dict.get("text_embed_dim"), 4096)
    pooled_dim = _int_val(cfg_dict.get("pooled_projection_dim"), 768)
    lat_t, lat_h, lat_w = _resolve_video_latent_thw(
      cfg_dict,
      num_frames=num_frames,
      height=height,
      width=width,
      patch_t=pt,
      patch_h=ph,
      patch_w=pw,
      default_lat_t=2,
      default_lat_hw=8,
    )
    arg_names = [
      "hidden_states",
      "timestep",
      "encoder_hidden_states",
      "encoder_attention_mask",
      "pooled_projections",
    ]
    inputs_hy: list[torch.Tensor] = [
      torch.empty((batch_size, in_ch, lat_t, lat_h, lat_w), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, text_dim), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len), dtype=torch.long, device="meta"),
      torch.empty((batch_size, pooled_dim), dtype=target_dtype, device="meta"),
    ]
    if cfg_dict.get("guidance_embeds", False):
      arg_names.append("guidance")
      inputs_hy.append(torch.empty((batch_size,), dtype=target_dtype, device="meta"))
    return (
      _KwargsForwardWrapper(model, arg_names, static_kwargs={"return_dict": False}),
      tuple(inputs_hy),
      arg_names,
      ["sample"],
    )

  if cls_name == "LTXVideoTransformer3DModel":
    in_ch = _int_val(cfg_dict.get("in_channels"), 128)
    cap_ch = _int_val(cfg_dict.get("caption_channels"), 4096)
    lat_t, lat_h, lat_w = _resolve_video_latent_thw(
      cfg_dict,
      num_frames=num_frames,
      height=height,
      width=width,
      spatial_scale=32,
      temporal_scale=8,
      default_lat_t=2,
      default_lat_hw=4,
    )
    packed_seq = lat_t * lat_h * lat_w
    arg_names = [
      "hidden_states",
      "encoder_hidden_states",
      "timestep",
      "encoder_attention_mask",
    ]
    inputs_ltx = (
      torch.empty((batch_size, packed_seq, in_ch), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, cap_ch), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len), dtype=torch.long, device="meta"),
    )
    return (
      _KwargsForwardWrapper(
        model,
        arg_names,
        static_kwargs={
          "return_dict": False,
          "num_frames": lat_t,
          "height": lat_h,
          "width": lat_w,
        },
      ),
      inputs_ltx,
      arg_names,
      ["sample"],
    )

  if cls_name == "StableAudioDiTModel":
    audio_cfg: Any = model.config

    def input_size(name: str) -> int:
      size = audio_cfg.get(name)
      if name in cfg_dict and cfg_dict[name] != size:
        raise ValueError(f"Stable Audio effective {name} differs from the requested configuration.")
      # Stable Audio Open serializes its latent length as 1024.0.
      if name == "sample_size" and isinstance(size, float) and size.is_integer():
        size = int(size)
      if type(size) is not int or size <= 0:
        raise ValueError(f"Stable Audio {name} must be a positive integer.")
      return size

    audio_len = input_size("sample_size")
    if num_frames is not None:
      if type(num_frames) is not int or num_frames <= 0:
        raise ValueError("Stable Audio num_frames must be a positive integer.")
      audio_len = num_frames
    in_ch = input_size("in_channels")
    cross_in = input_size("cross_attention_input_dim")
    global_in = input_size("global_states_input_dim")
    arg_names = [
      "hidden_states",
      "timestep",
      "encoder_hidden_states",
      "global_hidden_states",
    ]
    inputs_sa = (
      torch.empty((batch_size, in_ch, audio_len), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, seq_len, cross_in), dtype=target_dtype, device="meta"),
      torch.empty((batch_size, 1, global_in), dtype=target_dtype, device="meta"),
    )
    return (
      _KwargsForwardWrapper(model, arg_names, static_kwargs={"return_dict": False}),
      inputs_sa,
      arg_names,
      ["sample"],
    )

  if cls_name == "StableAudioProjectionModel":
    text_dim = cfg_dict["text_encoder_dim"]
    arg_names = ["text_hidden_states", "start_seconds", "end_seconds"]
    inputs_sp = (
      torch.empty((batch_size, seq_len, text_dim), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
      torch.empty((batch_size,), dtype=target_dtype, device="meta"),
    )
    # The native forward already takes these three positional tensors in order.
    # Keep its structured result so both duration branches reach the graph boundary.
    return (
      model,
      inputs_sp,
      arg_names,
      ["text_hidden_states", "seconds_start_hidden_states", "seconds_end_hidden_states"],
    )

  return None


def _build_diffusers_wrapper_and_inputs(
  model: nn.Module,
  cfg_dict: dict[str, Any],
  cls_name: str,
  *,
  vae_role: Literal["default", "encode", "decode"],
  batch_size: int,
  seq_len: int,
  height: int | None,
  width: int | None,
  num_frames: int | None,
  target_dtype: torch.dtype,
) -> tuple[nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
  if cls_name == "UNet2DConditionModel":
    return _build_unet2d_wrapper(
      model,
      cfg_dict,
      batch_size=batch_size,
      seq_len=seq_len,
      height=height,
      width=width,
      target_dtype=target_dtype,
    )
  if cls_name == "ControlNetModel":
    return _build_controlnet_wrapper(
      model,
      cfg_dict,
      batch_size=batch_size,
      seq_len=seq_len,
      height=height,
      width=width,
      target_dtype=target_dtype,
    )
  if cls_name == "AutoencoderOobleck":
    role_oob: Literal["encode", "decode"] = "encode" if vae_role == "encode" else "decode"
    return _build_oobleck_vae_wrapper(
      model,
      cfg_dict,
      vae_role=role_oob,
      batch_size=batch_size,
      num_frames=num_frames,
      target_dtype=target_dtype,
    )
  if cls_name in _VIDEO_VAE_CLASSES:
    role_v: Literal["encode", "decode"] = "encode" if vae_role == "encode" else "decode"
    return _build_video_vae_wrapper(
      model,
      cfg_dict,
      cls_name,
      vae_role=role_v,
      batch_size=batch_size,
      height=height,
      width=width,
      num_frames=num_frames,
      target_dtype=target_dtype,
    )
  if vae_role in ("encode", "decode") or is_vae_class_name(cls_name):
    role: Literal["encode", "decode"] = "encode" if vae_role == "encode" else "decode"
    return _build_image_vae_wrapper(
      model,
      cfg_dict,
      vae_role=role,
      batch_size=batch_size,
      height=height,
      width=width,
      target_dtype=target_dtype,
    )

  for builder in (_build_image_dit_wrapper,):
    dit_result = builder(
      model,
      cfg_dict,
      cls_name,
      batch_size=batch_size,
      seq_len=seq_len,
      height=height,
      width=width,
      target_dtype=target_dtype,
    )
    if dit_result is not None:
      return dit_result

  vid_aud = _build_video_and_audio_dit_wrapper(
    model,
    cfg_dict,
    cls_name,
    batch_size=batch_size,
    seq_len=seq_len,
    height=height,
    width=width,
    num_frames=num_frames,
    target_dtype=target_dtype,
  )
  if vid_aud is not None:
    return vid_aud

  raise ValueError(f"Unsupported Diffusers component class '{cls_name}' (role={vae_role}).")


def prepare_diffusers_model(
  probe: RepoProbeResult,
  *,
  component: str = "auto",
  batch_size: int = 1,
  seq_len: int = 16,
  fold_layers: bool = True,
  dtype_override: str | None = None,
  attn_implementation: str = "sdpa",
  trust_remote_code: bool = False,
  height: int | None = None,
  width: int | None = None,
  num_frames: int | None = None,
) -> tuple[PreparedModel, str]:
  """Loads one Diffusers pipeline sub-component on `meta` and returns `(PreparedModel, subdir)`."""
  _require_diffusers(probe)
  model_id = probe.local_dir.name if probe.local_dir is not None else probe.source
  subdir, lib, cls_name, vae_role = resolve_diffusers_component_target(
    probe.diffusers_components, component
  )
  cfg_dict = load_diffusers_component_config(probe, subdir)

  if vae_role == "encode":
    resolved_comp = "vae_encoder"
  elif vae_role == "decode":
    resolved_comp = "vae_decoder"
  else:
    resolved_comp = subdir

  if lib == "transformers":
    prep = prepare_diffusers_transformers_component(
      cfg_dict,
      model_id=model_id,
      component=resolved_comp,
      cls_name=cls_name,
      batch_size=batch_size,
      seq_len=seq_len,
      fold_layers=fold_layers,
      dtype_override=dtype_override,
      attn_implementation=attn_implementation,
      trust_remote_code=trust_remote_code,
    )
    return prep, subdir

  return (
    prepare_diffusers_config_dict(
      cfg_dict,
      cls_name=cls_name,
      model_id=model_id,
      component=resolved_comp,
      vae_role=vae_role,
      batch_size=batch_size,
      seq_len=seq_len,
      fold_layers=fold_layers,
      dtype_override=dtype_override,
      height=height,
      width=width,
      num_frames=num_frames,
      probe=probe,
    ),
    subdir,
  )


def prepare_diffusers_config_dict(
  cfg_dict: dict[str, Any],
  *,
  cls_name: str,
  model_id: str | None = None,
  component: str = "transformer",
  vae_role: Literal["default", "encode", "decode"] = "default",
  batch_size: int = 1,
  seq_len: int = 16,
  fold_layers: bool = True,
  dtype_override: str | None = None,
  height: int | None = None,
  width: int | None = None,
  num_frames: int | None = None,
  probe: RepoProbeResult | None = None,
) -> PreparedModel:
  """Prepares a standalone Diffusers `ModelMixin` config dict on `meta` without weights."""
  # Prefer the concrete `_class_name` from config.json when model_index.json uses a legacy alias
  # (e.g. PixArt-Sigma lists `Transformer2DModel` in model_index.json -> `PixArtTransformer2DModel`).
  resolved_cls = cls_name
  cfg_cls = cfg_dict.get("_class_name")
  if (
    cls_name == "Transformer2DModel"
    and isinstance(cfg_cls, str)
    and cfg_cls
    and cfg_cls != cls_name
  ):
    resolved_cls = cfg_cls
  target_dtype = _resolve_diffusers_dtype(cfg_dict, dtype_override)
  warnings = []
  if resolved_cls == "StableAudioProjectionModel":
    for field in ("text_encoder_dim", "conditioning_dim"):
      width_value = cfg_dict.get(field)
      if type(width_value) is not int or width_value <= 0:
        raise ValueError(f"Stable Audio {field} must be a positive integer.")
    # Meta execution cannot expose division by zero in the duration normalizer.
    lower, upper = cfg_dict.get("min_value", math.nan), cfg_dict.get("max_value", math.nan)
    if (
      not all(type(v) in (int, float) and math.isfinite(v) for v in (lower, upper))
      or lower >= upper
    ):
      raise ValueError("Stable Audio requires finite min_value < max_value.")
  if resolved_cls == "WanTransformer3DModel":
    image_dim = cfg_dict.get("image_dim")
    positions = cfg_dict.get("pos_embed_seq_len")
    for key in ("image_dim", "added_kv_proj_dim"):
      size = cfg_dict.get(key)
      if size is not None and (type(size) is not int or size <= 0):
        raise ValueError(f"Wan {key} must be a positive integer.")
    if positions is not None and (
      image_dim is None or type(positions) is not int or positions <= 0 or positions % 2
    ):
      raise ValueError("Wan pos_embed_seq_len requires image_dim and a positive even length.")
    if image_dim is not None and positions is None:
      warnings.append(
        "Wan uses 16 synthetic image tokens per row without a fixed positional table."
      )
  traced_cfg, folding = plan_diffusers_layer_folding(
    cfg_dict, resolved_cls, fold_layers=fold_layers
  )
  model = instantiate_diffusers_model(resolved_cls, traced_cfg, probe=probe)
  resolved_cls = type(model).__name__
  _cast_floating_params_inplace(model, target_dtype)

  param_targets: nn.Module | Sequence[nn.Module] = (
    _vae_param_submodules(model, role=vae_role) if vae_role in ("encode", "decode") else model
  )
  traced_count, traced_bytes, full_count, full_bytes, est_quant, param_breakdown = (
    compute_param_stats(param_targets, folding)
  )
  move_buffers_to_meta(model)

  metadata = build_diffusers_metadata(
    model_id=model_id or resolved_cls,
    cfg_dict=cfg_dict,
    cls_name=resolved_cls,
    component=component,
    resolved_dtype=target_dtype,
    folding=folding,
  )
  if (
    resolved_cls in ("WanTransformer3DModel", "AutoencoderKLWan") and num_frames and num_frames > 0
  ):
    # WanPipeline normalizes the request before computing (frames - 1) // scale + 1.
    scale = _wan_temporal_scale(cfg_dict) if resolved_cls == "AutoencoderKLWan" else 4
    if scale > 1 and num_frames % scale != 1:
      effective = num_frames // scale * scale + 1
      warnings.append(f"Wan adjusted {num_frames} requested frames to {effective}")
      num_frames = effective
  wrapper, example_inputs, in_names, out_names = _build_diffusers_wrapper_and_inputs(
    model,
    cfg_dict,
    resolved_cls,
    vae_role=vae_role,
    batch_size=batch_size,
    seq_len=seq_len,
    height=height,
    width=width,
    num_frames=num_frames,
    target_dtype=target_dtype,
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
    estimated_quantized_param_bytes=est_quant,
    warnings=warnings,
    root_config=None,
    param_breakdown=param_breakdown,
    buffers=compute_buffer_stats(param_targets, folding),
  )
