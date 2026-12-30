"""Compare the official pre-load FP8 decoder with the authenticated DeepSeek headers."""

import torch
from transformers import FineGrainedFP8Config
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

from llm_dag_tracer.causal_inventory import full_model
from llm_dag_tracer.verify import _same_value

ACTIVATION = "quantization_config/activation_scheme"


def activation_layout(raw: dict, tensors: dict) -> dict:
  """Expand both grouped banks back to their physical decoder matrices."""
  from transformers.integrations.finegrained_fp8 import FP8Experts, FP8Linear

  quant = raw["quantization_config"]
  if quant["activation_scheme"] != "dynamic":
    raise ValueError("expected dynamic DeepSeek FP8")
  predictor = f"model.layers.{raw['num_hidden_layers']}."
  weights = {
    k for k, t in tensors.items() if t.dtype == "float8_e4m3fn" and not k.startswith(predictor)
  }
  if any(k.endswith("activation_scale") for k in tensors):
    raise ValueError("unexpected archived activation_scale")

  def observe(settings: dict) -> dict:
    cfg = FineGrainedFP8Config.from_dict(settings)
    if (
      not isinstance(cfg, FineGrainedFP8Config)
      or cfg.activation_scheme != settings["activation_scheme"]
    ):
      raise ValueError("wrong FP8 configuration")
    model = full_model(dict(raw, quantization_config=settings))
    quantizer = FineGrainedFP8HfQuantizer(cfg, pre_quantized=True)
    quantizer._process_model_before_weight_loading(model)
    remaining = weights.copy()
    slots = {}
    linears = banks = 0
    dtype = torch.float8_e8m0fnu if cfg.scale_fmt == "ue8m0" else torch.float32

    def pair(key, shape, grid):
      scale = tensors.get(key + "_scale_inv")
      if (
        key not in remaining
        or list(shape) != tensors[key].shape
        or scale is None
        or scale.dtype != "float32"
        or list(grid) != scale.shape
      ):
        raise ValueError(f"wrong FP8 archive pair {key}")
      remaining.remove(key)

    for name, module in model.named_modules():
      if not isinstance(module, (FP8Linear, FP8Experts)):
        continue
      grouped = isinstance(module, FP8Experts)
      if module.activation_scheme != cfg.activation_scheme or list(module.block_size or ()) != [
        128,
        128,
      ]:
        raise ValueError(f"wrong FP8 settings at {name}")
      for projection in ("gate_up_proj", "down_proj") if grouped else ("weight",):
        owner = f"{name}.{projection}"
        weight = model.get_parameter(owner)
        scale = model.get_parameter(owner + "_scale_inv")
        if (
          not weight.is_meta
          or not scale.is_meta
          or weight.dtype != torch.float8_e4m3fn
          or scale.dtype != dtype
        ):
          raise ValueError(f"wrong FP8 parameters at {owner}")
        if not grouped:
          pair(owner, weight.shape, scale.shape)
          slots[name + ".activation_scale"] = ()
          linears += 1
          continue
        experts = raw["n_routed_experts"]
        parts = ("gate_proj", "up_proj") if projection == "gate_up_proj" else ("down_proj",)
        n, rows, cols = weight.shape
        sn, sr, sc = scale.shape
        if n != experts or sn != experts or rows % len(parts) or sr % len(parts):
          raise ValueError(f"wrong FP8 bank at {owner}")
        for i in range(experts):
          for part in parts:
            pair(f"{name}.{i}.{part}.weight", (rows // len(parts), cols), (sr // len(parts), sc))
        slots[owner + "_activation_scale"] = (experts,)
        banks += 1
    if remaining:
      raise ValueError(f"unclaimed FP8 decoder weight {min(remaining)}")
    active = {k: p for k, p in model.named_parameters() if k.endswith("activation_scale")}
    expected = slots if cfg.activation_scheme == "static" else {}
    if active.keys() != expected.keys() or any(
      not p.is_meta or p.dtype != torch.float32 or p.shape != expected[k] for k, p in active.items()
    ):
      raise ValueError("wrong FP8 activation_scale ownership")
    return {
      "linears": linears,
      "expert_banks": banks,
      "meta_scale_dtype": str(dtype).removeprefix("torch."),
      "elements": sum(p.numel() for p in active.values()),
    }

  dynamic = observe(quant)
  static = observe(dict(quant, activation_scheme="static"))
  elements, control = dynamic.pop("elements"), static.pop("elements")
  if dynamic != static or not control or elements:
    raise ValueError("inconclusive FP8 activation control")
  return {
    "source": "/" + ACTIVATION,
    "scope": "quantized_layout",
    "status": "verified",
    "expected": quant["activation_scheme"],
    "observed": "dynamic",
    "control": "static",
    "activation_elements": elements,
    "control_elements": control,
    "decoder_pairs": len(weights),
    **dynamic,
  }


def layout_matches(check: dict, inputs: dict) -> bool:
  family, depth, dense, experts = (
    inputs.get("/" + k, {}).get("value")
    for k in ("model_type", "num_hidden_layers", "first_k_dense_replace", "n_routed_experts")
  )
  if (
    family not in ("deepseek_v3", "deepseek_v32")
    or any(type(n) is not int or n <= 0 for n in (depth, dense, experts))
    or dense >= depth
  ):
    return False
  indexed = family == "deepseek_v32"
  # Five MLA projections, optional indexer pair and three dense or shared MLP projections.
  linears = depth * (10 if indexed else 8)
  routed = depth - dense
  return _same_value(
    {
      "source": "/" + ACTIVATION,
      "scope": "quantized_layout",
      "status": "verified",
      "expected": "dynamic",
      "observed": "dynamic",
      "control": "static",
      "linears": linears,
      "expert_banks": 2 * routed,
      "decoder_pairs": linears + 3 * routed * experts,
      "activation_elements": 0,
      "control_elements": linears + 2 * routed * experts,
      "meta_scale_dtype": "float8_e8m0fnu" if indexed else "float32",
    },
    check,
    "",
  )
