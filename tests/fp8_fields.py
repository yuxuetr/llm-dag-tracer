"""Compare the official pre-load FP8 decoder with the authenticated DeepSeek headers."""

import math

import torch
from transformers import FineGrainedFP8Config
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

from llm_dag_tracer.causal_inventory import full_model
from llm_dag_tracer.verify import _same_value

ACTIVATION = "quantization_config/activation_scheme"
FORMAT = "quantization_config/scale_fmt"
TILES = [3.0, -9.0, 0.0, 7.0, 7.5, -3.5]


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


def _convert_tiles(ops) -> dict:
  samples = torch.tensor(TILES, dtype=torch.float32, device="cpu").view(2, 3)
  x = samples.repeat_interleave(128, 0).repeat_interleave(128, 1)
  partial = x[:-1]
  skipped = ops.convert({"partial.weight": partial})
  if skipped.keys() != {"partial.weight"} or skipped["partial.weight"] is not partial:
    raise ValueError("unexpected FP8 conversion of partial tiles")
  result = ops.convert({"probe.weight": x})
  weight, scales = result["probe.weight"], result["probe.weight_scale_inv"]
  restored = ops.reverse_op.convert({"weight": weight, "weight_scale_inv": scales})["weight"]
  if (
    weight.dtype != torch.float8_e4m3fn
    or scales.shape != samples.shape
    or weight.shape != x.shape
    or restored.shape != x.shape
  ):
    raise ValueError("wrong FP8 conversion grid")

  def values(tensor):
    tiles = tensor.float().view(2, 128, 3, 128)
    first = tiles[:, :1, :, :1]
    if not torch.equal(first.expand_as(tiles), tiles):
      raise ValueError("inconsistent FP8 tile")
    return first.flatten().tolist()

  return {
    "scale_dtype": str(scales.dtype).removeprefix("torch."),
    "scales": scales.float().flatten().tolist(),
    "values": values(weight),
    "restored": values(restored),
  }


def scale_conversion(quant: dict) -> dict:
  if quant.get("scale_fmt") != "ue8m0" or not _same_value(
    quant.get("weight_block_size"), [128, 128], ""
  ):
    raise ValueError("expected V3.2 FP8 scale format")

  def run(settings):
    cfg = FineGrainedFP8Config.from_dict(settings)
    if not isinstance(cfg, FineGrainedFP8Config) or cfg.scale_fmt != settings["scale_fmt"]:
      raise ValueError("wrong FP8 scale format")
    quantizer = FineGrainedFP8HfQuantizer(cfg, pre_quantized=False)
    return _convert_tiles(quantizer.get_quantize_ops())

  check = {
    "source": "/" + FORMAT,
    "scope": "synthetic_conversion",
    "status": "verified",
    "expected": quant["scale_fmt"],
    "observed": "ue8m0",
    "control": "float",
    "tiles": TILES.copy(),
    "effective": run(quant),
    "control_effective": run(dict(quant, scale_fmt="float")),
  }
  if not conversion_matches(check):
    raise ValueError("wrong FP8 rounding or reconstruction")
  return check


def conversion_matches(check: dict) -> bool:
  # These extrema and their quotients are exactly representable in E4M3.
  ratios = [abs(v) / 448 if v else 1.0 for v in TILES]
  rounded = [2.0 ** math.ceil(math.log2(v)) for v in ratios]
  control = check.get("control_effective")
  if not isinstance(control, dict):
    return False
  # The converter takes two reciprocals in FP32. Allow one rounding step.
  for key, expected in (("scales", ratios), ("restored", TILES)):
    actual = control.get(key)
    if (
      not isinstance(actual, list)
      or len(actual) != len(expected)
      or any(
        type(a) is not float or not math.isclose(a, b, rel_tol=1e-7)
        for a, b in zip(actual, expected)
      )
    ):
      return False
  return _same_value(
    {
      "source": "/" + FORMAT,
      "scope": "synthetic_conversion",
      "status": "verified",
      "expected": "ue8m0",
      "observed": "ue8m0",
      "control": "float",
      "tiles": TILES,
      "effective": {
        "scale_dtype": "float8_e8m0fnu",
        "scales": rounded,
        "values": [v / s for v, s in zip(TILES, rounded)],
        "restored": TILES,
      },
      "control_effective": {
        "scale_dtype": "float32",
        "scales": control["scales"],
        "values": [math.copysign(448.0, v) if v else 0.0 for v in TILES],
        "restored": control["restored"],
      },
    },
    check,
    "",
  )
