"""Observe configuration and request cache behavior on the 69 pinned meta models."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
import transformers
from config_inventory import pinned_cases, read_config
from generative_cohort import PUBLIC_REQUESTS
from huggingface_hub.constants import HF_HUB_CACHE
from matrix_report import trace_dtype, view

from llm_dag_tracer.causal_inventory import full_model
from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import _attention_schedule, _same_value


def setting(raw: dict, config, name: str) -> dict:
  field = type(config).__dataclass_fields__.get(name)
  return {
    "declared": raw[name],
    "default": field.default if field else None,
    "has_default": field is not None,
    "effective": getattr(config, name, None),
    "source": f"{type(config).__name__}.{name}",
  }


def window_observation(raw: dict, config, schedule: list[str], cache) -> dict:
  row = setting(raw, config, "sliding_window")
  declared = row["declared"]
  if (declared is not None and (type(declared) is not int or declared <= 0)) or (
    "use_sliding_window" in raw and type(raw["use_sliding_window"]) is not bool
  ):
    raise ValueError("invalid sliding_window declaration or switch")
  if "max_window_layers" in raw and type(raw["max_window_layers"]) is not int:
    raise ValueError("invalid max_window_layers")
  family = raw["model_type"]
  if family != config.model_type:
    raise ValueError("wrong window family")
  # A configured window may be retained even when no layer selects it.
  if family in ("zamba", "nemotron_h"):
    selected, expected = config.layer_types, declared
  else:
    selected, expected = _attention_schedule(raw, len(schedule))
  row.update(
    request={"use_cache": True},
    use_sliding_window=raw.get("use_sliding_window"),
    effective_switch=getattr(config, "use_sliding_window", None),
    expected=expected,
    observed=None,
    status="unknown",
  )
  layers = getattr(cache, "layers", None)
  if not layers or len(layers) != len(schedule) or len(layers) != raw["num_hidden_layers"]:
    return dict(row, reason="missing_cache_layers")
  if selected != schedule or getattr(config, "layer_types", schedule) != schedule:
    return dict(row, status="mismatch", reason="wrong_window_schedule")
  observed = []
  for i, (layer, kind) in enumerate(zip(layers, schedule, strict=True)):
    if kind in ("linear_attention", "mlp"):
      if getattr(layer, "keys", None) is not None:
        return dict(row, status="mismatch", reason="unexpected_keys", layer=i)
      observed.append("non_kv")
      continue
    sliding = getattr(layer, "is_sliding", None)
    if type(sliding) is not bool or not all(
      isinstance(getattr(layer, key, None), torch.Tensor) for key in ("keys", "values")
    ):
      return dict(row, reason="missing_kv_evidence", layer=i)
    size = getattr(layer, "sliding_window", None)
    retained = min(13, size - 1) if type(size) is int else 13
    if (
      sliding != (kind == "sliding_attention")
      or (sliding and (type(size) is not int or size <= 0 or size != expected))
      or (not sliding and size is not None)
      or layer.keys.shape[-2] != retained
      or layer.values.shape[-2] != retained
    ):
      return dict(row, status="mismatch", reason="wrong_cache_window", layer=i)
    observed.append(size)
  row["observed"] = observed
  active = "sliding_attention" in schedule
  if (
    not hasattr(config, "sliding_window")
    or ("use_sliding_window" in raw and raw["use_sliding_window"] is not row["effective_switch"])
    or not _same_value(expected, row["effective"], "tokens")
    or (active and not expected)
    or (
      family in ("qwen2", "qwen2_moe", "qwen3", "dots1")
      and expected
      and raw.get("layer_types") is None
      and not _same_value(
        raw.get("max_window_layers", type(config).max_window_layers), config.max_window_layers, ""
      )
    )
    or not any(v != "non_kv" for v in observed)
  ):
    return dict(row, status="mismatch", reason="wrong_effective_window")
  return dict(
    row,
    status="verified",
    behavior="active" if active else "disabled" if declared is not None else "no_window",
  )


def window_selectors(raw: dict, config, window: dict) -> dict:
  checks = {}
  for name in ("use_sliding_window", "max_window_layers"):
    if name not in raw:
      continue
    item = setting(raw, config, name)
    scope = "inference"
    if not item["has_default"]:
      scope = "stored_only"
    elif name == "max_window_layers" and raw.get("layer_types") is not None:
      scope = "overridden"
    elif raw.get("sliding_window") is None or (
      name == "max_window_layers" and not window.get("expected")
    ):
      scope = "inactive"
    status = window.get("status", "unknown") if scope != "stored_only" else "verified"
    if not hasattr(config, name):
      status = "unknown"
    elif not _same_value(raw[name], item["effective"], ""):
      status = "mismatch"
    checks[name] = {
      "source": "/" + name,
      "expected": raw[name],
      "observed": item["effective"],
      "scope": scope,
      "status": status,
    }
  return checks


def cache_settings(raw: dict, model, schedule: list[str]) -> dict:
  """Compare omission with explicit requests at the same shape, precision and mask."""
  family = raw["model_type"]
  setting_row = setting(raw, model.config, "use_cache")
  declared = raw["use_cache"]
  if type(declared) is not bool:
    raise ValueError("use_cache requires a boolean")
  output_name = "state" if family == "rwkv" else "cache"

  def trial(mask, override):
    kwargs = {} if override is None else {"use_cache": override}
    expected = declared if override is None else override
    result = {"override": override, "expected": expected, "observed": None}
    try:
      output = model(input_ids=ids, attention_mask=mask, **kwargs)
    except RuntimeError as error:
      if "Tensor.item() cannot be called on meta tensors" not in str(error):
        raise
      return dict(result, status="unsupported", reason=str(error)), None
    if output_name not in vars(output):
      return dict(result, status="unknown", reason="missing_output_field"), None
    value = getattr(output, output_name)
    present = value is not None
    shape = list(output.logits.shape)
    valid = present == expected and shape == [1, 13, raw["vocab_size"]]
    if present:
      if output_name == "state":
        valid &= len(value) == 5 and all(
          list(plane.shape) == [1, raw["hidden_size"], raw["num_hidden_layers"]] for plane in value
        )
      else:
        valid &= len(value.layers) == raw["num_hidden_layers"]
    return dict(
      result, observed=present, logits_shape=shape, status="verified" if valid else "mismatch"
    ), value

  result: dict = {"use_cache": setting_row}
  with torch.no_grad(), torch.device("meta"):
    ids = torch.ones((1, 13), dtype=torch.long)
    # The pinned DeepSeek V3.2 and Mamba implementations reject this mask shape.
    mask = (
      None
      if family in ("deepseek_v32", "mamba", "falcon_mamba")
      else torch.zeros((1, 1, 13, 13), dtype=model.dtype)
    )
    requests = []
    for override in (None, False, True):
      check, cache = trial(mask, override)
      requests.append(check)
      if override and "sliding_window" in raw:
        result["sliding_window"] = window_observation(raw, model.config, schedule, cache)
    if family == "smollm3":
      result["mask_controls"] = [
        dict(trial(other, flag)[0], mask=None if other is None else list(other.shape))
        for other in (None, torch.ones_like(ids))
        for flag in (None, False, True)
      ]
  states = {check["status"] for check in requests}
  result["selectors"] = window_selectors(raw, model.config, result.get("sliding_window", {}))
  if setting_row["effective"] is not declared:
    states.add("mismatch")
  setting_row.update(
    mask=list(mask.shape) if mask is not None else None,
    output=output_name,
    requests=requests,
    status=next(s for s in ("mismatch", "unknown", "unsupported", "verified") if s in states),
  )
  return result


def window_growth(raw: dict, model, schedule: list[str]) -> dict:
  """Count retained K/V tensor bytes, independent of allocation or underlying storage."""
  window = raw["sliding_window"]
  limit = raw["max_position_embeddings"]
  depth = raw["num_hidden_layers"]
  heads = raw["num_key_value_heads"]
  width, remainder = divmod(raw["hidden_size"], raw["num_attention_heads"])
  precision = raw.get("dtype") or raw.get("torch_dtype") or "float32"
  element_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}[precision]
  if remainder or raw.get("head_dim", width) != width or len(schedule) != depth:
    raise ValueError("inconsistent sliding cache dimensions")
  # The mixed OLMo schedule is explicit. The other active pins use sliding K/V throughout.
  kinds = raw.get("layer_types") or ["sliding_attention"] * depth
  if len(kinds) != depth or "sliding_attention" not in kinds:
    raise ValueError("missing sliding attention schedule")
  for i, kind in enumerate(kinds):
    if kind != schedule[i] or kind not in ("full_attention", "sliding_attention"):
      raise ValueError(f"wrong window schedule at layer {i}")

  def snapshot(cache, length):
    if cache is None or len(cache.layers) != depth:
      raise ValueError(f"missing cache at length {length}")
    sizes = []
    for i, layer in enumerate(cache.layers):
      sliding = kinds[i] == "sliding_attention"
      retained = min(length, window - 1) if sliding else length
      shape = (1, heads, retained, width)
      if (
        layer.is_sliding is not sliding
        or getattr(layer, "sliding_window", None) != (window if sliding else None)
        or layer.get_seq_length() != length
      ):
        raise ValueError(f"wrong cache policy at length {length}, layer {i}")
      size = 0
      for name in ("keys", "values"):
        value = getattr(layer, name, None)
        if (
          not isinstance(value, torch.Tensor)
          or value.shape != shape
          or value.dtype != getattr(torch, precision)
          or value.nbytes != heads * retained * width * element_bytes
        ):
          raise ValueError(f"wrong {name} at length {length}, layer {i}")
        size += value.nbytes
      sizes.append(size)
    return sizes

  histories = {13, window - 2, window - 1, window, window + 1}
  if window > limit:
    histories.update((limit - 2, limit - 1))
  profiles = []
  with torch.device("meta"), torch.no_grad():
    for n in sorted(h for h in histories if 0 < h < limit):
      ids = torch.ones((1, n), dtype=torch.long)
      cache = model(input_ids=ids, use_cache=True).cache
      # The decode mutates the same cache, so freeze integer byte counts first.
      before = snapshot(cache, n)
      step = model(input_ids=ids[:, :1], cache=cache, use_cache=True)
      after = snapshot(step.cache, n + 1)
      profiles.append(
        {
          "cache_len": n,
          "before": before,
          "after": after,
          "growth_bytes": sum(after) - sum(before),
        }
      )
  return {
    "mode": "decode",
    "seq_len": 1,
    "batch_size": 1,
    "mask": None,
    "dtype": precision,
    "window": window,
    "limit": limit,
    "heads": heads,
    "width": width,
    "layers": kinds,
    "profiles": profiles,
    "outside_limit": sorted(h for h in histories if h >= limit),
    "boundary": "verified" if window <= limit else "untested",
  }


def audit(matrix: dict, expansion_cache: Path) -> dict:
  if matrix["transformers_version"] != transformers.__version__:
    raise ValueError("wrong Transformers build")
  cases = pinned_cases(matrix["cases"])
  report = view(
    dict(matrix, cases=cases), require_field=["architecture.layer_types", "trace.dtype"]
  )
  if report["failures"]:
    raise ValueError(f"missing schedule or precision: {report['failures']}")
  rows = []
  for i, case in enumerate(cases, 1):
    cache = expansion_cache if case["batch"] == "expansion" else Path(HF_HUB_CACHE)
    raw = read_config(case, cache)
    dtype = trace_dtype(case, PUBLIC_REQUESTS[0])
    if not dtype:
      raise ValueError("missing prefill dtype")
    model = full_model(raw).eval().to(dtype=getattr(torch, dtype))
    schedule = next(
      row["comparisons"][0]["observed"]
      for row in case["cells"]
      if row["group"] == "architecture" and row["field"] == "layer_types"
    )
    checks = cache_settings(raw, model, schedule)
    if checks.get("sliding_window", {}).get("behavior") == "active":
      checks["window_growth"] = window_growth(raw, model, schedule)
    identity = {
      k: case[k]
      for k in ("repo", "revision", "sha256", "architecture", "provenance", "report_sha256")
    }
    profile = {
      "backend": "meta",
      "mode": "prefill",
      "batch_size": 1,
      "seq_len": 13,
      "cache_len": 0,
      "dtype": dtype,
    }
    rows.append(dict(identity, row=i, component="text", profile=profile, **checks))
  return {
    "cases": rows,
    "selector_counts": dict(
      Counter(c["status"] for row in rows for c in row["selectors"].values())
    ),
    "boundaries": dict(
      Counter(c["window_growth"]["boundary"] for c in rows if "window_growth" in c)
    ),
    "counts": {
      field: dict(Counter(row[field]["status"] for row in rows if field in row))
      for field in ("use_cache", "sliding_window")
    },
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  parser.add_argument("expansion_cache", type=Path)
  args = parser.parse_args()
  raw = args.matrix.read_bytes()
  result = audit(read_json_unique(raw), args.expansion_cache)
  result["matrix_sha256"] = hashlib.sha256(raw).hexdigest()
  print(json.dumps(result, allow_nan=False, sort_keys=True))
  expected = {"use_cache": {"verified": 69}, "sliding_window": {"verified": 34}}
  raise SystemExit(
    int(
      result["counts"] != expected
      or result["selector_counts"] != {"verified": 40}
      or result["boundaries"] != {"verified": 5, "untested": 1}
    )
  )
