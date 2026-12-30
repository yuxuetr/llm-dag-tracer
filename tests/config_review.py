"""Replay the original T773 configuration review list from pinned sources."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import attention_fields
import cache_profiles
import config_inventory
from checkpoint_cohort import DEEPSEEK_FP8, storage_delta, unpack_pair
from decoder_fields import (
  ATTENTION_EXTRAS,
  FALCON_SWITCHES,
  LFM2_EXTRAS,
  MAMBA_EXTRAS,
  MIXER_EXTRAS,
  STAR_EXTRAS,
  control_value,
  decoder_fields,
  expected_width,
)
from fp8_fields import (
  ACTIVATION,
  FORMAT,
  activation_layout,
  conversion_matches,
  layout_matches,
  scale_conversion,
)
from generative_cohort import PUBLIC_REQUESTS
from matrix_report import trace_dtype
from position_fields import position_fields
from recurrent_fields import TIME_STEPS, recurrent_fields
from router_fields import router_fields

from llm_dag_tracer.repo_probe import header_inventory_sha256, read_indexed_safetensors
from llm_dag_tracer.schema import granite_routing_disabled, read_json_unique
from llm_dag_tracer.verify import _same_value

IDENTITY = ("row", "repo", "revision", "sha256", "architecture", "report_sha256", "provenance")
PAIRED = {
  "decoders": decoder_fields,
  "positions": position_fields,
  "routers": router_fields,
  "recurrent": recurrent_fields,
}
DECODERS = {
  **{arch: set(keys) for arch, keys in ATTENTION_EXTRAS.items()},
  "OlmoForCausalLM": {"clip_qkv"},
  "OlmoeForCausalLM": {"clip_qkv"},
  "PhiForCausalLM": {"num_key_value_heads"},
  "FalconForCausalLM": set(FALCON_SWITCHES),
  "BambaForCausalLM": {"num_logits_to_keep", "use_mamba_kernels"},
  "NemotronHForCausalLM": {"num_logits_to_keep", "mamba_hidden_act", *MIXER_EXTRAS},
  "ZambaForCausalLM": {
    "num_logits_to_keep",
    "attn_layer_period",
    "attn_layer_offset",
    "hidden_mamba_act",
    "use_mamba_kernels",
  },
  "Lfm2ForCausalLM": {
    *LFM2_EXTRAS,
    "block_auto_adjust_ff_dim",
    "block_ffn_dim_multiplier",
    "block_multiple_of",
    "intermediate_size",
    "tie_embedding",
  },
  "Starcoder2ForCausalLM": set(STAR_EXTRAS),
  "MambaForCausalLM": set(MAMBA_EXTRAS),
  "GraniteMoeHybridForCausalLM": {
    "normalization_function",
    "position_embedding_type",
    "rope_theta",
    "intermediate_size",
  },
}
CONTROLS = {
  "decoders": DECODERS,
  "recurrent": {
    *TIME_STEPS,
    "expand",
    "d_inner",
    "d_model",
    "n_layer",
    "dt_rank",
    "chunk_size",
    "mamba_chunk_size",
    "time_step_rank",
    "residual_in_fp32",
    "mamba_dt_rank",
    "mamba_num_groups",
    "mamba_state_dim",
    "mamba_proj_bias",
  },
  "storage": {
    "num_nextn_predict_layers",
    "quantization_config/quant_method",
    "quantization_config/fmt",
    "quantization_config/weight_block_size/0",
    "quantization_config/weight_block_size/1",
  },
  "cache": {"use_sliding_window", "max_window_layers"},
  "positions": {
    "no_rope_layers",
    "no_rope_layer_interval",
    "partial_rotary_factor",
    "original_max_position_embeddings",
    "attn_rotary_emb",
  },
  "routers": {
    "n_group",
    "topk_group",
    "output_router_logits",
    "first_k_dense_replace",
    "num_dense_layers",
    "decoder_sparse_step",
    "mlp_only_layers",
    "moe_layer_freq",
  },
}


def fp8_block_size(pairs) -> list[int]:
  """Intersect integer solutions of ceil(weight_axis / block) = scale_axis."""
  lower = [1, 1]
  upper = [float("inf"), float("inf")]
  for weight, scale in pairs:
    if len(weight) != 2 or len(scale) != 2:
      raise ValueError("wrong FP8 block rank")
    for i, (d, n) in enumerate(zip(weight, scale)):
      if type(d) is not int or type(n) is not int or not 0 < n <= d:
        raise ValueError("invalid FP8 block dimensions")
      lower[i] = max(lower[i], (d + n - 1) // n)
      if n > 1:
        upper[i] = min(upper[i], (d - 1) // (n - 1))
  if lower != upper:
    raise ValueError("ambiguous or inconsistent FP8 block dimensions")
  return lower


def storage_fields(case: dict) -> dict:
  repo = case["repo"]
  if repo not in DEEPSEEK_FP8:
    return {"selectors": {}}
  with TemporaryDirectory() as tmp:
    raw, index, lock = unpack_pair(Path(tmp), repo)
    if lock["revision"] != case["revision"] or hashlib.sha256(raw).hexdigest() != case["sha256"]:
      raise ValueError(f"{repo}: wrong storage identity")
    spec = lock["header"]
    archive = read_indexed_safetensors(
      index,
      index_sha256=spec["sha256"],
      shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
    )
  config = read_json_unique(raw)
  evidence = case["archive"]
  inventory = evidence["inventory"]
  tensors = archive.tensors
  digest = header_inventory_sha256(tensors)
  if (
    spec["sha256"] != evidence["index_sha256"]
    or digest != inventory["header_sha256"]
    or archive.parsed_shards != inventory["shards"]
    or not _same_value(storage_delta(config, archive, inventory), evidence["storage_delta"], "")
  ):
    raise ValueError(f"{repo}: stale storage evidence")

  # The complete layout check above authenticates every E4M3 weight and F32 scale.
  block = fp8_block_size(
    (entry.shape, tensors[k + "_scale_inv"].shape)
    for k, entry in tensors.items()
    if entry.dtype == "float8_e4m3fn"
  )
  predictors = [k for k in tensors if k.endswith(".eh_proj.weight")]
  quant = config["quantization_config"]
  observed = {
    "num_nextn_predict_layers": (config["num_nextn_predict_layers"], len(predictors)),
    "quantization_config/quant_method": (quant["quant_method"], "fp8"),
    "quantization_config/fmt": (quant["fmt"], "e4m3"),
    **{
      f"quantization_config/weight_block_size/{i}": (quant["weight_block_size"][i], width)
      for i, width in enumerate(block)
    },
  }
  selectors = {
    path: {
      "source": "/" + path,
      "expected": value,
      "observed": actual,
      "status": "verified" if _same_value(value, actual, "") else "mismatch",
      "scope": "storage",
    }
    for path, (value, actual) in observed.items()
  }
  selectors[ACTIVATION] = activation_layout(config, tensors)
  if config["model_type"] == "deepseek_v32":
    selectors[FORMAT] = scale_conversion(quant)
  return {
    "header_sha256": digest,
    "index_sha256": spec["sha256"],
    "pairs": inventory["quant_aux_tensor_count"],
    "selectors": selectors,
  }


def checklist() -> dict:
  # Freeze only the input pointers. Values come from the pinned config bytes.
  path = Path(__file__).parent / "fixtures/t773-config-review.json"
  return read_json_unique(path.read_bytes())


def decoder_scope(key: str, row: dict, check: dict, inputs: dict) -> bool:
  architecture = row["architecture"]
  liquid = architecture == "Lfm2ForCausalLM"
  summary = row.get("checks", {}).get("width" if liquid else "layers", {})
  observed = summary.get("observed")
  value, control = check.get("expected"), check.get("control")
  effective, alternate = check.get("effective"), check.get("control_effective")
  scope = check.get("scope")
  if (
    key not in DECODERS.get(architecture, set())
    or summary.get("status") != "verified"
    or type(observed) is not int
    or observed <= 0
    or (value is not None and type(control) is not type(value))
    or value == control
    or effective is None
    or alternate is None
  ):
    return False
  if (
    not liquid
    and architecture != "Starcoder2ForCausalLM"
    and not _same_value(observed, inputs.get("/num_hidden_layers", {}).get("value"), "")
  ):
    return False
  if key in ("clip_qkv", "num_key_value_heads"):
    if (
      scope != "inference"
      or "expected" not in check
      or "observed" not in check
      or value is not None
      or inputs.get("/" + key, {}).get("value", ...) is not None
      or not _same_value(check.get("omitted"), effective, "")
    ):
      return False
    if key == "clip_qkv":
      return (
        check["observed"] is None
        and _same_value(control, 1.0, "")
        and effective == []
        and _same_value(alternate, [-1.0, 1.0], "")
        and _same_value(check.get("zero_limits"), [-0.0, 0.0], "")
      )
    h, n = (inputs.get("/" + k, {}).get("value") for k in ("hidden_size", "num_attention_heads"))
    if type(h) is not int or type(n) is not int or h <= 0 or n < 2 or n % 2 or h % n:
      return False
    return (
      _same_value(check["observed"], n, "")
      and _same_value(control, n // 2, "")
      and _same_value(effective, {"kv_heads": n, "kv_rows": h, "cache_lengths": [8, 13, 14]}, "")
      and _same_value(
        alternate, {"kv_heads": n // 2, "kv_rows": h // 2, "cache_lengths": [8, 13, 14]}, ""
      )
    )
  if value is None:
    return False
  if architecture in ATTENTION_EXTRAS:

    def field(name):
      return inputs.get("/" + name, {}).get("value")

    if (
      scope != "stored_only"
      or check.get("consumer") != ATTENTION_EXTRAS[architecture][key]
      or not _same_value(field(key), value, "")
      or not _same_value(effective, alternate, "")
    ):
      return False
    if key == "kv_channels":
      h, n = field("hidden_size"), field("num_attention_heads")
      return (
        all(type(x) is int and x > 0 for x in (h, n, value))
        and h == n * value
        and type(control) is int
        and value == 2 * control
        and control > 0
        and _same_value(effective, value, "")
      )
    if key == "activation":
      return value == "swiglu" and control == "relu" and effective == field("hidden_act") == "silu"
    if key in ("full_attn_mod", "interpolate_factor"):
      if type(value) is not int or value != 1 or control != 2:
        return False
      if key == "full_attn_mod":
        window = field("sliding_window")
        return (
          type(window) is int
          and window > 0
          and _same_value(effective, {"mask": "sliding_attention", "window": window}, "")
        )
      start, end = field("original_max_position_embeddings"), field("max_position_embeddings")
      return (
        type(start) is int
        and type(end) is int
        and 0 < start < end
        and (field("rope_scaling/type") or field("rope_parameters/rope_type")) == "longrope"
        and _same_value(effective, {"rope_type": "longrope", "boundaries": [start, end]}, "")
      )
    if key == "is_llama_config":
      return value is True and effective == field("architectures/0") == architecture
    if key == "lm_head_bias":
      return value is False and effective is False
    return value is False and effective == "split_half"
  if architecture == "FalconForCausalLM":
    if value is not FALCON_SWITCHES[key] or control is not (not value):
      return False
    if key == "parallel_attn":
      return (
        scope == "inference"
        and effective == ["ln_attn", "ln_mlp"]
        and alternate == ["input_layernorm", "post_attention_layernorm"]
        and check.get("legacy") == ["parallel", "serial"]
      )
    if not _same_value(check.get("cache_lengths"), [8, 13, 14], ""):
      return False
    if key == "alibi":
      return scope == "inference" and effective == "rope" and alternate == "alibi"
    if key == "apply_residual_connection_post_layernorm":
      return scope == "stored_only" and effective == alternate == "pre_norm_skip"
    h, n, kv = (
      inputs.get("/" + k, {}).get("value")
      for k in ("hidden_size", "num_attention_heads", "num_kv_heads")
    )
    return (
      scope == "inference"
      and all(type(x) is int and x > 0 for x in (h, n, kv))
      and h % n == 0
      and n % kv == 0
      and 1 < kv < n
      and _same_value(effective, {"qkv_rows": h + 2 * kv * (h // n), "kv_heads": kv}, "")
      and _same_value(alternate, {"qkv_rows": h + 2 * (h // n), "kv_heads": 1}, "")
    )
  if key in ("mamba_hidden_act", "hidden_mamba_act"):
    return scope == "inference" and value == effective == "silu" and control == alternate == "relu"
  if key in MIXER_EXTRAS:
    consumer = MIXER_EXTRAS[key]
    if key == "use_mamba_kernels":
      valid = value is True and control is False and effective == "aten.conv1d.default"
    else:
      kind = int if key == "num_query_groups" else float
      valid = (
        type(value) is kind
        and value > 0
        and control == 2 * value
        and _same_value(inputs.get("/" + consumer, {}).get("value"), effective, "")
      )
    return (
      valid
      and scope == "stored_only"
      and check.get("consumer") == consumer
      and _same_value(effective, alternate, "")
    )
  if key in ("attn_layer_period", "attn_layer_offset"):
    period = inputs.get("/attn_layer_period", {}).get("value")
    offset = inputs.get("/attn_layer_offset", {}).get("value")
    if type(period) is not int or type(offset) is not int or not 0 <= offset < period:
      return False
    kinds = [inputs.get(f"/layers_block_type/{i}", {}).get("value") for i in range(observed)]
    owners = [i for i, kind in enumerate(kinds) if kind == "hybrid"]
    change_period = key == "attn_layer_period"
    step = period + 1 if change_period else period
    start = offset if change_period else (offset + 1) % period
    enabled = [2, *range(3 + offset, observed, period)]
    changed = [2, *range(3 + start, observed, step)]
    return (
      scope == "overridden"
      and type(value) is int
      and value == (period if change_period else offset)
      and control == (step if change_period else start)
      and bool(owners)
      and all(k in ("mamba", "linear_attention", "hybrid") for k in kinds)
      and _same_value(owners, effective, "")
      and _same_value(owners, alternate, "")
      and enabled != changed
      and _same_value(enabled, check.get("enabled"), "")
      and _same_value(changed, check.get("enabled_control"), "")
    )
  if key == "num_logits_to_keep":
    return (
      scope == "generation"
      and type(value) is int
      and value == 1
      and control == 2
      and _same_value(effective, [1, 1], "")
      and _same_value(alternate, [2, 1], "")
      and _same_value(check.get("caller"), 5, "")
      and _same_value(check.get("forward"), [8, 1], "")
      and _same_value(check.get("cache_lengths"), [8, 13, 14], "")
    )
  if architecture == "GraniteMoeHybridForCausalLM":

    def field(name):
      return inputs.get("/" + name, {}).get("value")

    if field("position_embedding_type") != "nope":
      return False
    if key == "position_embedding_type":
      kinds = [field(f"layer_types/{i}") for i in range(observed)]
      owners = [i for i, kind in enumerate(kinds) if kind in ("attention", "full_attention")]
      return (
        scope == "inference"
        and value == "nope"
        and control == "rope"
        and effective == []
        and bool(owners)
        and all(k in ("mamba", "linear_attention", "attention", "full_attention") for k in kinds)
        and _same_value(owners, alternate, "")
      )
    if key == "normalization_function":
      return (
        scope == "stored_only"
        and value == "rmsnorm"
        and control == "layernorm"
        and check.get("consumer") == "model.norm"
        and effective == alternate == "GraniteMoeHybridRMSNorm"
      )
    if not (
      scope == "inactive"
      and type(value) is int
      and value > 0
      and control == 2 * value
      and _same_value(value, check.get("enabled"), "")
      and _same_value(control, check.get("enabled_control"), "")
      and _same_value(effective, alternate, "")
    ):
      return False
    if key == "rope_theta":
      return effective == "disabled"
    routing = {k: field(k) for k in ("num_local_experts", "num_experts_per_tok")}
    return (
      granite_routing_disabled("granitemoehybrid", routing)
      and type(effective) is int
      and effective > 0
      and _same_value(field("shared_intermediate_size"), effective, "")
      and _same_value(2 * effective, check.get("shared_control"), "")
    )
  extras = LFM2_EXTRAS if liquid else STAR_EXTRAS
  if architecture == "MambaForCausalLM":
    extras = MAMBA_EXTRAS
    expected = {
      "ssm_cfg": inputs.get("/state_size", {}).get("value"),
      "pad_vocab_size_multiple": inputs.get("/vocab_size", {}).get("value"),
      "rms_norm": "MambaRMSNorm",
      "fused_add_norm": "separate_add",
    }
    if not _same_value(effective, expected[key], ""):
      return False
  if key in extras:
    if key == "attention_softmax_in_fp32" and effective != {"sdpa": "unknown", "eager": "float32"}:
      return False
    if key == "scale_attention_softmax_in_fp32":
      profiles = row.get("profiles", [])
      if len(profiles) != 2 or any(
        effective != {"sdpa": "unknown", "eager_softmax": "float32", "eager_scores": p["dtype"]}
        for p in profiles
      ):
        return False
    return (
      scope == "stored_only"
      and check.get("consumer") == extras[key]
      and _same_value(control_value(key, value, effective), control, "")
      and _same_value(effective, alternate, "")
    )
  if key == "tie_embedding":
    return (
      scope == "inference" and type(value) is bool and effective is value and alternate is control
    )
  if not _same_value(observed, effective, "") or type(alternate) is not int or alternate <= 0:
    return False
  if key == "intermediate_size":
    return (
      scope == "overridden"
      and alternate == effective
      and type(value) is int
      and control == 2 * value
      and _same_value(check.get("block_control"), control, "")
    )
  # Reconstruct the changed run from the pinned inputs, even when both widths look plausible.
  keys = (
    "block_auto_adjust_ff_dim",
    "block_ff_dim",
    "block_multiple_of",
    "block_ffn_dim_multiplier",
  )
  if any("/" + k not in inputs for k in keys):
    return False
  raw = {k: inputs["/" + k]["value"] for k in keys}
  if expected_width(raw) != observed:
    return False
  if key == "block_auto_adjust_ff_dim":
    return (
      scope == "inference"
      and type(value) is bool
      and alternate != effective
      and alternate == expected_width(dict(raw, block_auto_adjust_ff_dim=not value))
    )
  if control != (observed * 2 if key == "block_multiple_of" else 2.0):
    return False
  enabled = dict(raw, block_auto_adjust_ff_dim=True)
  changed = expected_width(dict(enabled, **{key: control}))
  return (
    scope == "inactive"
    and alternate == effective
    and raw["block_auto_adjust_ff_dim"] is False
    and changed != expected_width(enabled)
    and _same_value(check.get("enabled_control"), changed, "")
  )


def greedy_scope(key: str, row: dict, check: dict, inputs: dict) -> bool:
  def value(name):
    return inputs.get("/" + name, {}).get("value")

  experts, k = value("n_routed_experts"), value("num_experts_per_tok")
  first, depth = value("first_k_dense_replace"), value("num_hidden_layers")
  if (
    row.get("architecture") != "DeepseekV2ForCausalLM"
    or check.get("scope") != "inactive"
    or value("topk_method") != "greedy"
    or not _same_value([value("n_group"), value("topk_group")], [1, 1], "")
    or not all(type(x) is int for x in (experts, k, first, depth))
    or not 0 <= first < depth
    or experts % 2
    or not 1 < k <= experts // 2
  ):
    return False
  checks = row.get("checks", {})
  schedule = checks.get("sparse_layers", {})
  if schedule.get("status") != "verified" or not _same_value(
    schedule.get("observed"), list(range(first, depth)), ""
  ):
    return False
  # The folded V2 stack has at most one dense representative before the router.
  site = f"model/layers.{int(first > 0)}/mlp/gate"
  for i in range(first, depth):
    if row.get("representatives", {}).get(str(i)) != {"prefill": site, "decode": site}:
      return False
    for field, wanted in (
      ("topk_method", "greedy"),
      (key, 1),
      ("num_experts", experts),
      ("num_experts_per_tok", k),
    ):
      observed = checks.get(f"{i}/{field}", {})
      if (
        observed.get("status") != "verified"
        or not _same_value(observed.get("expected"), wanted, "")
        or not _same_value(observed.get("observed"), wanted, "")
        or (field == key and observed.get("scope") != "stored_only")
        or (field != key and not _same_value(observed.get("module"), wanted, ""))
      ):
        return False
  all_ids = [0, *range(experts - k + 1, experts)]
  limited = [0, *range(experts // 2 - k + 1, experts // 2)]
  groups = key == "n_group"
  return _same_value(
    check.get("pairs"), [[1, 1], [2, 1]] if groups else [[2, 1], [2, 2]], ""
  ) and _same_value(
    check.get("synthetic"),
    {
      "greedy": [all_ids, all_ids],
      "group_limited_greedy": [all_ids, limited] if groups else [limited, all_ids],
    },
    "",
  )


def supported_scope(name: str, key: str, row: dict, check: dict, inputs: dict) -> bool:
  """Limit credit to the observation available for this pinned review input."""
  scope = check.get("scope")
  if name == "decoders":
    return decoder_scope(key, row, check, inputs)
  if name == "routers" and key in ("n_group", "topk_group"):
    return greedy_scope(key, row, check, inputs)
  if name == "storage":
    if (
      not all(row.get(k) for k in ("header_sha256", "index_sha256"))
      or type(row.get("pairs")) is not int
      or row["pairs"] <= 0
    ):
      return False
    if row.get("repo") in DEEPSEEK_FP8:
      archive = row.get("archive", {})
      inventory = archive.get("inventory", {})
      if (
        row["header_sha256"] != inventory.get("header_sha256")
        or row["index_sha256"] != archive.get("index_sha256")
        or not _same_value(row["pairs"], inventory.get("quant_aux_tensor_count"), "")
      ):
        return False
      fp8 = archive.get("storage_delta", {}).get("fp8", {})
      if fp8.get("scale_dtype") != "float32":
        return False
      if key == FORMAT:
        return row["architecture"] == "DeepseekV32ForCausalLM" and conversion_matches(check)
      if key == ACTIVATION:
        return layout_matches(check, inputs) and _same_value(
          check["decoder_pairs"], fp8.get("decoder_pairs"), ""
        )
    return scope == "storage"
  if key in TIME_STEPS:
    n = check.get("samples")
    if scope != "initialization" or type(n) is not int or n <= 0:
      return False
    return key != "time_step_floor" or (
      type(check.get("clamped")) is int
      and 0 <= check["clamped"] < n
      and _same_value(n, check.get("control_clamped"), "")
    )
  if key == "output_router_logits":
    counts = {"disabled": [0, 0]}
    if row.get("excluded") == "no expert router":
      expected = "inactive"
    else:
      routed = row.get("checks", {}).get("sparse_layers", {})
      if routed.get("status") != "verified" or not routed.get("observed"):
        return False
      counts["enabled"] = [len(routed["observed"])] * 2
      expected = "inference"
    return scope == expected and _same_value(counts, check.get("returned"), "")
  if name == "cache":
    window = row.get("sliding_window", {})
    if key == "use_sliding_window" and window.get("behavior") == "disabled":
      return scope == "inference" and window.get("status") == "verified"
    return scope in ("inactive", "stored_only")
  if key in ("mamba_chunk_size", "chunk_size"):
    return scope == "prefill"
  if name == "recurrent":
    if key not in ("residual_in_fp32", "time_step_rank", "mamba_dt_rank") and (
      not check.get("canonical")
      or check.get("effective") is None
      or type(check.get("matches_effective")) is not bool
    ):
      return False
    return scope == ("overridden" if key == "expand" else "stored_only")
  if key == "no_rope_layer_interval":
    return scope == "overridden"
  if key in ("attn_rotary_emb", "moe_layer_freq"):
    return scope == "stored_only"
  return scope == "inference"


def graph_context(case: dict) -> dict:
  profiles = [dict(request, dtype=trace_dtype(case, request)) for request in PUBLIC_REQUESTS]
  if any(not p["dtype"] or not case["graph_sha256"].get(p["mode"]) for p in profiles):
    raise ValueError(f"{case['repo']}: missing graph or precision")
  return {"component": "text", "graph_sha256": case["graph_sha256"], "profiles": profiles}


def reconcile(base: dict, pointers: list[str], reports: dict) -> list[dict]:
  repo = base["repo"]
  if len(set(pointers)) != len(pointers) or reports.keys() != CONTROLS.keys():
    raise ValueError(f"{repo}: duplicate pointer or missing review")
  for name, keys in CONTROLS.items():
    row = reports[name]
    if any(not _same_value(base[k], row.get(k), "") for k in IDENTITY):
      raise ValueError(f"{repo}: different {name} source")
    if name in PAIRED and any(
      not base.get(k) or not _same_value(base[k], row.get(k), "")
      for k in ("component", "graph_sha256", "profiles")
    ):
      raise ValueError(f"{repo}: different {name} graph or request")
    if name == "decoders":
      keys = DECODERS.get(base["architecture"], set())
    if name == "storage" and repo in DEEPSEEK_FP8:
      keys = keys | {ACTIVATION, FORMAT}
    expected = {p[1:] for p in pointers if p[1:] in keys or p[1:].split("/")[0] in keys}
    if expected != row["selectors"].keys():
      raise ValueError(f"{repo}: wrong {name} selectors {expected ^ row['selectors'].keys()}")

  result = []
  for path in pointers:
    raw = base["raw"].get(path)
    # T784 added a direct comparison to fresh matrices. Count the original pointer once.
    fresh_tie = (
      path == "/tie_embedding"
      and base["architecture"] == "Lfm2ForCausalLM"
      and raw
      and raw["coverage"] == "direct"
      and len(raw.get("checks", [])) == 1
      and raw["checks"][0].get("kind") == "direct"
      and raw["checks"][0].get("field") == "parameters.tie_word_embeddings"
      and raw["checks"][0].get("status") == "verified"
    )
    if (
      not raw
      or (raw["coverage"] != "uncovered" and not fresh_tie)
      or raw["type"] != config_inventory.typed(raw["value"])["type"]
    ):
      raise ValueError(f"{repo}: changed review input {path}")
    item = {
      "source": path,
      "type": raw["type"],
      "value": raw["value"],
      "scope": "unresolved",
      "audit": None,
    }
    for name, report in reports.items():
      if path[1:] not in report["selectors"]:
        continue
      check = report["selectors"][path[1:]]
      observed = raw["value"]
      # Phi resolves explicit null to the query head count in the constructor.
      if name == "decoders" and path == "/num_key_value_heads" and observed is None:
        observed = base["raw"].get("/num_attention_heads", {}).get("value")
      if (
        item["audit"] is not None
        or check.get("source") != path
        or check.get("status") != "verified"
        or not _same_value(raw["value"], check.get("expected", ...), "")
        or not _same_value(observed, check.get("observed", ...), "")
        or not supported_scope(name, path[1:], report, check, base["raw"])
      ):
        raise ValueError(f"{repo}: unproven {name} selector {path}")
      item.update(scope=check["scope"], audit=name)
      details = {
        k: v
        for k, v in check.items()
        if k not in ("source", "expected", "observed", "status", "scope")
      }
      if name == "storage":
        details.update({k: report[k] for k in ("header_sha256", "index_sha256", "pairs")})
        if path[1:] in (ACTIVATION, FORMAT):
          details["header_scale_dtype"] = report["archive"]["storage_delta"]["fp8"]["scale_dtype"]
      if details:
        item["evidence"] = details
    result.append(item)
  return result


def review(matrix: dict, cache: Path, graphs: Path) -> dict:
  work = checklist()
  inventory = config_inventory.audit(matrix, cache)
  pinned = config_inventory.pinned_cases(matrix["cases"])
  # Recompute from pinned inputs so an old supplemental verdict cannot supply credit.
  runs = {
    "storage": {
      "cases": [{**case, "row": i, **storage_fields(case)} for i, case in enumerate(pinned, 1)]
    },
    "cache": cache_profiles.audit(matrix, cache),
    **{
      name: attention_fields.audit(matrix, cache, graphs, inspect=inspect)
      for name, inspect in PAIRED.items()
    },
  }
  cases = []
  counts = Counter()
  for case, base, *rows in zip(
    pinned, inventory["cases"], *(r["cases"] for r in runs.values()), strict=True
  ):
    paths = work.pop(base["repo"], [])
    items = reconcile({**base, **graph_context(case)}, paths, dict(zip(runs, rows, strict=True)))
    if items:
      counts.update(item["scope"] for item in items)
      cases.append({**{k: base[k] for k in IDENTITY}, "items": items})
  if work or len(cases) != 60 or counts.total() != 291:
    raise ValueError("incomplete T773 review")
  return {
    "transformers_version": inventory["transformers_version"],
    "counts": dict(counts),
    "cases": cases,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  parser.add_argument("expansion_cache", type=Path)
  parser.add_argument("graphs", type=Path)
  args = parser.parse_args()
  original = args.matrix.read_bytes()
  result = review(read_json_unique(original), args.expansion_cache, args.graphs)
  result["matrix_sha256"] = hashlib.sha256(original).hexdigest()
  print(json.dumps(result, allow_nan=False, sort_keys=True))
  raise SystemExit(int("unresolved" in result["counts"]))
