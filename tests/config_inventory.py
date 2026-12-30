"""Index pinned config leaves and their evidence without changing matrix denominators."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import MISSING, fields
from pathlib import Path

import transformers
from evidence_mutations import FIELDS, SEMANTIC_FIELDS, unavailable_pins
from generative_cohort import load_pins
from huggingface_hub.constants import HF_HUB_CACHE
from matrix_report import view
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import _declarations, _same_value


def native_pins() -> dict[str, dict]:
  return {
    pin["repo"]: dict(pin, batch="expansion" if expansion else "primary")
    for expansion in (False, True)
    for pin in load_pins(expansion=expansion)
    if pin["repo"] not in unavailable_pins(expansion)
  }


def pinned_cases(cases: list[dict]) -> list[dict]:
  pins = native_pins()
  found = {}
  for case in cases:
    if case["cohort"] != "public" or case["native"]["status"] != "passed":
      continue
    repo = case["repo"]
    pin = pins.get(repo)
    if (
      not pin
      or repo in found
      or case.get("excluded")
      or any(case.get(k) != v for k, v in pin.items())
      or case.get("input_sha256") != pin["sha256"]
      or case["native"].get("stage") != "report"
      or case.get("provenance", {}).get("transformers_version") != transformers.__version__
    ):
      raise ValueError(f"foreign or duplicate native capture for {repo}")
    found[repo] = case
  if len(pins) != 69 or found.keys() != pins.keys():
    raise ValueError(f"incomplete native worklist: {sorted(pins.keys() - found.keys())}")
  return [found[repo] for repo in sorted(pins, key=str.casefold)]


def read_config(pin: dict, cache: Path) -> dict:
  folder = "models--" + pin["repo"].replace("/", "--")
  raw = (cache / folder / "snapshots" / pin["revision"] / "config.json").read_bytes()
  if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
    raise ValueError(f"wrong config digest for {pin['repo']}@{pin['revision']}")
  cfg = read_json_unique(raw)
  if cfg["model_type"] != pin["family"] or cfg["architectures"][0] != pin["architecture"]:
    raise ValueError(f"wrong task for {pin['repo']}")
  return cfg


def leaves(value, path: str = ""):
  """Keep explicit nulls and empty collections. Escape JSON pointer segments once."""
  if isinstance(value, dict) and value:
    for key, child in value.items():
      yield from leaves(child, path + "/" + key.replace("~", "~0").replace("/", "~1"))
  elif isinstance(value, (list, tuple)) and value:
    for i, child in enumerate(value):
      yield from leaves(child, f"{path}/{i}")
  else:
    yield path, value


def typed(value) -> dict:
  # Some SSM constructor bounds are positive infinity, which JSON cannot encode.
  kind = "null" if value is None else type(value).__name__
  if isinstance(value, float) and not math.isfinite(value):
    value = str(value)
  return {"type": kind, "value": value}


def class_aliases(cls) -> dict:
  aliases = {"torch_dtype": "dtype", **cls.attribute_map}
  if "rope_parameters" in cls.__dataclass_fields__:
    aliases["rope_scaling"] = "rope_parameters"
  if cls.model_type in ("lfm2", "lfm2_moe"):
    aliases["tie_embedding"] = "tie_word_embeddings"
  if cls.model_type == "lfm2":
    aliases["block_ff_dim"] = "intermediate_size"
  if cls.model_type == "nemotron_h":
    aliases.update(
      mamba_n_groups="n_groups",
      mamba_d_conv="conv_kernel",
      mamba_expand="expand",
      mamba_conv_bias="use_conv_bias",
      mamba_chunk_size="chunk_size",
      mamba_dt_min="time_step_min",
      mamba_dt_max="time_step_max",
      mamba_dt_limit="time_step_limit",
      mamba_dt_init_floor="time_step_floor",
    )
  return aliases


def linked_checks(raw: dict, cells: list[dict]) -> dict:
  links = defaultdict(list)
  for i, row in enumerate(cells):
    if row["component"] != "text":
      continue
    field = row["field"]
    group = row["group"]
    for j, check in enumerate(row["comparisons"]):
      if check["status"] not in ("match", "not_applicable"):
        continue
      source = check.get("source") or ""
      pointer = f"/cells/{i}/comparisons/{j}"
      link = {"pointer": pointer, "field": f"{group}.{field}", "status": row["status"]}
      if source.startswith("/"):
        # A projected comparison covers only the leaves it actually names.
        declared = check.get("declared", check["expected"])
        literal = check["status"] == "match" and _same_value(
          declared, check["expected"], row["unit"]
        )
        for path, expected in leaves(declared, source):
          if path in raw and _same_value(raw[path], expected, ""):
            links[path].append(dict(link, kind="direct" if literal else "indirect"))
      elif source.startswith("derived:"):
        for key in re.findall(r"[a-z_][a-z_0-9]*", source.removeprefix("derived:")):
          if "/" + key in raw:
            links["/" + key].append(dict(link, kind="indirect"))
      elif group == "trace" and field == "dtype":
        path = "/dtype" if "/dtype" in raw else "/torch_dtype"
        if path in raw and raw[path] == check["expected"]:
          links[path].append(dict(link, kind="indirect"))
      if (
        field == "rope_scaling"
        and row.get("input") == "null"
        and raw.get("/rope_scaling", MISSING) is None
      ):
        links["/rope_scaling"].append(dict(link, kind="indirect"))
  return links


EXCLUDED = {
  "publisher_metadata": {"_name_or_path", "transformers_version"},
  "remote_class_registration": {"auto_map"},
  "other_runtime": {"transformers.js_config"},
  "initialization": {
    "initializer_range",
    "block_mlp_init_scale",
    "block_out_init_scale",
    "block_use_xavier_init",
    "conv_use_xavier_init",
    "rescale_prenorm_residual",
    "time_step_init_scheme",
    "time_step_scale",
  },
  "training_loss": {"aux_loss_alpha", "seq_aux", "router_aux_loss_coef"},
  "dropout_in_eval": {
    "attention_dropout",
    "embd_pdrop",
    "embedding_dropout",
    "hidden_dropout",
    "resid_pdrop",
    "residual_dropout",
  },
}

# Extra release-specific names outside the native constructor. Their presence
# alone says nothing about whether the official forward consumes them.
EXTRA_SETTINGS = {
  "model_type",
  "activation",
  "activation_function",
  "apply_residual_connection_post_layernorm",
  "attention_bias",
  "attention_softmax_in_fp32",
  "attn_rotary_emb",
  "block_dim",
  "block_norm_eps",
  "block_use_swiglu",
  "conv_dim",
  "conv_dim_out",
  "d_inner",
  "d_model",
  "dt_rank",
  "ep_size",
  "full_attn_mod",
  "fused_add_norm",
  "interpolate_factor",
  "is_llama_config",
  "kv_channels",
  "layer_norm_epsilon",
  "lm_head_bias",
  "mamba_dt_rank",
  "mamba_num_groups",
  "mamba_state_dim",
  "max_window_layers",
  "mlp_bias",
  "mlp_type",
  "moe_layer_freq",
  "n_layer",
  "norm_type",
  "normalization_function",
  "num_heads",
  "num_nextn_predict_layers",
  "num_query_groups",
  "pad_vocab_size_multiple",
  "partial_rotary_factor",
  "pretraining_tp",
  "qkv_bias",
  "rms_norm",
  "rms_norm_eps",
  "rope_interleaved",
  "rope_theta",
  "scale_attention_softmax_in_fp32",
  "scale_attn_weights",
  "scoring_func",
  "shared_expert_intermediate_size",
  "sliding_window",
  "ssm_cfg",
  "theta",
  "time_step_rank",
  "topk_method",
  "use_mamba_kernels",
  "use_mrope",
  "use_pos_enc",
  "use_qk_norm",
  "use_sliding_window",
}


def inventory(config: dict, cells: list[dict]) -> dict:
  cls = CONFIG_MAPPING[config["model_type"]]
  aliases = class_aliases(cls)
  supplied = {aliases.get(k, k) for k in config}
  defaults = {}
  native = {f.name: f for f in fields(cls) if f.init}
  for name, f in native.items():
    if aliases.get(name, name) in supplied:
      continue
    value = f.default
    if value is MISSING:
      if f.default_factory is MISSING:
        continue
      value = f.default_factory()
    defaults.update({path: typed(v) for path, v in leaves(value, "/" + name)})

  candidates = {
    name: field
    for field, (_, *names) in _declarations(config, "").items()
    for name in names
    if name in config and name != field
  }
  raw = dict(leaves(config))
  links = linked_checks(raw, cells)
  out = {}
  for path, value in raw.items():
    root, _, tail = path[1:].partition("/")
    checks = links.get(path, [])
    item = typed(value)
    if checks:
      item["checks"] = checks
      coverage = "direct" if any(c["kind"] == "direct" for c in checks) else "indirect"
    elif reason := next((reason for reason, keys in EXCLUDED.items() if root in keys), None):
      coverage = "excluded"
      item["reason"] = reason
    else:
      known = (not tail or tail.isdecimal()) and (
        root in native or root in aliases or root in candidates or root in EXTRA_SETTINGS
      )
      if root == "quantization_config":
        known = tail in {"activation_scheme", "fmt", "quant_method", "scale_fmt"} or (
          tail.startswith("weight_block_size/")
          and tail.removeprefix("weight_block_size/").isdecimal()
        )
      coverage = "uncovered" if known else "unmapped"
    out[path] = dict(item, coverage=coverage)
  return {
    "config_class": cls.__name__,
    "aliases": {k: v for k, v in aliases.items() if k in config or v in config},
    "declaration_candidates": candidates,
    "top_level": len(config),
    "raw_leaves": len(out),
    "default_leaves": len(defaults),
    "raw": out,
    "defaults": defaults,
    "counts": dict(Counter(item["coverage"] for item in out.values())),
    "unmapped": sorted(k for k, v in out.items() if v["coverage"] == "unmapped"),
  }


def audit(matrix: dict, expansion_cache: Path) -> dict:
  if matrix["transformers_version"] != transformers.__version__:
    raise ValueError("wrong Transformers build")
  cases = pinned_cases(matrix["cases"])
  view(dict(matrix, cases=cases))
  rows = []
  for i, case in enumerate(cases, 1):
    cache = expansion_cache if case["batch"] == "expansion" else Path(HF_HUB_CACHE)
    config = read_config(case, cache)
    actual = [
      r["field"] for r in case["cells"] if r["group"] == "architecture" and r["component"] == "text"
    ]
    if Counter(actual) != Counter((*FIELDS, *SEMANTIC_FIELDS, "rope_scaling")):
      raise ValueError(f"incomplete architecture for {case['repo']}")
    identity = {
      k: case[k]
      for k in ("repo", "revision", "sha256", "architecture", "report_sha256", "provenance")
    }
    rows.append(dict(identity, row=i, **inventory(config, case["cells"])))
  return {
    "transformers_version": transformers.__version__,
    "top_level": sum(row["top_level"] for row in rows),
    "raw_leaves": sum(row["raw_leaves"] for row in rows),
    "default_leaves": sum(row["default_leaves"] for row in rows),
    "counts": dict(Counter(item["coverage"] for row in rows for item in row["raw"].values())),
    "cases": rows,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  parser.add_argument("expansion_cache", type=Path)
  args = parser.parse_args()
  matrix_bytes = args.matrix.read_bytes()
  result = audit(read_json_unique(matrix_bytes), args.expansion_cache)
  result["matrix_sha256"] = hashlib.sha256(matrix_bytes).hexdigest()
  print(json.dumps(result, allow_nan=False, sort_keys=True))
  raise SystemExit(int("unmapped" in result["counts"]))
