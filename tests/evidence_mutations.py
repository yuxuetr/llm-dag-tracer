"""Measure the Python config comparator on the original replay and the offline expansion."""

import json
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from generative_cohort import load_pins
from huggingface_hub.constants import HF_HUB_CACHE
from test_upstream import SOURCES, public_config

from llm_dag_tracer.schema import NON_ROTARY_TEXT_FAMILIES
from llm_dag_tracer.verify import (
  _DECLARATIONS,
  _DENSE_PROJECTIONS,
  _ENCODER_BLOCKS,
  _INACTIVE_ATTENTION_FIELDS,
  _INACTIVE_EXPERT_FIELDS,
  _RECURRENT_FAMILIES,
  _SCHEDULE_FAMILIES,
  _config_scope,
  _qwen_vl_parent,
  bind_source,
  compare_config,
  compare_framework_fields,
)

FIELDS = (
  "hidden_size",
  "intermediate_size",
  "num_hidden_layers",
  "num_attention_heads",
  "num_key_value_heads",
  "head_dim",
  "num_experts",
  "num_experts_per_tok",
  "vocab_size",
)
SEMANTIC_FIELDS = (
  "activation",
  "norm_eps",
  "max_position_embeddings",
  "rope_theta",
  "layer_types",
  "moe_intermediate_size",
  "num_shared_experts",
  "shared_intermediate_size",
)
_UNKNOWN_CONTEXT = {"bloom", "mamba", "falcon_mamba"}

# Literal candidates only. A matching name cannot establish the consuming class or semantics.
_EXTRA_KEYS = {
  "shared_intermediate_size": (
    "shared_expert_intermediate_size",
    "moe_shared_expert_intermediate_size",
  ),
  "num_shared_experts": ("n_shared_experts",),
  "max_position_embeddings": ("context_length",),
}


def measure(config: dict, doc: dict, index: int) -> dict[str, dict[str, str]]:
  """Score fields independently, preserving misses on the unchanged input."""
  component = doc["components"][index]["id"]
  rows = {r["field"]: r for r in compare_config(config, doc, component)}
  results = {}
  values = {}
  for key in FIELDS + SEMANTIC_FIELDS:
    row = rows.get(key)
    status = row["status"] if row and row["expected"] is not None else "undeclared"
    if (
      key == "max_position_embeddings"
      and config.get("model_type") in _UNKNOWN_CONTEXT
      and status == "undeclared"
    ):
      # An unknown maximum is an explicit observation in these seven reports.
      # Dropping its pointer or supplying a tokenizer limit must fail the audit.
      arch = doc["components"][index].get("architecture", {})
      if (
        not row
        or key not in arch
        or arch[key] is not None
        or doc["evidence"].get(row["pointer"])
        != {"state": "unknown", "reason": "unavailable_metadata"}
      ):
        status = "unverified_observation"
    results[key] = {"unchanged": status}
    if row and status == "match":
      values[key] = row["expected"]

  def probe(case: str, edits: dict) -> None:
    changed = deepcopy(doc)
    item = changed["components"][index]
    for key, value in edits.items():
      pointer = rows[key]["pointer"]
      if key == "layer_types":
        pointer += "/0/type"
        if value is None:
          value_list = [None] + [layer["type"] for layer in item["layers"][1:]]
        else:
          value_list = value
        for layer, kind in zip(item["layers"], value_list, strict=True):
          layer["type"] = kind
      else:
        item["architecture"][key] = value
      if value is None:
        changed["evidence"][pointer] = {
          "state": "unknown",
          "reason": "unavailable_metadata",
        }
    after = {r["field"]: r for r in compare_config(config, changed, component)}
    for key in edits:
      results[key][case] = after[key]["status"]
    if any(r != after[k] for k, r in rows.items() if k not in edits):
      raise ValueError(f"unrelated result changed for {component} {case} {edits}")

  inactive = [
    k for k in ("num_experts", "num_experts_per_tok") if results[k]["unchanged"] == "not_applicable"
  ]
  if inactive:
    missing = deepcopy(doc)
    del missing["components"][index]["parameters"]["breakdown"]["router"]
    after = {r["field"]: r for r in compare_config(config, missing, component)}
    for key in inactive:
      probe("unexpected", {key: 1})
      results[key]["missing_router"] = after[key]["status"]

  for key, value in values.items():
    if key == "layer_types":
      probe("changed", {key: ["wrong", *value[1:]]})
      results[key]["reordered"] = "inapplicable"
      for i, kind in enumerate(value):
        if kind != value[0]:
          swapped = value.copy()
          swapped[0], swapped[i] = swapped[i], swapped[0]
          probe("reordered", {key: swapped})
          break
    elif key == "activation":
      probe("changed", {key: "gelu" if value == "silu" else "silu"})
    else:
      probe("changed", {key: value + 1})
    probe("absent", {key: None})
  if "rope_theta" in values:
    # Add a second, contradictory declaration in the same tower. Leave
    # the observation and the first declaration intact.
    conflict = deepcopy(config)
    scope, _ = _config_scope(conflict, component)
    if scope.get("rope_theta") is not None:
      if scope.get("rope_parameters") is None:
        scope["rope_parameters"] = {}
      scope = scope["rope_parameters"]
    scope["rope_theta"] = values["rope_theta"] + 1
    after = compare_config(conflict, doc, component)
    results["rope_theta"]["conflicting"] = next(
      r["status"] for r in after if r["field"] == "rope_theta"
    )
  q, kv, width = "num_attention_heads", "num_key_value_heads", "head_dim"
  for case, partner in (("swapped", kv), ("equal_size", width)):
    for field in (q, partner):
      if field in values:
        results[field][case] = "inapplicable"
  if q in values and kv in values and values[q] != values[kv]:
    probe("swapped", {q: values[kv], kv: values[q]})
  if q in values and width in values and values[width] % 2 == 0:
    probe("equal_size", {q: 2 * values[q], width: values[width] // 2})
  return results


def _sources(doc: dict, pointer: str) -> set[str]:
  evidence = doc["evidence"]
  while pointer and pointer not in evidence:
    pointer = pointer.rpartition("/")[0]
  entry = evidence.get(pointer, {})
  if entry.get("state") != "known":
    return set()
  return {source.get("kind", "") for source in entry.get("sources", [])}


def _expert_inventory(doc: dict, index: int, field: str) -> str:
  # A disabled router says nothing about the presence of a shared FFN.
  buckets = {
    "num_experts": ("router", "moe_routed"),
    "num_experts_per_tok": ("router", "moe_routed"),
    "moe_intermediate_size": ("moe_routed",),
    "num_shared_experts": ("moe_shared",),
    "shared_intermediate_size": ("moe_shared",),
  }.get(field, ())
  counts = doc["components"][index].get("parameters", {}).get("breakdown", {})
  for key in buckets:
    value = counts.get(key)
    path = f"/components/{index}/parameters/breakdown/{key}"
    if type(value) is not int or value < 0 or _sources(doc, path) != {"framework_model"}:
      return "missing_declaration"
  if not buckets:
    return "missing_declaration"
  return "nonzero_inventory" if any(counts[k] for k in buckets) else "zero_inventory"


def gap_reason(doc: dict, index: int, field: str) -> str:
  """Describe the observation when the comparator has no reference for this position."""
  component = doc["components"][index]
  path = f"/components/{index}"
  if field == "layer_types":
    layers = component.get("layers", [])
    if not layers:
      return "missing_declaration"
    # A child can override a graph-level schedule with a default or an unknown.
    kinds = set()
    for i, layer in enumerate(layers):
      sources = _sources(doc, f"{path}/layers/{i}/type")
      if not layer.get("type") or not sources:
        return "unverified_observation"
      kinds.update(sources)
  else:
    if component.get("architecture", {}).get(field) is None:
      return _expert_inventory(doc, index, field)
    kinds = _sources(doc, f"{path}/architecture/{field}")
  if not kinds or "" in kinds:
    return "unverified_observation"
  return next(iter(kinds)) if len(kinds) == 1 else "mixed_sources"


def coverage_matches(report: dict) -> bool:
  """Require one reason per undeclared position, with no movement across families."""
  coverage = report.get("coverage")
  if not coverage:
    return False
  positions = coverage["positions"]
  actual = Counter()
  gaps = coverage["gaps_by_family_field"]
  expected = {
    key: trials["unchanged.undeclared"]
    for key, trials in report["by_family_field"].items()
    if trials.get("unchanged.undeclared")
  }
  if expected.keys() != gaps.keys():
    return False
  for key, reasons in gaps.items():
    if (
      any(type(n) is not int or n < 1 for n in reasons.values())
      or sum(reasons.values()) != expected[key]
    ):
      return False
    actual.update(reasons)
  totals = Counter(report["counts"])
  totals.update(report["semantic_counts"])
  return (
    positions == coverage["components"] * (len(FIELDS) + len(SEMANTIC_FIELDS))
    and positions == sum(v for k, v in totals.items() if k.startswith("unchanged."))
    and actual.total() == totals["unchanged.undeclared"]
    and dict(actual) == coverage["gap_counts"]
  )


_FRAMEWORK_GAPS = {"config", "derived", "framework_default"}
_SCHEDULE_GAPS = {"graph", "effective_config"}
_TEXT_TOWERS = {"qwen2_5_vl": "qwen2_5_vl_text", "qwen2_5_omni": "qwen2_5_omni_text"}


_HYBRID_INACTIVE = {
  "granitemoehybrid/moe_intermediate_size": "zero_inventory",
  "granitemoehybrid/rope_theta": "uncompared_declaration",
  "nemotron_h/moe_intermediate_size": "zero_inventory",
  "nemotron_h/num_shared_experts": "zero_inventory",
  "nemotron_h/shared_intermediate_size": "zero_inventory",
  "nemotron_h/rope_theta": "missing_declaration",
}


def inactive_gap(family: str, field: str) -> str | None:
  if family in NON_ROTARY_TEXT_FAMILIES and field == "rope_theta":
    return "missing_declaration"
  if family in ("qwen4_moe", "qwen4_moe_text") and field == "intermediate_size":
    return "missing_declaration"
  if family in _RECURRENT_FAMILIES and field in _INACTIVE_ATTENTION_FIELDS:
    return "missing_declaration"
  if field in _INACTIVE_EXPERT_FIELDS and (
    family in _DENSE_PROJECTIONS or family in _RECURRENT_FAMILIES or family == "zamba"
  ):
    return "zero_inventory"
  return _HYBRID_INACTIVE.get(f"{family}/{field}")


def framework_model(scope: dict, component: str):
  """Use a fresh official backbone for fields lacking an independent raw comparison."""
  import torch
  from transformers import AutoModel
  from transformers.models.auto.configuration_auto import CONFIG_MAPPING

  if scope["model_type"] in _TEXT_TOWERS and component == "text":
    # Legacy VL puts text fields at the root. Omni must select the thinker, never the talker.
    text, path = _config_scope(scope, component)
    if (scope["model_type"] == "qwen2_5_omni" and path != "/thinker_config/text_config") or any(
      type(text.get(k)) is not int or text[k] <= 0
      for k in ("hidden_size", "num_hidden_layers", "intermediate_size")
    ):
      raise ValueError("expected explicit text tower dimensions")
    model = _qwen_vl_parent(deepcopy(scope)).model.language_model
  else:
    cfg = CONFIG_MAPPING[scope["model_type"]].from_dict(deepcopy(scope))
    with torch.device("meta"):
      model = AutoModel.from_config(cfg, trust_remote_code=False)

  return model


def measure_framework(scope: dict, doc: dict, index: int, fields: list[str]):
  component = doc["components"][index]["id"]
  model = framework_model(scope, component)

  def compare(data):
    return {r["field"]: r for r in compare_framework_fields(model, data, component)}

  rows = compare(doc)
  limit = "max_position_embeddings"
  if (
    scope["model_type"] in _UNKNOWN_CONTEXT
    and scope.get(limit) is None
    and (getattr(model.config, limit, None) is not None or limit in rows)
  ):
    raise ValueError("recheck framework context evidence for " + scope["model_type"])
  without_inventory = {}
  for field in fields:
    row = rows.get(field)
    if not row or row["status"] not in ("match", "not_applicable"):
      yield field, "unchanged", row["status"] if row else "unsupported"
      continue
    yield field, "unchanged", row["status"]
    inactive = row["status"] == "not_applicable"
    value = row["expected"]
    if field == "layer_types":
      wrong = "wrong"
    elif field == "activation":
      wrong = "gelu" if value == "silu" else "silu"
    else:
      wrong = 1 if inactive else value + 1
    for case, edit in (("changed", wrong), ("absent", None)):
      if inactive and edit is None:
        # The field is already null. Remove the positive evidence for its inactivity.
        family = scope["model_type"]
        role = "attention_or_ssm" if family in _RECURRENT_FAMILIES else "dense_ffn"
        if family == "granitemoehybrid":
          role = "moe_shared"
        if family in ("granitemoehybrid", "nemotron_h") and field == "rope_theta":
          role = "attention_or_ssm"
        if family in NON_ROTARY_TEXT_FAMILIES and field == "rope_theta":
          role = "embedding"
        if role not in without_inventory:
          missing = deepcopy(doc)
          del missing["components"][index]["parameters"]["breakdown"][role]
          without_inventory[role] = compare(missing)
        yield field, case, without_inventory[role][field]["status"]
        continue
      changed = deepcopy(doc)
      pointer = row["pointer"]
      if field == "layer_types":
        layers = changed["components"][index]["layers"]
        layers[-1]["type"] = edit
        pointer += f"/{len(layers) - 1}/type"
      else:
        changed["components"][index]["architecture"][field] = edit
      if edit is None:
        changed["evidence"][pointer] = {"state": "unknown", "reason": "unavailable_metadata"}
      after = compare(changed)
      result = after.pop(field)
      if after != {k: r for k, r in rows.items() if k != field}:
        raise ValueError(f"unrelated framework result changed for {component} {field}")
      yield field, case, result["status"]


def score(original: Path | None, extra: Path) -> dict:
  """Score the second expansion alone when no original cohort is supplied."""
  counts = Counter()
  semantic_counts = Counter()
  groups = defaultdict(Counter)
  framework_checks = defaultdict(Counter)
  gaps = defaultdict(Counter)
  gap_counts = Counter()
  uncompared_keys = defaultdict(Counter)
  components = 0
  issues, unavailable = [], []

  def collect(name: str, config: dict, doc: dict) -> None:
    nonlocal components
    components += len(doc["components"])
    family = config["model_type"]
    dense = (
      family == "granitemoehybrid"
      and config.get("num_local_experts") == config.get("num_experts_per_tok") == 0
    ) or (
      family == "nemotron_h"
      and bool(config.get("hybrid_override_pattern"))
      and "E" not in config["hybrid_override_pattern"]
      and config.get("layers_block_type") is None
      and config.get("layer_types") is None
    )
    for index, component in enumerate(doc["components"]):
      scope, prefix = _config_scope(config, component["id"])
      text_tower = family in _TEXT_TOWERS and component["id"] == "text"
      backbone = _TEXT_TOWERS[family] if text_tower else family
      targets = []
      inactive_fields = set()
      for field, trials in measure(config, doc, index).items():
        if trials["unchanged"] == "undeclared":
          reason = gap_reason(doc, index, field)
          group = f"{family}/{field}"
          candidates = {field, *_DECLARATIONS.get(field, ())[1:], *_EXTRA_KEYS.get(field, ())}
          for key in candidates:
            if scope.get(key) is not None:
              uncompared_keys[group][f"{prefix}/{key}"] += 1
              if reason == "missing_declaration":
                reason = "uncompared_declaration"
          gaps[group][reason] += 1
          gap_counts[reason] += 1
          if reason == inactive_gap(backbone, field):
            inactive_fields.add(field)
          if (
            (field != "layer_types" and reason in _FRAMEWORK_GAPS)
            or (
              field == "layer_types" and backbone in _SCHEDULE_FAMILIES and reason in _SCHEDULE_GAPS
            )
            or field in inactive_fields
          ):
            targets.append(field)
        if trials["unchanged"] == "not_applicable" and (
          not dense or _expert_inventory(doc, index, field) != "zero_inventory"
        ):
          trials["unchanged"] = "unknown"
        for case, status in trials.items():
          label = f"{case}.{status}"
          tally = semantic_counts if field in SEMANTIC_FIELDS else counts
          tally[label] += 1
          groups[f"{family}/{field}"][label] += 1
          expected = {
            "unchanged": "match",
            "absent": "unknown",
            "conflicting": "conflict",
            "missing_router": "unknown",
          }.get(case, "mismatch")
          if dense and case == "unchanged" and field in ("num_experts", "num_experts_per_tok"):
            expected = "not_applicable"
          if status not in (expected, "inapplicable", "undeclared"):
            issues.append([name, component["id"], field, case, status])
      if targets:
        for field, case, status in measure_framework(
          config if text_tower else scope, doc, index, targets
        ):
          framework_checks[f"{family}/{field}"][f"{case}.{status}"] += 1
          unchanged = "not_applicable" if field in inactive_fields else "match"
          if status != {"unchanged": unchanged, "changed": "mismatch", "absent": "unknown"}[case]:
            issues.append([name, component["id"], field, f"framework.{case}", status])

  if original is not None:
    for name in SOURCES:
      doc = json.loads((original / f"{name}.json").read_bytes())
      collect(name, public_config(name), doc)
  for pin in load_pins(expansion=original is None):
    name = pin["repo"].replace("/", "--")
    path = extra / f"{name}.json"
    if not path.is_file():
      unavailable.append(pin["repo"])
      continue
    doc = json.loads(path.read_bytes())
    root = Path(HF_HUB_CACHE) / f"models--{name}" / "snapshots" / pin["revision"]
    lock = {"model_id": pin["repo"], "revision": pin["revision"], "raw_sha256": pin["sha256"]}
    config, identity = bind_source((root / "config.json").read_bytes(), doc, lock)
    if identity != "captured":
      raise ValueError(f"missing snapshot identity for {name}")
    if [c["id"] for c in doc["components"]] != ["text"]:
      raise ValueError(f"expected one text component for {name}")
    collect(name, config, doc)
  return {
    "coverage": {
      "components": components,
      "positions": components * (len(FIELDS) + len(SEMANTIC_FIELDS)),
      "gap_counts": gap_counts,
      "gaps_by_family_field": gaps,
      "uncompared_keys": uncompared_keys,
    },
    "counts": counts,
    "semantic_counts": semantic_counts,
    "by_family_field": groups,
    "framework_checks": framework_checks,
    "issues": issues,
    "unavailable": unavailable,
  }


def unavailable_pins(expansion: bool) -> set[str]:
  if expansion:
    return {"microsoft/Phi-3.5-MoE-instruct", "apple/OpenELM-270M"}
  return {
    "NX-AI/xLSTM-7b",
    "baidu/Unlimited-SVG",
    "deepseek-ai/DeepSeek-OCR",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "meta-llama/Llama-3.1-8B-Instruct",
  }


def passed(report: dict, *, expansion: bool = False) -> bool:
  """Do not let missing samples or fewer eligible fields improve the score."""
  if not set(report["unavailable"]) <= unavailable_pins(expansion):
    return False
  if not coverage_matches(report):
    return False
  required_checks = {}
  schedules = 0
  for key, reasons in report["coverage"]["gaps_by_family_field"].items():
    family, _, field = key.partition("/")
    family = _TEXT_TOWERS.get(family) or family
    n = sum(reasons.get(kind, 0) for kind in _FRAMEWORK_GAPS)
    if field == "layer_types":
      if family not in _SCHEDULE_FAMILIES:
        continue
      n = sum(reasons.get(kind, 0) for kind in _SCHEDULE_GAPS)
      schedules += n
    gap = inactive_gap(family, field)
    inactive = reasons.get(gap, 0) if gap else 0
    if n or inactive:
      cases = {"changed.mismatch": n + inactive, "absent.unknown": n + inactive}
      if n:
        cases["unchanged.match"] = n
      if inactive:
        cases["unchanged.not_applicable"] = inactive
      required_checks[key] = cases
  totals = Counter()
  for group in required_checks.values():
    totals.update(group)
  widths = ("falcon",) if expansion else ("bloom", "falcon", "gpt_neo", "gptj", "qwen4_moe")
  behavior = (
    {"falcon/activation": 1, "lfm2/activation": 3, "olmo/norm_eps": 1}
    if expansion
    else {
      "falcon/activation": 1,
      "bloom/activation": 1,
      "lfm2_moe/activation": 1,
      "rwkv/activation": 1,
      "opt/norm_eps": 3,
      "bart/norm_eps": 2,
      "distilbert/norm_eps": 1,
      "gptj/rope_theta": 1,
      **{
        f"{f}/layer_types": 1
        for f in ("bert", "bloom", "distilbert", "electra", "roberta", "xlm-roberta")
      },
    }
  )
  if (
    report.get("framework_checks") != required_checks
    or any(f"{family}/intermediate_size" not in required_checks for family in widths)
    or any(required_checks.get(k, {}).get("unchanged.match", 0) < n for k, n in behavior.items())
    or (
      not expansion
      and any(
        not required_checks.get(f"{family}/{field}", {}).get("unchanged.not_applicable")
        for family in _ENCODER_BLOCKS
        for field in _INACTIVE_EXPERT_FIELDS
      )
    )
    or (
      not expansion
      and any(
        required_checks.get(f"{f}/rope_theta", {}).get("unchanged.not_applicable", 0)
        < {"bart": 2, "t5": 2, "opt": 3}.get(f, 1)
        for f in NON_ROTARY_TEXT_FAMILIES
      )
    )
    or schedules < (45 if expansion else 39)
    or totals["unchanged.match"] - schedules < (24 if expansion else 50)
    or (
      expansion
      and any(
        required_checks.get(k, {}).get("unchanged.not_applicable", 0)
        < (2 if k == "granitemoehybrid/rope_theta" else 1)
        for k in _HYBRID_INACTIVE
      )
    )
    or totals["unchanged.not_applicable"] < (242 if expansion else 194)
  ):
    return False
  # Both Granite Hybrid pins explicitly disable the declared rotary base.
  dimensions, semantics = (379, 219) if expansion else (298, 165)
  # Aggregate gains elsewhere cannot replace the two Granite controls
  # or either of Qwen4's equal-width declarations.
  required = (
    {"granitemoehybrid/shared_intermediate_size": 2}
    if expansion
    else {
      "qwen4_moe/moe_intermediate_size": 1,
      "qwen4_moe/shared_intermediate_size": 1,
      "rwkv/max_position_embeddings": 1,
    }
  )
  for key, limit in required.items():
    trials = report["by_family_field"].get(key, {})
    if any(
      trials.get(case, 0) < limit
      for case in ("unchanged.match", "changed.mismatch", "absent.unknown")
    ):
      return False
  minimum = {
    "unchanged.match": dimensions,
    "changed.mismatch": dimensions,
    "absent.unknown": dimensions,
    "swapped.mismatch": 78 if expansion else 32,
    "equal_size.mismatch": 98 if expansion else 84,
  }
  if expansion:
    minimum["unchanged.not_applicable"] = 4
    minimum["unexpected.mismatch"] = 4
    minimum["missing_router.unknown"] = 4
  semantic = {
    "unchanged.match": semantics,
    "changed.mismatch": semantics,
    "absent.unknown": semantics,
    "conflicting.conflict": 44 if expansion else 23,
    "reordered.mismatch": 8 if expansion else 5,
  }
  return (
    not report["issues"]
    and report["coverage"]["components"] >= (54 if expansion else 44)
    and all(report["counts"].get(key, 0) >= limit for key, limit in minimum.items())
    and all(report["semantic_counts"].get(key, 0) >= limit for key, limit in semantic.items())
  )


if __name__ == "__main__":
  if len(sys.argv) != 3:
    raise SystemExit("expected ORIGINAL_REPORTS FIRST_REPORTS or --expansion SECOND_REPORTS")
  expansion = sys.argv[1] == "--expansion"
  report = score(None if expansion else Path(sys.argv[1]), Path(sys.argv[2]))
  print(json.dumps(report, sort_keys=True))
  raise SystemExit(int(not passed(report, expansion=expansion)))
