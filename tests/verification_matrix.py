"""Offline field audit of the two generative batches and pinned reference fixtures."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from checkpoint_cohort import check_capture, pair_checkpoint, unavailable_archive, validated
from evidence_mutations import (
  _TEXT_TOWERS,
  _UNKNOWN_CONTEXT,
  FIELDS,
  SEMANTIC_FIELDS,
  framework_model,
)
from generative_cohort import (
  PUBLIC_REQUESTS,
  RWKV_BATCHES,
  GemmaColdStartError,
  check_cache_step,
  check_inventory,
  expert_activity,
  load_pins,
)
from huggingface_hub.constants import HF_HUB_CACHE
from matrix_controls import numerical_controls, observation, release_controls
from matrix_report import backed_match, canonical, storage_widths
from operator_gaps import audit as operator_audit
from operator_gaps import check_router_work, expanded_products, scalar_work, traced_products
from test_sharded_headers import DEEPSEEK_FP8, PAIRED, SMOL
from test_upstream import FIXTURES, SOURCES, SPEECH_CONFIGS, T5_VARIANTS

from llm_dag_tracer import GraphIR, arithmetic
from llm_dag_tracer.causal_inventory import full_model
from llm_dag_tracer.schema import ParamBreakdown, read_json_unique
from llm_dag_tracer.semantics import PARTIAL_ROTARY_FAMILIES, check_paths
from llm_dag_tracer.verify import (
  _DECLARATIONS,
  _RECURRENT_FAMILIES,
  _config_scope,
  _field_evidence,
  _known_field,
  _row,
  attention_geometry,
  bind_config,
  bind_source,
  compare_config,
  compare_framework_fields,
  output_projection,
  recurrent_geometry,
  verify_sources,
)


def public_cases(pins: list[dict], rows: list[dict]) -> list[dict]:
  planned = {p["repo"]: p for p in load_pins(pins)}
  results = {}
  for row in rows:
    repo = row["repo"]
    pin = planned.get(repo)
    if not pin or repo in results or any(row.get(k) != v for k, v in pin.items()):
      raise ValueError(f"foreign or duplicate batch result for {repo}")
    status, stage = row["status"], row["stage"]
    if (
      status not in {"skipped", "passed", "missing", "failed", "unsupported"}
      or (status == "skipped") != bool(pin.get("skip"))
      or (status == "passed" and stage != "report")
      or not stage
    ):
      raise ValueError(f"invalid native outcome for {repo}")
    results[repo] = {"status": status, "stage": stage}
  cases = []
  for repo, pin in planned.items():
    case = dict(pin, cohort="public", name=repo.replace("/", "--"), components=["text"])
    case["native"] = results.get(repo, {"status": "missing", "stage": "batch_result"})
    if pin.get("skip"):
      case["excluded"] = pin["skip"]
    cases.append(case)
  return cases


def references() -> list[dict]:
  return [
    {
      "cohort": "reference",
      "name": name,
      "repo": repo,
      "revision": revision,
      "sha256": digest,
      "components": ["decoder", "text_encoder"] if name in ("bart-base", "t5-small") else ["text"],
    }
    for name, (repo, revision, digest) in SOURCES.items()
  ]


def reference_input(case: dict) -> bytes:
  raw = (FIXTURES / (case["name"] + ".json")).read_bytes()
  if hashlib.sha256(raw).hexdigest() != case["sha256"]:
    raise ValueError(f"wrong reference digest for {case['name']}")
  if case["name"] == "qwen2-audio-7b":
    # Reproduce the pinned whitespace from evidence_conformance.check_speech.
    return raw.replace(b"],\n", b"], \n", 1)
  if case["name"] == "qwen3-embedding-8b":
    # write_sentence_repo serializes the pinned config for the pooling fixture.
    return json.dumps(read_json_unique(raw)).encode()
  return raw


def check_reference(case: dict, doc: dict) -> None:
  identity = doc["identity"]
  if (
    any(identity.get(key) not in (None, case["repo"]) for key in ("model_id", "source"))
    or identity.get("source_revision") not in (None, case["revision"])
    or sorted(c["id"] for c in doc["components"]) != case["components"]
  ):
    raise ValueError(f"wrong reference scope for {case['name']}")
  raw = reference_input(case)
  if case["name"] == "umt5-small":
    from transformers import UMT5Config

    effective = UMT5Config.from_dict(read_json_unique(raw)).to_dict()
    for key in ("_name_or_path", "_commit_hash"):
      effective.pop(key, None)
    digest = hashlib.sha256(
      json.dumps(effective, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if identity.get("config_origin") != "effective" or digest != identity.get("config_sha256"):
      raise ValueError("wrong effective UMT5 reference")
  else:
    bind_config(raw, doc)


def read_capture(case: dict, binary: Path, path: Path) -> dict | None:
  if not path.is_file():
    case["report"] = "missing"
    return None
  doc = validated(binary, path)
  if case["cohort"] == "public":
    if case["native"]["status"] != "passed":
      raise ValueError(f"unexpected report for {case['repo']}")
    check_capture(case, doc)
  else:
    check_reference(case, doc)
  case.update(
    report="present",
    report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    provenance=doc["provenance"],
  )
  return doc


def captures(binary: Path, first: Path, second: Path, reference: Path):
  batches = []
  for expansion, directory in enumerate((first, second)):
    pins = load_pins(expansion=bool(expansion))
    rows = read_json_unique((directory / "result.json").read_bytes())["rows"]
    cases = public_cases(pins, rows)
    for case in cases:
      case["batch"] = "expansion" if expansion else "primary"
    batches.append((directory / "reports", cases))
  load_pins([pin for _, cases in batches for pin in cases])
  for root, cases in [*batches, (reference, references())]:
    extra = {p.stem for p in root.glob("*.json")} - {c["name"] for c in cases}
    if extra:
      raise ValueError(f"unexpected reports {sorted(extra)}")
    for case in cases:
      yield case, read_capture(case, binary, root / (case["name"] + ".json"))


def cell(
  doc: dict, component: str, group: str, rows: list[dict], *, profile: dict | None = None
) -> dict:
  """Combine verifier comparisons for a single claim. Keep all underlying observations."""
  if not rows:
    raise ValueError("missing verification rows")
  field, unit = rows[0]["field"], rows[0]["unit"]
  comparisons = []
  states = set()
  for row in rows:
    if (row["field"], row["unit"]) != (field, unit):
      raise ValueError(f"incompatible comparisons for {field}")
    proof = _field_evidence(doc, row["pointer"], row["observed"])
    detail = dict(row, evidence=proof)
    if detail not in comparisons:
      comparisons.append(detail)
    state = row["status"]
    if state not in {
      "match",
      "unknown",
      "conflict",
      "mismatch",
      "unsupported",
      "partial",
      "not_applicable",
    }:
      raise ValueError(f"unexpected verification state {state}")
    if state == "match":
      state = "verified" if row["source"] and row["expected"] is not None else "unknown"
    if state == "not_applicable" and not (
      row["reason"] == "routing_disabled"
      or (
        row["expected"] is None
        and row["observed"] is None
        and (row["source"] or "").startswith("framework_model:")
      )
    ):
      state = "unknown"
    states.add(state)
  if "conflict" in states or {"not_applicable", "verified"} <= states:
    status = "conflict"
  elif "mismatch" in states:
    status = "mismatch"
  elif "partial" in states or ("verified" in states and len(states) > 1):
    status = "partial"
  elif "unknown" in states:
    status = "unknown"
  elif "unsupported" in states:
    status = "unsupported"
  else:
    (status,) = states
  return {
    "group": group,
    "component": component,
    "field": field,
    "unit": unit,
    "profile": profile or {},
    "status": status,
    "comparisons": comparisons,
  }


ARCHITECTURE = (*FIELDS, *SEMANTIC_FIELDS, "rope_scaling")


def missing_architecture(component: str):
  units = {
    "layer_types": "schedule",
    "rope_theta": "base",
    "rope_scaling": "settings",
    "num_shared_experts": "experts",
  }
  for field in ARCHITECTURE:
    yield {
      "group": "architecture",
      "component": component,
      "field": field,
      "unit": units.get(field, _DECLARATIONS.get(field, ("channels",))[0]),
      "profile": {},
      "status": "unknown",
      "reason": "missing_report",
      "comparisons": [],
    }


def check_non_rotary(model, graph):
  """Reject alternate rotary paths even if they add no trainable parameters."""

  def marker(name):
    return any(part in name.lower() for part in ("rotary", "rope", "inv_freq"))

  positions = {n.id for n in graph.nodes if n.label == "position_ids"}
  if (
    graph.model.rope_scaling is not None
    or any(
      marker(name) or marker(type(m).__name__) or getattr(m, "rotary_emb", None) is not None
      for name, m in model.named_modules(remove_duplicate=False)
    )
    or any(marker(name) for name, _ in model.named_buffers())
    or any(
      marker(n.namespace)
      or marker(n.op)
      or marker(n.label)
      or n.op in ("aten.cos.default", "aten.sin.default", "aten.polar.default")
      or any(t.source_node_id in positions for t in n.inputs)
      for n in graph.nodes
    )
  ):
    raise ValueError(f"unexpected rotary or position path in {graph.trace.mode}")


def effective_rotary(config, doc, model, runtime, fields):
  """Keep the absent declaration separate from what the paired paths actually use."""
  item = doc["components"][0]
  original = fields["rope_scaling"]
  if (
    config.get("rope_scaling") is not None
    or "rope_parameters" in config
    or original["status"] != "unknown"
    or original["comparisons"][0]["reason"] != "missing_declaration"
  ):
    return original
  profiles = [profile(t) for t in item["traces"]]
  if len(profiles) != 2 or {p["mode"] for p in profiles} != {"prefill", "decode"}:
    return original

  def proved(field, source, *, decode_only=False):
    rows = [r for r in runtime if r["field"] == field and r["component"] == item["id"]]
    required = [p for p in profiles if not decode_only or p["mode"] == "decode"]
    return [r["profile"] for r in rows] == required and all(
      r["status"] == "verified"
      and len(r.get("comparisons", [])) == 1
      and r["comparisons"][0].get("source") == source
      and backed_match(r, r["comparisons"][0])
      for r in rows
    )

  cfg = model.config
  family = cfg.model_type
  recurrent = family in _RECURRENT_FAMILIES
  if not proved("seq_len", "GraphIR"):
    return original
  if recurrent:
    # RWKV checks the prefill owners and residuals but only decode consumes history.
    state = "rwkv_state" if family == "rwkv" else "selective_state"
    if not proved(state, "framework_model:recurrent_geometry", decode_only=family == "rwkv"):
      return original
  elif not proved("attention_geometry", "framework_model:attention_geometry"):
    return original
  params = getattr(cfg, "rope_parameters", None)
  arch = item["architecture"]
  scaling = arch.get("rope_scaling")
  metadata = {
    "input": "null" if "rope_scaling" in config else "omitted",
    "scope": "effective",
    "declaration": original["comparisons"][0],
    "profiles": profiles,
  }
  if recurrent or family in ("nemotron_h", "zamba"):
    # Zamba declares a base, but its shared attention consumes unrotated Q/K.
    if (
      params is not None
      or scaling is not None
      or "partial_rotary_factor" in config
      or fields["layer_types"]["status"] != "verified"
      or fields["rope_theta"]["status"] != ("verified" if family == "zamba" else "not_applicable")
    ):
      return original
    reason = "recurrent_stack" if recurrent else "non_rotary_attention"
    proof = dict(
      original["comparisons"][0],
      status="not_applicable",
      reason=reason,
      source="framework_model:" + type(model).__name__,
      pointer="blocks" if family == "rwkv" else "layers",
      evidence={"state": "not_applicable", "reason": reason},
    )
    return dict(original, status="not_applicable", reason=reason, comparisons=[proof], **metadata)
  if not isinstance(params, dict) or params.get("rope_type") != "default":
    return original
  partial = cfg.model_type in PARTIAL_ROTARY_FAMILIES
  key = "partial_rotary_factor"
  if partial:
    pointer = original["comparisons"][0]["pointer"]
    if (
      set(params) != {"rope_type", "rope_theta", key}
      or not isinstance(scaling, dict)
      or type(scaling.get(key)) not in (float, int)
      or type(config.get(key, params[key])) not in (float, int)
      or config.get(key, params[key]) != params[key]
      or fields["layer_types"]["status"] != "verified"
      or any(not _known_field(doc, f"{pointer}/{k}", scaling.get(k)) for k in params)
    ):
      return original
  elif set(params) != {"rope_type", "rope_theta"} or scaling is not None or key in config:
    return original
  rotary = getattr(model, "rotary_emb", None)
  locator = "rotary_emb/inv_freq"
  if family == "recurrent_gemma":
    # compare_framework_fields checked every original owner. Both graph
    # measurements also rebuilt each frequency grid independently on CPU.
    active = [i for i, kind in enumerate(cfg.layer_types) if kind == "sliding_attention"]
    if not active or any(
      fields[key]["status"] != "verified" for key in ("num_attention_heads", "num_key_value_heads")
    ):
      return original
    rotary = model.layers[active[0]].temporal_block.rotary_emb
    locator = "layers/*/temporal_block/rotary_emb/inv_freq"
    metadata["layers"] = active
  if cfg.model_type == "granitemoehybrid" and cfg.position_embedding_type == "nope":
    proof = fields["rope_theta"]
    if rotary is not None or proof["status"] != "not_applicable":
      return original
    result = dict(
      original,
      status="not_applicable",
      reason="non_rotary_attention",
      comparisons=proof["comparisons"],
    )
  else:
    width = arch.get("head_dim")
    if (
      rotary is None
      or type(width) is not int
      or width <= 0
      or any(fields[f]["status"] != "verified" for f in ("rope_theta", "head_dim"))
      or arch.get("rope_theta") != params["rope_theta"]
    ):
      return original
    measured = 2 * rotary.inv_freq.numel()
    expected = {"rope_type": "default", "rotary_width": width}
    observed = {"rope_type": rotary.rope_type, "rotary_width": measured}
    if partial:
      size = int(width * params[key])
      expected.update(settings=params, rotary_width=size, unrotated_width=width - size)
      observed.update(settings=scaling, unrotated_width=width - measured)
    result = observation(
      "architecture",
      "rope_scaling",
      {},
      expected,
      observed,
      "settings",
      "framework_model:" + type(rotary).__name__,
      locator,
    )
  return dict(result, **metadata)


def architecture(config: dict, doc: dict, index: int, *, runtime: list[dict] | None = None):
  item = doc["components"][index]
  component = item["id"]
  declared = compare_config(config, doc, component)
  limit = "max_position_embeddings"
  if config["model_type"] in _UNKNOWN_CONTEXT and config.get(limit) is None:
    row = next(r for r in declared if r["field"] == limit)
    if item.get("architecture", {}).get(limit, False) is not None or doc["evidence"].get(
      row["pointer"]
    ) != {"state": "unknown", "reason": "unavailable_metadata"}:
      raise ValueError("unproven context limit")
  scope, _ = _config_scope(config, component)
  model = framework_model(config if config["model_type"] in _TEXT_TOWERS else scope, component)
  supplemental = {r["field"]: r for r in compare_framework_fields(model, doc, component)}
  fields = {}
  for field in ARCHITECTURE:
    raw = [r for r in declared if r["field"] == field]
    if not raw:
      # Optional expert widths and counts have no declaration row on dense stacks.
      raw = [
        _row(
          doc,
          field,
          f"/components/{index}/architecture/{field}",
          item.get("architecture", {}).get(field),
          None,
          None,
          "experts" if field == "num_shared_experts" else "channels",
        )
      ]
    if (
      len(raw) == 1
      and raw[0]["status"] == "unknown"
      and raw[0]["expected"] is None
      and field in supplemental
    ):
      result = cell(doc, component, "architecture", [supplemental[field]])
      result["declaration"] = raw[0]
    else:
      result = cell(doc, component, "architecture", raw)
    fields[field] = result
  if index == 0 and component == "text" and runtime:
    fields["rope_scaling"] = effective_rotary(scope, doc, model, runtime, fields)
  yield from fields.values()


def complete_inventory(case: dict) -> None:
  if case["cohort"] != "public":
    return
  present = {(c["group"], c["field"]) for c in case["cells"]}
  required = {
    "task": dict.fromkeys(("architectures", "resolved_class", "model_type"), "class"),
    "layers": {"representative": "indices"},
    "parameters": {
      **dict.fromkeys(
        (*ParamBreakdown.model_fields, "unique", "active_incl_embedding", "active_excl_embedding"),
        "parameters",
      ),
      "tie_word_embeddings": "boolean",
      **{
        f"{kind}_{unit}": unit
        for kind in ("persistent", "non_persistent")
        for unit in ("bytes", "elements")
      },
    },
  }
  for group, fields in required.items():
    for key, unit in fields.items():
      if (group, key) not in present:
        case["cells"].append(
          {
            "component": "text",
            "group": group,
            "field": key,
            "unit": unit,
            "profile": {},
            "comparisons": [],
            "status": "unknown",
            "reason": "missing_inventory",
          }
        )


def inventory(doc: dict, index: int, checks: dict):
  item = doc["components"][index]
  groups = {}
  for row in checks["rows"]:
    field = row["field"]
    if field in ("architectures", "resolved_class", "model_type"):
      group = "task"
    elif field == "representative":
      group = "layers"
    elif row["pointer"].startswith(f"/components/{index}/parameters/"):
      group = "parameters"
      if field == "tie_word_embeddings" and row["expected"] is None and row["source"] is None:
        continue
    else:
      continue
    groups.setdefault((group, field), []).append(row)
  for (group, _), rows in groups.items():
    yield cell(doc, item["id"], group, rows)


def parent_parameters(doc: dict, inventory: dict):
  # The official parent counts tied objects once, including a shared LM head.
  observed = doc.get("parent_parameters") or {}
  for key in ("unique", "encoder", "decoder", "parent_only", "shared"):
    origin = {"unique": "parent", "encoder": "text_encoder"}.get(key, key)
    if origin not in inventory:
      continue
    row = _row(
      doc,
      key,
      "/parent_parameters/" + key,
      observed.get(key),
      inventory.get(origin),
      "framework_model:parent",
      "parameters",
    )
    yield cell(doc, "parent", "parameters", [row])


STORAGE = {
  "tensor_shapes": "issues",
  "storage_dtype": "issues",
  "storage_bytes": "bytes",
  "shard_ownership": "shards",
  "index_total_size": "bytes",
}


def storage_cells(pair: dict | None, reason: str = "missing_pair"):
  """Split only the independent checks completed inside pair_checkpoint."""
  for field, unit in STORAGE.items():
    result: dict = {
      "group": "checkpoint",
      "component": "text",
      "field": field,
      "unit": unit,
      "profile": {"source": "archive"},
      "comparisons": [],
    }
    if pair is None:
      yield dict(result, status="unknown", reason=reason)
      continue
    inv = pair["inventory"]
    indexed = "index_sha256" in pair
    if not indexed and field in ("index_total_size", "shard_ownership"):
      yield dict(result, status="not_applicable", reason="single_file")
      continue
    if indexed and inv["shards"] != pair["index"]["shards"] and field != "shard_ownership":
      yield dict(result, status="unknown", reason="incomplete_shard_inventory")
      continue
    # The pinned reader rejects non-contiguous ranges or wrong shard ownership.
    source = "checkpoint_header"
    status = "match"
    expected, observed = [], []
    if field == "index_total_size":
      expected = inv["storage_bytes"]
      observed = pair["index"].get("total_size")
      if observed is None:
        yield dict(result, status="unknown", reason="missing_index_total_size")
        continue
      source = "index.metadata.total_size"
      if expected != observed:
        status = "conflict"
    elif field == "storage_bytes":
      # The per-dtype byte totals and storage_bytes both come from the offsets.
      # Use the stored shapes and widths as the independent side instead.
      expected, dtypes = storage_widths(inv)
      if expected is None:
        yield dict(result, status="unknown", reason="missing_storage_width_or_count")
        continue
      observed = inv["storage_bytes"]
      invalid = sorted(k for k, issues in inv["issues"].items() if "bytes" in issues)
      if invalid or dtypes or type(observed) is not int:
        status = "mismatch"
        result.update(reason="invalid_storage_ranges", tensors=invalid)
        if dtypes:
          result["dtypes"] = dtypes
    elif field == "shard_ownership":
      expected = pair["index"]["shards"]
      observed = inv["shards"]
    else:
      source = "framework_model:stored_tensors"
      relevant = {"dtype"} if field == "storage_dtype" else {"shape", "missing", "unexpected"}
      observed = sorted(k for k, issues in inv["issues"].items() if relevant.intersection(issues))
    if status == "match" and expected != observed:
      status = "mismatch"
    result.update(status="verified" if status == "match" else status)
    result["comparisons"].append(
      {
        "field": field,
        "status": status,
        "unit": unit,
        "source": source,
        "pointer": "/archive/inventory",
        "expected": expected,
        "observed": observed,
        "reason": {
          "match": "exact",
          "conflict": "index_range_disagreement",
          "mismatch": result.get("reason", "different_value"),
        }[status],
        "evidence": {"header_sha256": inv["header_sha256"], "shards": inv.get("shards", 1)},
      }
    )
    yield result


def checkpoint(case: dict, doc: dict | None, binary: Path, paired: Path | None):
  if case["cohort"] != "public":
    return
  pair = None
  reason = "missing_report"
  if doc:
    case["native_weights"] = {
      t["mode"]: t["weights"]["status"] for t in doc["components"][0]["traces"]
    }
    repo = case["repo"]
    if repo not in (*PAIRED, SMOL, *DEEPSEEK_FP8):
      gap = unavailable_archive(case)
      case["archive_gap"] = gap
      reason = gap["reason"]
    elif paired is None:
      reason = "archive_not_requested"
    else:
      if not __debug__:
        raise ValueError("archive fixtures require enabled assertions")
      path = paired / (repo.split("/")[-1].lower() + ".json")
      reason = "missing_pair"
      if path.is_file():
        pair = pair_checkpoint(doc, validated(binary, path), include_index=True)
        case["archive"] = pair
  case["cells"].extend(storage_cells(pair, reason))


def graph_bytes(group: Path) -> list[bytes]:
  manifest = group / "graphs.sha256"
  if not manifest.is_file():
    raise ValueError(f"missing capture digests at {group}")
  expected = manifest.read_text().splitlines()
  files = [group / f"{i}.json" for i in range(len(expected))]
  if not files or set(files) != set(group.glob("*.json")):
    raise ValueError(f"missing or extra graph in {group}")
  data = [file.read_bytes() for file in files]
  if [hashlib.sha256(raw).hexdigest() for raw in data] != expected:
    raise ValueError(f"graph digest mismatch at {group}")
  return data


def profile(trace: dict) -> dict:
  return {key: trace[key] for key in ("mode", "batch_size", "seq_len", "cache_len", "dtype")}


def plan_paths(case: dict):
  """Keep the two pinned public requests in scope even without captures."""
  if case["cohort"] != "public":
    return
  required = {
    "trace": {
      "inputs": "tensors",
      "outputs": "tensors",
      "dtype": "dtype",
      "folded": "boolean",
      "batch_size": "sequences",
      "seq_len": "tokens",
      "cache_len": "tokens",
      "granularity": "setting",
      "export_strategy": "setting",
    },
    "paths": {"output_tied": "boolean"},
    "compute": {
      "full_flops": "FLOPs",
      "traced_flops": "FLOPs",
      "scalar_flops": "FLOPs",
      "coverage": "coverage",
      "flops_per_mac": "FLOPs/MAC",
      "traced_activation_bytes": "bytes",
      "full_activation_bytes": "bytes",
    },
    "cache": {
      "cache_kind": "layout",
      "per_layer_elems_per_token": "elements",
      "total_elems_per_token": "elements",
      "total_bytes_per_token": "bytes",
      "fixed_state_bytes": "bytes",
    },
  }
  present = {(r["group"], r["field"], r["profile"].get("mode")) for r in case["cells"]}
  for request in PUBLIC_REQUESTS:
    mode = request["mode"]
    for group, fields in required.items():
      if group == "cache" and mode == "prefill":
        continue
      for key, unit in fields.items():
        if (group, key, mode) not in present:
          case["cells"].append(
            {
              "component": "text",
              "group": group,
              "field": key,
              "unit": unit,
              "profile": request.copy(),
              "comparisons": [],
              "status": "unknown",
              "reason": "missing_report"
              if case["report"] == "missing"
              else "missing_measurement"
              if "graph_sha256" in case
              else "graphs_not_requested",
            }
          )


def trace_cells(doc: dict, checks: dict):
  item = doc["components"][0]
  for i, trace in enumerate(item["traces"]):
    scope = profile(trace)
    prefix = f"graph_{trace['mode']}_"
    for row in checks["rows"]:
      if not row["pointer"].startswith(f"/components/0/traces/{i}/"):
        continue
      field = row["field"].removeprefix(prefix)
      if field in ("inputs", "outputs", "dtype", "folded"):
        yield cell(doc, "text", "trace", [dict(row, field=field)], profile=scope)


def runtime_cells(config: dict, doc: dict, graphs: dict[str, bytes]):
  import torch

  model = full_model(config)
  item = doc["components"][0]
  for i, t in enumerate(item["traces"]):
    mode = t["mode"]
    scope = profile(t)
    graph = GraphIR.model_validate_json(graphs[mode])
    if config["model_type"] in _UNKNOWN_CONTEXT:
      # A successful request and the tokenizer sentinel are not position limits.
      bound = config.get("max_position_embeddings")
      if (
        (bound is not None and (type(bound) is not int or not 0 < bound < 2**63))
        or getattr(model.config, "max_position_embeddings", None) != bound
        or graph.model.max_position_embeddings != bound
      ):
        raise ValueError(f"{mode} unproven context limit")
    path = f"/components/0/traces/{i}"
    for key in ("batch_size", "seq_len", "cache_len", "granularity", "export_strategy"):
      row = _row(
        doc,
        key,
        path + "/" + key,
        t.get(key),
        getattr(graph.trace, key),
        "GraphIR",
        {"batch_size": "sequences", "seq_len": "tokens", "cache_len": "tokens"}.get(key, "setting"),
      )
      yield cell(doc, "text", "trace", [row], profile=scope)
    attention = attention_geometry(model, graph)
    recurrent = recurrent_geometry(model, graph)
    if config["model_type"] in _RECURRENT_FAMILIES | {"nemotron_h", "zamba"}:
      check_non_rotary(model, graph)
    arch = item["architecture"]
    if arch.get("num_attention_heads") and not (
      config["model_type"] == "recurrent_gemma"
      and "sliding_attention" not in model.config.layer_types
    ):
      if config.get("kv_lora_rank"):
        expected = "mla"
      elif arch["num_attention_heads"] == arch["num_key_value_heads"]:
        expected = "mha"
      else:
        expected = "mqa" if arch["num_key_value_heads"] == 1 else "gqa"
      yield observation(
        "paths",
        "attention_geometry",
        scope,
        expected,
        attention,
        "layout",
        "framework_model:attention_geometry",
        mode + "/nodes",
      )
    if recurrent:
      yield observation(
        "paths",
        recurrent,
        scope,
        "match",
        check_paths(graph)[recurrent],
        "check",
        "framework_model:recurrent_geometry",
        mode + "/nodes",
      )
    tied = output_projection(model, graph)
    yield observation(
      "paths",
      "output_tied",
      scope,
      item["parameters"]["tie_word_embeddings"],
      tied,
      "boolean",
      "framework_model:output_projection",
      "/components/0/parameters/tie_word_embeddings",
    )
    roles = item["parameters"]["breakdown"]
    if roles["moe_routed"]:
      check_router_work(model, graph)
      paths = check_paths(graph, router_config=model.config)
      for kind in ("expert_routing", "shared_expert_aggregation"):
        if kind == "expert_routing" or roles["moe_shared"]:
          yield observation(
            "paths",
            kind,
            scope,
            "match",
            paths[kind],
            "check",
            "framework_model:router",
            mode + "/nodes",
          )
    if mode == "decode":
      try:
        check_cache_step(model, graph)
        native = True
      except GemmaColdStartError:
        native = False
      if config["model_type"] == "recurrent_gemma":
        result = observation(
          "runtime",
          "native_cache_step",
          scope,
          True,
          native,
          "boolean",
          "framework_model:check_cache_step",
          "decode/cache",
        )
        if not native:
          result.update(
            status="unsupported",
            reason="native_conv_state_width",
            widths={"initial": model.config.hidden_size, "projected": model.config.lru_width},
          )
          result["comparisons"][0].update(status="unsupported", reason=result["reason"])
        yield result
      cache = graph.summary.kv_cache
      if not cache:
        raise ValueError("missing decode cache")
      for key in (
        "cache_kind",
        "per_layer_elems_per_token",
        "total_elems_per_token",
        "total_bytes_per_token",
        "fixed_state_bytes",
      ):
        unit = "bytes" if "bytes" in key else "layout" if key == "cache_kind" else "elements"
        row = _row(
          doc,
          key,
          path + "/cache/" + key,
          t["cache"].get(key),
          getattr(cache, key),
          "framework_model:check_cache_step" if native else "GraphIR",
          unit,
        )
        if not native and row["status"] == "match":
          row.update(status="unknown", reason="native_cache_step_unavailable")
        if key == "per_layer_elems_per_token" and row["status"] == "match":
          missing = [
            j
            for j, v in enumerate(row["observed"])
            if not _known_field(doc, f"{row['pointer']}/{j}", v)
          ]
          if missing:
            row.update(status="unknown", reason="missing_layer_evidence", indices=missing)
        yield cell(doc, "text", "cache", [row], profile=scope)
  if config["model_type"] == "rwkv":
    # Missing prefill state silently starts a new sequence in the official model.
    def check_state(state, batch: int, stage: str) -> None:
      shape = (batch, model.config.hidden_size, model.config.num_hidden_layers)
      if (
        not isinstance(state, (list, tuple))
        or len(state) != 5
        or any(not isinstance(plane, torch.Tensor) or plane.shape != shape for plane in state)
      ):
        raise ValueError(f"RWKV {stage} state requires five planes of shape {shape}")

    with torch.device("meta"), torch.no_grad():
      model.eval()
      for batch in RWKV_BATCHES:
        ids = torch.ones((batch, 13), dtype=torch.long)
        state = model(input_ids=ids, use_cache=True).state
        check_state(state, batch, "prefill")
        step = model(input_ids=ids[:, :1], state=state, use_cache=True)
        check_state(step.state, batch, "decode")
        logits = step.logits
        scope = {
          "mode": "decode",
          "batch_size": batch,
          "seq_len": 1,
          "cache_len": 13,
          "backend": "meta",
          "dtype": str(logits.dtype),
        }
        yield observation(
          "runtime",
          "logits_shape",
          scope,
          [batch, 1, config["vocab_size"]],
          list(logits.shape),
          "shape",
          "framework_model:RWKV",
          "logits",
        )


def compute_cells(doc: dict, graph: GraphIR, *, replay_products: bool = False, model=None):
  component = graph.model.component
  (i,) = [i for i, c in enumerate(doc["components"]) if c["id"] == component]
  traces = doc["components"][i]["traces"]
  (j,) = [j for j, t in enumerate(traces) if t["mode"] == graph.trace.mode]
  trace = traces[j]
  scope = profile(trace)
  path = f"/components/{i}/traces/{j}/compute/"
  coverage = arithmetic.graph_coverage(graph)
  totals = arithmetic.graph_totals(graph)
  for field, expected in {**totals, "coverage": coverage, "flops_per_mac": 2}.items():
    unit = {"coverage": "coverage", "flops_per_mac": "FLOPs/MAC"}.get(
      field, "bytes" if field.endswith("bytes") else "FLOPs"
    )
    row = _row(
      doc, field, path + field, trace.get("compute", {}).get(field), expected, "GraphIR", unit
    )
    result = cell(doc, component, "compute", [row], profile=scope)
    if (replay_products or model is not None) and field == "traced_flops" and expected is not None:
      products = traced_products(graph)
      if sum(products.values()) != expected:
        raise ValueError(f"inconsistent product replay for {component}/{graph.trace.mode}")
      result["product_flops"] = products
    if model is not None and field == "full_flops" and expected is not None:
      result["expanded_product_flops"] = expanded_products(model, graph)
    if field.endswith("_flops") and coverage != "complete" and result["status"] == "verified":
      result.update(status="partial", reason="recorded_products_only")
    yield result
  counts = operator_audit([("graph", graph)])
  if model is not None and counts["recorded_expert_bmm"]:
    (bank,) = counts["recorded_expert_bmm"].values()
    expert_activity(model, graph, products=bank)
  opaque = [r for r in counts["operators"] if r["category"] == "opaque"]
  yield {
    "component": component,
    "group": "compute",
    "field": "scalar_flops",
    "unit": "FLOPs",
    "profile": scope,
    "status": "partial",
    "reason": "explicit_operators_only",
    "subtotal": counts["scalar_flops"],
    **(scalar_work(graph, counts) if model is not None else {}),
    "conditional": counts["conditional"],
    "expert_products": list(counts["recorded_expert_bmm"].values()),
    "other": counts["other"],
    "sdpa": counts["sdpa"],
    "comparisons": [],
  }
  if opaque:
    yield {
      "component": component,
      "group": "compute",
      "field": "opaque_flops",
      "unit": "FLOPs",
      "profile": scope,
      "status": "unknown",
      "reason": "opaque_kernel",
      "sites": opaque,
      "comparisons": [],
    }


def compute_subtotals(cells: list[dict], replayed: list[dict]) -> dict:
  """Compare every saved compute cell with graph replay before exposing its scope."""
  saved = {}
  for i, row in enumerate(cells):
    if row["group"] != "compute":
      continue
    key = row["profile"]["mode"] + "/" + row["field"]
    if key in saved:
      raise ValueError(f"duplicate compute cell {key}")
    saved[key] = (i, row)
  paths = {"prefill": {}, "decode": {}}
  pointers = {}
  for row in replayed:
    mode, field = row["profile"]["mode"], row["field"]
    key = mode + "/" + field
    if key not in saved:
      raise ValueError(f"missing compute cell {key}")
    i, original = saved.pop(key)
    if canonical(original) != canonical(row):
      raise ValueError(f"changed compute cell {key} at cells/{i}")
    paths[mode][field] = row
    pointers[key] = f"/cells/{i}"
  if saved:
    raise ValueError(f"unexpected compute cells {sorted(saved)}")

  checks, claims = {}, {}
  for mode, rows in paths.items():
    claims[mode] = {k: r["status"] for k, r in rows.items() if k.endswith("_flops")}
    for field in ("traced_flops", "full_flops", "scalar_flops"):
      if field not in rows or rows[field]["status"] != "partial":
        raise ValueError(f"expected partial {mode}/{field}")
    traced = rows["traced_flops"]["product_flops"]
    expanded = rows["full_flops"]["expanded_product_flops"]
    scalar = rows["scalar_flops"]
    checks[mode + "/traced_products"] = {
      "status": "verified",
      "flops": sum(traced.values()),
      "by_op": traced,
      "source": pointers[mode + "/traced_flops"],
      "method": "pytorch_product_replay",
    }
    checks[mode + "/expanded_products"] = {
      "status": "verified",
      "flops": sum(expanded.values()),
      "by_role": expanded,
      "source": pointers[mode + "/full_flops"],
      "method": "full_meta_model",
      "included_expert_products": scalar["expert_products"],
    }
    source = pointers[mode + "/scalar_flops"]
    checks[mode + "/arithmetic"] = {
      "status": "verified",
      "flops": scalar["subtotal"],
      "by_op": scalar["explicit_flops"],
      "source": source,
      "method": "expanded_element_counts",
    }
    functions = dict(scalar["other"])
    comparisons = functions.pop("comparisons", None)
    for name, value, status in (
      ("functions", functions, "verified"),
      ("comparisons", comparisons, "verified"),
      ("weight_divisions_by_divisor", scalar.get("weight_divisions_by_divisor"), "verified"),
      ("sdpa", scalar["sdpa"], "reference"),
      ("conditional", scalar["conditional"], "conditional"),
    ):
      checks[mode + "/" + name] = {
        "status": status if value else "no_sites",
        "counts": value,
        "source": source,
      }
    opaque = rows.get("opaque_flops")
    checks[mode + "/opaque"] = {
      "status": "unknown" if opaque else "no_sites",
      "sites": opaque["sites"] if opaque else [],
      "source": pointers.get(mode + "/opaque_flops"),
    }
  return {"checks": checks, "claims": claims}


def operator_references(binary: Path, root: Path):
  for name, (repo, revision, sha) in (SPEECH_CONFIGS | T5_VARIANTS).items():
    folder = root / ("speech" if name in SPEECH_CONFIGS else "t5-variants")
    if name == "umt5-small":
      folder /= "effective"
    components = {"whisper-large-v3": ["decoder", "encoder"], "qwen2-audio-7b": ["audio", "text"]}
    case = {
      "cohort": "operator_reference",
      "repo": repo,
      "revision": revision,
      "sha256": sha,
      "name": name,
      "components": components.get(name, ["decoder", "text_encoder"]),
    }
    yield case, read_capture(case, binary, folder / (name + ".json"))


def export_capture(case: dict, binary: Path, directory: Path, count: int) -> bytes:
  paths = [directory / f"{i}.json" for i in range(count)]
  exported = subprocess.check_output([binary, "evidence", "export", *paths])
  if hashlib.sha256(exported).hexdigest() != case["report_sha256"]:
    raise ValueError(f"wrong graph export for {case['name']}")
  return exported


def captured_graphs(case: dict, binary: Path, graphs: Path) -> tuple[list[bytes], bytes]:
  directory = graphs / case["report_sha256"]
  blobs = graph_bytes(directory)
  return blobs, export_capture(case, binary, directory, len(blobs))


def compute_report(case: dict, doc: dict, blobs: list[bytes], config: dict | None = None):
  case["operator_inputs"] = [hashlib.sha256(data).hexdigest() for data in blobs]
  graphs = [GraphIR.model_validate_json(data) for data in blobs]
  model = None
  if case["cohort"] == "public":
    if config is None:
      raise ValueError("missing full-depth configuration")
    model = full_model(config)
    check_inventory(model, doc["components"][0], graphs)
  for graph in graphs:
    case["cells"].extend(compute_cells(doc, graph, model=model))


def measure_capture(
  case: dict,
  doc: dict,
  binary: Path,
  expansion_cache: Path,
  paired: Path | None,
  blobs: list[bytes],
) -> None:
  import transformers

  if case["provenance"]["transformers_version"] != transformers.__version__:
    raise ValueError(f"wrong build for {case['repo']}")
  lock = None
  if case["cohort"] == "reference":
    raw = reference_input(case)
    config = read_json_unique(raw)
  else:
    cache = expansion_cache if case["batch"] == "expansion" else Path(HF_HUB_CACHE)
    raw = (
      cache / f"models--{case['name']}" / "snapshots" / case["revision"] / "config.json"
    ).read_bytes()
    lock = {"model_id": case["repo"], "revision": case["revision"], "raw_sha256": case["sha256"]}
    config, identity = bind_source(raw, doc, lock)
    if identity != "captured":
      raise ValueError("expected captured identity")
  pair: dict[str, bytes] | None = None
  if lock and blobs:
    pair = dict(zip(("prefill", "decode"), blobs, strict=True))
    case["graph_sha256"] = lock["graph_sha256"] = {
      mode: hashlib.sha256(data).hexdigest() for mode, data in pair.items()
    }
  case["input_sha256"] = hashlib.sha256(raw).hexdigest()
  runtime = list(runtime_cells(config, doc, pair)) if pair else []
  case["cells"] = [
    c for i in range(len(case["components"])) for c in architecture(config, doc, i, runtime=runtime)
  ]
  for i, item in enumerate(doc["components"]):
    checks = verify_sources(raw, doc, item["id"], lock, graphs=pair)
    if pair:
      case["cells"].extend(trace_cells(doc, checks))
      case["cells"].extend(runtime)
    case["cells"].extend(inventory(doc, i, checks))
    if i == 0 and checks["multimodal"]:
      case["parent_inventory"] = checks["multimodal"]
      case["cells"].extend(parent_parameters(doc, checks["multimodal"]))
  complete_inventory(case)
  checkpoint(case, doc, binary, paired)
  if blobs:
    compute_report(case, doc, blobs, config)


def native_graphs(graphs: Path, pins: dict[str, dict]) -> dict[str, Path]:
  """Find the original captures without reading report paths from the candidate."""
  found = {}
  for path in graphs.glob("*/0.json"):
    model = read_json_unique(path.read_bytes())["model"]
    repo = model.get("model_id")
    if repo not in pins:
      continue
    if repo in found:
      raise ValueError(f"duplicate native graphs for {repo}")
    if model.get("source_revision") != pins[repo]["revision"]:
      raise ValueError(f"wrong graph revision for {repo}")
    found[repo] = path.parent
  if missing := pins.keys() - found.keys():
    raise ValueError(f"missing native graphs for {sorted(missing)}")
  return found


def rebuild_native(binary: Path, expansion_cache: Path, graphs: Path, paired: Path) -> dict:
  """Replay the native cohort from pins and captures without a prior matrix."""
  import torch
  import transformers
  from config_inventory import native_pins

  from llm_dag_tracer import __version__

  pins = native_pins()
  if len(pins) != 69:
    raise ValueError("incomplete native worklist")
  groups = native_graphs(graphs, pins)
  cases = public_cases(list(pins.values()), [])
  for case in cases:
    repo = case["repo"]
    case.update(report="present", report_sha256=groups[repo].name)
    blobs, exported = captured_graphs(case, binary, graphs)
    doc = read_json_unique(exported)
    check_capture(case, doc)
    versions = case["provenance"] = doc["provenance"]
    if versions["torch_version"] != torch.__version__ or versions["tracer_version"] != __version__:
      raise ValueError(f"wrong replay build for {repo}")
    measure_capture(case, doc, binary, expansion_cache, paired, blobs)
    if "archive" not in case and "archive_gap" not in case:
      raise ValueError(f"missing paired archive for {repo}")
    # This cohort is pinned to successful captures. Never inherit the candidate's verdict.
    case["native"] = {"status": "passed", "stage": "report"}
    plan_paths(case)
  return {"version": 1, "transformers_version": transformers.__version__, "cases": cases}


def build(
  binary: Path,
  first: Path,
  second: Path,
  reference: Path,
  expansion_cache: Path,
  paired: Path | None = None,
  graphs: Path | None = None,
  controls: bool = False,
  numerics: bool = False,
  patched_numerics: bool = False,
) -> dict:
  import transformers

  cases = []
  for case, doc in captures(binary, first, second, reference):
    cases.append(case)
    if doc is None:
      case["cells"] = [
        cell for component in case["components"] for cell in missing_architecture(component)
      ]
      complete_inventory(case)
      checkpoint(case, doc, binary, paired)
      continue
    blobs = captured_graphs(case, binary, graphs)[0] if graphs else []
    measure_capture(case, doc, binary, expansion_cache, paired, blobs)
  if graphs:
    for case, doc in operator_references(binary, reference):
      case["cells"] = []
      if doc:
        if case["provenance"]["transformers_version"] != transformers.__version__:
          raise ValueError("wrong build for operator reference")
        blobs, _ = captured_graphs(case, binary, graphs)
        compute_report(case, doc, blobs)
      cases.append(case)
  for case in cases:
    plan_paths(case)
  if controls:
    release_controls(cases, binary)
  result: dict = {"version": 1, "transformers_version": transformers.__version__, "cases": cases}
  if numerics or patched_numerics:
    result["numerics"] = numerical_controls(patched_numerics)
  return result


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("binary", "first", "second", "reference", "expansion_cache"):
    parser.add_argument(key, type=Path)
  parser.add_argument("--paired", type=Path)
  parser.add_argument("--graphs", type=Path)
  parser.add_argument("--controls", action="store_true")
  parser.add_argument("--numerics", action="store_true")
  parser.add_argument("--patched-numerics", action="store_true")
  print(json.dumps(build(**vars(parser.parse_args())), sort_keys=True, allow_nan=False))
