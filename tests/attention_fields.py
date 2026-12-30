"""Resolve attention fields against full local modules and both pinned graphs."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import transformers
from config_inventory import pinned_cases, read_config
from decoder_fields import decoder_fields, parallel_fields
from generation_fields import generation_fields
from generative_cohort import PUBLIC_REQUESTS
from huggingface_hub.constants import HF_HUB_CACHE
from matrix_report import trace_dtype, view
from position_fields import position_fields
from recurrent_fields import recurrent_fields
from request_profiles import request_profiles
from router_fields import router_fields
from verification_matrix import compute_cells, compute_subtotals, export_capture, graph_bytes

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.causal_inventory import full_model
from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.semantics import (
  DENSE_DECODER_FAMILIES,
  HYBRID_ATTENTION_TYPES,
  attention_module,
)


def read_pair(case: dict, root: Path) -> list[GraphIR]:
  report = case["report_sha256"]
  if not re.fullmatch("[a-f0-9]{64}", report):
    raise ValueError("invalid report digest")
  pair = []
  for request, data in zip(PUBLIC_REQUESTS, graph_bytes(root / report), strict=True):
    mode = request["mode"]
    if hashlib.sha256(data).hexdigest() != case["graph_sha256"][mode]:
      raise ValueError(f"wrong {mode} graph digest")
    graph = GraphIR.model_validate(read_json_unique(data), strict=True)
    src = graph.model.config_sources
    versions = case["provenance"]
    if (
      graph.model.model_id != case["repo"]
      or graph.model.source_revision != case["revision"]
      or src.get("raw_config_sha256") != case["sha256"]
      or src.get("config_sha256") != "declared"
      or "dtype" not in graph.model.model_fields_set
      or "schema_version" not in graph.model_fields_set
      or graph.schema_version != versions["graph_ir_version"]
      or any(
        not versions.get(k) or getattr(graph.trace, k) != versions[k]
        for k in ("tracer_version", "torch_version", "transformers_version")
      )
    ):
      raise ValueError(f"wrong {mode} graph source")
    if any(getattr(graph.trace, k) != v for k, v in request.items()):
      raise ValueError(f"wrong {mode} request")
    pair.append(graph)
  return pair


def mlp_bias(block, mixer: bool) -> bool | None:
  """Include packed expert projections. Exclude router and correction biases."""
  names = (
    "mlp.",
    "feed_forward.",
    "shared_transf.feed_forward.",
    "block_sparse_moe.",
    "shared_mlp.",
  )
  params = dict(block.named_parameters())
  flags = set()
  for name, param in params.items():
    if not (name.startswith(names) or (mixer and name.startswith("mixer."))):
      continue
    if param.ndim == 3 and name.endswith((".gate_up_proj", ".down_proj")):
      flags.add(name + "_bias" in params)
    elif (
      param.ndim == 2
      and name.endswith(".weight")
      and not name.endswith((".gate.weight", ".router.weight", ".shared_expert_gate.weight"))
    ):
      flags.add(name.removesuffix("weight") + "bias" in params)
  if len(flags) > 1:
    raise ValueError("mixed MLP projection biases")
  return next(iter(flags), None)


def attention_fields(raw: dict, model, graphs: list[GraphIR]) -> dict:
  """Keep each field separate, only after checking layer and consumer identities."""
  cfg = model.config
  family = cfg.model_type
  if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
    raise ValueError("expected prefill and decode")
  if raw["model_type"] != family:
    raise ValueError("wrong decoder family")
  (stack,) = {verify.layer_structure(model, g)["stack"] for g in graphs}
  geometry = {}
  for graph in graphs:
    geometry[graph.trace.mode] = verify.attention_geometry(model, graph)
    if family not in DENSE_DECODER_FAMILIES:
      verify.normalization_paths(model, graph)
    if family.startswith("granite"):
      verify.output_projection(model, graph)
      if family == "granitemoehybrid":
        verify.recurrent_geometry(model, graph)
  if family in DENSE_DECODER_FAMILIES:
    verify.dense_decoder_paths(model, graphs)
  if geometry["prefill"] != geometry["decode"]:
    raise ValueError("inconsistent attention paths")

  checks = {}

  def record(field, expected, values, source, *, missing=False):
    actual = list(values)
    if not actual:
      raise ValueError(f"missing {field} observations")
    match = all(verify._same_value(expected, v, "") for v in actual)
    checks[field] = {
      "expected": expected,
      "observed": actual[0]
      if all(verify._same_value(actual[0], v, "") for v in actual)
      else actual,
      "source": source,
      "status": "unknown" if missing else "verified" if match else "mismatch",
    }

  def declared(field, values):
    record(field, raw.get(field), values, "/" + field, missing=field not in raw)

  def switch(field, key, fallback, values):
    if key in raw:
      record(field, raw[key], values, "/" + key)
    else:
      record(field, fallback, values, f"{family} implementation")

  layers = model.get_submodule(stack)
  ff = {}
  for i, block in enumerate(layers):
    mixer = family == "nemotron_h" and cfg.layer_types[i] == "mlp"
    bias = mlp_bias(block, mixer)
    if bias is not None:
      ff[i] = bias
  common = {"starcoder2": "use_bias", "falcon": "bias"}.get(family)
  if ff:
    switch("mlp_bias", common or "mlp_bias", family in ("phi", "starcoder2"), ff.values())
  elif family not in ("mamba", "falcon_mamba"):
    raise ValueError("missing MLP owners")
  result = {"geometry": geometry, "checks": checks, "mlp_layers": list(ff), "attention_layers": []}
  if family in ("mamba", "falcon_mamba", "rwkv"):
    result["excluded"] = "no dot-product attention"
    return result
  if not geometry["prefill"]:
    raise ValueError("unverified attention path")

  kind = HYBRID_ATTENTION_TYPES.get(family)
  owners = {
    i: block.get_submodule(attention_module(family))
    for i, block in enumerate(layers)
    if kind is None or cfg.layer_types[i] == kind
  }
  result["attention_layers"] = list(owners)
  blocks = owners.values()
  n = raw["num_attention_heads"]
  kv_key = "num_kv_heads" if family == "falcon" else "num_key_value_heads"
  kv = raw.get(kv_key)
  if kv is None and family == "phi":
    kv = n
  if type(n) is not int or type(kv) is not int or min(n, kv) <= 0:
    raise ValueError("invalid head declarations")
  record(
    "num_key_value_groups",
    n // kv,
    (a.num_key_value_groups for a in blocks),
    ["/num_attention_heads", "/" + kv_key],
  )
  checks["num_key_value_groups"]["heads"] = {"query": n, "kv": kv}
  if n % kv or (n, kv) != (cfg.num_attention_heads, cfg.num_key_value_heads):
    checks["num_key_value_groups"]["status"] = "mismatch"

  mla = geometry["prefill"] == "mla"
  separate = family in ("qwen2", "qwen2_moe")
  projections = [
    m.bias is not None
    for a in blocks
    for name, m in a.named_children()
    if hasattr(m, "in_features")
    and (not mla or name in ("kv_a_proj_with_mqa", "q_a_proj"))
    and (not separate or name == "o_proj")
  ]
  switch("attention_bias", common or "attention_bias", family in ("phi", "starcoder2"), projections)
  if separate or "qkv_bias" in raw:
    switch(
      "qkv_bias",
      "qkv_bias",
      True,
      (
        getattr(a, role).bias is not None for a in blocks for role in ("q_proj", "k_proj", "v_proj")
      ),
    )

  if mla:
    # Recover split widths from projection axes, independently of their declared sum.
    declared(
      "q_lora_rank",
      (
        a.q_a_proj.weight.shape[0] if getattr(a, "q_a_proj", None) is not None else None
        for a in blocks
      ),
    )
    declared("kv_lora_rank", (a.kv_b_proj.weight.shape[1] for a in blocks))
    rope = [a.kv_a_proj_with_mqa.weight.shape[0] - a.kv_b_proj.weight.shape[1] for a in blocks]
    declared("qk_rope_head_dim", rope)
    declared(
      "qk_nope_head_dim",
      (
        (a.q_proj if a.q_lora_rank is None else a.q_b_proj).weight.shape[0] // n - r
        for a, r in zip(blocks, rope, strict=True)
      ),
    )
    declared("v_head_dim", (a.o_proj.weight.shape[1] // n for a in blocks))
    if family == "deepseek_v32":
      selectors = [getattr(a.indexer, "selector", a.indexer) for a in blocks]
      declared("index_n_heads", (s.weights_proj.weight.shape[0] for s in selectors))
      declared("index_head_dim", (a.indexer.wk.weight.shape[0] for a in blocks))
      declared("index_topk", (s.index_topk for s in selectors))
      selected = {}
      for g in graphs:
        (selected[g.trace.mode],) = {
          int(node.attrs["arg_1"])
          for node in g.nodes
          if node.op == "aten.topk.default" and "/indexer" in node.namespace
        }
      checks["index_topk"]["selected"] = selected
  else:
    post = family in ("olmo2", "olmo3", "olmoe")
    normalized = post or family in ("lfm2", "lfm2_moe", "qwen3", "qwen3_moe", "qwen3_next", "dots1")
    expected = "projection" if post else "per_head" if normalized else "none"
    norms = []
    for a in blocks:
      for role in ("q", "k"):
        norm = getattr(a, role + "_norm", getattr(a, role + "_layernorm", None))
        norms.append(
          "none"
          if norm is None
          else "per_head"
          if norm.weight.numel() == a.head_dim
          else "projection"
        )
    record("qk_normalization", expected, norms, f"{family} implementation")
    for key in ("qk_layernorm", "use_qk_norm"):
      if key in raw:
        declared(key, (x != "none" for x in norms))
  if family.startswith("granite"):
    declared("attention_multiplier", (a.scaling for a in blocks))
    declared("embedding_multiplier", [model.model.embedding_multiplier])
    declared("residual_multiplier", (block.residual_multiplier for block in layers))
    declared("logits_scaling", [cfg.logits_scaling])
  return result


def audit(
  matrix: dict,
  expansion_cache: Path,
  graphs: Path,
  *,
  inspect=attention_fields,
  compute: Path | None = None,
) -> dict:
  if matrix["transformers_version"] != transformers.__version__:
    raise ValueError("wrong Transformers build")
  cases = pinned_cases(matrix["cases"])
  if view(dict(matrix, cases=cases), require_field=["layers.representative", "trace.dtype"])[
    "failures"
  ]:
    raise ValueError("missing pinned layer or dtype evidence")
  rows = []
  for i, case in enumerate(cases, 1):
    raw = read_config(case, expansion_cache if case["batch"] == "expansion" else Path(HF_HUB_CACHE))
    pair = read_pair(case, graphs)
    if any(
      g.model.dtype != trace_dtype(case, r) for g, r in zip(pair, PUBLIC_REQUESTS, strict=True)
    ):
      raise ValueError(f"row {i}: wrong graph precision")
    try:
      model = full_model(raw).eval()
      if compute is None:
        fields = inspect(raw, model, pair)
      else:
        if case.get("operator_inputs") != [case["graph_sha256"][g.trace.mode] for g in pair]:
          raise ValueError("wrong operator inputs")
        doc = read_json_unique(
          export_capture(case, compute, graphs / case["report_sha256"], len(pair))
        )
        replayed = [r for g in pair for r in compute_cells(doc, g, model=model)]
        fields = compute_subtotals(case["cells"], replayed)
    except (ValueError, AttributeError, KeyError) as exc:
      raise ValueError(f"row {i} {case['repo']}: {exc}") from exc
    identity = {
      k: case[k]
      for k in (
        "repo",
        "revision",
        "sha256",
        "architecture",
        "provenance",
        "report_sha256",
        "graph_sha256",
      )
    }
    rows.append(
      dict(
        identity,
        row=i,
        component="text",
        profiles=[
          {**r, "dtype": g.model.dtype} for r, g in zip(PUBLIC_REQUESTS, pair, strict=True)
        ],
        **fields,
      )
    )
  return {
    "cases": rows,
    "counts": dict(Counter(c["status"] for row in rows for c in row["checks"].values())),
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  parser.add_argument("expansion_cache", type=Path)
  parser.add_argument("graphs", type=Path)
  scope = parser.add_mutually_exclusive_group()
  parser.set_defaults(inspect=attention_fields)
  scope.add_argument(
    "--decoders",
    dest="inspect",
    action="store_const",
    const=decoder_fields,
    help="check decoder controls against the original modules and paired paths",
  )
  scope.add_argument(
    "--parallel-plans",
    dest="inspect",
    action="store_const",
    const=parallel_fields,
    help="contrast release declarations with explicitly requested sharding plans",
  )
  scope.add_argument(
    "--requests",
    dest="inspect",
    action="store_const",
    const=request_profiles,
    help="cross-check batch, length, precision and cache changes on fresh meta graphs",
  )
  scope.add_argument(
    "--compute",
    type=Path,
    metavar="BINARY",
    help="replay scoped computation with the Rust exporter",
  )
  scope.add_argument(
    "--generation",
    dest="inspect",
    action="store_const",
    const=generation_fields,
    help="audit vocabulary bounds, token identities and generation settings",
  )
  scope.add_argument(
    "--routers",
    dest="inspect",
    action="store_const",
    const=router_fields,
    help="audit original expert routers",
  )
  scope.add_argument(
    "--recurrent",
    dest="inspect",
    action="store_const",
    const=recurrent_fields,
    help="audit fixed state and mixer settings",
  )
  scope.add_argument(
    "--positions",
    dest="inspect",
    action="store_const",
    const=position_fields,
    help="audit position limits and rotary behavior",
  )
  args = parser.parse_args()
  original = args.matrix.read_bytes()
  result = audit(
    read_json_unique(original),
    args.expansion_cache,
    args.graphs,
    inspect=args.inspect,
    compute=args.compute,
  )
  result["matrix_sha256"] = hashlib.sha256(original).hexdigest()
  if args.inspect in (position_fields, router_fields, recurrent_fields, decoder_fields):
    result["selector_counts"] = dict(
      Counter(c["status"] for row in result["cases"] for c in row["selectors"].values())
    )
  if args.inspect is router_fields:
    result["stored_only"] = sum(
      c.get("scope") == "stored_only" for row in result["cases"] for c in row["checks"].values()
    )
  print(json.dumps(result, allow_nan=False, sort_keys=True))
  if args.compute:
    raise SystemExit(0)  # Successful replay leaves the overall FLOP claims partial or unknown.
  if args.inspect is parallel_fields:
    # This diagnostic never establishes training or serving topology.
    raise SystemExit(int(result["counts"] != {"unresolved": 14}))
  if args.inspect is request_profiles:
    raise SystemExit(int(result["counts"] != {"verified": 143}))
  if args.inspect is decoder_fields:
    raise SystemExit(
      int(result["counts"] != {"verified": 25} or result["selector_counts"] != {"verified": 90})
    )
  if args.inspect is generation_fields:
    raise SystemExit(int(result["counts"] != {"verified": 621}))
  if args.inspect is position_fields:
    raise SystemExit(
      int(result["counts"] != {"verified": 129} or result["selector_counts"] != {"verified": 45})
    )
  if args.inspect is recurrent_fields:
    raise SystemExit(
      int(result["counts"] != {"verified": 143} or result["selector_counts"] != {"verified": 45})
    )
  if args.inspect is router_fields:
    raise SystemExit(
      int(
        result["counts"] != {"verified": 7672}
        or result["stored_only"] != 52
        or result["selector_counts"] != {"verified": 38}
      )
    )
  raise SystemExit(int(result["counts"] != {"verified": 308}))
