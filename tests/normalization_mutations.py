"""Replay isolated epsilon changes on both modes of every passing T559 release."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import generative_cohort as cohort
from attention_mutations import verified_pairs
from huggingface_hub.constants import HF_HUB_OFFLINE

from llm_dag_tracer import GraphIR
from llm_dag_tracer.semantics import DENSE_DECODER_FAMILIES

FINAL = {
  "model/norm",
  "model/norm_f",
  "model/final_layernorm",
  "model/embedding_norm",
  "backbone/norm_f",
  "transformer/ln_f",
  "rwkv/ln_out",
}


def final_mutation(graph: GraphIR) -> tuple[str, GraphIR]:
  candidates = []
  for i, node in enumerate(graph.nodes):
    if node.namespace not in FINAL or node.op not in ("aten.layer_norm.default", "aten.add.Tensor"):
      continue
    key = "arg_4" if node.op == "aten.layer_norm.default" else "arg_1"
    # Qwen3-Next also adds one to its scale.
    if node.attrs.get(key) == str(graph.model.norm_eps):
      candidates.append((i, key))
  if len(candidates) != 1 or graph.model.norm_eps in (None, 0.25):
    raise ValueError(f"expected one final epsilon, found {len(candidates)}")
  i, key = candidates[0]
  changed = graph.model_copy(deep=True)
  changed.nodes[i].attrs[key] = "0.25"
  return changed.nodes[i].id, GraphIR.model_validate_json(changed.model_dump_json())


def internal_sites(graph: GraphIR):
  sites = []
  for node in graph.nodes:
    if node.namespace in FINAL:
      continue
    if node.op == "aten.layer_norm.default":
      sites.append((node, "arg_4"))
    elif (
      node.op == "aten.add.Tensor"
      and "norm" in node.namespace
      # Keep the unit offset of Nemotron and Qwen3-Next separate.
      and node.attrs.get("arg_1") != "1.0"
    ):
      sites.append((node, "arg_1"))
  return sites


def audit(binary: Path, root: Path, expansion_cache: Path) -> dict:
  edits, rejected = Counter(), Counter()
  internal, internal_rejected = Counter(), Counter()
  missed = []
  for report, pin, raw, doc, pair, model in verified_pairs(binary, root, expansion_cache):
    item = doc["components"][0]
    breakdown = item["parameters"]["breakdown"]
    group = "routed" if breakdown["moe_routed"] else "other"
    if pin["family"] in DENSE_DECODER_FAMILIES:
      group = "dense"
      cohort.dense_decoder_paths(model, pair)
    cohort.check_inventory(model, item, pair)
    cohort.bind_layer_rows(doc, pair)
    for index, original in enumerate(pair):
      node, changed = final_mutation(original)
      altered = pair.copy()
      altered[index] = changed
      edits[group] += 1
      files = [root / "graphs" / hashlib.sha256(raw).hexdigest() / f"{i}.json" for i in range(2)]
      files[index] = Path("-")
      result = subprocess.check_output(
        [binary, "evidence", "export", *files], input=changed.model_dump_json().encode()
      )
      if result != raw:
        raise ValueError(f"changed native evidence for {report.stem}")
      cohort.check_inventory(model, item, altered)
      cohort.bind_layer_rows(doc, altered)
      for check in (
        cohort.layer_structure,
        cohort.attention_geometry,
        cohort.recurrent_geometry,
        cohort.output_projection,
      ):
        if check(model, original) != check(model, changed):
          raise ValueError(f"changed {check.__name__} for {report.stem}")
      if group == "routed":
        for graph in (original, changed):
          paths = cohort.check_paths(graph, router_config=model.config)
          if paths["expert_routing"] != "match" or (
            breakdown["moe_shared"] and paths["shared_expert_aggregation"] != "match"
          ):
            raise ValueError(f"unverified routing for {report.stem}")
        if cohort.expert_activity(model, original) != cohort.expert_activity(model, changed):
          raise ValueError(f"changed expert activity for {report.stem}")
      if group != "dense" and cohort.normalization_paths(model, original) is None:
        raise ValueError(f"unverified original for {report.stem}")
      for target, key in internal_sites(original):
        internal[group] += 1
        saved = target.attrs[key]
        if saved == "0.25":
          raise ValueError(f"unchanged epsilon for {report.stem}")
        target.attrs[key] = "0.25"
        try:
          if group == "dense":
            cohort.dense_decoder_paths(model, pair)
          else:
            cohort.normalization_paths(model, original)
        except ValueError as error:
          if original.trace.mode not in str(error) or (
            group != "dense" and target.namespace.replace("/", ".") not in str(error)
          ):
            raise
          internal_rejected[group] += 1
        else:
          missed.append((pin["repo"], original.trace.mode, target.id))
        finally:
          target.attrs[key] = saved
      try:
        if group == "dense":
          cohort.dense_decoder_paths(model, altered)
        else:
          cohort.normalization_paths(model, changed)
      except ValueError as error:
        if original.trace.mode not in str(error):
          raise
        rejected[group] += 1
        continue
      missed.append((pin["repo"], original.trace.mode, node))
    if group == "dense":
      cohort.dense_decoder_paths(model, pair)
    else:
      for original in pair:
        cohort.normalization_paths(model, original)
  if edits != {"routed": 36, "dense": 76, "other": 26}:
    raise ValueError(f"changed T560 controls {edits}")
  if internal != {"routed": 192, "dense": 194, "other": 334}:
    raise ValueError(f"changed T566 internal controls {internal}")
  return {
    "edits": edits,
    "rejected": rejected,
    "internal_edits": internal,
    "internal_rejected": internal_rejected,
    "affected": len({m[0] for m in missed}),
    "missed": missed,
  }


if __name__ == "__main__":
  if not HF_HUB_OFFLINE:
    raise SystemExit("set HF_HUB_OFFLINE=1")
  binary, root, expansion_cache = map(Path, sys.argv[1:])
  result = audit(binary, root, expansion_cache)
  print(json.dumps(result, sort_keys=True))
  raise SystemExit(int(bool(result["missed"])))
