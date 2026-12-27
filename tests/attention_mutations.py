"""Replay shape-preserving attention edits on the original T537 public captures."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import torch
from checkpoint_cohort import batch_reports, check_capture
from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE
from operator_gaps import replay
from transformers import AutoConfig, AutoModelForCausalLM

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.semantics import DENSE_DECODER_FAMILIES, check_paths


def mutations(graph: GraphIR) -> Iterator[tuple[str, str, GraphIR]]:
  nodes = {n.id: n for n in graph.nodes}
  for i, node in enumerate(graph.nodes):
    if not node.namespace.endswith(("/self_attn", "/self_attention", "/self_attn/indexer")):
      continue
    if (
      node.op == "aten.neg.default"
      and nodes[node.inputs[0].source_node_id or ""].op == "aten.slice.Tensor"
    ):
      kind = "sign"
    elif node.op == "aten.transpose.int" and node.attrs == {"arg_1": "1", "arg_2": "2"}:
      shape = node.inputs[0].shape
      if len(shape) != 4 or shape[1] != shape[2] or shape[1] <= 1 or node.outputs[0].shape != shape:
        continue
      kind = "axis"
    else:
      continue
    changed = graph.model_copy(deep=True)
    if kind == "axis":
      changed.nodes[i].attrs["arg_2"] = "1"
    else:
      changed.nodes[i].op = "aten.abs.default"
      # A stale histogram would let an export consistency check catch an unrelated defect.
      changed.summary.op_counts = dict(Counter(n.op for n in changed.nodes if n.kind == "op"))
    yield kind, node.id, GraphIR.model_validate_json(changed.model_dump_json())


def verified_pairs(binary: Path, root: Path, expansion_cache: Path):
  for name, cache in (("e", Path(HF_HUB_CACHE)), ("p73", expansion_cache)):
    for report, pin in batch_reports(root / name / "reports", name == "p73").items():
      raw = report.read_bytes()
      doc = json.loads(raw)
      check_capture(pin, doc)
      pair = [g for _, g in replay(binary, root / "graphs", [report])]
      if [g.trace.mode for g in pair] != ["prefill", "decode"]:
        raise ValueError(f"unexpected capture order for {report.stem}")
      directory = cache / f"models--{report.stem}" / "snapshots" / pin["revision"]
      if hashlib.sha256((directory / "config.json").read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError(f"changed configuration for {report.stem}")
      cfg = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
      with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
        model.tie_weights()
      if type(model).__name__ != pin["architecture"]:
        raise ValueError(f"unexpected task for {report.stem}")
      yield report, pin, raw, doc, pair, model


def audit(binary: Path, root: Path, expansion_cache: Path) -> dict:
  edits, rejected = Counter(), Counter()
  tested = {"axis": set(), "sign": set()}
  missed = []
  for report, pin, raw, doc, pair, model in verified_pairs(binary, root, expansion_cache):
    breakdown = doc["components"][0]["parameters"]["breakdown"]
    required = []
    if breakdown["moe_routed"]:
      required.append("expert_routing")
      if breakdown["moe_shared"]:
        required.append("shared_expert_aggregation")
    for index, graph in enumerate(pair):
      expected = verify.attention_geometry(model, graph)
      for kind, node, changed in mutations(graph):
        if expected is None:
          raise ValueError(f"unverified original for {report.stem}")
        tested[kind].add(pin["repo"])
        edits[kind] += 1
        try:
          actual = verify.attention_geometry(model, changed)
        except ValueError:
          rejected[kind] += 1
          continue
        if actual != expected:
          raise ValueError(f"changed geometry category for {report.stem}")
        altered = pair.copy()
        altered[index] = changed
        if pin["family"] in DENSE_DECODER_FAMILIES:
          verify.dense_decoder_paths(model, altered)
        if required:
          paths = check_paths(changed, router_config=model.config)
          if any(paths[k] != "match" for k in required):
            raise ValueError(f"changed routing for {report.stem}")
        files = [root / "graphs" / hashlib.sha256(raw).hexdigest() / f"{i}.json" for i in range(2)]
        files[index] = Path("-")
        result = subprocess.check_output(
          [binary, "evidence", "export", *files], input=changed.model_dump_json().encode()
        )
        if result != raw:
          raise ValueError(f"changed native evidence for {report.stem}")
        missed.append((pin["repo"], graph.trace.mode, kind, node))
      if verify.attention_geometry(model, graph) != expected:
        raise ValueError(f"changed original for {report.stem}")
  counts = {kind: len(pins) for kind, pins in tested.items()}
  counts["union"] = len(tested["sign"] | tested["axis"])
  if counts != {"sign": 55, "axis": 28, "union": 56} or edits != {"sign": 232, "axis": 56}:
    raise ValueError(f"changed T538 controls {counts}, {edits}")
  return {
    "pins": counts,
    "edits": edits,
    "rejected": rejected,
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
