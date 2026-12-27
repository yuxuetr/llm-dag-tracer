"""Reproduce the recurrent subset of the T594 offline coefficient probe."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from attention_mutations import verified_pairs
from generative_cohort import activation_ports, recurrent_geometry
from huggingface_hub.constants import HF_HUB_OFFLINE
from residual_mutations import redirect

from llm_dag_tracer import GraphIR
from llm_dag_tracer.semantics import _Paths

EXPECTED = {
  "mamba": 44,
  "falcon_mamba": 11,
  "bamba": 7,
  "granitemoehybrid": 14,
  "nemotron_h": 7,
  "qwen3_next": 15,
  "zamba": 32,
  "rwkv": 120,
  "history": 1,
}


def sites(graph: GraphIR):
  counts = Counter()
  for node in graph.nodes:
    scope = "/".join(node.namespace.split("/")[2:])
    if (
      scope not in ("mixer", "mamba", "mamba_decoder/mamba", "linear_attn", "attention")
      or node.op not in ("aten.add.Tensor", "aten.sub.Tensor")
      or "alpha" in node.attrs
      or len(node.inputs) != 2
      or node.inputs[0].dtype not in ("float32", "float16", "bfloat16")
    ):
      continue
    key = scope, node.op, node.inputs[1].role
    counts[key] += 1
    if counts[key] <= (20 if graph.model.model_type == "rwkv" else 8):
      yield node


def history_substitution(graph: GraphIR) -> GraphIR:
  changed = graph.model_copy(deep=True)
  paths = _Paths(changed)
  # The second readout must retain token zero's numerator, not its normalizer.
  write = paths.unique(
    n
    for n in changed.nodes
    if n.namespace == "rwkv/blocks.0/attention"
    and n.op == "aten.copy_.default"
    and paths.source(n).attrs.get("arg_2") == "1"
  )
  ratio = paths.source(paths.source(write, 1))
  num, den = paths.parents(ratio)
  history = paths.source(num)
  replacement = paths.source(paths.source(den), 1)
  if paths.source(history, 1) is replacement:
    raise ValueError("history already aliased")
  redirect(changed, history, 1, replacement)
  return changed


def mutations(graph: GraphIR):
  family = graph.model.model_type
  if family == "rwkv" and graph.trace.mode == "prefill":
    yield history_substitution(graph), "history", "history"
  for node in sites(graph):
    node.attrs["alpha"] = "0"
    try:
      yield graph, family, node.id
    finally:
      del node.attrs["alpha"]


def audit(binary: Path, root: Path, cache: Path) -> dict:
  edits, rejected = Counter(), Counter()
  missed = []
  pins = targets = 0
  for report, pin, raw, _, pair, model in verified_pairs(binary, root, cache):
    pins += 1
    family = pin["family"]
    for graph in pair:
      recurrent_geometry(model, graph)
    if family not in EXPECTED:
      continue
    targets += 1
    for index, graph in enumerate(pair):
      ports = activation_ports(graph)
      files = [root / "graphs" / hashlib.sha256(raw).hexdigest() / f"{i}.json" for i in range(2)]
      files[index] = Path("-")

      for changed, kind, site in mutations(graph):
        edits[kind] += 1
        if (
          activation_ports(changed) != ports
          or subprocess.check_output(
            [binary, "evidence", "export", *files], input=changed.model_dump_json().encode()
          )
          != raw
        ):
          raise ValueError(f"changed native evidence at {report.stem} {site}")
        try:
          recurrent_geometry(model, changed)
        except ValueError as exc:
          if not any(
            key in str(exc)
            for key in (
              "selective_state",
              "grouped_state",
              "delta_state",
              "zamba_state",
              "rwkv_state",
              "RWKV residual",
              "recurrent arithmetic",
            )
          ):
            raise
          rejected[kind] += 1
        else:
          missed.append((pin["repo"], graph.trace.mode, site))

      recurrent_geometry(model, graph)
  if (pins, targets) != (69, 12) or edits != EXPECTED:
    raise ValueError(f"changed sample {pins}, {targets}, {edits}")
  return {"pairs": pins, "targets": targets, "edits": edits, "rejected": rejected, "missed": missed}


if __name__ == "__main__":
  if not HF_HUB_OFFLINE:
    raise SystemExit("set HF_HUB_OFFLINE=1")
  result = audit(*map(Path, sys.argv[1:]))
  print(json.dumps(result, sort_keys=True))
  raise SystemExit(int(bool(result["missed"])))
