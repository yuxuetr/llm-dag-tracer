"""Replay isolated, shape-preserving edits on the T587 public decoder pairs."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import generative_cohort as cohort
from attention_mutations import verified_pairs
from huggingface_hub.constants import HF_HUB_OFFLINE

from llm_dag_tracer import GraphIR
from llm_dag_tracer.semantics import DENSE_DECODER_FAMILIES, HYBRID_ATTENTION_TYPES, _Paths

EXPECTED = {
  "attention": 42,
  "gate": 12,
  "selective": 10,
  "rwkv": 48,
  "tokens": 1,
  "dense_skip": 2,
  "dense_gate": 2,
}
ERRORS = {
  "attention": "attention residual",
  "gate": "dense SwiGLU",
  "selective": "selective residual",
  "rwkv": "RWKV residual",
  "tokens": "embedding source",
  "dense_skip": "pre_norm_residual",
  "dense_gate": "swiglu",
}


def redirect(graph, node, port, source):
  (edge,) = (e for e in graph.edges if (e.dst_node, e.dst_port) == (node.id, port))
  tensor, out = node.inputs[port], source.outputs[0]
  if edge.src_port != 0 or tensor.shape != out.shape or tensor.dtype != out.dtype:
    raise ValueError(f"unexpected layout at {node.id}")
  tensor.source_node_id = edge.src_node = source.id
  tensor.name = edge.name = out.name


def mutations(graph: GraphIR, *, control: bool = False) -> Iterator[tuple[str, GraphIR]]:
  family = graph.model.model_type
  raw = graph.model_dump_json()
  if family == "rwkv" and graph.trace.mode == "prefill":
    changed = GraphIR.model_validate_json(raw)
    paths = _Paths(changed)
    redirect(
      changed, paths.tables["rwkv.embeddings.weight"], 1, paths.slot("input", "attention_mask")
    )
    yield "tokens", changed
  recurrent = family in ("rwkv", "mamba", "falcon_mamba")
  stack = "rwkv/blocks" if family == "rwkv" else "backbone/layers" if recurrent else "model/layers"
  for i in range(1 if control else graph.layer_folding.traced_num_layers):
    adds = [
      j
      for j, n in enumerate(graph.nodes)
      if n.namespace == f"{stack}.{i}" and n.op == "aten.add.Tensor" and not n.attrs
    ]
    if len(adds) != (1 if stack == "backbone/layers" else 2):
      raise ValueError(f"unexpected additions in {stack}.{i}")
    for j in adds if recurrent else adds[:1]:
      changed = GraphIR.model_validate_json(raw)
      changed.nodes[j].attrs["alpha"] = "0"
      if recurrent:
        yield "rwkv" if family == "rwkv" else "selective", changed
      else:
        yield "dense_skip" if control else "attention", changed

    if recurrent or not any(
      n.namespace == f"{stack}.{i}/mlp/act_fn" and n.op == "aten.silu.default" for n in graph.nodes
    ):
      continue
    changed = GraphIR.model_validate_json(raw)
    paths = _Paths(changed)
    prefix = f"model.layers.{i}.mlp."
    product = paths.source(paths.by_weight[prefix + "down_proj.weight"])
    activation, up = paths.parents(product)
    gate = paths.source(activation)
    if (
      gate is not paths.by_weight[prefix + "gate_proj.weight"]
      or up is not paths.by_weight[prefix + "up_proj.weight"]
    ):
      raise ValueError(f"unexpected gate at {prefix}")
    # Keep the edited graph topologically ordered even when SiLU was exported before up.
    changed.nodes.remove(up)
    changed.nodes.insert(changed.nodes.index(activation), up)
    redirect(changed, activation, 0, up)
    redirect(changed, product, 1, gate)
    yield "dense_gate" if control else "gate", changed


def check(model, pair):
  if model.config.model_type in DENSE_DECODER_FAMILIES:
    cohort.dense_decoder_paths(model, pair)
  for graph in pair:
    if (
      model.config.model_type not in DENSE_DECODER_FAMILIES
      and cohort.normalization_paths(model, graph) is None
    ):
      raise ValueError("missing normalization")
    cohort.recurrent_geometry(model, graph)
    cohort.output_projection(model, graph)


def audit(binary: Path, root: Path, expansion_cache: Path) -> dict:
  edits, rejected = Counter(), Counter()
  missed = []
  pins = targets = 0
  for report, pin, raw, doc, pair, model in verified_pairs(binary, root, expansion_cache):
    pins += 1
    check(model, pair)
    routed = doc["components"][0]["parameters"]["breakdown"]["moe_routed"]
    control = pin["repo"] == "Qwen/Qwen2.5-7B-Instruct"
    if not (
      control
      or (routed and pin["family"] not in HYBRID_ATTENTION_TYPES)
      or pin["family"] in ("mamba", "falcon_mamba", "rwkv")
    ):
      continue
    targets += int(not control)
    for index, graph in enumerate(pair):
      ports = cohort.activation_ports(graph)
      for kind, changed in mutations(graph, control=control):
        edits[kind] += 1
        if cohort.activation_ports(changed) != ports:
          raise ValueError(f"changed ports for {report.stem}")
        files = [root / "graphs" / hashlib.sha256(raw).hexdigest() / f"{i}.json" for i in range(2)]
        files[index] = Path("-")
        result = subprocess.check_output(
          [binary, "evidence", "export", *files], input=changed.model_dump_json().encode()
        )
        if result != raw:
          raise ValueError(f"changed native report for {report.stem}")
        altered = pair.copy()
        altered[index] = changed
        try:
          check(model, altered)
        except ValueError as exc:
          if graph.trace.mode not in str(exc) or ERRORS[kind] not in str(exc):
            raise
          rejected[kind] += 1
        else:
          missed.append((pin["repo"], graph.trace.mode, kind))
    check(model, pair)
  if (pins, targets) != (69, 21) or edits != EXPECTED:
    raise ValueError(f"changed controls {pins}, {targets}, {edits}")
  return {"pairs": pins, "targets": targets, "edits": edits, "rejected": rejected, "missed": missed}


if __name__ == "__main__":
  if not HF_HUB_OFFLINE:
    raise SystemExit("set HF_HUB_OFFLINE=1")
  result = audit(*map(Path, sys.argv[1:]))
  print(json.dumps(result, sort_keys=True))
  raise SystemExit(int(bool(result["missed"])))
