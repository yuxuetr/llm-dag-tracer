"""Paired causal GraphIR controls with independent source and graph locks."""

import hashlib
import json

import pytest

from llm_dag_tracer import trace_model, verify


def digest(data):
  return hashlib.sha256(data).hexdigest()


@pytest.fixture
def capture():
  cfg = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "tie_word_embeddings": False,
  }
  raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
  lock: dict = {"model_id": "test/causal", "revision": "a" * 40, "raw_sha256": digest(raw)}
  identity = {
    "model_id": lock["model_id"],
    "source_revision": lock["revision"],
    "raw_config_sha256": digest(raw),
    "config_sha256": digest(raw),
    "config_origin": "declared",
  }
  item = {
    "id": "text",
    "model_type": "qwen2",
    "architecture": cfg,
    "architectures": cfg["architectures"],
    "resolved_class": "Qwen2ForCausalLM",
    "traces": [],
    "layers": [
      {"index": i, "stack": "layers", "type": "full_attention", "representative": 0}
      for i in range(2)
    ],
  }
  graphs = {}
  for mode in ("decode", "prefill"):
    g = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
    g.model.model_id = lock["model_id"]
    g.model.source_revision = lock["revision"]
    g.model.config_sources["raw_config_sha256"] = digest(raw)
    graphs[mode] = g.model_dump_json().encode()
    t = dict(g.trace.model_dump(), folded=True, dtype=g.model.dtype)
    for side in ("inputs", "outputs"):
      t[side] = [p.model_dump(include={"name", "shape", "dtype"}) for p in getattr(g, side)]
    if g.summary.kv_cache:
      t["cache"] = g.summary.kv_cache.model_dump()
    t["compute"] = dict(
      g.summary.model_dump(
        include={"traced_flops", "full_flops", "traced_activation_bytes", "full_activation_bytes"}
      ),
      coverage="partial",
      flops_per_mac=2,
    )
    item["traces"].append(t)
  lock["graph_sha256"] = {mode: digest(data) for mode, data in graphs.items()}
  summary = g.summary
  assert summary.param_breakdown and summary.buffers
  item["parameters"] = {
    "unique": summary.full_param_count,
    "breakdown": summary.param_breakdown.model_dump(),
    "buffers": summary.buffers.model_dump(),
    "tie_word_embeddings": False,
    "active_incl_embedding": summary.active_param_count_incl_embedding,
    "active_excl_embedding": summary.active_param_count_excl_embedding,
  }
  versions = g.trace.model_dump(include={"torch_version", "transformers_version", "tracer_version"})
  doc = {
    "components": [item],
    "identity": identity,
    "provenance": dict(versions, graph_ir_version=1),
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }
  return raw, doc, lock, graphs


def replay(data):
  raw, doc, lock, graphs = data
  result = verify.verify_sources(raw, doc, "text", lock, graphs=graphs)
  return verify.evaluate(result, strict=True, modes=("prefill", "decode"), identity="captured")


def test_pair_requires_immutable_graph_inputs(capture):
  raw, doc, lock, graphs = capture
  clean = replay(capture)
  assert clean["passed"], clean["failures"]
  assert clean["graph_sha256"] == lock["graph_sha256"]
  with pytest.raises(ValueError, match="graph"):
    verify.verify_sources(raw, doc, "text", lock)
  with pytest.raises(ValueError, match="graph"):
    replay((raw, doc, lock, {"decode": graphs["decode"]}))
  with pytest.raises(ValueError, match="digest"):
    replay((raw, doc, lock, dict(graphs, decode=graphs["decode"] + b" ")))
  with pytest.raises(ValueError, match="graph"):
    replay((raw, doc, {k: v for k, v in lock.items() if k != "graph_sha256"}, graphs))
  for key in doc["provenance"]:
    saved = doc["provenance"][key]
    doc["provenance"][key] = None
    with pytest.raises(ValueError, match=key):
      replay(capture)
    doc["provenance"][key] = saved
  assert replay(capture) == clean


@pytest.mark.parametrize(
  "section,key,value",
  [
    ("trace", "mode", "decode"),
    ("trace", "granularity", "aten"),
    ("trace", "export_strategy", "draft_export"),
    ("trace", "transformers_version", "0.1.2"),
    ("model", "source_revision", "b" * 40),
    ("model", "model_id", "other/repo"),
    ("model", "config_sha256", "0" * 64),
  ],
)
def test_even_repinned_graphs_must_describe_the_capture(capture, section, key, value):
  _, _, lock, graphs = capture
  changed = json.loads(graphs["prefill"])
  changed[section][key] = value
  graphs["prefill"] = json.dumps(changed).encode()
  lock["graph_sha256"]["prefill"] = digest(graphs["prefill"])
  with pytest.raises(ValueError, match="graph|mode|source|version|granularity|export_strategy"):
    replay(capture)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("side", ["inputs", "outputs"])
def test_exact_port_replay(capture, mode, side):
  _, doc, _, _ = capture
  traces = doc["components"][0]["traces"]
  i = next(i for i, t in enumerate(traces) if t["mode"] == mode)
  ports = traces[i][side]
  clean = replay(capture)
  assert clean["passed"]
  field = f"graph_{mode}_{side}"
  trace_dtype = f"/components/0/traces/{i}/dtype"
  doc["evidence"][trace_dtype] = {"state": "unknown"}
  assert f"field:graph_{mode}_dtype" in replay(capture)["failures"]
  del doc["evidence"][trace_dtype]
  for index in {0, len(ports) - 1}:
    for key, value in (("dtype", "float64"), ("name", "other"), ("shape", [1, 9, 7])):
      saved = ports[index][key]
      ports[index][key] = value
      changed = replay(capture)
      assert "field:" + field in changed["failures"]
      row = next(r for r in changed["rows"] if r["field"] == field)
      assert row["status"] == "mismatch" and row["indices"] == [index]
      ports[index][key] = saved
  pointer = f"/components/0/traces/{i}/{side}/0/dtype"
  doc["evidence"][pointer] = {"state": "unknown"}
  assert "field:" + field in replay(capture)["failures"]
  del doc["evidence"][pointer]
  assert replay(capture) == clean


def test_graph_output_must_match_returned_tensor(capture):
  _, doc, lock, graphs = capture
  prompt = json.loads(graphs["prefill"])
  prompt["outputs"][0]["dtype"] = "float64"
  graphs["prefill"] = json.dumps(prompt).encode()
  lock["graph_sha256"]["prefill"] = digest(graphs["prefill"])
  doc["components"][0]["traces"][1]["outputs"][0]["dtype"] = "float64"
  with pytest.raises(ValueError, match="prefill.*outputs"):
    replay(capture)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_partial_graph_rejects_claim_of_complete_work(capture, mode):
  _, doc, _, _ = capture
  trace = next(t for t in doc["components"][0]["traces"] if t["mode"] == mode)
  clean = replay(capture)
  assert clean["passed"]
  trace["compute"]["coverage"] = "complete"
  assert replay(capture)["failures"] == [f"field:graph_{mode}_coverage"]
  del trace["compute"]["coverage"]
  assert replay(capture)["failures"] == [f"field:graph_{mode}_coverage"]
  trace["compute"]["coverage"] = "partial"
  assert replay(capture) == clean


@pytest.mark.parametrize("batch", [(), (2,)])
def test_complete_coverage_requires_static_matrix_geometry(batch):
  import torch
  from torch.utils.flop_counter import FlopCounterMode

  from llm_dag_tracer import arithmetic, trace_nn_module

  class Product(torch.nn.Module):
    def forward(self, x, y):
      return (x @ y).transpose(-1, -2)

  inputs = (torch.ones(*batch, 4, 5), torch.ones(*batch, 5, 3))
  with FlopCounterMode(display=False) as counter:
    Product()(*inputs)
  graph = trace_nn_module(
    Product(), tuple(t.to("meta") for t in inputs), model_id="product", granularity="aten"
  )
  assert graph.summary.traced_flops == counter.get_total_flops() == (240 if batch else 120)
  assert arithmetic.graph_coverage(graph) == "complete"
  for change in (
    lambda n: setattr(n, "op", "opaque.kernel"),
    lambda n: setattr(n, "repeat_count", None),
    lambda n: setattr(n, "repeat_count", 0),
    lambda n: setattr(n, "flops", n.flops + 2),
    lambda n: n.model_fields_set.discard("flops"),
    lambda n: setattr(n.inputs[0], "dtype", "float16"),
    lambda n: n.inputs[1].shape.__setitem__(-2, 6),
    lambda n: n.outputs[0].shape.__setitem__(-1, -1),
    lambda n: n.outputs[0].shape.__setitem__(-1, 4),
  ):
    bad = graph.model_copy(deep=True)
    change(next(n for n in bad.nodes if n.flops))
    assert arithmetic.graph_coverage(bad) == "partial"
  next(n for n in graph.nodes if n.op == "aten.transpose.int").model_fields_set.discard("flops")
  assert arithmetic.graph_coverage(graph) == "partial"
  graph.summary.model_fields_set.discard("traced_flops")
  assert arithmetic.graph_coverage(graph) == "unknown"
