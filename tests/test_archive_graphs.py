"""Paired causal GraphIR controls with independent source and graph locks."""

import hashlib
import json

import pytest

from llm_dag_tracer import trace_model, verify


def digest(data):
  return hashlib.sha256(data).hexdigest()


@pytest.fixture
def capture():
  return tiny_causal_capture("Qwen2")


def tiny_causal_capture(family):
  cfg = {
    "architectures": [f"{family}ForCausalLM"],
    "model_type": family.lower(),
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "tie_word_embeddings": False,
  }
  return causal_capture(cfg)


def causal_capture(cfg, *, cache_len=5):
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
    "model_type": cfg["model_type"],
    "architecture": cfg.copy(),
    "architectures": cfg["architectures"],
    "resolved_class": cfg["architectures"][0],
    "traces": [],
  }
  graphs = {}
  for mode in ("decode", "prefill"):
    g = trace_model(cfg, mode=mode, seq_len=4, cache_len=cache_len, enrich=False)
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
  assert g.model.num_hidden_layers is not None
  item["layers"] = [
    {"index": i, "stack": "layers", "type": "full_attention", "representative": 0}
    for i in range(g.model.num_hidden_layers)
  ]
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
    "evidence": {
      "/components/0": {"state": "known", "sources": [{"kind": "graph", "locator": "text"}]}
    },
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


def test_graph_port_axis_needs_evidence(capture):
  _, doc, _, _ = capture
  path = "/components/0/traces/0/outputs/1/shape/3"
  doc["evidence"][path] = {"state": "unknown"}
  assert replay(capture)["failures"] == ["field:cache_output", "field:graph_decode_outputs"]
  del doc["evidence"][path]
  assert replay(capture)["passed"]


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


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "counter",
  [
    "full_flops",
    "traced_flops",
    "full_activation_bytes",
    "traced_activation_bytes",
    "flops_per_mac",
  ],
)
def test_each_scoped_counter_requires_independent_support(capture, mode, counter):
  _, doc, _, _ = capture
  compute = next(t for t in doc["components"][0]["traces"] if t["mode"] == mode)["compute"]
  clean = replay(capture)
  assert clean["passed"]
  old = compute[counter]
  compute[counter] += 2
  failure = f"field:graph_{mode}_{counter}"
  assert replay(capture)["failures"] == [failure]
  del compute[counter]
  assert replay(capture)["failures"] == [failure]
  compute[counter] = old
  assert replay(capture) == clean


@pytest.mark.parametrize("key", ["flops", "activation_bytes", "repeat_count"])
def test_coordinated_graph_and_summary_edits(capture, key):
  _, doc, lock, graphs = capture
  g = json.loads(graphs["prefill"])
  n = next(n for n in g["nodes"] if n["flops"] and n["repeat_count"] == 2)
  n[key] += 2
  compute = doc["components"][0]["traces"][1]["compute"]
  for metric in ("flops", "activation_bytes"):
    for prefix in ("traced", "full"):
      value = sum(
        op[metric] * (op["repeat_count"] if prefix == "full" else 1)
        for op in g["nodes"]
        if op["kind"] == "op"
      )
      g["summary"][prefix + "_" + metric] = compute[prefix + "_" + metric] = value
  graphs["prefill"] = json.dumps(g).encode()
  lock["graph_sha256"]["prefill"] = digest(graphs["prefill"])
  with pytest.raises(ValueError, match=key):
    replay(capture)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_graph_totals_preserve_expansion(mode):
  from llm_dag_tracer import arithmetic

  cfg = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "num_hidden_layers": 3,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
  }
  folded, full = [
    trace_model(cfg, mode=mode, fold_layers=f, seq_len=5, cache_len=3, enrich=False)
    for f in (True, False)
  ]
  totals = arithmetic.graph_totals(folded)
  actual = arithmetic.graph_totals(full)
  for k in ("flops", "activation_bytes"):
    expanded, measured = totals["full_" + k], totals["traced_" + k]
    assert expanded is not None and measured is not None and expanded > measured > 0
    assert expanded == actual["traced_" + k] == actual["full_" + k]
  op = next(n for n in full.nodes if n.kind == "op")
  op.model_fields_set.discard("flops")
  assert arithmetic.graph_totals(full)["full_flops"] is None


def test_invalid_linear_cannot_be_replaced_by_a_recorded_zero(capture):
  from llm_dag_tracer import GraphIR, arithmetic

  _, _, _, graphs = capture
  graph = GraphIR.model_validate_json(graphs["prefill"])
  node = next(n for n in graph.nodes if n.op == "nn.Linear" and len(n.inputs) == 2)
  before = arithmetic.graph_totals(graph)
  saved = node.flops
  assert saved > 0 and node.repeat_count
  graph.summary.traced_flops -= saved
  graph.summary.full_flops -= node.repeat_count * saved
  node.flops = 0
  with pytest.raises(ValueError, match=node.id):
    arithmetic.graph_totals(graph)
  node.inputs[1].shape[-1] += 1
  invalid = arithmetic.graph_totals(graph)
  assert invalid["traced_flops"] is None and invalid["full_flops"] is None
  assert invalid["traced_activation_bytes"] == before["traced_activation_bytes"]
  node.inputs[1].shape[-1] -= 1
  graph.nodes.remove(node)
  with pytest.raises(ValueError, match="missing"):
    arithmetic.graph_totals(graph)
  graph.nodes.append(node)
  node.flops = saved
  graph.summary.traced_flops += saved
  graph.summary.full_flops += node.repeat_count * saved
  assert arithmetic.graph_totals(graph) == before


def test_recount_convolution_broadcast_and_contraction_on_cpu():
  import torch
  from operator_gaps import traced_products
  from torch.utils.flop_counter import FlopCounterMode

  from llm_dag_tracer import arithmetic, trace_nn_module

  class Products(torch.nn.Module):
    def forward(self, x, y, w):
      conv = torch.nn.functional.conv1d(x, w, groups=4)
      return conv, x @ y, torch.einsum("bik,bjk->bij", x, x)

  inputs = (torch.ones(2, 4, 5), torch.ones(1, 5, 3), torch.ones(4, 1, 3))
  with FlopCounterMode(display=False) as counter:
    outputs = Products()(*inputs)
  graph = trace_nn_module(
    Products(), tuple(t.to("meta") for t in inputs), model_id="products", granularity="aten"
  )
  totals = arithmetic.graph_totals(graph)
  assert totals["full_flops"] == counter.get_total_flops() == 2 * (24 * 3 + 24 * 5 + 32 * 5)
  assert sum(traced_products(graph).values()) == counter.get_total_flops()
  assert totals["full_activation_bytes"] == sum(t.nbytes for t in outputs)
  for op in ("aten.conv1d.default", "aten.matmul.default", "aten.einsum.default"):
    node = next(n for n in graph.nodes if n.op == op)
    node.flops += 2
    with pytest.raises(ValueError, match="flops"):
      arithmetic.graph_totals(graph)
    node.flops -= 2


@pytest.mark.parametrize("bias", [False, True])
def test_recount_image_convolution_on_cpu(bias):
  import torch
  from torch.utils.flop_counter import FlopCounterMode

  from llm_dag_tracer import arithmetic, trace_nn_module

  use = torch.nn.Conv2d(3, 4, (3, 2), stride=(2, 1), padding=(1, 0), bias=bias)
  image = torch.ones(2, 3, 7, 6)
  with FlopCounterMode(display=False) as counter:
    out = use(image)
  assert list(out.shape) == [2, 4, 4, 5]
  graph = trace_nn_module(use.to("meta"), (image.to("meta"),), model_id="image", granularity="aten")
  total = arithmetic.graph_totals(graph)
  assert total["full_flops"] == counter.get_total_flops() == 2 * out.numel() * 3 * 3 * 2
  conv = next(n for n in graph.nodes if n.op == "aten.conv2d.default")
  conv.attrs["arg_3"] = "[1, 2]"
  with pytest.raises(ValueError, match="Conv2d"):
    arithmetic.graph_totals(graph)


def test_longt5_block_attention_contractions():
  import torch
  from torch.utils.flop_counter import FlopCounterMode

  from llm_dag_tracer import arithmetic, trace_nn_module

  class LocalAttention(torch.nn.Module):
    def forward(self, q, k, v):
      scores = torch.einsum("...qhd,...khd->...hqk", q, k)
      return torch.einsum("...hqk,...khd->...qhd", scores, v)

  args = (torch.ones(2, 3, 4, 5, 6), torch.ones(2, 3, 12, 5, 6), torch.ones(2, 3, 12, 5, 7))
  with FlopCounterMode(display=False) as counter:
    LocalAttention()(*args)
  graph = trace_nn_module(
    LocalAttention(), tuple(t.to("meta") for t in args), model_id="local", granularity="aten"
  )
  assert (
    arithmetic.graph_totals(graph)["full_flops"]
    == counter.get_total_flops()
    == 2 * 2 * 3 * 4 * 5 * 12 * (6 + 7)
  )
  node = next(n for n in graph.nodes if n.op == "aten.einsum.default")
  node.inputs[1].shape[0] = 1
  assert arithmetic.graph_totals(graph)["full_flops"] is None
  node.inputs[1].shape[0] = 2
  node.outputs[0].shape[1] = 1
  with pytest.raises(ValueError, match="einsum"):
    arithmetic.graph_totals(graph)


def gemma_capture(blocks=None, drop=None, **dimensions):
  cfg = {
    "model_type": "recurrent_gemma",
    "architectures": ["RecurrentGemmaForCausalLM"],
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "vocab_size": 128,
    "tie_word_embeddings": False,
  }
  if blocks:
    cfg.update(block_types=blocks, rms_norm_eps=1e-5)
  if drop:
    cfg.update(hidden_size=160, num_attention_heads=10)
  cfg.update(dimensions)
  if drop:
    del cfg[drop]
  raw, doc, lock, graphs = causal_capture(cfg)
  item = doc["components"][0]
  graph = json.loads(graphs["decode"])
  for trace in item["traces"]:
    trace["folded"] = graph["layer_folding"]["folded"]
  for mapping in graph["layer_folding"]["mappings"]:
    for index in mapping["original_layer_indices"]:
      item["layers"][index].update(
        type=graph["model"]["layer_types"][index], representative=mapping["traced_layer_idx"]
      )
      if not graph["layer_folding"]["folded"]:
        del item["layers"][index]["representative"]
  arch = item["architecture"]
  if drop:
    arch[drop] = graph["model"][drop]
  for key in (
    "activation",
    "norm_eps",
    "head_dim",
    "num_key_value_heads",
    "rope_theta",
    "rope_scaling",
  ):
    arch[key] = graph["model"][key]
  return raw, doc, lock, graphs


@pytest.mark.parametrize("blocks", [None, ["recurrent"], ["attention"]])
def test_gemma_locked_defaults(blocks):
  raw, doc, lock, graphs = gemma_capture(blocks)
  arch = doc["components"][0]["architecture"]
  expected: dict = {"activation": "relu"}
  if not blocks:
    expected.update(norm_eps=0.01)
  if blocks != ["recurrent"]:
    expected.update(
      num_key_value_heads=1,
      rope_theta=20000,
      rope_scaling=dict(arch["rope_scaling"], partial_rotary_factor=0.25),
    )
  for pair in (None, graphs):
    bound = lock if pair else {k: v for k, v in lock.items() if k != "graph_sha256"}

    def check(bound=bound, pair=pair):
      result = verify.verify_sources(raw, doc, "text", bound, graphs=pair)
      return verify.evaluate(result, strict=True, identity="captured")

    clean = check()
    assert clean["passed"], clean["failures"]
    rows = {r["field"]: r for r in clean["rows"]}
    keys = {"effective." + key for key in expected}
    if not blocks:
      keys.add("effective.layer_types")
    assert {k for k in rows if k.startswith("effective.")} == keys
    for key, changed in expected.items():
      assert rows[key]["status"] == "unknown"
      assert rows["effective." + key]["status"] == "match"
      original = arch[key]
      for edit in (changed, None):
        arch[key] = edit
        assert "field:effective." + key in check()["failures"]
      arch[key] = original
    if blocks != ["recurrent"]:
      pointer = "/components/0/architecture/rope_scaling/partial_rotary_factor"
      doc["evidence"][pointer] = {"state": "unknown", "reason": "missing"}
      assert "field:effective.rope_scaling" in check()["failures"]
      del doc["evidence"][pointer]
    assert check()["passed"]


@pytest.mark.parametrize(
  "drop", ["vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads"]
)
def test_gemma_locked_sparse_trace(drop):
  raw, doc, lock, graphs = gemma_capture(drop=drop)
  item = doc["components"][0]
  decode, prompt = item["traces"]
  assert drop not in json.loads(raw)
  if drop == "vocab_size":
    edits = {
      "prefill_output": (prompt["outputs"][0]["shape"], 2),
      "decode_output": (decode["outputs"][0]["shape"], 2),
    }
    proof = "outputs/0/shape/2"
  else:
    # Locate the actual folded attention owner, independently of the recurrent order.
    key = next(i for i, t in enumerate(decode["outputs"]) if t["name"].startswith("present_key_"))
    past = next(t for t in decode["inputs"] if t["name"].startswith("past_key_"))
    edits = {
      "cache_input": (past["shape"], 3),
      "cache_output": (decode["outputs"][key]["shape"], 3),
      "cache_storage": (decode["cache"], "total_bytes_per_token"),
    }
    proof = f"outputs/{key}/shape/3"
  for pair in (None, graphs):
    bound = lock if pair else {k: v for k, v in lock.items() if k != "graph_sha256"}

    def check(bound=bound, pair=pair):
      return verify.verify_sources(raw, doc, "text", bound, graphs=pair)

    clean = check()
    rows = {r["field"]: r for r in clean["rows"]}
    assert rows[drop]["status"] == "unknown"
    assert rows["effective." + drop]["status"] == "match"
    assert verify.evaluate(clean)["passed"]
    strict = verify.evaluate(clean, strict=True, fields=("effective." + drop,))
    assert set(strict["failures"]) == {"field:" + k for k in edits}
    for key, (values, index) in edits.items():
      assert rows[key]["status"] == "unknown"
      effective = "effective." + key
      assert rows[effective]["status"] == "match"
      assert rows[effective]["source"].startswith("framework_model:")
      values[index] += 1
      changed = verify.evaluate(check())
      assert "field:" + effective in changed["failures"]
      values[index] -= 1
    pointer = "/components/0/traces/0/" + proof
    doc["evidence"][pointer] = {"state": "unknown"}
    field = "effective.decode_output" if drop == "vocab_size" else "effective.cache_output"
    assert "field:" + field in verify.evaluate(check(), strict=True)["failures"]
    del doc["evidence"][pointer]
    assert check() == clean
  doc["provenance"]["transformers_version"] = "0.0.0"
  result = verify.verify_sources(
    raw, doc, "text", {k: v for k, v in lock.items() if k != "graph_sha256"}
  )
  assert not any(
    r["field"].startswith("effective.") and r["status"] == "match" for r in result["rows"]
  )


def test_gemma_locked_sparse_inactive_heads():
  raw, doc, lock, graphs = gemma_capture(["recurrent"], drop="num_attention_heads")
  result = verify.verify_sources(raw, doc, "text", lock, graphs=graphs)
  assert verify.evaluate(result, strict=True)["passed"]
  assert not any(
    r["field"].startswith(("effective.cache_", "effective.num_attention_heads"))
    for r in result["rows"]
  )


@pytest.mark.parametrize("drop", ["vocab_size", "hidden_size"])
def test_gemma_sparse_requires_original_modules(drop):
  from llm_dag_tracer.causal_inventory import full_model

  raw, doc, _, _ = gemma_capture(drop=drop)
  cfg = json.loads(raw)
  model = full_model(cfg)
  if drop == "vocab_size":
    model.lm_head.weight = model.model.layers[0].temporal_block.linear_x.weight
  else:
    model.model.layers[-1].temporal_block.conv_1d.groups = 1
  rows = verify._effective_causal_rows(model, doc, verify.compare_config(cfg, doc, "text"))
  assert next(r for r in rows if r["field"] == "effective." + drop)["status"] == "unsupported"


def test_gemma_grouped_derived_head_dim():
  raw, doc, lock, graphs = gemma_capture(
    hidden_size=164, num_attention_heads=10, lru_width=120, conv1d_width=2, num_key_value_heads=2
  )
  clean = replay((raw, doc, lock, graphs))
  rows = {r["field"]: r for r in clean["rows"]}
  assert rows["head_dim"]["expected"] == 16
  assert rows["head_dim"]["status"] == "match"
  assert clean["passed"], clean["failures"]
  doc["components"][0]["architecture"]["head_dim"] = 17
  assert "field:head_dim" in replay((raw, doc, lock, graphs))["failures"]


@pytest.mark.parametrize("drop", ["num_attention_heads", "hidden_size", "num_hidden_layers"])
def test_gemma_grouped_sparse_capture(drop):
  from llm_dag_tracer.causal_inventory import full_model
  from llm_dag_tracer.schema import GraphIR

  raw, doc, lock, graphs = gemma_capture(
    drop=drop, lru_width=120, conv1d_width=2, num_key_value_heads=2, head_dim=12
  )
  model = full_model(json.loads(raw))
  for graph in graphs.values():
    assert verify.attention_geometry(model, GraphIR.model_validate_json(graph)) == "gqa"
  depth = 26 if drop == "num_hidden_layers" else 4
  trace = doc["components"][0]["traces"][0]
  cache = trace["cache"]
  assert cache["fixed_state_bytes"] == (depth - depth // 3) * 120 * 8
  assert cache["total_bytes_per_token"] == depth // 3 * 2 * 2 * 12 * 4
  conv = next(t for t in trace["inputs"] if t["name"].startswith("past_conv_"))
  key = next(t for t in trace["outputs"] if t["name"].startswith("present_key_"))
  for pair in (None, graphs):
    bound = lock if pair else {k: v for k, v in lock.items() if k != "graph_sha256"}

    def check(pair=pair, bound=bound):
      result = verify.verify_sources(raw, doc, "text", bound, graphs=pair)
      return verify.evaluate(result, strict=True, fields=(drop,))

    clean = check()
    rows = {r["field"]: r for r in clean["rows"]}
    assert rows["effective." + drop]["status"] == "match"
    assert "field:" + drop in clean["failures"]
    for field, values, axis in (
      ("cache_input", conv["shape"], 1),
      ("cache_output", key["shape"], 3),
      ("cache_storage", cache, "fixed_state_bytes"),
    ):
      assert rows[field]["status"] == ("unknown" if depth == 26 else "match")
      assert rows["effective." + field]["status"] == "match"
      values[axis] += 1
      failed = verify.evaluate(check())["failures"]
      assert "field:effective." + field in failed
      assert ("field:" + field in failed) == (depth != 26 or field != "cache_storage")
      values[axis] -= 1
    pointer = "/components/0/traces/0/cache/fixed_state_bytes"
    doc["evidence"][pointer] = {"state": "unknown"}
    assert "field:effective.cache_storage" in check()["failures"]
    del doc["evidence"][pointer]
    assert check() == clean


def test_gemma_grouped_sparse_owners():
  from llm_dag_tracer.causal_inventory import full_model

  raw, doc, _, _ = gemma_capture(
    drop="num_attention_heads", lru_width=120, conv1d_width=2, num_key_value_heads=2
  )
  cfg = json.loads(raw)
  model = full_model(cfg)
  gate = model.model.layers[3].temporal_block.rg_lru
  attention = model.model.layers[2].temporal_block
  declarations = verify.compare_config(cfg, doc, "text")

  def status():
    rows = verify._effective_causal_rows(model, doc, declarations)
    return {r["field"]: r["status"] for r in rows}

  clean = status()
  assert clean["effective.cache_input"] == "match"
  for module, key, wrong in (
    (gate, "input_gate_weight", gate.recurrent_param),
    (gate, "recurrent_gate_bias", gate.input_gate_weight),
    (attention, "scaling", 1.0),
    (attention, "head_dim", 12),
  ):
    original = getattr(module, key)
    setattr(module, key, wrong)
    assert status()["effective.num_attention_heads"] == "unsupported"
    setattr(module, key, original)
    assert status() == clean


def test_gemma_grouped_projection_owners():
  from torch import nn

  from llm_dag_tracer.causal_inventory import full_model
  from llm_dag_tracer.schema import GraphIR

  raw, doc, _, graphs = gemma_capture(
    drop="num_attention_heads", lru_width=120, conv1d_width=2, num_key_value_heads=2
  )
  cfg = json.loads(raw)
  model = full_model(cfg)
  declarations = verify.compare_config(cfg, doc, "text")
  assert next(r for r in declarations if r["field"] == "num_attention_heads")["status"] == "unknown"
  original = model.model.layers[0].temporal_block
  block = model.model.layers[3].temporal_block
  graph = GraphIR.model_validate_json(graphs["decode"])
  clean = verify._effective_causal_rows(model, doc, declarations)
  assert verify.recurrent_geometry(model, graph) == "recurrent_gemma_state"
  # Three biased projections, depthwise kernel, diagonal and two grouped gates.
  assert (
    sum(p.numel() for p in block.parameters())
    == 3 * 160 * 120 + 2 * 120 + 160 + 120 * 3 + 120 + 2 * 120 * 13
  )
  for owner, key, bad in (
    (block, "hidden_size", 120),
    (block, "linear_x", None),
    (block, "linear_y", block.linear_x),
    (block, "linear_out", original.linear_out),
    (block.linear_x, "in_features", 120),
    (block.linear_y, "out_features", 160),
    (block.linear_out, "weight", block.linear_x.weight),
    (block.linear_x, "bias", None),
    (block.linear_y, "bias", None),
    (block.linear_out, "bias", None),
    (block.conv_1d, "bias", None),
    (block.conv_1d, "bias", block.linear_out.bias),
    (block.conv_1d, "weight", original.conv_1d.weight),
    (block.rg_lru, "recurrent_param", None),
    (block.rg_lru, "recurrent_gate_weight", block.rg_lru.input_gate_weight),
    (block.rg_lru, "input_gate_bias", original.rg_lru.input_gate_bias),
    (block.linear_out, "bias", model.model.final_norm.weight),
    (block, "linear_y", nn.Linear(160, 128, device="meta")),
  ):
    # PyTorch registers parameters and children outside the instance __dict__.
    saved = getattr(owner, key)
    setattr(owner, key, bad)
    with pytest.raises(ValueError, match="layer 3"):
      verify.recurrent_geometry(model, graph)
    with pytest.raises(ValueError, match="layer 3"):
      verify.compare_framework_fields(model, doc, "text")
    rows = {r["field"]: r for r in verify._effective_causal_rows(model, doc, declarations)}
    assert rows["effective.num_attention_heads"]["status"] == "unsupported"
    assert "effective.cache_input" not in rows
    setattr(owner, key, saved)
    assert verify._effective_causal_rows(model, doc, declarations) == clean
    assert verify.recurrent_geometry(model, graph) == "recurrent_gemma_state"


@pytest.mark.parametrize("biased", [False, True])
def test_gemma_sparse_attention_settings(biased):
  import torch

  from llm_dag_tracer.causal_inventory import full_model

  raw, doc, _, _ = gemma_capture(
    drop="num_attention_heads",
    lru_width=120,
    conv1d_width=2,
    num_key_value_heads=2,
    head_dim=12,
    attention_bias=biased,
    attention_window_size=6,
  )
  cfg = json.loads(raw)
  model = full_model(cfg)
  declarations = verify.compare_config(cfg, doc, "text")
  attn = model.model.layers[2].temporal_block
  clean = verify._effective_causal_rows(model, doc, declarations)
  assert next(r for r in clean if r["field"] == "effective.cache_input")["status"] == "match"
  assert (
    sum(p.numel() for p in attn.parameters()) == 160 * (120 + 24 + 24 + 120) + 160 + biased * 168
  )
  extra = torch.nn.Parameter(torch.empty(24, device="meta"))
  for owner, key, bad in (
    (attn, "hidden_size", 120),
    (attn, "sliding_window", 7),
    (attn, "is_causal", False),
    (attn.o_proj, "bias", None),
    (attn.o_proj, "bias", extra),
    (attn.q_proj, "bias", None if biased else torch.nn.Parameter(torch.empty(120, device="meta"))),
    (attn.k_proj, "bias", None if biased else extra),
    (attn.v_proj, "bias", attn.k_proj.bias if biased else extra),
    (attn.k_proj, "weight", None),
  ):
    saved = getattr(owner, key)
    setattr(owner, key, bad)
    with pytest.raises(ValueError, match="layer 2"):
      verify.compare_framework_fields(model, doc, "text")
    rows = {r["field"]: r for r in verify._effective_causal_rows(model, doc, declarations)}
    assert rows["effective.num_attention_heads"]["status"] == "unsupported"
    assert "effective.cache_input" not in rows
    setattr(owner, key, saved)
    assert verify._effective_causal_rows(model, doc, declarations) == clean
  assert verify.compare_config(cfg, doc, "text") == declarations


@pytest.mark.parametrize("dim,denominator", [(10, 5), (14, 7)])
def test_gemma_rotary_tables(dim, denominator):
  import torch

  from llm_dag_tracer.causal_inventory import full_model
  from llm_dag_tracer.schema import GraphIR

  raw, doc, _, captures = gemma_capture(
    drop="num_attention_heads", lru_width=120, num_key_value_heads=2, head_dim=dim
  )
  cfg = json.loads(raw)
  model = full_model(cfg)
  graphs = [GraphIR.model_validate_json(blob) for blob in captures.values()]
  declarations = verify.compare_config(cfg, doc, "text")
  clean = verify._effective_causal_rows(model, doc, declarations)
  assert next(r for r in clean if r["field"] == "effective.cache_input")["status"] == "match"
  grid = model.model.layers[2].temporal_block.rotary_emb
  theta = model.config.rope_parameters["rope_theta"]
  bins = torch.arange(0, denominator, 2).float()
  expected = theta ** (-bins / denominator)
  for graph in graphs:
    assert verify.attention_geometry(model, graph) == "gqa"
  grid.inv_freq, grid.original_inv_freq = expected, expected.clone()
  for name in ("original_inv_freq", "inv_freq"):
    other = grid.inv_freq if name == "original_inv_freq" else grid.original_inv_freq
    for bad in (
      other,
      torch.zeros_like(expected),
      theta ** (-bins / (denominator + 1)),
      None,
      expected.double(),
      expected[:-1],
      expected * torch.nan,
    ):
      saved = getattr(grid, name)
      setattr(grid, name, bad)
      with pytest.raises(ValueError, match="layer 2"):
        verify.compare_framework_fields(model, doc, "text")
      rows = verify._effective_causal_rows(model, doc, declarations)
      assert all(r["field"] != "effective.cache_input" for r in rows)
      for graph in graphs:
        with pytest.raises(ValueError, match="rotary|frequencies"):
          verify.attention_geometry(model, graph)
      setattr(grid, name, saved)
      assert verify._effective_causal_rows(model, doc, declarations) == clean
      for graph in graphs:
        assert verify.attention_geometry(model, graph) == "gqa"
  assert verify.compare_config(cfg, doc, "text") == declarations


@pytest.mark.parametrize("tied", [True, False])
def test_gemma_attention_owner_scope(tied):
  from llm_dag_tracer.causal_inventory import full_model
  from llm_dag_tracer.schema import GraphIR

  raw, doc, _, captures = gemma_capture(
    drop="num_attention_heads",
    lru_width=120,
    num_key_value_heads=1,
    head_dim=12,
    vocab_size=120,
    tie_word_embeddings=tied,
    attention_window_size=6,
  )
  cfg = json.loads(raw)
  model = full_model(cfg)
  graph = GraphIR.model_validate_json(captures["decode"])
  attn = model.model.layers[2].temporal_block
  embedding = model.get_input_embeddings().weight
  head = model.get_output_embeddings().weight
  assert (embedding is head) == tied
  assert attn.q_proj.weight.shape == embedding.shape
  declarations = verify.compare_config(cfg, doc, "text")
  assert next(r for r in declarations if r["field"] == "num_attention_heads")["status"] == "unknown"
  clean = verify._effective_causal_rows(model, doc, declarations)
  assert next(r for r in clean if r["field"] == "effective.cache_input")["status"] == "match"
  assert verify.attention_geometry(model, graph) == "mqa"
  for owner, key, bad in (
    (attn.o_proj, "bias", model.model.layers[0].channel_pre_norm.weight),
    (attn.q_proj, "weight", embedding),
    (attn.q_proj, "weight", head),
    (attn, "sliding_window", 6.0),
    (attn, "num_key_value_heads", True),
    (attn, "num_attention_heads", 10.0),
    (attn, "num_key_value_groups", 10.0),
    (attn, "head_dim", 12.0),
    (attn, "hidden_size", 160.0),
    (attn, "layer_idx", 2.0),
  ):
    saved = getattr(owner, key)
    setattr(owner, key, bad)
    with pytest.raises(ValueError, match="layer 2"):
      verify.compare_framework_fields(model, doc, "text")
    with pytest.raises(ValueError, match="layer 2"):
      verify.attention_geometry(model, graph)
    assert all(
      r["field"] != "effective.cache_input"
      for r in verify._effective_causal_rows(model, doc, declarations)
    )
    setattr(owner, key, saved)
    assert verify._effective_causal_rows(model, doc, declarations) == clean
    assert verify.attention_geometry(model, graph) == "mqa"
  assert verify.compare_config(cfg, doc, "text") == declarations
