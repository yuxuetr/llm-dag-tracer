"""Keep unsupported and unavailable inputs visible during the offline replay."""

import hashlib
import json

import pytest
from generative_cohort import batch, check_cache_step, load_pins
from test_upstream import JOINT_CONFIGS, SOURCES, SPEECH_CONFIGS, T5_VARIANTS


def test_locked_batch_excludes_previous_snapshots():
  pins = load_pins()
  previous = SOURCES | T5_VARIANTS | SPEECH_CONFIGS
  assert set(SPEECH_CONFIGS) == {"whisper-large-v3", "qwen2-audio-7b"}
  assert len(previous) == 32
  previous.update(JOINT_CONFIGS)
  assert len(pins) == 20
  assert {p["repo"] for p in pins}.isdisjoint({r for r, _, _ in previous.values()})
  assert len({p["sha256"] for p in pins}) == len(pins)
  with pytest.raises(ValueError, match="duplicate"):
    load_pins([*pins, pins[0]])
  with pytest.raises(ValueError, match="revision"):
    load_pins([{**pins[0], "revision": "main"}])


def test_expansion_adds_56_distinct_public_causal_configs():
  previous = list((SOURCES | T5_VARIANTS | SPEECH_CONFIGS | JOINT_CONFIGS).values())
  previous.extend((p["repo"], p["revision"], p["sha256"]) for p in load_pins())
  extra = load_pins(expansion=True)
  assert len(extra) == 56
  assert {p["repo"] for p in extra}.isdisjoint(r for r, _, _ in previous)
  assert {p["sha256"] for p in extra}.isdisjoint(d for _, _, d in previous)
  assert all(not p.get("skip") and p["architecture"].endswith("ForCausalLM") for p in extra)
  assert len({p["family"] for p in extra}) == 28
  with pytest.raises(ValueError, match="duplicate digest"):
    load_pins([extra[0], dict(extra[1], sha256=extra[0]["sha256"])])
  with pytest.raises(ValueError, match="duplicate repo"):
    load_pins([extra[0], dict(extra[1], repo=extra[0]["repo"])])


def test_batch_preserves_failures(tmp_path):
  raw = json.dumps({"model_type": "unknown_family", "architectures": ["TestForCausalLM"]}).encode()
  pin = {
    "repo": "sample/model",
    "revision": "a" * 40,
    "sha256": hashlib.sha256(raw).hexdigest(),
    "architecture": "TestForCausalLM",
    "family": "unknown_family",
  }
  file = tmp_path / "models--sample--model" / "snapshots" / pin["revision"] / "config.json"
  file.parent.mkdir(parents=True)
  file.write_bytes(raw)
  pins = [pin, dict(pin, repo="sample/missing"), dict(pin, skip="gated")]
  rows = batch(pins, tmp_path, tmp_path / "unused", tmp_path / "reports")
  assert [r["status"] for r in rows] == ["unsupported", "missing", "skipped"]
  assert [r["stage"] for r in rows] == ["mapping", "snapshot", "access"]
  assert set(rows[0]["direct"]) == {"prefill", "decode"}
  assert all("unknown_family" in outcome["error"] for outcome in rows[0]["direct"].values())
  assert all("direct" not in row for row in rows[1:])
  file.write_bytes(raw + b" ")
  row = batch([pin], tmp_path, tmp_path / "unused", tmp_path / "retry")[0]
  assert (row["status"], row["stage"]) == ("failed", "snapshot")
  assert "direct" not in row


def test_verification_depth_independent_denominators():
  from generative_cohort import verification_depth

  config = {"config_loaded": True}
  structure = {
    "parameter_count": 12,
    "layer_structure": {"layers": 4, "verified": 3, "unknown": 1, "parameters": {"unique": 12}},
  }
  arithmetic = {"operator_nodes": {"prefill": {"matrix": 3, "counted": 5}, "decode": {"opaque": 1}}}
  full = dict(
    config,
    **structure,
    **arithmetic,
    activation_ports={"prefill": 10, "decode": 3},
    cache_step={"layers": 4},
  )
  rows = [
    dict(repo="one", family="a", status="passed", **full),
    dict(repo="two", family="b", status="failed", **config, **structure),
    dict(repo="three", family="a", status="failed", stage="full_inventory", **config),
    {"repo": "four", "family": "b", "status": "failed", "stage": "official_config"},
    {"repo": "five", "family": "c", "status": "skipped", "skip": "gated"},
    {"repo": "six", "family": "b", "status": "missing"},
  ]
  result = verification_depth(rows)
  assert result["planned"] == 6 and result["eligible"] == 5 and result["excluded"] == ["five"]
  assert result["pins"] == {
    "official_config": {"observed": 3, "rejected": 1, "unknown": 1},
    "full_inventory": {"observed": 2, "rejected": 1, "unknown": 2},
    "paired_structure": {"observed": 2, "rejected": 0, "unknown": 3},
    "operator_census": {"observed": 1, "rejected": 0, "unknown": 4},
    "activation_ports": {"observed": 1, "rejected": 0, "unknown": 4},
    "meta_cache_step": {"observed": 1, "rejected": 0, "unknown": 4},
    "numerical_inference": {"observed": 0, "rejected": 0, "unknown": 5},
  }
  assert result["layer_labels"] == {"total": 8, "verified": 6, "unknown": 2}
  assert result["traced_operators"]["prefill"] == {"total": 8, "matrix": 3, "counted": 5}
  assert result["traced_operators"]["decode"] == {"total": 1, "opaque": 1}
  a, b, c = (result["by_family"][key] for key in "abc")
  assert a["eligible"] == 2 and b["eligible"] == 3 and c["eligible"] == 0
  assert a["pins"]["full_inventory"] == {"observed": 1, "rejected": 1, "unknown": 0}
  assert b["pins"]["activation_ports"] == {"observed": 0, "rejected": 0, "unknown": 3}
  assert a["parameter_elements"] == b["parameter_elements"] == 12
  assert result["parameter_elements"] == 24 and a["cache_layers"] == 4 and b["cache_layers"] == 0
  assert a["activation_ports"] == {"prefill": 10, "decode": 3}
  assert a["formula_nodes"] == {
    "prefill": {"checked": 5, "total": 8},
    "decode": {"checked": 0, "total": 1},
  }
  assert c["excluded"] == ["five"]
  excluded = verification_depth([rows[4]])
  assert excluded["eligible"] == 0
  assert excluded["pins"].keys() == result["pins"].keys()
  assert all(sum(values.values()) == 0 for values in excluded["pins"].values())
  with pytest.raises(ValueError, match="duplicate"):
    verification_depth(rows + [rows[0]])
  for altered in (
    {"layer_structure": {"layers": 4, "verified": 4, "unknown": 1}},
    {"cache_step": {"layers": 3}},
    {"cache_step": {"layers": 4.0}},
    {"operator_nodes": {"prefill": {"matrix": 3}}},
    {"operator_nodes": {"prefill": {"matrix": True}, "decode": {"opaque": 1}}},
    {"config_loaded": False},
    {"family": ""},
    {"parameter_count": 13},
    {"activation_ports": {"decode": 4}},
    {"activation_ports": {"prefill": True, "decode": 3}},
    {"status": "failed", "stage": "official_config"},
  ):
    with pytest.raises(ValueError, match="one"):
      verification_depth([{**rows[0], **altered}])


def test_activation_ports_require_a_unique_edge():
  import torch
  from generative_cohort import activation_ports

  from llm_dag_tracer import trace_nn_module

  class Residual(torch.nn.Module):
    def forward(self, x):
      return x + x.relu()

  graph = trace_nn_module(Residual(), (torch.empty(2, 3, device="meta"),), model_id="residual")
  assert activation_ports(graph) == 4
  edge = graph.edges.pop()
  with pytest.raises(ValueError, match="activation"):
    activation_ports(graph)
  graph.edges.extend([edge, edge])
  with pytest.raises(ValueError, match="activation"):
    activation_ports(graph)
  graph.edges.pop()
  edge.dtype = "int64"
  with pytest.raises(ValueError, match="activation"):
    activation_ports(graph)


def test_path_mutations_restore_and_require_a_rejection():
  import torch
  from generative_cohort import activation_ports
  from path_mutations import probe

  from llm_dag_tracer import trace_nn_module

  graph = trace_nn_module(torch.nn.ReLU(), (torch.empty(2, 3, device="meta"),), model_id="relu")
  original = graph.edges
  missing = original[:-1]

  def linked():
    try:
      return activation_ports(graph) == len(original)
    except ValueError:
      return False

  probe(graph, "edges", missing, linked)
  assert graph.edges is original
  for check, message in (
    (lambda: True, "accepted"),
    (lambda: False, "original"),
    (lambda: True if graph.edges else None, "unavailable"),
    (lambda: bool(graph.edges[0]), "list index"),
  ):
    with pytest.raises((ValueError, IndexError), match=message):
      probe(graph, "edges", [], check)
    assert graph.edges is original
  with pytest.raises(ValueError, match="unchanged"):
    probe(graph, "edges", original.copy(), linked)
  probe(graph, "edges", [], lambda: True if graph.edges else None, missing=True)
  with pytest.raises(ValueError, match="unexpected rejection"):
    probe(graph, "edges", [], linked, missing=True)
  with pytest.raises(ValueError, match="original"):
    probe(graph, "edges", [], lambda: None, missing=True)
  calls = iter([True, False, False])
  with pytest.raises(ValueError, match="restored"):
    probe(graph, "edges", missing, lambda: next(calls))


def test_path_mutations_preserve_site_counts():
  from copy import deepcopy

  from path_mutations import EXPECTED, verify_counts

  counts = deepcopy(EXPECTED)
  assert verify_counts(counts) == 2581
  counts["kv"]["decode"] -= 1
  counts["kv"]["prefill"] += 1
  with pytest.raises(ValueError, match="kv"):
    verify_counts(counts)


def test_batch_isolates_official_rejection_from_trace_failure(tmp_path, monkeypatch):
  import generative_cohort

  valid = {"model_type": "xlstm", "architectures": ["xLSTMForCausalLM"]}
  pins = []
  for name, config in (("bad", dict(valid, chunkwise_kernel="invalid")), ("ok", valid)):
    raw = json.dumps(config).encode()
    directory = tmp_path / f"models--sample--{name}" / "snapshots" / ("b" * 40)
    directory.mkdir(parents=True)
    (directory / "config.json").write_bytes(raw)
    pins.append(
      {
        "repo": f"sample/{name}",
        "revision": directory.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "family": "xlstm",
        "architecture": "xLSTMForCausalLM",
      }
    )

  def fail_trace(source, **kwargs):
    if kwargs["mode"] == "decode":
      assert source in {
        tmp_path / ("models--sample--" + n) / "snapshots" / ("b" * 40) for n in ("ok", "bad")
      }
      assert kwargs == {"mode": "decode", "seq_len": 8, "cache_len": 13, "enrich": False}
      return
    raise ValueError("trace failure")

  monkeypatch.setattr(generative_cohort, "HF_HUB_OFFLINE", True)
  monkeypatch.setattr(generative_cohort, "trace_model", fail_trace)
  rejected, failed = batch(pins, tmp_path, tmp_path / "unused", tmp_path / "reports")
  assert rejected["status"] == failed["status"] == "failed"
  assert rejected["stage"] == "official_config" and "chunkwise_kernel" in rejected["error"]
  assert failed["stage"] == "replay" and "trace failure" in failed["error"]
  assert failed["config_loaded"] is True and "config_loaded" not in rejected
  for row in (rejected, failed):
    assert row["direct"] == {
      "prefill": {"error": "ValueError trace failure"},
      "decode": {"traced": True},
    }
    assert row["status"] == "failed"
  assert not list((tmp_path / "reports").iterdir())


def rotary_buffers(elements):
  return {
    "persistent_elements": 0,
    "persistent_bytes": 0,
    "non_persistent_elements": elements,
    "non_persistent_bytes": 4 * elements,
  }


def check_inventory_mutations(model, item, source):
  from generative_cohort import check_inventory

  counts = item["parameters"]
  groups = counts["breakdown"]
  assert groups[source] > 0
  for target in ("attention_or_ssm", "router", "other"):
    moved = {**groups, source: groups[source] - 1, target: groups[target] + 1}
    assert sum(moved.values()) == counts["unique"]
    with pytest.raises(ValueError) as error:
      check_inventory(model, dict(item, parameters=dict(counts, breakdown=moved)))
    assert source in str(error.value) and target in str(error.value)
  for key in groups:
    missing = groups.copy()
    del missing[key]
    with pytest.raises(ValueError, match=key):
      check_inventory(model, dict(item, parameters=dict(counts, breakdown=missing)))
  alias = dict(counts, tie_word_embeddings=not counts["tie_word_embeddings"])
  with pytest.raises(ValueError, match="tie_word_embeddings"):
    check_inventory(model, dict(item, parameters=alias))


@pytest.mark.parametrize("tied", [False, True])
def test_inventory_counts_output_bias_and_rejects_unknown_ownership(tied):
  import torch
  from generative_cohort import check_inventory
  from transformers import PhiConfig, PhiForCausalLM

  cfg = PhiConfig(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    tie_word_embeddings=tied,
  )
  with torch.device("meta"):
    model = PhiForCausalLM(cfg)
    model.tie_weights()
  groups = {
    "embedding": 64 * 32,
    "output_head": 64 if tied else 64 * 33,
    "attention_or_ssm": 2 * 33 * (32 + 16 + 16 + 32),
    "dense_ffn": 2 * (33 * 48 + 49 * 32),
    "norm": 3 * 2 * 32,
    "moe_routed": 0,
    "moe_shared": 0,
    "router": 0,
    "other": 0,
  }
  total = sum(groups.values())
  counts = {
    "unique": total,
    "active_incl_embedding": total,
    "active_excl_embedding": total - 64 * 32,
    "tie_word_embeddings": tied,
    "breakdown": groups,
    "buffers": rotary_buffers(4),
  }
  item = {"resolved_class": "PhiForCausalLM", "architecture": {}, "parameters": counts}
  check_inventory(model, item)
  check_inventory_mutations(model, item, "dense_ffn")
  groups["invented"] = 0
  with pytest.raises(ValueError, match="unknown.*invented"):
    check_inventory(model, item)
  del groups["invented"]
  for key in ("breakdown", "buffers"):
    saved = counts.pop(key)
    with pytest.raises(ValueError, match=key):
      check_inventory(model, item)
    counts[key] = saved
  counts["buffers"]["persistent_elements"] = 1
  with pytest.raises(ValueError, match="persistent_elements"):
    check_inventory(model, item)
  counts["buffers"] = rotary_buffers(4)
  model.register_parameter("unidentified", torch.nn.Parameter(torch.empty(1, device="meta")))
  for key in ("unique", "active_incl_embedding", "active_excl_embedding"):
    counts[key] += 1
  groups["other"] = 1
  with pytest.raises(ValueError, match="unknown.*unidentified"):
    check_inventory(model, item)


def test_decode_check_preserves_the_full_inventory_between_mutations():
  import torch
  from transformers import Qwen2Config, Qwen2ForCausalLM

  from llm_dag_tracer import trace_model

  cfg = Qwen2Config(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    vocab_size=64,
    dtype="bfloat16",
  )
  with torch.device("meta"):
    model = Qwen2ForCausalLM(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  before = [(id(b), b.nbytes) for b in model.buffers()]
  assert before
  check_cache_step(model, graph)
  assert [(id(b), b.nbytes) for b in model.buffers()] == before
  graph.outputs[0].shape[1] = 6
  with pytest.raises(ValueError, match="logits"):
    check_cache_step(model, graph)
  graph.outputs[0].shape[1] = 1
  graph.outputs[0].dtype = "float32"
  with pytest.raises(ValueError, match="logits"):
    check_cache_step(model, graph)


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("fold", [True, False])
def test_expert_activity_separates_token_and_batch(tied, fold):
  from pathlib import Path

  import torch
  from generative_cohort import expert_activity
  from operator_gaps import audit
  from transformers import DeepseekV2Config, DeepseekV2ForCausalLM

  from llm_dag_tracer import trace_model

  cfg = DeepseekV2Config.from_json_file(
    str(Path(__file__).parent / "fixtures/configs/deepseek_v2.json")
  )
  cfg.tie_word_embeddings = tied
  with torch.device("meta"):
    model = DeepseekV2ForCausalLM(cfg)
    model.tie_weights()
  graph = trace_model(cfg, seq_len=2, fold_layers=fold, enrich=False)
  result = expert_activity(model, graph)
  expert = 3 * 128 * 64
  full = sum(p.numel() for p in model.parameters())
  active = full - 3 * 2 * expert
  assert result["active_incl_embedding"] == active
  assert result["active_excl_embedding"] == active - 512 * 128
  assert result["batch_incl_embedding"] is None
  assert result["batch"]["bounds_incl_embedding"] == [active, full]
  embedded = cfg.vocab_size * cfg.hidden_size
  assert result["batch"]["bounds_excl_embedding"] == [active - embedded, full - embedded]
  assert result["batch"]["distinct_experts"] is None
  assert result["layers"][0]["dense_ffn"] == 3 * 128 * 256
  for row in result["layers"][1:]:
    assert row == {
      "dense_ffn": 0,
      "router": 4 * 128,
      "moe_shared": expert,
      "moe_routed": 4 * expert,
      "available": 4,
      "selected": 2,
      "visited": None,
    }
  repeated = {i: [[0, 1], [1, 0]] for i in range(1, 4)}
  assert expert_activity(model, graph, repeated)["batch_incl_embedding"] == active
  distinct = {**repeated, 3: [[0, 1], [2, 3]]}
  batch_result = expert_activity(model, graph, distinct)
  assert batch_result["layers"][3]["visited"] == 4
  assert batch_result["batch_incl_embedding"] == active + 2 * expert
  assert batch_result["batch"]["distinct_experts"] == 8
  assert batch_result["batch"]["bounds_incl_embedding"] == [active, full]
  assert batch_result["active_incl_embedding"] == active
  census = audit([("tiny", graph)])
  assert census["recorded_flops"] == graph.summary.full_flops
  assert census["recorded_expert_bmm"] == {
    "tiny/text/prefill": {
      "expanded_assignments": 12,
      "expanded_flops": 12 * 2 * expert,
      "distinct_experts": None,
      "distinct_expert_bounds": [6, 12],
      "routed_parameter_bounds": [6 * expert, 12 * expert],
    }
  }
  products = [
    n for n in graph.nodes if n.op == "aten.bmm.default" and n.namespace.endswith("/experts")
  ]
  up, down = products[:2]
  up.flops += 1
  down.flops -= 1
  with pytest.raises(ValueError, match=up.id):
    audit([("tiny", graph)])
  up.flops -= 1
  down.flops += 1
  indices = [
    next(n for n in graph.nodes if n.id == mm.inputs[0].source_node_id) for mm in (up, down)
  ]
  original = indices[0].inputs[1].source_node_id
  for node in indices:
    node.inputs[1].source_node_id = "missing"
  with pytest.raises(ValueError, match=up.id):
    audit([("tiny", graph)])
  for node in indices:
    node.inputs[1].source_node_id = original
  ids = next(n for n in graph.nodes if n.id == original)
  top = next(n for n in graph.nodes if n.id == ids.inputs[0].source_node_id)
  assert ids.repeat_count is not None and top.repeat_count is not None
  for obj, attr, value in (
    (ids.inputs[0], "source_output_index", 0),
    (ids.inputs[0], "source_node_id", None),
    (ids, "repeat_count", ids.repeat_count + 1),
    (top, "attrs", dict(top.attrs, arg_1="3")),
    (top, "attrs", dict(top.attrs, arg_2="0")),
    (top, "namespace", "other/gate"),
    (top, "repeat_count", top.repeat_count + 1),
    (top.outputs[1], "dtype", "float32"),
    (top.inputs[0], "shape", [2, 5]),
    (up.inputs[0], "source_output_index", 1),
    (down.inputs[0], "source_node_id", up.inputs[0].source_node_id),
    (down.outputs[0], "shape", [4, 1, 128]),
    (graph.model, "num_experts_per_tok", None),
    (graph.summary, "param_breakdown", None),
  ):
    previous = getattr(obj, attr)
    setattr(obj, attr, value)
    with pytest.raises(ValueError, match="expert"):
      audit([("tiny", graph)])
    setattr(obj, attr, previous)
  for invalid in ([], [[1, 2]], [[1, 2], [1, 1]], [[0, 1], [2, 4]], [[0, 1], [True, 2]]):
    with pytest.raises(ValueError, match="layer 3"):
      expert_activity(model, graph, {**repeated, 3: invalid})
  for missing in ({0: repeated[1], **repeated}, {1: repeated[1]}):
    with pytest.raises(ValueError, match="selection"):
      expert_activity(model, graph, missing)
  graph.summary.active_param_count_excl_embedding = active
  with pytest.raises(ValueError, match="active_excl_embedding"):
    expert_activity(model, graph)
  graph.summary.active_param_count_excl_embedding = active - 512 * 128
  first, last = graph.layer_folding.mappings[0], graph.layer_folding.mappings[-1]
  first.original_layer_indices[0], last.original_layer_indices[-1] = 3, 0
  with pytest.raises(ValueError, match="layer 0"):
    expert_activity(model, graph)


def test_expert_activity_binds_packed_axes_and_real_gate_selections():
  import torch
  from generative_cohort import expert_activity
  from operator_gaps import audit
  from transformers import AutoModelForCausalLM, Qwen3MoeConfig

  from llm_dag_tracer import trace_model

  cfg = Qwen3MoeConfig(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    moe_intermediate_size=16,
    num_experts=4,
    num_experts_per_tok=2,
    vocab_size=128,
  )
  graph = trace_model(cfg, batch_size=2, seq_len=2, enrich=False)
  model = AutoModelForCausalLM.from_config(cfg, experts_implementation="eager").eval()
  a, b = (layer.mlp for layer in model.model.layers)
  expert = 3 * 32 * 16
  full = sum(p.numel() for p in model.parameters())
  active = full - 2 * (4 - 2) * expert
  assert expert_activity(model, graph)["batch_incl_embedding"] is None
  work = audit([("tiny", graph)])["recorded_expert_bmm"]["tiny/text/prefill"]
  assert work["expanded_assignments"] == 16
  assert work["expanded_flops"] == 2 * 16 * expert
  assert work["distinct_expert_bounds"] == [4, 8]
  assert work["routed_parameter_bounds"] == [4 * expert, 8 * expert]
  single = trace_model(cfg, seq_len=1, mode="decode", cache_len=3, enrich=False)
  step = audit([("tiny", single)])["recorded_expert_bmm"]["tiny/text/decode"]
  assert step["distinct_expert_bounds"] == [4, 4] and step["distinct_experts"] is None
  batch = expert_activity(model, graph, products=work)["batch"]
  assert batch["bounds_incl_embedding"] == [active, full]
  assert batch["distinct_experts"] is None
  single_batch = expert_activity(model, single, products=step)["batch"]
  assert single_batch["bounds_incl_embedding"] == [active, active]
  assert single_batch["distinct_experts"] is None
  for key, wrong in (
    ("expanded_assignments", 15),
    ("expanded_flops", work["expanded_flops"] + 2),
    ("distinct_expert_bounds", [4, 7]),
    ("routed_parameter_bounds", [4 * expert, 7 * expert]),
    ("distinct_experts", 4),
  ):
    with pytest.raises(ValueError, match="expert products"):
      expert_activity(model, graph, products={**work, key: wrong})
  with pytest.raises(ValueError, match="expert products"):
    expert_activity(model, single, products=work)
  x = torch.tensor([3.0, 2.0, 1.0, -1.0])
  with torch.no_grad():
    for gate in (a.gate, b.gate):
      gate.weight.copy_(torch.eye(4, 32))
      # With a tie at the cutoff the winning ID can vary. Check the selected scores.
      tied = torch.tensor([[3.0, 2.0, 2.0, 0.0]]).expand(4, -1)
      _, _, chosen = gate(torch.nn.functional.pad(tied, (0, 28)))
      assert tied.gather(1, chosen).tolist() == [[3.0, 2.0]] * 4
      assert all(len(set(row)) == 2 for row in chosen.tolist())
    for shifts in ((0, 0), (0, 1), (0, 2), (1, 1), (2, 2)):
      # Both gates see repeated, partially overlapping or disjoint pairs.
      ids = {}
      for i, layer in enumerate((a, b)):
        last = x.roll(shifts[i])
        inputs = torch.stack([x, x, last, last]).view(2, 2, 4)
        _, _, indices = layer.gate(torch.nn.functional.pad(inputs, (0, 28)))
        ids[i] = indices.tolist()
      counts = expert_activity(model, graph, ids, products=work)
      assert [row["visited"] for row in counts["layers"]] == [2 + shift for shift in shifts]
      assert counts["batch"]["distinct_experts"] == 4 + sum(shifts)
      assert counts["batch"]["bounds_incl_embedding"] == [active, full]
      assert counts["active_incl_embedding"] == active
      assert counts["batch_incl_embedding"] == active + sum(shifts) * expert

  # Each edit preserves the aggregate active or total parameter count.
  a.gate.top_k, b.gate.top_k = 1, 3
  with pytest.raises(ValueError, match="layer 0"):
    expert_activity(model, graph)
  a.gate.top_k, b.gate.top_k = 2, 2
  bank = b.experts
  bank.gate_up_proj = torch.nn.Parameter(torch.empty(3, 32, 32))
  bank.down_proj = torch.nn.Parameter(torch.empty(6, 32, 16))
  assert sum(p.numel() for p in model.parameters()) == full
  with pytest.raises(ValueError, match="layer 1"):
    expert_activity(model, graph)


@pytest.mark.parametrize("folded", [True, False])
def test_full_parameter_layout_binds_aliases_and_native_dtypes(folded):
  from pathlib import Path

  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = AutoConfig.from_pretrained(Path(__file__).parent / "fixtures/configs/deepseek_v2.json")
  cfg.tie_word_embeddings = True
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  graph = trace_model(cfg, seq_len=2, fold_layers=folded, enrich=False)
  layout = verify.layer_structure(model, graph)["parameters"]
  unique = sum(p.numel() for p in model.parameters())
  routers = 3 * 4 * 128
  assert layout == {
    "unique": unique,
    "aliases": 1,
    "framework_elements": {"bfloat16": unique - routers, "float32": routers},
    "framework_bytes": 2 * unique + 2 * routers,
    "graph_bytes": 2 * unique,
  }
  head = next(w for w in graph.weights if w.fqn == "lm_head.weight")
  for key, changed in (
    ("tied_aliases", []),
    ("tied_aliases", ["unrelated.weight"]),
    ("dtype", "float16"),
    ("bytes", head.bytes + 1),
    ("numel", head.numel - 1),
  ):
    original = getattr(head, key)
    setattr(head, key, changed)
    with pytest.raises(ValueError, match="lm_head"):
      verify.layer_structure(model, graph)
    setattr(head, key, original)
  for key in ("traced_param_bytes", "traced_param_count", "full_param_count", "full_param_bytes"):
    original = getattr(graph.summary, key)
    setattr(graph.summary, key, original + 1)
    with pytest.raises(ValueError, match=key):
      verify.layer_structure(model, graph)
    setattr(graph.summary, key, original)
  graph.weights.remove(head)
  with pytest.raises(ValueError, match="lm_head"):
    verify.layer_structure(model, graph)


def test_official_full_inventory_checks_each_bank_and_active_total():
  import torch
  from evidence_mutations import measure
  from generative_cohort import check_inventory
  from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

  from llm_dag_tracer import trace_model

  cfg = Qwen3MoeConfig(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    moe_intermediate_size=16,
    num_experts=4,
    num_experts_per_tok=2,
    vocab_size=128,
    tie_word_embeddings=True,
  )
  with torch.device("meta"):
    model = Qwen3MoeForCausalLM(cfg)
    # The Coder release stores a zero for an option this block never reads.
    for width in (0, 512):
      raw = dict(cfg.to_dict(), shared_expert_intermediate_size=width)
      other = Qwen3MoeForCausalLM(Qwen3MoeConfig.from_dict(raw))
      assert {k: p.shape for k, p in other.named_parameters()} == {
        k: p.shape for k, p in model.named_parameters()
      }
  # One tied embedding, two attention blocks with Q/K norms and four experts each.
  expert = 3 * 32 * 16
  fixed = 128 * 32 + 32 + 2 * (32 * (32 + 16 + 16 + 32) + 2 * 8 + 2 * 32 + 4 * 32)
  active = fixed + 2 * 2 * expert
  item = {
    "resolved_class": "Qwen3MoeForCausalLM",
    "architecture": {
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "moe_intermediate_size": 16,
      "num_shared_experts": 0,
      "shared_intermediate_size": 0,
    },
    "parameters": {
      "unique": fixed + 2 * 4 * expert,
      "tie_word_embeddings": True,
      "active_incl_embedding": active,
      "active_excl_embedding": active - 128 * 32,
      "buffers": rotary_buffers(8),
      "breakdown": {
        "embedding": 128 * 32,
        "output_head": 0,
        "norm": 32 + 2 * (2 * 8 + 2 * 32),
        "attention_or_ssm": 2 * 32 * 96,
        "dense_ffn": 0,
        "other": 0,
        "moe_routed": 2 * 4 * expert,
        "moe_shared": 0,
        "router": 2 * 4 * 32,
      },
    },
  }
  check_inventory(model, item)
  check_inventory_mutations(model, item, "moe_routed")
  graph = trace_model(cfg, seq_len=2, enrich=False)
  check_inventory(model, item, [graph])
  summary = graph.summary
  breakdown = summary.param_breakdown
  assert breakdown is not None
  breakdown.moe_shared += expert
  breakdown.moe_routed -= expert
  with pytest.raises(ValueError, match="breakdown"):
    check_inventory(model, item, [graph])
  breakdown.moe_shared -= expert
  breakdown.moe_routed += expert
  for target, key, wrong in (
    (graph.model, "num_experts_per_tok", 3),
    (graph.model, "num_experts", 8),
    (summary, "active_param_count_incl_embedding", active + 1),
    (summary, "active_param_count_excl_embedding", None),
    (summary, "param_breakdown", None),
  ):
    original = getattr(target, key)
    setattr(target, key, wrong)
    with pytest.raises(ValueError, match=key):
      check_inventory(model, item, [graph])
    setattr(target, key, original)
  for width in (0, 512):
    raw = {"model_type": "qwen3_moe", "shared_expert_intermediate_size": width}
    doc = {"components": [dict(item, id="text")], "evidence": {}}
    assert measure(raw, doc, 0)["shared_intermediate_size"] == {"unchanged": "undeclared"}
  for section in (item, item["parameters"], item["parameters"]["breakdown"], item["architecture"]):
    for key, value in list(section.items()):
      if isinstance(value, dict):
        continue
      for changed in (None, "wrong" if isinstance(value, str) else value + 1):
        section[key] = changed
        with pytest.raises(ValueError, match=key):
          check_inventory(model, item)
      section[key] = value
  # A new expert parameter cannot be silently treated as always active.
  bank = model.get_submodule("model.layers.1.mlp.experts")
  bank.register_parameter("extra", torch.nn.Parameter(torch.empty(4, device="meta")))
  with pytest.raises(ValueError, match="expert layout"):
    check_inventory(model, item)


def test_failed_inventory_keeps_batch_row_without_publishing_report(tmp_path, monkeypatch):
  import generative_cohort as cohort

  raw = json.dumps(
    {
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 32,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "intermediate_size": 64,
      "num_hidden_layers": 2,
      "vocab_size": 128,
    }
  ).encode()
  pin = {
    "repo": "sample/model",
    "family": "qwen2",
    "architecture": "Qwen2ForCausalLM",
    "revision": "a" * 40,
    "sha256": hashlib.sha256(raw).hexdigest(),
  }
  directory = tmp_path / "models--sample--model" / "snapshots" / pin["revision"]
  directory.mkdir(parents=True)
  (directory / "config.json").write_bytes(raw)
  item = {"id": "text", "resolved_class": pin["architecture"], "parameters": {"unique": 1}}
  monkeypatch.setattr(
    cohort, "replay", lambda *args: (json.dumps({"components": [item]}).encode(), [])
  )
  reports = tmp_path / "reports"
  rows = batch([pin, dict(pin, repo="sample/absent")], tmp_path, tmp_path / "unused", reports)
  assert [r["status"] for r in rows] == ["failed", "missing"]
  assert rows[0]["stage"] == "full_inventory" and "unique" in rows[0]["error"]
  assert not list(reports.iterdir())


def test_mutations_retain_false_alarms_and_inapplicable_fields():
  from evidence_mutations import measure

  dims = {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}
  doc = {
    "components": [{"id": "text", "architecture": dims.copy()}],
    "evidence": {"/components/0/architecture": {"state": "known", "sources": [{}]}},
  }
  fields = measure(dims, doc, 0)
  assert fields["num_attention_heads"] == {
    "unchanged": "match",
    "absent": "unknown",
    "changed": "mismatch",
    "swapped": "mismatch",
    "equal_size": "mismatch",
  }
  assert fields["hidden_size"] == {"unchanged": "undeclared"}
  doc["components"][0]["architecture"]["head_dim"] = 12
  measured = measure(dims, doc, 0)
  assert measured["head_dim"] == {"unchanged": "mismatch"}
  assert measured["num_attention_heads"]["equal_size"] == "inapplicable"
  dims["num_key_value_heads"] = 4
  assert measure(dims, doc, 0)["num_attention_heads"]["swapped"] == "inapplicable"


def test_semantic_changes_preserve_nested_inputs_and_detect_conflicts():
  from copy import deepcopy

  from evidence_mutations import measure

  text = {
    "model_type": "deepseek_v2",
    "rope_parameters": {"rope_theta": 10000},
    "hidden_act": "silu",
    "layer_types": ["full_attention", "sliding_attention"],
    "moe_intermediate_size": 24,
    "n_shared_experts": 2,
  }
  config = {"thinker_config": {"text_config": text}}
  doc = {
    "components": [
      {
        "id": "text",
        "layers": [
          {"stack": "layers", "index": i, "type": k} for i, k in enumerate(text["layer_types"])
        ],
        "architecture": {
          "rope_theta": 10000,
          "rope_scaling": {"rope_theta": 10000},
          "activation": "silu",
          "moe_intermediate_size": 24,
          "num_shared_experts": 2,
          "shared_intermediate_size": 48,
        },
      }
    ],
    "evidence": {"/components/0": {"state": "known", "sources": [{}]}},
  }
  original = deepcopy((config, doc))
  fields = measure(config, doc, 0)
  assert (config, doc) == original
  baseline = {"unchanged": "match", "changed": "mismatch", "absent": "unknown"}
  for key in (
    "activation",
    "moe_intermediate_size",
    "num_shared_experts",
    "shared_intermediate_size",
  ):
    assert fields[key] == baseline
  assert fields["rope_theta"] == {**baseline, "conflicting": "conflict"}
  assert fields["layer_types"] == {**baseline, "reordered": "mismatch"}
  assert fields["norm_eps"] == {"unchanged": "undeclared"}
  text["rope_theta"] = 20000
  assert measure(config, doc, 0)["rope_theta"] == {"unchanged": "conflict"}


def add_synthetic_coverage(report, components):
  from evidence_mutations import FIELDS, SEMANTIC_FIELDS

  from llm_dag_tracer.verify import _INACTIVE_ATTENTION_FIELDS, _INACTIVE_EXPERT_FIELDS

  dense = 26 if components == 44 else 38
  recurrent = {"mamba": 1, "rwkv": 1} if components == 44 else {"mamba": 4, "falcon_mamba": 1}
  schedules = 33 if components == 44 else 45
  selectors = {"qwen3/layer_types": schedules}
  gaps = {f"qwen3/{f}": {"zero_inventory": dense} for f in _INACTIVE_EXPERT_FIELDS}
  if components == 44:
    for family in ("zamba", "bert", "distilbert", "electra", "roberta", "xlm-roberta"):
      gaps.update({f"{family}/{f}": {"zero_inventory": 1} for f in _INACTIVE_EXPERT_FIELDS})
    gaps["qwen4_moe/intermediate_size"] = {"missing_declaration": 1}
    encoders = ("bert", "bloom", "distilbert", "electra", "roberta", "xlm-roberta")
    selectors.update({f"{f}/layer_types": 1 for f in encoders})
    for f in (*encoders, "gpt2", "gpt_neo", "opt", "bart", "t5"):
      gaps[f"{f}/rope_theta"] = {"missing_declaration": {"bart": 2, "t5": 2, "opt": 3}.get(f, 1)}
  else:
    gaps["granitemoehybrid/moe_intermediate_size"] = {"zero_inventory": 1}
    gaps["granitemoehybrid/rope_theta"] = {"uncompared_declaration": 2}
    for field in ("moe_intermediate_size", "num_shared_experts", "shared_intermediate_size"):
      gaps[f"nemotron_h/{field}"] = {"zero_inventory": 1}
    gaps["nemotron_h/rope_theta"] = {"missing_declaration": 1}
  for family, count in recurrent.items():
    for field in _INACTIVE_EXPERT_FIELDS:
      gaps[f"{family}/{field}"] = {"zero_inventory": count}
    for field in _INACTIVE_ATTENTION_FIELDS:
      gaps[f"{family}/{field}"] = {"missing_declaration": count}
  inactive = {k: sum(v.values()) for k, v in gaps.items()}
  families = ("bloom", "gpt_neo", "gptj", "falcon") if components == 44 else ("falcon",)
  derived = {f"{family}/intermediate_size": 1 for family in families}
  derived["falcon/activation"] = 1
  if components == 44:
    derived.update({f"{family}/activation": 1 for family in ("bloom", "rwkv", "lfm2_moe")})
    derived.update({"bart/norm_eps": 2, "opt/norm_eps": 3, "distilbert/norm_eps": 1})
    derived.update({"gptj/rope_theta": 1, "synthetic/hidden_size": 18})
  else:
    derived.update({"lfm2/activation": 3, "olmo/norm_eps": 1})
  gaps.update({key: {"derived": count} for key, count in derived.items()})
  gaps.update({k: {"graph": count} for k, count in selectors.items()})
  for tally, fields in (("counts", FIELDS), ("semantic_counts", SEMANTIC_FIELDS)):
    counts = report[tally]
    n = (
      components * len(fields)
      - counts["unchanged.match"]
      - counts.get("unchanged.not_applicable", 0)
    )
    counts["unchanged.undeclared"] = n
    n -= sum(sum(v.values()) for k, v in gaps.items() if k.split("/")[1] in fields)
    for field in fields:
      if n:
        gaps.setdefault(f"synthetic/{field}", {})["missing_declaration"] = min(components, n)
        n -= min(components, n)
  n = 17 if components == 44 else 18
  key = "synthetic/activation"
  gaps[key]["missing_declaration"] -= n
  gaps[key]["derived"] = n
  report["framework_checks"] = {
    **{
      group: {
        "unchanged.not_applicable": count,
        "changed.mismatch": count,
        "absent.unknown": count,
      }
      for group, count in inactive.items()
    },
    key: {"unchanged.match": n, "changed.mismatch": n, "absent.unknown": n},
    **{
      group: {"unchanged.match": count, "changed.mismatch": count, "absent.unknown": count}
      for group, count in (derived | selectors).items()
    },
  }
  report["by_family_field"] = {
    key: {"unchanged.undeclared": sum(v.values())} for key, v in gaps.items()
  }
  report["coverage"] = {
    "components": components,
    "positions": 17 * components,
    "gap_counts": {
      "missing_declaration": sum(v.get("missing_declaration", 0) for v in gaps.values()),
      "zero_inventory": sum(v.get("zero_inventory", 0) for v in gaps.values()),
      **({"uncompared_declaration": 2} if components == 54 else {}),
      "derived": n + sum(derived.values()),
      "graph": sum(selectors.values()),
    },
    "gaps_by_family_field": gaps,
  }


def test_mutation_gate_rejects_lost_coverage():
  from copy import deepcopy

  from evidence_mutations import passed

  counts = {
    "unchanged.match": 298,
    "changed.mismatch": 298,
    "absent.unknown": 298,
    "swapped.mismatch": 32,
    "equal_size.mismatch": 84,
  }
  semantic = {
    "unchanged.match": 165,
    "changed.mismatch": 165,
    "absent.unknown": 165,
    "conflicting.conflict": 23,
    "reordered.mismatch": 5,
  }
  report = {
    "counts": counts,
    "semantic_counts": semantic,
    "issues": [],
    "unavailable": ["NX-AI/xLSTM-7b", "meta-llama/Llama-3.1-8B-Instruct"],
  }
  add_synthetic_coverage(report, 44)
  required = (
    "qwen4_moe/moe_intermediate_size",
    "qwen4_moe/shared_intermediate_size",
    "rwkv/max_position_embeddings",
  )
  for key in required:
    report["by_family_field"][key] = {
      "unchanged.match": 1,
      "changed.mismatch": 1,
      "absent.unknown": 1,
    }
  assert passed(report)
  for key in (
    "bloom/intermediate_size",
    "qwen4_moe/intermediate_size",
    "rwkv/activation",
    "bart/norm_eps",
    "bloom/layer_types",
    "distilbert/num_experts",
    "gptj/rope_theta",
    "t5/rope_theta",
  ):
    # Preserve all aggregate counts while displacing a reviewed family.
    displaced = deepcopy(report)
    for table in (
      displaced["framework_checks"],
      displaced["by_family_field"],
      displaced["coverage"]["gaps_by_family_field"],
    ):
      table["other/" + key.partition("/")[2]] = table.pop(key)
    assert not passed(displaced)
  assert not passed(
    {
      **report,
      "framework_checks": {
        k: v for k, v in report["framework_checks"].items() if "unchanged.not_applicable" not in v
      },
    }
  )
  schedules = report["framework_checks"].pop("qwen3/layer_types")
  assert not passed(report)
  report["framework_checks"]["qwen3/layer_types"] = schedules
  for case in schedules:
    schedules[case] -= 1
    assert not passed(report)
    schedules[case] += 1
  checks = report["framework_checks"]["synthetic/activation"]
  assert not passed({**report, "framework_checks": {"other/hidden_size": checks}})
  for case in checks:
    checks[case] -= 1
    assert not passed(report)
    checks[case] += 1
  for key in required:
    report["by_family_field"][key]["absent.unknown"] = 0
    assert not passed(report)
    report["by_family_field"][key]["absent.unknown"] = 1
  assert not passed({**report, "coverage": {}})
  assert not passed({**report, "issues": [["unexpected"]]})
  assert not passed({**report, "unavailable": ["LiquidAI/LFM2-8B-A1B"]})
  for key, limit in counts.items():
    assert not passed({**report, "counts": {**counts, key: limit - 1}})
  for key, limit in semantic.items():
    assert not passed({**report, "semantic_counts": {**semantic, key: limit - 1}})


def test_expansion_gate_rejects_lost_measurements_and_displaced_pins():
  from copy import deepcopy

  from evidence_mutations import passed

  report = {
    "counts": {
      "unchanged.match": 379,
      "changed.mismatch": 379,
      "absent.unknown": 379,
      "swapped.mismatch": 78,
      "equal_size.mismatch": 98,
      "unchanged.not_applicable": 4,
      "unexpected.mismatch": 4,
      "missing_router.unknown": 4,
    },
    "semantic_counts": {
      "unchanged.match": 219,
      "changed.mismatch": 219,
      "absent.unknown": 219,
      "conflicting.conflict": 44,
      "reordered.mismatch": 8,
    },
    "issues": [],
    "unavailable": ["microsoft/Phi-3.5-MoE-instruct", "apple/OpenELM-270M"],
  }
  add_synthetic_coverage(report, 54)
  shared = {"unchanged.match": 2, "changed.mismatch": 2, "absent.unknown": 2}
  report["by_family_field"]["granitemoehybrid/shared_intermediate_size"] = shared
  assert passed(report, expansion=True)
  # One dense and one routed Nemotron-H can contribute to the same field.
  mixed = deepcopy(report)
  source = "synthetic/activation"
  target = "nemotron_h/num_shared_experts"
  for table, key in (
    (mixed["coverage"]["gaps_by_family_field"], "derived"),
    (mixed["by_family_field"], "unchanged.undeclared"),
    *((mixed["framework_checks"], case) for case in shared),
  ):
    table[source][key] -= 1
    table[target][key] = table[target].get(key, 0) + 1
  assert passed(mixed, expansion=True)
  mixed["framework_checks"][target]["unchanged.match"] = 0
  assert not passed(mixed, expansion=True)
  for key in (
    "lfm2/activation",
    "granitemoehybrid/moe_intermediate_size",
    "granitemoehybrid/rope_theta",
    "nemotron_h/shared_intermediate_size",
    "nemotron_h/rope_theta",
  ):
    displaced = deepcopy(report)
    for table in (
      displaced["framework_checks"],
      displaced["by_family_field"],
      displaced["coverage"]["gaps_by_family_field"],
    ):
      table["other/" + key.partition("/")[2]] = table.pop(key)
    assert not passed(displaced, expansion=True)
  for key in ("falcon_mamba/head_dim", "mamba/rope_theta", "mamba/num_experts"):
    checks = report["framework_checks"][key]
    for case in checks:
      checks[case] -= 1
      assert not passed(report, expansion=True)
      checks[case] += 1
  assert not passed({**report, "framework_checks": {}}, expansion=True)
  shared["changed.mismatch"] = 1
  assert not passed(report, expansion=True)
  shared["changed.mismatch"] = 2
  assert not passed({**report, "issues": [["unexpected"]]}, expansion=True)
  assert not passed({**report, "unavailable": ["bigcode/starcoder2-3b"]}, expansion=True)
  for group in ("counts", "semantic_counts"):
    for key, limit in report[group].items():
      lower = {**report[group], key: limit - 1}
      assert not passed({**report, group: lower}, expansion=True)


def test_expansion_scoring_binds_snapshot_and_requires_text_only(tmp_path, monkeypatch):
  import evidence_mutations as mutations

  raw = b'{"model_type":"starcoder2","norm_epsilon":0.00001}'
  digest = hashlib.sha256(raw).hexdigest()
  rev = "a" * 40
  pin = {"repo": "test/model", "revision": rev, "sha256": digest}
  monkeypatch.setattr(mutations, "load_pins", lambda *, expansion: [pin] if expansion else [])
  monkeypatch.setattr(mutations, "HF_HUB_CACHE", tmp_path)
  root = tmp_path / "models--test--model" / "snapshots" / rev
  root.mkdir(parents=True)
  (root / "config.json").write_bytes(raw)
  assert mutations.score(None, tmp_path)["unavailable"] == [pin["repo"]]
  normalized = json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")).encode()
  doc = {
    "identity": {
      "model_id": pin["repo"],
      "source_revision": rev,
      "config_origin": "declared",
      "config_sha256": hashlib.sha256(normalized).hexdigest(),
    },
    "components": [{"id": "text", "architecture": {"norm_eps": 1e-5}}],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }
  path = tmp_path / "test--model.json"
  path.write_text(json.dumps(doc))
  report = mutations.score(None, tmp_path)
  assert not report["issues"] and not report["unavailable"]
  assert report["semantic_counts"]["changed.mismatch"] == 1
  assert report["coverage"]["components"] == 1
  assert report["coverage"]["positions"] == 17
  assert report["coverage"]["gap_counts"] == {"missing_declaration": 16}
  assert report["coverage"]["gaps_by_family_field"]["starcoder2/num_experts"] == {
    "missing_declaration": 1
  }
  assert report["coverage"]["uncompared_keys"] == {}
  doc["components"] *= 2
  path.write_text(json.dumps(doc))
  with pytest.raises(ValueError, match="text"):
    mutations.score(None, tmp_path)
  doc["components"].pop()
  doc["identity"]["source_revision"] = "f" * 40
  path.write_text(json.dumps(doc))
  with pytest.raises(ValueError, match="revision"):
    mutations.score(None, tmp_path)


def test_granite_shared_inventory_without_routing():
  import torch
  from generative_cohort import check_inventory
  from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

  with torch.device("meta"):
    model = GraniteMoeHybridForCausalLM(
      GraniteMoeHybridConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        shared_intermediate_size=80,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["full_attention"] * 2,
        num_local_experts=0,
        num_experts_per_tok=0,
        mamba_n_heads=4,
        position_embedding_type="nope",
        tie_word_embeddings=True,
      )
    )
    model.tie_weights()
  total = sum(p.numel() for p in model.parameters())
  arch = {"intermediate_size": 80, "shared_intermediate_size": 80, "num_shared_experts": 1}
  item = {
    "resolved_class": "GraniteMoeHybridForCausalLM",
    "architecture": arch,
    "parameters": {
      "unique": total,
      "active_incl_embedding": total,
      "active_excl_embedding": total - 64 * 32,
      "tie_word_embeddings": True,
      "buffers": rotary_buffers(0),
      "breakdown": {
        "embedding": 64 * 32,
        "output_head": 0,
        "norm": 5 * 32,
        "attention_or_ssm": 2 * 32 * 96,
        "dense_ffn": 0,
        "other": 0,
        "moe_routed": 0,
        "moe_shared": 2 * 3 * 32 * 80,
        "router": 0,
      },
    },
  }
  check_inventory(model, item)
  for key, value in (
    ("shared_intermediate_size", 48),
    ("num_shared_experts", 2),
    ("moe_intermediate_size", 48),
    ("intermediate_size", 48),
  ):
    with pytest.raises(ValueError, match=key):
      check_inventory(model, {**item, "architecture": {**arch, key: value}})
  output = model.get_submodule("model.layers.1.shared_mlp.output_linear")
  output.weight = torch.nn.Parameter(output.get_parameter("weight").T)
  with pytest.raises(ValueError, match="layers.1.shared_mlp"):
    check_inventory(model, item)


def test_inventory_rejects_adjustment_inputs_and_phantom_experts():
  import torch
  from generative_cohort import check_inventory
  from transformers import Lfm2Config, Lfm2ForCausalLM

  with torch.device("meta"):
    model = Lfm2ForCausalLM(
      Lfm2Config(
        hidden_size=32,
        num_hidden_layers=3,
        vocab_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=50,
        layer_types=["conv", "full_attention", "conv"],
        block_ffn_dim_multiplier=0.5,
        block_multiple_of=8,
      )
    )
    model.tie_weights()
  total = sum(p.numel() for p in model.parameters())
  arch = {"intermediate_size": 16}
  item = {
    "resolved_class": "Lfm2ForCausalLM",
    "architecture": arch,
    "parameters": {
      "unique": total,
      "active_incl_embedding": total,
      "active_excl_embedding": total - 64 * 32,
      "tie_word_embeddings": True,
      "buffers": rotary_buffers(8),
      "breakdown": {
        "embedding": 64 * 32,
        "output_head": 0,
        "norm": 7 * 32 + 2 * 8,
        "attention_or_ssm": 32 * 96 + 2 * 32 * (3 + 4 * 32),
        "dense_ffn": 3 * 3 * 32 * 16,
        "other": 0,
        "moe_routed": 0,
        "moe_shared": 0,
        "router": 0,
      },
    },
  }
  check_inventory(model, item)
  check_inventory_mutations(model, item, "dense_ffn")
  for key, value in (
    ("intermediate_size", 50),
    ("intermediate_size", None),
    ("num_experts", 8),
    ("num_experts_per_tok", 2),
  ):
    with pytest.raises(ValueError, match=key):
      check_inventory(model, {**item, "architecture": {**arch, key: value}})
  # Swap the axes of just the final projection. All parameter totals stay identical.
  ffn = model.get_submodule("model.layers.2.feed_forward.w2")
  ffn.weight = torch.nn.Parameter(ffn.get_parameter("weight").T)
  with pytest.raises(ValueError, match="layers.2.feed_forward"):
    check_inventory(model, item)


@pytest.mark.parametrize(
  "raw",
  [
    {"model_type": "nemotron_h", "hybrid_override_pattern": "M-*"},
    {"model_type": "granitemoehybrid", "num_local_experts": 0, "num_experts_per_tok": 0},
  ],
)
def test_mutations_require_proof_for_inactive_routing(raw):
  from evidence_mutations import measure

  doc = {
    "components": [
      {
        "id": "text",
        "architecture": {},
        "parameters": {"breakdown": {"router": 0, "moe_routed": 0}},
      }
    ],
    "evidence": {"/components/0": {"state": "known", "sources": [{}]}},
  }
  result = measure(raw, doc, 0)
  for field in ("num_experts", "num_experts_per_tok"):
    assert result[field] == {
      "unchanged": "not_applicable",
      "unexpected": "mismatch",
      "missing_router": "unknown",
    }


@pytest.mark.parametrize("family", ["bloom", "mamba", "falcon_mamba"])
def test_unknown_context_needs_explicit_evidence(family):
  from evidence_mutations import measure

  field = "max_position_embeddings"
  path = f"/components/0/architecture/{field}"
  raw = {"model_type": family, "seq_length": 7}
  unknown = {"state": "unknown", "reason": "unavailable_metadata"}
  claimed = {"state": "known", "sources": [{"kind": "framework_default"}]}

  def check(arch, evidence, config=raw):
    doc = {
      "components": [{"id": "text", "model_type": family, "architecture": arch}],
      "evidence": evidence,
    }
    return measure(config, doc, 0)[field]["unchanged"]

  assert check({field: None}, {path: unknown}) == "undeclared"
  for arch, evidence in (
    ({}, {path: unknown}),
    ({field: None}, {}),
    ({field: None}, {path: claimed}),
    ({field: 2048}, {path: claimed}),
    ({field: 2048}, {path: unknown}),
  ):
    assert check(arch, evidence) == "unverified_observation"
  declared = {"state": "known", "sources": [{"kind": "config"}]}
  assert check({field: 19}, {path: declared}, {**raw, field: 19}) == "match"


def test_gap_sources_include_each_schedule_position():
  from evidence_mutations import gap_reason

  item = {
    "layers": [{"type": "full_attention"}, {"type": "full_attention"}],
    "architecture": {"num_key_value_heads": 4, "num_shared_experts": 0},
  }
  doc = {"components": [item], "evidence": {}}
  evidence = doc["evidence"]

  def known(kind):
    return {"state": "known", "sources": [{"kind": kind}]}

  evidence["/components/0/layers"] = known("graph")
  assert gap_reason(doc, 0, "layer_types") == "graph"
  for i in range(2):
    evidence[f"/components/0/layers/{i}/type"] = known("effective_config")
  assert gap_reason(doc, 0, "layer_types") == "effective_config"
  evidence["/components/0/layers/1/type"] = {"state": "unknown"}
  assert gap_reason(doc, 0, "layer_types") == "unverified_observation"
  pointer = "/components/0/architecture/num_key_value_heads"
  for kind in ("config", "derived", "framework_default", "effective_config"):
    evidence[pointer] = known(kind)
    assert gap_reason(doc, 0, "num_key_value_heads") == kind
  evidence[pointer]["sources"].append({"kind": "framework_default"})
  assert gap_reason(doc, 0, "num_key_value_heads") == "mixed_sources"
  evidence["/components/0/architecture/num_shared_experts"] = known("derived")
  assert gap_reason(doc, 0, "num_shared_experts") == "derived"


def test_inventory_does_not_exclude_an_undeclared_expert():
  from evidence_mutations import gap_reason

  counts = {"router": 0, "moe_routed": 0, "moe_shared": 2013265920}
  doc = {
    "components": [{"parameters": {"breakdown": counts}, "architecture": {}}],
    "evidence": {
      "/components/0/parameters": {"state": "known", "sources": [{"kind": "framework_model"}]}
    },
  }
  for field in ("num_experts", "num_experts_per_tok", "moe_intermediate_size"):
    assert gap_reason(doc, 0, field) == "zero_inventory"
  for field in ("num_shared_experts", "shared_intermediate_size"):
    assert gap_reason(doc, 0, field) == "nonzero_inventory"
  counts["router"] = False
  assert gap_reason(doc, 0, "num_experts") == "missing_declaration"
  del counts["moe_routed"]
  assert gap_reason(doc, 0, "moe_intermediate_size") == "missing_declaration"
  doc["evidence"]["/components/0/parameters/breakdown/moe_shared"] = {"state": "unknown"}
  assert gap_reason(doc, 0, "shared_intermediate_size") == "missing_declaration"


def test_gap_reconciliation_rejects_displaced_counts():
  from evidence_mutations import coverage_matches

  report = {
    "counts": {"unchanged.match": 8, "unchanged.undeclared": 1},
    "semantic_counts": {"unchanged.match": 7, "unchanged.undeclared": 1},
    "by_family_field": {
      "a/num_experts": {"unchanged.undeclared": 1},
      "a/layer_types": {"unchanged.undeclared": 1},
    },
    "coverage": {
      "components": 1,
      "positions": 17,
      "gap_counts": {"graph": 1, "zero_inventory": 1},
      "gaps_by_family_field": {
        "a/num_experts": {"zero_inventory": 1},
        "a/layer_types": {"graph": 1},
      },
    },
  }
  assert coverage_matches(report)
  report["coverage"]["positions"] = 16
  assert not coverage_matches(report)
  report["coverage"]["positions"] = 17
  report["coverage"]["gap_counts"]["zero_inventory"] = 2
  assert not coverage_matches(report)
  report["coverage"]["gap_counts"]["zero_inventory"] = 1
  gaps = report["coverage"]["gaps_by_family_field"]
  gaps["b/num_experts"] = gaps.pop("a/num_experts")
  assert not coverage_matches(report)


def test_inapplicability_needs_independent_counts(tmp_path, monkeypatch):
  import evidence_mutations as mutations
  import transformers

  raw = {
    "model_type": "granitemoehybrid",
    "num_local_experts": 0,
    "num_experts_per_tok": 0,
    "num_hidden_layers": 1,
    "hidden_size": 64,
    "mamba_n_heads": 4,
    "shared_intermediate_size": 24,
  }
  monkeypatch.setattr(mutations, "SOURCES", ["micro"])
  monkeypatch.setattr(mutations, "load_pins", lambda **kwargs: [])
  monkeypatch.setattr(mutations, "public_config", lambda name: raw)
  counts = {"router": 0, "moe_routed": 0, "moe_shared": 3 * 64 * 24, "dense_ffn": 0}
  source = {"kind": "framework_model"}
  doc = {
    "components": [
      {
        "id": "text",
        "model_type": "granitemoehybrid",
        "architecture": {
          "hidden_size": 64,
          "num_hidden_layers": 1,
          "intermediate_size": 24,
          "shared_intermediate_size": 24,
        },
        "parameters": {"breakdown": counts},
      }
    ],
    "provenance": {"transformers_version": transformers.__version__},
    "evidence": {
      "/components/0/parameters": {"state": "known", "sources": [source]},
      "/components/0/architecture": {"state": "known", "sources": [{"kind": "config"}]},
    },
  }

  def score():
    (tmp_path / "micro.json").write_text(json.dumps(doc))
    return mutations.score(tmp_path, tmp_path)

  baseline = score()
  assert not baseline["issues"] and baseline["counts"]["unchanged.not_applicable"] == 2
  assert (
    baseline["framework_checks"]["granitemoehybrid/moe_intermediate_size"][
      "unchanged.not_applicable"
    ]
    == 1
  )
  source["kind"] = "config"
  assert len(score()["issues"]) == 2
  source["kind"] = "framework_model"
  counts["router"] = False
  assert {issue[2] for issue in score()["issues"]} == {
    "num_experts",
    "num_experts_per_tok",
    "moe_intermediate_size",
  }


def test_uncompared_keys_preserve_zero_and_component_scope(tmp_path, monkeypatch):
  import evidence_mutations as mutations

  raw = {
    "model_type": "qwen3_moe",
    "text_config": {
      "model_type": "qwen3_moe",
      "num_shared_experts": 1,
      "shared_expert_intermediate_size": 0,
    },
    "vision_config": {"num_shared_experts": 2},
  }
  monkeypatch.setattr(mutations, "SOURCES", ["local"])
  monkeypatch.setattr(mutations, "load_pins", lambda **kwargs: [])
  monkeypatch.setattr(mutations, "public_config", lambda name: raw)
  doc = {"components": [{"id": "text", "architecture": {}}], "evidence": {}}
  (tmp_path / "local.json").write_text(json.dumps(doc))
  coverage = mutations.score(tmp_path, tmp_path)["coverage"]
  assert coverage["uncompared_keys"] == {
    "qwen3_moe/num_shared_experts": {"/text_config/num_shared_experts": 1},
    "qwen3_moe/shared_intermediate_size": {"/text_config/shared_expert_intermediate_size": 1},
  }
  assert coverage["gap_counts"]["uncompared_declaration"] == 2


@pytest.mark.parametrize(
  "family,folded", [("qwen2", True), ("qwen3_moe", True), ("lfm2", True), ("lfm2", False)]
)
def test_full_layer_structure_and_late_mutations(family, folded):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  options = {}
  if family == "qwen3_moe":
    options = {
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "moe_intermediate_size": 16,
      "mlp_only_layers": [0, 2],
    }
  if family == "lfm2":
    options = {"layer_types": ["conv", "full_attention"] * 2, "block_multiple_of": 8}
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  graph = trace_model(cfg, seq_len=4, enrich=False, fold_layers=folded)
  result = verify.layer_structure(model, graph)
  assert result["layers"] == 4
  assert result["signatures"] == (1 if family == "qwen2" else 2)
  assert result["representatives"] == (result["signatures"] if folded else 4)
  total = sum(p.numel() for p in model.parameters())

  projection = model.get_submodule("model.layers.3.self_attn.k_proj")
  original = projection.weight
  projection.weight = torch.nn.Parameter(original.T)
  assert sum(p.numel() for p in model.parameters()) == total
  with pytest.raises(ValueError, match=r"model\.layers\.3"):
    verify.layer_structure(model, graph)
  projection.weight = original
  if family != "qwen2":
    blocks = model.model.layers
    blocks[2], blocks[3] = blocks[3], blocks[2]
    with pytest.raises(ValueError, match=r"model\.layers\.2"):
      verify.layer_structure(model, graph)
    blocks[2], blocks[3] = blocks[3], blocks[2]
  if folded and family != "qwen2":
    a, b = graph.layer_folding.mappings
    first, second = a.original_layer_indices, b.original_layer_indices
    first[-1], second[-1] = second[-1], first[-1]
    with pytest.raises(ValueError, match=r"model\.layers\.2"):
      verify.layer_structure(model, graph)
    first[-1], second[-1] = second[-1], first[-1]

  model.extra_stack = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])
  with pytest.raises(ValueError, match="one full"):
    verify.layer_structure(model, graph)
  del model.extra_stack
  graph.layer_folding.mappings[-1].repeat_count += 1
  with pytest.raises(ValueError, match="mapping"):
    verify.layer_structure(model, graph)


def check_rotary_signs(model, graph, pairs):
  import torch

  from llm_dag_tracer import verify

  signs = [
    n
    for n in graph.nodes
    if n.op == "aten.neg.default" and n.namespace.endswith(("/self_attn", "/self_attention"))
  ]
  assert len(signs) == 2 * pairs
  if pairs:
    stack = model.transformer if model.config.model_type == "falcon" else model.model
    table = stack.rotary_emb
    names = (
      ("sliding_attention_inv_freq", "full_attention_inv_freq")
      if model.config.model_type == "olmo3"
      else ("inv_freq",)
    )
    for name in names:
      saved = getattr(table, name)
      for wrong in (None, torch.zeros(saved.shape)):
        setattr(table, name, wrong)
        with pytest.raises(ValueError, match="rotary"):
          verify.attention_geometry(model, graph)
      setattr(table, name, saved)
  for op in signs:
    op.op = "aten.abs.default"
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    op.op = "aten.neg.default"
    edge = next(e for e in graph.edges if e.dst_node == op.id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    graph.edges.append(edge)


def check_shared_scale(model, graph, owners, first=0):
  from llm_dag_tracer import verify

  # A folded graph can repeat the same incorrect constant for several layers.
  (scale,) = {owner.scaling for owner in owners}
  nodes = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  assert nodes and all(n.attrs["scale"] == str(scale) for n in nodes)
  root = owners[0].head_dim ** -0.5
  wrong = root if root != scale else 2 * scale
  for owner in owners:
    owner.scaling = wrong
  for node in nodes:
    node.attrs["scale"] = str(wrong)
  with pytest.raises(ValueError, match=f"layer {first}: wrong SDPA scale"):
    verify.attention_geometry(model, graph)
  for owner in owners:
    owner.scaling = scale
  for node in nodes:
    node.attrs["scale"] = str(scale)
  assert verify.attention_geometry(model, graph) is not None


@pytest.mark.parametrize(
  "family,options",
  [
    ("olmo2", {"head_dim": 12}),
    ("olmo3", {"layer_types": ["full_attention", "sliding_attention"], "sliding_window": 4}),
    ("olmoe", {"num_experts": 4, "num_experts_per_tok": 2}),
    ("dots1", {"first_k_dense_replace": 2}),
    (
      "qwen2_moe",
      {
        "qkv_bias": False,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
      },
    ),
    ("smollm3", {"no_rope_layers": [1, 0]}),
    ("phi", {"qk_layernorm": True}),
    ("starcoder2", {"use_bias": True}),
    ("mistral", {"attention_bias": True}),
    ("granite", {"attention_bias": True, "attention_multiplier": 0.125}),
  ],
)
def test_separate_projection_ownership(family, options):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    vocab_size=64,
    num_hidden_layers=2,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  assert verify.attention_geometry(model, graph) == "gqa"
  check_shared_scale(model, graph, [layer.self_attn for layer in model.model.layers])
  check_rotary_signs(
    model, graph, 1 if family == "smollm3" else graph.layer_folding.traced_num_layers
  )
  last = model.model.layers[-1].self_attn
  last.num_key_value_groups = 1
  with pytest.raises(ValueError, match="layer 1.*grouping"):
    verify.attention_geometry(model, graph)
  last.num_key_value_groups = 2
  sdpa = next(n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default")
  scale = sdpa.attrs.pop("scale")
  with pytest.raises(ValueError, match="SDPA scale"):
    verify.attention_geometry(model, graph)
  sdpa.attrs["scale"] = "-1.0"
  with pytest.raises(ValueError, match="SDPA scale"):
    verify.attention_geometry(model, graph)
  sdpa.attrs["scale"] = scale
  original_scale = last.scaling
  last.scaling *= 2
  with pytest.raises(ValueError, match="SDPA scale"):
    verify.attention_geometry(model, graph)
  last.scaling = original_scale
  assert verify.attention_geometry(model, graph) == "gqa"
  if family == "olmo3":
    scales = [
      n
      for n in graph.nodes
      if n.namespace == "model/rotary_emb" and n.op == "aten.mul.Tensor" and "arg_1" in n.attrs
    ]
    assert len(scales) == 4
    for node in scales:
      saved = node.attrs["arg_1"]
      node.attrs["arg_1"] = "3.0"
      with pytest.raises(ValueError, match="rotary"):
        verify.attention_geometry(model, graph)
      node.attrs["arg_1"] = saved
    buffers = [
      t
      for n in graph.nodes
      for t in n.inputs
      if t.name.endswith("_inv_freq") and t.weight_id is not None
    ]
    assert len(buffers) == 2
    a, b = buffers
    a.name, b.name = b.name, a.name
    a.weight_id, b.weight_id = b.weight_id, a.weight_id
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    a.name, b.name = b.name, a.name
    a.weight_id, b.weight_id = b.weight_id, a.weight_id
    last.attention_type = "full_attention"
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    last.attention_type = "sliding_attention"
  if family == "smollm3":
    from llm_dag_tracer.semantics import check_paths

    assert check_paths(graph)["qkv_rope"] == "unsupported"
    assert check_paths(graph, rotary_by_layer={0: True, 1: True})["qkv_rope"] == "mismatch"
    assert check_paths(graph, rotary_by_layer={0: False, 1: False})["qkv_rope"] == "mismatch"
    last.use_rope = 1
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    last.use_rope = 0
    indices = graph.layer_folding.mappings[-1].original_layer_indices
    indices[0] = -1
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    indices[0] = 1
  if hasattr(last, "q_norm"):
    original = last.q_norm.weight
    wrong = 32 if family == "dots1" else last.head_dim
    last.q_norm.weight = torch.nn.Parameter(torch.empty(wrong, device="meta"))
    with pytest.raises(ValueError, match="layer 1.*q_norm"):
      verify.attention_geometry(model, graph)
    last.q_norm.weight = original
    norm = next(w.id for w in graph.weights if w.fqn.endswith("self_attn.q_norm.weight"))
    norm_op = next(n for n in graph.nodes if any(t.weight_id == norm for t in n.inputs))
    data = next(t for t in norm_op.inputs if t.weight_id != norm)
    axes = data.shape
    data.shape = [1, 1, 32] if family == "dots1" else [1, 1, 4, last.head_dim]
    with pytest.raises(ValueError, match="q_norm"):
      verify.attention_geometry(model, graph)
    data.shape = axes
  out = last.dense if family == "phi" else last.o_proj
  suffix = "dense" if family == "phi" else "o_proj"
  ids = {w.id for w in graph.weights if w.fqn.endswith(f"self_attn.{suffix}.weight")}
  op = next(n for n in graph.nodes if any(t.weight_id in ids for t in n.inputs))
  if out.bias is not None:
    op.inputs.pop()
  else:
    op.inputs.append(op.inputs[-1])
  with pytest.raises(ValueError, match="output projection"):
    verify.attention_geometry(model, graph)


def check_normalization_edits(model, graph):
  from llm_dag_tracer import verify

  result = verify.normalization_paths(model, graph)
  assert result is not None
  calls = 0
  for node in graph.nodes:
    if node.op == "aten.layer_norm.default":
      key = "arg_4"
    elif (
      node.op == "aten.add.Tensor"
      and "norm" in node.namespace
      and node.attrs.get("arg_1") not in (None, "1.0")
    ):
      key = "arg_1"
    else:
      continue
    calls += 1
    saved = node.attrs.pop(key)
    for attrs in ({}, {key: "0.25"}):
      node.attrs.update(attrs)
      with pytest.raises(ValueError, match=node.namespace.split("/")[-1]):
        verify.normalization_paths(model, graph)
    node.attrs[key] = saved
  assert result["modules"] >= result["calls"] == calls > 0
  for node in graph.nodes:
    if "norm" not in node.namespace or node.op not in (
      "aten.mul.Tensor",
      "aten.to.dtype",
      "aten.silu.default",
      "aten.type_as.default",
      "aten.view.default",
      "aten.add.Tensor",
    ):
      continue
    old = node.op
    node.op = "aten.abs.default"
    with pytest.raises(ValueError, match="normalization"):
      verify.normalization_paths(model, graph)
    node.op = old
    edge = next((e for e in graph.edges if e.dst_node == node.id), None)
    if edge is not None:
      graph.edges.remove(edge)
      with pytest.raises(ValueError, match="normalization"):
        verify.normalization_paths(model, graph)
      graph.edges.append(edge)
  assert verify.normalization_paths(model, graph) == result


def check_recurrent_arithmetic(model, graph, nodes, error):
  from llm_dag_tracer import verify

  expected = verify.recurrent_geometry(model, graph)
  assert nodes
  for node in nodes:
    assert not node.attrs
    node.attrs["alpha"] = "0"
    with pytest.raises(ValueError, match=error):
      verify.recurrent_geometry(model, graph)
    node.attrs.clear()
    for edge in [e for e in graph.edges if e.dst_node == node.id]:
      graph.edges.remove(edge)
      with pytest.raises(ValueError):
        verify.recurrent_geometry(model, graph)
      graph.edges.append(edge)
  for unit in ("1", "1.0"):
    for node in nodes:
      node.attrs["alpha"] = unit
    assert verify.recurrent_geometry(model, graph) == expected
  for node in nodes:
    node.attrs.clear()
  graph.nodes.reverse()
  assert verify.recurrent_geometry(model, graph) == expected
  graph.nodes.reverse()
  assert verify.recurrent_geometry(model, graph) == expected


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_grouped_arithmetic(mode):
  import torch
  from test_semantics import parent, rewire
  from transformers import AutoModelForCausalLM, BambaConfig

  from llm_dag_tracer import trace_model, verify

  cfg = BambaConfig(
    hidden_size=64,
    num_hidden_layers=2,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    attn_layer_indices=[1],
    mamba_n_heads=8,
    mamba_d_head=16,
    mamba_d_state=8,
    mamba_n_groups=2,
    dtype="bfloat16",
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, seq_len=5, mode=mode, cache_len=5, enrich=False)
  nodes = [
    n
    for n in graph.nodes
    if n.namespace == "model/layers.0/mamba"
    and n.op in ("aten.add.Tensor", "aten.sub.Tensor")
    and len(n.inputs) == 2
  ]
  assert len(nodes) == (4 if mode == "prefill" else 3)
  error = "recurrent arithmetic" if mode == "prefill" else "grouped_state"
  check_recurrent_arithmetic(model, graph, nodes, error)
  rewire(graph, nodes[-1], 1, parent(graph, nodes[-1]))
  with pytest.raises(ValueError, match=error):
    verify.recurrent_geometry(model, graph)


def check_hybrid_handoffs(model, graph):
  from test_semantics import find, parent, rewire

  from llm_dag_tracer import verify

  check_normalization_edits(model, graph)

  def check():
    return verify.recurrent_geometry(model, graph)

  status = check()
  assert (status is None) == (graph.trace.mode == "prefill")
  if model.config.model_type in ("bamba", "lfm2"):
    first = find(
      graph,
      "0.feed_forward."
      + ("w1.weight" if model.config.model_type == "lfm2" else "gate_proj.weight"),
    )
    norm = parent(graph, first)
    start = next(
      n for n in graph.nodes if n.namespace == "model/layers.0" and n.op == "aten.add.Tensor"
    )
    rewire(graph, first, 0, start)
    with pytest.raises(ValueError, match="hybrid handoff"):
      check()
    rewire(graph, first, 0, norm)
  if graph.trace.mode == "decode" and model.config.model_type == "nemotron_h":
    expansion = next(
      n
      for n in graph.nodes
      if n.op == "aten.expand.default"
      and len(n.outputs[0].shape) == 4
      and n.namespace == "model/layers.0/mixer"
    )
    saved = expansion.attrs
    expansion.attrs = {"arg_1": "[1, 1, 8, 128]"}
    with pytest.raises(ValueError, match="grouped_state"):
      check()
    expansion.attrs = saved
  joins = [
    n
    for n in graph.nodes
    if n.op == "aten.add.Tensor"
    and n.namespace.startswith("model/layers.")
    and (n.namespace.count("/") == 1 or n.namespace.endswith("/mamba_decoder"))
    and len(n.inputs) == 2
  ]
  assert len(joins) >= 2
  for node in joins:
    node.attrs["alpha"] = "0"
    with pytest.raises(ValueError, match="hybrid handoff"):
      check()
    node.attrs.clear()
  # Reuse a correctly shaped input to bypass an earlier block.
  node = joins[-1]
  embedding = next(n for n in graph.nodes if n.op == "nn.Embedding")
  old = parent(graph, node)
  assert old is not embedding
  rewire(graph, node, 0, embedding)
  with pytest.raises(ValueError, match="hybrid handoff"):
    check()
  rewire(graph, node, 0, old)
  edge = next(e for e in graph.edges if e.dst_node == node.id and e.dst_port == 1)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match="hybrid handoff"):
    check()
  graph.edges.append(edge)
  if graph.trace.mode == "prefill":
    mask = next(
      n
      for n in graph.nodes
      if n.op == "aten.unsqueeze.default"
      and n.attrs == {"arg_1": "2"}
      and n.namespace.endswith(("/mamba", "/mixer", "/conv", "/linear_attn"))
      and parent(graph, n).op == "aten.slice.Tensor"
    )
    mask.attrs["arg_1"] = "1"
    with pytest.raises(ValueError, match="hybrid handoff"):
      check()
    mask.attrs["arg_1"] = "2"
  assert check() == status


@pytest.mark.parametrize(
  "family,options,fold",
  [
    ("lfm2", {"layer_types": ["conv", "full_attention"] * 2, "block_multiple_of": 8}, False),
    (
      "lfm2_moe",
      {
        "layer_types": ["conv", "full_attention"] * 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
      },
      True,
    ),
    ("bamba", {"attn_layer_indices": [1, 3], "mamba_n_heads": 8, "attention_bias": True}, True),
    (
      "granitemoehybrid",
      {
        "layer_types": ["mamba", "attention"] * 2,
        "mamba_n_heads": 4,
        "num_local_experts": 0,
        "num_experts_per_tok": 0,
        "position_embedding_type": "rope",
      },
      True,
    ),
    (
      "nemotron_h",
      {
        "hybrid_override_pattern": "M*-*",
        "head_dim": 16,
        "mamba_num_heads": 8,
        "mamba_head_dim": 16,
      },
      True,
    ),
  ],
)
def test_hybrid_attention_owners(family, options, fold):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = AutoConfig.for_model(
    family,
    hidden_size=64,
    num_hidden_layers=4,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, fold_layers=fold, enrich=False)
  assert verify.attention_geometry(model, graph) == "gqa"
  owners = [model.model.layers[i] for i in (1, 3)]
  check_shared_scale(
    model, graph, [b.mixer if family == "nemotron_h" else b.self_attn for b in owners], first=1
  )
  if family == "granitemoehybrid":
    # Corrupt the loaded value independently of Transformers' assignment checks.
    settings = vars(model.config)
    saved = settings["attention_multiplier"]
    for bad in (True, None, "1.0", 0, float("inf")):
      settings["attention_multiplier"] = bad
      with pytest.raises(ValueError, match="attention_multiplier"):
        verify.attention_geometry(model, graph)
    settings["attention_multiplier"] = saved
    assert verify.attention_geometry(model, graph) == "gqa"
  check_hybrid_handoffs(model, graph)
  check_hybrid_handoffs(model, trace_model(cfg, seq_len=5, fold_layers=fold, enrich=False))
  if family == "nemotron_h":
    for mode in ("prefill", "decode"):
      single = trace_model(
        cfg, mode=mode, seq_len=1, cache_len=2, batch_size=2, fold_layers=False, enrich=False
      )
      expected = "grouped_state" if mode == "decode" else None
      assert verify.recurrent_geometry(model, single) == expected
  calls = sum(n.op == "aten.scaled_dot_product_attention.default" for n in graph.nodes)
  check_rotary_signs(model, graph, 0 if family == "nemotron_h" else calls)
  block = model.model.layers[3]
  attn = block.mixer if family == "nemotron_h" else block.self_attn
  sdpa = next(n for n in graph.nodes if "scaled_dot_product_attention" in n.op)
  scale = sdpa.attrs.pop("scale")
  with pytest.raises(ValueError, match="SDPA scale"):
    verify.attention_geometry(model, graph)
  sdpa.attrs["scale"] = scale
  previous = attn.scaling
  attn.scaling = -1.0
  with pytest.raises(ValueError, match="SDPA scale"):
    verify.attention_geometry(model, graph)
  attn.scaling = previous
  attn.layer_idx = 1
  with pytest.raises(ValueError, match="layer 3.*owner"):
    verify.attention_geometry(model, graph)
  attn.layer_idx = 3
  if family == "granitemoehybrid":
    cfg.position_embedding_type = "nope"
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    cfg.position_embedding_type = "rope"
  if family.startswith("lfm2"):
    weight = next(w for w in graph.weights if w.fqn.endswith("self_attn.k_layernorm.weight"))
    op = next(n for n in graph.nodes if any(t.weight_id == weight.id for t in n.inputs))
    data = next(t for t in op.inputs if not t.weight_id)
    axes, data.shape = data.shape, [1, 1, 32]
    with pytest.raises(ValueError, match="k_layernorm"):
      verify.attention_geometry(model, graph)
    data.shape = axes
  graph.model.layer_types[3] = graph.model.layer_types[0]
  with pytest.raises(ValueError, match="schedule"):
    verify.attention_geometry(model, graph)
  graph.model.layer_types[3] = "full_attention"
  calls = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  last = calls[-1]
  last.inputs[1], last.inputs[2] = last.inputs[2], last.inputs[1]
  with pytest.raises(ValueError, match="key"):
    verify.attention_geometry(model, graph)
  last.inputs[1], last.inputs[2] = last.inputs[2], last.inputs[1]
  extra = last.model_copy(update={"namespace": "model/layers.0/self_attn", "id": "extra"})
  graph.nodes.append(extra)
  with pytest.raises(ValueError, match="SDPA"):
    verify.attention_geometry(model, graph)
  graph.nodes.pop()
  assert verify.attention_geometry(model, graph) == "gqa"
  last.op = "opaque"
  with pytest.raises(ValueError, match="SDPA"):
    verify.attention_geometry(model, graph)


def qwen3_next_config(value_dim=16):
  from transformers import Qwen3NextConfig

  return Qwen3NextConfig(
    hidden_size=64,
    intermediate_size=128,
    vocab_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=value_dim,
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    layer_types=["linear_attention", "full_attention"] * 2,
    attention_bias=True,
  )


@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_delta_arithmetic(mode):
  import torch
  from test_semantics import parent, rewire
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = qwen3_next_config(8)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, seq_len=65, mode=mode, cache_len=5, enrich=False)
  local = [n for n in graph.nodes if n.namespace == "model/layers.0/linear_attn"]
  nodes = [
    n for n in local if n.op in ("aten.add.Tensor", "aten.sub.Tensor") and len(n.inputs) == 2
  ]
  if mode == "decode":
    assert len(nodes) == 3
    check_recurrent_arithmetic(model, graph, nodes, "delta_state")
    return
  # Exercise both ends of the row solve, the identity, and both chunks.
  rows = [
    n for n in nodes if parent(graph, n).op == "aten.slice.Tensor" and n.op == "aten.add.Tensor"
  ]
  assert len(rows) == 63
  check_recurrent_arithmetic(
    model, graph, [n for n in nodes if n not in rows[1:-1]], "recurrent arithmetic"
  )
  updates = [n for n in nodes if parent(graph, n).op == "aten.mul.Tensor"]
  assert len(updates) == 2
  rewire(graph, parent(graph, updates[1]), 0, parent(graph, parent(graph, updates[0])))
  with pytest.raises(ValueError, match="recurrent arithmetic"):
    verify.recurrent_geometry(model, graph)


@pytest.mark.parametrize("fold", [True, False])
def test_delta_state_paths(fold):
  import torch
  from test_semantics import assert_renumbering_preserves_paths, parent, reject_rewire
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  cfg = qwen3_next_config(8)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", batch_size=2, fold_layers=fold, cache_len=5, enrich=False)
  key = "delta_state"
  check_hybrid_handoffs(model, graph)
  check_hybrid_handoffs(
    model, trace_model(cfg, seq_len=5, batch_size=2, fold_layers=fold, enrich=False)
  )
  assert verify.recurrent_geometry(model, graph) == key
  assert check_cache_step(model, graph)["layers"] == 4
  assert_renumbering_preserves_paths(graph)
  module = model.model.layers[2].linear_attn
  module.layer_idx = 0
  with pytest.raises(ValueError, match="layer 2.*owner"):
    verify.recurrent_geometry(model, graph)
  module.layer_idx = 2
  owner = 0 if fold else 2
  io = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
  state, saved = io[f"past_recurrent_{owner}"], io[f"present_recurrent_{owner}"]
  assert state.outputs[0].shape == [2, 4, 16, 8]
  state.outputs[0].shape[-2:] = [8, 16]
  with pytest.raises(ValueError, match="past_recurrent"):
    verify.recurrent_geometry(model, graph)
  state.outputs[0].shape[-2:] = [16, 8]
  local = [n for n in graph.nodes if n.namespace == f"model/layers.{owner}/linear_attn"]
  qkvz, ba, qkv = [n for n in local if n.op == "aten.split_with_sizes.default"]

  def reject(n, port, other, index=0):
    reject_rewire(graph, key, n, port, other, index)

  for split, outputs in ((qkvz, [1, 0, 3, 2]), (ba, [1, 0]), (qkv, [1, 0])):
    for pos, replacement in enumerate(outputs):
      branch = next(
        n
        for n in local
        if n.inputs
        and n.inputs[0].source_node_id == split.id
        and n.inputs[0].source_output_index == pos
      )
      reject(branch, 0, split, replacement)
  write = parent(graph, saved)
  update = parent(graph, write, 1)
  previous = parent(graph, update)
  reject(saved, 0, state)
  reject(write, 1, previous)
  reject(update, 1, previous)
  if not fold:
    reject(saved, 0, parent(graph, io["present_recurrent_0"]))
  sub = next(n for n in local if n.op == "aten.sub.Tensor")
  read = next(n for n in local if n.op == "aten.copy_.default" and n.outputs[0].shape == [2, 4, 8])
  reject(read, 1, parent(graph, sub, 1))
  reject(sub, 1, parent(graph, sub))
  for op in ("aten.neg.default", "aten.repeat_interleave.self_int"):
    changed = next(n for n in local if n.op == op)
    changed.op = "aten.abs.default"
    assert check_paths(graph)[key] == "mismatch"
    changed.op = op
  for n in local:
    if n.op == "aten.sum.dim_IntList" and n.attrs.get("arg_1") == "[-2]":
      n.attrs["arg_1"] = "[-1]"
      assert check_paths(graph)[key] == "mismatch"
      n.attrs["arg_1"] = "[-2]"
  assert check_paths(graph)[key] == "match"
  graph.nodes.remove(read)
  assert check_paths(graph)[key] == "unsupported"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_qwen3_next_gated_attention(mode):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = qwen3_next_config()
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
  check_normalization_edits(model, graph)
  assert verify.attention_geometry(model, graph) == "gqa"
  check_rotary_signs(model, graph, 1)
  nodes = [n for n in graph.nodes if n.namespace.endswith("/self_attn")]
  chunk = next(n for n in nodes if n.op == "aten.chunk.default")
  ports = [t for n in nodes for t in n.inputs if t.source_node_id == chunk.id]
  assert {t.source_output_index for t in ports} == {0, 1}
  for t in ports:
    saved = t.source_output_index
    t.source_output_index = int(saved == 0)
    with pytest.raises(ValueError, match="split"):
      verify.attention_geometry(model, graph)
    t.source_output_index = saved
  chunk.attrs["arg_2"] = "2"
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  chunk.attrs["arg_2"] = "-1"
  sigmoid = next(n for n in nodes if n.op == "aten.sigmoid.default")
  flattened = next(n for n in nodes if n.id == sigmoid.inputs[0].source_node_id)
  original = flattened.attrs["arg_1"]
  flattened.attrs["arg_1"] = "[1, -1, 4]"
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  flattened.attrs["arg_1"] = original
  sigmoid.op = "aten.tanh.default"
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  sigmoid.op = "aten.sigmoid.default"
  gate = next(n for n in nodes if any(t.source_node_id == sigmoid.id for t in n.inputs))
  axes, gate.inputs[1].shape = gate.inputs[1].shape, [1, 1, 1]
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  gate.inputs[1].shape = axes
  gate.op = "aten.add.Tensor"
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  gate.op = "aten.mul.Tensor"
  norm = next(n for n in graph.nodes if n.namespace.endswith("self_attn/q_norm"))
  axes, norm.inputs[0].shape = norm.inputs[0].shape, [1, 1, 64]
  with pytest.raises(ValueError, match="q_norm"):
    verify.attention_geometry(model, graph)
  norm.inputs[0].shape = axes
  assert verify.attention_geometry(model, graph) == "gqa"
  attn = model.model.layers[3].self_attn
  attn.q_proj.weight = torch.nn.Parameter(attn.q_proj.weight[:64])
  with pytest.raises(ValueError, match="layer 3.*q_proj"):
    verify.attention_geometry(model, graph)


def zamba_config():
  from transformers import ZambaConfig

  return ZambaConfig(
    hidden_size=64,
    intermediate_size=128,
    vocab_size=128,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=4,
    attn_layer_period=3,
    attn_layer_offset=2,
    mamba_d_state=8,
  )


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_zamba_shared_attention_calls(mode):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = zamba_config()
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
  assert not graph.layer_folding.folded
  assert verify.attention_geometry(model, graph) == "mha"
  check_hybrid_handoffs(model, graph)
  first, last = [model.model.layers[i].shared_transf.self_attn for i in (2, 5)]
  check_shared_scale(model, graph, [first, last], first=2)
  assert first.k_proj.weight is last.k_proj.weight
  last.k_proj.weight = torch.nn.Parameter(first.k_proj.weight.clone())
  with pytest.raises(ValueError, match="shared.*k_proj"):
    verify.attention_geometry(model, graph)
  last.k_proj.weight = first.k_proj.weight
  original = first.k_proj.weight
  first.k_proj.weight = last.k_proj.weight = first.q_proj.weight
  with pytest.raises(ValueError, match="k_proj"):
    verify.attention_geometry(model, graph)
  first.k_proj.weight = last.k_proj.weight = original
  q = next(w for w in graph.weights if w.fqn.endswith("shared_transf.self_attn.q_proj.weight"))
  alias = q.tied_aliases.pop()
  with pytest.raises(ValueError, match="alias"):
    verify.attention_geometry(model, graph)
  q.tied_aliases.append(alias)
  for suffix in (
    "feed_forward.down_proj.weight",
    "input_layernorm.weight",
    "pre_ff_layernorm.weight",
  ):
    shared = next(w for w in graph.weights if w.fqn == f"model.layers.5.shared_transf.{suffix}")
    alias = shared.tied_aliases.pop()
    with pytest.raises(ValueError, match="Zamba aliases"):
      verify.attention_geometry(model, graph)
    shared.tied_aliases.append(alias)
  bridge = model.model.layers[5].linear
  private = bridge.weight
  bridge.weight = model.model.layers[2].linear.weight
  with pytest.raises(ValueError, match="bridge"):
    verify.attention_geometry(model, graph)
  bridge.weight = private
  a, b = graph.layer_folding.mappings[2], graph.layer_folding.mappings[5]
  a.original_layer_indices, b.original_layer_indices = (
    b.original_layer_indices,
    a.original_layer_indices,
  )
  with pytest.raises(ValueError, match="mapping"):
    verify.attention_geometry(model, graph)
  a.original_layer_indices, b.original_layer_indices = (
    b.original_layer_indices,
    a.original_layer_indices,
  )
  joins = [n for n in graph.nodes if n.op == "aten.concatenate.default"]
  assert len(joins) == 2
  joins[-1].inputs.reverse()
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  joins[-1].inputs.reverse()
  calls = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  assert len(calls) == 2
  first_q, last_q = (call.inputs[0] for call in calls)
  saved, last_q.source_node_id = last_q.source_node_id, first_q.source_node_id
  with pytest.raises(ValueError, match="query|split"):
    verify.attention_geometry(model, graph)
  last_q.source_node_id = saved
  if mode == "decode":
    past = {n.label: n.id for n in graph.nodes if n.kind == "input"}
    slot = next(t for n in graph.nodes for t in n.inputs if t.source_node_id == past["past_key_5"])
    slot.source_node_id = past["past_key_2"]
    with pytest.raises(ValueError, match="key"):
      verify.attention_geometry(model, graph)
    slot.source_node_id = past["past_key_5"]
  assert verify.attention_geometry(model, graph) == "mha"


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_zamba_head_arithmetic(mode):
  import torch
  from test_semantics import parent, rewire
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = zamba_config()
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  graph = trace_model(cfg, seq_len=3, mode=mode, cache_len=5, enrich=False)
  error = "recurrent arithmetic" if mode == "prefill" else "zamba_state"
  for scope in ("model/layers.0/mamba", "model/layers.5/mamba_decoder/mamba"):
    nodes = [n for n in graph.nodes if n.namespace == scope and n.op == "aten.add.Tensor"]
    assert len(nodes) == (10 if mode == "prefill" else 6)
    check_recurrent_arithmetic(model, graph, nodes, error)
    first = nodes[len(nodes) // 2 - 1]
    last = nodes[-1]
    saved = parent(graph, last, 1)
    rewire(graph, last, 1, parent(graph, first, 1))
    with pytest.raises(ValueError, match=error):
      verify.recurrent_geometry(model, graph)
    rewire(graph, last, 1, saved)


def test_zamba_state_paths():
  import torch
  from test_semantics import assert_renumbering_preserves_paths, parent, reject_rewire
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  cfg = zamba_config()
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  key = "zamba_state"
  assert verify.recurrent_geometry(model, graph) == key
  assert check_cache_step(model, graph)["layers"] == 6
  assert_renumbering_preserves_paths(graph)
  first, last = [model.model.layers[i].mamba_decoder.mamba for i in (2, 5)]
  original = last.A_log
  last.A_log = first.A_log
  with pytest.raises(ValueError, match="alias"):
    verify.recurrent_geometry(model, graph)
  last.A_log = original
  io = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
  local = [n for n in graph.nodes if n.namespace == "model/layers.5/mamba_decoder/mamba"]
  state = io["past_recurrent_5"]
  a, b = [
    n for n in local if n.op == "aten.copy_.default" and parent(graph, n).op == "aten.to.dtype"
  ]
  reject_rewire(graph, key, io["present_recurrent_5"], 0, io["past_recurrent_2"])
  reject_rewire(graph, key, b, 0, parent(graph, a))
  reject_rewire(graph, key, b, 1, parent(graph, a, 1))
  reject_rewire(graph, key, b, 1, parent(graph, b))
  reject_rewire(graph, key, parent(graph, parent(graph, b)), 0, io["past_recurrent_2"])
  merged = next(n for n in local if n.op == "aten.cat.default" and n.attrs.get("arg_1") == "1")
  reject_rewire(graph, key, merged, 1, parent(graph, merged))
  split = next(n for n in local if n.op == "aten.split_with_sizes.default")
  second = next(
    n
    for n in local
    if n.inputs and n.inputs[0].source_node_id == split.id and n.inputs[0].source_output_index == 1
  )
  reject_rewire(graph, key, second, 0, split, 2)
  joins = [
    n
    for n in graph.nodes
    if n.namespace == "model/layers.5/mamba_decoder" and n.op == "aten.add.Tensor"
  ]
  for join in joins:
    reject_rewire(graph, key, join, 1, parent(graph, join))
  assert len(joins) == 2
  assert parent(graph, io["present_recurrent_5"]) == state
  assert check_paths(graph)[key] == "match"
  graph.nodes.remove(b)
  assert check_paths(graph)[key] == "unsupported"


@pytest.mark.parametrize("dtype,length", [("float32", 3), ("bfloat16", 1)])
def test_rwkv_prefill_history(dtype, length):
  import torch
  from recurrent_mutations import history_substitution
  from transformers import AutoModelForCausalLM, RwkvConfig

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import _Paths

  cfg = RwkvConfig(
    hidden_size=32, num_hidden_layers=2, intermediate_size=64, vocab_size=64, dtype=dtype
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, seq_len=length, enrich=False)
  error = "prefill RWKV residual"
  if length > 1:
    with pytest.raises(ValueError, match=error):
      verify.recurrent_geometry(model, history_substitution(graph))
  paths = _Paths(graph)
  local = [n for n in graph.nodes if n.namespace == "rwkv/blocks.0/attention"]
  writes = [n for n in local if n.op == "aten.copy_.default"]
  live = paths.logits_path.union(*(paths.ancestors(n, set()) for n in writes))
  nodes = [
    n
    for n in local
    if n.id in live and n.op in ("aten.add.Tensor", "aten.sub.Tensor") and len(n.inputs) == 2
  ]
  assert len(nodes) == 3 + 6 * (2 * length - 1)
  check_recurrent_arithmetic(model, graph, nodes, error)
  initial = next(n for n in local if n.op == "aten.sub.Tensor" and len(n.inputs) == 1)
  initial.attrs["arg_1"] = "0.0"
  with pytest.raises(ValueError, match=error):
    verify.recurrent_geometry(model, graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("rescale", [0, 2, 6])
def test_rwkv_residuals(mode, rescale):
  import torch
  from test_semantics import find, parent, rewire
  from transformers import AutoModelForCausalLM, RwkvConfig

  from llm_dag_tracer import trace_model, verify

  cfg = RwkvConfig(
    hidden_size=32, num_hidden_layers=4, vocab_size=64, intermediate_size=64, rescale_every=rescale
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=3, cache_len=5, enrich=False)
  expected = "rwkv_state" if mode == "decode" else None
  assert verify.recurrent_geometry(model, graph) == expected
  error = f"{mode} RWKV residual"
  both = [n for n in graph.nodes if n.namespace == "rwkv/blocks.1" and n.op == "aten.add.Tensor"]
  assert len(both) == 2
  for add in both:
    add.attrs["alpha"] = "0"
    with pytest.raises(ValueError, match=error + ".*blocks.1"):
      verify.recurrent_geometry(model, graph)
    add.attrs.clear()
    for port in (0, 1):
      original = parent(graph, add, port)
      rewire(graph, add, port, find(graph, "0.pre_ln.weight"))
      with pytest.raises(ValueError, match=error):
        verify.recurrent_geometry(model, graph)
      rewire(graph, add, port, original)
  edge = next(e for e in graph.edges if e.dst_node == both[0].id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=error):
    verify.recurrent_geometry(model, graph)
  graph.edges.append(edge)
  if mode == "prefill":
    write = next(
      n
      for n in graph.nodes
      if n.namespace == "rwkv/blocks.1/attention" and n.op == "aten.copy_.default"
    )
    position = parent(graph, write)
    position.attrs["arg_2"] = "1"
    with pytest.raises(ValueError, match=error):
      verify.recurrent_geometry(model, graph)
    position.attrs["arg_2"] = "0"
    ratio = parent(graph, parent(graph, write, 1))
    numerator, denominator = parent(graph, ratio), parent(graph, ratio, 1)
    rewire(graph, ratio, 0, denominator)
    with pytest.raises(ValueError, match=error):
      verify.recurrent_geometry(model, graph)
    rewire(graph, ratio, 0, numerator)
  if rescale == 2:
    for node in (
      find(graph, "2.attention.output.weight"),
      find(graph, "2.feed_forward.value.weight"),
      parent(graph, find(graph, "2.ln1.weight")),
    ):
      assert node.attrs["arg_1"] == "2"
      node.attrs["arg_1"] = "1"
      with pytest.raises(ValueError, match=error):
        verify.recurrent_geometry(model, graph)
      node.attrs["arg_1"] = "2"
  graph.nodes.reverse()
  assert verify.recurrent_geometry(model, graph) == expected


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_rwkv_decode_arithmetic(dtype):
  import torch
  from test_semantics import parent, reject_rewire
  from transformers import AutoModelForCausalLM, RwkvConfig

  from llm_dag_tracer import trace_model
  from llm_dag_tracer.semantics import check_paths

  cfg = RwkvConfig(
    hidden_size=32, num_hidden_layers=2, intermediate_size=64, vocab_size=64, dtype=dtype
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  local = [n for n in graph.nodes if n.namespace == "rwkv/blocks.1/attention"]
  nodes = [
    n for n in local if n.op in ("aten.add.Tensor", "aten.sub.Tensor") and len(n.inputs) == 2
  ]
  assert len(nodes) == 15
  check_recurrent_arithmetic(model, graph, nodes[3:], "rwkv_state")
  key = "rwkv_state"
  reject_rewire(graph, key, nodes[0], 1, parent(graph, nodes[1], 1))
  for name in ("aten.exp.default", "aten.maximum.default", "aten.rsub.Scalar"):
    node = next(n for n in local if n.op == name)
    saved = node.attrs
    node.attrs = {"arg_1": "0"}
    assert check_paths(graph)[key] == "mismatch"
    node.attrs = saved
  assert check_paths(graph)[key] == "match"


@pytest.mark.parametrize("fold", [False, True])
def test_rwkv_serialized_state_storage(fold):
  import torch
  from test_semantics import parent
  from transformers import AutoModelForCausalLM, RwkvConfig

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  cfg = RwkvConfig(
    hidden_size=32, num_hidden_layers=4, intermediate_size=64, vocab_size=64, dtype="bfloat16"
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, fold_layers=fold, enrich=False)
  ir = type(graph).model_validate_json(graph.model_dump_json())
  key = "rwkv_state"
  assert verify.recurrent_geometry(model, ir) == key
  depth = ir.layer_folding.traced_num_layers
  assert depth == (2 if fold else 4)
  nodes = {n.id: n for n in ir.nodes}

  def resize(node, shape):
    # Keep edge annotations consistent so only the actual state geometry can reject this.
    node.outputs[0].shape = shape
    for edge in ir.edges:
      if edge.src_node == node.id:
        edge.shape = nodes[edge.dst_node].inputs[edge.dst_port].shape = shape

  for plane in range(5):
    suffix = f"recurrent_{depth - 1}_{plane}"
    out = next(n for n in ir.nodes if n.label == "present_" + suffix)
    stack = parent(ir, parent(ir, out))
    for ports in (ir.inputs, ir.outputs):
      t = next(t for t in ports if t.name.endswith(suffix))
      t.shape[0] += 1
      assert check_paths(ir)[key] == "mismatch"
      t.shape[0] -= 1
    resize(stack, [1, 32, depth + 1])
    with pytest.raises(ValueError, match="rwkv_state: mismatch"):
      verify.recurrent_geometry(model, ir)
    resize(stack, [1, 32, depth])
    stack.attrs["arg_2"] = "1"
    assert check_paths(ir)[key] == "mismatch"
    del stack.attrs["arg_2"]
    write = next(
      n for n in ir.nodes if n.op == "aten.copy_.default" and parent(ir, parent(ir, n)) is stack
    )
    for node in (parent(ir, write), write):
      resize(node, [1, 1, 32])
      assert check_paths(ir)[key] == "mismatch"
      resize(node, [1, 32])
    assert check_paths(ir)[key] == "match"
    ir.nodes.remove(stack)
    assert check_paths(ir)[key] == "unsupported"
    ir.nodes.append(stack)
  assert verify.recurrent_geometry(model, ir) == key


@pytest.mark.parametrize("role", ["attention", "feed_forward"])
def test_rwkv_decode_shift_axes(role):
  from test_semantics import find, parent
  from transformers import RwkvConfig

  from llm_dag_tracer import trace_model
  from llm_dag_tracer.semantics import check_paths

  cfg = RwkvConfig(hidden_size=32, num_hidden_layers=2, intermediate_size=64, vocab_size=64)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  key = "rwkv_state"
  assert check_paths(graph)[key] == "match"
  graph.trace.batch_size = 2
  assert check_paths(graph)[key] == "mismatch"
  graph.trace.batch_size = 1
  plane = next(n for n in graph.nodes if n.label == "present_recurrent_0_4")
  plane.outputs[0].dtype = "float16"
  assert check_paths(graph)[key] == "mismatch"
  plane.outputs[0].dtype = "float32"
  mix = parent(graph, find(graph, f"0.{role}.key.weight"))
  product = parent(graph, mix, 1)
  shift = parent(graph, product)
  # At B=1 inserting the wrong singleton axis also produces [1, 1, H].
  if shift.op == "aten.select.int":
    edge = next(e for e in graph.edges if e.dst_node == product.id and e.dst_port == 0)
    view = product.model_copy(deep=True)
    view.id = "explicit_time"
    view.op = "aten.unsqueeze.default"
    view.inputs = view.inputs[:1]
    graph.nodes.append(view)
    graph.edges.append(edge.model_copy(update={"dst_node": view.id}))
    product.inputs[0].source_node_id = edge.src_node = view.id
    product.inputs[0].shape = edge.shape = [1, 1, 32]
    shift = view
  shift.attrs = {"arg_1": "1"}
  assert check_paths(graph)[key] == "match"
  shift.attrs["arg_1"] = "0"
  assert check_paths(graph)[key] == "mismatch"
  shift.attrs["arg_1"] = "1"
  graph.nodes.remove(shift)
  assert check_paths(graph)[key] == "unsupported"


@pytest.mark.parametrize("rescale", [0, 2])
def test_rwkv_state_paths(rescale):
  import torch
  from test_semantics import assert_renumbering_preserves_paths, parent, reject_rewire
  from transformers import AutoModelForCausalLM, RwkvConfig

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  cfg = RwkvConfig(
    hidden_size=32, num_hidden_layers=4, vocab_size=64, intermediate_size=64, rescale_every=rescale
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  key = "rwkv_state"
  check_normalization_edits(model, graph)
  assert verify.recurrent_geometry(model, graph) == key
  assert check_cache_step(model, graph)["layers"] == 4
  assert_renumbering_preserves_paths(graph)
  io = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
  i = graph.layer_folding.traced_num_layers - 1
  outputs = [io[f"present_recurrent_{i}_{j}"] for j in range(5)]
  stacks = [parent(graph, parent(graph, n)) for n in outputs]
  local = [n for n in graph.nodes if n.namespace.startswith(f"rwkv/blocks.{i}/")]
  writes = [
    next(
      n for n in local if n.op == "aten.copy_.default" and parent(graph, parent(graph, n)) == stack
    )
    for stack in stacks
  ]
  for j, write in enumerate(writes):
    reject_rewire(graph, key, outputs[j], 0, parent(graph, outputs[(j + 1) % 5]))
    reject_rewire(graph, key, stacks[j], i, io[f"past_recurrent_0_{j}"])
    reject_rewire(graph, key, write, 1, parent(graph, write))
  reject_rewire(graph, key, writes[0], 1, parent(graph, writes[1], 1))
  reject_rewire(graph, key, writes[3], 1, parent(graph, writes[2], 1))
  reject_rewire(graph, key, writes[4], 1, parent(graph, writes[3], 1))
  read = next(n for n in local if n.op == "aten.div.Tensor" and len(n.inputs) == 2)
  reject_rewire(graph, key, read, 1, parent(graph, read))
  reject_rewire(graph, key, read, 0, parent(graph, writes[2], 1))
  assert check_paths(graph)[key] == "match"
  graph.nodes.remove(writes[3])
  assert check_paths(graph)[key] == "unsupported"


@pytest.mark.parametrize("family,fold", [("lfm2", False), ("lfm2_moe", True)])
def test_short_conv_paths(family, fold):
  import torch
  from test_semantics import assert_renumbering_preserves_paths, parent, reject_rewire
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  options = (
    {"block_multiple_of": 8}
    if family == "lfm2"
    else {
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "moe_intermediate_size": 16,
      "num_dense_layers": 0,
    }
  )
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=128,
    conv_L_cache=5,
    layer_types=["conv", "full_attention"] * 2,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=7, fold_layers=fold, enrich=False)
  key = "short_conv"
  assert verify.recurrent_geometry(model, graph) == key
  assert check_cache_step(model, graph)["layers"] == 4
  assert_renumbering_preserves_paths(graph)
  model.model.layers[2].conv.layer_idx = 0
  with pytest.raises(ValueError, match="layer 2.*owner"):
    verify.recurrent_geometry(model, graph)
  model.model.layers[2].conv.layer_idx = 2
  model.model.layers[1].conv = model.model.layers[2].conv
  with pytest.raises(ValueError, match="layer 1.*owner"):
    verify.recurrent_geometry(model, graph)
  del model.model.layers[1].conv
  i = 0 if fold else 2
  local = [n for n in graph.nodes if n.namespace == f"model/layers.{i}/conv"]
  io = {n.label: n for n in graph.nodes if n.kind in ("input", "output")}
  past, save = io[f"past_conv_{i}"], io[f"present_conv_{i}"]
  chunk = next(n for n in local if n.op == "aten.chunk.default")
  left, right = [n for n in local if n.op == "aten.mul.Tensor"]
  cat = next(n for n in local if n.op == "aten.cat.default")
  reject_rewire(graph, key, left, 0, chunk, 1)
  reject_rewire(graph, key, left, 1, chunk, 0)
  reject_rewire(graph, key, right, 0, chunk, 2)
  reject_rewire(graph, key, right, 1, left)
  reject_rewire(graph, key, cat, 1, chunk, 0)
  reject_rewire(graph, key, save, 0, past)
  reject_rewire(graph, key, parent(graph, save), 1, past)
  if not fold:
    reject_rewire(graph, key, cat, 0, io["past_conv_0"])
    reject_rewire(graph, key, save, 0, parent(graph, io["present_conv_0"]))
  last = next(
    n for n in local if n.op == "aten.slice.Tensor" and parent(graph, n).op == "aten.conv1d.default"
  )
  last.attrs["arg_2"] = "0"
  assert check_paths(graph)[key] == "mismatch"
  last.attrs["arg_2"] = "-1"
  assert check_paths(graph)[key] == "match"
  graph.nodes.remove(save)
  assert check_paths(graph)[key] == "unsupported"


def test_short_conv_inactive():
  import torch
  from transformers import AutoModelForCausalLM, Lfm2Config

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  cfg = Lfm2Config(
    num_hidden_layers=2,
    layer_types=["full_attention"] * 2,
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    block_multiple_of=8,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  assert verify.recurrent_geometry(model, graph) is None
  assert check_paths(graph)["short_conv"] == "unsupported"
  assert check_cache_step(model, graph)["fixed_state_bytes"] == 0


def test_hybrid_attention_without_sdpa_is_unscored():
  import torch
  from transformers import AutoModelForCausalLM, Lfm2Config

  from llm_dag_tracer import trace_model, verify

  cfg = Lfm2Config(num_hidden_layers=2, layer_types=["conv"] * 2)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, seq_len=4, enrich=False)
  assert verify.attention_geometry(model, graph) is None


@pytest.mark.parametrize("mode,kv", [("prefill", 4), ("decode", 2), ("decode", 1)])
def test_packed_phi3_projection(mode, kv):
  import torch
  from transformers import AutoModelForCausalLM, Phi3Config

  from llm_dag_tracer import trace_model, verify

  cfg = Phi3Config(
    vocab_size=64,
    pad_token_id=0,
    eos_token_id=2,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=kv,
    intermediate_size=48,
    num_hidden_layers=2,
    rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.5},
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
  layout = {1: "mqa", 2: "gqa", 4: "mha"}[kv]
  assert verify.attention_geometry(model, graph) == layout
  check_shared_scale(model, graph, [layer.self_attn for layer in model.model.layers])
  last = model.model.layers[1].self_attn
  last.num_key_value_heads = kv + 1
  with pytest.raises(ValueError, match="layer 1"):
    verify.attention_geometry(model, graph)
  last.num_key_value_heads = kv
  weight = next(w for w in graph.weights if w.fqn.endswith("self_attn.qkv_proj.weight"))
  projection = next(n for n in graph.nodes if any(t.weight_id == weight.id for t in n.inputs))
  q, k, v = [n for n in graph.nodes if n.inputs and n.inputs[0].source_node_id == projection.id]
  assert [int(s.attrs["arg_2"]) for s in (q, k, v)] == [0, 32, 32 + kv * 8]
  k.attrs, v.attrs = v.attrs, k.attrs
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  k.attrs, v.attrs = v.attrs, k.attrs
  v.attrs["arg_1"] = "1"
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  v.attrs["arg_1"] = "2"
  if mode == "decode":
    past = next(n for n in graph.nodes if n.label == "past_value_0")
    past.label = "past_key_0"
    with pytest.raises(ValueError, match="value"):
      verify.attention_geometry(model, graph)
    past.label = "past_value_0"
  assert verify.attention_geometry(model, graph) == layout
  projection.inputs.pop()
  with pytest.raises(ValueError, match="query|packed"):
    verify.attention_geometry(model, graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_packed_falcon_group_selectors(mode):
  import torch
  from transformers import AutoModelForCausalLM, FalconConfig

  from llm_dag_tracer import trace_model, verify

  cfg = FalconConfig(
    vocab_size=64,
    hidden_size=32,
    num_attention_heads=4,
    num_hidden_layers=2,
    num_kv_heads=2,
    new_decoder_architecture=True,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
  assert verify.attention_geometry(model, graph) == "gqa"
  last = model.transformer.h[-1].self_attention
  # For width eight, 1 / sqrt(width) differs from width**-0.5 by one ULP.
  assert last.scaling != last.head_dim**-0.5
  check_shared_scale(model, graph, [layer.self_attention for layer in model.transformer.h])
  check_rotary_signs(model, graph, 1)
  last.num_kv_heads = 1
  with pytest.raises(ValueError, match="layer 1"):
    verify.attention_geometry(model, graph)
  last.num_kv_heads = 2
  local = [n for n in graph.nodes if "/self_attention" in n.namespace]
  k, v = [n for n in local if n.op == "aten.select.int"]
  k.attrs, v.attrs = v.attrs, k.attrs
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  k.attrs, v.attrs = v.attrs, k.attrs
  groups = next(n for n in local if n.op == "aten.view.default" and len(n.outputs[0].shape) == 5)
  groups.outputs[0].shape[2:4] = [4, 2]
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  groups.outputs[0].shape[2:4] = [2, 4]
  flatten = next(n for n in local if n.op == "aten.flatten.using_ints")
  flatten.attrs["arg_1"] = "-2"
  with pytest.raises(ValueError, match="split"):
    verify.attention_geometry(model, graph)
  flatten.attrs["arg_1"] = "-3"
  packed, dense = [n for n in local if n.op == "aten.matmul.default"]
  context = dense.inputs[0].source_node_id
  dense.inputs[0].source_node_id = packed.inputs[0].source_node_id
  with pytest.raises(ValueError, match="split|output"):
    verify.attention_geometry(model, graph)
  dense.inputs[0].source_node_id = context
  assert verify.attention_geometry(model, graph) == "gqa"
  dense.inputs[1].source_node_id = packed.inputs[1].source_node_id
  with pytest.raises(ValueError, match="split|output"):
    verify.attention_geometry(model, graph)


@pytest.mark.parametrize(
  "variant", [{"alibi": True}, {"bias": True}, {"new_decoder_architecture": False}]
)
def test_packed_falcon_does_not_score_other_layouts(variant):
  import torch
  from transformers import AutoModelForCausalLM, FalconConfig

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  cfg = FalconConfig(
    vocab_size=64,
    hidden_size=32,
    num_attention_heads=4,
    num_hidden_layers=2,
    num_kv_heads=2,
    **{"new_decoder_architecture": True, **variant},
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="prefill", seq_len=4, enrich=False)
  assert verify.attention_geometry(model, graph) is None
  assert check_paths(graph)["qkv_rope"] == "unsupported"


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3", "mistral"])
def test_dense_decoder_requires_both_modes_and_full_reference(family):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify
  from llm_dag_tracer.semantics import check_paths

  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    head_dim=8,
    intermediate_size=64,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graphs = [
    trace_model(cfg, mode=m, seq_len=5, cache_len=3, enrich=False) for m in ("prefill", "decode")
  ]
  assert all(g.layer_folding.folded for g in graphs)
  expected = {"norm_sites": 13 if family == "qwen3" else 7, "gated_layers": 3}
  assert verify.dense_decoder_paths(model, graphs) == expected
  with pytest.raises(ValueError, match="modes"):
    verify.dense_decoder_paths(model, [graphs[0], graphs[0]])
  for graph in graphs:
    joins = [
      n for n in graph.nodes if n.namespace == "model/layers.0" and n.op == "aten.add.Tensor"
    ]
    assert len(joins) == 2
    for join in joins:
      join.attrs["alpha"] = "0"
      with pytest.raises(ValueError, match=f"{graph.trace.mode} pre_norm_residual"):
        verify.dense_decoder_paths(model, graphs)
      join.attrs.clear()
      edge = next(e for e in graph.edges if e.dst_node == join.id)
      graph.edges.remove(edge)
      with pytest.raises(ValueError, match=f"{graph.trace.mode} pre_norm_residual"):
        verify.dense_decoder_paths(model, graphs)
      graph.edges.append(edge)
    gate = next(n for n in graph.nodes if n.op == "aten.silu.default")
    gate.op = "aten.relu.default"
    with pytest.raises(ValueError, match=f"{graph.trace.mode} swiglu"):
      verify.dense_decoder_paths(model, graphs)
    gate.op = "aten.silu.default"
    graph.model.activation = None
    with pytest.raises(ValueError, match=f"{graph.trace.mode} activation"):
      verify.dense_decoder_paths(model, graphs)
    graph.model.activation = cfg.hidden_act
    adds = [n for n in graph.nodes if n.namespace.endswith("norm") and n.op == "aten.add.Tensor"]
    adds[-1].attrs["arg_1"] = "0.125"
    with pytest.raises(ValueError, match=f"{graph.trace.mode} rms_norm"):
      verify.dense_decoder_paths(model, graphs)
    graph.model.norm_eps = 0.125
    for node in adds:
      node.attrs["arg_1"] = "0.125"
    assert check_paths(graph)["rms_norm"] == "match"
    with pytest.raises(ValueError, match=f"{graph.trace.mode} epsilon"):
      verify.dense_decoder_paths(model, graphs)
    graph.model.norm_eps = cfg.rms_norm_eps
    for node in adds:
      node.attrs["arg_1"] = str(cfg.rms_norm_eps)
  last = model.model.layers[-1]
  norm = last.self_attn.k_norm if family == "qwen3" else last.post_attention_layernorm
  norm.variance_epsilon *= 2
  with pytest.raises(ValueError, match="layers.2"):
    verify.dense_decoder_paths(model, graphs)
  norm.variance_epsilon = cfg.rms_norm_eps
  assert verify.dense_decoder_paths(model, graphs) == expected
  weight = model.model.norm.weight
  model.model.norm.weight = None
  with pytest.raises(ValueError, match="RMSNorm at norm"):
    verify.dense_decoder_paths(model, graphs)
  model.model.norm.weight = weight
  last.mlp.act_fn = torch.nn.ReLU()
  with pytest.raises(ValueError, match="activation.*layer 2"):
    verify.dense_decoder_paths(model, graphs)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_sdpa_inference_and_live_mask(mode):
  import torch
  from transformers import AutoModelForCausalLM, Qwen3Config

  from llm_dag_tracer import trace_model, verify

  cfg = Qwen3Config(
    hidden_size=32,
    head_dim=8,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=32,
    sliding_window=3,
    use_sliding_window=True,
    max_window_layers=1,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, batch_size=2, seq_len=6, cache_len=5, enrich=False)
  full, sliding = [n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"]
  assert verify.attention_geometry(model, graph) == "gqa"
  for call in (full, sliding):
    for key, val in (
      ("arg_4", "0.5"),
      ("dropout_p", "nan"),
      ("arg_5", "True"),
      ("is_causal", "True"),
      ("enable_gqa", "True"),
    ):
      call.attrs[key] = val
      with pytest.raises(ValueError, match="SDPA arguments"):
        verify.attention_geometry(model, graph)
      del call.attrs[key]
    call.attrs.update(arg_4="0.0", arg_5="False", enable_gqa="False")
    assert verify.attention_geometry(model, graph) == "gqa"
    call.attrs["is_causal"] = "False"
    with pytest.raises(ValueError, match="SDPA arguments"):
      verify.attention_geometry(model, graph)
    del call.attrs["is_causal"]
    mask = call.inputs.pop()
    with pytest.raises(ValueError, match="SDPA mask"):
      verify.attention_geometry(model, graph)
    call.inputs.append(mask)
    edge = next(e for e in graph.edges if e.dst_node == call.id and e.dst_port == 3)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="SDPA mask"):
      verify.attention_geometry(model, graph)
    graph.edges.append(edge)
  for node in graph.nodes:
    if node.op in ("aten.le.Tensor", "aten.gt.Tensor", "aten.__and__.Tensor"):
      orig = node.op
      node.op = "aten.__or__.Tensor"
      with pytest.raises(ValueError, match="SDPA mask"):
        verify.attention_geometry(model, graph)
      node.op = orig
  lower = next(n for n in graph.nodes if n.op == "aten.sub.Tensor" and n.attrs.get("arg_1") == "3")
  lower.attrs["arg_1"] = "4"
  with pytest.raises(ValueError, match="SDPA mask"):
    verify.attention_geometry(model, graph)
  lower.attrs["arg_1"] = "3"
  if mode == "prefill":
    # Both masks have the same extents. Rewire the edge and the port together.
    link = next(e for e in graph.edges if e.dst_node == sliding.id and e.dst_port == 3)
    saved = link.src_node
    link.src_node = sliding.inputs[3].source_node_id = str(full.inputs[3].source_node_id)
    with pytest.raises(ValueError, match="SDPA mask"):
      verify.attention_geometry(model, graph)
    link.src_node = sliding.inputs[3].source_node_id = saved
  else:
    offset = next(
      n
      for n in graph.nodes
      if n.op == "aten.add.Tensor"
      and n.attrs.get("arg_1") == "3"
      and n.outputs[0].shape == [3]
      and any(
        t.source_node_id == n.id
        for m in graph.nodes
        if m.op == "aten.unsqueeze.default"
        for t in m.inputs
      )
    )
    offset.attrs["arg_1"] = "2"
    with pytest.raises(ValueError, match="SDPA mask"):
      verify.attention_geometry(model, graph)
    offset.attrs["arg_1"] = "3"
  padding = next(n for n in graph.nodes if n.label == "attention_mask")
  padding.label = "input_ids"
  with pytest.raises(ValueError, match="SDPA mask"):
    verify.attention_geometry(model, graph)
  padding.label = "attention_mask"
  assert verify.attention_geometry(model, graph) == "gqa"


@pytest.mark.parametrize("family", ["qwen3", "deepseek_v2", "deepseek_v3"])
def test_projection_geometry_follows_sdpa_inputs(family):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  mla = family.startswith("deepseek")
  options = {"head_dim": 12}
  if mla:
    options = {
      "kv_lora_rank": 12,
      "q_lora_rank": None if family == "deepseek_v2" else 16,
      "qk_nope_head_dim": 8,
      "qk_rope_head_dim": 4,
      "v_head_dim": 8,
      "first_k_dense_replace": 2,
      "n_routed_experts": 4,
      "n_group": 2,
      "topk_group": 1,
      "num_experts_per_tok": 2,
      "moe_intermediate_size": 16,
    }
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=4 if mla else 2,
    intermediate_size=64,
    vocab_size=64,
    num_hidden_layers=2,
    attention_bias=True,
    **options,
  )
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  assert verify.attention_geometry(model, graph) == ("mla" if mla else "gqa")
  if mla:
    table = model.model.rotary_emb
    saved = table.inv_freq
    table.inv_freq = torch.zeros(saved.shape)
    with pytest.raises(ValueError, match="rotary inverse frequencies"):
      verify.attention_geometry(model, graph)
    table.inv_freq = saved
  if family == "deepseek_v3":
    cfg.rope_interleave = False
    with pytest.raises(ValueError, match="rotary"):
      verify.attention_geometry(model, graph)
    cfg.rope_interleave = True
  sdpa = next(n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default")
  scale = sdpa.attrs["scale"]
  for wrong in (-1.0, 0.0, float("inf"), float("nan")):
    sdpa.attrs["scale"] = str(wrong)
    for layer in model.model.layers:
      layer.self_attn.scaling = wrong
    with pytest.raises(ValueError, match="SDPA scale"):
      verify.attention_geometry(model, graph)
  sdpa.attrs["scale"] = scale
  for layer in model.model.layers:
    layer.self_attn.scaling = float(scale)
  output_id = next(w.id for w in graph.weights if w.fqn.endswith("self_attn.o_proj.bias"))
  output_bias = next(t for op in graph.nodes for t in op.inputs if t.weight_id == output_id)
  output_bias.weight_id = None
  with pytest.raises(ValueError, match="output projection"):
    verify.attention_geometry(model, graph)
  output_bias.weight_id = output_id
  rotary = next(
    n
    for n in graph.nodes
    if n.namespace.endswith("rotary_emb") and n.op in ("aten.cos.default", "aten.polar.default")
  )
  original = rotary.op
  rotary.op = "missing"
  with pytest.raises(ValueError, match="rotary"):
    verify.attention_geometry(model, graph)
  rotary.op = original
  mappings = graph.layer_folding.mappings
  graph.layer_folding.mappings = []
  with pytest.raises(ValueError, match="representative"):
    verify.attention_geometry(model, graph)
  graph.layer_folding.mappings = mappings
  last = model.model.layers[-1].self_attn
  head = graph.model.head_dim
  assert head is not None
  graph.model.num_attention_heads = 2
  graph.model.head_dim = head * 2
  with pytest.raises(ValueError, match="num_attention_heads"):
    verify.attention_geometry(model, graph)
  graph.model.num_attention_heads = 4
  graph.model.head_dim = head
  output = last.o_proj
  weight = output.weight
  output.weight = torch.nn.Parameter(weight.reshape(16, -1) if mla else weight.T)
  with pytest.raises(ValueError, match=r"layer 1.*o_proj"):
    verify.attention_geometry(model, graph)
  output.weight = weight
  bias = output.bias
  output.bias = None
  with pytest.raises(ValueError, match="o_proj.bias"):
    verify.attention_geometry(model, graph)
  output.bias = bias
  if mla:
    value = next(op for op in graph.nodes if "scaled_dot_product" in op.op).inputs[2]
    assert value.source_output_index == 1
    value.source_output_index = 0
    with pytest.raises(ValueError, match="split"):
      verify.attention_geometry(model, graph)
    value.source_output_index = 1
    latent = next(t for t in graph.inputs if t.name == "past_kv_latent_0")
    latent.shape[-1] -= 2
    with pytest.raises(ValueError, match="past_kv_latent_0"):
      verify.attention_geometry(model, graph)
    latent.shape[-1] += 2
    last.qk_rope_head_dim += 2
    last.qk_nope_head_dim -= 2
    with pytest.raises(ValueError, match="qk_rope_head_dim"):
      verify.attention_geometry(model, graph)
  else:
    past = next(t for t in graph.nodes if t.label == "past_key_0")
    past.label = "past_value_0"
    with pytest.raises(ValueError, match="key"):
      verify.attention_geometry(model, graph)
    past.label = "past_key_0"
    ids = {
      w.fqn.split(".")[-2]: w.id
      for w in graph.weights
      if w.fqn.endswith(("k_proj.weight", "v_proj.weight"))
    }
    inputs = [t for n in graph.nodes for t in n.inputs if t.weight_id in ids.values()]
    k, v = inputs
    k.weight_id, v.weight_id = v.weight_id, k.weight_id
    with pytest.raises(ValueError, match="key"):
      verify.attention_geometry(model, graph)
    k.weight_id, v.weight_id = v.weight_id, k.weight_id
    last.k_norm = None
    with pytest.raises(ValueError, match="k_norm"):
      verify.attention_geometry(model, graph)


@pytest.mark.parametrize("folded", [False, True])
def test_report_layers_must_match_both_source_graphs(folded):
  from transformers import Qwen2Config

  from llm_dag_tracer import trace_model, verify

  cfg = Qwen2Config(
    hidden_size=32,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    vocab_size=64,
  )
  graphs = [
    trace_model(cfg, mode=mode, seq_len=4, cache_len=4, fold_layers=folded, enrich=False)
    for mode in ("prefill", "decode")
  ]
  rows = [{"stack": "layers", "index": i, "type": "full_attention"} for i in range(4)]
  if folded:
    for row in rows:
      row["representative"] = 0
  identity = graphs[0].model.model_dump(include={"model_id", "config_sha256", "source_revision"})
  profiles = [
    dict(g.trace.model_dump(), folded=g.layer_folding.folded, dtype=g.model.dtype) for g in graphs
  ]
  item = {
    "id": "text",
    "layers": rows,
    "traces": profiles,
    "model_type": "qwen2",
    "resolved_class": "Qwen2ForCausalLM",
  }
  doc = {"identity": identity, "components": [item]}
  verify.bind_layer_rows(doc, graphs[::-1])
  dtype = profiles[1]["dtype"]
  for wrong in (None, "float16" if dtype != "float16" else "bfloat16"):
    profiles[1]["dtype"] = wrong
    with pytest.raises(ValueError, match="decode dtype"):
      verify.bind_layer_rows(doc, graphs)
  profiles[1]["dtype"] = dtype
  original = rows[-1].copy()
  for key, value in (
    ("stack", "blocks"),
    ("index", 2),
    ("type", "sliding_attention"),
    ("representative", 1),
    ("representative", False),
  ):
    rows[-1][key] = value
    with pytest.raises(ValueError, match=f"layer 3.*{key}"):
      verify.bind_layer_rows(doc, graphs)
    rows[-1] = original.copy()
  for key in original:
    del rows[-1][key]
    with pytest.raises(ValueError, match=f"layer 3.*{key}"):
      verify.bind_layer_rows(doc, graphs)
    rows[-1] = original.copy()
  for broken in (graphs[:1], [graphs[1], graphs[1]]):
    with pytest.raises(ValueError, match="mode"):
      verify.bind_layer_rows(doc, broken)
  profiles[1]["cache_len"] += 1
  with pytest.raises(ValueError, match="cache_len"):
    verify.bind_layer_rows(doc, graphs)
  profiles[1]["cache_len"] -= 1
  profiles[0]["folded"] = not folded
  with pytest.raises(ValueError, match="folded"):
    verify.bind_layer_rows(doc, graphs)
  profiles[0]["folded"] = folded
  identity["config_sha256"] = "a" * 64
  with pytest.raises(ValueError, match="config_sha256"):
    verify.bind_layer_rows(doc, graphs)
  identity["config_sha256"] = graphs[0].model.config_sha256
  for graph in graphs:
    graph.model.layer_types[-1] = "sliding_attention"
    with pytest.raises(ValueError, match="layer|mode"):
      verify.bind_layer_rows(doc, graphs)
    graph.model.layer_types[-1] = "full_attention"
  graphs[1].model.source_revision = "b" * 40
  with pytest.raises(ValueError, match="revision|mode"):
    verify.bind_layer_rows(doc, graphs)


def check_causal_masks(cfg, windows):
  import torch
  from generative_cohort import layer_semantics
  from transformers import AutoModel

  from llm_dag_tracer.meta_loader import plan_layer_folding

  model = AutoModel.from_config(cfg, attn_implementation="eager").eval()
  falcon = cfg.model_type == "falcon"
  blocks = model.h if falcon else model.layers
  masks = []

  def record(module, args, kwargs):
    # Falcon can add a positive ALiBi bias to every reachable position.
    masks.append(kwargs["attention_mask"][0] >= 0)

  for block in blocks:
    attention = block.self_attention if falcon else block.self_attn
    attention.register_forward_pre_hook(record, with_kwargs=True)
  with torch.no_grad():
    model(torch.tensor([[1, 2, 3, 4, 5, 6]]), use_cache=False)
  positions = torch.arange(6)
  distance = positions[:, None] - positions
  labels = []
  for mask, window in zip(masks, windows, strict=True):
    expected = (distance >= 0) & (distance < (window or 6))
    assert torch.equal(mask, expected.expand_as(mask))
    labels.append("sliding_attention" if window else "full_attention")
  rows = [{"index": i, "type": label} for i, label in enumerate(labels)]
  for fold in (True, False):
    _, plan = plan_layer_folding(cfg, fold)
    for group in plan.mappings:
      for i in group.original_layer_indices:
        expected_kind = labels[i]
        if cfg.model_type == "smollm3" and len(set(cfg.no_rope_layers)) > 1:
          expected_kind += f":rope={cfg.no_rope_layers[i]}"
        assert group.archetype.split("|")[0] == expected_kind
  assert layer_semantics(blocks, rows)["verified"] == len(rows)
  for wrong in (None, "full_attention" if windows[-1] else "sliding_attention"):
    rows[-1]["type"] = wrong
    with pytest.raises(ValueError, match=f"layer {len(rows) - 1}"):
      layer_semantics(blocks, rows)
  return blocks


@pytest.mark.parametrize(
  "family", ["granite", "granitemoe", "olmo", "olmo2", "olmoe", "falcon", "nemotron", "phi"]
)
@pytest.mark.parametrize("extra", [False, True])
def test_fixed_causal_mask_ignores_foreign_flags(family, extra):
  from generative_cohort import layer_semantics
  from transformers import AutoConfig

  from llm_dag_tracer.meta_loader import plan_layer_folding

  options = {}
  if family == "falcon":
    options.update(new_decoder_architecture=True, num_kv_heads=2, alibi=extra)
  elif family == "nemotron":
    options["num_key_value_heads"] = 2
  elif family in ("olmoe", "granitemoe"):
    options.update(num_experts_per_tok=2)
    options["num_experts" if family == "olmoe" else "num_local_experts"] = 4
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_attention_heads=4,
    intermediate_size=64,
    vocab_size=64,
    num_hidden_layers=2,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  if extra:
    cfg.use_sliding_window = True
    cfg.sliding_window = 3
    cfg.max_window_layers = 1
  blocks = check_causal_masks(cfg, [None, None])
  last = blocks[1].self_attention if family == "falcon" else blocks[1].self_attn
  last.is_causal = False
  with pytest.raises(ValueError, match="layer 1"):
    layer_semantics(blocks, [{"index": i, "type": "full_attention"} for i in range(2)])
  cfg.layer_types = ["full_attention", "sliding_attention"]
  for fold in (False, True):
    with pytest.raises(ValueError, match="layer_types"):
      plan_layer_folding(cfg, fold)


@pytest.mark.parametrize("family", ["dots1", "qwen2_moe", "smollm3"])
@pytest.mark.parametrize("enabled", [False, True])
def test_mixed_mask_selectors(family, enabled):
  from generative_cohort import layer_semantics
  from transformers import AutoConfig

  from llm_dag_tracer.meta_loader import plan_layer_folding

  if family == "dots1":
    options = {
      "n_routed_experts": 4,
      "n_shared_experts": 1,
      "num_experts_per_tok": 2,
      "moe_intermediate_size": 16,
      "first_k_dense_replace": 1,
      "max_window_layers": 2,
      "sliding_window": 3 if enabled else None,
    }
    windows = [None, None, 3, 3]
  elif family == "qwen2_moe":
    options = {
      "num_experts": 4,
      "num_experts_per_tok": 2,
      "moe_intermediate_size": 16,
      "shared_expert_intermediate_size": 16,
      "max_window_layers": 3,
      "use_sliding_window": enabled,
      "sliding_window": 3,
    }
    windows = [3, None, 3, None]
  else:
    options = {"no_rope_layer_interval": 2, "use_sliding_window": enabled, "sliding_window": 3}
    windows = [None, 3, None, 3]
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=64,
    num_hidden_layers=4,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    **options,
  )
  blocks = check_causal_masks(cfg, windows if enabled else [None] * 4)
  rows = [{"index": i, "type": label} for i, label in enumerate(cfg.layer_types)]
  last = blocks[-1].self_attn
  last.sliding_window = 4
  with pytest.raises(ValueError, match="layer 3"):
    layer_semantics(blocks, rows)
  for fold in (True, False):
    cfg.layer_types[-1] = "unknown"
    with pytest.raises(ValueError, match="layer_types"):
      plan_layer_folding(cfg, fold)
    cfg.layer_types[-1] = "sliding_attention"
    cfg.sliding_window = 0
    with pytest.raises(ValueError, match="sliding_window"):
      plan_layer_folding(cfg, fold)
    cfg.sliding_window = 3


def test_smollm3_full_masks_preserve_rotary_selection():
  import torch
  from generative_cohort import layer_semantics
  from transformers import AutoModel, DynamicCache, SmolLM3Config

  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = SmolLM3Config(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    no_rope_layers=[1, 0, 1, 0],
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
  )
  reduced, plan = plan_layer_folding(cfg)
  assert [g.original_layer_indices for g in plan.mappings] == [[0, 2], [1, 3]]
  assert reduced.no_rope_layers == [1, 0]
  layers = AutoModel.from_config(cfg, attn_implementation="eager").eval().layers
  rows = [{"index": i, "type": "full_attention"} for i in range(4)]
  # With cos=-1 and sin=0, only rotated keys change sign.
  x = torch.randn(1, 2, 32)
  cache = DynamicCache(config=cfg)
  with torch.no_grad():
    for i, layer in enumerate(layers):
      attn = layer.self_attn
      keys = attn.k_proj(x).view(1, 2, 2, 8).transpose(1, 2)
      attn(x, (-torch.ones(1, 2, 8), torch.zeros(1, 2, 8)), attention_mask=None, cache=cache)
      cached = getattr(cache.layers[i], "keys", None)
      assert isinstance(cached, torch.Tensor)
      assert torch.equal(cached, keys if i % 2 else -keys)
  assert layer_semantics(layers, rows)["verified"] == 4
  layers[-1].self_attn.use_rope = 1
  with pytest.raises(ValueError, match="layer 3"):
    layer_semantics(layers, rows)
  assert cfg.layer_types is not None
  cfg.layer_types[-1] = "sliding_attention"
  cfg.sliding_window = 3
  with pytest.raises(ValueError, match="use_sliding_window"):
    plan_layer_folding(cfg)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "qwen3_moe", "llama"])
@pytest.mark.parametrize("enabled,window", [(True, 3), (False, 3), (True, None), (None, None)])
def test_qwen_and_llama_mask_dispatch(family, enabled, window):
  from transformers import AutoConfig

  options = (
    {}
    if enabled is None
    else {"use_sliding_window": enabled, "sliding_window": window, "max_window_layers": 1}
  )
  if family == "qwen3_moe":
    options.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16)
  cfg = AutoConfig.for_model(
    family,
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    num_hidden_layers=2,
    **options,
  )
  active = window if enabled and family != "llama" else None
  check_causal_masks(cfg, [active if family == "qwen3_moe" else None, active])


def indexed_config(**options):
  from transformers import DeepseekV32Config

  return DeepseekV32Config(
    vocab_size=64,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_hidden_layers=2,
    intermediate_size=64,
    kv_lora_rank=8,
    q_lora_rank=16,
    qk_nope_head_dim=4,
    qk_rope_head_dim=4,
    v_head_dim=8,
    first_k_dense_replace=2,
    index_head_dim=8,
    index_n_heads=2,
    **options,
  )


@pytest.mark.parametrize(
  "name,value",
  [("index_head_dim", 2), ("index_n_heads", 0), ("index_topk", -1), ("q_lora_rank", 0)],
)
def test_indexed_dimensions_checked_before_folding(name, value):
  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = indexed_config(index_topk=3)
  setattr(cfg, name, value)
  with pytest.raises(ValueError, match=name):
    plan_layer_folding(cfg, fold_layers=True)


@pytest.mark.parametrize("mode,budget", [("prefill", 3), ("decode", 9)])
def test_indexed_projection_and_selection(mode, budget):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = indexed_config(index_topk=budget, attention_bias=True)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=6, cache_len=5, enrich=False)
  assert verify.attention_geometry(model, graph) == "mla"
  signs = [
    n for n in graph.nodes if n.namespace.endswith("/indexer") and n.op == "aten.neg.default"
  ]
  assert len(signs) == 2
  for sign in signs:
    sign.op = "aten.abs.default"
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    sign.op = "aten.neg.default"
    edge = next(e for e in graph.edges if e.dst_node == sign.id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    graph.edges.append(edge)
  splits = [
    n
    for n in graph.nodes
    if n.namespace.endswith("/indexer") and n.op == "aten.split_with_sizes.default"
  ]
  assert len(splits) == 2
  for split in splits:
    for edge in [e for e in graph.edges if e.src_node == split.id]:
      source = next(n for n in graph.nodes if n.id == edge.dst_node).inputs[edge.dst_port]
      old = edge.src_port
      source.source_output_index = edge.src_port = 1 - old
      with pytest.raises(ValueError, match="indexer"):
        verify.attention_geometry(model, graph)
      source.source_output_index = edge.src_port = old
  assert verify.attention_geometry(model, graph) == "mla"
  last = model.model.layers[-1].self_attn.indexer
  last.layer_idx = 0
  with pytest.raises(ValueError, match="layer 1.*indexer"):
    verify.attention_geometry(model, graph)
  last.layer_idx = 1
  selector = getattr(last, "selector", last)
  selector.index_topk += 1
  with pytest.raises(ValueError, match="layer 1.*indexer"):
    verify.attention_geometry(model, graph)
  selector.index_topk -= 1
  top = next(n for n in graph.nodes if n.op == "aten.topk.default")
  selected = next(
    n
    for n in graph.nodes
    if n.inputs and n.inputs[0].source_node_id == top.id and n.inputs[0].source_output_index == 1
  )
  selected.inputs[0].source_output_index = 0
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)
  selected.inputs[0].source_output_index = 1
  top.attrs["arg_1"] = "1"
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)
  top.attrs["arg_1"] = str(min(6, budget))
  sdpa = next(n for n in graph.nodes if "scaled_dot_product" in n.op)
  mask = sdpa.inputs.pop()
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)
  sdpa.inputs.append(mask)
  scatter = next(n for n in graph.nodes if "/indexer" not in n.namespace and "scatter" in n.op)
  index = scatter.inputs[1]
  original = index.source_node_id
  index.source_node_id = top.id
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)
  index.source_node_id = original
  if mode == "decode":
    past = next(n for n in graph.nodes if n.label == "past_indexer_0")
    past.label = "past_indexer_1"
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    past.label = "past_indexer_0"
  assert verify.attention_geometry(model, graph) == "mla"
  wk = next(w.id for w in graph.weights if w.fqn.endswith("indexer.wk.weight"))
  key = next(t for n in graph.nodes for t in n.inputs if t.weight_id == wk)
  key.weight_id = None
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_indexed_scoring_operands(mode):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = indexed_config(index_topk=3)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, batch_size=2, seq_len=6, cache_len=5, enrich=False)
  assert verify.attention_geometry(model, graph) == "mla"
  nodes = {n.id: n for n in graph.nodes}
  sdpa = next(n for n in graph.nodes if "scaled_dot_product_attention" in n.op)
  scale = sdpa.attrs["scale"]
  sdpa.attrs["scale"] = "-1.0"
  with pytest.raises(ValueError, match="SDPA scale"):
    verify.attention_geometry(model, graph)
  sdpa.attrs["scale"] = scale

  def parent(node, slot=0):
    return nodes[node.inputs[slot].source_node_id or ""]

  score, heads = [
    n
    for n in graph.nodes
    if "/indexer" in n.namespace and n.op in ("aten.matmul.default", "aten.einsum.default")
  ]
  relu = parent(heads, 1)
  weight_scale = parent(parent(heads))
  projection = parent(parent(weight_scale))
  edits = [
    (relu, "op", "aten.neg.default"),
    (parent(relu), "attrs", {"arg_1": "-1.0"}),
    (weight_scale, "attrs", {"arg_1": "-1.0"}),
    (weight_scale, "attrs", {}),
    (parent(heads), "attrs", {"arg_1": "-1"}),
    (parent(score), "attrs", {"arg_1": "float16"}),
    (projection, "op", "aten.neg.default"),
    (parent(projection).inputs[0], "source_node_id", "missing"),
    (relu.inputs[0], "source_output_index", 1),
    (heads.inputs[1], "source_node_id", score.id),
    (heads, "attrs", {"arg_2": "True"}),
  ]
  if score.op == "aten.matmul.default":
    edits.append((parent(parent(parent(score, 1))), "attrs", {"arg_1": "-2", "arg_2": "-2"}))
  else:
    edits.append((score, "attrs", {"arg_0": "'bqhd,bkd->bkhq'"}))
  for obj, key, bad in edits:
    old = getattr(obj, key)
    setattr(obj, key, bad)
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    setattr(obj, key, old)
  assert verify.attention_geometry(model, graph) == "mla"
  last = model.model.layers[-1].self_attn.indexer
  getattr(last, "selector", last).softmax_scale = 1.0
  with pytest.raises(ValueError, match="layer 1.*indexer"):
    verify.attention_geometry(model, graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_indexed_kernel_owners_and_consumers(mode):
  import torch
  from operator_gaps import audit
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = indexed_config(index_topk=9)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=6, cache_len=5, enrich=False)
  assert verify.attention_geometry(model, graph) == "mla"
  kinds = {"aten.topk.default", "aten.searchsorted.Tensor", "aten.index_put_.default"}
  kernels = [n for n in graph.nodes if n.op in kinds]
  assert len(kernels) == (3 if mode == "decode" else 2)
  for node in kernels:
    assert node.repeat_count == 2
    owner = node.namespace
    node.namespace += "/other"
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    node.namespace = owner
    node.repeat_count = 1
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    node.repeat_count = 2
    edge = next(e for e in graph.edges if e.src_node == node.id)
    graph.edges.remove(edge)
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    graph.edges.append(edge)
    duplicate = node.model_copy(update={"id": "duplicate"})
    graph.nodes.append(duplicate)
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    graph.nodes.pop()
  assert verify.attention_geometry(model, graph) == "mla"
  work = {r["op"]: r for r in audit([("indexer", graph)])["operators"] if r["op"] in kinds}
  assert all(r["expanded_work"]["flops"] is None for r in work.values())
  assert {r["calls"][0]["id"] for r in work.values()} == {n.id for n in kernels}
  lookup = work["aten.searchsorted.Tensor"]["expanded_work"]
  assert lookup["boundaries"] == 2 * 7
  assert lookup["queries"] == 2 * 9 * graph.trace.seq_len
  if mode == "decode":
    assert work["aten.index_put_.default"]["expanded_work"]["indexed_elements"] == 2 * 8


@pytest.mark.parametrize("batch", [1, 2])
def test_indexed_cache_write_operands(batch):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = indexed_config(index_topk=3)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(
    cfg,
    mode="decode",
    batch_size=batch,
    cache_len=5,
    fold_layers=False,
    enrich=False,
    granularity="aten" if batch == 2 else "module",
  )
  assert verify.attention_geometry(model, graph) == "mla"
  nodes = {n.id: n for n in graph.nodes}

  def producer(edge):
    return nodes[edge.source_node_id or ""]

  first, second = [
    n for n in graph.nodes if n.op == "aten.index_put_.default" and "/indexer" in n.namespace
  ]
  padded, rows, slots, states = second.inputs
  base, steps = producer(slots).inputs
  counts = producer(base).inputs[0]
  output = next(n for n in graph.nodes if n.label == "present_indexer_1")
  edits = [
    (producer(base), "attrs", {"arg_1": "2"}),
    (producer(counts), "attrs", {"arg_1": "1", "arg_2": "-1", "arg_3": "9223372036854775807"}),
    (producer(slots), "op", "aten.sub.Tensor"),
    (producer(rows), "attrs", {"arg_1": "0"}),
    (producer(steps), "attrs", {**producer(steps).attrs, "arg_0": "2"}),
    (producer(padded), "attrs", {"arg_1": "[0, 0, 1, 0]"}),
    (second, "attrs", {"arg_3": "True"}),
    (states, "source_output_index", 1),
    (slots, "dtype", "float32"),
    (output.inputs[0], "source_node_id", first.id),
    (output.inputs[0], "source_node_id", padded.source_node_id),
    (output.inputs[0], "source_output_index", 1),
    (output, "label", "present_indexer_0"),
  ]
  if batch == 1:
    edits.append((producer(states), "attrs", {"arg_1": "[1, 8]"}))
  for obj, key, bad in edits:
    old = getattr(obj, key)
    setattr(obj, key, bad)
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    setattr(obj, key, old)
  assert verify.attention_geometry(model, graph) == "mla"


@pytest.mark.parametrize("mode,budget,batch", [("prefill", 3, 1), ("decode", 9, 2)])
def test_indexed_rank_to_physical_mask(mode, budget, batch):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = indexed_config(index_topk=budget)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, batch_size=batch, seq_len=6, cache_len=5, enrich=False)
  assert verify.attention_geometry(model, graph) == "mla"

  def pick(op, **attrs):
    return next(
      n
      for n in graph.nodes
      if n.op == "aten." + op and all(n.attrs.get(k) == v for k, v in attrs.items())
    )

  write = next(n for n in graph.nodes if "scatter" in n.op and "/indexer" not in n.namespace)
  edits = [
    (pick("topk.default"), "arg_3", "False"),
    (pick("masked_fill.Scalar", arg_2="-inf"), "arg_2", "0"),
    (pick("eq.Scalar", arg_1="-inf"), "arg_1", "0"),
    (pick("masked_fill.Scalar", arg_2="-1"), "arg_2", "0"),
    (pick("searchsorted.Tensor"), "right", "False"),
    (pick("lt.Scalar", arg_1="6"), "arg_1", "7"),
    (write, "arg_1", "1"),
  ]
  if budget > 6:
    edits.append((pick("pad.default", arg_3="-1.0"), "arg_3", "0.0"))
  if write.op == "aten.scatter_.value":
    edits.extend([(write, "arg_3", "False"), (pick("where.ScalarOther", arg_2="6"), "arg_2", "0")])
  else:
    edits.extend([(pick("clamp.default"), "arg_2", "6"), (pick("ne.Scalar"), "arg_1", "1")])
  for node, key, wrong in edits:
    old = node.attrs.copy()
    node.attrs[key] = wrong
    with pytest.raises(ValueError, match="indexer"):
      verify.attention_geometry(model, graph)
    node.attrs = old

  # Equal shapes can hide a different causal limit or the wrong output port.
  top_values = pick("eq.Scalar", arg_1="-inf").inputs[0]
  top_values.source_output_index = 1
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)
  top_values.source_output_index = 0
  upper, lower = pick("ge.Tensor"), pick("lt.Tensor")
  upper.inputs[1], lower.inputs[1] = lower.inputs[1], upper.inputs[1]
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)
  upper.inputs[1], lower.inputs[1] = lower.inputs[1], upper.inputs[1]
  assert verify.attention_geometry(model, graph) == "mla"


@pytest.mark.parametrize("mode", ["prefill", "decode", "grouped", "grouped_decode"])
def test_binary_mask_compaction_work(mode):
  import torch
  from operator_gaps import audit
  from test_upstream import public_config
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  model = None
  if mode == "grouped_decode":
    graph = trace_model(
      public_config("qwen4-35b-a3b"),
      component="text",
      mode="decode",
      cache_len=12,
      batch_size=2,
      enrich=False,
    )
    size, repeat = 2 * 256, 10
  elif mode == "grouped":
    graph = trace_model(public_config("qwen4-35b-a3b"), component="text", seq_len=8, enrich=False)
    size, repeat = 8 * 256, 10
  else:
    cfg = indexed_config(index_topk=3)
    with torch.device("meta"):
      model = AutoModelForCausalLM.from_config(cfg)
    graph = trace_model(cfg, mode=mode, batch_size=2, seq_len=6, cache_len=5, enrich=False)
    size, repeat = 2 * (6 if mode == "prefill" else 1) * 8, 2

  scatter = next(
    n for n in graph.nodes if n.op == "aten.scatter_add_.default" and "/indexer" in n.namespace
  )
  nodes = {n.id: n for n in graph.nodes}

  def work():
    rows = verify.operator_work(graph)["rows"]
    return next(r for r in rows if r["node_id"] == scatter.id)

  row = work()
  assert row["status"] == "unknown" and row["reason"] == "requires_binary_attention_mask"
  assert row["traced_flops"] is row["expanded_flops"] is None
  assert row["if_binary_attention_mask"] == {"traced_flops": size, "expanded_flops": size * repeat}
  census = audit([("control", graph)])
  if mode in ("decode", "grouped_decode"):
    write = next(r for r in census["operators"] if r["op"] == "aten.index_put_.default")
    width = 8 if mode == "decode" else 128
    update = next(n for n in graph.nodes if n.op == write["op"])
    values = torch.empty(update.inputs[3].shape, dtype=getattr(torch, update.inputs[3].dtype))
    assert write["expanded_work"] == {
      "indexed_elements": 2 * width * repeat,
      "flops": None,
      "argument_bytes": (2 * 2 * 8 + values.nbytes) * repeat,
      "result_bytes": 2 * width * values.element_size() * repeat,
    }
  assert census["conditional"]["if_binary_attention_mask"] == {
    "nodes": 1,
    "expanded_nodes": repeat,
    "expanded_flops": size * repeat,
  }
  scatter.flops = size
  with pytest.raises(ValueError, match="conditional"):
    audit([("wrong", graph)])
  scatter.flops = 0

  def check_rejected():
    if model is not None:
      with pytest.raises(ValueError, match="indexer"):
        verify.attention_geometry(model, graph)
    assert "if_binary_attention_mask" not in work()

  def local(op):
    return next(n for n in graph.nodes if n.op == "aten." + op and n.namespace == scatter.namespace)

  for site in (scatter, local("clamp_min.default"), local("gt.Scalar")):
    for edge in [e for e in graph.edges if e.dst_node == site.id]:
      graph.edges.remove(edge)
      check_rejected()
      graph.edges.extend([edge, edge])
      check_rejected()
      graph.edges.pop()
      assert work() == row

  updates = [
    (local("clamp_min.default"), "arg_1", "1"),
    (local("gt.Scalar"), "arg_1", "1"),
    (nodes[scatter.inputs[2].source_node_id or ""], "arg_2", "1"),
    (nodes[scatter.inputs[0].source_node_id or ""], "arg_1", "[1, 1, 1]"),
    (
      next(
        n for n in graph.nodes if n.op == "aten.cumsum.default" and n.attrs.get("dtype") == "int64"
      ),
      "arg_1",
      "0",
    ),
    (scatter, "arg_1", "2"),
  ]
  if mode.startswith("grouped"):
    updates.append((local("floor_divide.default"), "arg_1", "3"))
  if mode == "grouped_decode":
    tail = next(n for n in graph.nodes if n.label == "past_compression_tail_2")
    tail.label = "past_compression_tail_1"
    check_rejected()
    assert "if_binary_attention_mask" not in audit([("wrong", graph)])["conditional"]
    tail.label = "past_compression_tail_2"
    original_ports = graph.inputs
    graph.inputs = [t for t in graph.inputs if t.name != tail.label]
    check_rejected()
    graph.inputs = original_ports
  for node, key, value in updates:
    original = node.attrs[key]
    node.attrs[key] = value
    check_rejected()
    node.attrs[key] = original

  target, index, _ = scatter.inputs
  target.weight_id = "state"
  check_rejected()
  target.weight_id = None
  scatter.repeat_count = repeat + 1
  check_rejected()
  scatter.repeat_count = repeat
  index.source_output_index = None
  check_rejected()
  index.source_output_index = 0
  old = graph.inputs
  graph.inputs = [t for t in old if t.name != "attention_mask"]
  check_rejected()
  graph.inputs = old
  if model is not None:
    assert verify.attention_geometry(model, graph) == "mla"
  assert work() == row


def test_grouped_indexer_prefill():
  from test_upstream import public_config

  from llm_dag_tracer import indexed_attention, trace_model

  config = public_config("qwen4-35b-a3b")
  graph = trace_model(config, component="text", seq_len=8, enrich=False)
  cfg = config["text_config"]
  assert indexed_attention.check_grouped_prefill(graph, cfg) == 10
  edits = [
    ("relu.default", "op", "aten.neg.default"),
    ("sum.dim_IntList", "attrs", {"arg_1": "[-1]"}),
    ("div.Tensor", "attrs", {"arg_1": "1.0"}),
    ("topk.default", "attrs", {"arg_1": "2", "arg_3": "False"}),
    ("searchsorted.Tensor", "attrs", {"out_int32": "True", "right": "False"}),
    ("scaled_dot_product_attention.default", "attrs", {"scale": "-1.0"}),
  ]
  for op, key, wrong in edits:
    node = next(
      n
      for n in graph.nodes
      if n.op == "aten." + op
      and "/self_attn" in n.namespace
      and ("/indexer" in n.namespace or op.startswith("scaled_dot"))
    )
    old = getattr(node, key)
    setattr(node, key, wrong)
    with pytest.raises(ValueError):
      indexed_attention.check_grouped_prefill(graph, cfg)
    setattr(node, key, old)
  # Only the unused compression tail reads the final count directly in prefill.
  live = {n.id for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default"}
  for op in reversed(graph.nodes):
    if op.id in live:
      live.update(t.source_node_id for t in op.inputs if t.source_node_id)
  checked = 0
  for n in graph.nodes:
    if (
      "/indexer" not in n.namespace
      or n.attrs.get("arg_1") != "4"
      or n.op not in ("aten.floor_divide.default", "aten.mul.Tensor")
    ):
      continue
    n.attrs["arg_1"] = "3"
    if n.id in live:
      with pytest.raises(ValueError):
        indexed_attention.check_grouped_prefill(graph, cfg)
      checked += 1
    else:
      assert indexed_attention.check_grouped_prefill(graph, cfg) == 10
    n.attrs["arg_1"] = "4"
  assert checked == 6
  mean = next(
    n
    for n in graph.nodes
    if "/indexer" in n.namespace and n.op == "aten.mean.dim" and n.attrs == {"arg_1": "[2]"}
  )
  mean.attrs["arg_1"] = "[1]"
  with pytest.raises(ValueError):
    indexed_attention.check_grouped_prefill(graph, cfg)
  mean.attrs["arg_1"] = "[2]"
  for field in ("indexer_budget", "indexer_compress_ratio", "indexer_head_dim", "indexer_n_heads"):
    with pytest.raises(ValueError):
      indexed_attention.check_grouped_prefill(graph, {**cfg, field: cfg[field] + 1})
  assert indexed_attention.check_grouped_prefill(graph, cfg) == 10


def test_indexed_shared_prefix_in_unfolded_layers():
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = indexed_config(index_topk=4)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, seq_len=6, fold_layers=False, enrich=False)
  assert verify.attention_geometry(model, graph) == "mla"
  nodes = {n.id: n for n in graph.nodes}
  counts = [
    nodes[n.inputs[0].source_node_id or ""]
    for n in graph.nodes
    if n.op == "aten.searchsorted.Tensor"
  ]
  # Export can reuse the previous layer's two-dimensional mask view.
  assert len(counts) == 2 and counts[1].inputs[0].source_node_id == counts[0].id
  counts[0].inputs[0].source_node_id = counts[0].id
  with pytest.raises(ValueError, match="indexer"):
    verify.attention_geometry(model, graph)
  # The first compaction reads the original prefix directly, before this broken view.
  rows = [r for r in verify.operator_work(graph)["rows"] if r["op"] == "aten.scatter_add_.default"]
  assert [r["reason"] for r in rows] == ["requires_binary_attention_mask", "unverified_compaction"]


@pytest.mark.parametrize("keys,length", [(8, 8), (14, 1)])
def test_indexed_binary_masks_against_physical_tokens(keys, length):
  from itertools import product

  import torch
  from transformers.cache_utils import DynamicCompressedLayer
  from transformers.masking_utils import build_selection_mask
  from transformers.models.deepseek_v32.modeling_deepseek_v32 import (
    prepare_indexer_keys,
    select_indexer_tokens,
  )
  from transformers.models.qwen4_moe.modeling_qwen4_moe import prepare_compression_groups

  masks = list(product((0, 1), repeat=keys))
  counts = torch.nn.functional.pad(torch.tensor(masks).cumsum(1), (1, 0))
  # Nonzero token IDs make writes from padded positions observable.
  states = (
    torch.arange(1, length + 1, dtype=torch.float32).view(1, length, 1).expand(len(masks), -1, -1)
  )
  compact = [[i + 1 for i, bit in enumerate(row[-length:]) if bit] for row in masks]
  expected = torch.tensor([row + [0] * (length - len(row)) for row in compact])
  assert torch.equal(prepare_indexer_keys(states, counts).squeeze(-1), expected)
  if length == keys:
    groups, tail = prepare_compression_groups(states, counts, 4)
    assert torch.equal(groups.reshape(len(masks), -1), expected)
    tails = [row[len(row) // 4 * 4 :] for row in compact]
    assert torch.equal(
      tail.squeeze(-1), torch.tensor([row + [0] * (4 - len(row)) for row in tails])
    )
  else:
    # Every physical token has a unique value. Preserve all valid history,
    # even when padding leaves unused slots before the last physical token.
    cache = DynamicCompressedLayer()
    tokens = (
      torch.arange(1, keys + 1, dtype=torch.float32).view(1, keys, 1).expand(len(masks), -1, -1)
    )
    past = prepare_indexer_keys(tokens[:, :-1], counts[:, :-1])
    cache.update_compressed_states(past, counts[:, :-1], keys - 1)
    current = prepare_indexer_keys(tokens[:, -1:], counts)
    actual = cache.update_compressed_states(current, counts, 1)
    physical = [[i + 1 for i, bit in enumerate(row) if bit] for row in masks]
    expected_cache = torch.tensor([row + [0] * (keys - len(row)) for row in physical])
    assert torch.equal(actual.squeeze(-1), expected_cache)

  # Distinct, nonmonotonic scores. Enumerate physical columns without prefix searches.
  scores = [(5 * i + 3) % keys for i in range(keys)]
  logits = torch.tensor(scores, dtype=torch.float32).repeat(len(masks), length, 1)
  for budget in (3, keys + 2):
    expected_indices = []
    expected_mask = []
    for row in masks:
      for q in range(keys - length, keys):
        visible = [i for i in range(q + 1) if row[i]] if row[q] else []
        ranked = sorted(enumerate(visible), key=lambda pair: scores[pair[0]], reverse=True)
        selected = [i for _, i in ranked[:budget]]
        expected_indices.append(selected + [-1] * (budget - len(selected)))
        expected_mask.append([i in selected for i in range(keys)])
    indices = select_indexer_tokens(logits, counts, budget)
    assert torch.equal(indices, torch.tensor(expected_indices).reshape(len(masks), length, budget))
    mask = build_selection_mask(indices, keys)
    assert torch.equal(mask, torch.tensor(expected_mask).reshape(len(masks), length, keys))


def test_indexed_repeated_boundaries_and_overwritten_padding():
  import torch
  from transformers.cache_utils import DynamicCompressedLayer
  from transformers.masking_utils import build_selection_mask
  from transformers.models.deepseek_v32.modeling_deepseek_v32 import select_indexer_tokens

  # A padding step reserves the next slot. The next valid key must replace it.
  cache = DynamicCompressedLayer()
  counts = torch.tensor([[0, 1, 1, 2], [0, 1, 1, 2]])
  for step, values in enumerate(([1, 2], [0, 0], [3, 4]), 1):
    actual = cache.update_compressed_states(
      torch.tensor(values, dtype=torch.float32).view(2, 1, 1), counts[:, : step + 1], 1
    )
    assert actual[:, 0, 0].tolist() == [1, 2]
    if step == 3:
      assert actual.squeeze(-1).tolist() == [[1, 3, 0], [2, 4, 0]]
  # Right insertion skips the repeated count and maps rank 1 to physical column 2.
  scores = torch.tensor([[[1.0, 3.0, 9.0]], [[5.0, 4.0, 9.0]]])
  selected = select_indexer_tokens(scores, counts, 5)
  assert selected.tolist() == [[[2, 0, -1, -1, -1]], [[0, 2, -1, -1, -1]]]
  repeated = torch.cat([selected, selected[..., :1], torch.full_like(selected[..., :1], 3)], -1)
  assert build_selection_mask(repeated, 3).tolist() == [[[True, False, True]]] * 2


def test_indexed_scores_against_scalar_reference():
  import math

  import torch
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers.cache_utils import DynamicCache
  from transformers.models.deepseek_v32.modeling_deepseek_v32 import DeepseekV32Indexer

  captured = []

  class CaptureScores(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      if func == torch.ops.aten.topk.default:
        captured.append(args[0].clone())
      return func(*args, **(kwargs or {}))

  # Zero-mean keys [a,b,-a,-b,0,0,0,0] let us compute LayerNorm by hand.
  pairs = [(-2, 1), (1, -1), (1, 3), (4, 1), (-1, 2), (1, 2)]
  mask = [1, 0, 1, 1, 1, 1]
  counts = torch.tensor([[0, *mask]]).cumsum(1)
  hidden = torch.zeros(1, 6, 32)
  residual = torch.zeros(1, 6, 16)
  residual[..., 0] = residual[..., 9] = 1
  for i, (a, b) in enumerate(pairs):
    hidden[0, i, :4] = torch.tensor([a, b, -a, -b])
  hidden[..., 8:10] = torch.tensor([2, -1])
  cfg = indexed_config(index_topk=2)
  with torch.random.fork_rng(devices=[]), torch.no_grad():
    indexer = DeepseekV32Indexer(cfg, 0).eval()
    selector = getattr(indexer, "selector", indexer)
    indexer.wq_b.weight.copy_(torch.eye(16))
    indexer.wk.weight.copy_(torch.eye(8, 32))
    selector.get_parameter("weights_proj.weight").copy_(torch.eye(32)[8:10])

  def run(start, end, cache=None):
    cos = torch.ones(1, end - start, 4)
    with CaptureScores():
      indices = indexer(
        hidden[:, start:end],
        residual[:, start:end],
        (cos, torch.zeros_like(cos)),
        counts[:, : end + 1],
        cache=cache,
      )
    (scores,) = captured
    captured.clear()
    return scores[0], indices[0]

  def score(a, b):
    norm = math.sqrt((a * a + b * b) / 4 + 1e-6)
    return (2 * max(a, 0) - max(b, 0)) / (norm * math.sqrt(8) * math.sqrt(2))

  expected = torch.full((6, 6), -math.inf)
  selected = []
  for q, valid in enumerate(mask):
    visible = [(score(*pairs[i]), i) for i in range(q + 1) if valid and mask[i]]
    for rank, (value, _) in enumerate(visible):
      expected[q, rank] = value
    best = [i for _, i in sorted(visible, reverse=True)[:2]]
    selected.append(best + [-1] * (2 - len(best)))
  scores, indices = run(0, 6)
  torch.testing.assert_close(scores, expected)
  assert indices.tolist() == selected
  cache = DynamicCache(config=cfg)
  run(0, 5, cache)
  step, chosen = run(5, 6, cache)
  torch.testing.assert_close(step, expected[-1:])
  assert chosen.tolist() == selected[-1:]
  # A positive scaling error preserves all ranks. Check the actual scores too.
  selector.softmax_scale = 2 * cfg.index_head_dim**-0.5
  doubled, unchanged = run(0, 6)
  torch.testing.assert_close(doubled, 2 * expected)
  assert torch.equal(unchanged, indices) and not torch.allclose(doubled, expected)


def test_indexed_nonbinary_mask_can_overflow_compaction():
  import torch
  from transformers.models.deepseek_v32.modeling_deepseek_v32 import prepare_indexer_keys

  states = torch.ones(1, 2, 1)
  assert torch.equal(prepare_indexer_keys(states, torch.tensor([[0, 1, 2]])), states)
  with pytest.raises(RuntimeError, match="out of bounds"):
    prepare_indexer_keys(states, torch.tensor([[0, 1, 3]]))


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba", "rwkv"])
def test_recurrent_normalization_parameters(family):
  import torch
  from transformers import AutoModelForCausalLM, RwkvConfig

  from llm_dag_tracer import trace_model, verify

  cfg = (
    RwkvConfig(hidden_size=32, num_hidden_layers=2, vocab_size=64, intermediate_size=64)
    if family == "rwkv"
    else mamba_config(family)
  )
  cfg.layer_norm_epsilon = 7e-5
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  for mode in ("prefill", "decode"):
    graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
    check_normalization_edits(model, graph)
    if family == "rwkv":
      assert model.rwkv.ln_out.eps == 1e-5
      norm = next(n for n in graph.nodes if n.namespace == "rwkv/ln_out")
      norm.inputs[1], norm.inputs[2] = norm.inputs[2], norm.inputs[1]
      with pytest.raises(ValueError, match="ln_out"):
        verify.normalization_paths(model, graph)


def mamba_config(family):
  from transformers import AutoConfig

  return AutoConfig.for_model(
    family, vocab_size=128, hidden_size=32, num_hidden_layers=2, state_size=8, conv_kernel=4
  )


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("fp32", [True, False])
@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_selective_residual(family, fp32, mode):
  import torch
  from test_semantics import find, parent, rewire
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = mamba_config(family)
  cfg.residual_in_fp32 = fp32
  cfg.dtype = torch.bfloat16
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=3, cache_len=5, fold_layers=False, enrich=False)
  assert verify.recurrent_geometry(model, graph) == "selective_state"
  if family == "mamba":
    casts = [n for n in graph.nodes if n.inputs and n.inputs[0].name.endswith("1.mixer.A_log")]
    assert len(casts) == 2
    live = casts[-1]
    saved = live.inputs[0].weight_id
    live.inputs[0].weight_id = find(graph, "0.mixer.A_log").inputs[0].weight_id
    with pytest.raises(ValueError, match="selective_state"):
      verify.recurrent_geometry(model, graph)
    live.inputs[0].weight_id = saved
  add = next(
    n for n in graph.nodes if n.namespace == "backbone/layers.1" and n.op == "aten.add.Tensor"
  )
  error = f"{mode} selective residual.*layers.1"
  add.attrs["alpha"] = "0"
  with pytest.raises(ValueError, match=error):
    verify.recurrent_geometry(model, graph)
  add.attrs.clear()
  skip = parent(graph, add)
  if fp32:
    skip.attrs["arg_1"] = "bfloat16"
    with pytest.raises(ValueError, match=error):
      verify.recurrent_geometry(model, graph)
    skip.attrs["arg_1"] = "float32"
  first = next(
    n for n in graph.nodes if n.namespace == "backbone/layers.0" and n.op == "aten.add.Tensor"
  )
  rewire(graph, add, 0, parent(graph, first))
  with pytest.raises(ValueError, match=error):
    verify.recurrent_geometry(model, graph)
  rewire(graph, add, 0, skip)
  edge = next(e for e in graph.edges if e.dst_node == add.id and e.dst_port == 1)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match="selective"):
    verify.recurrent_geometry(model, graph)
  graph.edges.append(edge)
  graph.nodes.reverse()
  assert verify.recurrent_geometry(model, graph) == "selective_state"


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("fold", [True, False])
def test_mamba_decode_has_constant_single_token_work(family, fold):
  from llm_dag_tracer import trace_model

  cfg = mamba_config(family)
  prefill = trace_model(cfg, seq_len=5, fold_layers=fold, enrich=False)
  assert prefill.outputs[0].shape == [1, 5, 128]
  assert any(t.name == "attention_mask" for n in prefill.nodes for t in n.inputs)
  graphs = [
    trace_model(cfg, mode="decode", batch_size=2, cache_len=n, fold_layers=fold, enrich=False)
    for n in (5, 13)
  ]
  for graph in graphs:
    assert graph.outputs[0].shape == [2, 1, 128]
    weights = {w.id for w in graph.weights if w.fqn.endswith(".mixer.in_proj.weight")}
    projections = [n for n in graph.nodes if any(t.weight_id in weights for t in n.inputs)]
    assert len(projections) == (1 if fold else 2)
    assert all(n.inputs[0].shape == [2, 1, 32] for n in projections)
    assert graph.summary.kv_cache is not None
    assert graph.summary.kv_cache.fixed_state_bytes > 0
  short, long = graphs
  assert short.summary.kv_cache == long.summary.kv_cache
  assert short.summary.full_flops == long.summary.full_flops > 0


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
@pytest.mark.parametrize("fold", [True, False])
def test_mamba_transition_requires_the_full_owner_and_state_layout(family, fold):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model, verify

  cfg = mamba_config(family)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  prefill = trace_model(cfg, seq_len=3, fold_layers=fold, enrich=False)
  step = trace_model(cfg, mode="decode", cache_len=3, fold_layers=fold, enrich=False)
  # Persisted graphs have independent boundary and node tensor descriptors.
  step = type(step).model_validate_json(step.model_dump_json())
  for graph in (prefill, step):
    assert verify.recurrent_geometry(model, graph) == "selective_state"
    mixer = model.backbone.layers[-1].mixer
    mixer.layer_idx = 0
    with pytest.raises(ValueError, match="layer 1"):
      verify.recurrent_geometry(model, graph)
    mixer.layer_idx = 1
  for name, tensors in (("past_conv_0", step.inputs), ("present_recurrent_0", step.outputs)):
    port = next(t for t in tensors if t.name == name)
    shape = port.shape
    port.shape = [1, shape[2], shape[1]]
    with pytest.raises(ValueError, match=name):
      verify.recurrent_geometry(model, step)
    port.shape = shape
    node = next(n for n in step.nodes if n.label == name)
    node.outputs[0].name = "other_layer"
    with pytest.raises(ValueError, match=name):
      verify.recurrent_geometry(model, step)
    node.outputs[0].name = name
  assert check_cache_step(model, step)["layers"] == 2


@pytest.fixture
def mtp_control(tmp_path):
  from typing import Any

  import torch
  from safetensors.torch import save_file
  from transformers import LlamaConfig, LlamaForCausalLM
  from transformers.modeling_layers import MtpModel

  cfg = LlamaConfig(
    vocab_size=16,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=1,
    pad_token_id=0,
    eos_token_id=None,
    dtype=torch.float32,
  )
  cfg.num_mtp_layers = 3
  with torch.random.fork_rng(devices=[]), torch.no_grad():
    model = LlamaForCausalLM(cfg).eval()
    model.config.name_or_path = str(tmp_path)
    # Supply the local MTP key convention on this instance only.
    model._keys_to_ignore_on_load_unexpected = [r"^mtp\."]
    mtp: Any = MtpModel(model, 3).eval()
    for module in (model, mtp):
      for p in module.parameters():
        p.fill_(1 if p.ndim == 1 else 0)
    model.model.embed_tokens.weight.copy_(torch.eye(16))
    model.lm_head.weight.copy_(torch.eye(16).roll(1, 0))
    for layer in mtp.layers:
      layer.eh_proj.weight[:, :16].copy_(torch.eye(16))
    mtp.layers[0].eh_proj.weight[7, 6] = 2
    mtp.layers[1].eh_proj.weight[9, 8] = 2
    weights = {f"mtp.layers.{k}": v for k, v in mtp.layers.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
  return model, torch.tensor([[12, 11, 13, 1]])


@pytest.mark.parametrize("budget", [9, 10, 11, 12])
def test_mtp_steps(mtp_control, budget):
  import transformers
  from generative_cohort import check_mtp_steps

  model, ids = mtp_control
  result = check_mtp_steps(model, ids, budget)
  assert result["stored"] == {"layers": 3, "tensors": 39, "elements": 8688}
  assert result["shared_heads"] == 1
  capped = transformers.__version__ != "5.26.0"
  last = budget - 9 if capped else 3
  assert result["executed"] == [0, 3, 3, 3, 3 if last else 0]
  assert result["submitted"] == [0, 3, 3, 2 if capped and budget == 9 else 3, last]
  assert result["accepted"] == [0, 3, 0, 1, budget - 9]
  assert result["retained"] == [4, 8, 9, 11, 3 + budget]
  assert result["tokens"] == list(range(2, 2 + budget))


@pytest.mark.parametrize("change", ["head", "missing", "proposal", "target", "cache", "hidden"])
def test_mtp_rejects_wrong_handoff(mtp_control, change, monkeypatch):
  from copy import deepcopy
  from typing import Any

  from generative_cohort import check_mtp_steps
  from transformers.generation.candidate_generator import MTPCandidateGenerator
  from transformers.modeling_layers import MtpModel

  if change in ("head", "missing", "hidden"):
    load = MtpModel.from_pretrained

    def altered(*a, **kw):
      model = load(*a, **kw)
      if change == "head":
        model.shared_head = deepcopy(model.shared_head)
      elif change == "hidden":
        # Only corrupt the old positions replayed after the first rejected draft.
        def corrupt(_, args, kwargs):
          if kwargs["position_ids"][0, -1] == 9:
            hidden = kwargs["last_hidden_states"].clone()
            hidden[:, 0].zero_()
            kwargs["last_hidden_states"] = hidden

        model.register_forward_pre_hook(corrupt, with_kwargs=True)
      else:
        del model.layers[-1]
      return model

    monkeypatch.setattr(MtpModel, "from_pretrained", staticmethod(altered))
  elif change == "proposal":
    forward: Any = MtpModel.forward

    def swapped(*a, **kw):
      ids, logits, loss = forward(*a, **kw)
      return ids.flip(1), logits, loss

    monkeypatch.setattr(MtpModel, "forward", swapped)
  else:
    candidates = MTPCandidateGenerator.get_candidates

    def changed(self, *a, **kw):
      ids, logits = candidates(self, *a, **kw)
      if not kw["is_first_iteration"]:
        if change == "cache":
          kw["model_outputs"].cache.crop(-1)
        else:
          ids = ids.clone()
          ids[0, -1] += 1
      return ids, logits

    monkeypatch.setattr(MTPCandidateGenerator, "get_candidates", changed)
  with pytest.raises(ValueError, match="MTP.*" + change):
    model, ids = mtp_control
    check_mtp_steps(model, ids, 11)


def cache_tensors(cache):
  result = []
  for layer in cache.layers:
    if getattr(layer, "keys", None) is not None:
      result.extend((layer.keys, layer.values))
    for name in ("conv_states", "recurrent_states"):
      state = getattr(layer, name, {}).get(0)
      if state is not None:
        result.append(state)
  return result


@pytest.mark.parametrize(
  "family,start",
  [(f, n) for f in ("mamba", "falcon_mamba") for n in (1, 3, 4, 5)]
  + [(f, 5) for f in ("qwen2", "qwen3_next", "zamba")],
)
def test_consecutive_decode_matches_full_prefix(family, start):
  import torch
  from transformers import AutoModelForCausalLM, Qwen2Config

  from llm_dag_tracer.meta_loader import DecodeWrapper, _build_decode_cache_plan

  if family == "qwen2":
    cfg = Qwen2Config(
      vocab_size=128,
      hidden_size=32,
      intermediate_size=64,
      num_hidden_layers=2,
      num_attention_heads=4,
      num_key_value_heads=2,
    )
  elif family == "qwen3_next":
    cfg = qwen3_next_config(8)
  elif family == "zamba":
    cfg = zamba_config()
  else:
    cfg = mamba_config(family)
  with torch.random.fork_rng(devices=[]), torch.no_grad():
    torch.manual_seed(388)
    model = AutoModelForCausalLM.from_config(cfg).eval().float()
    ids = torch.randint(1, 128, (2, start + 3))
    native = model(input_ids=ids[:, :start], use_cache=True)
    history = [t.clone() for t in cache_tensors(native.cache)]
    selective = family in ("mamba", "falcon_mamba")
    for past in range(start, start + 3):
      prefix = ids[:, : past + 1]
      token = prefix[:, -1:]
      slots, _, _, _ = _build_decode_cache_plan(
        model, cfg, cfg.num_hidden_layers, 2, past, torch.float32
      )
      wrapper = DecodeWrapper(model, cfg, slots, past)
      inputs = token, torch.ones_like(prefix), torch.full_like(token, past)
      before = [t.clone() for t in history]
      logits, *updated = wrapper(*inputs, *history)
      if family == "zamba" or selective:
        pointers = {t.untyped_storage().data_ptr() for t in updated}
        assert len(pointers) == len(updated)
        assert pointers.isdisjoint(t.untyped_storage().data_ptr() for t in history)
      native = model(input_ids=token, cache=native.cache, use_cache=True)
      full = model(input_ids=prefix, use_cache=selective)
      torch.testing.assert_close(logits, full.logits[:, -1:])
      torch.testing.assert_close(logits, native.logits)
      if selective:
        for current, expected in zip(updated, cache_tensors(full.cache), strict=True):
          torch.testing.assert_close(current, expected)
        for i in range(len(history)):
          wrong = list(history)
          wrong[i] = history[(i + 2) % len(history)]
          other = wrapper(*inputs, *wrong)
          assert not torch.allclose(other[i + 1], updated[i])
      for current, expected in zip(updated, cache_tensors(native.cache), strict=True):
        torch.testing.assert_close(current, expected)
      for original, consumed in zip(before, history, strict=True):
        torch.testing.assert_close(original, consumed, rtol=0, atol=0)
      # A second sequence supplies a different history with identical dimensions.
      swapped = wrapper(*inputs, *(t.flip(0) for t in history))
      assert not torch.allclose(swapped[0], logits)
      history = updated


@pytest.mark.parametrize(
  "family,window",
  [("qwen3", 2), ("qwen3", 5)]
  + [(f, None) for f in ("lfm2", "bamba", "qwen3_next", "zamba", "mamba", "falcon_mamba")],
)
def test_long_cache_continuity(family, window):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer.meta_loader import DecodeWrapper, _build_decode_cache_plan

  selective = family in ("mamba", "falcon_mamba")
  if selective:
    cfg = mamba_config(family)
  elif family == "qwen3_next":
    cfg = qwen3_next_config(8)
  elif family == "zamba":
    cfg = zamba_config()
  else:
    options = {
      "qwen3": {
        "head_dim": 16,
        "use_sliding_window": True,
        "sliding_window": window,
        "layer_types": ["sliding_attention", "full_attention"],
      },
      "lfm2": {"layer_types": ["conv", "full_attention"], "block_multiple_of": 8},
      "bamba": {
        "attn_layer_indices": [1],
        "mamba_n_heads": 8,
        "mamba_d_head": 16,
        "mamba_d_state": 8,
        "mamba_n_groups": 1,
        "mamba_expand": 2,
        "mamba_chunk_size": 8,
      },
    }
    cfg = AutoConfig.for_model(
      family,
      hidden_size=64,
      num_hidden_layers=2,
      num_attention_heads=4,
      num_key_value_heads=2,
      intermediate_size=128,
      vocab_size=128,
      **options[family],
    )
  with torch.random.fork_rng(devices=[]), torch.no_grad():
    torch.manual_seed(552)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.randint(1, 100, (2, 261))
    # Cached selective scans consume the recurrent state only on single-token steps.
    ends = [127] if selective else [2, 5, 63, 64, 65, 127]
    ends.extend(range(128, 134))
    if not selective:
      ends.extend([191, 192, 193])
    ends.extend(range(255, 262))
    cache, start, history = None, 0, []
    for end in ends:
      if selective and end == 255:
        cache, start = None, 0
      prefix, current = ids[:, :end], ids[:, start:end]
      positions = torch.arange(start, end)[None].expand(2, -1)
      whole = model(input_ids=prefix, use_cache=True)
      # Bamba's default positions restart from zero on each forward.
      kwargs = {"position_ids": positions} if family == "bamba" else {}
      chunk = model(input_ids=current, cache=cache, use_cache=True, **kwargs)
      cache = chunk.cache
      native = cache_tensors(cache)
      torch.testing.assert_close(chunk.logits, whole.logits[:, start:])
      torch.testing.assert_close(native, cache_tensors(whole.cache))
      if window:
        assert [x.shape[2] for x in native] == [min(end, window - 1)] * 2 + [end] * 2
      if end - start > 1:
        history = [t.clone() for t in native]
      else:
        slots, _, _, _ = _build_decode_cache_plan(
          model, cfg, cfg.num_hidden_layers, 2, start, torch.float32
        )
        wrapper = DecodeWrapper(model, cfg, slots, start)
        before = [t.clone() for t in history]
        inputs = current, torch.ones_like(prefix), positions
        logits, *updated = wrapper(*inputs, *history)
        torch.testing.assert_close(history, before, rtol=0, atol=0)
        torch.testing.assert_close(logits, chunk.logits)
        torch.testing.assert_close(updated, native)
        if start == 257:
          if not selective:
            for bad_mask in (inputs[1][:, :-1], inputs[1][:1]):
              with pytest.raises(ValueError, match="attention mask"):
                wrapper(current, bad_mask, positions, *history)
          index = 0
          for slot in slots:
            if slot.kind in ("conv", "recurrent"):
              shortened = history.copy()
              shortened[index] = history[index][..., :-1]
              with pytest.raises(ValueError, match=f"{slot.kind}.*layer {slot.layer_idx}"):
                wrapper(*inputs, *shortened)
            index += 2 if slot.kind == "kv" else 1
          torch.testing.assert_close(history, before, rtol=0, atol=0)
        if start == 127:
          swapped = wrapper(*inputs, *(t.flip(0) for t in history))
          assert not torch.allclose(swapped[0], logits)
          if selective:
            with pytest.raises(ValueError, match="single token"):
              wrapper(
                ids[:, start : start + 3],
                torch.ones_like(ids[:, : start + 3]),
                torch.arange(start, start + 3)[None].expand(2, -1),
                *history,
              )
        history = updated
      start = end


def test_single_position_window_cannot_reuse_old_keys():
  from transformers import Qwen3Config

  from llm_dag_tracer import trace_model

  cfg = Qwen3Config(
    num_hidden_layers=2,
    hidden_size=32,
    intermediate_size=64,
    vocab_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    use_sliding_window=True,
    sliding_window=1,
    layer_types=["sliding_attention", "full_attention"],
  )
  trace_model(cfg, seq_len=7, enrich=False)
  with pytest.raises(ValueError, match="sliding_window=1"):
    trace_model(cfg, mode="decode", cache_len=7, enrich=False)
  cfg.layer_types = ["full_attention"] * 2
  trace_model(cfg, mode="decode", cache_len=7, enrich=False)


def test_native_cache_check_rejects_stale_selective_output():
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model

  cfg = mamba_config("mamba")
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  check_cache_step(model, graph)
  before = next(n for n in graph.nodes if n.label == "past_recurrent_0")
  result = next(n for n in graph.nodes if n.label == "present_recurrent_0")
  result.inputs[0].source_node_id = before.id
  with pytest.raises(ValueError, match="selective_state"):
    check_cache_step(model, graph)


def test_indexed_decode_matches_native_cpu_history():
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer.meta_loader import DecodeWrapper, _build_decode_cache_plan

  cfg = indexed_config(index_topk=3)
  with torch.random.fork_rng(devices=[]), torch.no_grad():
    torch.manual_seed(375)
    model = AutoModelForCausalLM.from_config(cfg).eval()
    ids = torch.arange(12).reshape(2, 6)
    cache = model(input_ids=ids[:, :5], use_cache=True).cache
    slots, _, names, outputs = _build_decode_cache_plan(model, cfg, 2, 2, 5, torch.float32)
    states = [
      t.clone()
      for layer in cache.layers
      for t in (layer.keys, layer.values, layer.compressed_states["indexer"])
    ]
    previous = [t.clone() for t in states]
    step = model(input_ids=ids[:, 5:], cache=cache, use_cache=True)
    wrapper = DecodeWrapper(model, cfg, slots, 5)
    actual = wrapper(ids[:, 5:], torch.ones_like(ids), torch.tensor([[5]]), *states)
    torch.testing.assert_close(actual[0], step.logits)
    for i, layer in enumerate(step.cache.layers):
      assert names[3 * i + 2] == f"past_indexer_{i}"
      assert outputs[3 * i + 2] == f"present_indexer_{i}"
      for j, t in enumerate((layer.keys, layer.values, layer.compressed_states["indexer"])):
        torch.testing.assert_close(actual[1 + 3 * i + j], t)
    for before, after in zip(previous, states, strict=True):
      torch.testing.assert_close(before, after)


@pytest.mark.parametrize("folded", [False, True])
def test_indexed_cache_includes_each_original_layer(folded):
  import torch
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model

  cfg = indexed_config(index_topk=9)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(
    cfg,
    mode="decode",
    cache_len=5,
    batch_size=2,
    dtype="bfloat16",
    fold_layers=folded,
    enrich=False,
  )
  summary = graph.summary.kv_cache
  assert summary and summary.per_layer_elems_per_token == [8 + 4 + 8] * 2
  assert check_cache_step(model, graph)["total_bytes_per_token"] == 80
  scores = [n.inputs[0].shape for n in graph.nodes if n.op == "aten.topk.default"]
  assert scores == [[2, 1, 6]] * (1 if folded else 2)
  state = next(t for t in graph.outputs if t.name == "present_indexer_0")
  state.shape[1] -= 1
  with pytest.raises(ValueError, match="present_indexer_0"):
    check_cache_step(model, graph)
  state.shape[1] += 1
  graph.inputs = [t for t in graph.inputs if t.name != "past_indexer_0"]
  with pytest.raises(ValueError, match="past_indexer_0"):
    check_cache_step(model, graph)


@pytest.mark.parametrize("family", ["deepseek_v2", "deepseek_v3", "deepseek_v32"])
def test_deepseek_mask_dispatch_is_independent_of_sparse_ffn(family):
  import torch
  from generative_cohort import layer_semantics
  from transformers import AutoConfig, AutoModel

  from llm_dag_tracer.meta_loader import plan_layer_folding

  indexed = family == "deepseek_v32"
  options = {"index_head_dim": 8, "index_n_heads": 2, "index_topk": 2} if indexed else {}
  cfg = AutoConfig.for_model(
    family,
    vocab_size=64,
    hidden_size=32,
    num_attention_heads=4,
    num_key_value_heads=4,
    num_hidden_layers=2,
    intermediate_size=64,
    kv_lora_rank=8,
    q_lora_rank=16,
    qk_nope_head_dim=4,
    qk_rope_head_dim=4,
    v_head_dim=8,
    n_routed_experts=4,
    n_shared_experts=1,
    num_experts_per_tok=2,
    n_group=2,
    topk_group=1,
    moe_intermediate_size=16,
    first_k_dense_replace=1,
    **options,
  )
  with torch.device("meta"):
    layers = AutoModel.from_config(cfg).layers
  assert [hasattr(b.mlp, "experts") for b in layers] == [False, True]
  if not indexed:
    check_causal_masks(cfg, [None, None])
    cfg.use_sliding_window = True
    cfg.sliding_window = 3
    cfg.max_window_layers = 1
    check_causal_masks(cfg, [None, None])
  expected = "indexed_attention" if indexed else "full_attention"
  rows = [{"type": expected, "index": i} for i in range(2)]
  assert layer_semantics(layers, rows)["verified"] == 2
  rows[1]["type"] = "full_attention" if indexed else "indexed_attention"
  with pytest.raises(ValueError, match="layer 1"):
    layer_semantics(layers, rows)
  rows[1]["type"] = expected
  if indexed:
    layers[1].self_attn.indexer = None
  else:
    layers[1].self_attn.is_causal = False
  with pytest.raises(ValueError, match="layer 1"):
    layer_semantics(layers, rows)
  cfg.layer_types = [expected, "sliding_attention"]
  for folded in (False, True):
    with pytest.raises(ValueError, match="layer_types"):
      plan_layer_folding(cfg, folded)


@pytest.mark.parametrize("family", ["qwen2", "qwen3"])
def test_qwen_sliding_label_requires_a_window(family):
  from transformers import AutoConfig

  from llm_dag_tracer.meta_loader import plan_layer_folding

  cfg = AutoConfig.for_model(family, num_hidden_layers=2, use_sliding_window=False)
  cfg.layer_types = ["full_attention", "sliding_attention"]
  for fold in (True, False):
    with pytest.raises(ValueError, match="sliding_window"):
      plan_layer_folding(cfg, fold)


def test_layer_labels_are_scored_only_with_independent_module_evidence():
  import torch
  import transformers as tf
  from generative_cohort import layer_semantics

  with torch.device("meta"):
    model = tf.Lfm2ForCausalLM(
      tf.Lfm2Config(
        num_hidden_layers=4,
        layer_types=["conv", "full_attention"] * 2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        intermediate_size=64,
        block_multiple_of=8,
      )
    )
  rows = [{"index": i, "type": label} for i, label in enumerate(["conv", "full_attention"] * 2)]
  assert layer_semantics(model.model.layers, rows) == {"observed": 4, "verified": 4, "unknown": 0}
  rows[2]["type"], rows[3]["type"] = rows[3]["type"], rows[2]["type"]
  with pytest.raises(ValueError, match="layer 2"):
    layer_semantics(model.model.layers, rows)
  rows[2]["type"] = None
  with pytest.raises(ValueError, match="layer 2"):
    layer_semantics(model.model.layers, rows)
  assert layer_semantics([torch.nn.Identity()], rows[:1]) == {
    "observed": 1,
    "verified": 0,
    "unknown": 1,
  }


@pytest.mark.parametrize(
  "family,options",
  [
    ("falcon_mamba", {"state_size": 8, "expand": 2, "conv_kernel": 4}),
    ("zamba", {"mamba_d_state": 8, "attn_layer_period": 3, "attn_layer_offset": 2}),
    (
      "bamba",
      {
        "attn_layer_indices": [1, 3],
        "mamba_n_heads": 8,
        "mamba_d_head": 16,
        "mamba_d_state": 8,
        "mamba_n_groups": 1,
        "mamba_expand": 2,
      },
    ),
    (
      "granitemoehybrid",
      {
        "layer_types": ["mamba", "attention"] * 2,
        "mamba_n_heads": 4,
        "mamba_d_state": 8,
        "mamba_chunk_size": 8,
        "shared_intermediate_size": 64,
        "num_local_experts": 0,
        "num_experts_per_tok": 0,
        "position_embedding_type": "nope",
      },
    ),
    (
      "nemotron_h",
      {
        "hybrid_override_pattern": "M-*-",
        "head_dim": 16,
        "mamba_num_heads": 8,
        "mamba_head_dim": 16,
        "n_groups": 2,
        "ssm_state_size": 8,
        "chunk_size": 8,
      },
    ),
  ],
)
def test_hybrid_cache_owners_match_official_state(family, options):
  import torch
  from transformers import AutoConfig, AutoModelForCausalLM

  from llm_dag_tracer import trace_model

  cfg = AutoConfig.for_model(
    family,
    hidden_size=64,
    num_hidden_layers=8 if family == "zamba" else 4,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=4,
    vocab_size=128,
    dtype="bfloat16",
    **options,
  )
  with torch.device("meta"), torch.no_grad():
    model = AutoModelForCausalLM.from_config(cfg).eval().bfloat16()
    layers = model(input_ids=torch.ones((1, 5), dtype=torch.long), use_cache=True).cache.layers
  fixed = sum(
    t.nbytes
    for layer in layers
    for kind in ("conv_states", "recurrent_states")
    for t in getattr(layer, kind, {}).values()
    if t is not None
  )
  graph = trace_model(cfg, mode="decode", cache_len=5, enrich=False)
  summary = graph.summary.kv_cache
  assert summary is not None and summary.fixed_state_bytes == fixed > 0
  assert check_cache_step(model, graph)["fixed_state_bytes"] == fixed
  if family in ("bamba", "granitemoehybrid", "nemotron_h"):
    from llm_dag_tracer import verify

    assert verify.recurrent_geometry(model, graph) == "grouped_state"
    i = 0 if family == "nemotron_h" else 2
    layer = model.model.layers[i]
    module = layer.mixer if family == "nemotron_h" else layer.mamba
    module.layer_idx = 1
    with pytest.raises(ValueError, match=f"layer {i}.*owner"):
      verify.recurrent_geometry(model, graph)
    module.layer_idx = i
    module.n_groups *= 2
    with pytest.raises(ValueError, match=f"layer {i}.*width"):
      verify.recurrent_geometry(model, graph)
    module.n_groups //= 2
    if family == "nemotron_h":
      graph.layer_folding.mappings[1].archetype = "linear_attention|dense"
      with pytest.raises(ValueError, match="schedule"):
        verify.recurrent_geometry(model, graph)
      graph.layer_folding.mappings[1].archetype = "mlp|dense"
    io = {n.label: n for n in graph.nodes if n.kind in ("output", "input")}
    edge = io["present_recurrent_0"].inputs[0]
    previous, edge.source_node_id = edge.source_node_id, io["past_recurrent_0"].id
    with pytest.raises(ValueError, match="grouped_state"):
      check_cache_step(model, graph)
    edge.source_node_id = previous
  state = next(x for x in graph.inputs if x.name.startswith("past_recurrent_"))
  name = state.name
  state.name = "past_recurrent_42"
  with pytest.raises(ValueError, match="past_recurrent"):
    check_cache_step(model, graph)
  state.name = name
  summary.fixed_state_bytes += 1
  with pytest.raises(ValueError, match="fixed_state_bytes"):
    check_cache_step(model, graph)
