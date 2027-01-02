import hashlib
import json
from copy import deepcopy

import pytest
import verification_matrix as matrix
from generative_cohort import load_pins
from test_archive_graphs import capture, causal_capture  # noqa: F401


def test_planned_before_reports(tmp_path):
  pins = load_pins() + load_pins(expansion=True)
  results = [dict(pin, status="passed", stage="report") for pin in pins if not pin.get("skip")]
  results[0].update(status="unsupported", stage="mapping")
  cases = matrix.public_cases(pins, results)
  assert len(cases) == 76
  assert sum(c.get("excluded") == "gated" for c in cases) == 1
  assert cases[0]["native"] == {"status": "unsupported", "stage": "mapping"}
  assert cases[1]["native"]["status"] == "passed"
  assert matrix.read_capture(cases[1], tmp_path, tmp_path / "missing") is None
  assert cases[1]["report"] == "missing"
  assert cases[1]["components"] == ["text"]
  assert matrix.public_cases(pins, results[1:])[0]["native"]["status"] == "missing"
  assert matrix.public_cases(pins, results[::-1]) == matrix.public_cases(pins, results)
  for rows in (
    results + results[:1],
    [dict(results[0], revision="0" * 40)],
    [dict(results[0], status="skipped")],
  ):
    with pytest.raises(ValueError):
      matrix.public_cases(pins, rows)
  with pytest.raises(ValueError):
    matrix.public_cases(pins + pins[:1], results)


def test_reference_binding():
  from llm_dag_tracer.verify import bind_config

  cases = matrix.references()
  assert len(cases) == 27
  assert sum(len(c["components"]) for c in cases) == 29
  for case in cases:
    raw = matrix.reference_input(case)
    cfg = json.loads(raw)

    data = {k: v for k, v in cfg.items() if k not in ("_name_or_path", "_commit_hash")}
    sha = hashlib.sha256(
      json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    identity = {"model_id": None, "config_origin": "declared", "config_sha256": sha}
    doc: dict = {"identity": identity, "components": [{"id": c} for c in case["components"]]}
    assert bind_config(raw, doc) == cfg
    matrix.check_reference(case, doc)
    wrong = deepcopy(doc)
    wrong["identity"]["source_revision"] = "0" * 40
    with pytest.raises(ValueError):
      matrix.check_reference(case, wrong)
    with pytest.raises(ValueError):
      matrix.check_reference(case, dict(doc, components=[]))
    matrix.check_reference(case, doc)


def test_cell_decisions():
  from llm_dag_tracer.verify import _row

  path = "/components/0/traces/0/cache/fixed_state_bytes"
  root = path.rsplit("/", 1)[0]
  proof = {"state": "known", "sources": [{"kind": "graph", "locator": "cache"}]}
  doc = {"evidence": {root: proof}}

  def compare(observed, expected, mode="decode", extra=()):
    row = _row(doc, "fixed_state_bytes", path, observed, expected, "GraphIR", "bytes")
    return matrix.cell(doc, "text", "cache", [row, *extra], profile={"mode": mode})

  zero = compare(0, 0)
  assert zero["status"] == "verified"
  assert zero["comparisons"][0]["evidence"] == proof
  assert compare(False, 0)["status"] == "mismatch"
  assert compare(False, False)["status"] == "verified"
  assert compare(None, 0)["status"] == "unknown"
  assert compare(0, None)["status"] == "unknown"
  other = compare(1, 0, "prefill")
  assert other["status"] == "mismatch" and zero["profile"] != other["profile"]
  assert compare(0, 0, extra=compare(0, 1)["comparisons"])["status"] == "mismatch"
  for state in ("unknown", "conflict", "unsupported", "not_applicable"):
    doc["evidence"][path] = {"state": state, "reason": "child"}
    assert compare(0, 0)["status"] == ("unknown" if state == "not_applicable" else state)
  doc["evidence"].pop(path)
  assert compare(0, 0) == zero
  assert compare(0, 0, extra=zero["comparisons"]) == zero
  with pytest.raises(ValueError):
    compare(0, 0, extra=[dict(zero["comparisons"][0], unit="tokens")])


def test_cell_keeps_alias_conflicts():
  from llm_dag_tracer.verify import compare_config

  doc = {
    "components": [{"id": "text", "model_type": "gpt2", "architecture": {"hidden_size": 12}}],
    "evidence": {},
  }
  rows = compare_config({"model_type": "gpt2", "n_embd": 12, "hidden_size": 13}, doc, "text")
  conflict = matrix.cell(
    doc, "text", "architecture", [r for r in rows if r["field"] == "hidden_size"]
  )
  assert conflict["status"] == "conflict"
  assert len(conflict["comparisons"][0]["declarations"]) == 2


def test_full_model_does_not_backfill_raw_rotary_settings():
  cfg = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "rope_scaling": {"type": "linear", "factor": 2.0},
    "num_hidden_layers": 1,
  }
  original = deepcopy(cfg)
  model = matrix.full_model(cfg)
  assert model.config.rope_parameters["rope_type"] == "linear"
  assert cfg == original


def test_configuration_matrix():
  from pathlib import Path

  import transformers
  from test_upstream import public_config

  doc = json.loads((Path(__file__).parents[1] / "examples/qwen3-8b.evidence.json").read_bytes())
  doc["provenance"]["transformers_version"] = transformers.__version__
  cfg = public_config("qwen3-8b")

  def fields():
    return {c["field"]: c for c in matrix.architecture(cfg, doc, 0)}

  before = fields()
  assert len(before) == 18 and before["hidden_size"]["status"] == "verified"
  assert before["num_experts"]["status"] == "not_applicable"
  arch = doc["components"][0]["architecture"]
  width = arch["hidden_size"]
  for bad, expected in ((width + 1, "mismatch"), (None, "unknown")):
    arch["hidden_size"] = bad
    after = fields()
    assert after["hidden_size"]["status"] == expected
    assert [key for key in before if before[key] != after[key]] == ["hidden_size"]
  arch["hidden_size"] = width
  assert fields() == before
  gaps = list(matrix.missing_architecture("text"))
  assert len(gaps) == 18 and {c["status"] for c in gaps} == {"unknown"}


def test_context_cannot_come_from_tokenizer():
  from test_upstream import public_config

  path = "/components/0/architecture/max_position_embeddings"
  arch = {"max_position_embeddings": 2048}
  doc = {
    "components": [{"id": "text", "model_type": "bloom", "architecture": arch}],
    "evidence": {
      path: {"state": "known", "sources": [{"kind": "config", "locator": "model_max_length"}]}
    },
  }
  with pytest.raises(ValueError, match="context"):
    list(matrix.architecture(public_config("bloom-560m"), doc, 0))


def test_parameter_swaps_and_layer_ownership():
  from pathlib import Path

  from test_upstream import FIXTURES

  doc = json.loads((Path(__file__).parents[1] / "examples/qwen3-8b.evidence.json").read_bytes())
  raw = (FIXTURES / "qwen3-8b.json").read_bytes()
  case = next(c for c in matrix.references() if c["name"] == "qwen3-8b")
  lock = {"model_id": case["repo"], "revision": case["revision"], "raw_sha256": case["sha256"]}

  def states():
    checks = matrix.verify_sources(raw, doc, "text", lock)
    return {c["field"]: c["status"] for c in matrix.inventory(doc, 0, checks)}

  original = states()
  item = doc["components"][0]
  counts = item["parameters"]["breakdown"]
  assert original["unique"] == original["representative"] == "verified"
  counts["attention_or_ssm"] += 1
  counts["dense_ffn"] -= 1
  after = states()
  assert after["attention_or_ssm"] == after["dense_ffn"] == "mismatch"
  assert after["unique"] == "verified"
  counts["attention_or_ssm"] -= 1
  counts["dense_ffn"] += 1
  layer = item["layers"][-1]
  layer["representative"] += 1
  assert states()["representative"] == "mismatch"
  layer["representative"] -= 1
  doc["evidence"]["/components/0/parameters/unique"] = {"state": "unknown", "reason": "missing"}
  assert states()["unique"] == "unknown"
  del doc["evidence"]["/components/0/parameters/unique"]
  assert states() == original


def test_parent_deduplication():
  doc: dict = {
    "parent_parameters": {"unique": 100, "shared": 50},
    "evidence": {
      "/parent_parameters": {
        "state": "known",
        "sources": [{"kind": "framework_model", "locator": "parent"}],
      }
    },
  }
  inventory = {"parent": 100, "shared": 50, "text_encoder": 60, "decoder": 90, "parent_only": 0}

  def states():
    return {c["field"]: c["status"] for c in matrix.parent_parameters(doc, inventory)}

  assert states()["unique"] == "verified"
  doc["parent_parameters"]["unique"] = 150
  assert states()["unique"] == "mismatch" and states()["shared"] == "verified"
  del doc["parent_parameters"]["unique"]
  assert states()["unique"] == "unknown"


def test_missing_inventory_keeps_public_slots():
  case = {"cohort": "public", "cells": []}
  matrix.complete_inventory(case)
  keys = {(r["group"], r["field"]) for r in case["cells"]}
  assert ("layers", "representative") in keys and ("parameters", "unique") in keys
  assert len(keys) == len(case["cells"]) == 21
  matrix.complete_inventory(case)
  assert len(case["cells"]) == 21


def test_byte_totals_cannot_hide_dtype_swaps():
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  stats = [
    {"dtype": "float8_e4m3fn", "bytes": 128, "param_count": 128},
    {"dtype": "float32", "bytes": 8, "param_count": 2},
  ]
  pair = {
    "inventory": {
      "header_sha256": "b" * 64,
      "storage_bytes": 136,
      "dtype_breakdown": stats,
      "issues": {},
    }
  }
  case["archive"] = pair

  def cell():
    return next(c for c in matrix.storage_cells(pair) if c["field"] == "storage_bytes")

  clean = cell()
  case["cells"] = [clean]
  assert view(data)["totals"]["counts"]["verified"] == 1
  stats[0]["bytes"] -= 4
  stats[1]["bytes"] += 4
  assert cell()["status"] == "mismatch"
  assert cell()["dtypes"] == ["float32", "float8_e4m3fn"]
  with pytest.raises(ValueError, match="/cases/0/cells/0"):
    view(data)
  stats[0]["bytes"] += 4
  stats[1]["bytes"] -= 4
  stats[1]["param_count"] = 2.0
  assert cell()["status"] == "unknown"
  stats[1]["param_count"] = 2
  assert cell() == clean
  assert view(data)["totals"]["counts"]["verified"] == 1
  for bad in (
    None,
    {},
    {"inventory": None},
    {"inventory": {"dtype_breakdown": stats, "storage_bytes": 136}},
  ):
    case["archive"] = bad
    with pytest.raises(ValueError, match="/cases/0/cells/0"):
      view(data)
  case["archive"] = pair
  assert view(data)["totals"]["counts"]["verified"] == 1


def test_storage_disagreements_are_local():
  inventory = {
    "header_sha256": "a" * 64,
    "storage_bytes": 300,
    "issues": {},
    "dtype_breakdown": [{"dtype": "float32", "bytes": 300, "param_count": 75}],
    "shards": 2,
  }
  pair: dict = {
    "index_sha256": "b" * 64,
    "inventory": inventory,
    "index": {"total_size": 300, "shards": 2},
  }

  def statuses():
    return {c["field"]: c["status"] for c in matrix.storage_cells(pair)}

  clean = statuses()
  assert set(clean.values()) == {"verified"}
  inventory["issues"] = {"projection": ["dtype"]}
  assert statuses() == dict(clean, storage_dtype="mismatch")
  inventory["issues"] = {"early": ["bytes"], "late": ["bytes"]}
  assert statuses() == dict(clean, storage_bytes="mismatch")
  inventory["issues"] = {}
  inventory["dtype_breakdown"][0]["dtype"] = "unknown"
  assert statuses() == dict(clean, storage_bytes="unknown")
  inventory["dtype_breakdown"][0]["dtype"] = "float32"
  inventory["shards"] = 1
  assert statuses() == {k: "mismatch" if k == "shard_ownership" else "unknown" for k in clean}
  inventory["shards"] = 2
  pair["index"]["total_size"] = 600
  assert statuses() == dict(clean, index_total_size="conflict")
  del pair["index"]["total_size"]
  assert statuses()["index_total_size"] == "unknown"
  pair["index"]["total_size"] = 300
  assert statuses() == clean
  single = {"raw_header_sha256": "c" * 64, "inventory": dict(inventory, shards=1)}
  assert {c["field"]: c["status"] for c in matrix.storage_cells(single)}[
    "index_total_size"
  ] == "not_applicable"
  assert {c["status"] for c in matrix.storage_cells(None, "missing_indexed_shards")} == {"unknown"}


def test_smollm_header_ranges_are_independent_of_dtype_claims(tmp_path):
  import math

  from test_sharded_headers import SMOL, full_inventory, paired_header, unpack_pair

  from llm_dag_tracer.verify import compare_header

  raw, path, lock = unpack_pair(tmp_path, SMOL)
  model, tensors = full_inventory(path, SMOL)
  header = paired_header(path, lock)
  assert isinstance(header, bytes)
  data = json.loads(header)
  entries = {k: v for k, v in data.items() if k != "__metadata__"}
  assert entries.keys() == tensors.keys() and len(entries) == 272
  assert json.loads(raw)["torch_dtype"] == "bfloat16"
  offset = 0
  for name in sorted(entries, key=lambda k: entries[k]["data_offsets"][0]):
    entry = entries[name]
    assert entry["shape"] == list(model.get_parameter(name).shape)
    assert entry["dtype"] == "F32" and tensors[name][1] == "bfloat16"
    end = offset + 4 * math.prod(entry["shape"])
    assert entry["data_offsets"] == [offset, end]
    offset = end
  assert offset == 538_060_032 == lock["header"]["file_size"] - 8 - len(header)

  def cells() -> dict[str, dict]:
    expected = {k: (shape, dtype) for k, (shape, dtype) in tensors.items()}
    inv = compare_header(json.dumps(data).encode(), expected)
    return {c["field"]: c for c in matrix.storage_cells({"inventory": inv})}

  original = cells()
  assert original["storage_dtype"]["comparisons"][0]["observed"] == sorted(entries)
  assert original["tensor_shapes"]["status"] == original["storage_bytes"]["status"] == "verified"
  last = max(entries, key=lambda k: entries[k]["data_offsets"][1])
  entries[last]["dtype"] = "BF16"
  bad = cells()
  assert bad["storage_bytes"]["status"] == "mismatch"
  assert bad["storage_bytes"]["tensors"] == [last]
  assert bad["tensor_shapes"]["status"] == "verified"
  assert bad["storage_dtype"]["comparisons"][0]["observed"] == sorted(entries.keys() - {last})
  entries[last]["data_offsets"][1] -= 2 * math.prod(entries[last]["shape"])
  assert cells()["storage_bytes"]["status"] == "verified"
  entries[last]["data_offsets"][1] = offset
  entries[last]["dtype"] = "F32"
  assert cells() == original


def test_graph_bytes_bound_at_capture(tmp_path, monkeypatch):
  from operator_gaps import capture as save

  files = [tmp_path / "prefill", tmp_path / "decode"]
  for p in files:
    p.write_text(p.name)
  root = tmp_path / "graphs"
  monkeypatch.setenv("TRACER_AUDIT_GRAPHS", str(root))
  report = b"report"
  save(files, report)
  group = root / hashlib.sha256(report).hexdigest()
  original = matrix.graph_bytes(group)
  assert original == [b"prefill", b"decode"]
  path = group / "0.json"
  for bad in (b"decode", b"prefill "):
    path.write_bytes(bad)
    with pytest.raises(ValueError, match="digest"):
      matrix.graph_bytes(group)
  path.write_bytes(b"prefill")
  assert matrix.graph_bytes(group) == original
  (group / "1.json").unlink()
  with pytest.raises(ValueError):
    matrix.graph_bytes(group)


def test_native_graphs_follow_pins_and_ignore_unrelated_captures(tmp_path):
  pins = {"org/a": {"revision": "a" * 40}, "org/b": {"revision": "b" * 40}}

  def save(name, repo):
    group = tmp_path / (name * 64)
    group.mkdir()
    model = {"model_id": repo, "source_revision": name * 40}
    (group / "0.json").write_text(json.dumps({"model": model}))
    return group

  save("c", "other/test")
  a = save("a", "org/a")
  with pytest.raises(ValueError, match="missing.*org/b"):
    matrix.native_graphs(tmp_path, pins)
  b = save("b", "org/b")
  assert matrix.native_graphs(tmp_path, pins) == {"org/a": a, "org/b": b}
  raw = (b / "0.json").read_bytes()
  (b / "0.json").write_bytes((a / "0.json").read_bytes())
  with pytest.raises(ValueError, match="duplicate.*org/a"):
    matrix.native_graphs(tmp_path, pins)
  (b / "0.json").write_bytes(raw.replace(b"b" * 40, b"d" * 40))
  with pytest.raises(ValueError, match="revision.*org/b"):
    matrix.native_graphs(tmp_path, pins)
  (b / "0.json").write_bytes(raw)
  assert matrix.native_graphs(tmp_path, pins)["org/b"] == b


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_replay_checks_each_graph_inventory(capture, mode):  # noqa: F811
  raw, doc, _, graphs = capture

  def replay(pair):
    case = {"cohort": "public", "cells": []}
    matrix.compute_report(case, doc, list(pair.values()), json.loads(raw))
    return case

  clean = replay(graphs)
  key = "active_param_count_incl_embedding"
  for value in (None, doc["components"][0]["parameters"]["active_incl_embedding"] + 1):
    data = json.loads(graphs[mode])
    data["summary"][key] = value
    with pytest.raises(ValueError, match=f"{mode} {key}"):
      replay({**graphs, mode: json.dumps(data).encode()})
  assert replay(graphs) == clean


def test_native_replay_catches_coordinated_changes():
  from matrix_report import native_delta, view

  original = parameter_matrix()
  case = original["cases"][0]
  case.update(native={"status": "passed", "stage": "report"}, report_sha256="c" * 64)
  baseline = dict(original, cases=[case])
  candidate = deepcopy(original)
  candidate["numerics"] = {"suites": []}
  rows = candidate["cases"][0]["cells"]
  rows.reverse()
  assert not native_delta(baseline, candidate)["changes"]
  for key, value in (("attention_or_ssm", 31), ("dense_ffn", 21)):
    row = next(c for c in rows if c["field"] == key)
    row["comparisons"][0].update(expected=value, observed=value)
  assert not view(candidate, model="org/a", require_field=["parameters.unique"])["failures"]
  delta = native_delta(baseline, candidate)
  assert {c["field"] for c in delta["changes"]} == {"attention_or_ssm", "dense_ffn"}
  assert delta["models"] == 1 and delta["cells"] == 10
  for edit in (
    {"cells": case["cells"][1:]},
    {"report_sha256": "d" * 64},
    {"native": {"status": "failed"}},
    {"excluded": "gated"},
  ):
    changed = dict(original, cases=[dict(case, **edit)])
    assert native_delta(baseline, changed)["changes"]
  extra = dict(case, repo="org/extra")
  assert native_delta(baseline, dict(original, cases=[case, extra]))["changes"]
  with pytest.raises(ValueError, match="missing native"):
    native_delta(baseline, dict(original, cases=[]))
  with pytest.raises(ValueError, match="duplicate"):
    native_delta(baseline, dict(original, cases=[case, case]))
  assert not native_delta(baseline, original)["changes"]


def test_trace_fields_keep_modes_separate(capture):  # noqa: F811
  raw, doc, lock, graphs = capture

  def fields():
    checked = matrix.verify_sources(raw, doc, "text", lock, graphs=graphs)
    return {
      (c["profile"]["mode"], c["field"]): c["status"] for c in matrix.trace_cells(doc, checked)
    }

  before = fields()
  assert before["decode", "outputs"] == before["prefill", "outputs"] == "verified"
  decode = doc["components"][0]["traces"][0]
  saved = decode["outputs"].pop()
  assert fields()["decode", "outputs"] == "mismatch"
  assert fields()["prefill", "outputs"] == "verified"
  decode["outputs"].append(saved)
  assert fields() == before
  decode["cache_len"] += 1
  with pytest.raises(ValueError, match="cache_len"):
    fields()


@pytest.mark.parametrize("input_kind", ["null", "omitted"])
def test_default_scaling_needs_both_rotary_paths(capture, input_kind):  # noqa: F811
  raw, doc, _, graphs = capture
  item = doc["components"][0]
  graph = matrix.GraphIR.model_validate_json(graphs["decode"])
  cfg = dict(json.loads(raw), rope_theta=graph.model.rope_theta)
  if input_kind == "null":
    cfg["rope_scaling"] = None
  item["architecture"]["rope_theta"] = graph.model.rope_theta
  item["architecture"]["head_dim"] = graph.model.head_dim
  runtime = list(matrix.runtime_cells(cfg, doc, graphs))

  def scaling(paths):
    cells = matrix.architecture(cfg, doc, 0, runtime=paths)
    return next(r for r in cells if r["field"] == "rope_scaling")

  assert scaling([])["status"] == "unknown"
  good = scaling(runtime)
  assert good["status"] == "verified" and good["scope"] == "effective"
  assert good["declaration"]["status"] == "unknown" and good["input"] == input_kind
  assert good["comparisons"][0]["observed"] == {"rope_type": "default", "rotary_width": 8}
  assert scaling([r for r in runtime if r["profile"]["mode"] == "prefill"])["status"] == "unknown"
  wrong = deepcopy(runtime)
  next(r for r in wrong if r["field"] == "attention_geometry")["profile"]["seq_len"] += 1
  assert scaling(wrong)["status"] == "unknown"
  path = "/components/0/architecture/rope_theta"
  doc["evidence"][path] = {"state": "unknown", "reason": "unavailable_metadata"}
  assert scaling(runtime)["status"] == "unknown"
  del doc["evidence"][path]
  assert graph.model.rope_theta is not None
  for base in (None, graph.model.rope_theta + 1):
    changed = graph.model_copy(deep=True)
    changed.model.rope_theta = base
    with pytest.raises(ValueError, match="rotary"):
      list(matrix.runtime_cells(cfg, doc, dict(graphs, decode=changed.model_dump_json().encode())))
  graph.model.rope_scaling = {
    "rope_type": "linear",
    "factor": 2,
    "rope_theta": graph.model.rope_theta,
  }
  altered = dict(graphs, decode=graph.model_dump_json().encode())
  with pytest.raises(ValueError, match="rotary"):
    list(matrix.runtime_cells(cfg, doc, altered))
  assert scaling(list(matrix.runtime_cells(cfg, doc, graphs))) == good


@pytest.mark.parametrize("factor", [0.5, 1.0])
def test_partial_rotary_width_and_evidence(factor):
  cfg = {
    "model_type": "phi3",
    "architectures": ["Phi3ForCausalLM"],
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 64,
    "vocab_size": 64,
    "pad_token_id": 0,
    "eos_token_id": 2,
    "tie_word_embeddings": False,
    "rope_theta": 10000,
    "partial_rotary_factor": factor,
    "rope_scaling": None,
  }
  raw, doc, _, graphs = causal_capture(cfg)
  config = json.loads(raw)
  graph = matrix.GraphIR.model_validate_json(graphs["decode"])
  settings = graph.model.rope_scaling
  assert settings and settings["partial_rotary_factor"] == factor
  arch = doc["components"][0]["architecture"]
  arch.update(head_dim=8, rope_scaling=settings)
  runtime = list(matrix.runtime_cells(config, doc, graphs))

  def scaling():
    cells = matrix.architecture(config, doc, 0, runtime=runtime)
    return next(r for r in cells if r["field"] == "rope_scaling")

  good = scaling()
  assert good["status"] == "verified" and good["scope"] == "effective"
  observed = good["comparisons"][0]["observed"]
  assert observed["rotary_width"] == 8 * factor
  assert observed["unrotated_width"] == 8 * (1 - factor)
  for bad in (True, 0.75):
    settings["partial_rotary_factor"] = bad
    assert scaling()["status"] != "verified"
  settings["partial_rotary_factor"] = factor
  path = "/components/0/architecture/rope_scaling/partial_rotary_factor"
  doc["evidence"][path] = {"state": "unknown", "reason": "unavailable_metadata"}
  assert scaling()["status"] == "unknown"
  del doc["evidence"][path]
  assert scaling() == good


def recurrent_capture(family):
  from recurrent_numerics import tiny_config

  cfg = tiny_config(family).to_dict()
  cfg["architectures"] = ["MambaForCausalLM" if family == "mamba" else "FalconMambaForCausalLM"]
  raw, doc, _, graphs = causal_capture(cfg)
  config = json.loads(raw)
  item = doc["components"][0]
  for layer in item["layers"]:
    layer["type"] = "linear_attention"
  item["architecture"]["max_position_embeddings"] = None
  doc["evidence"]["/components/0/architecture/max_position_embeddings"] = {
    "state": "unknown",
    "reason": "unavailable_metadata",
  }
  return config, doc, graphs


@pytest.mark.parametrize("family", ["mamba", "falcon_mamba"])
def test_recurrent_length_is_not_a_context_limit(family):
  config, doc, graphs = recurrent_capture(family)
  key = "max_position_embeddings"
  config["model_max_length"] = int(1e30)
  baseline = list(matrix.runtime_cells(config, doc, graphs))
  limit = next(
    r for r in matrix.architecture(config, doc, 0, runtime=baseline) if r["field"] == key
  )
  assert limit["status"] == "unknown" and limit["comparisons"][0]["expected"] is None
  for mode in ("prefill", "decode"):
    graph = matrix.GraphIR.model_validate_json(graphs[mode])
    assert graph.model.max_position_embeddings is None
    for value in (graph.trace.cache_len + graph.trace.seq_len, 2048, config["model_max_length"]):
      graph.model.max_position_embeddings = value
      altered = {**graphs, mode: graph.model_dump_json().encode()}
      with pytest.raises(ValueError, match="context"):
        list(matrix.runtime_cells(config, doc, altered))
  assert list(matrix.runtime_cells(config, doc, graphs)) == baseline
  config[key] = 6
  with pytest.raises(ValueError, match="context"):
    list(matrix.runtime_cells(config, doc, graphs))
  for mode, blob in graphs.items():
    graph = matrix.GraphIR.model_validate_json(blob)
    graph.model.max_position_embeddings = config[key]
    graphs[mode] = graph.model_dump_json().encode()
  assert list(matrix.runtime_cells(config, doc, graphs)) == baseline
  # Copying the tokenizer sentinel into all three sources cannot establish a bound.
  config[key] = config["model_max_length"]
  for mode, blob in graphs.items():
    graph = matrix.GraphIR.model_validate_json(blob)
    graph.model.max_position_embeddings = config[key]
    graphs[mode] = graph.model_dump_json().encode()
  with pytest.raises(ValueError, match="context"):
    list(matrix.runtime_cells(config, doc, graphs))


def test_recurrent_inactivity_needs_both_paths_and_full_inventory():
  import torch

  config, doc, graphs = recurrent_capture("mamba")
  inventory = "/components/0/parameters/breakdown"
  doc["evidence"][inventory] = {"state": "known", "sources": [{"kind": "framework_model"}]}
  runtime = list(matrix.runtime_cells(config, doc, graphs))

  def scaling(paths):
    rows = matrix.architecture(config, doc, 0, runtime=paths)
    return next(r for r in rows if r["field"] == "rope_scaling")

  inactive = scaling(runtime)
  assert inactive["status"] == "not_applicable"
  assert inactive["declaration"]["status"] == "unknown"
  assert inactive["comparisons"][0]["evidence"]["state"] == "not_applicable"
  assert scaling([r for r in runtime if r["profile"]["mode"] == "decode"])["status"] == "unknown"
  model = matrix.full_model(config)
  graph = matrix.GraphIR.model_validate_json(graphs["decode"])
  model.backbone.layers[-1].mixer.register_buffer("inv_freq", torch.ones(4))
  with pytest.raises(ValueError, match="rotary"):
    matrix.check_non_rotary(model, graph)
  model = matrix.full_model(config)
  matrix.check_non_rotary(model, graph)
  position = next(n for n in graph.nodes if n.label == "position_ids")
  changed = graph.model_copy(deep=True)
  next(n for n in changed.nodes if n.inputs).inputs[0].source_node_id = position.id
  with pytest.raises(ValueError, match="position"):
    matrix.check_non_rotary(model, changed)
  next(n for n in graph.nodes if n.inputs).op = "aten.sin.default"
  with pytest.raises(ValueError, match="rotary"):
    matrix.check_non_rotary(model, graph)
  del doc["evidence"][inventory]
  assert scaling(runtime)["status"] == "unknown"


def test_cache_child_evidence_has_priority(capture):  # noqa: F811
  raw, doc, _, graphs = capture
  path = "/components/0/traces/0/cache/per_layer_elems_per_token/0"

  def state():
    return {
      r["field"]: r["status"]
      for r in matrix.runtime_cells(json.loads(raw), doc, graphs)
      if r["group"] == "cache"
    }

  before = state()
  assert before["per_layer_elems_per_token"] == "verified"
  doc["evidence"][path] = {"state": "unknown", "reason": "unavailable_metadata"}
  assert state() == dict(before, per_layer_elems_per_token="unknown")
  del doc["evidence"][path]
  assert state() == before


def test_partial_operation_measurements(capture):  # noqa: F811
  _, doc, _, graphs = capture
  graph = matrix.GraphIR.model_validate_json(graphs["decode"])
  trace = doc["components"][0]["traces"][0]

  def recount():
    return {c["field"]: c for c in matrix.compute_cells(doc, graph)}

  clean = recount()
  assert clean["full_flops"]["status"] == "partial"
  assert clean["full_flops"]["comparisons"][0]["status"] == "match"
  assert clean["full_activation_bytes"]["status"] == "verified"
  trace["compute"]["coverage"] = "complete"
  assert recount()["coverage"]["status"] == "mismatch"
  trace["compute"]["coverage"] = "partial"
  assert clean == recount()
  del trace["compute"]["traced_flops"]
  assert recount()["traced_flops"]["status"] == "unknown"


def test_separate_replayed_subtotals(capture):  # noqa: F811
  raw, doc, _, graphs = capture
  model = matrix.full_model(json.loads(raw))
  fresh = [
    row
    for mode in ("prefill", "decode")
    for row in matrix.compute_cells(
      doc, matrix.GraphIR.model_validate_json(graphs[mode]), model=model
    )
  ]
  original = json.loads(json.dumps(fresh))

  def run(rows):
    return matrix.compute_subtotals(rows, fresh)

  clean = run(original)
  checks = clean["checks"]
  assert clean["claims"]["decode"]["full_flops"] == "partial"
  assert checks["decode/traced_products"]["status"] == "verified"
  assert checks["decode/expanded_products"]["by_role"]["output_head"] == 2 * 32 * 128
  assert checks["prefill/sdpa"]["status"] == "reference"
  assert checks["prefill/opaque"]["status"] == "no_sites"
  assert checks["prefill/comparisons"]["status"] == "no_sites"
  assert checks["prefill/functions"]["counts"]["rsqrt"] == 20
  assert checks["prefill/arithmetic"]["flops"] == sum(
    checks["prefill/arithmetic"]["by_op"].values()
  )
  for key in ("explicit_flops", "other", "conditional", "sdpa", "expert_products"):
    rows = deepcopy(original)
    scalar = next(r for r in rows if r["field"] == "scalar_flops")
    del scalar[key]
    with pytest.raises(ValueError, match="prefill/scalar_flops"):
      run(rows)
  for i, row in enumerate(original):
    if row["profile"]["mode"] != "decode":
      continue
    for changed in (original[:i] + original[i + 1 :], [*original, row]):
      with pytest.raises(ValueError, match="decode/" + row["field"]):
        run(changed)
  rows = deepcopy(original)
  traced, full = (
    next(r for r in rows if r["field"] == key) for key in ("traced_flops", "full_flops")
  )
  full["expanded_product_flops"]["attention"] += sum(traced["product_flops"].values())
  with pytest.raises(ValueError, match="prefill/full_flops"):
    run(rows)
  rows = deepcopy(original)
  scalar = next(r for r in rows if r["field"] == "scalar_flops")
  scalar["subtotal"] += scalar["sdpa"]["scalar_flops"]
  with pytest.raises(ValueError, match="prefill/scalar_flops"):
    run(rows)
  assert run(original) == clean


@pytest.mark.parametrize("mode,tokens,keys", [("prefill", 8, 8), ("decode", 1, 14)])
def test_qwen25_dense_subtotals(tmp_path, mode, tokens, keys):
  from test_sharded_headers import unpack_pair

  from llm_dag_tracer import trace_model

  raw, _, _ = unpack_pair(tmp_path, "Qwen/Qwen2.5-7B-Instruct")
  cfg = json.loads(raw)
  graph = trace_model(cfg, mode=mode, seq_len=8, cache_len=13, enrich=False)
  model = matrix.full_model(cfg)
  # Independent pinned dimensions. A single traced block stands for all 28.
  depth, h, kv, width, vocab, head = 28, 3584, 512, 18944, 152064, 128
  block = 2 * h * (h + kv) + 3 * h * width + 2 * h * keys
  assert sum(matrix.traced_products(graph).values()) == 2 * tokens * (block + h * vocab)
  assert sum(matrix.expanded_products(model, graph).values()) == 2 * tokens * (
    depth * block + h * vocab
  )
  counts = matrix.operator_audit([("graph", graph)])
  scalar = matrix.scalar_work(graph, counts)["explicit_flops"]
  norms = 2 * depth + 1
  # RMSNorm, residuals, Q/K rotation, gated SiLU, QKV biases and shared rotary tables.
  per_token = (
    norms * (4 * h + 1)
    + depth * (2 * h + 3 * (h + kv) + 4 * width + h + 2 * kv)
    + head // 2
    + 2 * head
  )
  assert sum(scalar.values()) == counts["scalar_flops"] == tokens * per_token
  assert counts["sdpa"]["matrix_flops"] == 4 * depth * tokens * h * keys
  assert counts["sdpa"]["scalar_flops"] > 0
  assert matrix.arithmetic.graph_coverage(graph) == "partial"


def test_traced_products_are_replayed_independently(capture):  # noqa: F811
  _, doc, _, graphs = capture
  graph = matrix.GraphIR.model_validate_json(graphs["decode"])

  def recount():
    return next(
      r
      for r in matrix.compute_cells(doc, graph, replay_products=True)
      if r["field"] == "traced_flops"
    )

  clean = recount()
  assert clean["status"] == "partial"
  assert sum(clean["product_flops"].values()) == graph.summary.traced_flops
  assert clean["product_flops"]["aten.scaled_dot_product_attention.default"] == 2 * 2 * 4 * 6 * 8
  trace = doc["components"][0]["traces"][0]
  trace["compute"]["traced_flops"] -= 2
  assert recount()["status"] == "mismatch"
  trace["compute"]["traced_flops"] += 2
  linear = next(n for n in graph.nodes if n.op == "nn.Linear" and len(n.inputs) == 2)
  saved = linear.flops
  linear.flops = 0
  with pytest.raises(ValueError, match=linear.id):
    matrix.traced_products(graph)
  linear.inputs[1].shape[-1] += 1
  with pytest.raises(ValueError, match=linear.id):
    matrix.traced_products(graph)
  linear.inputs[1].shape[-1] -= 1
  linear.flops = saved
  assert recount() == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_products_bind_owners_and_once_only_calls(capture, mode):  # noqa: F811
  raw, doc, _, graphs = capture
  model = matrix.full_model(json.loads(raw))
  graph = matrix.GraphIR.model_validate_json(graphs[mode])

  def recount():
    return next(
      r for r in matrix.compute_cells(doc, graph, model=model) if r["field"] == "full_flops"
    )

  clean = recount()
  length, keys = (4, 4) if mode == "prefill" else (1, 6)
  assert clean["status"] == "partial"
  assert clean["expanded_product_flops"] == {
    "attention": 2 * 2 * length * (32 * (32 + 16 + 16 + 32) + 2 * keys * 32),
    "dense": 2 * 2 * length * 3 * 32 * 64,
    "output_head": 2 * length * 32 * 128,
  }
  assert sum(clean["expanded_product_flops"].values()) == graph.summary.full_flops
  q, o = [next(n for n in graph.nodes if n.label == name) for name in ("q_proj", "o_proj")]
  q.inputs[1], o.inputs[1] = o.inputs[1], q.inputs[1]
  assert matrix.arithmetic.graph_totals(graph)["full_flops"] == graph.summary.full_flops
  with pytest.raises(ValueError, match="owner"):
    recount()
  q.inputs[1], o.inputs[1] = o.inputs[1], q.inputs[1]
  k, v = [next(n for n in graph.nodes if n.label == name) for name in ("k_proj", "v_proj")]
  k.inputs[2], v.inputs[2] = v.inputs[2], k.inputs[2]
  with pytest.raises(ValueError, match="owner"):
    recount()
  k.inputs[2], v.inputs[2] = v.inputs[2], k.inputs[2]
  for op in ("nn.Embedding", "nn.Linear"):
    duplicate = deepcopy(next(n for n in graph.nodes if n.op == op and n.repeat_count == 1))
    duplicate.id += "_extra"
    graph.nodes.append(duplicate)
    graph.summary.num_ops += 1
    with pytest.raises(ValueError, match="once"):
      matrix.expanded_products(model, graph)
    graph.summary.num_ops -= 1
    graph.nodes.pop()
  # Changing a late original block leaves the folded report and all parameter shapes intact.
  import torch

  projection = model.model.layers[1].self_attn.o_proj
  projection.forward = torch.nn.Identity().forward
  with pytest.raises(ValueError, match=r"layers\.1"):
    recount()
  del projection.forward
  assert recount() == clean


def test_full_products_bind_routed_schedule_and_tied_head():
  cfg = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 16,
    "mlp_only_layers": [0, 2],
    "vocab_size": 128,
    "tie_word_embeddings": True,
  }
  from llm_dag_tracer import trace_model

  model = matrix.full_model(cfg)
  graph = trace_model(cfg, seq_len=4, enrich=False)
  clean = matrix.expanded_products(model, graph)
  assert clean["routed"] == 2 * 4 * 2 * 2 * 3 * 32 * 16
  assert clean["router"] == 2 * 4 * 2 * 32 * 4
  assert clean["output_head"] == 2 * 4 * 32 * 128
  a, b = [n for n in graph.nodes if n.label == "q_proj"]
  assert a.flops == b.flops
  a.repeat_count, b.repeat_count = 1, 3
  with pytest.raises(ValueError, match="repeat"):
    matrix.expanded_products(model, graph)
  a.repeat_count = b.repeat_count = 2
  gate = next(n for n in graph.nodes if n.op == "aten.linear.default")
  original = gate.inputs[1].weight_id
  gate.inputs[1].weight_id = None
  with pytest.raises(ValueError, match="owner"):
    matrix.expanded_products(model, graph)
  gate.inputs[1].weight_id = original
  x, y = (g.original_layer_indices for g in graph.layer_folding.mappings)
  x[-1], y[-1] = y[-1], x[-1]
  with pytest.raises(ValueError, match=r"layers\.2"):
    matrix.expanded_products(model, graph)
  x[-1], y[-1] = y[-1], x[-1]
  assert matrix.expanded_products(model, graph) == clean


def test_scalar_products_and_fused_attention_stay_separate(capture):  # noqa: F811
  raw, doc, _, graphs = capture
  graph = matrix.GraphIR.model_validate_json(graphs["prefill"])
  counts = matrix.operator_audit([("graph", graph)])
  model = matrix.full_model(json.loads(raw))
  scalar = next(
    r for r in matrix.compute_cells(doc, graph, model=model) if r["field"] == "scalar_flops"
  )
  assert scalar["status"] == "partial"
  work = scalar["explicit_flops"]
  assert work["nn.Linear"] == 2 * 4 * (32 + 16 + 16)
  assert work["aten.silu.default"] == 2 * 4 * 64 * 3
  assert work["aten.mean.dim"] == 5 * 4 * 32
  assert sum(work.values()) == scalar["subtotal"]
  assert scalar["other"]["rsqrt"] == 5 * 4
  assert scalar["sdpa"]["exp"] == 2 * 4 * 4 * 4
  assert scalar["sdpa"]["scalar_flops"] == 2 * 4 * 4 * (4 * 4 - 1)
  for addition in (work["nn.Linear"], scalar["sdpa"]["scalar_flops"]):
    with pytest.raises(ValueError, match="scalar"):
      matrix.scalar_work(graph, dict(counts, scalar_flops=scalar["subtotal"] + addition))
  for key in ("other", "sdpa"):
    with pytest.raises(ValueError, match=key):
      matrix.scalar_work(graph, dict(counts, **{key: {}}))
  for op in ("nn.Linear", "aten.scaled_dot_product_attention.default"):
    site = next(n for n in graph.nodes if n.op == op)
    duplicate = deepcopy(site)
    duplicate.id += "_other"
    edges = [
      e.model_copy(update={"dst_node": duplicate.id}) for e in graph.edges if e.dst_node == site.id
    ]
    graph.edges.extend(edges)
    graph.nodes.append(duplicate)
    graph.summary.num_ops += 1
    with pytest.raises(ValueError, match="duplicate"):
      matrix.scalar_work(graph, counts)
    duplicate.fx_name += "_other"
    with pytest.raises(ValueError, match="duplicate"):
      matrix.scalar_work(graph, counts)
    del graph.edges[-len(edges) :]
    graph.summary.num_ops -= 1
    graph.nodes.pop()
  active = next(n for n in graph.nodes if n.op == "aten.silu.default")
  edge = next(e for e in graph.edges if e.dst_node == active.id)
  graph.edges.remove(edge)
  incomplete = matrix.operator_audit([("graph", graph)])
  assert incomplete["scalar_flops"] == scalar["subtotal"] - work[active.op]
  assert incomplete["other"].get("exp", 0) == counts["other"]["exp"] - 2 * 4 * 64
  with pytest.raises(ValueError, match=active.id):
    matrix.scalar_work(graph, counts)
  graph.edges.append(edge)
  assert matrix.scalar_work(graph, counts) == {"explicit_flops": work}


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("family", ["mamba", "deepseek_v32"])
def test_conditional_arithmetic_matches_full_calls(family, mode):
  import torch
  from test_generative_cohort import indexed_config, mamba_config
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model

  softplus = family == "mamba"
  cfg = mamba_config(family) if softplus else indexed_config(index_topk=3)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
    model.tie_weights()
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
  counts = matrix.operator_audit([("graph", graph)])
  assert sum(matrix.scalar_work(graph, counts)["explicit_flops"].values()) == counts["scalar_flops"]
  clean = matrix.expanded_products(model, graph)
  kind = "softplus" if softplus else "if_binary_attention_mask"
  bounds = counts["conditional"][kind]
  size = 2 * (4 if mode == "prefill" else 1) * (64 if softplus else 8)
  if softplus:
    assert bounds["exp"] == bounds["log1p"] == [0, size]
    bounds["exp"][1] -= 1
  else:
    assert bounds["expanded_flops"] == size
    bounds["expanded_flops"] += 1
  with pytest.raises(ValueError, match="conditional"):
    matrix.scalar_work(graph, counts)
  counts = matrix.operator_audit([("graph", graph)])
  op = "aten.softplus.default" if softplus else "aten.scatter_add_.default"
  site = next(
    n for n in graph.nodes if n.op == op and n.outputs[0].dtype.startswith(("float", "bfloat"))
  )
  saved = site.attrs.copy()
  site.attrs["arg_2" if softplus else "arg_1"] = "21" if softplus else "-1"
  with pytest.raises(ValueError, match="conditional"):
    matrix.expanded_products(model, graph)
  site.attrs = saved
  if softplus:
    base = matrix.scalar_work(graph, counts)
    site.attrs = {"arg_1": "2", "arg_2": "2"}
    scaled = matrix.operator_audit([("graph", graph)])
    assert scaled["conditional"][kind]["scalar_flops"] == [size, 2 * size]
    assert matrix.scalar_work(graph, scaled) == base
    site.attrs = saved
  site.op = "aten.detach_.default"
  with pytest.raises(ValueError, match="conditional"):
    matrix.expanded_products(model, graph)
  site.op = op
  edge = next(e for e in graph.edges if e.dst_node == site.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=site.id):
    matrix.scalar_work(graph, counts)
  graph.edges.append(edge)
  operand = site.inputs.pop()
  with pytest.raises(ValueError, match=site.id):
    matrix.scalar_work(graph, counts)
  site.inputs.append(operand)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "kernel,fold,history", [(1, False, 3), (2, True, 1), (4, False, 8), (4, True, 5)]
)
def test_gemma_compute_replay(mode, kernel, fold, history):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model
  from llm_dag_tracer.causal_inventory import full_model

  cfg = tiny_config("recurrent_gemma")
  cfg.conv1d_width, cfg.lru_width = kernel, 48
  cfg.attention_window_size, cfg.num_key_value_heads = 6, 2
  cfg.block_types = ["recurrent"] if history == 5 else ["recurrent", "attention"]
  model = full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(
    cfg,
    mode=mode,
    batch_size=2,
    seq_len=4,
    cache_len=history,
    fold_layers=fold,
    granularity="module" if fold else "aten",
    enrich=False,
  )
  products = matrix.traced_products(graph)
  assert sum(products.values()) == graph.summary.traced_flops
  expanded = matrix.expanded_products(model, graph)
  if mode == "decode":
    from llm_dag_tracer import verify

    update = next(n for n in graph.nodes if n.op == "aten.add_.Tensor")
    carry = next(n for n in graph.nodes if n.id == update.inputs[0].source_node_id)

    def charged():
      return next(r for r in verify.operator_work(graph)["rows"] if r["node_id"] == update.id)[
        "traced_flops"
      ]

    assert charged() == 2 * 48
    for edge in graph.edges[:]:
      if edge.dst_node in (update.id, carry.id):
        graph.edges.remove(edge)
        assert charged() is None
        graph.edges.append(edge)
    assert charged() == 2 * 48
  counts = matrix.operator_audit([("graph", graph)])
  work = matrix.scalar_work(graph, counts)["explicit_flops"]

  recurrent = cfg.layer_types.count("linear_attention")
  calls = 1 if fold else recurrent
  length = 4 if mode == "prefill" else 1
  channels = 2 * length * 48
  # X, Y and output each have 64*48 weights. Two gates each use four 12x12 matrices.
  projections = 3 * channels * 64
  gates = 2 * channels * 12
  # Prefill computes the whole padded output before cropping. Decode uses a sum of products.
  conv = 2 * 48 * (length + kernel - 1) if mode == "prefill" else 0
  assert expanded["recurrent"] == 2 * recurrent * (projections + gates + conv * kernel)
  assert products["aten.baddbmm.default"] == 2 * calls * gates
  assert work["aten.baddbmm.default"] == 2 * recurrent * channels
  assert work.get("aten.add_.Tensor", 0) == (recurrent * channels if mode == "decode" else 0)
  kind = "nn.Conv1d" if fold else "aten.conv1d.default"
  assert products.get(kind, 0) == 2 * calls * conv * kernel
  assert work.get(kind, 0) == recurrent * conv
  assert work.get("aten.sum.dim_IntList", 0) == (0 if conv else recurrent * channels * (kernel - 1))
  assert counts["conditional"]["softplus"]["exp"] == [0, recurrent * 48]
  assert sum(expanded.values()) == graph.summary.full_flops

  first, second = [n for n in graph.nodes if n.op == "aten.baddbmm.default"][:2]
  first.flops += 2
  second.flops -= 2
  with pytest.raises(ValueError, match=first.id):
    matrix.traced_products(graph)
  with pytest.raises(ValueError, match=first.id):
    matrix.expanded_products(model, graph)
  first.flops -= 2
  second.flops += 2
  edge = next(e for e in graph.edges if e.dst_node == first.id)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match=first.id):
    matrix.operator_audit([("graph", graph)])
  with pytest.raises(ValueError):
    matrix.traced_products(graph)
  with pytest.raises(ValueError):
    matrix.expanded_products(model, graph)
  graph.edges.append(edge)
  assert matrix.expanded_products(model, graph) == expanded


@pytest.mark.parametrize("blocks", [["recurrent"], ["recurrent", "attention"]])
def test_gemma_runtime_matrix(blocks):
  from recurrent_numerics import tiny_config

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = blocks
  cfg.num_key_value_heads = 1
  cfg.tie_word_embeddings = False
  raw, doc, _, graphs = causal_capture(
    dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"])
  )
  rows = list(matrix.runtime_cells(json.loads(raw), doc, graphs))
  paths = {(r["field"], r["profile"]["mode"]): r for r in rows if r["group"] == "paths"}
  assert paths["recurrent_gemma_prefill", "prefill"]["status"] == "verified"
  assert paths["recurrent_gemma_state", "decode"]["status"] == "verified"
  attention = [row for (key, _), row in paths.items() if key == "attention_geometry"]
  assert len(attention) == (2 if "attention" in blocks else 0)
  for row in attention:
    assert row["status"] == "verified" and row["comparisons"][0]["observed"] == "mqa"


@pytest.mark.parametrize("width,history", [(48, 1), (48, 2), (64, 1), (64, 2)])
def test_gemma_native_cache_step(width, history, monkeypatch):
  from recurrent_numerics import tiny_config

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types = ["attention", "recurrent"]
  cfg.lru_width, cfg.conv1d_width, cfg.attention_window_size = width, 2, 6
  cfg.tie_word_embeddings = False
  raw, doc, _, graphs = causal_capture(
    dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]), cache_len=history
  )

  def rows():
    return list(matrix.runtime_cells(json.loads(raw), doc, graphs))

  result = rows()
  blocked = width == 48 and history == 1
  (native,) = [r for r in result if r["group"] == "runtime"]
  assert native["field"] == "native_cache_step"
  assert native["profile"]["cache_len"] == history
  assert native["status"] == ("unsupported" if blocked else "verified")
  assert native["comparisons"][0]["observed"] is not blocked
  cache = [r for r in result if r["group"] == "cache"]
  assert len(cache) == 5
  assert {r["status"] for r in cache} == ({"unknown"} if blocked else {"verified"})
  assert {r["status"] for r in result if r["field"] == "recurrent_gemma_state"} == {"verified"}
  if blocked:
    assert native["reason"] == "native_conv_state_width"
    assert native["widths"] == {"initial": 64, "projected": 48}
    assert all(r["comparisons"][0]["source"] == "GraphIR" for r in cache)
    doc["components"][0]["traces"][0]["cache"]["fixed_state_bytes"] += 1
    assert next(r for r in rows() if r["field"] == "fixed_state_bytes")["status"] == "mismatch"
    del doc["components"][0]["traces"][0]["cache"]["fixed_state_bytes"]
    missing = next(r for r in rows() if r["field"] == "fixed_state_bytes")
    assert missing["status"] == "unknown"
    assert missing["comparisons"][0]["reason"] == "missing_observation"

    def unrelated(*args, **kwargs):
      raise RuntimeError("different failure")

    from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (
      RecurrentGemmaRecurrentBlock,
    )

    monkeypatch.setattr(RecurrentGemmaRecurrentBlock, "forward", unrelated)
    with pytest.raises(RuntimeError, match="different failure"):
      rows()


def test_release_control_binding():
  from matrix_controls import bind_control

  for repo in ("deepseek-ai/DeepSeek-OCR", "baidu/Unlimited-SVG"):
    pin = next(p for p in load_pins() if p["repo"] == repo)
    summary = {
      "repo": repo,
      "revision": pin["revision"],
      "raw_sha256": pin["sha256"],
      "task_class": pin["architecture"],
      "scope": "local_replay",
      "parent_verified": False,
    }
    bind_control(pin, summary)
    for edit in (
      {"repo": "another/release"},
      {"raw_sha256": None},
      {"revision": "0" * 40},
      {"parent_verified": True},
      {"task_class": "OtherTask"},
      {"scope": "captured"},
    ):
      with pytest.raises(ValueError):
        bind_control(pin, {**summary, **edit})
    bind_control(pin, summary)


def test_unsupported_kernel_cannot_be_promoted():
  from matrix_controls import unavailable

  row = unavailable("model", "native_kernel", "triton", "not_executed")
  assert row["status"] == "unsupported" and row["comparisons"] == []


def test_control_preserves_numeric_verifier_semantics():
  from matrix_controls import observation

  def status(expected, actual, unit):
    return observation("control", "value", {}, expected, actual, unit, "config", "/value")["status"]

  assert status(10000, 10000.0, "base") == "verified"
  assert status(10000, 10001.0, "base") == "mismatch"
  assert status(1, True, "base") == "mismatch"
  assert status(1, 1.0, "layers") == "mismatch"
  assert status(None, None, "config") == "unknown"


def test_numerical_controls_cannot_grant_release_credit():
  from matrix_controls import numerical_group

  source = {
    "scope": "synthetic_cpu",
    "counts": {"verified": 1},
    "profiles": [
      {"family": "bamba", "status": "verified", "seed": 717, "max_absolute_errors": {"key": 0.0}}
    ],
  }
  result = numerical_group("recurrent", "native", source, 1)
  assert result["scope"] == "synthetic_cpu"
  assert result["tensor_comparison"]["floating_dtype"] == "per_profile"
  video = numerical_group(
    "multimodal", "native", dict(source, scope="synthetic_cpu_from_packed_pixels"), 1
  )
  assert video["tensor_comparison"]["floating_dtype"] == "torch.float32"
  assert result["profiles"][0]["max_absolute_errors"]["key"] == 0
  for change in (
    {"scope": "trained_logits"},
    {"counts": {"verified": 2}},
    {"profiles": []},
    {"profiles": [{"status": "verified", "family": "bamba"}]},
  ):
    with pytest.raises(ValueError):
      numerical_group("recurrent", "native", {**source, **change}, 1)
  with pytest.raises(ValueError):
    numerical_group("recurrent", "public", source, 1)
  assert numerical_group("recurrent", "native", source, 1) == result


@pytest.mark.parametrize("stage", ["prefill", "decode"])
def test_rwkv_decode_needs_real_state(stage):
  from recurrent_numerics import tiny_config
  from transformers import RwkvForCausalLM

  cfg = tiny_config("rwkv").to_dict()
  cfg["architectures"] = ["RwkvForCausalLM"]
  doc = {"components": [{"id": "text", "traces": []}]}

  def first_row():
    return next(matrix.runtime_cells(cfg, doc, {}))

  clean = first_row()
  assert clean["status"] == "verified"
  forward = RwkvForCausalLM.forward

  def incomplete(self, *args, **kwargs):
    output = forward(self, *args, **kwargs)
    assert not isinstance(output, tuple) and output.state is not None
    if (kwargs.get("state") is None) == (stage == "prefill"):
      output.state = None if stage == "prefill" else output.state[:-1]
    return output

  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(RwkvForCausalLM, "forward", incomplete)
    with pytest.raises(ValueError, match=f"RWKV {stage} state"):
      first_row()
  assert first_row() == clean


def test_planned_paths_without_graphs():
  case = {"cohort": "public", "report": "missing", "cells": []}
  matrix.plan_paths(case)
  assert len(case["cells"]) == 39
  assert all(x["status"] == "unknown" and x["reason"] == "missing_report" for x in case["cells"])
  assert {x["profile"]["mode"] for x in case["cells"] if x["group"] == "cache"} == {"decode"}
  case["cells"][0]["status"] = "verified"
  matrix.plan_paths(case)
  assert len(case["cells"]) == 39 and case["cells"][0]["status"] == "verified"


def mixed_matrix():
  doc = {
    "evidence": {"/width": {"state": "known", "sources": [{"kind": "graph", "locator": "width"}]}}
  }
  rows = [
    matrix.cell(
      doc,
      "text",
      "trace",
      [matrix._row(doc, "width", "/width", actual, 8, "graph", "units")],
      profile={"mode": mode},
    )
    for mode, actual in (("prefill", 8), ("decode", 7))
  ]
  rows.append(
    dict(
      rows[0], field="inactive", status="not_applicable", comparisons=[], reason="routing_disabled"
    )
  )
  base = {
    "cohort": "reference",
    "name": "a",
    "repo": "org/a",
    "revision": "a" * 40,
    "sha256": "0" * 64,
    "cells": rows,
  }
  return {
    "version": 1,
    "transformers_version": "pin",
    "cases": [
      base,
      dict(base, name="b", repo="org/b", cells=[]),
      dict(deepcopy(base), name="c", repo="org/c", excluded="gated"),
    ],
  }


def parameter_matrix():
  data = mixed_matrix()
  case = data["cases"][0]
  rows = case["cells"] = []
  case["cohort"] = "public"
  counts = dict.fromkeys(matrix.ParamBreakdown.model_fields, 0)
  counts.update(embedding=12, attention_or_ssm=32, dense_ffn=20)
  for field, value in {"unique": 64, **counts}.items():
    path = "/components/0/parameters/" + ("breakdown/" if field in counts else "") + field
    proof = {"state": "known", "sources": [{"kind": "framework_model", "locator": "summary"}]}
    doc = {"evidence": {path: proof}}
    check = matrix._row(
      doc, field, path, value, value, "framework:AutoModelForCausalLM", "parameters"
    )
    rows.append(matrix.cell(doc, "text", "parameters", [check]))
  return data


@pytest.mark.parametrize("field", ["unique", *matrix.ParamBreakdown.model_fields])
def test_public_parameter_sum(field):
  from matrix_report import view

  data = parameter_matrix()
  case = data["cases"][0]
  options: dict = {"model": "org/a", "field": field, "require_field": ["parameters." + field]}
  clean = view(data, **options)
  assert not clean["failures"]
  row = next(c for c in case["cells"] if c["field"] == field)
  check = row["comparisons"][0]
  for value in (check["observed"] + 1, -1, False, float(check["observed"]), 2**64):
    row["comparisons"] = [dict(check, observed=value, expected=value)]
    with pytest.raises(ValueError, match="evidence at /cases/0/cells/"):
      view(data, **options)
  row["comparisons"] = [check]
  assert view(data, **options) == clean


def test_filtered_unique_requires_independent_roles():
  from matrix_report import view

  data = parameter_matrix()
  case = data["cases"][0]
  rows = case["cells"]
  role = rows[-1]
  check = role["comparisons"][0]
  clean = view(data, field="unique")
  for replacement in (
    [],
    [role, role],
    [dict(role, status="unknown")],
    [dict(role, component="other")],
    [dict(role, profile={"mode": "decode"})],
    [dict(role, unit="bytes", comparisons=[dict(check, unit="bytes")])],
    [dict(role, comparisons=[dict(check, pointer="/components/0/parameters/unique")])],
    [dict(role, comparisons=[dict(check, source="config")])],
    [dict(role, comparisons=[dict(check, evidence={"state": "unknown"})])],
  ):
    case["cells"] = rows[:-1] + replacement
    with pytest.raises(ValueError, match="evidence at /cases/0/cells/0"):
      view(data, field="unique")
    assert not view(data, model="org/b")["totals"]["total"]
  case["cohort"] = "reference"
  case["cells"] = rows[:1]
  assert view(data, field="unique")["totals"] == clean["totals"]
  case.update(cohort="public", cells=rows)
  assert view(data, field="unique") == clean


@pytest.mark.parametrize("declared", [None, "num_experts", "num_local_experts", "n_routed_experts"])
@pytest.mark.parametrize("field", ["active_incl_embedding", "active_excl_embedding"])
def test_public_active_count(field, declared):
  from matrix_report import view

  data = parameter_matrix()
  case = data["cases"][0]
  rows = case["cells"]
  if declared:
    # Four experts of four parameters each. A shared expert always contributes.
    for key, value in {"dense_ffn": 0, "moe_routed": 16, "moe_shared": 4}.items():
      role = next(c for c in rows if c["field"] == key)
      role["comparisons"][0].update(observed=value, expected=value)
    for key, name, value in (
      ("num_experts", declared, 4),
      ("num_experts_per_tok", "num_experts_per_tok", 1),
    ):
      path = "/components/0/architecture/" + key
      sources = [
        {"component": "text", "kind": "config", "locator": name, "mode": mode}
        for mode in ("prefill", "decode")
      ]
      doc = {"evidence": {path: {"state": "known", "sources": sources}}}
      check = matrix._row(doc, key, path, value, value, "/" + name, "experts")
      rows.append(matrix.cell(doc, "text", "architecture", [check]))
  value = (52 if declared else 64) - (12 if field == "active_excl_embedding" else 0)
  path = "/components/0/parameters/" + field
  locator = "summary." + field.replace("active_", "active_param_count_")
  proof = {"state": "known", "sources": [{"kind": "derived", "locator": locator}]}
  doc = {"evidence": {path: proof}}
  check = matrix._row(
    doc, field, path, value, value, "framework:AutoModelForCausalLM", "parameters"
  )
  active = matrix.cell(doc, "text", "parameters", [check])
  rows.append(active)
  options: dict = {"model": "org/a", "field": field, "require_field": ["parameters." + field]}
  clean = view(data, **options)
  assert not clean["failures"]
  for key in ("num_experts", "num_experts_per_tok"):
    inactive = dict(
      active, group="architecture", field=key, status="not_applicable", comparisons=[]
    )
    base = rows if declared else [*rows, inactive]
    for duplicate in ([inactive, *base], [*base, inactive]):
      case["cells"] = duplicate
      with pytest.raises(ValueError, match="evidence"):
        view(data, **options)
      assert view(data, field="unique")["totals"]["counts"] == {"verified": 1}
    case["cells"] = rows
  for other in (value + 1, value - 4, value + 12, float(value), False):
    original = active["comparisons"][0]
    active["comparisons"] = [dict(original, observed=other, expected=other)]
    with pytest.raises(ValueError, match="evidence at /cases/0/cells/"):
      view(data, **options)
    active["comparisons"] = [original]
  if declared:
    for key, bad in (("num_experts", [0, 3, 4.0]), ("num_experts_per_tok", [0, True, 2, 5])):
      expert = next(c for c in rows if c["field"] == key)
      original = expert["comparisons"][0]
      for other in bad:
        expert["comparisons"] = [dict(original, observed=other, expected=other)]
        with pytest.raises(ValueError, match="evidence"):
          view(data, **options)
      expert["comparisons"] = [original]
      for replacement in ([], [expert, expert], [dict(expert, status="unknown")]):
        case["cells"] = [c for c in rows if c is not expert] + replacement
        with pytest.raises(ValueError, match="evidence"):
          view(data, **options)
        assert view(data, field="unique")["totals"]["counts"] == {"verified": 1}
      case["cells"] = rows
  assert view(data, **options) == clean


def cache_matrix():
  data = mixed_matrix()
  case = data["cases"][0]
  case["cohort"] = "public"
  rows = case["cells"] = []
  decode = dict(matrix.PUBLIC_REQUESTS[1], dtype="bfloat16")
  trace = "/components/0/traces/0/"

  def add(group, key, value, unit, path, source, *sources):
    doc = {"evidence": {path: {"state": "known", "sources": list(sources)}}}
    check = matrix._row(doc, key, path, value, value, source, unit)
    profile = decode.copy() if group in ("cache", "trace") else {}
    rows.append(matrix.cell(doc, "text", group, [check], profile=profile))

  add(
    "trace",
    "dtype",
    "bfloat16",
    "dtype",
    trace + "dtype",
    "GraphIR",
    {"component": "text", "kind": "config", "locator": "torch_dtype", "mode": "decode"},
  )
  for key, value, unit in (("num_hidden_layers", 3, "layers"), ("vocab_size", 32, "tokens")):
    add(
      "architecture",
      key,
      value,
      unit,
      "/components/0/architecture/" + key,
      "/" + key,
      *(
        {"component": "text", "kind": "config", "locator": key, "mode": mode}
        for mode in ("prefill", "decode")
      ),
    )
  add(
    "layers",
    "representative",
    [0, 1, 0],
    "indices",
    "/components/0/layers",
    "framework:AutoModelForCausalLM",
    {"kind": "graph", "locator": "layer_folding"},
  )
  for key, value, unit in (
    ("per_layer_elems_per_token", [8, 0, 8], "elements"),
    ("total_elems_per_token", 16, "elements"),
    ("total_bytes_per_token", 32, "bytes"),
    ("fixed_state_bytes", 56, "bytes"),
    ("cache_kind", "hybrid", "layout"),
  ):
    add(
      "cache",
      key,
      value,
      unit,
      trace + "cache/" + key,
      "framework_model:check_cache_step",
      {"kind": "derived", "locator": "summary.kv_cache"},
    )
  add(
    "architecture",
    "layer_types",
    ["full_attention", "linear_attention", "full_attention"],
    "schedule",
    "/components/0/layers",
    "/layer_types",
    {"kind": "graph", "locator": "layer_folding"},
  )
  add(
    "trace",
    "folded",
    True,
    "boolean",
    trace + "folded",
    "/components/0/layers",
    {"kind": "graph", "locator": "layer_folding.folded"},
  )
  for key, prefix, length in (("inputs", "past_", 13), ("outputs", "present_", 14)):
    ports = [
      {"name": prefix + role, "shape": shape, "dtype": dtype}
      for role, shape, dtype in (
        ("key_0", [1, 1, length, 4], "bfloat16"),
        ("value_0", [1, 1, length, 4], "bfloat16"),
        ("conv_1", [1, 4, 3], "bfloat16"),
        ("recurrent_1", [1, 2, 4], "float32"),
      )
    ]
    add("trace", key, ports, "tensors", trace + key, "GraphIR", {"kind": "graph", "locator": key})
  return data, {row["field"]: row for row in rows}


@pytest.mark.parametrize("field", ["total_elems_per_token", "per_layer_elems_per_token"])
def test_public_cache_elements(field):
  from matrix_report import view

  data, cells = cache_matrix()
  options: dict = {
    "model": "org/a",
    "field": field,
    "group": "cache",
    "require_field": ["cache." + field],
  }
  clean = view(data, **options)
  assert not clean["failures"]
  for key, edits in {
    "num_hidden_layers": [True, 3.0, 4],
    "representative": [[0, 1], [0, True, 0], [0, 2, 0], [1, 0, 1], [0, -1, 0]],
    "per_layer_elems_per_token": [[8, 8], [8, False, 8], [8, 0.0, 8], [8, -1, 9], [8, 1, 8]],
    "total_elems_per_token": [17, 16.0, False, -1, 2**64],
  }.items():
    row = cells[key]
    check = row["comparisons"][0]
    for value in edits:
      row["comparisons"] = [dict(check, expected=value, observed=value)]
      with pytest.raises(ValueError, match="evidence at /cases/0/cells/"):
        view(data, **options)
    row["comparisons"] = [check]
  assert view(data, **options) == clean


@pytest.mark.parametrize(
  "key", ["num_hidden_layers", "representative", "per_layer_elems_per_token"]
)
def test_filtered_cache_elements_require_unique_evidence(key):
  from matrix_report import view

  data, cells = cache_matrix()
  case = data["cases"][0]
  row = cells[key]
  check = row["comparisons"][0]
  others = [r for r in case["cells"] if r is not row]
  clean = view(data, field="total_elems_per_token")
  for hidden in (
    [],
    [row, dict(row, status="not_applicable")],
    [dict(row, component="other")],
    [dict(row, profile={"mode": "prefill"})],
    [dict(row, status="unknown")],
    [dict(row, comparisons=[check, check])],
    [dict(row, unit="bytes", comparisons=[dict(check, unit="bytes")])],
    [dict(row, comparisons=[dict(check, pointer="/other")])],
    [dict(row, comparisons=[dict(check, source="GraphIR")])],
    [dict(row, comparisons=[dict(check, evidence=cells["dtype"]["comparisons"][0]["evidence"])])],
  ):
    case["cells"] = [*others, *hidden]
    with pytest.raises(ValueError, match="evidence"):
      view(data, field="total_elems_per_token")
  case["cohort"] = "reference"
  assert view(data, field="total_elems_per_token")["totals"] == clean["totals"]
  case.update(cohort="public", cells=[*others, row])
  assert view(data, field="total_elems_per_token") == clean


def replace_cache_value(cells, key, value):
  cells[key]["comparisons"][0].update(expected=value, observed=value)


@pytest.mark.parametrize(
  "field", ["total_elems_per_token", "per_layer_elems_per_token", "total_bytes_per_token"]
)
def test_cache_growth_from_graph_ports(field):
  from matrix_report import view

  data, cells = cache_matrix()
  opts: dict = {
    "model": "org/a",
    "group": "cache",
    "field": field,
    "require_field": ["cache." + field],
  }
  clean = view(data, **opts)
  assert not clean["failures"]
  for key, value in (
    ("per_layer_elems_per_token", [7, 0, 9]),
    ("representative", [0, 1, 1]),
    ("layer_types", ["full_attention"] * 3),
    ("folded", False),
  ):
    check = cells[key]["comparisons"][0]
    original = check["observed"]
    replace_cache_value(cells, key, value)
    with pytest.raises(ValueError, match="evidence"):
      view(data, **opts)
    replace_cache_value(cells, key, original)
  for key in ("inputs", "outputs", "layer_types", "folded", "dtype"):
    row = cells[key]
    check = row["comparisons"][0]
    for bad in ([], [dict(check, pointer="/components/0/traces/1/" + key)], [check, check]):
      row["comparisons"] = bad
      with pytest.raises(ValueError, match="evidence"):
        view(data, **opts)
    row["comparisons"] = [check]
  for key in ("inputs", "outputs"):
    ports = cells[key]["comparisons"][0]["observed"]
    for bad in (
      ports[1:],
      [*ports, ports[0]],
      [None],
      [dict(ports[0], dtype="float32"), *ports[1:]],
      [dict(ports[0], shape=[True, 1, 13, 4]), *ports[1:]],
      [dict(ports[0], shape=[1, 1, 12, 4]), *ports[1:]],
      [dict(ports[0], shape=[1]), *ports[1:]],
    ):
      replace_cache_value(cells, key, bad)
      with pytest.raises(ValueError, match="evidence"):
        view(data, **opts)
    replace_cache_value(cells, key, ports)
  assert view(data, **opts) == clean


def test_cache_growth_unfolded_indexer_and_inactive_layer():
  from matrix_report import view

  data, cells = cache_matrix()
  replace_cache_value(cells, "representative", [0, 1, 2])
  replace_cache_value(cells, "folded", False)
  replace_cache_value(cells, "layer_types", ["indexed_attention", "mlp", "full_attention"])
  for key, prefix, n in (("inputs", "past_", 13), ("outputs", "present_", 14)):
    replace_cache_value(
      cells,
      key,
      [
        {"name": prefix + role, "shape": shape, "dtype": "bfloat16"}
        for role, shape in (
          ("kv_latent_0", [1, 1, n, 8]),
          ("k_rope_0", [1, 1, n, 2]),
          ("indexer_0", [1, n, 4]),
          ("kv_latent_2", [1, 1, n, 8]),
          ("k_rope_2", [1, 1, n, 2]),
        )
      ],
    )
  replace_cache_value(cells, "per_layer_elems_per_token", [14, 0, 10])
  replace_cache_value(cells, "total_elems_per_token", 24)
  replace_cache_value(cells, "total_bytes_per_token", 48)
  opts: dict = {
    "field": "total_bytes_per_token",
    "model": "org/a",
    "require_field": ["cache.total_bytes_per_token"],
  }
  assert not view(data, **opts)["failures"]
  for bad in (40, 49, 48.0, True, -1, 2**64):
    replace_cache_value(cells, "total_bytes_per_token", bad)
    with pytest.raises(ValueError, match="evidence"):
      view(data, **opts)
  replace_cache_value(cells, "total_bytes_per_token", 48)
  replace_cache_value(
    cells, "layer_types", ["indexed_attention", "full_attention", "full_attention"]
  )
  with pytest.raises(ValueError, match="evidence"):
    view(data, **opts)


@pytest.mark.parametrize("field", ["fixed_state_bytes", "cache_kind"])
def test_cache_storage_mixed_precision(field):
  from matrix_report import view

  data, cells = cache_matrix()
  options: dict = {
    "model": "org/a",
    "group": "cache",
    "field": field,
    "require_field": ["cache." + field],
  }
  clean = view(data, **options)
  assert not clean["failures"]
  claim = cells[field]["comparisons"][0]
  # BF16 convolution and FP32 recurrence use 12 * 2 + 8 * 4 bytes.
  for value in (
    [40, 55, 56.0, False, -1, 2**64]
    if field == "fixed_state_bytes"
    else ["standard_kv", "mla_compressed", "linear_state", 1]
  ):
    cells[field]["comparisons"] = [dict(claim, expected=value, observed=value)]
    with pytest.raises(ValueError, match="evidence"):
      view(data, **options)
  cells[field]["comparisons"] = [claim]
  for key in ("inputs", "outputs", "layer_types", "dtype", field):
    row = cells[key]
    check = row["comparisons"][0]
    for edit in (
      {"source": "other"},
      {"evidence": cells["representative"]["comparisons"][0]["evidence"]},
    ):
      if edit.get("evidence") == check["evidence"]:
        continue
      row["comparisons"] = [dict(check, **edit)]
      with pytest.raises(ValueError, match="evidence"):
        view(data, **options)
    row["comparisons"] = [check]
  for key in ("inputs", "outputs"):
    ports = cells[key]["comparisons"][0]["observed"]
    replace_cache_value(cells, key, ports[:-1])
  with pytest.raises(ValueError, match="evidence"):
    view(data, **options)
  for key in ("inputs", "outputs"):
    prefix = "past" if key == "inputs" else "present"
    ports = cells[key]["comparisons"][0]["observed"]
    ports.append({"name": prefix + "_recurrent_1", "shape": [1, 2, 4], "dtype": "float32"})
  assert view(data, **options) == clean
  for key in ("inputs", "outputs"):
    cells[key]["comparisons"][0]["observed"][-1]["dtype"] = "bfloat16"
  with pytest.raises(ValueError, match="evidence"):
    view(data, field="fixed_state_bytes")
  replace_cache_value(cells, "fixed_state_bytes", 40)
  assert not view(data, **options)["failures"]


@pytest.mark.parametrize("kind", ["linear_state", "standard_kv", "mla_compressed"])
def test_cache_storage_single_layout(kind):
  from matrix_report import view

  data, cells = cache_matrix()
  linear = kind == "linear_state"
  replace_cache_value(cells, "representative", [0, 0, 0])
  replace_cache_value(
    cells, "layer_types", ["linear_attention" if linear else "full_attention"] * 3
  )
  for key, prefix, n in (("inputs", "past_", 13), ("outputs", "present_", 14)):
    if linear:
      ports = [
        {"name": f"{prefix}recurrent_0_{j}", "shape": [1, 8], "dtype": "float32"} for j in range(5)
      ]
    else:
      roles = ("kv_latent", "k_rope") if kind == "mla_compressed" else ("key", "value")
      ports = [
        {"name": prefix + role + "_0", "shape": [1, 1, n, 4], "dtype": "bfloat16"} for role in roles
      ]
    replace_cache_value(cells, key, ports)
  replace_cache_value(cells, "per_layer_elems_per_token", [0 if linear else 8] * 3)
  replace_cache_value(cells, "total_elems_per_token", 0 if linear else 24)
  replace_cache_value(cells, "total_bytes_per_token", 0 if linear else 48)
  replace_cache_value(cells, "fixed_state_bytes", 480 if linear else 0)
  replace_cache_value(cells, "cache_kind", kind)
  assert view(data, group="cache")["totals"]["verified_fraction"] == 1
  if linear:
    case = data["cases"][0]
    case["family"] = "rwkv"
    ids = {"name": "input_ids", "dtype": "int64", "shape": [1, 1]}
    mask = {"name": "attention_mask", "dtype": "int64", "shape": [1, 14]}
    state = cells["inputs"]["comparisons"][0]["observed"]
    replace_cache_value(cells, "inputs", [ids, *state])
    assert not view(
      data,
      model="org/a",
      field="inputs",
      require_field=["trace.inputs"],
      profile={"mode": "decode"},
    )["failures"]
    replace_cache_value(cells, "inputs", [ids, mask, *state])
    with pytest.raises(ValueError, match="evidence"):
      view(data, field="inputs")
    replace_cache_value(cells, "inputs", state)
  replace_cache_value(cells, "cache_kind", "hybrid")
  with pytest.raises(ValueError, match="evidence"):
    view(data, field="cache_kind")
  replace_cache_value(cells, "cache_kind", kind)
  for key in ("inputs", "outputs"):
    cells[key]["comparisons"][0]["observed"].pop()
  with pytest.raises(ValueError, match="evidence"):
    view(data, field="fixed_state_bytes")


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("field", ["inputs", "outputs"])
def test_public_request_ports(mode, field):
  from matrix_report import view

  data, cells = cache_matrix()
  case = data["cases"][0]
  n = 8 if mode == "prefill" else 1
  if mode == "prefill":
    for key in ("dtype", "inputs", "outputs"):
      row = cells[key]
      row["profile"] = dict(matrix.PUBLIC_REQUESTS[0], dtype="bfloat16")
      check = row["comparisons"][0]
      check["pointer"] = "/components/0/traces/1/" + key
      if key == "dtype":
        check["evidence"]["sources"][0]["mode"] = mode
  if field == "inputs":
    ports = [
      {"name": "input_ids", "dtype": "int64", "shape": [1, n]},
      {"name": "attention_mask", "dtype": "int64", "shape": [1, 8 if n == 8 else 14]},
    ]
    if mode == "decode":
      ports.append({"name": "position_ids", "dtype": "int64", "shape": [1, 1]})
  else:
    # Some BF16 causal heads promote logits to FP32.
    ports = [{"name": "logits", "dtype": "float32", "shape": [1, n, 32]}]
  state = cells[field]["comparisons"][0]["observed"]
  complete = ports + state if mode == "decode" else ports
  replace_cache_value(cells, field, complete)
  opts: dict = {
    "model": "org/a",
    "field": field,
    "group": "trace",
    "profile": {"mode": mode},
    "require_field": ["trace." + field],
  }
  clean = view(data, **opts)
  assert not clean["failures"]
  edited = deepcopy(complete)
  edited[0]["shape"][-1] += 1
  for bad in (
    edited,
    complete[1:],
    [complete[0], *complete],
    [*complete, state[0]],
    [dict(complete[0], dtype="bool"), *complete[1:]],
    [dict(complete[0], shape=[True, *complete[0]["shape"][1:]]), *complete[1:]],
    [dict(complete[0], name="other"), *complete[1:]],
    [*state, *ports],
  ):
    replace_cache_value(cells, field, bad)
    with pytest.raises(ValueError, match="evidence"):
      view(data, **opts)
  replace_cache_value(cells, field, complete)
  if field == "inputs":
    for bad in (
      [complete[1], complete[0], *complete[2:]],
      [complete[0], dict(complete[1], shape=[1, n + 1]), *complete[2:]],
      [complete[0], *complete[2:]],
    ):
      replace_cache_value(cells, field, bad)
      with pytest.raises(ValueError, match="evidence"):
        view(data, **opts)
    replace_cache_value(cells, field, complete)
  if field == "outputs":
    source = cells["vocab_size"]
    case["cells"].remove(source)
    with pytest.raises(ValueError, match="evidence"):
      view(data, **opts)
    case["cells"].append(source)
    replace_cache_value(cells, "vocab_size", 33)
    with pytest.raises(ValueError, match="evidence"):
      view(data, **opts)
    replace_cache_value(cells, "vocab_size", 32)
  assert view(data, **opts) == clean


@pytest.mark.parametrize("folded", [True, False])
def test_public_layer_map(folded):
  from matrix_report import view

  data, cells = cache_matrix()
  case = data["cases"][0]
  case["cells"] = [
    r for r in case["cells"] if r["group"] != "cache" and r["field"] not in ("inputs", "outputs")
  ]
  owners = [0, 1, 0 if folded else 2]
  replace_cache_value(cells, "representative", owners)
  replace_cache_value(cells, "folded", folded)
  for key in ("dtype", "folded"):
    row = deepcopy(cells[key])
    row["profile"] = dict(matrix.PUBLIC_REQUESTS[0], dtype="bfloat16")
    check = row["comparisons"][0]
    check["pointer"] = "/components/0/traces/1/" + key
    if key == "dtype":
      check["evidence"]["sources"][0]["mode"] = "prefill"
    case["cells"].append(row)
    cells["prefill_" + key] = row
  opts: dict = {
    "model": "org/a",
    "field": "representative",
    "require_field": ["layers.representative"],
  }
  clean = view(data, **opts)
  assert not clean["failures"]
  for key, value in (
    ("representative", [1, 0, 1]),
    ("representative", [0, 0, 1]),
    ("representative", [0, True, 0]),
    ("num_hidden_layers", 2),
    ("folded", not folded),
    ("prefill_folded", not folded),
    ("prefill_folded", int(folded)),
  ):
    old = cells[key]["comparisons"][0]["observed"]
    replace_cache_value(cells, key, value)
    with pytest.raises(ValueError, match="evidence"):
      view(data, **opts)
    replace_cache_value(cells, key, old)
  for key in ("prefill_folded", "folded", "num_hidden_layers", "layer_types"):
    case["cells"].remove(cells[key])
    with pytest.raises(ValueError, match="evidence"):
      view(data, **opts)
    case["cells"].append(cells[key])
  assert view(data, **opts) == clean


def measured_compute(key, value, unit, kind, locator):
  pointer = "/components/0/traces/1/compute/" + key
  source = {"kind": kind, "locator": locator}
  doc = {"evidence": {pointer: {"state": "known", "sources": [source]}}}
  check = matrix._row(doc, key, pointer, value, value, "GraphIR", unit)
  return matrix.cell(doc, "text", "compute", [check], profile={"mode": "prefill"})


@pytest.mark.parametrize(
  "field,value,unit,locator,bad",
  [
    ("coverage", "partial", "coverage", "nodes.flops", ["complete", "invented", 1]),
    ("flops_per_mac", 2, "FLOPs/MAC", "two_flops_per_mac", [1, 2.0, True]),
  ],
)
def test_filtered_compute_conventions(field, value, unit, locator, bad):
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  row = measured_compute(field, value, unit, "derived", locator)
  partial = measured_compute("traced_flops", 64, "FLOPs", "graph", "summary")
  partial.update(status="partial", reason="recorded_products_only")
  case["cells"] = [row, partial]
  options: dict = {"model": case["repo"], "field": field, "require_field": ["compute." + field]}
  assert not view(data, **options)["failures"]
  proof = row["comparisons"][0]
  for edit in (
    *[{"expected": v, "observed": v} for v in bad],
    {"pointer": "/elsewhere/" + field},
    {"source": "config"},
    {"evidence": {"state": "known", "sources": [{"kind": "graph", "locator": "summary"}]}},
  ):
    row["comparisons"] = [dict(proof, **edit)]
    with pytest.raises(ValueError, match="/cases/0/cells/0"):
      view(data, **options)
  row["comparisons"] = [proof, proof]
  with pytest.raises(ValueError, match="evidence"):
    view(data, **options)
  row["comparisons"] = [proof]
  assert not view(data, **options)["failures"]
  if field == "coverage":
    case["cells"] = [measured_compute(field, "unknown", unit, "derived", locator)]
    assert not view(data, **options)["failures"]


@pytest.mark.parametrize(
  "field", ["coverage", "flops_per_mac", "full_flops", "full_activation_bytes"]
)
def test_public_compute_trace_binding(field):
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  case["cohort"] = "public"
  pointer = "/components/0/traces/1/folded"
  source = {"kind": "graph", "locator": "layer_folding.folded"}
  doc = {"evidence": {pointer: {"state": "known", "sources": [source]}}}
  proof = matrix._row(doc, "folded", pointer, False, False, "/components/0/layers", "boolean")
  fold = matrix.cell(doc, "text", "trace", [proof], profile={"mode": "prefill"})
  cells = [
    measured_compute("coverage", "complete", "coverage", "derived", "nodes.flops"),
    measured_compute("flops_per_mac", 2, "FLOPs/MAC", "derived", "two_flops_per_mac"),
    measured_compute("traced_flops", 128, "FLOPs", "graph", "summary"),
    measured_compute("full_flops", 128, "FLOPs", "graph", "summary"),
    measured_compute("traced_activation_bytes", 64, "bytes", "graph", "summary"),
    measured_compute("full_activation_bytes", 64, "bytes", "graph", "summary"),
  ]
  options: dict = {"model": case["repo"], "group": "compute", "field": field}
  case["cells"] = [*cells, fold]
  assert view(data, **options)["totals"]["verified_fraction"] == 1
  check = fold["comparisons"][0]
  for hidden in (
    [],
    [fold, fold],
    [dict(fold, status="unknown")],
    [dict(fold, comparisons=[])],
    [dict(fold, component="vision")],
    [dict(fold, profile={"mode": "decode"})],
    [dict(fold, comparisons=[dict(check, observed=0, expected=0)])],
    [dict(fold, comparisons=[dict(check, pointer=pointer.replace("/1/", "/0/"))])],
    [dict(fold, comparisons=[dict(check, source="/components/1/layers")])],
  ):
    case["cells"] = [*cells, *hidden]
    with pytest.raises(ValueError, match="evidence"):
      view(data, **options)
  case["cells"] = [*cells, fold]
  for row in cells:
    item = row["comparisons"][0]
    item["pointer"] = item["pointer"].replace("/1/", "/0/")
  with pytest.raises(ValueError, match="evidence"):
    view(data, **options)
  for row in cells:
    item = row["comparisons"][0]
    item["pointer"] = item["pointer"].replace("/traces/0/", "/traces/1/")
  if field.startswith("full_"):
    total = next(r for r in cells if r["field"] == field)["comparisons"][0]
    total.update(observed=256, expected=256)
    with pytest.raises(ValueError, match="evidence"):
      view(data, **options)
    check.update(observed=True, expected=True)
  assert view(data, **options)["totals"]["verified_fraction"] == 1


@pytest.mark.parametrize("field", ["traced_activation_bytes", "full_activation_bytes"])
def test_filtered_activation_bytes(field):
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  traced = measured_compute("traced_activation_bytes", 64, "bytes", "graph", "summary")
  full = measured_compute("full_activation_bytes", 128, "bytes", "graph", "summary")
  selected, peer = (traced, full) if field == traced["field"] else (full, traced)
  options: dict = {"model": case["repo"], "field": field, "require_field": ["compute." + field]}
  proof = selected["comparisons"][0]
  # Traced bytes can be known before a repeat count has been measured.
  for neighbors in ([], [dict(peer, status="unknown", comparisons=[])], [peer]):
    case["cells"] = [selected, *neighbors]
    assert not view(data, **options)["failures"]
  for value in (-1, True, 64.0, 2**64, 129 if selected is traced else 63):
    selected["comparisons"] = [dict(proof, observed=value, expected=value)]
    with pytest.raises(ValueError, match="evidence"):
      view(data, **options)
  selected["comparisons"] = [proof]
  other = peer["comparisons"][0]
  for change in ({"pointer": other["pointer"].replace("/1/", "/0/")}, {"source": "config"}):
    peer["comparisons"] = [dict(other, **change)]
    with pytest.raises(ValueError, match="evidence"):
      view(data, **options)
  peer["comparisons"] = [other]
  case["cells"].append(dict(peer, profile={"mode": "decode"}, comparisons=[]))
  assert not view(data, **options)["failures"]
  for value in (0, 2**64 - 1):
    for row in (traced, full):
      row["comparisons"][0].update(observed=value, expected=value)
    assert not view(data, **options)["failures"]


@pytest.mark.parametrize("field", ["coverage", "traced_flops", "full_flops"])
def test_filtered_complete_compute_needs_both_totals(field):
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  coverage = measured_compute("coverage", "complete", "coverage", "derived", "nodes.flops")
  traced = measured_compute("traced_flops", 64, "FLOPs", "graph", "summary")
  full = measured_compute("full_flops", 128, "FLOPs", "graph", "summary")
  selected = full if field == "full_flops" else traced
  other = traced if selected is full else full
  options: dict = {"model": case["repo"], "field": field, "require_field": ["compute." + field]}
  for hidden in (
    [],
    [other, other],
    [dict(other, status="partial", reason="recorded_products_only")],
    [dict(other, component="vision")],
    [dict(other, profile={"mode": "decode"})],
    [dict(other, comparisons=[])],
    [other, dict(other, field="opaque_flops", status="unknown")],
    [other, dict(other, field="scalar_flops", status="partial", reason="explicit_operators_only")],
  ):
    case["cells"] = [coverage, selected, *hidden]
    with pytest.raises(ValueError, match="evidence"):
      view(data, **options)
  case["cells"] = [coverage, selected, other]
  assert not view(data, **options)["failures"]
  # Every expanded operation contributes at least one traced instance.
  full["comparisons"][0].update(expected=63, observed=63)
  with pytest.raises(ValueError, match="evidence"):
    view(data, **options)
  full["comparisons"][0].update(expected=128, observed=128)
  coverage["comparisons"][0].update(expected="partial", observed="partial")
  with pytest.raises(ValueError, match="evidence"):
    view(data, **options)
  coverage["comparisons"][0].update(expected="complete", observed="complete")
  assert not view(data, **options)["failures"]


@pytest.mark.parametrize("field", ["traced_flops", "full_flops", "scalar_flops", "opaque_flops"])
def test_verified_flops_need_matching_complete_coverage(field):
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  path = "/components/0/traces/1/compute/"
  product = measured_compute(field, 1024, "FLOPs", "graph", "summary")
  sibling = "traced_flops" if field == "full_flops" else "full_flops"
  other = measured_compute(sibling, 1024, "FLOPs", "graph", "summary")
  coverage = measured_compute("coverage", "complete", "coverage", "derived", "nodes.flops")
  case["cells"] = [product, coverage, other]
  options: dict = {"model": case["repo"], "field": field, "require_field": ["compute." + field]}

  def reject():
    with pytest.raises(ValueError, match="/cases/0/cells/0"):
      view(data, **options)

  if field in ("scalar_flops", "opaque_flops"):
    reject()
    return
  assert not view(data, **options)["failures"]
  product.update(status="partial", reason="recorded_products_only")
  assert view(data, **options)["failures"]
  product["status"] = "verified"
  reject()
  del product["reason"]
  for rows in (
    [],
    [coverage, coverage],
    [dict(coverage, status="unknown")],
    [dict(coverage, component="vision")],
    [dict(coverage, profile={"mode": "decode"})],
    [dict(coverage, comparisons=[])],
    [measured_compute("coverage", "partial", "coverage", "derived", "nodes.flops")],
    [measured_compute("coverage", "complete", "coverage", "graph", "summary")],
    [coverage, dict(product, field="opaque_flops", status="unknown")],
  ):
    case["cells"] = [product, other, *rows]
    reject()
  case["cells"] = [product, coverage, other]
  for row in (coverage, product):
    check = row["comparisons"][0]
    for edit in ({"pointer": path.replace("/1/", "/0/") + row["field"]}, {"source": "config"}):
      row["comparisons"] = [dict(check, **edit)]
      reject()
    row["comparisons"] = [check, check]
    reject()
    row["comparisons"] = [check]
  assert not view(data, **options)["failures"]


def test_matrix_views():
  from matrix_report import view

  data = mixed_matrix()
  report = view(data, require_field=["trace.width"])
  assert report["totals"]["eligible"] == 2
  assert report["totals"]["compared"] == 2
  assert report["totals"]["verified_fraction"] == 0.5
  assert [x["repo"] for x in report["excluded"]] == ["org/c"]
  assert len(report["failures"]) == 2
  for key in ("models", "fields", "groups", "profiles"):
    assert sum(x["total"] for x in report[key]) == 3
  for field in ("inactive", "absent"):
    assert view(data, field=field)["totals"]["verified_fraction"] is None
  assert view(data, model="missing", require_field=["trace.width"])["failures"]
  assert not view(data, model="org/a", profile={"mode": "prefill"}, require_field=["trace.width"])[
    "failures"
  ]
  assert view(data, model="org/a", profile={"mode": "other"}, require_field=["trace.width"])[
    "failures"
  ]
  filtered = view(data, reason="different_value", details=True)
  assert filtered["totals"]["counts"] == {"mismatch": 1}
  assert filtered["observations"][0]["pointer"] == "/cases/0/cells/1"
  assert filtered["observations"][0]["cell"]["comparisons"][0]["observed"] == 7


def test_require_field_rejects_unbacked_verdict():
  from matrix_report import view

  data = mixed_matrix()
  options = {"model": "org/a", "profile": {"mode": "prefill"}, "require_field": ["trace.width"]}
  cell = data["cases"][0]["cells"][0]
  old = cell["comparisons"]
  cell["comparisons"] = []
  with pytest.raises(ValueError, match="evidence"):
    view(data, **options)
  cell["comparisons"] = old
  assert not view(data, **options)["failures"]


def test_standalone_query_rejects_duplicate_cells_and_cases():
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  for rows in (case["cells"], data["cases"]):
    rows.append(deepcopy(rows[0]))
    with pytest.raises(ValueError, match="duplicate.*cases/"):
      view(data, model="org/a", require_field=["trace.width"])
    rows.pop()
    assert view(data, model="org/a")["totals"]["total"] == 3


def test_required_profiles_follow_the_public_requests():
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  case["cohort"] = "public"
  rows = case["cells"] = []
  proof = {"state": "known", "sources": [{"kind": "graph", "locator": "trace"}]}
  doc = {"evidence": {"/trace": proof}}
  for mode, n, history in (("prefill", 8, 0), ("decode", 1, 13)):
    profile = {
      "mode": mode,
      "batch_size": 1,
      "seq_len": n,
      "cache_len": history,
      "dtype": "float32",
    }
    for field, unit, value in (("dtype", "dtype", "float32"), ("seq_len", "tokens", n)):
      check = matrix._row(doc, field, "/trace", value, value, "GraphIR", unit)
      rows.append(matrix.cell(doc, "text", "trace", [check], profile=profile.copy()))

  def failures(**profile):
    return view(
      data, model="org/a", field="seq_len", profile=profile, require_field=["trace.seq_len"]
    )["failures"]

  assert not failures() and not failures(batch_size=1) and not failures(mode="decode")
  decode = rows.pop()
  assert failures() and failures(batch_size=1) and failures(dtype="float32")
  assert not failures(mode="prefill") and not failures(cache_len=0)
  assert failures(mode="decode") and failures(batch_size=True)
  case["cohort"] = "reference"
  assert not failures()
  case["cohort"] = "public"
  for edit in (
    {"batch_size": True},
    {"cache_len": 14},
    {"mode": "prefill"},
    {"dtype": "float16"},
    {"backend": "other"},
  ):
    rows.append(dict(decode, profile=dict(decode["profile"], **edit)))
    assert failures()
    rows.pop()
  rows.append(dict(decode, component="vision"))
  assert failures()
  rows[-1] = decode
  assert not failures()
  decode["profile"]["seq_len"] = 1.0
  with pytest.raises(ValueError, match="evidence"):
    failures()
  decode["profile"]["seq_len"] = 1
  rows[1]["profile"], decode["profile"] = decode["profile"], rows[1]["profile"]
  with pytest.raises(ValueError, match="evidence"):
    failures()
  rows[1]["profile"], decode["profile"] = decode["profile"], rows[1]["profile"]
  rows[0]["comparisons"][0]["source"] = None
  assert failures(mode="prefill") and not failures(mode="decode")
  rows[1]["profile"]["dtype"] = None
  assert failures()
  rows[1]["profile"]["dtype"] = "float32"
  rows[0]["comparisons"][0]["source"] = "GraphIR"
  assert not failures()
  from matrix_report import required_profiles

  assert required_profiles(case, "cache.cache_kind", {}) == [decode["profile"]]
  assert required_profiles(case, "cache.cache_kind", {"mode": "prefill"}) == []
  key = "paths.recurrent_gemma_state"
  assert required_profiles(case, "runtime.native_cache_step", {}) == [decode["profile"]]
  assert required_profiles(case, key, {}) == [decode["profile"]]
  assert required_profiles(case, key, {"mode": "prefill"}) == []
  key = "paths.recurrent_gemma_prefill"
  assert required_profiles(case, key, {}) == [rows[0]["profile"]]
  assert required_profiles(case, key, {"mode": "decode"}) == []
  check = matrix._row(doc, "recurrent_gemma_prefill", "/trace", "match", "match", "graph", "check")
  rows.append(matrix.cell(doc, "text", "paths", [check], profile=rows[0]["profile"]))
  assert not view(data, model="org/a", require_field=[key])["failures"]
  rows[-1]["profile"] = decode["profile"]
  assert view(data, model="org/a", require_field=[key])["failures"]


def rwkv_shape_matrix():
  from matrix_controls import observation

  data = mixed_matrix()
  case = data["cases"][0]
  path = "/components/0/architecture/vocab_size"
  proof = {"state": "known", "sources": [{"kind": "config", "locator": "vocab_size"}]}
  doc = {"evidence": {path: proof}}
  vocab = matrix._row(doc, "vocab_size", path, 32, 32, "/vocab_size", "tokens")
  profile = {
    "mode": "decode",
    "batch_size": 1,
    "seq_len": 1,
    "cache_len": 13,
    "dtype": "torch.float32",
    "backend": "meta",
  }
  case.update(
    cohort="public",
    family="rwkv",
    cells=[
      matrix.cell(doc, "text", "architecture", [vocab]),
      observation(
        "runtime",
        "logits_shape",
        profile,
        [1, 1, 32],
        [1, 1, 32],
        "shape",
        "framework_model:RWKV",
        "logits",
      ),
    ],
  )
  return data


def test_missing_rwkv_batches_cannot_hide_runtime_conflicts():
  from matrix_report import view

  data = rwkv_shape_matrix()
  options = {"model": "org/a", "require_field": ["runtime.logits_shape"]}
  assert view(data, **options)["failures"]
  assert not view(data, profile={"batch_size": 1}, **options)["failures"]


@pytest.mark.parametrize("batch", [1, 2, 3])
def test_verified_rwkv_shape_matches_request_and_independent_vocabulary(batch):
  from matrix_report import view

  data = rwkv_shape_matrix()
  case = data["cases"][0]
  vocab, row = case["cells"]
  row["profile"]["batch_size"] = batch
  check = row["comparisons"][0]
  check["expected"] = check["observed"] = [batch, 1, 32]

  def query():
    return view(
      data,
      model=case["repo"],
      group="runtime",
      profile={"batch_size": batch},
      require_field=["runtime.logits_shape"],
    )["failures"]

  assert not query()
  for shape in ([batch, 2, 32], [batch + 1, 1, 32], [batch, 1, 31], [batch, True, 32]):
    row["comparisons"] = [dict(check, expected=shape, observed=shape)]
    with pytest.raises(ValueError, match="evidence"):
      query()
  for edit in ({"source": "config"}, {"pointer": "state"}):
    row["comparisons"] = [dict(check, **edit)]
    with pytest.raises(ValueError, match="evidence"):
      query()
  row["comparisons"] = [check]
  for evidence in (
    [],
    [vocab, vocab],
    [dict(vocab, status="unknown")],
    [dict(vocab, comparisons=[])],
  ):
    case["cells"] = [*evidence, row]
    with pytest.raises(ValueError, match="evidence"):
      query()
  case["cells"] = [vocab, row]
  row["profile"]["dtype"] = "torch.float16"
  with pytest.raises(ValueError, match="evidence"):
    query()
  row["profile"]["dtype"] = "torch.float32"
  assert not query()


@pytest.mark.parametrize(
  "expected, actual, unit, valid",
  [
    (8, 9, "channels", False),
    (8, 8.0, "channels", False),
    (1, True, "base", False),
    ({"shape": [1]}, {"shape": [True]}, "shape", False),
    ([{"a": 1}], [{"a": 1.0}], "epsilon", False),
    ({"rotary_width": 1}, {"rotary_width": 1.0}, "settings", False),
    ({"factor": 1}, {"factor": True}, "settings", False),
    ({"short_factor": [1]}, {"short_factor": [1.0]}, "settings", True),
    ({"local": {"factor": 1.0}}, {"local": {"factor": 1}}, "settings", True),
    ({"a": 1, "b": []}, {"b": [], "a": 1}, "settings", True),
    (10000, 10000.0, "base", True),
    (1.0, 1, "epsilon", True),
  ],
)
def test_verified_values_match_in_producer_and_reader(expected, actual, unit, valid):
  from matrix_controls import observation
  from matrix_report import view

  proof = {"state": "known", "sources": [{"kind": "config", "locator": "width"}]}
  doc = {"evidence": {"/width": proof}}
  check = matrix._row(doc, "width", "/width", actual, expected, "graph", unit)
  control = observation("control", "width", {}, expected, actual, unit, "graph", "/width")
  data = mixed_matrix()
  case = data["cases"][0]
  for row in (control, matrix.cell(doc, "text", "trace", [check])):
    correct = row["status"]
    case["cells"] = [row]
    row["status"] = "verified"
    row["comparisons"][0].update(status="match", reason="exact")
    if not valid:
      with pytest.raises(ValueError, match="/cases/0/cells/0"):
        view(data, details=True)
      row["comparisons"][0]["observed"] = expected
    assert not view(data, model="org/a", require_field=[row["group"] + ".width"])["failures"]
    assert correct == ("verified" if valid else "mismatch")


def test_verified_comparison_needs_consistent_sources_and_units():
  from matrix_report import view

  data = mixed_matrix()
  row = data["cases"][0]["cells"][0]
  original = row["comparisons"][0]
  proof = original["evidence"]
  for change in (
    {"unit": "tokens"},
    {"field": "height"},
    {"source": " "},
    {"source": ["graph"]},
    {"pointer": None},
    {"reason": "different_value"},
    {"evidence": dict(proof, state="unknown")},
    {"evidence": dict(proof, sources=[])},
    {"evidence": dict(proof, sources=[{}])},
    {"evidence": None},
    {"observed": 9},
  ):
    row["comparisons"] = [original, dict(original, **change)]
    with pytest.raises(ValueError, match="/cases/0/cells/0"):
      view(data, require_field=["trace.width"])
    assert not view(data, model="org/b")["totals"]["total"]
    row["comparisons"] = [original]
    assert view(data)["totals"]["counts"]["verified"] == 1
  row["comparisons"] = [
    {k: v for k, v in original.items() if k not in ("unit", "field", "evidence")}
  ]
  with pytest.raises(ValueError, match="/cases/0/cells/0"):
    view(data)


def test_verified_header_requires_digest_and_shard_count():
  from matrix_report import view

  data = mixed_matrix()
  inventory = {"header_sha256": "a" * 64, "shards": 1, "issues": {}}
  row: dict = next(matrix.storage_cells({"inventory": inventory}))
  data["cases"][0]["cells"] = [row]
  with pytest.raises(ValueError, match="/cases/0/cells/0"):
    view(data)
  data["cases"][0]["archive"] = {"inventory": inventory}
  assert view(data)["totals"]["counts"]["verified"] == 1
  for change in ({"header_sha256": "bad"}, {"shards": True}, {"shards": 0}):
    row["comparisons"][0]["evidence"] = dict(inventory, **change)
    with pytest.raises(ValueError, match="/cases/0/cells/0"):
      view(data)


@pytest.mark.parametrize("field", matrix.STORAGE)
def test_checkpoint_match_requires_its_archive(field):
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  case["cohort"] = "public"
  inv = {
    "header_sha256": "a" * 64,
    "shards": 2,
    "issues": {},
    "storage_bytes": 16,
    "dtype_breakdown": [{"dtype": "float32", "param_count": 4, "bytes": 16}],
  }
  archive = case["archive"] = {
    "index_sha256": "c" * 64,
    "inventory": inv,
    "index": {"shards": 2, "total_size": 16},
  }
  case["cells"] = list(matrix.storage_cells(archive))
  row: dict = next(x for x in case["cells"] if x["field"] == field)
  check = row["comparisons"][0]
  options = {"model": "org/a", "field": field, "require_field": ["checkpoint." + field]}
  assert not view(data, **options)["failures"]
  edits: tuple[tuple[dict, str, object], ...] = (
    (check["evidence"], "header_sha256", "b" * 64),
    (check["evidence"], "shards", 3),
    (check, "source", "other"),
    (check, "pointer", "/other"),
    (row, "comparisons", [check, check]),
    (archive["index"], "shards", 2.0),
    (archive["index"], "shards", 3),
    (archive, "inventory", None),
  )
  for target, name, bad in edits:
    saved = target[name]
    target[name] = bad
    with pytest.raises(ValueError, match="/cases/0/cells/"):
      view(data, **options)
    target[name] = saved
  # Move both sides together without changing the archived evidence.
  saved = check["expected"]
  check["observed"] = check["expected"] = ["bad"] if isinstance(saved, list) else saved + 1
  with pytest.raises(ValueError, match="/cases/0/cells/"):
    view(data, **options)
  check["observed"] = check["expected"] = saved
  if field in ("tensor_shapes", "storage_dtype", "storage_bytes"):
    for invalid in ([{}], ["typo"], []):
      inv["issues"] = {"projection": invalid}
      with pytest.raises(ValueError, match="/cases/0/cells/"):
        view(data, **options)
    inv["issues"] = {}
  assert not view(data, **options)["failures"]


@pytest.mark.parametrize("field", ["tensor_shapes", "storage_dtype", "index_total_size"])
def test_checkpoint_reader_rejects_false_reconciliation(field):
  from matrix_report import view

  data = mixed_matrix()
  case = data["cases"][0]
  inv = {
    "header_sha256": "d" * 64,
    "shards": 2,
    "storage_bytes": 16,
    "issues": {},
    "dtype_breakdown": [{"dtype": "float32", "param_count": 4, "bytes": 16}],
  }
  archive = case["archive"] = {
    "index_sha256": "a" * 64,
    "index": {"shards": 2, "total_size": 16},
    "inventory": inv,
  }
  case["cells"] = list(matrix.storage_cells(archive))
  if field == "index_total_size":
    archive["index"]["total_size"] = 32
  else:
    inv["issues"]["projection"] = ["dtype" if field == "storage_dtype" else "missing"]
  with pytest.raises(ValueError, match="/cases/0/cells/"):
    view(data, field=field)
  assert view(data, field="storage_bytes")["totals"]["counts"] == {"verified": 1}
  case["cells"] = list(matrix.storage_cells(archive))
  assert view(data)["totals"]["counts"]["verified"] == 4


def test_matrix_drift_checks_individual_cells():
  from evidence_drift import matrix_delta

  baseline = mixed_matrix()
  baseline["cases"][0]["cells"][0]["comparisons"][0]["evidence"] = {
    "sources": ["config", "framework"]
  }
  clean = deepcopy(baseline)
  clean["cases"][0]["cells"][0]["comparisons"][0]["evidence"]["sources"].reverse()
  clean["cases"][0]["cells"].reverse()
  clean["cases"].reverse()
  assert not matrix_delta(baseline, clean)["changes"]
  for mutate in (
    lambda c: c.pop(1),
    lambda c: c[0].update(excluded="gated"),
    lambda c: c[0].update(revision="b" * 40),
    lambda c: c[0]["cells"].pop(1),
    lambda c: c[0]["cells"][0]["profile"].update(mode="other"),
    lambda c: c[0]["cells"][0]["comparisons"][0]["evidence"]["sources"].pop(),
    lambda c: c[0]["cells"][0]["comparisons"][0].update(observed=8.0),
    lambda c: c[0]["cells"][0]["comparisons"][0].update(source=None),
    lambda c: (
      c[0]["cells"][0].update(status="mismatch"),
      c[0]["cells"][1].update(status="verified"),
    ),
  ):
    changed = deepcopy(baseline)
    mutate(changed["cases"])
    diff = matrix_delta(baseline, changed)
    assert diff["changes"] and all(item.get("repo") != "org/c" for item in diff["changes"])
    assert not matrix_delta(baseline, clean)["changes"]
  versions = matrix_delta(baseline, dict(baseline, transformers_version="next"))
  assert versions["versions"] == ["pin", "next"] and versions["changes"]
  for rows in (clean["cases"], clean["cases"][-1]["cells"]):
    rows.append(rows[0])
    with pytest.raises(ValueError, match="duplicate"):
      matrix_delta(baseline, clean)
    rows.pop()


def test_drift_keeps_numerics_separate():
  from evidence_drift import matrix_delta

  data = mixed_matrix()
  group = {
    "variant": "native",
    "suite": "test",
    "profiles": [{"status": "verified"}, {"status": "conflict"}],
  }
  data["numerics"] = {"suites": [group], "direct_cached_calls": []}
  other = deepcopy(data)
  profiles = other["numerics"]["suites"][0]["profiles"]
  profiles.reverse()
  assert not matrix_delta(data, other)["changes"]
  profiles.pop()
  assert matrix_delta(data, other)["changes"][0]["suite"] == "test"


@pytest.mark.parametrize("kv,factor", [(None, 0.5), (1, 0.25), (2, 0.75)])
def test_gemma_rotary_needs_all_native_owners_and_both_paths(kv, factor):
  cfg = {
    "model_type": "recurrent_gemma",
    "architectures": ["RecurrentGemmaForCausalLM"],
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "block_types": ["attention", "recurrent"],
    "vocab_size": 128,
    "tie_word_embeddings": False,
  }
  if kv:
    cfg.update(num_key_value_heads=kv, partial_rotary_factor=factor)
  _, doc, _, graphs = causal_capture(cfg)
  item = doc["components"][0]
  item["architecture"] = dict(
    cfg,
    head_dim=16,
    num_key_value_heads=kv or 4,
    rope_theta=10000.0,
    rope_scaling={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": factor},
  )
  for i, layer in enumerate(item["layers"]):
    layer["type"] = "sliding_attention" if i % 2 == 0 else "linear_attention"
  runtime = list(matrix.runtime_cells(cfg, doc, graphs))

  def scaling(rows):
    return next(
      c for c in matrix.architecture(cfg, doc, 0, runtime=rows) if c["field"] == "rope_scaling"
    )

  good = scaling(runtime)
  assert good["status"] == "verified" and good["scope"] == "effective"
  assert good["declaration"]["status"] == "unknown"
  assert good["comparisons"][0]["observed"]["rotary_width"] == int(16 * factor)
  assert good["layers"] == [0, 2]
  altered = deepcopy(runtime)
  proof = next(r for r in altered if r["field"] == "attention_geometry")
  proof["comparisons"][0]["observed"] = "other"
  assert scaling(altered)["status"] == "unknown"
  proof["comparisons"].clear()
  assert scaling(altered)["status"] == "unknown"
  for mode in ("prefill", "decode"):
    assert scaling([r for r in runtime if r["profile"]["mode"] != mode])["status"] == "unknown"
  path = "/components/0/architecture/rope_scaling/partial_rotary_factor"
  doc["evidence"][path] = {"state": "unknown", "reason": "unavailable_metadata"}
  assert scaling(runtime)["status"] == "unknown"
  del doc["evidence"][path]
  item["architecture"]["rope_scaling"]["partial_rotary_factor"] += 0.25
  assert scaling(runtime)["status"] == "mismatch"
  item["architecture"]["rope_scaling"]["partial_rotary_factor"] = factor
  cfg["rope_parameters"] = dict(item["architecture"]["rope_scaling"])
  declared = scaling(runtime)
  assert declared["status"] == "verified" and "scope" not in declared


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_indexer_dispatch(mode):
  import torch
  from test_generative_cohort import indexed_config
  from transformers import AutoModelForCausalLM

  from llm_dag_tracer import trace_model

  cfg = indexed_config(index_topk=3)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  selected = {"aten.topk.default", "aten.searchsorted.Tensor"}
  if mode == "decode":
    selected.add("aten.index_put_.default")
  for op in sorted(selected):
    site = next(n for n in graph.nodes if n.op == op)
    assert site.repeat_count
    for field, value in (
      ("op", "aten.detach.default"),
      ("namespace", site.namespace + "/other"),
      ("repeat_count", site.repeat_count + 1),
      ("attrs", {**site.attrs, "arg_4": "False"}),
    ):
      old = getattr(site, field)
      setattr(site, field, value)
      with pytest.raises(ValueError, match=op):
        matrix.expanded_products(model, graph)
      setattr(site, field, old)
    for tensor in site.inputs:
      original = tensor.shape
      tensor.shape = [*original, 1]
      with pytest.raises(ValueError, match=op):
        matrix.expanded_products(model, graph)
      tensor.shape = original
  assert matrix.expanded_products(model, graph) == clean


def test_full_router_preserves_fp32_expert_bias():
  import torch

  from llm_dag_tracer import trace_model

  cfg = {
    "architectures": ["Lfm2MoeForCausalLM"],
    "model_type": "lfm2_moe",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "layer_types": ["conv", "full_attention"] * 2,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 16,
    "num_dense_layers": 0,
    "vocab_size": 128,
    "dtype": "bfloat16",
    "use_expert_bias": True,
  }
  model = matrix.full_model(cfg)
  graph = trace_model(model.config, seq_len=4, enrich=False)
  site = next(n for n in graph.nodes if n.op == "aten.topk.default")
  assert site.inputs[0].dtype == "float32" and graph.model.dtype == "bfloat16"
  clean = matrix.expanded_products(model, graph)
  bias = model.model.layers[-1].feed_forward.expert_bias
  assert bias.dtype == torch.float32
  model.model.layers[-1].feed_forward.expert_bias = bias.bfloat16()
  with pytest.raises(ValueError, match=r"layers\.3.*gate.*add.Tensor"):
    matrix.expanded_products(model, graph)
  model.model.layers[-1].feed_forward.expert_bias = bias
  site.inputs[0].dtype = "bfloat16"
  with pytest.raises(ValueError, match="topk"):
    matrix.expanded_products(model, graph)
  site.inputs[0].dtype = "float32"
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_activation_dispatch(capture, mode):  # noqa: F811
  import torch

  raw, _, _, graphs = capture
  graph = matrix.GraphIR.model_validate_json(graphs[mode])
  model = matrix.full_model(json.loads(raw))
  clean = matrix.expanded_products(model, graph)
  # A single change in the last original block leaves the representative intact.
  activation = model.model.layers[-1].mlp.act_fn
  activation.forward = torch.nn.Identity().forward
  with pytest.raises(ValueError, match=r"layers\.1.*silu"):
    matrix.expanded_products(model, graph)
  del activation.forward
  for op in ("aten.silu.default", "aten.neg.default", "aten.cos.default", "aten.sin.default"):
    site = next(n for n in graph.nodes if n.op == op)
    saved = site.namespace
    site.namespace += "/extra"
    with pytest.raises(ValueError, match=op):
      matrix.expanded_products(model, graph)
    site.namespace = saved
  assert matrix.expanded_products(model, graph) == clean


def test_full_gelu_dispatch(capture):  # noqa: F811
  from llm_dag_tracer import trace_model

  cfg = dict(json.loads(capture[0]), hidden_act="gelu_pytorch_tanh")
  graph = trace_model(cfg, seq_len=4, enrich=False)
  model = matrix.full_model(cfg)
  assert matrix.expanded_products(model, graph)
  gelu = next(n for n in graph.nodes if n.op == "aten.gelu.default")
  assert gelu.attrs.pop("approximate") == "'tanh'"
  with pytest.raises(ValueError, match="gelu"):
    matrix.expanded_products(model, graph)


@pytest.mark.parametrize("op", ["aten.silu.default", "aten.mul.Tensor", "aten.cos.default"])
def test_full_scalar_repeat(capture, op):  # noqa: F811
  graph = matrix.GraphIR.model_validate_json(capture[3]["prefill"])
  site = next(n for n in graph.nodes if n.op == op and n.outputs[0].dtype == "float32")
  assert site.repeat_count
  site.repeat_count += 1
  counts = matrix.operator_audit([("graph", graph)])
  with pytest.raises(ValueError, match=site.id):
    matrix.scalar_work(graph, counts)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_norm_dispatch(capture, mode):  # noqa: F811
  from llm_dag_tracer import trace_model

  cfg = json.loads(capture[0])
  for family, architecture, changes in (
    ("olmo", "OlmoForCausalLM", [("aten.layer_norm.default", "arg_4", "0.1")]),
    (
      "qwen2",
      "Qwen2ForCausalLM",
      [("aten.pow.Tensor_Scalar", "arg_1", "3"), ("aten.mean.dim", "arg_1", "[0]")],
    ),
  ):
    model = matrix.full_model(dict(cfg, model_type=family, architectures=[architecture]))
    graph = trace_model(model.config, mode=mode, seq_len=4, cache_len=5, enrich=False)
    clean = matrix.expanded_products(model, graph)
    for op, arg, value in changes:
      site = next(n for n in graph.nodes if n.op == op)
      old = site.attrs[arg]
      site.attrs[arg] = value
      with pytest.raises(ValueError, match=op.split(".")[1]):
        matrix.expanded_products(model, graph)
      site.attrs[arg] = old
    if family == "qwen2":
      # Moving one root to a different norm preserves its shape and the total.
      a, b = [n for n in graph.nodes if n.op == "aten.rsqrt.default"][:2]
      assert a.inputs[0].shape == b.inputs[0].shape and a.namespace != b.namespace
      owner = b.namespace
      b.namespace = a.namespace
      with pytest.raises(ValueError, match="rsqrt"):
        matrix.expanded_products(model, graph)
      b.namespace = owner
    assert matrix.expanded_products(model, graph) == clean


def test_full_reduction_dispatch(capture):  # noqa: F811
  from llm_dag_tracer import trace_model

  cfg = dict(
    json.loads(capture[0]),
    model_type="qwen3_moe",
    architectures=["Qwen3MoeForCausalLM"],
    num_experts=4,
    num_experts_per_tok=2,
    moe_intermediate_size=16,
    dtype="bfloat16",
  )
  model = matrix.full_model(cfg)
  graph = trace_model(model.config, seq_len=4, enrich=False)
  clean = matrix.expanded_products(model, graph)
  for op in ("aten.softmax.int", "aten.sum.dim_IntList"):
    site = next(n for n in graph.nodes if n.op == op)
    # Four tokens and four experts make either softmax axis the same width.
    original = site.attrs["arg_1"]
    site.attrs["arg_1"] = "0" if op == "aten.softmax.int" else "[0]"
    with pytest.raises(ValueError, match=op.split(".")[1]):
      matrix.expanded_products(model, graph)
    site.attrs["arg_1"] = original
    site.op = "aten.detach.default"
    with pytest.raises(ValueError, match=op.split(".")[1]):
      matrix.expanded_products(model, graph)
    site.op = op
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_binary_dispatch(capture, mode):  # noqa: F811
  raw, _, _, graphs = capture
  graph = matrix.GraphIR.model_validate_json(graphs[mode])
  model = matrix.full_model(json.loads(raw))
  assert any(n.op == "aten.scaled_dot_product_attention.default" for n in graph.nodes)
  clean = matrix.expanded_products(model, graph)
  site = next(n for n in graph.nodes if n.op == "aten.add.Tensor" and len(n.inputs) == 2)
  before = matrix.operator_audit([("graph", graph)])
  site.op = "aten.sub.Tensor"
  assert matrix.operator_audit([("graph", graph)])["scalar_flops"] == before["scalar_flops"]
  with pytest.raises(ValueError, match=r"layers\.0.*sub.Tensor"):
    matrix.expanded_products(model, graph)
  site.op = "aten.add.Tensor"
  fn = model.model.layers[-1].mlp.act_fn
  original = fn.forward
  fn.forward = lambda x: original(x) * 1.0
  with pytest.raises(ValueError, match=r"layers\.1.*mul.Tensor"):
    matrix.expanded_products(model, graph)
  fn.forward = lambda x: original(x).add_(0.0)
  with pytest.raises(ValueError, match=r"layers\.1.*add_.Tensor"):
    matrix.expanded_products(model, graph)
  del fn.forward
  assert matrix.expanded_products(model, graph) == clean


def test_full_binary_longrope_cold_decode(capture):  # noqa: F811
  from llm_dag_tracer import trace_model

  cfg = dict(
    json.loads(capture[0]),
    model_type="phi3",
    architectures=["Phi3ForCausalLM"],
    pad_token_id=0,
    eos_token_id=2,
    max_position_embeddings=16,
    original_max_position_embeddings=8,
    rope_parameters={
      "rope_type": "longrope",
      "partial_rotary_factor": 0.5,
      "original_max_position_embeddings": 8,
      "factor": 2.0,
      "short_factor": [1.0, 1.25],
      "long_factor": [2.0, 3.0],
    },
  )
  model = matrix.full_model(cfg)
  graph = trace_model(model.config, mode="decode", cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  assert getattr(model.model.rotary_emb, "long_inv_freq", None) is None
  site = next(
    n for n in graph.nodes if n.op == "aten.div.Tensor" and n.namespace == "model/rotary_emb"
  )
  divisor = site.attrs["arg_1"]
  site.attrs["arg_1"] = str(2 * float(divisor))
  with pytest.raises(ValueError, match=r"rotary_emb.*div.Tensor"):
    matrix.expanded_products(model, graph)
  site.attrs["arg_1"] = divisor
  inverse = next(n for n in graph.nodes if n.op == "aten.reciprocal.default")
  inverse.op = "aten.detach.default"
  with pytest.raises(ValueError, match="rotary_emb.*reciprocal"):
    matrix.expanded_products(model, graph)
  inverse.op = "aten.reciprocal.default"
  power = next(n for n in graph.nodes if n.op == "aten.pow.Scalar")
  base = power.attrs["arg_0"]
  power.attrs["arg_0"] = str(2 * float(base))
  with pytest.raises(ValueError, match="rotary_emb.*pow.Scalar"):
    matrix.expanded_products(model, graph)
  power.attrs["arg_0"] = base
  assert matrix.expanded_products(model, graph) == clean


def test_full_binary_complex_rotation():
  from pathlib import Path

  from llm_dag_tracer import trace_model

  cfg = json.loads((Path(__file__).parent / "fixtures/configs/deepseek_v2.json").read_bytes())
  model = matrix.full_model(cfg)
  graph = trace_model(model.config, seq_len=4, enrich=False)
  assert matrix.expanded_products(model, graph)
  polar = next(n for n in graph.nodes if n.op == "aten.polar.default")
  polar.inputs[1].shape.reverse()
  with pytest.raises(ValueError, match="polar"):
    matrix.expanded_products(model, graph)
  polar.inputs[1].shape.reverse()
  site = next(
    n for n in graph.nodes if n.op == "aten.mul.Tensor" and n.inputs[0].dtype == "complex64"
  )
  site.namespace += "/missing"
  with pytest.raises(ValueError, match="mul.Tensor"):
    matrix.expanded_products(model, graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_linear_bias(capture, mode):  # noqa: F811
  from functools import partial

  import torch

  raw, _, _, graphs = capture
  graph = matrix.GraphIR.model_validate_json(graphs[mode])
  model = matrix.full_model(json.loads(raw))
  clean = matrix.expanded_products(model, graph)
  attn = model.model.layers[-1].self_attn
  query = attn.q_proj
  assert query.bias is not None and attn.o_proj.bias is None
  # All parameters and MACs survive both edits. Only the functional calls differ.
  query.forward = partial(torch.nn.functional.linear, weight=query.weight, bias=None)
  with pytest.raises(ValueError, match=r"layers\.1.*q_proj.*linear"):
    matrix.expanded_products(model, graph)
  # Partial keeps the references tied to the parameters when replay copies the model.
  linear = torch.nn.functional.linear
  query.forward = partial(linear, weight=query.weight, bias=query.bias)
  assert matrix.expanded_products(model, graph) == clean
  attn.o_proj.forward = partial(linear, weight=attn.o_proj.weight, bias=query.bias)
  with pytest.raises(ValueError, match=r"layers\.1.*o_proj.*linear"):
    matrix.expanded_products(model, graph)
  del attn.o_proj.forward, query.forward
  key, value = attn.k_proj, attn.v_proj
  assert key.bias.shape == value.bias.shape and key.bias is not value.bias
  key.forward = partial(linear, weight=key.weight, bias=value.bias)
  value.forward = partial(linear, weight=value.weight, bias=key.bias)
  with pytest.raises(ValueError, match=r"bias.*layers\.1.*k_proj"):
    matrix.expanded_products(model, graph)
  del key.forward, value.forward
  site = next(n for n in graph.nodes if n.label == "q_proj")
  shape = site.outputs[0].shape
  shape[-2], shape[-1] = shape[-1], shape[-2]
  with pytest.raises(ValueError, match="q_proj.*linear"):
    matrix.expanded_products(model, graph)
  shape[-2], shape[-1] = shape[-1], shape[-2]
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("fold", [False, True])
def test_full_conv_bias(fold):
  from functools import partial

  import torch
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("recurrent_gemma")
  cfg.block_types, cfg.conv1d_width = ["recurrent"], 3
  model = matrix.full_model(dict(cfg.to_dict(), architectures=["RecurrentGemmaForCausalLM"]))
  graph = trace_model(
    cfg,
    batch_size=2,
    seq_len=4,
    fold_layers=fold,
    granularity="module" if fold else "aten",
    enrich=False,
  )
  clean = matrix.expanded_products(model, graph)
  conv = model.model.layers[-1].temporal_block.conv_1d
  conv.forward = partial(torch.conv1d, weight=conv.weight, padding=2, groups=conv.groups)
  with pytest.raises(ValueError, match=r"layers\.3.*conv_1d.*conv1d"):
    matrix.expanded_products(model, graph)
  # Preserve the padded width of six, hence all products and bias additions.
  conv.forward = partial(
    torch.conv1d, weight=conv.weight, bias=conv.bias, padding=3, dilation=2, groups=conv.groups
  )
  with pytest.raises(ValueError, match=r"full-depth.*layers\.3.*conv_1d.*conv1d"):
    matrix.expanded_products(model, graph)
  conv.forward = partial(
    torch.conv1d,
    weight=model.model.layers[0].temporal_block.conv_1d.weight,
    bias=conv.bias,
    padding=2,
    groups=conv.groups,
  )
  with pytest.raises(ValueError, match=r"weight.*layers\.3.*conv_1d"):
    matrix.expanded_products(model, graph)
  del conv.forward
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_rwkv_setup(mode):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("rwkv")
  model = matrix.full_model(dict(cfg.to_dict(), architectures=["RwkvForCausalLM"]))
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  assert not model.rwkv.layers_are_rescaled
  work = matrix.scalar_work(graph, matrix.operator_audit([("graph", graph)]))
  # The two output weights in each block are rescaled once on a cold call.
  block = 32 * 32 + 32 * 64
  assert work["weight_divisions_by_divisor"] == {"1": 2 * block, "2": block}
  assert "aten.div_.Tensor" not in work["explicit_flops"]
  assert work["explicit_flops"]["aten.rsub.Scalar"] == 3 * 5 * 32
  assert work["explicit_flops"]["aten.maximum.default"] == 0
  maximum = next(n for n in graph.nodes if n.op == "aten.maximum.default")
  maximum.op = "aten.minimum.default"
  with pytest.raises(ValueError, match="rwkv.*maximum"):
    matrix.expanded_products(model, graph)
  maximum.op = "aten.maximum.default"
  for op in ("aten.div_.Tensor", "aten.rsub.Scalar"):
    site = next(n for n in graph.nodes if n.op == op)
    value = site.attrs["arg_1"]
    site.attrs["arg_1"] = "4"
    with pytest.raises(ValueError, match="rwkv.*" + op):
      matrix.expanded_products(model, graph)
    site.attrs["arg_1"] = value
  model.rwkv.layers_are_rescaled = True
  with pytest.raises(ValueError, match="rwkv.*div_.Tensor"):
    matrix.expanded_products(model, graph)
  model.rwkv.layers_are_rescaled = False
  assert matrix.expanded_products(model, graph) == clean


def test_full_clamp_bounds():
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("bamba")
  model = matrix.full_model(dict(cfg.to_dict(), architectures=["BambaForCausalLM"]))
  graph = trace_model(cfg, seq_len=4, enrich=False)
  clean = matrix.expanded_products(model, graph)
  bounds = next(n for n in graph.nodes if n.op == "aten.clamp.default")
  counts = matrix.operator_audit([("graph", graph)])
  assert matrix.scalar_work(graph, counts)["explicit_flops"][bounds.op] == 0
  assert bounds.attrs["arg_2"] == "inf"
  bounds.attrs["arg_2"] = "1.0"
  with pytest.raises(ValueError, match="mamba.*clamp"):
    matrix.expanded_products(model, graph)
  bounds.attrs["arg_2"] = "inf"
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_conv_bias_owner(mode):
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  cfg = tiny_config("bamba")
  model = matrix.full_model(dict(cfg.to_dict(), architectures=["BambaForCausalLM"]))
  graph = trace_model(cfg, mode=mode, seq_len=4, cache_len=5, fold_layers=False, enrich=False)
  clean = matrix.expanded_products(model, graph)
  left, right = [n.inputs[2] for n in graph.nodes if n.op == "aten.conv1d.default"]
  assert left.shape == right.shape and left.weight_id != right.weight_id
  a, b = left.weight_id, right.weight_id
  for left.weight_id, right.weight_id in ((b, a), (None, b)):
    with pytest.raises(ValueError, match="bias.*layers.0.*mamba"):
      matrix.expanded_products(model, graph)
  left.weight_id, right.weight_id = a, b
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["key", "gate", "untied", "tied", "rescaled"])
def test_full_linear_weight(capture, mode, site):  # noqa: F811
  from functools import partial

  import torch
  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  raw = json.loads(capture[0])
  if site == "rescaled":
    raw = dict(tiny_config("rwkv").to_dict(), architectures=["RwkvForCausalLM"])
  elif site == "tied":
    raw["tie_word_embeddings"] = True
  model = matrix.full_model(raw)
  graph = (
    trace_model(model.config, mode=mode, seq_len=4, cache_len=5, enrich=False)
    if site in ("rescaled", "tied")
    else matrix.GraphIR.model_validate_json(capture[3][mode])
  )
  clean = matrix.expanded_products(model, graph)
  if site == "rescaled":
    attn = model.rwkv.blocks[-1].attention
    target, other = attn.output, attn.value.weight
  elif site in ("untied", "tied"):
    target, other = model.lm_head, model.get_input_embeddings().weight
    assert (target.weight is other) == (site == "tied")
    if site == "tied":
      other = other.detach()
  else:
    block = model.model.layers[-1]
    if site == "key":
      target, other = block.self_attn.k_proj, block.self_attn.v_proj.weight
    else:
      target, other = block.mlp.gate_proj, block.mlp.up_proj.weight
  assert target.weight is not other and target.weight.shape == other.shape
  owner = next(name for name, module in model.named_modules() if module is target)
  target.forward = partial(torch.nn.functional.linear, weight=other, bias=target.bias)
  with pytest.raises(ValueError, match="weight.*" + owner):
    matrix.expanded_products(model, graph)
  del target.forward
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("family", ["deepseek_v2", "lfm2_moe"])
def test_full_router_weight(family, mode):
  from functools import partial
  from pathlib import Path

  from llm_dag_tracer import trace_model

  cfg = json.loads((Path(__file__).parent / f"fixtures/configs/{family}.json").read_bytes())
  model = matrix.full_model(cfg)
  graph = trace_model(
    model.config, mode=mode, seq_len=4, cache_len=5, dtype="bfloat16", enrich=False
  )
  clean = matrix.expanded_products(model, graph)
  gates = [(name, m) for name, m in model.named_modules() if name.endswith(".gate")]
  owner, gate = gates[-1]
  other = gates[0][1]
  assert gate.weight is not other.weight and gate.weight.shape == other.weight.shape
  # Call the same official code with another layer's parameters under the original owner.
  gate.forward = partial(type(gate).forward, other)
  with pytest.raises(ValueError, match="weight.*" + owner):
    matrix.expanded_products(model, graph)
  del gate.forward
  site = next(n for n in graph.nodes if n.op == "aten.linear.default")
  if family == "deepseek_v2":
    cast = next(n for n in graph.nodes if n.id == site.inputs[1].source_node_id)
    assert cast.attrs == {"arg_1": "float32"}
    cast.attrs["arg_1"] = "bfloat16"
    with pytest.raises(ValueError, match="projection.*gate"):
      matrix.expanded_products(model, graph)
    cast.attrs["arg_1"] = "float32"
  original = site.outputs[0].dtype
  site.outputs[0].dtype = "float16"
  with pytest.raises(ValueError, match="gate.*linear"):
    matrix.expanded_products(model, graph)
  site.outputs[0].dtype = original
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("family", ["bamba", "lfm2_moe"])
def test_full_conv_weight(family, mode, monkeypatch):
  from copy import copy
  from importlib import import_module
  from pathlib import Path

  from recurrent_numerics import tiny_config

  from llm_dag_tracer import trace_model

  if family == "bamba":
    cfg = dict(tiny_config(family).to_dict(), architectures=["BambaForCausalLM"])
  else:
    cfg = json.loads((Path(__file__).parent / "fixtures/configs/lfm2_moe.json").read_bytes())
  model = matrix.full_model(cfg)
  graph = trace_model(
    model.config, mode=mode, seq_len=4, cache_len=5, fold_layers=False, enrich=False
  )
  clean = matrix.expanded_products(model, graph)
  backend = import_module(type(model).__module__)
  forward = backend.causal_conv1d_forward

  def overlap(conv, *args, **kwargs):
    # The same parameter, shape and offset, but every channel reads the first kernel.
    view = copy(conv)
    w = conv.weight
    view._parameters = dict(conv._parameters, weight=w.as_strided(w.shape, (0, *w.stride()[1:])))
    return forward(view, *args, **kwargs)

  with monkeypatch.context() as patch:
    patch.setattr(backend, "causal_conv1d_forward", overlap)
    with pytest.raises(ValueError, match="weight.*layers.0"):
      matrix.expanded_products(model, graph)
  first, second, *_ = [
    n for n in graph.nodes if n.op == "aten.squeeze.dim" and n.inputs[0].role == "weight"
  ]
  left, right = first.inputs[0], second.inputs[0]
  assert left.shape == right.shape and left.weight_id != right.weight_id
  saved = left.weight_id
  for left.weight_id in (right.weight_id, None):
    with pytest.raises(ValueError, match="weight.*layers.0"):
      matrix.expanded_products(model, graph)
  left.weight_id = saved
  first.attrs["arg_1"] = "0"
  with pytest.raises(ValueError, match="weight.*layers.0"):
    matrix.expanded_products(model, graph)
  first.attrs["arg_1"] = "1"
  assert matrix.expanded_products(model, graph) == clean


@pytest.fixture(scope="module", params=["Qwen2", "Llama", "Mistral", "Qwen3"])
def decoder_pair(request):
  from test_archive_graphs import tiny_causal_capture

  return tiny_causal_capture(request.param)


@pytest.mark.parametrize("decoder_pair", ["Qwen3"], indirect=True)
@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("role", ["q", "k"])
@pytest.mark.parametrize("site", ["input", "bypass", "detach", "layout", "inplace", "axis"])
def test_full_decoder_head_norm(decoder_pair, mode, role, site):
  from types import MethodType

  import torch

  from llm_dag_tracer import trace_model

  cfg = json.loads(decoder_pair[0])
  if site in ("input", "layout", "axis"):
    cfg.update(num_key_value_heads=4, head_dim=16)
  model = matrix.full_model(cfg)
  graph = trace_model(
    model.config,
    mode=mode,
    seq_len=4,
    cache_len=5,
    dtype="bfloat16" if site in ("input", "detach", "axis") else "float32",
    enrich=False,
  )
  clean = matrix.expanded_products(model, graph)
  norm = getattr(model.model.layers[-1].self_attn, role + "_norm")

  def replace(module, x):
    if x.shape[1] != graph.trace.seq_len:
      return type(module).forward(module, x)
    if site == "axis":
      data = x.float()
      inv = torch.rsqrt(data.pow(2).mean(-2, keepdim=True) + module.variance_epsilon)
      return module.weight * (data * inv).to(x.dtype)
    out = type(module).forward(module, x.detach() if site == "input" else x)
    if site == "bypass":
      return x
    if site == "detach":
      return out.detach()
    if site == "layout":
      return out.as_strided(out.shape, (*out.stride()[:-1], 0))
    if site == "inplace":
      out.zero_()
    return out

  norm.forward = MethodType(replace, norm)
  with pytest.raises(ValueError, match=r"rotary.*layers\.1"):
    matrix.expanded_products(model, graph)
  del norm.forward
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["attention", "mlp", "swap", "duplicate", "detached"])
def test_full_decoder_producers(decoder_pair, mode, site):
  from llm_dag_tracer import trace_model

  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = (
    trace_model(model.config, mode=mode, dtype="bfloat16", seq_len=4, cache_len=5, enrich=False)
    if site in ("duplicate", "mlp")
    else matrix.GraphIR.model_validate_json(decoder_pair[3][mode])
  )
  clean = matrix.expanded_products(model, graph)
  last = model.model.layers[-1]
  if site in ("attention", "mlp"):
    # Leave the projection and add intact but return the skip as the branch.
    skip = []
    attention = site == "attention"
    norm = last.input_layernorm if attention else last.post_attention_layernorm
    branch = last.self_attn if attention else last.mlp
    hooks = [
      norm.register_forward_hook(lambda _, args, out: skip.append(args[0])),
      branch.register_forward_hook(
        lambda _, args, out: (skip[-1], out[1]) if attention else skip[-1]
      ),
    ]
    reason = "residual"
  else:

    def replace(_, args, kwargs):
      cos, sin = kwargs["position_embeddings"]
      kwargs["position_embeddings"] = {
        "swap": (sin, cos),
        "duplicate": (cos, cos),
        "detached": (cos.detach(), sin),
      }[site]

    hooks = [last.self_attn.register_forward_pre_hook(replace, with_kwargs=True)]
    reason = "rotary"
  with pytest.raises(ValueError, match=reason + r".*layers\.1"):
    matrix.expanded_products(model, graph)
  for hook in hooks:
    hook.remove()
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_full_decoder_equal_heads(decoder_pair, mode):
  from llm_dag_tracer import trace_model

  cfg = dict(json.loads(decoder_pair[0]), num_key_value_heads=4)
  model = matrix.full_model(cfg)
  graph = trace_model(model.config, mode=mode, seq_len=4, cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  attn = model.model.layers[-1].self_attn
  query = []
  q = attn.q_proj.register_forward_hook(lambda _, args, out: query.append(out))
  k = attn.k_proj.register_forward_hook(lambda _, args, out: query[-1])
  with pytest.raises(ValueError, match=r"rotary.*layers\.1"):
    matrix.expanded_products(model, graph)
  q.remove()
  k.remove()
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["q_proj", "k_proj", "cos", "sin"])
def test_full_decoder_rotary_layout(decoder_pair, mode, site):
  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = matrix.GraphIR.model_validate_json(decoder_pair[3][mode])
  clean = matrix.expanded_products(model, graph)
  attn = model.model.layers[-1].self_attn

  def overlap(t):
    # Keep the same base and extents but broadcast the first column over every frequency.
    return t.as_strided(t.shape, (*t.stride()[:-1], 0))

  if site in ("q_proj", "k_proj"):
    hook = getattr(attn, site).register_forward_hook(lambda _, args, out: overlap(out))
  else:

    def replace(_, args, kwargs):
      cos, sin = kwargs["position_embeddings"]
      kwargs["position_embeddings"] = (overlap(cos), sin) if site == "cos" else (cos, overlap(sin))

    hook = attn.register_forward_pre_hook(replace, with_kwargs=True)
  with pytest.raises(ValueError, match=r"rotary.*layers\.1"):
    matrix.expanded_products(model, graph)
  hook.remove()
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "site", ["invert", "inplace", "detach", "missing", "padding", "causal", "offset"]
)
def test_full_decoder_mask(decoder_pair, mode, site, monkeypatch):
  from transformers import masking_utils

  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = matrix.GraphIR.model_validate_json(decoder_pair[3][mode])
  clean = matrix.expanded_products(model, graph)
  attn = model.model.layers[-1].self_attn

  def replace(_, args, kwargs):
    mask = kwargs.get("attention_mask")
    if mask is None or mask.shape[-2] != graph.trace.seq_len:
      return
    if site == "invert":
      kwargs["attention_mask"] = ~mask
    elif site == "inplace":
      mask.logical_not_()
    elif site == "detach":
      kwargs["attention_mask"] = mask.detach()
    elif site == "missing":
      kwargs["attention_mask"] = None

  with monkeypatch.context() as patch, attn.register_forward_pre_hook(replace, with_kwargs=True):
    if site == "padding":
      padding = masking_utils.padding_mask_function
      patch.setattr(masking_utils, "padding_mask_function", lambda t: padding(~t))
    elif site == "causal":
      patch.setattr(masking_utils, "causal_mask_function", lambda b, h, q, k: k < q)
    elif site == "offset":
      patch.setattr(masking_utils, "causal_mask_function", lambda b, h, q, k: k <= q + 1)
    layer = 0 if site in ("padding", "causal", "offset") else 1
    with pytest.raises(ValueError, match=rf"SDPA mask.*layers\.{layer}"):
      matrix.expanded_products(model, graph)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("family", ["Mistral", "Qwen2"])
def test_full_decoder_window(family, mode, monkeypatch):
  from test_archive_graphs import tiny_causal_capture
  from transformers import masking_utils

  from llm_dag_tracer import trace_model

  cfg = dict(json.loads(tiny_causal_capture(family)[0]), sliding_window=3)
  if family == "Qwen2":
    cfg.update(use_sliding_window=True, max_window_layers=1)
  model = matrix.full_model(cfg)
  graph = trace_model(model.config, mode=mode, batch_size=2, seq_len=4, cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  overlay = masking_utils.sliding_window_overlay
  # With five cached tokens the next token can see absolute keys 3, 4 and 5.
  with monkeypatch.context() as patch:
    patch.setattr(masking_utils, "sliding_window_overlay", lambda width: overlay(width - 1))
    layer = 1 if family == "Qwen2" else 0
    with pytest.raises(ValueError, match=rf"SDPA mask.*layers\.{layer}"):
      matrix.expanded_products(model, graph)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["shift", "inplace", "detach", "frequency", "half", "angle"])
def test_full_decoder_positions(decoder_pair, mode, site, monkeypatch):
  from types import MethodType

  import torch

  from llm_dag_tracer import trace_model

  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = trace_model(
    model.config, mode=mode, batch_size=2, seq_len=4, cache_len=5, dtype="bfloat16", enrich=False
  )
  clean = matrix.expanded_products(model, graph)
  rotary = model.model.rotary_emb

  def replace(module, x, position_ids):
    if x.shape[1] != graph.trace.seq_len:
      return type(module).forward(module, x, position_ids)
    if site == "shift":
      position_ids = position_ids + 1
    if site == "inplace":
      position_ids.add_(1)
    if site == "detach":
      position_ids = position_ids.detach()
    inv = module.inv_freq
    freq = position_ids[..., None].float() * (inv.detach() if site == "frequency" else inv)
    table = torch.cat((freq, freq.detach() if site == "half" else freq), dim=-1)
    cos = table.cos() * module.attention_scaling
    sin = (table.detach() if site == "angle" else table).sin() * module.attention_scaling
    return cos.to(x.dtype), sin.to(x.dtype)

  with monkeypatch.context() as patch:
    patch.setattr(rotary, "forward", MethodType(replace, rotary))
    with pytest.raises(ValueError, match=r"rotary.*model\.rotary_emb"):
      matrix.expanded_products(model, graph)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["scale", "dropout_p", "is_causal"])
def test_full_decoder_settings(decoder_pair, mode, site, monkeypatch):
  from types import MethodType

  import torch
  from torch.overrides import TorchFunctionMode

  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = matrix.GraphIR.model_validate_json(decoder_pair[3][mode])
  clean = matrix.expanded_products(model, graph)
  attn = model.model.layers[-1].self_attn

  class Edit(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
      kwargs = kwargs or {}
      if func is torch.nn.functional.scaled_dot_product_attention:
        kwargs[site] = {"scale": 2 * attn.scaling, "dropout_p": 0.25, "is_causal": True}[site]
      return func(*args, **kwargs)

  # Enter after history construction and above the replay's own interception.
  def replace(module, *args, **kwargs):
    if kwargs["attention_mask"] is not None:
      with Edit():
        return type(module).forward(module, *args, **kwargs)
    return type(module).forward(module, *args, **kwargs)

  with monkeypatch.context() as patch:
    patch.setattr(attn, "forward", MethodType(replace, attn))
    with pytest.raises(ValueError, match=rf"SDPA {site}.*layers\.1"):
      matrix.expanded_products(model, graph)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["gate_proj", "act_fn", "up_proj"])
def test_full_decoder_mlp_product(decoder_pair, mode, site):
  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = matrix.GraphIR.model_validate_json(decoder_pair[3][mode])
  clean = matrix.expanded_products(model, graph)
  mlp = model.model.layers[-1].mlp
  gate = []

  def replace(_, args, out):
    if out.shape[1] == graph.trace.seq_len:
      return out.detach() if site == "gate_proj" else gate[-1]

  with (
    mlp.gate_proj.register_forward_hook(lambda _, args, out: gate.append(out)),
    getattr(mlp, site).register_forward_hook(replace),
    pytest.raises(ValueError, match=r"MLP.*layers\.1"),
  ):
    matrix.expanded_products(model, graph)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["o_proj", "down_proj", "lm_head"])
@pytest.mark.parametrize("edit", ["overlap", "detach"])
def test_full_decoder_outputs(decoder_pair, mode, site, edit):
  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = matrix.GraphIR.model_validate_json(decoder_pair[3][mode])
  clean = matrix.expanded_products(model, graph)
  last = model.model.layers[-1]
  proj = {
    "o_proj": last.self_attn.o_proj,
    "down_proj": last.mlp.down_proj,
    "lm_head": model.lm_head,
  }

  def replace(_, args):
    x = args[0]
    if x.shape[1] != graph.trace.seq_len:
      return
    if edit == "detach":
      return (x.detach(),)
    return (x.as_strided(x.shape, (*x.stride()[:-1], 0)),)

  location = "lm_head" if site == "lm_head" else rf"layers\.1.*{site}"
  with (
    proj[site].register_forward_pre_hook(replace),
    pytest.raises(ValueError, match="input.*" + location),
  ):
    matrix.expanded_products(model, graph)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "site", ["q", "k", "v", "gate", "up", "residual", "weight", "variance", "cast"]
)
def test_full_decoder_norm(decoder_pair, mode, site):
  from types import MethodType

  import torch

  from llm_dag_tracer import trace_model

  model = matrix.full_model(json.loads(decoder_pair[0]))
  dtype = "bfloat16" if site in ("k", "up", "weight", "cast") else "float32"
  graph = trace_model(model.config, mode=mode, dtype=dtype, seq_len=4, cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  layer = model.model.layers[-1]
  norm = layer.input_layernorm
  hooks = []
  if site == "residual":
    hooks.append(norm.register_forward_pre_hook(lambda _, args: (args[0].detach(),)))
  elif site in ("weight", "variance", "cast"):

    def replace(module, x):
      data = x.float()
      variance = data.pow(2).mean(-1, keepdim=True)
      if site == "variance":
        variance = variance.detach()
      scaled = data * torch.rsqrt(variance + module.variance_epsilon)
      weight = module.weight.detach() if site == "weight" else module.weight
      return weight * (scaled.detach() if site == "cast" else scaled).to(x.dtype)

    norm.forward = MethodType(replace, norm)
  else:
    mlp = site in ("gate", "up")
    block = layer.mlp if mlp else layer.self_attn
    norm = layer.post_attention_layernorm if mlp else norm
    skip = []
    hooks.append(norm.register_forward_hook(lambda _, args, out: skip.append(args[0])))
    proj = getattr(block, site + "_proj")
    hooks.append(proj.register_forward_pre_hook(lambda _, args: (skip[-1],)))
  with pytest.raises(ValueError, match=r"norm.*layers\.1"):
    matrix.expanded_products(model, graph)
  for hook in hooks:
    hook.remove()
  if not hooks:
    del norm.forward
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize("site", ["offset", "sign", "order", "missing", "sum", "other"])
def test_full_decoder_rotation(decoder_pair, mode, site, monkeypatch):
  from importlib import import_module

  import torch

  from llm_dag_tracer import trace_model

  model = matrix.full_model(dict(json.loads(decoder_pair[0]), num_key_value_heads=4))
  graph = trace_model(model.config, mode=mode, seq_len=4, cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  backend = import_module(type(model).__module__)
  original = backend.apply_rotary_pos_emb
  calls = 0

  def edit(q, k, cos, sin):
    nonlocal calls
    calls += 1
    if calls % 2 or q.shape[-2] != graph.trace.seq_len:
      return original(q, k, cos, sin)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    # Keep two products and one negation per head, even for the unused term.
    a, b = (k if site == "other" else q).chunk(2, dim=-1)
    if site == "offset":
      a = b
    if site == "missing":
      a = a.detach()
    halves = (a, -b) if site == "order" else (-a, b) if site == "sign" else (-b, a)
    direct = q * cos
    rotated = torch.cat(halves, dim=-1) * sin
    return direct + (direct if site == "sum" else rotated), k * cos + backend.rotate_half(k) * sin

  with monkeypatch.context() as patch:
    patch.setattr(backend, "apply_rotary_pos_emb", edit)
    with pytest.raises(ValueError, match=r"rotary.*layers\.1"):
      matrix.expanded_products(model, graph)
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("mode", ["prefill", "decode"])
@pytest.mark.parametrize(
  "site, kv_heads",
  [("swap", 4), ("value", 4), ("value", 2), ("key", 1), ("repeat", 2), ("order", 2)],
)
def test_full_decoder_sdpa(decoder_pair, mode, site, kv_heads, monkeypatch):
  from importlib import import_module

  from transformers.integrations import sdpa_attention

  from llm_dag_tracer import trace_model

  if site in ("repeat", "order"):
    monkeypatch.setattr(sdpa_attention, "use_gqa_in_sdpa", lambda *args: False)
  if site == "value" and kv_heads == 2:
    monkeypatch.setenv("TRANSFORMERS_SDPA_FORCE_GQA", "1")
  model = matrix.full_model(dict(json.loads(decoder_pair[0]), num_key_value_heads=kv_heads))
  graph = trace_model(model.config, mode=mode, seq_len=4, cache_len=5, enrich=False)
  clean = matrix.expanded_products(model, graph)
  last = model.model.layers[-1].self_attn
  backend = import_module(type(model).__module__)
  rotate = backend.apply_rotary_pos_emb
  repeat = sdpa_attention.repeat_kv
  target = False

  def mark(_, args):
    nonlocal target
    target = True

  def replace(q, k, *args, **kwargs):
    q, k = rotate(q, k, *args, **kwargs)
    if not target:
      return q, k
    return (k, q) if site == "swap" else (q, k.detach())

  def grouped(t, n):
    if not target:
      return repeat(t, n)
    if site == "repeat":
      return repeat(t, n).detach()
    # Tile the full set of KV heads instead of repeating each KV head in place.
    b, h, s, d = t.shape
    return t.unsqueeze(1).expand(b, n, h, s, d).reshape(b, h * n, s, d)

  hooks = [last.register_forward_pre_hook(mark)]

  # Decode builds a prefix before the measured pass, so clear the flag after each layer.
  def clear(*args):
    nonlocal target
    target = False

  hooks.append(last.register_forward_hook(clear))
  with monkeypatch.context() as patch:
    if site == "value":
      hooks.append(last.v_proj.register_forward_hook(lambda _, args, out: out.detach()))
    elif site in ("repeat", "order"):
      patch.setattr(sdpa_attention, "repeat_kv", grouped)
    else:
      patch.setattr(backend, "apply_rotary_pos_emb", replace)
    with pytest.raises(ValueError, match=r"(SDPA|cache).*layers\.1"):
      matrix.expanded_products(model, graph)
  for hook in hooks:
    hook.remove()
  assert matrix.expanded_products(model, graph) == clean


@pytest.mark.parametrize("site", ["layer", "role", "detached"])
def test_full_decoder_history(decoder_pair, site):
  model = matrix.full_model(json.loads(decoder_pair[0]))
  graph = matrix.GraphIR.model_validate_json(decoder_pair[3]["decode"])
  clean = matrix.expanded_products(model, graph)

  def replace(_, args, kwargs):
    cache = kwargs["cache"]
    if cache.layers[1].keys is None:
      return
    last = cache.layers[1]
    last.keys = {
      "layer": cache.layers[0].keys[..., :-1, :],
      "role": last.values,
      "detached": last.keys.detach(),
    }[site]

  hook = model.model.layers[-1].self_attn.register_forward_pre_hook(replace, with_kwargs=True)
  with pytest.raises(ValueError, match=r"cache.*layers\.1"):
    matrix.expanded_products(model, graph)
  hook.remove()
  assert matrix.expanded_products(model, graph) == clean
