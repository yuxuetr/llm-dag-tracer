"""Offline replay against independent source locks, including missing observations."""

import hashlib
import json
from pathlib import Path

import pytest
from test_upstream import FIXTURES
from test_verify import text_prefill

from llm_dag_tracer.verify import evaluate, verify_sources


@pytest.fixture
def archive():
  cfg = json.loads((FIXTURES / "qwen3-8b.json").read_bytes())
  root = Path(__file__).parents[1]
  doc = json.loads((root / "examples/qwen3-8b.evidence.json").read_bytes())
  doc["components"][0]["parameters"]["tie_word_embeddings"] = False
  return cfg, doc


def replay(cfg, doc, **opts):
  raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
  digest = hashlib.sha256(raw).hexdigest()
  lock = {"model_id": "test/fixture", "revision": "a" * 40, "raw_sha256": digest}
  doc["identity"].update(
    model_id=lock["model_id"], source_revision=lock["revision"], config_sha256=digest
  )
  report = verify_sources(raw, doc, "text", lock, **opts)
  return evaluate(report, strict=True, identity="captured")


def field(result, name):
  (row,) = [r for r in result["rows"] if r["field"] == name]
  return row


@pytest.mark.parametrize("nested", [False, True])
def test_class_comes_from_local_mapping_and_selected_declaration(archive, nested):
  scope, doc = archive
  cfg = {"architectures": ["ParentModel"], "text_config": scope} if nested else scope
  item = doc["components"][0]
  original = item["resolved_class"]
  assert replay(cfg, doc)["passed"]
  for replacement in ("BertForSequenceClassification", "LlamaForCausalLM", "Qwen3Model", None):
    item["resolved_class"] = replacement
    result = replay(cfg, doc)
    assert result["failures"] == ["field:resolved_class"]
    row = field(result, "resolved_class")
    assert row["expected"] == original
    assert row["status"] == ("unknown" if replacement is None else "mismatch")
  item.update(resolved_class=original, architectures=[original])
  assert replay(cfg, doc)["passed"]
  doc["evidence"]["/components/0/resolved_class"] = {"state": "unknown"}
  assert replay(cfg, doc)["failures"] == ["field:resolved_class"]


def test_wrong_or_ambiguous_declaration_does_not_certify_itself(archive):
  cfg, doc = archive
  for names in (["OtherForCausalLM"], ["Qwen3ForCausalLM", "Qwen3Model"]):
    cfg["architectures"] = names
    doc["components"][0]["architectures"] = names
    doc["components"][0]["resolved_class"] = names[0]
    result = replay(cfg, doc)
    assert "field:resolved_class" in result["failures"]
    assert field(result, "resolved_class")["status"] == "unsupported"


@pytest.mark.parametrize("pooled", [False, True])
def test_base_and_pooled_selections_use_the_correct_local_class(archive, pooled):
  cfg, doc = archive
  item = doc["components"][0]
  item["resolved_class"] = "Qwen3Model"
  if pooled:
    item["pooling"] = "lasttoken"
    item["traces"] = [text_prefill("sentence_embedding", [2, 4096])]
  else:
    cfg["architectures"] = ["Qwen3Model"]
    item["architectures"] = cfg["architectures"]
    item["traces"] = [text_prefill("last_hidden_state", [2, 8, 4096])]
  assert replay(cfg, doc)["passed"]
  item["resolved_class"] = "LlamaModel"
  assert replay(cfg, doc)["failures"] == ["field:resolved_class"]


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("folded", [False, True])
def test_full_meta_counts_distinct_objects_and_buffers(archive, tied, folded):
  cfg, doc = archive
  item = doc["components"][0]
  prompt = text_prefill("logits", [2, 8, cfg["vocab_size"]])
  item["traces"] = [dict(prompt, cache_len=0, folded=folded)]
  if not folded:
    for layer in item["layers"]:
      del layer["representative"]
  counts = item["parameters"]
  if tied:
    counts["tie_word_embeddings"] = cfg["tie_word_embeddings"] = True
    counts["aliases"] = [["lm_head.weight", "model.embed_tokens.weight"]]
    for key in ("unique", "active_excl_embedding", "active_incl_embedding"):
      counts[key] -= counts["breakdown"]["output_head"]
    counts["breakdown"]["output_head"] = 0
  clean = replay(cfg, doc)
  assert clean["passed"], clean["failures"]
  assert field(clean, "unique")["expected"] == 8_190_735_360 - tied * 151936 * 4096
  for key in ("unique", "active_excl_embedding", "active_incl_embedding"):
    counts[key] += 1024
  counts["breakdown"]["dense_ffn"] += 1024
  assert "field:unique" in replay(cfg, doc)["failures"]
  for key in ("unique", "active_excl_embedding", "active_incl_embedding"):
    counts[key] -= 1024
  counts["breakdown"]["dense_ffn"] -= 1024
  original = counts.pop("unique")
  assert field(replay(cfg, doc), "unique")["status"] == "unknown"
  counts["unique"] = original
  assert replay(cfg, doc) == clean


def test_meta_rejects_alias_and_buffer_edits_and_missing_proof(archive):
  cfg, doc = archive
  counts = doc["components"][0]["parameters"]
  counts["aliases"] = [["lm_head.weight", "model.embed_tokens.weight"]]
  assert replay(cfg, doc)["failures"] == ["field:aliases"]
  del counts["aliases"]
  for key in counts["buffers"]:
    counts["buffers"][key] += 1
    assert replay(cfg, doc)["failures"] == ["field:" + key]
    counts["buffers"][key] -= 1
  doc["evidence"]["/components/0/parameters/unique"] = {"state": "unknown"}
  assert replay(cfg, doc)["failures"] == ["field:unique"]
  del doc["evidence"]["/components/0/parameters/unique"]
  assert replay(cfg, doc)["passed"]


def test_declared_model_that_cannot_be_built_has_no_inventory_match(archive):
  cfg, doc = archive
  cfg["hidden_act"] = "unavailable_activation"
  result = replay(cfg, doc)
  assert "field:unique" in result["failures"]
  row = field(result, "unique")
  assert row["status"] == "unsupported" and row["expected"] is None
  assert row["reason"] == "meta_inventory_unavailable"


def test_parameter_transfer_reports_both_owners(archive):
  cfg, doc = archive
  groups = doc["components"][0]["parameters"]["breakdown"]
  clean = replay(cfg, doc)
  assert clean["passed"]
  groups["attention_or_ssm"] -= 1
  groups["dense_ffn"] += 1
  changed = replay(cfg, doc)
  assert changed["failures"] == ["field:attention_or_ssm", "field:dense_ffn"]
  assert field(changed, "unique")["status"] == "match"
  groups["attention_or_ssm"] += 1
  groups["dense_ffn"] -= 1
  saved = groups.pop("moe_shared")
  assert replay(cfg, doc)["failures"] == ["field:moe_shared"]
  groups["moe_shared"] = saved
  assert replay(cfg, doc) == clean


def test_full_model_requires_disjoint_and_exhaustive_owners(archive):
  import torch

  from llm_dag_tracer.causal_inventory import full_model, parameter_ownership

  cfg, _ = archive
  model = full_model(cfg)
  layer = model.model.layers[0]
  layer.mlp.register_parameter("foreign", layer.self_attn.q_proj.weight)
  with pytest.raises(ValueError, match="ambiguous.*dense_ffn"):
    parameter_ownership(model)
  del layer.mlp.foreign
  model.register_parameter("unidentified", torch.nn.Parameter(torch.empty(1, device="meta")))
  with pytest.raises(ValueError, match="unknown.*unidentified"):
    parameter_ownership(model)


@pytest.mark.parametrize("name", ["gpt2-xl", "opt-350m"])
def test_position_tables_have_separate_ownership_from_head(name):
  from llm_dag_tracer.causal_inventory import full_model, parameter_ownership

  model = full_model(json.loads((FIXTURES / f"{name}.json").read_bytes()))
  groups = parameter_ownership(model)
  position = model.transformer.wpe if name == "gpt2-xl" else model.model.decoder.embed_positions
  assert (
    groups["embedding"] == model.get_input_embeddings().weight.numel() + position.weight.numel()
  )
  assert groups["output_head"] == 0
  assert groups["other"] == (0 if name == "gpt2-xl" else 2 * 512 * 1024)


@pytest.mark.parametrize("top", [1, 2, 4])
def test_archived_active_counts_follow_per_token_bank_geometry(top):
  cfg = {
    "model_type": "qwen3_moe",
    "architectures": ["Qwen3MoeForCausalLM"],
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": 4,
    "num_experts_per_tok": top,
    "moe_intermediate_size": 16,
    "intermediate_size": 64,
    "tie_word_embeddings": True,
    "vocab_size": 128,
  }
  expert = 3 * 32 * 16
  groups = {
    "embedding": 128 * 32,
    "output_head": 0,
    "norm": 32 + 2 * (2 * 8 + 2 * 32),
    "attention_or_ssm": 2 * 32 * 96,
    "dense_ffn": 0,
    "router": 2 * 4 * 32,
    "moe_shared": 0,
    "moe_routed": 2 * 4 * expert,
    "other": 0,
  }
  full = sum(groups.values())
  active = full - 2 * (4 - top) * expert
  counts = {
    "unique": full,
    "breakdown": groups,
    "tie_word_embeddings": True,
    "aliases": [["lm_head.weight", "model.embed_tokens.weight"]],
    "buffers": {
      "persistent_elements": 0,
      "persistent_bytes": 0,
      "non_persistent_elements": 8,
      "non_persistent_bytes": 32,
    },
    "active_incl_embedding": active,
    "active_excl_embedding": active - groups["embedding"],
  }
  item = {
    "id": "text",
    "model_type": cfg["model_type"],
    "architectures": cfg["architectures"],
    "resolved_class": cfg["architectures"][0],
    "architecture": dict(cfg, num_shared_experts=0, shared_intermediate_size=0),
    "parameters": counts,
    "layers": [{"index": i, "stack": "layers", "type": "full_attention"} for i in range(2)],
    "traces": [dict(text_prefill("logits", [3, 8, 128]), cache_len=0, folded=False)],
  }
  doc = {
    "identity": {"config_origin": "declared"},
    "components": [item],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "framework_model"}]}},
  }
  clean = replay(cfg, doc)
  assert clean["passed"], clean["failures"]
  keys = ("active_excl_embedding", "active_incl_embedding")
  for key in keys:
    counts[key] += 1
  assert replay(cfg, doc)["failures"] == ["field:" + k for k in keys]
  for key in keys:
    counts[key] -= 1
  for key in keys:
    value = counts.pop(key)
    assert replay(cfg, doc)["failures"] == ["field:" + key]
    counts[key] = value
  assert replay(cfg, doc) == clean


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("folded", [True, False])
def test_locked_folding_matches_shared_layer_map(archive, paired, folded):
  cfg, doc = archive
  item = doc["components"][0]
  step = item["traces"][0]
  prompt = dict(text_prefill("logits", [1, 8, cfg["vocab_size"]]), folded=folded)
  if not folded:
    for layer in item["layers"]:
      del layer["representative"]
    step["folded"] = False
    for side in ("inputs", "outputs"):
      ports = step[side]
      pair = ports[-2:]
      for i in range(1, len(item["layers"])):
        ports.extend(dict(t, name=t["name"][:-1] + str(i)) for t in pair)
  item["traces"] = [prompt, step] if paired else [prompt]
  clean = replay(cfg, doc)
  assert clean["passed"], clean["failures"]
  prompt["folded"] = not folded
  result = replay(cfg, doc)
  assert result["failures"] == ["field:folded"]
  (bad,) = [r for r in result["rows"] if r["status"] == "mismatch"]
  assert bad["expected"] is folded and bad["pointer"] == "/components/0/traces/0/folded"
  del prompt["folded"]
  assert replay(cfg, doc)["failures"] == ["field:folded"]
  prompt["folded"] = folded
  assert replay(cfg, doc) == clean
  doc["evidence"]["/components/0/traces/0/folded"] = {"state": "unknown"}
  assert "field:folded" in replay(cfg, doc)["failures"]
  del doc["evidence"]["/components/0/traces/0/folded"]
  proof = doc["evidence"]["/components/0/layers"]
  doc["evidence"]["/components/0/layers"] = {"state": "unknown"}
  assert "field:folded" in replay(cfg, doc)["failures"]
  doc["evidence"]["/components/0/layers"] = proof
  if folded:
    del item["layers"][-1]["representative"]
  else:
    item["layers"][-1]["representative"] = 0
  assert "field:folded" in replay(cfg, doc)["failures"]
  del item["layers"]
  assert "field:folded" in replay(cfg, doc)["failures"]


def test_representatives_are_compared_by_original_layer(archive):
  cfg, doc = archive
  item = doc["components"][0]
  item["traces"] = [dict(text_prefill("logits", [1, 8, cfg["vocab_size"]]), folded=True)]
  layers = item["layers"]
  clean = replay(cfg, doc)
  assert clean["passed"]
  layers[-1]["representative"] = 1
  changed = replay(cfg, doc)
  assert changed["failures"] == ["field:representative"]
  row = field(changed, "representative")
  assert row["indices"] == [len(layers) - 1]
  assert row["expected"] == [0] * cfg["num_hidden_layers"]
  layers[-1]["representative"] = 0
  assert replay(cfg, doc) == clean
  pointer = f"/components/0/layers/{len(layers) - 1}/representative"
  doc["evidence"][pointer] = {"state": "unknown"}
  assert field(replay(cfg, doc), "representative")["status"] == "unknown"
  del doc["evidence"][pointer]
  for key, value in (("index", 0), ("stack", "other"), ("representative", False)):
    saved = layers[-1][key]
    layers[-1][key] = value
    assert field(replay(cfg, doc), "representative")["indices"] == [len(layers) - 1]
    layers[-1][key] = saved
  layers.pop()
  assert "field:representative" in replay(cfg, doc)["failures"]


@pytest.mark.parametrize(
  "family,options",
  [
    ("qwen3_moe", {"mlp_only_layers": [0, 2], "num_experts": 4, "num_experts_per_tok": 2}),
    ("smollm3", {"no_rope_layers": [1, 0, 1, 0]}),
    ("qwen2", {"sliding_window": 3, "use_sliding_window": True}),
  ],
)
@pytest.mark.parametrize("folded", [True, False])
def test_alternating_blocks_preserve_order_and_labels(family, options, folded):
  from transformers import AutoConfig

  from llm_dag_tracer.causal_inventory import full_model
  from llm_dag_tracer.verify import _representative_row

  labels = ["full_attention"] * 4
  if family == "qwen2":
    labels[1::2] = ["sliding_attention"] * 2
    options = dict(options, layer_types=labels)
  cfg = AutoConfig.for_model(
    family,
    hidden_size=32,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=64,
    vocab_size=128,
    pad_token_id=0,
    **options,
  ).to_dict()
  names = {
    "qwen3_moe": "Qwen3MoeForCausalLM",
    "smollm3": "SmolLM3ForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
  }
  cfg["architectures"] = [names[family]]
  model = full_model(cfg)
  layers = [{"index": i, "stack": "layers", "type": label} for i, label in enumerate(labels)]
  if folded:
    for i, layer in enumerate(layers):
      layer["representative"] = i % 2
  doc = {"evidence": {"/layers": {"state": "known", "sources": [{"kind": "graph"}]}}}

  def compare():
    return _representative_row(
      model, doc, layers, "/layers", folded, "framework:AutoModelForCausalLM"
    )

  clean = compare()
  assert clean["status"] == "match"
  if folded:
    layers[2]["representative"], layers[3]["representative"] = 1, 0
    assert compare()["indices"] == [2, 3]
    layers[2]["representative"], layers[3]["representative"] = 0, 1
  layers[-1]["type"] = "conv"
  mismatch = compare()
  assert mismatch["status"] == "mismatch" and mismatch["indices"] == [3]
  assert mismatch["wrong_types"] == {3: labels[-1]}
  del layers[-1]["type"]
  assert compare()["status"] == "unknown"
  layers[-1]["type"] = labels[-1]
  assert compare() == clean


@pytest.mark.parametrize("length", [1, 8])
def test_prompt_has_no_history_or_state_ports(archive, length):
  cfg, doc = archive
  item = doc["components"][0]
  prompt = text_prefill("logits", [1, length, cfg["vocab_size"]], seq_len=length)
  prompt["cache_len"] = 0
  item["traces"].append(prompt)
  doc["evidence"]["/components/0/traces/1"] = doc["evidence"]["/components/0/traces/0"]
  raw = json.dumps(cfg).encode()

  def check():
    return evaluate(verify_sources(raw, doc, "text"), strict=True, modes=("prefill", "decode"))

  assert check()["passed"]
  for value in (1, 127, False, None):
    prompt["cache_len"] = value
    result = check()
    assert result["failures"] == ["field:cache_len"]
    assert field(result, "cache_len")["status"] == ("unknown" if value is None else "mismatch")
  del prompt["cache_len"]
  assert check()["failures"] == ["field:cache_len"]
  prompt["cache_len"] = 0
  prompt["inputs"].append(item["traces"][0]["inputs"][3])
  assert "field:prefill_input" in check()["failures"]
  prompt["inputs"].pop()
  assert check()["passed"]


def test_rwkv_fixed_state_does_not_determine_history_length():
  cfg = {
    "model_type": "rwkv",
    "architectures": ["RwkvForCausalLM"],
    "vocab_size": 16,
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "context_length": 1024,
  }
  raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
  step = {
    "mode": "decode",
    "batch_size": 1,
    "seq_len": 1,
    "dtype": "float32",
    "folded": False,
    "inputs": [{"name": "input_ids", "dtype": "int64", "shape": [1, 1]}],
    "outputs": [{"name": "logits", "dtype": "float32", "shape": [1, 1, 16]}],
    "cache": {
      "cache_kind": "linear_state",
      "fixed_state_bytes": 5 * 32 * 4,
      "per_layer_elems_per_token": [0],
      "total_bytes_per_token": 0,
      "total_elems_per_token": 0,
    },
  }
  for side, prefix in (("inputs", "past"), ("outputs", "present")):
    for index in range(5):
      step[side].append(
        {"name": f"{prefix}_recurrent_0_{index}", "shape": [1, 32], "dtype": "float32"}
      )
  doc = {
    "identity": {"config_origin": "declared", "config_sha256": hashlib.sha256(raw).hexdigest()},
    "components": [
      {
        "id": "text",
        "architecture": cfg,
        "resolved_class": "RwkvForCausalLM",
        "layers": [{"index": 0, "stack": "layers", "type": "linear_attention_layer0"}],
        "traces": [step],
      }
    ],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }

  def check():
    return evaluate(verify_sources(raw, doc, "text"), strict=True)

  for length in (0, 1, 127):
    step["cache_len"] = length
    assert check()["passed"], check()["failures"]
  del step["cache_len"]
  assert check()["failures"] == ["field:decode_history"]


@pytest.mark.parametrize(
  "name,encoder",
  [
    ("whisper-large-v3", "WhisperEncoder"),
    ("bart-base", "BartEncoder"),
    ("t5-small", "T5EncoderModel"),
  ],
)
@pytest.mark.parametrize("decoder", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_sequence_component_binding(name, encoder, decoder, explicit):
  raw = (FIXTURES / f"{name}.json").read_bytes()
  cfg = json.loads(raw)
  speech = name == "whisper-large-v3"
  component = "decoder" if decoder else "encoder" if speech else "text_encoder"
  cls = cfg["architectures"][0] if decoder else encoder
  task = "decoder" if decoder else "encoder"
  length = cfg["max_source_positions"] if speech else 8
  width = cfg["d_model"]
  output_length = 8 if decoder else length
  logits = decoder and cls.endswith("ForConditionalGeneration")
  channels = cfg["vocab_size"] if logits else width
  trace = text_prefill("logits" if logits else "last_hidden_state", [2, output_length, channels])
  trace["dtype"] = "float32"
  if decoder:
    trace["inputs"] = [
      {"name": "decoder_input_ids", "shape": [2, 8], "dtype": "int64"},
      {"name": "encoder_hidden_states", "shape": [2, length, width], "dtype": "float32"},
    ]
  elif speech:
    trace["inputs"] = [
      {"name": "input_features", "shape": [2, cfg["num_mel_bins"], 2 * length], "dtype": "float32"}
    ]
  item = {
    "id": component,
    "resolved_class": cls,
    "traces": [trace],
    "architecture": {"hidden_size": width},
  }
  canonical = {k: v for k, v in cfg.items() if k not in ("_name_or_path", "_commit_hash")}
  data = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
  doc = {
    "identity": {"config_origin": "declared", "config_sha256": hashlib.sha256(data).hexdigest()},
    "components": [item],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "framework_model"}]}},
  }

  def check():
    result = verify_sources(raw, doc, component, task=task if explicit else None)
    return evaluate(result, strict=True, fields=("hidden_size",))

  clean = check()
  assert clean["passed"], clean["failures"]
  if explicit:
    doc["identity"]["model_id"] = "test/fixture"
    pin = {"name": task, "resolved_class": cls}
    lock = {
      "model_id": "test/fixture",
      "revision": "a" * 40,
      "raw_sha256": hashlib.sha256(raw).hexdigest(),
      "task": pin,
    }
    assert verify_sources(raw, doc, component, lock)["task"]["status"] == "match"
    pin["resolved_class"] = "OtherModel"
    assert verify_sources(raw, doc, component, lock)["task"]["status"] == "mismatch"
    del doc["identity"]["model_id"]
  for wrong in ("BertForSequenceClassification", None):
    item["resolved_class"] = wrong
    changed = check()
    assert "field:resolved_class" in changed["failures"]
    assert field(changed, "resolved_class")["status"] == (
      "unknown" if wrong is None else "mismatch"
    )
    if speech:
      assert changed["multimodal"] == clean["multimodal"] and changed["multimodal"] is not None
  item["resolved_class"] = cls
  output = trace["outputs"][0]
  prefix = "speech" if speech else task
  for change in (
    {"name": "wrong"},
    {"shape": [2, channels]},
    {"shape": [2, output_length + 1, channels]},
    {"shape": [2, output_length, channels + 1]},
    {"shape": [2, -1, channels]},
    {"dtype": "int64"},
  ):
    trace["outputs"] = [dict(output, **change)]
    assert f"field:{prefix}_output" in check()["failures"]
  trace["outputs"] = []
  assert f"field:{prefix}_output" in check()["failures"]
  trace["outputs"] = [output]
  trace["inputs"].reverse()
  if len(trace["inputs"]) > 1:
    assert f"field:{prefix}_input" in check()["failures"]
  trace["inputs"].reverse()
  assert check() == clean


@pytest.mark.parametrize(
  "family", ["bart", "marian", "m2m_100", "pegasus_x", "t5", "mt5", "umt5", "longt5"]
)
@pytest.mark.parametrize("base", [True, False])
def test_parent_replay_uses_full_depth_and_parameter_identity(family, base):
  from transformers import AutoConfig
  from transformers.models.auto import modeling_auto

  from llm_dag_tracer.meta_loader import prepare_meta_model
  from llm_dag_tracer.verify import seq2seq_inventory

  mapping = (
    modeling_auto.MODEL_MAPPING_NAMES
    if base
    else modeling_auto.MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES
  )
  options = (
    {"d_kv": 8, "num_heads": 2, "num_layers": 3, "num_decoder_layers": 3, "d_ff": 64}
    if "t5" in family
    else {
      "encoder_layers": 3,
      "decoder_layers": 3,
      "encoder_attention_heads": 2,
      "decoder_attention_heads": 4,
      "encoder_ffn_dim": 48,
      "decoder_ffn_dim": 64,
    }
  )
  if family == "marian":
    options.update(share_encoder_decoder_embeddings=False, decoder_vocab_size=96)
  raw = AutoConfig.for_model(
    family,
    d_model=32,
    vocab_size=128,
    pad_token_id=0,
    decoder_start_token_id=1,
    architectures=[mapping[family]],
    tie_word_embeddings=family != "bart",
    **options,
  ).to_dict()
  components = []
  for key in ("encoder", "decoder"):
    tower = prepare_meta_model(raw, component=key, fold_layers=True)
    assert tower.param_breakdown and tower.buffers and tower.folding.folded
    params = {
      "unique": tower.full_param_count,
      "breakdown": tower.param_breakdown.model_dump(),
      "buffers": tower.buffers.model_dump(),
    }
    if key == "decoder" and not base:
      params["tie_word_embeddings"] = family != "bart"
    components.append(
      {
        "id": "text_encoder" if key == "encoder" else key,
        "parameters": params,
        "traces": [{"dtype": "float32"}],
      }
    )
  assert tower.seq2seq_params is not None
  parent = tower.seq2seq_params.model_dump()
  doc = {"components": components, "parent_parameters": parent}

  def inventory():
    return seq2seq_inventory(raw, doc)

  clean = inventory()
  assert clean["status"] == clean["role_status"] == clean["buffer_status"] == "match", clean
  assert clean["parent"] == parent["unique"]
  assert clean["shared"] == (0 if family in ("marian", "bart") else 4096)
  assert clean["parent_only"] == (4096 if family == "bart" else 0)
  assert clean["token_embedding"] == (3072 if family == "marian" else 4096)
  assert clean["output_head"] == (4096 if family == "bart" and not base else 0)
  parent["shared_names"].append("unrelated.weight")
  assert "parent.shared_names" in inventory()["differences"]
  parent["shared_names"].pop()
  encoder = components.pop(0)
  partial = inventory()
  assert partial["status"] == "unknown" and partial["missing_components"] == ["text_encoder"]
  parent["parent_only"] += 1
  parent["unique"] += 1
  assert inventory()["differences"] == {"parent.parent_only": 1, "parent.unique": 1}
  parent["parent_only"] -= 1
  parent["unique"] -= 1
  components.insert(0, encoder)
  assert inventory() == clean


@pytest.mark.parametrize("name", ["bart-base", "t5-small", "mt5-small", "long-t5-local-base"])
def test_parent_replay_rejects_double_counted_embedding(name):
  from llm_dag_tracer.meta_loader import prepare_meta_model

  raw = (FIXTURES / f"{name}.json").read_bytes()
  cfg = json.loads(raw)
  model = prepare_meta_model(cfg, component="decoder")
  assert model.seq2seq_params
  parent = model.seq2seq_params.model_dump()
  normalized = {k: v for k, v in cfg.items() if k not in ("_name_or_path", "_commit_hash")}
  data = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
  doc = {
    "identity": {"config_origin": "declared", "config_sha256": hashlib.sha256(data).hexdigest()},
    "parent_parameters": parent,
    "components": [
      {
        "id": "decoder",
        "resolved_class": cfg["architectures"][0],
        "architecture": {"hidden_size": cfg["d_model"]},
        "traces": [],
      }
    ],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "framework_model"}]}},
  }
  result = verify_sources(raw, doc, "decoder")
  assert result["multimodal"]["status"] == "unknown"
  shared = parent["shared"]
  parent.update(unique=parent["unique"] + shared, shared=0, shared_names=[])
  altered = verify_sources(raw, doc, "decoder")
  assert altered["multimodal"]["differences"]["parent.shared"] == -shared
  assert "component_inventory" in evaluate(altered, strict=True)["failures"]


@pytest.mark.parametrize("encoder_dtype", ["bfloat16", "float32"])
def test_m2m100_position_buffers_follow_the_component_trace_dtype(encoder_dtype):
  from transformers import M2M100Config

  from llm_dag_tracer.meta_loader import prepare_meta_model
  from llm_dag_tracer.verify import seq2seq_inventory

  raw = M2M100Config(
    d_model=32,
    encoder_layers=2,
    decoder_layers=2,
    encoder_attention_heads=2,
    decoder_attention_heads=4,
    encoder_ffn_dim=48,
    decoder_ffn_dim=64,
    vocab_size=128,
    max_position_embeddings=16,
  ).to_dict()
  components = []
  for component, dtype in [("encoder", encoder_dtype), ("decoder", "bfloat16")]:
    tower = prepare_meta_model(raw, component=component, dtype_override=dtype)
    assert tower.buffers and tower.param_breakdown
    assert tower.buffers.non_persistent_bytes == 18 * 32 * (2 if dtype == "bfloat16" else 4)
    components.append(
      {
        "id": "text_encoder" if component == "encoder" else component,
        "traces": [{"dtype": dtype}],
        "parameters": {
          "unique": tower.full_param_count,
          "buffers": tower.buffers.model_dump(),
          "breakdown": tower.param_breakdown.model_dump(),
        },
      }
    )
  assert tower.seq2seq_params
  doc = {"components": components, "parent_parameters": tower.seq2seq_params.model_dump()}
  original = seq2seq_inventory(raw, doc)
  assert original["status"] == original["buffer_status"] == "match", original
  components[1]["traces"].append({"dtype": "float32"})
  partial = seq2seq_inventory(raw, doc)
  assert partial["status"] == "match" and partial["buffer_status"] == "unknown"
  components[1]["traces"].pop()
  components[1]["parameters"]["buffers"]["non_persistent_bytes"] *= 2
  assert seq2seq_inventory(raw, doc)["differences"] == {
    "decoder.buffers.non_persistent_bytes": 1152
  }


@pytest.mark.parametrize(
  "family,name,value,origin",
  [
    ("phi", "num_key_value_heads", 4, "framework_default"),
    ("olmoe", "norm_eps", 1e-5, "framework_default"),
    ("lfm2", "activation", "silu", "module"),
  ],
)
def test_missing_raw_declarations_keep_separate_module_evidence(family, name, value, origin):
  import transformers

  from llm_dag_tracer.causal_inventory import (
    active_inventory,
    full_model,
    parameter_inventory,
    parameter_ownership,
  )

  cls = {"phi": "PhiForCausalLM", "olmoe": "OlmoeForCausalLM", "lfm2": "Lfm2ForCausalLM"}[family]
  cfg = {
    "model_type": family,
    "architectures": [cls],
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "vocab_size": 128,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "tie_word_embeddings": False,
  }
  labels = ["full_attention"] * 2
  if family == "olmoe":
    cfg.update(num_experts=4, num_experts_per_tok=2)
  if family == "lfm2":
    labels[0] = "conv"
    cfg.update(
      layer_types=labels, num_key_value_heads=2, block_multiple_of=8, block_auto_adjust_ff_dim=False
    )
  model = full_model(cfg)
  groups = parameter_ownership(model)
  active, geometry = active_inventory(model, groups)
  item = {
    "id": "text",
    "resolved_class": cls,
    "model_type": family,
    "architectures": [cls],
    "architecture": {**cfg, **geometry, name: value},
    "parameters": {**parameter_inventory(model), **active, "breakdown": groups},
    "traces": [dict(text_prefill("logits", [1, 8, 128]), folded=False)],
    "layers": [{"type": kind, "stack": "layers", "index": i} for i, kind in enumerate(labels)],
  }
  doc = {
    "components": [item],
    "identity": {"config_origin": "declared"},
    "provenance": {"transformers_version": transformers.__version__},
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }
  clean = replay(cfg, doc)
  assert clean["passed"], clean["failures"]
  assert field(clean, name)["status"] == "unknown"
  key = "effective." + name
  matched = field(clean, key)
  assert (
    matched["status"] == "match"
    and matched["expected"] == value
    and matched["resolution"] == origin
  )
  item["architecture"][name] = "tanh" if name == "activation" else value + 1
  assert "field:" + key in replay(cfg, doc)["failures"]
  del item["architecture"][name]
  assert "field:" + key in replay(cfg, doc)["failures"]
  item["architecture"][name] = value
  assert replay(cfg, doc) == clean
  doc["provenance"]["transformers_version"] = "0.0.1"
  stale = replay(cfg, doc)
  assert not stale["passed"] and field(stale, key)["status"] == "unsupported"


def test_optional_subtotal_cannot_hide_a_required_bucket(archive):
  cfg, doc = archive
  doc["schema_version"] = "1.12.5"
  groups = doc["components"][0]["parameters"]["breakdown"]
  before = replay(cfg, doc)
  groups["future_subtotal"] = 100
  assert replay(cfg, doc) == before
  groups["dense_ffn"] -= 100
  assert replay(cfg, doc)["failures"] == ["field:dense_ffn"]
  del groups["dense_ffn"]
  assert replay(cfg, doc)["failures"] == ["field:dense_ffn"]


def test_no_sparse_tables_in_dense_decoder(archive):
  cfg, doc = archive
  params = doc["components"][0]["parameters"]
  params["sparse_ple_params"] = 100
  result = replay(cfg, doc)
  assert result["failures"] == ["field:sparse_ple_params"]
  assert field(result, "sparse_ple_params")["expected"] == 0
  del params["sparse_ple_params"]
  assert replay(cfg, doc)["passed"]


def test_qwen4_text_scope_counts_only_the_sparse_table():
  cfg = json.loads((FIXTURES / "qwen4-35b-a3b.json").read_bytes())
  text = cfg["text_config"]
  total = 160_003_584 * 128
  item = {
    "id": "text",
    "model_type": text["model_type"],
    "architectures": cfg["architectures"],
    "resolved_class": "Qwen4MoeForCausalLM",
    "architecture": {
      "hidden_size": text["hidden_size"],
      "num_hidden_layers": text["num_hidden_layers"],
    },
    "traces": [text_prefill("logits", [1, 8, text["vocab_size"]])],
    "parameters": {"sparse_ple_params": total},
  }
  doc = {
    "identity": {"config_origin": "declared"},
    "components": [item],
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "framework_model"}]}},
  }
  clean = replay(cfg, doc)
  assert clean["passed"], clean["failures"]
  assert field(clean, "sparse_ple_params")["expected"] == total
  for value in (total + 1, total * 2, total + text["vocab_size"] * text["hidden_size"]):
    item["parameters"]["sparse_ple_params"] = value
    assert replay(cfg, doc)["failures"] == ["field:sparse_ple_params"]
  del item["parameters"]["sparse_ple_params"]
  lost = replay(cfg, doc)
  assert lost["failures"] == ["field:sparse_ple_params"]
  assert field(lost, "sparse_ple_params")["status"] == "unknown"
  item["parameters"]["sparse_ple_params"] = total
  assert replay(cfg, doc) == clean
  item["resolved_class"] = "Qwen2ForCausalLM"
  assert "field:resolved_class" in replay(cfg, doc)["failures"]
  item["resolved_class"] = "Qwen4MoeForCausalLM"
  text["architectures"] = item["architectures"] = ["Qwen4MoeForCausalLM"]
  item["parameters"]["sparse_ple_params"] += 1
  assert replay(cfg, doc)["failures"] == ["field:sparse_ple_params"]


def test_ple_tables_are_unique_across_non_contiguous_layers():
  import torch
  from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

  from llm_dag_tracer.causal_inventory import sparse_ple_params

  text = json.loads((FIXTURES / "qwen4-35b-a3b.json").read_bytes())["text_config"]
  text.update(ple_layer_ids=[2, 6], ngram_vocab_size_base=1024)
  with torch.device("meta"):
    model = Qwen4MoeForCausalLM(Qwen4MoeTextConfig.from_dict(text))
  first, second = [
    model.get_submodule(f"model.layers.{i}.ple.ple_embedding.ngram_embedding") for i in (1, 5)
  ]
  assert isinstance(first, torch.nn.Embedding) and isinstance(second, torch.nn.Embedding)
  assert sparse_ple_params(model) == first.weight.numel() + second.weight.numel()
  second.weight = first.weight
  with pytest.raises(ValueError, match="ownership"):
    sparse_ple_params(model)
