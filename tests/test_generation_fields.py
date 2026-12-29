import hashlib
import json

import pytest
import torch
from transformers import Qwen2Config

from llm_dag_tracer.causal_inventory import full_model


@pytest.fixture
def example():
  cfg = Qwen2Config(
    architectures=["Qwen2ForCausalLM"],
    num_hidden_layers=1,
    hidden_size=16,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=32,
    vocab_size=16,
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=None,
  )
  raw = cfg.to_dict()
  generation = {
    "bos_token_id": 1,
    "eos_token_id": [2, 1],
    "pad_token_id": 1,
    "do_sample": True,
    "top_k": 4,
  }
  tokenizer = {
    "bos_token": None,
    "eos_token": {"content": "stop"},
    "pad_token": "pad",
    "added_tokens_decoder": {
      "1": {"content": "pad", "special": True},
      "2": {"content": "stop", "special": True},
    },
  }
  return raw, full_model(raw).eval(), generation, tokenizer


def test_role_overrides_and_bounds(example, monkeypatch):
  from generation_fields import generation_checks

  raw, model, generation, tokenizer = example
  clean = generation_checks(*example)
  assert clean["effective"]["eos_token_id"] == [2, 1]
  assert clean["effective"]["pad_token_id"] == clean["effective"]["bos_token_id"] == 1
  assert clean["effective"]["top_k"] == 4
  assert clean["checks"]["tokenizer/eos_token"]["status"] == "verified"
  assert clean["checks"]["tokenizer/bos_token"]["status"] == "unknown"
  assert model.generation_config.eos_token_id == 2
  for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
    with pytest.raises(ValueError, match=key):
      generation_checks(raw, model, dict(generation, **{key: 16}), tokenizer)
  changed = generation_checks(raw, model, dict(generation, eos_token_id=[3, 1]), tokenizer)
  assert changed["checks"]["tokenizer/eos_token"]["status"] == "mismatch"
  with pytest.raises(ValueError, match="eos_token_id"):
    generation_checks(dict(raw, eos_token_id=3), model, generation, tokenizer)
  for matrix in (model.get_input_embeddings(), model.get_output_embeddings()):
    with monkeypatch.context() as patch:
      patch.setitem(
        matrix._parameters, "weight", torch.nn.Parameter(matrix.weight.new_empty(15, 16))
      )
      with pytest.raises(ValueError, match="vocabulary"):
        generation_checks(*example)
  assert generation_checks(*example) == clean


def test_missing_and_explicit_null(example):
  from generation_fields import generation_checks

  raw, model, _, tokenizer = example
  missing = generation_checks(raw, model, None, None)
  assert missing["checks"]["generation_config.json"]["status"] == "unknown"
  assert missing["checks"]["tokenizer/eos_token"]["status"] == "unknown"
  assert missing["checks"]["tokenizer/eos_token"]["reason"] == "missing_file"
  assert missing["effective"]["pad_token_id"] == 2
  assert missing["scope"] == "constructor_only"
  empty = generation_checks(raw, model, {"eos_token_id": None}, tokenizer)
  assert empty["effective"]["eos_token_id"] is None
  assert empty["effective"]["pad_token_id"] is None
  assert empty["checks"]["tokenizer/eos_token"]["status"] == "unknown"
  assert empty["checks"]["tokenizer/eos_token"]["reason"] == "no_effective_id"


def test_tokenizer_evidence_and_numeric_settings(example):
  from generation_fields import generation_checks

  raw, model, generation, tokenizer = example
  limited = {"bos_token": None, "eos_token": "stop"}
  result = generation_checks(raw, model, dict(generation, temperature=1), limited)
  checks = result["checks"]
  assert checks["tokenizer/bos_token"]["reason"] == "explicit_null"
  assert checks["tokenizer/pad_token"]["reason"] == "absent"
  assert checks["tokenizer/eos_token"]["reason"] == "unmapped"
  decoder = tokenizer["added_tokens_decoder"]
  decoder["16"] = decoder.pop("2")
  with pytest.raises(ValueError, match="eos_token_id"):
    generation_checks(*example)
  decoder["1"] = decoder["16"]
  with pytest.raises(ValueError, match="ambiguous"):
    generation_checks(*example)


def test_pair_files_have_independent_pins(tmp_path):
  from generation_fields import read_files

  rev = "b" * 40
  config = b'{"model_type":"qwen2"}'
  values = b'{"eos_token_id":[2,1]}'
  pin = {
    "revision": rev,
    "sha256": hashlib.sha256(config).hexdigest(),
    "generation_config.json": hashlib.sha256(values).hexdigest(),
  }
  root = tmp_path / "models--org--model" / "snapshots" / rev
  root.mkdir(parents=True)
  (root / "config.json").write_bytes(config)
  path = root / "generation_config.json"

  def fresh():
    return read_files(tmp_path, "org/model", rev, pin["sha256"], pin)

  assert fresh() == (None, None)
  path.write_bytes(values)
  assert fresh() == (json.loads(values), None)
  path.write_bytes(b'{"eos_token_id":[2,3]}')
  with pytest.raises(ValueError, match="generation_config"):
    fresh()
  path.write_bytes(values)
  with pytest.raises(ValueError, match="release"):
    read_files(tmp_path, "org/model", "c" * 40, pin["sha256"], pin)
  (root / "config.json").write_bytes(b"{}")
  with pytest.raises(ValueError, match="config"):
    fresh()
  (root / "config.json").write_bytes(config)
  assert fresh() == (json.loads(values), None)
  path.write_bytes(b"null")
  pin["generation_config.json"] = hashlib.sha256(b"null").hexdigest()
  with pytest.raises(ValueError, match="object"):
    fresh()
