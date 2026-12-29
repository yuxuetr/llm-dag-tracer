"""Offline generation and special-token checks for the pinned causal releases."""

import hashlib
import warnings
from copy import copy, deepcopy
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE
from transformers import GenerationConfig

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.repo_probe import parse_generation_info, parse_tokenizer_info
from llm_dag_tracer.schema import read_json_unique

FILES = ("generation_config.json", "tokenizer_config.json")
PINS = read_json_unique((Path(__file__).parent / "fixtures/generation-pins.json").read_bytes())
IDS = ("bos_token_id", "eos_token_id", "pad_token_id")
SETTINGS = (
  "do_sample",
  "temperature",
  "top_p",
  "top_k",
  "repetition_penalty",
  "max_length",
  "max_new_tokens",
)


def read_files(cache: Path, repo: str, revision: str, digest: str, pin: dict):
  if pin.get("revision") != revision or pin.get("sha256") != digest:
    raise ValueError("wrong generation release")
  snapshot = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision

  def read(name):
    file = snapshot / name
    if name not in pin or not file.is_file():
      return None
    blob = file.read_bytes()
    if hashlib.sha256(blob).hexdigest() != pin[name]:
      raise ValueError(f"wrong {name} digest")
    data = read_json_unique(blob)
    if not isinstance(data, dict) or not data:
      raise ValueError(f"expected nonempty {name} object")
    return data

  generation, tokenizer = map(read, FILES)
  if (generation is not None or tokenizer is not None) and hashlib.sha256(
    (snapshot / "config.json").read_bytes()
  ).hexdigest() != digest:
    raise ValueError("wrong generation config binding")
  return generation, tokenizer


def generation_checks(raw: dict, model, generation: dict | None, tokenizer: dict | None) -> dict:
  vocab = raw["vocab_size"]
  checks = {}

  def record(key, expected, observed, source, *, reason=None):
    match = verify._same_value(expected, observed, "")
    checks[key] = {
      "expected": expected,
      "observed": observed,
      "source": source,
      "status": "unknown" if reason else "verified" if match else "mismatch",
      "reason": reason,
    }

  if type(vocab) is not int or vocab <= 0 or model.config.vocab_size != vocab:
    raise ValueError("invalid vocabulary")
  for key, table in (
    ("input", model.get_input_embeddings()),
    ("output", model.get_output_embeddings()),
  ):
    if table.weight.ndim != 2 or table.weight.shape[0] != vocab:
      raise ValueError(f"wrong {key} vocabulary")
    record(key + "_vocabulary", vocab, table.weight.shape[0], "/vocab_size")

  def validate(key, value):
    if value is None:
      return
    ids = value if key == "eos_token_id" and isinstance(value, list) else [value]
    if not ids or any(type(v) is not int or not 0 <= v < vocab for v in ids):
      raise ValueError(f"invalid {key} for vocabulary {vocab}")

  base = {}
  for key in IDS:
    field = type(model.config).__dataclass_fields__.get(key)
    expected = raw.get(key, field.default if field else None)
    validate(key, expected)
    actual = getattr(model.config, key, None)
    if not verify._same_value(expected, actual, "") or not verify._same_value(
      actual, getattr(model.generation_config, key), ""
    ):
      raise ValueError(f"inconsistent constructor {key}")
    source = (
      "/" + key if key in raw else type(model.config).__name__ + " default" if field else "absent"
    )
    record(key, expected, actual, source, reason="absent" if source == "absent" else None)
    base[key] = actual

  # A release file replaces the constructor's generation config. It is not a kwargs patch.
  local = copy(model)
  if generation is not None:
    parsed = parse_generation_info(generation)
    for key in IDS:
      validate(key, generation.get(key))
    local.generation_config = GenerationConfig.from_dict(deepcopy(generation))
    for key in (*IDS, *SETTINGS):
      if key in generation:
        value = generation[key]
        if key in IDS[:2]:
          value = value if isinstance(value, list) else [] if value is None else [value]
        if key in ("temperature", "top_p", "repetition_penalty") and type(value) is int:
          value = float(value)
        if not verify._same_value(value, getattr(parsed, key), ""):
          raise ValueError(f"inconsistent parsed {key}")
  with warnings.catch_warnings():
    warnings.filterwarnings(
      "ignore", message="Using the model-agnostic default .max_length.*", category=UserWarning
    )
    prepared, _ = local._prepare_generation_config(None)
  local._prepare_special_tokens(
    prepared, kwargs_has_attention_mask=True, device="cpu", batch_size=1
  )
  effective = {k: getattr(prepared, k) for k in SETTINGS}
  for key in IDS:
    token = getattr(prepared, "_" + key.removesuffix("_id") + "_tensor")
    effective[key] = token.tolist() if token is not None else None
    validate(key, effective[key])

  inputs = base if generation is None else generation
  expected = {k: inputs.get(k) for k in IDS}
  eos = expected["eos_token_id"]
  if type(eos) is int:
    expected["eos_token_id"] = [eos]
  if expected["pad_token_id"] is None and expected["eos_token_id"]:
    expected["pad_token_id"] = expected["eos_token_id"][0]
  for k in SETTINGS:
    if inputs.get(k) is not None:
      expected[k] = inputs[k]
  if not verify._same_value(expected, {k: effective[k] for k in expected}, ""):
    raise ValueError("wrong effective generation settings")
  record(
    FILES[0],
    expected if generation is not None else None,
    {k: effective[k] for k in expected},
    FILES[0],
    reason="missing_file" if generation is None else None,
  )

  info = parse_tokenizer_info(tokenizer) if tokenizer is not None else None
  decoder = (tokenizer or {}).get("added_tokens_decoder", {})
  for key in IDS:
    role = key.removesuffix("_id")
    text = getattr(info, role, None)
    found = [
      int(i)
      for i, t in decoder.items()
      if text and t.get("content") == text and t.get("special") is True
    ]
    if len(found) > 1:
      raise ValueError(f"ambiguous tokenizer {role}")
    if found:
      validate(key, found[0])
    target = effective[key]
    if isinstance(target, list):
      target = target[0]
    reason = None
    if tokenizer is None:
      reason = "missing_file"
    elif role not in tokenizer:
      reason = "absent"
    elif tokenizer[role] is None:
      reason = "explicit_null"
    elif not found:
      reason = "unmapped"
    elif target is None:
      reason = "no_effective_id"
    record(
      "tokenizer/" + role,
      target,
      found[0] if found else None,
      FILES[1] + "/" + role,
      reason=reason,
    )
  return {
    "checks": checks,
    "scope": "constructor_only" if generation is None else "generation_file",
    "constructor": base,
    "effective": effective,
    "generation": generation,
  }


def generation_fields(raw: dict, model, graphs: list[GraphIR]) -> dict:
  if [g.trace.mode for g in graphs] != ["prefill", "decode"]:
    raise ValueError("expected prefill and decode")
  for graph in graphs:
    verify.layer_structure(model, graph)
    verify.output_projection(model, graph)
    if graph.outputs[0].name != "logits" or graph.outputs[0].shape[-1] != raw["vocab_size"]:
      raise ValueError("wrong output vocabulary on " + graph.trace.mode)
  source = graphs[0].model
  pin = PINS.get(source.model_id)
  files = (None, None)
  if pin:
    if not source.source_revision:
      raise ValueError("missing generation release")
    files = read_files(
      Path(HF_HUB_CACHE),
      source.model_id,
      source.source_revision,
      source.config_sources["raw_config_sha256"],
      pin,
    )
  result = generation_checks(raw, model, *files)
  result["files"] = {
    name: pin[name] if pin and value is not None else None
    for name, value in zip(FILES, files, strict=True)
  }
  return result
