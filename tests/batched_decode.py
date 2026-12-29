"""Replay two native cache handoffs against the pinned folded decode ports."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import torch
import transformers
from config_inventory import pinned_cases, read_config
from huggingface_hub.constants import HF_HUB_CACHE
from matrix_report import view
from recurrent_numerics import native_states

from llm_dag_tracer.causal_inventory import full_model
from llm_dag_tracer.schema import read_json_unique


def expected_slots(owners: list[int], inputs: list, outputs: list) -> dict:
  """Unfold ports by original owner. Only sequence axes may grow."""

  def ports(specs, prefix):
    found = {}
    for spec in specs:
      if not spec["name"].startswith(prefix):
        continue
      name = spec["name"].removeprefix(prefix)
      if name in found or spec["shape"][0] != 1:
        raise ValueError(f"duplicate or non-unit port {name}")
      found[name] = spec
    return found

  before, after = ports(inputs, "past_"), ports(outputs, "present_")
  if not before or before.keys() != after.keys():
    raise ValueError("incomplete decode state pair")
  slots = {}
  for name, spec in before.items():
    m = re.fullmatch(
      r"(key|value|kv_latent|k_rope|indexer|conv|recurrent)_([0-9]+)(_[0-9]+)?", name
    )
    if m is None or int(m[2]) not in owners:
      raise ValueError(f"unbound cache port {name}")
    kind = {"kv_latent": "key", "k_rope": "value"}.get(m[1], m[1])
    shape = spec["shape"].copy()
    growth = kind not in ("conv", "recurrent")
    if growth:
      if shape[-2] != 13:
        raise ValueError(f"wrong history for {name}")
      shape[-2] += 1
    if shape != after[name]["shape"] or spec["dtype"] != after[name]["dtype"]:
      raise ValueError(f"wrong handoff for {name}")
    for i, representative in enumerate(owners):
      if representative == int(m[2]):
        live = f"{kind}_{i}{m[3] or ''}"
        if live in slots:
          raise ValueError(f"multiple owners of {live}")
        slots[live] = (shape, spec["dtype"], growth)
  return slots


def decode_plan(case: dict, raw: dict) -> dict:
  observations = {
    row["field"]: row["comparisons"][0]["observed"]
    for row in case["cells"]
    if row["field"]
    in ("inputs", "outputs", "representative", "total_bytes_per_token", "fixed_state_bytes")
    and row["profile"].get("mode", "decode") == "decode"
  }
  owners = observations["representative"]
  if len(owners) != raw["num_hidden_layers"] or any(type(v) is not int for v in owners):
    raise ValueError("wrong full-depth cache owners")
  outputs = observations["outputs"]
  (logits,) = [s for s in outputs if s["name"] == "logits"]
  if logits["shape"] != [1, 1, raw["vocab_size"]]:
    raise ValueError("wrong decode head")
  return {
    "slots": expected_slots(owners, observations["inputs"], outputs),
    "fixed": observations["fixed_state_bytes"],
    "slope": observations["total_bytes_per_token"],
    "depth": len(owners),
    "vocab": raw["vocab_size"],
    "logits_dtype": logits["dtype"],
  }


def inspect_step(output, plan: dict, batch: int, length: int, tokens: int) -> dict:
  logits = output.logits
  errors = []
  if list(logits.shape) != [batch, tokens, plan["vocab"]]:
    errors.append("logits_shape")
  if logits.dtype != getattr(torch, plan["logits_dtype"]):
    errors.append("logits_dtype")
  positions = []
  unreadable = []
  cache = getattr(output, "cache", None)
  state = getattr(output, "state", None)
  if state is None and cache is None:
    return {"errors": [*errors, "missing_state"], "logits": list(logits.shape)}
  live = native_states(output)
  if cache is not None:
    if len(cache.layers) != plan["depth"]:
      errors.append("depth")
    for i, layer in enumerate(cache.layers):
      for role, tensor in getattr(layer, "compressed_states", {}).items():
        if tensor is not None:
          live[f"{role}_{i}"] = tensor
      if not hasattr(layer, "get_seq_length"):
        if any(name.split("_")[1] == str(i) for name in live):
          errors.append(f"position_{i}")
        continue
      position = layer.get_seq_length()
      if isinstance(position, torch.Tensor) and position.is_meta:
        unreadable.append(i)
      elif type(position) is not int or position != length:
        errors.append(f"position_{i}")
      else:
        positions.append(position)
  for name in sorted(plan["slots"].keys() ^ live.keys()):
    errors.append(f"owner_{name}")
  size = 0
  for name in plan["slots"].keys() & live.keys():
    template, dtype, growth = plan["slots"][name]
    shape = [batch, *template[1:]]
    if growth:
      shape[-2] = length
    if list(live[name].shape) != shape or live[name].dtype != getattr(torch, dtype):
      errors.append(name)
    size += live[name].nbytes
  if size != batch * (plan["fixed"] + length * plan["slope"]):
    errors.append("bytes")
  return {
    "logits": list(logits.shape),
    "dtype": str(logits.dtype),
    "bytes": size,
    "position": positions[0] if positions else None,
    "meta_counters": unreadable,
    "slots": len(live),
    "errors": sorted(errors),
  }


def continuation(model, plan: dict, batch: int, history: int) -> dict:
  steps = []
  status = "verified"
  handoff = "state" if model.config.model_type == "rwkv" else "cache"
  kwargs = {}
  with torch.no_grad(), torch.device("meta"):
    for step in range(3):
      tokens = history if step == 0 else 1
      ids = torch.ones((batch, tokens), dtype=torch.long)
      try:
        output = model(input_ids=ids, use_cache=True, **kwargs)
      except (NotImplementedError, RuntimeError) as error:
        steps.append({"unsupported": str(error)})
        if status != "mismatch":
          status = "unsupported"
        break
      observed = inspect_step(output, plan, batch, history + step, tokens)
      steps.append(observed)
      if observed["errors"]:
        status = "mismatch"
      elif observed["meta_counters"] and status == "verified":
        status = "partial"
      value = getattr(output, handoff, None)
      if value is None:
        if "missing_state" not in observed["errors"]:
          observed["errors"].append(f"missing_{handoff}")
        status = "mismatch"
        break
      kwargs = {handoff: value}
  return {
    "batch_size": batch,
    "prefix": history,
    "handoff": handoff,
    "status": status,
    "steps": steps,
  }


def audit(matrix: dict, expansion_cache: Path) -> dict:
  if matrix["transformers_version"] != transformers.__version__:
    raise ValueError("wrong Transformers build")
  cases = pinned_cases(matrix["cases"])
  requirements = [
    "layers.representative",
    "trace.inputs",
    "trace.outputs",
    "trace.dtype",
    "cache.total_bytes_per_token",
    "cache.fixed_state_bytes",
  ]
  if view(dict(matrix, cases=cases), require_field=requirements)["failures"]:
    raise ValueError("missing pinned decode evidence")
  rows = []
  for i, case in enumerate(cases, 1):
    raw = read_config(case, expansion_cache if case["batch"] == "expansion" else Path(HF_HUB_CACHE))
    plan = decode_plan(case, raw)
    dtype = next(
      r["profile"]["dtype"] for r in case["cells"] if r["field"] == "total_bytes_per_token"
    )
    model = full_model(raw).eval().to(dtype=getattr(torch, dtype))
    profiles = [continuation(model, plan, batch, n) for batch in (1, 2, 3) for n in (7, 13)]
    identity = {
      k: case[k]
      for k in (
        "repo",
        "revision",
        "sha256",
        "architecture",
        "provenance",
        "report_sha256",
        "graph_sha256",
      )
    }
    rows.append(dict(identity, row=i, dtype=dtype, component="text", profiles=profiles))
  return {
    "backend": "meta",
    "decode_tokens": [1, 1],
    "use_cache": True,
    "mask": None,
    "cases": rows,
    "counts": dict(Counter(p["status"] for row in rows for p in row["profiles"])),
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  parser.add_argument("expansion_cache", type=Path)
  args = parser.parse_args()
  original = args.matrix.read_bytes()
  result = audit(read_json_unique(original), args.expansion_cache)
  result["matrix_sha256"] = hashlib.sha256(original).hexdigest()
  print(json.dumps(result, allow_nan=False, sort_keys=True))
  raise SystemExit(int(result["counts"] != {"verified": 414}))
