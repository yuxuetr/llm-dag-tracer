"""Compare a validated Model Evidence document with independent, unmodified inputs."""

from __future__ import annotations

from typing import Any

# Read the source directly. A faulty export must not choose its own expected key.
_DECLARATIONS = {
  "vocab_size": ("tokens", "vocab_size"),
  "max_position_embeddings": (
    "positions",
    "max_position_embeddings",
    "n_positions",
    "max_sequence_length",
    "seq_length",
  ),
  "activation": (
    "function",
    "hidden_act",
    "activation_function",
    "dense_act_fn",
    "hidden_activation",
  ),
  "norm_eps": ("epsilon", "rms_norm_eps", "layer_norm_eps", "layer_norm_epsilon", "norm_eps"),
}


def _row(
  doc: dict, field: str, pointer: str, observed: Any, expected: Any, source: str | None, unit: str
) -> dict:
  entry = doc["evidence"].get(pointer, {})
  state = entry.get("state")
  if state in {"conflict", "unsupported", "not_applicable"}:
    status, reason = state, entry.get("reason", state)
  elif expected is None:
    status, reason = "unknown", "missing_declaration"
  elif observed is None or state != "known" or not entry.get("sources"):
    status, reason = "unknown", entry.get("reason", "missing_observation")
  else:
    equal = type(expected) is type(observed) and observed == expected
    status, reason = ("match", "exact") if equal else ("mismatch", "different_value")
  return {
    "field": field,
    "pointer": pointer,
    "unit": unit,
    "source": source,
    "expected": expected,
    "observed": observed,
    "status": status,
    "reason": reason,
  }


def compare_config(config: dict, doc: dict, component: str) -> list[dict]:
  """Compare a selected component without promoting framework defaults to declarations."""
  found = [(i, c) for i, c in enumerate(doc["components"]) if c["id"] == component]
  if len(found) != 1:
    raise ValueError(f"expected exactly one component {component!r}")
  index, item = found[0]
  path = f"/components/{index}/architecture"
  rows = []
  for field, (unit, *keys) in _DECLARATIONS.items():
    key = next((k for k in keys if config.get(k) is not None), None)
    rows.append(
      _row(
        doc,
        field,
        f"{path}/{field}",
        item["architecture"].get(field),
        config.get(key),
        f"/{key}" if key else None,
        unit,
      )
    )
  return rows
