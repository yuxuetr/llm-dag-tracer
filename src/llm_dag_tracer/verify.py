"""Compare a validated Model Evidence document with independent, unmodified inputs."""

from __future__ import annotations

from typing import Any

# Read the source directly. A faulty export must not choose its own expected key.
_DECLARATIONS = {
  "hidden_size": ("channels", "hidden_size", "n_embd", "d_model", "dim"),
  "num_hidden_layers": (
    "layers",
    "num_hidden_layers",
    "n_layer",
    "num_layers",
    "n_layers",
    "depth",
  ),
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
  if field in ("architectures", "model_type") and not entry:
    entry = doc["evidence"].get(pointer.rpartition("/")[0], {})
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
  path = f"/components/{index}"
  scope, prefix = config, ""
  for key in ("thinker_config", "vlm_config", f"{component}_config"):
    if isinstance(scope.get(key), dict):
      scope, prefix = scope[key], f"{prefix}/{key}"
  rows = []
  for key in ("model_type", "architectures"):
    source = scope.get(key)
    location = f"{prefix}/{key}"
    if key == "architectures" and not source:
      source, location = config.get(key), "/architectures"
    if key == "model_type" and component == "text" and not prefix and "vision_config" in config:
      # Flattened VLMs declare the parent type only.
      source = None
    rows.append(
      _row(doc, key, f"{path}/{key}", item.get(key), source, location if source else None, "class")
    )
  declarations = _DECLARATIONS.copy()
  if component in ("encoder", "text_encoder", "decoder"):
    decoder = component == "decoder"
    side = "decoder" if decoder else "encoder"
    scoped = {
      "num_hidden_layers": (
        side + "_layers",
        "num_" + side + "_layers",
        side + "_num_hidden_layers",
      ),
      "max_position_embeddings": ("max_target_positions" if decoder else "max_source_positions",),
    }
    for name, candidates in scoped.items():
      if any(scope.get(k) is not None for k in candidates):
        declarations[name] = (declarations[name][0], *candidates)
  for field, (unit, *keys) in declarations.items():
    supplied = {k: scope[k] for k in keys if scope.get(k) is not None}
    key = next(iter(supplied), None)
    row = _row(
      doc,
      field,
      f"{path}/architecture/{field}",
      item["architecture"].get(field),
      scope.get(key),
      f"{prefix}/{key}" if key else None,
      unit,
    )
    if any(v != row["expected"] for v in supplied.values()):
      row.update(status="conflict", reason="conflicting_aliases", declarations=supplied)
    rows.append(row)
  return rows
