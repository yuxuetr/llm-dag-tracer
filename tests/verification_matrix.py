"""Offline field audit of the two generative batches and pinned reference fixtures."""

import hashlib
import json
from pathlib import Path

from checkpoint_cohort import check_capture, validated
from generative_cohort import load_pins
from test_upstream import FIXTURES, SOURCES

from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import _field_evidence, bind_config


def public_cases(pins: list[dict], rows: list[dict]) -> list[dict]:
  planned = {p["repo"]: p for p in load_pins(pins)}
  results = {}
  for row in rows:
    repo = row["repo"]
    pin = planned.get(repo)
    if not pin or repo in results or any(row.get(k) != v for k, v in pin.items()):
      raise ValueError(f"foreign or duplicate batch result for {repo}")
    status, stage = row["status"], row["stage"]
    if (
      status not in {"skipped", "passed", "missing", "failed", "unsupported"}
      or (status == "skipped") != bool(pin.get("skip"))
      or (status == "passed" and stage != "report")
      or not stage
    ):
      raise ValueError(f"invalid native outcome for {repo}")
    results[repo] = {"status": status, "stage": stage}
  cases = []
  for repo, pin in planned.items():
    case = dict(pin, cohort="public", name=repo.replace("/", "--"), components=["text"])
    case["native"] = results.get(repo, {"status": "missing", "stage": "batch_result"})
    if pin.get("skip"):
      case["excluded"] = pin["skip"]
    cases.append(case)
  return cases


def references() -> list[dict]:
  return [
    {
      "cohort": "reference",
      "name": name,
      "repo": repo,
      "revision": revision,
      "sha256": digest,
      "components": ["decoder", "text_encoder"] if name in ("bart-base", "t5-small") else ["text"],
    }
    for name, (repo, revision, digest) in SOURCES.items()
  ]


def reference_input(case: dict) -> bytes:
  raw = (FIXTURES / (case["name"] + ".json")).read_bytes()
  if hashlib.sha256(raw).hexdigest() != case["sha256"]:
    raise ValueError(f"wrong reference digest for {case['name']}")
  if case["name"] == "qwen3-embedding-8b":
    # write_sentence_repo serializes the pinned config for the pooling fixture.
    return json.dumps(read_json_unique(raw)).encode()
  return raw


def check_reference(case: dict, doc: dict) -> None:
  identity = doc["identity"]
  if (
    any(identity.get(key) not in (None, case["repo"]) for key in ("model_id", "source"))
    or identity.get("source_revision") not in (None, case["revision"])
    or sorted(c["id"] for c in doc["components"]) != case["components"]
  ):
    raise ValueError(f"wrong reference scope for {case['name']}")
  bind_config(reference_input(case), doc)


def read_capture(case: dict, binary: Path, path: Path) -> dict | None:
  if not path.is_file():
    case["report"] = "missing"
    return None
  doc = validated(binary, path)
  if case["cohort"] == "public":
    if case["native"]["status"] != "passed":
      raise ValueError(f"unexpected report for {case['repo']}")
    check_capture(case, doc)
  else:
    check_reference(case, doc)
  case.update(
    report="present",
    report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    provenance=doc["provenance"],
  )
  return doc


def captures(binary: Path, first: Path, second: Path, reference: Path):
  batches = []
  for expansion, directory in enumerate((first, second)):
    pins = load_pins(expansion=bool(expansion))
    rows = read_json_unique((directory / "result.json").read_bytes())["rows"]
    batches.append((directory / "reports", public_cases(pins, rows)))
  load_pins([pin for _, cases in batches for pin in cases])
  for root, cases in [*batches, (reference, references())]:
    extra = {p.stem for p in root.glob("*.json")} - {c["name"] for c in cases}
    if extra:
      raise ValueError(f"unexpected reports {sorted(extra)}")
    for case in cases:
      yield case, read_capture(case, binary, root / (case["name"] + ".json"))


def cell(
  doc: dict, component: str, group: str, rows: list[dict], *, profile: dict | None = None
) -> dict:
  """Combine verifier comparisons for a single claim. Keep all underlying observations."""
  if not rows:
    raise ValueError("missing verification rows")
  field, unit = rows[0]["field"], rows[0]["unit"]
  comparisons = []
  states = set()
  for row in rows:
    if (row["field"], row["unit"]) != (field, unit):
      raise ValueError(f"incompatible comparisons for {field}")
    proof = _field_evidence(doc, row["pointer"], row["observed"])
    detail = dict(row, evidence=proof)
    if detail not in comparisons:
      comparisons.append(detail)
    state = row["status"]
    if state not in {
      "match",
      "unknown",
      "conflict",
      "mismatch",
      "unsupported",
      "partial",
      "not_applicable",
    }:
      raise ValueError(f"unexpected verification state {state}")
    if state == "match":
      state = "verified" if row["source"] and row["expected"] is not None else "unknown"
    if state == "not_applicable" and not (
      row["reason"] == "routing_disabled"
      or (
        row["expected"] is None
        and row["observed"] is None
        and (row["source"] or "").startswith("framework_model:")
      )
    ):
      state = "unknown"
    states.add(state)
  if "conflict" in states or {"not_applicable", "verified"} <= states:
    status = "conflict"
  elif "mismatch" in states:
    status = "mismatch"
  elif "partial" in states or ("verified" in states and len(states) > 1):
    status = "partial"
  elif "unknown" in states:
    status = "unknown"
  elif "unsupported" in states:
    status = "unsupported"
  else:
    (status,) = states
  return {
    "group": group,
    "component": component,
    "field": field,
    "unit": unit,
    "profile": profile or {},
    "status": status,
    "comparisons": comparisons,
  }
