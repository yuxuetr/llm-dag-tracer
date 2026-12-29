"""Query offline verification cells. Run from the repository with PYTHONPATH=tests:src."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from evidence_drift import matrix_delta

from llm_dag_tracer.schema import read_json_unique


def canonical(value):
  return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def measured(check):
  return (
    bool(check.get("source"))
    and check.get("expected") is not None
    and check.get("observed") is not None
  )


def summarize(cells: list) -> dict:
  counts = Counter(c["status"] for c in cells)
  eligible = len(cells) - counts["not_applicable"]
  compared = sum(
    c["status"] != "not_applicable"
    and any(
      r["status"] in {"match", "mismatch", "conflict"} and measured(r) for r in c["comparisons"]
    )
    for c in cells
  )
  return {
    "total": len(cells),
    "counts": dict(counts),
    "eligible": eligible,
    "compared": compared,
    "verified_fraction": counts["verified"] / eligible if eligible else None,
    "compared_fraction": compared / eligible if eligible else None,
  }


def reasons(row):
  if row.get("reason"):
    yield row["reason"]
  for check in row["comparisons"]:
    if check.get("reason") and check["status"] != "match":
      yield check["reason"]


def view(
  data: dict,
  *,
  model=None,
  cohort=None,
  revision=None,
  component=None,
  group=None,
  field=None,
  status=None,
  reason=None,
  profile=None,
  require_field=(),
  details=False,
) -> dict:
  if data["version"] != 1 or (profile is not None and not isinstance(profile, dict)):
    raise ValueError("expected matrix v1 and a profile object")
  by_group, by_field, by_profile = defaultdict(list), defaultdict(list), defaultdict(list)
  models, excluded, failures, observations, all_rows = [], [], [], [], []
  for i, case in enumerate(data["cases"]):
    if (
      (model and case["repo"] != model)
      or (cohort and case["cohort"] != cohort)
      or (revision and case["revision"] != revision)
    ):
      continue
    identity = {k: case[k] for k in ("cohort", "name", "repo", "revision", "sha256")}
    if case.get("excluded"):
      excluded.append({**identity, "reason": case["excluded"]})
      continue
    selected = []
    for j, row in enumerate(case["cells"]):
      if any(
        value is not None and row[k] != value
        for k, value in (
          ("component", component),
          ("group", group),
          ("field", field),
          ("status", status),
        )
      ):
        continue
      if reason and reason not in reasons(row):
        continue
      if any(
        k not in row["profile"] or canonical(row["profile"][k]) != canonical(v)
        for k, v in (profile or {}).items()
      ):
        continue
      if row["status"] == "verified" and (
        not row["comparisons"]
        or not all(r["status"] == "match" and measured(r) for r in row["comparisons"])
      ):
        raise ValueError(f"missing or conflicting evidence at /cases/{i}/cells/{j}")
      selected.append(row)
      by_group[row["group"]].append(row)
      by_field[row["group"], row["field"]].append(row)
      by_profile[canonical(row["profile"])].append(row)
      if details:
        observations.append(
          {
            **identity,
            "report_sha256": case.get("report_sha256"),
            "pointer": f"/cases/{i}/cells/{j}",
            "cell": row,
          }
        )
    all_rows.extend(selected)
    models.append({**identity, **summarize(selected)})
    for key in require_field:
      hits = [r for r in selected if f"{r['group']}.{r['field']}" == key]
      if not hits or any(r["status"] != "verified" for r in hits):
        failures.append({**identity, "required": key, "counts": summarize(hits)["counts"]})
  if not models and require_field:
    failures.append({"reason": "empty_selection"})
  return {
    "transformers_version": data["transformers_version"],
    "models": models,
    "excluded": excluded,
    "totals": summarize(all_rows),
    "groups": [{"group": k, **summarize(v)} for k, v in sorted(by_group.items())],
    "fields": [{"group": g, "field": f, **summarize(v)} for (g, f), v in sorted(by_field.items())],
    "profiles": [{"profile": json.loads(k), **summarize(v)} for k, v in sorted(by_profile.items())],
    "failures": failures,
    "observations": observations,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("matrix", type=Path)
  for name in ("model", "revision", "cohort", "component", "group", "field", "status", "reason"):
    parser.add_argument("--" + name)
  parser.add_argument(
    "--profile", type=read_json_unique, help="subset of profile keys as a JSON object"
  )
  parser.add_argument("--require-field", action="append", default=[], metavar="GROUP.FIELD")
  parser.add_argument("--details", action="store_true")
  parser.add_argument(
    "--baseline", type=Path, help="compare the entire matrix and fail on any drift"
  )
  options = vars(parser.parse_args())
  data = read_json_unique(options.pop("matrix").read_bytes())
  if baseline := options.pop("baseline"):
    if any(v is not None and v is not False and v != [] for v in options.values()):
      parser.error("baseline comparison requires unfiltered matrices")
    delta = matrix_delta(read_json_unique(baseline.read_bytes()), data)
    print(canonical(delta))
    raise SystemExit(int(bool(delta["changes"])))
  if options["require_field"] and (options["status"] or options["reason"]):
    parser.error("a required field cannot be filtered by its outcome")
  result = view(data, **options)
  print(canonical(result))
  raise SystemExit(int(bool(result["failures"])))
