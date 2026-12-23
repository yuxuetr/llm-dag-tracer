"""Export the pinned V4.1 local components. No downloads, weights, remote code or AutoConfig."""

import argparse
import json
import subprocess
from pathlib import Path

from llm_dag_tracer import write_graph_ir
from llm_dag_tracer.deepseek_v41_trace import check_component, trace_release
from llm_dag_tracer.verify import evaluate, verify_sources


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path, help="new output directory")
  parser.add_argument(
    "--tracer", default="llm-dag-tracer", help="native Rust CLI with evidence support"
  )
  parser.add_argument(
    "--static-only", action="store_true", help="skip graph capture and native export"
  )
  options = parser.parse_args()
  fixtures = Path(__file__).resolve().parents[1] / "tests/fixtures"
  snapshot = fixtures / "upstream/deepseek-v41-flash"
  pin = next(
    p
    for p in json.loads((fixtures / "generative-pins.json").read_bytes())
    if p["repo"] == "deepseek-ai/DeepSeek-V4.1-Flash"
  )
  root = snapshot / "config.json"
  flat = snapshot / "inference/config.json"
  raw = root.read_bytes() if root.is_file() else None
  report, groups = trace_release(
    raw,
    flat.read_bytes() if flat.is_file() else None,
    config_revision=pin["revision"],
    inference_revision="314113f8a7dadb388215396ba5fbee2c610a04d6",
    static_only=options.static_only,
  )
  output = options.output
  output.mkdir(parents=True, exist_ok=False)
  lock = {"model_id": pin["repo"], "revision": pin["revision"], "raw_sha256": pin["sha256"]}
  checks = {}
  for component, graphs in groups.items():
    paths = [
      write_graph_ir(g, output / f"{component}.{g.trace.mode}.graph.json", indent=None)
      for g in graphs
    ]
    data = subprocess.check_output([options.tracer, "evidence", "export", *paths])
    subprocess.run(
      [options.tracer, "evidence", "validate", "-"],
      input=data,
      check=True,
      stdout=subprocess.DEVNULL,
    )
    if raw is None:
      raise ValueError("cannot bind component evidence without config.json")
    doc = json.loads(data)
    result = verify_sources(raw, doc, component, lock)
    (item,) = doc["components"]
    issues = check_component(json.loads(raw), item, len(report["prompt"]["ids"]))
    result["local_issues"] = issues
    # Only the vision tower has its own matching config scope. Keep the
    # generic reader's unknowns for components under nonstandard keys.
    checks[component] = evaluate(
      result,
      strict=True,
      identity="captured",
      fields=(
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "head_dim",
      )
      if component == "vision"
      else ("model_type", "architectures"),
      modes=("prefill",) if component == "vision" else ("prefill", "decode"),
    )
    if issues:
      checks[component]["passed"] = False
      checks[component]["failures"].extend(i["field"] for i in issues)
    (output / f"{component}.evidence.json").write_bytes(data)
  report["component_checks"] = checks
  (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print(report["scope"], output / "summary.json")
  for component, check in checks.items():
    print(component, "matched requested fields" if check["passed"] else check["failures"])
  return int(report["config"]["status"] != "match" or any(not c["passed"] for c in checks.values()))


if __name__ == "__main__":
  raise SystemExit(main())
