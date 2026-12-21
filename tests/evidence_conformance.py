"""Replay the public cohort with a native binary. Run separately in each environment."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from test_upstream import SOURCES, public_config, write_sentence_repo

from llm_dag_tracer import trace_components, trace_model
from llm_dag_tracer.schema import GraphIR


def graphs(name: str, directory: Path) -> list[GraphIR]:
  config = public_config(name)
  if name in ("t5-small", "bart-base"):
    return list(trace_components(config, seq_len=8, enrich=False))
  if name in ("bge-m3", "qwen3-embedding-8b"):
    write_sentence_repo(directory, name, "lasttoken" if name.startswith("qwen") else "cls_token")
    return [trace_model(directory, seq_len=8)]
  result = [trace_model(config, seq_len=8, enrich=False)]
  if name == "qwen3-8b":
    result.append(trace_model(config, mode="decode", cache_len=13, enrich=False))
  return result


def replay(binary: Path, output: Path) -> Counter[str]:
  def export(files: list[Path]) -> bytes:
    return subprocess.check_output([binary, "evidence", "export", *files])

  output.mkdir(parents=True, exist_ok=True)
  counts: Counter[str] = Counter()
  for name in sorted(SOURCES):
    with TemporaryDirectory() as temp:
      files = []
      for i, graph in enumerate(graphs(name, Path(temp))):
        path = Path(temp) / f"graph_ir_{i}.json"
        path.write_text(graph.model_dump_json())
        files.append(path)
      raw = export(files)
      assert raw == export(files[::-1]), name
      assert not any(s in raw for s in (temp.encode(), b"/Users/", b"/private/", b"hf_", b"sk-")), (
        name
      )
    report = output / f"{name}.json"
    report.write_bytes(raw)
    subprocess.run([binary, "evidence", "validate", report], stdout=subprocess.DEVNULL, check=True)
    doc = json.loads(raw)
    counts["reports"] += 1
    for c in doc["components"]:
      counts["components"] += 1
      counts["resolved_class"] += int(bool(c["resolved_class"]))
      counts["parameters"] += int(c["parameters"]["unique"] > 0)
      for key, value in c["architecture"].items():
        counts[key] += int(value is not None)
      counts["layers"] += len(c.get("layers", []))
      counts["typed_layers"] += sum(layer["type"] is not None for layer in c.get("layers", []))
      for trace in c["traces"]:
        counts["traces"] += 1
        counts["outputs"] += int("outputs" in trace)
        counts["weights_" + trace["weights"]["status"]] += 1
        counts["compute_" + trace["compute"]["coverage"]] += 1
        counts["cache"] += int("cache" in trace)
  return counts


if __name__ == "__main__":
  binary, output = map(Path, sys.argv[1:])
  print(json.dumps(replay(binary, output), sort_keys=True))
