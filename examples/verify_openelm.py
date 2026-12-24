"""Compare the pinned OpenELM-270M header, full decoder and folded attention offline."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from llm_dag_tracer import write_graph_ir
from llm_dag_tracer.openelm import compare_release, trace


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path, help="a new output directory")
  parser.add_argument("--tracer", default="llm-dag-tracer", help="native CLI with evidence support")
  args = parser.parse_args()
  fixtures = Path(__file__).resolve().parents[1] / "tests/fixtures"
  pins = json.loads((fixtures / "generative-expansion.json").read_bytes())
  pin = next(p for p in pins if p["repo"] == "apple/OpenELM-270M")
  revision = pin["revision"]
  raw = (fixtures / "upstream/openelm-270m/config.json").read_bytes()
  header = (fixtures / "headers/openelm-270m.json").read_bytes()
  report = compare_release(revision, raw, header)
  if report["status"] != "match" or report["sha256"] != pin["sha256"]:
    raise ValueError(f"OpenELM release mismatch: {report['issues']}")

  out = args.output
  out.mkdir(parents=True, exist_ok=False)
  paths = []
  for mode in ("prefill", "decode"):
    full = trace(revision, raw, header, mode)
    folded = trace(revision, raw, header, mode, attention_only=True)
    if folded.summary.kv_cache != full.summary.kv_cache:
      raise ValueError("folded and full KV summaries disagree")
    sizes = [0] * len(report["layers"])
    for mapping in folded.layer_folding.mappings:
      j = 1 + 2 * mapping.traced_layer_idx
      for i in mapping.original_layer_indices:
        for port in (0, 1):
          a, b = folded.outputs[j + port], full.outputs[1 + 2 * i + port]
          if (a.shape, a.dtype) != (b.shape, b.dtype):
            raise ValueError(f"layer {i} cache mismatch")
          sizes[i] += 4 * math.prod(b.shape) // b.shape[2]
    if mode == "prefill":
      report.update(
        kv_bytes_per_layer_per_token=sizes,
        attention_repeats=[m.repeat_count for m in folded.layer_folding.mappings],
      )
    elif sizes != report["kv_bytes_per_layer_per_token"]:
      raise ValueError("prefill and decode KV costs disagree")
    paths.append(write_graph_ir(full, out / f"{mode}.graph.json", indent=None))
    write_graph_ir(folded, out / f"attention-{mode}.graph.json", indent=None)

  # Only the complete local decoder contributes to the public evidence document.
  data = subprocess.check_output([args.tracer, "evidence", "export", *paths])
  subprocess.run(
    [args.tracer, "evidence", "validate", "-"], input=data, check=True, stdout=subprocess.DEVNULL
  )
  evidence = json.loads(data)
  (component,) = evidence["components"]
  decode = next(t for t in component["traces"] if t["mode"] == "decode")
  if (
    component["parameters"]["unique"] != report["inventory"]["unique_params"]
    or component["parameters"]["tie_word_embeddings"] is not True
    or decode["cache"]["total_bytes_per_token"] != sum(report["kv_bytes_per_layer_per_token"])
    or any(
      component["architecture"][key] is not None
      for key in ("num_attention_heads", "num_key_value_heads", "intermediate_size")
    )
  ):
    raise ValueError("export disagrees with OpenELM replay")
  report.update(scope="local_replay", provenance=evidence["provenance"])
  (out / "model.evidence.json").write_bytes(data)
  (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print("OpenELM local replay", report["inventory"]["matched"], "tensors", out / "summary.json")


if __name__ == "__main__":
  main()
