"""Replay the pinned xLSTM inventory and the separate native control offline."""

import argparse
import json
import subprocess
import tarfile
import tempfile
from importlib.util import find_spec
from pathlib import Path

import torch
from huggingface_hub.errors import StrictDataclassFieldValidationError
from transformers import xLSTMConfig

from llm_dag_tracer import write_graph_ir
from llm_dag_tracer.xlstm import NativeControl


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path, help="a new output directory")
  parser.add_argument("--tracer", default="llm-dag-tracer", help="native CLI with evidence support")
  args = parser.parse_args()
  fixtures = Path(__file__).resolve().parents[1] / "tests/fixtures"
  pins = json.loads((fixtures / "generative-pins.json").read_bytes())
  pin = next(p for p in pins if p["repo"] == "NX-AI/xLSTM-7b")
  with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    with tarfile.open(fixtures / "headers/xlstm-7b.tar.xz") as archive:
      archive.extractall(root, filter="data")
    control = NativeControl(pin["revision"], (root / "config.json").read_bytes())
    inventory = control.inventory(root / "model.safetensors.index.json")
  if inventory["status"] != "matched_inventory":
    raise ValueError(f"xLSTM inventory mismatch: {inventory['issues']}")
  out = args.output
  out.mkdir(parents=True, exist_ok=False)
  graphs = [control.trace("prefill"), control.trace("decode")]
  paths = [write_graph_ir(g, out / f"{g.trace.mode}.graph.json", indent=None) for g in graphs]
  data = subprocess.check_output([args.tracer, "evidence", "export", *paths])
  subprocess.run(
    [args.tracer, "evidence", "validate", "-"], input=data, check=True, stdout=subprocess.DEVNULL
  )
  evidence = json.loads(data)
  (component,) = evidence["components"]
  decode = next(t for t in component["traces"] if t["mode"] == "decode")
  cache = graphs[1].summary.kv_cache
  if (
    evidence["identity"]["model_id"] != graphs[0].model.model_id
    or component["parameters"]["unique"] != inventory["unique_params"]
    or cache is None
    or decode["cache"]["fixed_state_bytes"] != cache.fixed_state_bytes
    or decode["cache"]["total_bytes_per_token"] != 0
  ):
    raise ValueError("native xLSTM evidence disagrees with the control")
  rejected = []
  for field, name in control.report["requested_kernels"].items():
    try:
      xLSTMConfig.from_dict({field: name})
    except StrictDataclassFieldValidationError as exc:
      if field not in str(exc):
        raise
      rejected.append(field)
  report = {
    **control.report,
    "scope": "native_control",
    "inventory": inventory,
    "provenance": evidence["provenance"],
    "fixed_state_bytes": cache.fixed_state_bytes,
    "kv_bytes_per_token": cache.total_bytes_per_token,
    "requested_runtime": {
      "cuda_available": torch.cuda.is_available(),
      "packages_found": {
        name: find_spec(name) is not None for name in ("xlstm", "mlstm_kernels", "triton")
      },
      "rejected_selectors": rejected,
      "executed": False,
    },
    "native_padded_batch": control.compare_padded_batch(),
    "synthetic_cpu_max_abs_error": control.compare_steps(),
    "all_blocks_fp64_max_abs_error": control.compare_continuation(),
  }
  (out / "model.evidence.json").write_bytes(data)
  (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print("xLSTM native control", inventory["matched"], "tensors", out / "summary.json")


if __name__ == "__main__":
  main()
