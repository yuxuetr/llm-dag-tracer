"""Replay both pinned OCR and SVG releases offline with the header and processor fixtures."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

from llm_dag_tracer import write_graph_ir
from llm_dag_tracer.deepseek_ocr import ParentReplay
from llm_dag_tracer.verify import evaluate, verify_sources


def replay(pin: dict, root: Path, out: Path, tracer: str, tokenizer: Path | None = None) -> dict:
  raw = (root / "config.json").read_bytes()
  repo = pin["repo"]
  model = ParentReplay(
    repo, pin["revision"], raw, task_class=pin["architecture"], release_prompt=True
  )
  processor = (
    Path(__file__).resolve().parents[1] / "tests/fixtures/upstream/deepseek-ocr-processor.json"
  )
  settings = model.check_processor(processor.read_bytes(), revision=pin["revision"])
  tokenizer_digest = (
    model.check_tokenizer(tokenizer.read_bytes()) if tokenizer is not None else None
  )
  report = model.inventory(root / "model.safetensors.index.json")
  if report["status"] != "matched_inventory":
    raise ValueError(f"{repo} inventory mismatch: {report['issues']}")
  prefill = model.trace()
  decode = model.trace(cache_len=prefill.trace.seq_len)
  report["parameter_activity"] = {
    "prefill": model.check_boundary(prefill),
    "decode": model.check_boundary(decode, previous=prefill),
  }
  cache = decode.summary.kv_cache
  if (
    cache is None
    or cache.cache_kind != "standard_kv"
    or cache.total_bytes_per_token != 12 * 2 * 10 * 128 * 2
  ):
    raise ValueError(f"{repo} wrong decode cache size")
  paths = {}
  for graph in (prefill, decode):
    n = graph.trace.seq_len
    length = n + graph.trace.cache_len
    if graph.summary.full_param_count != report["unique_params"]:
      raise ValueError(f"{repo} parameter count disagrees with header")
    if [(t.shape, t.dtype) for t in graph.outputs] != [([1, n, 129280], "float32")] + [
      ([1, 10, length, 128], "bfloat16")
    ] * 24:
      raise ValueError(f"{repo} unexpected {graph.trace.mode} outputs")
    mode = graph.trace.mode
    paths[mode] = write_graph_ir(graph, out / f"{mode}.graph.json", indent=None)
  graphs = {mode: path.read_bytes() for mode, path in paths.items()}
  lock = {
    "model_id": repo,
    "revision": pin["revision"],
    "raw_sha256": pin["sha256"],
    "graph_sha256": {mode: hashlib.sha256(blob).hexdigest() for mode, blob in graphs.items()},
  }
  data = subprocess.check_output([tracer, "evidence", "export", *paths.values()])
  subprocess.run(
    [tracer, "evidence", "validate", "-"], input=data, check=True, stdout=subprocess.DEVNULL
  )
  doc = json.loads(data)
  comparison = verify_sources(raw, doc, "model", lock, graphs=graphs)
  checks = evaluate(
    comparison,
    strict=True,
    identity="captured",
    modes=("prefill", "decode"),
    fields=(
      "model_type",
      "architectures",
      "hidden_size",
      "num_hidden_layers",
      "num_attention_heads",
      "num_key_value_heads",
      "head_dim",
      "intermediate_size",
      "num_experts",
      "num_experts_per_tok",
      "vocab_size",
      "max_position_embeddings",
    ),
  )
  if not checks["passed"]:
    raise ValueError(f"{repo} declaration mismatch: {checks['failures']}")
  report["declarations"] = {}
  report["graph_checks"] = {}
  for row in checks["rows"]:
    section = "graph_checks" if row["source"] == "GraphIR" else "declarations"
    report[section][row["field"]] = row["status"]
  (out / "config.json").write_bytes(raw)
  (out / "source.lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
  (out / "model.evidence.json").write_bytes(data)
  report.update(
    scope="local_replay",
    processor=settings,
    prompt={
      "source": "local_tokenizer" if tokenizer_digest else "recorded_ids",
      "tokenizer_sha256": tokenizer_digest,
      "prefix": model.prompt_ids[: model.text_lengths[0]],
      "suffix": model.prompt_ids[-model.text_lengths[1] :],
    },
    resolved_class=prefill.model.resolved_class,
    image_size=model.side,
    image_positions=model.slots,
    kv_bytes_per_token=cache.total_bytes_per_token,
    prefill_tokens=prefill.trace.seq_len,
    provenance=doc["provenance"],
  )
  return report


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path, help="a new output directory")
  parser.add_argument("--tracer", default="llm-dag-tracer", help="native CLI with evidence support")
  parser.add_argument(
    "--tokenizers",
    type=Path,
    help="directory with <organization>/<model>/tokenizer.json at both pinned revisions",
  )
  options = parser.parse_args()
  fixtures = Path(__file__).resolve().parents[1] / "tests/fixtures"
  pins = {p["repo"]: p for p in json.loads((fixtures / "generative-pins.json").read_bytes())}
  options.output.mkdir(parents=True, exist_ok=False)
  for repo in ("deepseek-ai/DeepSeek-OCR", "baidu/Unlimited-SVG"):
    name = repo.split("/")[-1].lower()
    out = options.output / name
    out.mkdir()
    with tempfile.TemporaryDirectory() as root:
      with tarfile.open(fixtures / "headers" / f"{name}.tar.xz") as archive:
        archive.extractall(root, filter="data")
      tokenizer = options.tokenizers / repo / "tokenizer.json" if options.tokenizers else None
      report = replay(pins[repo], Path(root), out, options.tracer, tokenizer)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(repo, report["status"], report["matched"], out / "summary.json")


if __name__ == "__main__":
  main()
