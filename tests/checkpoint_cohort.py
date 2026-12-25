"""Audit the original public captures without changing the strict cohort."""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from evidence_mutations import unavailable_pins
from generative_cohort import check_inventory, load_pins
from operator_gaps import replay
from test_sharded_headers import MLA, PAIRED, full_inventory, unpack_pair

from llm_dag_tracer import GraphIR, verify
from llm_dag_tracer.repo_probe import audit_safetensors_against_ir, read_indexed_safetensors
from llm_dag_tracer.schema import read_json_unique


def batch_reports(directory: Path, expansion: bool) -> dict[Path, dict]:
  excluded = unavailable_pins(expansion)
  expected = {
    directory / (pin["repo"].replace("/", "--") + ".json"): pin
    for pin in load_pins(expansion=expansion)
    if pin["repo"] not in excluded
  }
  actual = set(directory.glob("*.json"))
  if actual != expected.keys() or len(expected) != (54 if expansion else 15):
    raise ValueError(
      f"wrong report set in {directory}: missing {sorted(expected.keys() - actual)}, "
      f"extra {sorted(actual - expected.keys())}"
    )
  return expected


def check_capture(pin: dict, doc: dict) -> dict[str, str]:
  repo = pin["repo"]
  identity = doc["identity"]
  if (
    identity.get("model_id") != repo
    or identity.get("source", repo) != repo
    or identity.get("source_revision") != pin["revision"]
    or identity.get("raw_config_sha256") != pin["sha256"]
    or identity.get("config_origin") != "declared"
  ):
    raise ValueError(f"wrong capture identity for {repo}")
  (item,) = doc["components"]
  if (
    item["id"] != "text"
    or item["model_type"] != pin["family"]
    or item["resolved_class"] != pin["architecture"]
  ):
    raise ValueError(f"wrong component or task for {repo}")
  traces = item["traces"]
  profiles = [(t["mode"], t["batch_size"], t["seq_len"], t["cache_len"]) for t in traces]
  if sorted(profiles) != [("decode", 1, 1, 13), ("prefill", 1, 8, 0)]:
    raise ValueError(f"wrong trace profiles for {repo}")
  return {t["mode"]: t["weights"]["status"] for t in traces}


def validated(binary: Path, path: Path) -> dict:
  raw = path.read_bytes()
  subprocess.run(
    [binary, "evidence", "validate", "-"], input=raw, check=True, stdout=subprocess.DEVNULL
  )
  return read_json_unique(raw)


def compare_replay(captured: dict, archived: dict) -> None:
  """The local replay may add storage observations, never change the executed model."""
  if archived["identity"].get("source_revision") is not None:
    raise ValueError("expected an archived replay")
  for key in ("model_id", "raw_config_sha256", "config_sha256"):
    if archived["identity"].get(key) != captured["identity"][key]:
      raise ValueError(f"different {key} in archived replay")
  if captured["provenance"] != archived["provenance"]:
    raise ValueError("different framework or tracer versions")

  def execution(doc: dict) -> dict:
    (item,) = doc["components"]
    traces = [{k: v for k, v in t.items() if k != "weights"} for t in item["traces"]]
    return dict(item, traces=traces)

  if execution(captured) != execution(archived):
    raise ValueError("different component observations")
  first, second = (t["weights"] for t in archived["components"][0]["traces"])
  if first != second or not first.get("all_shards_parsed") or not first.get("header_sha256"):
    raise ValueError("missing or different archived weight evidence across modes")


def reconcile_layout(
  graph: GraphIR, config: dict, archive, coverage: dict, inventory: dict
) -> dict:
  """Recompute the direct audit before accounting for any converted names."""
  # Count the stored embedding once when the output projection is tied.
  omitted = 0
  if config.get("tie_word_embeddings") is True:
    table, head = "model.embed_tokens.weight", "lm_head.weight"
    aliases = {w.fqn: w.tied_aliases for w in graph.weights if w.tied_aliases}
    if (
      aliases != {table: [head], head: [table]}
      or table not in archive.tensors
      or head in archive.tensors
    ):
      raise ValueError("expected a reciprocal embedding alias and only one stored table")
    omitted = 1
  direct = audit_safetensors_against_ir(archive, graph.model_copy(deep=True))
  if direct.coverage is None or direct.coverage.model_dump() != coverage:
    raise ValueError("archived direct coverage differs from capture")
  if direct.header_sha256 != inventory["header_sha256"]:
    raise ValueError("different header inventory")
  converted = {}
  if config["model_type"] == "qwen3_moe":
    converted = verify.qwen3_moe_layout(graph, config, archive.tensors)
  elif config["model_type"] == "deepseek_v2":
    converted = verify.deepseek_v2_layout(graph, config, archive.tensors)
  direct_bytes = sum(v.nbytes for k, v in archive.tensors.items() if ".experts." not in k)
  if (
    coverage["unverified_layout"] != converted.get("banks", 0)
    or coverage["verified"] + converted.get("banks", 0) != coverage["expected"]
    or coverage["verified"] - omitted + converted.get("matrices", 0) != inventory["matched"]
    or coverage["verified_params"] + converted.get("elements", 0) != inventory["unique_params"]
    or direct_bytes + converted.get("storage_bytes", 0) != inventory["storage_bytes"]
  ):
    raise ValueError("direct and converted layouts disagree with the full inventory")
  return converted


def pair_checkpoint(doc: dict, archived: dict, graphs: list[GraphIR] | None = None) -> dict:
  import torch
  import transformers

  repo = doc["identity"]["model_id"]
  compare_replay(doc, archived)
  provenance = archived["provenance"]
  if (
    provenance["transformers_version"] != transformers.__version__
    or provenance["torch_version"] != torch.__version__
  ):
    raise ValueError(f"{repo}: different inventory environment")
  with TemporaryDirectory() as tmp:
    raw, index, lock = unpack_pair(Path(tmp), repo)
    model, tensors = full_inventory(index, repo)
    check_inventory(model, doc["components"][0], graphs)
    lock["header"]["tensors"] = tensors
    captured = verify.verify_sources(raw, doc, "text", lock)
    result = verify.verify_sources(raw, archived, "text", lock, index)
    for report, origin in ((captured, "captured"), (result, "archived")):
      checked = verify.evaluate(report, strict=True, modes=("prefill", "decode"))
      if report["identity"] != origin or not checked["passed"]:
        raise ValueError(f"{repo}: invalid {origin} evidence {checked['failures']}")
    inventory = result["checkpoint"]
    if (
      inventory["status"] != "matched_inventory"
      or inventory["header_sha256"] != result["native_header_sha256"]
    ):
      raise ValueError(f"{repo}: unverified archived inventory")
    traces = archived["components"][0]["traces"]
    weights = traces[0]["weights"]
    if (
      not weights.get("dtype_breakdown")
      or weights["num_shards"] != inventory["shards"]
      or weights["total_bytes"] != read_json_unique(index.read_bytes())["metadata"]["total_size"]
    ):
      raise ValueError(f"{repo}: inconsistent index or shard counts")
    report = {
      "identity": result["identity"],
      "index_sha256": lock["header"]["sha256"],
      "trace_dtype": {t["mode"]: t["dtype"] for t in traces},
      "layout": result["traces"],
      "coverage": weights["coverage"],
      "inventory": inventory,
    }
    if graphs is not None:
      if sorted(g.trace.mode for g in graphs) != ["decode", "prefill"]:
        raise ValueError(f"{repo}: expected both graph modes")
      spec = lock["header"]
      archive = read_indexed_safetensors(
        index,
        index_sha256=spec["sha256"],
        shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
      )
      cfg = read_json_unique(raw)
      verify.bind_layer_rows(doc, graphs)
      first_layout, second_layout = (verify.layer_structure(model, g)["parameters"] for g in graphs)
      if first_layout != second_layout or first_layout["unique"] != inventory["unique_params"]:
        raise ValueError(f"{repo}: inconsistent parameter inventory")
      report["parameters"] = first_layout
      if repo == MLA:
        for graph in graphs:
          if verify.attention_geometry(model, graph) != "mla":
            raise ValueError("unverified MLA projections")
        depth = cfg["num_hidden_layers"]
        layer_ids = {int(k.split(".")[2]) for k in archive.tensors if k.startswith("model.layers.")}
        report["mla"] = {
          "compressed_layers": depth,
          "additional_layer_indices": sorted(layer_ids - set(range(depth))),
          "quant_aux_bytes": inventory["quant_aux_bytes"],
          "fp32_routers_stored_bf16": depth - cfg["first_k_dense_replace"],
        }
      first, second = (
        reconcile_layout(g, cfg, archive, weights["coverage"], inventory) for g in graphs
      )
      if first != second:
        raise ValueError(f"{repo}: converted layout differs between modes")
      report["replayed_modes"] = sorted(g.trace.mode for g in graphs)
      if first:
        report["converted"] = first
    return report


def audit(
  binary: Path, first: Path, second: Path, paired: Path | None = None, graphs: Path | None = None
) -> dict:
  if graphs is not None and paired is None:
    raise ValueError("--graphs requires --paired")
  rows = {}
  counts = {"prefill": Counter(), "decode": Counter()}
  excluded = {}
  for expansion, directory in ((False, first), (True, second)):
    for pin in load_pins(expansion=expansion):
      if pin["repo"] in unavailable_pins(expansion):
        excluded[pin["repo"]] = "gated" if pin.get("skip") else "unresolved"
    for path, pin in batch_reports(directory, expansion).items():
      doc = validated(binary, path)
      states = check_capture(pin, doc)
      for mode, status in states.items():
        counts[mode][status] += 1
      rows[pin["repo"]] = {"identity": doc["identity"], "native": states}
      if paired is not None and pin["repo"] in PAIRED:
        name = pin["repo"].split("/")[-1].lower()
        archived = validated(binary, paired / f"{name}.json")
        saved = [g for _, g in replay(binary, graphs, [path])] if graphs is not None else None
        rows[pin["repo"]]["archive"] = pair_checkpoint(doc, archived, saved)
  return {
    "public": len(rows) + sum(v == "unresolved" for v in excluded.values()),
    "captured": len(rows),
    "native": counts,
    "excluded": excluded,
    "rows": rows,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("binary", type=Path)
  parser.add_argument("first", type=Path)
  parser.add_argument("second", type=Path)
  parser.add_argument("--paired", type=Path, help="Offline --paired-header output directory")
  parser.add_argument("--graphs", type=Path, help="Captured TRACER_AUDIT_GRAPHS directory")
  args = parser.parse_args()
  if not __debug__:
    raise SystemExit("archive fixtures require enabled assertions")
  print(
    json.dumps(
      audit(args.binary, args.first, args.second, args.paired, args.graphs), sort_keys=True
    )
  )
