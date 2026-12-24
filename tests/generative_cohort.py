"""Optional local Hub replay. Report all locked candidates, including excluded cases."""

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE
from operator_gaps import capture
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from llm_dag_tracer import GraphIR, trace_model
from llm_dag_tracer.verify import evaluate, layer_structure, verify_sources


def load_pins(pins: list[dict] | None = None, *, expansion: bool = False) -> list[dict]:
  if pins is None:
    filename = "generative-expansion.json" if expansion else "generative-pins.json"
    path = Path(__file__).parent / "fixtures" / filename
    pins = json.loads(path.read_bytes())
  if not isinstance(pins, list) or not pins:
    raise ValueError("expected a nonempty list of snapshots")
  repos = set()
  digests = set()
  for pin in pins:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", pin["repo"]):
      raise ValueError("invalid repository")
    if not re.fullmatch("[0-9a-f]{40}", pin["revision"]):
      raise ValueError("invalid revision")
    if not re.fullmatch("[0-9a-f]{64}", pin["sha256"]):
      raise ValueError("invalid digest")
    # Report filenames contain the repository but omit the revision.
    if pin["repo"] in repos:
      raise ValueError("duplicate repository")
    if pin["sha256"] in digests:
      raise ValueError("duplicate digest")
    repos.add(pin["repo"])
    digests.add(pin["sha256"])
  return pins


def check_inventory(model, item: dict) -> None:
  """Compare folded evidence with unique objects from the full official causal model."""

  def require(section: dict, key: str, expected: int | str) -> None:
    actual = section.get(key)
    if type(actual) is not type(expected) or actual != expected:
      raise ValueError(f"{key}: expected {expected}, observed {actual}")

  require(item, "resolved_class", type(model).__name__)
  params = dict(model.named_parameters())
  if not params or any(not p.is_meta for p in params.values()):
    raise ValueError("expected full model on meta")
  embedding = model.get_input_embeddings().weight
  shared = sum(
    p.numel()
    for name, p in params.items()
    if any(
      k in name
      for k in (".shared_mlp.", ".shared_experts.", ".shared_expert.", ".shared_expert_gate.")
    )
  )
  routed = inactive = routers = 0
  for name, bank in model.named_modules():
    if not name.endswith(".experts"):
      continue
    block = model.get_submodule(name.removesuffix(".experts"))
    router = getattr(block, "router", None) or getattr(block, "gate", None)
    top = getattr(router, "top_k", None)
    weights = dict(bank.named_parameters())
    if router is None or type(top) is not int or set(weights) != {"gate_up_proj", "down_proj"}:
      raise ValueError(f"unsupported expert layout at {name}")
    n, h, width = weights["down_proj"].shape
    if (
      not 0 < top <= n
      or router.weight.shape != (n, h)
      or weights["gate_up_proj"].shape != (n, 2 * width, h)
    ):
      raise ValueError(f"inconsistent expert layout at {name}")
    arch = item["architecture"]
    require(arch, "num_experts", n)
    require(arch, "num_experts_per_tok", top)
    require(arch, "moe_intermediate_size", width)
    # Only concatenated banks carry a count. A single shared MLP can have any width.
    if hasattr(block, "shared_experts"):
      count, size = model.config.n_shared_experts, block.shared_experts.down_proj.in_features
    elif hasattr(block, "shared_expert"):
      count, size = 1, block.shared_expert.down_proj.in_features
    elif model.config.model_type == "granitemoehybrid":
      layer = model.get_submodule(name.rsplit(".", 2)[0])
      count, size = 1, layer.shared_mlp.output_linear.in_features
    else:
      count, size = 0, 0
    require(arch, "num_shared_experts", count)
    require(arch, "shared_intermediate_size", size)
    routers += sum(p.numel() for p in router.parameters())
    routed += sum(p.numel() for p in weights.values())
    inactive += sum(p[top:].numel() for p in weights.values())

  full = sum(p.numel() for p in params.values())
  counts = item["parameters"]
  require(counts, "unique", full)
  require(counts, "tie_word_embeddings", embedding is model.get_output_embeddings().weight)
  require(counts, "active_incl_embedding", full - inactive)
  require(counts, "active_excl_embedding", full - inactive - embedding.numel())
  require(counts["breakdown"], "moe_routed", routed)
  require(counts["breakdown"], "moe_shared", shared)
  require(counts["breakdown"], "router", routers)
  if not routed:
    for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size"):
      if item["architecture"].get(key) is not None:
        raise ValueError(f"{key} reported without an expert bank")
    if model.config.model_type == "granitemoehybrid":
      arch = item["architecture"]
      require(arch, "num_shared_experts", 1)
      for i in range(model.config.num_hidden_layers):
        prefix = f"model.layers.{i}.shared_mlp"
        h, size = params[f"{prefix}.output_linear.weight"].shape
        if h != embedding.shape[1] or params[f"{prefix}.input_linear.weight"].shape != (
          2 * size,
          h,
        ):
          raise ValueError(f"inconsistent projections at {prefix}")
        require(arch, "shared_intermediate_size", size)
        require(arch, "intermediate_size", size)
  if model.config.model_type == "lfm2":
    for i in range(model.config.num_hidden_layers):
      prefix = f"model.layers.{i}.feed_forward"
      shape = params[f"{prefix}.w2.weight"].shape
      if (
        shape[0] != embedding.shape[1]
        or params[f"{prefix}.w1.weight"].shape != shape[::-1]
        or params[f"{prefix}.w3.weight"].shape != shape[::-1]
      ):
        raise ValueError(f"inconsistent projections at {prefix}")
      require(item["architecture"], "intermediate_size", shape[1])


def layer_semantics(blocks, rows: list[dict]) -> dict:
  """Check only labels supported by the full modules or a tested mask selector."""
  verified = observed = 0
  for i, (block, row) in enumerate(zip(blocks, rows, strict=True)):
    label = row.get("type")
    observed += int(bool(label))
    expected = None
    attn = getattr(block, "self_attn", None)
    kind = type(attn).__name__
    mixer = type(getattr(block, "mixer", None)).__name__
    if attn is not None and kind in (
      "MistralAttention",
      "MixtralAttention",
      "Phi3Attention",
      "Starcoder2Attention",
    ):
      # The eager CPU mask controls exercise this branch with and without a window.
      expected = "sliding_attention" if attn.config.sliding_window is not None else "full_attention"
    elif attn is not None and kind == "Olmo3Attention":
      expected = attn.attention_type
    elif (
      kind
      in (
        "Lfm2Attention",
        "Lfm2MoeAttention",
        "Qwen3NextAttention",
        "BambaAttention",
        "GraniteMoeHybridAttention",
      )
      or mixer == "NemotronHAttention"
    ):
      expected = "full_attention"
    elif type(getattr(block, "conv", None)).__name__ in ("Lfm2ShortConv", "Lfm2MoeShortConv"):
      expected = "conv"
    elif type(block).__name__ == "RwkvBlock" and hasattr(block.attention, "time_decay"):
      expected = "linear_attention_layer0" if hasattr(block, "pre_ln") else "linear_attention"
    elif type(block).__name__ == "ZambaHybridLayer":
      expected = "hybrid"
    elif mixer == "NemotronHMLP":
      expected = "mlp"
    elif (
      mixer in ("MambaMixer", "FalconMambaMixer", "NemotronHMamba2Mixer")
      or type(getattr(block, "mamba", None)).__name__
      in ("BambaMixer", "GraniteMoeHybridMambaLayer", "ZambaMambaMixer")
      or type(getattr(block, "linear_attn", None)).__name__ == "Qwen3NextGatedDeltaNet"
    ):
      expected = "linear_attention"
    elif kind == "DeepseekV32Attention" and hasattr(attn, "indexer"):
      expected = "indexed_attention"
    if i != row["index"] or (expected is not None and expected != label):
      raise ValueError(f"layer {i}: expected {expected}, observed {label}")
    verified += int(expected is not None)
  return {"observed": observed, "verified": verified, "unknown": len(rows) - verified}


def replay(pin: dict, raw: bytes, binary: Path) -> tuple[bytes, list[GraphIR]]:
  if not HF_HUB_OFFLINE:
    raise RuntimeError("set HF_HUB_OFFLINE=1")
  repo = pin["repo"]
  lock = {"model_id": repo, "revision": pin["revision"], "raw_sha256": pin["sha256"]}
  traces = []
  with TemporaryDirectory() as temp:
    graphs = []
    for mode in ("prefill", "decode"):
      graph = trace_model(repo, mode=mode, seq_len=8, cache_len=13, enrich=False)
      if graph.model.resolved_class != pin["architecture"]:
        raise ValueError("task class mismatch")
      traces.append(graph)
      path = Path(temp) / f"graph_ir_{mode}.json"
      path.write_text(graph.model_dump_json())
      graphs.append(path)
    data = subprocess.check_output([binary, "evidence", "export", *graphs])
    capture(graphs, data)
  subprocess.run(
    [binary, "evidence", "validate", "-"], input=data, check=True, stdout=subprocess.DEVNULL
  )
  verified = verify_sources(raw, json.loads(data), "text", lock)
  result = evaluate(verified, strict=True, identity="captured", modes=("prefill", "decode"))
  if not result["passed"]:
    raise ValueError(f"strict verification failed {result['failures']}")
  return data, traces


def batch(pins: list[dict], cache: Path, binary: Path, reports: Path) -> list[dict]:
  reports.mkdir(parents=True, exist_ok=False)
  rows = []
  for pin in pins:
    name = pin["repo"].replace("/", "--")
    row = {**pin, "status": "failed", "stage": "snapshot"}
    rows.append(row)
    if pin.get("skip"):
      row["stage"] = "access"
      row["status"] = "skipped"
      continue
    directory = cache / f"models--{name}" / "snapshots" / pin["revision"]
    try:
      raw = (directory / "config.json").read_bytes()
    except FileNotFoundError:
      row["status"] = "missing"
      continue
    try:
      if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("wrong raw config digest")
      config = json.loads(raw)
      if config["model_type"] != pin["family"] or config["architectures"][0] != pin["architecture"]:
        raise ValueError("declaration mismatch")
      if pin["family"] not in CONFIG_MAPPING:
        row["stage"] = "mapping"
        row["status"] = "unsupported"
        continue
      # Isolate upstream rejection of the exact snapshot before running the tracer.
      row["stage"] = "official_config"
      cfg = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
      row["stage"] = "replay"
      data, traces = replay(pin, raw, binary)
      row["stage"] = "full_inventory"
      with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
        model.tie_weights()
      (item,) = json.loads(data)["components"]
      check_inventory(model, item)
      row["stage"] = "layer_structure"
      first, second = (layer_structure(model, graph) for graph in traces)
      if first != second:
        raise ValueError("prefill and decode layer structure differs")
      blocks = model.get_submodule(first["stack"])
      row["layer_structure"] = {**first, **layer_semantics(blocks, item["layers"])}
      row["stage"] = "full_inventory"
      (reports / f"{name}.json").write_bytes(data)
      row["status"] = "passed"
    except Exception as error:  # noqa: BLE001
      # Keep each independent failure in the denominator and fail the batch at the end.
      message = " ".join(str(error).split())[:240]
      row["error"] = f"{type(error).__name__} {message}"
  return rows


if __name__ == "__main__":
  if not HF_HUB_OFFLINE:
    raise SystemExit("set HF_HUB_OFFLINE=1")
  if len(sys.argv) < 3 or sys.argv[3:] not in ([], ["--expansion"]):
    raise SystemExit("expected binary, output directory and optional --expansion")
  pins = load_pins(expansion=bool(sys.argv[3:]))
  rows = batch(pins, Path(HF_HUB_CACHE), Path(sys.argv[1]), Path(sys.argv[2]))
  counts = Counter(row["status"] for row in rows)
  by_family = {}
  for row in rows:
    by_family.setdefault(row["family"], Counter())[row["status"]] += 1
  print(
    json.dumps(
      {"total": len(rows), "counts": counts, "by_family": by_family, "rows": rows}, sort_keys=True
    )
  )
  raise SystemExit(int(counts["passed"] != len(rows)))
