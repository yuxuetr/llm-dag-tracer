"""Optional local Hub replay. Report all locked candidates, including excluded cases."""

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub.constants import HF_HUB_CACHE, HF_HUB_OFFLINE
from operator_gaps import capture
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from llm_dag_tracer import GraphIR, trace_model
from llm_dag_tracer.semantics import check_paths
from llm_dag_tracer.verify import (
  attention_geometry,
  bind_layer_rows,
  evaluate,
  layer_structure,
  recurrent_geometry,
  verify_sources,
)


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


def _check_ownership(model, counts: dict, routed: set, routers: set) -> None:
  """Use full module objects and their roles, independently of folded parameter names."""
  embedding = set(model.get_input_embeddings().parameters())
  groups = {
    "embedding": embedding,
    "output_head": set(model.get_output_embeddings().parameters()) - embedding,
    "moe_routed": routed,
    "router": routers,
    "moe_shared": set(),
    "norm": set(),
    "attention_or_ssm": set(),
    "dense_ffn": set(),
    "other": set(),
  }
  for module in model.modules():
    kind = type(module).__name__
    if isinstance(module, torch.nn.LayerNorm) or kind.endswith(
      ("RMSNorm", "RMSNormGated", "LayerNorm1P")
    ):
      groups["norm"].update(module.parameters())
    elif kind.endswith(("Attention", "MambaMixer", "ShortConv")) or kind in (
      "BambaMixer",
      "GraniteMoeHybridMambaLayer",
      "NemotronHMamba2Mixer",
      "Qwen3NextGatedDeltaNet",
    ):
      groups["attention_or_ssm"].update(module.parameters())
    elif kind.endswith("MLP") or kind == "RwkvFeedForward":
      groups["dense_ffn"].update(module.parameters())
    elif kind == "ZambaHybridLayer":
      groups["other"].update(module.linear.parameters())
    for role in ("shared_mlp", "shared_experts", "shared_expert", "shared_expert_gate"):
      branch = getattr(module, role, None)
      if isinstance(branch, torch.nn.Module):
        groups["moe_shared"].update(branch.parameters())

  # Q/K and gated norms belong to their own category even inside a mixer.
  groups["attention_or_ssm"] -= groups["norm"]
  groups["dense_ffn"] -= groups["moe_shared"]
  owned = set()
  for key, objects in groups.items():
    if owned & objects:
      raise ValueError(f"ambiguous parameter ownership in {key}")
    owned.update(objects)
  for name, param in model.named_parameters():
    if param not in owned:
      raise ValueError(f"unknown parameter ownership at {name}")

  breakdown = counts.get("breakdown")
  if not isinstance(breakdown, dict) or not breakdown:
    raise ValueError("missing parameter breakdown")
  if extra := breakdown.keys() - groups.keys():
    raise ValueError(f"unknown parameter categories: {sorted(extra)}")
  discrepancies = []
  for key, objects in groups.items():
    expected = sum(p.numel() for p in objects)
    actual = breakdown.get(key)
    if type(actual) is not int or actual != expected:
      discrepancies.append(f"{key}: expected {expected}, observed {actual}")
  if discrepancies:
    raise ValueError(", ".join(discrepancies))


def check_inventory(model, item: dict, graphs: list[GraphIR] | None = None) -> None:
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
  routed, routers = set(), set()
  inactive = 0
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
    routers.update(router.parameters())
    routed.update(weights.values())
    inactive += sum(p[top:].numel() for p in weights.values())

  full = sum(p.numel() for p in params.values())
  counts = item["parameters"]
  require(counts, "unique", full)
  require(counts, "tie_word_embeddings", embedding is model.get_output_embeddings().weight)
  require(counts, "active_incl_embedding", full - inactive)
  require(counts, "active_excl_embedding", full - inactive - embedding.numel())
  _check_ownership(model, counts, routed, routers)
  for graph in graphs or ():
    stats = graph.summary
    if stats.param_breakdown is None or stats.param_breakdown.model_dump() != counts["breakdown"]:
      raise ValueError(f"wrong {graph.trace.mode} param_breakdown")
    for key in ("num_experts", "num_experts_per_tok"):
      if getattr(graph.model, key) != item["architecture"].get(key):
        raise ValueError(f"wrong {graph.trace.mode} {key}")
    for key, value in (
      ("full_param_count", full),
      ("active_param_count_incl_embedding", full - inactive),
      ("active_param_count_excl_embedding", full - inactive - embedding.numel()),
    ):
      if getattr(stats, key) != value:
        raise ValueError(f"wrong {graph.trace.mode} {key}")
  buffers = counts.get("buffers")
  if not isinstance(buffers, dict) or not buffers:
    raise ValueError("missing buffers")
  persistent = {
    buf
    for m in model.modules()
    for name, buf in m.named_buffers(recurse=False, remove_duplicate=False)
    if name not in m._non_persistent_buffers_set
  }
  for prefix, objects in (
    ("persistent", persistent),
    ("non_persistent", set(model.buffers()) - persistent),
  ):
    require(buffers, f"{prefix}_elements", sum(b.numel() for b in objects))
    require(buffers, f"{prefix}_bytes", sum(b.nbytes for b in objects))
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


def expert_activity(
  model, graph: GraphIR, choices: dict[int, list[list[int]]] | None = None
) -> dict:
  """Reconcile DeepSeek and Qwen MLPs after the full inventory and layer structure checks."""
  blocks = model.model.layers
  schedule = {
    i: group.archetype.rsplit("|", 1)[-1]
    for group in graph.layer_folding.mappings
    for i in group.original_layer_indices
  }
  banks = {i for i, layer in enumerate(blocks) if hasattr(layer.mlp, "experts")}
  if choices is not None and (choices.keys() != banks or any(type(i) is not int for i in choices)):
    raise ValueError("expected selections for exactly the routed layers")
  tokens = graph.trace.batch_size * graph.trace.seq_len
  rows = []
  seen = set()
  active = visited_params = 0
  for i, layer in enumerate(blocks):
    routed = i in banks
    if schedule.get(i) != ("moe" if routed else "dense"):
      raise ValueError(f"wrong expert schedule at layer {i}")
    mlp = layer.mlp
    params = set(mlp.parameters())
    if seen & params:
      raise ValueError(f"unsupported cross-layer MLP alias at layer {i}")
    seen.update(params)
    total = sum(p.numel() for p in params)
    n = k = router = shared = bank = 0
    visited = None
    if routed:
      n, k = mlp.gate.weight.shape[0], mlp.gate.top_k
      router = sum(p.numel() for p in mlp.gate.parameters())
      shared = sum(
        p.numel()
        for name, branch in mlp.named_children()
        if name in ("shared_expert", "shared_expert_gate", "shared_experts")
        for p in branch.parameters()
      )
      # Only the first axis of each packed projection selects experts.
      per_expert = sum(p[0].numel() for p in mlp.experts.parameters())
      bank = n * per_expert
      if total != bank + shared + router or not 0 < k <= n:
        raise ValueError(f"inconsistent expert counts at layer {i}")
      active += k * per_expert
      if choices is not None:
        selected = choices[i]
        if len(selected) != tokens or any(
          len(ids) != k
          or any(type(j) is not int or not 0 <= j < n for j in ids)
          or len(set(ids)) != k
          for ids in selected
        ):
          raise ValueError(f"invalid expert selections at layer {i}")
        visited = len({j for ids in selected for j in ids})
        visited_params += visited * per_expert
    rows.append(
      {
        "dense_ffn": 0 if routed else total,
        "router": router,
        "moe_shared": shared,
        "moe_routed": bank,
        "available": n,
        "selected": k,
        "visited": visited,
      }
    )
  stats = graph.summary
  for key in ("dense_ffn", "router", "moe_shared", "moe_routed"):
    if sum(row[key] for row in rows) != getattr(stats.param_breakdown, key, None):
      raise ValueError(f"wrong layer total for {key}")
  # Count tied embeddings once and include every fixed branch even for repeated routes.
  fixed = sum(p.numel() for p in model.parameters() if p not in seen)
  fixed += sum(row["dense_ffn"] + row["router"] + row["moe_shared"] for row in rows)
  incl = fixed + active
  excl = incl - model.get_input_embeddings().weight.numel()
  if stats.full_param_count != fixed + sum(row["moe_routed"] for row in rows):
    raise ValueError("wrong full_param_count")
  if stats.active_param_count_incl_embedding != incl:
    raise ValueError("wrong active_incl_embedding")
  if stats.active_param_count_excl_embedding != excl:
    raise ValueError("wrong active_excl_embedding")
  return {
    "layers": rows,
    "active_incl_embedding": incl,
    "active_excl_embedding": excl,
    "batch_incl_embedding": fixed + visited_params if choices is not None else None,
  }


def layer_semantics(blocks, rows: list[dict]) -> dict:
  """Check only labels supported by the full modules or a tested mask selector."""
  verified = observed = 0
  for i, (block, row) in enumerate(zip(blocks, rows, strict=True)):
    label = row.get("type")
    observed += int(bool(label))
    expected = None
    attn = getattr(block, "self_attn", None)
    if type(block).__name__ == "FalconDecoderLayer":
      attn = block.self_attention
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
    elif attn is not None and kind in (
      "Qwen2Attention",
      "Qwen3Attention",
      "Qwen3MoeAttention",
      "Qwen2MoeAttention",
      "Dots1Attention",
      "SmolLM3Attention",
    ):
      # Qwen2 MoE only creates the window attribute for sliding layers.
      window = getattr(attn, "sliding_window", None)
      if window is not None and (type(window) is not int or window <= 0):
        raise ValueError(f"layer {i}: invalid sliding window")
      expected = "sliding_attention" if window is not None else "full_attention"
      if (
        kind == "Qwen3MoeAttention" or window is not None
      ) and window != attn.config.sliding_window:
        raise ValueError(f"layer {i}: inconsistent stack window")
      if kind != "Qwen3MoeAttention" and attn.config.layer_types[attn.layer_idx] != expected:
        raise ValueError(f"layer {i}: inconsistent mask selector")
      if (
        kind in ("Qwen2Attention", "Qwen3Attention", "Dots1Attention")
        and attn.layer_type != expected
      ):
        raise ValueError(f"layer {i}: inconsistent mask selector")
      if kind == "SmolLM3Attention" and attn.use_rope != attn.config.no_rope_layers[attn.layer_idx]:
        raise ValueError(f"layer {i}: inconsistent rotary selector")
    elif attn is not None and kind == "Olmo3Attention":
      expected = attn.attention_type
    elif attn is not None and kind in (
      "GraniteAttention",
      "GraniteMoeAttention",
      "OlmoAttention",
      "Olmo2Attention",
      "OlmoeAttention",
      "FalconAttention",
      "NemotronAttention",
      "PhiAttention",
    ):
      # The fixed decoder mask is separate from DynamicCache retention.
      if not attn.is_causal:
        raise ValueError(f"layer {i}: expected causal attention")
      expected = "full_attention"
    elif (
      kind
      in (
        "Lfm2Attention",
        "Lfm2MoeAttention",
        "LlamaAttention",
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
    elif attn is not None and kind in ("DeepseekV2Attention", "DeepseekV3Attention"):
      if not attn.is_causal or hasattr(attn, "indexer"):
        raise ValueError(f"layer {i}: inconsistent MLA attention")
      expected = "full_attention"
    elif attn is not None and kind == "DeepseekV32Attention":
      if type(getattr(attn, "indexer", None)).__name__ != "DeepseekV32Indexer":
        raise ValueError(f"layer {i}: missing MLA indexer")
      expected = "indexed_attention"
    if i != row["index"] or (expected is not None and expected != label):
      raise ValueError(f"layer {i}: expected {expected}, observed {label}")
    verified += int(expected is not None)
  return {"observed": observed, "verified": verified, "unknown": len(rows) - verified}


@torch.no_grad()
def check_cache_step(model, graph: GraphIR) -> dict[str, int]:
  """Match each original layer to official prefill and one-step state, including folded owners."""
  summary = graph.summary.kv_cache
  if graph.trace.mode != "decode" or summary is None:
    raise ValueError("missing decode cache")
  recurrent_geometry(model, graph)
  if model.config.model_type in ("mamba", "falcon_mamba"):
    status = check_paths(graph)["selective_state"]
    if status != "match":
      raise ValueError(f"selective_state: {status}")
  batch = graph.trace.batch_size
  owners = {
    i: g.traced_layer_idx for g in graph.layer_folding.mappings for i in g.original_layer_indices
  }
  names = (
    ("kv_latent", "k_rope") if getattr(model.config, "kv_lora_rank", None) else ("key", "value")
  )
  per_layer = [0] * len(owners)
  fixed = growing = 0

  def compare(output, prefix, specs):
    nonlocal fixed, growing
    expected = set()
    actual = {x.name: x for x in specs if x.name.startswith(prefix)}
    state = getattr(output, "state", None)
    layers = output.cache.layers if state is None else [None] * state[0].shape[-1]
    if len(layers) != len(owners):
      raise ValueError("wrong cache layer count")
    for i, layer in enumerate(layers):
      slots = {}
      if state is not None:
        slots = {f"recurrent_{owners[i]}_{j}": x[:, :, i] for j, x in enumerate(state)}
      else:
        if getattr(layer, "keys", None) is not None:
          for name, t in zip(names, (layer.keys, layer.values), strict=True):
            slots[f"{name}_{owners[i]}"] = t
            if prefix == "past_":
              size = t.shape[1] * t.shape[3]
              per_layer[i] += size
              growing += size * t.element_size()
        if model.config.model_type == "deepseek_v32":
          indexer = layer.compressed_states["indexer"]
          slots[f"indexer_{owners[i]}"] = indexer
          if prefix == "past_":
            per_layer[i] += indexer.shape[-1]
            growing += indexer.shape[-1] * indexer.element_size()
        for kind in ("conv", "recurrent"):
          for index, t in getattr(layer, f"{kind}_states", {}).items():
            if t is not None:
              if index != 0:
                raise ValueError(f"unsupported {kind} state index {index}")
              slots[f"{kind}_{owners[i]}"] = t
      for slot, t in slots.items():
        name = prefix + slot
        expected.add(name)
        x = actual.get(name)
        if x is None or x.shape != list(t.shape) or x.dtype != str(t.dtype).split(".")[-1]:
          raise ValueError(f"wrong {name} for layer {i}")
        if prefix == "past_" and slot.startswith(("conv_", "recurrent_")):
          fixed += t.nbytes // batch
    if expected != set(actual) or len(actual) != sum(x.name.startswith(prefix) for x in specs):
      raise ValueError(f"unexpected or duplicate {prefix} state")

  with torch.device("meta"):
    # Casting also replaces floating buffers. Keep the reference inventory reusable.
    model = deepcopy(model).eval().to(dtype=getattr(torch, graph.model.dtype))
    ids = torch.ones((batch, graph.trace.cache_len), dtype=torch.long)
    initial = model(input_ids=ids, use_cache=True)
    compare(initial, "past_", graph.inputs)
    kwargs = {"state": initial.state} if hasattr(initial, "state") else {"cache": initial.cache}
    step = model(input_ids=ids[:, :1], use_cache=True, **kwargs)
    if graph.trace.seq_len != 1 or list(step.logits.shape[:2]) != [batch, 1]:
      raise ValueError("expected a single decode step")
    for name, specs, reference in (
      ("input_ids", graph.inputs, ids[:, :1]),
      ("logits", graph.outputs, step.logits),
    ):
      if (
        sum(t.name == name for t in specs) != 1
        or specs[0].name != name
        or specs[0].shape != list(reference.shape)
        or specs[0].dtype != str(reference.dtype).split(".")[-1]
      ):
        raise ValueError(f"wrong decode {name}")
    compare(step, "present_", graph.outputs)
  if fixed != summary.fixed_state_bytes:
    raise ValueError("wrong fixed_state_bytes")
  kind = (
    "hybrid"
    if fixed and growing
    else "linear_state"
    if fixed
    else ("mla_compressed" if names[0] == "kv_latent" else "standard_kv")
  )
  if summary.cache_kind != kind:
    raise ValueError("wrong cache kind")
  if (
    per_layer != summary.per_layer_elems_per_token
    or sum(per_layer) != summary.total_elems_per_token
    or growing != summary.total_bytes_per_token
  ):
    raise ValueError("wrong cache slope")
  return {"layers": len(owners), "fixed_state_bytes": fixed, "total_bytes_per_token": growing}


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
  from evidence_conformance import check_cache_ports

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
      doc = json.loads(data)
      (item,) = doc["components"]
      check_inventory(model, item, traces)
      row["stage"] = "layer_structure"
      bind_layer_rows(doc, traces)
      first, second = (layer_structure(model, graph) for graph in traces)
      if first != second:
        raise ValueError("prefill and decode layer structure differs")
      blocks = model.get_submodule(first["stack"])
      row["layer_structure"] = {**first, **layer_semantics(blocks, item["layers"])}
      row["stage"] = "attention_geometry"
      prefill, decode = (attention_geometry(model, graph) for graph in traces)
      if prefill != decode:
        raise ValueError("inconsistent prefill and decode attention geometry")
      row["attention_geometry"] = prefill
      if pin["family"] in ("deepseek_v2", "deepseek_v3", "qwen2_moe", "qwen3_moe"):
        row["stage"] = "router_policy"
        required = ["expert_routing"]
        if pin["family"] != "qwen3_moe":
          required.append("shared_expert_aggregation")
        for graph in traces:
          paths = check_paths(graph, router_config=model.config)
          for key in required:
            if paths[key] != "match":
              raise ValueError(f"{graph.trace.mode} {key}: {paths[key]}")
        row["router_policy"] = required
        row["stage"] = "expert_activity"
        prefill_work, decode_work = (expert_activity(model, graph) for graph in traces)
        if prefill_work != decode_work:
          raise ValueError("inconsistent prefill and decode expert activity")
        row["expert_activity"] = prefill_work
      row["stage"] = "cache_step"
      if traces[1].trace.cache_len != 13:
        raise ValueError("wrong cache offset")
      row["cache_step"] = check_cache_step(model, traces[1])
      row["stage"] = "cache_replay"
      row["cache_rejections"] = check_cache_ports(binary, raw, doc)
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
