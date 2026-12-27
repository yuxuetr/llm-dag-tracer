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
from operator_gaps import audit, capture
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from llm_dag_tracer import GraphIR, trace_model
from llm_dag_tracer.semantics import DENSE_DECODER_FAMILIES, _Paths, check_paths
from llm_dag_tracer.verify import (
  attention_geometry,
  bind_layer_rows,
  dense_decoder_paths,
  evaluate,
  framework_layer_type,
  layer_structure,
  normalization_paths,
  output_projection,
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
    elif kind == "NemotronHMoE":
      groups["dense_ffn"].update(module.fc1_latent_proj.parameters())
      groups["dense_ffn"].update(module.fc2_latent_proj.parameters())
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
    ungated = type(block).__name__ == "NemotronHMoE"
    up = "up_proj" if ungated else "gate_up_proj"
    if router is None or type(top) is not int or set(weights) != {up, "down_proj"}:
      raise ValueError(f"unsupported expert layout at {name}")
    n, h, width = weights["down_proj"].shape
    if (
      not 0 < top <= n
      or router.weight.shape != (n, embedding.shape[1] if ungated else h)
      or weights[up].shape != (n, width if ungated else 2 * width, h)
    ):
      raise ValueError(f"inconsistent expert layout at {name}")
    arch = item["architecture"]
    require(arch, "num_experts", n)
    require(arch, "num_experts_per_tok", top)
    require(arch, "moe_intermediate_size", width)
    # Only concatenated banks carry a count. A single shared MLP can have any width.
    if ungated:
      count, size = 1, block.shared_experts.down_proj.in_features
    elif hasattr(block, "shared_experts"):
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
  model,
  graph: GraphIR,
  choices: dict[int, list[list[int]]] | None = None,
  *,
  products: dict | None = None,
) -> dict:
  """Reconcile packed MLPs after the full inventory and layer structure checks."""
  blocks = model.model.layers
  schedule = {
    i: group.archetype.rsplit("|", 1)[-1]
    for group in graph.layer_folding.mappings
    for i in group.original_layer_indices
  }
  granite = model.config.model_type in ("granitemoe", "granitemoehybrid")
  branch = "block_sparse_moe" if granite else "mlp"
  if model.config.model_type == "lfm2_moe":
    branch = "feed_forward"
  banks = {i for i, layer in enumerate(blocks) if hasattr(getattr(layer, branch), "experts")}
  routed_label = "sparse" if model.config.model_type == "deepseek_v32" else "moe"
  if choices is not None and (choices.keys() != banks or any(type(i) is not int for i in choices)):
    raise ValueError("expected selections for exactly the routed layers")
  tokens = graph.trace.batch_size * graph.trace.seq_len
  rows = []
  seen = set()
  active = visited_params = 0
  min_visits = max_visits = max_params = 0
  for i, layer in enumerate(blocks):
    routed = i in banks
    if schedule.get(i) != (routed_label if routed else "dense"):
      raise ValueError(f"wrong expert schedule at layer {i}")
    mlp = getattr(layer, branch)
    params = set(mlp.parameters())
    external = (
      set(layer.shared_mlp.parameters()) if granite and hasattr(layer, "shared_mlp") else set()
    )
    params.update(external)
    if seen & params:
      raise ValueError(f"unsupported cross-layer MLP alias at layer {i}")
    seen.update(params)
    total = sum(p.numel() for p in params)
    n = k = router = shared = bank = 0
    visited = None
    if routed:
      gate = mlp.router if granite else mlp.gate
      n, k = gate.weight.shape[0], gate.top_k
      if (
        type(k) is not int
        or not 0 < k <= n
        or k != graph.model.num_experts_per_tok
        or n != graph.model.num_experts
      ):
        raise ValueError(f"wrong expert selection width at layer {i}")
      router = sum(p.numel() for p in gate.parameters())
      shared = sum(p.numel() for p in external) + sum(
        p.numel()
        for name, branch in mlp.named_children()
        if name in ("shared_expert", "shared_expert_gate", "shared_experts")
        for p in branch.parameters()
      )
      # Opposite changes to the packed axes can preserve the bank total.
      matrices = list(mlp.experts.parameters())
      if not matrices or any(p.ndim != 3 or p.shape[0] != n for p in matrices):
        raise ValueError(f"wrong packed expert axis at layer {i}")
      bank = sum(p.numel() for p in matrices)
      per_expert = bank // n
      if total != bank + shared + router:
        raise ValueError(f"inconsistent expert counts at layer {i}")
      active += k * per_expert
      # Selection is without replacement per token. IDs from different banks never overlap.
      min_visits += k
      max_visits += min(n, tokens * k)
      max_params += min(n, tokens * k) * per_expert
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
  batch = {
    "expanded_assignments": tokens * min_visits,
    "expanded_flops": 2 * tokens * active,
    "distinct_experts": None,
    "distinct_expert_bounds": [min_visits, max_visits],
    "routed_parameter_bounds": [active, max_params],
  }
  if products is not None and products != batch:
    raise ValueError(f"{graph.trace.mode} expert products disagree with full banks")
  if choices is not None:
    batch["distinct_experts"] = sum(row["visited"] for row in rows if row["visited"] is not None)
  batch["bounds_incl_embedding"] = [incl, fixed + max_params]
  batch["bounds_excl_embedding"] = [excl, excl - active + max_params]
  return {
    "layers": rows,
    "batch": batch,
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
    expected = framework_layer_type(block, i)
    if i != row["index"] or (expected is not None and expected != label):
      raise ValueError(f"layer {i}: expected {expected}, observed {label}")
    verified += int(expected is not None)
  return {"observed": observed, "verified": verified, "unknown": len(rows) - verified}


@torch.no_grad()
def check_mtp_steps(model, ids, budget: int) -> dict:
  """Replay a local CPU MTP control against greedy decoding without a draft model."""
  from contextlib import ExitStack
  from unittest.mock import patch

  from safetensors.torch import load_file

  path = Path(model.config.name_or_path) / "model.safetensors"
  if not path.is_file() or ids.size(0) != 1 or model.config.eos_token_id is not None:
    raise ValueError("MTP requires a local, single-row, fixed-length control")
  stored = load_file(path)
  depth = model.config.num_mtp_layers
  reference = model.generate(ids, use_mtp=False, do_sample=False, max_new_tokens=budget)
  make = model._get_candidate_generator
  report: dict = {"executed": [], "submitted": [], "accepted": [], "retained": []}
  prefix = ids
  proposed = ids[:, :0]
  head_outputs = []
  layers = []
  target = None
  retained_hidden = []

  def layer(module, args, out):
    layers.append(module)

  def draft(mtp, args, kw, out):
    nonlocal proposed
    proposed, scores, _ = out
    n = kw["input_ids"].size(1)
    hidden = torch.cat(retained_hidden, dim=1)
    if hidden.size(1) != prefix.size(1) - 1 or not torch.equal(
      kw["last_hidden_states"], hidden[:, -n:]
    ):
      raise ValueError("MTP hidden history")
    if (
      layers != list(mtp.layers)
      or len(head_outputs) != depth
      or not torch.equal(torch.cat(head_outputs, dim=1), scores)
      or not torch.equal(scores.argmax(-1), proposed)
      or not torch.equal(kw["input_ids"], prefix[:, -n:])
      or kw["position_ids"].tolist() != [list(range(prefix.size(1) - n, prefix.size(1)))]
      or kw["mtp_cache"].get_seq_length() != prefix.size(1) - 1
    ):
      raise ValueError("MTP proposal, layer order or draft history")

  def before_target(_, args, kw):
    # Prefill consumes the prompt. Each later call replays the last target token.
    start = prefix.size(1) - 1 if report["accepted"] else 0
    if kw["cache"].get_seq_length() != start:
      raise ValueError("MTP cache before target")
    n = kw["input_ids"].size(1) - prefix.size(1) + start
    remaining = reference.size(1) - prefix.size(1)
    expected = torch.cat((prefix[:, start:], proposed[:, :n]), dim=1)
    if (
      n not in (proposed.size(1), min(proposed.size(1), remaining - 1))
      or not torch.equal(kw["input_ids"], expected)
      or kw["position_ids"].tolist() != [list(range(start, prefix.size(1) + n))]
      or (start and remaining > 1 and not layers)
    ):
      raise ValueError("MTP target input or positions")
    report["executed"].append(len(layers))
    report["submitted"].append(n)

  def after_target(_, args, out):
    nonlocal target
    target = out

  def observe(*args, **kw):
    generator = make(*args, **kw)
    mtp = generator.mtp_model
    if mtp.shared_head is not model.lm_head or mtp.embed_tokens is not model.get_input_embeddings():
      raise ValueError("MTP head or embedding is not shared")
    state = {f"mtp.layers.{k}": v for k, v in mtp.layers.state_dict().items()}
    if (
      len(mtp.layers) != depth
      or state.keys() != stored.keys()
      or any(not torch.equal(v, stored[k]) or v.dtype != stored[k].dtype for k, v in state.items())
    ):
      raise ValueError("MTP missing or altered predictor tensors")
    report["stored"] = {
      "layers": depth,
      "tensors": len(state),
      "elements": sum(v.numel() for v in state.values()),
    }
    report["shared_heads"] = 1
    for block in mtp.layers:
      hooks.enter_context(block.register_forward_hook(layer))
    hooks.enter_context(mtp.register_forward_hook(draft, with_kwargs=True))
    hooks.enter_context(
      model.lm_head.register_forward_hook(lambda _, a, out: head_outputs.append(out))
    )
    update = generator.update_candidate_strategy

    def validated(new_ids, scores, matches):
      nonlocal prefix, proposed
      n = report["submitted"][-1]
      if target is None or scores.size(1) != n + 1 or not torch.equal(scores, target.logits):
        raise ValueError("MTP target scores")
      # Stop at the first mismatch. Reserve one output for the target, even at the cap.
      accepted = 0
      for token, best in zip(
        proposed[0, :n].tolist(), scores[0, :n].argmax(-1).tolist(), strict=True
      ):
        if token != best or prefix.size(1) + accepted + 1 == reference.size(1):
          break
        accepted += 1
      end = prefix.size(1) + accepted + 1
      if matches != accepted or not torch.equal(new_ids, reference[:, :end]):
        raise ValueError("MTP accepted prefix")
      if target.cache.get_seq_length() != end - 1:
        raise ValueError("MTP cache after rejection")
      start = prefix.size(1) - 1 if report["accepted"] else 0
      retained_hidden.append(target.hidden_states[-1][:, : end - 1 - start].clone())
      report["accepted"].append(accepted)
      report["retained"].append(target.cache.get_seq_length())
      prefix = new_ids
      proposed = ids[:, :0]
      layers.clear()
      head_outputs.clear()
      return update(new_ids, scores, matches)

    generator.update_candidate_strategy = validated
    return generator

  with ExitStack() as hooks:
    hooks.enter_context(patch.object(model, "_get_candidate_generator", observe))
    hooks.enter_context(model.register_forward_pre_hook(before_target, with_kwargs=True))
    hooks.enter_context(model.register_forward_hook(after_target))
    result = model.generate(ids, use_mtp=True, do_sample=False, max_new_tokens=budget)
  if not torch.equal(reference, result) or not torch.equal(prefix, result):
    raise ValueError("MTP target sequence")
  report["tokens"] = result[0, ids.size(1) :].tolist()
  return report


@torch.no_grad()
def check_cache_step(model, graph: GraphIR) -> dict[str, int]:
  """Match each original layer to official prefill and one-step state, including folded owners."""
  summary = graph.summary.kv_cache
  if graph.trace.mode != "decode" or summary is None:
    raise ValueError("missing decode cache")
  recurrent_geometry(model, graph)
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
        if model.config.model_type == "deepseek_v32" or (
          model.config.model_type == "qwen4_moe_text"
          and model.config.layer_types[i] == "indexed_attention"
        ):
          indexer = layer.compressed_states["indexer"]
          slots[f"indexer_{owners[i]}"] = indexer
          group = 1
          if model.config.model_type == "qwen4_moe_text":
            tail = layer.compression_tails["indexer"]
            slots[f"compression_tail_{owners[i]}"] = tail
            group = model.config.indexer_compress_ratio
            if prefix == "past_":
              fixed += tail.nbytes // batch
          if prefix == "past_":
            per_layer[i] += indexer.shape[-1] // group
            growing += indexer.shape[-1] * indexer.element_size() // group
        for kind in ("conv", "recurrent"):
          for index, t in getattr(layer, f"{kind}_states", {}).items():
            if t is not None:
              ple = model.config.model_type == "qwen4_moe_text" and i + 1 in (
                model.config.ple_layer_ids or []
              )
              numbered = ple and kind == "conv"
              if index != 0 and not (numbered and index in (1, 2)):
                raise ValueError(f"unsupported {kind} state index {index}")
              suffix = f"_{index}" if numbered else ""
              slots[f"{kind}_{owners[i]}{suffix}"] = t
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


def _failure(error: Exception) -> str:
  message = " ".join(str(error).split())[:240]
  return f"{type(error).__name__} {message}"


def _direct_modes(directory: Path) -> dict:
  """Diagnose both modes on the checked snapshot without promoting a partial trace."""
  results = {}
  for mode in ("prefill", "decode"):
    try:
      trace_model(directory, mode=mode, seq_len=8, cache_len=13, enrich=False)
    except Exception as error:  # noqa: BLE001
      results[mode] = {"error": _failure(error)}
    else:
      results[mode] = {"traced": True}
  return results


def activation_ports(graph: GraphIR) -> int:
  """Require one matching edge per activation input, including returned tensors."""
  paths = _Paths(graph)
  count = sum(t.role == "activation" for n in graph.nodes for t in n.inputs)
  if (
    len(paths.nodes) != len(graph.nodes)
    or paths.broken
    or not count
    or not count == len(paths.links) == len(graph.edges)
    or any(source.id == dest for (dest, _), source in paths.links.items())
  ):
    raise ValueError(f"inconsistent activation ports in {graph.trace.mode}")
  return count


def verification_depth(rows: list[dict]) -> dict:
  """Measure actual checks, keeping failed pins and unmeasured work in their denominators."""
  if len({row["repo"] for row in rows}) != len(rows):
    raise ValueError("duplicate repository in verification results")
  families: dict[str, list[dict]] = {}
  for row in rows:
    family = row.get("family")
    if not isinstance(family, str) or not family.strip():
      raise ValueError(f"missing family for {row['repo']}")
    families.setdefault(family, []).append(row)
  return {
    **_depth_counts(rows),
    "by_family": {family: _depth_counts(group) for family, group in families.items()},
  }


def _depth_counts(rows: list[dict]) -> dict:
  excluded = []
  labels = Counter(total=0, verified=0, unknown=0)
  operators = {mode: Counter(total=0) for mode in ("prefill", "decode")}
  ports = Counter(prefill=0, decode=0)
  elements = cache_layers = 0
  stages = {
    "official_config": ("official_config", "config_loaded"),
    "full_inventory": ("full_inventory", "parameter_count"),
    "paired_structure": ("layer_structure", "layer_structure"),
    "operator_census": ("operator_census", "operator_nodes"),
    "activation_ports": ("activation_ports", "activation_ports"),
    "meta_cache_step": ("cache_step", "cache_step"),
  }
  observed = Counter(dict.fromkeys(stages, 0))
  rejected = Counter()
  for row in rows:
    repo = row["repo"]
    if row.get("skip") and row["status"] == "skipped":
      excluded.append(repo)
      continue
    for key, (stage, evidence) in stages.items():
      present = evidence in row
      failed = row["status"] == "failed" and row.get("stage") == stage
      if (present and failed) or (not present and row["status"] == "passed"):
        raise ValueError(f"inconsistent {stage} evidence for {repo}")
      observed[key] += int(present)
      rejected[key] += int(failed)
    if "config_loaded" in row and row["config_loaded"] is not True:
      raise ValueError(f"invalid config observation for {repo}")
    if "parameter_count" in row:
      value = row["parameter_count"]
      if type(value) is not int or value < 1:
        raise ValueError(f"invalid parameter inventory for {repo}")
      elements += value
    if "layer_structure" in row:
      layers = row["layer_structure"]
      unique = layers.get("parameters", {}).get("unique")
      if type(unique) is not int or unique != row.get("parameter_count"):
        raise ValueError(f"inconsistent parameter inventory for {repo}")
      if (
        any(
          type(layers.get(k)) is not int or layers[k] < 0 for k in ("layers", "verified", "unknown")
        )
        or not layers["layers"]
        or layers["verified"] + layers["unknown"] != layers["layers"]
      ):
        raise ValueError(f"inconsistent layer labels for {repo}")
      labels.update(total=layers["layers"], verified=layers["verified"], unknown=layers["unknown"])
    if "operator_nodes" in row:
      work = row["operator_nodes"]
      if work.keys() != operators.keys():
        raise ValueError(f"incomplete arithmetic modes for {repo}")
      for mode, counts in work.items():
        if (
          not counts
          or "total" in counts
          or any(type(n) is not int or n <= 0 for n in counts.values())
        ):
          raise ValueError(f"invalid {mode} arithmetic counts for {repo}")
        operators[mode].update(counts)
        operators[mode]["total"] += sum(counts.values())
    if "activation_ports" in row:
      edges = row["activation_ports"]
      if (
        "operator_nodes" not in row
        or edges.keys() != operators.keys()
        or any(type(n) is not int or n < 1 for n in edges.values())
      ):
        raise ValueError(f"inconsistent activation ports for {repo}")
      ports.update(edges)
    if "cache_step" in row:
      count = row["cache_step"].get("layers")
      if type(count) is not int or count != row.get("layer_structure", {}).get("layers"):
        raise ValueError(f"inconsistent cache execution for {repo}")
      cache_layers += count
  eligible = len(rows) - len(excluded)
  # This batch never loads learned values or compares numerical logits.
  observed["numerical_inference"] = 0
  return {
    "planned": len(rows),
    "eligible": eligible,
    "excluded": sorted(excluded),
    "pins": {
      key: {"observed": n, "rejected": rejected[key], "unknown": eligible - n - rejected[key]}
      for key, n in observed.items()
    },
    "layer_labels": labels,
    "parameter_elements": elements,
    "cache_layers": cache_layers,
    "activation_ports": ports,
    "formula_nodes": {
      mode: {"checked": counts["counted"] + counts["sdpa"], "total": counts["total"]}
      for mode, counts in operators.items()
    },
    "traced_operators": operators,
  }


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
        row["direct"] = _direct_modes(directory)
        continue
      # Isolate upstream rejection of the exact snapshot before running the tracer.
      row["stage"] = "official_config"
      cfg = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
      row["config_loaded"] = True
      row["stage"] = "replay"
      data, traces = replay(pin, raw, binary)
      row["stage"] = "full_inventory"
      with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
        model.tie_weights()
      doc = json.loads(data)
      (item,) = doc["components"]
      check_inventory(model, item, traces)
      row["parameter_count"] = item["parameters"]["unique"]
      row["stage"] = "layer_structure"
      bind_layer_rows(doc, traces)
      first, second = (layer_structure(model, graph) for graph in traces)
      if first != second:
        raise ValueError("prefill and decode layer structure differs")
      blocks = model.get_submodule(first["stack"])
      row["layer_structure"] = {**first, **layer_semantics(blocks, item["layers"])}
      row["stage"] = "operator_census"
      census = {graph.trace.mode: audit([(name, graph)]) for graph in traces}
      row["operator_nodes"] = {mode: counts["nodes"] for mode, counts in census.items()}
      row["stage"] = "activation_ports"
      row["activation_ports"] = {graph.trace.mode: activation_ports(graph) for graph in traces}
      row["stage"] = "attention_geometry"
      prefill, decode = (attention_geometry(model, graph) for graph in traces)
      if prefill != decode:
        raise ValueError("inconsistent prefill and decode attention geometry")
      row["attention_geometry"] = prefill
      if pin["family"] in DENSE_DECODER_FAMILIES:
        row["stage"] = "dense_paths"
        row["dense_paths"] = dense_decoder_paths(model, traces)
      else:
        row["stage"] = "normalization"
        first, second = (normalization_paths(model, graph) for graph in traces)
        if first != second:
          raise ValueError("inconsistent prefill and decode normalization")
        if first is None:
          raise ValueError("unsupported normalization layout")
        row["normalization"] = first
      row["stage"] = "output_projection"
      tied, second_tied = (output_projection(model, graph) for graph in traces)
      if tied != second_tied:
        raise ValueError("inconsistent output projection sharing")
      row["output_tied"] = tied
      # The full inventory already bound these counts to the official objects.
      breakdown = item["parameters"]["breakdown"]
      if breakdown["moe_routed"]:
        row["stage"] = "router_policy"
        required = ["expert_routing"]
        if breakdown["moe_shared"]:
          required.append("shared_expert_aggregation")
        for graph in traces:
          paths = check_paths(graph, router_config=model.config)
          for key in required:
            if paths[key] != "match":
              raise ValueError(f"{graph.trace.mode} {key}: {paths[key]}")
        row["router_policy"] = required
        row["stage"] = "expert_activity"
        batches = {}
        per_token = None
        for graph in traces:
          mode = graph.trace.mode
          products = census[mode]["recorded_expert_bmm"]
          path = f"{name}/text/{mode}"
          if products.keys() != {path} or not products[path]:
            raise ValueError(f"{mode} missing expert products")
          work = expert_activity(model, graph, products=products[path])
          batches[mode] = work.pop("batch")
          if per_token is not None and per_token != work:
            raise ValueError("inconsistent prefill and decode expert activity")
          per_token = work
        row["expert_activity"] = per_token
        row["expert_batch"] = batches
      row["stage"] = "cache_step"
      recurrent_geometry(model, traces[0])
      if traces[1].trace.cache_len != 13:
        raise ValueError("wrong cache offset")
      row["cache_step"] = check_cache_step(model, traces[1])
      row["stage"] = "cache_replay"
      row["cache_rejections"] = check_cache_ports(binary, raw, doc)
      row["stage"] = "report"
      (reports / f"{name}.json").write_bytes(data)
      row["status"] = "passed"
    except Exception as error:  # noqa: BLE001
      # Keep each independent failure in the denominator and fail the batch at the end.
      row["error"] = _failure(error)
      if row["stage"] in ("official_config", "replay"):
        row["direct"] = _direct_modes(directory)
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
      {
        "total": len(rows),
        "counts": counts,
        "by_family": by_family,
        "rows": rows,
        "verification_depth": verification_depth(rows),
      },
      sort_keys=True,
    )
  )
  raise SystemExit(int(counts["passed"] != len(rows)))
