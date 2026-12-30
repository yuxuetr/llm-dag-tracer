"""Independent full-depth parameter observations for official causal models."""

from copy import deepcopy

import torch
from transformers import AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


def full_model(config: dict):
  """Instantiate only a registered local model from the already bound declaration."""
  # Some constructors normalize nested rotary settings in place.
  cfg = CONFIG_MAPPING[config["model_type"]].from_dict(deepcopy(config))
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    model.tie_weights()
  if type(model).__name__ != config["architectures"][0]:
    raise ValueError("official model disagrees with the declared class")
  return model


def sparse_ple_params(model) -> int:
  """Count distinct lookup weights at the configured one-based PLE layer IDs."""
  tables = {}
  for module in model.modules():
    table = getattr(module, "ngram_embedding", None)
    if table is None:
      continue
    if not isinstance(table, torch.nn.Embedding) or not table.weight.is_meta:
      raise ValueError("unresolved n-gram table")
    index = module.layer_idx + 1
    if index in tables or any(table.weight is weight for weight in tables.values()):
      raise ValueError("ambiguous PLE table ownership")
    tables[index] = table.weight
  if model.config.model_type == "qwen4_moe_text" and sorted(tables) != sorted(
    model.config.ple_layer_ids or []
  ):
    raise ValueError("inconsistent PLE layer IDs")
  return sum(weight.numel() for weight in tables.values())


def parameter_inventory(model) -> dict:
  names = {}
  for name, parameter in model.named_parameters(remove_duplicate=False):
    names.setdefault(parameter, []).append(name)
  if not names or any(not p.is_meta for p in names):
    raise ValueError("expected full model on meta")
  persistent = {
    buf
    for m in model.modules()
    for name, buf in m.named_buffers(recurse=False, remove_duplicate=False)
    if name not in m._non_persistent_buffers_set
  }
  buffers = {}
  for prefix, objects in (
    ("persistent", persistent),
    ("non_persistent", set(model.buffers()) - persistent),
  ):
    buffers[f"{prefix}_elements"] = sum(b.numel() for b in objects)
    buffers[f"{prefix}_bytes"] = sum(b.nbytes for b in objects)
  return {
    "unique": sum(p.numel() for p in names),
    "tie_word_embeddings": model.get_input_embeddings().weight
    is model.get_output_embeddings().weight,
    "aliases": sorted(sorted(group) for group in names.values() if len(group) > 1),
    "buffers": buffers,
  }


def parameter_ownership(model) -> dict[str, int]:
  """Use full module objects and their roles, independently of folded parameter names."""
  embedding = set(model.get_input_embeddings().parameters())
  groups = {
    "embedding": embedding,
    "output_head": set(model.get_output_embeddings().parameters()) - embedding,
    "moe_routed": set(),
    "router": set(),
    "moe_shared": set(),
    "norm": set(),
    "attention_or_ssm": set(),
    "dense_ffn": set(),
    "other": set(),
  }
  for name, module in model.named_modules():
    kind = type(module).__name__
    if name.endswith(".experts"):
      block = model.get_submodule(name.removesuffix(".experts"))
      router = getattr(block, "router", None) or getattr(block, "gate", None)
      if not isinstance(router, torch.nn.Module):
        raise ValueError(f"unknown expert router at {name}")
      groups["router"].update(router.parameters())
      groups["moe_routed"].update(module.parameters())
    elif name in ("transformer.wpe", "model.decoder.embed_positions"):
      groups["embedding"].update(module.parameters())
    elif kind == "OPTDecoderLayer":
      groups["dense_ffn"].update(module.fc1.parameters())
      groups["dense_ffn"].update(module.fc2.parameters())
    elif kind == "OPTDecoder":
      for projection in (module.project_in, module.project_out):
        if projection is not None:
          groups["other"].update(projection.parameters())
    elif isinstance(module, torch.nn.LayerNorm) or kind.endswith(
      ("RMSNorm", "RMSNormGated", "LayerNorm1P")
    ):
      groups["norm"].update(module.parameters())
    elif kind.endswith(("Attention", "MambaMixer", "ShortConv")) or kind in (
      "BambaMixer",
      "GraniteMoeHybridMambaLayer",
      "NemotronHMamba2Mixer",
      "Qwen3NextGatedDeltaNet",
      "RecurrentGemmaRecurrentBlock",
    ):
      groups["attention_or_ssm"].update(module.parameters())
    elif kind.endswith("MLP") or kind in ("RwkvFeedForward", "RecurrentGemmaMlp"):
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

  return {key: sum(p.numel() for p in objects) for key, objects in groups.items()}


def active_inventory(model, owners: dict[str, int]) -> tuple[dict, dict]:
  """Count per-token parameter slots, independent of batch routing decisions."""
  embedding = model.get_input_embeddings().weight
  geometry = {}
  routed = set()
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
    if (
      router is None
      or type(top) is not int
      or set(weights) != {up, "down_proj"}
      or routed.intersection(weights.values())
    ):
      raise ValueError(f"unsupported expert layout at {name}")
    n, h, width = weights["down_proj"].shape
    if (
      not 0 < top <= n
      or router.weight.shape != (n, embedding.shape[1] if ungated else h)
      or weights[up].shape != (n, width if ungated else 2 * width, h)
    ):
      raise ValueError(f"inconsistent expert layout at {name}")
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
    dimensions = {
      "num_experts": n,
      "num_experts_per_tok": top,
      "moe_intermediate_size": width,
      "num_shared_experts": count,
      "shared_intermediate_size": size,
    }
    if geometry and dimensions != geometry:
      raise ValueError(f"heterogeneous expert layout at {name}")
    geometry = dimensions
    routed.update(weights.values())
    inactive += sum(p[top:].numel() for p in weights.values())

  if sum(p.numel() for p in routed) != owners["moe_routed"]:
    raise ValueError("unresolved routed weights")
  active = sum(owners.values()) - inactive
  return {
    "active_incl_embedding": active,
    "active_excl_embedding": active - owners["embedding"],
  }, geometry
