"""Independent full-depth parameter observations for official causal models."""

import torch
from transformers import AutoModelForCausalLM
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


def full_model(config: dict):
  """Instantiate only a registered local model from the already bound declaration."""
  cfg = CONFIG_MAPPING[config["model_type"]].from_dict(config)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    model.tie_weights()
  if type(model).__name__ != config["architectures"][0]:
    raise ValueError("official model disagrees with the declared class")
  return model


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
