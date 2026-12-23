"""Offline replays of the MHA variants in DeepSeek-OCR and Unlimited-SVG."""

import hashlib
import json

import torch
from torch import nn
from transformers import DeepseekV2Config, DynamicCache, LlamaConfig, LlamaModel
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe

from llm_dag_tracer.schema import GraphIR, LayerFoldingInfo, ModelMetadata, read_json_unique
from llm_dag_tracer.tracer import trace_nn_module

# The root is passed to the release constructor. language_config is a second
# declaration, never a fallback for a missing argument.
_RELEASES = {
  "deepseek-ai/DeepSeek-OCR": (
    "9f30c71f441d010e5429c532364a86705536c53a",
    "ac358c28898de6a71e84e0cb959fcc97fcb9c674edae13cd24286c17b90032d8",
    8192,
  ),
  "baidu/Unlimited-SVG": (
    "b639846504cd82058351bd2db65da17c4a848b6c",
    "3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f",
    32768,
  ),
}
_DECLARED = {
  "use_mla": False,
  "kv_lora_rank": None,
  "q_lora_rank": None,
  "qk_nope_head_dim": 0,
  "qk_rope_head_dim": 0,
  "v_head_dim": 0,
  "num_attention_heads": 10,
  "num_key_value_heads": 10,
  "hidden_size": 1280,
  "intermediate_size": 6848,
  "num_hidden_layers": 12,
  "first_k_dense_replace": 1,
  "n_routed_experts": 64,
  "n_shared_experts": 2,
  "moe_intermediate_size": 896,
  "num_experts_per_tok": 6,
  "topk_method": "greedy",
  "n_group": 1,
  "topk_group": 1,
  "vocab_size": 129280,
  "torch_dtype": "bfloat16",
  "lm_head": True,
  "rm_head": False,
  "bos_token_id": 0,
  "eos_token_id": 1,
}
# configuration_deepseek_v2.py in both pins, including the spelling of the
# actual routing method override above (the unused default is "gready").
_DEFAULTS = {
  "moe_layer_freq": 1,
  "norm_topk_prob": False,
  "routed_scaling_factor": 1.0,
  "scoring_func": "softmax",
  "hidden_act": "silu",
  "tie_word_embeddings": False,
  "attention_bias": False,
  "attention_dropout": 0.0,
  "rope_theta": 10000.0,
  "rope_scaling": None,
  "rms_norm_eps": 1e-6,
  "use_cache": True,
  "ep_size": 1,
}


def compare_release(repo: str, revision: str, raw: bytes | None) -> dict:
  """Check both copies even on edited bytes. Only exact pins authorize replay."""
  if repo not in _RELEASES:
    raise ValueError(f"unreviewed release {repo}")
  commit, digest, limit = _RELEASES[repo]
  root = read_json_unique(raw) if raw is not None else {}
  if not isinstance(root, dict) or not isinstance(root.get("language_config", {}), dict):
    raise TypeError("expected objects at config.json and /language_config")
  issues = {}

  def check(section, prefix, key, expected):
    path = prefix + "/" + key
    if key not in section:
      issues[path] = {"status": "unknown", "expected": expected}
    elif json.dumps(section[key], sort_keys=True) != json.dumps(expected, sort_keys=True):
      issues[path] = {"status": "conflict", "expected": expected, "observed": section[key]}

  identity = {"revision": revision}
  if raw is not None:
    identity["sha256"] = hashlib.sha256(raw).hexdigest()
  check(identity, "config.json", "revision", commit)
  check(identity, "config.json", "sha256", digest)
  check(root, "", "model_type", "deepseek_vl_v2")
  projector = root.get("projector_config", {})
  if not isinstance(projector, dict):
    raise TypeError("expected an object at /projector_config")
  # Both authors construct this exact linear layer independently of the config.
  check(projector, "/projector_config", "projector_type", "linear")
  check(projector, "/projector_config", "input_dim", 2048)
  check(projector, "/projector_config", "n_embed", 1280)
  language = root.get("language_config", {})
  check(language, "/language_config", "architectures", ["DeepseekV2ForCausalLM"])
  for prefix, section in (("", root), ("/language_config", language)):
    for key, value in {**_DECLARED, "max_position_embeddings": limit}.items():
      check(section, prefix, key, value)
    for key, value in _DEFAULTS.items():
      if key in section:
        check(section, prefix, key, value)
  status = "unknown" if issues else "match"
  if any(i["status"] == "conflict" for i in issues.values()):
    status = "conflict"
  return dict(repo=repo, **identity, status=status, issues=issues, defaults=_DEFAULTS.copy())


class DecoderReplay(nn.Module):
  """Full local eager decoder. Use the installed V2 implementation only for the MoE."""

  def __init__(self, repo: str, revision: str, raw: bytes):
    super().__init__()
    report = compare_release(repo, revision, raw)
    if report["status"] != "match":
      raise ValueError(f"{repo} config.json: {report['issues']}")
    root = json.loads(raw)
    cfg = {**report["defaults"], **root}
    self.config = LlamaConfig(
      **{
        k: cfg[k]
        for k in (
          "vocab_size",
          "hidden_size",
          "intermediate_size",
          "num_hidden_layers",
          "num_attention_heads",
          "num_key_value_heads",
          "hidden_act",
          "rms_norm_eps",
          "max_position_embeddings",
          "tie_word_embeddings",
          "attention_bias",
          "attention_dropout",
          "use_cache",
          "bos_token_id",
          "eos_token_id",
        )
      },
      rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_theta"]},
    )
    self.config._attn_implementation = "eager"
    moe = DeepseekV2Config(
      **{
        k: cfg[k]
        for k in (
          "hidden_size",
          "num_attention_heads",
          "n_routed_experts",
          "n_shared_experts",
          "num_experts_per_tok",
          "moe_intermediate_size",
          "topk_method",
          "n_group",
          "topk_group",
          "routed_scaling_factor",
          "norm_topk_prob",
          "hidden_act",
        )
      }
    )
    moe._experts_implementation = "batched_mm"
    with torch.device("meta"):
      self.model = LlamaModel(self.config)
      for i, layer in enumerate(self.model.layers):
        if i >= cfg["first_k_dense_replace"] and i % cfg["moe_layer_freq"] == 0:
          layer.mlp = DeepseekV2Moe(moe)
      self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
    # Keep rotary frequencies in FP32.
    self.model.embed_tokens.bfloat16()
    self.model.layers.bfloat16()
    self.model.norm.bfloat16()
    self.lm_head.bfloat16()
    self.eval()
    normalized = json.dumps(root, sort_keys=True, separators=(",", ":")).encode()
    self.metadata = ModelMetadata(
      model_id=repo,
      model_type=root["model_type"],
      architectures=root["architectures"],
      resolved_class=type(self).__name__,
      component="text",
      source_revision=revision,
      config_sha256=hashlib.sha256(normalized).hexdigest(),
      config_sources={
        "config_sha256": "declared",
        "raw_config_sha256": report["sha256"],
        "head_dim": "derived",
      },
      head_dim=self.config.head_dim,
      num_experts=cfg["n_routed_experts"],
      **{
        k: cfg[k]
        for k in (
          "num_hidden_layers",
          "num_attention_heads",
          "num_key_value_heads",
          "hidden_size",
          "vocab_size",
          "intermediate_size",
          "num_experts_per_tok",
          "max_position_embeddings",
        )
      },
    )

  def forward(self, ids: torch.Tensor, *past: torch.Tensor):
    return self.decode(self.model.embed_tokens(ids), past)

  def decode(self, x: torch.Tensor, past: tuple[torch.Tensor, ...]):
    offset = past[0].size(2) if past else 0
    if offset + x.size(1) > self.config.max_position_embeddings:
      raise ValueError("exceeds max_position_embeddings")
    cache = DynamicCache(zip(past[::2], past[1::2]), config=self.config)
    output = self.model(inputs_embeds=x, cache=cache, use_cache=True)
    return (
      self.lm_head(output.last_hidden_state).float(),
      *(state for key, value, _ in cache for state in (key, value)),
    )

  def trace(self) -> GraphIR:
    depth = self.config.num_hidden_layers
    graph = trace_nn_module(
      self,
      (torch.empty(1, 8, dtype=torch.long, device="meta"),),
      model_id=self.metadata.model_id,
      metadata=self.metadata,
      granularity="aten",
      seq_len=8,
      input_names=["input_ids"],
      output_names=["logits"] + [f"present_{i}_{kv}" for i in range(depth) for kv in ("k", "v")],
      folding=LayerFoldingInfo(folded=False, original_num_layers=depth, traced_num_layers=depth),
    )
    if graph.trace.export_strategy == "draft_export":
      raise ValueError("expected a non-draft decoder trace")
    return graph
