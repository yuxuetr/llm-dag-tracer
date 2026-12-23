"""Static checks for DeepSeek-V4.1-Flash using the authors' ModelArgs names."""

import hashlib
import json

from llm_dag_tracer.schema import read_json_unique

_REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
_CONFIG = "config.json"
_INFERENCE = "inference/config.json"
_DIGESTS = {
  _CONFIG: "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
  _INFERENCE: "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809",
}

# ModelArgs -> checkpoint key. A fixed inventory keeps omissions visible even
# when the same key disappears from both files. Never inherit sibling values.
_TEXT = {
  name: name
  for name in (
    "vocab_size",
    "head_dim",
    "q_lora_rank",
    "o_lora_rank",
    "o_groups",
    "n_routed_experts",
    "n_shared_experts",
    "swiglu_limit",
    "rope_theta",
    "compress_rope_theta",
    "compress_ratios",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "candidate_topk_blocks",
    "candidate_block_size",
    "hc_mult",
    "hc_sinkhorn_iters",
    "hc_eps",
    "engram_layer_ids",
    "engram_vocab_size",
    "engram_num_embeddings",
    "engram_max_ngram_size",
    "engram_compressed_vocab_size",
    "engram_n_heads",
    "engram_head_dim",
    "dspark_block_size",
    "dspark_noise_token_id",
    "dspark_target_layer_ids",
    "dspark_markov_rank",
    "dspark_n_routed_experts",
  )
}
_TEXT.update(
  {
    "dim": "hidden_size",
    "moe_inter_dim": "moe_intermediate_size",
    "n_layers": "num_hidden_layers",
    "n_heads": "num_attention_heads",
    "rope_head_dim": "qk_rope_head_dim",
    "norm_eps": "rms_norm_eps",
    "window_size": "sliding_window",
    "kv_source_layers": "kv_source_layer_ids",
    "index_source_layers": "index_source_layer_ids",
    "candidate_source_layer": "candidate_source_layer_id",
    "n_activated_experts": "num_experts_per_tok",
    "score_func": "scoring_func",
    "route_scale": "routed_scaling_factor",
    "engram_pad_id": "engram_pad_token_id",
    "n_mtp_layers": "num_nextn_predict_layers",
    "dspark_n_activated_experts": "dspark_num_experts_per_tok",
  }
)
_VISION = {
  "vision_n_layers": "num_hidden_layers",
  "vision_dim": "hidden_size",
  "vision_n_heads": "num_attention_heads",
  "vision_inter_dim": "intermediate_size",
  "vision_patch_size": "patch_size",
  "vision_downsample_ratio": "downsample_ratio",
  "vision_max_n_token": "max_image_tokens",
  "vision_min_pixels": "min_pixels",
  "vision_max_wh_ratio": "max_wh_ratio",
  "vision_rope_theta": "rope_theta",
}
_YARN = {
  "original_seq_len": "original_max_position_embeddings",
  "rope_factor": "factor",
  "beta_fast": "beta_fast",
  "beta_slow": "beta_slow",
}


def _read(path: str, raw: bytes | None, revision: str) -> tuple[dict, dict]:
  data = read_json_unique(raw) if raw is not None else {}
  if not isinstance(data, dict):
    raise TypeError(f"{path}: expected a JSON object")
  digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
  if revision != _REVISION:
    status = "conflict"
  elif digest is None:
    status = "unknown"
  else:
    status = "match" if digest == _DIGESTS[path] else "conflict"
  return data, {
    "revision": revision,
    "sha256": digest,
    "expected_sha256": _DIGESTS[path],
    "status": status,
  }


def compare_configs(
  config: bytes | None,
  inference: bytes | None,
  *,
  config_revision: str,
  inference_revision: str,
) -> dict:
  """Compare two local files with the reviewed release. Pass None for missing bytes.

  Only the overall status includes both identity checks. Individual field
  comparisons remain diagnostic even when one input has been edited.
  """
  root, left = _read(_CONFIG, config, config_revision)
  args, right = _read(_INFERENCE, inference, inference_revision)
  if "model_type" in root and root["model_type"] != "deepseek_v41":
    raise ValueError("config.json#/model_type: expected deepseek_v41")

  fields = {}
  for prefix, mapping in (
    ("", {"image_token_id": "image_token_id"}),
    ("/text_config", _TEXT),
    ("/text_config/rope_scaling", _YARN),
    ("/vision_config", _VISION),
    ("/quantization_config", {"dtype": "quant_method", "expert_dtype": "expert_dtype"}),
  ):
    scope = root
    for part in prefix.split("/")[1:]:
      scope = scope.get(part, {})
      if not isinstance(scope, dict):
        raise TypeError(f"{_CONFIG}#{prefix}: expected a JSON object")
    for arg, key in mapping.items():
      claims = {}
      for alias in (key, arg):
        if alias in scope:
          claims[f"{_CONFIG}#{prefix}/{alias}"] = scope[alias]
      if arg in args:
        claims[f"{_INFERENCE}#/{arg}"] = args[arg]
      # Python equality would accept True for 1, including inside schedules.
      if len({json.dumps(v, sort_keys=True) for v in claims.values()}) > 1:
        status = "conflict"
      elif (
        key not in scope or arg not in args or (args[arg] is None and arg != "vision_max_wh_ratio")
      ):
        status = "unknown"
      else:
        status = "match"
      fields[arg] = {"status": status, "claims": claims}

  states = {left["status"], right["status"], *(row["status"] for row in fields.values())}
  return {
    "repo": _REPO,
    "revision": _REVISION,
    "sources": {_CONFIG: left, _INFERENCE: right},
    "status": "conflict" if "conflict" in states else "unknown" if "unknown" in states else "match",
    "model_dtype": root.get("dtype"),
    "fields": fields,
  }
