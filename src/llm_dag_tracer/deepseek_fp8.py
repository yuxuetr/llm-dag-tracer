"""Check the main and appended blocks of DeepSeek's published FP8 layout."""

from __future__ import annotations

from llm_dag_tracer.schema import (
  DEEPSEEK_EXPERT_KEYS,
  normalize_safetensors_dtype,
  tensor_bytes,
  tensor_numel,
)

TASKS = {"deepseek_v3": "DeepseekV3ForCausalLM", "deepseek_v32": "DeepseekV32ForCausalLM"}


def expert_count_key(cfg: dict) -> str:
  keys = DEEPSEEK_EXPERT_KEYS[cfg["model_type"]]
  return next((k for k in keys if k in cfg and (k != "num_experts" or cfg[k] is not None)), keys[0])


def verify_storage(cfg: dict, tensors: dict) -> dict:
  """Check every stored name against raw dimensions independently of a meta model."""
  family = cfg["model_type"]
  indexed = family == "deepseek_v32"
  quant = {
    "quant_method": "fp8",
    "fmt": "e4m3",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
  }
  if indexed:
    quant["scale_fmt"] = "ue8m0"
  if (
    cfg.get("architectures") != [TASKS[family]]
    or cfg.get("quantization_config") != quant
    or any(type(x) is not int for x in cfg["quantization_config"]["weight_block_size"])
    or cfg.get("dtype", cfg.get("torch_dtype")) != "bfloat16"
    or cfg.get("torch_dtype", "bfloat16") != "bfloat16"
    or cfg.get("tie_word_embeddings") is not False
    or cfg.get("attention_bias") is not False
  ):
    raise ValueError("unsupported DeepSeek FP8 storage")

  def dimension(key: str) -> int:
    value = cfg.get(key)
    if type(value) is not int or value <= 0:
      raise ValueError(f"invalid {key} for DeepSeek FP8")
    return value

  depth, dense = dimension("num_hidden_layers"), dimension("first_k_dense_replace")
  h, vocab = dimension("hidden_size"), dimension("vocab_size")
  heads, rank, latent = (
    dimension("num_attention_heads"),
    dimension("q_lora_rank"),
    dimension("kv_lora_rank"),
  )
  rope, plain, value = (
    dimension("qk_rope_head_dim"),
    dimension("qk_nope_head_dim"),
    dimension("v_head_dim"),
  )
  count_key = expert_count_key(cfg)
  experts, width = dimension(count_key), dimension("moe_intermediate_size")
  shared = dimension("n_shared_experts") * width
  if (
    dense >= depth
    or dimension("num_nextn_predict_layers") != 1
    or dimension("moe_layer_freq") != 1
    or dimension("num_experts_per_tok") > experts
    or dimension("num_key_value_heads") != heads
  ):
    raise ValueError("unsupported DeepSeek FP8 layer schedule or routing")

  # Raw inventories can arrive without passing through the config loader.
  if "num_local_experts" in cfg and dimension("num_local_experts") != experts:
    raise ValueError(f"DeepSeek FP8 num_local_experts conflicts with {count_key}")
  if indexed:
    if cfg.get("num_experts") is not None and dimension("num_experts") != experts:
      raise ValueError(f"DeepSeek FP8 num_experts conflicts with {count_key}")
    # V3.2 dispatches by the explicit schedule when present. The supported
    # release layout has a dense prefix and a separately appended predictor.
    schedule = cfg.get("mlp_layer_types")
    if schedule is not None:
      if not isinstance(schedule, list) or len(schedule) != depth:
        raise ValueError(f"invalid DeepSeek FP8 mlp_layer_types for {depth} layers")
      for i, kind in enumerate(schedule):
        if kind != ("dense" if i < dense else "sparse"):
          raise ValueError(f"DeepSeek FP8 mlp_layer_types[{i}] conflicts with the expert layout")

  remaining = set(tensors)
  mtp = {"tensors": 0, "elements": 0, "storage_bytes": 0, "quant_aux_bytes": 0, "buffer_bytes": 0}
  prefix = f"model.layers.{depth}."
  scales = scale_bytes = 0

  def check(key: str, shape: list[int], dtype: str) -> None:
    nonlocal scales, scale_bytes
    entry = tensors.get(key)
    if entry is None:
      raise ValueError(f"missing DeepSeek tensor {key}")
    size = tensor_bytes(shape, dtype)
    if isinstance(entry, list):  # The pinned lock has already matched all byte spans.
      actual, stored = entry
    else:
      actual, stored = entry.shape, entry.dtype
      if entry.nbytes != size:
        raise ValueError(f"wrong byte count for {key}")
    if actual != shape or normalize_safetensors_dtype(stored) != dtype:
      raise ValueError(f"wrong shape or dtype for {key}")
    remaining.remove(key)
    if key.startswith(prefix):
      mtp["tensors"] += 1
      mtp["storage_bytes"] += size
      if key.endswith("_scale_inv"):
        mtp["quant_aux_bytes"] += size
      elif key.endswith("correction_bias"):
        mtp["buffer_bytes"] += size
      else:
        mtp["elements"] += tensor_numel(shape)
    elif key.endswith("_scale_inv"):
      scales += 1
      scale_bytes += size

  def fp8(name: str, rows: int, cols: int) -> None:
    check(name + ".weight", [rows, cols], "float8_e4m3fn")
    check(name + ".weight_scale_inv", [(rows + 127) // 128, (cols + 127) // 128], "float32")

  def ffn(name: str, inner: int) -> None:
    fp8(name + ".gate_proj", inner, h)
    fp8(name + ".up_proj", inner, h)
    fp8(name + ".down_proj", h, inner)

  norm = "float32" if indexed else "bfloat16"
  check("model.embed_tokens.weight", [vocab, h], "bfloat16")
  check("lm_head.weight", [vocab, h], "bfloat16")
  check("model.norm.weight", [h], norm)
  for i in range(depth + 1):
    layer = f"model.layers.{i}."
    check(layer + "input_layernorm.weight", [h], norm)
    check(layer + "post_attention_layernorm.weight", [h], norm)
    attn = layer + "self_attn."
    fp8(attn + "q_a_proj", rank, h)
    check(attn + "q_a_layernorm.weight", [rank], norm)
    fp8(attn + "q_b_proj", heads * (plain + rope), rank)
    fp8(attn + "kv_a_proj_with_mqa", latent + rope, h)
    check(attn + "kv_a_layernorm.weight", [latent], norm)
    fp8(attn + "kv_b_proj", heads * (plain + value), latent)
    fp8(attn + "o_proj", h, heads * value)
    if indexed:
      count, dim = dimension("index_n_heads"), dimension("index_head_dim")
      fp8(attn + "indexer.wq_b", count * dim, rank)
      fp8(attn + "indexer.wk", dim, h)
      check(attn + "indexer.k_norm.weight", [dim], norm)
      check(attn + "indexer.k_norm.bias", [dim], norm)
      check(attn + "indexer.weights_proj.weight", [count, h], "bfloat16")
    mlp = layer + "mlp"
    if i < dense:
      ffn(mlp, dimension("intermediate_size"))
    else:
      check(mlp + ".gate.weight", [experts, h], "bfloat16")
      check(mlp + ".gate.e_score_correction_bias", [experts], "float32")
      ffn(mlp + ".shared_experts", shared)
      for j in range(experts):
        ffn(f"{mlp}.experts.{j}", width)

  # Physical copies of the shared tables do not establish equality of learned values.
  for key in ("embed_tokens", "shared_head.head"):
    check(prefix + key + ".weight", [vocab, h], "bfloat16")
  for key in ("enorm", "hnorm", "shared_head.norm"):
    check(prefix + key + ".weight", [h], norm)
  check(prefix + "eh_proj.weight", [h, 2 * h], "bfloat16")
  if remaining:
    raise ValueError(f"unexpected DeepSeek tensor {min(remaining)}")
  return {
    "mtp": mtp,
    "scales": scales,
    "quant_aux_bytes": scale_bytes,
    "buffers": depth - dense,
    "buffer_bytes": (depth - dense) * experts * 4,
  }
