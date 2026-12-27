"""Offline FP64 full-prefix references for tiny synthetic causal decoders."""

from copy import deepcopy

import torch
from recurrent_numerics import NumericalConflict, compare, project, rms
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM


def config(case: str):
  options: dict = {"num_key_value_heads": 2, "head_dim": 16}
  if case == "qwen3_window":
    case = "qwen3"
    options.update(
      use_sliding_window=True, sliding_window=4, layer_types=["sliding_attention", "full_attention"]
    )
  elif case in ("mla_direct", "mla_direct_pairs", "mla_rank", "mla_rank_pairs"):
    options = {
      "num_key_value_heads": 4,
      "q_lora_rank": 20 if "rank" in case else None,
      "kv_lora_rank": 12,
      "qk_nope_head_dim": 6,
      "qk_rope_head_dim": 8,
      "v_head_dim": 10,
      "rope_interleave": case.endswith("_pairs"),
      "first_k_dense_replace": 2,
      "num_mtp_layers": 0,
    }
    case = "deepseek_v3"
  elif case not in ("llama", "qwen3"):
    raise ValueError(f"Unsupported decoder fixture {case}")
  return AutoConfig.for_model(
    case,
    vocab_size=128,
    hidden_size=48,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    rope_parameters={"rope_type": "default", "rope_theta": 4096.0},
    **options,
  )


def fixture(case: str, prefix: int):
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(609)
    model = (
      AutoModelForCausalLM.from_config(config(case), attn_implementation="eager").eval().float()
    )
    ids = torch.randint(2, 127, (2, prefix + 2))
  return model, ids


def layout(case: str, ids: Tensor):
  mask = torch.ones_like(ids)
  positions = torch.arange(ids.size(1)).expand_as(ids)
  if case == "qwen3_window":
    # Nonzero IDs behind the mask expose accidental reads of padded keys.
    mask[0, 0] = 0
    mask[1, -4] = 0
    positions = mask.cumsum(1) + torch.tensor([[2], [9]])
  return mask, positions


def rotate(x: Tensor, positions: Tensor, theta: float, pairs: bool = False) -> Tensor:
  real, imag = (x[..., ::2], x[..., 1::2]) if pairs else x.chunk(2, dim=-1)
  powers = torch.arange(real.size(-1), dtype=torch.float64) / real.size(-1)
  angle = positions[:, None, :, None] / theta**powers
  z = torch.complex(real, imag) * torch.polar(torch.ones_like(angle), angle)
  return torch.cat((z.real, z.imag), -1)


def grouped_qkv(attn, cfg, x: Tensor, positions: Tensor):
  q = project(attn.q_proj, x).unflatten(-1, (cfg.num_attention_heads, cfg.head_dim))
  k = project(attn.k_proj, x).unflatten(-1, (cfg.num_key_value_heads, cfg.head_dim))
  v = project(attn.v_proj, x).reshape_as(k)
  if cfg.model_type == "qwen3":
    q = rms(q, cfg.rms_norm_eps) * attn.q_norm.weight
    k = rms(k, cfg.rms_norm_eps) * attn.k_norm.weight
  theta = cfg.rope_parameters["rope_theta"]
  return (
    rotate(q.transpose(1, 2), positions, theta),
    rotate(k.transpose(1, 2), positions, theta),
    v.transpose(1, 2),
  )


def latent_qkv(attn, cfg, x: Tensor, positions: Tensor):
  heads = cfg.num_attention_heads
  split = cfg.qk_nope_head_dim
  theta = cfg.rope_parameters["rope_theta"]
  if cfg.q_lora_rank is None:
    query = project(attn.q_proj, x)
  else:
    compressed = rms(project(attn.q_a_proj, x), cfg.rms_norm_eps) * attn.q_a_layernorm.weight
    query = project(attn.q_b_proj, compressed)
  query = query.unflatten(-1, (heads, -1)).transpose(1, 2)
  q_rot = rotate(query[..., split:], positions, theta, cfg.rope_interleave)
  q = torch.cat((query[..., :split], q_rot), -1)

  packed = project(attn.kv_a_proj_with_mqa, x)
  latent = rms(packed[..., : cfg.kv_lora_rank], cfg.rms_norm_eps) * attn.kv_a_layernorm.weight
  shared = rotate(packed[:, None, :, cfg.kv_lora_rank :], positions, theta, cfg.rope_interleave)
  # Project the two blocks of each head independently of the framework's expand_kv.
  weights = attn.kv_b_proj.weight.unflatten(0, (heads, split + cfg.v_head_dim))
  k_static = torch.einsum("btr,hdr->bhtd", latent, weights[:, :split])
  v = torch.einsum("btr,hdr->bhtd", latent, weights[:, split:])
  k = torch.cat((k_static, shared.expand(-1, heads, -1, -1)), -1)
  return q, k, v, latent[:, None], shared


def attend(q: Tensor, k: Tensor, v: Tensor, allowed: Tensor):
  # Each KV head owns a contiguous group of queries. Do not repeat KV.
  groups = q.unflatten(1, (k.size(1), -1))
  scores = torch.einsum("bngtd,bnsd->bngts", groups, k) / q.size(-1) ** 0.5
  # The first padded query has no legal keys. Exclude it from measurements.
  probs = scores.masked_fill(~allowed, -torch.inf).softmax(-1).masked_fill(~allowed, 0)
  out = torch.einsum("bngts,bnsd->btngd", probs, v)
  return out.flatten(2), probs.flatten(1, 2)


def dense(mlp, x: Tensor) -> Tensor:
  return project(mlp.down_proj, F.silu(project(mlp.gate_proj, x)) * project(mlp.up_proj, x))


def reference(model, ids: Tensor, mask: Tensor, positions: Tensor, start: int) -> dict[str, Tensor]:
  """Recompute the full prefix, retaining the observations visible at this step."""
  cfg = model.config
  hidden = model.model.embed_tokens.weight[ids]
  index = torch.arange(ids.size(1))
  age = index[:, None] - index
  causal = (age >= 0) & mask[:, None, None, None, :].bool()
  expected = {}
  for i, layer in enumerate(model.model.layers):
    attn = layer.self_attn
    x = rms(hidden, cfg.rms_norm_eps) * layer.input_layernorm.weight
    sliding = getattr(cfg, "layer_types", None) and cfg.layer_types[i] == "sliding_attention"
    allowed = causal & (age < cfg.sliding_window) if sliding else causal
    # During decode the current token joins the retained window before eviction.
    keep = 1 - cfg.sliding_window if sliding else 0
    if cfg.model_type == "deepseek_v3":
      q, k, v, latent, shared = latent_qkv(attn, cfg, x, positions)
      expected[f"kv_latent_{i}"] = latent
      expected[f"k_rope_{i}"] = shared
      expected[f"expanded_key_{i}"] = k
      expected[f"expanded_value_{i}"] = v
    else:
      q, k, v = grouped_qkv(attn, cfg, x, positions)
      expected[f"key_{i}"] = k[:, :, keep:]
      expected[f"value_{i}"] = v[:, :, keep:]
    output, probs = attend(q, k, v, allowed)
    expected[f"probabilities_{i}"] = probs[:, :, start:, max(0, start + keep) if sliding else 0 :]
    hidden = hidden + project(attn.o_proj, output)
    x = rms(hidden, cfg.rms_norm_eps) * layer.post_attention_layernorm.weight
    hidden = hidden + dense(layer.mlp, x)
  final = rms(hidden[:, start:], cfg.rms_norm_eps) * model.model.norm.weight
  expected["logits"] = project(model.lm_head, final)
  return expected


def compare_tokens(field: str, actual: Tensor | None, target: Tensor, mask: Tensor) -> float:
  if isinstance(actual, Tensor) and actual.shape == target.shape:
    valid = mask[:, -target.size(-2) :].bool()
    actual = actual.movedim(-2, 1)[valid]
    target = target.movedim(-2, 1)[valid]
  return compare(field, actual, target)


@torch.no_grad()
def check_decoder(case: str, prefix: int) -> dict[str, float]:
  model, ids = fixture(case, prefix)
  weights = deepcopy(model).double()
  mask, positions = layout(case, ids)
  errors = {}
  cache = None
  for step in range(3):
    stage = f"decode.{step}" if step else "prefill"
    end = prefix + step
    start = end - 1 if step else 0
    expected = reference(weights, ids[:, :end], mask[:, :end], positions[:, :end], start)
    result = model(
      input_ids=ids[:, start:end],
      position_ids=positions[:, start:end],
      attention_mask=mask[:, :end],
      use_cache=True,
      cache=cache,
      output_attentions=True,
    )
    cache = result.cache
    if cache is None:
      raise ValueError(f"{stage}: missing cache")
    if len(cache.layers) != model.config.num_hidden_layers:
      raise NumericalConflict(f"{stage}: wrong cache layer count")
    observed = {"logits": result.logits}
    for i, layer in enumerate(cache.layers):
      if model.config.model_type == "deepseek_v3":
        observed[f"kv_latent_{i}"] = layer.keys
        observed[f"k_rope_{i}"] = layer.values
        if layer.keys is not None and layer.values is not None:
          attn = model.model.layers[i].self_attn
          k, v = attn.expand_kv(layer.keys, layer.values)
          observed[f"expanded_key_{i}"] = k
          observed[f"expanded_value_{i}"] = v
      else:
        observed[f"key_{i}"] = layer.keys
        observed[f"value_{i}"] = layer.values
      if result.attentions is not None and i < len(result.attentions):
        observed[f"probabilities_{i}"] = result.attentions[i]
    for name, target in expected.items():
      field = f"{stage}.{name}"
      errors[field] = compare_tokens(field, observed.get(name), target, mask[:, :end])
  return errors
