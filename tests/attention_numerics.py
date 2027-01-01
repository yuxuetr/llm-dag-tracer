"""Offline FP64 full-prefix references for tiny synthetic causal decoders."""

import argparse
import hashlib
import json
import math
import platform
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy

import torch
import transformers
from recurrent_numerics import NumericalConflict, compare, measure, project, replay_program, rms
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel
from transformers.cache_utils import DynamicCache

from llm_dag_tracer.meta_loader import prepare_meta_model

PADDED = ("qwen2_padded", "mistral_padded")
ROUTED_MLA = ("moe", "moe_raw")
ROUTED_INDEX = {
  "mla_routed_yarn_wide": (3, ("dense", "sparse")),
  "mla_routed_index_yarn_wide": (2048, ("dense", "sparse")),
  "mla_early_yarn_wide": (3, ("sparse", "dense")),
  "mla_early_index_yarn_wide": (2048, ("sparse", "dense")),
}
INDEX_BUDGETS = {
  "mla_sparse_yarn_wide": 3,
  "mla_index_yarn_wide": 2048,
  **{case: budget for case, (budget, _) in ROUTED_INDEX.items()},
}
DENSE_MLA = ("mla_complex", "mla_direct", "mla_direct_pairs", "mla_rank", "mla_rank_pairs")
DECODER_CASES = (
  "llama",
  "qwen2",
  "mistral",
  *PADDED,
  "qwen3",
  "qwen3_window",
  *DENSE_MLA,
  *ROUTED_MLA,
)
SDPA_REQUESTS = ((7, (1, 1)), (3, (2, 3, 1, 1)))

# Absolute and relative L2 limits in input epsilon units (T925–T947).
# Normalized Q/K, latent cache entries and small expert outputs have separate bounds.
SDPA_LIMITS = {
  "llama": {torch.bfloat16: (2, 2), torch.float16: (1, 2)},
  "qwen2": {torch.bfloat16: (2, 2), torch.float16: (1, 2)},
  "qwen3": {torch.bfloat16: (2, 4), torch.float16: (2, 4)},
  "mistral": {torch.bfloat16: (1, 2), torch.float16: (1, 2)},
  "qwen2_padded": {torch.bfloat16: (1, 2), torch.float16: (2, 2)},
  "mistral_padded": {torch.bfloat16: (1, 2), torch.float16: (1, 2)},
  "qwen3_window": {torch.bfloat16: (2, 4), torch.float16: (2, 4)},
  "mla_complex": {torch.bfloat16: (1, 4), torch.float16: (1, 2)},
  "mla_direct": {torch.bfloat16: (1, 2), torch.float16: (1, 2)},
  "mla_direct_pairs": {torch.bfloat16: (2, 4), torch.float16: (1, 2)},
  "mla_rank": {torch.bfloat16: (1, 4), torch.float16: (1, 2)},
  "mla_rank_pairs": {torch.bfloat16: (1, 2), torch.float16: (1, 4)},
  "moe": {torch.bfloat16: (1, 2), torch.float16: (1, 2)},
  "moe_raw": {torch.bfloat16: (1, 2), torch.float16: (1, 2)},
}


def config(case: str):
  base, yarn, variant = case.partition("_yarn")
  if yarn and case not in INDEX_BUDGETS:
    if base not in ("mla_complex", "mla_rank_pairs") or variant not in (
      "",
      "_rotary",
      "_all",
      "_wide",
    ):
      raise ValueError(f"Unsupported decoder fixture {case}")
    case = base
  if case in PADDED:
    case = case.removesuffix("_padded")
  options: dict = {"num_key_value_heads": 2, "head_dim": 16}
  rope = {"rope_type": "default", "rope_theta": 4096.0}
  if case == "llama3_scaled":
    case = "llama"
    options.update(head_dim=128, max_position_embeddings=131072)
    rope = {
      "rope_type": "llama3",
      "rope_theta": 500000.0,
      "factor": 8.0,
      "original_max_position_embeddings": 8192,
      "low_freq_factor": 1.0,
      "high_freq_factor": 4.0,
    }
  elif case == "qwen2":
    del options["head_dim"]
  elif case == "mistral":
    options["sliding_window"] = 3
  elif case == "qwen3_window":
    case = "qwen3"
    options.update(
      use_sliding_window=True, sliding_window=4, layer_types=["sliding_attention", "full_attention"]
    )
  elif case in INDEX_BUDGETS:
    options = {
      "num_key_value_heads": 4,
      "kv_lora_rank": 12,
      "first_k_dense_replace": 2,
      "index_n_heads": 64,
      "index_head_dim": 128,
      "index_topk": INDEX_BUDGETS[case],
    }
    if case in ROUTED_INDEX:
      options.update(
        mlp_layer_types=list(ROUTED_INDEX[case][1]),
        n_routed_experts=12,
        n_group=4,
        topk_group=2,
        num_experts_per_tok=3,
        moe_intermediate_size=24,
      )
    case = "deepseek_v32"
  elif case in (*DENSE_MLA, *ROUTED_MLA):
    routed = case in ROUTED_MLA
    options = {
      "num_key_value_heads": 4,
      "q_lora_rank": 20 if routed or "rank" in case else None,
      "kv_lora_rank": 12,
      "qk_nope_head_dim": 6,
      "qk_rope_head_dim": 8,
      "v_head_dim": 10,
      "rope_interleave": routed or case.endswith("_pairs"),
      "first_k_dense_replace": 2,
      "num_mtp_layers": 0,
    }
    if routed:
      options.update(
        first_k_dense_replace=1,
        n_routed_experts=12,
        n_shared_experts=2,
        n_group=4,
        topk_group=2,
        num_experts_per_tok=3,
        moe_intermediate_size=24,
        routed_scaling_factor=1.75,
        norm_topk_prob=case == "moe",
      )
    if case == "mla_complex":
      case = "deepseek_v2"
      del options["rope_interleave"], options["num_mtp_layers"]
    else:
      case = "deepseek_v3"
  elif case not in ("llama", "qwen3"):
    raise ValueError(f"Unsupported decoder fixture {case}")
  if yarn:
    gain = 0.707 if case == "deepseek_v2" else 1.0
    options["max_position_embeddings"] = 163840
    if variant == "_wide":
      options.update(q_lora_rank=20, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    rope = {
      "rope_type": "yarn",
      "rope_theta": 10000.0,
      "factor": 40.0,
      "original_max_position_embeddings": 4096,
      "mscale": 0.5 if variant == "_rotary" else gain,
      "mscale_all_dim": 0.5 if variant == "_all" else gain,
    }
  return AutoConfig.for_model(
    case,
    vocab_size=128,
    hidden_size=48,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    rope_parameters=rope,
    **options,
  )


@torch.no_grad()
def randomize_qwen2_bias(model):
  # Zero initialization would hide an omitted projection bias.
  for layer in model.model.layers:
    attn = layer.self_attn
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
      proj.bias.uniform_(-0.04, 0.04)


def fixture(case: str, prefix: int, continuation: int = 2, seed: int = 609):
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(seed)
    model = (
      AutoModelForCausalLM.from_config(config(case), attn_implementation="eager").eval().float()
    )
    if model.config.model_type == "qwen2":
      randomize_qwen2_bias(model)
    if case in ROUTED_MLA:
      gate = model.model.layers[1].mlp.gate
      gate.e_score_correction_bias.uniform_(-0.04, 0.04)
    ids = torch.randint(2, 127, (2, prefix + continuation))
  return model, ids


def layout(case: str, ids: Tensor):
  mask = torch.ones_like(ids)
  positions = torch.arange(ids.size(1)).expand_as(ids)
  if case == "qwen3_window" or case in PADDED:
    # Nonzero IDs behind the mask expose accidental reads of padded keys.
    # Keep the gap in Mistral's history at the first of the two final steps.
    if ids.size(1) < 4:
      raise ValueError("mixed padding needs at least four tokens")
    mask[0, 0] = 0
    mask[1, -4 if case == "qwen3_window" else -3] = 0
    positions = mask.cumsum(1) + torch.tensor([[2], [9]])
  return mask, positions


def rotate(x: Tensor, positions: Tensor, theta: float) -> Tensor:
  n = x.size(-1) // 2
  powers = torch.arange(n, dtype=torch.float64) / n
  return rotate_complex(x, positions[:, None, :, None] / theta**powers, False)


def rotate_complex(x: Tensor, angle: Tensor, pairs: bool) -> Tensor:
  real, imag = (x[..., ::2], x[..., 1::2]) if pairs else x.chunk(2, dim=-1)
  z = torch.complex(real, imag) * torch.polar(torch.ones_like(angle), angle)
  return torch.cat((z.real, z.imag), -1)


def scaled_phases(cfg, width: int, positions: Tensor, kind: str):
  from llm_dag_tracer.verify import _rotary_grid

  _, grid, amplitude = _rotary_grid(
    cfg.rope_parameters, width, cfg.max_position_embeddings, positions.size(1), kind
  )
  return positions[:, None, :, None] * grid, amplitude


def grouped_qkv(attn, cfg, x: Tensor, positions: Tensor):
  width = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
  q = project(attn.q_proj, x).unflatten(-1, (cfg.num_attention_heads, width))
  k = project(attn.k_proj, x).unflatten(-1, (cfg.num_key_value_heads, width))
  v = project(attn.v_proj, x).reshape_as(k)
  if cfg.model_type == "qwen3":
    q = rms(q, cfg.rms_norm_eps) * attn.q_norm.weight
    k = rms(k, cfg.rms_norm_eps) * attn.k_norm.weight
  q, k = q.transpose(1, 2), k.transpose(1, 2)
  params = cfg.rope_parameters
  if params["rope_type"] == "llama3":
    angle, _ = scaled_phases(cfg, width, positions, "GQA")
    q, k = rotate_complex(q, angle, False), rotate_complex(k, angle, False)
  else:
    theta = params["rope_theta"]
    q, k = rotate(q, positions, theta), rotate(k, positions, theta)
  return q, k, v.transpose(1, 2)


def latent_qkv(attn, cfg, x: Tensor, positions: Tensor):
  heads = cfg.num_attention_heads
  split = cfg.qk_nope_head_dim
  params = cfg.rope_parameters
  if params["rope_type"] == "yarn":
    angle, amplitude = scaled_phases(cfg, cfg.qk_rope_head_dim, positions, "MLA")
  else:
    n = cfg.qk_rope_head_dim // 2
    powers = torch.arange(n, dtype=torch.float64) / n
    angle = positions[:, None, :, None] / params["rope_theta"] ** powers
    amplitude = 1.0

  def rotary(coords):
    if cfg.model_type in ("deepseek_v3", "deepseek_v32"):
      pairs = cfg.model_type == "deepseek_v32" or cfg.rope_interleave
      return rotate_complex(coords, angle, pairs) * amplitude
    # V2 preserves adjacent real/imaginary pairs. Use real arithmetic for the reference.
    even, odd = coords[..., ::2], coords[..., 1::2]
    cos, sin = angle.cos() * amplitude, angle.sin() * amplitude
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

  if cfg.q_lora_rank is None:
    query = project(attn.q_proj, x)
  else:
    compressed = rms(project(attn.q_a_proj, x), cfg.rms_norm_eps) * attn.q_a_layernorm.weight
    query = project(attn.q_b_proj, compressed)
  query = query.unflatten(-1, (heads, -1)).transpose(1, 2)
  q_rot = rotary(query[..., split:])
  q = torch.cat((query[..., :split], q_rot), -1)

  packed = project(attn.kv_a_proj_with_mqa, x)
  latent = rms(packed[..., : cfg.kv_lora_rank], cfg.rms_norm_eps) * attn.kv_a_layernorm.weight
  shared = rotary(packed[:, None, :, cfg.kv_lora_rank :])
  # Project the two blocks of each head independently of the framework's expand_kv.
  weights = attn.kv_b_proj.weight.unflatten(0, (heads, split + cfg.v_head_dim))
  k_static = torch.einsum("btr,hdr->bhtd", latent, weights[:, :split])
  v = torch.einsum("btr,hdr->bhtd", latent, weights[:, split:])
  k = torch.cat((k_static, shared.expand(-1, heads, -1, -1)), -1)
  return q, k, v, latent[:, None], shared


def indexed_selection(attn, cfg, x: Tensor, positions: Tensor, mask: Tensor, *, start: int = 0):
  """Score physical V3.2 keys in FP64. Compact only the returned observations."""
  indexer = attn.indexer
  selector = getattr(indexer, "selector", indexer)
  heads, width = cfg.index_n_heads, cfg.index_head_dim
  split = cfg.qk_rope_head_dim
  angle, amplitude = scaled_phases(cfg, split, positions, "MLA")

  def rotate_index(t, offset=0):
    rotated = rotate_complex(t[..., :split], angle[:, :, offset:], False) * amplitude
    return torch.cat((rotated, t[..., split:]), -1)

  # Earlier queries that fit entirely in the budget need only the causal mask.
  # Retain every possible earlier eviction when recomputing the next layer.
  budget = cfg.index_topk
  first = min(start, budget)
  queries = x[:, first:]
  residual = rms(project(attn.q_a_proj, queries), 1e-6) * attn.q_a_layernorm.weight
  q = project(indexer.wq_b, residual).unflatten(-1, (heads, width))
  q = rotate_index(q.transpose(1, 2), first)
  k = project(indexer.wk, x)
  k = rms(k - k.mean(-1, keepdim=True), 1e-6)
  k = k * indexer.k_norm.weight + indexer.k_norm.bias
  k = rotate_index(k[:, None])[:, 0]
  weights = project(selector.weights_proj, queries) / math.sqrt(heads)
  dots = torch.einsum("bhtd,bkd->bthk", q, k) / math.sqrt(width)
  scores = (dots.relu() * weights[..., None]).sum(2)
  if not torch.isfinite(scores).all():
    raise ValueError("non-finite index scores")

  valid = mask.bool()
  visible = (valid[:, :, None] & valid[:, None, :]).tril()
  scores = scores.masked_fill(~visible[:, first:], -torch.inf)
  if scores.size(-1) > budget:
    ordered = scores.sort(descending=True).values
    last, next_score = ordered[..., budget - 1], ordered[..., budget]
    # Both contenders can move by the score comparison tolerance.
    tolerance = 4e-6 + 2e-5 * (last.abs() + next_score.abs())
    if (next_score.isfinite() & (last - next_score <= tolerance)).any():
      raise ValueError("ambiguous index cutoff")
    visible[:, first:] &= scores >= last[..., None]

  keys = torch.zeros_like(k)
  compact = torch.full_like(scores, -torch.inf)
  for row, keep in enumerate(valid):
    count = int(keep.sum())
    keys[row, :count] = k[row, keep]
    compact[row, :, :count] = scores[row, :, keep]
  return keys, compact[:, start - first :], visible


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


def ranked(scores: Tensor, count: int, name: str, *, valid: Tensor | None = None) -> Tensor:
  values, indices = scores.sort(dim=-1, descending=True)
  ambiguous = values[..., count - 1] - values[..., count] <= 1e-6
  if valid is not None:
    if valid.dtype != torch.bool or valid.shape != ambiguous.shape:
      raise ValueError(f"{name}: invalid query mask")
    ambiguous &= valid
  if ambiguous.any():
    first = ambiguous.nonzero()[0].tolist()
    raise ValueError(f"ambiguous {name} cutoff at {first}")
  return indices[..., :count]


def mixture(
  mlp, cfg, x: Tensor, *, include_selected: bool = False, valid: Tensor | None = None
) -> dict[str, Tensor]:
  logits = x @ mlp.gate.weight.T
  scores = logits.sigmoid()
  choice = scores + mlp.gate.e_score_correction_bias
  width = cfg.n_routed_experts // cfg.n_group
  groups = choice.unflatten(-1, (cfg.n_group, width))
  strength = groups.sort(dim=-1).values[..., -2:].sum(-1)
  winners = ranked(strength, cfg.topk_group, "group", valid=valid)
  candidates = (winners.unsqueeze(-1) * width + torch.arange(width)).flatten(-2)
  picks = ranked(choice.gather(-1, candidates), cfg.num_experts_per_tok, "expert", valid=valid)
  ids = candidates.gather(-1, picks).sort(dim=-1).values
  weights = scores.gather(-1, ids)
  if cfg.norm_topk_prob:
    weights = weights / weights.sum(-1, keepdim=True)
  weights = weights * cfg.routed_scaling_factor

  # Evaluate every tiny expert before selecting contributions. No dispatch or scatter.
  gate, up = torch.einsum("btd,eid->btei", x, mlp.experts.gate_up_proj).chunk(2, -1)
  outputs = torch.einsum("btei,edi->bted", F.silu(gate) * up, mlp.experts.down_proj)
  selected = outputs.gather(2, ids.unsqueeze(-1).expand(-1, -1, -1, x.size(-1)))
  routed = (selected * weights.unsqueeze(-1)).sum(2)
  shared = dense(mlp.shared_experts, x)
  terms = {
    "router_logits": logits,
    "expert_ids": ids,
    "expert_weights": weights,
    "routed": routed,
    "shared": shared,
    "moe": routed + shared,
  }
  if include_selected:
    terms["selected"] = selected.flatten(2)
    terms["group_ids"] = winners.sort(-1).values
  return terms


def sliding_layer(cfg, index: int) -> bool:
  if cfg.model_type == "mistral":
    return cfg.sliding_window is not None
  types = getattr(cfg, "layer_types", None)
  return bool(types) and types[index] == "sliding_attention"


def reference(
  model,
  ids: Tensor,
  mask: Tensor,
  positions: Tensor,
  start: int,
  *,
  include_queries: bool = False,
  include_sdpa: bool = False,
) -> dict[str, Tensor]:
  """Recompute the full prefix, retaining the observations visible at this step."""
  cfg = model.config
  hidden = model.model.embed_tokens.weight[ids]
  index = torch.arange(ids.size(1))
  age = index[:, None] - index
  causal = (age >= 0) & mask[:, None, None, None, :].bool()
  indexed = cfg.model_type == "deepseek_v32"
  mla = indexed or cfg.model_type in ("deepseek_v2", "deepseek_v3")
  schedule = getattr(cfg, "mlp_layer_types", None) if indexed else None
  if indexed and (
    not isinstance(schedule, list)
    or len(schedule) != len(model.model.layers)
    or any(kind not in ("dense", "sparse") for kind in schedule)
  ):
    raise ValueError("invalid V3.2 mlp_layer_types")
  # YaRN stretches the complete MLA score, including the non-rotary coordinates.
  score_gain = 1.0
  if mla and cfg.rope_parameters["rope_type"] == "yarn":
    params = cfg.rope_parameters
    score_gain = (1 + params["mscale_all_dim"] * math.log(params["factor"]) / 10) ** 2
  expected = {}
  for i, layer in enumerate(model.model.layers):
    attn = layer.self_attn
    x = rms(hidden, cfg.rms_norm_eps) * layer.input_layernorm.weight
    sliding = sliding_layer(cfg, i)
    allowed = causal & (age < cfg.sliding_window) if sliding else causal
    # During decode the current token joins the retained window before eviction.
    keep = 1 - cfg.sliding_window if sliding else 0
    if indexed:
      keys, scores, visible = indexed_selection(attn, cfg, x, positions, mask, start=start)
      expected[f"indexer_{i}"] = keys
      expected[f"index_scores_{i}"] = scores
      expected[f"visible_{i}"] = visible[:, start:]
      allowed = visible[:, None, None]
    if mla:
      q, k, v, latent, shared = latent_qkv(attn, cfg, x, positions)
      expected[f"kv_latent_{i}"] = latent
      expected[f"k_rope_{i}"] = shared
      expected[f"expanded_key_{i}"] = k
      expected[f"expanded_value_{i}"] = v
    else:
      q, k, v = grouped_qkv(attn, cfg, x, positions)
      expected[f"key_{i}"] = k[:, :, keep:]
      expected[f"value_{i}"] = v[:, :, keep:]
    if include_queries:
      expected[f"query_{i}"] = q[:, :, start:]
    score_query = q if score_gain == 1.0 else q * score_gain
    output, probs = attend(score_query, k, v, allowed)
    first = max(0, start + keep) if sliding else 0
    expected[f"probabilities_{i}"] = probs[:, :, start:, first:]
    if include_sdpa:
      # SDPA sees expanded heads and the current key before window eviction.
      copies = q.size(1) // k.size(1)
      expected[f"sdpa_{i}.query"] = q[:, :, start:]
      expected[f"sdpa_{i}.key"] = k[:, :, first:].repeat_interleave(copies, dim=1)
      expected[f"sdpa_{i}.value"] = v[:, :, first:].repeat_interleave(copies, dim=1)
      expected[f"sdpa_{i}.context"] = (
        output[:, start:].unflatten(-1, (q.size(1), -1)).transpose(1, 2)
      )
    hidden = hidden + project(attn.o_proj, output)
    x = rms(hidden, cfg.rms_norm_eps) * layer.post_attention_layernorm.weight
    routed = (
      schedule[i] == "sparse"
      if schedule is not None
      else (cfg.model_type == "deepseek_v3" and i >= cfg.first_k_dense_replace)
    )
    if routed:
      terms = mixture(layer.mlp, cfg, x, include_selected=include_sdpa, valid=mask.bool())
      expected.update({f"{name}_{i}": value[:, start:] for name, value in terms.items()})
      hidden = hidden + terms["moe"]
    else:
      hidden = hidden + dense(layer.mlp, x)
  final = rms(hidden[:, start:], cfg.rms_norm_eps) * model.model.norm.weight
  expected["logits"] = project(model.lm_head, final)
  return expected


def valid_tokens(field: str, actual: Tensor, target: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
  if actual.shape != target.shape:
    raise NumericalConflict(f"{field}: expected {tuple(target.shape)}, got {tuple(actual.shape)}")
  # A retained window occupies the physical suffix, including any masked slots.
  valid = mask[:, -target.size(-2) :].bool()
  return actual.movedim(-2, 1)[valid], target.movedim(-2, 1)[valid]


def compare_tokens(
  field: str, actual: Tensor | None, target: Tensor, mask: Tensor, dtype: torch.dtype
) -> float | dict:
  if not isinstance(actual, Tensor):
    return compare(field, actual, target, dtype)
  actual, target = valid_tokens(field, actual, target, mask)
  if target.dtype == torch.long:
    if actual.dtype != torch.long or not torch.equal(actual, target):
      raise NumericalConflict(f"{field}: expected exact int64 assignments")
    return 0.0
  if dtype == torch.float32:
    return compare(field, actual, target, dtype)
  # The router operates in FP32 on rounded inputs. Keep the input dtype for limits.
  router = field.rsplit("_", 1)[0].endswith((".router_logits", ".expert_weights"))
  measure(field, actual, target, torch.float32 if router else dtype)
  return precision_error(actual, target, field)


def observe_mixture(
  stack: ExitStack, block, tokens: Tensor, observed: dict[str, Tensor], *, layer: int = 1
):
  """Observe the one routed layer in the two-layer fixture."""

  def gate(module, args, result):
    if f"expert_ids_{layer}" in observed:
      raise NumericalConflict("duplicate router call")
    logits, weights, indices = result
    ids, order = indices.sort(dim=-1)
    observed[f"router_logits_{layer}"] = logits.unflatten(0, tokens.shape)
    observed[f"expert_ids_{layer}"] = ids.unflatten(0, tokens.shape)
    observed[f"expert_weights_{layer}"] = weights.gather(1, order).unflatten(0, tokens.shape)

  def dispatch(module, args):
    if "dispatch" in observed:
      raise NumericalConflict("duplicate expert dispatch")
    if len(args) != 3 or f"expert_ids_{layer}" not in observed:
      raise ValueError("missing router or dispatch inputs")
    _, indices, weights = args
    ids, order = indices.sort(dim=-1)
    for field, actual in (("ids", ids), ("weights", weights.gather(1, order))):
      chosen = observed[f"expert_{field}_{layer}"].flatten(0, 1)
      if actual.dtype != chosen.dtype or not torch.equal(actual, chosen):
        raise NumericalConflict(f"dispatch.{field}: inputs differ from router")
    observed["dispatch"] = ids

  def branch(module, args, y):
    if module is block.experts:
      observed[f"routed_{layer}"] = y.unflatten(0, tokens.shape)
    else:
      field = f"shared_{layer}" if module is block.shared_experts else f"moe_{layer}"
      if field in observed:
        raise NumericalConflict(f"duplicate {field} call")
      observed[field] = y

  stack.enter_context(block.gate.register_forward_hook(gate))
  stack.enter_context(block.experts.register_forward_pre_hook(dispatch))
  for module in (block.experts, block.shared_experts, block):
    stack.enter_context(module.register_forward_hook(branch))


@torch.no_grad()
def check_decoder(case: str, prefix: int, chunks: tuple[int, ...] = (1, 1)) -> dict[str, float]:
  if not chunks or min(prefix, *chunks) <= 0:
    raise ValueError("expected a positive prefix and continuation lengths")
  model, ids = fixture(case, prefix, sum(chunks))
  weights = deepcopy(model).double()
  mask, positions = layout(case, ids)
  errors, _ = eager_prefix(model, weights, ids, mask, positions, (prefix, *chunks))
  return errors


def cache_states(terms: dict[str, Tensor]) -> dict[str, Tensor]:
  return {
    k: v
    for k, v in terms.items()
    if k.startswith(("key_", "value_", "kv_latent_", "k_rope_", "indexer_"))
  }


def expert_work(block, dispatch: Tensor) -> dict:
  """Matrix work at the observed expert input, excluding the gate and scalar operations."""
  experts = block.experts
  per_expert = experts.gate_up_proj[0].numel() + experts.down_proj[0].numel()
  shared = sum(p.numel() for p in block.shared_experts.parameters())
  hits = dispatch.flatten().bincount(minlength=experts.gate_up_proj.size(0))
  return {
    "expert_hits": hits.tolist(),
    "routed_slots_per_token": dispatch.size(1) * per_expert,
    "routed_unique_params": int(hits.count_nonzero()) * per_expert,
    "shared_params": shared,
    "routed_macs": dispatch.numel() * per_expert,
    "shared_macs": dispatch.size(0) * shared,
  }


class ObservedCache(DynamicCache):
  """Observe the full attention sequence and the separately stored suffix."""

  def __init__(self, config):
    super().__init__(config=config)
    self.writes = []

  def update(self, key_states, value_states, layer_idx, *args, **kwargs):
    incoming = key_states.clone(), value_states.clone()
    read = super().update(key_states, value_states, layer_idx, *args, **kwargs)
    if (
      not isinstance(read, tuple) or len(read) != 2 or not all(isinstance(t, Tensor) for t in read)
    ):
      raise ValueError(f"layer {layer_idx}: missing cache read")
    self.writes.append((layer_idx, incoming, (read[0].clone(), read[1].clone())))
    return read

  def check_chunk(self, stage, history, observed, count, layers):
    if len(self.writes) < layers:
      raise ValueError(f"{stage}: missing cache write")
    if [i for i, _, _ in self.writes] != list(range(layers)):
      raise NumericalConflict(f"{stage}: unexpected cache write order or count")
    roles = ("kv_latent", "k_rope") if "kv_latent_0" in observed else ("key", "value")
    for i, inputs, reads in self.writes:
      for role, incoming, read in zip(roles, inputs, reads, strict=True):
        name = f"{role}_{i}"
        result = observed[name]
        kept = min(count, result.size(-2))
        prior = history.get(name)
        old = result.size(-2) - kept
        if old and (prior is None or not torch.equal(result[:, :, :old], prior[:, :, -old:])):
          raise NumericalConflict(f"{stage}.{name}: changed history")
        if (
          incoming.size(-2) != count
          or incoming.dtype != result.dtype
          or not torch.equal(incoming[:, :, -kept:], result[:, :, -kept:])
        ):
          raise NumericalConflict(f"{stage}.{name}: changed write")
        full = incoming if prior is None else torch.cat((prior, incoming), dim=-2)
        if read.dtype != full.dtype or not torch.equal(read, full):
          raise NumericalConflict(f"{stage}.{name}: changed read")
    self.writes.clear()


def eager_prefix(
  model,
  weights,
  ids: Tensor,
  mask: Tensor,
  positions: Tensor,
  lengths: tuple[int, ...],
  *,
  routing: dict | None = None,
  dtype: torch.dtype = torch.float32,
):
  """Measure native chunks and preserve the last cache tensors for a possible handoff."""
  errors = {}
  observed = {}
  recorder = ObservedCache(model.config) if dtype != torch.float32 else None
  cache = recorder
  end = 0
  for step, count in enumerate(lengths):
    stage = f"decode.{step}" if step else "prefill"
    start, end = end, end + count
    expected = reference(weights, ids[:, :end], mask[:, :end], positions[:, :end], start)
    # Sliding attention can read old slots even when the entire cache is replaced.
    history = {}
    if recorder is not None:
      history = {name: past.clone() for name, past in cache_states(observed).items()}
    observed = {}
    tokens = ids[:, start:end]
    with ExitStack() as stack:
      if "router_logits_1" in expected:
        observe_mixture(stack, model.model.layers[1].mlp, tokens, observed)
      result = model(
        input_ids=tokens,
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
    observed["logits"] = result.logits
    for i, layer in enumerate(cache.layers):
      if model.config.model_type in ("deepseek_v2", "deepseek_v3"):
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
    if "expert_ids_1" in expected and "dispatch" not in observed:
      raise ValueError(f"{stage}: missing expert dispatch")
    for name, target in expected.items():
      field = f"{stage}.{name}"
      errors[field] = compare_tokens(field, observed.get(name), target, mask[:, :end], dtype)
    if recorder is not None:
      recorder.check_chunk(stage, history, observed, count, model.config.num_hidden_layers)
    if routing is not None and "dispatch" in observed:
      if not mask[:, start:end].all():
        raise ValueError(f"{stage}: padded assignments not checked")
      routing[stage] = expert_work(model.model.layers[1].mlp, observed["dispatch"])
  return errors, cache_states(observed)


def check_router(stage, block, x, logits, calls, *, valid, layer=1):
  """Check the three live rankings before comparing any IDs with the FP64 path."""
  if len(calls) < 3:
    raise ValueError(f"{stage}: missing MoE topk")
  if len(calls) > 3:
    raise NumericalConflict(f"{stage}: extra MoE topk")

  def exact(role, actual, target):
    if actual.dtype != target.dtype or not torch.equal(actual, target):
      raise NumericalConflict(f"{stage}.{role}: misaligned expert dispatch")

  def check_picks(name, values, count, picks):
    target = ranked(values, count, f"{stage}.{name}", valid=valid)
    role = f"{name}_ids_{layer}"
    if (
      picks.dtype != torch.long
      or picks.shape != target.shape
      or (picks < 0).any()
      or (picks >= values.size(-1)).any()
      or (picks.sort(-1).values.diff(dim=-1) == 0).any()
    ):
      raise NumericalConflict(f"{stage}.{role}: invalid ranks")
    # Ties on padding can choose different IDs. Every slot must still be a winner.
    actual = values.gather(-1, picks).sort(-1, descending=True).values
    exact(role, actual, values.gather(-1, target))

  cfg = block.config
  (grouped, leaders), (strength, winners), (candidates, chosen) = calls
  exact(f"router_logits_{layer}", logits, F.linear(x.float(), block.gate.weight.float()))
  scores = logits.sigmoid()
  # The constructor preserves FP32 bias even when the decoder inputs are BF16.
  choice = scores + block.gate.e_score_correction_bias
  groups = choice.unflatten(-1, (cfg.n_group, -1))
  exact(f"group_inputs_{layer}", grouped, groups)
  best = groups.sort(-1).values[..., -2:]
  if (
    leaders.dtype != torch.long
    or leaders.shape != best.shape
    or (leaders < 0).any()
    or (leaders >= groups.size(-1)).any()
    or (leaders[..., 0] == leaders[..., 1]).any()
  ):
    raise NumericalConflict(f"{stage}.group_leaders_{layer}: invalid group ranks")
  exact(f"group_leaders_{layer}", grouped.gather(-1, leaders).sort(-1).values, best)
  exact(f"group_scores_{layer}", strength, best.sum(-1))
  check_picks("group", strength, cfg.topk_group, winners)
  allowed = torch.zeros_like(strength, dtype=torch.bool).scatter_(1, winners, True)
  masked = groups.masked_fill(~allowed.unsqueeze(-1), -torch.inf)
  exact(f"candidate_scores_{layer}", candidates, masked.flatten(1))
  check_picks("expert", candidates, cfg.num_experts_per_tok, chosen)
  # Preserve slot order through normalization, then align measurements by expert ID.
  weights = scores.gather(1, chosen)
  if cfg.norm_topk_prob:
    weights = weights / weights.sum(-1, keepdim=True)
  return winners.sort(-1).values, chosen, weights * cfg.routed_scaling_factor


class ExportMixture(TorchFunctionMode):
  """Check the one routed block in the two-layer batched MLA export."""

  # The first two top-k calls score groups and select candidate groups.
  counts = (
    ("projection", 1),
    ("router", 1),
    ("topk", 3),
    ("index", 2),
    ("bmm", 2),
    ("scale", 1),
    ("reduce", 1),
    ("shared", 3),
    ("add", 1),
  )

  def __init__(self, *, layer=1):
    super().__init__()
    self.layer = layer
    self.calls = {name: [] for name, _ in self.counts}

  def __torch_function__(self, func, types, args=(), kwargs=None):
    result = func(*args, **(kwargs or {}))
    self.observe(func, args, result)
    return result

  def observe(self, func, args, result):
    if not args or not isinstance(args[0], Tensor) or is_fake(args[0]):
      return
    aten = torch.ops.aten
    if func is aten.linear.default and args[0].ndim == 2:
      self.calls["projection"].append((args[0], result))
    elif func is aten.sigmoid.default:
      self.calls["router"].append(args[0])
    elif func is aten.topk.default:
      self.calls["topk"].append((args[0], result[1]))
    elif func is aten.index.Tensor and args[0].ndim == 3:
      self.calls["index"].append(args[1])
    elif func is aten.bmm.default:
      self.calls["bmm"].append((args[0], args[1], result))
    elif (
      func is aten.mul.Tensor
      and args[0].ndim == 3
      and self.calls["topk"]
      and args[0].shape[:2] == self.calls["topk"][-1][1].shape
      and isinstance(args[1], Tensor)
      and args[1].ndim == 3
    ):
      self.calls["scale"].append(args)
    elif self.calls["scale"] and args[0].ndim == 3:
      if func is aten.sum.dim_IntList:
        self.calls["reduce"].append((args[0], result))
      elif func is aten.linear.default and not self.calls["add"]:
        self.calls["shared"].append(result)
      elif (
        func is aten.add.Tensor and isinstance(args[1], Tensor) and args[1].shape == args[0].shape
      ):
        self.calls["add"].append((args[0], args[1], result))

  def dispatch(self, stage, block, expected, mask, dtype):
    layer = self.layer
    for name, count in self.counts:
      # The full decoder consumes the combined branch in a second residual add.
      if name == "add" and "logits" in expected:
        count += 1
      if len(self.calls[name]) < count:
        raise ValueError(f"{stage}: missing MoE {name}")
      if len(self.calls[name]) > count:
        raise NumericalConflict(f"{stage}: extra MoE {name}")

    def exact(role, value, target):
      if value.dtype != target.dtype or not torch.equal(value, target):
        raise NumericalConflict(f"{stage}.{role}: misaligned expert dispatch")

    x, logits = self.calls["projection"][0]
    exact(f"router_logits_{layer}", self.calls["router"][0], logits)
    batch, length, k = expected[f"expert_ids_{layer}"].shape
    valid = mask[:, -length:].bool()
    if valid.shape != (batch, length):
      raise ValueError(f"{stage}: invalid query mask")
    group_ids, chosen, weights = check_router(
      stage, block, x, logits, self.calls["topk"], valid=valid.flatten(), layer=layer
    )
    tokens = batch * length
    if chosen.shape != (tokens, k) or logits.shape != (tokens, block.config.n_routed_experts):
      raise NumericalConflict(f"{stage}.router_logits_{layer}: wrong routing geometry")
    ids, order = chosen.sort(-1)
    for i, name in enumerate(("gate_up_proj", "down_proj")):
      indices = self.calls["index"][i]
      if len(indices) != 1 or not isinstance(indices[0], Tensor):
        raise NumericalConflict(f"{stage}.{name}: wrong index operands")
      exact(f"{name}.ids", indices[0], chosen.flatten())
      matrix, _, _ = self.calls["bmm"][i]
      exact(f"{name}.matrix", matrix, getattr(block.experts, name)[chosen.flatten()].to(dtype))

    # The gate/up product repeats the router's tokens. The down product consumes
    # the gated features in the same slots, before any weighted reduction.
    (_, repeated, packed), (_, activated, down) = self.calls["bmm"]
    exact("gate_up_proj.input", repeated, x.to(dtype).repeat_interleave(k, 0).unsqueeze(-1))
    gate, up = packed.squeeze(-1).chunk(2, -1)
    exact("down_proj.input", activated, (F.silu(gate) * up).unsqueeze(-1))
    projected, scales = self.calls["scale"][0]
    exact(f"selected_{layer}", projected, down.squeeze(-1).unflatten(0, (tokens, k)))
    exact(f"expert_weights_{layer}", scales, weights.unsqueeze(-1))
    weighted, reduced = self.calls["reduce"][0]
    exact(f"weighted_{layer}", weighted, projected * scales)
    exact(f"sum_{layer}", reduced, weighted.sum(1))
    routed, shared, combined = self.calls["add"][0]
    exact(f"routed_{layer}", routed, reduced.to(dtype).unflatten(0, (batch, length)))
    exact(f"shared_{layer}", shared, self.calls["shared"][-1])
    exact(f"moe_{layer}", combined, routed + shared)
    if "logits" in expected:
      exact(f"residual_{layer}", self.calls["add"][1][1], combined)
    selected = projected.gather(1, order.unsqueeze(-1).expand_as(projected))
    observed = {
      f"group_ids_{layer}": group_ids,
      f"expert_ids_{layer}": ids,
      f"router_logits_{layer}": logits,
      f"expert_weights_{layer}": scales.squeeze(-1).gather(1, order),
      f"selected_{layer}": selected.flatten(1),
      f"routed_{layer}": routed.flatten(0, 1),
      f"shared_{layer}": shared.flatten(0, 1),
      f"moe_{layer}": combined.flatten(0, 1),
    }
    return {k: v.unflatten(0, (batch, length)) for k, v in observed.items()}

  def errors(self, stage, block, expected, mask, dtype) -> dict:
    layer = self.layer
    observed = self.dispatch(stage, block, expected, mask, dtype)
    compare_tokens(
      f"{stage}.group_ids_{layer}",
      observed[f"group_ids_{layer}"],
      expected[f"group_ids_{layer}"],
      mask,
      dtype,
    )
    return {
      f"{stage}.{name}": compare_tokens(f"{stage}.{name}", actual, expected[name], mask, dtype)
      for name, actual in observed.items()
      if name != f"group_ids_{layer}"
    }


class ExportAttention(TorchFunctionMode):
  """Observe the live ATen boundary, excluding export's fake tensor execution."""

  def __init__(self):
    super().__init__()
    self.calls = []
    self.latent_reads = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    options = kwargs or {}
    result = func(*args, **options)
    if func is torch.ops.aten.linear.default and args[0].ndim == 4 and not is_fake(args[0]):
      # These MLA fixtures project one [batch, 1, tokens, rank] cache before each SDPA.
      self.latent_reads.append((len(self.calls), args[0].clone()))
    if func is torch.ops.aten.scaled_dot_product_attention.default and not is_fake(args[0]):
      self.calls.append((args, options, result))
    return result

  def errors(self, stage, expected, mask, dtype, layers, *, gain=1.0):
    if len(self.calls) < layers:
      raise ValueError(f"{stage}: missing SDPA call")
    if len(self.calls) > layers:
      raise NumericalConflict(f"{stage}: extra SDPA call")
    errors = {}
    for i, (args, options, result) in enumerate(self.calls):
      name = f"sdpa_{i}"
      width = expected[f"{name}.query"].size(-1)
      if options.get("scale") != width**-0.5 * gain * gain:
        raise NumericalConflict(f"{stage}.{name}.scale: unexpected attention scale")
      if len(args) > 4 or options.keys() - {"scale"}:
        raise NumericalConflict(f"{stage}.{name}: unexpected SDPA options")
      visible = expected[f"probabilities_{i}"][:, :1] > 0
      valid = mask[:, -visible.size(-2) :].bool()
      if (
        len(args) != 4
        or not isinstance(args[3], Tensor)
        or args[3].dtype != torch.bool
        or args[3].shape != visible.shape
        or not torch.equal(args[3][:, 0][valid], visible[:, 0][valid])
      ):
        raise NumericalConflict(f"{stage}.{name}.mask: wrong visible keys")
      for role, value in zip(
        ("query", "key", "value", "context"), (*args[:3], result), strict=True
      ):
        key = f"{name}.{role}"
        field = f"{stage}.{key}"
        target = expected[key]
        if (
          role in ("query", "key")
          and f"k_rope_{i}" in expected
          and isinstance(value, Tensor)
          and value.shape == target.shape
        ):
          # The shared rotary cache defines the trailing block of each expanded head.
          split = width - expected[f"k_rope_{i}"].size(-1)
          for block, channels in (("nope", slice(None, split)), ("rope", slice(split, None))):
            port = f"{field}_{block}"
            errors[port] = compare_tokens(
              port, value[..., channels], target[..., channels], mask, dtype
            )
        else:
          errors[field] = compare_tokens(field, value, target, mask, dtype)
        cache = f"{role}_{i}"
        if role in ("key", "value") and cache in expected:
          # Grouped heads repeat the same physical KV, even behind the mask.
          copies = target.size(1) // expected[cache].size(1)
          if not torch.equal(value, value[:, ::copies].repeat_interleave(copies, dim=1)):
            raise NumericalConflict(f"{field}: inconsistent head copies")
    return errors

  def check_cache(self, stage, history, results):
    """A single-token decode consumes the whole past before sliding eviction."""
    if "kv_latent_0" in history:
      if len(self.latent_reads) < len(self.calls):
        raise ValueError(f"{stage}: missing latent read")
      if [i for i, _ in self.latent_reads] != list(range(len(self.calls))):
        raise NumericalConflict(f"{stage}: unexpected latent reads")
    for i, (args, _, _) in enumerate(self.calls):
      if f"k_rope_{i}" in history:
        # Latents are read before projection. The rotary key reaches all heads unchanged.
        latent = self.latent_reads[i][1]
        if latent.shape != results[f"present_kv_latent_{i}"].shape:
          raise NumericalConflict(f"{stage}.sdpa_{i}.kv_latent: wrong shape")
        keys = args[1][..., -history[f"k_rope_{i}"].size(-1) :]
        for role, port, read in (("kv_latent", "kv_latent", latent), ("k_rope", "key_rope", keys)):
          name = f"{role}_{i}"
          past = history[name]
          present = results[f"present_{name}"]
          if read.dtype != past.dtype:
            raise NumericalConflict(f"{stage}.sdpa_{i}.{port}: wrong dtype")
          if not torch.equal(read[:, :, :-1], past.expand(-1, read.size(1), -1, -1)):
            raise NumericalConflict(f"{stage}.sdpa_{i}.{port}: changed history")
          if not torch.equal(present[:, :, :-1], past):
            raise NumericalConflict(f"{stage}.present_{name}: changed history")
          if not torch.equal(read, present.expand(-1, read.size(1), -1, -1)):
            raise NumericalConflict(f"{stage}.present_{name}: wrong cache suffix")
        continue
      for role, expanded in zip(("key", "value"), args[1:3], strict=True):
        name = f"{role}_{i}"
        past = history[name]
        present = results[f"present_{name}"]
        copies = expanded.size(1) // past.size(1)
        heads = expanded[:, ::copies]
        if not torch.equal(heads[:, :, :-1], past):
          raise NumericalConflict(f"{stage}.sdpa_{i}.{role}: changed history")
        if not torch.equal(present, heads[:, :, -present.size(-2) :]):
          raise NumericalConflict(f"{stage}.present_{name}: wrong cache suffix")


def sdpa_fields(case: str, chunks: tuple[int, ...]) -> set[str]:
  """Required observations for the two-layer fixtures, independent of recorder output."""
  mla = case.partition("_yarn")[0] in DENSE_MLA or case in ROUTED_MLA
  cache = ("kv_latent", "k_rope") if mla else ("key", "value")
  operands = ("query_nope", "query_rope", "key_nope", "key_rope") if mla else ("query", "key")
  fields = set()
  for step in range(len(chunks) + 1):
    stage = f"decode.{step}" if step else "prefill"
    exported = len(chunks) == 2 or step > len(chunks) - 2
    names = {"logits"}
    for layer in range(2):
      if exported:
        names.update(f"sdpa_{layer}.{port}" for port in (*operands, "value", "context"))
        if step:
          names.update(f"present_{role}_{layer}" for role in cache)
      else:
        names.update(f"{role}_{layer}" for role in (*cache, "probabilities"))
        if mla:
          names.update((f"expanded_key_{layer}", f"expanded_value_{layer}"))
    if case in ROUTED_MLA:
      names.update(
        ("router_logits_1", "expert_ids_1", "expert_weights_1", "routed_1", "shared_1", "moe_1")
      )
      if exported:
        names.add("selected_1")
    fields.update(f"{stage}.{name}" for name in names)
  return fields


def sdpa_bounds(case: str, dtype: torch.dtype, field: str) -> tuple[float, float]:
  """Return maximum absolute and relative L2 errors in the units of the observation."""
  absolute, relative = SDPA_LIMITS[case][dtype]
  if "kv_latent_" in field:
    absolute, relative = 8, 2
  elif case in ("qwen3", "qwen3_window") and field.endswith((".query", ".key", "key_0", "key_1")):
    absolute, relative = (16 if dtype == torch.bfloat16 else 8), 2
  elif field.endswith((".selected_1", ".shared_1", ".routed_1", ".moe_1")):
    absolute = 1 / 32 if case == "moe_raw" and dtype == torch.float16 else 1 / 64
    relative = 4
  eps = torch.finfo(dtype).eps
  return absolute * eps, relative * eps


def check_sdpa_measurement(case: str, dtype: torch.dtype, field: str, row: float | dict):
  if field.endswith(".expert_ids_1"):
    # A zero marker represents an exact comparison at dispatch.
    if type(row) is not float or not math.isfinite(row):
      raise ValueError(f"{field}: unavailable exact comparison")
    if row != 0.0:
      raise NumericalConflict(f"{field}: expected exact expert IDs")
    return
  router = field.endswith((".router_logits_1", ".expert_weights_1"))
  check_float_measurement(
    field, row, torch.float32 if router else dtype, sdpa_bounds(case, dtype, field)
  )


def check_float_measurement(
  field: str, row: float | dict, dtype: torch.dtype, bounds: tuple[float, float] | None
):
  if not isinstance(row, dict) or row.keys() != {"absolute", "relative", "device", "dtype"}:
    raise ValueError(f"{field}: malformed measurement")
  for key in ("absolute", "relative"):
    value = row[key]
    if type(value) is not float or not math.isfinite(value) or value < 0:
      raise ValueError(f"{field}: invalid {key} error")
  if row["device"] != "cpu" or row["dtype"] != str(dtype):
    raise NumericalConflict(f"{field}: unexpected measurement device or dtype")
  if bounds is not None and (row["absolute"] > bounds[0] or row["relative"] > bounds[1]):
    raise NumericalConflict(
      f"{field}: absolute error {row['absolute']:.6g}, relative L2 {row['relative']:.6g}"
    )


def check_routed_state(stage: str, live, model, *, meta: bool):
  # assign=True can silently replace the prepared weight and buffer precision.
  phase = "meta" if meta else "assigned"
  for buffers in (False, True):
    actual = dict(live.named_buffers() if buffers else live.named_parameters())
    reference = dict(model.named_buffers() if buffers else model.named_parameters())
    for name in sorted(actual.keys() | reference.keys()):
      if name not in actual or name not in reference:
        raise ValueError(f"{stage}.{phase}.{name}: missing state")
      value, source = actual[name], reference[name]
      dtype = source.dtype
      if meta and source.is_floating_point():
        dtype = torch.float32 if buffers else model.dtype
      if value.is_meta != meta or value.shape != source.shape or value.dtype != dtype:
        raise NumericalConflict(f"{stage}.{phase}.{name}: expected {source.shape} {dtype}")


def prepare_export(case: str, model, stage: str, batch: int, prefix: int, past: int):
  prepared = prepare_meta_model(
    config(case),
    mode="decode" if stage != "prefill" else "prefill",
    batch_size=batch,
    seq_len=prefix,
    cache_len=past,
    fold_layers=False,
    dtype_override=str(model.dtype).removeprefix("torch."),
  )
  # Preserve the selected model class and export backends, including batched MoE.
  live = prepared.wrapper.get_submodule("m")
  if not isinstance(live, PreTrainedModel) or type(live) is not type(model):
    raise NumericalConflict(f"{stage}: wrong decoder class")
  if live.config._attn_implementation != "sdpa":
    raise ValueError(f"{stage}: unavailable SDPA decoder")
  if case in ROUTED_INDEX:
    check_routed_state(stage, live, model, meta=True)
    for cfg in (model.config, live.config):
      if cfg.mlp_layer_types != list(ROUTED_INDEX[case][1]):
        raise NumericalConflict(f"{stage}: wrong mlp_layer_types")
  if case in (*ROUTED_MLA, *ROUTED_INDEX) and live.config._experts_implementation != "batched_mm":
    raise ValueError(f"{stage}: unavailable batched experts")
  if case == "llama3_scaled" or "_yarn" in case:
    # A later whole-model cast can legitimately change the replay grid.
    bins = 64 if case == "llama3_scaled" else 4
    if case.endswith("_yarn_wide"):
      bins = 32
      sizes = (
        ("q_lora_rank", 20),
        ("kv_lora_rank", 12),
        ("qk_head_dim", 192),
        ("qk_nope_head_dim", 128),
        ("qk_rope_head_dim", 64),
        ("v_head_dim", 128),
      )
      if case in INDEX_BUDGETS:
        sizes += (
          ("index_n_heads", 64),
          ("index_head_dim", 128),
          ("index_topk", INDEX_BUDGETS[case]),
        )
      for name, size in sizes:
        for cfg in (model.config, live.config):
          value = getattr(cfg, name, None)
          if value is None:
            raise ValueError(f"{stage}.{name}: missing MLA dimension")
          if type(value) is not int or value != size:
            raise NumericalConflict(f"{stage}.{name}: expected {size}, got {value}")
    grid = dict(live.named_buffers()).get("model.rotary_emb.inv_freq")
    if grid is None:
      raise ValueError(f"{stage}.rope: missing meta grid")
    if not grid.is_meta or grid.dtype != torch.float32 or grid.shape != (bins,):
      raise NumericalConflict(f"{stage}.rope: wrong meta grid")
  live.load_state_dict(deepcopy(model.state_dict()), assign=True)
  for name, buffer in live.named_buffers():
    if buffer.is_meta:
      owner, _, attr = name.rpartition(".")
      live.get_submodule(owner).register_buffer(
        attr, model.get_buffer(name).clone(), persistent=False
      )
  if case in ROUTED_INDEX:
    check_routed_state(stage, live, model, meta=False)
  return prepared


@torch.no_grad()
def check_export(
  case: str,
  prefix: int,
  chunks: tuple[int, ...] = (1, 1),
  *,
  seed: int = 609,
  dtype: torch.dtype = torch.float32,
) -> dict:
  """Check FP32 exports or calibrated low precision requests."""
  if chunks[-2:] != (1, 1) or min(prefix, *chunks) <= 0:
    raise ValueError("expected positive lengths ending in two single-token exports")
  low = dtype != torch.float32
  if low and dtype not in SDPA_LIMITS.get(case, {}):
    raise ValueError(f"unsupported SDPA precision fixture {case} {dtype}")
  if low and (prefix, chunks) not in SDPA_REQUESTS:
    raise ValueError(f"uncalibrated SDPA request {prefix} {chunks}")
  model, ids = fixture(case, prefix, sum(chunks), seed)
  weights = deepcopy(model).double()
  model.to(dtype)
  mask, positions = layout(case, ids)
  native = chunks[:-2]
  if native:
    errors, history = eager_prefix(
      model, weights, ids, mask, positions, (prefix, *native), dtype=dtype
    )
  else:
    # The exported prefill has no position input. Vary both decode rows.
    positions = torch.arange(ids.size(1)).repeat(ids.size(0), 1)
    positions[:, prefix:] += torch.tensor([[1], [4]])
    errors, history = {}, {}
  for offset in range(1 if native else 0, 3):
    step = len(native) + offset
    end = prefix + sum(native) + offset
    start = end - 1 if step else 0
    stage = f"decode.{step}" if step else "prefill"
    expected = reference(
      weights, ids[:, :end], mask[:, :end], positions[:, :end], start, include_sdpa=low
    )
    states = cache_states(expected)
    prepared = prepare_export(case, model, stage, ids.size(0), prefix, end - 1)

    inputs = {"input_ids": ids[:, start:end], "attention_mask": mask[:, :end]}
    targets = {}
    if step:
      inputs["position_ids"] = positions[:, start:end]
      inputs.update({f"past_{k}": v for k, v in history.items()})
      targets.update({f"present_{k}": v for k, v in states.items()})
    targets["logits"] = expected["logits"]
    with ExitStack() as stack:
      attention = stack.enter_context(ExportAttention()) if low else None
      route = stack.enter_context(ExportMixture()) if low and case in ROUTED_MLA else None
      outputs = replay_program(prepared, inputs, stage, model.config.vocab_size)
    if route is not None:
      errors.update(route.errors(stage, model.model.layers[1].mlp, expected, mask[:, :end], dtype))
    if attention is not None:
      errors.update(
        attention.errors(stage, expected, mask[:, :end], dtype, model.config.num_hidden_layers)
      )
    values = outputs if isinstance(outputs, tuple) else (outputs,)
    if (
      len(values) != len(targets)
      or len(prepared.output_names) != len(values)
      or set(prepared.output_names) != set(targets)
    ):
      raise NumericalConflict(f"{stage}.outputs: unexpected names or count")
    results = dict(zip(prepared.output_names, values, strict=True))
    # Expanded K/V expose a bad read before the same error reaches the returned cache.
    cache_observer = attention if history else None
    for name, target in targets.items():
      field = f"{stage}.{name}"
      errors[field] = compare_tokens(field, results[name], target, mask[:, :end], dtype)
      # Only the final token is new. A sliding cache keeps a suffix of the past,
      # including masked slots excluded from the numerical comparison above.
      if cache_observer is None and name.startswith("present_"):
        past = history[name.removeprefix("present_")]
        kept = target.size(-2) - 1
        if kept and not torch.equal(results[name][:, :, :-1], past[:, :, -kept:]):
          raise NumericalConflict(f"{field}: changed history")
    if cache_observer is not None:
      cache_observer.check_cache(stage, history, results)
    # Only a logits-only exported prefill needs a reference-derived history.
    history = {k: results[f"present_{k}"] if step else v.to(dtype) for k, v in states.items()}
  if low:
    required = sdpa_fields(case, chunks)
    if extra := errors.keys() - required:
      raise NumericalConflict(f"{min(extra)}: unexpected SDPA measurement")
    if missing := required - errors.keys():
      raise ValueError(f"{min(missing)}: missing SDPA measurement")
    for field, row in errors.items():
      check_sdpa_measurement(case, dtype, field, row)
  return errors


def t5_reference(
  model, ids: Tensor, memory: Tensor, *, stages: dict[str, Tensor] | None = None
) -> tuple[Tensor, dict[str, Tensor]]:
  """Full-prefix FP64 T5 decoder. Use only input tensors, configuration and parameter values."""
  import math

  cfg, decoder = model.config, model.get_decoder()
  states = {}
  bins, limit = cfg.relative_attention_num_buckets, cfg.relative_attention_max_distance
  exact = bins // 2
  length = ids.size(1)

  def observe(name, x):
    if stages is not None:
      stages[name] = x
    return x

  # Enumerate distances independently of the exported vectorized kernel.
  def bucket(distance):
    if distance < exact:
      return distance
    part = math.log(distance / exact, limit / exact)
    return min(bins - 1, exact + int(part * (bins - exact)))

  index = torch.tensor([[bucket(max(i - j, 0)) for j in range(length)] for i in range(length)])
  future = torch.ones(length, length, dtype=torch.bool).triu(1)

  def norm(layer, x):
    return rms(x, cfg.layer_norm_epsilon) * layer.layer_norm.weight

  def heads(layer, x):
    return project(layer, x).unflatten(-1, (cfg.num_heads, cfg.d_kv)).transpose(1, 2)

  def attention(layer, x, source, i, cross):
    prefix = "cross_" if cross else ""
    q = heads(layer.q, x)
    k = states[f"{prefix}key_{i}"] = heads(layer.k, source)
    v = states[f"{prefix}value_{i}"] = heads(layer.v, source)
    scores = q @ k.transpose(-1, -2)
    if not cross:
      owner = i if cfg.model_type == "umt5" else 0
      bias = decoder.block[owner].layer[0].SelfAttention.relative_attention_bias.weight
      scores = (scores + bias[index].movedim(-1, 0)).masked_fill(future, -torch.inf)
    output = scores.softmax(-1) @ v
    return project(layer.o, output.transpose(1, 2).flatten(2))

  x = observe("decoder.embed_tokens", decoder.embed_tokens.weight[ids])
  for i, block in enumerate(decoder.block):
    self_layer, cross_layer, ffn = block.layer
    prefix = f"decoder.block.{i}.layer"
    y = observe(f"{prefix}.0.layer_norm", norm(self_layer, x))
    branch = observe(
      f"{prefix}.0.SelfAttention.o", attention(self_layer.SelfAttention, y, y, i, False)
    )
    x = observe(f"{prefix}.0", x + branch)
    y = observe(f"{prefix}.1.layer_norm", norm(cross_layer, x))
    branch = observe(
      f"{prefix}.1.EncDecAttention.o", attention(cross_layer.EncDecAttention, y, memory, i, True)
    )
    x = observe(f"{prefix}.1", x + branch)
    z = observe(f"{prefix}.2.layer_norm", norm(ffn, x))
    dense = ffn.DenseReluDense
    if cfg.is_gated_act and cfg.dense_act_fn == "gelu_new":
      act = F.gelu(project(dense.wi_0, z), approximate="tanh") * project(dense.wi_1, z)
    elif not cfg.is_gated_act and cfg.dense_act_fn == "relu":
      act = F.relu(project(dense.wi, z))
    else:
      raise ValueError("Unsupported T5 reference activation")
    branch = observe(f"{prefix}.2.DenseReluDense.wo", project(dense.wo, act))
    x = observe(f"{prefix}.2", x + branch)
  x = observe(
    "decoder.final_layer_norm", rms(x, cfg.layer_norm_epsilon) * decoder.final_layer_norm.weight
  )
  if cfg.model_type != "mt5" and cfg.scale_decoder_outputs:
    x = x / math.sqrt(cfg.d_model)
  return observe("lm_head", project(model.lm_head, x)), states


def mt5_stages(weights, ids, memory, logits, *, model=None, cache=False, program=None, args=()):
  """Locate raw deviations without using rounded normalized logits to recover raw values."""
  reference: dict[str, Tensor] = {}
  t5_reference(weights, ids, memory.double(), stages=reference)
  actual: dict[str, Tensor] = {}
  if model is not None:
    with ExitStack() as hooks:
      for name in reference:

        def capture(module, inputs, output, key=name):
          actual[key] = output[0] if isinstance(output, tuple) else output

        hooks.enter_context(model.get_submodule(name).register_forward_hook(capture))
      model(encoder_outputs=(memory,), decoder_input_ids=ids, use_cache=cache)
  else:
    assert program is not None

    class Capture(torch.fx.Interpreter):
      def run_node(self, n):
        result = super().run_node(n)
        stack = n.meta.get("nn_module_stack")
        if stack and n.op == "call_function":
          # The last operation owned directly by each selected module is its output.
          key = next(reversed(stack.values()))[0].removeprefix("m.")
          if key in reference:
            actual[key] = result
        return result

    Capture(program).run(*args)
  assert actual.keys() == reference.keys() and torch.equal(actual["lm_head"], logits)
  rows = {}
  for key, target in reference.items():
    value = actual[key]
    target = target[:, -logits.size(1) :]
    assert value.shape == target.shape and value.dtype == torch.float32
    delta = (value.double() - target).abs()
    assert torch.isfinite(delta).all()
    failures = delta > 2e-6 + 2e-5 * target.abs()
    rows[key] = {"max": delta.max().item(), "failures": failures.nonzero().tolist()}
    if key == "lm_head":
      # Hold the computed hidden state fixed to isolate FP32 head rounding.
      projected = project(weights.lm_head, actual["decoder.final_layer_norm"].double())
      unit = weights.config.d_model**0.5
      normalized = compare(key, logits / unit, target / unit)
      rows[key].update(
        normalized_max=normalized,
        propagated=(projected - target)[failures].tolist(),
        head_roundoff=(logits.double() - projected)[failures].tolist(),
      )
  return rows


def precision_error(value: Tensor, target: Tensor, field: str = "precision") -> dict:
  assert value.shape == target.shape and target.dtype == torch.float64
  error = value.double() - target
  norm = target.norm()
  if not torch.isfinite(error).all() or not torch.isfinite(norm) or norm == 0:
    raise ValueError(f"{field}: undefined relative L2 error")
  return {
    "device": str(value.device),
    "dtype": str(value.dtype),
    "absolute": error.abs().max().item(),
    "relative": (error.norm() / norm).item(),
  }


def bamba_reference(weights, ids: Tensor, start: int) -> dict[str, Tensor]:
  from recurrent_numerics import grouped

  states = {}
  x = weights.model.embed_tokens.weight[ids]
  eps = weights.config.rms_norm_eps
  positions = torch.arange(ids.size(1)).expand_as(ids)
  allowed = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).tril()

  def heads(linear):
    return project(linear, normalized).unflatten(-1, (4, 16)).transpose(1, 2)

  def rotary(linear):
    first, rest = heads(linear).chunk(2, -1)
    return torch.cat((rotate(first, positions, 10000.0), rest), -1)

  for i, layer in enumerate(weights.model.layers):
    normalized = rms(x, eps) * layer.input_layernorm.weight
    if i in (0, 2):
      y, states[f"conv_{i}"], states[f"recurrent_{i}"] = grouped(layer.mamba, normalized)
    else:
      attn = layer.self_attn
      key = states[f"key_{i}"] = rotary(attn.k_proj)
      value = states[f"value_{i}"] = heads(attn.v_proj)
      output, _ = attend(rotary(attn.q_proj), key, value, allowed)
      y = project(attn.o_proj, output)
    x = x + y
    x = x + dense(layer.feed_forward, rms(x, eps) * layer.pre_ff_layernorm.weight)
  final = rms(x[:, start:], eps) * weights.model.final_layernorm.weight
  states["logits"] = project(weights.lm_head, final)
  return states


@torch.no_grad()
def greedy_boundary(case: str, *, reverse: bool = False) -> dict:
  """Check the native greedy loop against unpadded histories, then consume its last token."""
  from recurrent_numerics import native_states, tiny_config

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(718)
    cfg = tiny_config(case) if case == "bamba" else config(case)
    cfg.max_position_embeddings = 8
    cfg.pad_token_id, cfg.eos_token_id = 0, None
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval().float()
    if case == "qwen2":
      randomize_qwen2_bias(model)
    if case == "bamba":
      for i in (0, 2):
        mixer = model.model.layers[i].mamba
        mixer.dt_bias.uniform_(-2, 0)
        mixer.conv1d.weight.uniform_(-0.5, 0.5)
  weights = deepcopy(model).double()
  ids = torch.tensor([[0, 0, 11], [14, 25, 36]])
  if reverse:
    ids = ids.flip(0)
  padding = [2, 0] if not reverse else [0, 2]
  rotations = []
  frames = []
  stages = ["prefill", *(f"decode.{i}" for i in range(1, 5)), "boundary"]
  windowed = {
    f"{role}_{i}"
    for i in range(cfg.num_hidden_layers)
    if sliding_layer(cfg, i)
    for role in ("key", "value")
  }

  def rotary(module, args, kwargs, out):
    pos = args[1] if len(args) > 1 else kwargs.get("position_ids")
    if pos is not None:
      rotations.append(pos.clone())

  def capture(module, args, out):
    step = len(frames)
    if step >= len(stages):
      raise NumericalConflict("extra generation step")
    if out.cache is None:
      raise ValueError("missing generation cache")
    if out.logits.shape[:2] != (2, 1):
      raise NumericalConflict("unexpected greedy logits layout")
    states = {}
    # A malformed cache can break the next forward before the replay is available.
    for key, value in native_states(out).items():
      if value is None:
        raise ValueError(f"{stages[step]}.{key}: missing cache tensor")
      if value.size(0) != 2:
        raise NumericalConflict(f"{stages[step]}.{key}: wrong cache batch")
      if key.startswith(("key_", "value_")):
        retained = 3 + step
        if key in windowed:
          retained = min(retained, cfg.sliding_window - 1)
        if value.size(-2) != retained:
          raise NumericalConflict(f"{stages[step]}.{key}: wrong cache length")
      states[key] = value.clone()
    frames.append((out.logits[:, -1:].clone(), states, out.cache))

  with (
    model.model.rotary_emb.register_forward_hook(rotary, with_kwargs=True),
    model.register_forward_hook(capture),
  ):
    mask = ids.ne(0).long()
    seq = model.generate(
      input_ids=ids.clone(),
      attention_mask=mask.clone(),
      max_new_tokens=5,
      do_sample=False,
      use_cache=True,
    )
    if len(frames) != 5 or seq.shape != (2, 8) or not torch.equal(seq[:, :3], ids):
      raise NumericalConflict("unexpected greedy prompt or step count")
    # generate returns the last prediction before it enters the cache.
    mask = F.pad(mask, (0, 5), value=1)
    model(
      input_ids=seq[:, -1:],
      attention_mask=mask,
      position_ids=mask.sum(1, keepdim=True) - 1,
      cache=frames[-1][2],
      use_cache=True,
    )
  if len(frames) != 6 or len(rotations) != 6:
    raise ValueError("missing step or rotary positions")

  errors, positions, full, window = {}, [], [], []
  for step, ((logits, states, _), pos) in enumerate(zip(frames, rotations, strict=True)):
    stage = stages[step]
    length = 3 + step
    if pos.shape != (2, 1 if step else 3) or pos.dtype != torch.long:
      raise NumericalConflict(f"{stage}.positions: invalid layout")
    positions.append(pos[:, -1].tolist())
    for row, pad in enumerate(padding):
      prefix = seq[row : row + 1, pad:length]
      index = torch.arange(prefix.size(1))[None]
      field = f"{stage}.row{row}"
      if not torch.equal(pos[row, 0 if step else pad :], index[0, -1 if step else 0 :]):
        raise NumericalConflict(f"{field}.positions: discontinuous rotary input")
      if case == "bamba":
        expected = bamba_reference(weights, prefix, prefix.size(1) - 1)
      else:
        terms = reference(weights, prefix, torch.ones_like(prefix), index, prefix.size(1) - 1)
        expected = {**cache_states(terms), "logits": terms["logits"]}
      expected_states = expected.keys() - {"logits"}
      if missing := expected_states - states.keys():
        raise ValueError(f"{field}: missing cache states {sorted(missing)}")
      if extra := states.keys() - expected_states:
        raise NumericalConflict(f"{field}: unexpected cache states {sorted(extra)}")
      for key, value in states.items():
        actual, target = value[row : row + 1], expected[key]
        if key.startswith(("key_", "value_")):
          # Only the physical left pads are absent from the isolated row.
          actual = actual[:, :, -target.size(-2) :]
        name = f"{field}.{key}"
        errors[name] = compare(name, actual, target)
      name = f"{field}.logits"
      errors[name] = compare(name, logits[row : row + 1], expected["logits"])
      if step < 5 and seq[row, length] != expected["logits"].argmax(-1).item():
        raise NumericalConflict(f"{field}.token: unexpected greedy choice")
    if "key_1" not in windowed:
      full.append(states["key_1"].size(-2))
    if "key_0" in windowed:
      window.append(states["key_0"].size(-2))
  return {
    "tokens": seq.tolist(),
    "positions": positions,
    "full_lengths": full,
    "window_lengths": window,
    "errors": errors,
  }


@torch.no_grad()
def causal_precision(
  case: str, seed: int, dtype: torch.dtype, *, erase: bool | str = False, implicit=False
) -> dict:
  from recurrent_numerics import native_states, tiny_config
  from torch.utils._python_dispatch import TorchDispatchMode

  padded = case == "qwen3_window" or case in PADDED
  routed = case in ROUTED_MLA
  check_queries = case != "bamba"
  products: list[tuple[Tensor, Tensor, Tensor]] = []
  softmaxes: list[tuple[Tensor, Tensor]] = []

  class Observe(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      result = func(*args, **(kwargs or {}))
      name = func.overloadpacket.__name__
      if name in {"mm", "addmm", "bmm", "_softmax", "mean", "rsqrt"}:
        assert args[0].dtype == result.dtype and result.device.type == "cpu"
        if name == "addmm":
          assert args[1].dtype == args[2].dtype == result.dtype
        seen.setdefault(name, set()).add(str(result.dtype))
        # QK contracts over 12, 14 or 16 features. Probability × V contracts
        # over at most six tokens in this fixed 4 + 1 + 1 fixture.
        if name == "bmm" and check_queries and args[0].size(-1) == expected["query_0"].size(-1):
          products.append((args[0].clone(), args[1].clone(), result.clone()))
        if name == "_softmax" and check_queries:
          softmaxes.append((args[0].clone(), result.clone()))
      return result

  def record_attention(module, args, result):
    name = f"query_{module.layer_idx}"
    if not products:
      raise ValueError(f"{stage}.{name}: missing score product")
    if len(products) != 1 or name in observed:
      raise NumericalConflict(f"{stage}.{name}: duplicate score product")
    query, transposed_key, product = products.pop()
    if query.shape != expected[name].flatten(0, 1).shape:
      raise NumericalConflict(f"{stage}.{name}: unexpected query layout")
    observed[name] = query.unflatten(0, (ids.size(0), -1))
    if mla:
      key = f"expanded_key_{module.layer_idx}"
      if transposed_key.shape != expected[key].flatten(0, 1).transpose(1, 2).shape:
        raise NumericalConflict(f"{stage}.{key}: unexpected key layout")
      observed[key] = transposed_key.transpose(1, 2).unflatten(0, (ids.size(0), -1))

    field = f"probabilities_{module.layer_idx}"
    if not softmaxes:
      raise ValueError(f"{stage}.{field}: missing softmax")
    if len(softmaxes) != 1:
      raise NumericalConflict(f"{stage}.{field}: duplicate softmax")
    scores, probabilities = softmaxes.pop()
    target = terms[field]
    if scores.shape != target.shape or product.shape != target.flatten(0, 1).shape:
      raise NumericalConflict(f"{stage}.{field}: unexpected score layout")
    # In these short, finite fixtures FP64 probabilities are positive at
    # every permitted key. Padded queries can have no legal keys at all.
    valid = mask[:, None, start:end, None].bool()
    visible = valid & (target > 0)
    if probabilities[valid & (target == 0)].count_nonzero():
      raise NumericalConflict(f"{stage}.{field}: forbidden key has nonzero probability")
    # Scale in the product dtype before the eager softmax promotes to FP32.
    scaled = (product * expected[name].size(-1) ** -0.5).view_as(scores)
    if not torch.equal(scores[visible], scaled[visible].float()):
      raise NumericalConflict(f"{stage}.{field}: incorrect scaled scores")

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(seed)
    cfg = tiny_config(case) if case == "bamba" else config(case)
    mla = cfg.model_type in ("deepseek_v2", "deepseek_v3")
    if routed:
      cfg._experts_implementation = "eager"
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval().float()
    if model.config.model_type == "qwen2":
      randomize_qwen2_bias(model)
    if routed:
      # Guarantee an unambiguous selection across precision changes.
      bias = model.model.layers[1].mlp.gate.e_score_correction_bias
      bias.zero_()
      bias[[0, 1, 3]] = 2
    if case == "bamba":
      for i in (0, 2):
        mixer = model.model.layers[i].mamba
        mixer.dt_bias.uniform_(-2, 0)
        mixer.conv1d.weight.uniform_(-0.5, 0.5)
    ids = torch.randint(2, 127, (2, 6))
  weights = deepcopy(model).double()
  model.to(dtype)
  mask, pos = layout(case, ids)
  cache = None
  rows, operators, positions = {}, {}, []

  def rotary(module, args, kwargs):
    ids = args[1] if len(args) > 1 else kwargs["position_ids"]
    positions.append(ids.tolist())

  with ExitStack() as stack:
    stack.enter_context(model.model.rotary_emb.register_forward_pre_hook(rotary, with_kwargs=True))
    if mla and erase in ("query_nope", "query_rope"):
      attn = model.model.layers[0].self_attn
      projection = attn.q_proj if cfg.q_lora_rank is None else attn.q_b_proj

      def erase_channels(module, args, output):
        # Each head owns both blocks. Erase before rotation and preserve its sibling.
        heads = output.clone().unflatten(-1, (cfg.num_attention_heads, -1))
        split = cfg.qk_nope_head_dim
        block = heads[..., :split] if erase == "query_nope" else heads[..., split:]
        block.zero_()
        return heads.flatten(-2)

      stack.enter_context(projection.register_forward_hook(erase_channels))
    elif erase:
      first = model.model.layers[0]
      if isinstance(erase, str):
        if not check_queries or mla or erase not in ("query", "value"):
          raise ValueError(f"unsupported {case} projection {erase}")
        target = first.self_attn.q_proj if erase == "query" else first.self_attn.v_proj
      elif case == "bamba":
        target = first.mamba.in_proj
      elif mla:
        target = first.self_attn.kv_a_proj_with_mqa
      else:
        target = first.self_attn.k_proj
      stack.enter_context(
        target.register_forward_hook(lambda mod, args, out: torch.zeros_like(out))
      )
    for end, stage in enumerate(("prefill", "decode.1", "decode.2"), 4):
      start = end - 1 if cache is not None else 0
      prefix, tokens = ids[:, :end], ids[:, start:end]
      terms = {}
      if case == "bamba":
        expected = bamba_reference(weights, prefix, start)
      else:
        terms = reference(
          weights, prefix, mask[:, :end], pos[:, :end], start, include_queries=check_queries
        )
        expected = {**cache_states(terms), "logits": terms["logits"]}
        if check_queries:
          expected.update(
            {k: v for k, v in terms.items() if k.startswith(("query_", "expanded_key_"))}
          )
      seen = {}
      observed = {}
      with ExitStack() as hooks, Observe():
        if check_queries:
          for layer in model.model.layers:
            hooks.enter_context(layer.self_attn.register_forward_hook(record_attention))
        if routed:
          observe_mixture(hooks, model.model.layers[1].mlp, tokens, observed)
        supplied = {} if implicit else {"position_ids": pos[:, start:end].clone()}
        if padded:
          supplied["attention_mask"] = mask[:, :end].clone()
        out = model(input_ids=tokens, cache=cache, use_cache=True, **supplied)
      if routed:
        assert torch.equal(observed["dispatch"], terms["expert_ids_1"].flatten(0, 1))
      operators[stage] = {key: sorted(values) for key, values in seen.items()}
      cache = out.cache
      if cache is None:
        raise ValueError(f"{stage}: missing cache")
      actual = native_states(out)
      actual.update(
        {k: v for k, v in observed.items() if k.startswith(("query_", "expanded_key_"))}
      )
      if mla:
        for i in range(cfg.num_hidden_layers):
          for slot, role in (("key", "kv_latent"), ("value", "k_rope")):
            if f"{slot}_{i}" in actual:
              actual[f"{role}_{i}"] = actual.pop(f"{slot}_{i}")
      actual["logits"] = out.logits
      if extra := actual.keys() - expected.keys():
        raise NumericalConflict(f"{stage}: unexpected states {sorted(extra)}")
      for key, target in expected.items():
        value = actual.get(key)
        if value is None:
          raise ValueError(f"{stage}.{key}: missing measurement")
        if padded:
          value, target = valid_tokens(f"{stage}.{key}", value, target, mask[:, :end])
        if mla and key.startswith(("query_", "expanded_key_")):
          # The score scale uses the full width. Measure each channel block separately.
          split = cfg.qk_nope_head_dim
          role, index = key.rsplit("_", 1)
          rows[f"{stage}.{role}_nope_{index}"] = precision_error(
            value[..., :split], target[..., :split]
          )
          rows[f"{stage}.{role}_rope_{index}"] = precision_error(
            value[..., split:], target[..., split:]
          )
        else:
          rows[f"{stage}.{key}"] = precision_error(value, target)
  return {"errors": rows, "operators": operators, "positions": positions}


@torch.no_grad()
def t5_precision(cfg, seed, dtype, *, wrong_key=False):
  """Compare an eager cache chain to FP64 prefixes built from the original FP32 fixture."""
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers import AutoModelForSeq2SeqLM

  class Observe(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      result = func(*args, **(kwargs or {}))
      if func in expected_ops:
        seen.add(func)
        assert args[0].dtype == result.dtype == expected_ops[func], func
        assert result.device.type == "cpu"
      return result

  expected_ops = {
    torch.ops.aten.mm.default: dtype,
    torch.ops.aten.bmm.default: dtype,
    torch.ops.aten._softmax.default: dtype,
    torch.ops.aten.mean.dim: torch.float32,
    torch.ops.aten.rsqrt.default: torch.float32,
  }
  cfg._attn_implementation = "eager"
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(seed)
    model = AutoModelForSeq2SeqLM.from_config(cfg).eval()
    ids = torch.randint(4, 128, (2, 6))
    memory = torch.randn(2, 5, 32)
  weights = deepcopy(model).double()
  model.to(dtype)
  cache = None
  rows = {}
  with ExitStack() as hooks:
    if wrong_key:
      attn = model.get_decoder().block[0].layer[0].SelfAttention
      hooks.enter_context(attn.k.register_forward_hook(lambda module, args, out: attn.v(*args)))
    for end, stage in enumerate(("prefill", "decode.1", "decode.2"), 4):
      start = end - 1 if cache is not None else 0
      logits, expected = t5_reference(weights, ids[:, :end], memory.double())
      expected["logits"] = logits[:, start:]
      seen = set()
      with Observe():
        out = model(
          encoder_outputs=(memory.to(dtype),),
          decoder_input_ids=ids[:, start:end],
          cache=cache,
          use_cache=True,
        )
      assert seen == expected_ops.keys()
      cache = out.cache
      actual = {"logits": out.logits}
      for prefix, bank in (
        ("", cache.self_attention_cache),
        ("cross_", cache.cross_attention_cache),
      ):
        for i, layer in enumerate(bank.layers):
          actual[f"{prefix}key_{i}"] = layer.keys
          actual[f"{prefix}value_{i}"] = layer.values
      assert actual.keys() == expected.keys()
      for name, target in expected.items():
        value = actual[name]
        assert value.dtype == dtype
        rows[f"{stage}.{name}"] = precision_error(value, target)
  return rows


def seq2seq_reference(model, ids: Tensor, memory: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
  """Recompute synthetic decoders in FP64 without caches or SDPA."""
  if model.config.model_type in ("t5", "mt5", "umt5", "longt5"):
    return t5_reference(model, ids, memory)
  decoder = model.get_decoder()
  heads, hidden = model.config.decoder_attention_heads, model.config.d_model
  width = hidden // heads
  states = {}

  def norm(layer, x):
    return F.layer_norm(x, (hidden,), layer.weight, layer.bias, eps=1e-5)

  def split(layer, x):
    return project(layer, x).unflatten(-1, (heads, width)).movedim(2, 1)

  def attention(layer, x, context, prefix, i):
    q = split(layer.q_proj, x)
    k = states[f"{prefix}key_{i}"] = split(layer.k_proj, context)
    v = states[f"{prefix}value_{i}"] = split(layer.v_proj, context)
    scores = (q @ k.transpose(-1, -2)) / width**0.5
    if not prefix:
      future = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).triu(1)
      scores = scores.masked_fill(future, -torch.inf)
    mixed = scores.softmax(-1) @ v
    return project(layer.out_proj, mixed.movedim(1, 2).flatten(2))

  if model.config.model_type == "bart":
    tokens = decoder.embed_tokens.weight[ids]
    if model.config.scale_embedding:
      tokens = tokens * hidden**0.5
    x = norm(
      decoder.layernorm_embedding, tokens + decoder.embed_positions.weight[2 : 2 + ids.size(1)]
    )
    for i, layer in enumerate(decoder.layers):
      x = norm(layer.self_attn_layer_norm, x + attention(layer.self_attn, x, x, "", i))
      x = norm(
        layer.encoder_attn_layer_norm, x + attention(layer.encoder_attn, x, memory, "cross_", i)
      )
      x = norm(layer.final_layer_norm, x + project(layer.fc2, F.gelu(project(layer.fc1, x))))
    return project(model.lm_head, x) + model.final_logits_bias, states

  x = decoder.embed_tokens.weight[ids] + decoder.embed_positions.weight[: ids.size(1)]
  for i, layer in enumerate(decoder.layers):
    y = norm(layer.self_attn_layer_norm, x)
    x = x + attention(layer.self_attn, y, y, "", i)
    y = norm(layer.encoder_attn_layer_norm, x)
    x = x + attention(layer.encoder_attn, y, memory, "cross_", i)
    y = norm(layer.final_layer_norm, x)
    x = x + project(layer.fc2, F.gelu(project(layer.fc1, y)))
  return project(model.proj_out, norm(decoder.layer_norm, x)), states


def profiles():
  for case in DECODER_CASES:
    if case == "qwen3_window":
      lengths = (3, 4, 5, 9, 17)
    elif case == "mistral" or case in PADDED:
      lengths = (2, 3, 5)
    elif case in ("llama", "qwen2", "qwen3"):
      lengths = (1, 6, 17)
    else:
      lengths = (1, 7, 17)
    for prefix in lengths:
      yield case, prefix, False, (1, 1)
    yield case, 7, True, (1, 1)
  chunked = ("llama", "qwen2", "mistral", *PADDED, "qwen3_window", "mla_rank_pairs", "moe")
  for case in chunked:
    yield case, 5, False, (2, 3, 1)
  for case in chunked:
    yield case, 3, True, (2, 3, 1, 1)


def audit() -> dict:
  rows = []
  digests = {}
  for case, prefix, export, chunks in profiles():
    row = {
      "case": case,
      "prefix": prefix,
      "batch": 2,
      "requested_decode_steps": len(chunks),
      "seed": 609,
      "comparison": "export_sdpa_fp32_vs_fp64" if export else "eager_attention_fp32_vs_fp64",
    }
    if chunks != (1, 1):
      row["decode_chunk_lengths"] = list(chunks)
      if export:
        row["comparison"] = "eager_to_export_sdpa_fp32_vs_fp64"
        row["exported_decode_steps"] = [len(chunks) - 1, len(chunks)]
    try:
      if case not in digests:
        raw = config(case).to_json_string(use_diff=False)
        digests[case] = hashlib.sha256(raw.encode()).hexdigest()
      errors = (check_export if export else check_decoder)(case, prefix, chunks)
    except NumericalConflict as exc:
      row.update(status="conflict", reason=str(exc))
    except (ValueError, RuntimeError) as exc:
      row.update(status="unknown", reason=f"{type(exc).__name__}: {exc}")
    else:
      row.update(status="verified", max_absolute_errors=errors)
    rows.append(row)
  return {
    "scope": "synthetic_cpu",
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "fixture_config_sha256": digests,
    "profiles": rows,
    "counts": dict(Counter(row["status"] for row in rows)),
  }


def sdpa_profiles():
  # Keep the request set independent of missing entries in the calibration table.
  for split, seeds in (("calibration", range(717, 720)), ("holdout", range(720, 723))):
    for case in DECODER_CASES:
      for dtype in (torch.bfloat16, torch.float16):
        for seed in seeds:
          for prefix, chunks in SDPA_REQUESTS:
            yield split, case, dtype, seed, prefix, chunks


def sdpa_audit() -> dict:
  """Replay calibrated CPU requests, retaining the denominator on failed observations."""
  rows = []
  digests = {}
  splits = {}
  for split, case, dtype, seed, prefix, chunks in sdpa_profiles():
    row = {
      "split": split,
      "case": case,
      "dtype": str(dtype),
      "seed": seed,
      "batch": 2,
      "prefix": prefix,
      "decode_chunk_lengths": list(chunks),
      "exported_decode_steps": [len(chunks) - 1, len(chunks)],
      "first_exported_decode_history": "eager_cache" if chunks[:-2] else "reference_cast",
    }
    summary = splits.setdefault(
      split,
      {
        "counts": Counter(),
        "expected_measurements": 0,
        "expected_expert_id_stages": 0,
        "measurements": 0,
        "expert_id_stages": 0,
      },
    )
    expected_ids = len(chunks) + 1 if case in ROUTED_MLA else 0
    summary["expected_measurements"] += len(sdpa_fields(case, chunks)) - expected_ids
    summary["expected_expert_id_stages"] += expected_ids
    try:
      if case not in digests:
        raw = config(case).to_json_string(use_diff=False)
        digests[case] = hashlib.sha256(raw.encode()).hexdigest()
      errors = check_export(case, prefix, chunks, seed=seed, dtype=dtype)
    except NumericalConflict as exc:
      row.update(status="conflict", reason=str(exc))
    except (ValueError, RuntimeError) as exc:
      row.update(status="unknown", reason=f"{type(exc).__name__}: {exc}")
    else:
      measurements = {}
      exact = []
      for field, error in errors.items():
        if field.endswith(".expert_ids_1"):
          exact.append(field)
          continue
        absolute, relative = sdpa_bounds(case, dtype, field)
        measurements[field] = {**error, "absolute_limit": absolute, "relative_limit": relative}
      row.update(status="verified", measurements=measurements, expert_id_stages=sorted(exact))
      summary["measurements"] += len(measurements)
      summary["expert_id_stages"] += len(exact)
    summary["counts"][row["status"]] += 1
    rows.append(row)
  return {
    "scope": "synthetic_cpu",
    "reference": "full_prefix_fp64",
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torch_threads": torch.get_num_threads(),
    "transformers": transformers.__version__,
    "fixture_config_sha256": digests,
    "profiles": rows,
    "splits": splits,
    "counts": dict(Counter(row["status"] for row in rows)),
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument(
    "--sdpa-precision",
    action="store_true",
    help="report 336 calibrated BF16 and FP16 export requests (default: 74 FP32 profiles)",
  )
  args = parser.parse_args(argv)
  report = sdpa_audit() if args.sdpa_precision else audit()
  print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
  # A truncated run must fail even if every remaining request passed.
  return int(report["counts"] != {"verified": 336 if args.sdpa_precision else 74})


if __name__ == "__main__":
  raise SystemExit(main())
