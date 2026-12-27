"""Offline FP64 full-prefix references for tiny synthetic causal decoders."""

from contextlib import ExitStack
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
  elif case in ("mla_direct", "mla_direct_pairs", "mla_rank", "mla_rank_pairs", "moe", "moe_raw"):
    routed = case in ("moe", "moe_raw")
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
    if case in ("moe", "moe_raw"):
      gate = model.model.layers[1].mlp.gate
      gate.e_score_correction_bias.uniform_(-0.04, 0.04)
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


def ranked(scores: Tensor, count: int, name: str) -> Tensor:
  values, indices = scores.sort(dim=-1, descending=True)
  if (values[..., count - 1] - values[..., count] <= 1e-6).any():
    raise ValueError(f"ambiguous {name} cutoff")
  return indices[..., :count]


def mixture(mlp, cfg, x: Tensor) -> dict[str, Tensor]:
  logits = x @ mlp.gate.weight.T
  scores = logits.sigmoid()
  choice = scores + mlp.gate.e_score_correction_bias
  width = cfg.n_routed_experts // cfg.n_group
  groups = choice.unflatten(-1, (cfg.n_group, width))
  strength = groups.sort(dim=-1).values[..., -2:].sum(-1)
  winners = ranked(strength, cfg.topk_group, "group")
  candidates = (winners.unsqueeze(-1) * width + torch.arange(width)).flatten(-2)
  picks = ranked(choice.gather(-1, candidates), cfg.num_experts_per_tok, "expert")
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
  return {
    "router_logits": logits,
    "expert_ids": ids,
    "expert_weights": weights,
    "routed": routed,
    "shared": shared,
    "moe": routed + shared,
  }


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
    if cfg.model_type == "deepseek_v3" and i >= cfg.first_k_dense_replace:
      terms = mixture(layer.mlp, cfg, x)
      expected.update({f"{name}_{i}": value[:, start:] for name, value in terms.items()})
      hidden = hidden + terms["moe"]
    else:
      hidden = hidden + dense(layer.mlp, x)
  final = rms(hidden[:, start:], cfg.rms_norm_eps) * model.model.norm.weight
  expected["logits"] = project(model.lm_head, final)
  return expected


def compare_tokens(field: str, actual: Tensor | None, target: Tensor, mask: Tensor) -> float:
  if isinstance(actual, Tensor) and actual.shape == target.shape:
    valid = mask[:, -target.size(-2) :].bool()
    actual = actual.movedim(-2, 1)[valid]
    target = target.movedim(-2, 1)[valid]
  dtype = torch.long if target.dtype == torch.long else torch.float32
  return compare(field, actual, target, dtype)


def observe_mixture(stack: ExitStack, block, tokens: Tensor, observed: dict[str, Tensor]):
  """Observe the one routed layer in the two-layer fixture."""

  def gate(module, args, result):
    logits, weights, indices = result
    ids, order = indices.sort(dim=-1)
    observed["router_logits_1"] = logits.unflatten(0, tokens.shape)
    observed["expert_ids_1"] = ids.unflatten(0, tokens.shape)
    observed["expert_weights_1"] = weights.gather(1, order).unflatten(0, tokens.shape)

  def branch(module, args, y):
    if module is block.experts:
      observed["routed_1"] = y.unflatten(0, tokens.shape)
    else:
      observed["shared_1" if module is block.shared_experts else "moe_1"] = y

  stack.enter_context(block.gate.register_forward_hook(gate))
  for module in (block.experts, block.shared_experts, block):
    stack.enter_context(module.register_forward_hook(branch))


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
    observed = {}
    tokens = ids[:, start:end]
    with ExitStack() as stack:
      if case in ("moe", "moe_raw"):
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
