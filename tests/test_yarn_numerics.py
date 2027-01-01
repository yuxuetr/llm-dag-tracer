"""Weight-free YaRN measurements on the released DeepSeek rotary dimensions."""

import json
import math

import pytest
import torch
from checkpoint_cohort import unpack_pair
from test_attention_numerics import YARN_SPARSE, RotaryAttention, use_rounded_phases
from torch.overrides import TorchFunctionMode
from transformers.masking_utils import build_attention_mask_from_topk
from transformers.models.deepseek_v2 import modeling_deepseek_v2 as v2
from transformers.models.deepseek_v3 import modeling_deepseek_v3 as v3
from transformers.models.deepseek_v32 import modeling_deepseek_v32 as v32

from llm_dag_tracer.meta_loader import load_config_json
from llm_dag_tracer.verify import _rotary_grid


@pytest.fixture(scope="module", params=["V2", "V2-Lite", "V3", "R1", "V3.2"])
def pinned_yarn(request, tmp_path_factory):
  name = request.param
  raw, _, _ = unpack_pair(tmp_path_factory.mktemp("yarn"), "deepseek-ai/DeepSeek-" + name)
  declared = json.loads(raw)
  cfg, _ = load_config_json(raw.decode())
  assert cfg.model_type == declared["model_type"]
  assert cfg.head_dim == cfg.qk_rope_head_dim == declared["qk_rope_head_dim"] == 64
  assert cfg.qk_nope_head_dim == declared["qk_nope_head_dim"] == 128
  assert cfg.max_position_embeddings == declared["max_position_embeddings"] == 163840
  params = cfg.rope_parameters
  assert params["rope_type"] == declared["rope_scaling"]["type"] == "yarn"
  assert params["rope_theta"] == declared["rope_theta"] == 10000
  for key in (
    "beta_fast",
    "beta_slow",
    "factor",
    "original_max_position_embeddings",
    "mscale",
    "mscale_all_dim",
  ):
    assert params[key] == declared["rope_scaling"][key]
  assert params["mscale"] == params["mscale_all_dim"] == (0.707 if name.startswith("V2") else 1.0)
  if cfg.model_type == "deepseek_v3":
    assert cfg.rope_interleave is True
  return cfg


def rotary_module(cfg):
  return {
    "deepseek_v2": v2.DeepseekV2RotaryEmbedding,
    "deepseek_v3": v3.DeepseekV3RotaryEmbedding,
    "deepseek_v32": v32.DeepseekV32RotaryEmbedding,
  }[cfg.model_type](cfg)


def yarn_grids(cfg) -> tuple[torch.Tensor, torch.Tensor]:
  params = cfg.rope_parameters
  pairs = cfg.qk_rope_head_dim // 2
  factor = params["factor"]
  context = params["original_max_position_embeddings"]
  assert (context, factor) == (4096, 40)
  # Count rotations directly instead of solving for the two indices with logs.
  periods = torch.tensor(
    [params["rope_theta"] ** (i / pairs) for i in range(pairs)], dtype=torch.float64
  )
  turns = context / (math.tau * periods)
  start = int((turns >= params["beta_fast"]).sum()) - 1
  end = int((turns > params["beta_slow"]).sum())
  assert (start, end) == (10, 23) and params.get("truncate", True)
  ramp = ((torch.arange(pairs, dtype=torch.float64) - start) / (end - start)).clamp(0, 1)
  ideal = (1 - ramp * (1 - 1 / factor)) / periods
  # The FP32 interpolation rounds both reciprocals and the complementary weight.
  keep = 1 - ramp.float()
  base = periods.float()
  rounded = keep * base.reciprocal() + (1 - keep) * (factor * base).reciprocal()
  return ideal, rounded


def check_rotation(family: str, dtype: torch.dtype, angles: torch.Tensor, calls, output) -> None:
  polar = family == "deepseek_v2"
  assert sorted(op for op, _ in calls) == (["polar"] if polar else ["cos", "sin"]), "phase calls"
  phase = angles if polar else angles.repeat(1, 1, 2)
  for op, value in calls:
    torch.testing.assert_close(value, phase, rtol=0, atol=0, msg=f"{op} phase input")
  if polar:
    assert isinstance(output, torch.Tensor) and output.dtype == torch.complex64, "polar output"
    # Compare torch.polar to separate double-precision functions at the FP32 angles.
    expected = torch.complex(phase.double().cos(), phase.double().sin())
    torch.testing.assert_close(
      output.to(torch.complex128), expected, rtol=0, atol=1.2e-7, msg="polar output"
    )
  else:
    assert isinstance(output, tuple) and len(output) == 2, "cosine and sine output"
    for actual, expected in zip(output, (phase.cos(), phase.sin()), strict=True):
      torch.testing.assert_close(
        actual, expected.to(dtype), rtol=0, atol=0, msg="duplicated output"
      )


LOW_PRECISION = [
  pytest.param(dtype, cast, id=f"{dtype}-{path}")
  for dtype in (torch.bfloat16, torch.float16)
  for cast, path in ((False, "fp32-grid"), (True, "cast"))
]


@pytest.mark.parametrize(
  "dtype,cast", [pytest.param(torch.float32, False, id="fp32"), *LOW_PRECISION]
)
def test_full_width_yarn(pinned_yarn, dtype, cast):
  cfg = pinned_yarn
  module = rotary_module(cfg)
  ideal, grid = yarn_grids(cfg)
  _, reference, gain = _rotary_grid(cfg.rope_parameters, 64, 163840, 163840, "MLA")
  torch.testing.assert_close(ideal, reference, rtol=1e-14, atol=0)
  assert gain == module.attention_scaling == 1
  torch.testing.assert_close(module.inv_freq, grid, rtol=0, atol=0)
  positions = torch.tensor([[0, 4095, 4096], [4097, 163838, 163839]])
  if cast:
    module.to(dtype)
    assert (module.inv_freq.float() != grid).sum() == 31
  expected = grid.to(dtype) if cast else grid
  torch.testing.assert_close(module.inv_freq, expected, rtol=0, atol=0)
  angles = positions[..., None].float() * expected.float()
  x = torch.empty((), dtype=dtype)
  with RotaryAttention() as trace:
    clean = module(x, positions)

  def check(calls, output):
    check_rotation(cfg.model_type, dtype, angles, calls, output)

  check(trace.phases, clean)
  with pytest.raises(AssertionError, match="calls"):
    check(trace.phases[:-1], clean)
  with pytest.raises(AssertionError, match="calls"):
    check(trace.phases * 2, clean)
  for i, (op, phase) in enumerate(trace.phases):
    edited = phase.clone()
    edited[1, -1, 18] += 1
    with pytest.raises(AssertionError, match=op):
      check([*trace.phases[:i], (op, edited), *trace.phases[i + 1 :]], clean)
  with pytest.raises(AssertionError, match="output"):
    check(trace.phases, None)
  if isinstance(clean, tuple):
    for i in (0, 1):
      bad = list(clean)
      bad[i] = bad[i].clone()
      bad[i][1, -1, 50] = 2
      with pytest.raises(AssertionError, match="output"):
        check(trace.phases, tuple(bad))

  # Keep the correct trace to isolate the returned values from the phase check.
  original = module.inv_freq[18].clone()
  try:
    module.inv_freq[18] *= 2
    with RotaryAttention() as alternate:
      changed = module(x, positions)
    with pytest.raises(AssertionError, match="phase"):
      check(alternate.phases, changed)
    with pytest.raises(AssertionError, match="output"):
      check(trace.phases, changed)
  finally:
    module.inv_freq[18] = original
  with RotaryAttention() as restored:
    output = module(x, positions)
  check(restored.phases, output)
  torch.testing.assert_close(output, clean, rtol=0, atol=0)


def rotation_errors(cfg, dtype: torch.dtype, cast: bool, seed: int) -> dict[str, dict[str, float]]:
  positions = torch.tensor([tuple(range(163830, 163840)), YARN_SPARSE])
  module = rotary_module(cfg)
  ideal, grid = yarn_grids(cfg)
  if cast:
    module.to(dtype)
    grid = grid.to(dtype)
  angles = positions[..., None].float() * grid.float()
  # Two query heads and one shared key. All components are exactly representable.
  generator = torch.Generator().manual_seed(seed)
  vectors = torch.randint(-64, 65, (3, 64), generator=generator).to(dtype) / 64
  q, k = vectors[None, :, None, :].expand(2, 3, 10, 64).split((2, 1), dim=1)
  with RotaryAttention() as trace:
    embedding = module(q, positions)
  family = cfg.model_type
  check_rotation(family, dtype, angles, trace.phases, embedding)
  if family == "deepseek_v2":
    query, key = v2.apply_rotary_emb(q, k, embedding)
  else:
    impl = v3 if family == "deepseek_v3" else v32
    query, key = impl.apply_rotary_pos_emb_interleave(q, k, *embedding)
  assert query.dtype == key.dtype == dtype and query.shape == q.shape and key.shape == k.shape
  assert torch.equal(query[0, :, -2:], query[1, :, -2:])
  assert torch.equal(key[0, :, -2:], key[1, :, -2:])
  observed = (query.double()[:, :, -1:] * key.double()).sum(-1)

  # Derive each pair's dot product from the relative phase. For the ideal
  # reference subtract integer positions first to avoid cancellation.
  a, b = vectors.double()[:, 0::2], vectors.double()[:, 1::2]
  dot = a[:2] * a[2] + b[:2] * b[2]
  cross = a[:2] * b[2] - b[:2] * a[2]
  distance = positions[:, -1:] - positions
  results = {}
  for name, phase, delta in (
    ("ideal", positions[..., None] * ideal, distance[..., None] * ideal),
    ("rounded", angles.double(), angles[:, -1:].double() - angles.double()),
  ):
    relative = delta[:, None]
    expected = (dot[:, None] * relative.cos() + cross[:, None] * relative.sin()).sum(-1)
    rotated = torch.complex(a, b)[:, None] * torch.complex(phase.cos(), phase.sin())[:, None]
    if family == "deepseek_v2":
      coords = torch.view_as_real(rotated).flatten(-2)
    else:
      coords = torch.cat((rotated.real, rotated.imag), dim=-1)
    ref_q, ref_k = coords.split((2, 1), dim=1)
    torch.testing.assert_close((ref_q[:, :, -1:] * ref_k).sum(-1), expected, atol=1e-10, rtol=0)
    results[name] = {
      f"{layout}.{field}": float((value[i] - ref[i]).abs().max())
      for i, layout in enumerate(("adjacent", "sparse"))
      for field, value, ref in (
        ("q", query.double(), ref_q),
        ("k", key.double(), ref_k),
        ("dot", observed, expected),
      )
    }
  return results


def test_yarn_relative_rotation(pinned_yarn, monkeypatch):
  cfg = pinned_yarn
  impl = {"deepseek_v2": v2, "deepseek_v3": v3, "deepseek_v32": v32}[cfg.model_type]
  operation = "apply_rotary_emb" if impl is v2 else "apply_rotary_pos_emb_interleave"
  apply = getattr(impl, operation)

  def measure():
    return rotation_errors(cfg, torch.float32, False, 760)

  clean = measure()
  # With |x| <= 1, allow four FP32 steps per coordinate and propagate
  # both operand errors through a 64-term FP64 dot product.
  eps = torch.finfo(torch.float32).eps
  for name, error in clean["rounded"].items():
    assert error <= (64 * 12 if name.endswith(".dot") else 4) * eps, name

  def swap_pairs(*args):
    q, k = apply(*args)
    # Joint permutation preserves the dot product while breaking both layouts.
    order = torch.arange(64)
    step = 2 if impl is v2 else 1
    for i in (0, 1 if impl is v2 else 32):
      order[i], order[i + step] = i + step, i
    return q[..., order], k[..., order]

  def wrong_history(*args):
    q, k = apply(*args)
    k[1, :, 0] = k[0, :, 0]
    return q, k

  with monkeypatch.context() as patch:
    patch.setattr(impl, operation, swap_pairs)
    swapped = measure()["rounded"]
    assert swapped["adjacent.q"] > 4 * eps and swapped["adjacent.k"] > 4 * eps
    assert swapped["adjacent.dot"] <= 64 * 12 * eps
    patch.setattr(impl, operation, wrong_history)
    changed = measure()["rounded"]
    assert changed["sparse.k"] > 4 * eps and changed["sparse.dot"] > 64 * 12 * eps
    for field in ("adjacent.q", "adjacent.k", "adjacent.dot", "sparse.q"):
      assert changed[field] == clean["rounded"][field]
  assert measure() == clean


def check_yarn_errors(family: str, dtype: torch.dtype, errors: dict[str, dict[str, float]]) -> None:
  # Frozen on seeds 761–763. V2 rounds after the complex product and V3
  # also rounds the input trigonometry and intermediate products.
  coord, dot = {"deepseek_v2": (1, 4), "deepseek_v3": (2, 8), "deepseek_v32": (2, 8)}[family]
  eps = torch.finfo(dtype).eps
  if errors.keys() != {"ideal", "rounded"}:
    raise ValueError("incomplete YaRN references")
  for ref, values in errors.items():
    if values.keys() != {
      f"{row}.{op}" for row in ("adjacent", "sparse") for op in ("q", "k", "dot")
    }:
      raise ValueError(f"{ref}: wrong YaRN fields")
    for name, error in values.items():
      if type(error) is not float or not 0 <= error < math.inf:
        raise ValueError(f"{ref}.{name}: invalid error")
      limit = eps * (dot if name.endswith(".dot") else coord)
      if ref == "rounded" and error > limit:
        raise ValueError(f"{ref}.{name}: {error} exceeds {limit}")


@pytest.mark.parametrize(
  "family,coord,dot", [("deepseek_v2", 1, 4), ("deepseek_v3", 2, 8), ("deepseek_v32", 2, 8)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_yarn_error_limits(family, coord, dot, dtype):
  eps = torch.finfo(dtype).eps
  limits = {
    f"{layout}.{field}": eps * multiple
    for layout in ("adjacent", "sparse")
    for field, multiple in (("q", coord), ("k", coord), ("dot", dot))
  }
  clean = {"rounded": limits, "ideal": {k: 3.0 for k in limits}}

  def check(**edits):
    check_yarn_errors(family, dtype, {**clean, **edits})

  check()
  with pytest.raises(ValueError, match="references"):
    check_yarn_errors(family, dtype, {"rounded": limits})
  for ref, values in clean.items():
    with pytest.raises(ValueError, match=ref):
      check(**{ref: {**values, "extra": 0.0}})
    for key in values:
      missing = values.copy()
      del missing[key]
      with pytest.raises(ValueError, match=ref):
        check(**{ref: missing})
      for bad in (None, False, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match=f"{ref}.{key}"):
          check(**{ref: {**values, key: bad}})
  for key, value in limits.items():
    with pytest.raises(ValueError, match=f"rounded.{key}"):
      check(rounded={**limits, key: math.nextafter(value, math.inf)})
  check()


@pytest.mark.parametrize("seed", range(761, 767))
@pytest.mark.parametrize("dtype,cast", LOW_PRECISION)
def test_yarn_relative_precision(pinned_yarn, dtype, cast, seed):
  errors = rotation_errors(pinned_yarn, dtype, cast, seed)
  check_yarn_errors(pinned_yarn.model_type, dtype, errors)


def index_reference(
  cfg, dtype: torch.dtype, cast: bool, positions: torch.Tensor, amplitude: float = 1.0
):
  _, grid = yarn_grids(cfg)
  if cast:
    grid = grid.to(dtype)
  angle = positions[0].float() * grid[1].float()
  c, s = angle.cos().to(dtype), angle.sin().to(dtype)
  # Two nonzero entries (+1, -1) give mean zero and variance 2/128.
  norm = torch.tensor(1 / math.sqrt(2 / 128 + 1e-6), dtype=dtype)
  expected = torch.zeros(1, 2049, 128, dtype=dtype)
  expected[0, :2, 1] = norm * c[:2]
  expected[0, :2, 33] = norm * s[:2]
  expected[0, 2:, 126] = norm
  expected[0, :, 127] = -norm
  # The sole active head has weight 8 / sqrt(64). Every dot is positive.
  scores = torch.full((1, 1, 2049), 3.0, dtype=torch.float64)
  # A small query can reach the FP16 subnormal range before FP32 scoring.
  qc, qs = (amplitude * c[-1]).double(), (amplitude * s[-1]).double()
  scores[0, 0, :2] = 1.5 + qc * c[:2].double() + qs * s[:2].double()
  scores *= float(norm) / math.sqrt(128)
  return expected, scores


def check_index_masks(cfg, selected, visible, dtype):
  from copy import copy

  config = copy(cfg)
  query = torch.empty((), dtype=dtype)
  for backend in ("sdpa", "eager"):
    config._attn_implementation = backend
    actual = build_attention_mask_from_topk(config, selected, query, visible.size(-1))
    target = visible[:, None]
    if backend == "eager":
      target = torch.zeros_like(target, dtype=dtype).masked_fill(~target, torch.finfo(dtype).min)
    torch.testing.assert_close(actual, target, rtol=0, atol=0, msg=f"{backend} mask")


def indexer_step(
  cfg,
  dtype: torch.dtype,
  cast: bool,
  positions: torch.Tensor,
  expected: torch.Tensor,
  *,
  layout: tuple[tuple[int, ...], ...] = ((0, 1, 2),),
  chunked: bool = True,
  amplitude: float = 1.0,
):
  from torch.utils._python_dispatch import TorchDispatchMode
  from transformers.cache_utils import DynamicCache, DynamicCompressedLayer

  observed = []

  class CaptureScores(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
      out = func(*args, **(kwargs or {}))
      if func is torch.ops.aten.topk.default:
        observed.append((args[0].clone(), out[1].clone()))
      return out

  with torch.device("meta"):
    indexer = v32.DeepseekV32Indexer(cfg, 0).eval()
  indexer.to(dtype).to_empty(device="cpu")
  for param in indexer.parameters():
    param.zero_()
  indexer.k_norm.weight.fill_(1)
  indexer.wk.weight[1, 0] = 1
  indexer.wk.weight[126, 1] = 1
  indexer.wk.weight[127, :2] = -1
  indexer.wq_b.weight[1, 0] = amplitude
  indexer.wq_b.weight[126, 0] = 1.5
  indexer.wq_b.weight[127, 0] = -1.5
  selector = getattr(indexer, "selector", indexer)
  selector.get_parameter("weights_proj.weight")[0, 1] = 8

  batch = len(layout)
  hidden = torch.zeros(batch, 4, cfg.hidden_size, dtype=dtype)
  hidden[:, :2, 0] = hidden[:, 2:, 1] = 1
  residual = torch.zeros(batch, 4, cfg.q_lora_rank, dtype=dtype)
  residual[..., 0] = 1
  rope = v32.DeepseekV32RotaryEmbedding(cfg)
  if cast:
    rope.to(dtype)
  cos, sin = rope(hidden, positions)
  # Give every padding slot a nonzero key so a misplaced write is visible.
  prefix = torch.tensor(layout)
  valid = prefix >= 0
  width = prefix.size(1)
  counts = torch.nn.functional.pad(valid.long(), (0, 2046), value=1)
  counts = torch.nn.functional.pad(counts, (1, 0)).cumsum(1)
  rows = torch.arange(batch)[:, None]
  cache = DynamicCache(config=cfg)
  start = 0
  for stop in (3, width) if chunked and width > 3 else (width,):
    ix = prefix[:, start:stop].masked_fill(~valid[:, start:stop], 2)
    ids = indexer(
      hidden[rows, ix],
      residual[rows, ix],
      (cos[rows, ix], sin[rows, ix]),
      counts[:, : stop + 1].contiguous(),
      cache=cache,
    )
    causal = torch.arange(stop) <= torch.arange(start, stop)[:, None]
    visible = valid[:, start:stop, None] & valid[:, None, :stop] & causal
    check_index_masks(cfg, ids, visible, dtype)
    assert torch.equal((ids == -1).sum(-1), cfg.index_topk - visible.sum(-1))
    start = stop

  layer = cache.layers[0]
  assert isinstance(layer, DynamicCompressedLayer)
  keys = layer.compressed_states["indexer"]

  def check_keys(actual, copies):
    for row, path in enumerate(layout):
      indices = [i for i in path if i >= 0]
      compact = torch.cat([expected[row, indices], expected[row, 3 : 3 + copies]])
      target = torch.nn.functional.pad(compact, (0, 0, 0, path.count(-1)))
      torch.testing.assert_close(actual[row], target, rtol=0, atol=0, msg=f"row {row} cache")

  check_keys(keys, 0)
  # Each row's last native key supplies its own 2045 synthetic copies.
  lengths = valid.sum(1)
  repeated = keys[rows, lengths[:, None] - 1].expand(batch, 2045, 128)
  if chunked:
    history = cache.update_compressed_states(repeated, 0, counts[:, :-1], 2045)
  else:
    cache = DynamicCache(config=cfg)
    full = torch.stack(
      [
        torch.cat((row[:n], copies, row[n:]))
        for row, n, copies in zip(keys, lengths.tolist(), repeated, strict=True)
      ]
    )
    history = cache.update_compressed_states(full, 0, counts[:, :-1], full.size(1))
  check_keys(history, 2045)
  with CaptureScores():
    selected = indexer(
      hidden[:, 3:], residual[:, 3:], (cos[:, 3:], sin[:, 3:]), counts, cache=cache
    )
  final = cache.layers[0]
  assert isinstance(final, DynamicCompressedLayer)
  check_keys(final.compressed_states["indexer"], 2046)
  return observed, selected


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", LOW_PRECISION)
@torch.no_grad()
def test_yarn_index_cutoff(pinned_yarn, dtype, cast):
  cfg = pinned_yarn
  assert (cfg.index_n_heads, cfg.index_head_dim, cfg.index_topk) == (64, 128, 2048)
  positions = torch.tensor([[0, 4096, 4097, 163839]])
  expected, scores = index_reference(cfg, dtype, cast, positions)
  winner = 1 if cast else 0
  assert scores[0, 0, 2] > scores[0, 0, winner] > scores[0, 0, 1 - winner] + 0.2
  indices = torch.tensor([[[winner, *range(2, 2049)]]], dtype=torch.int32)

  def check(observed, selected):
    assert len(observed) == 1, "missing or repeated top-k scores"
    torch.testing.assert_close(observed[0][0], scores.float(), rtol=2e-7, atol=0, msg="scores")
    # The 2047 identical leaders can occur in any order.
    torch.testing.assert_close(selected.sort().values, indices, rtol=0, atol=0, msg="physical IDs")

  observed, selected = indexer_step(cfg, dtype, cast, positions, expected)
  check(observed, selected)
  for missing in ([], observed * 2):
    with pytest.raises(AssertionError, match="top-k"):
      check(missing, selected)
  with pytest.raises(AssertionError, match="scores"):
    check([(observed[0][0] * 2, observed[0][1])], selected)
  with pytest.raises(AssertionError, match="physical IDs"):
    check(observed, selected.masked_fill(selected == winner, 1 - winner))
  check(observed, selected)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", LOW_PRECISION)
@torch.no_grad()
def test_yarn_index_padding(pinned_yarn, dtype, cast):
  cfg = pinned_yarn
  positions = torch.tensor([[0, 4096, 4097, 163839]])
  expected, scores = index_reference(cfg, dtype, cast, positions)
  winner = int(cast)
  ranks = torch.tensor([[[winner, *range(2, 2049)]]])
  physical = [0, *range(3, 2051)]
  columns = torch.tensor([[[physical[winner], *physical[2:]]]], dtype=torch.int32)
  chosen = set(columns.flatten().tolist())
  visible = torch.tensor([[[i in chosen for i in range(2051)]]])
  padded_scores = torch.nn.functional.pad(scores.float(), (0, 2), value=-math.inf)

  def check(observed, selected):
    assert len(observed) == 1, "missing or repeated top-k"
    actual, compact = observed[0]
    torch.testing.assert_close(actual, padded_scores, rtol=2e-7, atol=0, msg="compact scores")
    torch.testing.assert_close(compact.sort().values, ranks, msg="compact ranks")
    torch.testing.assert_close(selected.sort().values, columns, msg="physical IDs")
    check_index_masks(cfg, selected, visible, dtype)

  histories = []
  for chunked in (False, True):
    observed, selected = indexer_step(
      cfg, dtype, cast, positions, expected, layout=((0, -1, -1, 1, 2),), chunked=chunked
    )
    check(observed, selected)
    actual, compact = observed[0]
    histories.append(actual)
    with pytest.raises(AssertionError, match="missing"):
      check([], selected)
    with pytest.raises(AssertionError, match="ranks"):
      check([(actual, selected.long())], selected)
    with pytest.raises(AssertionError, match="physical"):
      check(observed, compact.int())
    leaky = actual.clone()
    leaky[..., -1] = 0
    with pytest.raises(AssertionError, match="scores"):
      check([(leaky, compact)], selected)
    with pytest.raises(AssertionError, match="mask"):
      check_index_masks(cfg, selected.masked_fill(selected == 4, 2), visible, dtype)
    check(observed, selected)
  torch.testing.assert_close(*histories, rtol=0, atol=0)


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", LOW_PRECISION)
@torch.no_grad()
def test_yarn_index_batched(pinned_yarn, dtype, cast):
  cfg = pinned_yarn
  positions = torch.tensor([[0, 4096, 4097, 163839], [1, 4095, 4097, 163838]])
  first, second = [index_reference(cfg, dtype, cast, row) for row in positions.split(1)]
  keys = torch.cat([first[0], second[0]])
  # The second row has one contender and exactly 2048 valid candidates.
  layout = ((0, -1, -1, 1, 2), (-1, 1, 2, -1, -1))
  scores = torch.full((2, 1, 2051), -math.inf)
  scores[0, :, :2049] = first[1][0]
  scores[1, :, :2048] = second[1][0, :, 1:]
  ranks = torch.tensor([[[int(cast), *range(2, 2049)]], [list(range(2048))]])
  columns = torch.tensor(
    [[[3 if cast else 0, *range(4, 2051)]], [[1, 2, *range(5, 2051)]]], dtype=torch.int32
  )
  visible = torch.zeros_like(scores, dtype=torch.bool)
  visible[0, :, 3 if cast else 0] = True
  visible[0, :, 4:] = True
  visible[1, :, 1:3] = True
  visible[1, :, 5:] = True

  def check(actual, compact, selected):
    torch.testing.assert_close(actual, scores, rtol=2e-7, atol=0, msg="batch scores")
    torch.testing.assert_close(compact.sort().values, ranks, msg="batch ranks")
    torch.testing.assert_close(selected.sort().values, columns, msg="batch columns")
    check_index_masks(cfg, selected, visible, dtype)

  histories = []
  for chunked in (False, True):
    observed, selected = indexer_step(
      cfg, dtype, cast, positions, keys, layout=layout, chunked=chunked
    )
    ((actual, compact),) = observed
    check(actual, compact, selected)
    histories.append(actual)
    for i, name in enumerate(("scores", "ranks", "columns")):
      values = [actual, compact, selected]
      values[i] = values[i][:1].expand_as(values[i])
      with pytest.raises(AssertionError, match=f"batch {name}"):
        check(*values)
    with pytest.raises(AssertionError, match="mask"):
      check_index_masks(cfg, selected.flip(0), visible, dtype)
    with pytest.raises(AssertionError, match="mask"):
      check_index_masks(cfg, selected.masked_fill(selected == 1, 0), visible, dtype)
    check(actual, compact, selected)
  torch.testing.assert_close(*histories, rtol=0, atol=0)

  with pytest.raises(AssertionError, match="row 1 cache"):
    indexer_step(cfg, dtype, cast, positions, keys[:1].expand_as(keys), layout=layout)
  observed, selected = indexer_step(
    cfg, dtype, cast, positions.flip(0), keys.flip(0), layout=layout[::-1]
  )
  ((actual, compact),) = observed
  check(actual.flip(0), compact.flip(0), selected.flip(0))


def index_margin(scores: torch.Tensor, actual: torch.Tensor, selected: torch.Tensor) -> str:
  assert actual.dtype == torch.float32 and selected.dtype == torch.int32
  torch.testing.assert_close(actual.double(), scores, rtol=2e-7, atol=0, msg="scores")
  assert selected.shape == (1, 1, 2048)
  ids = selected.flatten().sort().values
  assert torch.equal(ids[1:], torch.arange(2, 2049)), "missing or repeated leaders"
  winner = int(ids[0])
  assert winner in (0, 1), "invalid contender"
  pair = actual[0, 0, :2].double()
  target = scores[0, 0, :2]
  assert actual[..., 2:].min() > pair.max()
  assert pair[winner] == pair.max(), "wrong observed winner"
  gap = (target[0] - target[1]).abs()
  if gap == 0:
    assert pair[0] == pair[1], "identical projections must tie"
    return "tie"
  if gap <= (pair - target).abs().sum():
    return "uncertain"
  assert target[winner] == target.max(), "wrong stable winner"
  return "stable"


@pytest.mark.parametrize("pinned_yarn", ["V3.2"], indirect=True)
@pytest.mark.parametrize("dtype,cast", LOW_PRECISION)
@pytest.mark.parametrize(
  "amplitude,status", [(2**-18, "stable"), (2**-23, "uncertain"), (0, "tie")]
)
@torch.no_grad()
def test_yarn_index_margin(pinned_yarn, dtype, cast, amplitude, status):
  cfg = pinned_yarn
  positions = torch.tensor([[0, 4096, 4097, 163839]])
  expected, scores = index_reference(cfg, dtype, cast, positions, amplitude)
  observed, selected = indexer_step(cfg, dtype, cast, positions, expected, amplitude=amplitude)
  ((actual, ranks),) = observed
  torch.testing.assert_close(ranks.int(), selected, rtol=0, atol=0)
  assert index_margin(scores, actual, selected) == status
  winner = int(selected.min())
  alternate = selected.masked_fill(selected == winner, 1 - winner)
  if status == "stable":
    assert winner == int(cast)
  if actual[0, 0, 0] == actual[0, 0, 1]:
    assert index_margin(scores, actual, alternate) == status
  else:
    with pytest.raises(AssertionError, match="winner"):
      index_margin(scores, actual, alternate)
  with pytest.raises(AssertionError, match="leaders"):
    index_margin(scores, actual, selected.masked_fill(selected == 2, 3))
  with pytest.raises(AssertionError, match="contender"):
    index_margin(scores, actual, selected.masked_fill(selected == winner, -1))
  for invalid in (math.nan, math.inf, 2.0):
    changed = actual.clone()
    changed[..., 0] = invalid
    with pytest.raises(AssertionError, match="scores"):
      index_margin(scores, changed, selected)
  assert index_margin(scores, actual, selected) == status


def wide_decoder(pinned, seed, dtype=torch.float32, cast=False, *, index_topk=None):
  from copy import deepcopy

  from transformers import AutoModelForCausalLM

  cfg = type(pinned)(
    vocab_size=128,
    hidden_size=48,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    first_k_dense_replace=2,
    kv_lora_rank=12,
    q_lora_rank=20,
    qk_nope_head_dim=pinned.qk_nope_head_dim,
    qk_rope_head_dim=pinned.qk_rope_head_dim,
    v_head_dim=pinned.v_head_dim,
    max_position_embeddings=pinned.max_position_embeddings,
    rope_parameters=pinned.rope_parameters.copy(),
  )
  if index_topk is not None:
    assert cfg.model_type == "deepseek_v32"
    cfg.index_topk = index_topk
  assert cfg.qk_head_dim == 192 and cfg.v_head_dim == 128
  if cfg.model_type == "deepseek_v3":
    assert cfg.rope_interleave
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    ids = torch.randint(2, 127, (2, 10))
  weights = deepcopy(model).double()
  _, grid = yarn_grids(pinned)
  if cast:
    model.to(dtype)
    grid = grid.to(dtype)
  elif dtype != torch.float32:
    with torch.random.fork_rng(devices=[]):
      model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager", dtype=dtype).eval()
    model.load_state_dict(weights.state_dict())
  # Keep the unrounded FP32 parameters as a common FP64 reference for both paths.
  for actual, source in zip(model.parameters(), weights.parameters(), strict=True):
    torch.testing.assert_close(actual, source.to(dtype), rtol=0, atol=0)
  torch.testing.assert_close(model.model.rotary_emb.inv_freq, grid, rtol=0, atol=0)
  return model, weights, ids, grid


class WideScores(TorchFunctionMode):
  """Keep the scaled QK product before the eager path adds the causal mask."""

  def __init__(self):
    super().__init__()
    self.products = []
    self.scores = []
    self.values = []

  def __torch_function__(self, func, types, args=(), kwargs=None):
    out = func(*args, **(kwargs or {}))
    if func is torch.matmul and args[0].ndim == 4:
      if args[0].size(-1) == 192:
        self.products.append((args[0], args[1], out))
      elif args[1].size(-1) == 128:
        self.values.append(args[1])
    if func is torch.Tensor.mul and self.products and args[0] is self.products[-1][2]:
      self.scores.append((args[1], out))
    return out


def wide_export_step(stage, model, grid, gain, inputs, history, expected, scores):
  import attention_numerics as a

  dtype = model.dtype
  mask, pos = inputs["attention_mask"], inputs["position_ids"]
  polar = model.config.model_type == "deepseek_v2"
  case = "mla_complex_yarn_wide" if polar else "mla_rank_pairs_yarn_wide"
  prepared = a.prepare_export(case, model, stage, 2, 3, mask.size(1) - 1)
  table = prepared.wrapper.get_buffer("m.model.rotary_emb.inv_freq")
  torch.testing.assert_close(table, grid, rtol=0, atol=0, msg=f"{stage}.rope.grid")
  inputs.update({f"past_{k}": v for k, v in history.items()})
  with RotaryAttention() as attention:
    outputs = a.replay_program(prepared, inputs, stage, model.config.vocab_size)

  phases = [(name, x) for name, x in attention.phases if not a.is_fake(x)]
  names = ["polar"] if polar else ["cos", "sin"]
  assert sorted(name for name, _ in phases) == names, f"{stage}.rope: phase calls"
  angles = pos[..., None].float() * grid.float()
  for name, value in phases:
    target = angles if polar else angles.repeat(1, 1, 2)
    torch.testing.assert_close(value, target, rtol=0, atol=0, msg=f"{stage}.rope.{name}")

  results = dict(zip(prepared.output_names, outputs, strict=True))
  assert len(results) == len(outputs) and results.keys() == {
    "logits",
    *(f"present_{k}" for k in history),
  }
  errors = attention.errors(stage, expected, mask, dtype, 2, gain=gain)
  attention.check_cache(stage, history, results)
  for name, value in results.items():
    field = f"{stage}.{name}"
    target = expected[name.removeprefix("present_")]
    errors[field] = a.compare_tokens(field, value, target, mask, dtype)
  for i, ((args, options, _), (target, observed)) in enumerate(
    zip(attention.calls, scores, strict=True)
  ):
    # SDPA exposes its inputs. Only the eager score is directly observable.
    q, k = args[:2]
    product = (q.double() @ k.double().transpose(-1, -2)) * options["scale"]
    for role, reference in (("scores", target), ("scores_vs_eager", observed.double())):
      field = f"{stage}.sdpa_{i}.{role}"
      if dtype == torch.float32:
        errors[field] = a.compare(field, product, reference, torch.float64)
      else:
        errors[field] = a.precision_error(product, reference, field)
  return errors, {k: results[f"present_{k}"] for k in history}


@torch.no_grad()
def wide_measurements(model, weights, ids, grid, *, export=False):
  import attention_numerics as a
  from transformers.cache_utils import DynamicLayer

  positions = torch.tensor([tuple(range(163830, 163840)), YARN_SPARSE])
  gain = 1 + 0.1 * weights.config.rope_parameters["mscale_all_dim"] * math.log(40)
  cache = a.ObservedCache(model.config)
  history = {}
  errors = {}
  exported = {}
  past = {}
  start = 0
  for step, end in enumerate((3, 5, 8, 9, 10)):
    stage = f"decode.{step}" if step else "prefill"
    mask = torch.ones_like(ids[:, :end])
    decode = export and start >= 8
    with pytest.MonkeyPatch.context() as patch:
      use_rounded_phases(patch, grid)
      expected = a.reference(
        weights,
        ids[:, :end],
        mask,
        positions[:, :end],
        start,
        include_queries=True,
        include_sdpa=decode,
      )
    inputs = {
      "input_ids": ids[:, start:end],
      "position_ids": positions[:, start:end],
      "attention_mask": mask,
    }
    with WideScores() as trace:
      output = model(**inputs, cache=cache, use_cache=True, output_attentions=True)
    assert output.cache is cache and len(cache.layers) == len(output.attentions) == 2
    assert len(trace.products) == len(trace.scores) == len(trace.values) == 2, f"{stage}.scores"
    observed = {"logits": output.logits}
    for i, layer in enumerate(cache.layers):
      assert isinstance(layer, DynamicLayer)
      observed[f"kv_latent_{i}"] = layer.keys
      observed[f"k_rope_{i}"] = layer.values
      observed[f"probabilities_{i}"] = output.attentions[i]
    cache.check_chunk(stage, history, observed, end - start, 2)
    history = {name: t.clone() for name, t in a.cache_states(observed).items()}
    comparisons = []
    for i, (query, transposed_key, _) in enumerate(trace.products):
      scale, scores = trace.scores[i]
      field = f"{stage}.score_{i}"
      assert scale == 192**-0.5 * gain * gain, f"{field}.scale"
      key = transposed_key.transpose(-2, -1)
      assert torch.equal(key[..., 128:], history[f"k_rope_{i}"].expand(-1, 4, -1, -1))
      observed[f"query_{i}"] = query
      observed[f"expanded_key_{i}"] = key
      observed[f"expanded_value_{i}"] = trace.values[i]
      # Independently score the two blocks, including the gain on static channels.
      q = expected[f"query_{i}"]
      k = expected[f"expanded_key_{i}"]
      static = q[..., :128] @ k[..., :128].transpose(-1, -2)
      rotary = q[..., 128:] @ k[..., 128:].transpose(-1, -2)
      target = (static + rotary) * (gain**2 / math.sqrt(192))
      errors[field] = a.compare_tokens(field, scores, target, mask, model.dtype)
      comparisons.append((target, scores))
    assert observed.keys() == {name for name in expected if not name.startswith("sdpa_")}
    for name, value in observed.items():
      field = f"{stage}.{name}"
      errors[field] = a.compare_tokens(field, value, expected[name], mask, model.dtype)
    if end == 8:
      past = history
    if decode:
      row, past = wide_export_step(stage, model, grid, gain, inputs, past, expected, comparisons)
      exported.update(row)
    start = end
  return exported if export else errors


@pytest.mark.parametrize("pinned_yarn", ["V2", "V3"], indirect=True)
@torch.no_grad()
def test_yarn_wide_decoder(pinned_yarn, monkeypatch):
  import attention_numerics as a
  from recurrent_numerics import NumericalConflict

  model, weights, ids, grid = wide_decoder(pinned_yarn, 770)

  def run():
    return wide_measurements(model, weights, ids, grid)

  clean = run()
  assert len(clean) == 75 and max(clean.values()) < 1e-5
  attn = model.model.layers[0].self_attn
  with monkeypatch.context() as patch:
    patch.setattr(attn, "scaling", 192**-0.5)
    with pytest.raises(AssertionError, match="prefill.score_0.scale"):
      run()

  expand = attn.expand_kv

  def dropped_static(*args, **kwargs):
    k, v = expand(*args, **kwargs)
    if k.size(-2) == 9:
      k[..., :128] = 0
    return k, v

  with monkeypatch.context() as patch:
    patch.setattr(attn, "expand_kv", dropped_static)
    with pytest.raises(NumericalConflict, match="decode.3.score_0"):
      run()

  record = WideScores.__torch_function__

  def missing_score(trace, *args, **kwargs):
    out = record(trace, *args, **kwargs)
    trace.scores.clear()
    return out

  with monkeypatch.context() as patch:
    patch.setattr(WideScores, "__torch_function__", missing_score)
    with pytest.raises(AssertionError, match="prefill.scores"):
      run()

  update = a.ObservedCache.update

  def corrupt_history(cache, key, value, layer, *args, **kwargs):
    if layer == 0 and cache.get_seq_length() == 8:
      cache.layers[0].values[..., 0, 18] += 1
    return update(cache, key, value, layer, *args, **kwargs)

  with monkeypatch.context() as patch:
    patch.setattr(a.ObservedCache, "update", corrupt_history)
    with pytest.raises(NumericalConflict, match="decode.3.k_rope_0: changed history"):
      run()
  assert run() == clean


def check_wide_errors(dtype: torch.dtype, errors: dict, *, export=False) -> None:
  # T1006 and T1011. Absolute and relative L2 maxima in input epsilon units.
  if dtype not in (torch.bfloat16, torch.float16):
    raise ValueError("uncalibrated wide MLA precision")
  half = dtype == torch.float16
  limits: dict[str, tuple[float, float]] = {"logits": (1, 4 if export and half else 2)}
  for i in range(2):
    if export:
      limits[f"present_kv_latent_{i}"] = (8, 2)
      limits[f"present_k_rope_{i}"] = (1, 2)
      for role in ("query_nope", "query_rope", "key_nope", "key_rope", "value"):
        limits[f"sdpa_{i}.{role}"] = (1, 2)
      limits[f"sdpa_{i}.context"] = (0.5, 4)
      limits[f"sdpa_{i}.scores"] = (0.25 if half else 0.125, 4)
      limits[f"sdpa_{i}.scores_vs_eager"] = (0.125, 2)
      continue
    limits[f"kv_latent_{i}"] = (8, 2)
    limits[f"score_{i}"] = (0.125, 2)
    limits[f"probabilities_{i}"] = (0.5, 0.5)
    for role in ("k_rope", "query", "expanded_key", "expanded_value"):
      limits[f"{role}_{i}"] = (1, 2)
  stages = ("prefill", "decode.1", "decode.2", "decode.3", "decode.4")
  if export:
    stages = stages[-2:]
  required = {f"{stage}.{name}": bound for stage in stages for name, bound in limits.items()}
  check_measurements(dtype, errors, required)


def check_measurements(dtype, errors, required):
  if errors.keys() != required.keys():
    raise ValueError("incomplete wide MLA fields")
  for field, row in errors.items():
    storage = dtype
    if field.endswith((".scores", ".scores_vs_eager")):
      storage = torch.float64
    elif field.endswith(
      (".index_scores_0", ".index_scores_1", ".router_logits_1", ".expert_weights_1")
    ):
      storage = torch.float32
    if (
      not isinstance(row, dict)
      or row.keys() != {"device", "dtype", "absolute", "relative"}
      or row["device"] != "cpu"
      or row["dtype"] != str(storage)
    ):
      raise ValueError(f"{field}: invalid measurement")
    absolute, relative = required[field]
    for key, limit in (("absolute", absolute), ("relative", relative)):
      value = row[key]
      if type(value) is not float or not 0 <= value <= limit * torch.finfo(dtype).eps:
        raise ValueError(f"{field}.{key}: invalid or excessive error {value}")


@pytest.mark.parametrize("pinned_yarn", ["V2", "V3"], indirect=True)
@pytest.mark.parametrize("dtype,cast", LOW_PRECISION)
@pytest.mark.parametrize("seed", range(771, 783))
def test_yarn_wide_precision(pinned_yarn, dtype, cast, seed):
  errors = wide_measurements(*wide_decoder(pinned_yarn, seed, dtype, cast))
  check_wide_errors(dtype, errors)


@pytest.mark.parametrize("pinned_yarn", ["V3"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_yarn_wide_limits(pinned_yarn, dtype):
  errors = wide_measurements(*wide_decoder(pinned_yarn, 771, dtype, False))

  def check(field, **edits):
    check_wide_errors(dtype, {**errors, field: {**errors[field], **edits}})

  check_wide_errors(dtype, errors)
  for field in errors:
    missing = errors.copy()
    del missing[field]
    with pytest.raises(ValueError, match="fields"):
      check_wide_errors(dtype, missing)
    for metric in ("absolute", "relative"):
      for bad in (None, False, -1.0, math.inf, math.nan, 1.0):
        with pytest.raises(ValueError, match=f"{field}.{metric}"):
          check(field, **{metric: bad})
  for role, absolute, relative in (
    ("kv_latent_0", 8, 2),
    ("score_1", 0.125, 2),
    ("probabilities_0", 0.5, 0.5),
    ("logits", 1, 2),
  ):
    field = f"decode.4.{role}"
    for metric, limit in (("absolute", absolute), ("relative", relative)):
      boundary = limit * torch.finfo(dtype).eps
      check(field, **{metric: boundary})
      with pytest.raises(ValueError, match=f"{field}.{metric}"):
        check(field, **{metric: math.nextafter(boundary, math.inf)})
  with pytest.raises(ValueError, match="decode.4.score_1"):
    check("decode.4.score_1", dtype="torch.float32")
  check_wide_errors(dtype, errors)


@pytest.mark.parametrize("pinned_yarn", ["V3"], indirect=True)
@torch.no_grad()
def test_yarn_wide_latent_replay(pinned_yarn):
  import attention_numerics as a

  # Isolate the original 4-epsilon miss at token nine from any cache handoff error.
  model, weights, ids, grid = wide_decoder(pinned_yarn, 776, torch.bfloat16, True)
  positions = torch.tensor([tuple(range(163830, 163840)), YARN_SPARSE])
  mask = torch.ones_like(ids)
  cache = None
  start = 0
  for end in (3, 5, 8, 9, 10):
    cache = model(
      input_ids=ids[:, start:end],
      position_ids=positions[:, start:end],
      attention_mask=mask[:, :end],
      cache=cache,
      use_cache=True,
    ).cache
    start = end
    if end < 9:
      continue
    inputs = ids[:, :end], mask[:, :end], positions[:, :end]
    full = model(
      input_ids=inputs[0], attention_mask=inputs[1], position_ids=inputs[2], use_cache=True
    )
    latent = cache.layers[1].keys
    torch.testing.assert_close(latent, full.cache.layers[1].keys, rtol=0, atol=0)
    with pytest.MonkeyPatch.context() as patch:
      use_rounded_phases(patch, grid)
      target = a.reference(weights, *inputs, 0)["kv_latent_1"]
    error = (latent.double() - target).abs()
    assert float(error.max()) <= 8 * torch.finfo(torch.bfloat16).eps


@pytest.mark.parametrize("pinned_yarn", ["V2", "V3"], indirect=True)
@pytest.mark.parametrize(
  "dtype,cast", [pytest.param(torch.float32, False, id="fp32"), *LOW_PRECISION]
)
def test_yarn_wide_preparation(pinned_yarn, dtype, cast, monkeypatch):
  import attention_numerics as a
  from recurrent_numerics import NumericalConflict

  model, _, _, grid = wide_decoder(pinned_yarn, 770, dtype, cast)
  base = "mla_complex_yarn" if pinned_yarn.model_type == "deepseek_v2" else "mla_rank_pairs_yarn"
  assert a.config(base).qk_rope_head_dim == 8

  def prepare():
    prepared = a.prepare_export(base + "_wide", model, "decode.3", 2, 3, 8)
    table = prepared.wrapper.get_buffer("m.model.rotary_emb.inv_freq")
    torch.testing.assert_close(table, grid, rtol=0, atol=0)
    return prepared.wrapper.get_submodule("m")

  live = prepare()
  attn = live.get_submodule("model.layers.1.self_attn")
  assert attn.get_parameter("q_b_proj.weight").shape == (4 * 192, 20)
  assert attn.get_parameter("kv_b_proj.weight").shape == (4 * 256, 12)
  if dtype != torch.float32:
    return

  for name in (
    "q_lora_rank",
    "kv_lora_rank",
    "qk_head_dim",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
  ):
    with monkeypatch.context() as patch:
      patch.setattr(model.config, name, None if name == "q_lora_rank" else 1)
      with pytest.raises(ValueError, match=f"decode.3.{name}"):
        prepare()

  original = a.prepare_meta_model

  def edit(*args, **kwargs):
    prepared = original(*args, **kwargs)
    meta = prepared.wrapper.get_submodule("m")
    if fault == "rank":
      patch.setattr(meta.config, "q_lora_rank", 16)
    else:
      rope = meta.get_submodule("model.rotary_emb")
      grid = None if fault == "missing" else rope.get_buffer("inv_freq")[:4]
      rope.register_buffer("inv_freq", grid, persistent=False)
    return prepared

  for fault in ("rank", "missing", "short"):
    with monkeypatch.context() as patch:
      patch.setattr(a, "prepare_meta_model", edit)
      field = "q_lora_rank" if fault == "rank" else "rope"
      with pytest.raises(ValueError, match=f"decode.3.{field}") as error:
        prepare()
      assert isinstance(error.value, NumericalConflict) == (fault != "missing")
  prepare()


@pytest.mark.parametrize("pinned_yarn", ["V2", "V3"], indirect=True)
def test_yarn_wide_export(pinned_yarn, monkeypatch):
  import attention_numerics as a
  from recurrent_numerics import NumericalConflict

  args = wide_decoder(pinned_yarn, 770)

  def replay():
    return wide_measurements(*args, export=True)

  original = a.replay_program
  handoff = {}

  def observe(prepared, inputs, stage, vocab):
    if stage == "decode.4":
      assert len(handoff) == 4
      assert all(inputs[name] is value for name, value in handoff.items())
    outputs = original(prepared, inputs, stage, vocab)
    if stage == "decode.3":
      for name, value in zip(prepared.output_names, outputs, strict=True):
        if name.startswith("present_"):
          handoff[name.replace("present_", "past_")] = value
    return outputs

  monkeypatch.setattr(a, "replay_program", observe)
  clean = replay()
  assert len(clean) == 42 and max(clean.values()) < 1e-5
  for step in (3, 4):
    for i in range(2):
      for role in ("scores", "scores_vs_eager"):
        assert clean[f"decode.{step}.sdpa_{i}.{role}"] < 1e-7

  record = RotaryAttention.__torch_function__

  def edit(self, func, types, args=(), kwargs=None):
    out = record(self, func, types, args, kwargs)
    if len(self.calls) == 2 and self.calls[1][0][1].size(-2) == 9:
      if fault == "missing":
        self.calls.pop()
      elif fault == "phase":
        self.phases.clear()
      elif fault == "scale":
        self.calls[1][1]["scale"] = 192**-0.5
      elif fault == "latent":
        self.latent_reads[1][1][1, 0, 0, 0] = 99
    return out

  for fault, error, pattern in (
    ("missing", ValueError, "decode.3: missing SDPA"),
    ("phase", AssertionError, "decode.3.rope"),
    ("scale", NumericalConflict, "decode.3.sdpa_1.scale"),
    ("latent", NumericalConflict, "decode.3.sdpa_1.kv_latent: changed history"),
  ):
    with monkeypatch.context() as patch:
      patch.setattr(RotaryAttention, "__torch_function__", edit)
      with pytest.raises(error, match=pattern):
        replay()

  compare = a.compare_tokens

  def swap_rows(field, actual, *rest):
    result = compare(field, actual, *rest)
    if field == "decode.4.score_1":
      # Change only the eager observation after its independent prefix comparison.
      actual.copy_(actual.flip(0))
    return result

  with monkeypatch.context() as patch:
    patch.setattr(a, "compare_tokens", swap_rows)
    with pytest.raises(NumericalConflict, match="decode.4.sdpa_1.scores_vs_eager"):
      replay()
  assert replay() == clean


@pytest.mark.parametrize("pinned_yarn", ["V2", "V3"], indirect=True)
@pytest.mark.parametrize("dtype,cast", LOW_PRECISION)
@pytest.mark.parametrize("seed", range(783, 789))
def test_yarn_wide_export_precision(pinned_yarn, dtype, cast, seed):
  errors = wide_measurements(*wide_decoder(pinned_yarn, seed, dtype, cast), export=True)
  check_wide_errors(dtype, errors, export=True)


@pytest.mark.parametrize("pinned_yarn", ["V2"], indirect=True)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_yarn_wide_export_limits(pinned_yarn, dtype):
  errors = wide_measurements(*wide_decoder(pinned_yarn, 783, dtype, True), export=True)
  check_wide_errors(dtype, errors, export=True)
  for field, row in errors.items():
    missing = errors.copy()
    del missing[field]
    with pytest.raises(ValueError, match="fields"):
      check_wide_errors(dtype, missing, export=True)
    for key, value in (("device", "meta"), ("dtype", "torch.float32"), ("extra", 0)):
      with pytest.raises(ValueError, match=field):
        check_wide_errors(dtype, {**errors, field: {**row, key: value}}, export=True)
    for metric in ("absolute", "relative"):
      for bad in (None, False, -1.0, math.inf, math.nan, 1.0):
        with pytest.raises(ValueError, match=f"{field}.{metric}"):
          check_wide_errors(dtype, {**errors, field: {**row, metric: bad}}, export=True)
  half = dtype == torch.float16
  for name, absolute, relative in (
    ("sdpa_1.scores", 0.25 if half else 0.125, 4),
    ("sdpa_1.scores_vs_eager", 0.125, 2),
    ("sdpa_0.context", 0.5, 4),
    ("logits", 1, 4 if half else 2),
  ):
    field = f"decode.4.{name}"
    for metric, limit in (("absolute", absolute), ("relative", relative)):
      edge = limit * torch.finfo(dtype).eps
      modified = {**errors, field: {**errors[field], metric: edge}}
      check_wide_errors(dtype, modified, export=True)
      modified[field][metric] = math.nextafter(edge, math.inf)
      with pytest.raises(ValueError, match=f"{field}.{metric}"):
        check_wide_errors(dtype, modified, export=True)
  check_wide_errors(dtype, errors, export=True)


def test_wide_export_uncalibrated():
  with pytest.raises(ValueError, match="uncalibrated"):
    check_wide_errors(torch.float32, {}, export=True)
