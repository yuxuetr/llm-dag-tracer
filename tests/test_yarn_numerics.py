"""Weight-free YaRN measurements on the released DeepSeek rotary dimensions."""

import json
import math

import pytest
import torch
from checkpoint_cohort import unpack_pair
from test_attention_numerics import YARN_SPARSE, RotaryAttention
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
