"""Weight-free YaRN measurements on the released DeepSeek rotary dimensions."""

import json
import math

import pytest
import torch
from checkpoint_cohort import unpack_pair
from test_attention_numerics import RotaryAttention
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
