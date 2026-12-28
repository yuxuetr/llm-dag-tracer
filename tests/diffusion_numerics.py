"""Independent CPU checks for a seeded PixArt denoiser, without a pipeline or checkpoint."""

import hashlib
import json
import math
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from typing import Any

import torch
import transformers
from attention_numerics import attend
from recurrent_numerics import NumericalConflict, compare, project, replay_program, rms
from torch import Tensor
from torch.nn import functional as F

from llm_dag_tracer.diffusers_loader import prepare_diffusers_config_dict

CONFIG: dict[str, Any] = {
  "num_attention_heads": 4,
  "attention_head_dim": 8,
  "in_channels": 4,
  "out_channels": 8,
  "num_layers": 2,
  "caption_channels": 24,
  "cross_attention_dim": 32,
  "sample_size": 8,
  "patch_size": 2,
}


def fixture(width: int, *, masked: bool) -> tuple[Any, dict[str, Tensor]]:
  from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel

  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(618)
    model = PixArtTransformer2DModel(**CONFIG).eval().float()
    inputs = {
      "hidden_states": torch.randn(2, 4, 8, width),
      "encoder_hidden_states": torch.randn(2, 5, 24),
      "timestep": torch.tensor([7.0, 31.0]),
    }
    if masked:
      inputs["encoder_attention_mask"] = torch.tensor([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]])
  return model, inputs


def gelu(x: Tensor) -> Tensor:
  return x * 0.5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def normalized(x: Tensor) -> Tensor:
  return rms(x - x.mean(-1, keepdim=True), 1e-6)


def attention(layer, queries: Tensor, context: Tensor, mask: Tensor | None = None) -> Tensor:
  def heads(linear, x):
    return project(linear, x).unflatten(-1, (4, 8)).transpose(1, 2)

  q, k, v = heads(layer.to_q, queries), heads(layer.to_k, context), heads(layer.to_v, context)
  allowed = torch.tensor(True) if mask is None else mask[:, None, None, None, :].bool()
  out, _ = attend(q, k, v, allowed)
  return project(layer.to_out[0], out)


def reference(weights, inputs: dict[str, Tensor]) -> dict[str, Tensor]:
  latent = inputs["hidden_states"].double()
  conv = weights.pos_embed.proj
  patches = latent.unfold(2, 2, 2).unfold(3, 2, 2)
  grid = torch.einsum("bcyxij,ocij->byxo", patches, conv.weight) + conv.bias
  batch, height, width, _ = grid.shape
  # The nominal 8x8 latent has four cells per axis. Width is encoded first.
  cells = torch.tensor(
    [(x * 4 / width, y * 4 / height) for y in range(height) for x in range(width)],
    dtype=torch.float64,
  )
  angle = cells[:, :, None] / 10000 ** (torch.arange(8, dtype=torch.float64) / 8)
  x = grid.flatten(1, 2) + torch.cat([angle.sin(), angle.cos()], -1).flatten(1)

  t = inputs["timestep"].double()[:, None] / 10000 ** (torch.arange(128, dtype=torch.float64) / 128)
  time = torch.cat([t.cos(), t.sin()], -1)
  embed = weights.adaln_single.emb.timestep_embedder
  time = project(embed.linear_2, F.silu(project(embed.linear_1, time)))
  mod = project(weights.adaln_single.linear, F.silu(time))

  caption = weights.caption_projection
  text = project(caption.linear_1, inputs["encoder_hidden_states"].double())
  text = project(caption.linear_2, gelu(text))
  expected = {"patches": x, "time": time, "modulation": mod, "caption": text}
  for i, block in enumerate(weights.transformer_blocks):
    key = f"block.{i}."
    factors = block.scale_shift_table + mod.reshape(batch, 6, -1)
    shift, scale, gate, ff_shift, ff_scale, ff_gate = factors.chunk(6, dim=1)
    query = normalized(x) * (1 + scale) + shift
    local = attention(block.attn1, query, query)
    x = x + gate * local
    cross = attention(block.attn2, x, text, inputs.get("encoder_attention_mask"))
    x = x + cross
    ff = block.ff.net
    hidden = normalized(x) * (1 + ff_scale) + ff_shift
    update = project(ff[2], gelu(project(ff[0].proj, hidden)))
    x = x + ff_gate * update
    expected[key + "self"] = local
    expected[key + "cross"] = cross
    expected[key + "ff"] = update
    expected[key + "output"] = x

  shift, scale = (weights.scale_shift_table + time[:, None]).chunk(2, dim=1)
  rows = project(weights.proj_out, normalized(x) * (1 + scale) + shift)
  expected["projection"] = rows
  # The output projection packs four neighbors, each with eight channels.
  channels = rows.reshape(batch, height, width, 4, 8).permute(0, 4, 3, 1, 2)
  expected["sample"] = F.pixel_shuffle(channels.flatten(1, 2), 2)
  return expected


def eager(model, inputs: dict[str, Tensor]):
  seen = {}
  with ExitStack() as stack:

    def observe(layer, *fields):
      def capture(module, args, output):
        for field, value in zip(
          fields, output if isinstance(output, tuple) else (output,), strict=True
        ):
          if value is None:
            raise ValueError(f"{field}: missing measurement")
          seen[field] = value.clone()

      stack.enter_context(layer.register_forward_hook(capture))

    observe(model.pos_embed, "patches")
    observe(model.adaln_single, "modulation", "time")
    observe(model.caption_projection, "caption")
    for i, block in enumerate(model.transformer_blocks):
      observe(block.attn1, f"block.{i}.self")
      observe(block.attn2, f"block.{i}.cross")
      observe(block.ff, f"block.{i}.ff")
      observe(block, f"block.{i}.output")
    observe(model.proj_out, "projection")
    seen["sample"] = model(**inputs).sample
  return seen


def replay(model, inputs: dict[str, Tensor]) -> Tensor:
  if "encoder_attention_mask" in inputs:
    raise ValueError("PixArt export has no caption mask input")
  batch, _, height, width = inputs["hidden_states"].shape
  prepared = prepare_diffusers_config_dict(
    CONFIG.copy(),
    cls_name="PixArtTransformer2DModel",
    batch_size=batch,
    seq_len=inputs["encoder_hidden_states"].size(1),
    fold_layers=False,
    dtype_override="float32",
    height=height * 8,
    width=width * 8,
  )
  if prepared.output_names != ["sample"]:
    raise NumericalConflict("pixart.outputs: expected sample")
  live = prepared.wrapper.get_submodule("m")
  live.load_state_dict(deepcopy(model.state_dict()), assign=True)
  # Diffusers keeps the nominal square position grid out of the state dict.
  live.get_submodule("pos_embed").pos_embed = model.pos_embed.pos_embed.clone()
  return replay_program(prepared, inputs, "pixart")


@torch.no_grad()
def measure(width: int, *, masked: bool = False, exported: bool = False):
  errors = {}
  row = {
    "mode": "export" if exported else "eager",
    "latent_shape": [2, 4, 8, width],
    "masked": masked,
    "max_absolute_errors": errors,
  }
  try:
    import diffusers

    row["diffusers"] = diffusers.__version__
    model, inputs = fixture(width, masked=masked)
    row["timesteps"] = inputs["timestep"].tolist()
    row["caption_shape"] = list(inputs["encoder_hidden_states"].shape)
    row["config_sha256"] = hashlib.sha256(model.to_json_string().encode()).hexdigest()
    if len(model.transformer_blocks) != CONFIG["num_layers"]:
      raise NumericalConflict("unexpected denoiser depth")
    expected = reference(deepcopy(model).double(), inputs)
    if exported:
      expected = {"sample": expected["sample"]}
      actual = {"sample": replay(model, inputs)}
    else:
      actual = eager(model, inputs)
    for name, target in expected.items():
      errors[name] = compare(name, actual.get(name), target)
    row.update(status="verified", sample_shape=list(actual["sample"].shape))
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (RuntimeError, ValueError, ImportError) as exc:
    row.update(status="unknown", reason=str(exc))
  return row


if __name__ == "__main__":
  profiles = [
    measure(8),
    measure(12),
    measure(12, masked=True),
    measure(8, exported=True),
    measure(12, exported=True),
  ]
  counts = Counter(row["status"] for row in profiles)
  report = {
    "scope": "synthetic_cpu_pixart_denoiser",
    "seed": 618,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "profiles": profiles,
    "counts": counts,
  }
  print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
  raise SystemExit(int(counts["verified"] != len(profiles)))
