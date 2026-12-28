"""Qwen2.5-VL and Qwen2-Audio checks from pixels or mel frames through cached decoding."""

import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch
import transformers
from attention_numerics import attend, dense, rotate
from recurrent_numerics import NumericalConflict, compare, project, rms
from torch import Tensor
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl

from llm_dag_tracer.verify import _vision_windows

MODEL_SHA256 = hashlib.sha256(Path(modeling_qwen2_5_vl.__file__).read_bytes()).hexdigest()
LOCKED_SHA256 = "2f1118824e9621907ff4d62870fe0256b82780420332cff16c0905e054053ad3"


def fixture(*, mixed: bool = False):
  temporal = 2 if mixed else 1
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(614)
    cfg = Qwen2_5_VLConfig(
      text_config={
        "bos_token_id": 1,
        "eos_token_id": 2,
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rope_parameters": {
          "rope_type": "default",
          "rope_theta": 10000.0,
          "mrope_section": [2, 3, 3],
        },
      },
      vision_config={
        "tokens_per_second": 4,
        "depth": 2 if mixed else 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 4,
        "out_hidden_size": 64,
        "patch_size": 2,
        "temporal_patch_size": temporal,
        "spatial_merge_size": 2,
        "window_size": 8,
        "fullatt_block_indexes": [1] if mixed else [],
      },
      image_token_id=120,
      video_token_id=121,
      vision_start_token_id=122,
      vision_end_token_id=123,
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval().float()
    image = [120] * 6
    video = [121] * 4
    ids = torch.tensor(
      [
        [1, 122, *image, 123, 27, 122, *video, 123, 2],
        [1, 122, *video, 123, 29, 122, *image, 123, 2],
      ]
    )
    inputs = {
      "input_ids": ids,
      "pixel_values": torch.randn(48, 12 * temporal),
      "image_grid_thw": torch.tensor([[1, 4, 6], [1, 6, 4]]),
      "pixel_values_videos": torch.randn(32, 12 * temporal),
      "video_grid_thw": torch.tensor([[2, 2, 4], [2, 4, 2]]),
      "mm_token_type_ids": (ids == 120).int() + 2 * (ids == 121).int(),
      "use_cache": True,
    }
  return model, inputs


def visual_reference(tower, pixels: Tensor, grid: Tensor):
  """Enumerate 2x2 merge groups in raster order, then visit windows of 2x2 groups."""
  layout = [(t, h // 2, w // 2) for t, h, w in grid.tolist()]
  order, cuts, frame_cuts = _vision_windows(layout, window=2, merge=2)
  coords = torch.tensor(
    [
      (2 * row + y, 2 * col + x)
      for frames, height, width in layout
      for _ in range(frames)
      for row in range(height)
      for col in range(width)
      for y in range(2)
      for x in range(2)
    ],
    dtype=torch.float64,
  )
  # Each input row is exactly one C,T,H,W kernel footprint with no overlap.
  patches = pixels.double() @ tower.patch_embed.proj.weight.flatten(1).T
  indices = (torch.tensor(order)[:, None] * 4 + torch.arange(4)).flatten()
  # Each 8-wide head uses two frequencies per axis and split-half rotation.
  angles = (coords[indices, :, None] / torch.tensor([1, 100])).flatten(1)
  hidden = patches[indices]
  phase = torch.polar(torch.ones_like(angles), angles)

  def axial(heads: Tensor) -> Tensor:
    z = torch.complex(*heads.chunk(2, dim=-1)) * phase
    return torch.cat((z.real, z.imag), -1).unsqueeze(0)

  expected = {"patches": patches}
  for i, block in enumerate(tower.blocks):
    key = f"block.{i}."
    qkv = project(block.attn.qkv, rms(hidden, 1e-6) * block.norm1.weight)
    q, k, v = qkv.reshape(-1, 3, 4, 8).permute(1, 2, 0, 3).unbind(0)
    # The second layer can cross windows but never temporal groups or media.
    # Use a dense mask independently of the live layer's configured splits.
    boundaries = torch.tensor(cuts if i == 0 else frame_cuts, dtype=torch.int32)
    segment = torch.bucketize(torch.arange(len(hidden)), boundaries[1:], right=True)
    out, _ = attend(axial(q), axial(k), v.unsqueeze(0), segment[:, None] == segment)
    attention = project(block.attn.proj, out[0])
    residual = hidden + attention
    mlp = dense(block.mlp, rms(residual, 1e-6) * block.norm2.weight)
    expected[key + "input"] = hidden
    expected[key + "cuts"] = boundaries
    expected[key + "cos"] = angles.cos().repeat(1, 2)
    expected[key + "sin"] = angles.sin().repeat(1, 2)
    expected[key + "qkv"] = qkv
    expected[key + "attention"] = attention
    expected[key + "mlp"] = mlp
    hidden = residual + mlp
    expected[key + "output"] = hidden
  rows = projected(tower.merger, hidden)
  return expected, hidden, rows[torch.tensor(order).argsort()]


def watch_visual(stack: ExitStack, tower):
  captures: list[dict[str, Tensor]] = []

  def begin(module, args):
    captures.append({})

  def watch_output(layer, field):
    def save(module, args, output):
      captures[-1][field] = output.clone()

    stack.enter_context(layer.register_forward_hook(save))

  def block_input(key, module, args):
    captures[-1][key + "input"] = args[0].clone()

  def attention(key, module, args, kwargs):
    factors = kwargs.get("position_embeddings")
    if not isinstance(factors, tuple) or len(factors) != 2:
      raise ValueError(f"missing vision {key}rotary factors")
    for name, value in (
      ("cuts", kwargs.get("cu_seqlens")),
      ("cos", factors[0]),
      ("sin", factors[1]),
    ):
      if value is None:
        raise ValueError(f"missing vision {key}{name}")
      captures[-1][key + name] = value.clone()

  stack.enter_context(tower.register_forward_pre_hook(begin))
  watch_output(tower.patch_embed, "patches")
  for i, block in enumerate(tower.blocks):
    key = f"block.{i}."
    stack.enter_context(block.register_forward_pre_hook(partial(block_input, key)))
    stack.enter_context(
      block.attn.register_forward_pre_hook(partial(attention, key), with_kwargs=True)
    )
    watch_output(block.attn.qkv, key + "qkv")
    watch_output(block.attn, key + "attention")
    watch_output(block.mlp, key + "mlp")
    watch_output(block, key + "output")
  return captures


def projected(merger, hidden: Tensor):
  hidden = rms(hidden, 1e-6) * merger.ln_q.weight
  x = project(merger.mlp[0], hidden.reshape(-1, 128))
  return project(merger.mlp[2], 0.5 * x * (1 + torch.erf(x / 2**0.5)))


def coordinates(seconds: tuple[float, float]):
  """Enumerate merged cells and advance text beyond the largest T/H/W coordinate."""
  image_a = [(0, y, x) for y in range(2) for x in range(3)]
  image_b = [(0, y, x) for y in range(3) for x in range(2)]
  video_a = [(int(4 * seconds[0] * t), 0, x) for t in range(2) for x in range(2)]
  video_b = [(int(4 * seconds[1] * t), y, 0) for t in range(2) for y in range(2)]
  positions = []
  for first, second in ((image_a, video_a), (video_b, image_b)):
    row = [(0, 0, 0), (1, 1, 1)]
    for grid, text_length in ((first, 3), (second, 4)):
      start = row[-1][0] + 1
      row.extend((start + t, start + y, start + x) for t, y, x in grid)
      after = start + max(max(cell) for cell in grid) + 1
      row.extend((i, i, i) for i in range(after, after + text_length))
    positions.append(row)
  return torch.tensor(positions).permute(2, 0, 1)


def language(weights, hidden: Tensor, pos: Tensor, mask: Tensor | None = None):
  model = weights.model.language_model
  layer = model.layers[0]
  attn = layer.self_attn
  eps = model.config.rms_norm_eps
  x = rms(hidden, eps) * layer.input_layernorm.weight

  def qk(linear):
    heads = project(linear, x).unflatten(-1, (-1, 16)).transpose(1, 2)
    if pos.ndim == 2:
      return rotate(heads, pos, 10000.0)
    # Frequencies 0–1 use time, 2–4 height and 5–7 width in both halves.
    parts = [rotate(heads, axis, 10000.0).split([2, 3, 3] * 2, -1) for axis in pos]
    return torch.cat([parts[i % 3][i] for i in range(6)], -1)

  q, k = qk(attn.q_proj), qk(attn.k_proj)
  v = project(attn.v_proj, x).reshape_as(k.transpose(1, 2)).transpose(1, 2)
  index = torch.arange(hidden.size(1))
  allowed = index[:, None] >= index
  if mask is not None:
    allowed = allowed & mask[:, None, None, None, :].bool()
  y, _ = attend(q, k, v, allowed)
  hidden = hidden + project(attn.o_proj, y)
  hidden = hidden + dense(layer.mlp, rms(hidden, eps) * layer.post_attention_layernorm.weight)
  logits = project(weights.lm_head, rms(hidden, eps) * model.norm.weight)
  return k, v, logits


@torch.no_grad()
def measure(seconds: tuple[float, float], *, mixed: bool = False, padded: bool = False) -> dict:
  if len(seconds) != 2 or any(
    type(s) not in (int, float) or not 0 < s <= torch.finfo(torch.float32).max for s in seconds
  ):
    return {"status": "unknown", "reason": "invalid video time intervals"}
  timing = torch.tensor(seconds, dtype=torch.float32)
  if timing.eq(0).any():
    return {"status": "unknown", "reason": "video time interval underflow in FP32"}
  try:
    model, inputs = fixture(mixed=mixed)
  except (ValueError, RuntimeError) as exc:
    return {"seconds_per_grid": seconds, "status": "unknown", "reason": str(exc)}
  # Keep the same pixels, token rows and weights. Do not inherit native rope_deltas.
  control = deepcopy(model) if padded or seconds[0] != seconds[1] else None
  if padded:
    inputs["input_ids"] = inputs["input_ids"].clone()
    inputs["input_ids"][1, 0] = 0
  row = _measure(model, inputs, seconds, timing, mixed, padded, explicit=False)
  if control is not None:
    row["explicit_position_control"] = _measure(
      control, inputs, seconds, timing, mixed, padded, explicit=True
    )
  return row


def _check(row, name, actual, target):
  errors, conflicts = row["max_absolute_errors"], row["conflicts"]
  dtype = torch.float32 if target.is_floating_point() else target.dtype
  try:
    errors[name] = compare(name, actual, target, dtype)
  except NumericalConflict as exc:
    conflicts.append(name)
    if name.endswith(".cuts"):
      # A missing boundary changes the vector length. Still measure the numerical effect.
      row.setdefault("boundary_conflicts", {})[name] = str(exc)
      return
    if not isinstance(actual, Tensor) or actual.shape != target.shape or actual.dtype != dtype:
      raise
    errors[name] = (actual.double() - target).abs().max().item()


def audio_fixture():
  with torch.random.fork_rng(devices=[]):
    torch.default_generator.manual_seed(714)
    cfg = transformers.Qwen2AudioConfig(
      audio_token_index=120,
      audio_config={
        "num_mel_bins": 8,
        "d_model": 32,
        "encoder_attention_heads": 4,
        "encoder_layers": 1,
        "encoder_ffn_dim": 48,
        "max_source_positions": 8,
      },
      text_config={
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
      },
    )
    model = transformers.Qwen2AudioForConditionalGeneration(cfg).eval().float()
    mask = torch.arange(16)[None, :] < torch.tensor([[16], [9]])
    mel = torch.randn(2, 8, 16) * mask[:, None]
    ids = torch.tensor([[1, 120, 120, 120, 120, 22, 31, 33], [0, 0, 1, 120, 120, 23, 34, 36]])
  return model, ids, mel, mask.long()


def audio_reference(parent, mel: Tensor):
  """Enumerate the two convolutions, valid keys and pairs before text projection."""
  tower = parent.audio_tower
  x = mel.double()
  for conv, stride in ((tower.conv1, 1), (tower.conv2, 2)):
    windows = torch.nn.functional.pad(x, (1, 1)).unfold(2, 3, stride)
    x = torch.einsum("bctk,ock->bot", windows, conv.weight) + conv.bias[:, None]
    x = x * (1 + torch.erf(x / 2**0.5)) / 2
  x = x.transpose(1, 2) + tower.embed_positions.weight
  block = tower.layers[0]

  def norm(layer, values):
    centered = values - values.mean(-1, keepdim=True)
    return rms(centered, 1e-5) * layer.weight + layer.bias

  def heads(layer):
    return project(layer, normalized).unflatten(-1, (4, 8)).transpose(1, 2)

  normalized = norm(block.self_attn_layer_norm, x)
  attn = block.self_attn
  valid = torch.arange(8) < torch.tensor([[8], [5]])
  y, _ = attend(
    heads(attn.q_proj), heads(attn.k_proj), heads(attn.v_proj), valid[:, None, None, None, :]
  )
  x = x + project(attn.out_proj, y)
  y = project(block.fc1, norm(block.final_layer_norm, x))
  x = x + project(block.fc2, y * (1 + torch.erf(y / 2**0.5)) / 2)
  encoded = norm(tower.layer_norm, (x[:, ::2] + x[:, 1::2]) / 2)
  return encoded, project(parent.multi_modal_projector.linear, encoded)


@torch.no_grad()
def measure_audio() -> dict:
  """Check the expanded audio prompt and forced continuation with explicit positions."""
  row = {"max_absolute_errors": {}, "conflicts": [], "audio_tokens": [4, 2], "left_padding": [0, 2]}
  check = partial(_check, row)
  try:
    model, ids, mel, feature_mask = audio_fixture()
    row["config_sha256"] = hashlib.sha256(
      model.config.to_json_string(use_diff=False).encode()
    ).hexdigest()
    weights = deepcopy(model).double()
    encoder, projected_audio = audio_reference(weights.model, mel)
    hidden = weights.model.language_model.embed_tokens.weight[ids]
    # Use the individual spans directly. A flattened scatter can preserve
    # the total while assigning one sample's feature to another sample.
    hidden[0, 1:5] = projected_audio[0]
    hidden[1, 3:5] = projected_audio[1, :2]
    mask = ids.ne(0).long()
    positions = (mask.cumsum(1) - 1).clamp_min(0)
    seen = {}

    def capture(module, args, kwargs):
      value = kwargs.get("inputs_embeds")
      if value is not None:
        seen["embeddings"] = value.clone()

    def observe(module, args, out):
      name = "encoder" if module is model.model.audio_tower else "projection"
      value = out.last_hidden_state if name == "encoder" else out
      if value is not None:
        seen[name] = value.clone()

    cache = None
    with model.model.language_model.register_forward_pre_hook(capture, with_kwargs=True):
      for step in range(3):
        stage = f"decode.{step}" if step else "prefill"
        end = 6 + step
        start = end - 1 if step else 0
        seen.clear()
        with ExitStack() as hooks:
          inputs = {}
          if not step:
            for module in (model.model.audio_tower, model.model.multi_modal_projector):
              hooks.enter_context(module.register_forward_hook(observe))
            inputs.update(input_features=mel, feature_attention_mask=feature_mask)
          out = model(
            input_ids=ids[:, start:end].clone(),
            attention_mask=mask[:, :end].clone(),
            position_ids=positions[:, start:end].clone(),
            cache=cache,
            use_cache=True,
            **inputs,
          )
        if not step:
          check("encoder", seen.get("encoder"), encoder)
          check("projection", seen.get("projection"), projected_audio)
        check(f"{stage}.embeddings", seen.get("embeddings"), hidden[:, start:end])
        cache = out.cache
        if cache is None or len(cache.layers) != 1:
          raise ValueError(f"{stage}: missing single-layer cache")
        key, value, logits = language(weights, hidden[:, :end], positions[:, :end], mask[:, :end])
        check(f"{stage}.key", getattr(cache.layers[0], "keys", None), key)
        check(f"{stage}.value", getattr(cache.layers[0], "values", None), value)
        actual, target = out.logits, logits[:, start:end]
        if not step and isinstance(actual, Tensor) and actual.shape == target.shape:
          active = mask[:, :end].bool()
          actual, target = actual[active], target[active]
        check(f"{stage}.logits", actual, target)
  except (ValueError, RuntimeError) as exc:
    row.update(status="conflict" if row["conflicts"] else "unknown", reason=str(exc))
  else:
    row["status"] = "conflict" if row["conflicts"] else "verified"
  return row


def _measure(model, inputs, seconds, timing, mixed, padded, *, explicit: bool) -> dict:
  errors = {}
  conflicts = []
  row = {"seconds_per_grid": seconds, "max_absolute_errors": errors, "conflicts": conflicts}
  row["effective_seconds_per_grid"] = timing.tolist()
  row["left_padding"] = [0, int(padded)]
  row["position_shapes"] = {}
  row["cache_handoffs"] = {}

  check = partial(_check, row)
  try:
    raw = model.config.to_json_string(use_diff=False)
    row["config_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    config = json.loads(raw)
    cfg = config["vision_config"]
    if cfg.get("tokens_per_second") != 4:
      raise NumericalConflict("unexpected tokens_per_second for the video reference")
    row.update(
      temporal_patch_size=cfg["temporal_patch_size"],
      fullatt_block_indexes=cfg["fullatt_block_indexes"],
      image_grid_thw=inputs["image_grid_thw"].tolist(),
      video_grid_thw=inputs["video_grid_thw"].tolist(),
    )
    temporal = 2 if mixed else 1
    kernel = model.model.visual.patch_embed.proj.weight
    if cfg["temporal_patch_size"] != temporal or kernel.shape[1:] != (3, temporal, 2, 2):
      raise NumericalConflict("unexpected temporal patch declaration or kernel")
    depth = 2 if mixed else 1
    if len(model.model.visual.blocks) != depth or cfg["depth"] != depth:
      raise NumericalConflict("unexpected vision depth")
    weights = deepcopy(model).double()
    ids = torch.cat([inputs["input_ids"], torch.tensor([[22, 45], [33, 47]])], dim=1)
    hidden = weights.model.language_model.embed_tokens.weight[ids]
    limit = config["text_config"]["max_position_embeddings"]
    if 4 * timing.max().item() >= limit:
      raise ValueError("video time exceeds the fixture context")
    pos = coordinates(tuple(timing.tolist()))
    mask = None
    if padded:
      # Replace only the second BOS. Both visual spans stay in the same columns.
      mask = torch.ones_like(ids)
      mask[1, 0] = 0
      pos[:, 1, 1:] -= 1
    if pos.max().item() >= limit:
      raise ValueError("continuation time exceeds the fixture context")
    row["expected_next_positions"] = pos[0, :, 17].tolist()
    visual = {
      "image": visual_reference(
        weights.model.visual, inputs["pixel_values"], inputs["image_grid_thw"]
      ),
      "video": visual_reference(
        weights.model.visual, inputs["pixel_values_videos"], inputs["video_grid_thw"]
      ),
    }
    seen = {}
    previous = {}

    def capture(module, args, kwargs):
      for field in ("inputs_embeds", "position_ids"):
        if kwargs.get(field) is None:
          raise ValueError(f"missing decoder {field}")
        seen[field] = kwargs[field].clone()
      positions = seen["position_ids"]
      row["position_shapes"][stage] = list(positions.shape)
      # Catch a prefix-sized rotary table before it breaks the attention product.
      if positions.shape != pos[:, :, start:end].shape or positions.dtype != pos.dtype:
        check(f"{stage}.positions", positions, pos[:, :, start:end])
      if step:
        incoming = kwargs.get("cache")
        if incoming is None or len(incoming.layers) != 1:
          raise ValueError(f"{stage}: missing input cache for the single decoder layer")
        for role, expected in previous.items():
          name = f"{stage}.past_{role}"
          actual = getattr(incoming.layers[0], role + "s", None)
          if actual is None:
            raise ValueError(f"{name}: missing measurement")
          # No arithmetic occurs between these boundaries. Even masked entries must survive.
          same = actual.dtype == expected.dtype and torch.equal(actual, expected)
          row["cache_handoffs"][name] = same
          if not same:
            conflicts.append(name)
            raise NumericalConflict(f"{name}: cache changed between steps")

    cache = None
    with model.model.language_model.register_forward_pre_hook(capture, with_kwargs=True):
      for step in range(3):
        end = 17 + step
        stage = f"decode.{step}" if step else "prefill"
        seen.clear()
        start = end - 1 if step else 0
        # Never let a model-side in-place change modify the independent reference.
        positions = {"position_ids": pos[:, :, start:end].clone()} if explicit else {}
        active = mask[:, :end] if mask is not None else None
        if active is not None:
          positions["attention_mask"] = active.clone()
        if step:
          out = model(input_ids=ids[:, start:end], cache=cache, use_cache=True, **positions)
        else:
          with ExitStack() as stack:
            captures = watch_visual(stack, model.model.visual)
            out = model(**inputs, second_per_grid_ts=timing.clone(), **positions)
          if len(captures) != len(visual):
            raise ValueError("expected image and video encoder calls")
          media = (("image", 120, out.image_outputs), ("video", 121, out.video_outputs))
          for (name, token, features), actual in zip(media, captures, strict=True):
            expected, final, rows = visual[name]
            for field, target in expected.items():
              check(f"{name}.{field}", actual.get(field), target)
            if features is None or features.pooler_output is None:
              raise ValueError(f"{name}: missing visual features")
            check(f"{name}.hidden", features.last_hidden_state, final)
            check(name, torch.stack(features.pooler_output), rows.reshape(2, -1, 64))
            hidden[ids == token] = rows
          check("prefill.embeddings", seen.get("inputs_embeds"), hidden[:, :17])
        cache = out.cache
        if cache is None or not cache.layers:
          raise ValueError(f"{stage}: missing cache")
        check(f"{stage}.positions", seen.get("position_ids"), pos[:, :, start:end])
        if step == 1:
          row["next_positions"] = seen["position_ids"][0, :, 0].tolist()
        key, value, logits = language(weights, hidden[:, :end], pos[:, :, :end], active)
        check(f"{stage}.key", cache.layers[0].keys, key)
        check(f"{stage}.value", cache.layers[0].values, value)
        if step < 2:
          previous = {"key": cache.layers[0].keys.clone(), "value": cache.layers[0].values.clone()}
        actual, target = out.logits, logits[:, start:]
        if (
          active is not None
          and not step
          and isinstance(actual, Tensor)
          and actual.shape == target.shape
        ):
          # The padded query has no legal keys.
          actual, target = actual[active.bool()], target[active.bool()]
        check(f"{stage}.logits", actual, target)
  except NumericalConflict as exc:
    row.update(status="conflict", reason=str(exc))
  except (ValueError, RuntimeError) as exc:
    row.update(status="conflict" if conflicts else "unknown", reason=str(exc))
  else:
    row["status"] = "conflict" if conflicts else "verified"
  return row


if __name__ == "__main__":
  profiles = [
    measure((0.25, 0.25)),
    measure((0.5, 1.25)),
    measure((0.25, 0.25), mixed=True),
    measure((0.25, 0.25), padded=True),
  ]
  counts = Counter(p["status"] for p in profiles)
  report = {
    "scope": "synthetic_cpu_from_packed_pixels",
    "seed": 614,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "modeling_qwen2_5_vl_sha256": MODEL_SHA256,
    "profiles": profiles,
    "counts": counts,
  }
  print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
  failed = any(
    p["explicit_position_control"]["status"] != "verified"
    for p in profiles
    if "explicit_position_control" in p
  )
  raise SystemExit(int(failed or counts["verified"] != len(profiles)))
