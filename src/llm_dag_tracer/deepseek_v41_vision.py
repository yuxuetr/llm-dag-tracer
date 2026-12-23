"""DeepSeek-V4.1-Flash single-prompt packing and zero-weight ViT through image merge."""

import math

import torch
from torch import nn
from torch.nn import functional as F

TEXT, START, IMAGE, NEWLINE, END = range(-1, 4)


def _grid(args: dict, width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
  if any(type(n) is not int or n <= 0 for n in (width, height)):
    raise ValueError("image size must contain positive integer width and height")
  p, r = args["vision_patch_size"], args["vision_downsample_ratio"]
  minimum, budget = args["vision_min_pixels"], args["vision_max_n_token"]
  if width * height < minimum:
    scale = (minimum / (width * height)) ** 0.5
    width, height = int(width * scale), int(height * scale)
  h, w = math.ceil(height / p), math.ceil(width / p)
  if math.ceil(h / r) * (math.ceil(w / r) + 1) + 2 > budget:
    # Each feature row also consumes a newline. Solve aspect * w * (w+1) <= budget-2.
    aspect = height / width
    cols = math.sqrt((budget - 2) / aspect + 0.25) - 0.5
    rows = cols * aspect
    if cols < 1:
      h, w = (budget - 2) // 2 * r, r
    elif rows < 1:
      h, w = r, (budget - 3) * r
    else:
      cell = p * r
      scale = min(int(cols) * cell / width, int(rows) * cell / height)
      h, w = math.floor(height * scale / p), math.floor(width * scale / p)
  rows, cols = math.ceil(h / r), math.ceil(w / r)
  if min(h, w) < 1 or rows * (cols + 1) + 2 > budget:
    raise ValueError("image size has no valid patch grid within the token budget")
  return (h, w), (rows, cols)


def plan_prompt(
  args: dict, ids: list[int], sizes: list[tuple[int, int]], *, start_pos: int = 0
) -> dict:
  """Expand placeholders in one prompt. Sizes are (width, height), grids are (rows, columns)."""
  for key, expected in (
    ("vision_n_layers", 32),
    ("vision_dim", 1024),
    ("vision_n_heads", 16),
    ("vision_inter_dim", 2816),
    ("vision_rope_theta", 10000),
    ("vision_patch_size", 14),
    ("vision_downsample_ratio", 3),
    ("vision_min_pixels", 295936),
    ("vision_max_n_token", 1024),
    ("vision_max_wh_ratio", None),
    ("image_token_id", 129264),
    ("dim", 5120),
    ("vocab_size", 129280),
  ):
    if key not in args or type(args[key]) is not type(expected) or args[key] != expected:
      raise ValueError(f"inference/config.json#/{key}: expected {expected!r}")
  if not ids or any(type(t) is not int or not 0 <= t < args["vocab_size"] for t in ids):
    raise ValueError("expected valid nonempty input IDs")
  if type(start_pos) is not int or start_pos < 0 or (start_pos and sizes):
    raise ValueError("images are only supported in the initial prefill")
  # generate.py only interprets placeholders before its first forward.
  if start_pos:
    return {"ids": list(ids), "types": [TEXT] * len(ids), "spans": []}
  token = args["image_token_id"]
  if ids.count(token) != len(sizes):
    raise ValueError("expected one placeholder for each image")
  tokens, types, spans = [], [], []
  for t in ids:
    if t != token:
      tokens.append(t)
      types.append(TEXT)
      continue
    patches, features = _grid(args, *sizes[len(spans)])
    spans.append({"start": len(tokens), "patches": patches, "features": features})
    rows, cols = features
    layout = [START] + ([IMAGE] * cols + [NEWLINE]) * rows + [END]
    types.extend(layout)
    tokens.extend([t] * len(layout))
  return {"ids": tokens, "types": types, "spans": spans}


def patchify(rgb: torch.Tensor, size: int) -> torch.Tensor:
  """Split a resized CHW image in reading order, retaining the channel axis."""
  c, h, w = rgb.shape
  return rgb.reshape(c, h // size, size, w // size, size).permute(1, 3, 0, 2, 4).flatten(0, 1)


def align_tiles(x: torch.Tensor, grid: tuple[int, int], ratio: int) -> torch.Tensor:
  """Zero-pad bottom and right and flatten each neighborhood channel first."""
  h, w = grid
  plane = x.T.reshape(1, -1, h, w)
  padded = F.pad(plane, (0, -w % ratio, 0, -h % ratio))
  return F.unfold(padded, ratio, stride=ratio)[0].T


def image_span(
  features: torch.Tensor,
  grid: tuple[int, int],
  start: torch.Tensor,
  newline: torch.Tensor,
  end: torch.Tensor,
) -> torch.Tensor:
  rows, cols = grid
  lines = torch.cat((features.view(rows, cols, -1), newline.expand(rows, 1, -1)), dim=1)
  return torch.cat((start[None], lines.flatten(0, 1), end[None]))


def _rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
  a, b = x.float().chunk(2, -1)
  return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)


class _VisionBlock(nn.Module):
  def __init__(self, args: dict):
    super().__init__()
    d, m = args["vision_dim"], args["vision_inter_dim"]
    self.heads = args["vision_n_heads"]
    self.norm1 = nn.RMSNorm(d, eps=1e-6, dtype=torch.float32)
    self.norm2 = nn.RMSNorm(d, eps=1e-6, dtype=torch.float32)
    self.wqkv = nn.Linear(d, 3 * d, dtype=torch.bfloat16)
    self.wo = nn.Linear(d, d, dtype=torch.bfloat16)
    self.w1 = nn.Linear(d, 2 * m, bias=False, dtype=torch.bfloat16)
    self.w2 = nn.Linear(m, d, bias=False, dtype=torch.bfloat16)

  def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    qkv = self.wqkv(self.norm1(x.float()).to(x.dtype))
    q, k, v = qkv.view(len(x), 3, self.heads, -1).unbind(1)
    context = F.scaled_dot_product_attention(
      _rotary(q, cos, sin).transpose(0, 1), _rotary(k, cos, sin).transpose(0, 1), v.transpose(0, 1)
    )
    x = x + self.wo(context.transpose(0, 1).flatten(1))
    gate, up = self.w1(self.norm2(x.float()).to(x.dtype)).chunk(2, -1)
    return x + self.w2(F.silu(gate) * up)


class VisionPrefill(nn.Module):
  """One prompt on meta. Inputs are expanded token embeddings and resized BF16 CHW images."""

  def __init__(
    self, args: dict, ids: list[int], sizes: list[tuple[int, int]], *, folded: bool = False
  ):
    super().__init__()
    self.plan = plan_prompt(args, ids, sizes)
    if not sizes:
      raise ValueError("VisionPrefill requires at least one image")
    self.patch = args["vision_patch_size"]
    self.ratio = args["vision_downsample_ratio"]
    self.dim = args["dim"]
    d = args["vision_dim"]
    self.rope_dim = d // args["vision_n_heads"] // 2
    self.theta = args["vision_rope_theta"]
    with torch.device("meta"):
      self.patch_embed = nn.Linear(3 * self.patch**2, d, dtype=torch.bfloat16)
      self.blocks = nn.ModuleList(
        _VisionBlock(args) for _ in range(1 if folded else args["vision_n_layers"])
      )
      self.norm = nn.RMSNorm(d, eps=1e-6, dtype=torch.float32)
      self.aligner = nn.Sequential(
        nn.Linear(d * self.ratio**2, self.dim, dtype=torch.bfloat16),
        nn.GELU(),
        nn.Linear(self.dim, self.dim, dtype=torch.bfloat16),
      )
      self.image_start = nn.Parameter(torch.empty(self.dim, dtype=torch.bfloat16))
      self.image_newline = nn.Parameter(torch.empty(self.dim, dtype=torch.bfloat16))
      self.image_end = nn.Parameter(torch.empty(self.dim, dtype=torch.bfloat16))

  def encode_image(self, rgb: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    h, w = grid
    if rgb.shape != (3, h * self.patch, w * self.patch) or rgb.dtype != torch.bfloat16:
      raise ValueError(f"expected BF16 CHW pixels for patch grid {grid}")
    x = self.patch_embed(patchify(rgb, self.patch).flatten(1))
    # Each rotary half contains row frequencies followed by column frequencies.
    positions = torch.arange(h * w, device=x.device)
    xy = torch.stack((positions // w, positions % w), dim=-1)
    exponent = (
      torch.arange(0, self.rope_dim, 2, device=x.device, dtype=torch.float32) / self.rope_dim
    )
    phase = (xy[..., None].float() * (1.0 / self.theta**exponent)).reshape(h * w, 1, -1)
    cos, sin = phase.cos(), phase.sin()
    for block in self.blocks:
      x = block(x, cos, sin)
    x = self.norm(x.float()).to(x.dtype)
    return self.aligner(align_tiles(x, grid, self.ratio))

  def forward(self, embeddings: torch.Tensor, *images: torch.Tensor) -> torch.Tensor:
    if embeddings.shape != (1, len(self.plan["ids"]), self.dim):
      raise ValueError("expected expanded input embeddings for one prompt")
    if len(images) != len(self.plan["spans"]):
      raise ValueError("missing or extra image")
    pieces = []
    cursor = 0
    for span, rgb in zip(self.plan["spans"], images, strict=True):
      features = self.encode_image(rgb, span["patches"])
      visual = image_span(
        features, span["features"], self.image_start, self.image_newline, self.image_end
      )
      pieces.extend((embeddings[0, cursor : span["start"]], visual.to(embeddings.dtype)))
      cursor = span["start"] + len(visual)
    return torch.cat([*pieces, embeddings[0, cursor:]]).unsqueeze(0)
