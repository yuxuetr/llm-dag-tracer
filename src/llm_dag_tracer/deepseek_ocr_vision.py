"""DeepEncoder for the two reviewed releases. Inputs are already padded and tiled."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPVisionConfig, SamVisionConfig
from transformers.models.clip.modeling_clip import CLIPMLP, CLIPVisionEmbeddings
from transformers.models.sam.modeling_sam import SamVisionLayer, SamVisionNeck

from llm_dag_tracer.schema import GraphIR, OpNode, TensorSpec
from llm_dag_tracer.semantics import _Paths


def _resize(pos: torch.Tensor, side: int) -> torch.Tensor:
  if pos.size(1) == side:
    return pos
  resized = F.interpolate(
    pos.permute(0, 3, 1, 2).float(),
    size=(side, side),
    mode="bicubic",
    align_corners=False,
    antialias=True,
  )
  return resized.permute(0, 2, 3, 1).to(pos.dtype)


class _Sam(nn.Module):
  def __init__(self):
    super().__init__()
    cfg = SamVisionConfig()
    cfg._attn_implementation = "sdpa"
    self.patch_embed = nn.Conv2d(3, 768, 16, stride=16)
    self.pos_embed = nn.Parameter(torch.empty(1, 64, 64, 768))
    self.blocks = nn.ModuleList(
      SamVisionLayer(cfg, 0 if i in (2, 5, 8, 11) else 14) for i in range(12)
    )
    self.neck = SamVisionNeck(cfg)
    self.net_2 = nn.Conv2d(256, 512, 3, stride=2, padding=1, bias=False)
    self.net_3 = nn.Conv2d(512, 1024, 3, stride=2, padding=1, bias=False)

  def forward(self, pixels):
    x = self.patch_embed(pixels).permute(0, 2, 3, 1)
    x = x + _resize(self.pos_embed, x.size(1))
    for layer in self.blocks:
      x = layer(x)
    return self.net_3(self.net_2(self.neck(x)))


class _ClipBlock(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.layer_norm1 = nn.LayerNorm(1024, eps=1e-5)
    self.qkv_proj = nn.Linear(1024, 3072)
    self.out_proj = nn.Linear(1024, 1024)
    self.layer_norm2 = nn.LayerNorm(1024, eps=1e-5)
    self.mlp = CLIPMLP(cfg)

  def forward(self, x):
    b, n, _ = x.shape
    q, k, v = (
      self.qkv_proj(self.layer_norm1(x)).reshape(b, n, 3, 16, 64).permute(2, 0, 3, 1, 4).unbind()
    )
    y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, 1024)
    x = x + self.out_proj(y)
    return x + self.mlp(self.layer_norm2(x))


class _Clip(nn.Module):
  def __init__(self):
    super().__init__()
    cfg = CLIPVisionConfig(
      hidden_size=1024,
      intermediate_size=4096,
      num_attention_heads=16,
      num_hidden_layers=24,
      patch_size=14,
      image_size=224,
      hidden_act="quick_gelu",
    )
    self.embeddings = CLIPVisionEmbeddings(cfg)
    self.pre_layrnorm = nn.LayerNorm(1024, eps=1e-5)
    self.layers = nn.ModuleList(_ClipBlock(cfg) for _ in range(24))

  def forward(self, patches, side):
    # The checkpoint retains a pixel projection. This branch always receives SAM tokens.
    emb = self.embeddings
    pos = emb.position_embedding(emb.position_ids)
    grid = _resize(pos[:, 1:].reshape(1, 16, 16, 1024), side)
    tokens = torch.cat((emb.class_embedding.expand(len(patches), 1, -1), patches), 1)
    x = self.pre_layrnorm(tokens + torch.cat((pos[:, :1], grid.flatten(1, 2)), 1))
    for layer in self.layers:
      x = layer(x)
    return x[:, 1:]


def pack_views(base, tiles, grid: tuple[int, int], newline, separator):
  """Join crop rows in raster order before inserting one marker per assembled row."""
  columns, rows = grid
  if (tiles is None and grid != (1, 1)) or (
    tiles is not None and (len(tiles) != columns * rows or columns * rows < 2)
  ):
    raise ValueError("tile batch disagrees with grid")

  def lines(features, height, width):
    side = math.isqrt(features.size(1))
    if side == 0 or side * side != features.size(1) or len(features) != height * width:
      raise ValueError("expected square features for each view")
    x = features.reshape(height, width, side, side, -1).transpose(1, 2)
    x = x.reshape(height * side, width * side, -1)
    return torch.cat((x, newline.expand(len(x), 1, -1)), 1).flatten(0, 1)

  views = [] if tiles is None else [lines(tiles, rows, columns)]
  return torch.cat((*views, lines(base, 1, 1), separator[None]), 0)


class DeepEncoder(nn.Module):
  def __init__(self, grid: tuple[int, int] = (1, 1)):
    super().__init__()
    if len(grid) != 2 or any(type(n) is not int or n < 1 for n in grid) or math.prod(grid) > 9:
      raise ValueError("expected a positive crop grid with at most nine views")
    self.grid = grid
    with torch.device("meta"):
      self.sam_model = _Sam()
      self.vision_model = _Clip()
      self.projector = nn.Linear(2048, 1280)
      self.image_newline = nn.Parameter(torch.empty(1280))
      self.view_seperator = nn.Parameter(torch.empty(1280))
    self.bfloat16().eval()

  def project(self, pixels):
    features = self.sam_model(pixels)
    sam = features.flatten(2).transpose(1, 2)
    clip = self.vision_model(sam, features.size(2))
    return self.projector(torch.cat((clip, sam), -1))

  def forward(self, base: torch.Tensor, tiles: torch.Tensor | None = None):
    side = base.size(-1)
    if base.shape != (1, 3, side, side) or side not in (512, 640, 1024, 1280, 2048):
      raise ValueError("expected one square global image at a reviewed resolution")
    if tiles is not None and (side != 1024 or tiles.shape != (math.prod(self.grid), 3, 640, 640)):
      raise ValueError("expected 640px tiles and a 1024px global image")
    local = None if tiles is None else self.project(tiles)
    return pack_views(self.project(base), local, self.grid, self.image_newline, self.view_seperator)


def check_fusion(
  graph: GraphIR,
  insertion: OpNode | None = None,
  *,
  grid: tuple[int, int] | None = None,
  text_lengths: tuple[int, int] = (2, 2),
) -> list[int]:
  """Verify the order and common source of the equally wide projector inputs."""
  paths = _Paths(graph)
  nodes = paths.nodes
  weights = {w.id: w for w in graph.weights}
  if len({(e.dst_node, e.dst_port) for e in graph.edges}) != len(graph.edges):
    raise ValueError("ambiguous image graph input")

  def source(node: OpNode, port: int, op: str, claim: str = "view order") -> OpNode:
    producer = paths.links.get((node.id, port))
    if producer is None or producer.op != "aten." + op or len(producer.outputs) != 1:
      raise ValueError(f"unexpected {claim} at {node.id} port {port}")
    return producer

  def parameter(t: TensorSpec, name: str, shape: list[int]) -> bool:
    weight = weights.get(t.weight_id) if t.weight_id is not None else None
    return (
      weight is not None
      and weight.kind == "param"
      and t.role == "weight"
      and t.source_node_id is t.source_output_index is None
      and t.name == weight.fqn == name
      and t.shape == weight.shape == shape
      and t.dtype == weight.dtype == "bfloat16"
    )

  def resize_grid(output: OpNode, original: int, side: int, width: int) -> OpNode:
    # Both towers resize in FP32. A valid edge alone cannot prove the grid changed.
    order = paths.unary(output, "to.dtype", "bfloat16")
    resized = paths.unary(order, "permute.default", [0, 2, 3, 1])
    cast = paths.unary(resized, "_upsample_bicubic2d_aa.vec", [side, side], False)
    grid = paths.unary(cast, "to.dtype", "float32")
    if (
      grid.op != "aten.permute.default"
      or grid.attrs != {"arg_1": "[0, 3, 1, 2]"}
      or len(grid.inputs) != 1
      or grid.inputs[0].shape != [1, original, original, width]
      or grid.inputs[0].dtype != "bfloat16"
    ):
      raise ValueError("invalid position interpolation input")
    for node, shape, dtype in (
      (grid, [1, width, original, original], "bfloat16"),
      (cast, [1, width, original, original], "float32"),
      (resized, [1, width, side, side], "float32"),
      (order, [1, side, side, width], "float32"),
      (output, [1, side, side, width], "bfloat16"),
    ):
      if [(t.shape, t.dtype) for t in node.outputs] != [(shape, dtype)]:
        raise ValueError(f"invalid position interpolation at {node.id}")
    return grid

  def check_sam(flat: OpNode, batch: int, side: int, root: str) -> None:
    prefix = root + "sam_model."
    # One set of parameters is called twice for tiled prompts. Walk only this view.
    live = [nodes[k] for k in paths.ancestors(flat, set())]
    pixels, patches = side * 64, side * 4
    convs = [n for n in live if n.op == "aten.conv2d.default"]
    stem = paths.unique(n for n in convs if n.namespace.endswith("/patch_embed"))
    image = paths.source(stem)
    if (
      image.kind != "input"
      or (insertion is not None and image.label != ("tiles" if batch > 1 else "global_image"))
      or len(stem.inputs) != 3
      or stem.inputs[0].dtype != "bfloat16"
      or stem.inputs[0].shape != [batch, 3, pixels, pixels]
      or stem.attrs != {"arg_3": "[16, 16]"}
      or stem.outputs[0].shape != [batch, 768, patches, patches]
      or not parameter(stem.inputs[1], prefix + "patch_embed.weight", [768, 3, 16, 16])
      or not parameter(stem.inputs[2], prefix + "patch_embed.bias", [768])
    ):
      raise ValueError("invalid SAM pixel projection")
    # A square patch grid hides swapped spatial axes. Follow the pixel and
    # position branches into the first block for this view only.
    first = paths.unique(
      n for n in live if n.namespace.replace("/", ".") == prefix + "blocks.0.layer_norm1"
    )
    added = paths.source(first)
    if (
      not paths.unit_add(added)
      or paths.unary(paths.source(added), "permute.default", [0, 2, 3, 1]) is not stem
      or added.inputs[1].shape != [1, patches, patches, 768]
      or added.inputs[1].dtype != "bfloat16"
    ):
      raise ValueError("invalid SAM patch positions")
    position = added.inputs[1]
    if patches != 64:
      position = resize_grid(paths.source(added, 1), 64, patches, 768).inputs[0]
    if not parameter(position, prefix + "pos_embed", [1, 64, 64, 768]):
      raise ValueError("invalid SAM position table")
    current = paths.source(flat)
    for name, channels, extent in (("net_3", 1024, side), ("net_2", 512, side * 2)):
      if (
        current.op != "aten.conv2d.default"
        or current.attrs != {"arg_3": "[2, 2]", "arg_4": "[1, 1]"}
        or len(current.inputs) != 2
        or current.inputs[0].shape != [batch, channels // 2, extent * 2, extent * 2]
        or current.outputs[0].shape != [batch, channels, extent, extent]
        or not parameter(
          current.inputs[1], prefix + name + ".weight", [channels, channels // 2, 3, 3]
        )
      ):
        raise ValueError(f"invalid SAM compression at {name}")
      current = paths.source(current)

    # A spatial transpose in the neck would permute all 1,024 SVG patches.
    for index, channels, kernel in ((2, 256, 3), (1, 768, 1)):
      norm = paths.unary(current, "permute.default", [0, 3, 1, 2])
      conv = paths.unary(paths.source(norm), "permute.default", [0, 2, 3, 1])
      name = prefix + f"neck.layer_norm{index}"
      if (
        norm.op != "aten.layer_norm.default"
        or norm.attrs != {"arg_1": "[256]", "arg_4": "1e-06", "arg_5": "False"}
        or len(norm.inputs) != 3
        or not parameter(norm.inputs[1], name + ".weight", [256])
        or not parameter(norm.inputs[2], name + ".bias", [256])
        or conv.op != "aten.conv2d.default"
        or conv.attrs != ({"arg_3": "[1, 1]", "arg_4": "[1, 1]"} if index == 2 else {})
        or len(conv.inputs) != 2
        or conv.inputs[0].shape != [batch, channels, patches, patches]
        or conv.outputs[0].shape != [batch, 256, patches, patches]
        or not parameter(
          conv.inputs[1], prefix + f"neck.conv{index}.weight", [256, channels, kernel, kernel]
        )
      ):
        raise ValueError(f"invalid SAM neck at {index}")
      current = paths.source(conv)
    paths.unary(current, "permute.default", [0, 3, 1, 2])

    attention = [n for n in live if n.op == "aten.scaled_dot_product_attention.default"]
    if len(attention) != 12:
      raise ValueError("expected 12 SAM attention blocks")
    previous = first
    for i in range(12):
      owner = prefix + f"blocks.{i}.attn"
      attn = paths.unique(n for n in attention if n.namespace.replace("/", ".") == owner)
      width = patches if i in (2, 5, 8, 11) else 14
      windows = batch * math.ceil(patches / width) ** 2
      count = width**2
      shape = [windows, 12, count, 64]
      views = [paths.source(attn, port) for port in range(3)]
      split = paths.source(views[0])
      mask = paths.source(attn, 3)
      joined = paths.unary(split, "unbind.int")
      permuted = paths.unary(joined, "reshape.default", [3, windows * 12, count, -1])
      heads = paths.unary(permuted, "permute.default", [2, 0, 3, 1, 4])
      packed = paths.unary(heads, "reshape.default", [windows, count, 3, 12, -1])
      if (
        attn.attrs
        or [t.shape for t in attn.inputs] != [shape] * 3 + [[windows, 12, count, count]]
        or [t.shape for t in attn.outputs] != [shape]
        or any(t.dtype != "bfloat16" for t in attn.inputs + attn.outputs)
        or any(paths.unary(v, "view.default", [windows, 12, count, -1]) is not split for v in views)
        or [v.inputs[0].source_output_index for v in views] != [0, 1, 2]
        or [t.shape for t in split.outputs] != [[windows * 12, count, 64]] * 3
        or paths.ports(mask, split) != {0}
        or packed.op != "aten.linear.default"
        or len(packed.inputs) != 3
        or packed.inputs[0].shape != [windows, width, width, 768]
        or packed.outputs[0].shape != [windows, width, width, 2304]
        or not parameter(packed.inputs[1], owner + ".qkv.weight", [2304, 768])
        or not parameter(packed.inputs[2], owner + ".qkv.bias", [2304])
        or previous.id not in paths.ancestors(packed, {previous.id})
      ):
        raise ValueError(f"invalid SAM attention at block {i}")
      previous = attn

  def check_clip(clip: OpNode, sam: OpNode, batch: int, length: int, root: str) -> None:
    """Walk both residuals back to the same compressed SAM view that bypasses CLIP."""
    prefix = root + "vision_model."
    src = paths.source
    shape = [batch, length, 1024]

    def affine(node: OpNode, name: str, width: int = 1024, out: int = 1024) -> OpNode:
      norm = name.endswith(("layer_norm1", "layer_norm2", "pre_layrnorm"))
      op = "aten.layer_norm.default" if norm else "aten.linear.default"
      attrs = {"arg_1": "[1024]", "arg_4": "1e-05", "arg_5": "False"} if norm else {}
      if (
        node.op != op
        or node.attrs != attrs
        or len(node.inputs) != 3
        or node.inputs[0].shape != [batch, length, width]
        or [t.shape for t in node.outputs] != [[batch, length, out]]
        or not parameter(node.inputs[1], name + ".weight", [out] if norm else [out, width])
        or not parameter(node.inputs[2], name + ".bias", [out])
      ):
        raise ValueError(f"incorrect CLIP projection or norm at {name}")
      return src(node)

    x = src(clip)
    for i in reversed(range(24)):
      owner = prefix + f"layers.{i}."
      skip = src(x)
      if not paths.unit_add(x) or not paths.unit_add(skip):
        raise ValueError(f"incorrect CLIP residual at {i}")
      product = affine(src(x, 1), owner + "mlp.fc2", 4096)
      up = src(product)
      scaled = paths.unary(src(product, 1), "sigmoid.default")
      if (
        product.op != "aten.mul.Tensor"
        or paths.unary(scaled, "mul.Tensor", 1.702) is not up
        or affine(affine(up, owner + "mlp.fc1", out=4096), owner + "layer_norm2") is not skip
      ):
        raise ValueError(f"incorrect CLIP QuickGELU path at {i}")
      flat = affine(src(skip, 1), owner + "out_proj")
      attn = paths.unary(paths.unary(flat, "reshape.default", shape), "transpose.int", 1, 2)
      split = src(attn)
      head = [batch, 16, length, 64]
      if (
        attn.op != "aten.scaled_dot_product_attention.default"
        or attn.attrs
        or [t.shape for t in attn.inputs] != [head] * 3
        or [t.shape for t in attn.outputs] != [head]
        or any(t.dtype != "bfloat16" for t in attn.inputs + attn.outputs)
        or [t.source_output_index for t in attn.inputs] != [0, 1, 2]
        or src(attn, 1) is not split
        or src(attn, 2) is not split
      ):
        raise ValueError(f"incorrect CLIP attention at {i}")
      permuted = paths.unary(split, "unbind.int")
      heads = paths.unary(permuted, "permute.default", [2, 0, 3, 1, 4])
      packed = paths.unary(heads, "reshape.default", [batch, length, 3, 16, 64])
      norm = affine(packed, owner + "qkv_proj", out=3072)
      x = src(skip)
      if affine(norm, owner + "layer_norm1") is not x:
        raise ValueError(f"incorrect CLIP attention input at {i}")

    embedded = affine(x, prefix + "pre_layrnorm")
    tokens = src(embedded)
    cls = src(tokens)
    if (
      not paths.unit_add(embedded)
      or tokens.op != "aten.cat.default"
      or tokens.attrs != {"arg_1": "1"}
      or len(tokens.inputs) != 2
      or src(tokens, 1) is not sam
      or cls.op != "aten.expand.default"
      or cls.attrs != {"arg_1": str([batch, 1, -1])}
      or not parameter(cls.inputs[0], prefix + "embeddings.class_embedding", [1024])
    ):
      raise ValueError("CLIP must receive CLS followed by the same SAM features")

    # Only patch positions are resized. The class position must retain its original row.
    pos = src(embedded, 1)
    table = paths.unary(src(pos), "slice.Tensor", 1, 0, 1)
    grid = paths.unary(src(pos, 1), "flatten.using_ints", 1, 2)
    side = math.isqrt(length - 1)
    if side != 16:
      grid = src(resize_grid(grid, 16, side, 1024))
    patches = paths.unary(grid, "reshape.default", [1, 16, 16, 1024])
    ids = table.inputs[1]
    buffer = weights.get(ids.weight_id) if ids.weight_id is not None else None
    if (
      pos.op != "aten.cat.default"
      or pos.attrs != {"arg_1": "1"}
      or len(pos.inputs) != 2
      or paths.unary(patches, "slice.Tensor", 1, 1, 2**63 - 1) is not table
      or table.op != "aten.embedding.default"
      or table.attrs
      or len(table.inputs) != 2
      or not parameter(
        table.inputs[0], prefix + "embeddings.position_embedding.weight", [257, 1024]
      )
      or buffer is None
      or buffer.kind != "buffer"
      or ids.role != "buffer"
      or not (ids.name == buffer.fqn == prefix + "embeddings.position_ids")
      or not (ids.shape == buffer.shape == [1, 257] and ids.dtype == buffer.dtype == "int64")
      or ids.source_node_id is not None
      or ids.source_output_index is not None
    ):
      raise ValueError("incorrect CLIP position table")

  result = []
  projections = []
  for projection in graph.nodes:
    if projection.op != "aten.linear.default" or not any(
      t.name.endswith("projector.weight") for t in projection.inputs
    ):
      continue
    prefix = "vision.projector" if insertion is not None else projection.namespace.replace("/", ".")
    if (
      projection.attrs
      or len(projection.inputs) != 3
      or projection.inputs[0].dtype != "bfloat16"
      or not parameter(projection.inputs[1], prefix + ".weight", [1280, 2048])
      or not parameter(projection.inputs[2], prefix + ".bias", [1280])
    ):
      raise ValueError("incorrect projector parameters")
    cat = source(projection, 0, "cat.default", "CLIP and SAM fusion")
    clip = source(cat, 0, "slice.Tensor", "CLIP followed by SAM")
    sam = source(cat, 1, "transpose.int", "CLIP followed by SAM")
    flat = source(sam, 0, "flatten.using_ints", "SAM patch order")
    shape = cat.outputs[0].shape
    if len(shape) != 3 or shape[-1] != 2048 or len(cat.inputs) != 2:
      raise ValueError("invalid CLIP and SAM projection width")
    batch, tokens, _ = shape
    if batch < 1 or tokens < 1:
      raise ValueError("empty CLIP and SAM features")
    side = math.isqrt(tokens)
    if (
      cat.attrs != {"arg_1": "-1"}
      or any(t.shape != [batch, tokens, 1024] or t.dtype != "bfloat16" for t in cat.inputs)
      or clip.attrs != {"arg_1": "1", "arg_2": "1", "arg_3": str(2**63 - 1)}
      or len(clip.inputs) != 1
      or clip.inputs[0].shape != [batch, tokens + 1, 1024]
      or sam.attrs != {"arg_1": "1", "arg_2": "2"}
      or flat.attrs != {"arg_1": "2"}
      or len(flat.inputs) != 1
      or side * side != tokens
      or flat.inputs[0].shape != [batch, 1024, side, side]
      or [(t.shape, t.dtype) for t in projection.outputs] != [([batch, tokens, 1280], "bfloat16")]
    ):
      raise ValueError("invalid CLIP and SAM patch layout")
    try:
      check_sam(flat, batch, side, prefix.removesuffix("projector"))
    except (KeyError, IndexError, ValueError) as exc:
      raise ValueError(f"invalid SAM pixel or attention path: {exc}") from exc
    try:
      check_clip(clip, sam, batch, tokens + 1, prefix.removesuffix("projector"))
    except (KeyError, IndexError, ValueError) as exc:
      raise ValueError(f"invalid CLIP path: {exc}") from exc
    result.append(tokens)
    projections.append(projection)
  if not result:
    raise ValueError("missing CLIP and SAM fusion")
  if insertion is not None:
    # The two independent projections can be correct even when the final cat is reversed.
    source(insertion, 0, "embedding.default", "image insertion")
    mask = source(insertion, 1, "unsqueeze.default", "image insertion")
    bounds = source(mask, 0, "__and__.Tensor", "image insertion")
    lower = source(bounds, 0, "ge.Scalar", "image insertion")
    upper = source(bounds, 1, "lt.Scalar", "image insertion")
    positions = source(lower, 0, "arange.default", "image insertion")
    n = graph.trace.seq_len
    if (
      insertion.attrs
      or mask.attrs != {"arg_1": "1"}
      or lower.attrs != {"arg_1": str(text_lengths[0])}
      or upper.attrs != {"arg_1": str(n - text_lengths[1])}
      or source(upper, 0, "arange.default", "image insertion") is not positions
      or positions.attrs.get("arg_0") != str(n)
      or positions.outputs[0].shape != [n]
    ):
      raise ValueError("wrong image insertion bounds")
    packed = source(insertion, 2, "cat.default", "image insertion")
    if len(packed.inputs) != len(projections) + 1 or packed.attrs.get("arg_1", "0") != "0":
      raise ValueError("incorrect view order or count")
    for i, expected in enumerate(projections):
      flat = source(packed, i, "flatten.using_ints")
      lines = source(flat, 0, "cat.default")
      marker = source(lines, 1, "expand.default", "newline")
      if len(marker.inputs) != 1 or not parameter(marker.inputs[0], "vision.image_newline", [1280]):
        raise ValueError("incorrect newline")
      raster = source(lines, 0, "reshape.default")
      axes = source(raster, 0, "transpose.int")
      tiles = source(axes, 0, "reshape.default")
      # A standalone graph can prove internal consistency. The parent supplies its own grid.
      if len(tiles.outputs[0].shape) != 5:
        raise ValueError("invalid row layout")
      rows, cols = tiles.outputs[0].shape[:2]
      layout = (1, 1) if i == len(projections) - 1 else grid
      side = math.isqrt(result[i])
      height, width = rows * side, cols * side
      if (
        source(tiles, 0, "linear.default") is not expected
        or any(
          node.outputs[0].dtype != "bfloat16" for node in (tiles, axes, raster, marker, lines, flat)
        )
        or (layout is not None and layout != (cols, rows))
        or expected.outputs[0].shape[0] != rows * cols
        or tiles.attrs != {"arg_1": str([rows, cols, side, side, -1])}
        or tiles.outputs[0].shape != [rows, cols, side, side, 1280]
        or axes.attrs != {"arg_1": "1", "arg_2": "2"}
        or axes.outputs[0].shape != [rows, side, cols, side, 1280]
        or raster.attrs != {"arg_1": str([height, width, -1])}
        or raster.outputs[0].shape != [height, width, 1280]
        or marker.attrs != {"arg_1": str([height, 1, -1])}
        or marker.outputs[0].shape != [height, 1, 1280]
        or lines.attrs != {"arg_1": "1"}
        or lines.outputs[0].shape != [height, width + 1, 1280]
        or flat.attrs != {"arg_1": "0", "arg_2": "1"}
        or flat.outputs[0].shape != [height * (width + 1), 1280]
      ):
        raise ValueError("incorrect view order or row layout")
    sep = source(packed, len(projections), "unsqueeze.default", "separator")
    if (
      len(sep.inputs) != 1
      or not parameter(sep.inputs[0], "vision.view_seperator", [1280])
      or sep.attrs != {"arg_1": "0"}
      or sep.outputs[0].dtype != "bfloat16"
      or sep.outputs[0].shape != [1, 1280]
    ):
      raise ValueError("incorrect separator placement")
  return result
