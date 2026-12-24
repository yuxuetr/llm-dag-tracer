"""DeepEncoder for the two reviewed releases. Inputs are already padded and tiled."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import CLIPVisionConfig, SamVisionConfig
from transformers.models.clip.modeling_clip import CLIPMLP, CLIPVisionEmbeddings
from transformers.models.sam.modeling_sam import SamVisionLayer, SamVisionNeck

from llm_dag_tracer.schema import GraphIR, OpNode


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


def check_fusion(graph: GraphIR, insertion: OpNode | None = None) -> list[int]:
  """Verify the order and common source of the equally wide projector inputs."""
  nodes = {n.id: n for n in graph.nodes}
  parents = {}
  for edge in graph.edges:
    ports = parents.setdefault(edge.dst_node, {})
    if edge.dst_port in ports:
      raise ValueError("ambiguous image graph input")
    ports[edge.dst_port] = edge.src_node
  result = []
  projections = []
  for projection in graph.nodes:
    if projection.op != "aten.linear.default" or not any(
      t.name.endswith("projector.weight") for t in projection.inputs
    ):
      continue
    cat = nodes.get(parents.get(projection.id, {}).get(0))
    if cat is None or cat.op != "aten.cat.default" or cat.outputs[0].shape[-1] != 2048:
      raise ValueError("missing CLIP and SAM concatenation before the projector")
    inputs = parents.get(cat.id, {})
    if set(inputs) != {0, 1} or any(key not in nodes for key in inputs.values()):
      raise ValueError("missing CLIP or SAM edge")
    clip, sam = nodes[inputs[0]], nodes[inputs[1]]
    if clip.op != "aten.slice.Tensor" or sam.op != "aten.transpose.int":
      raise ValueError("expected CLIP followed by SAM at the projector")
    seen = set()
    stack = [clip.id]
    while stack:
      key = stack.pop()
      if key not in seen and key != sam.id:
        seen.add(key)
        stack.extend(parents.get(key, {}).values())
      elif key == sam.id:
        seen.add(key)
    if sam.id not in seen or sum("scaled_dot_product_attention" in nodes[k].op for k in seen) != 24:
      raise ValueError("CLIP must receive the same SAM features")
    result.append(cat.outputs[0].shape[1])
    projections.append(projection.id)
  if not result:
    raise ValueError("missing CLIP and SAM fusion")
  if insertion is not None:
    # The two independent projections can be correct even when the final cat is reversed.
    def source(node: OpNode, port: int, op: str, claim: str = "view order") -> OpNode:
      key = parents.get(node.id, {}).get(port)
      producer = nodes.get(key)
      if (
        producer is None
        or producer.op != "aten." + op
        or port >= len(node.inputs)
        or node.inputs[port].source_node_id != key
      ):
        raise ValueError(f"unexpected {claim} at {node.id} port {port}")
      return producer

    weights = {w.id: w.fqn for w in graph.weights}

    def check_marker(node: OpNode, name: str, claim: str) -> None:
      if (
        len(node.inputs) != 1
        or node.inputs[0].name != name
        or node.inputs[0].weight_id is None
        or weights.get(node.inputs[0].weight_id) != name
      ):
        raise ValueError(f"incorrect {claim}")

    source(insertion, 0, "embedding.default", "image insertion")
    mask = source(insertion, 1, "unsqueeze.default", "image insertion")
    bounds = source(mask, 0, "__and__.Tensor", "image insertion")
    for port, op, bound in ((0, "ge.Scalar", 2), (1, "lt.Scalar", graph.trace.seq_len - 2)):
      if source(bounds, port, op, "image insertion").attrs.get("arg_1") != str(bound):
        raise ValueError("wrong image insertion bounds")
    packed = source(insertion, 2, "cat.default", "image insertion")
    if len(packed.inputs) != len(projections) + 1 or packed.attrs.get("arg_1", "0") != "0":
      raise ValueError("incorrect view order or count")
    for i, expected in enumerate(projections):
      flat = source(packed, i, "flatten.using_ints")
      lines = source(flat, 0, "cat.default")
      marker = source(lines, 1, "expand.default", "newline")
      check_marker(marker, "vision.image_newline", "newline")
      raster = source(lines, 0, "reshape.default")
      axes = source(raster, 0, "transpose.int")
      tiles = source(axes, 0, "reshape.default")
      if (
        source(tiles, 0, "linear.default").id != expected
        or (axes.attrs.get("arg_1"), axes.attrs.get("arg_2")) != ("1", "2")
        or lines.attrs.get("arg_1") != "1"
      ):
        raise ValueError("incorrect view order or row layout")
    sep = source(packed, len(projections), "unsqueeze.default", "separator")
    check_marker(sep, "vision.view_seperator", "separator")
  return result
