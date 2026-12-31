"""Two independent releases using the original DeepEncoder and MHA language path."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from test_sharded_headers import OCR, unpack_pair

from llm_dag_tracer import trace_model
from llm_dag_tracer.deepseek_ocr import DecoderReplay, ParentReplay, compare_release, insert_image
from llm_dag_tracer.deepseek_ocr_vision import DeepEncoder, check_fusion, pack_views
from llm_dag_tracer.tracer import trace_nn_module
from llm_dag_tracer.verify import bind_source, compare_config

SVG = "baidu/Unlimited-SVG"


@pytest.fixture(params=[OCR, SVG])
def pair(request, tmp_path):
  raw, index, lock = unpack_pair(tmp_path, request.param)
  return raw, index, lock


def test_decoder(pair):
  raw, _, lock = pair
  repo = lock["model_id"]
  report = compare_release(repo, lock["revision"], raw)
  assert report["status"] == "match" and not report["issues"]
  assert report["defaults"]["moe_layer_freq"] == 1
  assert report["defaults"]["norm_topk_prob"] is False
  assert report["defaults"]["scoring_func"] == "softmax"
  assert report["defaults"]["routed_scaling_factor"] == 1
  model = DecoderReplay(repo, lock["revision"], raw)
  assert model.config.max_position_embeddings == (8192 if repo == OCR else 32768)
  assert (model.config.rope_parameters or {}).get("rope_theta") == 10000
  assert model.config._attn_implementation == "eager"
  assert all(type(layer.self_attn).__name__ == "LlamaAttention" for layer in model.model.layers)
  assert [hasattr(layer.mlp, "experts") for layer in model.model.layers] == [False] + [True] * 11
  shared = model.get_parameter("model.layers.1.mlp.shared_experts.gate_proj.weight")
  assert shared.shape == (1792, 1280)
  assert model.lm_head.weight is not model.model.embed_tokens.weight
  assert all(p.is_meta and p.dtype == torch.bfloat16 for p in model.parameters())
  n = 2 * 129280 * 1280 + 1280 + 12 * (4 * 1280**2 + 2 * 1280)
  n += 3 * 1280 * 6848 + 11 * (1280 * 64 + 66 * 3 * 1280 * 896)
  assert sum(p.numel() for p in model.parameters()) == n == 2_934_734_080
  graph = model.trace()
  assert graph.model.model_id == repo and graph.model.source_revision == lock["revision"]
  assert graph.model.resolved_class == "DecoderReplay"
  assert graph.model.head_dim == 128
  assert (graph.model.activation, graph.model.norm_eps, graph.model.rope_theta) == (
    "silu",
    1e-6,
    10000.0,
  )
  assert graph.model.config_sources["num_experts"] == "declared:n_routed_experts"
  assert graph.trace.export_strategy != "draft_export"
  assert graph.summary.full_param_count == n
  active = n - 11 * (64 - 6) * 3 * 1280 * 896
  assert graph.summary.active_param_count_incl_embedding == active == 739_605_760
  assert graph.summary.active_param_count_excl_embedding == active - 129280 * 1280 == 574_127_360
  assert (
    sum(
      w.fqn.endswith((".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight"))
      for w in graph.weights
    )
    == 48
  )
  assert sum("topk" in node.op for node in graph.nodes if node.kind == "op") == 11
  assert graph.outputs[0].shape == [1, 8, 129280] and graph.outputs[0].dtype == "float32"
  assert len(graph.outputs) == 25
  assert all(t.shape == [1, 10, 8, 128] for t in graph.outputs[1:])


@pytest.mark.parametrize(
  "key,bad",
  [
    ("use_mla", True),
    ("use_mla", 0),
    ("kv_lora_rank", 512),
    ("qk_rope_head_dim", 64),
    ("num_key_value_heads", 2),
    ("first_k_dense_replace", False),
    ("moe_layer_freq", 2),
    ("norm_topk_prob", True),
    ("topk_method", "gready"),
    ("max_position_embeddings", None),
  ],
)
def test_decoder_conflicts(pair, key, bad):
  raw, _, lock = pair
  cfg = json.loads(raw)
  repo, rev = lock["model_id"], lock["revision"]
  if key == "max_position_embeddings":
    bad = 32768 if repo == OCR else 8192
  for prefix, section in (("", cfg), ("/language_config", cfg["language_config"])):
    section[key] = bad
    altered = json.dumps(cfg).encode()
    report = compare_release(repo, rev, altered)
    issue = report["issues"][prefix + "/" + key]
    assert issue["status"] == "conflict" and issue["observed"] == bad
    assert report["status"] == "conflict"
    with pytest.raises(ValueError, match=key):
      DecoderReplay(repo, rev, altered)


def test_missing_is_distinct_from_null(pair):
  raw, _, lock = pair
  repo, rev = lock["model_id"], lock["revision"]
  assert compare_release(repo, rev, None)["status"] == "unknown"
  assert compare_release(repo, "f" * 40, raw)["status"] == "conflict"
  assert compare_release(repo, rev, raw + b" ")["status"] == "conflict"
  cfg = json.loads(raw)
  del cfg["language_config"]["kv_lora_rank"]
  del cfg["kv_lora_rank"]
  report = compare_release(repo, rev, json.dumps(cfg).encode())
  for path in ["/kv_lora_rank", "/language_config/kv_lora_rank"]:
    assert report["issues"][path] == {"status": "unknown", "expected": None}


def test_mha_router_preserves_unselected_mass(pair):
  raw, _, lock = pair
  gate = DecoderReplay(lock["model_id"], lock["revision"], raw).get_submodule(
    "model.layers.1.mlp.gate"
  )
  gate.to_empty(device="cpu")
  with torch.no_grad():
    weight = gate.get_parameter("weight")
    weight.zero_()
    weight[:, 0] = torch.arange(64) / 16
    scores, weights, ids = gate(torch.ones(1, 1, 1280, dtype=torch.bfloat16))
  assert weights.dtype == torch.float32
  torch.testing.assert_close(weights, scores.float().softmax(-1).gather(-1, ids))
  assert set(ids[0].tolist()) == set(range(58, 64))
  assert weights.sum() < 1


def test_native_v2_retains_mla():
  path = Path(__file__).parent / "fixtures/configs/deepseek_v2.json"
  cfg = json.loads(path.read_bytes())
  graph = trace_model(cfg, seq_len=8, enrich=False)
  assert any("kv_a_proj_with_mqa" in w.fqn for w in graph.weights)
  cfg["kv_lora_rank"] = 0
  with pytest.raises(ValueError, match="kv_lora_rank"):
    trace_model(cfg, seq_len=8, enrich=False)


@pytest.mark.parametrize(
  "key,value", [("input_dim", 1024), ("n_embed", 1024), ("projector_type", "mlp_gelu")]
)
def test_projector_disagreement(pair, key, value):
  raw, _, lock = pair
  cfg = json.loads(raw)
  for bad in [value, None]:
    if bad is None:
      del cfg["projector_config"][key]
    else:
      cfg["projector_config"][key] = bad
    report = compare_release(lock["model_id"], lock["revision"], json.dumps(cfg).encode())
    issue = report["issues"]["/projector_config/" + key]
    assert issue["status"] == ("unknown" if bad is None else "conflict")
    assert issue["expected"] == json.loads(raw)["projector_config"][key]


def test_separators_and_tile_order():
  # A 2 x 2 tile grid, each tile with four positions.
  local = torch.arange(16).view(4, 4, 1)
  base = torch.arange(20, 24).view(1, 4, 1)
  newline, sep = torch.tensor([-1]), torch.tensor([-2])
  packed = pack_views(base, local, (2, 2), newline, sep)
  rows = [[0, 1, 4, 5, -1], [2, 3, 6, 7, -1], [8, 9, 12, 13, -1], [10, 11, 14, 15, -1]]
  assert packed[:-7].reshape(4, 5).tolist() == rows
  assert packed[-7:].flatten().tolist() == [20, 21, -1, 22, 23, -1, -2]
  assert pack_views(base, None, (1, 1), newline, sep).equal(packed[-7:])
  with pytest.raises(ValueError, match="grid"):
    pack_views(base, local, (1, 2), newline, sep)
  with pytest.raises(ValueError, match="grid"):
    pack_views(base, None, (2, 1), newline, sep)


@pytest.mark.parametrize("grid", [(1, 1), (2, 1)])
def test_vision_path(pair, grid):
  _, _, lock = pair
  repo = lock["model_id"]
  side = 2048 if grid == (1, 1) and repo == SVG else 1024
  tower = DeepEncoder(grid)
  inputs = (torch.empty(1, 3, side, side, device="meta", dtype=torch.bfloat16),)
  if grid != (1, 1):
    inputs += (torch.empty(2, 3, 640, 640, device="meta", dtype=torch.bfloat16),)

  graph = trace_nn_module(tower, inputs, model_id=repo, component="vision", granularity="aten")
  n = side // 64
  assert graph.outputs[0].shape == [n * (n + 1) + 1 + (210 if grid != (1, 1) else 0), 1280]
  assert graph.trace.export_strategy != "draft_export"
  assert sum("scaled_dot_product_attention" in node.op for node in graph.nodes) == 36 * len(inputs)
  assert not any(w.fqn.endswith("patch_embedding.weight") for w in graph.weights)
  assert sum(p.numel() for p in tower.parameters()) == 401_372_160
  assert check_fusion(graph) == ([100, 256] if grid != (1, 1) else [n * n])
  check_sam_mutations(graph, len(inputs))
  check_clip_mutations(graph, len(inputs))
  # Reverse only the two equal-width edges at the projection input.
  cat = next(
    node
    for node in graph.nodes
    if node.op == "aten.cat.default" and node.outputs[0].shape[-1] == 2048
  )
  edges = [e for e in graph.edges if e.dst_node == cat.id]
  assert len(edges) == 2 and edges[0].shape == edges[1].shape
  edges[0].dst_port, edges[1].dst_port = edges[1].dst_port, edges[0].dst_port
  with pytest.raises(ValueError, match="CLIP.*SAM"):
    check_fusion(graph)
  graph.edges.remove(edges[0])
  with pytest.raises(ValueError, match="CLIP.*SAM"):
    check_fusion(graph)


def check_sam_mutations(graph, views):
  layers = [
    n
    for n in graph.nodes
    if n.namespace.startswith("sam_model/blocks.") and "scaled_dot_product" in n.op
  ]
  assert len(layers) == 12 * views
  for node in layers:
    node.attrs["scale"] = "0"
    with pytest.raises(ValueError, match="SAM"):
      check_fusion(graph)
    del node.attrs["scale"]
  for name in ("patch_embed", "net_2", "net_3"):
    for node in (n for n in graph.nodes if n.namespace == "sam_model/" + name):
      stride = node.attrs["arg_3"]
      node.attrs["arg_3"] = "[1, 1]"
      with pytest.raises(ValueError, match="SAM"):
        check_fusion(graph)
      node.attrs["arg_3"] = stride
  # Keep the SDPA inputs and edges consistent while switching two equal-width sources.
  for node in (layers[0], layers[-1]):
    k, v = sorted(
      (e for e in graph.edges if e.dst_node == node.id and e.dst_port in (1, 2)),
      key=lambda e: e.dst_port,
    )
    node.inputs[1], node.inputs[2] = node.inputs[2], node.inputs[1]
    k.dst_port, v.dst_port = 2, 1
    with pytest.raises(ValueError, match="SAM"):
      check_fusion(graph)
    k.dst_port, v.dst_port = 1, 2
    node.inputs[1], node.inputs[2] = node.inputs[2], node.inputs[1]
  packed = [n for n in graph.nodes if n.namespace.endswith("/attn/qkv")]
  assert len(packed) == len(layers)
  weight = packed[-1].inputs[1]
  original = weight.weight_id
  weight.weight_id = packed[0].inputs[1].weight_id
  with pytest.raises(ValueError, match="SAM"):
    check_fusion(graph)
  weight.weight_id = original
  edge = next(e for e in graph.edges if e.dst_node == layers[-1].id and e.dst_port == 3)
  graph.edges.remove(edge)
  with pytest.raises(ValueError, match="SAM"):
    check_fusion(graph)
  graph.edges.append(edge)
  check_fusion(graph)


def check_clip_mutations(graph, views):
  layers = [
    n
    for n in graph.nodes
    if n.namespace.startswith("vision_model/layers.") and "scaled_dot_product" in n.op
  ]
  assert len(layers) == 24 * views
  for node in layers:
    k, v = sorted(
      (e for e in graph.edges if e.dst_node == node.id and e.dst_port in (1, 2)),
      key=lambda e: e.dst_port,
    )
    k.dst_port, v.dst_port = 2, 1
    node.inputs[1], node.inputs[2] = node.inputs[2], node.inputs[1]
    with pytest.raises(ValueError, match="CLIP"):
      check_fusion(graph)
    k.dst_port, v.dst_port = 1, 2
    node.inputs[1], node.inputs[2] = node.inputs[2], node.inputs[1]
  for node, field, value in (
    (layers[-1], "scale", "0"),
    (
      next(
        n
        for n in graph.nodes
        if n.namespace == "vision_model/layers.0" and n.op == "aten.add.Tensor"
      ),
      "alpha",
      "0",
    ),
    (next(n for n in graph.nodes if n.attrs.get("arg_1") == "1.702"), "arg_1", "1"),
    (
      next(n for n in graph.nodes if n.namespace == "vision_model/layers.23/layer_norm2"),
      "arg_4",
      "0",
    ),
  ):
    old = node.attrs.copy()
    node.attrs[field] = value
    with pytest.raises(ValueError, match="CLIP"):
      check_fusion(graph)
    node.attrs = old
  cls = next(t for node in graph.nodes for t in node.inputs if t.name.endswith("class_embedding"))
  weight = cls.weight_id
  cls.weight_id = None
  with pytest.raises(ValueError, match="CLIP"):
    check_fusion(graph)
  cls.weight_id = weight
  for node in graph.nodes:
    if node.namespace != "vision_model":
      continue
    if node.op == "aten.add.Tensor":
      pos = next(e for e in graph.edges if e.dst_node == node.id and e.dst_port == 1)
      graph.edges.remove(pos)
      with pytest.raises(ValueError, match="CLIP"):
        check_fusion(graph)
      graph.edges.append(pos)
    elif node.op == "aten._upsample_bicubic2d_aa.vec":
      node.attrs["arg_2"] = "True"
      with pytest.raises(ValueError, match="CLIP"):
        check_fusion(graph)
      node.attrs["arg_2"] = "False"
  ids = next(t for node in graph.nodes for t in node.inputs if t.name.endswith("position_ids"))
  old_id = ids.weight_id
  ids.weight_id = None
  with pytest.raises(ValueError, match="CLIP"):
    check_fusion(graph)
  ids.weight_id = old_id
  check_fusion(graph)


def test_tiles_need_square_token_grids():
  with pytest.raises(ValueError, match="square"):
    pack_views(torch.zeros(1, 8, 2), None, (1, 1), torch.zeros(2), torch.zeros(2))


def parent(pair, grid=(1, 1)):
  raw, _, lock = pair
  repo = lock["model_id"]
  declared = "DeepseekOCRForCausalLM" if repo == OCR else "UnlimitedSVGForCausalLM"
  return ParentReplay(repo, lock["revision"], raw, task_class=declared, grid=grid)


def test_parent_inventory(pair):
  raw, index, lock = pair
  model = parent(pair)
  identity = {
    "model_id": model.metadata.model_id,
    "source_revision": model.metadata.source_revision,
    "raw_config_sha256": model.metadata.config_sources["raw_config_sha256"],
    "config_origin": model.metadata.config_sources["config_sha256"],
    "config_sha256": model.metadata.config_sha256,
  }
  assert bind_source(raw, {"identity": identity}, lock) == (json.loads(raw), "captured")
  assert model.inventory(None)["status"] == "unknown"
  result = model.inventory(index)
  assert result["status"] == "matched_inventory" and result["issues"] == {}
  assert result["matched"] == 2710 and result["unique_params"] == 3_336_106_240
  assert result["storage_bytes"] == 6_672_212_480
  assert result["unique_params"] == sum(p.numel() for p in model.parameters())
  assert result["index_sha256"] == lock["header"]["sha256"]
  assert result["task_class"] == json.loads(raw)["architectures"][0]
  assert result["parent_verified"] is False
  assert result["groups"] == {
    "sam": 95_569_152,
    "clip": 303_177_728,
    "projector": 2_622_720,
    "separators": 2560,
    "decoder": 2_769_255_680,
    "lm_head": 165_478_400,
  }
  del model.vision.projector
  broken = model.inventory(index)
  assert broken["status"] == "mismatch" and broken["unique_params"] is None
  assert set(broken["issues"]) == {"model.projector.layers.weight", "model.projector.layers.bias"}


def test_parent_binding(pair, tmp_path):
  raw, _, lock = pair
  repo, revision = lock["model_id"], lock["revision"]
  other, other_index, _ = unpack_pair(tmp_path, SVG if repo == OCR else OCR)
  wrong_class = json.loads(other)["architectures"][0]
  with pytest.raises(ValueError, match="task_class"):
    ParentReplay(repo, revision, raw, task_class=wrong_class)
  for key in ("architectures", "auto_map"):
    edited = json.loads(raw)
    edited[key] = json.loads(other)[key]
    report = compare_release(repo, revision, json.dumps(edited).encode())
    assert report["issues"]["/" + key]["status"] == "conflict"
  with pytest.raises(ValueError, match="index digest"):
    parent(pair).inventory(other_index)


@pytest.mark.parametrize("grid", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_processor_inputs(pair, grid):
  Image = pytest.importorskip("PIL.Image")
  transforms = pytest.importorskip("torchvision.transforms.functional")
  model = parent(pair, grid)
  cols, rows = grid
  size = (640 * cols, 640 * rows) if grid != (1, 1) else (640, 320)
  image = Image.new("RGB", size)
  for y in range(rows):
    for x in range(cols):
      image.paste(
        (50 + 80 * x, 60 + 70 * y, 16),
        (640 * x, 640 * y, 640 * (x + 1), min(size[1], 640 * (y + 1))),
      )
  if model.side == 2048:
    image = image.convert("RGBA")
    image.paste((0, 0, 0, 0), (0, 0, 320, 320))
  ids, base, *local = model.prepare_prompt(image)
  scale = model.side / max(size)
  resized = tuple(round(s * scale) for s in size)
  expected = Image.new("RGB", (model.side, model.side), (127, 127, 127))
  rgb = Image.new("RGB", size, "white")
  rgb.paste(image, mask=image.getchannel("A") if image.mode == "RGBA" else None)
  expected.paste(
    rgb.resize(resized, Image.Resampling.BICUBIC), tuple((model.side - s) // 2 for s in resized)
  )

  def reference(pixels):
    return transforms.normalize(transforms.to_tensor(pixels), [0.5] * 3, [0.5] * 3).bfloat16()

  assert torch.equal(base[0], reference(expected))
  if model.side == 2048:
    assert not torch.equal(base[0], reference(rgb.resize((2048, 2048))))
  slots = (model.side // 64) * (model.side // 64 + 1) + 1
  if grid == (1, 1):
    assert not local
  else:
    slots += 10 * rows * (10 * cols + 1)
    crops = torch.stack(
      [
        reference(rgb.crop((x, y, x + 640, y + 640)))
        for y in range(0, size[1], 640)
        for x in range(0, size[0], 640)
      ]
    )
    assert len(local) == 1 and torch.equal(local[0], crops)
    assert not torch.equal(local[0], crops.flip(0))
    with pytest.raises(ValueError, match="grid"):
      model.prepare_prompt(Image.new("RGB", (640, 640)))
  assert ids.tolist() == [[0, 1, *([128815] * slots), 2, 3]]
  markers = torch.arange(slots).reshape(-1, 1)
  text = ids.unsqueeze(-1)
  inserted = text.clone()
  inserted[ids == 128815] = markers
  assert torch.equal(insert_image(text, markers), inserted)
  logits, *cache = model(*(v.to("meta") for v in (ids, base, *local)))
  assert logits.shape == (1, slots + 4, 129280)
  assert len(cache) == 24 and all(t.shape[2] == slots + 4 for t in cache)


@pytest.mark.parametrize("grid", [(1, 1), (2, 1), (1, 2)])
def test_release_processor_is_bound_to_the_live_parent(pair, grid):
  model = parent(pair, grid)
  raw = (Path(__file__).parent / "fixtures/upstream/deepseek-ocr-processor.json").read_bytes()
  revision = pair[2]["revision"]
  report = model.check_processor(raw, revision=revision)
  assert report["declared_side"] == 1024
  assert report["canvas"] == (2048 if pair[2]["model_id"] == SVG and grid == (1, 1) else 1024)
  assert report["image_positions"] == model.slots
  with pytest.raises(ValueError, match="revision"):
    model.check_processor(raw, revision="0" * 40)
  for bad in (None, raw + b" "):
    with pytest.raises(ValueError, match="processor_config"):
      model.check_processor(bad, revision=revision)
  for field, value in (
    ("candidate_resolutions", [[2048, 2048]]),
    ("patch_size", 14),
    ("downsample_ratio", 2),
    ("normalize", 1),
    ("image_mean", [0.5, 0.5, 0.0]),
    ("image_std", None),
    ("processor_class", "DeepseekOCRForCausalLM"),
    ("image_token", "<img>"),
  ):
    cfg = json.loads(raw)
    cfg[field] = value
    with pytest.raises(ValueError, match=field):
      model.check_processor(json.dumps(cfg).encode(), revision=revision)
    del cfg[field]
    with pytest.raises(ValueError, match=field):
      model.check_processor(json.dumps(cfg).encode(), revision=revision)
  sam = model.vision.sam_model
  for layer in (sam.patch_embed, sam.net_2, sam.net_3):
    saved, layer.stride = layer.stride, (1, 2)
    with pytest.raises(ValueError, match="stride"):
      model.check_processor(raw, revision=revision)
    layer.stride = saved
    for field, bad in (("padding", (2, 1)), ("dilation", (1, 2)), ("kernel_size", (1, 1))):
      saved = getattr(layer, field)
      setattr(layer, field, bad)
      with pytest.raises(ValueError, match="SAM"):
        model.check_processor(raw, revision=revision)
      setattr(layer, field, saved)
  model.slots += 1
  with pytest.raises(ValueError, match="image positions"):
    model.check_processor(raw, revision=revision)


def test_parent_rejects_out_of_range_concrete_ids(pair):
  model = parent(pair)
  pixels = torch.empty(1, 3, model.side, model.side, dtype=torch.bfloat16, device="meta")
  for bad in (-1, 129280):
    ids = torch.tensor([[0, 1, *([128815] * model.slots), 2, bad]])
    with pytest.raises(ValueError, match="vocab"):
      model(ids, pixels)
    with pytest.raises(ValueError, match="vocab"):
      model(ids[:, -1:])


def test_processor_rejects_empty_sum(pair):
  Image = pytest.importorskip("PIL.Image")
  image = Image.new("RGB", (640, 640), "white")
  image.paste((0, 0, 0), (0, 0, 320, 640))
  with pytest.raises(ValueError, match="zero"):
    parent(pair).prepare_prompt(image)


def test_processor_crop_threshold_and_area_tie(pair):
  Image = pytest.importorskip("PIL.Image")
  # At aspect 2 both ratios are exact. The larger grid wins above 4 * 640² pixels.
  cases = [
    ((640, 640), (1, 1), 273),
    ((641, 640), (2, 2), 693),
    ((1810, 905), (2, 1), 483),
    ((1812, 906), (4, 2), 1093),
  ]
  for size, grid, slots in cases:
    if pair[2]["model_id"] == SVG:
      grid, slots = (1, 1), 1057
    model = parent(pair, grid)
    ids, global_view, *tiles = model.prepare_prompt(Image.new("RGB", size, "white"))
    assert global_view.shape == (1, 3, model.side, model.side)
    assert (ids == 128815).sum() == slots == model.slots
    cols, rows = grid
    if tiles:
      assert tiles[0].shape == (cols * rows, 3, 640, 640)
    else:
      assert grid == (1, 1)


def test_parent_rejects_shifted_concrete_placeholders(pair):
  model = parent(pair)
  ids = torch.tensor([[0, 1, *([128815] * model.slots), 2, 3]])
  pixels = torch.empty(1, 3, model.side, model.side, dtype=torch.bfloat16, device="meta")
  assert model(ids, pixels)[0].shape == (1, model.slots + 4, 129280)
  for shifted in (ids.roll(1, 1), ids.roll(-1, 1), ids.float()):
    with pytest.raises(ValueError, match="image slots"):
      model(shifted, pixels)


def test_insert_image():
  text = torch.arange(14).reshape(1, 7, 2)
  image = torch.arange(6).reshape(3, 2) + 100
  out = insert_image(text, image)
  assert out.equal(torch.cat((text[:, :2], image[None], text[:, -2:]), dim=1))
  for bad in [image[:2], image.repeat(2, 1)]:
    with pytest.raises(ValueError, match="image slots"):
      insert_image(text, bad)
  with pytest.raises(ValueError, match="image slots"):
    insert_image(text[:, :4], image[:0])


def check_attention_mutations(model, graph):
  from llm_dag_tracer.semantics import _Paths

  paths = _Paths(graph)
  score, context = [
    n
    for n in graph.nodes
    if n.namespace == "model/layers.11/self_attn" and n.op == "aten.matmul.default"
  ]
  key = paths.source(paths.slot("output", "present_key_11"))
  value = paths.source(paths.slot("output", "present_value_11"))
  other = paths.source(paths.slot("output", "present_value_10"))
  drop = paths.source(context)
  softmax = paths.source(paths.source(drop))
  masked = paths.source(softmax)
  scale = paths.source(masked)
  out = paths.by_weight["model.layers.11.self_attn.o_proj.weight"]
  for node, port, wrong in (
    (context, 1, key),
    (context, 1, other),
    (paths.source(score, 1), 0, value),
    (score, 0, paths.source(key, 1)),
    (softmax, 0, scale),
    (out, 0, paths.by_weight["model.layers.11.self_attn.q_proj.weight"]),
  ):
    edge = next(e for e in graph.edges if e.dst_node == node.id and e.dst_port == port)
    original = node.inputs[port].source_node_id
    assert original == edge.src_node and original != wrong.id
    node.inputs[port].source_node_id = edge.src_node = wrong.id
    with pytest.raises(ValueError, match="attention"):
      model.check_boundary(graph)
    node.inputs[port].source_node_id = edge.src_node = original
  for node, attr, wrong_attr in (
    (scale, "arg_1", "1.0"),
    (softmax, "arg_1", "-2"),
    (softmax, "arg_2", "bfloat16"),
    (key, "arg_1", "-1"),
    (drop, "arg_2", "True"),
    (paths.source(masked, 1), "arg_2", "0.0"),
  ):
    saved = node.attrs[attr]
    node.attrs[attr] = wrong_attr
    with pytest.raises(ValueError, match="attention"):
      model.check_boundary(graph)
    node.attrs[attr] = saved
  model.check_boundary(graph)


@pytest.mark.parametrize("grid", [(1, 1), (2, 1)])
def test_parent_graphs(pair, grid):
  model = parent(pair, grid)
  length = (273 if pair[2]["model_id"] == OCR else 1057) if grid == (1, 1) else 483
  n = length + 4
  prefill = model.trace()
  assert prefill.model.resolved_class == "ParentReplay" and prefill.model.component == "model"
  assert prefill.trace.mode == "prefill" and prefill.trace.seq_len == n
  assert len(check_fusion(prefill)) == (1 if grid == (1, 1) else 2)
  assert sum("masked_scatter" in node.op for node in prefill.nodes) == 1
  assert prefill.outputs[0].shape == [1, n, 129280]
  assert len(prefill.outputs) == 25 and all(t.shape == [1, 10, n, 128] for t in prefill.outputs[1:])
  decode = model.trace(cache_len=n)
  if pair[2]["model_id"] == SVG:
    # The synthetic 1,061-token prompt and tiled SVG path are both valid controls.
    check_control_graph_pair((pair[0], pair[2], model, prefill, decode))
  assert decode.trace.cache_len == n and decode.trace.mode == "decode"
  assert len(decode.inputs) == 25 and len(decode.outputs) == 25
  assert [t.shape for t in decode.inputs[1:]] == [t.shape for t in prefill.outputs[1:]]
  assert decode.outputs[0].shape == [1, 1, 129280]
  assert all(t.shape == [1, 10, n + 1, 128] for t in decode.outputs[1:])
  assert not any("vision." in w.fqn for w in decode.weights)
  assert not any("masked_scatter" in node.op for node in decode.nodes)
  groups = model.inventory(pair[1])["groups"]
  for graph in [prefill, decode]:
    is_prompt = graph is prefill
    expected = {key: groups[key] for key in ("decoder", "lm_head")}
    if is_prompt:
      expected = {**groups, "clip": groups["clip"] - 1024 * 3 * 14**2}
    one_per_layer = 11 * 3 * 1280 * 896
    assert model.check_boundary(graph) == {
      "referenced_by_component": expected,
      "unreferenced": 602_112 if is_prompt else 401_372_160,
      "routed_bank_elements": 64 * one_per_layer,
      "expert_selections": 66 * graph.trace.seq_len,
      "distinct_routed_elements_range": [
        6 * one_per_layer,
        (64 if is_prompt else 6) * one_per_layer,
      ],
      "observed_expert_ids": None,
    }
    assert graph.summary.param_breakdown is None
    assert graph.summary.full_param_count == 3_336_106_240
    assert graph.summary.active_param_count_incl_embedding is None
    assert graph.outputs[0].dtype == "float32" and all(
      t.dtype == "bfloat16" for t in graph.outputs[1:]
    )
    assert sum("topk" in node.op for node in graph.nodes) == 11
  scatter = next(node for node in prefill.nodes if "masked_scatter" in node.op)
  by_id = {node.id: node for node in prefill.nodes}
  for graph in (prefill, decode):
    key, value = [
      next(node for node in graph.nodes if node.label == f"present_{role}_11")
      for role in ("key", "value")
    ]
    key.inputs, value.inputs = value.inputs, key.inputs
    with pytest.raises(ValueError, match="cache"):
      model.check_boundary(graph)
    key.inputs, value.inputs = value.inputs, key.inputs
    old, graph.outputs[-1].dtype = graph.outputs[-1].dtype, "float32"
    with pytest.raises(ValueError, match="cache"):
      model.check_boundary(graph)
    graph.outputs[-1].dtype = old
    missing = graph.outputs.pop()
    with pytest.raises(ValueError, match="cache"):
      model.check_boundary(graph)
    graph.outputs.append(missing)
    model.check_boundary(graph)
    check_attention_mutations(model, graph)
    for name in (
      "full_param_count",
      "traced_param_count",
      "full_param_bytes",
      "traced_param_bytes",
      "active_param_count_incl_embedding",
      "active_param_count_excl_embedding",
    ):
      saved = getattr(graph.summary, name)
      setattr(graph.summary, name, 1)
      with pytest.raises(ValueError, match="parent parameter"):
        model.check_boundary(graph)
      setattr(graph.summary, name, saved)
    model.check_boundary(graph)
  stem = next(node for node in prefill.nodes if node.namespace == "vision/sam_model/patch_embed")
  original = stem.inputs[0].source_node_id
  stem.inputs[0].source_node_id = None
  with pytest.raises(ValueError, match="pixel"):
    model.check_prompt(prefill)
  stem.inputs[0].source_node_id = original
  redirected = []
  for node in prefill.nodes:
    for t in node.inputs:
      if t.source_node_id == scatter.id:
        redirected.append(t)
        t.source_node_id = scatter.inputs[0].source_node_id
  assert redirected
  with pytest.raises(ValueError, match="insertion"):
    model.check_prompt(prefill)
  for t in redirected:
    t.source_node_id = scatter.id
  source = next(e for e in prefill.edges if e.dst_node == scatter.id and e.dst_port == 2)
  packed = by_id[source.src_node]
  views = sorted((e for e in prefill.edges if e.dst_node == packed.id), key=lambda e: e.dst_port)
  # Swapping local/global (or global/separator) preserves the entire prompt size.
  a, b = views[:2]
  a.dst_port, b.dst_port = b.dst_port, a.dst_port
  packed.inputs[0], packed.inputs[1] = packed.inputs[1], packed.inputs[0]
  with pytest.raises(ValueError, match="view order"):
    model.check_prompt(prefill)
  packed.inputs[0], packed.inputs[1] = packed.inputs[1], packed.inputs[0]
  a.dst_port, b.dst_port = b.dst_port, a.dst_port
  lower = next(
    node for node in prefill.nodes if node.op == "aten.ge.Scalar" and node.attrs.get("arg_1") == "2"
  )
  lower.attrs["arg_1"] = "1"
  with pytest.raises(ValueError, match="image insertion bounds"):
    model.check_prompt(prefill)
  lower.attrs["arg_1"] = "2"
  sep = by_id[views[-1].src_node].inputs[0]
  old_name, sep.name = sep.name, "vision.image_newline"
  with pytest.raises(ValueError, match="separator"):
    model.check_prompt(prefill)
  sep.name = old_name
  marker = next(
    node for node in prefill.nodes if any(t.name == "vision.image_newline" for t in node.inputs)
  )
  marker.inputs[0].name = "vision.view_seperator"
  with pytest.raises(ValueError, match="newline"):
    model.check_prompt(prefill)
  marker.inputs[0].name = "vision.image_newline"
  prefill.edges.remove(source)
  with pytest.raises(ValueError, match="image insertion"):
    model.check_prompt(prefill)
  prefill.edges.append(source)
  model.check_prompt(prefill)
  for slot, shape in zip(
    scatter.inputs, ([1, n + 1, 1280], [n - 1, 1], [length, 1279]), strict=True
  ):
    old, slot.shape = slot.shape, shape
    with pytest.raises(ValueError, match="image insertion"):
      model.check_prompt(prefill)
    slot.shape = old
  prefill.model.architectures = [
    "DeepseekOCRForCausalLM" if pair[2]["model_id"] == SVG else "UnlimitedSVGForCausalLM"
  ]
  with pytest.raises(ValueError, match="primary task"):
    model.check_prompt(prefill)
  prefill.model.architectures = json.loads(pair[0])["architectures"]
  prefill.nodes.remove(scatter)
  with pytest.raises(ValueError, match="image insertion"):
    model.check_prompt(prefill)


def test_parent_rejects_misplaced_patches_and_markers(pair):
  model = parent(pair, (2, 1))
  graph = model.trace()
  nodes = {n.id: n for n in graph.nodes}

  def at(node, port=0):
    return nodes[node.inputs[port].source_node_id]

  scatter = next(n for n in graph.nodes if n.op == "aten.masked_scatter.default")
  mask, packed = at(scatter, 1), at(scatter, 2)
  positions = at(at(at(mask)))
  separator = at(packed, 2)
  flat = at(packed)
  lines = at(flat)
  raster, marker = at(lines), at(lines, 1)
  tiles = at(at(raster))
  fusion = at(at(tiles))
  clip, sam = at(fusion), at(fusion, 1)
  for node, field, wrong, reason in (
    (clip, "arg_2", "0", "CLIP"),
    (sam, "arg_1", "0", "SAM"),
    (fusion, "arg_1", "1", "CLIP"),
    (tiles, "arg_1", "[2, 1, 10, 10, -1]", "row"),
    (raster, "arg_1", "[20, 10, -1]", "row"),
    (marker, "arg_1", "[1, 10, -1]", "row"),
    (flat, "arg_2", "2", "row"),
    (separator, "arg_1", "1", "separator"),
    (mask, "arg_1", "0", "insertion"),
    (positions, "arg_0", "486", "insertion"),
  ):
    old = node.attrs[field]
    node.attrs[field] = wrong
    with pytest.raises(ValueError, match=reason):
      model.check_prompt(graph)
    node.attrs[field] = old
  for node in (fusion, tiles, packed, mask):
    node.inputs[0].source_output_index = 1
    with pytest.raises(ValueError):
      model.check_prompt(graph)
    node.inputs[0].source_output_index = 0
  projector = at(tiles)
  for port in (1, 2):
    saved = projector.inputs[port].weight_id
    projector.inputs[port].weight_id = marker.inputs[0].weight_id
    with pytest.raises(ValueError, match="projector"):
      model.check_prompt(graph)
    projector.inputs[port].weight_id = saved
  assert check_fusion(graph, scatter) == [100, 256]
  model.check_prompt(graph)


def test_parent_cache_boundaries(pair):
  model = parent(pair)
  limit = model.config.max_position_embeddings
  ids = torch.empty(1, 1, device="meta", dtype=torch.long)

  def past(n):
    return [torch.empty(1, 10, n, 128, device="meta", dtype=torch.bfloat16) for _ in range(24)]

  cache = past(limit - 1)
  outputs = model(ids, *cache)
  assert all(t.shape == (1, 10, limit, 128) for t in outputs[1:])
  with pytest.raises(ValueError, match="max_position_embeddings"):
    model(ids, *outputs[1:])
  for invalid in [[], cache[:-1], cache[:-1] + past(13)[:1], cache[:-1] + [cache[0].float()]]:
    with pytest.raises(ValueError, match="cache"):
      model(ids, *invalid)


def test_published_prompt_and_first_two_decode_positions(pair):
  Image = pytest.importorskip("PIL.Image")
  raw, _, lock = pair
  repo = lock["model_id"]
  model = ParentReplay(
    repo, lock["revision"], raw, task_class=json.loads(raw)["architectures"][0], release_prompt=True
  )
  with pytest.raises(ValueError, match="tokenizer.json"):
    model.check_tokenizer(b"{}")
  suffix = [125430, 28] if repo == SVG else [201, 21431, 126041, 16]
  n = 1060 if repo == SVG else 278
  ids, pixels = model.prepare_prompt(Image.new("RGB", (600, 300), "white"))
  assert ids.tolist() == [[0, *([128815] * model.slots), *suffix]]
  assert ids.shape == (1, n)
  for position in [0, 1, model.slots, -1]:
    changed = ids.clone()
    changed[0, position] += 1
    with pytest.raises(ValueError, match="prompt"):
      model(changed, pixels.to("meta"))

  outputs = model(ids, pixels.to("meta"))
  graph = model.trace()
  assert graph.trace.seq_len == n
  scatter = next(node for node in graph.nodes if node.op == "aten.masked_scatter.default")
  from test_semantics import parent as source

  mask = source(graph, source(graph, scatter, 1))
  for i, limit in enumerate((1, model.slots + 1)):
    bound = source(graph, mask, i)
    assert bound.attrs["arg_1"] == str(limit)
    bound.attrs["arg_1"] = str(limit + 1)
    with pytest.raises(ValueError, match="insertion bounds"):
      model.check_prompt(graph)
    bound.attrs["arg_1"] = str(limit)
  assert all(t.shape == (1, 10, n, 128) for t in outputs[1:])
  for step in (0, 1):
    next_graph = model.trace(cache_len=n + step)
    model.check_boundary(next_graph, previous=graph)
    outputs = model(torch.tensor([[step + 4]]), *outputs[1:])
    assert outputs[0].shape == (1, 1, 129280)
    assert all(t.shape == (1, 10, n + step + 1, 128) for t in outputs[1:])
    graph = next_graph
  with pytest.raises(ValueError, match="continuation"):
    model.check_boundary(graph, previous=graph)


def test_parent_requires_normalized_image_and_text_states_through_the_head(pair):
  from test_semantics import parent as source
  from test_semantics import rewire

  from llm_dag_tracer.semantics import _Paths

  model = parent(pair)
  for graph in (model.trace(), model.trace(cache_len=13)):
    paths = _Paths(graph)
    norms = [
      n
      for n in graph.nodes
      if n.namespace.startswith("model/") and "norm" in n.namespace and n.op == "aten.add.Tensor"
    ]
    assert len(norms) == 25
    for norm in norms:
      norm.attrs["arg_1"] = "0.1"
      with pytest.raises(ValueError, match="decoder"):
        model.check_boundary(graph)
      norm.attrs["arg_1"] = "1e-06"
    weights = paths.by_weight
    pre = weights["model.layers.0.input_layernorm.weight"]
    final = weights["model.norm.weight"]
    tail = weights["model.layers.11.post_attention_layernorm.weight"]
    head = weights["lm_head.weight"]
    for node, port, other in (
      (weights["model.layers.11.self_attn.q_proj.weight"], 0, pre),
      (weights["model.layers.0.mlp.gate_proj.weight"], 0, pre),
      (weights["model.layers.11.mlp.shared_experts.up_proj.weight"], 0, pre),
      (paths.rms_norm("model.norm", 1280, 1e-6), 0, tail),
      (head, 0, paths.rms_norm("model.norm", 1280, 1e-6)),
    ):
      old = source(graph, node, port)
      rewire(graph, node, port, other)
      with pytest.raises(ValueError, match="decoder"):
        model.check_boundary(graph)
      rewire(graph, node, port, old)
    assert source(graph, head) is final
    cast = paths.source(paths.slot("output", "logits"))
    cast.attrs["arg_1"] = "bfloat16"
    with pytest.raises(ValueError, match="decoder"):
      model.check_boundary(graph)
    cast.attrs["arg_1"] = "float32"
    model.check_boundary(graph)


def test_parent_parameter_activity(pair):
  from test_semantics import rewire

  from llm_dag_tracer.semantics import _Paths

  model = parent(pair)
  for graph in (model.trace(), model.trace(cache_len=13)):
    paths = _Paths(graph)
    tops = [n for n in graph.nodes if n.op == "aten.topk.default"]
    for top in tops:
      top.attrs["arg_1"] = "5"
      with pytest.raises(ValueError, match="decoder"):
        model.check_boundary(graph)
      top.attrs["arg_1"] = "6"
    scale = next(
      n
      for n in graph.nodes
      if n.inputs and n.inputs[0].source_node_id == tops[0].id and n.op == "aten.mul.Tensor"
    )
    scale.attrs["arg_1"] = "0.5"
    with pytest.raises(ValueError, match="decoder"):
      model.check_boundary(graph)
    scale.attrs["arg_1"] = "1.0"
    bank = paths.by_weight["model.layers.11.mlp.experts.down_proj"]
    ids = paths.source(bank, 1)
    other = paths.source(paths.by_weight["model.layers.1.mlp.experts.down_proj"], 1)
    rewire(graph, bank, 1, other)
    with pytest.raises(ValueError, match="decoder"):
      model.check_boundary(graph)
    rewire(graph, bank, 1, ids)
    weight_id = bank.inputs[0].weight_id
    assert weight_id is not None
    weight = paths.weights[weight_id]
    for attr, value in (("numel", 1), ("tied_aliases", ["lm_head.weight"])):
      saved = getattr(weight, attr)
      setattr(weight, attr, value)
      with pytest.raises(ValueError, match="parameter"):
        model.check_boundary(graph)
      setattr(weight, attr, saved)
    graph.weights.remove(weight)
    with pytest.raises(ValueError, match="decoder|parameter"):
      model.check_boundary(graph)
    graph.weights.append(weight)
    model.check_boundary(graph)
  model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight)
  with pytest.raises(ValueError, match="storage"):
    model.check_boundary(graph)


def test_parent_generation_handoff(pair):
  model = parent(pair)
  prompt = model.trace()
  start = prompt.trace.seq_len
  first = model.trace(cache_len=start)
  second = model.trace(cache_len=start + 1)
  model.check_boundary(first, previous=prompt)
  model.check_boundary(second, previous=first)
  for graph in (prompt, first, second):
    origins = [n for n in graph.nodes if n.namespace == "model" and n.op == "aten.add.Tensor"]
    assert len(origins) == 3
    for origin in origins:
      saved = origin.attrs["arg_1"]
      origin.attrs["arg_1"] = str(int(saved) + 1)
      with pytest.raises(ValueError, match="position"):
        model.check_boundary(graph)
      origin.attrs["arg_1"] = saved
    additions = [
      n
      for n in graph.nodes
      if n.namespace == "model/layers.11/self_attn" and n.op == "aten.add.Tensor"
    ]
    assert len(additions) == 3
    for addition in additions:
      addition.attrs["alpha"] = "0"
      with pytest.raises(ValueError, match="attention"):
        model.check_boundary(graph)
      del addition.attrs["alpha"]
    model.check_boundary(graph)
  for previous in (prompt, second):
    with pytest.raises(ValueError, match="continuation"):
      model.check_boundary(second, previous=previous)
  with pytest.raises(ValueError, match="continuation"):
    model.check_boundary(prompt, previous=first)
  slot = next(n for n in first.nodes if n.label == "present_value_11")
  slot.outputs[0] = slot.outputs[0].model_copy(update={"name": "present_key_11"})
  with pytest.raises(ValueError, match="cache"):
    model.check_boundary(second, previous=first)


def test_parent_rotary_source(pair):
  from llm_dag_tracer.semantics import _Paths

  model = parent(pair)
  graph = model.trace(cache_len=13)
  assert "position_ids" not in {t.name for t in graph.inputs}
  paths = _Paths(graph)
  freq = paths.by_weight["model.rotary_emb.inv_freq"]
  product = next(
    n
    for n in graph.nodes
    if n.op == "aten.mul.Tensor" and len(n.inputs) == 2 and n.inputs[1].source_node_id == freq.id
  )
  pos = paths.unary(paths.source(product), "to.dtype", "float32")
  row = paths.unary(pos, "unsqueeze.default", 2)
  shift = paths.unary(row, "unsqueeze.default", 0)
  base = paths.unary(shift, "add.Tensor", 13)
  for node, key, change in (
    (base, "arg_0", "2"),
    (shift, "arg_1", "12"),
    (freq, "arg_2", "bfloat16"),
  ):
    saved = node.attrs[key]
    node.attrs[key] = change
    with pytest.raises(ValueError, match="attention.*position"):
      model.check_boundary(graph)
    node.attrs[key] = saved
    model.check_boundary(graph)


def test_cached_step_after_13(pair):
  model = parent(pair)
  graph = model.trace(cache_len=13)
  for field, value in [("source_revision", "0" * 40), ("config_sha256", "1" * 64)]:
    old = getattr(graph.model, field)
    setattr(graph.model, field, value)
    with pytest.raises(ValueError, match="identity"):
      model.check_boundary(graph)
    setattr(graph.model, field, old)
  graph.inputs[0].dtype = "float32"
  with pytest.raises(ValueError, match="input"):
    model.check_boundary(graph)
  graph.inputs[0].dtype = "int64"
  history = next(t for node in graph.nodes for t in node.inputs if t.name == "past_value_11")
  owner = history.source_node_id
  history.source_node_id = next(n.id for n in graph.nodes if n.label == "past_value_10")
  with pytest.raises(ValueError, match="cache"):
    model.check_boundary(graph)
  history.source_node_id = owner
  model.check_boundary(graph)
  cache = graph.summary.kv_cache
  assert cache is not None and cache.cache_kind == "standard_kv"
  assert cache.per_layer_elems_per_token == [2 * 10 * 128] * 12
  assert cache.total_bytes_per_token == 12 * 2 * 10 * 128 * 2 == 61_440
  for field, bad in (
    ("cache_kind", "linear_state"),
    ("fixed_state_bytes", 123),
    ("per_layer_elems_per_token", [2560] * 10 + [0, 5120]),
    ("total_elems_per_token", 0),
    ("total_bytes_per_token", 1),
  ):
    graph.summary.kv_cache = cache.model_copy(update={field: bad})
    with pytest.raises(ValueError, match="cache summary"):
      model.check_boundary(graph)
  graph.summary.kv_cache = None
  with pytest.raises(ValueError, match="cache summary"):
    model.check_boundary(graph)
  graph.summary.kv_cache = cache
  for i in range(12):
    for offset, kind in enumerate(["key", "value"]):
      j = 1 + 2 * i + offset
      assert graph.inputs[j].name == f"past_{kind}_{i}"
      assert graph.outputs[j].name == f"present_{kind}_{i}"
      assert graph.outputs[j].shape == [1, 10, 14, 128]


def test_vision_declarations(pair):
  raw, _, lock = pair
  cfg = json.loads(raw)
  path = "/vision_config/width/"
  towers = cfg["vision_config"]["width"]
  cfg["vision_config"]["model_type"] = "clip_vision_model"
  del cfg["vision_config"]["model_name"]
  cfg["vision_config"]["mlp_ratio"] = 4
  cfg["projector_config"]["model_type"] = "linear"
  cfg["tile_tag"] = "1D"
  cfg["global_view_pos"] = "tail"
  cfg["candidate_resolutions"] = [[2048, 2048]]
  towers["sam_vit_b"]["global_attn_indexes"] = [2, 5, 9, 11]
  del towers["clip-l-14-224"]["patch_size"]
  report = compare_release(lock["model_id"], lock["revision"], json.dumps(cfg).encode())
  assert report["issues"][path + "sam_vit_b/global_attn_indexes"]["status"] == "conflict"
  assert report["issues"][path + "clip-l-14-224/patch_size"]["status"] == "unknown"
  assert report["issues"]["/vision_config/model_name"]["status"] == "unknown"
  for field in (
    "vision_config/model_type",
    "vision_config/mlp_ratio",
    "projector_config/model_type",
    "tile_tag",
    "global_view_pos",
    "candidate_resolutions",
  ):
    assert report["issues"]["/" + field]["status"] == "conflict"


@pytest.mark.parametrize("component", ["model", "text"])
def test_evidence_compares_mha_with_disabled_latent_dimensions(pair, component):
  raw, _, _ = pair
  config = json.loads(raw)
  arch = {"head_dim": 128, "num_experts": 64, "num_experts_per_tok": 6}
  doc = {
    "components": [{"id": component, "architecture": arch}],
    "evidence": {"/components/0/architecture": {"state": "known", "sources": [{"kind": "graph"}]}},
  }
  rows = {r["field"]: r for r in compare_config(config, doc, component)}
  assert rows["head_dim"]["source"] == "derived:hidden_size/num_attention_heads"
  for key in arch:
    assert rows[key]["status"] == "match", rows[key]
  arch["head_dim"] = 64
  assert (
    next(r for r in compare_config(config, doc, component) if r["field"] == "head_dim")["status"]
    == "mismatch"
  )
  for key, bad in (
    ("use_mla", True),
    ("use_mla", 0),
    ("kv_lora_rank", 512),
    ("qk_rope_head_dim", 64),
    ("qk_nope_head_dim", False),
  ):
    cfg = json.loads(raw)
    scope = cfg if component == "model" else cfg["language_config"]
    scope[key] = bad
    with pytest.raises(ValueError, match="MLA"):
      compare_config(cfg, doc, component)
  unknown = dict(config, architectures=["OtherForCausalLM"])
  with pytest.raises(ValueError, match="MLA"):
    compare_config(unknown, doc, component)
  config["model_type"] = "deepseek_v2"
  with pytest.raises(ValueError, match="MLA"):
    compare_config(config, doc, component)


def test_ocr2_is_not_an_ocr1_control(tmp_path):
  raw, _, lock = unpack_pair(tmp_path, OCR)
  for section, key, value in (
    ("vision_config", "model_name", "DeepEncoderV2"),
    ("projector_config", "input_dim", 896),
  ):
    cfg = json.loads(raw)
    cfg[section][key] = value
    result = compare_release(OCR, lock["revision"], json.dumps(cfg).encode())
    assert result["issues"][f"/{section}/{key}"]["status"] == "conflict"


@pytest.mark.parametrize("grid", [(1, 1), (2, 1), (1, 2), (4, 2), (3, 3)])
def test_ocr_release_prompt_order(grid):
  cols, rows = grid
  base = torch.arange(256).reshape(1, 256, 1)
  count = cols * rows if grid != (1, 1) else 0
  tiles = torch.arange(100 * count).reshape(count, 100, 1) + 256 if count else None
  packed = pack_views(base, tiles, grid, torch.tensor([-1]), torch.tensor([-2]))
  # Enumerate each crop's row independently before appending the global grid.
  reference = []
  if count:
    for row in range(10 * rows):
      for col in range(cols):
        tile = row // 10 * cols + col
        start = 256 + 100 * tile + 10 * (row % 10)
        reference.extend(range(start, start + 10))
      reference.append(-1)
  for start in range(0, 256, 16):
    reference.extend(range(start, start + 16))
    reference.append(-1)
  reference.append(-2)
  assert len(reference) == 273 + 100 * count + (10 * rows if count else 0)
  text = torch.full((1, len(reference) + 4, 1), -3)
  assert insert_image(text, packed).flatten().tolist() == [-3, -3, *reference, -3, -3]


def test_svg_vllm_recipe(tmp_path):
  raw, index, lock = unpack_pair(tmp_path, SVG)
  cfg = json.loads(raw)
  declared = cfg["architectures"]
  assert declared == ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"]
  # Native candidates from the pinned v0.33.0 registry for this pair.
  candidates = {"DeepseekOCRForCausalLM", "UnlimitedOCRForCausalLM"}
  fallback = next(name for name in declared if name in candidates)
  with pytest.raises(ValueError, match="task_class"):
    ParentReplay(SVG, lock["revision"], raw, task_class=fallback)

  model = parent((raw, index, lock))
  graph = model.trace()
  assert cfg["vision_config"]["image_size"] == 1024
  # Both processor sizes are patched to 2048, strategy v1, crop mode off.
  rows = (2048 // 16 + 3) // 4
  assert model.slots == rows * (rows + 1) + 1 == 1057
  assert graph.trace.seq_len == model.slots + 4 == 1061
  assert graph.model.resolved_class == "ParentReplay"
  pixels = next(n for n in graph.nodes if n.label == "global_image" and n.kind == "input")
  for tensor in (graph.inputs[1], pixels.outputs[0]):
    assert tensor.shape == [1, 3, 2048, 2048]
    tensor.shape = [1, 3, 1024, 1024]
    with pytest.raises(ValueError, match="image inputs"):
      model.check_prompt(graph)
    tensor.shape = [1, 3, 2048, 2048]
  missing = graph.inputs.pop()
  with pytest.raises(ValueError, match="image inputs"):
    model.check_prompt(graph)
  graph.inputs.append(missing)
  model.check_prompt(graph)
  graph.model.resolved_class = fallback
  with pytest.raises(ValueError, match="primary task"):
    model.check_prompt(graph)


@pytest.fixture(scope="module")
def tiled_ocr(tmp_path_factory):
  raw, _, lock = unpack_pair(tmp_path_factory.mktemp("ocr"), OCR)
  model = ParentReplay(
    OCR,
    lock["revision"],
    raw,
    task_class="DeepseekOCRForCausalLM",
    grid=(2, 1),
    release_prompt=True,
  )
  # Two local crops contribute 10 rows of 20 patches and one marker each.
  n = 1 + 10 * 21 + 16 * 17 + 1 + 4
  prompt = model.trace()
  assert prompt.trace.seq_len == n == 488
  return raw, lock, model, prompt, model.trace(cache_len=n)


@pytest.fixture(scope="module")
def svg_release(tmp_path_factory):
  raw, _, lock = unpack_pair(tmp_path_factory.mktemp("svg"), SVG)
  model = ParentReplay(
    SVG, lock["revision"], raw, task_class="UnlimitedSVGForCausalLM", release_prompt=True
  )
  prompt = model.trace()
  n = 1 + 32 * (32 + 1) + 1 + 2
  assert prompt.trace.seq_len == n == 1060
  return raw, lock, model, prompt, model.trace(cache_len=n)


def parent_report(capture):
  _, lock, model, prompt, decode = capture
  meta = model.metadata
  traces = [
    {
      **g.trace.model_dump(),
      "folded": False,
      "dtype": "bfloat16",
      "compute": dict(
        g.summary.model_dump(
          include={"traced_flops", "full_flops", "traced_activation_bytes", "full_activation_bytes"}
        ),
        coverage="partial",
        flops_per_mac=2,
      ),
      **{
        side: [t.model_dump(include={"name", "shape", "dtype"}) for t in getattr(g, side)]
        for side in ("inputs", "outputs")
      },
    }
    for g in (decode, prompt)
  ]
  traces[0]["cache"] = decode.summary.kv_cache.model_dump()
  item = {
    "id": "model",
    "model_type": meta.model_type,
    "architectures": meta.architectures.copy(),
    "resolved_class": meta.resolved_class,
    "architecture": {"hidden_size": 1280, "num_hidden_layers": 12},
    "parameters": {"unique": 3_336_106_240, "tie_word_embeddings": False},
    "layers": [{"index": i, "stack": "layers", "type": None} for i in range(12)],
    "traces": traces,
  }
  return {
    "identity": {
      "model_id": meta.model_id,
      "source_revision": lock["revision"],
      "config_origin": "declared",
      "config_sha256": meta.config_sha256,
      "raw_config_sha256": lock["raw_sha256"],
    },
    "components": [item],
    "provenance": dict(
      prompt.trace.model_dump(include={"torch_version", "transformers_version", "tracer_version"}),
      graph_ir_version=1,
    ),
    "evidence": {"/components/0": {"state": "known", "sources": [{"kind": "graph"}]}},
  }


def test_ocr_evidence_retains_returned_prompt_state(tiled_ocr):
  from llm_dag_tracer.verify import evaluate, verify_sources

  raw, lock, model, _, _ = tiled_ocr
  meta = model.metadata
  doc = parent_report(tiled_ocr)
  item = doc["components"][0]
  step, start = item["traces"]

  def check():
    return evaluate(
      verify_sources(raw, doc, "model", lock), strict=True, modes=("prefill", "decode")
    )

  clean = check()
  assert clean["passed"], clean["failures"]
  for obj, key, bad, field in (
    (item, "resolved_class", "DeepseekOCRForCausalLM", "resolved_class"),
    (start, "cache_len", 1, "cache_len"),
    (start, "folded", True, "folded"),
    (start, "inputs", [*start["inputs"], step["inputs"][1]], "prefill_input"),
    (start["inputs"][2], "shape", [2, 3, 512, 512], "prefill_input"),
    (start["inputs"][1], "shape", [1, 3, 2048, 2048], "prefill_input"),
    (start["outputs"][0], "dtype", "bfloat16", "prefill_output"),
    (start["outputs"][1], "shape", [1, 10, 487, 128], "prefill_output"),
    (start["outputs"][2], "name", "present_key_0", "prefill_output"),
    (start, "outputs", start["outputs"][:1], "prefill_output"),
    (step, "cache_len", 489, "decode_history"),
    (step["inputs"][1], "name", "past_value_0", "decode_input"),
    (step, "inputs", [*step["inputs"], start["inputs"][1]], "decode_input"),
    (step["outputs"][-1], "dtype", "float32", "decode_output"),
    (step["cache"], "total_bytes_per_token", 61439, "cache_storage"),
  ):
    original = obj[key]
    obj[key] = bad
    assert "field:" + field in check()["failures"], (key, field)
    obj[key] = original
    assert check() == clean
  for suffix, field in (
    ("1/outputs/24/shape", "prefill_output"),
    ("0/mode", "decode_input"),
    ("1/mode", "prefill_input"),
    ("1/seq_len", "prefill_input"),
    ("1/batch_size", "prefill_input"),
    ("0/dtype", "decode_input"),
    ("0/cache/total_bytes_per_token", "cache_storage"),
    ("0/cache/per_layer_elems_per_token/11", "cache_storage"),
  ):
    path = "/components/0/traces/" + suffix
    doc["evidence"][path] = {"state": "unknown"}
    assert "field:" + field in check()["failures"], suffix
    del doc["evidence"][path]
  assert check() == clean
  # A report cannot opt into the two reviewed recipes by changing its own revision.
  lock = dict(lock, revision="a" * 40)
  doc["identity"]["source_revision"] = lock["revision"]
  assert "field:prefill_state" in check()["failures"]
  doc["identity"]["source_revision"] = lock["revision"] = meta.source_revision
  for i in range(1, 25):
    missing = start["outputs"].pop(i)
    assert check()["failures"] == ["field:prefill_output"]
    start["outputs"].insert(i, missing)
  assert check() == clean


def test_ocr_boundary_checks_image_before_returning_counts(tiled_ocr, monkeypatch):
  from llm_dag_tracer.semantics import _Paths

  _, _, model, graph, decode = tiled_ocr
  paths = _Paths(graph)
  mask = next(n for n in graph.nodes if n.op == "aten.ge.Scalar")
  sam = next(n for n in graph.nodes if n.op == "aten.scaled_dot_product_attention.default")
  positions = [
    n for n in graph.nodes if n.namespace == "vision/sam_model" and n.op == "aten.add.Tensor"
  ]
  assert len(positions) == 2
  resized = paths.source(paths.source(paths.source(positions[0], 1)))
  scatter = next(n for n in graph.nodes if n.op == "aten.masked_scatter.default")
  for obj, key, bad, reason in (
    (paths.by_weight["vision.sam_model.patch_embed.weight"], "attrs", {}, "SAM"),
    (positions[1], "attrs", {"alpha": "0"}, "SAM"),
    (resized, "attrs", {"arg_1": "[40, 40]", "arg_2": "True"}, "SAM"),
    (paths.source(positions[0]), "attrs", {"arg_1": "[0, 3, 2, 1]"}, "SAM"),
    (sam, "attrs", {"is_causal": "True"}, "SAM"),
    (paths.by_weight["vision.projector.weight"], "op", "aten.add.Tensor", "fusion|view"),
    (paths.by_weight["vision.projector.weight"], "attrs", {"arg_2": "None"}, "projector"),
    (paths.by_weight["vision.image_newline"], "attrs", {}, "row"),
    (scatter, "attrs", {"arg_1": "None"}, "insertion"),
    (mask, "attrs", {"arg_1": "2"}, "insertion"),
  ):
    with monkeypatch.context() as patch:
      patch.setattr(obj, key, bad)
      with pytest.raises(ValueError, match=reason):
        model.check_boundary(graph)
      with pytest.raises(ValueError, match=reason):
        model.check_boundary(decode, previous=graph)
  model.check_boundary(decode, previous=graph)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_ocr_boundary_checks_live_head_and_append(tiled_ocr, monkeypatch, mode):
  from llm_dag_tracer.semantics import _Paths

  _, _, model, prompt, step = tiled_ocr
  graph = prompt if mode == "prefill" else step
  paths = _Paths(graph)
  cache = paths.source(paths.slot("output", "present_value_11"))
  seed = paths.source(cache)
  if mode == "decode":
    seed = paths.source(seed)
  rotation = next(
    n
    for n in graph.nodes
    if n.namespace == "model/layers.11/self_attn" and n.op == "aten.neg.default"
  )
  result = paths.slot("output", "logits")
  for obj, key, bad, reason in (
    (result, "outputs", [], "logits"),
    (result, "outputs", [result.outputs[0].model_copy(update={"shape": [1, 1, 8192]})], "logits"),
    (paths.by_weight["model.embed_tokens.weight"], "op", "aten.add.Tensor", "embedding|insertion"),
    (paths.by_weight["lm_head.weight"], "attrs", {"arg_2": "bias"}, "lm_head"),
    (graph.layer_folding, "folded", True, "trace"),
    (rotation, "op", "aten.abs.default", "attention"),
    (paths.source(cache, 1), "attrs", {"arg_1": "0", "arg_2": "2"}, "attention"),
    (seed.inputs[0], "shape", [1, 10, 9, 128], "cache"),
    (seed, "op", "aten.zeros.default", "cache"),
  ):
    with monkeypatch.context() as patch:
      patch.setattr(obj, key, bad)
      with pytest.raises(ValueError, match=reason):
        model.check_boundary(graph)
  model.check_boundary(graph)


def test_svg_projected_slots_in_release_order(svg_release):
  _, _, model, _, _ = svg_release
  # Tag rows in the CLIP half and columns in the SAM half with exact small integers.
  patches = torch.zeros(1, 1024, 2048)
  patches[0, :, 0] = torch.arange(32).repeat_interleave(32)
  patches[0, :, 1024] = torch.arange(32).repeat(32)
  weight = torch.zeros(1280, 2048)
  weight[0, 0], weight[0, 1024] = 32, 1
  bias = torch.ones(1280)
  projected = torch.func.functional_call(
    model.vision.projector, {"weight": weight, "bias": bias}, (patches,)
  )
  newline = torch.full((1280,), -1.0)
  packed = pack_views(projected, None, (1, 1), newline, newline * 2)
  text = torch.full((1, 1060, 1280), -3.0)
  actual = insert_image(text, packed, text_lengths=model.text_lengths)
  expected = text.clone()
  for i in range(1024):
    slot = 1 + i + i // 32
    expected[0, slot] = bias
    expected[0, slot, 0] = i + 1
  expected[0, 33:1057:33] = -1
  expected[0, 1057] = -2
  assert torch.equal(actual, expected)


def test_svg_primary_task_requires_evidence(svg_release, monkeypatch):
  from llm_dag_tracer.verify import evaluate, verify_sources

  raw, lock, model, prompt, step = svg_release
  doc = parent_report(svg_release)
  item = doc["components"][0]
  primary, fallback = item["architectures"]
  cfg = json.loads(raw)
  assert cfg["auto_map"]["AutoModelForCausalLM"] == "modeling_unlimitedsvg." + primary

  def check():
    return evaluate(
      verify_sources(raw, doc, "model", lock), strict=True, modes=("prefill", "decode")
    )

  clean = check()
  assert clean["passed"]
  for name in ("model_type", "architectures", "resolved_class"):
    value = item.pop(name)
    assert "field:" + name in check()["failures"]
    item[name] = value
    assert check() == clean
  for name in (
    "model_type",
    "architectures",
    "architectures/0",
    "architectures/1",
    "resolved_class",
  ):
    path = "/components/0/" + name
    doc["evidence"][path] = {"state": "unknown"}
    assert "field:" + name.split("/")[0] in check()["failures"]
    del doc["evidence"][path]
    assert check() == clean
  with monkeypatch.context() as change:
    change.setitem(item, "architectures", [fallback, primary])
    assert "field:architectures" in check()["failures"]
  for cls in (primary, fallback):
    with monkeypatch.context() as change:
      change.setitem(item, "resolved_class", cls)
      assert "field:resolved_class" in check()["failures"]
  assert check() == clean
  with monkeypatch.context() as change:
    change.setattr(model, "task_class", fallback)
    for graph in (step, prompt):
      with pytest.raises(ValueError, match="primary task"):
        model.check_boundary(graph)
  model.check_boundary(step, previous=prompt)


def test_svg_interpolation_and_row_precision(svg_release, monkeypatch):
  from llm_dag_tracer.semantics import _Paths

  _, _, model, prompt, step = svg_release
  paths = _Paths(prompt)

  def corrupt(node, field, value, reason):
    # Keep both ends of each link consistent so the path checker must derive the layout.
    with monkeypatch.context() as change:
      change.setattr(node.outputs[0], field, value)
      for edge in prompt.edges:
        if edge.src_node == node.id:
          change.setattr(edge, field, value)
          change.setattr(paths.nodes[edge.dst_node].inputs[edge.dst_port], field, value)
      with pytest.raises(ValueError, match=reason):
        model.check_boundary(step, previous=prompt)

  sam, clip = (n for n in prompt.nodes if n.op == "aten._upsample_bicubic2d_aa.vec")
  for resize, channels, side, tower in ((sam, 768, 128, "SAM"), (clip, 1024, 32, "CLIP")):
    assert resize.outputs[0].shape == [1, channels, side, side]
    corrupt(resize, "shape", [1, channels, side // 2, side // 2], tower)
    corrupt(resize, "dtype", "float16", tower)
    corrupt(paths.source(resize), "dtype", "bfloat16", tower)
    corrupt(paths.source(resize), "shape", [1, channels, side, side], tower)
  scatter = next(n for n in prompt.nodes if n.op == "aten.masked_scatter.default")
  packed = paths.source(scatter, 2)
  for node in (
    paths.source(packed),
    paths.source(packed, 1),
    paths.by_weight["vision.image_newline"],
  ):
    corrupt(node, "dtype", "float16", "row|separator|newline")
  neck = next(n for n in prompt.nodes if n.namespace == "vision/sam_model/neck")
  with monkeypatch.context() as change:
    change.setattr(neck, "attrs", {"arg_1": "[0, 3, 2, 1]"})
    with pytest.raises(ValueError, match="SAM"):
      model.check_boundary(prompt)
  model.check_boundary(step, previous=prompt)


def test_svg_pinned_graphs_follow_release_prompt_and_head(svg_release, monkeypatch):
  from llm_dag_tracer.semantics import _Paths
  from llm_dag_tracer.verify import evaluate, verify_sources

  raw, lock, _, prompt, step = svg_release
  doc = parent_report(svg_release)

  def check():
    graphs = {g.trace.mode: g.model_dump_json().encode() for g in (step, prompt)}
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in graphs.items()}
    comparison = verify_sources(raw, doc, "model", dict(lock, graph_sha256=digests), graphs=graphs)
    assert comparison["graph_sha256"] == digests
    return evaluate(comparison, strict=True, modes=("prefill", "decode"))

  clean = check()
  assert clean["passed"], clean["failures"]
  expected = {r["field"]: r["expected"] for r in clean["rows"] if r["source"] == "GraphIR"}
  assert expected["graph_unique"] == 3_336_106_240
  assert expected["graph_tie_word_embeddings"] is False
  assert expected["graph_prefill_coverage"] == expected["graph_decode_coverage"] == "partial"
  item = doc["components"][0]
  for name, bad in (("unique", 3_336_106_241), ("tie_word_embeddings", True)):
    with monkeypatch.context() as change:
      change.setitem(item["parameters"], name, bad)
      assert check()["failures"] == ["field:graph_" + name]
      del item["parameters"][name]
      assert check()["failures"] == ["field:graph_" + name]
  with monkeypatch.context() as change:
    change.setitem(item["layers"][-1], "representative", 0)
    with pytest.raises(ValueError, match="layer map"):
      check()
  for path in (
    "layers/0/index",
    "layers/11/stack",
    "traces/0/granularity",
    "traces/1/export_strategy",
  ):
    with monkeypatch.context() as change:
      change.setitem(doc["evidence"], "/components/0/" + path, {"state": "unknown"})
      with pytest.raises(ValueError, match="missing parent graph evidence"):
        check()
  for key, value in (("granularity", "module"), ("export_strategy", "draft_export")):
    with monkeypatch.context() as change:
      change.setitem(item["traces"][0], key, value)
      change.setattr(step.trace, key, value)
      with pytest.raises(ValueError, match="invalid parent identity or trace"):
        check()
  paths, decode = _Paths(prompt), _Paths(step)
  k = decode.source(decode.slot("output", "present_key_11"))
  # Repin each changed graph. A matching digest alone cannot prove the operation.
  for target, field, value, reason in (
    (step.model, "architectures", ["DeepseekOCRForCausalLM"], "primary task"),
    (prompt.model, "resolved_class", "UnlimitedSVGForCausalLM", "primary task"),
    (prompt.inputs[1], "shape", [1, 3, 1024, 1024], "image inputs"),
    (paths.by_weight["vision.projector.weight"], "attrs", {"arg_2": "None"}, "projector"),
    (paths.by_weight["vision.image_newline"], "attrs", {"arg_1": "[31, 1, -1]"}, "row"),
    (paths.by_weight["lm_head.weight"], "op", "aten.add.Tensor", "lm_head"),
    (decode.by_weight["lm_head.weight"], "op", "aten.add.Tensor", "lm_head"),
    (k, "attrs", {"arg_1": "-1"}, "attention at layer 11"),
  ):
    with monkeypatch.context() as change:
      change.setattr(target, field, value)
      with pytest.raises(ValueError, match=reason):
        check()
  assert check() == clean


def check_control_graph_pair(capture):
  from llm_dag_tracer.verify import evaluate, verify_sources

  raw, lock, _, prompt, step = capture
  doc = parent_report(capture)
  assert evaluate(verify_sources(raw, doc, "model", lock), strict=True)["passed"]
  graphs = {g.trace.mode: g.model_dump_json().encode() for g in (prompt, step)}
  pins = {k: hashlib.sha256(data).hexdigest() for k, data in graphs.items()}
  with pytest.raises(ValueError, match="image inputs|release prompt"):
    verify_sources(raw, doc, "model", dict(lock, graph_sha256=pins), graphs=graphs)


def test_tiled_control_is_not_a_release_graph_pair(tiled_ocr):
  check_control_graph_pair(tiled_ocr)
