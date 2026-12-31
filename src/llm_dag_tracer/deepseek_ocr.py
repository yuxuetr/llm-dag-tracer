"""Offline replays of the MHA variants in DeepSeek-OCR and Unlimited-SVG."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from transformers import DeepseekV2Config, DynamicCache, LlamaConfig, LlamaModel
from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe

from llm_dag_tracer.deepseek_ocr_vision import DeepEncoder, check_fusion
from llm_dag_tracer.repo_probe import read_indexed_safetensors
from llm_dag_tracer.schema import GraphIR, LayerFoldingInfo, ModelMetadata, read_json_unique
from llm_dag_tracer.semantics import _Paths
from llm_dag_tracer.tracer import trace_nn_module
from llm_dag_tracer.verify import _compare_inventory, _unpack_experts

# The root is passed to the release constructor. language_config is a second
# declaration, never a fallback for a missing argument.
_RELEASES = {
  "deepseek-ai/DeepSeek-OCR": (
    "9f30c71f441d010e5429c532364a86705536c53a",
    "ac358c28898de6a71e84e0cb959fcc97fcb9c674edae13cd24286c17b90032d8",
    8192,
  ),
  "baidu/Unlimited-SVG": (
    "b639846504cd82058351bd2db65da17c4a848b6c",
    "3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f",
    32768,
  ),
}
_HEADERS = {
  "deepseek-ai/DeepSeek-OCR": (
    "b51d17cc7b282880006a162b06e3a5c4c0a566f3d3093f34a93450ca5a91bd74",
    "734fc1d13a67e9db0da68614c8f8c58d8bdde098404cdda6face2c50129c21a5",
  ),
  "baidu/Unlimited-SVG": (
    "7176cc8c588a0f1e0bd4736f6dc0f507520adf197f0380d13a2aea3e4fcd2695",
    "ef39969cd84f241471fb65ba8c56bcf3c9fb066cda1b64b719e78afdcbd34245",
  ),
}
_SVG = "baidu/Unlimited-SVG"
_DECLARED = {
  "use_mla": False,
  "kv_lora_rank": None,
  "q_lora_rank": None,
  "qk_nope_head_dim": 0,
  "qk_rope_head_dim": 0,
  "v_head_dim": 0,
  "num_attention_heads": 10,
  "num_key_value_heads": 10,
  "hidden_size": 1280,
  "intermediate_size": 6848,
  "num_hidden_layers": 12,
  "first_k_dense_replace": 1,
  "n_routed_experts": 64,
  "n_shared_experts": 2,
  "moe_intermediate_size": 896,
  "num_experts_per_tok": 6,
  "topk_method": "greedy",
  "n_group": 1,
  "topk_group": 1,
  "vocab_size": 129280,
  "torch_dtype": "bfloat16",
  "lm_head": True,
  "rm_head": False,
  "bos_token_id": 0,
  "eos_token_id": 1,
}
# configuration_deepseek_v2.py in both pins, including the spelling of the
# actual routing method override above (the unused default is "gready").
_DEFAULTS = {
  "moe_layer_freq": 1,
  "norm_topk_prob": False,
  "routed_scaling_factor": 1.0,
  "scoring_func": "softmax",
  "hidden_act": "silu",
  "tie_word_embeddings": False,
  "attention_bias": False,
  "attention_dropout": 0.0,
  "rope_theta": 10000.0,
  "rope_scaling": None,
  "rms_norm_eps": 1e-6,
  "use_cache": True,
  "ep_size": 1,
}


def compare_release(repo: str, revision: str, raw: bytes | None) -> dict:
  """Check both copies even on edited bytes. Only exact pins authorize replay."""
  if repo not in _RELEASES:
    raise ValueError(f"unreviewed release {repo}")
  commit, digest, limit = _RELEASES[repo]
  root = read_json_unique(raw) if raw is not None else {}
  if not isinstance(root, dict) or not isinstance(root.get("language_config", {}), dict):
    raise TypeError("expected objects at config.json and /language_config")
  issues = {}

  def check(section, prefix, key, expected):
    path = prefix + "/" + key
    if key not in section:
      issues[path] = {"status": "unknown", "expected": expected}
    elif json.dumps(section[key], sort_keys=True) != json.dumps(expected, sort_keys=True):
      issues[path] = {"status": "conflict", "expected": expected, "observed": section[key]}

  identity = {"revision": revision}
  if raw is not None:
    identity["sha256"] = hashlib.sha256(raw).hexdigest()
  check(identity, "config.json", "revision", commit)
  check(identity, "config.json", "sha256", digest)
  check(root, "", "model_type", "deepseek_vl_v2")
  classes = ["DeepseekOCRForCausalLM"]
  module = "modeling_deepseekocr"
  if repo == _SVG:
    classes.insert(0, "UnlimitedSVGForCausalLM")
    module = "modeling_unlimitedsvg"
  mapping = {
    "AutoModel": f"{module}.{classes[0]}",
    "AutoConfig": f"{module}.{classes[0].removesuffix('ForCausalLM')}Config",
  }
  if repo == _SVG:
    mapping["AutoModelForCausalLM"] = mapping["AutoModel"]
  check(root, "", "architectures", classes)
  check(root, "", "auto_map", mapping)
  check(root, "", "tile_tag", "2D")
  check(root, "", "global_view_pos", "head")
  check(root, "", "candidate_resolutions", [[1024, 1024]])
  projector = root.get("projector_config", {})
  if not isinstance(projector, dict):
    raise TypeError("expected an object at /projector_config")
  # Both authors construct this exact linear layer independently of the config.
  check(projector, "/projector_config", "model_type", "mlp_projector")
  check(projector, "/projector_config", "projector_type", "linear")
  check(projector, "/projector_config", "input_dim", 2048)
  check(projector, "/projector_config", "n_embed", 1280)
  vision = root.get("vision_config", {})
  if not isinstance(vision, dict) or not isinstance(vision.get("width", {}), dict):
    raise TypeError("expected objects at /vision_config and /vision_config/width")
  check(vision, "/vision_config", "image_size", 1024)
  check(vision, "/vision_config", "model_type", "vision")
  check(vision, "/vision_config", "model_name", "deeplip_b_l")
  check(vision, "/vision_config", "mlp_ratio", 3.7362)
  # DeepEncoder's two builders set these independently of vision_config.
  for tower, fields in {
    "sam_vit_b": {
      "layers": 12,
      "heads": 12,
      "width": 768,
      "global_attn_indexes": [2, 5, 8, 11],
      "downsample_channels": [512, 1024],
    },
    "clip-l-14-224": {
      "layers": 24,
      "heads": 16,
      "width": 1024,
      "image_size": 224,
      "patch_size": 14,
    },
  }.items():
    declaration = vision.get("width", {}).get(tower, {})
    if not isinstance(declaration, dict):
      raise TypeError(f"expected an object at /vision_config/width/{tower}")
    for key, value in fields.items():
      check(declaration, "/vision_config/width/" + tower, key, value)
  language = root.get("language_config", {})
  check(language, "/language_config", "architectures", ["DeepseekV2ForCausalLM"])
  for prefix, section in (("", root), ("/language_config", language)):
    for key, value in {**_DECLARED, "max_position_embeddings": limit}.items():
      check(section, prefix, key, value)
    for key, value in _DEFAULTS.items():
      if key in section:
        check(section, prefix, key, value)
  status = "unknown" if issues else "match"
  if any(i["status"] == "conflict" for i in issues.values()):
    status = "conflict"
  return dict(repo=repo, **identity, status=status, issues=issues, defaults=_DEFAULTS.copy())


class DecoderReplay(nn.Module):
  """Full local eager decoder. Use the installed V2 implementation only for the MoE."""

  def __init__(self, repo: str, revision: str, raw: bytes):
    super().__init__()
    report = compare_release(repo, revision, raw)
    if report["status"] != "match":
      raise ValueError(f"{repo} config.json: {report['issues']}")
    root = json.loads(raw)
    cfg = {**report["defaults"], **root}
    self.config = LlamaConfig(
      **{
        k: cfg[k]
        for k in (
          "vocab_size",
          "hidden_size",
          "intermediate_size",
          "num_hidden_layers",
          "num_attention_heads",
          "num_key_value_heads",
          "hidden_act",
          "rms_norm_eps",
          "max_position_embeddings",
          "tie_word_embeddings",
          "attention_bias",
          "attention_dropout",
          "use_cache",
          "bos_token_id",
          "eos_token_id",
        )
      },
      rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_theta"]},
    )
    self.config._attn_implementation = "eager"
    moe = DeepseekV2Config(
      **{
        k: cfg[k]
        for k in (
          "hidden_size",
          "num_attention_heads",
          "n_routed_experts",
          "n_shared_experts",
          "num_experts_per_tok",
          "moe_intermediate_size",
          "topk_method",
          "n_group",
          "topk_group",
          "routed_scaling_factor",
          "norm_topk_prob",
          "hidden_act",
        )
      }
    )
    moe._experts_implementation = "batched_mm"
    with torch.device("meta"):
      self.model = LlamaModel(self.config)
      for i, layer in enumerate(self.model.layers):
        if i >= cfg["first_k_dense_replace"] and i % cfg["moe_layer_freq"] == 0:
          layer.mlp = DeepseekV2Moe(moe)
      self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)
    # Keep rotary frequencies in FP32.
    self.model.embed_tokens.bfloat16()
    self.model.layers.bfloat16()
    self.model.norm.bfloat16()
    self.lm_head.bfloat16()
    self.eval()
    # Match the GraphIR declaration digest while retaining the original bytes' hash.
    source = {k: v for k, v in root.items() if k not in {"_name_or_path", "_commit_hash"}}
    normalized = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    declared = {
      k: cfg[k]
      for k in (
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "hidden_size",
        "vocab_size",
        "intermediate_size",
        "num_experts_per_tok",
        "max_position_embeddings",
      )
    }
    self.metadata = ModelMetadata(
      model_id=repo,
      model_type=root["model_type"],
      architectures=root["architectures"],
      resolved_class=type(self).__name__,
      component="text",
      source_revision=revision,
      config_sha256=hashlib.sha256(normalized).hexdigest(),
      config_sources={
        "config_sha256": "declared",
        "raw_config_sha256": report["sha256"],
        **{key: f"declared:{key}" for key in declared},
        "num_experts": "declared:n_routed_experts",
        "head_dim": "derived",
        "activation": "default",
        "norm_eps": "default",
        "rope_theta": "default",
        "tie_word_embeddings": "distinct_parameters",
      },
      activation=cfg["hidden_act"],
      norm_eps=cfg["rms_norm_eps"],
      rope_theta=cfg["rope_theta"],
      head_dim=self.config.head_dim,
      num_experts=cfg["n_routed_experts"],
      **declared,
    )

  def forward(self, ids: torch.Tensor, *past: torch.Tensor):
    return self.decode(self.model.embed_tokens(ids), past)

  def decode(self, x: torch.Tensor, past: tuple[torch.Tensor, ...]):
    offset = 0
    if past:
      if len(past) != 2 * len(self.model.layers) or past[0].ndim != 4:
        raise ValueError("expected one KV cache pair per layer")
      offset = past[0].size(2)
      shape = (x.size(0), self.config.num_key_value_heads, offset, self.config.head_dim)
      if offset < 1 or any(
        t.shape != shape or t.dtype != x.dtype or t.device != x.device for t in past
      ):
        raise ValueError("inconsistent cache geometry or dtype")
    if offset + x.size(1) > self.config.max_position_embeddings:
      raise ValueError("exceeds max_position_embeddings")
    cache = DynamicCache(zip(past[::2], past[1::2]), config=self.config)
    output = self.model(inputs_embeds=x, cache=cache, use_cache=True)
    return (
      self.lm_head(output.last_hidden_state).float(),
      *(state for key, value, _ in cache for state in (key, value)),
    )

  def trace(self) -> GraphIR:
    return self._capture((torch.empty(1, 8, dtype=torch.long, device="meta"),), ["input_ids"], 0)

  def _capture(self, inputs: tuple[torch.Tensor, ...], names: list[str], offset: int) -> GraphIR:
    depth = self.config.num_hidden_layers
    graph = trace_nn_module(
      self,
      inputs,
      model_id=self.metadata.model_id,
      # Keep the reference independent when a caller edits a captured graph in place.
      metadata=self.metadata.model_copy(deep=True),
      granularity="aten",
      seq_len=inputs[0].size(1),
      mode="decode" if offset else "prefill",
      cache_len=offset,
      input_names=names,
      output_names=["logits"]
      + [f"present_{kv}_{i}" for i in range(depth) for kv in ("key", "value")],
      folding=LayerFoldingInfo(folded=False, original_num_layers=depth, traced_num_layers=depth),
    )
    if graph.trace.export_strategy == "draft_export":
      raise ValueError("expected a non-draft decoder trace")
    return graph


def insert_image(
  text: torch.Tensor, image: torch.Tensor, *, text_lengths: tuple[int, int] = (2, 2)
) -> torch.Tensor:
  """Specialize images_seq_mask to a single contiguous image span."""
  before, after = text_lengths
  if (
    text.ndim != 3
    or text.size(0) != 1
    or min(before, after) < 0
    or text.size(1) <= before + after
    or image.shape != (text.size(1) - before - after, text.size(2))
  ):
    raise ValueError("feature count or width disagrees with image slots")
  positions = torch.arange(text.size(1), device=text.device)
  mask = (positions >= before) & (positions < text.size(1) - after)
  return text.masked_scatter(mask[:, None], image)


def _stored_name(name: str) -> tuple[str, str]:
  if not name.startswith("vision."):
    return ("lm_head" if name.startswith("lm_head.") else "decoder"), name
  key = name.removeprefix("vision.")
  if key.startswith("sam_model."):
    key = key.replace(".patch_embed.", ".patch_embed.proj.")
    for i, layer in enumerate(("conv1", "layer_norm1", "conv2", "layer_norm2")):
      key = key.replace(f".neck.{layer}.", f".neck.{i}.")
    return "sam", "model." + key.replace(".layer_norm", ".norm")
  if key.startswith("vision_model."):
    key = key.replace(".layers.", ".transformer.layers.")
    for proj in ("qkv_proj", "out_proj"):
      key = key.replace(f".{proj}.", f".self_attn.{proj}.")
    return "clip", "model." + key
  if key.startswith("projector."):
    return "projector", "model." + key.replace("projector.", "projector.layers.")
  return "separators", "model." + key


def _check_attention(paths: _Paths, layer: int, length: int, offset: int) -> None:
  """Follow the output projection back to the query and both returned cache tensors."""
  prefix = f"model.layers.{layer}.self_attn."
  error = f"incorrect parent attention at layer {layer}"
  source = paths.source

  def operand(node, op, port=0, **attrs):
    parent = source(node, port)
    if parent.op != op or any(parent.attrs.get(k) != v for k, v in attrs.items()):
      raise ValueError(f"{error}, expected {op} before {node.id}")
    return parent

  out = paths.by_weight[prefix + "o_proj.weight"]
  if out.id not in paths.logits_path:
    raise ValueError(f"{error}, disconnected output")
  flat = operand(out, "aten.reshape.default")
  if source(flat).op == "aten.contiguous.default":
    flat = source(flat)
  heads = operand(flat, "aten.transpose.int", arg_1="1", arg_2="2")
  context = operand(heads, "aten.matmul.default")
  drop = operand(context, "aten.dropout.default", arg_1="0.0", arg_2="False")
  cast = operand(drop, "aten.to.dtype", arg_1="bfloat16")
  probabilities = operand(cast, "aten.softmax.int", arg_1="-1", arg_2="float32")
  masked = operand(probabilities, "aten.add.Tensor")
  mask = operand(masked, "aten.where.ScalarOther", 1, arg_2=str(torch.finfo(torch.bfloat16).min))
  scaled = operand(masked, "aten.mul.Tensor", arg_1=str(128**-0.5))
  scores = operand(scaled, "aten.matmul.default")
  keys = operand(scores, "aten.transpose.int", 1, arg_1="2", arg_2="3")
  query = operand(scores, "aten.add.Tensor")
  key = source(source(keys), 1)
  if not all(paths.unit_add(n) for n in (masked, query, key)):
    raise ValueError(f"{error}, disabled mask or rotation")

  # A projection can remain an ancestor even if a transpose or half rotation is wrong.
  try:
    value = source(source(context, 1), 1)
    for port, current in enumerate((query, key, value)):
      projection = paths.by_weight[prefix + "qkv"[port] + "_proj.weight"]
      head = current if port == 2 else source(source(current))
      if (
        projection.op != "aten.linear.default"
        or not paths.projected_head(prefix, port, projection, head, "bfloat16")
        or (port != 2 and not paths.split_half_rotation(current, head))
      ):
        raise ValueError(current.id)
  except (KeyError, IndexError, ValueError) as exc:
    raise ValueError(f"{error}, invalid projected heads or rotary positions") from exc

  def positions(node, axes, start, count):
    for axis in reversed(axes):
      node = paths.unary(node, "unsqueeze.default", axis)
    base = paths.unary(node, "add.Tensor", start)
    if base.op != "aten.arange.default" or base.attrs.get("arg_0") != str(count):
      raise ValueError(base.id)

  # A correct KV extent does not prove that the next query sees the right prefix.
  try:
    bounds = paths.unary(source(mask), "expand.default", [1, -1, length, length + offset])
    if bounds.op != "aten.le.Tensor" or source(mask, 1).op != "aten.zeros.default":
      raise ValueError(bounds.id)
    positions(source(bounds), (0, 1, 2), 0, length + offset)
    positions(source(bounds, 1), (0, 1, 3), offset, length)
    table = None
    for rotated in (query, key):
      for port, fn in enumerate(("cos", "sin")):
        product = operand(rotated, "aten.mul.Tensor", port)
        cast = paths.unary(source(product, 1), "unsqueeze.default", 1)
        scale = paths.unary(cast, "to.dtype", "bfloat16")
        phase = paths.unary(paths.unary(scale, "mul.Tensor", 1.0), fn + ".default")
        if table is not None and table is not phase:
          raise ValueError(phase.id)
        table = phase
    if table is None or table.op != "aten.cat.default" or table.attrs != {"arg_1": "-1"}:
      raise ValueError("missing phase table")
    angles = operand(table, "aten.mul.Tensor")
    if (
      source(table, 1) is not angles
      or source(angles, 1) is not paths.by_weight["model.rotary_emb.inv_freq"]
    ):
      raise ValueError("wrong frequency source")
    positions(paths.unary(source(angles), "to.dtype", "float32"), (0, 2), offset, length)
  except (KeyError, IndexError, ValueError) as exc:
    raise ValueError(f"{error}, inconsistent cache positions") from exc
  projections = {paths.by_weight[prefix + role + "_proj.weight"].id for role in "qkv"}
  if mask.outputs[0].shape != [1, 1, length, offset + length] or paths.ancestors(
    query, projections
  ) & projections != {paths.by_weight[prefix + "q_proj.weight"].id}:
    raise ValueError(f"{error}, wrong mask or query")
  for role, consumer, port in (("key", keys, 0), ("value", context, 1)):
    cache = operand(consumer, "aten.cat.default", port, arg_1="-2")
    if len(cache.inputs) != 2 or cache is not source(
      paths.slot("output", f"present_{role}_{layer}")
    ):
      raise ValueError(f"{error}, wrong {role} source")
    # DynamicCache starts each layer empty, even when loading a supplied prefix.
    initial = source(cache) if offset else cache
    seed = source(initial)
    if len(initial.inputs) != 2 or seed.op != "aten.detach_.default" or len(seed.inputs) != 1:
      raise ValueError(f"{error}, wrong {role} cache initialization")
    empty = seed.inputs[0]
    constant = paths.weights.get(empty.weight_id or "")
    if (
      constant is None
      or not empty.role == constant.kind == "constant"
      or empty.source_node_id is not None
      or empty.source_output_index is not None
      or not empty.shape == constant.shape == initial.inputs[0].shape == [0]
      or not empty.dtype == constant.dtype == initial.inputs[0].dtype == "bfloat16"
      or constant.numel != 0
      or constant.bytes != 0
    ):
      raise ValueError(f"{error}, nonempty {role} cache seed")


def _check_routed(paths: _Paths, prefix: str, post, routed) -> None:
  """Bind both expert tables and their coefficients to this layer's greedy top-k."""
  source, unary = paths.source, paths.unary
  n, width = paths.trace.seq_len, _DECLARED["hidden_size"]
  k, experts = _DECLARED["num_experts_per_tok"], _DECLARED["n_routed_experts"]
  router = paths.expert_router(prefix)
  flat = unary(source(router), "to.dtype", "float32")
  total = paths.expert_sum(unary(routed, "view.default", [1, n, width]), post)
  weighted = unary(total, "sum.dim_IntList", [1])
  values, coefficients = paths.parents(weighted)
  matrix = unary(coefficients, "unsqueeze.default", -1)
  vector = unary(matrix, "view.default", [n, k])
  scaled = unary(vector, "reshape.default", [-1])
  top = unary(scaled, "mul.Tensor", _DEFAULTS["routed_scaling_factor"])
  scores = unary(top, "topk.default", k, -1, True, False)
  banks = [paths.by_weight[prefix + "experts." + name] for name in ("gate_up_proj", "down_proj")]
  inner = _DECLARED["moe_intermediate_size"]
  for bank, dims in zip(banks, ([2 * inner, width], [width, inner]), strict=True):
    if (
      bank.op != "aten.index.Tensor"
      or bank.inputs[0].shape != [experts, *dims]
      or bank.outputs[0].shape != [n * k, *dims]
    ):
      raise ValueError(prefix + "expert bank")
  if (
    unary(flat, "view.default", [-1, width]) is not post
    or unary(scores, "softmax.int", -1, "float32") is not router
    or [(t.shape, t.dtype) for t in router.outputs] != [([n, experts], "float32")]
    or [(t.shape, t.dtype) for t in top.outputs] != [([n, k], "float32"), ([n, k], "int64")]
    or scaled.inputs[0].source_output_index != 0
    or weighted.op != "aten.mul.Tensor"
    or weighted.attrs
    or len(weighted.inputs) != 2
    or not paths.packed_experts(router, top, banks, values, paths.model)
  ):
    raise ValueError(prefix + "expert selection")


def _check_decoder(paths: _Paths, entry, cfg) -> None:
  """Follow both residuals back to the inserted image span or the new text token."""
  weights, source = paths.by_weight, paths.source
  width = cfg.hidden_size

  def norm(site):
    return paths.rms_norm(site, width, cfg.rms_norm_eps)

  try:
    result = source(paths.slot("output", "logits"))
    head = paths.unary(result, "to.dtype", "float32")
    shape = [1, paths.trace.seq_len, cfg.vocab_size]
    if (
      head is not weights["lm_head.weight"]
      or head.op != "aten.linear.default"
      or head.attrs
      or len(head.inputs) != 2
      or source(head) is not weights["model.norm.weight"]
      or head.inputs[0].shape != [1, paths.trace.seq_len, width]
      or head.inputs[0].dtype != "bfloat16"
      or [(t.shape, t.dtype) for t in head.outputs] != [(shape, "bfloat16")]
      or [(t.shape, t.dtype) for t in result.outputs] != [(shape, "float32")]
    ):
      raise ValueError("lm_head")
    end = norm("model.norm")
    for i in reversed(range(cfg.num_hidden_layers)):
      prefix = f"model.layers.{i}."
      start = norm(prefix + "input_layernorm")
      middle = norm(prefix + "post_attention_layernorm")
      pre = weights[prefix + "input_layernorm.weight"]
      post = weights[prefix + "post_attention_layernorm.weight"]
      if (
        not paths.unit_add(middle)
        or source(middle) is not start
        or source(middle, 1) is not weights[prefix + "self_attn.o_proj.weight"]
        or any(source(weights[prefix + f"self_attn.{p}_proj.weight"]) is not pre for p in "qkv")
        or not paths.unit_add(end)
        or source(end) is not middle
      ):
        raise ValueError(prefix + "residual")
      branch = source(end, 1)
      mlp = prefix + "mlp."
      if i >= _DECLARED["first_k_dense_replace"]:
        if not paths.unit_add(branch):
          raise ValueError(mlp + "routed and shared sum")
        _check_routed(paths, mlp, post, source(branch))
        branch = source(branch, 1)
        mlp += "shared_experts."
      if (
        branch is not weights[mlp + "down_proj.weight"]
        or not paths.swiglu(mlp)
        or any(source(weights[mlp + role + "_proj.weight"]) is not post for role in ("gate", "up"))
      ):
        raise ValueError(mlp + "SwiGLU")
      end = start
    if end is not entry:
      raise ValueError("input after image insertion")
  except (KeyError, IndexError, ValueError) as exc:
    raise ValueError(f"invalid parent decoder path at {exc}") from exc


class ParentReplay(DecoderReplay):
  """Batch-one image prefill and continuation, bound to the primary release task."""

  def __init__(
    self,
    repo: str,
    revision: str,
    raw: bytes,
    *,
    task_class: str,
    grid: tuple[int, int] = (1, 1),
    release_prompt: bool = False,
  ):
    super().__init__(repo, revision, raw)
    if task_class != self.metadata.architectures[0]:
      raise ValueError(f"{repo} task_class must be {self.metadata.architectures[0]}")
    self.task_class = task_class
    self.metadata.component = "model"
    self.vision = DeepEncoder(grid)
    self.side = 2048 if repo == _SVG and grid == (1, 1) else 1024
    # infer() reserves a slot per patch and per row, plus one separator.
    n = self.side // 64
    cols, rows = grid
    self.slots = n * (n + 1) + 1 + (10 * rows * (10 * cols + 1) if grid != (1, 1) else 0)
    # The authors strip the plain prompt, split on <image> and prepend BOS once.
    self.release_prompt = release_prompt
    before, after = (0, 1), (2, 3)
    if release_prompt:
      before = (0,)
      after = (125430, 28) if repo == _SVG else (201, 21431, 126041, 16)
    self.text_lengths = (len(before), len(after))
    self.prompt_ids = before + (128815,) * self.slots + after

  def check_tokenizer(self, raw: bytes) -> str:
    """Reproduce the recorded prompt IDs with the pinned local tokenizer backend."""
    from tokenizers import Tokenizer

    if not self.release_prompt:
      raise ValueError("tokenizer check requires the release prompt")
    svg = self.metadata.model_id == _SVG
    expected = (
      "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad"
      if svg
      else "a02f8fd5228c90256bb4f6554c34a579d48f909e5beb232dc4afad870b55a8b4"
    )
    if hashlib.sha256(raw).hexdigest() != expected:
      raise ValueError("tokenizer.json differs from the pinned parent")
    backend = Tokenizer.from_buffer(raw)
    marker = backend.encode("<image>", add_special_tokens=False).ids
    suffix = backend.encode(" SVG:" if svg else "\nFree OCR.", add_special_tokens=False).ids
    if (
      backend.get_vocab_size() != 128827
      or marker != [128815]
      or (self.config.bos_token_id, *marker * self.slots, *suffix) != self.prompt_ids
    ):
      raise ValueError("tokenizer.json does not reproduce the release prompt")
    return expected

  def check_processor(self, raw: bytes | None, *, revision: str) -> dict:
    """Check the shared processor declaration against this pinned parent and its live SAM."""
    if (
      revision != self.metadata.source_revision or revision != _RELEASES[self.metadata.model_id][0]
    ):
      raise ValueError("processor revision differs from the parent")
    cfg = read_json_unique(raw) if raw is not None else None
    if not isinstance(cfg, dict) or raw is None:
      raise ValueError("missing or invalid processor_config.json")
    for field, expected in {
      "processor_class": "DeepseekVLV2Processor",
      "candidate_resolutions": [[1024, 1024]],
      "patch_size": 16,
      "downsample_ratio": 4,
      "normalize": True,
      "image_mean": [0.5] * 3,
      "image_std": [0.5] * 3,
      "image_token": "<image>",
    }.items():
      if json.dumps(cfg.get(field)) != json.dumps(expected):
        raise ValueError(f"processor_config.json#/{field} expected {expected}")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "0fe7ba9aa6b967a90e4af40d43c8030cbdd3dbcfbb387b8907625d5e54f0dbbe":
      raise ValueError("processor_config.json digest mismatch")
    sam = self.vision.sam_model
    patch = cfg["patch_size"]
    for layer, kernel, stride, padding in (
      (sam.patch_embed, patch, patch, 0),
      (sam.net_2, 3, 2, 1),
      (sam.net_3, 3, 2, 1),
    ):
      if (
        layer.kernel_size != (kernel, kernel)
        or layer.stride != (stride, stride)
        or layer.padding != (padding, padding)
        or layer.dilation != (1, 1)
      ):
        raise ValueError("SAM kernel, stride, padding or dilation disagrees with processor")
    declared = cfg["candidate_resolutions"][0][0]
    cols, rows = self.vision.grid
    # The published SVG recipe overrides the canvas only on the uncropped path.
    side = 2048 if self.metadata.model_id == _SVG and cols * rows == 1 else declared
    stride = patch * cfg["downsample_ratio"]
    base, tile = side // stride, 640 // stride
    count = base * (base + 1) + 1
    if cols * rows > 1:
      count += rows * tile * (cols * tile + 1)
    if side != self.side or count != self.slots:
      raise ValueError("processor canvas or image positions disagree with parent")
    return {
      "sha256": digest,
      "processor_class": cfg["processor_class"],
      "declared_side": declared,
      "canvas": side,
      "image_positions": count,
    }

  def prepare_prompt(self, image) -> tuple[torch.Tensor, ...]:
    """Replay the reviewed Pillow recipes on CPU for the selected prompt."""
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image)
    if self.side == 2048:
      # The SVG recipe prepares a square canvas before passing it to either processor.
      rgba = image.convert("RGBA")
      image = Image.new("RGB", rgba.size, "white")
      image.paste(rgba, mask=rgba.getchannel("A"))
    else:
      image = image.convert("RGB")
    width, height = image.size
    grid = (1, 1)
    if self.side == 1024 and max(image.size) > 640:
      best = math.inf
      for count in range(2, 10):
        for cols in range(1, count + 1):
          if count % cols:
            continue
          rows = count // cols
          distance = abs(width / height - cols / rows)
          if distance < best or (distance == best and width * height > count * 640**2 / 2):
            grid, best = (cols, rows), distance
    if grid != self.vision.grid:
      raise ValueError(f"processor selected grid {grid}, expected {self.vision.grid}")

    def pixels(view):
      data = torch.frombuffer(bytearray(view.tobytes()), dtype=torch.uint8)
      rgb = data.view(view.height, view.width, 3).permute(2, 0, 1)
      return ((rgb.float() / 255 - 0.5) / 0.5).bfloat16()

    canvas = ImageOps.pad(image, (self.side, self.side), color=(127, 127, 127))
    views = [pixels(canvas).unsqueeze(0)]
    if grid != (1, 1):
      cols, rows = grid
      local = pixels(image.resize((640 * cols, 640 * rows)))
      tiles = local.reshape(3, rows, 640, cols, 640).permute(1, 3, 0, 2, 4)
      views.append(tiles.reshape(rows * cols, 3, 640, 640))
    if any(view.sum().item() == 0 for view in views):
      raise ValueError("zero pixel sum would bypass a required image path")
    ids = torch.tensor([self.prompt_ids])
    return (ids, *views)

  def forward(self, ids: torch.Tensor, *inputs: torch.Tensor):
    if ids.dtype != torch.long or ids.ndim != 2 or ids.size(0) != 1:
      raise ValueError("expected one sequence of int64 IDs for the image slots or decode")
    concrete = not ids.is_meta and not torch.compiler.is_compiling()
    if concrete and ((ids < 0) | (ids >= self.config.vocab_size)).any():
      raise ValueError("token ID outside the parent vocabulary")
    if ids.size(1) == 1:
      if not inputs:
        raise ValueError("expected cache for a one-token decode")
      return super().forward(ids, *inputs)
    if ids.shape != (1, len(self.prompt_ids)):
      raise ValueError("expected one image with the selected prompt length")
    if concrete:
      if self.release_prompt and not torch.equal(ids[0], ids.new_tensor(self.prompt_ids)):
        raise ValueError("concrete IDs differ from the release prompt")
      placeholders = ids == 128815
      start = self.text_lengths[0]
      if not placeholders[:, start : start + self.slots].all() or placeholders.sum() != self.slots:
        raise ValueError("image slots must occupy the entire reserved span")
    image = self.vision(*inputs)
    return self.decode(
      insert_image(self.model.embed_tokens(ids), image, text_lengths=self.text_lengths), ()
    )

  def inventory(self, index: Path | None) -> dict:
    repo = self.metadata.model_id
    result = {
      "repo": repo,
      "revision": self.metadata.source_revision,
      "raw_sha256": self.metadata.config_sources["raw_config_sha256"],
      "task_class": self.metadata.architectures[0],
      "parent_verified": False,
      "status": "unknown",
    }
    if index is None:
      return result
    digest, header = _HEADERS[repo]
    data = read_indexed_safetensors(
      index, index_sha256=digest, shard_digests={"model-00001-of-000001.safetensors": header}
    )
    banks = _unpack_experts(self, 64, 896, ("gate_proj", "up_proj", "down_proj"))
    groups = Counter()
    expected = {}
    for name, tensor in banks.items():
      group, stored = _stored_name(name)
      if stored in expected:
        raise ValueError(f"duplicate checkpoint key {stored}")
      expected[stored] = tensor
      groups[group] += math.prod(tensor[0])
    matched = _compare_inventory(data.tensors, expected, None, None)
    if data.index_total_size != matched["storage_bytes"]:
      raise ValueError("wrong index total_size")
    result.update(matched, index_sha256=digest, shard_sha256=header, groups=dict(groups))
    result["status"] = "mismatch" if matched["issues"] else "matched_inventory"
    return result

  def check_prompt(self, graph: GraphIR) -> None:
    if graph.trace.mode != "prefill":
      raise ValueError("expected a parent image prompt")
    self.check_boundary(graph)

  def _check_image(self, graph: GraphIR) -> None:
    """Bind the local image insertion to the reserved token span."""
    n, width = len(self.prompt_ids), self.config.hidden_size
    inputs = [
      ("input_ids", [1, n], "int64"),
      ("global_image", [1, 3, self.side, self.side], "bfloat16"),
    ]
    if self.vision.grid != (1, 1):
      inputs.append(("tiles", [math.prod(self.vision.grid), 3, 640, 640], "bfloat16"))
    # The release declaration and the serving recipe can specify different resolutions.
    placeholders = [t for node in graph.nodes if node.kind == "input" for t in node.outputs]
    for tensors in (graph.inputs, placeholders):
      if [(t.name, t.shape, t.dtype) for t in tensors] != inputs:
        raise ValueError("image inputs disagree with the replay resolution or crop grid")
    merged = [1, n, width]
    nodes = [node for node in graph.nodes if node.op == "aten.masked_scatter.default"]
    if (
      graph.trace.seq_len != n
      or len(nodes) != 1
      or [(t.shape, t.dtype) for t in nodes[0].inputs]
      != [(merged, "bfloat16"), ([n, 1], "bool"), ([self.slots, width], "bfloat16")]
      or [(t.shape, t.dtype) for t in nodes[0].outputs] != [(merged, "bfloat16")]
    ):
      raise ValueError("image insertion disagrees with the reserved prompt span")
    paths = check_fusion(graph, nodes[0], grid=self.vision.grid, text_lengths=self.text_lengths)
    expected = [(self.side // 64) ** 2] if self.vision.grid == (1, 1) else [100, 256]
    if paths != expected:
      raise ValueError("unexpected local and global path order")
    stems = [node for node in graph.nodes if node.namespace == "vision/sam_model/patch_embed"]
    if len(stems) != len(inputs) - 1:
      raise ValueError("missing pixel projection")
    for stem, (name, shape, dtype) in zip(stems, reversed(inputs[1:]), strict=True):
      source = [node.id for node in graph.nodes if node.kind == "input" and node.label == name]
      if (
        stem.op != "aten.conv2d.default"
        or not stem.inputs
        or source != [stem.inputs[0].source_node_id]
        or (stem.inputs[0].shape, stem.inputs[0].dtype) != (shape, dtype)
      ):
        raise ValueError(f"incorrect pixel source for {name}")

  def _parameter_activity(self, graph: GraphIR, paths: _Paths) -> dict:
    # Neither pin ties the head to the embedding. Reusing a module for two
    # views is distinct from assigning two named parameters the same storage.
    params = dict(self.named_parameters(remove_duplicate=False))
    if len({p.untyped_storage() for p in params.values()}) != len(params):
      raise ValueError("unexpected shared parent parameter storage")
    expected = Counter()
    for name in params:
      visual = name.startswith("vision.")
      if visual and (
        graph.trace.cache_len or name == "vision.vision_model.embeddings.patch_embedding.weight"
      ):
        continue
      reused = visual and self.vision.grid != (1, 1) and name != "vision.view_seperator"
      expected[name] = 2 if reused else 1
    names = [w.fqn for w in graph.weights if w.kind == "param"]
    if (
      len(paths.weights) != len(graph.weights)
      or len(names) != len(expected)
      or set(names) != expected.keys()
    ):
      raise ValueError("invalid parent parameter inventory")
    used = Counter()
    for node in graph.nodes:
      for t in node.inputs:
        if t.role != "weight":
          continue
        w = paths.weights.get(t.weight_id) if t.weight_id is not None else None
        p = params.get(t.name)
        if (
          node.id not in paths.logits_path
          or w is None
          or w.kind != "param"
          or w.fqn != t.name
          or w.tied_aliases
          or p is None
          or w.numel != p.numel()
          or w.bytes != p.nbytes
          or not t.shape == w.shape == list(p.shape)
          or not t.dtype == w.dtype == str(p.dtype).removeprefix("torch.")
          or t.source_node_id is not None
          or t.source_output_index is not None
        ):
          raise ValueError(f"invalid parent parameter reference {t.name}")
        used[t.name] += 1
    if used != expected:
      raise ValueError("incorrect parent parameter reuse")
    groups = Counter()
    for name in used:
      groups[_stored_name(name)[0]] += params[name].numel()
    # The same k experts may serve every position, or every bank may be visited.
    depth = _DECLARED["num_hidden_layers"] - _DECLARED["first_k_dense_replace"]
    experts, k = _DECLARED["n_routed_experts"], _DECLARED["num_experts_per_tok"]
    bank_elements = sum(params[name].numel() for name in used if ".mlp.experts." in name)
    per_rank = bank_elements // experts
    selections = graph.trace.seq_len * k
    return {
      "referenced_by_component": dict(groups),
      "unreferenced": sum(p.numel() for name, p in params.items() if name not in used),
      "routed_bank_elements": bank_elements,
      "expert_selections": depth * selections,
      "distinct_routed_elements_range": [k * per_rank, min(selections, experts) * per_rank],
      "observed_expert_ids": None,
    }

  def check_boundary(self, graph: GraphIR, *, previous: GraphIR | None = None) -> dict:
    """Validate a parent call and optional handoff, then report its parameter references."""
    # The OCR fallback has the same head and cache geometry as Unlimited SVG.
    if (
      graph.model.architectures[:1] != [self.task_class]
      or graph.model.resolved_class != "ParentReplay"
      or graph.model.model_id != self.metadata.model_id
    ):
      raise ValueError("primary task does not match the local replay")
    offset, length = graph.trace.cache_len, graph.trace.seq_len
    if previous is not None:
      if not offset or previous.trace.cache_len + previous.trace.seq_len != offset:
        raise ValueError("nonconsecutive parent cache continuation")
      self.check_boundary(previous)
    if not offset:
      self._check_image(graph)
    depth = self.config.num_hidden_layers
    if (
      graph.model != self.metadata
      or graph.model.component != "model"
      or graph.trace.granularity != "aten"
      or graph.trace.export_strategy == "draft_export"
      or graph.trace.mode != ("decode" if offset else "prefill")
      or graph.trace.batch_size != 1
      or graph.trace.fold_layers
      or graph.layer_folding
      != LayerFoldingInfo(folded=False, original_num_layers=depth, traced_num_layers=depth)
      or offset < 0
      or offset + length > self.config.max_position_embeddings
      or length != (1 if offset else len(self.prompt_ids))
    ):
      raise ValueError("invalid parent identity or trace")
    # Both modes describe the entire parent, including the vision path skipped in decode.
    stats = graph.summary
    count = sum(p.numel() for p in self.parameters())
    size = sum(p.nbytes for p in self.parameters())
    if (
      stats.full_param_count != count
      or stats.traced_param_count != count
      or stats.full_param_bytes != size
      or stats.traced_param_bytes != size
      or stats.param_breakdown is not None
      or stats.active_param_count_incl_embedding is not None
      or stats.active_param_count_excl_embedding is not None
    ):
      raise ValueError("invalid parent parameter scope")
    cache = stats.kv_cache
    # Each original layer appends ten BF16 heads of width 128 for both K and V.
    rate = 2 * 10 * 128
    if offset:
      if (
        cache is None
        or cache.cache_kind != "standard_kv"
        or cache.fixed_state_bytes != 0
        or cache.per_layer_elems_per_token != [rate] * depth
        or cache.total_elems_per_token != depth * rate
        or cache.total_bytes_per_token != 2 * depth * rate
      ):
        raise ValueError("invalid parent cache summary")
    elif cache is not None:
      raise ValueError("unexpected prefill cache summary")
    if len(graph.outputs) != 1 + 2 * depth or len(graph.inputs) != (
      1 + 2 * depth if offset else 2 + int(self.vision.grid != (1, 1))
    ):
      raise ValueError("invalid parent cache count")
    paths = _Paths(graph)
    ids = graph.inputs[0]
    logits = graph.outputs[0]
    try:
      head = paths.by_weight["lm_head.weight"]
      text = paths.by_weight["model.embed_tokens.weight"]
      result = paths.slot("output", "logits")
      tokens = paths.slot("input", "input_ids")
      if (
        ids.name != "input_ids"
        or ids.shape != [1, length]
        or ids.dtype != "int64"
        or tokens.outputs != [ids]
        or logits.name != "logits"
        or logits.shape != [1, length, self.config.vocab_size]
        or logits.dtype != "float32"
        or result.outputs != [logits]
        or len(result.inputs) != 1
        or head.id not in paths.ancestors(result, {head.id})
      ):
        raise ValueError("invalid parent input or logits")
      if (
        text.op != "aten.embedding.default"
        or text.attrs
        or len(text.inputs) != 2
        or paths.source(text, 1) is not tokens
        or [(t.shape, t.dtype) for t in text.outputs]
        != [([1, length, self.config.hidden_size], "bfloat16")]
      ):
        raise ValueError("invalid parent token embedding")
      inserts = [n for n in graph.nodes if n.op == "aten.masked_scatter.default"]
      if len(inserts) != int(not offset):
        raise ValueError("unexpected image insertion count")
      entry = text if offset else inserts[0]
      if not offset and paths.source(entry) is not text:
        raise ValueError("incorrect token embedding at image insertion")
      stop = {entry.id, text.id}
      if paths.ancestors(head, stop) & stop != {entry.id}:
        raise ValueError("image insertion bypassed by decoder")
      for i in range(depth):
        prefix = f"model.layers.{i}.self_attn."
        projections = {paths.by_weight[prefix + role + "_proj.weight"].id for role in "qkv"}
        for j, role in enumerate(("key", "value")):
          index = 1 + 2 * i + j
          output = graph.outputs[index]
          name = f"present_{role}_{i}"
          slot = paths.slot("output", name)
          if (
            output.name != name
            or slot.outputs != [output]
            or len(slot.inputs) != 1
            or slot.inputs[0].shape != output.shape
            or slot.inputs[0].dtype != output.dtype
            or output.dtype != "bfloat16"
            or output.shape != [1, 10, offset + length, 128]
            or paths.ancestors(slot, projections) & projections
            != {paths.by_weight[prefix + role[0] + "_proj.weight"].id}
          ):
            raise ValueError(f"incorrect cache output {name}")
          if offset:
            past = graph.inputs[index]
            label = f"past_{role}_{i}"
            history = paths.source(paths.source(slot))
            placeholder = paths.slot("input", label)
            if (
              past.name != label
              or placeholder.outputs != [past]
              or past.shape != [1, 10, offset, 128]
              or past.dtype != "bfloat16"
              or history.op != "aten.cat.default"
              or history.attrs != {"arg_1": "-2"}
              or paths.source(history, 1) is not placeholder
            ):
              raise ValueError(f"incorrect cache input {label}")
        _check_attention(paths, i, length, offset)
      _check_decoder(paths, entry, self.config)
    except (KeyError, IndexError) as exc:
      raise ValueError("missing parent attention projection or cache path") from exc
    return self._parameter_activity(graph, paths)

  def trace(self, cache_len: int = 0) -> GraphIR:
    if type(cache_len) is not int or not 0 <= cache_len < self.config.max_position_embeddings:
      raise ValueError("invalid cache length")
    n = 1 if cache_len else len(self.prompt_ids)
    inputs = [torch.empty(1, n, dtype=torch.long, device="meta")]
    names = ["input_ids"]
    if cache_len:
      for i in range(len(self.model.layers)):
        for kv in ("key", "value"):
          inputs.append(torch.empty(1, 10, cache_len, 128, device="meta", dtype=torch.bfloat16))
          names.append(f"past_{kv}_{i}")
    else:
      inputs.append(torch.empty(1, 3, self.side, self.side, device="meta", dtype=torch.bfloat16))
      names.append("global_image")
      if self.vision.grid != (1, 1):
        inputs.append(
          torch.empty(math.prod(self.vision.grid), 3, 640, 640, device="meta", dtype=torch.bfloat16)
        )
        names.append("tiles")
    graph = self._capture(tuple(inputs), names, cache_len)
    # The full inventory includes a bypassed convolution and a conditional vision path.
    graph.summary.param_breakdown = None
    graph.summary.active_param_count_incl_embedding = None
    graph.summary.active_param_count_excl_embedding = None
    if not cache_len:
      self.check_prompt(graph)
    else:
      self.check_boundary(graph)
    return graph
