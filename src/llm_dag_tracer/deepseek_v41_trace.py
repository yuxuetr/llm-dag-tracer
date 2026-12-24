"""Pinned offline V4.1-Flash component traces, separate from the Transformers cohort."""

import hashlib
import json
from collections import Counter

import torch
from torch import nn

from llm_dag_tracer.deepseek_v41 import compare_configs
from llm_dag_tracer.deepseek_v41_attention import replay_attention
from llm_dag_tracer.deepseek_v41_backbone import backbone_inventory, engram_history, route_experts
from llm_dag_tracer.deepseek_v41_dspark import DSpark, draft_inputs
from llm_dag_tracer.deepseek_v41_vision import VisionPrefill
from llm_dag_tracer.schema import (
  GraphIR,
  LayerFoldingInfo,
  LayerGroupMapping,
  ModelMetadata,
  ParamBreakdown,
  TraceMode,
)
from llm_dag_tracer.tracer import trace_nn_module

_IMAGE_HW = (574, 560)


class RoutingHistory(nn.Module):
  """A single post-projection gate and pre-hash Engram history with the same image mask."""

  def __init__(self):
    super().__init__()
    self.text = nn.Parameter(torch.empty(384, device="meta", dtype=torch.float32))
    self.visual = nn.Parameter(torch.empty_like(self.text))

  def forward(self, scores: torch.Tensor, ids: torch.Tensor, types: torch.Tensor):
    queries = scores.size(1)
    mask = types >= 0
    weights, chosen = route_experts(scores, self.text, self.visual, mask[:, -queries:])
    return weights, chosen, engram_history(ids, mask, pad_id=2)[:, -queries:]


class DraftReplay(nn.Module):
  """Explicit forward_spec from backbone boundaries, including optional input windows."""

  def __init__(self, draft: DSpark, offset: int):
    super().__init__()
    self.draft = draft
    self.offset = offset

  def forward(self, seed: torch.Tensor, states: torch.Tensor, windows: torch.Tensor | None = None):
    return self.draft(seed, draft_inputs(states), windows, start_pos=self.offset)


def _parity(folded: GraphIR, full: GraphIR) -> dict:
  def expanded(graph: GraphIR) -> Counter:
    counts = Counter()
    for node in graph.nodes:
      if node.kind == "op":
        counts[node.op] += node.repeat_count or 1
    return counts

  counts = expanded(folded)
  if counts != expanded(full):
    raise ValueError("vision folded operator frequencies disagree with full depth")
  if [(o.shape, o.dtype) for o in folded.outputs] != [(o.shape, o.dtype) for o in full.outputs]:
    raise ValueError("vision folded output disagrees with full depth")
  result = {"depth": full.layer_folding.traced_num_layers, "operators": sum(counts.values())}
  for key in ("full_param_count", "full_param_bytes", "full_flops", "full_activation_bytes"):
    result[key] = getattr(full.summary, key)
    if getattr(folded.summary, key) != result[key]:
      raise ValueError(f"vision folded {key} disagrees with full depth")
  return result


def trace_release(
  config: bytes | None,
  inference: bytes | None,
  *,
  config_revision: str,
  inference_revision: str,
  static_only: bool = False,
) -> tuple[dict, dict[str, list[GraphIR]]]:
  """Replay one fixed, local scenario. Never infer the revision or fetch missing inputs."""
  pair = compare_configs(
    config, inference, config_revision=config_revision, inference_revision=inference_revision
  )
  report = {
    "config": pair,
    "scope": "config_only",
    "parent_verified": False,
    "unsupported_kernels": [
      "act_quant",
      "fp4_act_quant",
      "fp4_gemm",
      "fp8_gemm",
      "sparse_attn",
      "hc_split_sinkhorn",
    ],
  }
  if pair["status"] != "match" or config is None or inference is None:
    return report, {}
  root, args = json.loads(config), json.loads(inference)
  draft = DSpark(args)
  report.update(
    scope="static_only", backbone=backbone_inventory(args), draft_extra=draft.extra_parameters()
  )
  if static_only:
    return report, {}
  height, width = _IMAGE_HW
  ids, sizes = [8, args["image_token_id"], 9], [(width, height)]
  tower = VisionPrefill(args, ids, sizes, folded=True)
  prefix = len(tower.plan["ids"])
  report.update(
    prompt=tower.plan, attention=replay_attention(args, prefix_length=prefix, capacity=prefix + 1)
  )
  normalized = json.dumps(root, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
  digest = hashlib.sha256(normalized).hexdigest()
  sources = {
    "config_sha256": "declared",
    "raw_config_sha256": pair["sources"]["config.json"]["sha256"],
  }

  def capture(
    module: nn.Module,
    component: str,
    mode: TraceMode,
    inputs: tuple[torch.Tensor, ...],
    names: list[str],
    outputs: list[str],
    *,
    folding: LayerFoldingInfo | None = None,
    breakdown: ParamBreakdown | None = None,
  ) -> GraphIR:
    meta = ModelMetadata(
      model_id=pair["repo"],
      model_type=root["model_type"],
      architectures=root["architectures"],
      component=component,
      resolved_class=type(module).__name__,
      dtype="float32" if component == "routing_history" else "bfloat16",
      source_revision=config_revision,
      config_sha256=digest,
      config_sources=sources,
    )
    if component == "vision":
      section = root["vision_config"]
      meta.model_type = section["model_type"]
      for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "rope_theta",
      ):
        setattr(meta, key, section[key])
        meta.config_sources[key] = f"declared:vision_config.{key}"
      meta.head_dim = section["hidden_size"] // section["num_attention_heads"]
      meta.config_sources["head_dim"] = "derived"
    if component == "dspark":
      for key, source in {
        "hidden_size": "hidden_size",
        "num_hidden_layers": "num_nextn_predict_layers",
        "num_attention_heads": "num_attention_heads",
        "head_dim": "head_dim",
        "vocab_size": "vocab_size",
        "num_experts": "dspark_n_routed_experts",
        "num_experts_per_tok": "dspark_num_experts_per_tok",
      }.items():
        setattr(meta, key, root["text_config"][source])
        meta.config_sources[key] = f"declared:text_config.{source}"
      meta.config_sources["tie_word_embeddings"] = "distinct_parameters"
    graph = trace_nn_module(
      module,
      inputs,
      model_id=pair["repo"],
      metadata=meta,
      mode=mode,
      input_names=names,
      output_names=outputs,
      granularity="aten",
      folding=folding,
      param_breakdown=breakdown,
      seq_len=prefix if mode == "prefill" else 1,
      cache_len=0 if mode == "prefill" else prefix,
    )
    if graph.trace.export_strategy == "draft_export":
      raise ValueError(f"{component}/{mode} requires a non-draft export")
    # Generic name heuristics cannot classify the stacked draft banks or
    # infer per-token activity on conditional paths. Preserve the unique count.
    if component == "dspark":
      graph.summary.param_breakdown = None
    if component != "vision":
      graph.summary.active_param_count_incl_embedding = None
      graph.summary.active_param_count_excl_embedding = None
    return graph

  def tensor(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.empty(shape, device="meta", dtype=dtype)

  def vision_graph(path: VisionPrefill) -> GraphIR:
    depth = args["vision_n_layers"]
    count = len(path.blocks)
    mapping = LayerGroupMapping(
      traced_layer_idx=0,
      archetype="blocks|full_attention",
      original_layer_indices=list(range(depth)),
      repeat_count=depth,
    )
    folding = LayerFoldingInfo(
      folded=count != depth,
      original_num_layers=depth,
      traced_num_layers=count,
      mappings=[mapping] if count != depth else [],
    )
    d, m = args["vision_dim"], args["vision_inter_dim"]
    breakdown = ParamBreakdown(
      embedding=(3 * path.patch**2 + 1) * d + 3 * path.dim,
      attention_or_ssm=depth * 4 * d * (d + 1),
      norm=(2 * depth + 1) * d,
      dense_ffn=depth * 3 * d * m,
      other=sum(p.numel() for p in path.aligner.parameters()),
    )
    return capture(
      path,
      "vision",
      "prefill",
      (tensor(1, prefix, path.dim), tensor(3, *_IMAGE_HW)),
      ["embeddings", "pixels"],
      ["merged"],
      folding=folding,
      breakdown=breakdown,
    )

  vision = vision_graph(tower)
  full = vision_graph(VisionPrefill(args, ids, sizes))
  report["vision_parity"] = _parity(vision, full)
  groups = {"vision": [vision], "dspark": [], "routing_history": []}
  history = RoutingHistory()
  modes: tuple[TraceMode, ...] = ("prefill", "decode")
  for mode in modes:
    n, offset, past = (prefix, 0, 0) if mode == "prefill" else (1, prefix, 3)
    ids_shape = (1, n + past)
    groups["routing_history"].append(
      capture(
        history,
        "routing_history",
        mode,
        (
          tensor(1, n, 384, dtype=torch.float32),
          tensor(*ids_shape, dtype=torch.long),
          tensor(*ids_shape, dtype=torch.long),
        ),
        ["scores", "compressed_ids", "token_types"],
        ["weights", "experts", "history"],
        breakdown=ParamBreakdown(router=768),
      )
    )
    inputs = (tensor(1, dtype=torch.long), tensor(41, 1, n, 4, 5120))
    names, outputs = ["seed", "boundaries"], ["updated_windows"]
    if offset:
      inputs += (tensor(3, 1, 128, 512),)
      names.append("windows")
      outputs.extend(["draft_ids", "logits", "confidence"])
    folding = LayerFoldingInfo(folded=False, original_num_layers=3, traced_num_layers=3)
    groups["dspark"].append(
      capture(DraftReplay(draft, offset), "dspark", mode, inputs, names, outputs, folding=folding)
    )
  report["scope"] = "local_components"
  return report, groups


def check_component(root: dict, item: dict, prefix: int) -> list[dict]:
  """Additional checks for a native-validated component against its bound root config."""
  name = item["id"]
  classes = {
    "vision": "VisionPrefill",
    "dspark": "DraftReplay",
    "routing_history": "RoutingHistory",
  }
  issues = []

  def check(key: str, expected: object, observed: object):
    if expected != observed:
      issues.append({"field": f"{name}/{key}", "expected": expected, "observed": observed})

  check("resolved_class", classes[name], item.get("resolved_class"))
  text = root["text_config"]
  inputs: dict[str, dict[str, list[int]]] = {}
  expected_shapes: dict[str, dict[str, list[int]]] = {}
  if name == "vision":
    inputs["prefill"] = {"embeddings": [1, prefix, text["hidden_size"]], "pixels": [3, *_IMAGE_HW]}
    expected_shapes["prefill"] = {"merged": [1, prefix, text["hidden_size"]]}
  elif name == "dspark":
    depth = text["num_nextn_predict_layers"]
    for field, key in (
      ("num_hidden_layers", "num_nextn_predict_layers"),
      ("num_experts", "dspark_n_routed_experts"),
      ("num_experts_per_tok", "dspark_num_experts_per_tok"),
      ("hidden_size", "hidden_size"),
      ("num_attention_heads", "num_attention_heads"),
      ("head_dim", "head_dim"),
      ("vocab_size", "vocab_size"),
    ):
      check("architecture/" + field, text[key], item["architecture"].get(field))
    block = text["dspark_block_size"]
    for mode, length in (("prefill", prefix), ("decode", prefix + 1)):
      inputs[mode] = {
        "seed": [1],
        "boundaries": [
          text["num_hidden_layers"] + 1,
          1,
          prefix if mode == "prefill" else 1,
          text["hc_mult"],
          text["hidden_size"],
        ],
      }
      expected_shapes[mode] = {
        "updated_windows": [depth, 1, min(text["sliding_window"], length), text["head_dim"]]
      }
    inputs["decode"]["windows"] = expected_shapes["prefill"]["updated_windows"]
    expected_shapes["decode"].update(
      draft_ids=[1, block + 1], logits=[1, block, text["vocab_size"]], confidence=[1, block]
    )
  else:
    for mode, n in (("prefill", prefix), ("decode", 1)):
      history = [1, n if mode == "prefill" else text["engram_max_ngram_size"]]
      inputs[mode] = {
        "scores": [1, n, text["n_routed_experts"]],
        "compressed_ids": history,
        "token_types": history,
      }
      selected = [1, n, text["num_experts_per_tok"]]
      expected_shapes[mode] = {
        "weights": selected,
        "experts": selected,
        "history": [1, n, text["engram_max_ngram_size"]],
      }
  traces = {t["mode"]: t for t in item["traces"]}

  def dtype(slot: str) -> str:
    if slot in ("scores", "weights", "logits", "confidence"):
      return "float32"
    if slot in ("seed", "draft_ids", "compressed_ids", "token_types", "experts", "history"):
      return "int64"
    return "bfloat16"

  for mode in sorted(expected_shapes.keys() | traces.keys()):
    for side, shapes in (("inputs", inputs), ("outputs", expected_shapes)):
      expected = [(k, v, dtype(k)) for k, v in shapes[mode].items()] if mode in shapes else None
      observed = (
        [(x["name"], x["shape"], x["dtype"]) for x in traces[mode][side]]
        if mode in traces
        else None
      )
      check(f"{mode}/{side}", expected, observed)
  return issues
