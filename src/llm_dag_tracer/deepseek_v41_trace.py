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
from llm_dag_tracer.semantics import _Paths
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
  _check_boundaries(root["text_config"], report, groups)
  report["scope"] = "local_components"
  return report, groups


def _markov_reads(path: _Paths, steps: int) -> bool:
  """Each decision supplies the next bias and the corresponding confidence feature."""

  def output(label):
    return path.source(path.slot("output", label))

  def stack(node, size):
    if node.op != "aten.stack.default" or node.attrs != {"arg_1": "1"} or len(node.inputs) != size:
      raise ValueError("wrong draft sequence")
    return [path.source(node, i) for i in range(size)]

  def operand(node, name, op="linear.default", port=1):
    if node.op != "aten." + op or len(node.inputs) != 2:
      raise ValueError(name)
    arg = node.inputs[port]
    weight = path.weights[arg.weight_id]
    if (
      "draft." + name + ".weight" not in (weight.fqn, *weight.tied_aliases)
      or arg.role != "weight"
      or arg.source_node_id is not None
      or arg.shape != weight.shape
      or arg.dtype != weight.dtype
    ):
      raise ValueError(name)
    return path.source(node, 1 - port)

  def projected(node, name):
    return path.unary(operand(node, name), "to.dtype", "float32")

  ids = stack(output("draft_ids"), steps + 1)
  scores = stack(output("logits"), steps)
  confidence = path.unary(output("confidence"), "squeeze.dim", -1)
  joined = projected(confidence, "confidence")
  if joined.op != "aten.cat.default" or joined.attrs != {"arg_1": "-1"} or len(joined.inputs) != 2:
    return False
  features = stack(path.source(joined, 1), steps)
  slices = path.source(scores[0])
  head = path.unary(slices, "unbind.int", 1)
  norm = projected(head, "head")
  if (
    ids[0] is not path.slot("input", "seed")
    or len(slices.outputs) != steps
    or operand(norm, "norm", "rms_norm.default") is not path.source(joined)
  ):
    return False
  for i, score in enumerate(scores):
    if (
      not path.unit_add(score)
      or path.source(score) is not slices
      or score.inputs[0].source_output_index != i
      or projected(path.source(score, 1), "markov_head") is not features[i]
      or operand(features[i], "markov_embed", "embedding.default", 0) is not ids[i]
      or path.unary(ids[i + 1], "argmax.default", -1) is not score
    ):
      return False
  return True


def _draft_reads(text: dict, graph: GraphIR) -> bool:
  """The three pre-block reads have identical shapes. Preserve their order."""
  path = _Paths(graph)
  projection = path.by_weight["draft.main_proj.weight"]
  joined = path.source(projection)
  taps = text["dspark_target_layer_ids"]
  states = path.slot("input", "boundaries")
  if (
    projection.op != "aten.linear.default"
    or joined.op != "aten.cat.default"
    or joined.attrs != {"arg_1": "-1"}
    or len(joined.inputs) != len(taps)
    or states.outputs[0].shape[0] != text["num_hidden_layers"] + 1
  ):
    return False
  for i, tap in enumerate(taps):
    selected = path.unary(path.source(joined, i), "mean.dim", [2])
    if path.unary(selected, "select.int", 0, tap) is not states:
      return False
  window = path.slot("output", "updated_windows")
  return projection.id in path.ancestors(window, set()) and (
    graph.trace.mode == "prefill"
    or (projection.id in path.logits_path and _markov_reads(path, text["dspark_block_size"]))
  )


def _history_reads(text: dict, graph: GraphIR, length: int) -> bool:
  """The image barrier and the routing correction must use the same token types."""
  path = _Paths(graph)
  width, pad = text["engram_max_ngram_size"], text["engram_pad_token_id"]
  tail = (1, -length, torch.iinfo(torch.long).max)
  masked = path.unary(path.source(path.slot("output", "history")), "slice.Tensor", *tail)
  if masked.op != "aten.masked_fill.Scalar" or masked.attrs != {"arg_2": str(pad)}:
    return False
  ids, barrier = path.parents(masked)
  summed = path.unary(barrier, "gt.Scalar", 0)
  images = path.unary(summed, "cumsum.default", -1)

  def padded(node):
    window = path.unary(node, "flip.default", [-1])
    return path.unary(window, "unfold.default", 1, width, 1)

  left = [width - 1, 0]
  if path.unary(padded(ids), "pad.default", left, "'constant'", float(pad)) is not path.slot(
    "input", "compressed_ids"
  ):
    return False
  mask = path.unary(padded(images), "pad.default", left)
  output = path.slot("output", "experts")
  chosen = path.source(output)
  corrected = path.unary(chosen, "topk.default", text["num_experts_per_tok"])
  where = path.source(corrected, 1)
  current = path.unary(path.source(where), "unsqueeze.default", -1)
  weights = {w.fqn: w.id for w in graph.weights}
  return (
    path.unary(mask, "ge.Scalar", 0) is path.slot("input", "token_types")
    and output.inputs[0].source_output_index == 1
    and path.unit_add(corrected)
    and where.op == "aten.where.self"
    and [t.weight_id for t in where.inputs[1:]] == [weights["visual"], weights["text"]]
    and path.by_weight["visual"] is path.by_weight["text"] is where
    and path.unary(current, "slice.Tensor", *tail) is mask
  )


def _check_boundaries(text: dict, report: dict, groups: dict[str, list[GraphIR]]) -> None:
  """Cross-check local exports and flat-argument replay against the bound root."""
  depth = text["num_hidden_layers"]
  tables = dict(zip(text["engram_layer_ids"], text["engram_num_embeddings"], strict=True))
  d, streams = text["hidden_size"], text["hc_mult"]
  columns = (text["engram_max_ngram_size"] - 1) * text["engram_n_heads"]
  width = text["engram_head_dim"]
  projection = (streams + 1) * d * columns * width + 2 * streams * d
  for i, row in zip(range(depth), report["backbone"]["layers"], strict=True):
    if (
      row.get("layer") != i
      or row.get("table") != tables.get(i, 0) * width
      or row.get("engram_projection_and_norms") != (projection if i in tables else 0)
    ):
      raise ValueError(f"Engram inventory mismatch at layer {i}")

  prefix = len(report["prompt"]["ids"])
  for index, mode in enumerate(("prefill", "decode")):
    start, length = (0, prefix) if not index else (prefix, 1)
    end = start + length
    layers = report["attention"][mode]["layers"]
    if len(layers) != depth:
      raise ValueError(f"attention/{mode} requires {depth} layers")
    kv = key = None
    for i, row in enumerate(layers):
      if i in text["kv_source_layer_ids"]:
        kv = i
      if i in text["index_source_layer_ids"]:
        key = i
      candidate = text["candidate_source_layer_id"]
      ratio = text["compress_ratios"][i]
      total = end // ratio if ratio else 0
      expected = {
        "layer": i,
        "kv_source": kv,
        "index_source": key,
        "candidate_source": candidate if key == i and i >= candidate else None,
        "global_rows": total,
        "written_rows": total - start // ratio if kv == i else 0,
        "pending": end % ratio if kv == i else 0,
        "window_slot": (end - 1) % text["sliding_window"],
      }
      for field, value in expected.items():
        if field not in row or type(row[field]) is not type(value) or row[field] != value:
          raise ValueError(f"attention/{mode} layer {i} has inconsistent {field}")

    for name in ("dspark", "routing_history"):
      try:
        graph = groups[name][index]
        t = graph.trace
        if (graph.model.component, t.mode, t.seq_len, t.cache_len) != (name, mode, length, start):
          raise ValueError("wrong sequence position")
        valid = (
          _draft_reads(text, graph) if name == "dspark" else _history_reads(text, graph, length)
        )
        if not valid:
          raise ValueError("inconsistent inputs")
      except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"{name}/{mode} backbone boundary mismatch: {exc}") from exc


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
