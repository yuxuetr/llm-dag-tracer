"""Audit the original public captures without changing the strict cohort."""

import argparse
import hashlib
import json
import lzma
import math
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from evidence_mutations import unavailable_pins
from generative_cohort import check_inventory, load_pins
from operator_gaps import replay
from test_sharded_headers import (
  DEEPSEEK_FP8,
  DEEPSEEK_MLA,
  HEADERS,
  PAIRED,
  SMOL,
  full_inventory,
  paired_header,
  unpack_pair,
)

from llm_dag_tracer import GraphIR, deepseek_fp8, verify
from llm_dag_tracer.repo_probe import (
  _indexed_members,
  _load_local_safetensors,
  audit_safetensors_against_ir,
  probe_repository,
  read_indexed_safetensors,
)
from llm_dag_tracer.schema import read_json_unique


def batch_reports(directory: Path, expansion: bool) -> dict[Path, dict]:
  excluded = unavailable_pins(expansion)
  expected = {
    directory / (pin["repo"].replace("/", "--") + ".json"): pin
    for pin in load_pins(expansion=expansion)
    if pin["repo"] not in excluded
  }
  actual = set(directory.glob("*.json"))
  if actual != expected.keys() or len(expected) != (54 if expansion else 15):
    raise ValueError(
      f"wrong report set in {directory}: missing {sorted(expected.keys() - actual)}, "
      f"extra {sorted(actual - expected.keys())}"
    )
  return expected


def check_capture(pin: dict, doc: dict) -> dict[str, str]:
  repo = pin["repo"]
  identity = doc["identity"]
  if (
    identity.get("model_id") != repo
    or identity.get("source", repo) != repo
    or identity.get("source_revision") != pin["revision"]
    or identity.get("raw_config_sha256") != pin["sha256"]
    or identity.get("config_origin") != "declared"
  ):
    raise ValueError(f"wrong capture identity for {repo}")
  (item,) = doc["components"]
  if (
    item["id"] != "text"
    or item["model_type"] != pin["family"]
    or item["resolved_class"] != pin["architecture"]
  ):
    raise ValueError(f"wrong component or task for {repo}")
  traces = item["traces"]
  profiles = [(t["mode"], t["batch_size"], t["seq_len"], t["cache_len"]) for t in traces]
  if sorted(profiles) != [("decode", 1, 1, 13), ("prefill", 1, 8, 0)]:
    raise ValueError(f"wrong trace profiles for {repo}")
  return {t["mode"]: t["weights"]["status"] for t in traces}


def validated(binary: Path, path: Path) -> dict:
  raw = path.read_bytes()
  subprocess.run(
    [binary, "evidence", "validate", "-"], input=raw, check=True, stdout=subprocess.DEVNULL
  )
  return read_json_unique(raw)


def compare_replay(captured: dict, archived: dict) -> None:
  """The local replay may add storage observations, never change the executed model."""
  if archived["identity"].get("source_revision") is not None:
    raise ValueError("expected an archived replay")
  for key in ("model_id", "raw_config_sha256", "config_sha256"):
    if archived["identity"].get(key) != captured["identity"][key]:
      raise ValueError(f"different {key} in archived replay")
  if captured["provenance"] != archived["provenance"]:
    raise ValueError("different framework or tracer versions")

  def execution(doc: dict) -> dict:
    (item,) = doc["components"]
    traces = [{k: v for k, v in t.items() if k != "weights"} for t in item["traces"]]
    return dict(item, traces=traces)

  if execution(captured) != execution(archived):
    raise ValueError("different component observations")
  first, second = (t["weights"] for t in archived["components"][0]["traces"])
  if first != second or not first.get("all_shards_parsed") or not first.get("header_sha256"):
    raise ValueError("missing or different archived weight evidence across modes")
  tied = captured["components"][0]["parameters"]["tie_word_embeddings"]
  if first.get("lm_head_tied") is not tied:
    raise ValueError("archived head sharing differs from the full model")


def _check_storage_counts(graph: GraphIR, config: dict, tensors: dict) -> None:
  """Recount complete release matrices independently of the meta module roles."""
  top = config.get("num_experts_per_tok")
  totals = Counter()
  inactive = 0
  fp8 = config["model_type"] in ("deepseek_v3", "deepseek_v32")
  predictor = f"model.layers.{config['num_hidden_layers']}." if fp8 else ""
  for name, tensor in tensors.items():
    if fp8 and (
      name.startswith(predictor)
      or name.endswith((".weight_scale_inv", ".mlp.gate.e_score_correction_bias"))
    ):
      continue
    if config["model_type"] == "qwen3_next" and name.startswith("mtp."):
      continue
    size = math.prod(tensor.shape)
    if name in ("lm_head.weight", "lm_head.bias"):
      if name == "lm_head.weight" and config["tie_word_embeddings"]:
        continue
      role = "output_head"
    elif name in {
      "model.embed_tokens.weight",
      "backbone.embeddings.weight",
      "transformer.word_embeddings.weight",
    }:
      role = "embedding"
    elif (config["model_type"] == "lfm2_moe" and name.endswith(".feed_forward.expert_bias")) or (
      config["model_type"] == "dots1" and name.endswith(".mlp.gate.e_score_correction_bias")
    ):
      continue
    elif name.endswith(
      (
        ".mlp.gate.weight",
        ".feed_forward.gate.weight",
        ".block_sparse_moe.gate.weight",
        ".block_sparse_moe.router.layer.weight",
      )
    ):
      role = "router"
    elif ".experts." in name or ".block_sparse_moe." in name:
      if (
        type(top) is not int
        or top != graph.model.num_experts_per_tok
        or not 0 < top <= (graph.model.num_experts or 0)
      ):
        raise ValueError("storage top-k disagrees with graph")
      # All expert shapes have already matched. Any k give the same per-token budget.
      if ".experts." not in name:
        n = config["num_local_experts"]
        h, width = config["hidden_size"], config["intermediate_size"]
        shape = {
          "input_linear.weight": [n, 2 * width, h],
          "output_linear.weight": [n, h, width],
        }.get(name.split(".block_sparse_moe.")[1])
        if n != graph.model.num_experts or shape != tensor.shape:
          raise ValueError(f"wrong packed expert axes for {name}")
        inactive += (n - top) * math.prod(tensor.shape[1:])
      elif int(name.split(".experts.")[1].split(".")[0]) >= top:
        inactive += size
      role = "moe_routed"
    elif any(
      path in name
      for path in (".shared_expert.", ".shared_expert_gate.", ".shared_experts.", ".shared_mlp.")
    ):
      role = "moe_shared"
    elif "norm" in name or any(part in name for part in (".ln_attn.", ".ln_mlp.", ".ln_f.")):
      role = "norm"
    elif config["model_type"] == "zamba" and name.endswith(".linear.weight"):
      role = "other"
    elif (
      ".feed_forward." in name
      or ".mlp." in name
      or name.endswith((".mixer.up_proj.weight", ".mixer.down_proj.weight"))
    ):
      role = "dense_ffn"
    elif any(
      path in name
      for path in (
        ".self_attn.",
        ".self_attention.",
        ".linear_attn.",
        ".mamba.",
        ".mixer.",
        ".conv.",
      )
    ):
      role = "attention_or_ssm"
    else:
      raise ValueError(f"unknown storage role for {name}")
    totals[role] += size
  summary = graph.summary
  if summary.param_breakdown is None or summary.full_param_count != totals.total():
    raise ValueError("incomplete storage parameter breakdown")
  for key, count in summary.param_breakdown.model_dump().items():
    if totals[key] != count:
      raise ValueError(f"storage {key} expected {totals[key]}, observed {count}")
  active = totals.total() - inactive
  if summary.active_param_count_incl_embedding != active:
    raise ValueError("storage disagrees with active_param_count_incl_embedding")
  if summary.active_param_count_excl_embedding != active - totals["embedding"]:
    raise ValueError("storage disagrees with active_param_count_excl_embedding")


def storage_delta(config: dict, archive, inventory: dict) -> dict:
  """Explain the four pinned storage discrepancies without changing their verdicts."""
  elements, spans, counts = Counter(), Counter(), Counter()
  if archive.tensors.keys() != archive.weight_map.keys():
    raise ValueError("incomplete storage ownership")
  for name, tensor in archive.tensors.items():
    if tensor.shard != archive.weight_map[name]:
      raise ValueError(f"wrong shard for {name}")
    count = math.prod(tensor.shape)
    width = {"float8_e4m3fn": 1, "bfloat16": 2, "float32": 4}.get(tensor.dtype)
    if not width or tensor.nbytes != count * width:
      raise ValueError(f"wrong byte count for {name}")
    counts[tensor.dtype] += 1
    elements[tensor.dtype] += count
    spans[tensor.dtype] += tensor.nbytes
  rows = [
    {
      "dtype": dtype,
      "tensor_count": counts[dtype],
      "param_count": elements[dtype],
      "bytes": spans[dtype],
    }
    for dtype in sorted(counts)
  ]
  if (
    not archive.all_shards_parsed
    or inventory.get("dtype_breakdown") != rows
    or inventory.get("storage_bytes") != spans.total()
  ):
    raise ValueError("inconsistent storage totals by dtype")

  # The three indexes use two bytes per stored element, including the
  # scale and predictor tensors. This is not an observed checkpoint dtype.
  reference_bytes = 2 * elements.total()
  details = {}
  if archive.sharded:
    if (
      inventory.get("status") != "conflict"
      or inventory.get("index_bytes_per_element") != 2
      or inventory.get("index_total_size") != archive.index_total_size
      or archive.index_total_size != reference_bytes
      or set(counts) != {"float8_e4m3fn", "bfloat16", "float32"}
    ):
      raise ValueError("inconsistent FP8 storage reference")
    reference = "index_total_size"
    # Header ownership follows the index. The weight and its scale may be in different shards.
    layout = deepseek_fp8.verify_storage(config, archive.tensors)
    scales = [k for k in archive.tensors if k.endswith(".weight_scale_inv")]
    mtp = layout["mtp"]
    if (
      mtp != inventory.get("mtp")
      or len(scales) != counts["float8_e4m3fn"]
      or inventory.get("quant_aux_tensor_count") != len(scales)
      or inventory.get("quant_aux_bytes") != layout["quant_aux_bytes"] + mtp["quant_aux_bytes"]
      or inventory.get("buffer_bytes") != layout["buffer_bytes"] + mtp["buffer_bytes"]
      or elements.total()
      != inventory["unique_params"]
      + mtp["elements"]
      + (inventory["quant_aux_bytes"] + inventory["buffer_bytes"]) // 4
    ):
      raise ValueError("inconsistent logical and physical FP8 storage")
    details["fp8"] = {
      "declaration": config["quantization_config"],
      "scale_dtype": "float32",
      "decoder_pairs": layout["scales"],
      "predictor_pairs": len(scales) - layout["scales"],
      "cross_shard_pairs": sum(
        archive.weight_map[k] != archive.weight_map[k.removesuffix("_scale_inv")] for k in scales
      ),
    }
  else:
    if (
      inventory.get("status") != "mismatch"
      or inventory.get("unique_params") is not None
      or "index_total_size" in inventory
      or set(counts) != {"float32"}
      or config.get("torch_dtype") != "bfloat16"
      or "dtype" in config
      or inventory.get("declared_dtypes") != {"/torch_dtype": "bfloat16"}
      or inventory.get("trace_dtypes") != {"prefill": "bfloat16", "decode": "bfloat16"}
      or inventory.get("framework_unique") != elements.total()
    ):
      raise ValueError("inconsistent SmolLM storage reference")
    reference = "hypothetical_bfloat16"
  return {
    **details,
    "reference": reference,
    "reference_bytes": reference_bytes,
    "stored_minus_reference_bytes": spans.total() - reference_bytes,
    "by_dtype": {dtype: spans[dtype] - 2 * elements[dtype] for dtype in sorted(counts)},
  }


def reconcile_layout(
  graph: GraphIR, config: dict, archive, coverage: dict, inventory: dict
) -> dict:
  """Recompute the direct audit before accounting for any converted names."""
  # Logical sharing does not determine whether both names have physical storage.
  omitted = 0
  aliases = {w.fqn: w.tied_aliases for w in graph.weights if w.tied_aliases}
  if config["model_type"] == "zamba":
    _, schedule = verify._declared_schedule(config)
    if not schedule or graph.layer_folding.folded or schedule != graph.model.layer_types:
      raise ValueError("wrong Zamba owner schedule")
    owners = [i for i, kind in enumerate(schedule) if kind == "hybrid"]
    if not owners:
      raise ValueError("missing Zamba hybrid owner")
    for suffix in verify._ZAMBA_SHARED:
      names = [f"model.layers.{i}.shared_transf.{suffix}" for i in owners]
      if archive.tensors.keys() & set(names) != {names[0]}:
        raise ValueError(f"wrong Zamba storage owner for {suffix}")
      for name in names:
        if aliases.pop(name, []) != sorted(set(names) - {name}):
          raise ValueError(f"wrong Zamba aliases for {name}")
      omitted += len(names) - 1
  if config["tie_word_embeddings"]:
    table = {
      "mamba": "backbone.embeddings.weight",
      "falcon": "transformer.word_embeddings.weight",
    }.get(config["model_type"], "model.embed_tokens.weight")
    head = "lm_head.weight"
    if aliases != {table: [head], head: [table]} or table not in archive.tensors:
      raise ValueError("expected a reciprocal embedding alias and stored input table")
    omitted += int(head not in archive.tensors)
  elif aliases:
    raise ValueError("unexpected embedding alias")
  direct = audit_safetensors_against_ir(archive, graph.model_copy(deep=True))
  if direct.coverage is None or direct.coverage.model_dump() != coverage:
    raise ValueError("archived direct coverage differs from capture")
  if direct.header_sha256 != inventory["header_sha256"]:
    raise ValueError("different header inventory")
  if inventory.get("status") == "mismatch":
    # A dtype conflict leaves the inventory unverified, but the shapes still
    # constrain the logical roles and the archive still fixes the byte count.
    if (
      coverage["verified"] != coverage["expected"]
      or coverage["verified_params"] != inventory["framework_unique"]
      or coverage["verified"] - omitted != len(archive.tensors)
      or inventory["storage_bytes"] != sum(t.nbytes for t in archive.tensors.values())
      or inventory["issues"] != {name: ["dtype"] for name in archive.tensors}
    ):
      raise ValueError("incomplete geometry for mismatched inventory")
    _check_storage_counts(graph, config, archive.tensors)
    return {}
  converted = {}
  if config["model_type"] in (
    "qwen2_moe",
    "olmoe",
    "qwen3_moe",
    "qwen3_next",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_v32",
    "dots1",
    "lfm2_moe",
    "mixtral",
  ):
    converted = verify.stacked_expert_layout(graph, config, archive.tensors)
  mtp = converted.pop("mtp", {})
  if mtp != inventory.get("mtp", {}):
    raise ValueError("MTP storage disagrees with the full inventory")
  for key in ("buffer_bytes", "quant_aux_bytes"):
    if converted.get(key, 0) + mtp.get(key, 0) != inventory.get(key, 0):
      raise ValueError(f"stored {key} disagrees with the full inventory")
  predictor = (
    "mtp."
    if config["model_type"] == "qwen3_next"
    else f"model.layers.{graph.model.num_hidden_layers}."
  )
  direct_bytes = sum(
    v.nbytes
    for k, v in archive.tensors.items()
    if ".experts." not in k
    and not (mtp and k.startswith(predictor))
    and not k.endswith(".weight_scale_inv")
  )
  if (
    coverage["unverified_layout"] != converted.get("banks", 0)
    or coverage["verified"] + converted.get("banks", 0) != coverage["expected"]
    or coverage["verified"] - omitted + converted.get("matrices", 0) + converted.get("buffers", 0)
    != inventory["matched"] - mtp.get("tensors", 0) - converted.get("scales", 0)
    or coverage["verified_params"] + converted.get("elements", 0) != inventory["unique_params"]
    or direct_bytes + converted.get("storage_bytes", 0) + mtp.get("storage_bytes", 0)
    != inventory["storage_bytes"] - converted.get("quant_aux_bytes", 0)
  ):
    raise ValueError("direct and converted layouts disagree with the full inventory")
  _check_storage_counts(graph, config, archive.tensors)
  return converted


def check_released_mtp(model, names, stored: dict) -> dict:
  """Compare one reconciled predictor with an independent, zero-weight draft."""
  from contextlib import ExitStack
  from copy import deepcopy
  from typing import Any

  import torch
  from transformers.cache_utils import MtpCache
  from transformers.modeling_layers import MtpModel

  model = deepcopy(model).eval()
  cfg = model.config
  qwen = cfg.model_type == "qwen3_next"
  prefix = "mtp." if qwen else f"model.layers.{cfg.num_hidden_layers}."
  selected = MtpModel.get_mtp_weights_regex(model)
  keys = {k for k in names if k.startswith(prefix)}
  if len(keys) != stored["tensors"] or keys != {k for k in names if selected.search(k)}:
    raise ValueError("MTP storage does not match the framework selection")
  overrides = {}
  depth = getattr(cfg, "num_mtp_layers", None)
  if depth is None and cfg.model_type in ("qwen3_next", "deepseek_v32"):
    try:
      cfg.get_mtp_config()
    except ValueError as exc:
      if "num_mtp_layers" not in str(exc):
        raise
    else:
      raise ValueError("expected MTP depth rejection")
    overrides = {"num_mtp_layers": 1, "mtp_layer_types": ["full_attention"]}
    if not qwen:
      overrides.update(mtp_layer_types=["indexed_attention"], mtp_mlp_layer_types=["sparse"])
    for name, value in overrides.items():
      if getattr(cfg, name, None) is not None:
        raise ValueError(f"conflicting MTP config {name}")
      setattr(cfg, name, value)
  if type(getattr(cfg, "num_mtp_layers", None)) is not int or cfg.num_mtp_layers != 1:
    raise ValueError("MTP depth must match one stored layer")

  with torch.no_grad(), torch.device("meta"):
    mtp: Any = MtpModel(model, 1).eval()
    if mtp.shared_head is not model.lm_head or mtp.embed_tokens is not model.get_input_embeddings():
      raise ValueError("MTP head or embeddings are independent")
    layer = mtp.layers[0]
    # Qwen's first linear layer tracks time as a scalar that has no value on meta.
    owner = cfg.layer_types.index("full_attention") if qwen else cfg.num_hidden_layers - 1
    reference = model.model.layers[owner]

    def shapes(module):
      return {key: t.shape for key, t in module.state_dict().items()}

    if shapes(layer.mtp_block) != shapes(reference):
      raise ValueError("MTP block differs from the stored routed layer")
    additional = sum(p.numel() for p in set(mtp.layers.parameters()) - set(model.parameters()))
    copies = 0 if qwen else 2 * cfg.vocab_size * cfg.hidden_size
    if additional + copies != stored["elements"]:
      raise ValueError("MTP parameters disagree with stored tables")
    mtp.layers.to(dtype=cfg.dtype)
    ids = torch.ones(1, 8, dtype=torch.long)
    target = model(input_ids=ids, output_hidden_states=True, use_cache=True)
    next_id = target.logits[:, -1].argmax(-1, keepdim=True)
    cache = MtpCache(config=mtp.config)
    calls = []
    expected = [mtp.embed_tokens, layer.eh_proj, layer.mtp_block, layer.post_norm, model.lm_head]
    with ExitStack() as hooks:
      for module in expected:
        hooks.enter_context(module.register_forward_hook(lambda m, a, out: calls.append(m)))
      draft, scores, _ = mtp(
        input_ids=torch.cat([ids[:, 1:], next_id], dim=1),
        last_hidden_states=target.hidden_states[-1],
        attention_mask=None,
        position_ids=torch.arange(1, ids.size(1) + 1)[None],
        mtp_cache=cache,
      )
    if (
      calls != expected
      or draft.shape != (1, 1)
      or scores.shape != (1, 1, cfg.vocab_size)
      or not scores.is_meta
      or cache.get_seq_length() != ids.size(1)
      or target.cache.get_seq_length(owner) != ids.size(1)
    ):
      raise ValueError("MTP calls, logits or cache")
    return {
      "stored_tensors": len(keys),
      "config_blocker": "num_mtp_layers" if overrides else None,
      "overrides": overrides,
      "additional_parameters": additional,
      "meta_logits": list(scores.shape),
      "draft_cache_length": cache.get_seq_length(),
      "accepted_tokens": None,
    }


def pair_checkpoint(
  doc: dict, archived: dict, graphs: list[GraphIR] | None = None, *, include_index: bool = False
) -> dict:
  import torch
  import transformers

  repo = doc["identity"]["model_id"]
  compare_replay(doc, archived)
  provenance = archived["provenance"]
  if (
    provenance["transformers_version"] != transformers.__version__
    or provenance["torch_version"] != torch.__version__
  ):
    raise ValueError(f"{repo}: different inventory environment")
  with TemporaryDirectory() as tmp:
    raw, path, lock = unpack_pair(Path(tmp), repo)
    header = paired_header(path, lock)
    model, tensors = full_inventory(path, repo)
    check_inventory(model, doc["components"][0], graphs)
    lock["header"]["tensors"] = tensors
    captured = verify.verify_sources(raw, doc, "text", lock)
    result = verify.verify_sources(raw, archived, "text", lock, header)
    for report, origin in ((captured, "captured"), (result, "archived")):
      checked = verify.evaluate(report, strict=True, modes=("prefill", "decode"))
      expected = ["checkpoint"] if origin == "archived" and repo in (SMOL, *DEEPSEEK_FP8) else []
      if report["identity"] != origin or checked["failures"] != expected:
        raise ValueError(f"{repo}: invalid {origin} evidence {checked['failures']}")
    inventory = result["checkpoint"]
    if inventory["header_sha256"] != result["native_header_sha256"]:
      raise ValueError(f"{repo}: unverified archived inventory")
    if repo == SMOL:
      if inventory["status"] != "mismatch" or inventory["issues"] != {
        k: ["dtype"] for k in tensors
      }:
        raise ValueError(f"{repo}: changed storage discrepancy")
    elif repo in DEEPSEEK_FP8:
      if (
        inventory["status"] != "conflict"
        or inventory["issues"]
        or inventory["framework_unique"] != inventory["unique_params"]
        or "mtp" not in inventory
      ):
        raise ValueError(f"{repo}: expected only an index size conflict")
    elif inventory["status"] != "matched_inventory":
      raise ValueError(f"{repo}: incomplete inventory")
    traces = archived["components"][0]["traces"]
    weights = traces[0]["weights"]
    spec = lock["header"]
    indexed = isinstance(header, Path)
    size = (
      read_json_unique(path.read_bytes())["metadata"]["total_size"]
      if indexed
      else spec["file_size"] - path.stat().st_size
    )
    declared_size = size
    if repo in DEEPSEEK_FP8:
      if (
        size != inventory.get("index_total_size")
        or size == inventory["storage_bytes"]
        or inventory.get("index_bytes_per_element") != 2
        or size != 2 * sum(math.prod(shape) for shape, _ in tensors.values())
      ):
        raise ValueError(f"{repo}: changed index size conflict")
      size = inventory["storage_bytes"]
    if (
      not weights.get("dtype_breakdown")
      or weights["num_shards"] != inventory.get("shards", 1)
      or weights["parsed_shards"] != weights["num_shards"]
      or weights["total_bytes"] != size
    ):
      raise ValueError(f"{repo}: inconsistent storage or shard counts")
    report = {
      "identity": result["identity"],
      ("index_sha256" if indexed else "raw_header_sha256"): spec["sha256"],
      "trace_dtype": {t["mode"]: t["dtype"] for t in traces},
      "layout": result["traces"],
      "coverage": weights["coverage"],
      "inventory": inventory,
    }
    if indexed and include_index:
      report["index"] = {"total_size": declared_size, "shards": len(spec["shards"])}
    if "mtp" in inventory:
      report["predictor"] = check_released_mtp(model, tensors, inventory["mtp"])
    if graphs is None and repo not in (SMOL, *DEEPSEEK_FP8):
      return report
    if indexed:
      archive = read_indexed_safetensors(
        path,
        index_sha256=spec["sha256"],
        shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
      )
    else:
      archive = _load_local_safetensors(probe_repository(path.parent))
      if archive is None or archive.sharded:
        raise ValueError(f"{repo}: missing single-file archive")
    cfg = read_json_unique(raw)
    if repo in (SMOL, *DEEPSEEK_FP8):
      report["storage_delta"] = storage_delta(cfg, archive, inventory)
    if graphs is not None:
      if sorted(g.trace.mode for g in graphs) != ["decode", "prefill"]:
        raise ValueError(f"{repo}: expected both graph modes")
      # Some releases omit the standard key. Use the verified object identity.
      cfg.setdefault(
        "tie_word_embeddings", doc["components"][0]["parameters"]["tie_word_embeddings"]
      )
      verify.bind_layer_rows(doc, graphs)
      first_layout, second_layout = (verify.layer_structure(model, g)["parameters"] for g in graphs)
      if first_layout != second_layout or first_layout["unique"] != inventory["framework_unique"]:
        raise ValueError(f"{repo}: inconsistent parameter inventory")
      report["parameters"] = first_layout
      if repo in (*DEEPSEEK_MLA, *DEEPSEEK_FP8):
        for graph in graphs:
          if verify.attention_geometry(model, graph) != "mla":
            raise ValueError("unverified MLA projections")
        depth = cfg["num_hidden_layers"]
        layer_ids = {int(k.split(".")[2]) for k in archive.tensors if k.startswith("model.layers.")}
        report["mla"] = {
          "compressed_layers": depth,
          "additional_layer_indices": sorted(layer_ids - set(range(depth))),
          "quant_aux_bytes": inventory["quant_aux_bytes"],
          "fp32_routers_stored_bf16": depth - cfg["first_k_dense_replace"],
        }
      first, second = (
        reconcile_layout(g, cfg, archive, weights["coverage"], inventory) for g in graphs
      )
      if first != second:
        raise ValueError(f"{repo}: converted layout differs between modes")
      report["replayed_modes"] = sorted(g.trace.mode for g in graphs)
      if first:
        report["converted"] = first
    return report


def unavailable_archive(pin: dict) -> dict:
  """Keep T457 release listings separate from observed checkpoint inventories."""
  digests = {
    "RWKV/rwkv-4-169m-pile": "4b573078e09ec0b799ed5a9761c68259d648d53d02b75ee7325e27dcaa587f73",
    "nvidia/Nemotron-Mini-4B-Instruct": "04ce1b2a09f4ae72ea2cb69307f4077121b20befd0dd0eb103790d43aaae31ba",
    "rednote-hilab/dots.llm1.base": "5510760562ee16cb8e02b13702a34ac9a7a5983d82a514f17b46d4d84677bc0f",
  }
  key = pin["repo"], pin["revision"]
  if pin["repo"] not in digests:
    raise ValueError(f"unreviewed missing archive for {key}")
  root = HEADERS / "unpaired"
  raw = (root / (pin["repo"].replace("/", "--") + ".json")).read_bytes()
  listing = read_json_unique(raw)
  if hashlib.sha256(raw).hexdigest() != digests[pin["repo"]] or any(
    pin.get(k) != listing[k] for k in ("repo", "revision", "sha256")
  ):
    raise ValueError(f"unreviewed file listing or config for {key}")
  files = listing["files"]
  if not any(name.endswith((".safetensors", ".safetensors.index.json")) for name in files):
    return dict(listing, reason="no_safetensors")
  index = lzma.decompress((root / "dots.index.json.xz").read_bytes())
  if (
    len(index) != files["model.safetensors.index.json"]
    or hashlib.sha256(index).hexdigest() != listing["index_sha256"]
  ):
    raise ValueError(f"wrong archived index for {key}")
  declared = read_json_unique(index)
  owners = declared["weight_map"]
  shards = _indexed_members(owners).keys()
  missing = sorted(shards - files.keys())
  if not missing:
    raise ValueError(f"no missing shards for {key}")
  return dict(
    listing,
    reason="missing_indexed_shards",
    indexed_tensors=len(owners),
    index_total_size=declared["metadata"]["total_size"],
    listed_shards=sorted(shards & files.keys()),
    missing_shards=missing,
  )


def audit(
  binary: Path, first: Path, second: Path, paired: Path | None = None, graphs: Path | None = None
) -> dict:
  if graphs is not None and paired is None:
    raise ValueError("--graphs requires --paired")
  rows = {}
  counts = {"prefill": Counter(), "decode": Counter()}
  excluded = {}
  for expansion, directory in ((False, first), (True, second)):
    for pin in load_pins(expansion=expansion):
      if pin["repo"] in unavailable_pins(expansion):
        excluded[pin["repo"]] = "gated" if pin.get("skip") else "unresolved"
    for path, pin in batch_reports(directory, expansion).items():
      doc = validated(binary, path)
      states = check_capture(pin, doc)
      for mode, status in states.items():
        counts[mode][status] += 1
      rows[pin["repo"]] = {"identity": doc["identity"], "native": states}
      if paired is not None and pin["repo"] in (*PAIRED, SMOL, *DEEPSEEK_FP8):
        name = pin["repo"].split("/")[-1].lower()
        archived = validated(binary, paired / f"{name}.json")
        saved = [g for _, g in replay(binary, graphs, [path])] if graphs is not None else None
        result = pair_checkpoint(doc, archived, saved)
        key = {
          "matched_inventory": "archive",
          "mismatch": "archive_mismatch",
          "conflict": "archive_conflict",
        }[result["inventory"]["status"]]
        rows[pin["repo"]][key] = result
      elif paired is not None:
        gap = unavailable_archive(pin)
        rows[pin["repo"]].update(archive_unavailable=gap["reason"], archive_gap=gap)
  return {
    "public": len(rows) + sum(v == "unresolved" for v in excluded.values()),
    "captured": len(rows),
    "native": counts,
    "excluded": excluded,
    "rows": rows,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("binary", type=Path)
  parser.add_argument("first", type=Path)
  parser.add_argument("second", type=Path)
  parser.add_argument("--paired", type=Path, help="Offline --paired-header output directory")
  parser.add_argument("--graphs", type=Path, help="Captured TRACER_AUDIT_GRAPHS directory")
  args = parser.parse_args()
  if not __debug__:
    raise SystemExit("archive fixtures require enabled assertions")
  print(
    json.dumps(
      audit(args.binary, args.first, args.second, args.paired, args.graphs), sort_keys=True
    )
  )
