"""Zero-weight repository classifier, safetensors header auditor, and auxiliary metadata loader."""

from __future__ import annotations

import collections
import concurrent.futures
import json
import logging
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, SafetensorsParsingError

from llm_dag_tracer.schema import (
  GraphIR,
  RepoKind,
  SafetensorsAudit,
  SafetensorsDtypeStat,
  WeightSpec,
  normalize_safetensors_dtype,
)

_LOG = logging.getLogger(__name__)
_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
_MAX_SAMPLE_EXTRA_KEYS = 16
_MAX_FALLBACK_SHARD_WORKERS = 8

_LAYER_SEGMENT_RE = re.compile(
  r"(^|\.)(layers|h|blocks|decoder_layers)\.(\d+)(\.|$)"
)

_QUANT_AUX_SUFFIXES = (
  ".weight_scale_inv",
  ".weight_scale",
  ".input_scale",
  ".activation_scale",
  ".scales",
  ".qzeros",
  ".g_idx",
  ".weight_zero_point",
  ".weight_shape",
  ".weight_global_scale",
  ".k_scale",
  ".v_scale",
)
_QUANT_AUX_TOKENS = (".absmax", ".quant_map", ".quant_state")

_COMPONENT_PREFIX_CANDIDATES = (
  "",
  "model.",
  "model.language_model.",
  "language_model.",
  "language_model.model.",
  "visual.",
  "model.visual.",
  "vision_tower.",
  "vision_model.",
  "model.vision_tower.",
  "model.vision_model.",
  "audio_tower.",
  "model.audio_tower.",
)

_EMBEDDING_SUFFIXES = (
  "embed_tokens.weight",
  "word_embeddings.weight",
  "wte.weight",
)


@dataclass(frozen=True)
class RepoProbeResult:
  """Lightweight classification result for a local directory or Hugging Face repo."""

  repo_kind: RepoKind
  source: str
  is_local: bool
  local_dir: Path | None
  files: frozenset[str]
  diffusers_components: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _RawTensorHeader:
  dtype: str
  shape: list[int]
  nbytes: int
  shard: str


@dataclass
class _RawSafetensorsData:
  sharded: bool
  num_shards: int
  parsed_shards: int
  all_shards_parsed: bool
  weight_map: dict[str, str]
  tensors: dict[str, _RawTensorHeader]
  index_total_size: int | None
  format_metadata: dict[str, str]
  files_loaded: list[str]


def classify_repo_files(files: set[str] | frozenset[str]) -> RepoKind:
  """Classifies a Hugging Face repository or local model directory by manifest files."""
  if "adapter_config.json" in files and "config.json" not in files:
    return "peft_adapter"
  if "model_index.json" in files and "config.json" not in files:
    return "diffusers"
  if "config.json" in files:
    return "transformers"
  if any(name.lower().endswith(".gguf") for name in files):
    return "gguf"
  return "unknown"


def parse_diffusers_components(model_index: dict[str, Any]) -> dict[str, str]:
  """Extracts component -> 'library.ClassName' entries from a Diffusers model_index.json."""
  components: dict[str, str] = {}
  for key, value in model_index.items():
    if key.startswith("_"):
      continue
    if (
      isinstance(value, list)
      and len(value) == 2
      and all(isinstance(part, str) and part for part in value)
    ):
      components[key] = f"{value[0]}.{value[1]}"
  return dict(sorted(components.items()))


def resolve_local_dir(model_source: str | Path) -> Path | None:
  """Returns the enclosing local directory for a directory or config file path."""
  path = Path(str(model_source)).expanduser()
  if path.is_dir():
    return path
  if path.is_file():
    return path.parent
  return None


def read_repo_json(
  probe: RepoProbeResult,
  filename: str,
  *,
  timeout: float = 15.0,
) -> dict[str, Any] | None:
  """Reads a small JSON manifest from a local directory or Hugging Face repo."""
  if filename not in probe.files:
    return None
  if probe.local_dir is not None:
    raw = json.loads((probe.local_dir / filename).read_text(encoding="utf-8"))
  else:
    local_path = hf_hub_download(repo_id=probe.source, filename=filename)
    _ = timeout
    raw = json.loads(Path(local_path).read_text(encoding="utf-8"))
  return raw if isinstance(raw, dict) else None


def probe_repository(
  model_source: str | Path,
  *,
  timeout: float = 15.0,
) -> RepoProbeResult:
  """Lists repository manifest files and classifies repository kind without downloading weights."""
  local_dir = resolve_local_dir(model_source)
  if local_dir is not None:
    files = frozenset(p.name for p in local_dir.iterdir() if p.is_file())
    kind = classify_repo_files(files)
    diffusers_components: dict[str, str] = {}
    if kind == "diffusers":
      raw_index = json.loads(
        (local_dir / "model_index.json").read_text(encoding="utf-8")
      )
      if isinstance(raw_index, dict):
        diffusers_components = parse_diffusers_components(raw_index)
    return RepoProbeResult(
      repo_kind=kind,
      source=str(local_dir),
      is_local=True,
      local_dir=local_dir,
      files=files,
      diffusers_components=diffusers_components,
    )

  repo_id = str(model_source)
  api = HfApi()
  repo_files = frozenset(api.list_repo_files(repo_id, timeout=timeout))
  kind = classify_repo_files(repo_files)
  probe = RepoProbeResult(
    repo_kind=kind,
    source=repo_id,
    is_local=False,
    local_dir=None,
    files=repo_files,
  )
  if kind == "diffusers":
    raw_index = read_repo_json(probe, "model_index.json", timeout=timeout)
    if raw_index is not None:
      return RepoProbeResult(
        repo_kind=kind,
        source=repo_id,
        is_local=False,
        local_dir=None,
        files=repo_files,
        diffusers_components=parse_diffusers_components(raw_index),
      )
  return probe


def format_unsupported_repo_error(probe: RepoProbeResult) -> str:
  """Builds an actionable error message when a repo is not directly traceable as transformers."""
  if probe.repo_kind == "diffusers":
    if probe.diffusers_components:
      comps = ", ".join(
        f"{name} ({cls})" for name, cls in probe.diffusers_components.items()
      )
      return (
        f"'{probe.source}' is a Diffusers multi-component pipeline (model_index.json), "
        f"not a single transformers config.json. Discovered components: {comps}."
      )
    return (
      f"'{probe.source}' is a Diffusers pipeline (model_index.json) without a root config.json."
    )
  if probe.repo_kind == "gguf":
    gguf_files = sorted(f for f in probe.files if f.lower().endswith(".gguf"))
    preview = ", ".join(gguf_files[:4])
    return (
      f"'{probe.source}' is a GGUF-only repository ({preview}) without a Hugging Face config.json."
    )
  if probe.repo_kind == "peft_adapter":
    return (
      f"'{probe.source}' is a PEFT adapter repository (adapter_config.json) without a root config.json."
    )
  return f"'{probe.source}' does not contain a recognizable Hugging Face config.json."


def read_local_safetensors_header(
  path: Path,
) -> tuple[dict[str, _RawTensorHeader], dict[str, str]]:
  """Reads ONLY the JSON header prefix of a local .safetensors file (never weight bytes)."""
  file_size = path.stat().st_size
  if file_size < 8:
    raise ValueError(f"Safetensors file '{path}' is too small ({file_size} bytes).")
  with path.open("rb") as fh:
    (header_len,) = struct.unpack("<Q", fh.read(8))
    if (
      header_len == 0
      or header_len > _MAX_SAFETENSORS_HEADER_BYTES
      or 8 + header_len > file_size
    ):
      raise ValueError(
        f"Invalid safetensors header length {header_len} in '{path}' (file_size={file_size})."
      )
    header_bytes = fh.read(header_len)

  parsed = json.loads(header_bytes.decode("utf-8"))
  if not isinstance(parsed, dict):
    raise TypeError(f"Safetensors header in '{path}' must be a JSON object.")

  metadata: dict[str, str] = {}
  raw_meta = parsed.get("__metadata__")
  if isinstance(raw_meta, dict):
    metadata = {str(k): str(v) for k, v in raw_meta.items()}

  tensors: dict[str, _RawTensorHeader] = {}
  shard_name = path.name
  for name, info in parsed.items():
    if name == "__metadata__" or not isinstance(info, dict):
      continue
    offsets = info.get("data_offsets")
    shape = info.get("shape", [])
    dtype = str(info.get("dtype", "unknown"))
    if (
      isinstance(offsets, list)
      and len(offsets) == 2
      and isinstance(offsets[0], int)
      and isinstance(offsets[1], int)
      and offsets[1] >= offsets[0]
    ):
      nbytes = offsets[1] - offsets[0]
    else:
      nbytes = 0
    tensors[name] = _RawTensorHeader(
      dtype=normalize_safetensors_dtype(dtype),
      shape=[int(d) for d in shape],
      nbytes=nbytes,
      shard=shard_name,
    )
  return tensors, metadata


def _parse_index_total_size(raw_meta: Any) -> int | None:
  if not isinstance(raw_meta, dict):
    return None
  val = raw_meta.get("total_size")
  if isinstance(val, bool):
    return None
  if isinstance(val, (int, float)) and val >= 0:
    return int(val)
  if isinstance(val, str) and val.isdigit():
    return int(val)
  return None


def _select_single_safetensors_file(files: frozenset[str]) -> str | None:
  if "model.safetensors" in files:
    return "model.safetensors"
  candidates = sorted(
    name
    for name in files
    if name.endswith(".safetensors")
    and "/" not in name
    and not name.startswith("adapter_model")
  )
  if len(candidates) == 1:
    return candidates[0]
  return None


def _load_local_safetensors(probe: RepoProbeResult) -> _RawSafetensorsData | None:
  local_dir = probe.local_dir
  if local_dir is None:
    return None

  if "model.safetensors.index.json" in probe.files:
    raw_index = json.loads(
      (local_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    weight_map = {
      str(k): str(v) for k, v in (raw_index.get("weight_map") or {}).items()
    }
    shard_names = sorted(set(weight_map.values()))
    tensors: dict[str, _RawTensorHeader] = {}
    format_meta: dict[str, str] = {}
    parsed_shards = 0
    files_loaded = ["model.safetensors.index.json"]
    for shard in shard_names:
      shard_path = local_dir / shard
      if not shard_path.is_file():
        continue
      shard_tensors, shard_meta = read_local_safetensors_header(shard_path)
      tensors.update(shard_tensors)
      if not format_meta and shard_meta:
        format_meta = shard_meta
      parsed_shards += 1
      files_loaded.append(shard)
    return _RawSafetensorsData(
      sharded=True,
      num_shards=len(shard_names),
      parsed_shards=parsed_shards,
      all_shards_parsed=bool(shard_names) and parsed_shards == len(shard_names),
      weight_map=weight_map,
      tensors=tensors,
      index_total_size=_parse_index_total_size(raw_index.get("metadata")),
      format_metadata=format_meta,
      files_loaded=files_loaded,
    )

  single = _select_single_safetensors_file(probe.files)
  if single is None:
    return None
  tensors, format_meta = read_local_safetensors_header(local_dir / single)
  return _RawSafetensorsData(
    sharded=False,
    num_shards=1,
    parsed_shards=1,
    all_shards_parsed=True,
    weight_map={name: single for name in tensors},
    tensors=tensors,
    index_total_size=None,
    format_metadata=format_meta,
    files_loaded=[single],
  )


def _convert_hf_file_metadata(
  shard_name: str, file_meta: Any
) -> tuple[dict[str, _RawTensorHeader], dict[str, str]]:
  tensors: dict[str, _RawTensorHeader] = {}
  for name, info in file_meta.tensors.items():
    offsets = info.data_offsets
    nbytes = int(offsets[1] - offsets[0]) if offsets and offsets[1] >= offsets[0] else 0
    tensors[name] = _RawTensorHeader(
      dtype=normalize_safetensors_dtype(info.dtype),
      shape=[int(d) for d in info.shape],
      nbytes=nbytes,
      shard=shard_name,
    )
  meta = {str(k): str(v) for k, v in (file_meta.metadata or {}).items()}
  return tensors, meta


def _load_remote_safetensors(
  probe: RepoProbeResult,
  *,
  candidate_keys: set[str],
  all_shards: bool = False,
  timeout: float = 20.0,
) -> _RawSafetensorsData | None:
  api = HfApi()
  if "model.safetensors.index.json" in probe.files:
    # Fast path: single Hub API request returns every shard header at once
    # (e.g. all 163 shards of DeepSeek-V3 in ~2s with zero weight download).
    try:
      repo_meta = api.get_sharded_safetensors_metadata(
        probe.source, timeout=timeout
      )
      tensors: dict[str, _RawTensorHeader] = {}
      format_meta: dict[str, str] = {}
      for shard_name, file_meta in repo_meta.files_metadata.items():
        shard_tensors, shard_meta = _convert_hf_file_metadata(
          shard_name, file_meta
        )
        tensors.update(shard_tensors)
        if not format_meta and shard_meta:
          format_meta = shard_meta
      shard_names = sorted(set(repo_meta.files_metadata.keys()))
      return _RawSafetensorsData(
        sharded=True,
        num_shards=len(shard_names),
        parsed_shards=len(shard_names),
        all_shards_parsed=bool(shard_names),
        weight_map=dict(repo_meta.weight_map),
        tensors=tensors,
        index_total_size=_parse_index_total_size(repo_meta.metadata),
        format_metadata=format_meta,
        files_loaded=["model.safetensors.index.json"],
      )
    except (HfHubHTTPError, SafetensorsParsingError, OSError, ValueError) as exc:
      _LOG.debug(
        "Single-request sharded safetensors metadata unavailable for %s (%s); falling back to index.json",
        probe.source,
        exc,
      )

    # Fallback: fetch index.json and HTTP-Range-read only needed shards (or all if requested).
    raw_index = read_repo_json(probe, "model.safetensors.index.json", timeout=timeout)
    if raw_index is None:
      return None
    weight_map = {
      str(k): str(v) for k, v in (raw_index.get("weight_map") or {}).items()
    }
    all_shard_names = sorted(set(weight_map.values()))
    if all_shards or len(all_shard_names) <= 8:
      target_shards = all_shard_names
    else:
      needed = {weight_map[k] for k in candidate_keys if k in weight_map}
      if all_shard_names:
        needed.add(all_shard_names[0])
        needed.add(all_shard_names[-1])
      target_shards = sorted(needed)

    tensors = {}
    format_meta = {}
    parsed_shards = 0

    def _fetch_shard(shard: str) -> tuple[str, dict[str, _RawTensorHeader], dict[str, str]]:
      fm = api.parse_safetensors_file_metadata(
        probe.source, shard, timeout=timeout
      )
      st, sm = _convert_hf_file_metadata(shard, fm)
      return shard, st, sm

    workers = min(_MAX_FALLBACK_SHARD_WORKERS, max(1, len(target_shards)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
      futures = [pool.submit(_fetch_shard, shard) for shard in target_shards]
      for fut in concurrent.futures.as_completed(futures):
        try:
          _, shard_tensors, shard_meta = fut.result()
        except (HfHubHTTPError, SafetensorsParsingError, OSError, ValueError) as exc:
          _LOG.debug("Skipping shard header fetch failure for %s: %s", probe.source, exc)
          continue
        tensors.update(shard_tensors)
        if not format_meta and shard_meta:
          format_meta = shard_meta
        parsed_shards += 1

    return _RawSafetensorsData(
      sharded=True,
      num_shards=len(all_shard_names),
      parsed_shards=parsed_shards,
      all_shards_parsed=bool(all_shard_names)
      and parsed_shards == len(all_shard_names),
      weight_map=weight_map,
      tensors=tensors,
      index_total_size=_parse_index_total_size(raw_index.get("metadata")),
      format_metadata=format_meta,
      files_loaded=["model.safetensors.index.json"],
    )

  single = _select_single_safetensors_file(probe.files)
  if single is None:
    return None
  file_meta = api.parse_safetensors_file_metadata(
    probe.source, single, timeout=timeout
  )
  tensors, format_meta = _convert_hf_file_metadata(single, file_meta)
  return _RawSafetensorsData(
    sharded=False,
    num_shards=1,
    parsed_shards=1,
    all_shards_parsed=True,
    weight_map={name: single for name in tensors},
    tensors=tensors,
    index_total_size=None,
    format_metadata=format_meta,
    files_loaded=[single],
  )


def _is_quant_aux_key(key: str) -> bool:
  return key.endswith(_QUANT_AUX_SUFFIXES) or any(
    tok in key for tok in _QUANT_AUX_TOKENS
  )


def _remap_folded_fqn(fqn: str, traced_to_orig: dict[int, int]) -> str:
  if not traced_to_orig:
    return fqn

  def _replace(match: re.Match[str]) -> str:
    idx = int(match.group(3))
    mapped = traced_to_orig.get(idx, idx)
    return f"{match.group(1)}{match.group(2)}.{mapped}{match.group(4)}"

  return _LAYER_SEGMENT_RE.sub(_replace, fqn, count=1)


def _apply_prefix(fqn: str, prefix: str) -> str:
  if not prefix:
    return fqn
  if fqn.startswith(prefix):
    return fqn
  if prefix.endswith("model.") and fqn.startswith("model."):
    return prefix + fqn.removeprefix("model.")
  return prefix + fqn


def _candidate_packed_keys(key: str) -> list[str]:
  if not key.endswith(".weight"):
    return []
  stem = key.removesuffix(".weight")
  return [
    f"{stem}.qweight",
    f"{stem}.weight_packed",
    f"{stem}.weight.quant_state.bitsandbytes__nf4",
    f"{stem}.weight.quant_state.bitsandbytes__fp4",
  ]


def _candidate_unstacked_moe_keys(key: str) -> list[str]:
  if key.endswith(".experts.gate_up_proj"):
    stem = key.removesuffix(".gate_up_proj")
    return [
      f"{stem}.0.gate_proj.weight",
      f"{stem}.0.up_proj.weight",
      f"{stem}.0.w1.weight",
      f"{stem}.0.w3.weight",
    ]
  if key.endswith(".experts.down_proj"):
    stem = key.removesuffix(".down_proj")
    return [f"{stem}.0.down_proj.weight", f"{stem}.0.w2.weight"]
  if key.endswith(".experts.gate_up_proj_bias"):
    stem = key.removesuffix(".gate_up_proj_bias")
    return [f"{stem}.0.gate_proj.bias", f"{stem}.0.up_proj.bias"]
  if key.endswith(".experts.down_proj_bias"):
    stem = key.removesuffix(".down_proj_bias")
    return [f"{stem}.0.down_proj.bias"]
  return []


def _expand_lookup_forms(fqn: str, prefix: str) -> list[str]:
  forms = [_apply_prefix(fqn, prefix)]
  if fqn.startswith("model.") and not prefix:
    forms.append(fqn.removeprefix("model."))
  elif fqn.startswith("model.") and prefix and not prefix.endswith("model."):
    forms.append(prefix + fqn.removeprefix("model."))
  return list(dict.fromkeys(forms))


def _detect_checkpoint_prefix(
  remapped_param_fqns: list[str],
  all_ckpt_keys: set[str],
) -> str:
  best_prefix = ""
  best_hits = -1
  for prefix in _COMPONENT_PREFIX_CANDIDATES:
    hits = 0
    for fqn in remapped_param_fqns:
      matched = False
      for cand in _expand_lookup_forms(fqn, prefix):
        if (
          cand in all_ckpt_keys
          or any(pk in all_ckpt_keys for pk in _candidate_packed_keys(cand))
          or any(mk in all_ckpt_keys for mk in _candidate_unstacked_moe_keys(cand))
        ):
          matched = True
          break
      if matched:
        hits += 1
    if hits > best_hits:
      best_hits = hits
      best_prefix = prefix
  return best_prefix if best_hits > 0 else ""


def _build_candidate_key_hints(ir: GraphIR) -> set[str]:
  traced_to_orig = (
    {
      m.traced_layer_idx: m.original_layer_indices[0]
      for m in ir.layer_folding.mappings
      if m.original_layer_indices
    }
    if ir.layer_folding.folded
    else {}
  )
  hints: set[str] = set()
  for w in ir.weights:
    if w.kind != "param":
      continue
    remapped = _remap_folded_fqn(w.fqn, traced_to_orig)
    for prefix in _COMPONENT_PREFIX_CANDIDATES:
      for cand in _expand_lookup_forms(remapped, prefix):
        hints.add(cand)
        hints.update(_candidate_packed_keys(cand))
        hints.update(_candidate_unstacked_moe_keys(cand))
  return hints


def _aggregate_moe_bytes(
  stem_prefix: str,
  suffixes: tuple[str, ...],
  tensors: dict[str, _RawTensorHeader],
) -> tuple[str | None, int | None]:
  total = 0
  found_dtype: str | None = None
  pat = re.compile(
    rf"^{re.escape(stem_prefix)}\.(\d+)\.({'|'.join(re.escape(s) for s in suffixes)})$"
  )
  for name, hdr in tensors.items():
    if pat.match(name):
      if found_dtype is None:
        found_dtype = hdr.dtype
      total += hdr.nbytes
  if found_dtype is None:
    return None, None
  return found_dtype, total


def _match_single_weight(
  w: WeightSpec,
  remapped_fqn: str,
  prefix: str,
  all_ckpt_keys: set[str],
  tensors: dict[str, _RawTensorHeader],
  has_embedding: bool,
) -> tuple[str, str | None, list[int] | None, int | None]:
  for cand in _expand_lookup_forms(remapped_fqn, prefix):
    if cand in all_ckpt_keys:
      hdr = tensors.get(cand)
      if hdr is not None:
        return "matched", hdr.dtype, list(hdr.shape), hdr.nbytes
      return "matched", None, None, None

    for packed_key in _candidate_packed_keys(cand):
      if packed_key in all_ckpt_keys:
        hdr = tensors.get(packed_key)
        if hdr is not None:
          return "fused_or_packed", hdr.dtype, list(hdr.shape), hdr.nbytes
        return "fused_or_packed", None, None, None

    moe_cands = _candidate_unstacked_moe_keys(cand)
    for moe_key in moe_cands:
      if moe_key in all_ckpt_keys:
        if cand.endswith(".experts.gate_up_proj"):
          stem = cand.removesuffix(".gate_up_proj")
          dtype, total_b = _aggregate_moe_bytes(
            stem,
            ("gate_proj.weight", "up_proj.weight", "w1.weight", "w3.weight"),
            tensors,
          )
        elif cand.endswith(".experts.down_proj"):
          stem = cand.removesuffix(".down_proj")
          dtype, total_b = _aggregate_moe_bytes(
            stem, ("down_proj.weight", "w2.weight"), tensors
          )
        else:
          hdr = tensors.get(moe_key)
          dtype = hdr.dtype if hdr else None
          total_b = None
        if dtype is None and moe_key in tensors:
          dtype = tensors[moe_key].dtype
        return "fused_or_packed", dtype, None, total_b

  if has_embedding and w.fqn.endswith(("lm_head.weight", "embed_out.weight")):
    return "tied", None, None, None

  return "missing", None, None, None


def _prefix_group_label(key: str) -> str:
  match = _LAYER_SEGMENT_RE.search(key)
  if match is not None:
    return key[: match.end(3)]
  parts = key.split(".")
  return ".".join(parts[:2]) if len(parts) >= 2 else parts[0]


def audit_safetensors_against_ir(
  raw: _RawSafetensorsData,
  ir: GraphIR,
) -> SafetensorsAudit:
  """Cross-checks parsed safetensors header metadata against traced GraphIR weights in place."""
  all_ckpt_keys = set(raw.weight_map.keys()) | set(raw.tensors.keys())
  traced_to_orig = (
    {
      m.traced_layer_idx: m.original_layer_indices[0]
      for m in ir.layer_folding.mappings
      if m.original_layer_indices
    }
    if ir.layer_folding.folded
    else {}
  )

  param_weights = [w for w in ir.weights if w.kind == "param"]
  remapped_pairs = [
    (w, _remap_folded_fqn(w.fqn, traced_to_orig)) for w in param_weights
  ]
  prefix = _detect_checkpoint_prefix(
    [rm for _, rm in remapped_pairs], all_ckpt_keys
  )

  has_embedding = any(
    k.endswith(_EMBEDDING_SUFFIXES) and (not prefix or k.startswith(prefix))
    for k in all_ckpt_keys
  )

  matched_count = 0
  fused_count = 0
  tied_count = 0
  missing: list[str] = []
  lm_head_tied: bool | None = None

  for w, remapped in remapped_pairs:
    status, ck_dtype, ck_shape, ck_bytes = _match_single_weight(
      w, remapped, prefix, all_ckpt_keys, raw.tensors, has_embedding
    )
    w.checkpoint_status = status  # type: ignore[assignment]
    w.checkpoint_dtype = ck_dtype
    w.checkpoint_shape = ck_shape
    w.checkpoint_bytes = ck_bytes

    if status == "matched":
      matched_count += 1
      if w.fqn.endswith(("lm_head.weight", "embed_out.weight")):
        lm_head_tied = False
    elif status == "fused_or_packed":
      fused_count += 1
      if w.fqn.endswith(("lm_head.weight", "embed_out.weight")):
        lm_head_tied = False
    elif status == "tied":
      tied_count += 1
      if w.fqn.endswith(("lm_head.weight", "embed_out.weight")):
        lm_head_tied = True
    else:
      missing.append(w.fqn)

  # Compute exact per-dtype totals across parsed headers.
  dtype_tensors: collections.Counter[str] = collections.Counter()
  dtype_params: collections.Counter[str] = collections.Counter()
  dtype_bytes: collections.Counter[str] = collections.Counter()
  for hdr in raw.tensors.values():
    numel = 1 if not hdr.shape else math.prod(hdr.shape)
    dtype_tensors[hdr.dtype] += 1
    dtype_params[hdr.dtype] += numel
    dtype_bytes[hdr.dtype] += hdr.nbytes

  breakdown = [
    SafetensorsDtypeStat(
      dtype=dt,
      tensor_count=dtype_tensors[dt],
      param_count=dtype_params[dt],
      bytes=dtype_bytes[dt],
    )
    for dt in sorted(dtype_bytes.keys(), key=lambda d: (-dtype_bytes[d], d))
  ]

  parsed_total_bytes = sum(dtype_bytes.values())
  parsed_total_params = sum(dtype_params.values())
  total_bytes = (
    parsed_total_bytes
    if raw.all_shards_parsed
    else (raw.index_total_size if raw.index_total_size is not None else parsed_total_bytes)
  )

  # Classify quantization auxiliary tensors and extra layers (e.g. DeepSeek-V3 MTP layers.61).
  quant_aux_count = 0
  extra_layers: set[int] = set()
  extra_prefix_counts: collections.Counter[str] = collections.Counter()
  sample_extra: list[str] = []
  orig_layers = ir.layer_folding.original_num_layers

  # Determine expected layer block root prefix inside checkpoint (e.g. "model.layers." or "visual.blocks.").
  expected_layer_roots: set[str] = set()
  for _, remapped in remapped_pairs:
    for cand in _expand_lookup_forms(remapped, prefix):
      m = _LAYER_SEGMENT_RE.search(cand)
      if m is not None:
        expected_layer_roots.add(cand[: m.start(3)])

  for key in sorted(all_ckpt_keys):
    if _is_quant_aux_key(key):
      quant_aux_count += 1
      continue
    if orig_layers > 0:
      m = _LAYER_SEGMENT_RE.search(key)
      if m is not None:
        layer_root = key[: m.start(3)]
        layer_idx = int(m.group(3))
        if layer_root in expected_layer_roots and layer_idx >= orig_layers:
          extra_layers.add(layer_idx)
          extra_prefix_counts[_prefix_group_label(key)] += 1
          if len(sample_extra) < _MAX_SAMPLE_EXTRA_KEYS:
            sample_extra.append(key)

  return SafetensorsAudit(
    sharded=raw.sharded,
    num_shards=raw.num_shards,
    parsed_shards=raw.parsed_shards,
    all_shards_parsed=raw.all_shards_parsed,
    total_tensors=len(all_ckpt_keys),
    total_params=parsed_total_params,
    total_bytes=total_bytes,
    index_total_size=raw.index_total_size,
    dtype_breakdown=breakdown,
    matched_traced_weights=matched_count,
    fused_or_packed_traced_weights=fused_count,
    tied_traced_weights=tied_count,
    missing_traced_weights=missing,
    quant_aux_tensor_count=quant_aux_count,
    extra_layer_indices=sorted(extra_layers),
    extra_key_prefixes=dict(
      sorted(extra_prefix_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ),
    sample_extra_keys=sample_extra,
    checkpoint_prefix=prefix,
    lm_head_tied=lm_head_tied,
    format_metadata=raw.format_metadata,
  )


def load_safetensors_audit(
  probe: RepoProbeResult,
  ir: GraphIR,
  *,
  all_shards: bool = False,
  timeout: float = 20.0,
) -> tuple[SafetensorsAudit | None, list[str]]:
  """Loads safetensors header(s) with zero weight download and audits against GraphIR."""
  if probe.is_local:
    raw = _load_local_safetensors(probe)
  else:
    raw = _load_remote_safetensors(
      probe,
      candidate_keys=_build_candidate_key_hints(ir),
      all_shards=all_shards,
      timeout=timeout,
    )
  if raw is None:
    return None, []
  audit = audit_safetensors_against_ir(raw, ir)
  return audit, raw.files_loaded
