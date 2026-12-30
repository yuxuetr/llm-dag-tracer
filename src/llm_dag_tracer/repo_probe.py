"""Zero-weight repository classifier, safetensors header auditor, and auxiliary metadata loader."""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import contextvars
import copy
import hashlib
import json
import logging
import math
import os
import re
import struct
import urllib.parse
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, SafetensorsParsingError

from llm_dag_tracer.schema import (
  AdapterInfo,
  ExtraLayerStat,
  GenerationInfo,
  GraphIR,
  LayerFoldingInfo,
  PreprocessorInfo,
  QuantizationInfo,
  RepoEnrichment,
  RepoKind,
  SafetensorsAudit,
  SafetensorsDtypeStat,
  TokenizerInfo,
  WeightCoverage,
  WeightSpec,
  find_folded_layer_segment,
  lookup_folded_origins,
  lookup_folded_repeat,
  match_folded_layer_namespace,
  normalize_dtype,
  normalize_safetensors_dtype,
  read_json_unique,
  tensor_bytes,
)

_LOG = logging.getLogger(__name__)
_MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
_MAX_SAMPLE_EXTRA_KEYS = 16
_MAX_SPECIAL_TOKENS_LIST = 64
_MAX_REASONABLE_CONTEXT_LEN = 1_000_000_000_000
_MAX_FALLBACK_SHARD_WORKERS = 8
_MODELSCOPE_HOSTS = frozenset({"modelscope.cn", "www.modelscope.cn"})
_MODELSCOPE_SAFE_SEG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HTTP_USER_AGENT = "llm-dag-tracer/1.0"
_HF_TOKEN_ENV_VARS: tuple[str, ...] = (
  "HF_TOKEN",
  "HUGGING_FACE_HUB_TOKEN",
  "HUGGINGFACE_HUB_READ_TOKEN",
)
_MODELSCOPE_TOKEN_ENV_VARS: tuple[str, ...] = (
  "MODELSCOPE_API_TOKEN",
  "MODELSCOPE_READ_TOKEN",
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
  "vision_tower.vision_model.",
  "vlm.vision_tower.vision_model.",
  "vlm.language_model.",
  "vlm.language_model.model.",
  "dit.",
  "action_expert.",
  "audio_tower.",
  "model.audio_tower.",
  "thinker.audio_tower.",
  "audio_encoder.",
  "text_encoder.",
  "text_model.",
  "model.encoder.",
  "model.decoder.",
  "encoder.",
  "decoder.",
)

_EMBEDDING_SUFFIXES = (
  "embed_tokens.weight",
  "word_embeddings.weight",
  "wte.weight",
  "shared.weight",
)


LEROBOT_POLICY_TYPES: frozenset[str] = frozenset(
  {
    # Supported zero-weight loaders:
    "act",
    "diffusion",
    "vqbet",
    "smolvla",
    "pi0",
    "pi05",
    "pi0_fast",
    "tdmpc",
    "xvla",
    "lingbot_va",
    # Additional lerobot 0.7.0 registered policies (classified, loader deferred):
    "cosmos3_edge",
    "cosmos3_nano",
    "dm05",
    "eo1",
    "evo1",
    "fastwam",
    "fineart_vla",
    "flux3",
    "g05",
    "gaussian_actor",
    "groot",
    "lawam",
    "lingbot_vla_v2",
    "longwam",
    "molmoact2",
    "multi_task_dit",
    "vla_jepa",
    "wall_oss_05",
    "wall_x",
    # Legacy lerobot <=0.4 identifiers retained for older repo classification:
    "sac",
    "reward_classifier",
    "sarm",
    "rtc",
  }
)


RepoHub = Literal["local", "huggingface", "modelscope"]


@dataclass(frozen=True)
class RepoProbeResult:
  """Lightweight classification result for a local directory or Hugging Face / ModelScope repo."""

  repo_kind: RepoKind
  source: str
  is_local: bool
  local_dir: Path | None
  files: frozenset[str]
  hub: RepoHub = "huggingface"
  revision: str | None = None
  pipeline_class: str | None = None
  diffusers_components: dict[str, str] = field(default_factory=dict)
  lerobot_policy_type: str | None = None
  is_jax_only: bool = False
  missing_model_type_keys: tuple[str, ...] = ()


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
  parsed_shard_names: set[str] = field(default_factory=set)


@dataclass
class _RepoSessionCache:
  """Request-scoped cache deduplicating zero-weight repo I/O within a single CLI/API call."""

  probes: dict[str, RepoProbeResult] = field(default_factory=dict)
  revisions: dict[str, str | None] = field(default_factory=dict)
  json_files: dict[tuple[str, str, str | None, str], dict[str, Any] | list[Any] | None] = field(
    default_factory=dict
  )
  safetensors: dict[tuple[str, str, str | None, str], _RawSafetensorsData | None] = field(
    default_factory=dict
  )
  adapters: dict[tuple[str, str, str | None], tuple[AdapterInfo | None, list[str], list[str]]] = (
    field(default_factory=dict)
  )
  configs: dict[
    tuple[str, bool], tuple[Any, str, dict[str, Any] | None, str | None, str | None]
  ] = field(default_factory=dict)


_ACTIVE_REPO_SESSION: contextvars.ContextVar[_RepoSessionCache | None] = contextvars.ContextVar(
  "_active_repo_session", default=None
)


def _active_repo_session() -> _RepoSessionCache | None:
  return _ACTIVE_REPO_SESSION.get()


@contextlib.contextmanager
def repo_session_scope() -> Iterator[_RepoSessionCache]:
  """Enters (or reuses an active) request-scoped repo I/O cache with zero global state."""
  existing = _ACTIVE_REPO_SESSION.get()
  if existing is not None:
    yield existing
    return
  session = _RepoSessionCache()
  token = _ACTIVE_REPO_SESSION.set(session)
  try:
    yield session
  finally:
    _ACTIVE_REPO_SESSION.reset(token)


def is_lerobot_config_dict(data: dict[str, Any]) -> str | None:
  """Returns the normalized LeRobot policy type if `data` is a LeRobot policy config.json."""
  if "model_type" in data:
    return None
  raw_type = data.get("type")
  if not isinstance(raw_type, str) or not raw_type:
    return None
  lowered = raw_type.lower()
  if lowered in LEROBOT_POLICY_TYPES:
    return lowered
  if "input_features" in data or "output_features" in data:
    return lowered
  return None


def is_jax_only_repo(
  files: set[str] | frozenset[str],
  config_data: dict[str, Any] | None = None,
) -> bool:
  """Detects JAX/Flax/Orbax-only repositories (e.g. native OpenPI JAX, Octo)."""
  has_pytorch_weights = any(
    name.lower().endswith((".safetensors", ".bin", ".pt", ".pth")) for name in files
  )
  if has_pytorch_weights:
    return False
  has_jax_artifacts = any(
    name.lower().endswith((".msgpack", ".ocdbt"))
    or name.endswith(("/_METADATA", "/default/checkpoint", "/checkpoint"))
    or "orbax" in name.lower()
    or "ocdbt" in name.lower()
    or "flax_model" in name.lower()
    for name in files
  )
  if has_jax_artifacts:
    if config_data is None:
      return True
    if "model_type" not in config_data and is_lerobot_config_dict(config_data) is None:
      return True
  if isinstance(config_data, dict) and "model_type" not in config_data:
    model_block = config_data.get("model")
    if (
      isinstance(model_block, dict)
      and "observation_tokenizers" in model_block
      and "heads" in model_block
    ):
      return True
  return False


def classify_repo_files(files: set[str] | frozenset[str]) -> RepoKind:
  """Classifies a Hugging Face repository or local model directory by manifest files."""
  if "adapter_config.json" in files and "config.json" not in files:
    return "peft_adapter"
  if "model_index.json" in files:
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


def _is_safe_repo_segment(seg: str) -> bool:
  return bool(seg) and seg not in (".", "..") and _MODELSCOPE_SAFE_SEG_RE.match(seg) is not None


def parse_modelscope_source(model_source: str | Path) -> tuple[str, str] | None:
  """Parses a ModelScope URL or `modelscope:<owner>/<repo>[@rev]` into `(repo_id, revision)`."""
  raw = str(model_source).strip()
  if not raw:
    return None
  if raw.lower().startswith("modelscope:"):
    rest = raw[len("modelscope:") :].strip().strip("/")
    repo_part, _, rev_part = rest.partition("@")
    parts = [p for p in repo_part.split("/") if p]
    if len(parts) != 2 or not all(_is_safe_repo_segment(p) for p in parts):
      return None
    revision = rev_part.strip() or "master"
    if ".." in revision or "/" in revision or "\\" in revision:
      return None
    return f"{parts[0]}/{parts[1]}", revision

  parsed = urllib.parse.urlparse(raw)
  if parsed.scheme not in ("http", "https") or parsed.netloc.lower() not in _MODELSCOPE_HOSTS:
    return None
  segments = [urllib.parse.unquote(seg) for seg in parsed.path.split("/") if seg]
  if len(segments) < 3 or segments[0].lower() != "models":
    return None
  owner, name = segments[1], segments[2]
  if not (_is_safe_repo_segment(owner) and _is_safe_repo_segment(name)):
    return None
  revision = "master"
  if len(segments) >= 5 and segments[3] == "tree" and _is_safe_repo_segment(segments[4]):
    revision = segments[4]
  elif (
    len(segments) >= 6
    and segments[3] == "file"
    and segments[4] == "view"
    and _is_safe_repo_segment(segments[5])
  ):
    revision = segments[5]
  return f"{owner}/{name}", revision


def resolve_hf_token() -> str | None:
  """Returns the first non-empty Hugging Face token from environment variables, or None."""
  for name in _HF_TOKEN_ENV_VARS:
    val = os.environ.get(name)
    if val and val.strip():
      return val.strip()
  return None


def resolve_modelscope_token() -> str | None:
  """Returns the first non-empty ModelScope token from environment variables, or None."""
  for name in _MODELSCOPE_TOKEN_ENV_VARS:
    val = os.environ.get(name)
    if val and val.strip():
      return val.strip()
  return None


def _modelscope_headers(extra: dict[str, str] | None = None) -> dict[str, str] | None:
  token = resolve_modelscope_token()
  if not token and not extra:
    return None
  merged: dict[str, str] = {}
  if token:
    merged["Authorization"] = f"Bearer {token}"
  if extra:
    merged.update(extra)
  return merged


def _check_range(status: int, content_range: str, requested: str) -> tuple[int, int | None]:
  start, end = map(int, requested.removeprefix("bytes=").split("-"))
  match = re.fullmatch(rf"bytes {start}-{end}/([0-9]+|\*)", content_range)
  if status != 206 or not match:
    raise ValueError(f"Safetensors server did not honor {requested}")
  total = None if match[1] == "*" else int(match[1])
  if total is not None and end >= total:
    raise ValueError(f"Safetensors range exceeds file size for {requested}")
  return end - start + 1, total


def _http_get_bytes(
  url: str,
  *,
  headers: dict[str, str] | None = None,
  timeout: float = 15.0,
) -> bytes:
  req_headers = {"User-Agent": _HTTP_USER_AGENT}
  if headers:
    req_headers.update(headers)
  req = urllib.request.Request(url, headers=req_headers)
  with urllib.request.urlopen(req, timeout=timeout) as resp:
    if requested := req_headers.get("Range"):
      length, _ = _check_range(resp.status, resp.headers.get("Content-Range", ""), requested)
      return bytes(resp.read(length))
    return bytes(resp.read())


def _modelscope_file_url(repo_id: str, revision: str, filename: str) -> str:
  rev_q = urllib.parse.quote(revision, safe="")
  file_q = urllib.parse.quote(filename.lstrip("/"), safe="/")
  return f"https://modelscope.cn/models/{repo_id}/resolve/{rev_q}/{file_q}"


def _fetch_modelscope_dir(
  repo_id: str,
  revision: str,
  root: str = "",
  *,
  timeout: float = 15.0,
) -> list[dict[str, Any]]:
  params = {"Revision": revision, "Recursive": "False"}
  if root:
    params["Root"] = root
  query = urllib.parse.urlencode(params)
  url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo/files?{query}"
  payload = json.loads(
    _http_get_bytes(url, headers=_modelscope_headers(), timeout=timeout).decode("utf-8")
  )
  data = payload.get("Data") if isinstance(payload, dict) else None
  files = data.get("Files") if isinstance(data, dict) else None
  if not isinstance(files, list):
    msg = payload.get("Message") if isinstance(payload, dict) else None
    raise OSError(f"Unexpected ModelScope file list response for '{repo_id}': {msg or payload}")
  return [entry for entry in files if isinstance(entry, dict)]


def _list_modelscope_files(
  repo_id: str,
  revision: str,
  *,
  timeout: float = 15.0,
) -> frozenset[str]:
  root_entries = _fetch_modelscope_dir(repo_id, revision, timeout=timeout)
  file_paths: list[str] = []
  subdirs: list[str] = []
  for entry in root_entries:
    rel = str(entry.get("Path") or entry.get("Name") or "").lstrip("/")
    if not rel:
      continue
    if entry.get("Type") == "tree":
      subdirs.append(rel)
    else:
      file_paths.append(rel)

  # For Diffusers pipelines, expand 1-level component subdirectories (e.g. transformer/, vae/).
  if "model_index.json" in file_paths and subdirs:
    workers = min(_MAX_FALLBACK_SHARD_WORKERS, len(subdirs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
      futs = [
        pool.submit(_fetch_modelscope_dir, repo_id, revision, sub, timeout=timeout)
        for sub in subdirs
      ]
      for fut in concurrent.futures.as_completed(futs):
        try:
          children = fut.result()
        except (OSError, ValueError):
          continue
        for child in children:
          if child.get("Type") == "tree":
            continue
          rel = str(child.get("Path") or child.get("Name") or "").lstrip("/")
          if rel:
            file_paths.append(rel)
  return frozenset(file_paths)


def materialize_modelscope_config_dir(
  probe: RepoProbeResult,
  target_dir: Path,
  *,
  include_python: bool = False,
  timeout: float = 15.0,
) -> Path:
  """Downloads only tiny config/code files (zero weights) from ModelScope into `target_dir`."""
  rev = probe.revision or "master"
  target_dir.mkdir(parents=True, exist_ok=True)
  suffixes = (".json", ".py") if include_python else (".json",)
  for rel in sorted(probe.files):
    if "/" in rel or not rel.endswith(suffixes) or rel.endswith(".safetensors.index.json"):
      continue
    raw = _http_get_bytes(
      _modelscope_file_url(probe.source, rev, rel),
      headers=_modelscope_headers(),
      timeout=timeout,
    )
    (target_dir / rel).write_bytes(raw)
  return target_dir


def _missing_model_type_keys(raw_cfg: dict[str, Any]) -> tuple[str, ...]:
  """Returns sorted root config keys when config.json looks like a standalone custom non-HF config."""
  if (
    "model_type" in raw_cfg
    or "auto_map" in raw_cfg
    or "architectures" in raw_cfg
    or any(
      k in raw_cfg
      for k in ("text_config", "vision_config", "audio_config", "vlm_config", "encoder", "decoder")
    )
  ):
    return ()
  return tuple(sorted(str(k) for k in raw_cfg)[:12])


def resolve_local_dir(model_source: str | Path) -> Path | None:
  """Returns the enclosing local directory for a directory or config file path."""
  raw = str(model_source)
  if raw.startswith(("http://", "https://")) or raw.lower().startswith("modelscope:"):
    return None
  path = Path(raw).expanduser()
  if path.is_dir():
    return path
  if path.is_file():
    return path.parent
  return None


def _resolve_hf_revision(repo_id: str) -> str | None:
  """Keep discovery, config and headers on one commit for the lifetime of a trace."""
  from transformers.utils import hub

  session = _ACTIVE_REPO_SESSION.get()
  if session is not None and repo_id in session.revisions:
    return session.revisions[repo_id]
  resolve = getattr(hub, "resolve_revision", None)
  resolved = resolve(repo_id, token=resolve_hf_token()) if resolve else None
  revision = getattr(resolved, "resolved", None)
  if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
    revision = None
  if session is not None:
    session.revisions[repo_id] = revision
  return revision


def _probe_cache_key(model_source: str | Path) -> str:
  local_dir = resolve_local_dir(model_source)
  if local_dir is not None:
    return f"local:{local_dir.resolve()}"
  ms_parsed = parse_modelscope_source(model_source)
  if ms_parsed is not None:
    return f"ms:{ms_parsed[0]}@{ms_parsed[1]}"
  return f"hf:{str(model_source).strip()}"


def read_repo_json(
  probe: RepoProbeResult,
  filename: str,
  *,
  timeout: float = 15.0,
) -> dict[str, Any] | None:
  """Read an object-valued repository manifest."""
  raw = _read_manifest(probe, filename, timeout=timeout)
  return raw if isinstance(raw, dict) else None


def _read_manifest(
  probe: RepoProbeResult, filename: str, *, timeout: float = 15.0
) -> dict[str, Any] | list[Any] | None:
  if filename not in probe.files:
    return None
  session = _ACTIVE_REPO_SESSION.get()
  cache_key = (probe.hub, probe.source, probe.revision, filename)
  if session is not None and cache_key in session.json_files:
    cached = session.json_files[cache_key]
    return copy.deepcopy(cached) if cached is not None else None

  parse = read_json_unique if filename.endswith(".safetensors.index.json") else json.loads
  if probe.local_dir is not None:
    raw = parse((probe.local_dir / filename).read_bytes())
  elif probe.hub == "modelscope":
    url = _modelscope_file_url(probe.source, probe.revision or "master", filename)
    raw = parse(_http_get_bytes(url, headers=_modelscope_headers(), timeout=timeout))
  else:
    local_path = hf_hub_download(
      repo_id=probe.source, filename=filename, token=resolve_hf_token(), revision=probe.revision
    )
    _ = timeout
    raw = parse(Path(local_path).read_bytes())
  result = raw if isinstance(raw, (dict, list)) else None
  if session is not None:
    session.json_files[cache_key] = copy.deepcopy(result) if result is not None else None
  return result


@dataclass(frozen=True)
class SentencePooling:
  mode: Literal["cls_token", "lasttoken"]
  width: int
  normalize: bool


def read_sentence_pooling(probe: RepoProbeResult) -> SentencePooling:
  """Interpret a supported declarative pipeline without importing repository modules."""
  modules = _read_manifest(probe, "modules.json")
  if not isinstance(modules, list) or len(modules) not in (2, 3):
    raise ValueError("Unsupported sentence pipeline in modules.json.")
  for idx, kind in enumerate(("Transformer", "Pooling", "Normalize")[: len(modules)]):
    spec = modules[idx]
    if (
      not isinstance(spec, dict)
      or spec.get("idx") != idx
      or spec.get("type") != f"sentence_transformers.models.{kind}"
      or spec.get("path") != (f"{idx}_{kind}" if idx else "")
    ):
      raise ValueError(f"Unsupported modules.json stage {idx}.")
  cfg = read_repo_json(probe, "1_Pooling/config.json")
  if cfg is None:
    raise ValueError("Missing 1_Pooling/config.json.")
  width = _opt_int(cfg.get("word_embedding_dimension"))
  if width is None or width <= 0:
    raise ValueError("Invalid pooling word_embedding_dimension.")
  flags = []
  for key, value in cfg.items():
    if key.startswith("pooling_mode_"):
      if not isinstance(value, bool):
        raise ValueError(f"Invalid pooling flag {key}.")
      if value:
        flags.append(key.removeprefix("pooling_mode_"))
  if flags not in (["cls_token"], ["lasttoken"]) or cfg.get("include_prompt", True) is not True:
    raise ValueError("Unsupported or ambiguous pooling policy.")
  return SentencePooling(flags[0], width, len(modules) == 3)


def probe_repository(
  model_source: str | Path,
  *,
  timeout: float = 15.0,
) -> RepoProbeResult:
  """Lists repository manifest files and classifies repository kind without downloading weights."""
  session = _ACTIVE_REPO_SESSION.get()
  cache_key = _probe_cache_key(model_source) if session is not None else None
  if session is not None and cache_key is not None and cache_key in session.probes:
    return session.probes[cache_key]
  result = _probe_repository_uncached(model_source, timeout=timeout)
  if session is not None and cache_key is not None:
    session.probes[cache_key] = result
  return result


def _probe_repository_uncached(
  model_source: str | Path,
  *,
  timeout: float = 15.0,
) -> RepoProbeResult:
  local_dir = resolve_local_dir(model_source)
  if local_dir is not None:
    root_files = [p.name for p in local_dir.iterdir() if p.is_file()]
    kind = classify_repo_files(frozenset(root_files))
    file_entries = list(root_files)
    if "modules.json" in root_files and (local_dir / "1_Pooling/config.json").is_file():
      file_entries.append("1_Pooling/config.json")
    diffusers_components: dict[str, str] = {}
    pipeline_class: str | None = None
    if kind == "diffusers":
      for sub in local_dir.iterdir():
        if sub.is_dir():
          for child in sub.iterdir():
            if child.is_file():
              file_entries.append(f"{sub.name}/{child.name}")
      raw_index = json.loads((local_dir / "model_index.json").read_text(encoding="utf-8"))
      if isinstance(raw_index, dict):
        diffusers_components = parse_diffusers_components(raw_index)
        raw_cls = raw_index.get("_class_name")
        if isinstance(raw_cls, str) and raw_cls:
          pipeline_class = raw_cls
    files = frozenset(file_entries)
    lerobot_policy_type: str | None = None
    jax_only = False
    missing_mt_keys: tuple[str, ...] = ()
    if kind == "transformers" and (local_dir / "config.json").is_file():
      try:
        raw_cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
      except (OSError, ValueError):
        raw_cfg = None
      if isinstance(raw_cfg, dict):
        pol = is_lerobot_config_dict(raw_cfg)
        if pol is not None:
          kind = "lerobot"
          lerobot_policy_type = pol
          pipeline_class = f"lerobot.{pol}"
        elif is_jax_only_repo(files, raw_cfg):
          kind = "unknown"
          jax_only = True
        else:
          missing_mt_keys = _missing_model_type_keys(raw_cfg)
    elif kind == "unknown" and is_jax_only_repo(files):
      jax_only = True
    return RepoProbeResult(
      repo_kind=kind,
      source=str(local_dir),
      is_local=True,
      local_dir=local_dir,
      files=files,
      hub="local",
      pipeline_class=pipeline_class,
      diffusers_components=diffusers_components,
      lerobot_policy_type=lerobot_policy_type,
      is_jax_only=jax_only,
      missing_model_type_keys=missing_mt_keys,
    )

  ms_parsed = parse_modelscope_source(model_source)
  if ms_parsed is not None:
    repo_id, revision = ms_parsed
    hub: RepoHub = "modelscope"
    repo_files = _list_modelscope_files(repo_id, revision, timeout=timeout)
  else:
    repo_id = str(model_source)
    revision = _resolve_hf_revision(repo_id)
    hub = "huggingface"
    api = HfApi(token=resolve_hf_token())
    repo_files = frozenset(api.list_repo_files(repo_id, revision=revision))

  kind = classify_repo_files(repo_files)
  probe = RepoProbeResult(
    repo_kind=kind,
    source=repo_id,
    is_local=False,
    local_dir=None,
    files=repo_files,
    hub=hub,
    revision=revision,
  )
  if kind == "diffusers":
    raw_index = read_repo_json(probe, "model_index.json", timeout=timeout)
    if raw_index is not None:
      raw_cls = raw_index.get("_class_name")
      pipeline_class = raw_cls if isinstance(raw_cls, str) and raw_cls else None
      return RepoProbeResult(
        repo_kind=kind,
        source=repo_id,
        is_local=False,
        local_dir=None,
        files=repo_files,
        hub=hub,
        revision=revision,
        pipeline_class=pipeline_class,
        diffusers_components=parse_diffusers_components(raw_index),
      )
  elif kind == "transformers":
    try:
      raw_cfg = read_repo_json(probe, "config.json", timeout=timeout)
    except (HfHubHTTPError, OSError, ValueError):
      raw_cfg = None
    if isinstance(raw_cfg, dict):
      pol = is_lerobot_config_dict(raw_cfg)
      if pol is not None:
        return RepoProbeResult(
          repo_kind="lerobot",
          source=repo_id,
          is_local=False,
          local_dir=None,
          files=repo_files,
          hub=hub,
          revision=revision,
          pipeline_class=f"lerobot.{pol}",
          lerobot_policy_type=pol,
        )
      if is_jax_only_repo(repo_files, raw_cfg):
        return RepoProbeResult(
          repo_kind="unknown",
          source=repo_id,
          is_local=False,
          local_dir=None,
          files=repo_files,
          hub=hub,
          revision=revision,
          is_jax_only=True,
        )
      missing_mt_keys = _missing_model_type_keys(raw_cfg)
      if missing_mt_keys:
        return RepoProbeResult(
          repo_kind=kind,
          source=repo_id,
          is_local=False,
          local_dir=None,
          files=repo_files,
          hub=hub,
          revision=revision,
          missing_model_type_keys=missing_mt_keys,
        )
  elif kind == "unknown" and is_jax_only_repo(repo_files):
    return RepoProbeResult(
      repo_kind="unknown",
      source=repo_id,
      is_local=False,
      local_dir=None,
      files=repo_files,
      hub=hub,
      revision=revision,
      is_jax_only=True,
    )
  return probe


def format_missing_diffusers_error(probe: RepoProbeResult) -> str:
  """Builds an actionable error message when a Diffusers pipeline is traced without [diffusers]."""
  header = f"'{probe.source}' is a Diffusers multi-component pipeline (model_index.json)"
  if probe.pipeline_class:
    header += f" [{probe.pipeline_class}]"
  hint = (
    "Install the optional diffusers extra to trace it: "
    "`uv pip install 'llm-dag-tracer[diffusers]'` (or `pip install 'llm-dag-tracer[diffusers]'`)."
  )
  if probe.diffusers_components:
    comps = ", ".join(f"{name} ({cls})" for name, cls in probe.diffusers_components.items())
    return f"{header}. Discovered components: {comps}. {hint}"
  return f"{header}. {hint}"


def format_missing_lerobot_error(probe: RepoProbeResult) -> str:
  """Builds an actionable error message when a LeRobot policy is traced without [lerobot]."""
  pol = f" (type='{probe.lerobot_policy_type}')" if probe.lerobot_policy_type else ""
  return (
    f"'{probe.source}' is a LeRobot PyTorch robot policy repository{pol}. "
    "Install the optional lerobot extra to trace it: "
    "`uv pip install 'llm-dag-tracer[lerobot]'` (or `pip install 'llm-dag-tracer[lerobot]'`)."
  )


def format_unsupported_repo_error(probe: RepoProbeResult) -> str:
  """Builds an actionable error message when a repo is not directly traceable as transformers."""
  if probe.repo_kind == "diffusers":
    return format_missing_diffusers_error(probe)
  if probe.repo_kind == "lerobot":
    return format_missing_lerobot_error(probe)
  if probe.is_jax_only:
    return (
      f"'{probe.source}' is a JAX/Flax/Orbax-only repository (no PyTorch weights or Hugging Face "
      "transformers `model_type` / LeRobot policy `type`). PyTorch `torch.export` tracing is "
      "unsupported for JAX-only repos (e.g. native OpenPI JAX, Octo); use a PyTorch `lerobot` "
      "or `transformers` port instead (e.g. `lerobot/pi0_base`, `lerobot/pi05_base`)."
    )
  if probe.missing_model_type_keys:
    keys_preview = ", ".join(probe.missing_model_type_keys[:8])
    src_hint = f"modelscope:{probe.source}" if probe.hub == "modelscope" else probe.source
    return (
      f"'{probe.source}' has a standalone custom config.json without a Hugging Face "
      f"`model_type` key (also not a Diffusers `model_index.json` pipeline or LeRobot policy; "
      f"keys include: {keys_preview}). "
      "If the PyTorch modeling code lives in an external repository, instantiate the `nn.Module` "
      f"on `meta` and call `llm_dag_tracer.trace_nn_module(..., checkpoint_source='{src_hint}')` "
      "for full FX tracing, FLOPs, and zero-weight safetensors header auditing."
    )
  if probe.repo_kind == "gguf":
    gguf_files = sorted(f for f in probe.files if f.lower().endswith(".gguf"))
    preview = ", ".join(gguf_files[:4])
    return (
      f"'{probe.source}' is a GGUF-only repository ({preview}) without a Hugging Face config.json."
    )
  if probe.repo_kind == "peft_adapter":
    return f"'{probe.source}' is a PEFT adapter repository (adapter_config.json) without a root config.json."
  return f"'{probe.source}' does not contain a recognizable Hugging Face config.json."


def header_inventory_sha256(tensors: dict[str, _RawTensorHeader]) -> str | None:
  """Fingerprint observed geometry independently of paths, offsets and shard order."""
  digest = hashlib.sha256()
  for name, hdr in sorted(tensors.items()):
    record = json.dumps([name, hdr.dtype, hdr.shape, hdr.nbytes], separators=(",", ":"))
    digest.update((record + "\n").encode())
  return digest.hexdigest() if tensors else None


def _parse_safetensors_header_bytes(
  header_bytes: bytes,
  *,
  shard_name: str,
  label: str,
) -> tuple[dict[str, _RawTensorHeader], dict[str, str]]:
  parsed = read_json_unique(header_bytes.decode("utf-8"))
  if not isinstance(parsed, dict):
    raise TypeError(f"Safetensors header in '{label}' must be a JSON object.")

  metadata: dict[str, str] = {}
  raw_meta = parsed.get("__metadata__")
  if isinstance(raw_meta, dict):
    metadata = {str(k): str(v) for k, v in raw_meta.items()}

  tensors: dict[str, _RawTensorHeader] = {}
  spans = []
  for name, info in parsed.items():
    if name == "__metadata__":
      continue
    if not name or not isinstance(info, dict):
      raise ValueError("invalid tensor entry")
    offsets = info.get("data_offsets")
    shape = info.get("shape")
    dtype = info.get("dtype")
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
      raise ValueError(f"invalid shape for {name}")
    if not isinstance(dtype, str) or not dtype:
      raise ValueError(f"invalid dtype for {name}")
    if (
      not isinstance(offsets, list)
      or len(offsets) != 2
      or any(type(o) is not int for o in offsets)
      or not 0 <= offsets[0] <= offsets[1] < 2**64
    ):
      raise ValueError(f"invalid offsets for {name}")
    spans.append(tuple(offsets))
    nbytes = offsets[1] - offsets[0]
    tensors[name] = _RawTensorHeader(
      dtype=normalize_safetensors_dtype(dtype),
      shape=[int(d) for d in shape],
      nbytes=nbytes,
      shard=shard_name,
    )
  cursor = 0
  for start, end in sorted(spans):
    if start != cursor:
      raise ValueError("noncontiguous tensor offsets")
    cursor = end
  return tensors, metadata


def _read_remote_safetensors_header(
  probe: RepoProbeResult, rel_path: str, *, timeout: float = 20.0
) -> tuple[dict[str, _RawTensorHeader], dict[str, str]]:
  """Request only the length and JSON. The Hub metadata helper prefetches 100 KB."""
  file_size: int | None = None

  def read(start: int, size: int) -> bytes:
    nonlocal file_size
    requested = f"bytes={start}-{start + size - 1}"
    if probe.hub == "modelscope":
      url = _modelscope_file_url(probe.source, probe.revision or "master", rel_path)
      data = _http_get_bytes(
        url, headers=_modelscope_headers({"Range": requested}), timeout=timeout
      )
    else:
      from huggingface_hub import hf_hub_url
      from huggingface_hub.utils import build_hf_headers, get_session

      try:
        from huggingface_hub.utils import httpx
      except ImportError:  # Hub 1.x used the original httpx package.
        from importlib import import_module

        httpx = import_module("httpx")

      url = hf_hub_url(probe.source, rel_path, revision=probe.revision)
      headers = build_hf_headers(token=resolve_hf_token())
      headers.update({"Range": requested, "Accept-Encoding": "identity"})
      try:
        with get_session().stream("GET", url, headers=headers, timeout=timeout) as response:
          _, total = _check_range(
            response.status_code, response.headers.get("Content-Range", ""), requested
          )
          if total is not None:
            if file_size is not None and total != file_size:
              raise ValueError(f"Safetensors file size changed for {rel_path}")
            file_size = total
          buf = bytearray()
          for chunk in response.iter_raw():
            if len(buf) + len(chunk) > size:
              raise ValueError("Oversized Safetensors range response")
            buf.extend(chunk)
          data = bytes(buf)
      except httpx.RequestError as exc:
        raise OSError(f"Safetensors request failed for {rel_path}") from exc
    if len(data) != size:
      raise ValueError(f"Truncated Safetensors range {requested}")
    return data

  (length,) = struct.unpack("<Q", read(0, 8))
  if not 0 < length <= _MAX_SAFETENSORS_HEADER_BYTES:
    raise ValueError(f"Invalid safetensors header length {length} in '{rel_path}'.")
  tensors, metadata = _parse_safetensors_header_bytes(
    read(8, length), shard_name=Path(rel_path).name, label=f"{probe.source}/{rel_path}"
  )
  if file_size is not None and 8 + length + sum(t.nbytes for t in tensors.values()) != file_size:
    raise ValueError(f"Safetensors offsets disagree with file size for {rel_path}")
  return tensors, metadata


def read_local_safetensors_header(
  path: Path,
  *,
  sha256: str | None = None,
) -> tuple[dict[str, _RawTensorHeader], dict[str, str]]:
  """Reads ONLY the JSON header prefix of a local .safetensors file (never weight bytes)."""
  file_size = path.stat().st_size
  if file_size < 8:
    raise ValueError(f"Safetensors file '{path}' is too small ({file_size} bytes).")
  with path.open("rb", buffering=0) as fh:
    (header_len,) = struct.unpack("<Q", fh.read(8))
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
      raise ValueError(
        f"Invalid safetensors header length {header_len} in '{path}' (file_size={file_size})."
      )
    header_bytes = fh.read(header_len)
  if sha256 is not None and hashlib.sha256(header_bytes).hexdigest() != sha256:
    raise ValueError(f"wrong shard digest for {path.name}")
  return _parse_safetensors_header_bytes(header_bytes, shard_name=path.name, label=str(path))


def _parse_index_total_size(raw_meta: Any) -> int | None:
  if not isinstance(raw_meta, dict):
    return None
  val = raw_meta.get("total_size")
  if isinstance(val, bool):
    return None
  if isinstance(val, int) and val >= 0:
    return val
  if isinstance(val, str) and val.isdecimal():
    return int(val)
  return None


_INDEX_PRIORITY: tuple[str, ...] = (
  "diffusion_pytorch_model.safetensors.index.json",
  "model.safetensors.index.json",
  "diffusion_pytorch_model.bf16.safetensors.index.json",
  "diffusion_pytorch_model.fp16.safetensors.index.json",
  "model.bf16.safetensors.index.json",
  "model.fp16.safetensors.index.json",
)

_SINGLE_SAFETENSORS_PRIORITY: tuple[str, ...] = (
  "diffusion_pytorch_model.safetensors",
  "model.safetensors",
  "diffusion_pytorch_model.bf16.safetensors",
  "diffusion_pytorch_model.fp16.safetensors",
  "model.bf16.safetensors",
  "model.fp16.safetensors",
)


def _dir_entries(files: frozenset[str], subdir: str) -> frozenset[str]:
  """Returns basenames directly inside `subdir` (or repo root when `subdir == ''`)."""
  clean = subdir.strip("/")
  if not clean:
    return frozenset(name for name in files if "/" not in name)
  prefix = f"{clean}/"
  return frozenset(
    name.removeprefix(prefix)
    for name in files
    if name.startswith(prefix) and "/" not in name.removeprefix(prefix)
  )


def _select_index_file(files: frozenset[str], subdir: str = "") -> str | None:
  entries = _dir_entries(files, subdir)
  for cand in _INDEX_PRIORITY:
    if cand in entries:
      return cand
  matches = sorted(name for name in entries if name.endswith(".safetensors.index.json"))
  if len(matches) == 1:
    return matches[0]
  return None


def _select_single_safetensors_file(files: frozenset[str], subdir: str = "") -> str | None:
  entries = _dir_entries(files, subdir)
  for cand in _SINGLE_SAFETENSORS_PRIORITY:
    if cand in entries:
      return cand
  candidates = sorted(
    name
    for name in entries
    if name.endswith(".safetensors") and not name.startswith("adapter_model")
  )
  if len(candidates) == 1:
    return candidates[0]
  return None


def _indexed_members(weight_map: dict[str, str]) -> dict[str, set[str]]:
  """Check ownership before merging shards can obscure duplicate tensor names."""
  if not isinstance(weight_map, dict) or not weight_map:
    raise ValueError("invalid weight_map")
  members: dict[str, set[str]] = collections.defaultdict(set)
  for name, shard in weight_map.items():
    if (
      not name
      or not isinstance(shard, str)
      or Path(shard).name != shard
      or not shard.endswith(".safetensors")
      or "\\" in shard
    ):
      raise ValueError("invalid Safetensors shard")
    members[shard].add(name)
  return members


def read_indexed_safetensors(
  index_path: Path,
  *,
  rel_prefix: str = "",
  index_sha256: str | None = None,
  shard_digests: dict[str, str] | None = None,
  allow_partial: bool = False,
) -> _RawSafetensorsData:
  """Require every pinned shard unless sampling. Authenticate every present shard."""
  with index_path.open("rb") as index:
    data = index.read(_MAX_SAFETENSORS_HEADER_BYTES + 1)
  if len(data) > _MAX_SAFETENSORS_HEADER_BYTES:
    raise ValueError("oversized Safetensors index")
  if index_sha256 is not None and hashlib.sha256(data).hexdigest() != index_sha256:
    raise ValueError("wrong index digest")
  raw_index = read_json_unique(data)
  weight_map = raw_index.get("weight_map", {}) if isinstance(raw_index, dict) else {}
  members = _indexed_members(weight_map)
  metadata = raw_index.get("metadata", {})
  total = _parse_index_total_size(metadata)
  if shard_digests is not None and (
    not isinstance(metadata, dict) or ("total_size" in metadata and total is None)
  ):
    raise ValueError("invalid pinned index metadata.total_size")
  shard_names = sorted(members)
  if shard_digests is not None and set(shard_names) != shard_digests.keys():
    raise ValueError("wrong pinned shard set")
  tensors: dict[str, _RawTensorHeader] = {}
  format_meta: dict[str, str] = {}
  parsed_shards = 0
  parsed_shard_names: set[str] = set()
  files_loaded = [f"{rel_prefix}{index_path.name}"]
  for shard in shard_names:
    shard_path = index_path.parent / shard
    if not shard_path.is_file():
      if shard_digests is not None and not allow_partial:
        raise ValueError(f"missing shard {shard}")
      continue
    if shard_digests is None:
      shard_tensors, shard_meta = read_local_safetensors_header(shard_path)
    else:
      shard_tensors, shard_meta = read_local_safetensors_header(
        shard_path, sha256=shard_digests[shard]
      )
    if shard_tensors.keys() != members[shard]:
      raise ValueError(f"tensor names disagree with indexed shard {shard}")
    tensors.update(shard_tensors)
    if not format_meta and shard_meta:
      format_meta = shard_meta
    parsed_shards += 1
    parsed_shard_names.add(shard)
    files_loaded.append(f"{rel_prefix}{shard}")
  return _RawSafetensorsData(
    sharded=True,
    num_shards=len(shard_names),
    parsed_shards=parsed_shards,
    all_shards_parsed=bool(shard_names) and parsed_shards == len(shard_names),
    weight_map=weight_map,
    tensors=tensors,
    index_total_size=total,
    format_metadata=format_meta,
    files_loaded=files_loaded,
    parsed_shard_names=parsed_shard_names,
  )


def _load_local_safetensors(
  probe: RepoProbeResult, *, subdir: str = ""
) -> _RawSafetensorsData | None:
  local_dir = probe.local_dir
  if local_dir is None:
    return None
  clean_sub = subdir.strip("/")
  base_dir = local_dir / clean_sub if clean_sub else local_dir
  rel_prefix = f"{clean_sub}/" if clean_sub else ""
  if not base_dir.is_dir():
    return None

  index_name = _select_index_file(probe.files, clean_sub)
  if index_name is not None:
    return read_indexed_safetensors(base_dir / index_name, rel_prefix=rel_prefix)

  single = _select_single_safetensors_file(probe.files, clean_sub)
  if single is None:
    return None
  tensors, format_meta = read_local_safetensors_header(base_dir / single)
  return _RawSafetensorsData(
    sharded=False,
    num_shards=1,
    parsed_shards=1,
    all_shards_parsed=True,
    weight_map={name: single for name in tensors},
    tensors=tensors,
    index_total_size=None,
    format_metadata=format_meta,
    files_loaded=[f"{rel_prefix}{single}"],
    parsed_shard_names={single},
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


def _fetch_remote_shards(
  probe: RepoProbeResult,
  target_shards: list[str],
  *,
  members: dict[str, set[str]],
  clean_sub: str = "",
  timeout: float = 20.0,
) -> tuple[dict[str, _RawTensorHeader], dict[str, str], set[str]]:
  rel_prefix = f"{clean_sub}/" if clean_sub else ""

  def _fetch_shard(shard: str) -> tuple[str, dict[str, _RawTensorHeader], dict[str, str]]:
    st, sm = _read_remote_safetensors_header(probe, f"{rel_prefix}{shard}", timeout=timeout)
    return shard, st, sm

  tensors: dict[str, _RawTensorHeader] = {}
  format_meta: dict[str, str] = {}
  parsed_names: set[str] = set()
  if not target_shards:
    return tensors, format_meta, parsed_names

  workers = min(_MAX_FALLBACK_SHARD_WORKERS, max(1, len(target_shards)))
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    futures = [pool.submit(_fetch_shard, shard) for shard in target_shards]
    for fut in concurrent.futures.as_completed(futures):
      try:
        shard_name, shard_tensors, shard_meta = fut.result()
      except (HfHubHTTPError, SafetensorsParsingError, OSError, ValueError) as exc:
        _LOG.debug("Skipping shard header fetch failure for %s: %s", probe.source, exc)
        continue
      if shard_tensors.keys() != members[shard_name]:
        raise ValueError(f"tensor names disagree with indexed shard {shard_name}")
      tensors.update(shard_tensors)
      if not format_meta and shard_meta:
        format_meta = shard_meta
      parsed_names.add(shard_name)
  return tensors, format_meta, parsed_names


def _load_remote_safetensors(
  probe: RepoProbeResult,
  *,
  candidate_keys: set[str],
  subdir: str = "",
  all_shards: bool = False,
  timeout: float = 20.0,
) -> _RawSafetensorsData | None:
  is_ms = probe.hub == "modelscope"
  api = None if is_ms else HfApi(token=resolve_hf_token())
  clean_sub = subdir.strip("/")
  rel_prefix = f"{clean_sub}/" if clean_sub else ""
  index_name = _select_index_file(probe.files, clean_sub)
  if index_name is not None:
    rel_index = f"{rel_prefix}{index_name}"
    raw_index = read_repo_json(probe, rel_index, timeout=timeout)
    if raw_index is None:
      return None
    weight_map = raw_index.get("weight_map", {})
    members = _indexed_members(weight_map)
    all_shard_names = sorted(members)
    # The aggregate endpoint serves main only, even if discovery resolved a commit.
    if (
      api is not None
      and probe.revision is None
      and not clean_sub
      and index_name == "model.safetensors.index.json"
    ):
      try:
        repo_meta = api.get_sharded_safetensors_metadata(probe.source, timeout=timeout)
      except (HfHubHTTPError, SafetensorsParsingError, OSError, ValueError) as exc:
        _LOG.debug("Falling back to individual shard headers for %s (%s)", probe.source, exc)
      else:
        # The Hub synthesizes its weight_map from the headers, so compare to the index.
        if repo_meta.files_metadata.keys() != members.keys():
          raise ValueError("header set disagrees with indexed shards")
        tensors: dict[str, _RawTensorHeader] = {}
        format_meta: dict[str, str] = {}
        for shard_name, file_meta in repo_meta.files_metadata.items():
          shard_tensors, shard_meta = _convert_hf_file_metadata(shard_name, file_meta)
          if shard_tensors.keys() != members[shard_name]:
            raise ValueError(f"tensor names disagree with indexed shard {shard_name}")
          tensors.update(shard_tensors)
          if not format_meta and shard_meta:
            format_meta = shard_meta
        return _RawSafetensorsData(
          sharded=True,
          num_shards=len(members),
          parsed_shards=len(members),
          all_shards_parsed=True,
          weight_map=weight_map,
          tensors=tensors,
          index_total_size=_parse_index_total_size(raw_index.get("metadata")),
          format_metadata=format_meta,
          files_loaded=[rel_index],
          parsed_shard_names=set(members),
        )
    if all_shards or len(all_shard_names) <= 8:
      target_shards = all_shard_names
    else:
      needed = {weight_map[k] for k in candidate_keys if k in weight_map}
      if all_shard_names:
        needed.add(all_shard_names[0])
        needed.add(all_shard_names[-1])
      target_shards = sorted(needed)

    tensors, format_meta, parsed_names = _fetch_remote_shards(
      probe, target_shards, members=members, clean_sub=clean_sub, timeout=timeout
    )
    return _RawSafetensorsData(
      sharded=True,
      num_shards=len(all_shard_names),
      parsed_shards=len(parsed_names),
      all_shards_parsed=bool(all_shard_names) and len(parsed_names) == len(all_shard_names),
      weight_map=weight_map,
      tensors=tensors,
      index_total_size=_parse_index_total_size(raw_index.get("metadata")),
      format_metadata=format_meta,
      files_loaded=[rel_index],
      parsed_shard_names=parsed_names,
    )

  single = _select_single_safetensors_file(probe.files, clean_sub)
  if single is None:
    return None
  rel_single = f"{rel_prefix}{single}"
  tensors, format_meta = _read_remote_safetensors_header(probe, rel_single, timeout=timeout)
  return _RawSafetensorsData(
    sharded=False,
    num_shards=1,
    parsed_shards=1,
    all_shards_parsed=True,
    weight_map={name: single for name in tensors},
    tensors=tensors,
    index_total_size=None,
    format_metadata=format_meta,
    files_loaded=[rel_single],
    parsed_shard_names={single},
  )


def _is_quant_aux_key(key: str) -> bool:
  return key.endswith(_QUANT_AUX_SUFFIXES) or any(tok in key for tok in _QUANT_AUX_TOKENS)


def _quant_aux_storage(raw: _RawSafetensorsData, keys: set[str]) -> tuple[int | None, int | None]:
  # An index can identify the scales but cannot establish their shapes or storage.
  if not raw.all_shards_parsed or not keys.issubset(raw.tensors):
    return None, None
  return (
    sum(math.prod(raw.tensors[key].shape) for key in keys),
    sum(raw.tensors[key].nbytes for key in keys),
  )


def _original_fqns(fqn: str, folding: LayerFoldingInfo) -> list[str]:
  if not folding.folded:
    return [fqn]
  seg = find_folded_layer_segment(fqn)
  if seg is None:
    return [fqn]
  prefix, idx, token, seg_end = seg
  indices = lookup_folded_origins(folding, token, idx, namespace=fqn.replace(".", "/"))
  return [f"{prefix}{i}{fqn[seg_end:]}" for i in indices]


def _remap_folded_fqn(fqn: str, folding: LayerFoldingInfo) -> str:
  return _original_fqns(fqn, folding)[0]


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


_LEGACY_SUBMODULE_RENAMES: tuple[tuple[str, str], ...] = (
  ("encoder.encoder_seanet.", "encoder."),
  ("encoder.encoder_transformer.", "encoder_transformer."),
  ("encoder.downsample.", "downsample."),
  ("decoder.decoder_seanet.", "decoder."),
  ("decoder.decoder_transformer.", "decoder_transformer."),
  ("decoder.upsample.", "upsample."),
  (".vision_tower.", ".vision_tower.vision_model."),
)

# Inverse mapping from native transformers Florence2Model keys to legacy vendored
# Microsoft Florence-2 checkpoints (e.g. lerobot/xvla-base, microsoft/Florence-2-*).
_LEGACY_FLORENCE2_KEY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
  (re.compile(r"(vision_tower\.convs\.\d+)\.conv\."), r"\1.proj."),
  (
    re.compile(
      r"(vision_tower\.blocks\.\d+\.\d+\.(?:spatial_block|channel_block)\.(?:conv1|conv2))\."
    ),
    r"\1.fn.dw.",
  ),
  (
    re.compile(r"(vision_tower\.blocks\.\d+\.\d+\.spatial_block)\.norm1\."),
    r"\1.window_attn.norm.",
  ),
  (
    re.compile(r"(vision_tower\.blocks\.\d+\.\d+\.channel_block)\.norm1\."),
    r"\1.channel_attn.norm.",
  ),
  (
    re.compile(
      r"(vision_tower\.blocks\.\d+\.\d+\.(?:spatial_block|channel_block)\.(?:window_attn|channel_attn))\."
    ),
    r"\1.fn.",
  ),
  (
    re.compile(r"(vision_tower\.blocks\.\d+\.\d+\.(?:spatial_block|channel_block))\.norm2\."),
    r"\1.ffn.norm.",
  ),
  (
    re.compile(r"(vision_tower\.blocks\.\d+\.\d+\.(?:spatial_block|channel_block)\.ffn)\."),
    r"\1.fn.net.",
  ),
  (re.compile(r"multi_modal_projector\.image_projection\.weight$"), "image_projection"),
  (re.compile(r"multi_modal_projector\.image_proj_norm\."), "image_proj_norm."),
  (re.compile(r"multi_modal_projector\.image_position_embed\."), "image_pos_embed."),
  (re.compile(r"multi_modal_projector\.visual_temporal_embed\."), "visual_temporal_embed."),
  (re.compile(r"language_model\.(encoder|decoder)\."), r"language_model.model.\1."),
  (re.compile(r"language_model\.shared\.weight$"), "language_model.model.shared.weight"),
)


def _expand_lookup_forms(fqn: str, prefix: str) -> list[str]:
  base_forms = [_apply_prefix(fqn, prefix)]
  if fqn.startswith("model.") and not prefix:
    base_forms.append(fqn.removeprefix("model."))
  elif fqn.startswith("model.") and prefix and not prefix.endswith("model."):
    base_forms.append(prefix + fqn.removeprefix("model."))
  # PyTorch parametrized weight_norm uses `.parametrizations.weight.original{0,1}`,
  # while legacy HF safetensors checkpoints (EnCodec, Wav2Vec2, MusicGen) store `.weight_{g,v}`.
  # Transformers v5 also nests Mimi codec submodules under `encoder.encoder_*` / `decoder.decoder_*`.
  expanded: list[str] = []
  for form in base_forms:
    expanded.append(form)
    for new_seg, old_seg in _LEGACY_SUBMODULE_RENAMES:
      if new_seg in form:
        expanded.append(form.replace(new_seg, old_seg, 1))
    if "vision_tower." in form or "multi_modal_projector." in form or "language_model." in form:
      for pattern, repl in _LEGACY_FLORENCE2_KEY_RULES:
        alt, count = pattern.subn(repl, form, count=1)
        if count:
          expanded.append(alt)
          break
    if ".parametrizations.weight.original0" in form:
      expanded.append(form.replace(".parametrizations.weight.original0", ".weight_g"))
    elif ".parametrizations.weight.original1" in form:
      expanded.append(form.replace(".parametrizations.weight.original1", ".weight_v"))
    elif form.endswith(".weight_g"):
      expanded.append(form.removesuffix(".weight_g") + ".parametrizations.weight.original0")
    elif form.endswith(".weight_v"):
      expanded.append(form.removesuffix(".weight_v") + ".parametrizations.weight.original1")
  return list(dict.fromkeys(expanded))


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
          or (
            "." in cand
            and f"{cand.rsplit('.', 1)[0]}.shard_0.{cand.rsplit('.', 1)[1]}" in all_ckpt_keys
          )
        ):
          matched = True
          break
      if matched:
        hits += 1
    if hits > best_hits:
      best_hits = hits
      best_prefix = prefix
  return best_prefix if best_hits > 0 else ""


def _alternate_storage_key(ir: GraphIR, name: str) -> str | None:
  if ir.model.model_type == "deepseek_v32" and ir.model.component == "text":
    # Transformers moved this projection into the selector without changing its axes.
    base, sep, part = name.rpartition(".self_attn.indexer.")
    if sep and part in ("selector.weights_proj.weight", "weights_proj.weight"):
      return (
        base + sep + ("selector." if part == "weights_proj.weight" else "") + "weights_proj.weight"
      )
  # The Granite conversion only renames these tensors. It never splits or transposes them.
  if ir.model.model_type not in ("granitemoe", "granitemoehybrid") or ir.model.component != "text":
    return None
  layer, sep, part = name.rpartition(".block_sparse_moe.")
  if not sep:
    return None
  original = {
    "experts.gate_up_proj": "input_linear.weight",
    "experts.down_proj": "output_linear.weight",
    "router.weight": "router.layer.weight",
  }.get(part)
  return layer + sep + original if original else None


def _build_candidate_key_hints(ir: GraphIR) -> set[str]:
  hints: set[str] = set()
  for w in ir.weights:
    if w.kind != "param":
      continue
    remapped = _remap_folded_fqn(w.fqn, ir.layer_folding)
    if ir.model.model_type == "mixtral" and ir.model.component == "text" and ".mlp." in remapped:
      legacy = remapped.replace(".mlp.", ".block_sparse_moe.")
      hints.add(legacy)
      hints.update(_candidate_unstacked_moe_keys(legacy))
    if original := _alternate_storage_key(ir, remapped):
      hints.add(original)
    for prefix in _COMPONENT_PREFIX_CANDIDATES:
      for cand in _expand_lookup_forms(remapped, prefix):
        hints.add(cand)
        hints.update(_candidate_packed_keys(cand))
        hints.update(_candidate_unstacked_moe_keys(cand))
        if "." in cand:
          stem, leaf = cand.rsplit(".", 1)
          hints.add(f"{stem}.shard_0.{leaf}")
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
  model_type: str,
) -> tuple[str, str | None, list[int] | None, int | None]:
  for cand in _expand_lookup_forms(remapped_fqn, prefix):
    if cand in all_ckpt_keys:
      hdr = tensors.get(cand)
      if hdr is not None:
        status = "matched"
        if hdr.shape != w.shape:
          # Transformers conversion_mapping applies Transpose(1, 2) only to these
          # stacked experts. Equal element counts alone never justify a transpose.
          transposed = (
            model_type in ("qwen3_vl_moe", "qwen3_vl_moe_text")
            and cand.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj"))
            and len(w.shape) == 3
            and hdr.shape == [w.shape[0], w.shape[2], w.shape[1]]
          )
          packed = any(
            f"{cand}.quant_state.bitsandbytes__{fmt}" in all_ckpt_keys for fmt in ("nf4", "fp4")
          )
          status = "fused_or_packed" if transposed or packed else "shape_mismatch"
        return status, hdr.dtype, list(hdr.shape), hdr.nbytes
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
          dtype, total_b = _aggregate_moe_bytes(stem, ("down_proj.weight", "w2.weight"), tensors)
        else:
          hdr = tensors.get(moe_key)
          dtype = hdr.dtype if hdr else None
          total_b = None
        if dtype is None and moe_key in tensors:
          dtype = tensors[moe_key].dtype
        return "fused_or_packed", dtype, None, total_b

    if "." in cand:
      stem, leaf = cand.rsplit(".", 1)
      shard0_key = f"{stem}.shard_0.{leaf}"
      if shard0_key in all_ckpt_keys:
        shard_pat = re.compile(rf"^{re.escape(stem)}\.shard_(\d+)\.{re.escape(leaf)}$")
        shard_keys = [k for k in all_ckpt_keys if shard_pat.match(k)]
        dtype: str | None = None
        total_b = 0
        all_present = True
        for k in shard_keys:
          hdr = tensors.get(k)
          if hdr is None:
            all_present = False
          else:
            if dtype is None:
              dtype = hdr.dtype
            total_b += hdr.nbytes
        return (
          "fused_or_packed",
          dtype,
          None,
          (total_b if all_present and dtype is not None else None),
        )

  # A checkpoint may retain either side of the same upstream Parameter.
  for alias in w.tied_aliases:
    if alias == w.fqn:
      continue
    for cand in _expand_lookup_forms(alias, prefix):
      hdr = tensors.get(cand)
      if hdr is not None:
        status = "tied" if hdr.shape == w.shape else "shape_mismatch"
        return status, hdr.dtype, list(hdr.shape), hdr.nbytes
      if cand in all_ckpt_keys:
        return "tied", None, None, None

  return "missing", None, None, None


def _prefix_group_label(key: str) -> str:
  seg = find_folded_layer_segment(key)
  if seg is not None:
    return key[: seg[3]]
  parts = key.split(".")
  return ".".join(parts[:2]) if len(parts) >= 2 else parts[0]


def audit_safetensors_against_ir(
  raw: _RawSafetensorsData,
  ir: GraphIR,
) -> SafetensorsAudit:
  """Cross-checks parsed safetensors header metadata against traced GraphIR weights in place."""
  all_ckpt_keys = set(raw.weight_map.keys()) | set(raw.tensors.keys())
  param_weights = [w for w in ir.weights if w.kind == "param"]
  # A secondary tower may retain its original layers even in a folded graph.
  unfolded = {
    seg[0]
    for w in param_weights
    if (seg := find_folded_layer_segment(w.fqn)) and seg[1] >= ir.layer_folding.traced_num_layers
  }
  originals = {}
  # Transformers renames Nemotron H's backbone to model on load. Invert
  # only a uniform checkpoint namespace, leaving the top-level head alone.
  nemotron_backbone = (
    ir.model.model_type == "nemotron_h"
    and ir.model.component == "text"
    and any(k.startswith("backbone.") for k in all_ckpt_keys)
    and not any(k.startswith("model.") for k in all_ckpt_keys)
  )
  # Mixtral renames the whole MoE module before stacking the individual experts.
  mixtral_legacy = (
    ir.model.model_type == "mixtral"
    and ir.model.component == "text"
    and any(k.startswith("model.layers.") and ".block_sparse_moe." in k for k in all_ckpt_keys)
  )
  if mixtral_legacy and any(k.startswith("model.layers.") and ".mlp." in k for k in all_ckpt_keys):
    raise ValueError("ambiguous Mixtral checkpoint with both mlp and block_sparse_moe")
  for w in param_weights:
    seg = find_folded_layer_segment(w.fqn)
    originals[w.id] = (
      [w.fqn] if seg and seg[0] in unfolded else _original_fqns(w.fqn, ir.layer_folding)
    )
    if nemotron_backbone and w.fqn.startswith("model."):
      originals[w.id] = ["backbone." + k.removeprefix("model.") for k in originals[w.id]]
    if mixtral_legacy and ".mlp." in w.fqn:
      originals[w.id] = [k.replace(".mlp.", ".block_sparse_moe.") for k in originals[w.id]]
    if ".block_sparse_moe." in w.fqn or ".indexer." in w.fqn:
      for i, name in enumerate(originals[w.id]):
        original = _alternate_storage_key(ir, name)
        if original and original in all_ckpt_keys:
          if name in all_ckpt_keys:
            raise ValueError(f"ambiguous checkpoint names {name} and {original}")
          originals[w.id][i] = original
  remapped_pairs = [(w, originals[w.id][0]) for w in param_weights]
  prefix = _detect_checkpoint_prefix([rm for _, rm in remapped_pairs], all_ckpt_keys)

  matched_count = 0
  fused_count = 0
  tied_count = 0
  missing: list[str] = []
  lm_head_tied: bool | None = None
  coverage = WeightCoverage()
  verified_names: set[str] = set()

  for w, remapped in remapped_pairs:
    status, ck_dtype, ck_shape, ck_bytes = _match_single_weight(
      w, remapped, prefix, all_ckpt_keys, raw.tensors, ir.model.model_type
    )
    w.checkpoint_status = status  # type: ignore[assignment]
    w.checkpoint_dtype = ck_dtype
    w.checkpoint_shape = ck_shape
    w.checkpoint_bytes = ck_bytes

    # Keep the representative counts stable, and audit the other original
    # positions independently. Index entries never establish tensor geometry.
    for name in originals[w.id]:
      state, shape = status, ck_shape
      if name != remapped:
        state, _, shape, _ = _match_single_weight(
          w, name, prefix, all_ckpt_keys, raw.tensors, ir.model.model_type
        )
      coverage.expected += 1
      if state == "missing":
        coverage.missing.append(name)
      elif state == "shape_mismatch":
        coverage.shape_mismatches.append(name)
      elif state == "fused_or_packed":
        coverage.unverified_layout += 1
      elif shape is None:
        coverage.index_only += 1
      else:
        coverage.verified += 1
        identity = min([name, *w.tied_aliases])
        if identity not in verified_names:
          coverage.verified_params += w.numel
          verified_names.add(identity)

    if status == "matched":
      matched_count += 1
      if w.fqn.endswith(("lm_head.weight", "embed_out.weight")):
        lm_head_tied = any(n.endswith(_EMBEDDING_SUFFIXES) for n in w.tied_aliases)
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

  index_size_mismatch_ratio: float | None = None
  if raw.all_shards_parsed and raw.index_total_size is not None and total_bytes > 0:
    ratio = raw.index_total_size / total_bytes
    if abs(ratio - 1.0) > 0.01:
      index_size_mismatch_ratio = round(ratio, 6)

  # Classify quantization auxiliary tensors and extra layers (e.g. DeepSeek-V3 MTP layers.61).
  aux_keys = {k for k in all_ckpt_keys if _is_quant_aux_key(k)}
  aux_elements, aux_bytes = _quant_aux_storage(raw, aux_keys)
  extra_layers: set[int] = set()
  extra_prefix_counts: collections.Counter[str] = collections.Counter()
  extra_group_tensors: collections.Counter[tuple[int, str]] = collections.Counter()
  extra_group_dt_tensors: dict[tuple[int, str], collections.Counter[str]] = collections.defaultdict(
    collections.Counter
  )
  extra_group_dt_params: dict[tuple[int, str], collections.Counter[str]] = collections.defaultdict(
    collections.Counter
  )
  extra_group_dt_bytes: dict[tuple[int, str], collections.Counter[str]] = collections.defaultdict(
    collections.Counter
  )
  sample_extra: list[str] = []
  orig_layers = ir.layer_folding.original_num_layers

  # Determine expected layer block root prefix inside checkpoint (e.g. "model.layers." or "visual.blocks.").
  expected_layer_roots: set[str] = set()
  for _, remapped in remapped_pairs:
    for cand in _expand_lookup_forms(remapped, prefix):
      seg = find_folded_layer_segment(cand)
      if seg is not None:
        expected_layer_roots.add(seg[0])

  # Per-token upper bound handles dual-stream MMDiT (e.g. 19 joint + 38 single blocks).
  expected_count_by_token: dict[str, int] = {}
  for mapping in ir.layer_folding.mappings:
    if "|" in mapping.archetype and mapping.original_layer_indices:
      tok = mapping.archetype.split("|", 1)[0].rsplit("/", 1)[-1]
      expected_count_by_token[tok] = max(
        expected_count_by_token.get(tok, 0),
        max(mapping.original_layer_indices) + 1,
      )

  for key in sorted(all_ckpt_keys - aux_keys):
    if orig_layers > 0:
      seg = find_folded_layer_segment(key)
      if seg is not None:
        layer_root, layer_idx, token, _end = seg
        limit = expected_count_by_token.get(token, orig_layers)
        if layer_root in expected_layer_roots and layer_idx >= limit:
          extra_layers.add(layer_idx)
          grp_label = _prefix_group_label(key)
          extra_prefix_counts[grp_label] += 1
          grp_key = (layer_idx, grp_label)
          extra_group_tensors[grp_key] += 1
          hdr = raw.tensors.get(key)
          if hdr is not None:
            numel = 1 if not hdr.shape else math.prod(hdr.shape)
            extra_group_dt_tensors[grp_key][hdr.dtype] += 1
            extra_group_dt_params[grp_key][hdr.dtype] += numel
            extra_group_dt_bytes[grp_key][hdr.dtype] += hdr.nbytes
          if len(sample_extra) < _MAX_SAMPLE_EXTRA_KEYS:
            sample_extra.append(key)

  extra_layer_stats = [
    ExtraLayerStat(
      layer_index=layer_idx,
      prefix=grp_label,
      tensor_count=extra_group_tensors[(layer_idx, grp_label)],
      non_aux_param_count=sum(extra_group_dt_params[(layer_idx, grp_label)].values()),
      bytes=sum(extra_group_dt_bytes[(layer_idx, grp_label)].values()),
      dtype_breakdown=[
        SafetensorsDtypeStat(
          dtype=dt,
          tensor_count=extra_group_dt_tensors[(layer_idx, grp_label)][dt],
          param_count=extra_group_dt_params[(layer_idx, grp_label)][dt],
          bytes=extra_group_dt_bytes[(layer_idx, grp_label)][dt],
        )
        for dt in sorted(
          extra_group_dt_bytes[(layer_idx, grp_label)].keys(),
          key=lambda d: (-extra_group_dt_bytes[(layer_idx, grp_label)][d], d),
        )
      ],
    )
    for layer_idx, grp_label in sorted(extra_group_tensors.keys())
  ]

  return SafetensorsAudit(
    header_sha256=header_inventory_sha256(raw.tensors),
    sharded=raw.sharded,
    num_shards=raw.num_shards,
    parsed_shards=raw.parsed_shards,
    all_shards_parsed=raw.all_shards_parsed,
    total_tensors=len(all_ckpt_keys),
    total_params=parsed_total_params,
    total_bytes=total_bytes,
    index_total_size=raw.index_total_size,
    index_size_mismatch_ratio=index_size_mismatch_ratio,
    dtype_breakdown=breakdown,
    matched_traced_weights=matched_count,
    fused_or_packed_traced_weights=fused_count,
    tied_traced_weights=tied_count,
    missing_traced_weights=missing,
    coverage=coverage,
    quant_aux_tensor_count=len(aux_keys),
    quant_aux_elements=aux_elements,
    quant_aux_bytes=aux_bytes,
    extra_layer_indices=sorted(extra_layers),
    extra_layer_stats=extra_layer_stats,
    extra_key_prefixes=dict(sorted(extra_prefix_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    sample_extra_keys=sample_extra,
    checkpoint_prefix=prefix,
    lm_head_tied=lm_head_tied,
    format_metadata=raw.format_metadata,
  )


def _load_safetensors_raw(
  probe: RepoProbeResult,
  *,
  candidate_keys: set[str],
  subdir: str = "",
  all_shards: bool = False,
  timeout: float = 20.0,
) -> _RawSafetensorsData | None:
  clean_sub = subdir.strip("/")
  session = _ACTIVE_REPO_SESSION.get()
  cache_key = (probe.hub, probe.source, probe.revision, clean_sub)
  if session is not None and cache_key in session.safetensors:
    cached = session.safetensors[cache_key]
    if cached is None or cached.all_shards_parsed or probe.is_local:
      return cached
    all_shard_names = sorted(set(cached.weight_map.values()))
    already_parsed = cached.parsed_shard_names or {hdr.shard for hdr in cached.tensors.values()}
    if all_shards:
      needed_shards = set(all_shard_names)
    else:
      needed_shards = {cached.weight_map[k] for k in candidate_keys if k in cached.weight_map}
      if all_shard_names:
        needed_shards.add(all_shard_names[0])
        needed_shards.add(all_shard_names[-1])
    missing_shards = sorted(needed_shards - already_parsed)
    if missing_shards:
      new_tensors, new_meta, new_names = _fetch_remote_shards(
        probe,
        missing_shards,
        members=_indexed_members(cached.weight_map),
        clean_sub=clean_sub,
        timeout=timeout,
      )
      cached.tensors.update(new_tensors)
      if not cached.format_metadata and new_meta:
        cached.format_metadata = new_meta
      cached.parsed_shard_names = already_parsed | new_names
      cached.parsed_shards = len(cached.parsed_shard_names)
      cached.all_shards_parsed = bool(all_shard_names) and (
        cached.parsed_shards == len(all_shard_names)
      )
    return cached

  if probe.is_local:
    raw = _load_local_safetensors(probe, subdir=clean_sub)
  else:
    raw = _load_remote_safetensors(
      probe,
      candidate_keys=candidate_keys,
      subdir=clean_sub,
      all_shards=all_shards,
      timeout=timeout,
    )
  if session is not None:
    session.safetensors[cache_key] = raw
  return raw


def _check_probe_source(probe: RepoProbeResult, ir: GraphIR) -> None:
  # A later enrichment call can run in a different request, after a ref moved.
  if ir.model.source_revision and (
    probe.is_local
    or probe.source != ir.model.model_id
    or probe.revision != ir.model.source_revision
  ):
    raise ValueError("Repository source or revision disagrees with the captured graph.")


def load_safetensors_audit(
  probe: RepoProbeResult,
  ir: GraphIR,
  *,
  subdir: str = "",
  all_shards: bool = False,
  timeout: float = 20.0,
) -> tuple[SafetensorsAudit | None, list[str]]:
  """Loads safetensors header(s) with zero weight download and audits against GraphIR."""
  _check_probe_source(probe, ir)
  raw = _load_safetensors_raw(
    probe,
    candidate_keys=_build_candidate_key_hints(ir),
    subdir=subdir,
    all_shards=all_shards,
    timeout=timeout,
  )
  if raw is None:
    return None, []
  audit = audit_safetensors_against_ir(raw, ir)
  if "sentence_embedding" in ir.model.config_sources:
    keys = raw.weight_map.keys() | raw.tensors.keys()
    if any(k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in keys):
      ir.trace.warnings.append("Checkpoint lm_head.weight conflicts with the embedding backbone.")
    if not any(k.endswith(_EMBEDDING_SUFFIXES) for k in keys):
      ir.trace.warnings.append("Checkpoint lacks token embedding evidence for this pipeline.")
  return audit, raw.files_loaded


def _opt_int(val: Any) -> int | None:
  if isinstance(val, bool):
    return None
  if isinstance(val, int):
    return val
  return None


def _opt_float(val: Any) -> float | None:
  if isinstance(val, bool):
    return None
  if isinstance(val, (int, float)):
    return float(val)
  return None


def _opt_str(val: Any) -> str | None:
  if isinstance(val, str) and val:
    return val
  return None


def _float_list(val: Any) -> list[float]:
  if isinstance(val, list):
    return [float(x) for x in val if isinstance(x, (int, float)) and not isinstance(x, bool)]
  if isinstance(val, (int, float)) and not isinstance(val, bool):
    return [float(val)]
  return []


def _int_id_list(val: Any, field: str) -> list[int]:
  if val is None:
    return []
  ids = val if isinstance(val, list) else [val]
  # Filtering a malformed stop list silently changes generation behavior.
  if not ids or any(type(x) is not int or x < 0 for x in ids):
    raise ValueError(f"invalid {field}")
  return ids


def _unwrap_token_str(val: Any) -> str | None:
  if isinstance(val, str):
    return val
  if isinstance(val, dict):
    content = val.get("content")
    if isinstance(content, str):
      return content
  return None


def parse_preprocessor_info(data: dict[str, Any], *, source_file: str) -> PreprocessorInfo:
  """Parses preprocessor_config.json / video_preprocessor_config.json into PreprocessorInfo."""
  raw_size = data.get("size")
  size: dict[str, int] = {}
  if isinstance(raw_size, dict):
    for k, v in sorted(raw_size.items()):
      iv = _opt_int(v)
      if iv is not None:
        size[str(k)] = iv
  elif isinstance(raw_size, int) and not isinstance(raw_size, bool):
    size["size"] = raw_size

  min_pixels = _opt_int(data.get("min_pixels"))
  max_pixels = _opt_int(data.get("max_pixels"))
  if min_pixels is None and "shortest_edge" in size and size["shortest_edge"] >= 1024:
    min_pixels = size["shortest_edge"]
  if max_pixels is None and "longest_edge" in size and size["longest_edge"] >= 4096:
    max_pixels = size["longest_edge"]

  do_norm = data.get("do_normalize")
  return PreprocessorInfo(
    source_file=source_file,
    processor_class=_opt_str(data.get("processor_class")),
    image_processor_type=_opt_str(
      data.get("image_processor_type") or data.get("video_processor_type")
    ),
    feature_extractor_type=_opt_str(data.get("feature_extractor_type")),
    size=size,
    min_pixels=min_pixels,
    max_pixels=max_pixels,
    patch_size=_opt_int(data.get("patch_size")),
    temporal_patch_size=_opt_int(data.get("temporal_patch_size")),
    merge_size=_opt_int(data.get("merge_size")),
    do_normalize=do_norm if isinstance(do_norm, bool) else None,
    image_mean=_float_list(data.get("image_mean")),
    image_std=_float_list(data.get("image_std")),
    sampling_rate=_opt_int(data.get("sampling_rate")),
    feature_size=_opt_int(data.get("feature_size")),
  )


def parse_generation_info(data: dict[str, Any]) -> GenerationInfo:
  """Parses generation_config.json into GenerationInfo."""
  do_sample = data.get("do_sample")
  pad = data.get("pad_token_id")
  if pad is not None and (type(pad) is not int or pad < 0):
    raise ValueError("invalid pad_token_id")
  return GenerationInfo(
    do_sample=do_sample if isinstance(do_sample, bool) else None,
    temperature=_opt_float(data.get("temperature")),
    top_p=_opt_float(data.get("top_p")),
    top_k=_opt_int(data.get("top_k")),
    repetition_penalty=_opt_float(data.get("repetition_penalty")),
    max_new_tokens=_opt_int(data.get("max_new_tokens")),
    max_length=_opt_int(data.get("max_length")),
    bos_token_id=_int_id_list(data.get("bos_token_id"), "bos_token_id"),
    eos_token_id=_int_id_list(data.get("eos_token_id"), "eos_token_id"),
    pad_token_id=pad,
  )


def parse_tokenizer_info(
  data: dict[str, Any], *, repo_files: frozenset[str] = frozenset()
) -> TokenizerInfo:
  """Parses tokenizer_config.json without downloading multi-MB tokenizer.json."""
  raw_max_len = _opt_int(data.get("model_max_length"))
  # HF encodes "unset" model_max_length with VERY_LARGE_INTEGER (~1e30), which overflows u64.
  model_max_length = (
    raw_max_len
    if raw_max_len is not None and 0 < raw_max_len < _MAX_REASONABLE_CONTEXT_LEN
    else None
  )

  added_count = 0
  special_tokens: list[str] = []
  seen_special: set[str] = set()

  decoder = data.get("added_tokens_decoder")
  if isinstance(decoder, dict) and decoder:
    added_count = len(decoder)
    for _, entry in sorted(
      decoder.items(),
      key=lambda kv: (0, int(kv[0])) if str(kv[0]).isdigit() else (1, str(kv[0])),
    ):
      if not isinstance(entry, dict) or not entry.get("special", False):
        continue
      tok = _unwrap_token_str(entry)
      if tok is not None and tok not in seen_special:
        seen_special.add(tok)
        special_tokens.append(tok)
  else:
    for field_name in ("bos_token", "eos_token", "pad_token", "unk_token"):
      tok = _unwrap_token_str(data.get(field_name))
      if tok is not None and tok not in seen_special:
        seen_special.add(tok)
        special_tokens.append(tok)
    for list_field in ("additional_special_tokens", "extra_special_tokens"):
      raw_extra = data.get(list_field)
      if isinstance(raw_extra, list):
        for item in raw_extra:
          tok = _unwrap_token_str(item)
          if tok is not None and tok not in seen_special:
            seen_special.add(tok)
            special_tokens.append(tok)

  has_chat_template = bool(data.get("chat_template")) or (
    "chat_template.jinja" in repo_files or "chat_template.json" in repo_files
  )

  return TokenizerInfo(
    tokenizer_class=_opt_str(data.get("tokenizer_class")),
    model_max_length=model_max_length,
    bos_token=_unwrap_token_str(data.get("bos_token")),
    eos_token=_unwrap_token_str(data.get("eos_token")),
    pad_token=_unwrap_token_str(data.get("pad_token")),
    unk_token=_unwrap_token_str(data.get("unk_token")),
    added_tokens_count=added_count,
    special_tokens_count=len(special_tokens),
    special_tokens=special_tokens[:_MAX_SPECIAL_TOKENS_LIST],
    has_chat_template=has_chat_template,
  )


def enrich_graph_ir(
  ir: GraphIR,
  model_source: str | Path,
  *,
  root_config: Any | None = None,
  probe: RepoProbeResult | None = None,
  subdir: str = "",
  all_shards: bool = False,
  timeout: float = 20.0,
) -> tuple[RepoEnrichment | None, list[str]]:
  """Enriches a traced GraphIR with modality-matched auxiliary repo metadata (zero weights).

  Errors on auxiliary file reads are downgraded to warning strings so core DAG tracing
  never fails due to missing or temporarily unreachable metadata files.
  """
  warnings: list[str] = []
  active_probe = probe
  if active_probe is None:
    try:
      active_probe = probe_repository(model_source, timeout=timeout)
    except (HfHubHTTPError, OSError, ValueError) as exc:
      warnings.append(f"Skipped repository enrichment ({exc}).")
      return None, warnings

  _check_probe_source(active_probe, ir)
  files_loaded: list[str] = []
  clean_sub = subdir.strip("/")
  if "model_index.json" in active_probe.files:
    files_loaded.append("model_index.json")
  if clean_sub and f"{clean_sub}/config.json" in active_probe.files:
    files_loaded.append(f"{clean_sub}/config.json")
  elif "config.json" in active_probe.files:
    files_loaded.append("config.json")

  safetensors_audit: SafetensorsAudit | None = None
  try:
    safetensors_audit, sf_files = load_safetensors_audit(
      active_probe, ir, subdir=clean_sub, all_shards=all_shards, timeout=timeout
    )
    files_loaded.extend(sf_files)
    if safetensors_audit is not None:
      ir.summary.actual_checkpoint_bytes = safetensors_audit.total_bytes
  except (HfHubHTTPError, SafetensorsParsingError, OSError, TypeError, ValueError) as exc:
    warnings.append(f"Safetensors header audit skipped ({exc}).")

  is_multimodal = (
    ir.model.component in ("vision", "audio")
    or getattr(root_config, "vision_config", None) is not None
    or getattr(root_config, "audio_config", None) is not None
    or "preprocessor_config.json" in active_probe.files
  )
  preprocessor_info: PreprocessorInfo | None = None
  video_preprocessor_info: PreprocessorInfo | None = None
  if is_multimodal:
    if "preprocessor_config.json" in active_probe.files:
      try:
        raw_pre = read_repo_json(active_probe, "preprocessor_config.json", timeout=timeout)
        if raw_pre is not None:
          preprocessor_info = parse_preprocessor_info(
            raw_pre, source_file="preprocessor_config.json"
          )
          files_loaded.append("preprocessor_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read preprocessor_config.json ({exc}).")
    elif "processor_config.json" in active_probe.files:
      try:
        raw_proc = read_repo_json(active_probe, "processor_config.json", timeout=timeout)
        if isinstance(raw_proc, dict):
          sub = raw_proc.get("image_processor") or raw_proc
          if isinstance(sub, dict):
            preprocessor_info = parse_preprocessor_info(sub, source_file="processor_config.json")
            files_loaded.append("processor_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read processor_config.json ({exc}).")

    if "video_preprocessor_config.json" in active_probe.files:
      try:
        raw_vpre = read_repo_json(active_probe, "video_preprocessor_config.json", timeout=timeout)
        if raw_vpre is not None:
          video_preprocessor_info = parse_preprocessor_info(
            raw_vpre, source_file="video_preprocessor_config.json"
          )
          files_loaded.append("video_preprocessor_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read video_preprocessor_config.json ({exc}).")

  has_text_modality = (
    ir.model.component == "text"
    or getattr(root_config, "text_config", None) is not None
    or getattr(root_config, "vocab_size", None) is not None
  )
  generation_info: GenerationInfo | None = None
  tokenizer_info: TokenizerInfo | None = None
  if has_text_modality:
    if "generation_config.json" in active_probe.files:
      try:
        raw_gen = read_repo_json(active_probe, "generation_config.json", timeout=timeout)
        if raw_gen is not None:
          generation_info = parse_generation_info(raw_gen)
          files_loaded.append("generation_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read generation_config.json ({exc}).")

    if "tokenizer_config.json" in active_probe.files:
      try:
        raw_tok = read_repo_json(active_probe, "tokenizer_config.json", timeout=timeout)
        if raw_tok is not None:
          tokenizer_info = parse_tokenizer_info(raw_tok, repo_files=active_probe.files)
          files_loaded.append("tokenizer_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read tokenizer_config.json ({exc}).")

  sentence_pipeline = "sentence_embedding" in ir.model.config_sources
  if sentence_pipeline:
    files_loaded.extend(("modules.json", "1_Pooling/config.json"))
    if safetensors_audit is None or not safetensors_audit.all_shards_parsed:
      warnings.append("Sentence pooling traced with missing or incomplete checkpoint headers.")
    elif safetensors_audit.missing_traced_weights:
      warnings.append("Checkpoint is missing traced sentence backbone weights.")

  enrichment = RepoEnrichment(
    repo_kind=active_probe.repo_kind,
    source=active_probe.source,
    files_loaded=list(dict.fromkeys(files_loaded)),
    pipeline_class="sentence_transformers.SentenceTransformer"
    if sentence_pipeline
    else active_probe.pipeline_class,
    diffusers_components=dict(active_probe.diffusers_components),
    safetensors=safetensors_audit,
    preprocessor=preprocessor_info,
    video_preprocessor=video_preprocessor_info,
    generation=generation_info,
    tokenizer=tokenizer_info,
  )
  ir.enrichment = enrichment
  return enrichment, warnings


def _str_list(val: Any) -> list[str]:
  if isinstance(val, str) and val:
    return [val]
  if isinstance(val, list):
    return [str(x) for x in val if isinstance(x, str) and x]
  return []


def parse_adapter_info(data: dict[str, Any]) -> AdapterInfo:
  """Parses a PEFT adapter_config.json dictionary into AdapterInfo."""
  raw_rank_pat = data.get("rank_pattern")
  rank_pattern: dict[str, int] = {}
  if isinstance(raw_rank_pat, dict):
    for k, v in sorted(raw_rank_pat.items()):
      iv = _opt_int(v)
      if iv is not None and iv > 0:
        rank_pattern[str(k)] = iv

  raw_alpha_pat = data.get("alpha_pattern")
  alpha_pattern: dict[str, float] = {}
  if isinstance(raw_alpha_pat, dict):
    for k, v in sorted(raw_alpha_pat.items()):
      fv = _opt_float(v)
      if fv is not None:
        alpha_pattern[str(k)] = fv

  return AdapterInfo(
    peft_type=str(data.get("peft_type") or "LORA"),
    base_model_name_or_path=_opt_str(data.get("base_model_name_or_path")),
    task_type=_opt_str(data.get("task_type")),
    r=_opt_int(data.get("r")),
    lora_alpha=_opt_float(data.get("lora_alpha")),
    lora_dropout=_opt_float(data.get("lora_dropout")),
    bias=_opt_str(data.get("bias")),
    use_rslora=bool(data.get("use_rslora", False)),
    use_dora=bool(data.get("use_dora", False)),
    target_modules=_str_list(data.get("target_modules")),
    exclude_modules=_str_list(data.get("exclude_modules")),
    modules_to_save=_str_list(data.get("modules_to_save")),
    rank_pattern=rank_pattern,
    alpha_pattern=alpha_pattern,
  )


def load_adapter_info(
  probe: RepoProbeResult,
  *,
  timeout: float = 20.0,
) -> tuple[AdapterInfo | None, list[str], list[str]]:
  """Loads adapter_config.json and optional adapter_model.safetensors header stats."""
  session = _ACTIVE_REPO_SESSION.get()
  cache_key = (probe.hub, probe.source, probe.revision)
  if session is not None and cache_key in session.adapters:
    cached_ad, cached_files, cached_warns = session.adapters[cache_key]
    return (
      cached_ad.model_copy(deep=True) if cached_ad is not None else None,
      list(cached_files),
      list(cached_warns),
    )

  warnings: list[str] = []
  files_loaded: list[str] = []
  raw = read_repo_json(probe, "adapter_config.json", timeout=timeout)
  if raw is None:
    if session is not None:
      session.adapters[cache_key] = (None, [], [])
    return None, files_loaded, warnings

  adapter = parse_adapter_info(raw)
  files_loaded.append("adapter_config.json")

  if "adapter_model.safetensors" in probe.files:
    try:
      if probe.local_dir is not None:
        tensors, _ = read_local_safetensors_header(probe.local_dir / "adapter_model.safetensors")
      else:
        tensors, _ = _read_remote_safetensors_header(
          probe, "adapter_model.safetensors", timeout=timeout
        )
      adapter.adapter_safetensors_tensors = len(tensors)
      adapter.adapter_safetensors_bytes = sum(t.nbytes for t in tensors.values())
      files_loaded.append("adapter_model.safetensors")
    except (HfHubHTTPError, SafetensorsParsingError, OSError, TypeError, ValueError) as exc:
      warnings.append(f"Failed to read adapter_model.safetensors header ({exc}).")

  if session is not None:
    session.adapters[cache_key] = (
      adapter.model_copy(deep=True),
      list(files_loaded),
      list(warnings),
    )
  return adapter, files_loaded, warnings


def _module_matches_pattern(label: str, module_path: str, pattern: str) -> bool:
  if label == pattern or module_path == pattern or module_path.endswith(f".{pattern}"):
    return True
  try:
    return re.search(pattern, module_path) is not None
  except re.error:
    return False


def _node_repeat_scale(namespace: str, folding: LayerFoldingInfo) -> int:
  if not namespace or not folding.folded:
    return 1
  matched = match_folded_layer_namespace(namespace)
  if matched is not None:
    return lookup_folded_repeat(folding, matched[2], matched[0], namespace=namespace)
  return 1


def annotate_lora_on_ir(ir: GraphIR, adapter: AdapterInfo) -> None:
  """Annotates base-model OpNodes matched by PEFT target_modules and tallies LoRA params."""
  all_linear = adapter.target_modules == ["all-linear"]

  matched_traced = 0
  matched_full = 0
  total_trainable_params = 0

  for node in ir.nodes:
    if node.kind != "op" or node.op not in (
      "nn.Linear",
      "nn.Conv1d",
      "nn.Conv2d",
      "nn.Conv3d",
      "nn.Embedding",
    ):
      continue
    ns_dot = node.namespace.replace("/", ".")
    module_path = f"{ns_dot}.{node.label}" if ns_dot else node.label

    if any(_module_matches_pattern(node.label, module_path, ex) for ex in adapter.exclude_modules):
      continue

    if all_linear:
      if node.op != "nn.Linear" or node.label in ("lm_head", "embed_out"):
        continue
    elif not any(
      _module_matches_pattern(node.label, module_path, pat) for pat in adapter.target_modules
    ):
      continue

    weight_inp = next(
      (inp for inp in node.inputs if inp.role == "weight" and len(inp.shape) >= 2),
      None,
    )
    if weight_inp is None:
      continue

    r_eff = adapter.r
    for pat, pat_r in adapter.rank_pattern.items():
      if _module_matches_pattern(node.label, module_path, pat):
        r_eff = pat_r
        break
    if r_eff is None or r_eff <= 0:
      continue

    alpha_eff = adapter.lora_alpha
    for pat, pat_a in adapter.alpha_pattern.items():
      if _module_matches_pattern(node.label, module_path, pat):
        alpha_eff = pat_a
        break

    out_dim = weight_inp.shape[0]
    in_dim = math.prod(weight_inp.shape[1:])
    if out_dim <= 0 or in_dim <= 0:
      continue

    node_params = r_eff * (in_dim + out_dim)
    if adapter.use_dora and node.op == "nn.Linear":
      node_params += out_dim

    scale = _node_repeat_scale(node.namespace, ir.layer_folding)
    matched_traced += 1
    matched_full += scale
    total_trainable_params += node_params * scale

    node.attrs["adapter"] = "DoRA" if adapter.use_dora else adapter.peft_type
    node.attrs["lora_rank"] = str(r_eff)
    if alpha_eff is not None:
      alpha_str = f"{int(alpha_eff)}" if alpha_eff.is_integer() else f"{alpha_eff:g}"
      node.attrs["lora_alpha"] = alpha_str
      denom = math.sqrt(r_eff) if adapter.use_rslora else float(r_eff)
      node.attrs["lora_scale"] = f"{alpha_eff / denom:.4g}"
    node.attrs["lora_params"] = str(node_params)

  adapter.matched_traced_nodes = matched_traced
  adapter.matched_full_modules = matched_full
  adapter.estimated_trainable_params = total_trainable_params
  adapter.estimated_trainable_bytes = (
    tensor_bytes([total_trainable_params], ir.model.dtype) if total_trainable_params > 0 else 0
  )


def parse_quantization_dict(raw: dict[str, Any] | None) -> QuantizationInfo | None:
  """Parses a raw Hugging Face `quantization_config` dict into structured QuantizationInfo."""
  if not isinstance(raw, dict) or not raw:
    return None

  def bit_width(value: Any) -> int | None:
    # GraphIR uses an optional u32 in the Rust reader.
    return value if type(value) is int and 0 < value <= 0xFFFFFFFF else None

  method_raw = raw.get("quant_method")
  method = method_raw.lower() if isinstance(method_raw, str) and method_raw else "unknown"
  bits: int | None = None
  if "bits" in raw:
    # An invalid explicit width must not fall through to a guessed byte estimate.
    bits = bit_width(raw["bits"])
  elif raw.get("load_in_4bit") is True or any(
    tok in method for tok in ("fp4", "mxfp4", "int4", "4bit")
  ):
    bits = 4
  elif raw.get("load_in_8bit") is True or any(tok in method for tok in ("fp8", "int8", "8bit")):
    bits = 8
  elif isinstance(raw.get("config_groups"), dict):
    for grp in raw["config_groups"].values():
      if isinstance(grp, dict) and isinstance(grp.get("weights"), dict):
        bits = bit_width(grp["weights"].get("num_bits"))
        if bits is not None:
          break
  if method == "fp8" and (bits != 8 or raw.get("load_in_4bit") is True):
    bits = None

  fmt_raw = raw.get("fmt") or raw.get("bnb_4bit_quant_type")
  fmt = fmt_raw if isinstance(fmt_raw, str) else None

  act_raw = raw.get("activation_scheme")
  activation_scheme = act_raw if isinstance(act_raw, str) else None

  group_raw = raw.get("group_size")
  if group_raw is None:
    group_raw = raw.get("q_group_size")
  group_size = (
    int(group_raw) if isinstance(group_raw, int) and not isinstance(group_raw, bool) else None
  )

  block_raw = raw.get("weight_block_size")
  weight_block_size = (
    [int(x) for x in block_raw]
    if isinstance(block_raw, (list, tuple))
    and all(isinstance(x, int) and not isinstance(x, bool) for x in block_raw)
    and (method != "fp8" or (len(block_raw) == 2 and min(block_raw) > 0))
    else None
  )

  skip_raw = (
    raw.get("modules_to_not_convert") or raw.get("ignore") or raw.get("llm_int8_skip_modules") or []
  )
  modules_to_not_convert = [str(x) for x in skip_raw] if isinstance(skip_raw, (list, tuple)) else []

  return QuantizationInfo(
    quant_method=method,
    bits=bits,
    fmt=fmt,
    activation_scheme=activation_scheme,
    group_size=group_size,
    weight_block_size=weight_block_size,
    modules_to_not_convert=modules_to_not_convert,
    raw=copy.deepcopy(raw),
  )


def _summarize_raw_safetensors(raw: _RawSafetensorsData, subdir: str) -> dict[str, Any]:
  """Builds a standalone safetensors header summary without requiring a traced GraphIR."""
  all_ckpt_keys = set(raw.weight_map.keys()) | set(raw.tensors.keys())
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
    ).model_dump()
    for dt in sorted(dtype_bytes.keys(), key=lambda d: (-dtype_bytes[d], d))
  ]
  parsed_total_bytes = sum(dtype_bytes.values())
  parsed_total_params = sum(dtype_params.values())
  total_bytes = (
    parsed_total_bytes
    if raw.all_shards_parsed
    else (raw.index_total_size if raw.index_total_size is not None else parsed_total_bytes)
  )
  index_size_mismatch_ratio: float | None = None
  if raw.all_shards_parsed and raw.index_total_size is not None and total_bytes > 0:
    ratio = raw.index_total_size / total_bytes
    if abs(ratio - 1.0) > 0.01:
      index_size_mismatch_ratio = round(ratio, 6)
  aux_keys = {k for k in all_ckpt_keys if _is_quant_aux_key(k)}
  aux_elements, aux_bytes = _quant_aux_storage(raw, aux_keys)
  return {
    "subdir": subdir,
    "sharded": raw.sharded,
    "num_shards": raw.num_shards,
    "parsed_shards": raw.parsed_shards,
    "all_shards_parsed": raw.all_shards_parsed,
    "total_tensors": len(all_ckpt_keys),
    "total_params": parsed_total_params,
    "total_bytes": total_bytes,
    "index_total_size": raw.index_total_size,
    "index_size_mismatch_ratio": index_size_mismatch_ratio,
    "quant_aux_tensor_count": len(aux_keys),
    "quant_aux_elements": aux_elements,
    "quant_aux_bytes": aux_bytes,
    "dtype_breakdown": breakdown,
    "format_metadata": dict(raw.format_metadata),
  }


def _parse_probe_config_summary(raw_cfg: dict[str, Any]) -> dict[str, Any] | None:
  text_sub = raw_cfg.get("text_config")
  sub = text_sub if isinstance(text_sub, dict) else {}

  model_type = _opt_str(raw_cfg.get("model_type"))
  raw_archs = raw_cfg.get("architectures")
  architectures = (
    [str(a) for a in raw_archs if isinstance(a, str) and a] if isinstance(raw_archs, list) else []
  )
  raw_dtype = (
    _opt_str(raw_cfg.get("dtype"))
    or _opt_str(raw_cfg.get("torch_dtype"))
    or _opt_str(sub.get("dtype"))
    or _opt_str(sub.get("torch_dtype"))
  )
  dtype = normalize_dtype(raw_dtype) if raw_dtype is not None else None
  hidden_size = _opt_int(raw_cfg.get("hidden_size")) or _opt_int(sub.get("hidden_size"))
  num_hidden_layers = (
    _opt_int(raw_cfg.get("num_hidden_layers"))
    or _opt_int(sub.get("num_hidden_layers"))
    or _opt_int(raw_cfg.get("n_layer"))
    or _opt_int(raw_cfg.get("num_layers"))
  )
  vocab_size = _opt_int(raw_cfg.get("vocab_size")) or _opt_int(sub.get("vocab_size"))
  max_pos = (
    _opt_int(raw_cfg.get("max_position_embeddings"))
    or _opt_int(sub.get("max_position_embeddings"))
    or _opt_int(raw_cfg.get("n_positions"))
  )
  raw_quant = raw_cfg.get("quantization_config") or sub.get("quantization_config")
  quant_info = parse_quantization_dict(raw_quant if isinstance(raw_quant, dict) else None)

  if (
    model_type is None
    and not architectures
    and dtype is None
    and hidden_size is None
    and num_hidden_layers is None
    and vocab_size is None
    and max_pos is None
    and quant_info is None
  ):
    return None
  return {
    "model_type": model_type,
    "architectures": architectures,
    "dtype": dtype,
    "hidden_size": hidden_size,
    "num_hidden_layers": num_hidden_layers,
    "vocab_size": vocab_size,
    "max_position_embeddings": max_pos,
    "quantization": quant_info.model_dump() if quant_info is not None else None,
  }


def probe_repository_report(
  model_source: str | Path,
  *,
  base_model: str | Path | None = None,
  all_shards: bool = False,
  trust_remote_code: bool = False,
  timeout: float = 20.0,
) -> dict[str, Any]:
  """Zero-weight repository inspection report without running `torch.export`.

  Works across Hugging Face repos, ModelScope repos, and local directories — including
  non-traceable repos (GGUF, JAX/Flax, standalone `.safetensors`, custom `config.json`).
  """
  with repo_session_scope():
    probe = probe_repository(model_source, timeout=timeout)
    files_loaded: list[str] = []
    warnings: list[str] = []

    if "model_index.json" in probe.files:
      files_loaded.append("model_index.json")

    config_summary: dict[str, Any] | None = None
    if "config.json" in probe.files:
      try:
        raw_cfg = read_repo_json(probe, "config.json", timeout=timeout)
        if raw_cfg is not None:
          files_loaded.append("config.json")
          config_summary = _parse_probe_config_summary(raw_cfg)
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read config.json ({exc}).")

    adapter_info: AdapterInfo | None = None
    if "adapter_config.json" in probe.files:
      try:
        adapter_info, ad_files, ad_warns = load_adapter_info(probe, timeout=timeout)
        files_loaded.extend(ad_files)
        warnings.extend(ad_warns)
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read adapter_config.json ({exc}).")

    resolved_base_model: str | None = (
      str(base_model)
      if base_model is not None
      else (adapter_info.base_model_name_or_path if adapter_info is not None else None)
    )

    traceable_components: list[str] = []
    can_discover = (
      probe.repo_kind not in ("gguf", "unknown")
      and not probe.is_jax_only
      and not probe.missing_model_type_keys
      and (probe.repo_kind != "peft_adapter" or resolved_base_model is not None)
    )
    if can_discover:
      from llm_dag_tracer.tracer import discover_components

      try:
        disc = discover_components(
          model_source,
          base_model=base_model,
          trust_remote_code=trust_remote_code,
          require_optional_deps=False,
        )
        traceable_components = list(disc.get("components") or [])
        if disc.get("base_model") and resolved_base_model is None:
          resolved_base_model = str(disc["base_model"])
      except Exception as exc:  # noqa: BLE001
        warnings.append(f"Component discovery skipped ({exc}).")

    # Inspect safetensors headers at root and (for Diffusers) each component subdir.
    sf_subdirs: list[str] = []
    if _select_index_file(probe.files, "") or _select_single_safetensors_file(probe.files, ""):
      sf_subdirs.append("")
    if probe.repo_kind == "diffusers":
      for sub in sorted(probe.diffusers_components.keys()):
        if _select_index_file(probe.files, sub) or _select_single_safetensors_file(
          probe.files, sub
        ):
          sf_subdirs.append(sub)

    safetensors_reports: list[dict[str, Any]] = []
    for sub in sf_subdirs:
      try:
        raw_sf = _load_safetensors_raw(
          probe,
          candidate_keys=set(),
          subdir=sub,
          all_shards=all_shards,
          timeout=timeout,
        )
        if raw_sf is not None:
          safetensors_reports.append(_summarize_raw_safetensors(raw_sf, sub))
          files_loaded.extend(raw_sf.files_loaded)
      except (HfHubHTTPError, SafetensorsParsingError, OSError, TypeError, ValueError) as exc:
        label = f"{sub}/" if sub else "root"
        warnings.append(f"Safetensors header probe skipped for {label} ({exc}).")

    preprocessor_info: PreprocessorInfo | None = None
    if "preprocessor_config.json" in probe.files:
      try:
        raw_pre = read_repo_json(probe, "preprocessor_config.json", timeout=timeout)
        if raw_pre is not None:
          preprocessor_info = parse_preprocessor_info(
            raw_pre, source_file="preprocessor_config.json"
          )
          files_loaded.append("preprocessor_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read preprocessor_config.json ({exc}).")
    elif "processor_config.json" in probe.files:
      try:
        raw_proc = read_repo_json(probe, "processor_config.json", timeout=timeout)
        if isinstance(raw_proc, dict):
          sub_proc = raw_proc.get("image_processor") or raw_proc
          if isinstance(sub_proc, dict):
            preprocessor_info = parse_preprocessor_info(
              sub_proc, source_file="processor_config.json"
            )
            files_loaded.append("processor_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read processor_config.json ({exc}).")

    video_preprocessor_info: PreprocessorInfo | None = None
    if "video_preprocessor_config.json" in probe.files:
      try:
        raw_vpre = read_repo_json(probe, "video_preprocessor_config.json", timeout=timeout)
        if raw_vpre is not None:
          video_preprocessor_info = parse_preprocessor_info(
            raw_vpre, source_file="video_preprocessor_config.json"
          )
          files_loaded.append("video_preprocessor_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read video_preprocessor_config.json ({exc}).")

    generation_info: GenerationInfo | None = None
    if "generation_config.json" in probe.files:
      try:
        raw_gen = read_repo_json(probe, "generation_config.json", timeout=timeout)
        if raw_gen is not None:
          generation_info = parse_generation_info(raw_gen)
          files_loaded.append("generation_config.json")
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read generation_config.json ({exc}).")

    tokenizer_info: TokenizerInfo | None = None
    tok_file = (
      "tokenizer_config.json"
      if "tokenizer_config.json" in probe.files
      else (
        "tokenizer/tokenizer_config.json"
        if "tokenizer/tokenizer_config.json" in probe.files
        else None
      )
    )
    if tok_file is not None:
      try:
        raw_tok = read_repo_json(probe, tok_file, timeout=timeout)
        if raw_tok is not None:
          tokenizer_info = parse_tokenizer_info(raw_tok, repo_files=probe.files)
          files_loaded.append(tok_file)
      except (HfHubHTTPError, OSError, ValueError) as exc:
        warnings.append(f"Failed to read {tok_file} ({exc}).")

    gguf_files = sorted(name for name in probe.files if name.lower().endswith(".gguf"))[:32]

    return {
      "source": probe.source,
      "hub": probe.hub,
      "revision": probe.revision,
      "repo_kind": probe.repo_kind,
      "pipeline_class": probe.pipeline_class,
      "lerobot_policy_type": probe.lerobot_policy_type,
      "is_jax_only": probe.is_jax_only,
      "missing_model_type_keys": list(probe.missing_model_type_keys),
      "file_count": len(probe.files),
      "gguf_files": gguf_files,
      "diffusers_components": dict(probe.diffusers_components),
      "traceable_components": traceable_components,
      "base_model": resolved_base_model,
      "config_summary": config_summary,
      "safetensors": safetensors_reports,
      "preprocessor": preprocessor_info.model_dump() if preprocessor_info is not None else None,
      "video_preprocessor": (
        video_preprocessor_info.model_dump() if video_preprocessor_info is not None else None
      ),
      "tokenizer": tokenizer_info.model_dump() if tokenizer_info is not None else None,
      "generation": generation_info.model_dump() if generation_info is not None else None,
      "adapter": adapter_info.model_dump() if adapter_info is not None else None,
      "files_loaded": list(dict.fromkeys(files_loaded)),
      "warnings": warnings,
    }
