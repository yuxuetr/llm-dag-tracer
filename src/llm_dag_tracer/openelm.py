"""Independent checks for the pinned Apple OpenELM-270M release."""

import hashlib
import math

from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import compare_header

_REPO = "apple/OpenELM-270M"
_REVISION = "e2b9003235d55a404567faf06e74883081c65e65"
_CONFIG = "5b3dc45252114c1917555f89b0870000b5741d4a022c747a6861e8c296b279df"
_HEADER = "7a104a07e135459f3d09191db9afb13ebb639030903bb3166997be1536ee62ce"
_DEPTH, _DIM, _HEAD, _GROUPS, _VOCAB = 16, 1280, 64, 4, 32000
_DIVISOR = 256


def _width(value: float, divisor: int) -> int:
  # Apple's make_divisible rounds ties up and limits the loss to 10%.
  nearest = max(1, int(value + divisor / 2) // divisor) * divisor
  return nearest + divisor if nearest < 0.9 * value else nearest


def _preset() -> dict:
  # Equation 1, with the 270M endpoints and the author's two-decimal interpolation.
  factors = [round(0.5 + 0.5 * i / (_DEPTH - 1), 2) for i in range(_DEPTH)]
  queries = [_width(m * _DIM, _HEAD * _GROUPS) // _HEAD for m in factors]
  return {
    "model_type": "openelm",
    "architectures": ["OpenELMForCausalLM"],
    "auto_map": {
      "AutoConfig": "configuration_openelm.OpenELMConfig",
      "AutoModelForCausalLM": "modeling_openelm.OpenELMForCausalLM",
    },
    "num_transformer_layers": _DEPTH,
    "model_dim": _DIM,
    "vocab_size": _VOCAB,
    "num_gqa_groups": _GROUPS,
    "head_dim": _HEAD,
    "qkv_multipliers": [0.5, 1.0],
    "num_query_heads": queries,
    "num_kv_heads": [q // _GROUPS for q in queries],
    "ffn_multipliers": [round(0.5 + 3.5 * i / (_DEPTH - 1), 2) for i in range(_DEPTH)],
    "ffn_dim_divisor": _DIVISOR,
    "ffn_with_glu": True,
    "normalize_qk_projections": True,
    "normalization_layer_name": "rms_norm",
    "activation_fn_name": "swish",
    "share_input_output_layers": True,
    "rope_freq_constant": 10000,
    "rope_max_length": 4096,
    "max_context_length": 2048,
    "torch_dtype": "float32",
    "use_cache": True,
  }


def _layout(cfg: dict) -> tuple[list[dict], dict[str, tuple[list[int], str]]]:
  layers = []
  # OpenELMForCausalLM applies F.linear with the input table. There is no lm_head tensor.
  tensors = {
    "transformer.token_embeddings.weight": ([_VOCAB, _DIM], "F32"),
    "transformer.norm.weight": ([_DIM], "F32"),
  }
  for i, (q, kv, multiplier) in enumerate(
    zip(cfg["num_query_heads"], cfg["num_kv_heads"], cfg["ffn_multipliers"], strict=True)
  ):
    rows = (q + 2 * kv) * _HEAD
    width = _width(multiplier * _DIM, _DIVISOR)
    shapes = {
      "attn.qkv_proj": [rows, _DIM],
      "attn.out_proj": [_DIM, q * _HEAD],
      "attn.q_norm": [_HEAD],
      "attn.k_norm": [_HEAD],
      "ffn.proj_1": [2 * width, _DIM],
      "ffn.proj_2": [_DIM, width],
      "attn_norm": [_DIM],
      "ffn_norm": [_DIM],
    }
    for key, shape in shapes.items():
      tensors[f"transformer.layers.{i}.{key}.weight"] = (shape, "F32")
    layers.append(
      {
        "query_heads": q,
        "kv_heads": kv,
        "qkv_rows": rows,
        "ffn_width": width,
        "parameters": sum(map(math.prod, shapes.values())),
      }
    )
  return layers, tensors


def compare_release(revision: str, raw: bytes | None, header: bytes | None) -> dict:
  """Check raw declarations by position and the unprefixed JSON header independently."""
  cfg = read_json_unique(raw) if raw is not None else {}
  if not isinstance(cfg, dict):
    raise TypeError("expected config.json object")
  digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
  header_digest = hashlib.sha256(header).hexdigest() if header is not None else None
  issues = {}
  missing = object()

  def check(path, expected, actual):
    if actual is missing:
      issues[path] = {"status": "unknown", "expected": expected}
    elif isinstance(expected, list) and isinstance(actual, list):
      for i in range(max(len(expected), len(actual))):
        if i >= len(expected):
          issues[f"{path}/{i}"] = {"status": "conflict", "observed": actual[i]}
        else:
          check(f"{path}/{i}", expected[i], actual[i] if i < len(actual) else missing)
    elif type(actual) is not type(expected) or actual != expected:
      issues[path] = {"status": "conflict", "expected": expected, "observed": actual}

  check("config.json/revision", _REVISION, revision)
  check("config.json/sha256", _CONFIG, digest or missing)
  check("model.safetensors/header_sha256", _HEADER, header_digest or missing)
  preset = _preset()
  for field, value in preset.items():
    check("/" + field, value, cfg.get(field, missing))
  # An edited config must not redefine the reference for the checkpoint.
  layers, tensors = _layout(preset if issues else cfg)
  inventory = compare_header(header, tensors) if header is not None else None
  status = "unknown" if issues else "match"
  if any(i["status"] == "conflict" for i in issues.values()) or (inventory and inventory["issues"]):
    status = "conflict"
  result = {
    "repo": _REPO,
    "revision": revision,
    "sha256": digest,
    "raw_header_sha256": header_digest,
    "issues": issues,
    "status": status,
    "inventory": inventory,
  }
  if status == "match":
    result.update(layers=layers, shared_embedding=cfg["share_input_output_layers"])
  return result
