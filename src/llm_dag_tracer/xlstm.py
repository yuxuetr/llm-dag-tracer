"""Pinned NX-AI/xLSTM-7b declarations and a separate Transformers native control."""

import hashlib
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, xLSTMConfig
from transformers.models.xlstm.configuration_xlstm import external_xlstm

from llm_dag_tracer.repo_probe import read_indexed_safetensors
from llm_dag_tracer.schema import read_json_unique
from llm_dag_tracer.verify import _compare_inventory

_REPO = "NX-AI/xLSTM-7b"
_REVISION = "9dc507bd0939cf372a4a4f667335651d8e49dddb"
_CONFIG = "e076b6652be700ebedc6a51090eb68b1e19be3db7d6dd62da92b326d9c432f88"
_INDEX = "62aa087973913f6b2d5fb86d8895213d0873167f7fc3f9da68a2fd81589e816a"
_SHARDS = {
  "model-00001-of-00006.safetensors": "9dcd961397fcca3be4f4f47cb8f6cbc355dceca76eb151893efa0a66a1493934",
  "model-00002-of-00006.safetensors": "21e01d4d5a9e95ed3c461da00e0115efc2082a9f0a193f6d0b90326de56eb7be",
  "model-00003-of-00006.safetensors": "24a9199101d443cc807da3a4d7fceef7440785afe5ae5743be1f8ae4aeb1e420",
  "model-00004-of-00006.safetensors": "2a63a18bb97c66f595bdc30a7835904420978ea8e6f5de9ec677bf6ed1bb0f47",
  "model-00005-of-00006.safetensors": "00ea0e04f0f1b5d00939a22e68f5b1edddce86defb4bf6406ebe9a920a5a1301",
  "model-00006-of-00006.safetensors": "804b48417252732a17308c166d6d476f7728331cd9bbf2351e87bde3252771be",
}
_KERNELS = {
  "chunkwise_kernel": "chunkwise--triton_xl_chunk",
  "sequence_kernel": "native_sequence__triton",
  "step_kernel": "triton",
}
_DECLARED = {
  "model_type": "xlstm",
  "architectures": ["xLSTMForCausalLM"],
  "num_blocks": 32,
  "embedding_dim": 4096,
  "num_heads": 8,
  "head_dim": 512,
  "qk_dim_factor": 0.5,
  "v_dim_factor": 1.0,
  "ffn_proj_factor": 2.667,
  "ffn_round_up_to_multiple_of": 64,
  "use_bias": False,
  "add_out_norm": True,
  "weight_mode": "single",
  "gate_soft_cap": 15.0,
  "output_logit_soft_cap": 30.0,
  "norm_eps": 1e-6,
  "eps": 1e-6,
  "tie_word_embeddings": False,
  "vocab_size": 50304,
  "mode": "inference",
  "use_cache": True,
  "return_last_states": True,
  "chunk_size": 64,
  "torch_dtype": "float32",
  "autocast_kernel_dtype": "bfloat16",
  "inference_state_dtype": "float32",
  **_KERNELS,
}


def compare_release(revision: str, raw: bytes | None) -> dict:
  """Locate edits before allowing any defaults from the installed configuration."""
  cfg = read_json_unique(raw) if raw is not None else {}
  if not isinstance(cfg, dict):
    raise TypeError("expected config.json object")
  digest = hashlib.sha256(raw).hexdigest() if raw is not None else None
  issues = {}
  for field, expected in {
    **_DECLARED,
    "hidden_size": _DECLARED["embedding_dim"],
    "num_hidden_layers": _DECLARED["num_blocks"],
  }.items():
    if field not in cfg:
      if field in _DECLARED:
        issues["/" + field] = {"status": "unknown", "expected": expected}
    elif type(cfg[field]) is not type(expected) or cfg[field] != expected:
      issues["/" + field] = {"status": "conflict", "expected": expected, "observed": cfg[field]}
  for name, expected, actual in (("revision", _REVISION, revision), ("sha256", _CONFIG, digest)):
    if actual != expected:
      issues["config.json/" + name] = {
        "status": "unknown" if actual is None else "conflict",
        "expected": expected,
        "observed": actual,
      }
  status = "unknown" if issues else "match"
  if any(i["status"] == "conflict" for i in issues.values()):
    status = "conflict"
  result: dict = {
    "repo": _REPO,
    "revision": revision,
    "sha256": digest,
    "status": status,
    "issues": issues,
    "requested_backend_verified": False,
    "requested_kernels": {k: cfg.get(k) for k in _KERNELS},
  }
  if not issues:
    # mLSTMLayer truncates projected widths. Only FeedForward uses the rounding helper.
    d, h = cfg["embedding_dim"], cfg["num_heads"]
    multiple = cfg["ffn_round_up_to_multiple_of"]
    result.update(
      qk_head_dim=int(d * cfg["qk_dim_factor"]) // h,
      v_head_dim=int(d * cfg["v_dim_factor"]) // h,
      ffn_width=int((d * cfg["ffn_proj_factor"] + multiple - 1) // multiple) * multiple,
      paper_vocab_size=50257,
      vocab_size=cfg["vocab_size"],
    )
  return result


def _layout(cfg, width: int) -> dict[str, tuple[int, ...]]:
  """Single-weight layout in checkpoint names, including both unconditional biases."""
  d, h = cfg.embedding_dim, cfg.num_heads
  q, v = int(d * cfg.qk_dim_factor), int(d * cfg.v_dim_factor)
  block = {
    "norm_mlstm.weight": (d,),
    "norm_ffn.weight": (d,),
    "mlstm_layer.multihead_norm.weight": (v,),
    "mlstm_layer.q.weight": (q, d),
    "mlstm_layer.k.weight": (q, d),
    "mlstm_layer.v.weight": (v, d),
    "mlstm_layer.ogate_preact.weight": (v, d),
    "mlstm_layer.igate_preact.weight": (h, d),
    "mlstm_layer.fgate_preact.weight": (h, d),
    "mlstm_layer.igate_preact.bias": (h,),
    "mlstm_layer.fgate_preact.bias": (h,),
    "mlstm_layer.out_proj.weight": (d, v),
    "ffn.proj_up.weight": (width, d),
    "ffn.proj_up_gate.weight": (width, d),
    "ffn.proj_down.weight": (d, width),
  }
  return {
    "backbone.embeddings.weight": (cfg.vocab_size, d),
    "backbone.out_norm.weight": (d,),
    "lm_head.weight": (cfg.vocab_size, d),
    **{
      f"backbone.blocks.{i}.{name}": shape
      for i in range(cfg.num_blocks)
      for name, shape in block.items()
    },
  }


class NativeControl:
  """The alternate kernel selection never enters the strict config resolution path."""

  def __init__(self, revision: str, raw: bytes):
    self.report = compare_release(revision, raw)
    if self.report["status"] != "match":
      raise ValueError(f"{_REPO} config.json: {self.report['issues']}")
    if external_xlstm:
      raise ValueError("requires the native Transformers xLSTM backend")
    cfg = xLSTMConfig.from_dict({k: v for k, v in json.loads(raw).items() if k not in _KERNELS})
    if (
      cfg.hidden_size != cfg.embedding_dim
      or cfg.num_hidden_layers != cfg.num_blocks
      or cfg.qk_head_dim != self.report["qk_head_dim"]
      or cfg.v_head_dim != self.report["v_head_dim"]
    ):
      raise ValueError("native xLSTM block or head geometry differs from the release")
    with torch.device("meta"):
      self.model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False).eval()
    task = type(self.model).__name__
    if [task] != cfg.architectures:
      raise ValueError(f"unexpected xLSTM task {task}")
    self.report.update(
      task_class=task,
      transformers=transformers.__version__,
      native_kernels={k: getattr(cfg, k) for k in _KERNELS},
    )
    self._expected = _layout(cfg, self.report["ffn_width"])
    self._check_parameters()

  def _check_parameters(self):
    params = dict(self.model.named_parameters())
    if set(params) != set(self._expected):
      raise ValueError(
        f"native parameter names differ: {sorted(params.keys() ^ self._expected.keys())}"
      )
    for name, p in params.items():
      if not p.is_meta or p.dtype != torch.float32 or tuple(p.shape) != self._expected[name]:
        raise ValueError(f"native {name}: expected meta FP32 {self._expected[name]}, got {p}")

  def inventory(self, index: Path | None) -> dict:
    if index is None:
      return {"status": "unknown"}
    self._check_parameters()
    data = read_indexed_safetensors(index, index_sha256=_INDEX, shard_digests=_SHARDS)
    tensors = {k: [list(shape), "F32"] for k, shape in self._expected.items()}
    matched = _compare_inventory(data.tensors, tensors, None, None)
    if matched["storage_bytes"] != data.index_total_size:
      raise ValueError("wrong xLSTM index total_size")
    return dict(
      matched,
      index_sha256=_INDEX,
      shards=data.parsed_shards,
      status="mismatch" if matched["issues"] else "matched_inventory",
    )
