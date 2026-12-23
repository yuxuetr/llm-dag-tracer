"""Offline replay of the P96 config, index and raw length-prefixed header pairs."""

import hashlib
import json
import math
import tarfile
from pathlib import Path

import pytest
import torch
from generative_cohort import load_pins
from transformers import AutoConfig, AutoModelForCausalLM

from llm_dag_tracer import verify
from llm_dag_tracer.repo_probe import read_indexed_safetensors

HEADERS = Path(__file__).parent / "fixtures/headers"
QWEN = "Qwen/Qwen3-30B-A3B"
BAMBA = "ibm-ai-platform/Bamba-9B"
OCR = "deepseek-ai/DeepSeek-OCR"


def unpack_pair(directory: Path, repo: str) -> tuple[bytes, Path, dict]:
  pins = load_pins() + load_pins(expansion=True)
  pin = next(p for p in pins if p["repo"] == repo)
  header = json.loads((HEADERS / "pins.json").read_bytes())[repo]
  assert header["revision"] == pin["revision"]
  root = directory / repo
  with tarfile.open(HEADERS / (repo.split("/")[-1].lower() + ".tar.xz")) as archive:
    archive.extractall(root, filter="data")
  raw = (root / "config.json").read_bytes()
  assert hashlib.sha256(raw).hexdigest() == pin["sha256"]
  for name in header["shards"]:
    path = root / name
    with path.open("rb") as file:
      assert path.stat().st_size == 8 + int.from_bytes(file.read(8), "little")
  lock = {
    "model_id": repo,
    "revision": pin["revision"],
    "raw_sha256": pin["sha256"],
    "header": {
      "component": "text",
      "revision": header["revision"],
      "sha256": header["sha256"],
      "shards": {
        name: {"revision": header["revision"], "sha256": digest}
        for name, digest in header["shards"].items()
      },
    },
  }
  return raw, root / "model.safetensors.index.json", lock


def full_inventory(index: Path, repo: str):
  cfg = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    model.tie_weights()
  assert all(p.is_meta for p in model.parameters())
  if repo == QWEN:
    return model, verify.qwen3_moe_inventory(model)
  assert repo == BAMBA and type(model).__name__ == "BambaForCausalLM"
  # Bamba does not declare a dtype. Test the archived FP16 storage hypothesis.
  return model, {k: [list(p.shape), "F16"] for k, p in model.named_parameters()}


@pytest.mark.parametrize(
  "repo,shards,count,unique",
  [
    (QWEN, 16, 18_867, 30_532_122_624),
    (BAMBA, 4, 407, 9_780_235_392),
  ],
)
def test_paired_full_inventory(tmp_path, repo, shards, count, unique):
  _, index, lock = unpack_pair(tmp_path, repo)
  model, tensors = full_inventory(index, repo)
  lock["header"]["tensors"] = tensors
  matched = verify._pinned_inventory(index, lock, "text")
  assert matched["issues"] == {} and matched["shards"] == shards
  assert matched["matched"] == count
  assert matched["unique_params"] == sum(p.numel() for p in model.parameters()) == unique
  assert (
    matched["storage_bytes"]
    == 2 * unique
    == json.loads(index.read_bytes())["metadata"]["total_size"]
  )
  key = (
    "model.layers.47.mlp.experts.127.up_proj.weight"
    if repo == QWEN
    else "model.layers.31.mamba.in_proj.weight"
  )
  tensors[key][0].reverse()
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["shape"]}
  del tensors[key]
  partial = verify._pinned_inventory(index, lock, "text")
  assert partial["issues"] == {key: ["unexpected"]} and partial["unique_params"] is None
  last = max(lock["header"]["shards"])
  lock["header"]["shards"][last]["revision"] = "0" * 40
  with pytest.raises(ValueError, match="shard revision"):
    verify._pinned_inventory(index, lock, "text")
  if repo == BAMBA:
    with pytest.raises(ValueError, match="Qwen3MoeForCausalLM"):
      verify.qwen3_moe_inventory(model)


def ocr_interfaces(directory):
  raw, index, lock = unpack_pair(directory, OCR)
  cfg = json.loads(raw)
  assert cfg["architectures"] == ["DeepseekOCRForCausalLM"]
  spec = lock["header"]
  data = read_indexed_safetensors(
    index,
    index_sha256=spec["sha256"],
    shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
  )
  d, v = cfg["hidden_size"], cfg["vocab_size"]
  vision = cfg["vision_config"]["width"]
  sam, clip = vision["sam_vit_b"], vision["clip-l-14-224"]
  projection = cfg["projector_config"]
  assert projection["n_embed"] == d
  assert projection["input_dim"] == sam["downsample_channels"][-1] + clip["width"]
  expected = {
    "model.projector.layers.weight": [d, projection["input_dim"]],
    "model.projector.layers.bias": [d],
    "model.image_newline": [d],
    "model.view_seperator": [d],
    "model.embed_tokens.weight": [v, d],
    "lm_head.weight": [v, d],
  }
  for i in range(sam["layers"]):
    expected[f"model.sam_model.blocks.{i}.attn.qkv.weight"] = [3 * sam["width"], sam["width"]]
  for i in range(clip["layers"]):
    expected[f"model.vision_model.transformer.layers.{i}.self_attn.qkv_proj.weight"] = [
      3 * clip["width"],
      clip["width"],
    ]
  assert cfg["use_mla"] is False and cfg["num_key_value_heads"] == cfg["num_attention_heads"]
  for i in range(cfg["num_hidden_layers"]):
    for key in "qkvo":
      expected[f"model.layers.{i}.self_attn.{key}_proj.weight"] = [d, d]
  for name, shape in expected.items():
    assert data.tensors[name].shape == shape, name
  for name, tensor in data.tensors.items():
    assert tensor.dtype == cfg["torch_dtype"] == "bfloat16", name
    assert tensor.nbytes == 2 * math.prod(tensor.shape), name
  size = sum(t.nbytes for t in data.tensors.values())
  assert size == data.index_total_size
  return {
    "model_id": OCR,
    "revision": lock["revision"],
    "raw_sha256": lock["raw_sha256"],
    "index_sha256": spec["sha256"],
    "shards": data.parsed_shards,
    "tensors": len(data.tensors),
    "storage_bytes": size,
    "checked": len(expected),
    "full_inventory": "unknown",
  }


def test_paired_ocr_interfaces(tmp_path):
  report = ocr_interfaces(tmp_path)
  assert report["shards"] == 1 and report["tensors"] == 2710
  assert report["checked"] == 90
  assert report["storage_bytes"] == 6_672_212_480
  assert report["full_inventory"] == "unknown"
