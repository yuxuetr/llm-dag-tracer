"""Offline replay of config and length-prefixed headers with or without an index."""

import hashlib
import json
import math
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from generative_cohort import load_pins
from transformers import AutoConfig, AutoModelForCausalLM

from llm_dag_tracer import verify
from llm_dag_tracer.repo_probe import read_indexed_safetensors, read_local_safetensors_header

HEADERS = Path(__file__).parent / "fixtures/headers"
QWEN = "Qwen/Qwen3-30B-A3B"
NEXT = "Qwen/Qwen3-Next-80B-A3B-Instruct"
BAMBA = "ibm-ai-platform/Bamba-9B"
DENSE = "Qwen/Qwen2.5-3B"
MLA = "deepseek-ai/DeepSeek-V2-Lite"
GRANITE = "ibm-granite/granite-4.0-h-micro"
TINY = "ibm-granite/granite-4.0-h-tiny"
GRANITE_MOE = "ibm-granite/granite-3.0-1b-a400m-base"
FALCON = "tiiuae/falcon-mamba-7b"
NEMOTRON = "nvidia/NVIDIA-Nemotron-Nano-9B-v2"
ZAMBA = "Zyphra/Zamba-7B-v1"
# Separate release with the same config as the original rednote-hilab capture.
DOTS = "dots-studio/dots.llm1.base"
DOTS_PIN = {
  "repo": DOTS,
  "revision": "e73576bb6d3b810e616a949aa8f785d6940cbe51",
  "sha256": "981616c106166bae536a32635d9cc42b37a34ca6c82363f186e2221d86cb768e",
}
OCR = "deepseek-ai/DeepSeek-OCR"

SMOL = "HuggingFaceTB/SmolLM-135M"
QWEN3 = "Qwen/Qwen3-0.6B"
CODER = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
QWEN_LARGE = "Qwen/Qwen3-235B-A22B"
CODER_LARGE = "Qwen/Qwen3-Coder-480B-A35B-Instruct"
V2 = "deepseek-ai/DeepSeek-V2"
QWEN15 = "Qwen/Qwen1.5-MoE-A2.7B"
OLMOE = "allenai/OLMoE-1B-7B-0924"
LFM_MOE = "LiquidAI/LFM2-8B-A1B"
MIXTRAL = ("mistralai/Mixtral-8x7B-Instruct-v0.1", "mistralai/Mixtral-8x22B-v0.1")
INDEXED = (
  "HuggingFaceTB/SmolLM3-3B",
  "Qwen/Qwen2-7B",
  "Qwen/Qwen2.5-14B-Instruct",
  "Qwen/Qwen2.5-32B",
  "Qwen/Qwen2.5-72B-Instruct",
  "Qwen/Qwen2.5-7B-Instruct",
  "Qwen/Qwen3-1.7B",
  "Qwen/Qwen3-14B",
  "Qwen/Qwen3-32B",
  "Qwen/Qwen3-4B",
  "allenai/OLMo-2-1124-13B",
  "allenai/OLMo-2-1124-7B",
  "allenai/Olmo-3-1025-7B",
  "bigcode/starcoder2-15b",
  "bigcode/starcoder2-7b",
  "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
  GRANITE_MOE,
  "ibm-granite/granite-3.1-2b-instruct",
  "ibm-granite/granite-3.1-8b-instruct",
  "microsoft/Phi-3-medium-4k-instruct",
  "microsoft/Phi-4-mini-instruct",
  "microsoft/phi-4",
  "mistralai/Mistral-7B-Instruct-v0.3",
  "mistralai/Mistral-Nemo-Base-2407",
  "mistralai/Mistral-Small-24B-Base-2501",
  "state-spaces/mamba-1.4b-hf",
  "state-spaces/mamba-2.8b-hf",
  "tiiuae/falcon-40b",
)
SINGLE = (
  "HuggingFaceTB/SmolLM2-1.7B-Instruct",
  "HuggingFaceTB/SmolLM2-360M",
  "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "LiquidAI/LFM2-350M",
  "LiquidAI/LFM2-1.2B",
  "LiquidAI/LFM2-2.6B",
  "Qwen/Qwen2.5-1.5B-Instruct",
  QWEN3,
  "allenai/OLMo-1B-hf",
  "bigcode/starcoder2-3b",
  "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
  "microsoft/phi-1_5",
  "state-spaces/mamba-370m-hf",
  "state-spaces/mamba-790m-hf",
  "tiiuae/Falcon3-1B-Base",
)
QWEN_MOE = (QWEN, CODER, QWEN_LARGE, CODER_LARGE)
DEEPSEEK_MLA = (MLA, V2)
DEEPSEEK_FP8 = ("deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-R1", "deepseek-ai/DeepSeek-V3.2")
STACKED = (*QWEN_MOE, *DEEPSEEK_MLA, QWEN15, OLMOE, LFM_MOE, *MIXTRAL, NEXT)
PAIRED = (*STACKED, BAMBA, DENSE, GRANITE, TINY, FALCON, NEMOTRON, ZAMBA, *SINGLE, *INDEXED)

# Both names have storage even though the official model ties the two objects.
STORED_TWICE = {
  GRANITE_MOE: "model.embed_tokens.weight",
  QWEN3: "model.embed_tokens.weight",
  "Qwen/Qwen3-1.7B": "model.embed_tokens.weight",
  "tiiuae/falcon-40b": "transformer.word_embeddings.weight",
}


@pytest.mark.parametrize("repo", (*SINGLE, *INDEXED, SMOL))
def test_direct_inventory(tmp_path, repo):
  _, path, lock = unpack_pair(tmp_path, repo)
  model, tensors = full_inventory(path, repo)
  spec = lock["header"]
  spec["tensors"] = tensors
  header = paired_header(path, lock)
  report = verify._pinned_inventory(header, lock, "text")
  if repo in INDEXED:
    assert isinstance(header, Path)
    assert report["shards"] == len(spec["shards"]) > 1
    assert report["storage_bytes"] == json.loads(header.read_bytes())["metadata"]["total_size"]
  else:
    assert isinstance(header, bytes) and "shards" not in spec
    assert report["storage_bytes"] + len(header) + 8 == spec["file_size"]
  unique = sum(p.numel() for p in model.parameters())
  if repo == SMOL:
    assert report["issues"] == {name: ["dtype"] for name in tensors}
    assert report["unique_params"] is None and report["matched"] == 0
    assert report["storage_bytes"] == 4 * unique
    assert {row["dtype"] for row in report["dtype_breakdown"]} == {"float32"}
    return
  assert report["issues"] == {} and report["unique_params"] == unique
  assert report["matched"] == len(tensors)
  stored = sum(p.nbytes for p in model.parameters())
  if repo in STORED_TWICE:
    assert model.lm_head.weight is model.get_input_embeddings().weight
    stored += model.lm_head.weight.nbytes
    untied = dict(lock, header=dict(spec, aliases={}))
    assert (
      verify._pinned_inventory(header, untied, "text")["unique_params"]
      == unique + model.config.vocab_size * model.config.hidden_size
    )
  if repo == QWEN3:
    assert len(tensors) == 311 and unique == 596_049_920
  assert repo in PAIRED
  assert report["storage_bytes"] == stored
  key = next(
    name
    for name, (shape, _) in tensors.items()
    if len(shape) == 2
    and shape[0] != shape[1]
    and name not in {STORED_TWICE.get(repo), "lm_head.weight"}
  )
  tensors[key][0].reverse()
  assert verify._pinned_inventory(header, lock, "text")["issues"] == {key: ["shape"]}
  del tensors[key]
  assert verify._pinned_inventory(header, lock, "text")["issues"] == {key: ["unexpected"]}


@pytest.mark.parametrize("repo", [SMOL, "HuggingFaceTB/SmolLM2-360M"])
def test_smollm_declared_and_physical_dtype(tmp_path, repo):
  from llm_dag_tracer.meta_loader import load_config_json, resolve_config_dtype

  raw, path, lock = unpack_pair(tmp_path, repo)
  cfg = json.loads(raw)
  assert cfg.pop("torch_dtype") == "bfloat16" and "dtype" not in cfg
  model, tensors = full_inventory(path, repo)
  assert model.config.dtype == torch.bfloat16
  assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
  lock["header"]["tensors"] = tensors
  report = verify._pinned_inventory(paired_header(path, lock), lock, "text")
  if repo == SMOL:
    assert report["dtype_mismatches"] == [
      {
        "expected": "bfloat16",
        "stored": "float32",
        "tensor_count": 272,
        "storage_bytes": 538_060_032,
      }
    ]
    assert sum(p.nbytes for p in model.parameters()) == 269_030_016
  else:
    assert "dtype_mismatches" not in report
    assert report["storage_bytes"] == 723_642_240
  for edit, expected in (({}, torch.float32), ({"dtype": "float16"}, torch.float16)):
    control, _ = load_config_json(json.dumps({**cfg, **edit}))
    with torch.device("meta"):
      other = AutoModelForCausalLM.from_config(control, trust_remote_code=False)
    assert resolve_config_dtype(control) == expected
    assert {p.dtype for p in other.parameters()} == {expected}
    assert sum(p.numel() for p in other.parameters()) == sum(p.numel() for p in model.parameters())


def test_indexed_dual_storage_requires_last_shard(tmp_path):
  repo = "Qwen/Qwen3-1.7B"
  _, index, lock = unpack_pair(tmp_path, repo)
  _, lock["header"]["tensors"] = full_inventory(index, repo)
  last = index.parent / max(lock["header"]["shards"])
  original = last.read_bytes()
  last.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
  with pytest.raises(ValueError, match="digest"):
    verify._pinned_inventory(index, lock, "text")
  last.unlink()
  with pytest.raises(ValueError, match="missing shard"):
    verify._pinned_inventory(index, lock, "text")


def test_single_inventory_binding(tmp_path):
  _, path, lock = unpack_pair(tmp_path, QWEN3)
  _, lock["header"]["tensors"] = full_inventory(path, QWEN3)
  header = paired_header(path, lock)
  with pytest.raises(ValueError, match="revision"):
    verify._pinned_inventory(header, dict(lock, revision="a" * 40), "text")
  spec = lock["header"]
  with pytest.raises(ValueError, match="size"):
    paired_header(path, dict(lock, header=dict(spec, file_size=spec["file_size"] + 1)))
  original = path.read_bytes()
  for change in (original[:-1], original + b"x", bytes(8) + original[8:]):
    path.write_bytes(change)
    with pytest.raises(ValueError, match="length"):
      paired_header(path, lock)
  path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
  with pytest.raises(ValueError, match="digest"):
    paired_header(path, lock)
  path.unlink()
  with pytest.raises(FileNotFoundError):
    paired_header(path, lock)


def unpack_pair(directory: Path, repo: str) -> tuple[bytes, Path, dict]:
  pins = load_pins() + load_pins(expansion=True) + [DOTS_PIN]
  pin = next(p for p in pins if p["repo"] == repo)
  header = json.loads((HEADERS / "pins.json").read_bytes())[repo]
  assert header["revision"] == pin["revision"]
  root = directory / repo
  name = repo.replace("/", "--") if repo == DOTS else repo.split("/")[-1].lower()
  with tarfile.open(HEADERS / (name + ".tar.xz")) as archive:
    archive.extractall(root, filter="data")
  raw = (root / "config.json").read_bytes()
  assert hashlib.sha256(raw).hexdigest() == pin["sha256"]
  lock = {
    "model_id": repo,
    "revision": pin["revision"],
    "raw_sha256": pin["sha256"],
    "header": {
      "component": "text",
      "revision": header["revision"],
      "sha256": header["sha256"],
    },
  }
  if repo in STORED_TWICE:
    lock["header"]["aliases"] = {"lm_head.weight": STORED_TWICE[repo]}
  if repo in DEEPSEEK_FP8:
    cfg = json.loads(raw)
    lock["header"]["buffers"] = [
      f"model.layers.{i}.mlp.gate.e_score_correction_bias"
      for i in range(cfg["first_k_dense_replace"], cfg["num_hidden_layers"] + 1)
    ]
  if repo == DOTS:
    cfg = json.loads(raw)
    lock["header"]["model_id"] = DOTS
    lock["header"]["buffers"] = [
      f"model.layers.{i}.mlp.gate.e_score_correction_bias"
      for i in range(cfg["first_k_dense_replace"], cfg["num_hidden_layers"])
    ]
  if repo == LFM_MOE:
    cfg = json.loads(raw)
    lock["header"]["buffers"] = [
      f"model.layers.{i}.feed_forward.expert_bias"
      for i in range(cfg["num_dense_layers"], cfg["num_hidden_layers"])
    ]
  if repo in SINGLE or repo == SMOL:
    assert set(header) == {"revision", "sha256", "file_size"}
    assert {p.name for p in root.iterdir()} == {"config.json", "model.safetensors"}
    lock["header"]["file_size"] = header["file_size"]
    return raw, root / "model.safetensors", lock
  assert {p.name for p in root.iterdir()} == {
    "config.json",
    "model.safetensors.index.json",
    *header["shards"],
  }
  for name in header["shards"]:
    path = root / name
    with path.open("rb") as file:
      assert path.stat().st_size == 8 + int.from_bytes(file.read(8), "little")
  lock["header"]["shards"] = {
    name: {"revision": header["revision"], "sha256": digest}
    for name, digest in header["shards"].items()
  }
  return raw, root / "model.safetensors.index.json", lock


def paired_header(path: Path, lock: dict) -> bytes | Path:
  """The verifier takes an index path or just the pinned JSON of a single file."""
  spec = lock["header"]
  if "shards" in spec:
    return path
  tensors, _ = read_local_safetensors_header(path, sha256=spec["sha256"])
  with path.open("rb") as stream:
    length = int.from_bytes(stream.read(8), "little")
    if path.stat().st_size != 8 + length:
      raise ValueError("archive exceeds header length")
    if spec["file_size"] != 8 + length + sum(t.nbytes for t in tensors.values()):
      raise ValueError("release file size mismatch")
    return stream.read(length)


def qwen_next_release(model):
  """Use a full-attention decoder block as the independent MTP storage template."""
  from transformers.core_model_loading import revert_weight_conversion

  cfg = model.config
  assert type(model).__name__ == "Qwen3NextForCausalLM"
  assert len(model.model.layers) == cfg.num_hidden_layers
  assert not cfg.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight
  state = revert_weight_conversion(model, model.state_dict())
  assert all(t.is_meta and t.dtype == torch.bfloat16 for t in state.values())
  tensors = {k: [list(t.shape), "BF16"] for k, t in state.items()}
  assert not any(k.startswith("mtp.") for k in tensors)
  prefix = f"model.layers.{cfg.layer_types.index('full_attention')}."
  block = {
    "mtp.layers.0." + k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)
  }
  tensors.update(block)
  tensors["mtp.fc.weight"] = [[cfg.hidden_size, 2 * cfg.hidden_size], "BF16"]
  for norm in ("norm", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
    tensors[f"mtp.{norm}.weight"] = [[cfg.hidden_size], "BF16"]
  return tensors


def deepseek_release(model):
  """Reverse the framework conversion, then apply the published mixed storage layout."""
  from transformers.core_model_loading import revert_weight_conversion

  cfg = model.config
  assert cfg.architectures == [type(model).__name__] and cfg.dtype == torch.bfloat16
  assert not cfg.tie_word_embeddings and model.lm_head.weight is not model.model.embed_tokens.weight
  assert len(model.model.layers) == cfg.num_hidden_layers and cfg.num_nextn_predict_layers == 1
  state = revert_weight_conversion(model, model.state_dict())
  assert set(state).intersection(dict(model.named_buffers())) == {
    f"model.layers.{i}.mlp.gate.e_score_correction_bias"
    for i in range(cfg.first_k_dense_replace, cfg.num_hidden_layers)
  }
  shapes = {name: list(t.shape) for name, t in state.items()}
  source = f"model.layers.{cfg.num_hidden_layers - 1}."
  dest = f"model.layers.{cfg.num_hidden_layers}."
  assert not any(k.startswith(dest) for k in shapes)
  shapes.update({dest + k[len(source) :]: v for k, v in shapes.items() if k.startswith(source)})
  shapes[dest + "embed_tokens.weight"] = shapes["model.embed_tokens.weight"]
  shapes[dest + "shared_head.head.weight"] = shapes["lm_head.weight"]
  for norm in ("enorm", "hnorm", "shared_head.norm"):
    shapes[dest + norm + ".weight"] = shapes["model.norm.weight"]
  shapes[dest + "eh_proj.weight"] = [cfg.hidden_size, 2 * cfg.hidden_size]
  tensors = {}
  bf16 = (
    "embed_tokens.weight",
    "head.weight",
    "eh_proj.weight",
    ".gate.weight",
    ".weights_proj.weight",
  )
  for name, shape in shapes.items():
    if len(shape) == 2 and not name.endswith(bf16):
      tensors[name] = [shape, "F8_E4M3"]
      tensors[name + "_scale_inv"] = [[math.ceil(axis / 128) for axis in shape], "F32"]
    elif name.endswith("correction_bias") or (cfg.model_type == "deepseek_v32" and "norm" in name):
      tensors[name] = [shape, "F32"]
    else:
      tensors[name] = [shape, "BF16"]
  return tensors


def full_inventory(index: Path, repo: str):
  cfg = AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    model.tie_weights()
  assert all(p.is_meta for p in model.parameters())
  if repo in DEEPSEEK_FP8:
    return model, deepseek_release(model)
  if repo == NEXT:
    return model, qwen_next_release(model)
  if repo == ZAMBA:
    assert cfg.architectures == [type(model).__name__] == ["ZambaForCausalLM"]
    assert cfg.dtype == torch.bfloat16 and model.lm_head.weight is model.model.embed_tokens.weight
    # A_log is initialized in FP32 even when the release declares BF16 storage.
    tensors = {}
    for name, p in model.named_parameters():
      assert p.dtype == (torch.float32 if name.endswith(".mamba.A_log") else cfg.dtype)
      tensors[name] = [list(p.shape), "bfloat16"]
    return model, tensors
  if repo in (*MIXTRAL, GRANITE_MOE, DOTS):
    from transformers.core_model_loading import revert_weight_conversion

    assert cfg.architectures == [type(model).__name__]
    assert len(model.model.layers) == cfg.num_hidden_layers
    tied = model.lm_head.weight is model.get_input_embeddings().weight
    assert tied == cfg.tie_word_embeddings == (repo == GRANITE_MOE)
    # Derive the independent inventory from the framework's own serialization rules.
    state = revert_weight_conversion(model, model.state_dict())
    if repo == DOTS:
      assert cfg.dtype == torch.bfloat16
      assert {"gate.weight", "e_score_correction_bias"} <= set(model._keep_in_fp32_modules_strict)
      for name, t in state.items():
        assert t.dtype == (torch.float32 if ".mlp.gate." in name else cfg.dtype)
      return model, {name: [list(t.shape), "bfloat16"] for name, t in state.items()}
    return model, {
      name: [list(t.shape), str(t.dtype).removeprefix("torch.")] for name, t in state.items()
    }
  if repo in (*SINGLE, *INDEXED, SMOL):
    assert cfg.architectures == [type(model).__name__]
    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert tied == cfg.tie_word_embeddings
    if repo in STORED_TWICE:
      assert tied and model.get_parameter(STORED_TWICE[repo]) is model.lm_head.weight
    return model, {
      name: [list(p.shape), str(p.dtype).removeprefix("torch.")]
      for name, p in model.named_parameters(remove_duplicate=repo not in STORED_TWICE)
    }
  if repo in QWEN_MOE:
    return model, verify.qwen3_moe_inventory(model)
  if repo in (QWEN15, OLMOE, LFM_MOE):
    assert cfg.architectures == [type(model).__name__]
    assert len(model.model.layers) == cfg.num_hidden_layers
    width = cfg.intermediate_size if repo == OLMOE else cfg.moe_intermediate_size
    parts = ("w1", "w3", "w2") if repo == LFM_MOE else ("gate_proj", "up_proj", "down_proj")
    tensors = verify._unpack_experts(model, cfg.num_experts, width, parts)
    if repo == LFM_MOE:
      state = model.state_dict(keep_vars=True)
      for name, buf in model.named_buffers():
        if name in state:
          assert state[name] is buf and buf.is_meta and buf.dtype == torch.float32
          assert name.endswith(".feed_forward.expert_bias") and name not in tensors
          tensors[name] = [list(buf.shape), "float32"]
    return model, tensors
  if repo in DEEPSEEK_MLA:
    assert type(model).__name__ == "DeepseekV2ForCausalLM" and cfg.dtype == torch.bfloat16
    tensors = verify._unpack_experts(
      model, cfg.n_routed_experts, cfg.moe_intermediate_size, ("gate_proj", "up_proj", "down_proj")
    )
    # Transformers keeps the router in FP32. Test the declared BF16 storage
    # independently, without casting the model or reading the expected dtype from the header.
    assert "gate.weight" in model._keep_in_fp32_modules_strict
    for i in range(cfg.first_k_dense_replace, cfg.num_hidden_layers):
      gate = tensors[f"model.layers.{i}.mlp.gate.weight"]
      assert gate == [[cfg.n_routed_experts, cfg.hidden_size], "float32"]
      gate[1] = "bfloat16"
    return model, tensors
  if repo in (DENSE, GRANITE, TINY, FALCON, NEMOTRON):
    assert cfg.architectures == [type(model).__name__] and cfg.dtype == torch.bfloat16
    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert tied == cfg.tie_word_embeddings == (repo in (DENSE, GRANITE, TINY))
    # Invert the official Nemotron H rename for the independent storage inventory.
    tensors = {}
    for name, p in model.named_parameters():
      if repo == NEMOTRON and name.startswith("model."):
        name = "backbone." + name.removeprefix("model.")
      assert name not in tensors and p.dtype == torch.bfloat16
      tensors[name] = [list(p.shape), "bfloat16"]
    if repo == TINY:
      for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}.block_sparse_moe."
        for original, current in (
          ("input_linear.weight", "experts.gate_up_proj"),
          ("output_linear.weight", "experts.down_proj"),
          ("router.layer.weight", "router.weight"),
        ):
          assert prefix + original not in tensors
          tensors[prefix + original] = tensors.pop(prefix + current)
    return model, tensors
  assert repo == BAMBA and type(model).__name__ == "BambaForCausalLM"
  # Bamba does not declare a dtype. Test the archived FP16 storage hypothesis.
  return model, {k: [list(p.shape), "F16"] for k, p in model.named_parameters()}


@pytest.mark.parametrize(
  "repo,shards,count,unique",
  [
    (QWEN, 16, 18_867, 30_532_122_624),
    (CODER, 16, 18_867, 30_532_122_624),
    (QWEN_LARGE, 118, 36_945, 235_093_634_560),
    (CODER_LARGE, 241, 30_321, 480_154_875_392),
    (V2, 55, 29_102, 235_741_434_880),
    (QWEN15, 8, 4_659, 14_315_784_192),
    (OLMOE, 3, 3_219, 6_919_161_856),
    (MIXTRAL[0], 19, 995, 46_702_792_704),
    (MIXTRAL[1], 59, 1_739, 140_620_634_112),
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
  if repo == BAMBA:
    key = "model.layers.31.mamba.in_proj.weight"
  elif repo in MIXTRAL:
    key = f"model.layers.{model.config.num_hidden_layers - 1}.block_sparse_moe.experts.7.w3.weight"
  else:
    cfg = model.config
    last_layer = cfg.num_hidden_layers - 1
    experts = cfg.n_routed_experts if repo == V2 else cfg.num_experts
    key = f"model.layers.{last_layer}.mlp.experts.{experts - 1}.up_proj.weight"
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


def test_zamba_shared_storage(tmp_path):
  from checkpoint_cohort import reconcile_layout

  from llm_dag_tracer import trace_model

  raw, index, lock = unpack_pair(tmp_path, ZAMBA)
  model, tensors = full_inventory(index, ZAMBA)
  cfg = dict(json.loads(raw), tie_word_embeddings=model.config.tie_word_embeddings)
  lock["header"]["tensors"] = tensors
  inventory = verify._pinned_inventory(index, lock, "text")
  assert inventory["issues"] == {} and inventory["shards"] == 3
  assert inventory["matched"] == len(tensors) == 784
  assert inventory["unique_params"] == 7_232_490_496
  assert inventory["storage_bytes"] == 2 * inventory["unique_params"]
  assert sum(p.nbytes for p in model.parameters()) == inventory["storage_bytes"] + 18_055_168
  assert sum(1 for _ in model.named_parameters(remove_duplicate=False)) == 893
  key = "model.layers.75.mamba.A_log"
  tensors[key][1] = "float32"
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["dtype"]}
  tensors[key][1] = "bfloat16"
  tensors[key][0].reverse()
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["shape"]}
  archive = read_indexed_safetensors(index)
  graph = trace_model(index.parent, seq_len=8)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  assert coverage["expected"] == coverage["verified"] == 893
  assert coverage["verified_params"] == 7_232_490_496
  assert reconcile_layout(graph, cfg, archive, coverage, inventory) == {}
  altered = dict(cfg, layers_block_type=cfg["layers_block_type"].copy())
  altered["layers_block_type"][2] = "mamba"
  with pytest.raises(ValueError, match="schedule"):
    reconcile_layout(graph, altered, archive, coverage, inventory)
  assert graph.summary.param_breakdown
  graph.summary.param_breakdown.other -= 1
  with pytest.raises(ValueError, match="storage other"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)
  graph.summary.param_breakdown.other += 1
  owner = "model.layers.2.shared_transf.feed_forward.up_proj.weight"
  duplicate = owner.replace(".2.", ".73.")
  archive.tensors[duplicate] = archive.tensors[owner]
  with pytest.raises(ValueError, match="owner"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)
  del archive.tensors[owner]
  with pytest.raises(ValueError, match="owner"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)
  stored = archive.tensors.pop(duplicate)
  with pytest.raises(ValueError, match="owner"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)
  archive.tensors[owner] = stored
  next(w for w in graph.weights if w.fqn == duplicate).tied_aliases.remove(owner)
  with pytest.raises(ValueError, match="alias"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)


@pytest.mark.parametrize(
  "repo,shards,count,unique,key",
  [
    (GRANITE, 2, 466, 3_191_396_096, "model.layers.39.mamba.in_proj.weight"),
    (TINY, 3, 586, 6_939_037_248, "model.layers.39.block_sparse_moe.input_linear.weight"),
    (FALCON, 3, 643, 7_272_665_088, "backbone.layers.63.mixer.in_proj.weight"),
    (NEMOTRON, 4, 341, 8_888_227_328, "backbone.layers.54.mixer.in_proj.weight"),
  ],
)
def test_recurrent_pair(tmp_path, repo, shards, count, unique, key):
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.repo_probe import audit_safetensors_against_ir

  assert repo in PAIRED
  _, index, lock = unpack_pair(tmp_path, repo)
  model, tensors = full_inventory(index, repo)
  spec = lock["header"]
  spec["tensors"] = tensors
  inventory = verify._pinned_inventory(index, lock, "text")
  assert inventory["issues"] == {} and inventory["shards"] == shards
  assert inventory["matched"] == len(tensors) == count
  assert inventory["unique_params"] == sum(t.numel() for t in model.parameters()) == unique
  assert inventory["storage_bytes"] == sum(t.nbytes for t in model.parameters()) == 2 * unique
  assert inventory["storage_bytes"] == json.loads(index.read_bytes())["metadata"]["total_size"]
  aliases = (
    dict(model.named_parameters(remove_duplicate=False)).keys()
    - dict(model.named_parameters()).keys()
  )
  assert aliases == ({"lm_head.weight"} if model.config.tie_word_embeddings else set())
  tensors[key][1] = "float16"
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["dtype"]}
  tensors[key][1] = "bfloat16"
  tensors[key][0].reverse()
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["shape"]}
  tensors[key][0].reverse()
  shard = spec["shards"][max(spec["shards"])]
  digest, shard["sha256"] = shard["sha256"], "0" * 64
  with pytest.raises(ValueError, match="shard digest"):
    verify._pinned_inventory(index, lock, "text")
  shard["sha256"] = digest
  graph = trace_model(index.parent, mode="decode", cache_len=13, enrich=False)
  archive = read_indexed_safetensors(index)

  def audit():
    coverage = audit_safetensors_against_ir(archive, graph).coverage
    assert coverage is not None
    return coverage

  full = audit()
  assert full.verified == full.expected == count + len(aliases)
  assert full.verified_params == unique
  from checkpoint_cohort import reconcile_layout

  raw = json.loads((index.parent / "config.json").read_bytes())
  raw.setdefault("tie_word_embeddings", model.config.tie_word_embeddings)
  assert reconcile_layout(graph, raw, archive, full.model_dump(), inventory) == {}
  counts = graph.summary.param_breakdown
  assert counts is not None
  counts.attention_or_ssm -= 1
  counts.norm += 1
  with pytest.raises(ValueError, match="storage.*attention_or_ssm"):
    reconcile_layout(graph, raw, archive, full.model_dump(), inventory)
  counts.attention_or_ssm += 1
  counts.norm -= 1
  if model.config.model_type == "nemotron_h":
    graph.model.model_type = "nemotron"
    assert audit().missing
    graph.model.model_type = "nemotron_h"
    native = key.replace("backbone.", "model.")
    archive.tensors[native] = archive.tensors[key]
    assert audit().missing
    del archive.tensors[native]
  archive.tensors[key].shape.reverse()
  assert len(audit().shape_mismatches) == 1


@pytest.mark.parametrize(
  "repo,expected,unique,inactive,active_excl",
  [
    (TINY, 587, 6_939_037_248, 40 * 58 * 3 * 512 * 1536, 1_311_329_856),
    (GRANITE_MOE, 219, 1_334_625_280, 24 * 24 * 3 * 512 * 1024, 378_323_968),
  ],
)
def test_granite_rename_scope(tmp_path, repo, expected, unique, inactive, active_excl):
  from checkpoint_cohort import reconcile_layout

  from llm_dag_tracer import trace_model
  from llm_dag_tracer.repo_probe import _build_candidate_key_hints, audit_safetensors_against_ir

  raw, index, lock = unpack_pair(tmp_path, repo)
  archive = read_indexed_safetensors(index)
  graph = trace_model(index.parent, seq_len=8, enrich=False)
  cfg = json.loads(raw)

  def audit():
    coverage = audit_safetensors_against_ir(archive, graph).coverage
    assert coverage is not None
    return coverage

  full = audit()
  assert full.verified == full.expected == expected
  assert full.verified_params == unique
  assert graph.summary.active_param_count_incl_embedding == unique - inactive
  assert graph.summary.active_param_count_excl_embedding == active_excl
  hints = _build_candidate_key_hints(graph)
  for i in (0, 5) if repo == TINY else (0,):
    for suffix in ("input_linear.weight", "output_linear.weight", "router.layer.weight"):
      assert f"model.layers.{i}.block_sparse_moe.{suffix}" in hints
  _, lock["header"]["tensors"] = full_inventory(index, repo)
  inventory = verify._pinned_inventory(index, lock, "text")
  assert reconcile_layout(graph, cfg, archive, full.model_dump(), inventory) == {}
  if repo == GRANITE_MOE:
    assert "dtype" not in cfg and "torch_dtype" not in cfg
    assert inventory["matched"] == 219 and inventory["shards"] == 2
    assert inventory["unique_params"] == unique
    assert inventory["storage_bytes"] == 4 * (unique + 49152 * 1024) == 5_539_827_712
    assert {t.dtype for t in archive.tensors.values()} == {"float32"}
    assert archive.tensors["lm_head.weight"].shape == [49152, 1024]
  for change in (
    {"num_experts_per_tok": 7},
    {"num_local_experts": cfg["num_local_experts"] // 2},
    {"intermediate_size": 1024},
  ):
    with pytest.raises(ValueError, match="expert|top-k"):
      reconcile_layout(graph, {**cfg, **change}, archive, full.model_dump(), inventory)
  graph.model.model_type = "mixtral"
  assert len(audit().missing) == 3 * cfg["num_hidden_layers"]
  graph.model.model_type = cfg["model_type"]
  prefix = f"model.layers.{cfg['num_hidden_layers'] - 1}.block_sparse_moe."
  old, native = prefix + "router.layer.weight", prefix + "router.weight"
  archive.tensors[native] = archive.tensors.pop(old)
  shard = archive.weight_map.pop(old)
  assert audit() == full
  archive.weight_map[old] = shard
  with pytest.raises(ValueError, match="ambiguous.*router"):
    audit()
  router = archive.tensors.pop(native)
  assert audit().index_only == 1
  del archive.weight_map[old]
  assert audit().missing == [native]
  archive.tensors[old] = router
  key = prefix + "output_linear.weight"
  shape = archive.tensors[key].shape
  shape[1], shape[2] = shape[2], shape[1]
  assert audit().shape_mismatches == [key]


@pytest.mark.parametrize("repo", [DENSE, QWEN3, "microsoft/phi-1_5", "tiiuae/falcon-40b"])
def test_dense_storage_roles(tmp_path, repo):
  from checkpoint_cohort import _check_storage_counts

  from llm_dag_tracer import trace_model

  raw, path, lock = unpack_pair(tmp_path, repo)
  spec = lock["header"]
  if "shards" in spec:
    tensors = read_indexed_safetensors(
      path,
      index_sha256=spec["sha256"],
      shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
    ).tensors
  else:
    tensors, _ = read_local_safetensors_header(path, sha256=spec["sha256"])
  config = json.loads(raw)
  if "tie_word_embeddings" not in config:
    model, _ = full_inventory(path, repo)
    config["tie_word_embeddings"] = model.lm_head.weight is model.get_input_embeddings().weight
  graph = trace_model(path.parent, seq_len=8, enrich=False)
  _check_storage_counts(graph, config, tensors)
  counts = graph.summary.param_breakdown
  assert counts is not None
  counts.attention_or_ssm -= 1
  counts.dense_ffn += 1
  with pytest.raises(ValueError, match="storage attention_or_ssm"):
    _check_storage_counts(graph, config, tensors)
  counts.attention_or_ssm += 1
  counts.dense_ffn -= 1
  for field in ("active_param_count_incl_embedding", "active_param_count_excl_embedding"):
    value = getattr(graph.summary, field)
    setattr(graph.summary, field, value + 1)
    with pytest.raises(ValueError, match=field):
      _check_storage_counts(graph, config, tensors)
    setattr(graph.summary, field, value)


def test_tied_dense_header_omits_only_the_output_alias(tmp_path):
  repo = DENSE
  _, index, lock = unpack_pair(tmp_path, repo)
  model, tensors = full_inventory(index, repo)
  assert model.lm_head.weight is model.model.embed_tokens.weight
  assert dict(model.named_parameters(remove_duplicate=False)).keys() - tensors.keys() == {
    "lm_head.weight"
  }
  spec = lock["header"]
  spec["tensors"] = tensors
  result = verify._pinned_inventory(index, lock, "text")
  assert result["issues"] == {} and result["shards"] == 2
  assert result["matched"] == 434
  assert result["unique_params"] == 3_085_938_688
  assert result["storage_bytes"] == result["unique_params"] * 2
  key = "model.embed_tokens.weight"
  tensors["lm_head.weight"] = tensors[key]
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {"lm_head.weight": ["missing"]}
  del tensors["lm_head.weight"]
  tensors[key][1] = "F16"
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["dtype"]}
  wrong = dict(lock, revision="0" * 40)
  with pytest.raises(ValueError, match="header revision"):
    verify._pinned_inventory(index, wrong, "text")
  last = max(spec["shards"])
  (index.parent / last).rename(index.parent / "absent")
  with pytest.raises(ValueError, match="missing shard"):
    verify._pinned_inventory(index, lock, "text")


def test_mla_header_binds_dense_prefix_and_final_compressed_layer(tmp_path):
  from llm_dag_tracer import trace_model

  repo = MLA
  raw, index, lock = unpack_pair(tmp_path, repo)
  cfg = json.loads(raw)
  model, tensors = full_inventory(index, repo)
  lock["header"]["tensors"] = tensors
  result = verify._pinned_inventory(index, lock, "text")
  assert result["issues"] == {} and result["shards"] == 4 and result["matched"] == 5291
  assert result["unique_params"] == 15_706_484_224 == sum(p.numel() for p in model.parameters())
  assert result["storage_bytes"] == 31_412_968_448 and result["quant_aux_bytes"] == 0
  router = "model.layers.26.mlp.gate.weight"
  assert dict(model.named_parameters())[router].dtype == torch.float32
  tensors[router][1] = "float32"
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {router: ["dtype"]}
  tensors[router][1] = "bfloat16"
  archive = read_indexed_safetensors(index)
  for i in range(27):
    prefix = f"model.layers.{i}.self_attn."
    assert archive.tensors[prefix + "kv_a_proj_with_mqa.weight"].shape == [576, 2048]
    assert archive.tensors[prefix + "kv_a_layernorm.weight"].shape == [512]
    assert archive.tensors[prefix + "kv_b_proj.weight"].shape == [4096, 512]
  key = "model.layers.26.self_attn.kv_b_proj.weight"
  tensors[key][0].reverse()
  assert verify._pinned_inventory(index, lock, "text")["issues"] == {key: ["shape"]}
  tensors[key][0].reverse()
  for extra in (key + "_scale_inv", key.replace("layers.26", "layers.27")):
    tensors[extra] = tensors[key]
    assert verify._pinned_inventory(index, lock, "text")["issues"] == {extra: ["missing"]}
    del tensors[extra]
  graph = trace_model(index.parent, seq_len=8, enrich=False)
  layout = verify.deepseek_v2_layout(graph, cfg, archive.tensors)
  assert layout == {
    "layers": 26,
    "banks": 52,
    "matrices": 4992,
    "elements": 14_394_851_328,
    "storage_bytes": 28_789_702_656,
    "storage_dtype": "bfloat16",
  }
  for wrong in ({"first_k_dense_replace": 2}, {"moe_layer_freq": 2}, {"n_routed_experts": 63}):
    with pytest.raises(ValueError):
      verify.deepseek_v2_layout(graph, {**cfg, **wrong}, archive.tensors)
  last = "model.layers.26.mlp.experts.63.up_proj.weight"
  value = archive.tensors.pop(last)
  with pytest.raises(ValueError, match="63.up_proj"):
    verify.deepseek_v2_layout(graph, cfg, archive.tensors)
  archive.tensors[last] = value
  dense, sparse = graph.layer_folding.mappings
  dense.original_layer_indices[0], sparse.original_layer_indices[-1] = 26, 0
  with pytest.raises(ValueError, match="partition"):
    verify.deepseek_v2_layout(graph, cfg, archive.tensors)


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


@pytest.mark.parametrize(
  "repo,layers,experts,width,top,active",
  [
    (QWEN15, 24, 60, 1408, 4, 2_689_173_504),
    (OLMOE, 16, 64, 1024, 8, 1_282_017_280),
    (LFM_MOE, 22, 32, 1792, 4, 1_557_740_288),
    (MIXTRAL[0], 32, 8, 14336, 2, 12_879_925_248),
    (MIXTRAL[1], 56, 8, 16384, 2, 39_152_031_744),
  ],
)
def test_release_expert_counts(tmp_path, repo, layers, experts, width, top, active):
  from checkpoint_cohort import reconcile_layout

  from llm_dag_tracer import trace_model

  raw, index, lock = unpack_pair(tmp_path, repo)
  cfg = json.loads(raw)
  model, lock["header"]["tensors"] = full_inventory(index, repo)
  cfg.setdefault("tie_word_embeddings", model.config.tie_word_embeddings)
  inventory = verify._pinned_inventory(index, lock, "text")
  archive = read_indexed_safetensors(index)
  graph = trace_model(index.parent, seq_len=8)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  result = reconcile_layout(graph, cfg, archive, coverage, inventory)
  assert result["banks"] == 2 * layers == coverage["unverified_layout"]
  assert result["matrices"] == 3 * layers * experts
  hidden = cfg["hidden_size"]
  assert result["elements"] == 3 * layers * experts * width * hidden
  assert result["storage_bytes"] == 2 * result["elements"]
  assert graph.summary.active_param_count_incl_embedding == active
  assert (
    sum(p.numel() for p in model.parameters()) - active
    == 3 * layers * (experts - top) * width * hidden
  )
  counts = graph.summary.param_breakdown
  assert counts and counts.moe_shared == (layers * (3 * 5632 + 1) * 2048 if repo == QWEN15 else 0)
  key = "intermediate_size" if repo in (OLMOE, *MIXTRAL) else "moe_intermediate_size"
  with pytest.raises(ValueError, match="expert"):
    reconcile_layout(graph, {**cfg, key: width + 1}, archive, coverage, inventory)
  if repo == QWEN15:
    with pytest.raises(ValueError, match="routed"):
      reconcile_layout(graph, dict(cfg, mlp_only_layers=[23]), archive, coverage, inventory)
  with pytest.raises(ValueError, match="top-k"):
    reconcile_layout(graph, dict(cfg, num_experts_per_tok=top + 1), archive, coverage, inventory)
  counts.router -= 1
  counts.moe_shared += 1
  with pytest.raises(ValueError, match="storage (router|moe_shared)"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)


@pytest.mark.parametrize("repo", MIXTRAL)
def test_mixtral_original_experts(tmp_path, repo):
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.repo_probe import _build_candidate_key_hints, audit_safetensors_against_ir

  raw, index, _ = unpack_pair(tmp_path, repo)
  cfg = json.loads(raw)
  graph = trace_model(index.parent, seq_len=8, enrich=False)
  archive = read_indexed_safetensors(index)
  depth = cfg["num_hidden_layers"]
  prefix = f"model.layers.{depth - 1}.block_sparse_moe."

  def audit():
    coverage = audit_safetensors_against_ir(archive, graph).coverage
    assert coverage is not None
    return coverage

  full = audit()
  assert full.verified == 7 * depth + 3 and full.unverified_layout == 2 * depth
  assert not full.missing
  hints = _build_candidate_key_hints(graph)
  for suffix in (
    "gate.weight",
    "experts.0.w1.weight",
    "experts.0.w2.weight",
    "experts.0.w3.weight",
  ):
    assert f"model.layers.0.block_sparse_moe.{suffix}" in hints
  graph.model.model_type = "olmoe"
  assert len(audit().missing) == 3 * depth
  graph.model.model_type = "mixtral"
  gate = prefix + "gate.weight"
  native = gate.replace(".block_sparse_moe.", ".mlp.")
  archive.tensors[native] = archive.tensors[gate]
  with pytest.raises(ValueError, match="ambiguous Mixtral"):
    audit()
  del archive.tensors[native]
  router = archive.tensors.pop(gate)
  assert audit().index_only == 1
  del archive.weight_map[gate]
  assert len(audit().missing) == 1
  archive.tensors[gate] = router
  tensors = archive.tensors.copy()
  last = prefix + "experts.7.w2.weight"
  down = tensors.pop(last)
  with pytest.raises(ValueError, match="7.w2.weight"):
    verify.stacked_expert_layout(graph, cfg, tensors)
  tensors[last] = tensors[last.replace("w2", "w1")]
  with pytest.raises(ValueError, match="7.w2.weight"):
    verify.stacked_expert_layout(graph, cfg, tensors)
  tensors[last] = tensors[last.replace("7.w2", "8.w2")] = down
  with pytest.raises(ValueError, match="unexpected expert"):
    verify.stacked_expert_layout(graph, cfg, tensors)


@pytest.mark.parametrize("repo", DEEPSEEK_FP8)
def test_deepseek_index_against_raw_ranges(tmp_path, repo):
  _, index, lock = unpack_pair(tmp_path, repo)
  spec = lock["header"]
  original = index.read_bytes()
  manifest = json.loads(original)
  owners = manifest["weight_map"].copy()
  widths = {"F8_E4M3": 1, "BF16": 2, "F32": 4}
  physical = elements = 0
  for shard in sorted(spec["shards"]):
    raw = (index.parent / shard).read_bytes()[8:]
    assert hashlib.sha256(raw).hexdigest() == spec["shards"][shard]["sha256"]
    entries = json.loads(raw)
    entries.pop("__metadata__", None)
    cursor = 0
    for name, tensor in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
      assert owners.pop(name) == shard
      count = math.prod(tensor["shape"])
      elements += count
      end = cursor + widths[tensor["dtype"]] * count
      assert tensor["data_offsets"] == [cursor, end]
      cursor = end
    physical += cursor
  assert not owners and len(spec["shards"]) == 163
  assert manifest["metadata"]["total_size"] == 2 * elements != physical

  def pinned():
    return read_indexed_safetensors(
      index,
      index_sha256=spec["sha256"],
      shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
    )

  # An apparently corrected total alone cannot replace the pinned index.
  manifest["metadata"]["total_size"] = physical
  index.write_text(json.dumps(manifest))
  with pytest.raises(ValueError, match="index digest"):
    pinned()
  index.write_bytes(original)
  last = index.parent / max(spec["shards"])
  saved = last.read_bytes()
  last.unlink()
  with pytest.raises(ValueError, match="missing shard"):
    pinned()
  last.write_bytes(saved)
  archive = pinned()
  assert sum(t.nbytes for t in archive.tensors.values()) == physical
  assert archive.index_total_size == 2 * elements


@pytest.mark.parametrize("repo", DEEPSEEK_FP8)
def test_deepseek_fp8_release(tmp_path, repo):
  from checkpoint_cohort import reconcile_layout, storage_delta

  from llm_dag_tracer import trace_model
  from llm_dag_tracer.repo_probe import audit_safetensors_against_ir

  raw, index, lock = unpack_pair(tmp_path, repo)
  cfg = json.loads(raw)
  indexed = cfg["model_type"] == "deepseek_v32"
  model, tensors = full_inventory(index, repo)
  lock["header"]["tensors"] = tensors
  physical = verify._pinned_inventory(index, lock, "text")
  assert not physical["issues"] and physical["shards"] == 163
  assert physical["matched"] == (92_425 if indexed else 91_991)
  assert physical["index_total_size"] == (1_370_793_842_752 if indexed else 1_369_062_772_000)
  assert physical["index_bytes_per_element"] == 2
  assert physical["index_total_size"] == 2 * sum(math.prod(shape) for shape, _ in tensors.values())
  assert physical["storage_bytes"] == (689_471_107_200 if indexed else 688_574_839_360)
  assert physical["quant_aux_bytes"] == (166_366_336 if indexed else 166_161_984)
  assert physical["buffer_bytes"] == 59 * 256 * 4
  unique = sum(p.numel() for p in model.parameters())
  assert unique == (671_877_929_216 if indexed else 671_026_404_352)
  mtp = {
    "tensors": 1_571 if indexed else 1_564,
    "elements": 13_477_385_472 if indexed else 13_463_426_048,
    "storage_bytes": 15_438_725_568 if indexed else 15_424_227_552,
    "buffer_bytes": 1024,
    "quant_aux_bytes": 2_812_352 if indexed else 2_809_056,
  }
  assert physical["unique_params"] == unique + mtp["elements"]
  inventory: dict = dict(physical, unique_params=unique, mtp=mtp, status="conflict")
  archive = read_indexed_safetensors(index)
  # These scales legitimately cross a shard boundary. Moving one to the weight's
  # shard changes neither the tensor shape nor any aggregate count.
  scales = [k for k in archive.tensors if k.endswith(".weight_scale_inv")]
  split = [
    k for k in scales if archive.weight_map[k] != archive.weight_map[k.removesuffix("_scale_inv")]
  ]
  assert len(split) == 155
  name = split[-1]
  scale = archive.tensors[name]
  archive.tensors[name] = replace(scale, shard=archive.weight_map[name.removesuffix("_scale_inv")])
  with pytest.raises(ValueError, match="shard.*weight_scale_inv"):
    storage_delta(cfg, archive, inventory)
  archive.tensors[name] = scale
  other = split[0]
  original = archive.tensors[other]
  archive.tensors[name] = replace(scale, nbytes=scale.nbytes - 4)
  archive.tensors[other] = replace(original, nbytes=original.nbytes + 4)
  with pytest.raises(ValueError, match="byte count"):
    storage_delta(cfg, archive, inventory)
  archive.tensors[name], archive.tensors[other] = scale, original
  for change in ({"fmt": "e5m2"}, {"weight_block_size": [64, 256]}):
    edited = dict(cfg, quantization_config={**cfg["quantization_config"], **change})
    with pytest.raises(ValueError, match="FP8"):
      storage_delta(edited, archive, inventory)
  archive.tensors[name] = replace(scale, shape=scale.shape[::-1])
  with pytest.raises(ValueError, match="shape.*weight_scale_inv"):
    storage_delta(cfg, archive, inventory)
  archive.tensors[name] = scale
  assert storage_delta(cfg, archive, inventory) == {
    "fp8": {
      "declaration": cfg["quantization_config"],
      "scale_dtype": "float32",
      "decoder_pairs": 45_154 if indexed else 45_032,
      "predictor_pairs": 778 if indexed else 776,
      "cross_shard_pairs": 155,
    },
    "reference": "index_total_size",
    "reference_bytes": physical["index_total_size"],
    "stored_minus_reference_bytes": -681_322_735_552 if indexed else -680_487_932_640,
    "by_dtype": {
      "bfloat16": 0,
      "float32": 85_334_080 if indexed else 83_111_200,
      "float8_e4m3fn": -681_408_069_632 if indexed else -680_571_043_840,
    },
  }
  rows = [dict(r) for r in inventory["dtype_breakdown"]]
  rows[0]["bytes"] += 4
  rows[1]["bytes"] -= 4
  for edit in (
    {"index_total_size": None},
    {"index_bytes_per_element": 1},
    {"dtype_breakdown": rows},
  ):
    with pytest.raises(ValueError, match="storage"):
      storage_delta(cfg, archive, dict(inventory, **edit))
  graph = trace_model(index.parent, seq_len=8)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  assert coverage["verified"] == (1098 if indexed else 793)
  assert coverage["verified_params"] == unique - 653_908_770_816
  result = reconcile_layout(graph, cfg, archive, coverage, inventory)
  assert result["banks"] == coverage["unverified_layout"] == 116
  assert result["matrices"] == 58 * 256 * 3
  assert result["storage_bytes"] == result["elements"] == 653_908_770_816
  assert graph.summary.active_param_count_incl_embedding == unique - 58 * 248 * 3 * 7168 * 2048
  assert graph.model.quantization
  block = graph.model.quantization.raw["weight_block_size"]
  block[0] = 128.0
  with pytest.raises(ValueError, match="quantization"):
    verify.stacked_expert_layout(graph, cfg, archive.tensors)
  block[0] = 128
  for alias in ("num_local_experts", "num_experts") if indexed else ("num_local_experts",):
    edited = cfg.copy()
    edited[alias] = edited.pop("n_routed_experts")
    assert verify.stacked_expert_layout(graph, edited, archive.tensors) == dict(result, mtp=mtp)
    assert "n_routed_experts" not in edited
  if indexed:
    # Keep the same total number of experts, but exchange two adjacent layers.
    schedule = model.config.mlp_layer_types.copy()
    schedule[2:4] = ["sparse", "dense"]
    for key, value in (("mlp_layer_types", schedule), ("num_experts", 128)):
      with pytest.raises(ValueError, match=key):
        verify.stacked_expert_layout(graph, {**cfg, key: value}, archive.tensors)
    # Both name variants must work independent of the installed Transformers revision.
    key = "model.layers.0.self_attn.indexer.weights_proj.weight"
    renamed = key.replace("indexer.", "indexer.selector.")
    weight = next(w for w in graph.weights if w.fqn in (key, renamed))
    weight.fqn = renamed
    audit = audit_safetensors_against_ir(archive, graph)
    assert audit.coverage and audit.coverage.model_dump() == coverage
    archive.tensors[renamed] = archive.tensors[key]
    for name in (renamed, key):
      weight.fqn = name
      with pytest.raises(ValueError, match="ambiguous"):
        audit_safetensors_against_ir(archive, graph)
    del archive.tensors[renamed]
  if repo != DEEPSEEK_FP8[0]:
    return
  for field in ("buffer_bytes", "quant_aux_bytes", "storage_bytes"):
    with pytest.raises(ValueError, match="inventory"):
      reconcile_layout(graph, cfg, archive, coverage, {**inventory, field: inventory[field] + 1})
  assert graph.model.quantization
  graph.model.quantization.bits = 4
  with pytest.raises(ValueError, match="quantization"):
    verify.stacked_expert_layout(graph, cfg, archive.tensors)
  graph.model.quantization.bits = 8
  graph.layer_folding.mappings[-1].archetype = "full_attention|dense"
  with pytest.raises(ValueError, match="partition"):
    verify.stacked_expert_layout(graph, cfg, archive.tensors)


def test_qwen3_next_hybrid_inventory(tmp_path):
  from checkpoint_cohort import reconcile_layout

  from llm_dag_tracer import trace_model

  raw, index, lock = unpack_pair(tmp_path, NEXT)
  cfg = json.loads(raw)
  model, tensors = full_inventory(index, NEXT)
  lock["header"]["tensors"] = tensors
  physical = verify._pinned_inventory(index, lock, "text")
  assert not physical["issues"] and physical["shards"] == 41
  assert physical["matched"] == len(tensors) == 75_944
  assert physical["storage_bytes"] == 162_649_725_440 == 2 * physical["unique_params"]
  assert physical["buffer_bytes"] == physical["quant_aux_bytes"] == 0
  unique = sum(p.numel() for p in model.parameters())
  assert unique == 79_674_391_296
  mtp = {"tensors": 1_553, "elements": 1_650_471_424, "storage_bytes": 3_300_942_848}
  assert physical["unique_params"] == unique + mtp["elements"]
  inventory = dict(physical, unique_params=unique, mtp=mtp)
  archive = read_indexed_safetensors(index)
  graph = trace_model(index.parent, seq_len=8)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  assert coverage["verified"] == 663 and coverage["expected"] == 759
  result = reconcile_layout(graph, cfg, archive, coverage, inventory)
  assert result["banks"] == coverage["unverified_layout"] == 96
  assert result["matrices"] == 48 * 512 * 3
  assert result["elements"] == 77_309_411_328
  assert graph.summary.active_param_count_incl_embedding == 3_874_929_408
  assert graph.summary.active_param_count_excl_embedding == 3_563_764_480
  for field, value in mtp.items():
    wrong = dict(inventory, mtp={**mtp, field: value + 1})
    with pytest.raises(ValueError, match="MTP"):
      reconcile_layout(graph, cfg, archive, coverage, wrong)
  with pytest.raises(ValueError, match="MTP"):
    reconcile_layout(graph, cfg, archive, coverage, physical)
  graph.summary.active_param_count_incl_embedding += mtp["elements"]
  with pytest.raises(ValueError, match="active_param_count_incl_embedding"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)


def test_qwen3_next_expert_owners(tmp_path):
  from dataclasses import replace

  from llm_dag_tracer import trace_model

  raw, index, _ = unpack_pair(tmp_path, NEXT)
  cfg = json.loads(raw)
  graph = trace_model(index.parent, mode="decode", cache_len=13, enrich=False)
  tensors = read_indexed_safetensors(index).tensors
  assert verify.stacked_expert_layout(graph, cfg, tensors)["layers"] == 48
  for change in (
    {"full_attention_interval": 3},
    {"decoder_sparse_step": 2},
    {"mlp_only_layers": [47]},
    {"num_experts_per_tok": 9},
    {"shared_expert_intermediate_size": 1024},
  ):
    with pytest.raises(ValueError):
      verify.stacked_expert_layout(graph, {**cfg, **change}, tensors)
  for name in (
    "model.layers.47.mlp.experts.511.down_proj.weight",
    "mtp.layers.0.mlp.experts.511.down_proj.weight",
    "model.layers.47.mlp.shared_expert_gate.weight",
    "model.layers.46.mlp.gate.weight",
  ):
    t = tensors.pop(name)
    with pytest.raises(ValueError, match=name):
      verify.stacked_expert_layout(graph, cfg, tensors)
    tensors[name] = replace(t, shape=t.shape[::-1])
    with pytest.raises(ValueError, match=name):
      verify.stacked_expert_layout(graph, cfg, tensors)
    tensors[name] = replace(t, nbytes=t.nbytes + 2)
    with pytest.raises(ValueError, match=name):
      verify.stacked_expert_layout(graph, cfg, tensors)
    tensors[name] = t
  extra = "model.layers.48.mlp.gate.weight"
  tensors[extra] = tensors["model.layers.47.mlp.gate.weight"]
  with pytest.raises(ValueError, match=extra):
    verify.stacked_expert_layout(graph, cfg, tensors)
  del tensors[extra]
  # Keep the query projection's element count unchanged while altering head ownership.
  with pytest.raises(ValueError, match="head"):
    verify.stacked_expert_layout(graph, dict(cfg, num_attention_heads=8, head_dim=512), tensors)
  linear, full = [group.original_layer_indices for group in graph.layer_folding.mappings]
  linear[-1], full[-1] = full[-1], linear[-1]
  with pytest.raises(ValueError, match="schedule"):
    verify.stacked_expert_layout(graph, cfg, tensors)


def test_dots1_separate_release(tmp_path):
  from checkpoint_cohort import reconcile_layout

  from llm_dag_tracer import trace_model

  raw, index, lock = unpack_pair(tmp_path, DOTS)
  original = next(p for p in load_pins() if p["family"] == "dots1")
  assert DOTS not in PAIRED and original["repo"] not in PAIRED
  assert original["sha256"] == lock["raw_sha256"] and original["revision"] != lock["revision"]
  with pytest.raises(ValueError, match="model_id"):
    verify.bind_source(raw, {"identity": {"model_id": original["repo"]}}, lock)
  cfg = json.loads(raw)
  model, tensors = full_inventory(index, DOTS)
  spec = lock["header"]
  spec["tensors"] = tensors
  inventory = verify._pinned_inventory(index, lock, "text")
  assert inventory["issues"] == {} and inventory["shards"] == 67
  with pytest.raises(ValueError, match="model_id"):
    verify._pinned_inventory(index, dict(lock, model_id=original["repo"]), "text")
  with pytest.raises(ValueError, match="revision"):
    verify._pinned_inventory(index, dict(lock, revision=original["revision"]), "text")
  assert inventory["matched"] == len(tensors) == 24_231
  assert inventory["buffer_bytes"] == 61 * 128 * 2
  assert inventory["unique_params"] == sum(p.numel() for p in model.parameters()) == 142_774_373_888
  assert inventory["storage_bytes"] == 2 * inventory["unique_params"] + inventory["buffer_bytes"]
  archive = read_indexed_safetensors(index)
  graph = trace_model(index.parent, seq_len=8)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  result = reconcile_layout(graph, cfg, archive, coverage, inventory)
  assert coverage["verified"] == 746 and coverage["expected"] == 868
  assert result["banks"] == coverage["unverified_layout"] == 122
  assert result["matrices"] == 61 * 128 * 3
  assert result["elements"] == 135_090_143_232
  assert result["buffers"] == 61 and result["buffer_bytes"] == 15_616
  assert graph.summary.buffers and graph.summary.buffers.persistent_bytes == 31_232
  assert graph.summary.active_param_count_incl_embedding == 14_016_581_120
  assert graph.summary.active_param_count_excl_embedding == 13_393_726_976
  spec["buffers"].pop()
  wrong = verify._pinned_inventory(index, lock, "text")
  assert wrong["unique_params"] == inventory["unique_params"] + 128
  with pytest.raises(ValueError, match="buffer"):
    reconcile_layout(graph, cfg, archive, coverage, wrong)
  with pytest.raises(ValueError, match="top-k"):
    reconcile_layout(graph, dict(cfg, num_experts_per_tok=5), archive, coverage, inventory)


def test_dots1_late_shard_and_duplicate_owner(tmp_path):
  _, index, lock = unpack_pair(tmp_path, DOTS)
  spec = lock["header"]
  digests = {k: v["sha256"] for k, v in spec["shards"].items()}

  def read(**kwargs):
    return read_indexed_safetensors(
      index, index_sha256=spec["sha256"], shard_digests=digests, **kwargs
    )

  complete = read()
  assert complete.all_shards_parsed and complete.num_shards == 67
  assert sum(t.nbytes for t in complete.tensors.values()) == complete.index_total_size
  last = index.parent / max(digests)
  original = last.read_bytes()
  last.unlink()
  with pytest.raises(ValueError, match=last.name):
    read()
  partial = read(allow_partial=True)
  assert not partial.all_shards_parsed and partial.parsed_shard_names == digests.keys() - {
    last.name
  }
  assert complete.tensors.keys() - partial.tensors.keys() == {
    k for k, owner in complete.weight_map.items() if owner == last.name
  }
  # Give the last shard a second copy of another owner's tensors and a matching digest.
  first = min(digests)
  last.write_bytes((index.parent / first).read_bytes())
  saved = digests[last.name]
  digests[last.name] = digests[first]
  with pytest.raises(ValueError, match=f"tensor names.*{last.name}"):
    read(allow_partial=True)
  last.write_bytes(original)
  digests[last.name] = saved
  assert read() == complete


def test_dots1_routing_and_correction_storage(tmp_path):
  from dataclasses import replace

  from llm_dag_tracer import trace_model

  raw, index, _ = unpack_pair(tmp_path, DOTS)
  cfg = json.loads(raw)
  graph = trace_model(index.parent, mode="decode", cache_len=13, enrich=False)
  tensors = read_indexed_safetensors(index).tensors
  assert verify.stacked_expert_layout(graph, cfg, tensors)["layers"] == 61
  for change in (
    {"first_k_dense_replace": 0},
    {"moe_layer_freq": 2},
    {"moe_layer_freq": True},
    {"n_shared_experts": 1},
    {"num_experts_per_tok": 5},
  ):
    with pytest.raises(ValueError):
      verify.stacked_expert_layout(graph, {**cfg, **change}, tensors)
  prefix = "model.layers.61.mlp."
  bias = prefix + "gate.e_score_correction_bias"
  for key in (
    bias,
    prefix + "gate.weight",
    prefix + "experts.127.down_proj.weight",
    prefix + "shared_experts.up_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
  ):
    original = tensors.pop(key)
    with pytest.raises(ValueError, match=key):
      verify.stacked_expert_layout(graph, cfg, tensors)
    for bad in (replace(original, dtype="float32"), replace(original, shape=[1])):
      tensors[key] = bad
      with pytest.raises(ValueError, match=key):
        verify.stacked_expert_layout(graph, cfg, tensors)
    tensors[key] = original
  extra = bias.replace(".61.", ".0.")
  tensors[extra] = tensors[bias]
  with pytest.raises(ValueError, match="unexpected"):
    verify.stacked_expert_layout(graph, cfg, tensors)
  del tensors[extra]
  extra_gate = "model.layers.0.mlp.gate.weight"
  tensors[extra_gate] = tensors[prefix + "gate.weight"]
  with pytest.raises(ValueError, match="unexpected"):
    verify.stacked_expert_layout(graph, cfg, tensors)
  del tensors[extra_gate]
  next(w for w in graph.weights if w.fqn.endswith("e_score_correction_bias")).kind = "param"
  with pytest.raises(ValueError, match="e_score_correction_bias"):
    verify.stacked_expert_layout(graph, cfg, tensors)


def test_lfm2_expert_bias_is_persistent_storage(tmp_path):
  from dataclasses import replace

  from checkpoint_cohort import reconcile_layout

  from llm_dag_tracer import trace_model

  raw, index, lock = unpack_pair(tmp_path, LFM_MOE)
  cfg = json.loads(raw)
  model, tensors = full_inventory(index, LFM_MOE)
  cfg["tie_word_embeddings"] = model.config.tie_word_embeddings
  assert model.get_input_embeddings().weight is model.lm_head.weight
  spec = lock["header"]
  spec["tensors"] = tensors
  inventory = verify._pinned_inventory(index, lock, "text")
  assert inventory["shards"] == 4 and inventory["matched"] == 2302
  assert inventory["buffer_bytes"] == 22 * 32 * 4
  assert inventory["unique_params"] == 8_339_929_856
  assert inventory["storage_bytes"] == 2 * inventory["unique_params"] + inventory["buffer_bytes"]
  archive = read_indexed_safetensors(index)
  graph = trace_model(index.parent, seq_len=8)
  assert graph.enrichment and graph.enrichment.safetensors and graph.enrichment.safetensors.coverage
  coverage = graph.enrichment.safetensors.coverage.model_dump()
  assert reconcile_layout(graph, cfg, archive, coverage, inventory)["layers"] == 22
  for change in ({"num_dense_layers": 1}, {"use_expert_bias": False}):
    with pytest.raises(ValueError, match="expert"):
      verify.stacked_expert_layout(graph, {**cfg, **change}, archive.tensors)
  matrix = "model.layers.23.feed_forward.experts.31.w2.weight"
  swapped = dict(archive.tensors)
  swapped[matrix] = swapped[matrix.replace("w2", "w3")]
  with pytest.raises(ValueError, match="31.w2.weight"):
    verify.stacked_expert_layout(graph, cfg, swapped)
  last = "model.layers.23.feed_forward.expert_bias"
  bad = dict(archive.tensors)
  bias = bad.pop(last)
  with pytest.raises(ValueError, match="expert_bias"):
    verify.stacked_expert_layout(graph, cfg, bad)
  bad[last] = replace(bias, dtype="bfloat16")
  with pytest.raises(ValueError, match="expert_bias"):
    verify.stacked_expert_layout(graph, cfg, bad)
  bad[last] = bad["model.layers.1.feed_forward.expert_bias"] = bias
  with pytest.raises(ValueError, match="unexpected expert_bias"):
    verify.stacked_expert_layout(graph, cfg, bad)
  spec["buffers"].remove(last)
  miscounted = verify._pinned_inventory(index, lock, "text")
  assert miscounted["unique_params"] == inventory["unique_params"] + 32
  with pytest.raises(ValueError, match="buffer"):
    reconcile_layout(graph, cfg, archive, coverage, miscounted)
  assert graph.summary.buffers
  graph.summary.buffers.persistent_elements -= 32
  with pytest.raises(ValueError, match="buffer"):
    verify.stacked_expert_layout(graph, cfg, archive.tensors)
  graph.summary.buffers.persistent_elements += 32
  next(w for w in graph.weights if w.fqn.endswith("expert_bias")).kind = "param"
  with pytest.raises(ValueError, match="expert_bias"):
    verify.stacked_expert_layout(graph, cfg, archive.tensors)


@pytest.fixture(scope="module")
def qwen_layout(tmp_path_factory):
  from llm_dag_tracer import trace_model

  raw, index, lock = unpack_pair(tmp_path_factory.mktemp("qwen-banks"), QWEN)
  spec = lock["header"]
  archive = read_indexed_safetensors(
    index,
    index_sha256=spec["sha256"],
    shard_digests={k: v["sha256"] for k, v in spec["shards"].items()},
  )
  graph = trace_model(index.parent, seq_len=8, enrich=False)
  assert graph.layer_folding.traced_num_layers == 1
  return graph, json.loads(raw), archive


def test_qwen3_moe_layout_matching_all_original_layers(qwen_layout):
  graph, cfg, archive = qwen_layout
  report = verify.qwen3_moe_layout(graph, cfg, archive.tensors)
  assert report == {
    "layers": 48,
    "banks": 96,
    "matrices": 18_432,
    "elements": 28_991_029_248,
    "storage_bytes": 57_982_058_496,
    "storage_dtype": "bfloat16",
  }
  assert all(w.checkpoint_status is None for w in graph.weights)


@pytest.mark.parametrize("fault", ["shape", "missing", "name", "bytes", "dtype", "extra"])
def test_qwen3_moe_layout_checks_last_expert(qwen_layout, fault):
  from dataclasses import replace

  graph, cfg, archive = qwen_layout
  bad = archive.tensors.copy()
  key = "model.layers.47.mlp.experts.127.up_proj.weight"
  value = bad[key]
  if fault == "shape":
    bad[key] = replace(value, shape=value.shape[::-1])
  elif fault == "bytes":
    bad[key] = replace(value, nbytes=value.nbytes - 2)
  elif fault == "dtype":
    bad[key] = replace(value, dtype="float16")
  elif fault == "missing":
    del bad[key]
  elif fault == "name":
    bad[key.replace(".127.", ".128.")] = bad.pop(key)
  else:
    key = "model.layers.47.mlp.experts.gate_up_proj"
    bad[key] = value
  with pytest.raises(ValueError) as error:
    verify.qwen3_moe_layout(graph, cfg, bad)
  assert key in str(error.value)


@pytest.mark.parametrize(
  "fault",
  [
    "bank",
    "numel",
    "bytes",
    "dtype",
    "missing",
    "extra",
    "partition",
    "repeat",
    "routed",
    "task",
    "vl",
    "quantized",
    "dense",
    "step",
  ],
)
def test_qwen3_moe_layout_rejects_wrong_graph(qwen_layout, fault):
  graph, cfg, archive = qwen_layout
  bad = graph.model_copy(deep=True)
  bank = next(w for w in bad.weights if w.fqn.endswith(".experts.gate_up_proj"))
  if fault == "bank":
    bank.shape[1:] = bank.shape[1:][::-1]
  elif fault == "numel":
    bank.numel += 1
  elif fault == "bytes":
    bank.bytes += 2
  elif fault == "dtype":
    bank.dtype = "float16"
  elif fault == "missing":
    bad.weights.remove(bank)
  elif fault == "extra":
    bad.weights.append(bank)
  elif fault == "partition":
    bad.layer_folding.mappings[0].original_layer_indices[-1] = 0
  elif fault == "repeat":
    bad.layer_folding.mappings[0].repeat_count -= 1
  elif fault == "routed":
    bad.summary.param_breakdown.moe_routed -= 1
  elif fault == "task":
    bad.model.resolved_class = None
  elif fault == "vl":
    bad.model.model_type = "qwen3_vl_moe"
  elif fault == "quantized":
    cfg = dict(cfg, quantization_config={"quant_method": "fp8"})
  elif fault == "step":
    cfg = dict(cfg, decoder_sparse_step=True)
  else:
    cfg = dict(cfg, mlp_only_layers=[47])
  with pytest.raises(ValueError):
    verify.qwen3_moe_layout(bad, cfg, archive.tensors)


def test_qwen3_moe_layout_unfolded_cpu_reference(tmp_path):
  from llm_dag_tracer import trace_model
  from llm_dag_tracer.repo_probe import read_local_safetensors_header

  cfg = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "hidden_size": 32,
    "head_dim": 8,
    "intermediate_size": 64,
    "moe_intermediate_size": 16,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "mlp_only_layers": [],
    "decoder_sparse_step": 1,
    "torch_dtype": "float16",
    "vocab_size": 128,
  }
  graph = trace_model(cfg, dtype="float32", seq_len=4, fold_layers=False, enrich=False)
  assert not graph.layer_folding.folded
  weights = {w.fqn: w for w in graph.weights}
  header = {}
  offset = 0
  for layer in range(2):
    stem = f"model.layers.{layer}.mlp.experts"
    parts = {}
    for name, shape in (("gate", [16, 32]), ("up", [16, 32]), ("down", [32, 16])):
      matrices = [torch.zeros(shape, dtype=torch.float16) for _ in range(4)]
      parts[name] = torch.stack(matrices)
      for i, matrix in enumerate(matrices):
        header[f"{stem}.{i}.{name}_proj.weight"] = {
          "shape": list(matrix.shape),
          "dtype": "F16",
          "data_offsets": [offset, offset + matrix.nbytes],
        }
        offset += matrix.nbytes
    gate_up = torch.cat((parts["gate"], parts["up"]), dim=1)
    for name, packed in (("gate_up_proj", gate_up), ("down_proj", parts["down"])):
      bank = weights[f"{stem}.{name}"]
      assert tuple(bank.shape) == tuple(packed.shape)
      assert bank.bytes == packed.float().nbytes
  raw = json.dumps(header).encode()
  path = tmp_path / "model.safetensors"
  path.write_bytes(len(raw).to_bytes(8, "little") + raw)
  tensors, _ = read_local_safetensors_header(path)
  observed = verify.qwen3_moe_layout(graph, cfg, tensors)
  assert observed["storage_bytes"] == offset == 24_576
  assert observed["storage_dtype"] == "float16" and graph.model.dtype == "float32"


def test_reconcile_archived_graphs(qwen_layout):
  from checkpoint_cohort import reconcile_layout

  from llm_dag_tracer.repo_probe import header_inventory_sha256

  graph, cfg, archive = qwen_layout
  coverage = {
    "expected": 531,
    "verified": 435,
    "verified_params": 1_541_093_376,
    "index_only": 0,
    "unverified_layout": 96,
    "missing": [],
    "shape_mismatches": [],
  }
  inventory = {
    "unique_params": 30_532_122_624,
    "storage_bytes": 61_064_245_248,
    "matched": 18_867,
    "header_sha256": header_inventory_sha256(archive.tensors),
  }
  report = reconcile_layout(graph, cfg, archive, coverage, inventory)
  assert report["banks"] == 96 and report["matrices"] == 18_432
  counts = graph.summary.param_breakdown
  assert counts is not None
  counts.router -= 1
  counts.moe_shared += 1
  with pytest.raises(ValueError, match="storage (router|moe_shared)"):
    reconcile_layout(graph, cfg, archive, coverage, inventory)
  counts.router += 1
  counts.moe_shared -= 1
  for field in ("active_param_count_incl_embedding", "active_param_count_excl_embedding"):
    saved = getattr(graph.summary, field)
    setattr(graph.summary, field, None)
    with pytest.raises(ValueError, match=field):
      reconcile_layout(graph, cfg, archive, coverage, inventory)
    setattr(graph.summary, field, saved)
  for top in (1, None, True, cfg["num_experts"] + 1):
    with pytest.raises(ValueError, match="top-k"):
      reconcile_layout(graph, dict(cfg, num_experts_per_tok=top), archive, coverage, inventory)
  assert all(w.checkpoint_status is None for w in graph.weights)
  for field in ("verified", "verified_params", "unverified_layout"):
    wrong = dict(coverage, **{field: coverage[field] + 1})
    with pytest.raises(ValueError, match="direct coverage"):
      reconcile_layout(graph, cfg, archive, wrong, inventory)
  for field in inventory:
    wrong = dict(inventory, **{field: 0})
    with pytest.raises(ValueError, match="inventory"):
      reconcile_layout(graph, cfg, archive, coverage, wrong)
