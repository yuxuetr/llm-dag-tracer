"""Independent release, native-only and recurrent controls for NX-AI/xLSTM-7b."""

import json

import pytest
import torch
from huggingface_hub.errors import StrictDataclassFieldValidationError
from test_sharded_headers import BAMBA, unpack_pair
from transformers import AutoConfig, xLSTMConfig

from llm_dag_tracer.xlstm import NativeControl, compare_release

REPO = "NX-AI/xLSTM-7b"
REQUESTED = {
  "chunkwise_kernel": "chunkwise--triton_xl_chunk",
  "sequence_kernel": "native_sequence__triton",
  "step_kernel": "triton",
}
NATIVE = {
  "chunkwise_kernel": "chunkwise--native_autograd",
  "sequence_kernel": "native_sequence__native",
  "step_kernel": "native",
}


@pytest.fixture()
def pair(tmp_path):
  return unpack_pair(tmp_path, REPO)


def test_native_config_rejects_all_requested_kernels(pair):
  raw, index, _ = pair
  with pytest.raises(StrictDataclassFieldValidationError, match="chunkwise_kernel"):
    AutoConfig.from_pretrained(index.parent, local_files_only=True, trust_remote_code=False)
  for field, value in REQUESTED.items():
    assert json.loads(raw)[field] == value
    with pytest.raises(StrictDataclassFieldValidationError, match=field):
      xLSTMConfig.from_dict({field: value})


@pytest.mark.parametrize(
  "field,wrong",
  [
    ("head_dim", 256),
    ("num_heads", 16),
    ("num_blocks", 31),
    ("qk_dim_factor", 1.0),
    ("ffn_proj_factor", 2.66),
    ("gate_soft_cap", 30.0),
    ("use_bias", 0),
    ("chunk_size", 32),
    ("weight_mode", "fused"),
    ("inference_state_dtype", "bfloat16"),
    *NATIVE.items(),
  ],
)
def test_release_edits(pair, field, wrong):
  raw, _, lock = pair
  cfg = json.loads(raw)
  original = cfg.pop(field)
  for status in ("unknown", "conflict"):
    edited = json.dumps(cfg).encode()
    result = compare_release(lock["revision"], edited)
    assert set(result["issues"]) == {"config.json/sha256", "/" + field}
    issue = result["issues"]["/" + field]
    assert issue["status"] == status and issue["expected"] == original
    if status == "conflict":
      assert issue["observed"] == wrong
    with pytest.raises(ValueError, match=field):
      NativeControl(lock["revision"], edited)
    cfg[field] = wrong


def test_release_identity(pair, tmp_path):
  raw, _, lock = pair
  revision = lock["revision"]
  assert compare_release(revision, None)["status"] == "unknown"
  with pytest.raises(ValueError, match="revision"):
    NativeControl("a" * 40, raw)
  with pytest.raises(ValueError, match="num_hidden_layers"):
    NativeControl(revision, json.dumps(dict(json.loads(raw), num_hidden_layers=1)).encode())
  neighbor, other, _ = unpack_pair(tmp_path, BAMBA)
  with pytest.raises(ValueError, match="model_type"):
    NativeControl(revision, neighbor)
  control = NativeControl(revision, raw)
  with pytest.raises(ValueError, match="index digest"):
    control.inventory(other)
  assert control.inventory(None)["status"] == "unknown"


def test_native_full_inventory(pair):
  raw, index, lock = pair
  control = NativeControl(lock["revision"], raw)
  report = control.report
  assert report["status"] == "match" and report["issues"] == {}
  assert report["sha256"] == lock["raw_sha256"]
  assert report["requested_kernels"] == REQUESTED and report["native_kernels"] == NATIVE
  assert report["requested_backend_verified"] is False
  assert report["paper_vocab_size"] == 50257 and report["vocab_size"] == 50304
  assert (report["qk_head_dim"], report["v_head_dim"], report["ffn_width"]) == (256, 512, 10944)
  assert (index.parent / "config.json").read_bytes() == raw
  model = control.model
  assert type(model).__name__ == "xLSTMForCausalLM"
  assert model.lm_head.weight is not model.backbone.embeddings.weight
  assert all(t.is_meta and t.dtype == torch.float32 for t in model.parameters())
  assert len(model.backbone.blocks) == 32
  for block in model.backbone.blocks:
    layer = block.mlstm_layer
    assert layer.q.weight.shape == layer.k.weight.shape == (2048, 4096)
    assert layer.v.weight.shape == layer.ogate_preact.weight.shape == (4096, 4096)
    assert layer.igate_preact.bias.shape == layer.fgate_preact.bias.shape == (8,)
    assert layer.ogate_preact.bias is None
    assert isinstance(layer.ogate_act_fn, torch.nn.Sigmoid)
    assert isinstance(block.ffn.act_fn, torch.nn.SiLU)
    assert block.ffn.proj_up_gate.weight.shape == (10944, 4096)
  result = control.inventory(index)
  assert result["status"] == "matched_inventory" and result["issues"] == {}
  assert result["shards"] == 6 and result["matched"] == 483
  assert result["index_sha256"] == lock["header"]["sha256"]
  assert result["unique_params"] == sum(p.numel() for p in model.parameters()) == 6_865_424_896
  assert result["storage_bytes"] == 27_461_699_584
  layer = model.backbone.blocks[31].mlstm_layer
  layer.fgate_preact.bias = None
  with pytest.raises(ValueError, match=r"blocks\.31\.mlstm_layer\.fgate_preact.bias"):
    control.inventory(index)


def test_wrong_header(pair):
  raw, index, lock = pair
  shard = index.parent / max(lock["header"]["shards"])
  data = shard.read_bytes()
  shard.write_bytes(data.replace(b'"F32"', b'"F16"', 1))
  with pytest.raises(ValueError, match="digest"):
    NativeControl(lock["revision"], raw).inventory(index)
