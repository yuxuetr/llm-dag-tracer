"""Check the OpenELM release without trusting repository code."""

import hashlib
import json
from pathlib import Path

import pytest
from generative_cohort import load_pins
from transformers import AutoConfig

from llm_dag_tracer.openelm import compare_release

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = FIXTURES / "upstream/openelm-270m"
RAW = (ROOT / "config.json").read_bytes()
HEADER = (FIXTURES / "headers/openelm-270m.json").read_bytes()
PIN = next(p for p in load_pins(expansion=True) if p["repo"] == "apple/OpenELM-270M")
REV = PIN["revision"]
KV = [3] * 5 + [4] * 7 + [5] * 4
FFN = [
  768,
  1024,
  1280,
  1536,
  1792,
  2048,
  2560,
  2816,
  3072,
  3328,
  3584,
  3840,
  4352,
  4608,
  4864,
  5120,
]


def test_official_mapping():
  with pytest.raises(ValueError, match="custom code"):
    AutoConfig.from_pretrained(ROOT, local_files_only=True, trust_remote_code=False)


def test_release():
  result = compare_release(REV, RAW, HEADER)
  assert result["status"] == "match" and result["issues"] == {}
  assert result["sha256"] == PIN["sha256"] == hashlib.sha256(RAW).hexdigest()
  assert result["revision"] == REV and result["repo"] == PIN["repo"]
  assert result["raw_header_sha256"] == hashlib.sha256(HEADER).hexdigest()
  assert result["shared_embedding"] is True
  layers = result["layers"]
  assert [p["query_heads"] for p in layers] == [4 * h for h in KV]
  assert [p["kv_heads"] for p in layers] == KV
  assert [p["qkv_rows"] for p in layers] == [1152] * 5 + [1536] * 7 + [1920] * 4
  assert [p["ffn_width"] for p in layers] == FFN
  counts = [1280 * (640 * h + 3 * w + 2) + 128 for h, w in zip(KV, FFN, strict=True)]
  assert [p["parameters"] for p in layers] == counts
  inv = result["inventory"]
  assert inv["matched"] == 130 and inv["issues"] == {}
  assert inv["unique_params"] == 271_527_168 == sum(counts) + 32001 * 1280
  assert inv["storage_bytes"] == 1_086_108_672
  assert inv["buffer_bytes"] == inv["quant_aux_bytes"] == 0


@pytest.mark.parametrize("key", ["num_query_heads", "num_kv_heads", "ffn_multipliers"])
def test_positional_declarations(key):
  cfg = json.loads(RAW)
  values = cfg[key]
  values[4], values[12] = values[12], values[4]
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["status"] == "conflict"
  assert set(report["issues"]) == {"config.json/sha256", f"/{key}/4", f"/{key}/12"}
  assert report["issues"][f"/{key}/4"] == {
    "status": "conflict",
    "observed": values[4],
    "expected": values[12],
  }
  values[4], values[12] = values[12], values[4]
  values.pop()
  issues = compare_release(REV, json.dumps(cfg).encode(), HEADER)["issues"]
  assert issues[f"/{key}/15"]["status"] == "unknown"
  cfg[key] = values + values[:2]
  assert f"/{key}/16" in compare_release(REV, json.dumps(cfg).encode(), HEADER)["issues"]


@pytest.mark.parametrize(
  "field,wrong",
  [
    ("num_query_heads", 16),
    ("num_kv_heads", [4] * 16),
    ("ffn_multipliers", 4.0),
    ("share_input_output_layers", False),
    ("normalize_qk_projections", 1),
    ("num_gqa_groups", 2),
    ("head_dim", 128),
    ("ffn_dim_divisor", 128),
    ("qkv_multipliers", [0.5, True]),
    ("architectures", ["LlamaForCausalLM"]),
    ("model_type", "llama"),
    ("num_transformer_layers", 15),
  ],
)
def test_release_edit(field, wrong):
  cfg = json.loads(RAW)
  del cfg[field]
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["issues"]["/" + field]["status"] == "unknown"
  cfg[field] = wrong
  report = compare_release(REV, json.dumps(cfg).encode(), HEADER)
  assert report["status"] == "conflict" and "layers" not in report
  assert any(p.split("/")[1] == field for p in report["issues"])


def test_missing_or_mixed_sources():
  for raw, header in ((None, HEADER), (RAW, None), (None, None)):
    assert compare_release(REV, raw, header)["status"] == "unknown"
  assert compare_release("0" * 40, RAW, HEADER)["status"] == "conflict"
  assert compare_release(REV, RAW, HEADER + b" ")["status"] == "conflict"
  with pytest.raises(ValueError, match="duplicate"):
    compare_release(REV, b'{"vocab_size":1,' + RAW[1:], HEADER)


def test_swapped_stored_projections():
  tensors = json.loads(HEADER)
  a, b = (f"transformer.layers.{i}.attn.qkv_proj.weight" for i in (4, 5))
  tensors[a], tensors[b] = tensors[b], tensors[a]
  report = compare_release(REV, RAW, json.dumps(tensors).encode())
  assert report["status"] == "conflict"
  inv = report["inventory"]
  assert inv["issues"] == {a: ["shape"], b: ["shape"]}
  assert inv["storage_bytes"] == 1_086_108_672 and inv["unique_params"] is None
