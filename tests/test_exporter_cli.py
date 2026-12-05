"""Tests for GraphIR/Model Explorer JSON exporters, PyO3-style string API, and CLI."""

import json
from pathlib import Path

import pytest
from transformers import Qwen2Config

from llm_dag_tracer import (
  GraphIR,
  extract_from_config_json,
  extract_graph,
  extract_graph_json,
  extract_model_explorer_json,
  graph_ir_json_schema,
  to_model_explorer_collection,
  to_model_explorer_node_data,
)
from llm_dag_tracer.cli import main as cli_main


def _sample_qwen_cfg() -> Qwen2Config:
  return Qwen2Config(
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    vocab_size=1024,
    dtype="bfloat16",
  )


def test_pyo3_friendly_json_apis() -> None:
  cfg = _sample_qwen_cfg()
  ir_raw = extract_graph_json(cfg, mode="prefill", seq_len=8)
  ir = GraphIR.model_validate_json(ir_raw)
  assert ir.summary.num_ops > 0
  assert ir.outputs[0].shape == [1, 8, 1024]

  me_raw = extract_model_explorer_json(cfg, mode="prefill", seq_len=8)
  me = json.loads(me_raw)
  assert "label" in me
  assert len(me["graphs"]) == 1
  graph = me["graphs"][0]
  assert graph["id"] == "prefill_seq8_module"
  assert "" in graph["groupNodeAttributes"]
  assert "model/layers.0" in graph["groupNodeAttributes"]
  assert graph["groupNodeAttributes"]["model/layers.0"]["repeat_count"] == "6"
  assert graph["groupNodeAttributes"]["model/layers.0"]["original_layers"] == "0..5"

  # Every op node must expose BOTH inputsMetadata and outputsMetadata with tensor_shape.
  op_nodes = [n for n in graph["nodes"] if n["id"].startswith("op_")]
  assert op_nodes
  for node in op_nodes:
    assert "inputsMetadata" in node
    assert "outputsMetadata" in node
    assert len(node["outputsMetadata"]) >= 1
    for out_meta in node["outputsMetadata"]:
      keys = {a["key"] for a in out_meta["attrs"]}
      assert "tensor_shape" in keys


def test_multi_graph_model_explorer_collection() -> None:
  cfg = _sample_qwen_cfg()
  prefill = extract_graph(cfg, mode="prefill", seq_len=8)
  decode = extract_graph(cfg, mode="decode", cache_len=32)
  col = to_model_explorer_collection([prefill, decode], label="qwen_test")
  assert col["label"] == "qwen_test"
  assert [g["id"] for g in col["graphs"]] == [
    "prefill_seq8_module",
    "decode_cache32_module",
  ]


def test_cli_extract_both_modes_and_formats(tmp_path: Path) -> None:
  cfg_path = tmp_path / "config.json"
  cfg_path.write_text(
    json.dumps({
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 256,
      "intermediate_size": 512,
      "num_hidden_layers": 4,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 1024,
      "dtype": "bfloat16",
    }),
    encoding="utf-8",
  )
  out_dir = tmp_path / "out"
  rc = cli_main([
    "extract",
    str(cfg_path),
    "-o",
    str(out_dir),
    "--mode",
    "both",
    "--seq-len",
    "8",
    "--cache-len",
    "32",
  ])
  assert rc == 0
  assert (out_dir / "graph_ir_prefill.json").is_file()
  assert (out_dir / "graph_ir_decode.json").is_file()
  assert (out_dir / "model_explorer.json").is_file()

  me = json.loads((out_dir / "model_explorer.json").read_text(encoding="utf-8"))
  assert len(me["graphs"]) == 2


def test_extract_from_config_json_in_memory() -> None:
  raw_cfg = json.dumps({
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 1024,
    "dtype": "bfloat16",
  })
  ir_raw = extract_from_config_json(
    raw_cfg, model_id="custom/qwen-in-memory", mode="prefill", seq_len=8
  )
  ir = GraphIR.model_validate_json(ir_raw)
  assert ir.model.model_id == "custom/qwen-in-memory"
  assert ir.layer_folding.original_num_layers == 4
  assert ir.outputs[0].shape == [1, 8, 1024]

  me_raw = extract_from_config_json(
    raw_cfg,
    model_id="custom/qwen-in-memory",
    mode="decode",
    cache_len=32,
    output_format="model_explorer",
  )
  me = json.loads(me_raw)
  assert me["label"] == "custom_qwen-in-memory"
  assert me["graphs"][0]["id"] == "decode_cache32_module"

  with pytest.raises(ValueError, match="model_type"):
    extract_from_config_json(json.dumps({"hidden_size": 256}))


def test_cli_schema_stdout_and_file(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  schema_direct = json.loads(graph_ir_json_schema())
  assert schema_direct["title"] == "GraphIR"
  assert "schema_version" in schema_direct["properties"]
  assert "QuantizationInfo" in schema_direct["$defs"]

  rc_stdout = cli_main(["schema"])
  assert rc_stdout == 0
  stdout_schema = json.loads(capsys.readouterr().out)
  assert stdout_schema == schema_direct

  out_file = tmp_path / "schemas" / "graph_ir.schema.json"
  rc_file = cli_main(["schema", "-o", str(out_file), "--compact"])
  assert rc_file == 0
  file_text = out_file.read_text(encoding="utf-8")
  assert "\n" not in file_text.strip()
  assert json.loads(file_text) == schema_direct


def test_model_explorer_node_data_heatmap_export(tmp_path: Path) -> None:
  cfg = _sample_qwen_cfg()
  prefill = extract_graph(cfg, mode="prefill", seq_len=8)
  decode = extract_graph(cfg, mode="decode", cache_len=32)

  flops_nd = to_model_explorer_node_data([prefill, decode], metric="flops")
  assert "prefill_seq8_module" in flops_nd
  assert "decode_cache32_module" in flops_nd
  pre_graph_nd = flops_nd["prefill_seq8_module"]
  assert pre_graph_nd["name"] == "FLOPs"
  assert pre_graph_nd["gradient"][0]["stop"] == 0
  assert pre_graph_nd["gradient"][-1]["stop"] == 1
  assert len(pre_graph_nd["results"]) > 0
  assert all(
    isinstance(entry["value"], int) and entry["value"] > 0
    for entry in pre_graph_nd["results"].values()
  )

  cfg_path = tmp_path / "config.json"
  cfg_path.write_text(
    json.dumps({
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 256,
      "intermediate_size": 512,
      "num_hidden_layers": 4,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 1024,
      "dtype": "bfloat16",
    }),
    encoding="utf-8",
  )
  out_dir = tmp_path / "out_nd"
  rc = cli_main([
    "extract",
    str(cfg_path),
    "-o",
    str(out_dir),
    "--seq-len",
    "8",
    "--with-node-data",
  ])
  assert rc == 0
  flops_file = out_dir / "node_data_flops.json"
  act_file = out_dir / "node_data_activation_bytes.json"
  assert flops_file.is_file()
  assert act_file.is_file()
  flops_payload = json.loads(flops_file.read_text(encoding="utf-8"))
  act_payload = json.loads(act_file.read_text(encoding="utf-8"))
  assert "prefill_seq8_module" in flops_payload
  assert "prefill_seq8_module" in act_payload
  assert act_payload["prefill_seq8_module"]["name"] == "Activation Bytes"


def test_cli_enrichment_toggle_and_model_explorer_attrs(
  tmp_path: Path, capsys: object
) -> None:
  import struct

  repo_dir = tmp_path / "mini_qwen"
  repo_dir.mkdir()
  cfg = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 512,
    "dtype": "bfloat16",
  }
  (repo_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
  (repo_dir / "generation_config.json").write_text(
    json.dumps({"do_sample": True, "temperature": 0.7, "top_p": 0.9, "eos_token_id": [151645]}),
    encoding="utf-8",
  )
  (repo_dir / "tokenizer_config.json").write_text(
    json.dumps({
      "tokenizer_class": "Qwen2TokenizerFast",
      "model_max_length": 32768,
      "added_tokens_decoder": {
        "1": {"content": "<|im_start|>", "special": True},
        "2": {"content": "<|fim|>", "special": False},
      },
    }),
    encoding="utf-8",
  )
  sf_header = json.dumps({
    "__metadata__": {"format": "pt"},
    "model.layers.0.self_attn.q_proj.weight": {
      "dtype": "F8_E4M3",
      "shape": [128, 128],
      "data_offsets": [0, 16384],
    },
  }).encode("utf-8")
  (repo_dir / "model.safetensors").write_bytes(
    struct.pack("<Q", len(sf_header)) + sf_header
  )

  out_enriched = tmp_path / "out_enriched"
  assert cli_main(["extract", str(repo_dir), "-o", str(out_enriched), "--seq-len", "8"]) == 0
  stdout = capsys.readouterr().out  # type: ignore[attr-defined]
  assert "ckpt  :" in stdout
  assert "tok   :" in stdout
  assert "gen   :" in stdout

  ir_data = json.loads((out_enriched / "graph_ir.json").read_text(encoding="utf-8"))
  assert ir_data["summary"]["actual_checkpoint_bytes"] == 16384
  assert ir_data["enrichment"]["repo_kind"] == "transformers"
  assert ir_data["enrichment"]["tokenizer"]["added_tokens_count"] == 2
  assert ir_data["enrichment"]["tokenizer"]["special_tokens_count"] == 1

  me_data = json.loads((out_enriched / "model_explorer.json").read_text(encoding="utf-8"))
  root_attrs = me_data["graphs"][0]["groupNodeAttributes"][""]
  assert root_attrs["repo_kind"] == "transformers"
  assert "checkpoint" in root_attrs
  assert "tokenizer" in root_attrs
  assert "generation" in root_attrs
  q_node = next(n for n in me_data["graphs"][0]["nodes"] if n["label"] == "q_proj")
  assert any("[ckpt:float8_e4m3fn]" in a["value"] for a in q_node["attrs"])

  out_plain = tmp_path / "out_plain"
  assert (
    cli_main([
      "extract",
      str(repo_dir),
      "-o",
      str(out_plain),
      "--seq-len",
      "8",
      "--no-enrich",
    ])
    == 0
  )
  plain_data = json.loads((out_plain / "graph_ir.json").read_text(encoding="utf-8"))
  assert plain_data["enrichment"] is None
  assert plain_data["summary"]["actual_checkpoint_bytes"] is None

  gguf_dir = tmp_path / "gguf_only"
  gguf_dir.mkdir()
  (gguf_dir / "model-q4_k_m.gguf").write_bytes(b"GGUF")
  import pytest

  with pytest.raises(ValueError, match="GGUF-only repository"):
    extract_graph_json(str(gguf_dir))
