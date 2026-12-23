"""Tests for GraphIR/Model Explorer JSON exporters, PyO3-style string API, and CLI."""

import hashlib
import json
from pathlib import Path

import pytest
from transformers import Qwen2Config

from llm_dag_tracer import (
  GraphIR,
  discover_components,
  discover_components_json,
  extract_bundle,
  extract_from_config_json,
  extract_graph,
  extract_graph_json,
  extract_model_explorer_json,
  graph_ir_json_schema,
  to_model_explorer_collection,
  to_model_explorer_node_data,
)
from llm_dag_tracer.cli import main as cli_main
from llm_dag_tracer.verify import elementwise_flops, operator_work, sdpa_work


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
  for graph in col["graphs"]:
    attrs = graph["groupNodeAttributes"][""]
    assert "text component" in attrs["full_params"]
    assert "parent_unique_params" not in attrs
  assert [g["id"] for g in col["graphs"]] == [
    "prefill_seq8_module",
    "decode_cache32_module",
  ]


def test_cli_extract_both_modes_and_formats(tmp_path: Path) -> None:
  cfg_path = tmp_path / "config.json"
  cfg_path.write_text(
    json.dumps(
      {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 1024,
        "dtype": "bfloat16",
      }
    ),
    encoding="utf-8",
  )
  out_dir = tmp_path / "out"
  args = ["extract", str(cfg_path), "--mode", "both", "--seq-len", "8", "--cache-len", "32"]
  assert cli_main([*args, "-o", str(out_dir)]) == 0
  assert (out_dir / "graph_ir_prefill.json").is_file()
  assert (out_dir / "graph_ir_decode.json").is_file()
  assert (out_dir / "model_explorer.json").is_file()

  me = json.loads((out_dir / "model_explorer.json").read_text(encoding="utf-8"))
  assert len(me["graphs"]) == 2
  assert not (out_dir / "elementwise_flops.json").exists()
  assert not (out_dir / "operator_work.json").exists()
  assert not (out_dir / "sdpa_work.json").exists()

  extra = tmp_path / "extra"
  assert (
    cli_main(
      [
        *args,
        "-o",
        str(extra),
        "--with-elementwise-flops",
        "--with-operator-work",
        "--with-sdpa-work",
      ]
    )
    == 0
  )
  for path in out_dir.glob("*.json"):
    assert path.read_bytes() == (extra / path.name).read_bytes()
  reports = json.loads((extra / "elementwise_flops.json").read_bytes())
  assert [(r["mode"], r["seq_len"], r["cache_len"]) for r in reports] == [
    ("prefill", 8, 0),
    ("decode", 1, 32),
  ]
  unfolded = tmp_path / "unfolded"
  assert cli_main([*args, "-o", str(unfolded), "--with-operator-work", "--no-fold-layers"]) == 0
  assert not (unfolded / "elementwise_flops.json").exists()
  work = json.loads((extra / "operator_work.json").read_bytes())
  full = json.loads((unfolded / "operator_work.json").read_bytes())
  for report, wide, baseline in zip(reports, work, full, strict=True):
    graph = GraphIR.model_validate_json((extra / f"graph_ir_{report['mode']}.json").read_bytes())
    assert report == elementwise_flops(graph)
    assert report["config_sha256"] == graph.model.config_sha256
    assert report["counts"]["unknown"] == 0
    assert report["expanded_subtotal"] > report["traced_subtotal"] > 0
    assert wide == operator_work(graph)
    assert wide["mode"] == baseline["mode"] == report["mode"]
    assert wide["counts"]["unknown"] == baseline["counts"]["unknown"] == 0
    assert wide["expanded_subtotal"] == baseline["traced_subtotal"] > report["expanded_subtotal"]
    assert wide["expanded_other"] == baseline["traced_other"]
    assert wide["expanded_other"]["rsqrt"] > 0 and wide["expanded_other"]["exp"] > 0
  assert not (unfolded / "sdpa_work.json").exists()
  separate = tmp_path / "sdpa"
  assert cli_main([*args, "-o", str(separate), "--with-sdpa-work", "--no-fold-layers"]) == 0
  assert not (separate / "operator_work.json").exists()
  folded = json.loads((extra / "sdpa_work.json").read_bytes())
  detailed = json.loads((separate / "sdpa_work.json").read_bytes())
  for mode, report, reference in zip(("prefill", "decode"), folded, detailed, strict=True):
    graph = GraphIR.model_validate_json((extra / f"graph_ir_{mode}.json").read_bytes())
    assert sdpa_work(graph) == report
    assert report["mode"] == reference["mode"] == mode
    assert report["expanded"] == reference["traced"]
    assert report["counts"]["match"] == len(report["rows"]) > 0
    assert reference["counts"]["match"] == len(reference["rows"]) == 4
    scores = 4 * 4 * (8 * 8 if mode == "prefill" else 33)
    assert report["expanded"]["matrix_flops"] == 2 * scores * (64 + 64)


def test_extract_from_config_json_in_memory() -> None:
  raw_cfg = json.dumps(
    {
      "model_type": "qwen2",
      "architectures": ["Qwen2ForCausalLM"],
      "hidden_size": 256,
      "intermediate_size": 512,
      "num_hidden_layers": 4,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "vocab_size": 1024,
      "dtype": "bfloat16",
    }
  )
  ir_raw = extract_from_config_json(
    raw_cfg, model_id="custom/qwen-in-memory", mode="prefill", seq_len=8
  )
  ir = GraphIR.model_validate_json(ir_raw)
  assert ir.model.model_id == "custom/qwen-in-memory"
  assert (
    ir.model.config_sources["raw_config_sha256"] == hashlib.sha256(raw_cfg.encode()).hexdigest()
  )
  assert ir.model.source_revision is None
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


def test_cli_schema_stdout_and_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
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
    json.dumps(
      {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 1024,
        "dtype": "bfloat16",
      }
    ),
    encoding="utf-8",
  )
  out_dir = tmp_path / "out_nd"
  rc = cli_main(
    [
      "extract",
      str(cfg_path),
      "-o",
      str(out_dir),
      "--seq-len",
      "8",
      "--with-node-data",
    ]
  )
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


def test_cli_enrichment_toggle_and_model_explorer_attrs(tmp_path: Path, capsys: object) -> None:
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
    json.dumps(
      {
        "tokenizer_class": "Qwen2TokenizerFast",
        "model_max_length": 32768,
        "added_tokens_decoder": {
          "1": {"content": "<|im_start|>", "special": True},
          "2": {"content": "<|fim|>", "special": False},
        },
      }
    ),
    encoding="utf-8",
  )
  sf_header = json.dumps(
    {
      "__metadata__": {"format": "pt"},
      "model.layers.0.self_attn.q_proj.weight": {
        "dtype": "F8_E4M3",
        "shape": [128, 128],
        "data_offsets": [0, 16384],
      },
    }
  ).encode("utf-8")
  (repo_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(sf_header)) + sf_header)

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
    cli_main(
      [
        "extract",
        str(repo_dir),
        "-o",
        str(out_plain),
        "--seq-len",
        "8",
        "--no-enrich",
      ]
    )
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


def test_discover_components_across_repo_kinds(tmp_path: Path) -> None:
  tf_dir = tmp_path / "qwen_repo"
  tf_dir.mkdir()
  (tf_dir / "config.json").write_text(_sample_qwen_cfg().to_json_string(), encoding="utf-8")
  tf_info = json.loads(discover_components_json(tf_dir))
  assert tf_info["repo_kind"] == "transformers"
  assert tf_info["components"] == ["auto"]
  assert tf_info["pipeline_class"] is None

  diff_dir = tmp_path / "diff_repo"
  diff_dir.mkdir()
  (diff_dir / "model_index.json").write_text(
    json.dumps(
      {
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
      }
    ),
    encoding="utf-8",
  )
  diff_info = discover_components(diff_dir)
  assert diff_info["repo_kind"] == "diffusers"
  assert diff_info["pipeline_class"] == "FluxPipeline"
  assert diff_info["components"] == ["text_encoder", "transformer", "vae_encoder", "vae_decoder"]

  lerobot_dir = tmp_path / "act_repo"
  lerobot_dir.mkdir()
  (lerobot_dir / "config.json").write_text(
    json.dumps({"type": "act", "input_features": {}, "output_features": {}}),
    encoding="utf-8",
  )
  lr_info = discover_components(lerobot_dir)
  assert lr_info["repo_kind"] == "lerobot"
  assert lr_info["lerobot_policy_type"] == "act"
  assert lr_info["components"] == ["policy"]

  adapter_dir = tmp_path / "lora_repo"
  adapter_dir.mkdir()
  (adapter_dir / "adapter_config.json").write_text(
    json.dumps({"peft_type": "LORA", "r": 8, "lora_alpha": 16}),
    encoding="utf-8",
  )
  with pytest.raises(ValueError, match="base_model_name_or_path"):
    discover_components(adapter_dir)
  lora_info = discover_components(adapter_dir, base_model=tf_dir)
  assert lora_info["repo_kind"] == "peft_adapter"
  assert lora_info["base_model"] == str(tf_dir)
  assert lora_info["components"] == ["auto"]

  gguf_dir = tmp_path / "gguf_repo"
  gguf_dir.mkdir()
  (gguf_dir / "model.gguf").write_bytes(b"GGUF")
  with pytest.raises(ValueError, match="GGUF-only repository"):
    discover_components(gguf_dir)


def test_extract_bundle_single_pass_and_config_json(monkeypatch: pytest.MonkeyPatch) -> None:
  import llm_dag_tracer as pkg

  calls = 0
  orig_trace_model = pkg.trace_model

  def counting_trace_model(*args: object, **kwargs: object) -> GraphIR:
    nonlocal calls
    calls += 1
    return orig_trace_model(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(pkg, "trace_model", counting_trace_model)

  cfg_text = _sample_qwen_cfg().to_json_string()
  bundle = extract_bundle(
    config_json=cfg_text,
    model_id="inline/qwen-bundle",
    modes=("prefill", "decode"),
    seq_len=8,
    cache_len=16,
    include_model_explorer=True,
    include_node_data=True,
    indent=None,
  )
  # Exactly one trace_model invocation per requested mode even with both ME + NodeData enabled.
  assert calls == 2
  assert len(bundle["irs_json"]) == 2
  irs = [GraphIR.model_validate_json(raw) for raw in bundle["irs_json"]]
  assert [ir.trace.mode for ir in irs] == ["prefill", "decode"]
  assert all(ir.model.model_id == "inline/qwen-bundle" for ir in irs)
  digest = hashlib.sha256(cfg_text.encode()).hexdigest()
  assert all(ir.model.config_sources["raw_config_sha256"] == digest for ir in irs)

  me = json.loads(bundle["model_explorer_json"])
  assert len(me["graphs"]) == 2
  flops_nd = json.loads(bundle["node_data_flops_json"])
  act_nd = json.loads(bundle["node_data_activation_bytes_json"])
  assert len(flops_nd) == 2
  assert len(act_nd) == 2

  with pytest.raises(ValueError, match="exactly one"):
    extract_bundle()
  with pytest.raises(ValueError, match="at least one TraceMode"):
    extract_bundle(config_json=cfg_text, modes=())
  with pytest.raises(ValueError, match="Unsupported trace mode"):
    extract_bundle(config_json=cfg_text, modes=("eval",))  # type: ignore[arg-type]


def test_builtin_architecture_listing_resolution_and_extract_bundle() -> None:
  from llm_dag_tracer import (
    list_builtin_architectures,
    list_builtin_architectures_json,
    resolve_builtin_arch_config,
  )
  from llm_dag_tracer.cli import main as cli_main

  causal = list_builtin_architectures(family="causal-lm")
  assert len(causal) >= 200
  llama_entry = next(
    (e for e in causal if e["model_type"] == "llama" and e["class_name"] == "LlamaForCausalLM"),
    None,
  )
  assert llama_entry is not None
  assert llama_entry["config_class"] == "LlamaConfig"
  assert llama_entry["families"] == ["causal-lm"]

  # Tuple-valued mappings (e.g. DeiT in vision) must be flattened cleanly.
  vision = list_builtin_architectures(family="vision")
  assert any(e["class_name"] == "DeiTForImageClassification" for e in vision)
  assert any(e["class_name"] == "DeiTForImageClassificationWithTeacher" for e in vision)

  all_entries = json.loads(list_builtin_architectures_json(family="all"))
  assert len(all_entries) >= len(causal)

  with pytest.raises(ValueError, match="Unsupported architecture family"):
    list_builtin_architectures(family="nonexistent")  # type: ignore[arg-type]

  cfg_by_cls, id_cls = resolve_builtin_arch_config("LlamaForCausalLM")
  cfg_by_mt, id_mt = resolve_builtin_arch_config("llama")
  cfg_ci, id_ci = resolve_builtin_arch_config("llamaforcausallm", model_id="custom/llama")
  assert cfg_by_cls.model_type == "llama"
  assert cfg_by_cls.architectures == ["LlamaForCausalLM"]
  assert id_cls == "transformers/LlamaForCausalLM"
  assert cfg_by_mt.model_type == "llama"
  assert id_mt == "transformers/LlamaForCausalLM"
  assert cfg_ci.model_type == "llama"
  assert id_ci == "custom/llama"

  with pytest.raises(ValueError, match="Did you mean"):
    resolve_builtin_arch_config("LlamaForCausalL")

  bundle = extract_bundle(
    arch="LlamaForCausalLM",
    modes=("prefill", "decode"),
    granularity="aten",
    seq_len=8,
    cache_len=16,
    include_model_explorer=False,
    indent=None,
  )
  assert len(bundle["irs_json"]) == 2
  pre_ir = GraphIR.model_validate_json(bundle["irs_json"][0])
  dec_ir = GraphIR.model_validate_json(bundle["irs_json"][1])
  assert pre_ir.model.model_type == "llama"
  assert pre_ir.model.architectures == ["LlamaForCausalLM"]
  assert pre_ir.trace.granularity == "aten"
  assert pre_ir.trace.export_strategy == "export_non_strict"
  assert pre_ir.layer_folding.folded is True
  assert pre_ir.layer_folding.traced_num_layers == 1
  assert "nn.Linear" not in pre_ir.summary.op_counts
  assert any(op.startswith("aten.") for op in pre_ir.summary.op_counts)
  assert dec_ir.trace.mode == "decode"
  assert all(-1 not in t.shape for n in pre_ir.nodes for t in n.outputs)
  assert all(-1 not in t.shape for n in dec_ir.nodes for t in n.outputs)

  with pytest.raises(ValueError, match="exactly one"):
    extract_bundle(model_source="foo", arch="llama")

  assert cli_main(["archs", "--family", "speech", "--json", "--compact"]) == 0


def test_offline_mock_auto_map_modeling_py_trust_remote_code(tmp_path: Path) -> None:
  from llm_dag_tracer import extract_graph

  repo = tmp_path / "mock_custom_repo"
  repo.mkdir()
  (repo / "configuration_mock_decoder.py").write_text(
    (
      "from transformers import PretrainedConfig\n\n"
      "class MockDecoderConfig(PretrainedConfig):\n"
      "  model_type = 'mock_custom_decoder'\n"
      "  def __init__(\n"
      "    self,\n"
      "    vocab_size=128,\n"
      "    hidden_size=32,\n"
      "    intermediate_size=64,\n"
      "    num_hidden_layers=4,\n"
      "    **kwargs,\n"
      "  ):\n"
      "    super().__init__(**kwargs)\n"
      "    self.vocab_size = vocab_size\n"
      "    self.hidden_size = hidden_size\n"
      "    self.intermediate_size = intermediate_size\n"
      "    self.num_hidden_layers = num_hidden_layers\n"
    ),
    encoding="utf-8",
  )
  (repo / "modeling_mock_decoder.py").write_text(
    (
      "import torch\n"
      "from torch import nn\n"
      "from transformers import PreTrainedModel\n"
      "from transformers.modeling_outputs import CausalLMOutputWithPast\n"
      "from .configuration_mock_decoder import MockDecoderConfig\n\n"
      "class MockBlock(nn.Module):\n"
      "  def __init__(self, cfg):\n"
      "    super().__init__()\n"
      "    self.up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)\n"
      "    self.down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)\n"
      "  def forward(self, x):\n"
      "    return x + self.down(nn.functional.silu(self.up(x)))\n\n"
      "class MockDecoderBackbone(nn.Module):\n"
      "  def __init__(self, cfg):\n"
      "    super().__init__()\n"
      "    self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)\n"
      "    self.layers = nn.ModuleList([MockBlock(cfg) for _ in range(cfg.num_hidden_layers)])\n"
      "  def forward(self, input_ids):\n"
      "    h = self.embed_tokens(input_ids)\n"
      "    for layer in self.layers:\n"
      "      h = layer(h)\n"
      "    return h\n\n"
      "class MockDecoderForCausalLM(PreTrainedModel):\n"
      "  config_class = MockDecoderConfig\n"
      "  def __init__(self, config):\n"
      "    super().__init__(config)\n"
      "    self.model = MockDecoderBackbone(config)\n"
      "    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)\n"
      "  def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **kwargs):\n"
      "    return CausalLMOutputWithPast(logits=self.lm_head(self.model(input_ids)))\n"
    ),
    encoding="utf-8",
  )
  (repo / "config.json").write_text(
    json.dumps(
      {
        "model_type": "mock_custom_decoder",
        "architectures": ["MockDecoderForCausalLM"],
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "torch_dtype": "float32",
        "auto_map": {
          "AutoConfig": "configuration_mock_decoder.MockDecoderConfig",
          "AutoModelForCausalLM": "modeling_mock_decoder.MockDecoderForCausalLM",
        },
      }
    ),
    encoding="utf-8",
  )

  # Default trust_remote_code=False must reject custom auto_map code.
  with pytest.raises(ValueError, match="mock_custom_decoder|trust_remote_code|custom code"):
    extract_graph(repo, trust_remote_code=False)

  # Explicit trust_remote_code=True loads and traces zero-weight with layer folding.
  ir = extract_graph(repo, trust_remote_code=True, fold_layers=True, seq_len=8)
  assert ir.model.model_type == "mock_custom_decoder"
  assert ir.trace.export_strategy == "export_non_strict"
  assert ir.layer_folding.folded is True
  assert ir.layer_folding.original_num_layers == 4
  assert ir.layer_folding.traced_num_layers == 1
  # embed (128*32) + 4 * (up 32*64 + down 64*32) + lm_head (32*128) = 24576
  assert ir.summary.full_param_count == 128 * 32 + 4 * (32 * 64 + 64 * 32) + 32 * 128
  assert ir.outputs[0].shape == [1, 8, 128]
  assert all(-1 not in t.shape for n in ir.nodes for t in n.outputs)
  assert any("modeling_mock_decoder.py" in n.source_file for n in ir.nodes)


def test_cli_default_auto_component_resolves_concrete_display_labels(tmp_path: Path) -> None:
  """Verifies CLI default `--component auto` renders concrete resolved labels across modalities."""
  repo_root = Path(__file__).resolve().parents[1]
  examples = repo_root / "examples" / "configs"
  checks: list[tuple[str, list[str], str]] = [
    ("vit_arch", ["--arch", "ViTForImageClassification"], "vision"),
    ("siglip2_arch", ["--arch", "Siglip2ForImageClassification"], "vision"),
    ("wav2vec2_arch", ["--arch", "wav2vec2"], "audio"),
    ("whisper_prefill", ["--arch", "whisper", "--mode", "prefill"], "audio"),
    ("whisper_decode", ["--arch", "whisper", "--mode", "decode"], "decoder"),
    ("musicgen_arch", ["--arch", "musicgen"], "decoder"),
    ("flux_pipe", [str(examples / "flux_mini")], "transformer"),
    ("lerobot_act", [str(examples / "lerobot_act_mini")], "policy"),
  ]
  for name, cli_args, expected_comp in checks:
    out_dir = tmp_path / name
    rc = cli_main(["extract", *cli_args, "-o", str(out_dir), "--seq-len", "8", "--compact"])
    assert rc == 0, name
    ir_data = json.loads((out_dir / "graph_ir.json").read_text(encoding="utf-8"))
    me_data = json.loads((out_dir / "model_explorer.json").read_text(encoding="utf-8"))
    assert ir_data["model"]["component"] == expected_comp, name
    assert "auto" not in me_data["graphs"][0]["id"], (name, me_data["graphs"][0]["id"])
    assert ir_data["summary"]["num_ops"] > 0, name


def test_cli_components_probe_and_archs_filter(
  tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
  import struct

  # 1. Local Transformers repo with quantization, safetensors, tokenizer, generation.
  tf_dir = tmp_path / "tf_repo"
  tf_dir.mkdir()
  (tf_dir / "config.json").write_text(
    json.dumps(
      {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 512,
        "max_position_embeddings": 32768,
        "torch_dtype": "bfloat16",
        "quantization_config": {
          "quant_method": "fp8",
          "fmt": "e4m3",
          "weight_block_size": [128, 128],
        },
      }
    ),
    encoding="utf-8",
  )
  (tf_dir / "tokenizer_config.json").write_text(
    json.dumps({"tokenizer_class": "Qwen2TokenizerFast", "model_max_length": 32768}),
    encoding="utf-8",
  )
  (tf_dir / "generation_config.json").write_text(
    json.dumps({"do_sample": True, "temperature": 0.6, "eos_token_id": [151645]}),
    encoding="utf-8",
  )
  header = json.dumps(
    {
      "__metadata__": {"format": "pt"},
      "model.embed_tokens.weight": {
        "dtype": "BF16",
        "shape": [512, 128],
        "data_offsets": [0, 131072],
      },
    }
  ).encode("utf-8")
  (tf_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)

  # 2. components human & --json + --compact guard.
  assert cli_main(["components", str(tf_dir)]) == 0
  assert capsys.readouterr().out.strip().splitlines() == ["auto"]

  assert cli_main(["components", str(tf_dir), "--json", "--compact"]) == 0
  comp_raw = capsys.readouterr().out
  assert "\n" not in comp_raw.strip()
  comp_obj = json.loads(comp_raw)
  assert comp_obj["repo_kind"] == "transformers"
  assert comp_obj["components"] == ["auto"]

  assert cli_main(["components", str(tf_dir), "--compact"]) == 2
  assert "--compact requires --json" in capsys.readouterr().err

  # 3. probe --json & human output (incl. GGUF non-fatal report).
  assert cli_main(["probe", str(tf_dir), "--json", "--compact"]) == 0
  probe_obj = json.loads(capsys.readouterr().out)
  assert probe_obj["hub"] == "local"
  assert probe_obj["repo_kind"] == "transformers"
  assert probe_obj["traceable_components"] == ["auto"]
  assert probe_obj["config_summary"]["model_type"] == "qwen2"
  assert probe_obj["config_summary"]["quantization"]["quant_method"] == "fp8"
  assert probe_obj["safetensors"][0]["total_bytes"] == 131072

  assert cli_main(["probe", str(tf_dir)]) == 0
  probe_human = capsys.readouterr().out
  assert "[probe]" in probe_human
  assert "  quant : fp8" in probe_human
  assert "  ckpt  : root:" in probe_human
  assert "  tok   : Qwen2TokenizerFast" in probe_human
  assert "  gen   : sample=True" in probe_human

  gguf_dir = tmp_path / "gguf_repo"
  gguf_dir.mkdir()
  (gguf_dir / "tiny-q4.gguf").write_bytes(b"GGUF")
  assert cli_main(["probe", str(gguf_dir)]) == 0
  gguf_human = capsys.readouterr().out
  assert "kind=gguf" in gguf_human
  assert "tiny-q4.gguf" in gguf_human

  assert cli_main(["probe", str(tf_dir), "--compact"]) == 2
  assert "--compact requires --json" in capsys.readouterr().err

  # 4. archs --filter (case-insensitive on model_type or class_name).
  assert (
    cli_main(["archs", "--family", "causal-lm", "--filter", "QWEN3", "--json", "--compact"]) == 0
  )
  filtered = json.loads(capsys.readouterr().out)
  assert filtered
  assert all(
    "qwen3" in e["model_type"].lower() or "qwen3" in e["class_name"].lower() for e in filtered
  )

  assert cli_main(["archs", "--filter", "LlamaForCausalLM"]) == 0
  arch_lines = capsys.readouterr().out.strip().splitlines()
  assert any("LlamaForCausalLM" in line for line in arch_lines)

  assert cli_main(["archs", "--compact"]) == 2
  assert "--compact requires --json" in capsys.readouterr().err
