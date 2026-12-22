"""Command-line interface for llm-dag-tracer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

from llm_dag_tracer.exporter import (
  _format_bytes,
  _format_count,
  _format_flops,
  format_adapter_summary,
  format_generation_summary,
  format_preprocessor_summary,
  format_quantization_summary,
  format_safetensors_summary,
  format_tokenizer_summary,
  write_graph_ir,
  write_model_explorer,
  write_model_explorer_node_data,
)
from llm_dag_tracer.meta_loader import (
  list_builtin_architectures,
  resolve_builtin_arch_config,
)
from llm_dag_tracer.repo_probe import probe_repository_report, repo_session_scope
from llm_dag_tracer.schema import (
  GenerationInfo,
  GraphIR,
  PreprocessorInfo,
  QuantizationInfo,
  TokenizerInfo,
  TraceMode,
)
from llm_dag_tracer.tracer import discover_components, trace_components, trace_model

CliMode = Literal["prefill", "decode", "both"]


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="llm-dag-tracer",
    description=(
      "Zero-weight Hugging Face LLM architecture DAG & per-operator shape extractor."
    ),
  )
  sub = parser.add_subparsers(dest="command", required=True)

  extract_cmd = sub.add_parser(
    "extract",
    help="Trace a Hugging Face repo ID or local config.json into GraphIR / Model Explorer JSON.",
  )
  extract_cmd.add_argument(
    "model",
    nargs="?",
    default=None,
    help="Hugging Face repo ID (e.g. Qwen/Qwen2.5-7B-Instruct), local dir, or config.json path.",
  )
  extract_cmd.add_argument(
    "--arch",
    default=None,
    help="Built-in transformers model_type or class name (e.g. llama, LlamaForCausalLM) using default config.",
  )
  extract_cmd.add_argument(
    "-o",
    "--out-dir",
    type=Path,
    default=Path("out"),
    help="Output directory for generated JSON files (default: ./out).",
  )
  extract_cmd.add_argument(
    "--mode",
    choices=("prefill", "decode", "both"),
    default="prefill",
    help="Execution mode to trace (default: prefill).",
  )
  extract_cmd.add_argument(
    "--component",
    default="auto",
    help=(
      "Sub-model component to trace (e.g. auto, text, vision, audio, encoder, decoder, "
      "transformer, unet, vae, vae_encoder, vae_decoder, text_encoder_2, or "
      "'all' for a multi-graph GraphCollection; default: auto)."
    ),
  )
  extract_cmd.add_argument(
    "--granularity",
    choices=("module", "aten"),
    default="module",
    help="Operator granularity: collapse leaf modules or emit raw ATen ops (default: module).",
  )
  extract_cmd.add_argument(
    "--batch-size",
    type=int,
    default=1,
    help="Batch size for symbolic tracing (default: 1).",
  )
  extract_cmd.add_argument(
    "--seq-len",
    type=int,
    default=16,
    help="Sequence length for prefill mode (default: 16).",
  )
  extract_cmd.add_argument(
    "--cache-len",
    type=int,
    default=128,
    help="Past KV cache length for decode mode (default: 128).",
  )
  extract_cmd.add_argument(
    "--no-fold-layers",
    action="store_true",
    help="Trace all layers without representative-layer folding.",
  )
  extract_cmd.add_argument(
    "--dtype",
    default=None,
    help="Override model dtype (e.g. bfloat16, float16, float32).",
  )
  extract_cmd.add_argument(
    "--attn-impl",
    default="sdpa",
    choices=("sdpa", "eager"),
    help="Attention implementation for tracing (default: sdpa).",
  )
  extract_cmd.add_argument(
    "--trust-remote-code",
    action="store_true",
    help="Allow custom modeling code from Hugging Face repos.",
  )
  extract_cmd.add_argument(
    "--format",
    choices=("both", "ir", "model-explorer"),
    default="both",
    help="Which JSON outputs to write (default: both).",
  )
  extract_cmd.add_argument(
    "--compact",
    action="store_true",
    help="Write minified JSON without indentation.",
  )
  extract_cmd.add_argument(
    "--with-node-data",
    action="store_true",
    help="Also export Model Explorer NodeData heatmap overlays (FLOPs and activation bytes).",
  )
  extract_cmd.add_argument(
    "--with-elementwise-flops",
    action="store_true",
    help="Write separate add/multiply subtotals to elementwise_flops.json.",
  )
  extract_cmd.add_argument(
    "--with-operator-work",
    action="store_true",
    help="Write scalar FLOPs (including add/multiply), comparisons and special function counts to operator_work.json.",
  )
  extract_cmd.add_argument(
    "--with-sdpa-work",
    action="store_true",
    help="Audit fused attention counters and dense reference work in sdpa_work.json.",
  )
  extract_cmd.add_argument(
    "--no-enrich",
    action="store_true",
    help="Skip zero-weight auxiliary repo probing (safetensors headers, preprocessor/tokenizer/generation configs).",
  )
  extract_cmd.add_argument(
    "--all-shards",
    action="store_true",
    help="When falling back to per-shard HTTP Range reads, parse all shards instead of only traced representative shards.",
  )
  extract_cmd.add_argument(
    "--base-model",
    default=None,
    help="Override base model repo ID or local dir when tracing a PEFT/LoRA adapter repo.",
  )
  extract_cmd.add_argument(
    "--height",
    type=int,
    default=None,
    help="Target image/video pixel height for Diffusers latent sizing (optional).",
  )
  extract_cmd.add_argument(
    "--width",
    type=int,
    default=None,
    help="Target image/video pixel width for Diffusers latent sizing (optional).",
  )
  extract_cmd.add_argument(
    "--num-frames",
    type=int,
    default=None,
    help="Target video frame count or audio diffusion latent length (optional).",
  )

  components_cmd = sub.add_parser(
    "components",
    help="List traceable sub-components for a repository without running `torch.export`.",
  )
  components_cmd.add_argument(
    "model",
    help="Hugging Face repo ID, ModelScope source, or local model directory.",
  )
  components_cmd.add_argument(
    "--base-model",
    default=None,
    help="Override base model repo ID or local dir for a PEFT/LoRA adapter repo.",
  )
  components_cmd.add_argument(
    "--trust-remote-code",
    action="store_true",
    help="Allow custom modeling code when inspecting config.json.",
  )
  components_cmd.add_argument(
    "--json",
    action="store_true",
    help="Output full discovery metadata (repo_kind, pipeline_class, components) as JSON.",
  )
  components_cmd.add_argument(
    "--compact",
    action="store_true",
    help="Write minified JSON (with --json).",
  )

  probe_cmd = sub.add_parser(
    "probe",
    help=(
      "Inspect repository kind, components, quantization, safetensors bytes/dtypes, "
      "and auxiliary metadata with zero weight downloads."
    ),
  )
  probe_cmd.add_argument(
    "model",
    help="Hugging Face repo ID, ModelScope URL / `modelscope:owner/repo`, or local directory.",
  )
  probe_cmd.add_argument(
    "--base-model",
    default=None,
    help="Explicit base model repo ID or local path when probing a PEFT adapter repo.",
  )
  probe_cmd.add_argument(
    "--all-shards",
    action="store_true",
    help="Range-read every safetensors shard header even when a remote repo has > 8 shards.",
  )
  probe_cmd.add_argument(
    "--trust-remote-code",
    action="store_true",
    help="Allow executing custom model config code from a repository.",
  )
  probe_cmd.add_argument(
    "--json",
    action="store_true",
    help="Output the structured probe report as JSON.",
  )
  probe_cmd.add_argument(
    "--compact",
    action="store_true",
    help="Write minified JSON (with --json).",
  )

  archs_cmd = sub.add_parser(
    "archs",
    help="List built-in transformers architectures available for `extract --arch`.",
  )
  archs_cmd.add_argument(
    "--family",
    choices=("causal-lm", "seq2seq", "masked-lm", "vlm", "speech", "vision", "all"),
    default="all",
    help="Filter by AutoModel architecture family (default: all).",
  )
  archs_cmd.add_argument(
    "--filter",
    default=None,
    metavar="SUBSTR",
    help="Case-insensitive substring filter on `model_type` or `class_name`.",
  )
  archs_cmd.add_argument(
    "--json",
    action="store_true",
    help="Output architectures as JSON array.",
  )
  archs_cmd.add_argument(
    "--compact",
    action="store_true",
    help="Write minified JSON (with --json).",
  )

  schema_cmd = sub.add_parser(
    "schema",
    help="Export the versioned GraphIR JSON Schema (for Rust serde / consumer validation).",
  )
  schema_cmd.add_argument(
    "-o",
    "--output",
    type=Path,
    default=None,
    help="Optional file path to write the JSON Schema (prints to stdout if omitted).",
  )
  schema_cmd.add_argument(
    "--compact",
    action="store_true",
    help="Write minified JSON without indentation.",
  )
  return parser


def _print_summary(ir: GraphIR) -> None:
  m = ir.model
  s = ir.summary
  f = ir.layer_folding
  print(
    f"[{ir.trace.mode}/{ir.trace.granularity}] {m.model_id} "
    f"({m.model_type}, {m.component}, {m.dtype})"
  )
  print(
    f"  layers: {f.traced_num_layers} traced / {f.original_num_layers} total "
    f"(folded={f.folded})"
  )
  if (
    s.active_param_count_excl_embedding is not None
    and s.active_param_count_incl_embedding is not None
    and s.active_param_count_incl_embedding < s.full_param_count
  ):
    print(
      f"  params: {_format_count(s.full_param_count)} ({_format_bytes(s.full_param_bytes)}) full | "
      f"{_format_count(s.traced_param_count)} traced | "
      f"active {_format_count(s.active_param_count_excl_embedding)} excl-emb / "
      f"{_format_count(s.active_param_count_incl_embedding)} incl-emb"
    )
  else:
    print(
      f"  params: {_format_count(s.full_param_count)} ({_format_bytes(s.full_param_bytes)}) full | "
      f"{_format_count(s.traced_param_count)} traced"
    )
  if (
    s.active_param_count_incl_embedding is None
    and s.param_breakdown
    and s.param_breakdown.moe_routed
  ):
    print("  active params: unknown (unresolved expert routing)")
  if s.sparse_ple_params and s.active_param_count_incl_embedding is not None:
    without_ple = s.active_param_count_incl_embedding - s.sparse_ple_params
    print(f"  active incl-emb excluding PLE: {without_ple} (PLE table: {s.sparse_ple_params})")
  ctx_parts: list[str] = []
  if m.max_position_embeddings is not None:
    ctx_parts.append(f"max_pos={m.max_position_embeddings}")
  if m.rope_theta is not None:
    theta_s = str(int(m.rope_theta)) if m.rope_theta.is_integer() else f"{m.rope_theta:g}"
    ctx_parts.append(f"rope_theta={theta_s}")
  if m.rope_scaling:
    if all(isinstance(v, dict) for v in m.rope_scaling.values()):
      ctx_parts.append(f"rope=per-layer({','.join(m.rope_scaling.keys())})")
    else:
      r_bits: list[str] = []
      if isinstance(m.rope_scaling.get("rope_type"), str):
        r_bits.append(str(m.rope_scaling["rope_type"]))
      if "factor" in m.rope_scaling:
        r_bits.append(f"factor={m.rope_scaling['factor']}")
      if "partial_rotary_factor" in m.rope_scaling:
        r_bits.append(f"partial={m.rope_scaling['partial_rotary_factor']}")
      ctx_parts.append(f"rope={' '.join(r_bits) if r_bits else 'custom'}")
  if ctx_parts:
    print(f"  ctx   : {' | '.join(ctx_parts)}")
  if s.kv_cache is not None:
    kv = s.kv_cache
    fixed_note = f" | fixed {_format_bytes(kv.fixed_state_bytes)}" if kv.fixed_state_bytes else ""
    print(
      f"  kv    : {kv.cache_kind} | {kv.total_elems_per_token} elems/tok "
      f"({_format_bytes(kv.total_bytes_per_token)}/tok){fixed_note}"
    )
  if m.quantization is not None:
    q_desc = format_quantization_summary(m.quantization)
    if s.estimated_quantized_param_bytes is not None:
      print(
        f"  quant : {q_desc} | est. {_format_bytes(s.estimated_quantized_param_bytes)}"
      )
    else:
      print(f"  quant : {q_desc}")
  print(
    f"  graph : {s.num_ops} ops, {s.num_nodes} nodes, {s.num_edges} edges, "
    f"{len(ir.weights)} weights [{ir.trace.export_strategy}]"
  )
  if s.full_flops > 0:
    print(
      f"  flops : {_format_flops(s.full_flops)} full | "
      f"{_format_flops(s.traced_flops)} traced | "
      f"act {_format_bytes(s.traced_activation_bytes)} traced"
    )
  if f.mappings:
    arch_desc = ", ".join(
      f"{mp.archetype} x{mp.repeat_count}" for mp in f.mappings
    )
    print(f"  blocks: {arch_desc}")
  if ir.enrichment is not None:
    enr = ir.enrichment
    if enr.pipeline_class:
      print(
        f"  pipe  : {enr.pipeline_class} ({len(enr.diffusers_components)} pipeline entries)"
      )
    if enr.safetensors is not None:
      print(f"  ckpt  : {format_safetensors_summary(enr.safetensors)}")
      if enr.safetensors.extra_layer_stats:
        extra_items: list[str] = []
        for el in enr.safetensors.extra_layer_stats[:6]:
          if el.non_aux_param_count > 0 or el.bytes > 0:
            extra_items.append(
              f"{el.prefix} ({el.tensor_count} tensors, "
              f"{_format_count(el.non_aux_param_count)} params, {_format_bytes(el.bytes)})"
            )
          else:
            extra_items.append(f"{el.prefix} ({el.tensor_count} tensors)")
        print(f"  extra : {', '.join(extra_items)}")
      elif enr.safetensors.extra_key_prefixes:
        extra_str = ", ".join(
          f"{k} ({v} tensors)"
          for k, v in list(enr.safetensors.extra_key_prefixes.items())[:6]
        )
        print(f"  extra : {extra_str}")
    if enr.preprocessor is not None:
      print(f"  prep  : {format_preprocessor_summary(enr.preprocessor)}")
    if enr.video_preprocessor is not None:
      print(f"  vprep : {format_preprocessor_summary(enr.video_preprocessor)}")
    if enr.tokenizer is not None:
      tok_str = format_tokenizer_summary(enr.tokenizer)
      if tok_str:
        print(f"  tok   : {tok_str}")
    if enr.generation is not None:
      gen_str = format_generation_summary(enr.generation)
      if gen_str:
        print(f"  gen   : {gen_str}")
    if enr.adapter is not None:
      print(f"  lora  : {format_adapter_summary(enr.adapter)}")
  for warn in ir.trace.warnings:
    print(f"  warning: {warn}", file=sys.stderr)


def _run_extract(args: argparse.Namespace) -> int:
  if (args.model is None) == (args.arch is None):
    print("error: specify exactly one of <model> or --arch <name>.", file=sys.stderr)
    return 2
  source: object
  effective_enrich = not args.no_enrich
  if args.arch is not None:
    source, _ = resolve_builtin_arch_config(args.arch)
    effective_enrich = False
  else:
    source = args.model

  modes: list[TraceMode] = (
    ["prefill", "decode"] if args.mode == "both" else [args.mode]
  )
  indent = None if args.compact else 2
  out_dir: Path = args.out_dir
  out_dir.mkdir(parents=True, exist_ok=True)

  traced_irs: list[GraphIR] = []
  with repo_session_scope():
    for mode in modes:
      if args.component == "all":
        batch_irs = trace_components(
          source,  # type: ignore[arg-type]
          mode=mode,
          granularity=args.granularity,
          batch_size=args.batch_size,
          seq_len=args.seq_len,
          cache_len=args.cache_len,
          fold_layers=not args.no_fold_layers,
          dtype=args.dtype,
          attn_implementation=args.attn_impl,
          trust_remote_code=args.trust_remote_code,
          enrich=effective_enrich,
          all_shards=args.all_shards,
          base_model=args.base_model,
          height=args.height,
          width=args.width,
          num_frames=args.num_frames,
        )
      else:
        batch_irs = [
          trace_model(
            source,  # type: ignore[arg-type]
            mode=mode,
            component=args.component,
            granularity=args.granularity,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            cache_len=args.cache_len,
            fold_layers=not args.no_fold_layers,
            dtype=args.dtype,
            attn_implementation=args.attn_impl,
            trust_remote_code=args.trust_remote_code,
            enrich=effective_enrich,
            all_shards=args.all_shards,
            base_model=args.base_model,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
          )
        ]
      multi_out = args.component == "all" or len(modes) > 1
      for ir in batch_irs:
        traced_irs.append(ir)
        _print_summary(ir)

        if args.format in ("both", "ir"):
          if args.component == "all" and len(modes) > 1:
            ir_name = f"graph_ir_{ir.model.component}_{mode}.json"
          elif args.component == "all":
            ir_name = f"graph_ir_{ir.model.component}.json"
          elif multi_out:
            ir_name = f"graph_ir_{mode}.json"
          else:
            ir_name = "graph_ir.json"
          ir_path = write_graph_ir(ir, out_dir / ir_name, indent=indent)
          print(f"  wrote : {ir_path}")

  if args.format in ("both", "model-explorer"):
    me_path = write_model_explorer(
      traced_irs,
      out_dir / "model_explorer.json",
      indent=indent,
    )
    print(f"  wrote : {me_path}")

  if args.with_node_data:
    flops_path = write_model_explorer_node_data(
      traced_irs,
      out_dir / "node_data_flops.json",
      metric="flops",
      indent=indent,
    )
    act_path = write_model_explorer_node_data(
      traced_irs,
      out_dir / "node_data_activation_bytes.json",
      metric="activation_bytes",
      indent=indent,
    )
    print(f"  wrote : {flops_path}")
    print(f"  wrote : {act_path}")

  if args.with_elementwise_flops or args.with_operator_work or args.with_sdpa_work:
    from llm_dag_tracer.verify import elementwise_flops, operator_work, sdpa_work

    for enabled, filename, audit in (
      (args.with_elementwise_flops, "elementwise_flops.json", elementwise_flops),
      (args.with_operator_work, "operator_work.json", operator_work),
      (args.with_sdpa_work, "sdpa_work.json", sdpa_work),
    ):
      if enabled:
        path = out_dir / filename
        reports = [audit(ir) for ir in traced_irs]
        path.write_text(json.dumps(reports, indent=indent) + "\n", encoding="utf-8")
        print(f"  wrote : {path}")

  return 0


def _run_components(args: argparse.Namespace) -> int:
  if args.compact and not args.json:
    print("error: --compact requires --json.", file=sys.stderr)
    return 2
  info = discover_components(
    args.model,
    base_model=args.base_model,
    trust_remote_code=args.trust_remote_code,
  )
  if args.json:
    indent = None if args.compact else 2
    print(json.dumps(info, indent=indent, ensure_ascii=False))
  else:
    for warning in info.get("warnings", []):
      print(f"warning: {warning}", file=sys.stderr)
    for comp in info["components"]:
      print(comp)
  return 0


def _print_probe_report(rep: dict[str, Any]) -> None:
  rev_note = f"@{rep['revision']}" if rep.get("revision") else ""
  print(
    f"[probe] {rep['source']}{rev_note} "
    f"(hub={rep['hub']}, kind={rep['repo_kind']}, files={rep['file_count']})"
  )
  if rep.get("pipeline_class"):
    diffusers_comps = rep.get("diffusers_components") or {}
    if diffusers_comps:
      print(f"  pipe  : {rep['pipeline_class']} ({len(diffusers_comps)} entries)")
    else:
      print(f"  pipe  : {rep['pipeline_class']}")
  if rep.get("lerobot_policy_type"):
    print(f"  policy: {rep['lerobot_policy_type']}")
  if rep.get("base_model"):
    print(f"  base  : {rep['base_model']}")
  if rep.get("traceable_components"):
    print(f"  comps : {', '.join(rep['traceable_components'])}")
  cfg = rep.get("config_summary")
  if isinstance(cfg, dict):
    parts: list[str] = []
    if cfg.get("model_type"):
      parts.append(f"model_type={cfg['model_type']}")
    if cfg.get("architectures"):
      parts.append(f"arch={'|'.join(cfg['architectures'])}")
    if cfg.get("dtype"):
      parts.append(f"dtype={cfg['dtype']}")
    if cfg.get("num_hidden_layers") is not None:
      parts.append(f"L={cfg['num_hidden_layers']}")
    if cfg.get("hidden_size") is not None:
      parts.append(f"H={cfg['hidden_size']}")
    if cfg.get("vocab_size") is not None:
      parts.append(f"V={cfg['vocab_size']}")
    if cfg.get("max_position_embeddings") is not None:
      parts.append(f"ctx={cfg['max_position_embeddings']}")
    if parts:
      print(f"  config: {', '.join(parts)}")
    if isinstance(cfg.get("quantization"), dict):
      q_info = QuantizationInfo.model_validate(cfg["quantization"])
      print(f"  quant : {format_quantization_summary(q_info)}")
  for sf in rep.get("safetensors") or []:
    label = sf["subdir"] or "root"
    shard_desc = (
      f"{sf['parsed_shards']}/{sf['num_shards']} shards"
      if sf.get("sharded")
      else "single-file"
    )
    dt_items = [
      f"{d['dtype']}:{_format_bytes(int(d['bytes']))}"
      for d in (sf.get("dtype_breakdown") or [])[:4]
    ]
    dt_part = f" | {', '.join(dt_items)}" if dt_items else ""
    ratio = sf.get("index_size_mismatch_ratio")
    mismatch = f" [index mismatch {ratio:.3f}x]" if ratio is not None else ""
    print(
      f"  ckpt  : {label}: {_format_bytes(int(sf['total_bytes']))} "
      f"({shard_desc}, {sf['total_tensors']} tensors){dt_part}{mismatch}"
    )
  if isinstance(rep.get("preprocessor"), dict):
    pre = PreprocessorInfo.model_validate(rep["preprocessor"])
    print(f"  prep  : {format_preprocessor_summary(pre)}")
  if isinstance(rep.get("video_preprocessor"), dict):
    vpre = PreprocessorInfo.model_validate(rep["video_preprocessor"])
    print(f"  vprep : {format_preprocessor_summary(vpre)}")
  if isinstance(rep.get("tokenizer"), dict):
    tok_str = format_tokenizer_summary(TokenizerInfo.model_validate(rep["tokenizer"]))
    if tok_str:
      print(f"  tok   : {tok_str}")
  if isinstance(rep.get("generation"), dict):
    gen_str = format_generation_summary(GenerationInfo.model_validate(rep["generation"]))
    if gen_str:
      print(f"  gen   : {gen_str}")
  if isinstance(rep.get("adapter"), dict):
    ad = rep["adapter"]
    ad_parts = [str(ad["peft_type"])]
    if ad.get("r") is not None:
      ad_parts.append(f"r={ad['r']}")
    if ad.get("lora_alpha") is not None:
      ad_parts.append(f"alpha={ad['lora_alpha']}")
    if ad.get("adapter_safetensors_bytes") is not None:
      ad_parts.append(_format_bytes(int(ad["adapter_safetensors_bytes"])))
    print(f"  lora  : {', '.join(ad_parts)}")
  gguf_files = rep.get("gguf_files") or []
  if gguf_files:
    preview = ", ".join(gguf_files[:6])
    suffix = f" (+{len(gguf_files) - 6} more)" if len(gguf_files) > 6 else ""
    print(f"  gguf  : {preview}{suffix}")
  if rep.get("is_jax_only"):
    print("  note  : JAX/Flax/Orbax-only repository (no PyTorch weights)")
  missing_keys = rep.get("missing_model_type_keys") or []
  if missing_keys:
    print(
      f"  note  : config.json lacks 'model_type' (keys: {', '.join(missing_keys)}); "
      "use trace_nn_module() for custom PyTorch code"
    )
  for warn in rep.get("warnings") or []:
    print(f"  warn  : {warn}")


def _run_probe(args: argparse.Namespace) -> int:
  if args.compact and not args.json:
    print("error: --compact requires --json.", file=sys.stderr)
    return 2
  report = probe_repository_report(
    args.model,
    base_model=args.base_model,
    all_shards=args.all_shards,
    trust_remote_code=args.trust_remote_code,
  )
  if args.json:
    indent = None if args.compact else 2
    print(json.dumps(report, indent=indent, ensure_ascii=False))
  else:
    _print_probe_report(report)
  return 0


def _run_archs(args: argparse.Namespace) -> int:
  if args.compact and not args.json:
    print("error: --compact requires --json.", file=sys.stderr)
    return 2
  entries = list_builtin_architectures(family=args.family)
  if args.filter:
    needle = args.filter.lower()
    entries = [
      item
      for item in entries
      if needle in item["model_type"].lower() or needle in item["class_name"].lower()
    ]
  if args.json:
    indent = None if args.compact else 2
    print(json.dumps(entries, indent=indent, ensure_ascii=False))
  else:
    for item in entries:
      fams = ",".join(item["families"])
      print(f"{item['model_type']:32s} {item['class_name']:44s} [{fams}]")
  return 0


def _run_schema(args: argparse.Namespace) -> int:
  indent = None if args.compact else 2
  schema_text = json.dumps(
    GraphIR.model_json_schema(), indent=indent, ensure_ascii=False
  )
  if args.output is not None:
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(schema_text + "\n", encoding="utf-8")
  else:
    print(schema_text)
  return 0


def main(argv: list[str] | None = None) -> int:
  """CLI entrypoint returning exit status code."""
  parser = _build_parser()
  args = parser.parse_args(argv)
  if args.command == "extract":
    return _run_extract(args)
  if args.command == "components":
    return _run_components(args)
  if args.command == "probe":
    return _run_probe(args)
  if args.command == "archs":
    return _run_archs(args)
  if args.command == "schema":
    return _run_schema(args)
  parser.error(f"Unknown command: {args.command}")
  return 2


if __name__ == "__main__":
  raise SystemExit(main())
