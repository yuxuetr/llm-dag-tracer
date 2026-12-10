#!/usr/bin/env bash
# Lightweight end-to-end showcase for invoking the native Rust `llm-dag-tracer` CLI
# from external tools / shell pipelines using only tiny offline config fixtures.
# All generated JSON files are written into a temporary directory and removed on exit.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CFG_DIR="${SCRIPT_DIR}/configs"
BIN="${LLM_DAG_TRACER_BIN:-llm-dag-tracer}"

if ! command -v "${BIN}" >/dev/null 2>&1; then
  echo "error: '${BIN}' not found on PATH. Install with:" >&2
  echo "  uv run -- cargo install --path rust --features cli" >&2
  exit 127
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/llm-dag-tracer-examples.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> Using binary: $(command -v "${BIN}") ($("${BIN}" --version))"

echo ""
echo "==> 1. Zero-weight probe & component discovery without torch.export (FLUX mini pipeline)"
"${BIN}" probe "${CFG_DIR}/flux_mini"
"${BIN}" components "${CFG_DIR}/flux_mini" --json --compact

echo ""
echo "==> 2. Stream config.json via stdin -> GraphIR stdout -> pure-Rust validate & inspect"
"${BIN}" extract --from-config - --model-id "example/qwen2-mini" \
  --format ir --stdout --compact --quiet --seq-len 8 \
  < "${CFG_DIR}/qwen2_mini.json" \
  | tee "${TMP_DIR}/qwen2_ir.json" \
  | "${BIN}" validate - --strict-static --strict-export --json
"${BIN}" inspect "${TMP_DIR}/qwen2_ir.json" --breakdown --ops --top-flops --weights all --limit 5

echo ""
echo "==> 3. Multi-mode Prefill + Decode with NodeData heatmaps, directory validate/inspect, and pure-Rust diff"
"${BIN}" extract --from-config "${CFG_DIR}/deepseek_v3_fp8_mini.json" \
  --model-id "example/deepseek-v3-fp8-mini" \
  -o "${TMP_DIR}/deepseek_out" \
  --mode both --with-node-data --json-summary --compact --seq-len 8 --cache-len 16
ls -1 "${TMP_DIR}/deepseek_out"
"${BIN}" validate "${TMP_DIR}/deepseek_out" \
  --strict-static --strict-export --strict-weights --json
"${BIN}" diff \
  "${TMP_DIR}/deepseek_out/graph_ir_prefill.json" \
  "${TMP_DIR}/deepseek_out/graph_ir_decode.json"
"${BIN}" inspect "${TMP_DIR}/deepseek_out" --atlas-summary --compact >/dev/null

echo ""
echo "==> 4. Multi-component exports (Whisper audio enc/dec & FLUX pipeline)"
"${BIN}" extract --from-config "${CFG_DIR}/whisper_mini.json" \
  --model-id "example/whisper-mini" \
  -o "${TMP_DIR}/whisper_out" \
  --component all --json-summary --compact --seq-len 8 >/dev/null
"${BIN}" validate \
  "${TMP_DIR}/whisper_out/graph_ir_encoder.json" \
  "${TMP_DIR}/whisper_out/graph_ir_decoder.json" \
  --strict-static --strict-export --json

"${BIN}" extract "${CFG_DIR}/flux_mini" \
  -o "${TMP_DIR}/flux_out" \
  --component all --height 128 --width 128 --seq-len 8 --json-summary --compact >/dev/null
ls -1 "${TMP_DIR}/flux_out"
"${BIN}" validate "${TMP_DIR}/flux_out" --strict-static --strict-export --json >/dev/null
"${BIN}" diff "${TMP_DIR}/flux_out" "${TMP_DIR}/flux_out" --fail-on-drift

echo ""
echo "==> 5. NaViT vision tower & LeRobot ACT policy"
"${BIN}" extract --from-config "${CFG_DIR}/qwen2_5_vl_vision_mini.json" \
  --model-id "example/qwen25vl-vision" --component vision \
  --format ir --stdout --compact --quiet \
  | "${BIN}" validate - --strict-static --json

"${BIN}" extract "${CFG_DIR}/lerobot_act_mini" \
  --format ir --stdout --compact --quiet \
  | "${BIN}" validate - --strict-static --json

echo ""
echo "==> 6. Export versioned GraphIR JSON Schema"
"${BIN}" schema -o "${TMP_DIR}/graph_ir.schema.json" --compact
wc -c "${TMP_DIR}/graph_ir.schema.json"

echo ""
echo "==> 7. Verify deterministic exit codes (1 = runtime/validation error, 2 = CLI usage error)"
set +e
echo '{"schema_version":1,"unknown_field":true}' | "${BIN}" validate - --json >/dev/null 2>&1
rc_val=$?
"${BIN}" extract "${CFG_DIR}/qwen2_mini.json" --stdout --format both >/dev/null 2>&1
rc_usage=$?
set -e
echo "invalid schema exit=${rc_val} (expected 1), conflicting flags exit=${rc_usage} (expected 2)"
test "${rc_val}" -eq 1
test "${rc_usage}" -eq 2

echo ""
echo "All example CLI flows passed."
