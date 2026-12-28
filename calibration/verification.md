# Offline architecture verification

The [P192 replay](#t443-results) covers 69 strict passes across 75
public releases on both builds. The [six-release comparison](#t365-results)
lists the remaining blockers and the [source review](#t440-results)
tracks the additional evidence. The [P122 replay](#t370-results) describes
how to capture the reports and graphs offline.

The [P88 verification](#p88-integrated-verification) covers 100 generative
candidates across two framework builds, including [full-depth inventories](#p87-full-depth-inventories)
on the 69 successful causal expansions. See [P74](#p74-attention-and-cache-scaling) for attention
and cache counts and [P75](#p75-pinned-generation-components) for image,
video, audio and action generation.

The 2026-12-21 run used engine commit `e6e243e`, Python 3.12.9, PyTorch 2.15.0
and two Transformers builds. The locked build was 5.26.0. The source build was
5.28.0.dev0 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. No weight payloads,
remote model code or downstream card values were needed.

## Pinned Diffusers component inventories

The [Diffusers lock](diffusers-lock.json) lists the index and model config
digests for two local Hub snapshots. Diffusers 0.43.0 and both Transformers
builds gave the following counts from full-depth meta modules. The exported
graphs must agree on both the resolved class and the expanded parameter count.

| Snapshot | CLIP | T5 | Denoiser | VAE encoder | VAE decoder |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable Diffusion 1.5 `451f4fe1` | 123,060,480 | absent | UNet 859,520,964 | 34,163,664 | 49,490,199 |
| FLUX.1-schnell `169573f5` | 123,060,480 | 4,762,310,656 | Transformer 11,891,178,560 | 34,274,208 | 49,545,475 |

Run this from the checkout with the listed config files already cached.
No checkpoint payload is required.

```python
import json
from pathlib import Path
from huggingface_hub.constants import HF_HUB_CACHE
from llm_dag_tracer import extract_components
from llm_dag_tracer.verify import diffusers_inventory

for repo, pin in json.loads(Path("calibration/diffusers-lock.json").read_bytes()).items():
  root = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "snapshots" / pin["revision"]
  graphs = extract_components(root, seq_len=8, height=128, width=128, enrich=False)
  report = diffusers_inventory(root, graphs, pin["files"])
  assert report["status"] == "match", report["differences"]
```

Swapping the two denoisers while keeping their role names failed only the
denoiser check. Dropping CLIP failed only the missing encoder. A lone model
directory without a pinned pipeline index is rejected. The VAE is counted
once across two roles. This scope excludes tokenizers, schedulers, safety
checkers, checkpoint identity and end-to-end generation.

## TorchVision feasibility

Run `python -m pytest -q tests/test_calibration_offline.py -k torchvision_stages`
with TorchVision installed. Both builds passed with TorchVision 0.29.2 and
PyTorch 2.15.0. The two cases took 3.6–4.0 seconds per build on this host.
Each uses `weights=None` on meta, a [1, 3, 224, 224] input and the existing
`trace_nn_module`. Forward hooks on separate official instances supplied the
reference stage shapes.

| Model | Stage output channels × height × width | Unique parameters | 999-class change |
| --- | --- | ---: | ---: |
| ResNet-50 | 64×56×56, 256×56×56, 512×28×28, 1024×14×14, 2048×7×7 | 25,557,032 | −2,049 |
| VGG-16 | 64×112×112, 128×56×56, 256×28×28, 512×14×14, 512×7×7 | 138,357,544 | −4,097 |

Both altered classifiers changed [1, 1000] to [1, 999] while preserving
the five earlier shapes. These controls do not establish any pretrained
variant or preprocessing recipe. The all-extras environment already gets
TorchVision through LeRobot. The installed distribution accounts for
6,058,330 bytes here and requires compatible PyTorch, NumPy and Pillow.
The test skips if TorchVision is absent. The core package has no new
dependency. Reconsider a loader when a required official model fails this
direct tracing control in a compatible environment.

## Pinned inputs

[The reference tests](../tests/test_upstream.py) record upstream repository
IDs, revisions and SHA-256 hashes for [27 public configs](../tests/fixtures/upstream).
All 27 files matched. Adding one space to each copy made all 27 fail the
fixture check. This tests raw file integrity. GraphIR separately hashes the
normalized config, which ignores JSON whitespace.

The table covers the 20 task-selection probes. Each positive compares the
resolved class, output dimensions and exact unique parameter count with an
explicit full-depth Transformers model on `meta` at batch 1 and length 8.
The rejection column counts the same inputs with `architectures=["WrongHead"]`.
Each number is **per framework build**. Unsupported and skipped counts refer
only to the original inputs. A rejection never counts as a successful model.

| Family | Cases | Passed | Failed | Unsupported | Skipped | Wrong heads rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BART | Base | 1 | 0 | 0 | 0 | 1 |
| BERT | Large uncased | 1 | 0 | 0 | 0 | 1 |
| BLOOM | 560M | 1 | 0 | 0 | 0 | 1 |
| DistilBERT | Base uncased | 1 | 0 | 0 | 0 | 1 |
| ELECTRA | Base discriminator | 1 | 0 | 0 | 0 | 1 |
| Falcon | 7B | 1 | 0 | 0 | 0 | 1 |
| GPT-2 | XL | 1 | 0 | 0 | 0 | 1 |
| GPT-J | 6B | 1 | 0 | 0 | 0 | 1 |
| GPT-Neo | 125M | 1 | 0 | 0 | 0 | 1 |
| GPT-NeoX | 20B, Pythia 70M | 2 | 0 | 0 | 0 | 2 |
| Mamba | 130M HF | 1 | 0 | 0 | 0 | 1 |
| Mistral | 7B v0.1 | 1 | 0 | 0 | 0 | 1 |
| OPT | 125M, 350M, 1.3B | 3 | 0 | 0 | 0 | 3 |
| Phi | Phi-2 | 1 | 0 | 0 | 0 | 1 |
| Phi-3 | Mini 4K Instruct | 1 | 0 | 0 | 0 | 1 |
| Qwen2 | Qwen2.5 0.5B | 1 | 0 | 0 | 0 | 1 |
| T5 | Small | 1 | 0 | 0 | 0 | 1 |
| **Total** | | **20** | **0** | **0** | **0** | **20** |

The seven other pinned inputs exercise different scopes. Each row passed
on both builds. Their narrower checks are outside the 20-probe total.

| Input | Evidence checked | Limit or counterexample |
| --- | --- | --- |
| RoBERTa Large MNLI | 355,362,819 parameters, logits `[1, 3]` | A masked LM produces `[1, 8, 50265]`. Ambiguous declarations and decode fail. |
| Qwen3-8B | 8,190,735,360 parameters, logits `[1, 8, 151936]` | An untied LM head cannot be inferred from embedding shape. |
| Qwen3-Embedding-8B | 7,567,295,488 backbone parameters, pooled width 4,096 | Config alone selects an 8,188,515,328-parameter LM. A wrong pooling width fails. |
| BGE-M3 | CLS pooling, width 1,024 | A missing checkpoint warns. Sparse and multi-vector heads remain outside this test. |
| Qwen4-35B-A3B | Text Top-8 activity includes 24,312,444,032 parameters with embeddings, 3,831,985,280 after removing PLE | The 20,480,458,752-element lookup table is a storage count. Unknown routing stays unknown. |
| Qwen2.5-VL 72B | Full parent inventory matches after including 1,245,708,288 excluded LM-head parameters | Component graphs omit that head. |
| Qwen2.5-Omni 7B | Parent inventory includes the thinker's LM head, talker and token-to-wave modules | The text, vision and audio sum excludes those modules. |

## Independent controls

| Check | Passing original | Change detected |
| --- | --- | --- |
| Config and component selection | JSON, dict, local file, directory and config object agree. GPT-2 aliases, T5 head width and unequal Whisper stacks agree with the framework. | Malformed roots, unknown types, nonpositive dimensions, inconsistent schedules and invalid routing fail. An inline VLA reports unsupported vision and audio branches while preserving text. |
| Folding and ownership | Qwen2, Qwen3 MoE, Gemma 3, ALBERT and ESM match unfolded inventories. BART Base and T5 Small count shared embeddings once at 139,420,416 and 60,506,624. | Duplicate layer indices and double-counted shared embeddings fail validation. Equal-shaped untied weights remain separate. |
| Parent inventories | Gemma 3 and Llama 4 dimension-based controls and both pinned multimodal Qwen models reconcile omitted parameters. | Changing the namespace at constant element count fails the inventory comparison. |
| Decode cache | GQA, MLA and hybrid tensors agree at lengths 5 and 13. Qwen2.5-VL text has 80 × 2,048 elements, DeepSeek-V3 has 35,136 main-stack elements per token. | Swapping hybrid layers at equal total size fails. Fixed recurrent state stays independent of length. |
| Parent inventories | `verify_sources` compares the selected components with a full meta parent. Qwen2.5-VL-72B includes the 68,172,032 merger parameters inside vision, adds 1,245,708,288 for the untraced head and reports 168 non-persistent buffer elements separately. Whisper Large V3 ties the decoder embedding and projection. | Inspect signed differences by component and the separate buffer status. The parent count alone cannot validate visual injection or execution of an untraced head. |
| Wiring | Renumbering nodes returns 0 from `diff --fail-on-drift`. | Swapping the Qwen3 gate and up projections around SiLU returns 1 with four wiring changes and zero operator changes. A dangling edge fails validation. |
| Grouped evidence | Same-source Qwen3 prefill and decode agree. Whisper, BART, Qwen2.5-VL and FLUX component sets group successfully. | Mixed Qwen3-8B and Qwen3-30B-A3B, duplicate modes within a component, conflicting revisions, digests or inputs fail. |

The [eight compact fixtures](../tests/fixtures/configs) add 15 folded versus
unfolded comparisons per build. DeepSeek V2, LFM2 MoE, Nemotron and Dots1
cover eight causal LM modes. GLM4V, GLM4V MoE and Qwen3 Omni MoE Thinker
cover six VLM modes. ESM covers masked prefill. Their zero-argument defaults
lack required data. The fixtures supply those fields.

### Header evidence

Both builds replayed local copies of the original Qwen3 headers using
`extract --all-shards` and `validate --require-full-weights --strict-weights --strict-export --strict-static`.
The config files matched the pinned fixtures. Local copies have no independently
recorded checkpoint revision. The hashes below identify the normalized header
inventories. The external headers are outside the repository. Offline unit
tests rebuild equivalent shape controls from full upstream parameter lists.

| Model | Shards | Shapes verified | Header SHA-256 |
| --- | ---: | ---: | --- |
| Qwen3-8B | 5 | 399/399 | `c759a42e49102959fb29cbf67b87815895a6830a2f09207c87c7235c88605fd0` |
| Qwen3-Embedding-8B | 4 | 398/398 | `5ca0467a1c62824758c749ec0b194c96a5f4b398f0bc6587c7a26585b1b7303b` |

All four independent Qwen3-8B mutations returned 1 with 398/399 names verified.
Transposing K from `[1024, 4096]` to `[4096, 1024]` gave `shape_mismatch`.
Removing the LM head or K at layer 0 or 35 reported the exact missing key.
Index-only entries, incomplete shards and unverified packed layouts cannot
establish full coverage. Header checks establish shape compatibility for the
selected component. They cannot verify weight values, runtime accuracy or
untraced branches.

### Reconciliation of dense and tied inventories

The offline conformance replay now includes two independent storage layouts.
It constructs synthetic headers from the pinned config dimensions and compares
them to all named parameters of the full-depth official model on `meta`.
The native report supplies the folded model's unique count. The test uses
the repository ID from each fixture manifest and leaves the measured
revision absent. Neither a fixture revision nor a header digest authenticates
a checkpoint.

| Evidence | Qwen3-8B | GPT-2 XL |
| --- | --- | --- |
| Config revision | `b968826d` | `15ea56de` |
| Official class | `Qwen3ForCausalLM` | `GPT2LMHeadModel` |
| Embedding and output head | Distinct parameter objects | Same parameter object, stored once |
| Unique named parameters | 399 tensors, 8,190,735,360 elements | 580 tensors, 1,557,611,200 elements |
| Synthetic storage | 16,381,470,720 bytes at BF16 | 6,230,444,800 bytes at FP32 |
| Normalized inventory SHA-256 prefix | `c759a42e` | `038c0225` |
| External header evidence | Five local headers matched all 399 entries. Their independent checkpoint revision is unavailable. | No external checkpoint used. The FP32 layout is a test assumption. |

Each positive case excludes non-persistent buffers. Renaming the final
normalization weight leaves the tensor count and bytes unchanged and
reports both the missing and unexpected names. Classifying that same
weight as a buffer conflicts with the model's unique parameter count.
Synthetic controls exercise the comparison logic. The 27 public reports
continue to show absent native weight coverage, including both of these
cases. No payload was read.

## Regression results

| Run | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Locked Python suite, including Rust CLI parity | 219 | 0 | 0 |
| Source Python suite, including Rust CLI parity | 219 | 0 | 0 |
| Rust with CLI, including 16 CLI and 14 PyO3 tests | 51 | 0 | 0 |
| Rust without default features, same 21 library tests | 21 | 0 | 0 |
| Historical GraphIR v1 files, read individually | 91 | 0 | 0 |

Both Python runs executed identical test IDs. Each emitted 19 warnings about
tensor attributes assigned during PyTorch export and deprecated weight norm.
Ruff, rustfmt, all three Clippy configurations, wasm32, the CI source hygiene
checks and [CLI examples](../examples/cli_usage.sh) passed locally.

Using only `PYTHONPATH` for the checkout produced one failure in 219 tests.
The isolated Rust CLI removes that override and loaded its build-time 5.26.0
environment. The Qwen2 graph differed in nodes and trace metadata. Binding the
CLI to the same checkout as Python restored exact equality without excluding
fields. Separately, the BLOOM test observed `baddbmm` and `bmm` on 5.26.0 and
SDPA on 5.28.0.dev0. Both matched PyTorch's counter at 1,867,776 FLOPs.

Legacy graphs with different local model paths cannot establish shared
identity for grouped summaries. Regenerate them from a consistent source.
Older strict readers need the [updated schema](../rust/src/schema.rs) for
new optional fields. The live Hugging Face, gated and ModelScope suites were
outside this offline run. The [live matrix](hf_matrix.json), manifests and
lockfile are unchanged from the roadmap baseline `5f2ef9a`.

## Reproduce the two test environments

Run from the repository root with cached dependencies, a local Transformers
checkout and the Rust wasm32 target installed. The [CI workflow](../.github/workflows/ci.yml)
contains the lint and target commands. Use a separate target directory for
the source build so each parity test selects the intended binary.

```sh
set -e
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1
uv sync --frozen --all-extras
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/locked-target"
uv run --no-sync -- cargo build --offline --manifest-path rust/Cargo.toml --features cli
uv run --no-sync python tests/check_warnings.py -q -rs
cargo test --offline --manifest-path rust/Cargo.toml --no-default-features
uv run --no-sync -- cargo test --offline --manifest-path rust/Cargo.toml --features cli

TF_SRC="$HOME/build/google-ai/transformers"
git -C "$TF_SRC" rev-parse HEAD
(
  export CARGO_TARGET_DIR="$work/source-target"
  export LLM_DAG_TRACER_VENV="$work/source-venv"
  .venv/bin/python -m venv --without-pip "$LLM_DAG_TRACER_VENV"
  deps=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
  site_dir=$("$LLM_DAG_TRACER_VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')
  printf '%s\n' "$TF_SRC/src" "$PWD/src" "$deps" > "$site_dir/trace-checkout.pth"
  export VIRTUAL_ENV="$LLM_DAG_TRACER_VENV" PATH="$LLM_DAG_TRACER_VENV/bin:$PATH"
  python -I -c 'import transformers as t; print(t.__version__, t.__file__)'
  cargo build --offline --manifest-path rust/Cargo.toml --features cli
  python tests/check_warnings.py -q -rs
)
```

## Model Evidence v1 conformance

The 2026-12-21 public replay used Python 3.12.9 and PyTorch 2.15.0 with
Transformers 5.26.0 and 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. In each environment above,
build the CLI with the matching virtualenv, then run from the repository root
with a distinct output directory per build.

```sh
python tests/evidence_conformance.py "$CARGO_TARGET_DIR/debug/llm-dag-tracer" "$CARGO_TARGET_DIR/reports"
cargo test --offline --manifest-path rust/Cargo.toml --features cli --test evidence
cargo test --offline --manifest-path rust/Cargo.toml --no-default-features --example read_evidence
cargo build --offline --manifest-path rust/Cargo.toml --no-default-features --example read_evidence
python -I -S tests/evidence_readers.py "$CARGO_TARGET_DIR/debug/llm-dag-tracer" \
  "$CARGO_TARGET_DIR/debug/examples/read_evidence" "$CARGO_TARGET_DIR/reports"
```

The [consumer checks](#public-reader-compatibility) cover the current
outputs. The original [replay](../tests/evidence_conformance.py) ran all 27 pinned public
configs, using the text branch for the three multimodal configs, both
components for BART and T5, synthetic pooling declarations for BGE and
Qwen3-Embedding, and an additional Qwen3-8B decode. No private cards,
weight payloads, remote code or live service were used. Every input was
exported twice with reversed file order. The bytes matched within each
environment. All 27 documents passed standalone validation per build.
There were zero failed, unsupported or skipped inputs.

| Field or scope | Observed per build | Interpretation |
| --- | ---: | --- |
| Component ID, resolved class, width, depth, vocabulary, unique parameters | 29/29 each | Component scope, with separate parent inventories for BART and T5 |
| Q heads, KV heads, head dimension | 28/29 each | Missing attention metadata stays unknown |
| Position limit, activation | 27/29, 26/29 | Configuration observations |
| Intermediate size, normalization epsilon | 23/29 each | Absent settings stay unknown |
| RoPE base, scaling | 12/29, 7/29 | Only recorded fields |
| Experts, experts per token | 1/29 each | Selected MoE component |
| Ordered positions with a type | 732/732 | Original positions, including repeated and shared layers |
| Outputs, partial compute coverage | 30/30 each | Zero-cost operators preclude a claim of exhaustive accounting |
| Decode increments | 1/1 decode | 29 prefill traces make no decode claim |
| Absent header coverage | 30/30 | Header checks use separate synthetic controls |

These are field availability counts. They do not certify external claims.
Both builds emitted 1,085 known and 139 unknown evidence entries, zero
conflicts and no explicit unsupported or inapplicable entries. All 27
identities were weak because the offline graph inputs lacked captured
repository revisions. Three component-scope diagnostics mark the text-only
probes. Serialized reports passed the local-path and token marker scans.

### Offline gates for missing evidence

1. Native `evidence validate` checks the document and the consistency of
   its evidence. A nullable value can be unknown with a reason. A pointer
   to a deleted field is invalid.
2. `python -m llm_dag_tracer.verify` compares a validated report to the
   pinned declaration. Use `--strict` with one `--require-field` per
   required observation. The Qwen3-8B replay requires `head_dim`,
   `intermediate_size` and `norm_eps` together. Each wrong or unknown
   observation returns 1, invalid input returns 2 and the original returns
   0. Exploratory mode retains unknowns without failing on them.
3. Compare the two independently generated directories from the replay
   above. The drift check keeps JSON differences and lists lost or gained
   components, modes and non-null architecture fields by component ID.
   A gain cannot offset a loss. Integer changes to the designated activation
   and non-persistent buffer measurements remain visible and are allowed.

```sh
python tests/evidence_drift.py "$LOCKED_REPORTS" "$SOURCE_REPORTS" \
  --transformers-commit "$(git -C "$TF_SRC" rev-parse HEAD)"
```

On both builds above the 27 configs (SHA-256 prefix `9377127f` over
concatenated bytes sorted by filename) yielded 323 comparable declarations.
The replay detected 323 value changes and 266 separately validated losses,
including the two schedules. The other 57 observations are non-nullable
model types or class lists. The 170 undeclared rows stayed unknown.
The two cohorts showed ten allowed measurement changes and no other drift.
Replacing a known epsilon with an unknown while adding an expert count
kept the total unchanged and returned 1 with both field names.

### Drift investigation

The first replay exposed a lost GPT-Neo local attention schedule on 5.26.0.
Reading its upstream `attention_layers` and projecting both schedules into
the folded config restored all six local positions. A nonalternating
global/global/local control also passed. The final builds agree on all
logical layers, source tags, outputs, parameter counts, cache fields and
both traced and expanded FLOPs. Besides the framework version, the only
differences were the following implementation-dependent measurements.

| Scope | Expanded activation bytes, 5.26.0 → source | Observed operator or buffer change |
| --- | ---: | --- |
| BART Base encoder | 5,186,641 → 5,186,705 | The index path uses arange plus a 64-byte addition. |
| BLOOM 560M | 62,295,329 → 59,252,577 | SDPA replaces separate batched products and softmax. |
| GPT-Neo 125M | 19,870,509 → 18,863,251 | SDPA and runtime masks replace explicit products and 12 nonpersistent 2,048 × 2,048 boolean masks. Buffer bytes fall from 50,331,648 to zero. |
| Qwen4 35B-A3B text | 19,234,258,865 → 19,237,012,497 | Reshaping, scatter and cast paths changed. An einsum replaces a 163,840-FLOP matmul. |

The corresponding traced activation counts also changed in these four
graphs. No other differences remained. Preserve the version and execution
settings when comparing memory costs.

### Gates

* Python passed 221 tests per build with 19 warnings and no skips. The
  existing export and deprecation warnings remain visible.
* The CLI feature run passed 21 library, 16 CLI, 25 evidence and 14 PyO3
  tests. The source checkout also passed the 25 evidence tests. Pure Rust
  passed 21 library and 18 evidence tests plus the example reader.
* All 91 historical GraphIR files passed the original reader and individual
  evidence export. The three valid protocol fixtures and 15 invalid
  mutations, conflicting states, duplicate JSON keys, exact integer bounds
  and optional minor extensions were exercised offline.
* The Python and Rust readers agreed on the public decode report and
  9,007,199,254,740,993. Ruff, rustfmt, three Clippy configurations,
  wasm32, source hygiene and the existing CLI examples passed.

This qualifies v1 for an offline consumer pilot. Card matching, publication
claims and production verification flags remain outside the engine tests.

## Task and source checks after v1

The public [declaration matrix](../docs/model-evidence-v1.md#declaration-matrix)
uses the same 27 inputs and two Transformers builds as T145. The CLI first
checks the v1 report, then compares independent declarations. Run
`python -m pytest tests/test_verify.py tests/test_upstream.py tests/test_audio.py`
and the conformance replay above. The two builds agree on the focused checks
below. Inputs with no direct declaration retain an unknown result.

| Task | Verified behavior | Boundary |
| --- | --- | --- |
| Causal LM | Decode geometry at lengths 5 and 13, including MLA and hybrid | No engine-specific kernel cost claims |
| Embedding | Qwen3 last-token pooling yields 7,567,295,488 parameters. Config alone selects 8,188,515,328 with logits. BGE uses explicit CLS pooling. | Missing or ambiguous pooling does not establish a sentence embedding |
| Encoder and scoring | BERT masked logits, token-level encoder output, sequence classification and one-score reranker controls | Correct shape cannot establish ranking quality |
| MoE | Named router bias accounts for 58 × 256 elements and excludes unrelated buffers | Old graph inventories without those buffers cannot prove the correction |
| Vision and text | Qwen2.5-VL full parent 73,410,777,344 with the merger inside vision and 1,245,708,288 untraced LM head parameters | No composed visual injection trace |
| Speech | Whisper decoder appends one token while cross-attention storage remains fixed in folded and full-depth runs | Audio processing and generation quality are out of scope |
| State-space | Mamba convolution and FP32 recurrent state agree with official caches at both lengths | State bytes are separate from per-token growth |

The Python verifier accepts an explicit `--task` of `encoder`, `masked_lm`,
`embedding`, `classifier` or `reranker`. Requesting an unavailable role fails
the check. The 91 historical GraphIR exports passed native standalone validation.
The Rust gates passed 21 library tests, 16 CLI tests, 26 evidence tests and
14 PyO3 tests, plus 19 pure Rust evidence tests, three Clippy configurations,
rustfmt and wasm32. No production verification status was assigned.

## Release rehearsal after graph checks

Measurements on 2026-12-21 used Apple M2 Max (Mac14,6), 64 GiB RAM,
macOS 27.3 arm64, the locked Python environment above and the release CLI
built from `7c42750`. Each row covers three sequential, fresh processes
with the same local config, one sequence of eight tokens and representative
layer folding. The timer includes Python startup, tracing and writing compact
GraphIR to a local file. The separate evidence export and validation commands
passed on all nine files. Every trace reported absent weights.

| Pinned text component | Seconds per launch | Median seconds | Highest peak RSS (MiB) |
| --- | --- | ---: | ---: |
| Qwen3-8B | 2.36, 2.32, 2.40 | 2.36 | 385.9 |
| Qwen4-35B-A3B | 4.12, 4.07, 4.09 | 4.09 | 452.0 |
| Qwen2.5-VL-72B | 2.77, 2.76, 2.94 | 2.77 | 398.5 |

Use the release executable in `BIN` with an active virtual environment.
Repeat for each fixture and take macOS `maximum resident set size` in bytes
divided by 1,048,576. These figures describe host tracing overhead. They
exclude vision towers, full-depth execution and inference with weights.

```sh
export HF_HUB_OFFLINE=1
/usr/bin/time -l "$BIN" extract --from-config tests/fixtures/upstream/qwen4-35b-a3b.json \
  --component text --mode prefill --seq-len 8 --no-enrich --format ir \
  --compact --stdout --quiet > graph_ir.json
"$BIN" evidence export graph_ir.json -o report.json
"$BIN" evidence validate report.json
```

Both 5.26.0 and the checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`
passed 268 Python tests with 19 warnings and zero skips. Each produced
27 reports, 29 components, 732 typed layer positions and 30 traces.
The pure Rust reader accepted both cohorts. The verifier detected all 323
individual declaration mutations per build. 170 observations remained
unknown. A mixed batch preserved item order and repeated byte-for-byte.
The scheduled comparison was exercised locally. It recorded ten measurement
changes across four fixtures and no unexpected changes. The two activation
counts per affected trace and two non-persistent GPT-Neo buffer counts
are listed separately from architecture differences. A changed hidden size
failed the comparison. The CI schedule runs on Mondays at 04:17 UTC.

The release build, pure Rust package build, both Rust test configurations,
example reader, wasm32, three Clippy modes, rustfmt and Ruff lint passed.
The seven new verification and comparison Python files passed formatting.
A repository-wide formatter check still identifies the same 19 pre-existing
files as the baseline. Python source distributions exclude the local task
log. Keep the distribution checks separate from the repository tests,
which rely on fixtures outside the Rust crate. No release was published.

### Model Evidence 1.1 replay

The same locked and source builds produced 27 reports, 29 components and
31 traces each, including both Qwen2.5-VL text modes. All 31 traces have
partial operator coverage. An aligned complete-coverage control permits
FLOP comparison. Changing the task class, pooling, tensor boundaries, mode,
granularity, dtype, coverage, MAC convention or lengths prevents a match.
Both builds still detected 323 value mutations and 266 nullable field losses.
The new reader accepted all 54 earlier documents and all 54 new documents.
Python and pure Rust returned identical Qwen3 and VL text decode summaries.
The two framework builds showed ten expected measurement differences
and no lost observations.

## Source, component and operator checks on 2026-12-22

Replayed with PyTorch 2.15.0, the frozen Transformers 5.26.0 environment
and Transformers 5.28.0.dev0 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
The [conformance commands](#model-evidence-v1-conformance) use the same
27 public configs. Both test environments passed 325 tests with 19 warnings
each. The pure Rust and CLI configurations passed 44 and 82 tests
respectively, including shared tests. All three Clippy configurations,
rustfmt, wasm32 and Ruff passed.

Each run produced 27 reports, 29 components and 31 traces. All 323
value mutations and 266 nullable observation losses were detected.
The pure Rust reader accepted all 54 documents. Comparing the builds
found ten expected measurement differences, zero unexpected differences
and no lost or gained observations.

An independent offline Hub lookup for Qwen3-8B returned revision
`b968826d9c46dd6066d109eabc6255188de91218`. Its config had raw digest
prefix `f7c4eadf` and normalized prefix `fd4b10f2`. With the source lock and
`--strict --require-identity captured`, the real lookup passed. Substituting
another repository or commit exited 2. Changing the observed hidden size by
one exited 1 for `field:hidden_size`. The same bytes in an ordinary local
directory remained archive-only. These checks concern the config, with
no claim about the origin of weights.

The VL swap control moved 1,245,708,288 parameters between embedding
and output projection while preserving the unique count. The native
reader accepted the internally consistent document and the independent
parent comparison failed. The Whisper controls also detected a 64-element
transfer and an inverted identity for both tied and untied heads.
Cross-layer attention output substitution and bypassing a residual join
failed the respective path checks. An opaque layout step remained unsupported.

For each graph yielded by `tests/evidence_conformance.py::graphs`, count
each traced operator once before expanding representative layers. Separate
positive counters from explicit zeros on the 14 layout operations in
`rust/src/evidence.rs`. The remaining zeros include both data movement
and unmeasured arithmetic.

| Build | Operators | Positive | Layout zeros | Other zeros | Partial traces |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5.26.0 | 5,513 | 366 | 2,288 | 2,859 | 31/31 |
| 5.28.0.dev0 | 5,522 | 363 | 2,298 | 2,861 | 31/31 |

Both builds had 482 zero-count `aten.add.Tensor` nodes across 31 traces
and 513 zero-count `aten.mul.Tensor` nodes across 28 traces. Counts include
integer operations. They cannot be added to FLOPs without inspecting
the actual input types. A static 2 × 3 by 3 × 4 matrix product followed
by a view was complete at 48 FLOPs. A missing repeat count or measurement,
a dynamic dimension or an unmeasured multiply blocked that claim.

## Elementwise FLOPs

The 2026-12-22 [conformance replay](#model-evidence-v1-conformance)
checked every explicit `aten.add.Tensor` and `aten.mul.Tensor` in the
31 traces. The verifier reconstructed the operands on meta. The independent
check used the actual output shapes and dtypes from `torch.export`.
Changing a recorded output dimension failed the check. Each row below
aggregates a mixed set of models and input conditions for regression
testing. Use a single trace for model comparisons.

| Transformers | Operation | Floating nodes | Integral nodes | Traced FLOPs | Expanded FLOPs |
| --- | --- | ---: | ---: | ---: | ---: |
| 5.26.0 | Add | 380 | 102 | 5,479,224 | 131,904,958 |
| 5.26.0 | Multiply | 497 | 16 | 20,217,856 | 423,172,288 |
| 5.28.0.dev0 | Add | 377 | 105 | 5,476,664 | 131,871,166 |
| 5.28.0.dev0 | Multiply | 497 | 16 | 20,217,856 | 423,172,288 |

All 995 nodes were classified per build. Seven floating products included
an integer input. Two attention paths explain the difference of 33,792
expanded FLOPs. On the source build, BLOOM and GPT-Neo pass a mask to
SDPA. Their explicit additions disappeared from the graph. BLOOM previously
added `16 × 8 × 8` elements in 24 layers and GPT-Neo added `12 × 8 × 8` in
12 layers. The source build also added three integer additions across BART
and GPT-Neo. These observations describe the visible operators only.

The [Qwen3-8B example](../README.md#inspect-elementwise-flops) gave the
same results in both builds. Repeating the command with `--no-fold-layers`
in a new directory reproduced each expanded count by direct enumeration.

| Mode | Traced FLOPs | Expanded FLOPs | Unfolded FLOPs |
| --- | ---: | ---: | ---: |
| Prefill, sequence length 8 | 568,152 | 18,069,832 | 18,069,832 |
| Decode, cache length 13 | 71,019 | 2,258,729 | 2,258,729 |

On 5.26.0, full-depth prefill checks also agreed for BLOOM-560M,
GPT-Neo-125M, GPT-NeoX-20B, Mamba-130M and Qwen4-35B-A3B. Each retained
its original MAC total. Both builds passed 359 tests with 19 reviewed
warnings. All 54 Model Evidence reports passed native validation and
matched the previous bytes within each build. Every trace retained
`partial` compute coverage. Reductions, normalizations, nonlinear
activations and arithmetic inside fused operators remain outside this
additional count.

## Operator work

The wider [Python report](../README.md#inspect-reductions-normalization-and-activations)
includes the elementwise rows above. The [counting rules](../docs/model-evidence-v1.md#operator-work)
keep other units separate from scalar FLOPs. Use the same
[conformance commands](#model-evidence-v1-conformance) to reproduce the
31-trace replay. The independent checks use the exported input and output
sizes, including group counts derived from the recorded axes.

| Transformers | Counted nodes | Integral nodes | Unknown in scope | Traced scalar FLOPs | Expanded scalar FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5.26.0 | 1,482 | 143 | 0 | 47,812,342 | 1,004,707,756 |
| 5.28.0.dev0 | 1,476 | 147 | 0 | 47,802,422 | 1,004,576,812 |

These are regression totals across different models. On both builds,
218 reductions included seven integral scans and two width-one sums.
The 56 affine LayerNorm nodes contributed 84,401,712 expanded scalar
FLOPs and 5,680 reciprocal square roots. The two embedding traces
contributed two square roots for their L2 norms. One explicit square
root node added 32 calls. Across both versions the six floating
subtractions and 21 divisions per build contributed 810,480 traced
scalar FLOPs. Expansion produced 11,857,920 subtractions and 174,016
divisions. The 17 locked and 18 source integral subtractions contributed
zero. A mixed Boolean subtraction succeeded on meta and failed on CPU,
so that case remains unknown in the report.

| Expanded unit | 5.26.0 | 5.28.0.dev0 |
| --- | ---: | ---: |
| Comparisons | 2,970,688 | 2,941,120 |
| exp | 60,786,912 | 60,753,120 |
| tanh | 18,483,200 | 18,483,200 |
| erf | 7,868,416 | 7,868,416 |
| rsqrt | 62,702 | 62,702 |
| sqrt | 34 | 34 |
| sin | 9,600 | 9,600 |
| cos | 9,600 | 9,600 |
| log | 128 | 128 |
| neg | 13,681,216 | 13,681,216 |

The source build moved one BLOOM and two GPT-Neo softmax nodes into
SDPA. This accounts for 97,152 fewer visible expanded scalar FLOPs,
33,792 fewer exponentials and 29,568 fewer comparisons. The remaining
33,792 scalar FLOPs of the difference come from the explicit additions
described above. No hardware speedup follows from that change in visibility.

For Qwen3-8B, adding `--with-operator-work` to the
[example command](../README.md#inspect-elementwise-flops) gave identical
results across builds. With `--no-fold-layers`, direct enumeration
reproduced the expanded arithmetic and all four special function counts.

| Mode | Traced scalar FLOPs | Expanded scalar FLOPs | Expanded exp | Expanded rsqrt | Expanded sin and cos, each | Expanded neg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill, sequence length 8 | 1,141,592 | 36,419,912 | 3,538,944 | 12,104 | 1,024 | 737,280 |
| Decode, cache length 13 | 142,699 | 4,552,489 | 442,368 | 1,513 | 128 | 92,160 |

On 5.26.0, full-depth prefill also agreed for BLOOM-560M, GPT-Neo-125M,
GPT-NeoX-20B, Mamba-130M, Qwen4-35B-A3B, the T5 Small encoder, BGE-M3
and Falcon-7B. Each check compared the
multiplicity of each operation, status, scalar cost and special function
count against the unfolded graph. The original MAC totals agreed too.

In both builds, appending one singleton axis to an observed output
made the corresponding row unknown and excluded it from all subtotals.
These controls covered BGE-M3 division, Falcon-7B sine and cosine,
Qwen4 subtraction and square root, and T5 logarithm.

Changing the last output dimension of BART LayerNorm, Qwen3 mean, Qwen3
SiLU or T5 softmax failed the corresponding check. The original graphs
passed. A separate CPU control rejected an integral LayerNorm bias that
meta accepted, so the verifier explicitly checks affine dtypes.

## Offline reader rehearsal

The release CLI and the pure Rust example were built offline with the
locked Cargo dependencies. Native validation accepted all 54 public
reports from the two builds. The standard-library Python reader and the
Rust reader returned identical profiles for the checked-in 1.0.0 example
and a freshly exported 1.1.0 Qwen3-8B decode at cache length 13. Both
reported 8,190,735,360 unique parameters, 36 cache increments of 2,048
elements and 15,144,452,096 FLOPs with partial coverage.

Both accepted an artificial 1.15.0 document with an extra optional field
and rejected versions 2.0.0 and 1.00.1. A real prefill-only report passed
native validation. Neither example returned a decode profile for it.
The [consumer walkthrough](../README.md#model-evidence-v1-for-offline-consumers)
keeps document validation separate from reading individual measurements.

## Fused attention

The offline replay checks every visible ATen SDPA node against
`torch.utils.flop_counter.sdpa_flop_count`. It independently recomputes
softmax work per row using the exported output width and score geometry.
The following counts include layer repeats except for the node counts.

| Across 31 traces | Transformers 5.26.0 | Source 810061e9 |
| --- | ---: | ---: |
| Matched nodes | 27 | 30 |
| Matrix FLOPs already counted | 613,023,744 | 621,674,496 |
| Dense reference scalar FLOPs | 5,579,136 | 5,725,440 |
| Exponentials | 1,459,968 | 1,493,760 |
| Comparisons | 1,282,176 | 1,311,744 |

The source build exposes three additional SDPA calls and fewer explicit
softmax operations. One of its masks is additive. Both builds rejected
separate changes to a Qwen3 decode counter, output width and mask width.
A small CPU control with query width four and value width six exercised
grouped heads, causal attention, Boolean masks and floating bias. Implicit
head or batch broadcasting can be valid on CPU and stays unknown here.
These are cohort regression checks. Each graph retains partial coverage.

## Text task inputs on 2026-12-22

Use the [conformance commands](#model-evidence-v1-conformance) with the
same two builds. For BERT masked language modeling, BGE-M3 pooling and
RoBERTa MNLI classification, keep the official prefill result fixed and
alter one input observation at a time. Each changed document must still
pass native validation. Compare it once with the task lock and once with
an explicit task. The two comparisons share the same document.

| Change | Expected task status |
| --- | --- |
| Remove the input list and its evidence entry | unknown |
| Omit the attention mask | unknown |
| Omit the sequence length | unknown |
| Increment the token sequence length | mismatch |
| Increment the batch size of the mask | mismatch |
| Change token IDs to float32 | mismatch |

The CLI returned 0 for the unmodified MNLI report. It returned 1 for
missing inputs, a missing mask, a missing sequence length, an altered
token axis or floating-point token IDs. Replacing the three output columns
with one and requesting a reranker also returned 1. Without a task request,
removing the input list left the architecture-only comparison successful.
These checks cover the tracer's named input tensors and output geometry.
They do not exercise tokenization, label semantics, scores or weights.

At engine revision `b34c5c1`, each build passed 336 Python tests with
19 warnings. The Rust evidence targets passed 23 pure and 31 CLI tests
with overlap. Each build detected 18 task input mutations in addition to
323 changed configuration observations and 266 losses. All 54 regenerated
reports matched the previous same-build bytes and passed the pure Rust
reader. Across builds, the same ten measurement differences remained.
No unexpected changes or lost or gained observations were found.

### Direct class counts and auxiliary labels

The follow-up `test_classifier_width_tracks_the_official_meta_head` reads
the output projection of `RobertaForSequenceClassification` on the meta
device. Both framework builds gave these results with each declaration
supplied by itself.

| Original declaration | Projection rows | Independently declared width |
| --- | ---: | --- |
| `{"num_labels": 3}` | 3 | 3 |
| `{"id2label": {"0": "score"}}` | 1 | 1 |
| `{"_num_labels": 3}` | 2 | unknown |
| `{"label2id": {"score": 0}}` | 2 | unknown |

Only the first two inputs established the classifier width. The last two
used the framework default. Their auxiliary declarations can still reveal
contradictions when paired with an explicit count or forward label map.
The one-score reranker check requires a declared width of one and one
actual score for each batch item.

After the follow-up, each build passed 341 Python tests with the same
19 warnings. Rechecking the 27 documents per build preserved all 323
configuration mutations, 266 losses and 18 task input controls. Re-exporting
the three pinned task fixtures produced identical bytes within each build.

## Export warning review

Run `python tests/check_warnings.py -q -rs` inside each prepared environment.
The [CI check](../tests/check_warnings.py) inspects warnings recorded by
pytest after normal filtering. It preserves the pytest summary and returns
1 for an otherwise passing suite with an unreviewed warning. Existing
pytest failures retain their exit codes. The check covers warnings emitted
in the pytest process. Subprocess logs and GraphIR diagnostics have
separate checks. Since [T402](#t402-results), additional copies beyond
each test's reviewed count for a warning category also fail the run.

| Reviewed cause | Occurrences | Independent control |
| --- | ---: | --- |
| LSTM flat weight cache | 12 | Check EnCodec encoder and decoder parameter order and the existing operation counts against PyTorch. |
| Mimi codebook cache | 3 | Require each codebook's usage and embedding buffers at the clamp and division inputs. |
| Oobleck convolution weights | 2 | Check both trained weight normalization inputs on all 16 convolutions per component. |
| Oobleck legacy weight normalization API | 1 | The same input checks cover the hook that builds the transient weight. |
| RecurrentGemma recurrent state | 1 | Export the same instance twice. Compare programs and check that all three recurrent states are cleared. |

The counts describe the observed runs. A framework upgrade can remove a
warning or reorder a list of assigned attributes. Rerun both builds, compare
the affected test IDs and inspect every new attribute against the exported
inputs or state. Remove obsolete matches after confirming the supported
builds no longer emit them. Add a match only with an independent control.
An injected extra attribute and a warning from a new test both failed
review. Removing a weight or buffer input in each audio family and retaining
a recurrent state each failed the corresponding correctness test.

On 2026-12-22, both builds at `dd3b723` passed 354 Python tests without
skips. All 19 warnings matched the same eight test origins in each build
and in the preceding Ubuntu CI log. The Rust evidence targets passed 23
tests without default features and 31 with the CLI, including shared tests.

The native reader validated all 54 public reports. Each build preserved
the previous 27 files byte for byte and detected all 323 value changes,
266 observation losses and 18 input mutations. The two builds retained
the same ten measurement differences with no unexpected differences.
Separately, Transformers logged the same seven token ID range messages
as before for Qwen2.5-Omni's talker vocabulary (8,448). The replay traces
the thinker's text component (152,064 tokens). It does not validate the
talker's token mapping or audio generation.

## Nested task replay

The [conformance replay](../tests/evidence_conformance.py) also constructs
a local LLaVA config with a one-layer BERT text component. The synthetic
repo, task locks and pooling metadata exercise scope selection. They add
no public checkpoints to the cohort.

| Task | Official prefill output | Substituted parent width |
| --- | --- | ---: |
| Encoder | [1, 8, 16] | 77 |
| CLS embedding | [1, 16] | 77 |
| Masked LM | [1, 8, 47] | 87 |
| Classifier | [1, 3] | 1 |
| Reranker | [1, 1] | 3 |

Each original and changed report passed native validation. Both explicit
and locked requests accepted the five originals and rejected all five
substitutions. The native reader requires the pooled width to agree with
the reported hidden size, so the embedding control changed both together.
That control also failed architecture verification. The four other changes
affected only task verification.

An additional `--strict --task encoder` check on the public reports
at `dd3b723` exposed a class selection error. The T5, Qwen2.5-VL and
Qwen2.5-Omni encoder outputs passed in both builds. BART's official
`BartEncoder` failed despite the correct [1, 8, 768] output. Substituting
`BartModel` or `T5EncoderModel` passed because the generic encoder check
accepted a `Model` suffix. T5 also accepted `BartModel`. The
[shared inventory test](../tests/test_upstream.py) independently checks
the actual encoder class and output against each full parent.

The follow-up checks the exact encoder classes for BART and T5. Both
builds exercised 22 CLI cases using local copies of the pinned configs.
All six architecture-only controls and four correct task requests passed.
The 12 requests with a parent or cross-family class failed only the encoder
task. They covered an explicit request, an independent correct lock and a
deliberately wrong lock agreeing with the substituted class.

Both final suites passed 356 tests with the same 19 warnings and zero
skips. The updated replay checked all four public encoder controls and
reproduced all 54 reports byte for byte within each build. All 31 traces
per build still have partial operator coverage.

## Configuration and encoder regressions

The 2026-12-22 replay of engine commit `70b481a` used the two Transformers
builds listed above. The original five-file type check
with Pyright 1.1.414 went from 176 errors at `7f5f9c8` to zero in each
environment. The baseline was 129 in the loader, 39 in the config tests
and eight in the verifier tests. The verifier and replay script stayed
clean. This check covers only those five files.

The DistilBERT fixture previously built a 0 × 768 FFN projection with
`hidden_dim=0`. Both native CLIs now reject that input. A declared width
of 128 and the omitted default of 3072 matched the respective meta
projections. A BERT encoder with `hidden_size=64` and `n_embd=96` matched
the independent width and task checks in both builds. GPT-2 rejected
the conflicting pair.

The [encoder test](../tests/test_config.py) uses three layers, four heads,
64 hidden channels, 16 channels per head, 128 FFN channels and 128 tokens
in the vocabulary. Folded and full traces matched the corresponding
official meta encoder counts. All produced a [1, 8, 64] output. A separate
native export checked each original class and a substituted encoder class.
Both forms passed structural validation. Only the original passed the
independent encoder task check.

| Resolved class | Encoder parameters | Reported full_flops |
| --- | ---: | ---: |
| T5EncoderModel | 107,072 | 1,622,016 |
| MT5EncoderModel | 131,648 | 2,015,232 |
| UMT5EncoderModel | 131,904 | 2,015,232 |
| LongT5EncoderModel | 107,072 | 39,321,600 |

These figures describe the synthetic configurations at sequence length
eight. The FLOP counter covers the traced matrix operations at two FLOPs
per MAC. The difference between T5 and LongT5 illustrates why matching
parameter counts and output shapes alone cannot establish the encoder class.

Each full suite passed 447 tests with zero skips. All 19 warnings still
matched the same eight test origins as the baseline. Comparing architecture
listings against all six upstream task mappings yielded 447 entries for
403 model types in the locked build and 454 for 410 in the source build.
The CLI-enabled Rust test suite passed 82 tests, including 14 PyO3 tests.
The pure Rust checks passed 23 evidence tests and one reader example.
The feature sets share tests.

The pure reader accepted 54 reports. All 27 files in each build matched
the corresponding P37 bytes. The ten expected cross-build measurements
remained, with no unexpected changes or lost or gained observations.
Each build detected all 323 mutations and 266 eligible losses. The separate
Omni audio evidence also retained identical bytes. Only three source line
numbers moved in its GraphIR, each pointing to the same operation as before.
All 31 traces per build still report partial compute coverage.

## Archived T5 variants

The [offline references](../tests/test_upstream.py) pin each public revision
and the SHA-256 of the unmodified config. At batch one and sequence length
eight, folded and full traces matched both official stacks and their parent
on Transformers 5.26.0 and 5.28.0.dev0 (`810061e9`). Counts use parameter
object identity on meta. No checkpoint tensors were downloaded.

| Model | Encoder | Decoder | Shared | Unique parent |
| --- | ---: | ---: | ---: | ---: |
| google/mt5-small | 146,940,608 | 153,236,160 | 128,057,344 | 172,119,424 |
| google/long-t5-local-base | 109,628,544 | 137,949,312 | 24,674,304 | 222,903,552 |
| google/umt5-small | 150,153,216 | 156,448,768 | 131,268,608 | 175,333,376 |

The first two archives yield four independently checked components in
`t5-variants/` alongside the original 27 reports. Per build, all 42 declared
or derived field comparisons matched, all 42 mutations failed and all 34
eligible observation losses became unknown. Both substituted T5 encoders
passed structural validation and failed task verification. The decoder
check also confirmed the observed tying despite the serialized false flag.
LongT5 declares 4,096 positions. mT5 declares no position limit and uses
six 64-channel heads with a 512-channel model width.

The UMT5 archive lacks `model_type`. Raw dispatch fails. Passing
`UMT5Config.from_dict(raw)` explicitly produces a separate report under
`t5-variants/effective/`. Its effective digest cannot bind the raw archive.
The two effective configs differed only in `transformers_version`, which
also changed their digests. The native reports agreed after excluding that
digest and the version field. CI validates the digest in each environment
and compares the two byte-pinned reports across environments.

Each offline suite passed 471 tests with the same 19 reviewed warnings
from eight tests. The Rust CLI suite passed 82 tests. The pure Rust
configuration passed 23 evidence tests and one reader example.

The pure reader accepted all 60 reports. All 54 original reports retained
identical bytes within each build compared with `d5650d6`. The original
cohort retained ten expected cross-build measurement differences and
no unexpected changes or losses. All 31 traces per build still have
partial operator coverage. The separate Omni audio evidence also retained
identical bytes.

## Upstream reference type checks

The [type check](../README.md#offline-configuration-and-counting-gate)
first added `tests/test_upstream.py` to the seven files covering
configuration, verification, arithmetic and conformance. With Pyright
1.1.414, both builds reported 110 errors in the reference tests at
`c0f9484`. Explicit checks for required values reduced that count to 51.
Both builds then passed all eight files without suppressions.

The reference tests use the official config classes to read model-specific
fields and PyTorch's named accessors to check parameter roles. The Qwen4
test also verifies the exact layer containing the sparse lookup. The
GPT-Neo test checks each folded attention type against the original blocks.
Across both builds, all six configurations switched to `from_dict`
produced the same serialized settings as their original constructors.
Five temporary changes failed at the intended assertions in each build.
They removed cache or checkpoint coverage, duplicated the sparse lookup,
aliased two BART weights or changed a GPT-Neo attention type.

Run `python -m pytest -q tests/test_upstream.py` in each environment to
exercise these runtime checks.

## Public reader compatibility

The [reader checks](../tests/evidence_readers.py) run after native export.
The CLI validates each case independently. Python validates the original
bytes on stdin before decoding them. The Rust example uses the library
with default features disabled. Both must return identical JSON values
on success and leave stdout empty when the query fails.

The 16 cases include the 1.0 example, two current decode reports, a
prefill-only BERT report, six invalid versions, an escaped duplicate key,
full FLOPs below traced work, a synthetic 1.12.5 subtotal with the
largest unsigned 64-bit FLOP count,
a 100-parameter deficit hidden by that subtotal, a missing parameter
inventory with inherited width evidence and a conflicting width.
Native validation accepts the two reports that cannot answer this query.
It rejects all nine malformed reports.

On 2026-12-23, Transformers 5.26.0 and 5.28.0.dev0 (`810061e9`) each
passed 479 offline tests with the same 19 warnings from eight tests.
Pyright passed on 11 files, including the standalone Python reader
and its two test files. The Rust CLI suite passed 83 tests. The pure
Rust evidence and example suites passed 24 and two tests respectively.

Each build retained all 30 report files byte for byte against the
previous run. The original 27 reports contain 29 prefill and two decode
traces, 1,148 known and 132 unknown evidence entries per build. All
27 still have weak identity. The ten expected cross-build measurement
differences remained. Separate copies of the reader that skipped native
validation, rounded the large count or substituted zero for an absent
inventory each failed the compatibility check.

## Fixed-length speech inputs

Run `python -m pytest -q tests/test_config.py tests/test_upstream.py tests/test_verify.py -k speech`.
The native conformance run also writes a `speech/` directory. Compare
the two builds with the same `tests/evidence_drift.py` invocation as
the original cohort, pointing both paths at that subdirectory.

Whisper large-v3 (`06f233fe`) and Qwen2-Audio-7B-Instruct (`0a095220`)
both require [batch, 128, 3000]. The conformance test restores one
trailing space in the Qwen configuration before checking the original
SHA-256. The lock identifies the input archive. The trace alone still
lacks a revision. Both full-depth meta encoders own 636,968,960 parameters.
Whisper returns 1,500 steps and Qwen2-Audio pools to 750.

Request `num_mel_bins` and `input_frames` on the encoder for strict
verification. The first compares axis 1 of the named input with the
scoped declaration. The second compares axis 2 with twice the declared
source positions. Omitted or dynamic axes cannot confirm either value.
Packed Omni chunks and raw waveform lengths have different contracts.
On Transformers 5.26.0 and 5.28.0.dev0 (`810061e9`), the two reports
agreed across builds. Each run detected four changed dimensions and
four lost observations. The three T5 variant reports retained their bytes.

For the pinned Qwen2-Audio conditional generation model, the audio
tower (636,968,960), text trace including the LM head (7,754,878,976)
and parent-only projector (5,246,976) account for all 8,397,094,912
parameters. Each of the two distinct token and output tables has
639,107,072 parameters. Both environments matched component counts,
roles and buffers. Changing just the nested sharing flag ties the
standalone language model while the official parent keeps two tables.
The verifier reports the count and identity differences. The separate
component traces cannot establish execution of the projector.

## Local distribution rehearsal, 2026-12-23

The [distribution commands](../docs/model-evidence-v1.md#checking-local-distributions)
test the Python wheel and the Rust crate outside the checkout. At
`7b955fb`, both manifests still identify version 0.18.0. This run used
Python 3.12.9, PyTorch 2.15.0, uv 0.14.0 and Rust 1.100.1 on macOS arm64.
The two framework builds were Transformers 5.26.0 and 5.28.0.dev0
(`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`).

| Local artifact | Entries | SHA-256 at the tested commit |
| --- | ---: | --- |
| Python wheel | 17 | `6bee20609c4d25f9c116e07bfd6ee0bb138ad4f7a3a3c83ae97808849ade4a91` |
| Python source archive | 123 | `a8cd616bd936844e478496ff283226a3305b1ae85a1bd421126fb6163d548ef5` |
| Rust crate | 23 | `3298b6479aae913d3e9a0d0401379e3e17124f654983f03310d4ee249a184351` |

The wheel was built from the source archive. Each fresh environment
loaded its own installed tracer and reused local framework dependencies.
All package modules matched the source bytes. The crate included its
schema, reader and fixtures. None of the archives included the local
task log or downstream adapter. An initial unpacked test failed because
it referenced a report outside the crate. The pure tests now use local
fixtures. The reader replay still checks the real Qwen3 report.

| Check | Result per framework build |
| --- | --- |
| Python offline suite | 509 passed, 19 reviewed warnings from eight tests |
| Pyright | 13 files, no errors or warnings |
| Rust with CLI enabled | 84 passed |
| Compute ordering controls | 18 invalid reports rejected, 36 accepted |
| Native and packaged reader replay | 32 reports validated and 16 profile cases checked |
| Speech axis checks | Four changes and four lost observations detected |

The unpacked crate also passed 21 library tests, 25 pure evidence tests
and two reader tests. Rust formatting, three Clippy configurations,
wasm32 checking and Ruff lint passed. Ruff formatting flagged the same
19 files as the pre-change checkout. The formatter proposed identical
edits for `meta_loader.py`.

Each build preserved all 30 pre-speech reports byte for byte and added two
speech reports. The 32 files per build include the effective UMT5 export.
They contain 39 prefill and two decode traces, 1,454 known evidence
entries and 180 unknowns. The original 27 reports differed across builds
in eight activation measurements and two non-persistent buffer counts.
The two declared T5 variants and the two speech reports had no unexpected
changes. Compare the effective UMT5 export against its own build because
its normalized configuration depends on the framework.

### Limits on release claims

All 32 reports still have weak identity. None of the 41 traces supplies
checkpoint coverage or complete compute accounting. The replay can
verify the stated configuration and graph properties. It cannot certify
a checkpoint revision, an entire teaching diagram or a benchmark score.
Consumer-specific policies and coverage counts stay separate from these
public reader checks.

The offline run exercised cached dependencies and one host platform.
Python-backed Rust integration tests still require the shared configs in
the source tree. Publishing requires selecting the release version and
rebuilding from the intended release commit. These digests identify the
local rehearsal only. No version, tag or registry entry was changed.

## Generative model verification after P52

The P53–P56 run used engine commit `acc35ee` and the two environments
in [the distribution rehearsal](#local-distribution-rehearsal-2026-12-23).
Run the [offline tests](#reproduce-the-two-test-environments) and
[native conformance replay](#model-evidence-v1-conformance) in each
environment. Keep the cached snapshots and header controls outside the
original report directory. These checks answer different questions and
their denominators overlap.

### Configuration identity

With the reviewed Hub snapshots already in the local cache, run

```sh
export HF_HUB_OFFLINE=1
bin="$CARGO_TARGET_DIR/debug/llm-dag-tracer"
python tests/evidence_conformance.py "$bin" "$CARGO_TARGET_DIR/captured" --cached-snapshots
```

The [source locks](../tests/test_upstream.py) identify the seven inputs.
Qwen2-Audio uses the original bytes with the trailing space preserved.
Both builds captured seven immutable config revisions, verified the raw
and normalized digests and passed strict verification on one prefill
component per snapshot. The table lists the exact scopes.

| Model | Component checked | Commit prefix |
| --- | --- | --- |
| Qwen3-8B | text | `b968826d` |
| Qwen4-35B-A3B | text | `c93e56b8` |
| Qwen2.5-VL-72B-Instruct | text | `89c86200` |
| Qwen2.5-Omni-7B | text | `ae9e1690` |
| T5 Small | text encoder | `df1b051c` |
| Whisper Large V3 | encoder | `06f233fe` |
| Qwen2-Audio-7B-Instruct | audio | `0a095220` |

Each build rejected seven repository substitutions, seven revision
substitutions and seven whitespace-only changes. Removing the observed
revision left an archived source with a lock and a missing identity
without one. All seven traces still have absent weight evidence and
partial compute. The checks rely on the integrity of the local cache.
The moving-ref and shard tests exercise controlled responses at the
transport boundary. Live Hub requests were outside this run.

### Checkpoint geometry

The default replay now passes three synthetic inventories through native
export and validation. Qwen3-8B prefill and decode each match 399 stored
tensors. GPT-2 XL prefill matches 580 with its shared table stored once.
The [independent inventories](#reconciliation-of-dense-and-tied-inventories)
use full-depth meta modules. Transposing the last layer's K projection
or GPT-2's combined QKV projection kept total bytes constant and failed
the complete-coverage requirement on all three traces in each build.

The separate [original headers](#header-evidence) again matched on both
builds. Qwen3-8B covered 399/399 tensors and 8,190,735,360 elements in five
shards. Qwen3-Embedding-8B covered 398/398 tensors and 7,567,295,488
elements in four. Both passed the full native weight gate. To repeat with
each external directory containing the config, index and shard prefixes,
including the embedding model's pooling files, use

```sh
python -m llm_dag_tracer.cli extract "$HEADER_DIR" --seq-len 8 --all-shards \
  --format ir --out-dir "$CARGO_TARGET_DIR/header-check"
"$bin" validate --strict-static --strict-export --strict-weights --require-full-weights \
  "$CARGO_TARGET_DIR/header-check/graph_ir.json"
```

The checkpoint revisions remain unknown. No payload was read and no
synthetic header was used to authenticate a snapshot. Unavailable shards
remain partial. An observed shard with missing, misplaced or unexpected
names invalidates the audit before it can alter a cached inventory.

Both builds also exercised the strict Qwen3-8B CLI requirements together.
The cached config passed `--require-identity captured`. Adding
`--require-checkpoint complete` returned 1 with only `checkpoint:complete`.
The archived header trace passed the latter requirement alone. Adding
the identity requirement returned 1 with only `identity:captured`.

### Attention and compute

Run `python -m pytest -q tests/test_operator_work.py -k sdpa` and
`cargo test --offline --manifest-path rust/Cargo.toml --no-default-features --test evidence flops_coverage`.
The [counting rules](../docs/model-evidence-v1.md#fused-attention)
now separate the QK score shape from the output of the value product.
At query and key lengths 3 and 5 and widths 4 and 6, the CPU counter
gave the following results for inputs with two query heads.

| Batch sizes of Q, K, V | Softmax rows | Old matrix FLOPs | Verified matrix FLOPs |
| --- | ---: | ---: | ---: |
| 1, 3, 3 | 18 | 600 | 1,800 |
| 1, 1, 3 | 6 | 600 | 1,320 |

A separate CPU sweep varied all six batch and head dimensions over
`{1, 2}` at those lengths and widths. The 64 combinations all matched
`torch.utils.flop_counter.FlopCounterMode`. The native exporter previously
certified an opaque operation if its claimed 48 FLOPs agreed with the
summary. It now leaves such graphs partial, including fused attention
with only the two matrix products counted. Standalone readers lack
the original graph needed to reconstruct per-operator coverage.

### Compatibility and remaining gaps

Each build passed 527 Python tests and 84 Rust tests with CLI features.
The warning guard accepted the same 19 warnings from the same eight
tests as P52. Pyright passed on 16 files, including the tracer, repository
probe and its tests. The locked Rust build also passed 21 library tests
and 25 evidence tests without default features and two reader tests.
These suites overlap. Rust formatting, all three Clippy configurations,
the pure wasm32 check and Ruff lint passed. Ruff formatting still flagged
the same 19 files as `f28bc7d`. No proposed formatter changes intersected
new Python lines.

The 32 original reports per build were byte-identical to P52. Both
readers agreed, including the legacy and invalid cases. All 78 earlier
conformance counters were unchanged, including 323 declared comparisons,
323 detected mutations and 266 eligible losses. The new counter records
three synthetic header traces separately. The original 27 reports retain
the ten known cross-build measurement differences. The two declared T5
variants and two speech reports showed no additional differences. The
effective UMT5 digest is still compared within its own build.

All 32 original reports per build retain weak identity. All 41 traces
still have absent weight evidence and partial compute. The 127 operators
in the folded Qwen3-8B prefill sample include eight linear projections
and one SDPA with positive matrix counts. The explicit operator report
separately reviews additions and multiplications. A complete comparison
would also need a consistent treatment of fused work, casts and layout
operations. Neither basic operator counts nor these supplemental checks
establish a complete parent model or a benchmark score.

## Checkpoint and configuration pairing after P60

The offline Hub cache contained 86 snapshot directories with a root config,
zero root `model.safetensors.index.json` files and three snapshots with
root Safetensors files. BERT and a standalone Kokoro conversion were outside
the selected generative Transformers controls. The MLX Whisper Large V3
Turbo conversion at `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb` included
both config and header. Its raw config SHA-256 started with `b34fc29e`.
`read_local_safetensors_header` found 587 entries with normalized inventory
SHA-256 starting with `5ba03fb8`. Its convolution axes use the MLX layout.
None of these files qualified as a complete native generative checkpoint
with a captured revision. No weight payload was read.

Run `python -m pytest -q tests/test_repo_probe.py tests/test_verify.py -k
'captured_graph or complete_modes or pinned_shards'` in both environments.
The controlled Qwen2 transport test builds header metadata from a separate
three-layer meta model. Only the matching repository and revision can
reach header loading. Other repositories, changed or missing commits and
local paths fail without changing existing evidence. A separate test
checks equal, conflicting and missing digests across two modes.

## Generative model verification after P56

The locked build uses Transformers 5.26.0. The source build uses
5.28.0.dev0 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Both run
PyTorch 2.15.0 offline. The [conformance commands](#model-evidence-v1-conformance)
replay the original inputs. Additional controls use local fixtures.

### Configuration, inventories and paths

Run the focused controls from the checkout root.

```sh
python -m pytest -q tests/test_config.py tests/test_upstream.py tests/test_semantics.py
cargo test --offline --manifest-path rust/Cargo.toml --features cli --test pyo3_integration decode
```

The router checks distinguish the official
expert count from foreign fields. DeepSeek-V3 uses 256 gate rows even
when a separate `num_experts` says eight. In the six-layer sparse Qwen
control a shared embedding and a single expert yield 175,296 unique
parameters. The prior fold produced 230,400. The independent inventory
checks shapes, dtypes, ownership and buffer persistence.

The mixed cache tests use prefixes of five and thirteen tokens. The
Rust consumer checks cache geometry and rejects same-size substitutions.
Qwen2.5-VL and Omni use representative layers. The Omni Thinker control
packs one 200-frame audio chunk and 200 image patches. The two features
both have shape `[50, 3584]`. Swapping them, bypassing the audio scatter
or changing its token breaks the path check. Dynamic packing, Talker
and a complete parent parameter count remain outside this control.

### Explicit rotary sign changes

Rank zero-counter operator nodes in the 31 original traces after removing
the previously counted rows. By occurrence, explicit negation led the
remaining arithmetic candidates on both builds with 39 nodes. Each also
had eight clamp-min, three softplus and two absolute-value nodes. Shape
operations, indexing, casts, mask logic and inference dropout are excluded
from this ranking. Frequency does not establish runtime cost.

The T5 Small decoder negates an integer `[8, 8]` position tensor.
It remains `non_floating`. The other 38 nodes account for 13,681,216
floating sign changes after expansion. The [operator table](#operator-work)
includes both categories. The separate scalar FLOP totals remain unchanged.

Run `python -m pytest -q tests/test_operator_work.py -k negation`. The
three-layer Qwen3 CPU control counts floating outputs of actual ATen
negations during the forward pass. Four query and two key heads each
rotate eight channels per token. The folded and unfolded graphs agree
with 1,152 sign changes for eight tokens and 144 for one decode step.
The FP32 cache grows from 13 to 14 tokens at 768 bytes per token.

The [Qwen3-8B example](#operator-work) retains 121,127,305,216 matrix
FLOPs in prefill and 15,144,452,096 in decode. Its BF16 KV cache uses
147,456 bytes per token per sequence. Explicit floating negations have
their own unit. The scalar and matrix subtotals exclude these operations.

The [seven cached snapshots](#configuration-identity) passed strict
identity checks in both environments. The seven existing Omni Talker
token diagnostics remained visible during configuration loading. The
Thinker trace cannot validate the Talker vocabulary. The checkpoint
controls above still depend on synthetic headers.

### P62 replay

Each build passed 581 Python tests with the same 19 reviewed warnings
from eight tests, 84 Rust tests with the CLI feature and Pyright on 18
files. The lock also passed the 46 no-default-feature tests, two reader
tests, three Clippy configurations, Rust formatting and the wasm32 check.
Ruff lint passed. Its format check still flagged the same 19 files as
P56, with no proposed change on a new line.

Both readers passed the legacy and malformed controls. Of the 32 reports
per build, 31 matched P56 byte for byte. Only two evidence locators in
Qwen4-35B-A3B changed. The expert count and Top-K now cite the declared
`text_config` fields. All 32 reports matched the intermediate P59 run
byte for byte. The same ten cross-build measurement differences remained.
Each original replay retained 323 matches, 323 detected substitutions and
266 detected observation losses. All 41 traces across the 32 documents
remain partial for compute and lack checkpoint evidence. Each document
still has a weak identity. The seven captured snapshots are separate.

## Diffusion conditioning after P62

Run `python -m pytest -q tests/test_semantics.py -k diffusion_conditioning`
in both environments with Diffusers 0.43.0. Six small configurations use
official meta models at full depth, eight encoder tokens and batch one.
These are controlled inputs, separate from the pinned model cohort.

| Component | Input variation | Sample shapes |
| --- | --- | --- |
| FLUX | 64 × 32 and 64 × 64 pixels | `[1, 8, 64]` and `[1, 16, 64]` |
| Wan | 5 and 9 frames at 64 × 64 | `[1, 16, 2, 8, 8]` and `[1, 16, 3, 8, 8]` |
| Stable Audio | 16 and 32 latent positions | `[1, 64, 16]` and `[1, 64, 32]` |

Folded parameter counts match separate full-depth models. Expanded
matrix work agrees with direct enumeration of the unfolded traces.
For each example, swapping the second attention block's K and V inputs
or feeding the projected key into V preserves dimensions and breaks
the path check. A same-width FLUX latent cannot replace the encoder
input. A missing encoder label leaves the result unsupported.

## X-VLA action prediction

Run `python -m pytest -q tests/test_lerobot_vla.py -k xvla` with LeRobot
0.7.0. The offline miniature uses two valid 64 × 64 camera views, eight
text tokens, two language encoder layers and three action blocks.
An independent CPU policy gives 328,016 parameters. Its primary context
has 73 tokens, its auxiliary context has 65 and both have width 64.
One generation step produces `[1, 6, 20]` in the EE6D action space even
with four execution steps and eight declared environment coordinates.
The comparison concerns internal geometry. It does not establish that
the environment can execute these actions.

Both stacks use local index zero for their first representative.
Applying the encoder repeat to both omitted 20,156,416 matrix FLOPs.
Qualifying each mapping with its module path restores 92,734,976, equal
to the unfolded trace on both builds. Expanded activation bytes also
agree. Both native CLIs accepted the resulting GraphIR and evidence.
Bypassing the context, transposing the decoder projection and using the
execution horizon as the output horizon fail the path check. Missing
noise geometry and unsupported policies remain unverified.

## Generative cohort, first expansion

Count one repository and immutable revision per input. The 32 original
locks and [20 new pins](../tests/fixtures/generative-pins.json) have 52
distinct identities and 52 distinct fixture digests. Seven archived cases
cover masked LM, embeddings, classification, discrimination or the BART
backbone. Keep those in the original suite. One new Llama repository is
gated and stays in the batch denominator. The other 44 configurations span
35 families toward the 100-config target. This counts candidate inputs,
including failed ones. Synthetic cases, extra modes, components and the
seven previously captured snapshots add no new configurations.

| Original task scope | Families and counts | Inputs |
| --- | --- | ---: |
| Causal text | OPT ×3, GPT-NeoX ×2, Mistral, Phi-3, Qwen2, BLOOM, Falcon, GPT-J, GPT-Neo, GPT-2, Mamba, Phi and Qwen3 | 16 |
| Conditional or multimodal parent | Qwen4 MoE, Qwen2.5-VL, Qwen2.5-Omni | 3 |
| Sequence generation | T5, mT5, LongT5, UMT5 | 4 |
| Speech or audio | Whisper, Qwen2-Audio | 2 |

The new batch uses the first declared causal LM class on cached candidates
outside the original set. It checks text prefill of eight tokens and decode
with a 13-token prefix. Use a fresh directory per build, an offline Hub
cache with matching refs, and the corresponding native binary.

```sh
HF_HUB_OFFLINE=1 python tests/generative_cohort.py "$BIN" "$OUT/reports" > "$OUT/batch.json"
```

Both runs exited 1 because the command retains failures. Missing configs
also produce a nonzero exit. Each run accepted 15 of 20 candidates with
captured identity and the declared task class. These include Qwen2,
Qwen3 MoE and DeepSeek-V3 twice each, plus LFM2 MoE, Qwen3-Next, RWKV,
Zamba, DeepSeek-V2, Mistral, Mixtral, Nemotron and Dots1 once each.
The independent Zamba query projection confirmed 464 channels per head.
The prior generic formula incorrectly expected 232.

| Outcome | 5.26.0 | 5.28.0.dev0 |
| --- | ---: | ---: |
| Passed | 15 | 15 |
| Failed | 1 | 3 |
| Unsupported | 3 | 1 |
| Missing | 0 | 0 |
| Skipped | 1 | 1 |

Both builds reject the archived xLSTM Triton kernel setting in the
installed native-only configuration. Neither maps DeepSeek-V4.1-Flash.
The lock lacks the DeepSeek-VL-V2 entry for DeepSeek-OCR and Unlimited-SVG.
The source build recognizes that family but rejects the `vision` child.
No config was rewritten and no remote model code ran.

## Mutation measurements after P65

Run the comparator on the original 27 reports and the successful subset
of the 20 additional candidates. Keep the separately calibrated speech
and T5 variants out of this comparison. The original reports include
the earlier auxiliary tasks. This denominator differs from the inventory
of generative candidates above.

```sh
HF_HUB_OFFLINE=1 python tests/evidence_mutations.py "$ORIGINAL/reports" "$OUT/reports" > "$OUT/mutations.json"
```

The two builds returned identical results for 42 documents covering
44 components and 33 families. The output groups each result by family,
field and change. The five unavailable candidates are named separately.
The unchanged inputs gave zero false alarms on 298 comparable field
observations. Adding one to each value independently produced 298
mismatches. Removing each observation produced 298 unknowns. None of
the 98 positions without a declaration supplied a positive comparison.

| Field | Unchanged matches | No declaration | Swap mismatches | Same-size mismatches |
| --- | ---: | ---: | ---: | ---: |
| Hidden width | 44 | 0 | — | — |
| Intermediate width | 39 | 5 | — | — |
| Depth | 44 | 0 | — | — |
| Query heads | 42 | 2 | 16 | 42 |
| KV heads | 23 | 21 | 16 | — |
| Head width | 42 | 2 | — | 42 |
| Expert count | 10 | 34 | — | — |
| Top-K | 10 | 34 | — | — |
| Vocabulary | 44 | 0 | — | — |

Both affected fields were detected in each of 16 swaps of distinct
query and KV counts and 42 substitutions doubling the query count
while halving head width. Equal or missing counterparts excluded 33
otherwise comparable field positions from swaps. The gate rejects
lost coverage, unexpected statuses and changes to unrelated rows.
These are controlled comparisons against fixed declarations. They do
not measure detection on arbitrary models or verify numerical execution.

## P67 reader comparison

Use the [original replay](#model-evidence-v1-conformance) and the
[additional inputs](#generative-cohort-first-expansion) in both
environments. Keep the output directories separate. For each build
run the readers against the same pair of directories.

```sh
python -I -S tests/evidence_readers.py "$BIN" \
  "$CARGO_TARGET_DIR/debug/examples/read_evidence" "$ORIGINAL/reports" "$OUT/reports"
```

The optional last argument selects the additional captured decode
profiles. The command checks every available profile against the native
reader and rejects an empty directory, weak identity and a mismatched
report filename. Use the batch record to account for unavailable inputs.
Run the drift comparison separately on the two sets of additions.

```sh
python tests/evidence_drift.py "$LOCKED/reports" "$SOURCE/reports" \
  --transformers-commit 810061e9e7a4f93ba6278e33b05e996a84d1a4e8
```

Each of the 15 additional reports per build was byte-identical across
two independent runs of that build. The Python and Rust decode profiles
agreed for all 15. Comparing builds, only the recorded Transformers
version differed. The 30 new traces per build retain partial compute
coverage and no checkpoint evidence. The five unavailable snapshots
remain in the [batch results](#generative-cohort-first-expansion).

The following table reports the original cohort's ten measurement
differences as source minus lock. Both activation columns use bytes.
The buffer change counts the same GPT-Neo nonpersistent buffer in two
units. All other models in this comparison retained their measurements.

| Model | Traced activation | Expanded activation | Nonpersistent buffers |
| --- | ---: | ---: | --- |
| BART Base text encoder | +64 | +64 | unchanged |
| BLOOM 560M | −122,304 | −3,042,752 | unchanged |
| GPT-Neo 125M | −166,898 | −1,007,258 | −50,331,648 bytes and elements |
| Qwen4 35B A3B | +393,328 | +2,753,632 | unchanged |

The UMT5 effective-config digest is specific to the framework build.
Compare it with the preceding replay of the same build. The captured
snapshots, archived declarations and synthetic controls remain separate.

### P67 quality checks

All 32 original reports and all conformance counters in each environment
matched P62 exactly. The repeated mutation summaries also matched P66.
Both readers still agree on the checked-in v1.0.0 input and the selected
v1.1.0 decode profiles. Invalid versions and malformed reports were
rejected. Including the 15 additional reports, native validation covered
47 reports per environment. There were no new missing fields.

Both builds passed 595 Python tests with 19 reviewed warnings and
84 Rust tests with CLI features. Pyright passed on the 22 files in
the [focused check](../README.md). The optional LeRobot loader is
outside that set. A separate comparison of the loader before and after
the X-VLA fix found the same 60 Pyright diagnostics in each build.
Ruff lint passed. Ruff formatting still flags the same 19 files as P56.
The lock passed the no-default-feature tests, two reader tests,
three Clippy configurations, Rust formatting and the wasm32 check.

The seven separately cached identity checks reproduced their P62 bytes.
The [header controls](#checkpoint-and-configuration-pairing-after-p60)
still have no qualifying real checkpoint paired with a captured revision.
This replay does not certify weights, complete arithmetic, or a release.

## P68 failure attribution

Rerun the [20-pin command](#generative-cohort-first-expansion) in each
environment. Inspect `rows[].stage` alongside `status`. The runner verifies
the snapshot digest and declarations before loading the registered config
with `AutoConfig.from_pretrained` on that directory, offline with remote
code disabled. A separate test forces a trace failure after successful
official loading. The error excerpt retains the second line of field errors.

| Input | 5.26.0 | 5.28.0.dev0 |
| --- | --- | --- |
| xLSTM-7b | official_config | official_config |
| DeepSeek-OCR and Unlimited-SVG | mapping | official_config |
| DeepSeek-V4.1-Flash | mapping | mapping |
| Llama-3.1-8B-Instruct | access | access |

The first rejection names `chunkwise_kernel` and the requested Triton
backend. The source build rejects the legacy `vision` child of both
VL configs. A missing family mapping is scoped to installed Transformers.
The gated pin was skipped by policy without an access attempt. These
observations do not establish traceability once the blockers are removed.

## P69 real config and header

The first native pair uses [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987).
The freshly retrieved 681-byte config matched the existing pin in
`test_upstream.SOURCES`. Two HTTP 206 reads of `model.safetensors` at
that commit covered bytes 0–7 and 8–32,287. The latter is the unmodified
[JSON header](../tests/fixtures/headers/qwen2.5-0.5b.json), SHA-256
`bd808652be103f0e4e29786b9aa8829e0f38607880486926c7246ee2de577a76`.
No weight payload is needed. The former Hub file helper requested bytes
0–100,000. A transport test now fails on that request, ignored or shifted
ranges, excessive lengths and short or oversized bodies.

Run from the repository root with each environment's native binary.

```sh
HF_HUB_OFFLINE=1 python tests/evidence_conformance.py "$BIN" "$OUT/archive" --paired-header
```

A separate optional capture uses public metadata. It requires network access
and fails if the resolved commit or config bytes change.

```sh
HF_HUB_OFFLINE=0 python tests/evidence_conformance.py "$BIN" "$OUT/captured" --live-paired-header
```

Both builds passed both runs. The offline pair retained archived identity.
The Hub runs captured the pinned commit. Both modes passed native validation,
complete coverage and an independent comparison to all 24 official meta layers.
The input embedding and output head shared one parameter. All 290 BF16 tensors
matched names, shapes and storage for 494,032,768 unique parameters and
988,065,536 bytes. The normalized digest was
`eff90418450d021e70944a32af44dd37d273a84199a1488cf082477128c7343d`.
Changing the header revision, omitting the inventory or transposing the
reference K projection in layer 23 prevented verification. This adds one
matched checkpoint to the existing cohort and no new configuration.

The live runs agreed across builds apart from framework version. The
offline and online traces differed in activation bytes on both builds.
Expanded prefill measured 23,665,689 offline and 22,191,129 online.
Decode measured 5,484,129 and 2,903,649. Replaying the captured config
from the offline Hub cache also yielded 5,484,129 decode bytes. Keep
these partial compute observations separate. [P74](#p74-attention-and-cache-scaling)
reproduces the difference by changing the grouped attention path. The header
checks do not establish numerical values or complete arithmetic.

## P70 DeepSeek routing

Run `python -m pytest -q tests/test_config.py -k deepseek` and the
[P68 batch](#p68-failure-attribution) on both builds. Before the change
11 tests failed per build. A V2 control with four layers, one dense layer
and an unrelated `decoder_sparse_step=2` expanded to 788,928 parameters.
The official decoder uses only `first_k_dense_replace` for this decision.
Both folding modes now agree with the full model at 838,592. The reference
counts 98,304 dense, 147,456 shared and 294,912 routed elements. Keeping
one or three of four expert slices per routed layer gives 617,408 or
764,864 active elements including the embedding. The V3 controls use
Top-K one and two. These are logical selections, independent of checkpoint
storage or a batch's union of selected experts.

The V2 CPU router can select groups of one by maximum. With eight experts,
eight groups and two selected groups, asking for three slots produces only
two nonzero scores. Reject that capacity error before tracing. Greedy V2
does not use the groups, while V3 needs two scores per group. Both builds
passed all 28 DeepSeek configuration tests. The 20 replay statuses were
unchanged and the 15 successful reports matched P68 byte for byte.

### P70 recurrent state and active counts

Run `python -m pytest -q tests/test_upstream.py -k 'decode_inputs_match_upstream_cache_growth or invalid_mamba2'`.
Both builds previously omitted Mamba2 recurrent inputs and accepted zero
kernel or state sizes and a head count indivisible by the group count.
The eight checks now pass. They compare official cache shapes, dtypes,
unique and active parameters, and folded and unfolded storage. The uneven
Qwen3.5 schedule has three linear layers and one KV layer, 8,448 fixed
bytes and 64 KV elements per token.

For a three-layer Mamba2 with hidden size 64, four 32-wide heads, two
groups, state size 16, chunk size 16 and vocabulary 256, all 123,108
parameters are active under the inclusive convention. At prefix seven,
the official reference keeps a [1, 192, 4] convolution and [1, 4, 32, 16]
FP32 recurrence per layer. BF16 convolutions give 29,184 fixed bytes
instead of 4,608. FP32 gives 33,792 instead of 9,216. Both native readers
accepted both corrected graphs and rejected transposing the final two axes
of `present_recurrent_0`. These checks cover the reference PyTorch scan.

## P71 multimodal parents

Use the [public source pins](../tests/test_upstream.py) and run
`python -m pytest -q tests/test_verify.py tests/test_semantics.py`.
The native replay also exercises the audio-only case. The counts below
refer to official full-depth meta parents and independent tower reports.

| Scope | Text | Vision | Audio | Additional head | Unique |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-VL 72B | 71,460,495,360 | 704,573,696 | — | 1,245,708,288 | 73,410,777,344 |
| Qwen2.5-Omni 7B Thinker | 7,070,619,136 | 676,550,144 | 639,647,232 | 544,997,376 | 8,931,813,888 |

The Thinker excludes Talker and Token2Wav. The 44,574,464-element vision
merger and the 4,591,104-element audio projection are already in the
towers. Moving the latter count between towers fails even with an unchanged
sum. A synthetic child-only tie flag left the head independent. Tying it at
the parent as well reduced the reference by 544,997,376. Pairwise sharing
between only two of three towers also counts once.

Both builds matched the full inventories, buffer counts and final projection
widths of 8,192 and 3,584. An audio-only report left the full inventory
unknown. Reversing the final audio shape failed verification and removing
the output failed the strict width check. These controls complement the
joint graph tests that reject exchanging [50, 3584] audio and image features.
The projection check alone establishes width. Wiring and execution require
separate evidence.

## P72 semantic mutations

Repeat the [P66 command](#mutation-measurements-after-p65) on the same
42 documents, 44 components and 33 families. Keep the original nine fields
in `counts`. Eight added fields have independent minimums in `semantic_counts`.
The family and field breakdown includes both sets.

| Added field | Comparable | No declaration |
| --- | ---: | ---: |
| Maximum positions | 40 | 4 |
| Activation | 38 | 6 |
| Normalization epsilon | 38 | 6 |
| Rotary base | 23 | 21 |
| Routed intermediate width | 7 | 37 |
| Shared intermediate width | 4 | 40 |
| Shared expert count | 3 | 41 |
| Layer schedule | 3 | 41 |

Both builds produced the same summaries. All 156 additional controls matched
before mutation. All 156 individual changes produced mismatches and all 156
losses produced unknowns. A second rotary base in the same component produced
23 conflicts. Swapping different layer types without changing their frequencies
was detected on GPT-Neo, Qwen4 MoE and LFM2 MoE. The original 298 comparisons
and both original paired mutation counts remained unchanged. Across these
17 fields the test observed zero false alarms in 454 comparable observations
and zero missed single-field changes. There were 294 undeclared positions.
This is a controlled comparator experiment and provides no accuracy estimate
for unrelated models or unconstrained declarations.

## P73 generative cohort

The [second manifest](../tests/fixtures/generative-expansion.json) adds 56
causal language models in 28 families. Together with the [first expansion](#generative-cohort-first-expansion)
this reaches 100 non-gated generative candidates across 53 model types
(25 original + 19 + 56). The original tasks have different verification
scopes. The two new batches alone produced 65 strict passes from 75
non-gated inputs. The gated repository remains a separate skip.

Screening used public Hub metadata and config.json only, without credentials.
The first 56 eligible distinct digests were locked before tracing. The
64 inspected repositories included a duplicate Mistral-7B-v0.3 configuration
and seven later entries beyond the cutoff. The new test guards against
duplicate repositories and digests across all three sets. To replay, point
HF_HUB_CACHE at an offline cache with the pinned snapshots and matching
refs/main. Use a new output directory per build.

```sh
HF_HUB_OFFLINE=1 python tests/generative_cohort.py "$BIN" "$OUT/reports" --expansion > "$OUT/result.json"
```

Both builds returned 1. Every candidate had a matching revision and raw
digest available. Passing reports required the declared task class, captured
identity, strict eight-token prefill and single-token decode after 13 tokens,
plus native validation. No code or weights from the model repositories ran.

| Causal LM family | Passed per family | Failed per family | Unsupported per family |
| --- | ---: | ---: | ---: |
| llama, qwen2 | 6 | 0 | 0 |
| qwen3 | 5 | 0 | 0 |
| mamba | 4 | 0 | 0 |
| lfm2, phi3 | 3 | 0 | 0 |
| granite, mistral, olmo2, qwen3_moe | 2 | 0 | 0 |
| bamba, deepseek_v2, deepseek_v32, falcon, falcon_mamba, granitemoe, mixtral, nemotron_h, olmo, olmo3, olmoe, phi, qwen2_moe, smollm3 | 1 | 0 | 0 |
| starcoder2 | 1 | 2 | 0 |
| granitemoehybrid | 0 | 2 | 0 |
| phimoe | 0 | 1 | 0 |
| openelm | 0 | 0 | 1 |
| **All 56** | **50** | **5** | **1** |

Granite 4.0 H Tiny failed the layer schedule check and Micro encountered
a zero local-expert count. StarCoder2 3B failed the rotary base comparison
and 7B the activation comparison. Phi-3.5 MoE declared PhiMoEForCausalLM,
which did not resolve to the exact built-in class. OpenELM had no built-in
configuration mapping. Keep these as distinct unresolved cases.

The Python and Rust readers agreed on all 50 decode profiles. Comparing
the builds with evidence_drift.py found eight measurement differences,
all traced and expanded activation bytes in both modes for DeepSeek-V3.2
and NVIDIA-Nemotron-Nano-9B-v2. No unexpected changes, lost or gained
reports were observed. Operator coverage remains a separate question.

## P74 attention and cache scaling

P69 observed two activation totals for the same weights and inputs.
Compare the official SDPA grouped and repeated-key paths offline. For
a three-layer synthetic Qwen3 use independent dense products for the
projections, MLP, vocabulary head and attention. Check prefill at 3 and
8 tokens and decode after 2 and 13 against the official CPU cache.
Keep softmax, comparisons, exponentials and explicit operators separate.
Change one attention product and remove its measurement to check both
outcomes. The Python comparator currently accepts identical negative
totals that cannot be represented by the native evidence format. Reject
out-of-range counters before comparison.

Run `python -m pytest -q tests/test_operator_work.py tests/test_verify.py`.
Each build passed 156 tests. For batch B, new tokens T and total visible
length S, the matrix count in MACs is
`B*T*(3*(64*192+3*64*128)+64*128) + 2*B*3*4*T*S*16`.
Only this subtotal uses two FLOPs per MAC. The Boolean mask adds no
floating bias. Each attention row contributes S scales, S subtractions,
S−1 additions and S divisions. Exponentials and comparisons are separate.

| Mode | B | T | S | MACs | Attention scalar FLOPs | Cache bytes after the CPU step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 2 | 3 | 3 | 719,616 | 792 | 4,608 |
| Prefill | 1 | 8 | 8 | 974,848 | 2,976 | 6,144 |
| Decode | 2 | 1 | 3 | 239,872 | 264 | 4,608 |
| Decode | 1 | 1 | 14 | 124,160 | 660 | 10,752 |

Folded and full-depth results agreed. The six FP32 tensors in the
official cache use 768 bytes per token per sequence. The traced prefill
does not expose a cache. Decode reports growth per sequence and zero
fixed state. A changed SDPA measurement failed, a missing one remained
unknown, and neither negative nor oversized FLOP counters can match.
Explicit arithmetic outside SDPA is compared independently. Other
operations remain outside these totals and compute coverage stays partial.

On a CPU-only path with masked attention, run the [P69 offline command](#p69-real-config-and-header)
with `TRANSFORMERS_SDPA_FORCE_GQA=0` and again with it set to 1 in fresh
directories. In both builds the default repeated the two KV heads to 14
and the forced path kept two. This reproduced both P69 byte pairs offline
exactly. The 24-layer Qwen2.5 matrix FLOPs remained 7,908,884,480 and
989,126,656, and decode cache growth stayed 12,288 bytes per token.
These activation sums depend on intermediate tensors in the exported
path. They do not measure peak memory. Backend defaults can already
select grouped attention even with the override unset.

## P75 pinned generation components

The real X-VLA trace retained a policy name but lacked the resolved class.
Verify the instantiated type, including the inner PI0-FAST model when its
policy wrapper is bypassed. Use fixed offline snapshots with independent
full-depth meta modules for FLUX, Wan, Stable Audio and X-VLA. Compare the
folded trace's inputs, conditioning path, output and total parameters.
Load only the listed index and config files. Each missing snapshot must
fail its own case without hiding the other three.

Run `HF_HUB_OFFLINE=1 python -m pytest -q tests/generation_components.py`
explicitly with the [pinned configs](../tests/generation_components.py)
cached. FLUX reuses the existing index and transformer digests. This
suite adds no causal LM candidates. A separate empty cache with a changed
X-VLA file produced three missing-file failures and a digest failure.

| Pinned scope | Trace input | Conditioning | Output | Unique parameters |
| --- | --- | --- | --- | ---: |
| FLUX.1-schnell transformer | 64 × 32 pixels, packed latent [1, 8, 64] | 8 × 4096 and pooled 768 | [1, 8, 64] | 11,891,178,560 |
| Wan2.1 T2V 1.3B transformer | 5 frames at 64 × 64 | 8 × 4096 | [1, 16, 2, 8, 8] | 1,418,996,800 |
| Stable Audio Open 1.0 transformer | 32 latent positions | 8 × 768 and global 1536 | [1, 64, 32] | 1,056,939,136 |
| X-VLA Base policy | 3 valid views at 224 × 224 | 8 text tokens, proprioception padded to 20 | [1, 30, 20] | 879,482,456 |

Both builds passed the four explicit cases. All references used full
meta parameters. Diffusers 0.43.0 ran each denoiser directly. LeRobot 0.7.0
ran the vision, language and action modules separately with every position
valid because its all-valid mask shortcut reads a tensor value. Both
context shapes were checked at the action join. This tests one action
prediction, excluding sampling and deployment. The earlier miniature
CPU policy still covers the public generation method. No row establishes
a complete pipeline or numerical equivalence.

## P76 diagnostics

Both interpreters report 60 diagnostics in lerobot_loader.py. The vision
encoder lookup can return a tensor or an encoder with no sliceable layers.
Require a registered module with a ModuleList and test malformed and
fallback layouts. Narrow optional owners before slicing. Type the actual
policy wrappers without importing optional packages on the default path.
Format the 19 files reported by Ruff and check for unintended syntax
changes. Re-run the warning guard without relaxing its accepted origins
or categories.

The [24-file check](../README.md#offline-configuration-and-counting-gate)
now includes the loader and the pinned component replay. Pyright 1.1.414
reported no errors or warnings on either build. Both rejected the previous
tensor-as-encoder behavior. Ruff 0.17.6 lint and formatting passed on all
49 Python files. Formatting alone preserved the parsed syntax tree of
each changed file. Compared with P75 only the loader and its regression
test changed syntax.

With LeRobot and Diffusers omitted from isolated Python import paths,
both builds traced Qwen2.5 with 494,032,768 parameters and each missing
extra produced its own installation hint. With both extras installed,
23 targeted tests passed per environment, including the four explicit
component cases, the eight [reviewed warning origins](#export-warning-review)
and the injected-warning checks. The same 18 tensor-assignment warnings
and one legacy weight-normalization warning remain in upstream export
and model code. The warning checks and filters were unchanged.

## P77 integrated verification

Engine `92d2d3b` was tested on Python 3.12.9 and PyTorch 2.15.0 with
Transformers 5.26.0 and the local 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. This was an offline run.
The raw Qwen2.5 header came from [P69](#p69-real-config-and-header).

### Coverage and limits

| Scope per environment | Result |
| --- | --- |
| Original suite | 32 reports, 41 traces, including 25 generative candidates and seven other tasks |
| First expansion | 15 strict passes from 19 non-gated candidates, one separate gated skip |
| Second expansion | 50 strict passes from 56 non-gated candidates |
| Seven cached revisions | All seven captured identities, overlapping the original suite |
| Matched native checkpoint | One Qwen2.5 inventory, 290 tensors, both modes, archived identity for this run |
| Real generation components | Four independent scopes in [P75](#p75-pinned-generation-components) |

There are 100 non-gated generative inputs across 53 families, including
UMT5 through an explicit official config class. Its raw archive lacks
`model_type`. Only the two expansions share the strict captured-identity
and two-mode acceptance criteria. They passed 65/75 (86.7%). Reporting a
single pass rate for all 100 would mix different tasks and identities.
The original suite and additions contain 97 reports with 171 traces.
Every trace retains partial compute coverage. The separate header and
component runs do not increase these denominators.

Both batches exited 1 on both builds. The lock recorded six failures,
four unsupported and one skip across the two batches. The checkout
recorded eight failures, two unsupported and one skip. All 65 successes
and all ten non-gated omissions were the same by repository. Each build
reproduced its prior successful expansion reports byte for byte.

### Independent field checks

For the current regression command see [P82](#p82-expansion-mutation-gate).
The code below reproduces the historical P77 measurements at that revision.

Repeat [P72](#p72-semantic-mutations) and run the following from the
project root using the same `OUT` and `HF_HUB_CACHE` as the
[56-pin replay](#p73-generative-cohort). This additional run counts only
the second expansion. Run each batch before scoring to retain failed
inputs and exclude reports from previous runs.

```sh
HF_HUB_OFFLINE=1 python - "$OUT/reports" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, "tests")
from evidence_mutations import bind_source, load_pins, measure
from huggingface_hub.constants import HF_HUB_CACHE

counts = Counter()
for pin in load_pins(expansion=True):
  name = pin["repo"].replace("/", "--")
  path = Path(sys.argv[1]) / (name + ".json")
  if not path.exists():
    counts["unavailable"] += 1
    continue
  doc = json.loads(path.read_bytes())
  root = Path(HF_HUB_CACHE) / ("models--" + name) / "snapshots" / pin["revision"]
  lock = dict(model_id=pin["repo"], revision=pin["revision"], raw_sha256=pin["sha256"])
  cfg, identity = bind_source((root / "config.json").read_bytes(), doc, lock)
  assert identity == "captured" and len(doc["components"]) == 1
  for trials in measure(cfg, doc, 0).values():
    counts.update(f"{case}.{status}" for case, status in trials.items())
print(counts)
PY
```

| Controlled observations | P72 | P73 additions | Combined |
| --- | ---: | ---: | ---: |
| Documents / components | 42 / 44 | 50 / 50 | 92 / 94 |
| Comparable fields | 454 | 534 | 988 |
| Undeclared positions | 294 | 316 | 610 |
| Unchanged matches | 454 | 534 | 988 |
| Single changes detected | 454 | 534 | 988 |
| Missing observations returned unknown | 454 | 534 | 988 |
| Rotary conflicts detected | 23 | 42 | 65 |
| Reordered schedules detected | 3 | 2 | 5 |
| Swapped query and KV fields detected | 32 | 70 | 102 |
| Preserved-width substitutions detected, by field | 84 | 90 | 174 |

Both builds returned identical counts. No false alarm or missed individual
change was observed among the 988 comparable fields. The 17 fields apply
to 94 components, with 610 undeclared positions kept separate. This test
covers the 27 original base reports and the successful additions. The
three T5 variants and two speech reports have their own controls.
These measurements test the comparator on selected declarations. They
cannot estimate correctness across arbitrary models, numerical outputs
or unverified inputs.

### Remaining blockers

The four non-gated omissions in [P68](#p68-failure-attribution) still
stop at upstream configuration or mapping. The six [P73](#p73-generative-cohort)
cases reproduced as follows on both builds.

* Granite 4.0 H Tiny declares `mamba` where the effective schedule records
  `linear_attention`. Micro has both expert counts zero. The official
  implementation can skip MoE, while the tracer rejects zero local experts.
* For StarCoder2 3B the raw and GraphIR rotary base was `999999.4420358813`.
  After native evidence export it was `999999.4420358812`. Preserve exact
  comparison while investigating the numeric round trip. For 7B the
  effective `hidden_act=gelu_pytorch_tanh` and the extra
  `activation_function=gelu` produced a declaration conflict.
* Phi-3.5 MoE declares `PhiMoEForCausalLM` while the built-in class is
  `PhimoeForCausalLM`. OpenELM has no built-in mapping in these builds.

No fallback to remote code, edited config or class substitution was used.

### Regression and reader checks

Use the [offline gate](../README.md#offline-configuration-and-counting-gate)
and the [P67 reader commands](#p67-reader-comparison). Run the reader
against each expansion or a fresh directory containing all 65 captured
reports with their original filenames. Keep the original 32-report
directory separate. Compare each expansion and each original subdirectory
independently across builds. Compare the UMT5 effective digest within the
same build. The raw cross-build comparison of the UMT5 effective
report returned 1 solely for `/identity/config_sha256`, as expected from
the embedded framework version. Every other group returned 0.

Both builds passed 630 Python tests with the 19 reviewed warnings,
four explicit component cases, 84 Rust tests with the CLI feature,
46 without default features and two standalone Rust reader tests.
Rust formatting, three Clippy configurations and the wasm32 check
passed. The [P76 diagnostics](#p76-diagnostics) remain clean.

All 32 original reports and conformance counters matched P71 byte for byte
within each build. Python and Rust agreed on the 65 added decode profiles
and on the legacy and malformed controls. The original [ten measurement
differences](#p67-reader-comparison) remain. The first expansion has none.
The second adds the following eight activation changes in bytes, measured
as checkout minus lock.

| Model | Mode | Traced | Expanded |
| --- | --- | ---: | ---: |
| DeepSeek-V3.2 | Decode | −18,084 | −551,562 |
| DeepSeek-V3.2 | Prefill | −143,968 | −4,391,024 |
| Nemotron Nano 9B v2 | Decode | −71,680 | −1,021,440 |
| Nemotron Nano 9B v2 | Prefill | −71,680 | −1,021,440 |

No fields, components or modes were lost. Seven separately captured
revisions reproduced the two Qwen4 activation changes already counted
above. The archived header replay matched P69 within each build and
showed no additional measurement difference across builds.

## P78 native numeric fidelity

Run `cargo test --offline --manifest-path rust/Cargo.toml --no-default-features --test evidence`
and the [second expansion](#p73-generative-cohort) with a rebuilt CLI. The
StarCoder2 3B input at `733247c55e3f73af49ce8e9c7949bf14af205928` combines
prefill length 8 and decode after 13. The test reproduced a JSON read of
`999999.4420358812` for `999999.4420358813` before enabling serde_json's
`float_roundtrip`. Both builds now preserve the exact binary64 value. Two
modes one representable step apart produce a conflict. This does not
establish arbitrary decimal precision. Each build passed 26 native
evidence tests and strict replay. The Python and native readers agreed
on the new decode profile alongside the original 32 reports.

## P79 Granite schedule

Run `python -m pytest -q tests/test_verify.py -k granite_schedule` and
the [second expansion](#p73-generative-cohort). The official Granite
decoder chooses a Mamba layer for `linear_attention` and self-attention
for `full_attention`. The comparison retains the original `mamba` and
`attention` names. Both builds reproduced 40 ordered blocks on Granite
4.0 H Tiny with full attention at zero-based indices 5, 15, 25 and 35.
Both passed strict replay and agreed across readers. A four-block meta
control detected a swap at indices 0 and 1, returned unknown for a
missing type and did not extend the alias rule to Qwen3.

## P80 Granite routing and inventory

Use `python -m pytest -q tests/test_config.py tests/test_verify.py -k granite`
and the [56-pin replay](#p73-generative-cohort). For each Granite pin we
also loaded the snapshot with local `AutoConfig` and built the complete
`AutoModelForCausalLM.from_config` on the meta device. Both builds agreed
with the two-mode reports, including shared input and output weights,
the positions of all 40 blocks and the following parameter counts.

| Granite 4.0 H | Unique | Per token including embedding | Per token excluding embedding | Shared MLP |
| --- | ---: | ---: | ---: | ---: |
| Micro | 3,191,396,096 | 3,191,396,096 | 2,985,875,200 | 2,013,265,920 |
| Tiny | 6,939,037,248 | 1,465,470,528 | 1,311,329,856 | 188,743,680 |

Sum `named_parameters()` once and subtract the elements outside the
first six rows of each of Tiny's 80 packed expert tensors along the
64-expert axis. This measures logical top-k capacity per token. It
does not predict expert choices or bytes loaded. Micro has no routed
bank. The shared MLP remains in the `moe_shared` bucket on both variants.
With the explicit integer pair (0, 0), Micro's only feed-forward width
comes from `shared_intermediate_size`. The two positive-only expert
dimensions stay null. The verifier records the two raw zeros as
inapplicable only with evidence of zero routed and router parameters.
Missing inventory remains unknown. Positive router counts fail. A small
meta control used unequal widths, both modes, tied weights and a
three-block schedule to keep this distinction observable.

## P81 StarCoder2 activation and normalization

Run `python -m pytest -q tests/test_verify.py -k starcoder2` and the
[56-pin replay](#p73-generative-cohort). In both builds the official
`Starcoder2MLP` selects `ACT2FN[config.hidden_act]`. The layer and final
normalizations use `norm_epsilon`. With a controlled extra
`layer_norm_epsilon=0.001` the old metadata reported 0.001 even though
the model used 0.00002. Tests now cover explicit values, framework
defaults, invalid epsilon, missing observations and substitutions.

All three StarCoder2 snapshots passed both modes and both readers.
For 7B the verifier keeps `activation_function=gelu` in
`unused_declarations` and compares the observed activation against
`hidden_act=gelu_pytorch_tanh`. The same extra field still triggers a
conflict in the Qwen3 control. Absent native keys have no raw expectation.
The 3B and 15B reports now contain 0.00001 with both `norm_epsilon`
sources. The 15B value and its provenance are the only changes relative
to its previous successful report.

## P82 expansion mutation gate

Use fresh output directories from [the first batch](#generative-cohort-first-expansion)
and [the second batch](#p73-generative-cohort). Run the first command with
the original cache and set `SECOND_CACHE` to the directory containing
the 56 pinned snapshots for the second command.

```sh
HF_HUB_OFFLINE=1 python tests/evidence_mutations.py "$ORIGINAL/reports" "$FIRST/reports"
HF_HUB_OFFLINE=1 HF_HUB_CACHE="$SECOND_CACHE" python tests/evidence_mutations.py --expansion "$SECOND/reports"
```

The second command checks one text component per captured report. It
binds repository, revision, original bytes and normalized config before
scoring. Only Phi-3.5 MoE and OpenELM may currently be missing from this
group. Unavailable samples stay in the JSON output. Each aggregate minimum
has a failing control one observation below it. The mutation gate and
the all-candidates replay have separate exit codes.

Both builds scored 377 dimensional and 206 semantic fields, detected
78 swapped fields, 98 same-width substitutions, 46 contradictory bases
and four reorderings. Micro's two disabled routing fields stayed
inapplicable. The first score was byte-identical to P77. The second
command exited 0 on the 54 updated reports and 1 on P77's 50 reports,
which also lacked the newly checked StarCoder2 15B normalization value.

## P83 integrated verification

At `b1edf37`, replayed offline with Python 3.12.9, PyTorch 2.15.0,
Transformers 5.26.0 and the clean local 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Use the [offline gate](../README.md#offline-configuration-and-counting-gate),
[P77 reader and drift steps](#regression-and-reader-checks) with all 69
new profiles, and [both scoring commands](#p82-expansion-mutation-gate).

| Verified scope in each build | P77 | P83 |
| --- | ---: | ---: |
| First batch, strict two-mode | 15/19 | 15/19 |
| Second batch, strict two-mode | 50/56 | 54/56 |
| Combined with captured identity | 65/75 | 69/75 |
| Reports including the original 32 | 97 | 101 |
| Traces with partial compute | 171/171 | 179/179 |
| Scored documents / components | 92 / 94 | 96 / 98 |
| Comparable fields | 988 | 1,037 |

The four new successes were Granite 4.0 H Tiny and Micro and StarCoder2
3B and 7B. Both prefill length 8 and decode after 13 were required.
The 92% rate applies only to the 75 additional non-gated candidates.
The original 25 generative cases have different scopes. The original
suite also contains seven other tasks. The public candidate count stays
at 100 across 53 families. One gated Llama pin is separate. The
[archived header](#p69-real-config-and-header), seven cached snapshots
and [four component checks](#p75-pinned-generation-components) add no
new candidates. These runs cover metadata and observed paths. They
cannot establish end-to-end numerical equivalence or full arithmetic.

### Six remaining public inputs

Both batch commands still exit 1 on both builds. xLSTM-7b fails the
official kernel setting check. Unlimited-SVG and DeepSeek-OCR lack
mappings in the lock and fail the official vision subconfig check on
the checkout. DeepSeek-V4.1-Flash and OpenELM-270M lack mappings on
both. Phi-3.5 MoE declares `PhiMoEForCausalLM` where the built-in class
is `PhimoeForCausalLM`. No substitution or remote code was used.

### Coverage checks

Both mutation gates exited 0. All 1,037 unchanged observations matched,
all 1,037 individual changes failed comparison, and all 1,037 missing
observations returned unknown. The other 629 positions out of 1,666
were 627 undeclared and two inapplicable. The checks detected 69 rotary
conflicts, seven reorderings, 110 swapped fields and 182 equal-width
substitutions counted by affected field. These are controlled tests
on successful reports. They do not estimate accuracy on omitted inputs.

Each build passed 651 Python tests, four additional generation component
cases, 85 Rust tests with the CLI feature, 47 without default features and
two standalone reader tests. Both passed the 25-file Pyright check, Ruff
on 49 files, rustfmt, three Clippy configurations and the wasm32 check.
The 19 reviewed warnings matched P77 by test and affected attributes
after sorting the tensor names. No warning filters were added.

All 32 original reports and conformance counts matched P77 byte for
byte per build. Of the 65 previously passing additions, 64 were
byte-identical and only the 15B normalization value and provenance
changed as described in [P81](#p81-starcoder2-activation-and-normalization).
Python and Rust agreed on both the 65 prior and 69 current decode
profiles. The ten original and eight additional cross-build measurement
differences stayed unchanged. The UMT5 effective digest still differs
between framework versions. No further cross-build fields, components
or modes were gained or lost.

## P84 official expert schedules

Run `python -m pytest -q tests/test_config.py -k expert_schedule`. On P83,
setting `mlp_layer_types` to four copies of `dense` in
[Dots1](../tests/fixtures/configs/dots1.json) folded layers 0–3 into a
single dense block. The original official model still routed layers
1–3. In [LFM2 MoE](../tests/fixtures/configs/lfm2_moe.json) the same
override with five entries grouped dense layer 0 with routed layers 1 and 3.

For a separate controlled test, add an all-dense list of the original
depth to in-memory copies of the Dots1 and LFM2 MoE pins. Build each
reference with `AutoConfig.for_model(**raw)` and
`AutoModelForCausalLM.from_config` on meta. After the fix both builds
preserved the 61 of 62 routed layers in Dots1 and 22 of 24 in LFM2 MoE.
Prefill at 8 and decode after 13 matched all original routed indices and
the unique and active totals below. These edited inputs do not increase
the number of verified snapshots.

The controls use a mixed list and two competing prefix lengths. Dots1
selects by `first_k_dense_replace`, LFM2 by `num_dense_layers` and
DeepSeek V3.2 by its effective `mlp_layer_types`. OLMoE, Mixtral and
Granite MoE route every layer. Granite MoE Hybrid has the separate
[disabled branch](#p80-granite-routing-and-inventory). Compare every
expanded index and the sum of layer parameters to the original model.
Both builds agreed with folding on and off. For grouped Dots1 and V3.2
routers, each group must contain at least two experts and the chosen
groups must have capacity for top-k. Dense-only schedules skip that check.

## P85 expert projection coverage

Run `cargo test --manifest-path rust/Cargo.toml --features cli --test evidence expert_geometry`
in each build. Check the router and both bank projections on every sparse
representative. A bank of E experts with hidden size H and routed width W
requires shapes `[E,H]`, `[E,2W,H]` and `[E,H,W]`. Each sparse layer
contributes `3EHW` routed parameters. Shared width S contributes `3HS`
per layer plus H for a separate Qwen shared gate. The expanded sums must
equal explicit parameter buckets. Missing weights, opaque projections,
absent counts or disagreement between modes leave the optional fields out.

| Newly measured snapshot | Routed width | Shared width | Shared experts | Unique parameters | Active including embeddings |
| --- | ---: | ---: | ---: | ---: | ---: |
| LFM2-8B-A1B | 1,792 | 0 | 0 | 8,339,929,856 | 1,557,740,288 |
| dots.llm1.base | 1,408 | 2,816 | 2 | 142,774,373,888 | 14,016,581,120 |
| Qwen1.5-MoE-A2.7B | 1,408 | 5,632 | 1 | 14,315,784,192 | 2,689,173,504 |
| OLMoE-1B-7B-0924 | 1,024 | 0 | 0 | 6,919,161,856 | 1,282,017,280 |
| DeepSeek-V3.2 | 2,048 | 2,048 | 1 | 671,877,929,216 | 38,403,807,488 |
| Granite 3.0 1B A400M | 512 | 0 | 0 | 1,334,625,280 | 428,655,616 |
| Granite 4.0 H Tiny | 512 | 1,024 | 1 | 6,939,037,248 | 1,465,470,528 |

Qwen1.5 uses a single gated shared MLP and Granite Tiny uses a single
fused shared MLP. Dividing their shared widths by their routed widths
would incorrectly give four and two experts. Dots1 and DeepSeek V3.2
explicitly concatenate equal-width experts. All 18 routed pins in the
two expansions now have projection evidence, up from 11 in P83.

## P86 declaration checks

Repeat [both mutation commands](#p82-expansion-mutation-gate). The first
command now checks which repositories were unavailable as well as the
field totals. Both commands allow recovery of known failures. A previously
passing repository cannot disappear behind a gain elsewhere.

The [consumed keys](../docs/model-evidence-v1.md#independent-configuration-checks)
supply 13 additional comparisons across the 21 new measurements. The
remaining eight have no separate raw expectation. These include the
single shared MLP counts and the zero shared counts and widths for
models without shared experts. The full-model check covers them.
Using P83 reports returned 1 in both batches with four and nine missing
observations respectively. The updated reports passed 298 dimensional
and 160 semantic fields in the first group and 377 and 215 in the second.

## P87 full-depth inventories

Run the [first batch](#generative-cohort-first-expansion) and the
[second batch](#p73-generative-cohort) with their pinned offline caches.
After native validation and strict comparison, the `full_inventory`
stage constructs the official causal class on meta from the original
snapshot. It never uses the folded config. It sums distinct parameter
objects, checks input and output identity and visits the actual expert
banks. For each bank with E equally sized experts and router top-k K,
subtract the last E−K slices of each projection to count active elements.
To exclude embeddings subtract the input table once. This per-token
convention does not measure routing probabilities or batch utilization.
An unsupported bank layout or a failed comparison leaves the candidate
in the batch without writing a passing report.

In each build, 69 full models contained 28 tied embedding/head pairs
and 834 routed blocks across 18 models. Granite Micro's shared MLP has
no routed bank. Nemotron Nano's default expert dimensions alone did
not establish routing. A separate control on the 69 reports changed
each of the three parameter totals by one and flipped the sharing flag.
It also incremented each of the three expert dimensions for the 18
routed cases. Replacing those same values with null tested missing
evidence. All 330 changes and 330 losses failed the inventory check.
These controls overlap the field tests and are counted separately.
The seven P83 reports without routed width failed this new requirement.
The [offline tests](../tests/test_generative_cohort.py) also check a
two-layer analytical reference, an extra bank parameter and a failed
batch entry.

## P88 integrated verification

On 2026-12-23 the engine at `7901372` ran offline with Python 3.12.9,
PyTorch 2.15.0, locked Transformers 5.26.0 and the clean local
5.28.0.dev0 checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
Use the [offline gate](../README.md#offline-configuration-and-counting-gate),
[both replays](#p87-full-depth-inventories), [mutation checks](#p82-expansion-mutation-gate)
and [reader and drift checks](#regression-and-reader-checks). Use 69
captured additions for the reader comparison in both builds.

| Verified scope per build | P83 | P88 |
| --- | ---: | ---: |
| Public candidates across 53 families | 100 | 100 |
| Strict prefill and decode, first expansion | 15/19 | 15/19 |
| Strict prefill and decode, second expansion | 54/56 | 54/56 |
| Routed expansion models with measured expert widths | 11/18 | 18/18 |
| Comparable positions across 98 components | 1,037/1,666 | 1,050/1,666 |
| Undeclared positions | 627 | 614 |
| Inapplicable positions | 2 | 2 |

The strict passes now require a full inventory match on each capture.
The original 25 generative cases have different scopes and stay outside
the 75-candidate rate. Both batch commands still returned 1. The
[six unresolved cases](#six-remaining-public-inputs) kept their previous
failure stages within each build. The separate gated Llama was skipped.
The four [generation components](#p75-pinned-generation-components),
seven cached snapshots and [paired Qwen archive](#p69-real-config-and-header)
were verified separately. They add no new candidates.

Both scoring commands exited 0. Each of the 1,050 comparable positions
matched unchanged, rejected an individual substitution and returned
unknown when removed. The checks detected 69 contradictory rotary bases,
seven schedule reorderings, 110 swapped fields and 182 substitutions
preserving aggregate attention width. These are controlled comparisons
on the 96 reports with 98 components in the scoring set. They do not
measure accuracy on unseen models or verify runtime tensor values.

Of the 69 expansion reports, 62 were byte-identical to P83 per build.
Only the three optional architecture fields and their provenance changed
in the [other seven](#p85-expert-projection-coverage). The Python and
Rust readers agreed on the prior and current 69 decode profiles. The
eight cross-build activation differences within the expansions stayed
unchanged. No new public protocol version was needed.

All 32 original reports and the conformance counts were byte-identical
to P83 within each build. Across builds, the original ten measurement
differences and the UMT5 effective digest difference were unchanged.
The UMT5 effective comparison still exits 1 on that digest alone.
There were no lost or gained cross-build fields, components or modes.
All 179 traces across the 101 reports still have partial compute coverage.

Each environment passed 670 Python tests, the four additional generation
component checks, 87 Rust tests with the CLI feature, 47 without default
features and two standalone reader tests. The same 19 reviewed warnings
remained across eight tests after sorting tensor names. Ruff passed on
49 files and Pyright on 25. Rustfmt, all three Clippy configurations
and the wasm32 build check passed.

## P89 to P92 hybrid architecture checks

Run the focused tests on both builds, followed by the
[causal replays](#p87-full-depth-inventories) and
[scoring commands](#p82-expansion-mutation-gate).

```sh
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_config.py tests/test_verify.py tests/test_generative_cohort.py
```

### LFM2 feed-forward projections

The 350M and 1.2B snapshots declare a starting width in `block_ff_dim`.
P88 classified it as a default and reported it unchanged. The official
implementation first truncates two thirds of that width. It then applies
the multiplier, truncates and rounds up to the declared alignment.
The pinned multiplier is 1 and the alignment is 256. For 350M, the
first truncation gives 4,437 and alignment gives 4,608.

| LFM2 pin | Input width | Adjustment | Effective width | Full layers |
| --- | ---: | --- | ---: | ---: |
| 350M | 6,656 | enabled | 4,608 | 16 |
| 1.2B | 12,288 | enabled | 8,192 | 16 |
| 2.6B | 10,752 | disabled | 10,752 | 30 |

The graph now observes the adjusted width from the meta projections.
The verifier calculates it independently from the raw declarations.
The full inventory checks the two input projections and the reverse
output projection at each of the 62 layers. A transposed final projection
in a small control preserves the total parameter count and fails the
shape check. The 2.6B config declares both input names with the same
value. Its source now points to the consumed `block_ff_dim`.
The LFM2 MoE snapshot uses a different implementation and stayed unchanged.

### Nemotron-H block selection

NVIDIA-Nemotron-Nano-9B-v2 has 27 Mamba mixers, 25 dense MLPs and
four attention blocks. None creates a routed expert bank. Both routing
dimensions are now null. Independent verification requires zero routed
and router parameters to confirm that routing is inapplicable.
The MLP uses `mlp_hidden_act=relu2` while the Mamba mixer uses SiLU.
The observed normalization epsilon remained 0.00001 and its source
changed from `rms_norm_eps` to `layer_norm_epsilon`. In a separate
synthetic schedule, a routed block retained four experts and top-k two.

### Alternate hybrid layer declarations

| Snapshot | Raw key | Full layers | Observed structure |
| --- | --- | ---: | --- |
| Qwen3-Next-80B-A3B-Instruct | full_attention_interval | 48 | 36 gated delta, 12 full |
| Zamba-7B-v1 | layers_block_type | 76 | 63 Mamba, 13 hybrid |
| Bamba-9B | attn_layer_indices | 32 | 29 Mamba, 3 full |
| LFM2-350M | full_attn_idxs | 16 | 10 convolution, 6 full |
| LFM2-1.2B | full_attn_idxs | 16 | 10 convolution, 6 full |
| NVIDIA-Nemotron-Nano-9B-v2 | hybrid_override_pattern | 56 | 27 Mamba, 25 MLP, 4 full |

A separate audit identified each block from the actual layer class and
its children in the official full model. It compared that sequence with
the exported layers and the expected list from `compare_config`. The
six new comparisons covered 244 positions. LFM2-2.6B added 30 control
positions from explicit `layer_types`. Replacing each position in turn
with a different observed type identified the exact index in all 274
cases per build. Replacing it with null gave 274 unknowns. These controls
overlap the field checks and are counted separately.

### Inventory and scoring controls

The full inventory rejected the two stale LFM2 widths and the Nano
expert claim from P88. On all 69 full models, the earlier 330 inventory
controls plus the three LFM2 widths rejected 333 changes and 333 losses.
Inserting either router dimension independently into each of the 51
reports without expert banks failed all 102 checks. The same 18 routed
models contained 834 expert banks and 28 of the 69 models tied embeddings.

Scoring P88's second batch returned 1. Four fields disagreed and Nano's
MLP activation was missing. The updated first batch requires 298
dimensional and 162 semantic matches. The second requires 379 and 220.
The two router fields on each of Granite Micro and Nemotron Nano have
separate checks. Supplying a positive value causes a mismatch and
removing the router parameter count makes the result unknown.

## P93 integrated verification

The engine at `77f8168` ran offline on 2026-12-23 with the same versions
as [P88](#p88-integrated-verification). The locked Transformers build
was 5.26.0. The clean local checkout was 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.

| Per build | P88 | P93 |
| --- | ---: | ---: |
| Strict two-mode captures, first expansion | 15/19 | 15/19 |
| Strict two-mode captures, second expansion | 54/56 | 54/56 |
| Matched positions across 98 components | 1,050/1,666 | 1,059/1,666 |
| Positions without a comparable declaration | 614 | 603 |
| Inapplicable routing positions | 2 | 4 |
| Detected schedule reorderings | 7 | 13 |

The new comparisons consist of two FFN widths, one MLP activation and
six schedules. The 75 public expansion candidates still require captured
identity, prefill length 8, decode with 13 cached tokens and the full
inventory check. Both batch commands returned 1. The
[six unresolved inputs](#six-remaining-public-inputs) kept their previous
failure stages in each environment. The gated Llama remains excluded.
The original 25 generative cases have different scopes, bringing the
public total to 100 across 53 families.

Within each build, 65 of 69 expansion reports were byte-identical to
P88. Only the two adjusted LFM2 widths and the Nano activation and
routing values changed, along with their sources. The remaining
differences were the two source corrections for LFM2-2.6B and Nano
normalization. Parameter totals and trace measurements were unchanged.
The four [generation component checks](#p75-pinned-generation-components),
seven cached snapshots and [paired Qwen header](#p69-real-config-and-header)
remain separate checks.

Each build passed 712 Python tests, including 396 focused configuration,
comparison and replay tests. The 19 reviewed warnings matched P88 across
the same eight tests after sorting tensor names. The additional four
generation tests passed. Rust passed 87 CLI-feature tests, 47 without
default features and two standalone reader tests. Ruff checked and
verified formatting on 49 files. Pyright passed on 25. Rustfmt,
all three Clippy configurations and the wasm32 check passed.

Both scoring commands returned 0 and produced identical results across
builds. Among the 96 scored reports, each of the 1,059 matches became
a mismatch after one substitution and unknown after removal. Additional
controls detected 69 contradictory rotary bases, 110 swapped attention
fields and 182 changes preserving total attention width.

All 32 original reports and their conformance totals were byte-identical
to P88 within each build. The Python and Rust readers agreed on both
the prior and current sets of 69 captured decode profiles. Across builds
the original ten measurement differences and eight expansion differences
were unchanged. The UMT5 effective comparison still returned 1 on
`/identity/config_sha256` alone. No fields, components or modes were
gained or lost between builds.

All 179 traces across 101 reports still have partial compute coverage.
These offline controls verify metadata and selected execution paths.
They cannot establish numerical equivalence or accuracy on unseen inputs.

## P94 DeepSeek-V4.1-Flash configuration comparison

The [technical report, v1](https://arxiv.org/pdf/2609.19969v1) describes
the design in §§2.1–2.4 and gives release dimensions in §4.2.1.
The [pinned model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6)
contains two different inputs. The nested model config describes the
checkpoint. The flat inference config supplies arguments to
[`ModelArgs`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L45).
Its default layer counts describe a small example. Never fill a missing
release field with that example or infer a cache allocation from the
advertised context limit.

Compare the raw bytes against the reviewed revision and both SHA-256
digests before trusting the pair. Preserve individual claims on disagreement,
including differently named keys in the same component. An omitted field
has no claim. Explicit JSON null is meaningful for the vision aspect limit.
Treat model dtype, the linear kernel selection and routed expert storage
as separate declarations. This comparison covers the inputs to the same
release and cannot establish which kernels ran or certify a strict trace.

### T304 results

The offline [Python example](../README.md#compare-deepseek-v41-flash-configs-offline)
uses the model revision `314113f8a7dadb388215396ba5fbee2c610a04d6`.

| File | Bytes | Raw SHA-256 |
| --- | ---: | --- |
| `config.json` | 3,311 | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` |
| `inference/config.json` | 1,982 | `2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809` |
| `inference/model.py` (review only) | 61,669 | `e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d` |

Static inspection of the class annotations with `ast.parse` found 69
arguments. The flat file supplies 64. All 64 have distinct matching
checkpoint paths. The remaining five are `max_batch_size`, `max_seq_len`,
`temperature`, `gate_temp` and `norm_topk_prob`. The last also appears
in the checkpoint. Its default in the class agrees, but the flat file
omits it. The model declares BF16. `Transformer.__init__` selects FP8
as the default linear weight type and `MoE` selects FP4 for routed
experts. These declarations do not measure stored checkpoint bytes.

Run in each [P93 environment](#p93-integrated-verification).

```sh
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_deepseek_v41.py \
  tests/test_generative_cohort.py tests/test_config.py tests/test_verify.py
```

Both Transformers 5.26.0 and 5.28.0.dev0 at `810061e9` lacked the mapping.
Both passed 410 tests, the example, and Pyright for the new module and
tests. Ruff passed. For each file independently, all 64 single-field
changes produced a field conflict and all 64 deletions gave unknown.
The test suite exercises every flat key. The additional nested sweep
followed each reported JSON pointer in a fresh copy of the checkpoint
config. The byte checks rejected all edits, including whitespace.
The two released JSON fixtures include the upstream license. The source
was read as text only. No weights or author modules are required.

### T305 ordered attention schedule

Use [§§2.2–2.3 and 4.2.1](https://arxiv.org/pdf/2609.19969v1)
as an independent check on the order of the backbone blocks. The
[reference code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1168)
creates separate layer, draft and vision lists in `Transformer.__init__`.
Read `Attention`, `Indexer` and `SharedAttentionRuntime` in layer order.
Track the producer of main KV and index keys, the producer of Top-K
positions, and the decoder candidate mask separately. Only indexers
read or publish a candidate mask. A Reuse layer consumes positions.
The two window-only layers and three draft layers have no global sources.
A change in compression ratio requires fresh producers.

Require the 20 + 20 split, the three enabled draft blocks and the
independent 32-layer vision depth. Check each paper group against the
roles derived from the source lists. Withhold a release schedule if
the config pair fails identity or field verification.

Run the T304 command with the additional schedule tests in the same
file. The two builds agreed on all 43 entries, using zero-based IDs.

| Component | Layers | Ratio | Full | Reindex | Reuse | Window only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Causal encoder | 0–1 | 0 | 0 | 0 | 0 | 2 |
| Causal encoder | 2–19 | 2 | 3 | 0 | 15 | 0 |
| Decoder | 20–39 | 1 | 1 | 4 | 15 | 0 |
| Draft | 40–42 | 0 | 0 | 0 | 0 | 3 |

Layers 2, 8, 14 and 20 own main KV and index keys. These four and
layers 24, 28, 32 and 36 produce Top-K positions. Layer 20 supplies
candidates to the four later indexers. A position refers to its own
layer when it publishes a resource. All 43 layers have local windows.

Both runs rejected 550 swaps between unequal ratios, 43 single ratio
deletions and 12 individual producer deletions. A separate built-in
`DeepseekV4Config` control has 43 backbone layers with compression rates
4 and 128. It was rejected as V4.1 and retained its native layout.
The schedule describes the static connections. It does not establish
the execution frequency of any block.

## P95 DeepSeek-V4.1-Flash component checks

### T306 shared attention cache

A byte estimate per attention layer would repeatedly charge the same
cache. Instead follow the four owners through a prefill and a single
decode step on meta tensors. Carry incomplete groups between calls,
share the active bank, positions and candidate mask across layers, and
reset those references for each forward. Use projected inputs to isolate
the cache and index paths. Compare the backing tensors with independent
row counts and packed widths. Keep the three allocated draft windows
outside the 40-layer ordinary forward.

The [report, §2.4.4](https://arxiv.org/pdf/2609.19969v1) describes the
main KV format. At the [T304 revision](#t304-results), inspect
`Compressor`, `Attention._compress_kv`, `Indexer`, and these two files
as text only.

| Inference file | SHA-256 | Relevant behavior |
| --- | --- | --- |
| [kernel.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py#L184) | `1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455` | `fp4_act_quant` writes dequantized values back in place |
| [generate.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/generate.py#L118) | `8668d67f7d108e32b90d50cb0d8606889ceb2219bfe95741d84e22f70768e9f0` | BF16 default, prompt followed by single-token steps |

Require explicit sequence capacity. Exercise odd and even group boundaries,
window rollover, sparse selection limits and distinct batch sizes. Keep
the paper rate separate from occupied rows, reserved buffer capacity
and the two FP32 workspaces for each ratio-two compressor.

For one global entry, the main FP4 vector uses 512 / 2 + 512 / 16 =
288 bytes, including E4M3 scales. Its FP4 index key uses 128 / 2 +
128 / 32 = 68 bytes, including E8M0 scales. Three owners emit every
second token and one emits every token. The average is
`(3 / 2 + 1) × (288 + 68) = 890` bytes per token per sequence, with
zero difference from the [published rate](https://arxiv.org/pdf/2609.19969v1).
At length `L` the exact packed bytes are `356 × (3 × floor(L / 2) + L)`.
An odd length also leaves three unpooled pairs of 512-element FP32
vectors, or 12,288 live bytes per sequence.

The [example](../README.md#compare-deepseek-v41-flash-configs-offline)
uses one batch slot, capacity 128 and prefix 127. Packed global occupancy
moves from 112,496 to 113,920 bytes, and pending state from 12,288 to
zero. The meta allocations stay fixed in both modes.

| Reserved cache buffers | Bytes |
| --- | ---: |
| Main BF16 | 327,680 |
| Index BF16 | 81,920 |
| 40 backbone windows | 5,242,880 |
| Three draft windows unused in ordinary decode | 393,216 |
| Compressor values and scores, FP32 | 24,576 |

Do not add the hypothetical packed bytes to the reserved buffers.
These counts exclude temporary tensors, rotary tables and allocator overhead.
The local replay starts after projection and ends at the KV and index
inputs to sparse attention. It follows the reference loop over all 40
backbone blocks in each mode. No fused GPU kernel, quantization error,
numerical logits or optimized prefill execution was tested.

Run `HF_HUB_OFFLINE=1 python -m pytest -q tests/test_deepseek_v41.py`
in each environment. The controls include 1, 2, 8, 13, 127, 128, 129,
513 and 1,025 tokens, with a separate CPU check of causal visibility,
ring order, newest-block inclusion and candidate reuse. Independent
checks rejected duplicate charges and a dropped partial group.
Additional meta replays at capacity 1,048,576 used prefixes 16,385
and 1,048,575. The last decode reached 933,232,640 logical packed
bytes. These were shape calculations, without allocating that payload.

Additional CPU controls compared 384 prompt windows and 383 decode
windows with the last 128 chronological token IDs. Two small indexers
were checked against independent sorting over the allowed positions
for 2,080 visible lengths (all prefixes of widths 1 through 64).
The first selected the newest block plus the best two earlier blocks
of four. The second reversed the score order inside that candidate
set. Both agreed on every selected position. A dispatch check at
prefixes 1, 13, 127, 128, 129 and 16,385 found only meta tensor
outputs in the replay.

Both environments imported the new modules directly from an offline
wheel built with `uv build --offline --wheel` and reproduced the
[README example](../README.md#compare-deepseek-v41-flash-configs-offline).
A targeted rerun using `tests/generative_cohort.py::batch` preserved the
P93 failure stages of all six unresolved inputs. The R1, V2, V2-Lite
and V3 full inventories passed with byte-identical reports in each
respective environment. V4.1 remains unsupported in the native mapping.
This targeted check does not replace the full P103 cohort replay.

At T306, `HF_HUB_OFFLINE=1 python tests/check_warnings.py -q -rs`
passed 761 tests on each P93 environment, including 49 V4.1 tests.
The same 19 reviewed warnings came from the same eight tests after
sorting tensor names. Both Pyright runs covered 28 files. Ruff lint
and formatting passed on 52 files. The public GraphIR and Model
Evidence formats are unchanged.

### T307 text backbone, routing and Engram

Compare the [paper, §§2.1.1, 2.2, 2.4 and 4.2.1](https://arxiv.org/pdf/2609.19969v1)
with `Block`, `Attention`, `Gate`, `MoE`, `Engram` and `ParallelHead` in
the [reviewed source](#t304-results). The same release's
[engram.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py)
has SHA-256 `11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897`.
Check `EngramLayout.from_args` against consecutive distinct prime bucket
sizes and `NgramHashState.forward` against a masked token history.

Construct full-depth logical shapes on meta, stacking identical expert
matrices along an explicit expert axis. Check each family of projections
against a separate formula. Count the two correction biases as distinct
parameters, select one per token and gather weights from unbiased scores.
Separate FP4 pair packing, FP8 scale blocks and FP32 runtime promotions
from logical elements. Limit this inventory to the text stack, including
its embeddings, normalization, head, both routing biases and Engram.
Vision, image delimiters, the aligner and DSpark remain separate.

For activity compare the long-prompt CED bulk path with the actual
reference loop and a decode step. Include one input embedding row,
selected experts and addressed table rows. Separate the head applied
to the final position. Keep the assumptions visible when comparing
rounded parameter budgets.

The [example](../README.md#compare-deepseek-v41-flash-configs-offline)
uses the verified flat config. Each of 40 blocks contains 384 routed
SwiGLU experts and one shared expert. Each contributes
`3 × 5,120 × 2,304 = 35,389,440` logical elements. Two four-stream mHC
mixers add `2 × (24 × 20,480 + 24 + 3) = 983,094` elements per block.
The main attention projections, sinks and norms total 126,617,408
per layer before adding the four compressors and eight indexers.

Each of layers 1 and 14 has 24 disjoint buckets (three n-gram orders
times eight heads). Summing the first 48 distinct primes starting at
16,000,000 in groups of 24 yields 384,006,168 and 384,016,682 rows.
Each row has 256 elements. A text position addresses 24 rows per
table, totaling 12,288 elements across both. Each lookup projects
6,144 channels to 25,600 for four keys and one shared value.

| Single-rank text scope | Logical elements |
| --- | ---: |
| Backbone without Engram tables, including their projections and gate weights | 551,880,835,184 |
| Engram tables only | 196,613,849,600 |
| Combined | 748,494,684,784 |
| Long-prompt CED bulk prefill, per text token | 7,895,572,792 |
| Reference prefill, nonfinal position | 15,468,677,232 |
| Reference prefill, final position | 16,130,590,832 |
| Ordinary decode step | 16,130,590,832 |

The [paper](https://arxiv.org/pdf/2609.19969v1) gives 552B backbone,
196B Engram and 8B / 16B active. Those figures are approximate.
The counts above explicitly put 314,654,720 Engram projection and gate
elements outside the tables. The paper does not establish an exact
rounding convention or the same grouping. These totals are local
shape reconstructions, without an official full-parent execution.

The activity budget counts one input row, six routed experts plus
one shared expert per participating layer, one correction vector per
token, and eligible projections once. It assumes populated global
caches. The CED estimate includes the first 20 layers and the layer-20
global KV and index-key projections. It excludes bounded decoder
window replay and final logits, which matter for short prompts.
`Transformer.forward` instead loops through all 40 layers in both
modes. It normalizes all positions and `ParallelHead` projects only
the last one. These estimates do not measure kernel dispatch, repeated
reads, skipped incomplete groups or the union of experts in a batch.

Under the reference runtime dtypes, the logical tensors require
504,078,762,448 bytes including scales. Routed experts use FP4 pairs
plus one scale byte per 32 values. FP8 projections use a scale for each
32 by 32 block. Engram uses one per 32 values within each row.
The output head and ratio-two compressor projections use FP32 in
this runtime. Buffers, padding across ranks and serialized checkpoint
headers are excluded.

Run the [T304 command](#t304-results) for the expanded checks.
The 458 focused tests passed in both environments. Controls changed the
router settings, substituted draft expert counts, removed a table and
swapped the two table sizes. With synthetic inputs, the CPU checks
showed that changing the modality bias can change the Top-6 selection
while the selected weights still come from the uncorrected scores.

Additional CPU checks used all 256 image masks for eight compressed
IDs. All 2,048 histories agreed with a list cleared at each image
position, including when only three previous tokens were supplied for
decode. A separate run compared 512 router selections and 3,072 weights
with a scalar calculation using Python sorting and normalization.
These controls start at projected logits and compressed IDs. Tokenizer
normalization, hash values and learned expert scores remain unverified.

Two isolated local `trace_nn_module` probes used ATen granularity,
batch one, prefill length eight and a one-token decode at offset 13.
For `route_experts`, supply projected logits of shape `[1, S, 384]`,
a Boolean mask `[1, S]` and two 384-element parameter vectors. Both
graphs had 12 ops, 17 edges, 768 parameters and two `[1, S, 6]`
outputs. For `engram_history`, supply integer IDs and a same-size
Boolean mask. Include the last three IDs and mask values in decode
and return only the final S histories. Both graphs had 10 ops, 12
edges, no parameters and a `[1, S, 4]` output. These probes exercise
the local component functions only. Neither is a parent-model trace.

At T307 the two [P73 batch commands](#p73-generative-cohort) ran
again with each P93 build. Both still returned 1 with 15/19 and
54/56 strict passes. The gated candidate stayed outside the denominator.
All rows matched the corresponding P93 results, including failure
stages. Each of the 69 exported reports matched its earlier bytes.
This leaves the strict total at 69/75. The local V4.1 component
checks do not change that total.

The final `HF_HUB_OFFLINE=1 python tests/check_warnings.py -q -rs`
run passed 774 tests in each environment, including 62 V4.1 tests.
The same 19 warnings across eight tests matched P93 after sorting
tensor names. Ruff passed on 53 files and Pyright passed on 29
files in both environments. Both reproduced the examples by importing
all three modules from the locally built wheel outside the checkout.
No author code ran and no model weight payloads were used.

### T308 Image packing and the vision path

At T307 the backbone accepts a supplied image mask. It cannot establish
whether the processor, ViT and projector actually deliver the right
rows to that mask. Follow [§2.1.1](https://arxiv.org/pdf/2609.19969v1),
`plan_image_grid` and `prepare_vl_inputs` in
[image_processor.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/image_processor.py)
(SHA-256 `482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272`),
[vision.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/vision.py)
(`5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c`)
and the T304 revision's `Transformer.merge_image_embeddings` and `Gate`.

Use one prompt at a time, following `generate.py`. Start with token IDs,
original sizes in width-height order and already resized, normalized RGB
planes. Separate the integer resize plan from the meta forward pass.
For 544 × 544 pixels, expect 39 × 39 patches, 13 × 13 aligned features
and 184 positions including delimiters. Check non-square partial tiles,
the 1,024-token limit, multiple images and the first decode token.
Use distinct CPU coordinate markers to catch same-shape permutations
and a missing projector. Compare a full 32-block parameter walk with
an independent formula. Exclude image decoding, interpolation, tokenizer
spelling and learned values.

The 32-block meta walk yields 411,842,560 ViT elements including the
patch projection and final norm. Each block contributes 12,851,200
elements from two norms, biased QKV and output projections and three
bias-free MLP matrices. The 9,216 → 5,120 → 5,120 aligner adds
73,410,560 elements including both biases. The three learned
delimiters add 15,360. The total is 485,268,480 elements or 970,670,080
bytes with FP32 norm weights and BF16 elsewhere. Text embeddings are
supplied at the boundary and excluded from this count.

The [example](../README.md#compare-deepseek-v41-flash-configs-offline)
uses 560 × 574 pixels, yielding 41 × 40 patches, 14 × 14 aligned
features and 212 image positions. With one text token on each side,
the output is [1, 214, 5120]. Every parameter was connected to this
output in meta autograd. Replacing the last projection with an identity
kept the output shape and removed that dependency. CPU coordinate
markers distinguished row-major patches from a transposed sequence
and checked channel order and bottom/right padding. Extreme aspect
ratios filled the 1,024-position budget in either orientation.

A separate ATen probe used a single representative block twice, with
560 × 574 and 544 × 544 images separated and bounded by three text
tokens. Both graphs had two unfolds, two pairs of aligner projections,
174 operators, 217 edges and output [1, 399, 5120]. The representative
shared 86,881,280 elements across the images. During decode even a
generated ID of 129264 receives the text mask, following
[`generate.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/generate.py)
(`8668d67f7d108e32b90d50cb0d8606889ceb2219bfe95741d84e22f70768e9f0`).
All 469 [focused tests](#t304-results) and the README examples passed
in both T307 environments. Ruff and Pyright passed.

### T309 DSpark speculative forward

At T308 the schedule knows three extra window layers but never follows
their inputs. Check the [paper, §2.4.3](https://arxiv.org/pdf/2609.19969v1)
against `Transformer.forward`, `forward_spec`, `DSparkBlock`,
`DSparkAttention` and both draft heads in the [T304 source](#t304-results).
Use the [T306 kernel reference](#t306-shared-attention-cache) for the
attention sink and mHC normalization order.

Separate the ordinary forward boundary (last-position logits and the
three pre-block taps) from explicit draft calls. Test with distinct
values at each of the 41 backbone boundaries. The first draft call
projects all prompt states and seeds three windows. A subsequent
one-position update should expose the last 128 or fewer main positions
and five additional draft positions to every draft query. Use logical
age order for the window, unpacked meta matrices and deterministic
greedy selection to follow the chain of Markov inputs. Compare unique
parameters with a separate formula and count shared modules once.
Test a same-shape copy, shifted taps, missing settings and execution
of draft stages on the wrong path. No scheduler or acceptance results
can be inferred from this forward-only implementation.

The [example](../README.md#compare-deepseek-v41-flash-configs-offline)
uses a 129-token prompt and one new backbone state. The tap width
is 3 × 5,120 after averaging four streams. The ordinary output probe
consumes supplied normalized hidden states and boundaries. Only the
main logit projection receives gradients there. Explicit speculative
prefill embeds the seed plus four noise IDs but only the projection,
norm and three KV branches contribute to the returned windows. The
local API returns those rows explicitly instead of mutating a ring.

At prefixes 1, 127, 128 and 129, batch two, the next call ran stages
40–42 once each. Each used top-3 of 128 plus one shared expert.
All five positions see the same valid window and all five draft keys.
The output shapes were [2, 6] for IDs including the seed, [2, 5, 129280]
for logits and [2, 5] for raw confidence scores. The confidence
projection reads the unnormalized collapsed state and the previous
token's 256-channel Markov embedding. A CPU cycle of three symbols
checked the five recurrent dependencies. The replay uses greedy
selection, equivalent to the reference temperature-zero branch.

One standalone speculative module has 15,549,189,730 logical elements.
Excluding the two distinct 129,280 × 5,120 matrices already in T307
leaves **14,225,362,530**. Each stage has the window-only attention,
mHC and norms from T307, 129 expert MLPs and 128 × 5,122 gate elements.
The remaining projections are the three-tap input, two norms, two
rank-256 Markov matrices and one 5,376-wide confidence row.

The local object check runs before capture because PyTorch may proxy
shared modules separately. Resolving exported names against the original
tree showed that the three visual biases were the only unused weights
on speculative decode. The three text corrections feed discrete TopK
indices, so gradients alone would miss them. Both builds passed 479
focused tests, Pyright, Ruff and the README replay. The dense PyTorch
attention, logical expert gathers and mHC operations check connectivity.
They do not establish quantized numerical parity, GPU memory use, or
the behavior of an acceptance scheduler.

### T310 Offline V4.1 component evidence

At T309 the release checks run independently and the built-in causal
batch still fails at AutoConfig. Provide a separate pinned offline
example using the existing public `trace_nn_module` and Rust evidence
exporter. Retain the release declaration and name the actual local
class for each graph. Require T304's two immutable source matches
before tracing. Keep an explicit static-only path and distinguish it
from a successful capture. Report unknown and conflict without
publishing graphs for incomplete or edited inputs.

Use the T308 example's 214-position prompt for an image prefill, one
representative gate and Engram history, and explicit DSpark window
initialization followed by a one-token update. Compare folded vision
with a second complete 32-layer instantiation by operator frequency,
parameter elements, bytes, activation sizes, counted work and output
shape. Export folded and unfolded scopes separately as required by
the v1 graph-set checks. Reconcile each native document with the root
config and retain missing declarations. Keep component inventories
separate, since the routing probe and draft weights overlap the
backbone. No parent-model or header verdict follows from these graphs.

Run the [offline example](../README.md#export-v41-component-evidence-offline)
from the checkout. The local class is recorded separately from the
declared `DeepseekV41ForCausalLM`. All five captures used
`export_non_strict` with static shapes, batch one, ATen granularity
and no capture warnings. The decode inputs have one new position
and an offset of 214. The history probe also receives the last three
compressed IDs and token types.

| Local class | Mode | Captured operators | Edges | Unique elements in module scope |
| --- | --- | ---: | ---: | ---: |
| VisionPrefill | prefill, folded | 89 | 111 | 485,268,480 |
| RoutingHistory | prefill | 24 | 31 | 768 |
| RoutingHistory | decode | 24 | 31 | 768 |
| DraftReplay | prefill | 102 | 129 | 15,549,189,730 |
| DraftReplay | decode | 1,514 | 1,942 | 15,549,189,730 |

The full vision graph and expanded representative both produced
1,422 operators, 970,670,080 logical parameter bytes, 7,760,351,808
summed activation bytes and 1,731,496,181,760 counted FLOPs. Replacing
GELU with ReLU in the full reference preserved shapes and failed the
operator comparison. Both graphs use the same reviewed local block
implementation. The T308 parameter formula is independent. This
comparison checks folding. Upstream numerical agreement remains unknown.

`verify_sources` bound each native document to the pinned commit, raw
digest and normalized root config. The generic reader matched eight
vision fields including the derived head width. For the other two
components it matched the parent model type and declaration. Separate
local checks compare the executed class and every mode's named output
shapes, plus seven DSpark dimensions under `text_config`. Changing
Top-3 to Top-6, dropping confidence or shortening the backbone's list
of selected experts was detected. The generic reader keeps its missing
declarations unknown. DSpark's two sets of shared aliases survived
the native projection. Its unique count includes the two backbone
matrices even when the call only seeds windows. Per-token activity
for both conditional probes stays unknown.

All five files passed the native checks for static dimensions, export
strategy and warnings in each environment. Requiring full weights rejected
all five because checkpoint evidence is absent. Arithmetic coverage
is partial in every trace. No execution of the authors' quantization,
FP4 or FP8 matrix kernels, sparse attention or Sinkhorn kernel was
attempted. The summary contains the T306 cache replay separately.
The text boundary states and projected gate scores are input tensors.
These graphs do not establish full-parent connectivity.

Both runs produced the same five graphs and three validated evidence
documents after removing only the recorded Transformers version.
Their summaries were identical, including the separate static-only
run. Repeating the example outside the checkout with imports from a
locally built wheel reproduced the summaries and evidence. Removing
the inference file or appending one newline returned exit 1 with
`unknown` or `conflict` and only a diagnostic summary.

For each native document, change the last extent of each output by
one, one output at a time. Also increment each of the seven checked
draft dimensions and the vision width, depth, head count, head width,
MLP width and RoPE base individually. Reapply native validation, then
the source and component checks. Both environments caught all 25
changes. Inspecting the speculative decode GraphIR also showed three
text correction tensors, three TopK operations with k = 3 and five
greedy choices. No visual correction tensor was consumed.

Rerunning both [public batches](#p73-generative-cohort) returned exit
1 for each as expected. Across the two builds, the original batch
still passed 15/19 and the expansion 54/56. All rows and 69 passing
reports matched their respective P93 baselines. The gated input
remains excluded. DeepSeek-V4.1-Flash still stops at mapping on the
built-in path. No public protocol changes were required.

At P95 completion, Python 3.12.9 and PyTorch 2.15.0 ran with the
5.26.0 lock and the 5.28.0.dev0 source checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Each passed 483 focused
tests and all 799 tests under
`HF_HUB_OFFLINE=1 python tests/check_warnings.py -q -rs`, including
87 V4.1 checks. The 19 reviewed warnings across eight tests matched
P93 after normalizing tensor-name ordering. Ruff checked 57 files.
Pyright checked 33 files in both environments.

## P96 real checkpoint headers

### T311 V4.1-Flash physical and logical inventories

In the current version T310 stops at component graphs. The generic
inventory counts storage elements and cannot infer whether an I8
matrix packs two expert values or whether a parameter called scale is
a quantizer. Keep those decisions local to this release. Use
[convert.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/convert.py)
(SHA-256 `035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76`)
for names, sharing, packing and partition rules only. No conversion
or import is required.

Bind the [source index](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/model.safetensors.index.json)
and each available header by digest. Reuse the existing indexed reader
for ownership and contiguity. Derive all storage shapes from the checked
arguments. For example, an expert down projection has 5,120 rows and
2,304 logical columns, 1,152 I8 columns and 72 E8M0 scale columns.
Compare logical totals separately with T307, T308 and T309. Count each
backbone matrix once. Keep any equal-partition Engram padding outside
both source totals. Reject a duplicate, a swapped axis, changed scale,
wrong revision or a different parameter budget. Withhold complete
counts if any shard is absent. Exercise the pinned archive and fault
controls with `python -m pytest -q tests/test_deepseek_v41.py -k checkpoint`
and retain the strict reader's missing-shard failure in `tests/test_verify.py`.

The raw index was 7,470,294 bytes with SHA-256
`74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8`.
For each of 48 files, request bytes 0–7 at the same commit, decode the
little-endian length N, then request bytes 8 through N+7. Require HTTP
206 and the exact content range for both requests. Both totals agreed
with the last offset plus N+8 for every file. The 96 ranges comprised
10,685,312 bytes. The [archive](../tests/fixtures/upstream/deepseek-v41-flash/headers.tar.xz)
keeps those prefixes and the index byte-for-byte. [Each pin](../src/llm_dag_tracer/deepseek_v41_headers.json)
hashes only the original padded JSON. The release license is beside
the archive. No tensor payloads were requested.

| Scope | Logical parameters | Declared storage bytes |
| --- | ---: | ---: |
| Text including both Engram tables | 748,494,684,784 | 501,382,611,408 |
| Vision, aligner and delimiters | 485,268,480 | 970,536,960 |
| Three DSpark stages excluding shared embedding and head | 14,225,362,530 | 7,932,874,632 |
| Total | 763,205,315,794 | 510,286,023,000 |

All 96,085 names matched. The 47,232 I8 tensors pack 557,171,343,360 FP4
elements. The 357 E4M3 tensors include the unpadded lookup tables. Their
scales use one E8M0 value per 32 columns per row, like routed experts.
Other FP8 projections use 32 × 32 tiles. Together the 47,589 E8M0 tensors
add 23,563,015,184 bytes. The trainable mHC scales remain parameters.
The other 907 tensors are BF16 or FP32. In particular, the archive stores
vision norms, compressor matrices and heads in BF16. Conversion expands
`wo_a` to BF16. Keep runtime allocation estimates separate. At eight
partitions the second table would gain six rows, or 1,584 bytes including
scales. The original table has no such rows.

The [offline check](../README.md#verify-the-v41-checkpoint-inventory-offline)
withheld totals for 47/48 and 0/48 headers. Trials with raw pins removed
from the parser still caught five axis swaps, an I8 substitution for a
scale, an extra draft head, a duplicate tensor and a wrong total size.
Direct replay from a wheel reproduced the full result with Transformers
5.26.0 and 5.28.0.dev0 at `810061e9`, both on PyTorch 2.15.0. This is
complete metadata coverage only.

### T312 paired sharded controls

The current P69 command exercises a single dense file. The Qwen3 MoE
probe sees 531 parameters in the official model and 18,867 physical
tensors in the checkpoint. Of the 531, 96 are packed expert banks.
Follow `qwen3_moe` → `qwen2_moe` in the local Transformers
`conversion_mapping.py`. Reverse the expert stack on axis 0 and the
gate/up concatenation on axis 1 for the independent inventory. Keep
native layout coverage separate. Bamba's config omits dtype, so record
the observed FP16 storage assumption separately from its default meta
construction. DeepSeek-OCR has no built-in task mapping on either build.
Check the declared interfaces and header coverage without substituting a
different model or constructing a fictional parent report.

Extend the offline `--paired-header` replay. Bind config, index and
shard digests to each repository and commit, validate prefill and decode
with the native CLI where available, and compare with the full models in
`verify_sources`. Require a failure for a missing matrix, a transposed
late expert and a stale shard. Exercise ignored second ranges and changing
file lengths before consuming a body. Keep full metadata, full inventory
and native strict weight status distinct.

Run from the checkout with the development dependencies and the native
binary for each build. The live flag still targets the original P69 pair.

```sh
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_sharded_headers.py tests/test_repo_probe.py tests/test_verify.py
HF_HUB_OFFLINE=1 python tests/evidence_conformance.py "$BIN" "$OUT/paired" --paired-header
```

The [three archives and byte pins](../tests/fixtures/headers) use the
same two strict ranges as T311 for each of 21 files. Each archive also
contains the original config and index from its own commit. The config
digests remain in the [first](../tests/fixtures/generative-pins.json)
and [second](../tests/fixtures/generative-expansion.json) batches.

| Pinned source | Shards | Stored tensors | Stored bytes | Independent comparison | Native prefill and decode |
| --- | ---: | ---: | ---: | --- | --- |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39) | 16/16 | 18,867 | 61,064,245,248 | 30,532,122,624 unique elements | `unverified_layout` |
| [Bamba-9B](https://huggingface.co/ibm-ai-platform/Bamba-9B/tree/50ec8766310eae056e05e42ba70df45645912e1e) | 4/4 | 407 | 19,560,470,784 | 9,780,235,392 unique elements | `complete` |
| [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a) | 1/1 | 2,710 | 6,672,212,480 | 90 shapes, full inventory unknown | No built-in mapping |

The two causal models matched all stored names, shapes, dtypes and
byte totals under their respective storage assumptions. Qwen3's 48
layers each have 128 experts. The [conversion mapping](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py)
and the full model give 18,432 individual BF16 expert matrices plus
435 other tensors. The independent inventory passed. The native graph
still has 96 packed parameters without direct header shapes, so strict
complete coverage fails in both modes. Bamba's ordinary meta construction
uses FP32. Its [model card](https://huggingface.co/ibm-ai-platform/Bamba-9B/blob/50ec8766310eae056e05e42ba70df45645912e1e/README.md)
includes a BF16 runtime example. The config leaves storage dtype unknown.
Build the inventory three times by casting the full meta model to FP32,
BF16 and FP16 respectively. The first two runs produced 407 dtype issues
each and withheld counts. Only FP16 matched all 407 tensors. The dtype
is an observation of this archive. Each of the two modes agrees with the
pinned header digest on both models. Transposing
expert 127's final up projection or Bamba's last Mamba input projection
produced exactly one shape issue. Dropping either from the reference
inventory withheld the unique count. A stale final shard was rejected.

OCR's one indexed file contains 2,710 BF16 tensors with consistent spans.
The 90 checks cover one QKV projection for each of 12 SAM and 24 CLIP
blocks, four projections per language layer, the projector weight and
bias, two learned separators, embedding and output head. The 2,048 to
1,280 interface agrees with the config. A full independent parent and
execution checks remain with P98. The output is an interface summary
outside Model Evidence.

The transport controls rejected ignored ranges, shifted offsets, oversized
or truncated bodies and inconsistent file lengths. For Hub responses with
known totals, the prefix and JSON ranges must describe the same file size
and the contiguous tensor spans must end there. The original P69 pair
remained complete. Replaying with an empty Hub cache, offline mode and a
Python audit hook rejecting DNS and socket connections produced three
validated native documents and one OCR summary. Both builds agreed after
removing only the Transformers version. The live P69 flag was not rerun.

For a separate offline transport check, serve the original 69 P96 header
prefixes through a local session double. Supply each simulated response
total from the last recorded offset plus the prefix length. Split JSON
responses into 4,096-byte chunks and reject any range outside the prefix.
Each build requested exactly 138 ranges. The parsed tensors and
normalized inventory digests matched
the local file reader for every model. This check exercises the transport
parser separately from the original range captures.

At P96 completion both environments passed 232 focused checks and
809 tests with `HF_HUB_OFFLINE=1 python tests/check_warnings.py -q -rs`.
The 19 reviewed warnings across eight tests matched P93 after sorting
tensor names. Ruff checked 59 files and Pyright checked 35 files.
Python 3.12.9 and PyTorch 2.15.0 were common to the 5.26.0 lock and
5.28.0.dev0 checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
The two unchanged public batches still returned exit 1 as expected
with 15/19 and 54/56 passes. Both sets of rows and all 69 passing
reports matched their respective baselines. The gated candidate remains
excluded. No header check promoted a model in the strict cohort.

## P97 Phi-3.5-MoE

### T313 design

The original [config](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/config.json)
fails `_text_auto_order` in both modes. The local causal mapping selects
`PhimoeForCausalLM` and the release requests `PhiMoEForCausalLM`.
Keep that rejection. Compare the two spellings through separate controls.
The same release can be inspected with a full official meta model using
`trust_remote_code=False` without rewriting the declared task.

Use the [Microsoft implementation](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/modeling_phimoe.py)
as text only. Compare its head, affine norms, SparseMixer routing,
expert layout and KV update with the [local implementation](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/phimoe/modeling_phimoe.py).
Reuse the P96 pinned header comparison and packed bank shape checks.
Test the exact class pair, a changed router, a missing bias, a malformed
late bank and an unrelated model. Measure the built-in cache before and
after a token and check selection and projection order with small CPU
inputs. Only claim inventory agreement when every stored tensor matches.
The strict batch must still reject a different class. T314 will check
the position-dependent numerical behavior separately.

### T313 results

The raw Microsoft source above has SHA-256
`77e1c8be765df7488f875694e5f932728309c579db6df834404e00524a3228ca`.
Inspect `PhiMoEForCausalLM`, `PhiMoEAttention`, `PhiMoESparseMoeBlock`,
`sparsemixer` and `PhiMoEBlockSparseTop2MLP` at the pinned commit.
The 32 layers have 32 query and eight KV heads of width 128. Each
attention projection and the untied LM head has a bias. There are two
affine LayerNorms per layer and one final affine LayerNorm. The routers
and experts have no bias. At inference the second SparseMixer selection
excludes the first winner. Two close scores of 1 and 0.99 gave weights
of approximately 0.5025 and 1 in the built-in implementation. Both
implementations rotate keys before updating the cache. A built-in
attention-only meta probe measured K and V at [1, 8, 8, 128] and then
[1, 8, 9, 128]. It supplied rotary tensors directly.

The [index](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/model.safetensors.index.json)
and [17 header pins](../tests/fixtures/headers/pins.json) match every
stored shape, dtype and span. The 34 bounded range responses supplied
249,480 bytes including the prefixes. No weight payload was requested.
The [conversion mapping](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py)
maps `block_sparse_moe.gate` to `mlp.router`, stacks 16 experts on axis
zero and combines w1 then w3 on axis one. A two-expert CPU control used
distinct values for each matrix to check that order. The w2 projection
has the opposite orientation. The 485 unique built-in parameters expand
to 1,957 BF16 tensors. The 32 × 16 × 3 × 6,400 × 4,096 expert elements
plus the rest of the network yield 41,873,153,344 elements and
83,746,306,688 bytes.

Reproduce with the two environments from P96, the pinned fixtures and
the matching CLI. The paired command writes a separate inventory summary.

```sh
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_phimoe.py tests/test_sharded_headers.py
HF_HUB_OFFLINE=1 python tests/evidence_conformance.py "$BIN" "$OUT/paired" --paired-header
```

Both builds passed 405 focused tests including the config, cohort and
verification suites. The paired summaries agreed with an empty Hub
cache and sockets blocked. Missing head and KV biases, an altered last
router, wrong cache slot, transposed bank or missing task mapping all
failed independently. The original class and spelling variants still
fail strict resolution. The Microsoft forward explicitly converts
logits to FP32. The built-in forward returns the head's output dtype.
This and the LongRoPE comparison preclude a blanket equivalence claim.

### T314 design

On both P96 builds the exact built-in control reaches a tensor truth
test in `PhimoeRotaryEmbedding.forward` on meta. On CPU at position
4,096 the decorator updates the frequency buffer to the long factors.
The body then calls the initializer without a length and uses short
frequencies with the long magnitude. Microsoft's
`Phi3LongRoPEScaledRotaryEmbedding` selects both long settings. The
release magnitudes are identical, so a separate asymmetric control is
needed. The existing v1 RoPE object loses both magnitudes in Rust and
the verifier ignores them. Phi expert widths are also absent from
the native list of measured packed layouts.

Limit specialization to the built-in Phi MoE LongRoPE instance and
the tracer's contiguous positions. Use the known prefill length or the
cache offset plus one. Check the actual CPU forward against the two
candidate factor choices before specializing. Reject unknown positions
and unsupported behavior. Preserve the observed built-in computation,
expose the discrepancy and test the Microsoft formula independently.
Exercise 4,095 through 4,097, changing just the scale, factor or offset.
Keep direct cached forward distinct from generation's cache reset.

Compare both scale keys in the existing RoPE object and recognize the
measured `mlp.router` layout. Check both modes against the full inventory,
replay the legacy readers, then compare both public batches with P96.
Use an explicitly relabeled local control only. Never turn a divergent
implementation into a passing release by substituting the task name.

### T314 results

The original `PhimoeRotaryEmbedding.forward` in both builds reads
`max(position_ids) + 1` in a Python conditional. Calling a full meta
model with eight tokens reproduced the scalar-read error. The loader
now specializes that instance using the requested contiguous range.
An isolated CPU probe checks the initializer against the installed
forward at zero and the final position. The trace keeps the upstream
[dynamic buffer update](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/modeling_rope_utils.py)
and the observed frequency choice. It registers the lazy long-frequency
tensor as a nonpersistent buffer. The built-in model file digests were
`2b451cba96c9807d1727bea14f3862316407aa16765183cc564548ec407c951e`
for 5.26.0 and
`1b692281f57bd88f41ec0a3ec2d8b6743d97796c8519f3a4f08088d450f4fb50`
for 5.28.0.dev0 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.

| Effective length | Cached tokens in a direct step | Microsoft formula | Built-in buffer | Built-in output |
| ---: | ---: | --- | --- | --- |
| 4,095 | 4,094 | short factors and scale | short | short factors and scale |
| 4,096 | 4,095 | short factors and scale | short | short factors and scale |
| 4,097 | 4,096 | long factors and scale | long | short factors and long scale |

The CPU reference uses FP32 inverse frequencies
`1 / (factor[i] * 10000 ** (i / 64))`, for i from zero to 63. It
checks both sine and cosine after scaling, for a whole prefill and
the last token alone. The two magnitudes in the release both equal
1.243163121016122. A separate control uses 1.25 and 1.5 so a swapped
scale is observable. At length 4,097, 61 of 64 buffer frequencies
differ from the short table. Reading only that buffer would give the
wrong answer about the output. The specialized results agreed with
the unmodified CPU forward at all three lengths. The Microsoft side
uses an independent calculation from the pinned text. No remote
implementation ran.

The six built-in graphs per environment exported without draft fallback.
The relabeled config has normalized digest
`79b049ece593c5778c7c590d8042b009322253dde5921fb4f6257fd119ae8216`.
A folded BF16 trace at batch one has a single representative layer.
The direct step returns K and V shaped [1, 8, effective length, 128].
All 32 layers together require 131,072 KV bytes per additional token.
The built-in generation helper retained caches of length 4,095 and
4,097. At 4,096 it discarded the cache and requested all 4,097 tokens,
as specified by the release generation helper. A direct decode graph
at this transition cannot estimate the generation step's cost.

The native export measured 6,400 channels per expert. Unique and
per-token parameter counts agree with the full model. The top-two
calculation gives 6,640,999,744 elements including embeddings and
6,509,665,600 excluding them. The config comparison detects a scale
swap and marks a missing magnitude unknown. Wrong offsets, missing
positions, invalid ranges, truncated factors, nonpositive rescaling,
inconsistent original limits and a top-one request were rejected.
The original task still fails exact resolution, and the built-in
control fails binding to the release bytes.

Run the T313 paired command again for the 4,097 control and its own
provenance under `built_in_control`. The summary retains the original
snapshot and its separate physical inventory. For the boundary and
generation controls run the following on each build.

```sh
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_phimoe.py tests/test_verify.py
cargo test --offline --manifest-path rust/Cargo.toml --test evidence
```

With folding disabled, `prepare_meta_model` on the same built-in control
with eager attention ran all 32 layers on meta. Use eight tokens for
prefill and one token with 13 cached for decode. Calling
`wrapper(*example_inputs)` returned [1, 8, 32064] logits or
[1, 1, 32064] logits and 64 cache tensors of shape [1, 8, 14, 128].
An isolated offline wheel replay also exported and validated both
modes at each boundary and matched the independent full inventory.
The config-only control has no captured Hub identity.

At P97 completion, both builds passed 432 focused checks and the
full 842-test Python suite. The 19 reviewed warnings across eight
tests matched P93. Transformers 5.26.0 also logs an unrecognized-key
message for the two magnitudes when loading this release, although
the forward reads both. Ruff checked 60 files and Pyright checked 36.
Both environments passed rustfmt, three Clippy configurations, the
wasm32 check, 48 Rust tests without default features, 88 with the CLI
and two reader tests. The 32 original reports and conformance counts
matched P93 byte for byte. The independent readers agreed on the
legacy examples and the captured reports. The five paired outputs
agreed after removing the Transformers version. The two mutation
summaries matched P93, covering 1,059 comparable fields.

Both strict batches retained their expected exit code 1, all rows
and all 69 passing reports from P96. The denominator remains 19 + 56
public candidates with one gated exclusion. The separate Phi MoE
control adds no strict pass.

## P98 independent OCR and SVG checks

### Current gap and plan

Both raw snapshots fail local AutoConfig resolution with remote code
disabled. The lock requests custom code and the source checkout rejects
the vision subconfig. The built-in DeepSeek-V2 requires a positive
KV rank. Substituting it would select a different attention path.

1. Bind each config to its own digest and revision. Compare the root
   constructor arguments with the repeated language declaration and
   the reviewed defaults. Trace all 12 eager MHA layers on meta using
   installed Llama operations and a local tensor equivalent of greedy
   routing. Check the 1 + 11 schedule, contexts and a real MLA control.
2. Follow the two encoder implementations from SAM through CLIP and
   the projector. Test the papers' resolutions, row separators,
   view order and same-width inputs using distinguishable values.
3. Match the parent against each complete index and header. Check
   the task class, image insertion and one-token cache continuation.
   Remove a component and exchange the two classes as negative controls.

Only local replays may run. Keep the release class, runtime class,
archived shapes and measured graph separate. Leave cohort selection
and the public schema unchanged. Recheck native eligibility when
the unmodified pins pass the P73 command with remote code disabled.

### T315 results

[OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR/tree/9f30c71f441d010e5429c532364a86705536c53a)
and [SVG](https://huggingface.co/baidu/Unlimited-SVG/tree/b639846504cd82058351bd2db65da17c4a848b6c)
share the same `configuration_deepseek_v2.py` (SHA-256
`6ab21f29a4722e26fa28c8e0d4277591689a598df17cf6c712330e8f62b3fc7c`).
The raw `modeling_deepseekv2.py` hashes, in that order, are
`69184a0493d1fdac21c360f9f9eabc5b5af3188e0265df44cfaeafc44f9095e3`
and `fb290a754c1d7723114597a1b8f3401f5c10e07e0d8cfe590a91b707dd576597`.
The SVG table omits the OCR FlashAttention 2 MHA entry. Both
`DeepseekV2DecoderLayer` constructors select LlamaAttention for
`mha_eager`. The release overrides use_mla, both ranks and the
routing method. Preserve explicit nulls and zero MLA widths.
Context limits are 8,192 and 32,768. The local check compares both
declarations independently even when both copies are changed together.

The two header archives bind the original config, index and JSON
header to [separate locks](../tests/fixtures/headers/pins.json).
The SVG shard supplied 8 length bytes and 334,600 header bytes via
two HTTP 206 responses. The final data offset plus prefix and header
agreed with the server's file size. No tensor payload was read.

`DecoderReplay(repo, revision, raw).trace()` in
[deepseek_ocr.py](../src/llm_dag_tracer/deepseek_ocr.py) exported
all 12 layers with one batch of eight tokens. Each release uses
10 Q and KV heads of width 128. The installed eager Llama model
uses unscaled RoPE at base 10,000. Layer zero has a dense width of
6,848. Frequency one selects 11 installed DeepseekV2Moe layers with
64 experts of width 896 and shared width 1,792. A CPU gate probe
confirmed FP32 greedy top-six softmax without renormalization, as
in MoEGate. Batched matrix products replace token sorting in the
release. No claim about kernel performance or numerical parity follows.

The independent decoder formula counts 2,934,734,080 unique parameters.
Subtracting 58 inactive expert triplets per routed layer leaves
739,605,760 including the input table and 574,127,360 excluding it.
The latter agrees with the approximate 570M in
[DeepSeek-OCR v1 §3.3](https://arxiv.org/pdf/2510.18234v1).
Each graph produced FP32 logits and 24 BF16 cache tensors. The positive
built-in V2 control retained its compressed KV projection. Zero KV
rank still failed there. Transformers 5.26.0 and 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8` with PyTorch 2.15.0 passed
459 focused checks, including 27 here, and Pyright. Reproduce with
`HF_HUB_OFFLINE=1 python -m pytest -q tests/test_deepseek_ocr.py`.

### T316 results

[DeepSeek-OCR v1 §3.2](https://arxiv.org/pdf/2510.18234v1) describes the
serial visual towers. [Unlimited SVG v1 §3](https://arxiv.org/pdf/2612.24780v1)
specifies 2,048 square pixels and 1,024 visual tokens. Its
[release example](https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/README.md)
sets both sizes to 2,048 and disables cropping. The two configs list
1,024 pixels. Both infer methods default to a 1,024 global view and
640 local tiles. Keep the SVG tiled path as a separate control.

The two `deepencoder.py` files are byte-identical (SHA-256
`0ae2fb6d1e5ae8cf100fc32f854830acd08c821a0a1f23a94a76588c222ddcf2`).
The parent forward sources and their digests are
[modeling_deepseekocr.py](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/modeling_deepseekocr.py)
`5835e0b9e1942fe36df9123009d1d80a2b78ccbe6a2d535668a6561e3d4068b1`
and [modeling_unlimitedsvg.py](https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/modeling_unlimitedsvg.py)
`70441ac5ab818a2f0f20b310f82b928939e26dc32d0d2c3a4d1a7c1b8b3f2911`.

| Input at batch one | Patch features | Row markers | Final separator | Decoder positions |
| --- | ---: | ---: | ---: | ---: |
| OCR 1024 | 256 | 16 | 1 | 273 |
| SVG 2048 | 1024 | 32 | 1 | 1057 |
| Two 640 tiles side by side plus 1024 | 456 | 26 | 1 | 483 |

[DeepEncoder](../src/llm_dag_tracer/deepseek_ocr_vision.py) uses
installed SAM layers, a stride-16 patch projection, two stride-2
convolutions and CLIP feed-forwards. Both builders use MLP ratio
4 despite the outer vision declaration of 3.7362. The relative-position
interpolation and neck normalization use the installed SAM operators.
The release conditionally interpolates in FP32 and uses explicit
channel statistics. This checks geometry and connectivity only.

After 12 SAM blocks, the compressed 1,024 channels feed both the
24 CLIP blocks and the second half of a biased 2,048 to 1,280 linear
projection. The first half takes CLIP without CLS. The stored CLIP
pixel convolution is bypassed. A port swap of equally shaped inputs
and a missing edge both failed the graph check. Numbered CPU tiles
verified raster order, newlines, local before global despite the
`global_view_pos` label, and the trailing learned separator. Presence
of a nonzero view is an explicit scenario assumption. The replay
starts after preprocessing and excludes the CUDA pixel-sum branch.
Run the T315 command for both resolutions and the tiled controls.

### T317 results

Run [the offline example](../examples/verify_deepseek_ocr.py) with
the native CLI from the same checkout. Use a new output directory.

```sh
HF_HUB_OFFLINE=1 python examples/verify_deepseek_ocr.py out/ocr-svg --tracer "$tracer"
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_deepseek_ocr.py tests/test_verify.py
```

Each summary binds a separate repo, revision, raw config, index, shard
header and primary task. OCR declares `DeepseekOCRForCausalLM`. SVG
declares `UnlimitedSVGForCausalLM` first and lists the OCR class second.
The SVG AutoModel and AutoModelForCausalLM entries both select SVG.
Only the first entry and its corresponding mappings authorize the replay.
The shared family label alone cannot identify either task.

| Independent meta inventory | Elements per release |
| --- | ---: |
| Input table, decoder layers and final norm | 2,769,255,680 |
| Untied vocabulary head | 165,478,400 |
| SAM with both downsampling convolutions | 95,569,152 |
| CLIP including the unused pixel projection | 303,177,728 |
| Linear projector with bias | 2,622,720 |
| Image newline and view separator | 2,560 |
| **Total** | **3,336,106,240** |

Both indexes matched all 2,710 BF16 tensors and 6,672,212,480 bytes.
The normalized tensor inventory digest is identical across releases.
Their raw header digests differ. The comparison expands the installed
expert banks and maps installed layer names back to release names.
Removing the projector identifies exactly its weight and bias. Swapping
indexes or tasks fails even though shapes match. Passing no index
yields unknown. The stored CLIP patch kernel accounts for 602,112
unused parameters. The local CLIP position IDs and rotary frequencies
are nonpersistent buffers. No global active parameter estimate or
heuristic parent breakdown is published. The counts above apply to the
full modules even when the graph skips vision.

The prefill prompt places two text tokens on either side of one
contiguous image run. The local mask preserves the four text embeddings.
A CPU sentinel probe rejects too many or too few visual rows. Direct
meta forwards at batch one returned FP32 logits of width 129,280 and
12 separate key/value pairs. A decode step appends one token without
repeating vision. For each sequence, 12 × 2 × 10 × 128 BF16 elements
add 61,440 bytes per token. The 13-token cache probe produced 24 tensors
of shape [1, 10, 14, 128]. Both release limits accepted the final legal
step and rejected the next one. Missing states, a mismatched length and
an FP32 state also failed.

An empty-cache wheel run blocked network connections and replayed
both examples outside the source tree. Feeding each returned cache
into two successive single-token forwards worked for the 277-token
OCR and 1,061-token SVG prompts. Both models also accepted 487 tokens
with a horizontal pair and 497 with a vertical pair. The extra ten
positions come from the taller local mosaic's row markers.

The native CLI exported and validated both reports. The independent
Python comparison initially treated the disabled MLA widths as active.
For these two declarations it now requires literal false, null ranks
and three integer zero widths to take the MHA branch. The built-in V2
and unknown-class negative controls still reject the invalid MLA widths.
The original file hash includes the path label. The normalized digest
excludes it, consistent with the portable reader.

Twelve fields agree per parent, including derived head width. The
original declarations leave five comparisons unknown for
activation, normalization epsilon, layer types, RoPE base and scaling.
Runtime defaults and the observed schedule remain separate. Operator
arithmetic coverage is partial. Both summaries and both evidence files
agree across builds after excluding the Transformers version. The
independent header comparison is in the summary. Native per-trace
weights stay absent. The exposed class is `ParentReplay`. Neither exact
remote class ran. These results do not affect the original strict cohort.

For each report, changing or removing any one of the twelve compared
fields produced only the corresponding failure. Requiring all five
unknown fields produced five failures. The legacy mutation summaries
matched P93 byte for byte across 1,059 comparable fields. Both builds
passed all 900 Python tests including 58 OCR and SVG module checks.
The 19 warnings across eight tests matched P93. Ruff checked 64 files
and Pyright checked 40 files on each build. The 32 original reports
and conformance counts matched P93, and both offline readers agreed.
The strict batches each returned the expected exit code 1, preserving
the P97 rows and 69 passing reports byte for byte. The denominator
remains 19 + 56 public candidates with one gated exclusion. OCR and
SVG still stop at mapping on the lock and official config resolution
on the source checkout.

## P99 xLSTM-7b

### T318 design

The pinned [config](https://huggingface.co/NX-AI/xLSTM-7b/blob/9dc507bd0939cf372a4a4f667335651d8e49dddb/config.json)
fails before construction on both native-only builds. Each of the three
kernel literals also fails independently. The installed implementation
can still build the same projections on meta. Keep that experiment
local to this release. Never retry automatically in the strict loader.

Compare [v1 §§2–3 and Appendix A](https://arxiv.org/pdf/2503.13427v1)
with NX-AI's [mLSTMLayer, FeedForward and xLSTMLargeConfig](https://github.com/NX-AI/xlstm/blob/b6ef486effc85e8160604a499c004abbd225b824/xlstm/xlstm_large/model.py)
and [rounding helper](https://github.com/NX-AI/xlstm/blob/b6ef486effc85e8160604a499c004abbd225b824/xlstm/xlstm_large/utils.py).
The two source SHA-256 values are
`19032c3f998940b3062e0ec209dcf72f1e5b5c0e30f2acc29ee250c8aa422b01`
and `4bf9b8439c3d649130fb9181b9c6dd1972979c3f3347352d951f8ec62816dc26`.
Read both as text only. The paper lists 50,257 vocabulary entries.
Check the two 50,304-row tables in the release independently. Keep the
paper value visible and avoid assumptions about the extra rows.

Bind the raw bytes before creating a separate native control. Test
a missing field, a changed gate, a misleading alias, the wrong release
and a neighboring checkpoint. Check every projected shape, both scalar
gate biases and all norms against the full installed model. Reconcile
all names, dtypes and sizes with six pinned length-prefixed JSON headers.
The requested Triton execution remains unverified.

### T319 design

Trace one representative block with explicit state inputs for decode,
expand its counts and compare to all 32 blocks. Cross-check prefill 8
and a single step after 13 positions with full meta forwards. At each
layer require C, n and m, respectively [B,8,256,512], [B,8,256] and
[B,8,1] in FP32. Reject any extra sequence axis, missing component,
incorrect dtype or positive per-token KV growth. Separate the position
counter from the recurrent payload. On CPU use synthetic nonzero
projections with the installed inference backend to compare 63, 64
and 65 tokens against a chain of single steps, including every final
state and all outputs. Keep numerical controls separate from the
zero-weight parent and never infer Triton equivalence.

### T318 results

Run `HF_HUB_OFFLINE=1 python -m pytest -q tests/test_xlstm.py tests/test_sharded_headers.py tests/test_generative_cohort.py`.
The lock (5.26.0) and checkout (5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`) each passed 34 tests at T318.
Both native-only installations rejected the original config at
`chunkwise_kernel`. Each original setting also failed on its own.
The separate `NativeControl` uses the installed defaults in memory.

| Inference path | Requested | Native control |
| --- | --- | --- |
| Chunk | chunkwise--triton_xl_chunk | chunkwise--native_autograd |
| Remainder | native_sequence__triton | native_sequence__native |
| One token | triton | native |

The [pinned index](https://huggingface.co/NX-AI/xLSTM-7b/blob/9dc507bd0939cf372a4a4f667335651d8e49dddb/model.safetensors.index.json)
and [six header hashes](../tests/fixtures/headers/pins.json) bind the
offline archive. Each shard capture used two exact HTTP 206 responses
for the length and header only. The final offset matched the reported
file size. All 483 FP32 tensors matched both the independent layout and
the full native meta model, including 32 blocks with 8 heads each.
Q and K have 256 channels per head, V and the output gate have 512.
The input and forget projections each have 8 rows and an 8-element
bias even with `use_bias=false`. The gate and logit caps are 15 and 30.
Separate SwiGLU branches round to 10,944 with the release factor 2.667.
The NX-AI default 2.6667 and Figure 8's 2.66 give the same width here.
Both untied vocabulary tables have 50,304 rows. Using 50,257 instead
would lose 385,024 parameters. The measured 6,865,424,896 parameters
agree with the paper total and occupy 27,461,699,584 storage bytes.
The BF16 autocast setting supplies no evidence of BF16 storage.

### T319 native folding

Before the change `plan_layer_folding` labeled this schedule
`full_attention|dense`. The parameter classifier put 2,149,581,312
mLSTM parameters in `other`. Folding now defaults to `mlstm` for xLSTM
without an explicit schedule. The classifier recognizes `mlstm_layer`
in the recurrent bucket. Explicit schedules and normalization weights
retain their existing priority.

### T319 results

Run the [offline example](../examples/verify_xlstm.py) on the native-only
builds from T318 with a new output directory.

```sh
HF_HUB_OFFLINE=1 python examples/verify_xlstm.py out/xlstm --tracer "$TRACER_BIN"
```

The installed [xLSTMForCausalLM, xLSTMCache and xLSTMBackend](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/xlstm/modeling_xlstm.py)
and [xLSTMConfig](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/xlstm/configuration_xlstm.py)
files had identical hashes across the two builds. Both ran the full
meta model for 8 tokens and one step after a 13-token prompt. The
representative graph exposed 11 linear calls in each mode. Its seven
mLSTM and three FFN projections expand to 320 calls. The untied output
head runs once. The 613,761,040 traced parameters expand to 6,865,424,896.
Both graphs show 2,149,581,312 recurrent projection parameters including
biases, 4,303,355,904 FFN parameters, 397,312 normalization parameters
and 206,045,184 parameters per vocabulary table.

Each original block has three independent FP32 tensors. At batch one
the matrix C has shape [1,8,256,512], the normalizer n [1,8,256] and
the maximum m [1,8,1]. The paper's matrix-only formula gives
134,217,728 bytes across all 32 blocks. Adding 262,144 bytes for n and
1,024 for m gives **134,480,896 bytes per sequence**. The payload
doubled at batch two. The additional 8-byte position counter belongs
to the cache object. All 32 per-token KV entries are zero. The state
check rejects missing slots, extra axes, repeated storage and reduced
precision. The folded check also rejects a growing KV estimate.

The numerical control used one native mLSTM backend on CPU with
seed 731, FP32 projected inputs and nonzero initial states. Each
comparison covers all outputs and all three final states. The absolute
tolerance is 1e-6 with no relative tolerance. The recorded inference
calls confirm the native dispatch at each boundary.

| Tokens | Native route | Maximum output error | Maximum state error |
| --- | --- | ---: | ---: |
| 63 | Sequence of 63 | 0 | 0 |
| 64 | One chunk | 2.98e-8 | 2.76e-7 |
| 65 | One chunk then a sequence of 1 | 2.98e-8 | 2.83e-7 |

A separate chain of 65 single-token calls used the step kernel.
The native sequence path calls this same step function. An
independent FP64 calculation checked the same inputs using equations
2–5 and 7–8 of the [paper](https://arxiv.org/pdf/2503.13427v1).
It converted the FP32 inputs to doubles, scaled Q by 1/16,
used the outer product of K and V for each head and added the
release epsilon of 1e-6 to the equation 5 denominator. The largest
absolute errors against native outputs and final states stayed
below 2.55e-8 and 2.94e-7 respectively.

These synthetic comparisons do not test trained logits, BF16
autocast or the Triton kernels. The local graphs intentionally lack
a captured release digest and revision. The summary binds the archived
inputs separately. The strict verifier rejected binding the control to
the release both with and without the independent lock.

The Rust CLI exported and validated both graphs. Both readers reported
weak identity and partial arithmetic coverage. Python and Rust rejected
all 18 mutations that removed, resized or changed the dtype of one
decode state on either side. The two evidence documents and summaries
agree after excluding the Transformers version. Running the built
wheel outside the source tree with an empty Hub cache and blocked
socket connections reproduced both output files byte for byte.

With `HF_HUB_OFFLINE=1 python tests/check_warnings.py -q -rs` both
builds passed 929 tests including 29 xLSTM cases. The same 19 reviewed
warnings came from the same eight tests as P93. Ruff checked and
formatted 67 files and Pyright passed on 43 files per environment.
The 32 conformance reports and the two mutation summaries covering
1,059 comparable fields matched P93 byte for byte. The strict batches
kept all P98 rows, with 15 and 54 passes among 19 and 56 public
candidates respectively and one gated exclusion. Both batches still
exit 1. All 69 passing reports are byte-identical to P93 and P98.
xLSTM remains at `official_config` on both builds.

## P100 OpenELM-270M

### T320 design

Both local builds lack a built-in `openelm` mapping. With the pinned
config and `trust_remote_code=False`, AutoConfig rejects the request.
Keep this result in the batch. Check the release in a separate local
comparison. Do not import the author's Python files.

Use [equation 1 in §2.1](https://arxiv.org/pdf/2404.14619v2)
and the [270M preset, OpenELMConfig.__post_init__ and make_divisible](https://huggingface.co/apple/OpenELM-270M/blob/e2b9003235d55a404567faf06e74883081c65e65/configuration_openelm.py)
to reconstruct all 16 positions before applying any defaults. The
constructor recomputes both head arrays, so check their original entries
before they can be overwritten. At index 5 the rounded attention factor
is 0.67. Rounding 857.6 down to 768 loses over 10%, so the width goes up
to 1024. The eight tensors per position include two 64-element Q/K
normalizations. Check the fused QKV, output and both GLU projections
against [Apple's attention, FFN and causal task](https://huggingface.co/apple/OpenELM-270M/blob/e2b9003235d55a404567faf06e74883081c65e65/modeling_openelm.py).
Check one embedding and the final normalization outside the stack.
The output uses the embedding in a functional linear operation.

Compare the independent inventory to the actual single-file JSON
header. Require the exact revision and byte digests to confirm a
match. Isolate missing evidence, malformed arrays, changed values,
position swaps with unchanged totals, and wrong task or sharing.
Keep this check local to this release and reuse the v1 header reader.

### T320 results

The [release](https://huggingface.co/apple/OpenELM-270M/tree/e2b9003235d55a404567faf06e74883081c65e65)
is fixed at `e2b9003235d55a404567faf06e74883081c65e65`. Source files
were read as text only. The archive contains the unmodified config and
the 14,504 JSON bytes after the eight-byte length, including padding.
Both range responses were HTTP 206. The final payload offset plus
14,512 equals the advertised file size of 1,086,123,184 bytes.

| File or byte range | SHA-256 |
| --- | --- |
| configuration_openelm.py | `d0da88fc5fafdfef155052ec4e5483db8d6be2917cb68bdee9e7ead1cb7e6f15` |
| modeling_openelm.py | `ffb56f297ccb48ba689bc15b352c971eb1337a3604449662303a2d4919aa77c4` |
| [config.json](../tests/fixtures/upstream/openelm-270m/config.json) | `5b3dc45252114c1917555f89b0870000b5741d4a022c747a6861e8c296b279df` |
| [model.safetensors bytes 8–14511](../tests/fixtures/headers/openelm-270m.json) | `7a104a07e135459f3d09191db9afb13ebb639030903bb3166997be1536ee62ce` |

[compare_release](../src/llm_dag_tracer/openelm.py) matched all 130
FP32 tensors. The three attention profiles span zero-based positions
0–4, 5–11 and 12–15. The query widths are 768, 1024 and 1280.
Fused projections have 1152, 1536 and 1920 rows. The effective GLU
widths in order are 768, 1024, 1280, 1536, 1792, 2048, 2560, 2816,
3072, 3328, 3584, 3840, 4352, 4608, 4864 and 5120. Each input
projection stores twice the GLU width.

Summing 1280 × (640 × KV heads + 3 × GLU width + 2) + 128 per
block and adding 1280 × 32001 for the shared vocabulary and final norm
gives **271,527,168 unique parameters**. They occupy 1,086,108,672
bytes. No second output matrix is stored. This count checks storage
metadata. Actual use of the shared tensor is a separate trace check.

Run `HF_HUB_OFFLINE=1 python -m pytest -q tests/test_openelm.py`.
The negative controls cover truncation, extra positions, scalar
broadcasting, missing evidence, identity, sharing and projection swaps.
A separate sweep increased each of 48 entries by one and exchanged
every unequal pair in each array. The 286 exchanges preserved totals.
All 334 edits were localized independently of the digest failure.
Both Transformers 5.26.0 and 5.28.0.dev0 passed the 538 focused
checks, including the 19 OpenELM cases. Ruff and Pyright passed.

### T321 design

The header yields three distinct attention shapes and **16** distinct
GLU widths. A three-block decoder would miscount 13 FFNs. Plan the
whole decoder with both schedules and retain all 16 positions. In a
separate attention-only control, fold the three Q/KV profiles with
multiplicities 5, 7 and 4. Compare expanded tensor names, linear and
attention shapes, parameter counts and cache inputs and outputs to
the full meta pass for prefill 8 and decode 13 + 1. Exercise a uniform
GQA neighbor to ensure ordinary folding still works.

Use a reviewed local PyTorch replay with Transformers RMSNorm and
half rotation. The release stores normalized unrotated K and unexpanded
V. Apply RoPE to the query suffix and all keys after concatenation.
Only SDPA sees the repeated heads. Check shared weight identity at
both embedding lookup and logits. The current classifier places
`transformer.token_embeddings.weight` in `other`. Add that exact
embedding segment after a failing test. Keep the public scalar Q, KV
and FFN widths unset and the local identity separate from the release.
Reject reordered layers, incorrect multiplicities, lost sharing and
constant or resized caches, including errors with unchanged totals.

### T321 results

Reproduce from the repository root in each environment with a fresh
output directory. Use the matching [native CLI](../rust) with the
`cli` feature. The [example](../examples/verify_openelm.py) reads only
the offline T320 pair and writes four graphs, a decoder evidence
document and a summary with the per-position profile and KV costs.

```sh
HF_HUB_OFFLINE=1 python examples/verify_openelm.py out/openelm-p100/locked --tracer "$BIN"
HF_HUB_OFFLINE=1 python -m pytest -q tests/test_openelm.py
```

Transformers 5.26.0 and the 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8` used Python 3.12.9 and
PyTorch 2.15.0. The replay uses Transformers' LlamaRMSNorm and
rotate_half, explicit fused and gated projections, and PyTorch SDPA.
For these unpadded batch-one traces it slices the triangular mask
and constructs the active RoPE positions on demand. Apple's code
caches trigonometric tables and slices them. The replay does not
measure the author's temporary allocations or runtime arithmetic.

| Zero-based layers | Query / KV heads | Traced attention blocks | FP32 bytes per token per layer |
| --- | ---: | ---: | ---: |
| 0–4 | 12 / 3 | 1 | 1,536 |
| 5–11 | 16 / 4 | 1 | 2,048 |
| 12–15 | 20 / 5 | 1 | 2,560 |

Each full decoder kept all 16 layers and 65 linear operations. The
separate attention graph has three SDPA and six linear operations.
Its 9,830,784 parameters expand to 51,611,648, including 2,048 Q/K
normalization parameters. Both modes matched all original positions.
A uniform 16-layer Llama GQA configuration still folds to one block.
The shared table has the same graph weight ID at the input and output.
The 40,960,000 embedding parameters, 51,609,600 attention projections,
178,913,280 FFN parameters and 44,288 normalization parameters sum to
the exact T320 inventory.

The 63 KV heads in total require 2 × 63 × 64 × 4 = **32,256 bytes**
per token. The 32 prefill cache outputs at length 8 account for 258,048
logical bytes. Decode used a separate 13-token meta prompt to produce
419,328 bytes of past K/V and returned 451,584 bytes at length 14.
Python and Rust independently rejected all 192 removals, dtype
changes and altered head counts across the 32 inputs and 32 outputs
of the decode cache. Both readers preserved the 16 per-layer element
counts and reported partial compute and weak identity.

For each profile a CPU test with synthetic FP32 projections and seed
320 compared a single step after 13 tokens to the final output of
a 14-token pass. It checked the unrotated normalized K and original
V before head expansion. The largest absolute differences were
5.67e-7 for outputs and 3.82e-6 for states. An independent FP64
calculation grouped the queries by KV head, applied complex rotation
to paired half-vectors and used explicit scaled scores and softmax.
The largest errors against it were below 1.94e-6 for the full pass
and 3.92e-7 for the final step. This checks synthetic attention only.

The evidence document describes `local/openelm-270m-replay`. The
three varying scalar fields and official task resolution stay unknown.
The companion summary contains the input hashes and all per-layer
widths. Binding the replay to Apple's release failed both with and
without the independent lock. Excluding the Transformers version,
the evidence documents and summaries matched between builds. A wheel
replay from outside the source tree with an empty Hub cache and blocked
socket connections reproduced both files byte for byte.

Both builds passed `HF_HUB_OFFLINE=1 python tests/check_warnings.py -q -rs`
with 968 tests including 39 OpenELM cases. The same 19 warnings
came from the same eight tests as P93. Ruff checked and formatted
70 files and Pyright passed on 46 per build. Both mutation summaries
retained the 1,059 comparisons and were byte-identical to P93. The
32 conformance reports matched P93 and both readers agreed. Both
batches still exited 1, retaining the same 15/19 and 54/56 public
passes, one gated exclusion and all P99 failure stages. All 69 reports
matched P99 byte for byte. OpenELM still lacks a built-in mapping.

## P101 Evidence gaps

### T322 design

The two P100 mutation reports reproduce the P93 denominator. The
current `measure` function records only `undeclared` when it has no
reference value. That hides whether the report supplied a framework
default, a derived value, a graph schedule or nothing. Of 603 such
positions, 415 concern routing, expert widths or shared experts.

Keep all existing scores and thresholds. Add a breakdown of those
positions to the offline scorer by family, field and reason. Use the
most specific evidence pointer for every layer, including overrides
of an otherwise known parent. Keep framework defaults, effective
configuration, derivations and untested config aliases distinct.
For missing expert fields show whether a separately sourced parameter
inventory reports zero, nonzero or no reliable count. Granite Micro
has no router but a nonempty shared branch, so a missing router alone
cannot establish absence of the shared branch.

Keep all observed zeros and missing declarations inside the denominator.
Only the existing disabled-routing controls can count as inapplicable.
Require both the raw disabled schedule or explicit settings and the
independent framework inventory. Reject missing or conflicting proof.
Check reconciliation against every family/field tally, both batches
and all 17 positions per component. Exercise the same reports on both
builds without changing the public document or the comparator.

### T322 results

Run [both mutation gates](#p82-expansion-mutation-gate) on the P100
reports. The [offline scorer](../tests/evidence_mutations.py) adds
`coverage` only to its evaluation JSON. The two environments produced
byte-identical files for each batch. Removing this new section
reproduced every P93 score, issue list and missing pin.

| Cohort | Components | Positions | Matched | No comparable reference | Proven inapplicable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original and first batch | 44 | 748 | 460 | 288 | 0 |
| Second batch | 54 | 918 | 599 | 315 | 4 |
| Total | 98 | 1,666 | 1,059 | 603 | 4 |

The `coverage.gaps_by_family_field` map uses the same parent family
and field keys as `by_family_field`. Each position contributes once.
For example, read the breakdown for `qwen4_moe/moe_intermediate_size`.
Summing the two `coverage.gap_counts` maps gives the following reasons
across 49 families.

| Reason | Positions | Observation without a comparable reference |
| --- | ---: | --- |
| zero_inventory | 389 | Relevant expert parameter buckets were zero |
| nonzero_inventory | 5 | At least one relevant expert bucket was positive |
| missing_declaration | 73 | No matching reference, scalar observation or relevant inventory |
| graph | 57 | Layer types came from the folding map |
| effective_config | 27 | The effective model configuration supplied the layer schedule |
| derived | 38 | 17 KV head counts and 21 shared-expert quantities |
| framework_default | 12 | 5 RoPE bases, 2 KV head counts, 2 activations, 2 position limits and 1 normalization epsilon |
| config | 2 | BART decoder attention heads as KV heads and RWKV context length as a position limit |

The 415 expert-related gaps include 154 router dimensions, 80 routed
widths, 92 shared counts and 89 shared widths. The five nonzero
inventories are three expert fields on Qwen4 MoE text and two shared
fields on Granite Micro. A zero bucket has no effect on eligibility.
Only Granite Micro and Nemotron Nano have the checked configuration
evidence disabling routing plus separately sourced zero counts for
both router and routed weights. This proves two inactive fields each.
All four controls still rejected an unexpected positive dimension
and returned unknown when the router count was removed.

`coverage.uncompared_keys` is a second view of the same gaps. It
lists literal scoped keys and candidate aliases, including explicit
zeros. Qwen4 text has both widths set to 512. Granite Micro has
`shared_intermediate_size` 8192. One Qwen3 MoE input has
`shared_expert_intermediate_size` zero. RWKV has `context_length`
1024. The keys alone do not establish equivalent field semantics.
None became a new comparison. Their counts do not add to 603.

Both builds passed the two batch gates and 443 focused tests from
`test_generative_cohort.py`, `test_verify.py`, `test_config.py` and
`test_openelm.py`. The controls rejected changed denominators, displaced
family counts, missing proof, false boolean zeros and config-only
inventory claims. Ruff and Pyright passed.

## P102 Visible arithmetic on the P93 paths

### T323 design

The current 1.1 reports retain MAC estimates and a coverage flag.
They omit the per-node operands needed for a scalar count. A pilot
re-exported the two batches offline and reproduced all 69 P93 reports.
In those graphs, expert indexing alone exposed over 900 billion
expanded output elements. Counting every zero-counter tensor as a
candidate would put indexing ahead of arithmetic. Conversely, a linear
projection with bias has a positive MAC counter and can still omit
one addition per output.

Keep the original conformance and batch entry points. Opt in to saving
their exact GraphIR inputs under the digest of the exported bytes.
Score only the original 32 reports and the 15 and 54 strict successes.
Re-export each group with the native binary and require byte equality.
Check distinct report/component/mode paths, the 179-trace denominator
and positive multiplicities. Reject missing measurements or dynamic
sizes in this fixed audit instead of silently shrinking the denominator.

Partition each visible node once. Keep data movement, layout, integer
and mask work apart from unmeasured arithmetic and opaque kernels.
Report matched SDPA separately from explicit operators. Track possible
missing bias work even when MACs are present. Preserve the original
counters, paths and module namespaces. Rank by expanded output elements
with path and node counts beside them. This measures exposed volume,
not runtime. Compare both implementations on the same saved inputs
and check that the original denominators and matrix totals survive.

### T323 results

Each build reproduced all 101 P93 reports byte for byte. The 41 original
paths plus 138 strict batch paths give 108 prefill and 71 decode traces.
All 179 remain partial. Each operator contributes to exactly one category.
A matrix with a possible extra bias appears in the bias row. All recorded
FLOPs still contribute once to the unchanged GraphIR total.

| Traced nodes | 5.26.0 | 5.28.0.dev0 |
| --- | ---: | ---: |
| Layout and shape | 26,984 | 26,991 |
| Data movement, creation, lookup, casts and inactive dropout | 11,226 | 11,215 |
| Mask and selection | 780 | 790 |
| Other integer operations | 160 | 150 |
| Explicit non-floating rows | 555 | 559 |
| Counted explicit floating rows | 16,870 | 16,864 |
| Recorded matrix work without a bias candidate | 3,933 | 3,928 |
| Matched fused SDPA references | 198 | 201 |
| Opaque or algorithm-dependent | 74 | 73 |
| Potential extra bias | 417 | 417 |
| Other arithmetic gaps | 479 | 479 |
| Total | 61,676 | 61,667 |
| Total after expansion | 663,974 | 663,232 |

On each build 896 nodes across 110 paths exposed 1,370,522,219 output
elements in the last two gap categories. The table lists every operator
above five million elements. Each path is a report, component and mode.
The JSON includes all 23 candidates and their per-path volumes. Sizes
sum every output port times the recorded layer multiplicity. The same
tensor can appear in several operators. These totals measure neither
memory nor a percentage of total FLOPs.

| Candidate | Traced | Expanded | Paths | Expanded elements |
| --- | ---: | ---: | ---: | ---: |
| Linear bias | 238 | 6,593 | 50 | 1,162,253,995 |
| Floating clamp | 5 | 160 | 5 | 61,529,600 |
| ATen Conv1d bias | 171 | 976 | 21 | 60,251,392 |
| Softplus | 327 | 1,230 | 24 | 34,728,064 |
| In-place add | 5 | 164 | 4 | 12,664,832 |
| In-place divide | 35 | 1,294 | 25 | 11,838,910 |
| Module Conv1d bias | 4 | 4 | 2 | 11,520,000 |
| Square | 8 | 138 | 6 | 6,513,984 |
| Addmm bias | 4 | 192 | 1 | 5,529,600 |

Linear bias leads by both volume and affected paths. Whisper and
Qwen2-Audio encoders account for 491,520,000 elements each. Decode
accounts for 7,033,856. Softplus leads by traced frequency and includes
recurrent updates. RWKV contributes 11,796,480 in-place divisions.
Some routing paths also divide in place. The 68 top-k nodes on 37
paths and five searchsorted nodes on three paths remain opaque.
The locked build also exposes one scaled batched add-matrix product.

Matched SDPA covers 156 and 158 paths respectively. Explicit softmax
appears 57 and 54 times. Keep the SDPA matrix subtotal within the
original GraphIR total and its dense softmax reference separate.
Both builds counted 122 LayerNorm nodes and 131 explicit sine nodes.
The four complex polar nodes and 20 complex multiply nodes on rotary
paths remain gaps. Expanding the visible sign changes gives 152,606,944
on both builds. No internal arithmetic was assigned to an opaque kernel.

For each environment use a fresh local directory and the two offline
Hub caches from [P73](#p73-generative-cohort). Both batches must still
return 1 with the original failure rows. Graph inputs can contain local
paths. Keep them private. To compare versions on identical inputs, use
the current test driver with the pre-change Python package from T322.

```sh
export HF_HUB_OFFLINE=1
run=$(mktemp -d)
export TRACER_AUDIT_GRAPHS="$run/graphs"
python tests/evidence_conformance.py "$BIN" "$run/base"
HF_HUB_CACHE="$FIRST_CACHE" python tests/generative_cohort.py "$BIN" "$run/first" > "$run/first.json" || test "$?" = 1
HF_HUB_CACHE="$SECOND_CACHE" python tests/generative_cohort.py "$BIN" "$run/second" --expansion > "$run/second.json" || test "$?" = 1
git archive 76b48e1 src | tar -x -C "$run"
for version in before after
do
  package="$PWD/src"
  if test "$version" = before
  then
    package="$run/src"
  fi
  PYTHONPATH="$package" python tests/operator_gaps.py "$BIN" "$run/graphs" \
    "$run/base" "$run/first" "$run/second" > "$run/$version.json"
done
```

The [audit](../tests/operator_gaps.py) checks the pinned sets and
re-exports the saved inputs before scoring them. Compare the evidence
digest within a build. Six audit controls cover matched and altered
SDPA, an unknown positive counter, missing or duplicate evidence and
invalid volumes. Both builds passed 239 focused tests, Ruff and Pyright.
The native and standalone readers agreed on the original reports.

### T324 design

For the largest measured gap, accept a single ATen linear operation in
either granularity. Require three operands, a matching floating dtype,
a two-dimensional weight, a one-dimensional bias, a positive repeat
and the exact existing matrix-only counter. Reproduce the output on
meta before counting one addition per element. Skip bias-free pairs.
Reject collapsed groups, other kernels, incomplete observations and
counters already including extra work. Keep elementwise, SDPA and both
public formats unchanged.

Use a CPU linear pair with an explicit addition to expose double counts.
For Qwen2 with three blocks, width 64 and two 16-channel KV heads,
only Q, K and V add bias. Expect 384 additions per input token.
Compare eager CPU projections, folded expansion and direct enumeration
in both modes. Check every counted projection against input positions
and bias length and compare native evidence and reader output to P93.

### T324 results

Both environments initially missed the biased projection in both
granularities. A CPU pair with `[2,4,3]` inputs and five output channels
gave 40 additions for the explicit branch alone. The corrected report
gives 80. Its elementwise subset stays at 40 and the matrix count at
480 FLOPs. A counter including 40 extra FLOPs, a multi-operation group,
a swapped output shape or missing attributes all yield unknown.

Run `python -m pytest -q tests/test_operator_work.py -k linear_bias`.
On CPU the three-block Qwen2 reference checked nine biased outputs
against matrix products plus the bias vectors. Folded and full-depth
graphs gave 6,144 additions for two eight-token prompts and 384 for
one decode step after 13 cached tokens. Both builds passed all six new
cases and 250 focused tests. Ruff and Pyright passed.

The [T323 replay](#t323-results) produced the following totals on the
same inputs. All 238 biased nodes matched the independent input
position count times the bias length. This recovered 1,155,220,139
prefill and 7,033,856 decode additions on each build.

| Expanded scalar FLOPs | Before | After |
| --- | ---: | ---: |
| 5.26.0 | 14,768,099,586 | 15,930,353,581 |
| 5.28.0.dev0 | 14,767,968,642 | 15,930,222,637 |

On both builds the 21,049,720,482,944 recorded matrix FLOPs, all
special-function and comparison counts, SDPA references and other
operator rows were unchanged. Each of the 101 native re-exports
matched P93. Python and Rust readers agreed on all 69 captured
decode profiles. No public fields changed. The remaining 658 candidate
nodes cover 208,268,224 output elements on 64 paths, excluding opaque
kernels. All 179 traces retain partial coverage.

## P103 Integrated verification

### T325 design

Compare the completed P94–P102 work to P93 at `fcc5af8`. Use the
frozen environment and the local Transformers checkout in separate
processes with independent Cargo targets. Run the offline CI commands,
both cohorts, mutation gates, paired headers, component controls,
reader comparisons and inter-build drift checks. Bind each additional
result to its source and scope. Check class and backend equivalence
before considering any change to strict eligibility. Review public
fields independently of the Python arithmetic and scoring diagnostics.

Require the same P93 identities, modes, failure stages and denominator.
Expect the new per-source breakdown in the mutation scores and the
linear bias changes in the conformance diagnostic. Compare the remaining
keys and all original reports exactly. A different observation must be
explained before closing the plan. No publication is part of this run.

### T325 results

On 2026-12-24 the local qualification ran with Python 3.12.9 and
PyTorch 2.15.0. The lock used Transformers 5.26.0. The second process
loaded 5.28.0.dev0 from the clean local checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. The [CI](../.github/workflows/ci.yml)
checks ran locally with the [offline conformance](#model-evidence-v1-conformance),
[batches](#p73-generative-cohort), [mutation gates](#p82-expansion-mutation-gate)
and [operator comparison](#t323-results). The lock check covered 68
packages after refreshing the editable project metadata. No online
snapshot refresh, weight payload or downloaded implementation was used.

| Gate | Locked | Local checkout |
| --- | ---: | ---: |
| Python tests passed | 985 | 985 |
| Additional generation component checks passed | 4 | 4 |
| Reviewed warnings across eight tests | 19 | 19 |
| Pyright files without errors or warnings | 47 | 47 |
| Rust tests without default features | 48 | 48 |
| Rust tests with CLI features | 88 | 88 |
| Standalone reader tests | 2 | 2 |
| Extracted crate tests plus reader tests | 48 + 2 | 48 + 2 |
| Byte-identical P93 reports | 101/101 | 101/101 |
| Original traces with partial compute coverage | 179/179 | 179/179 |

Ruff lint and formatting passed on 71 files. Rustfmt, all three Clippy
configurations, wasm32, tab and production unwrap/expect checks passed.
After sorting the tensor attribute names, every warning matched the
P93 message and originating test. No filters changed.

Both batch commands exited 1. The first retained 15/19 public passes
and one gated skip for Llama-3.1-8B-Instruct. The second retained 54/56.
The combined strict result is **69/75**. Each success has captured
identity, exact class, eight-token prefill, one token after 13 cached
tokens and an independent full official parameter inventory. The 25
earlier generative inputs have different scopes. They are outside this
denominator. All batch rows, including failures, match P93 within
each build.

#### Six remaining pins by source

Each release revision and raw config digest matched the original
manifests. The table separates storage metadata from execution.
Header entries include auxiliary tensors where applicable. The
parameter column counts unique logical elements. The two OCR-family
inventories were checked independently. The stage pair gives the
lock first and the checkout second.

| Pin | Strict stage | Matched header entries | Parameters | Execution and class review |
| --- | --- | ---: | ---: | --- |
| [DeepSeek-V4.1-Flash](#t311-v41-flash-physical-and-logical-inventories) | mapping / mapping | 96,085 | 763,205,315,794 | All 64 inference arguments matched the model config. The 48 shards include packed experts and scales. Five local vision, history and DSpark paths leave the declared DeepseekV41ForCausalLM parent and its kernels unverified. |
| [Phi-3.5-MoE-instruct](#t314-results) | replay / replay | 1,957 | 41,873,153,344 | The 17-shard inventory matches after unpacking expert banks. The release selects PhiMoEForCausalLM. The built-in PhimoeForCausalLM uses short factors at length 4,097 where the author code selects long ones. Relabeling changes the config digest. |
| [DeepSeek-OCR](#t317-results) | mapping / official_config | 2,710 | 3,336,106,240 | The pinned DeepseekOCRForCausalLM declaration and local ParentReplay differ. The local 277-token image prompt and direct decode matched 12 of 17 declarations with five unknowns. |
| [Unlimited-SVG](#t317-results) | mapping / official_config | 2,710 | 3,336,106,240 | UnlimitedSVGForCausalLM is primary even though OCR appears second. The local 1,061-token image prompt and decode also matched 12 of 17 with five unknowns. The source build rejected the vision subconfig for both releases. |
| [xLSTM-7b](#t319-results) | official_config / official_config | 483 | 6,865,424,896 | The task name matches xLSTMForCausalLM. The control replaces three requested Triton kernels and uses local identity. The native fixed state is 134,480,896 bytes. |
| [OpenELM-270M](#t321-results) | mapping / mapping | 130 | 271,527,168 | The local decoder reproduces the 16-layer schedule and both cache paths. Its native report has no resolved OpenELMForCausalLM class or captured config identity. |

The pinned [V4.1 component checks](#t310-offline-v41-component-evidence)
and OCR/SVG graph documents carry release metadata. Their executed
classes remain local. The Phi built-in control uses its own digest.
xLSTM and OpenELM have weak local identities. None of these results
establishes equivalence to the original request. The separate ten
control documents contain 19 partial traces. Their counts do not
enter the 101 reports or the 179 paths above.

#### Drift and reader compatibility

The two [mutation outputs](#t322-results) matched P101 byte for byte.
Removing the new coverage breakdown reproduced P93. All 1,059 comparable
positions became mismatches when changed and unknown when removed.
The 603 gaps and four independently proven inactive positions remain
visible. Both builds detected 69 conflicting rotary bases, 110 swapped
attention fields, 182 substitutions preserving total width and 13
reordered schedules.

The 31-path conformance diagnostic gained 113 counted rows, 3,180,203
traced and 55,419,563 expanded bias additions in each environment.
Every other pre-existing conformance measure matched P93. Running
the T322 and current packages on fresh captures reproduced both
[T324 totals](#t324-results). All seven cached snapshots and the
original paired Qwen2.5 report also matched P93.

Across builds the same ten original measurement differences remain
on BART, BLOOM, GPT-Neo and Qwen4. The eight batch differences are
activation byte counts on DeepSeek-V3.2 and Nemotron Nano. The two
cached differences are Qwen4 activation counts. The separate effective
UMT5 comparison again exited 1 solely on `/identity/config_sha256`.
No fields, components or modes were gained or lost.

The generated GraphIR JSON schema matched P93 in each environment.
The Model Evidence schema file also matched byte for byte. The
existing rotary settings map now preserves both LongRoPE magnitudes.
Phi expert geometry and the E8M0 dtype mapping use existing fields.
The arithmetic and mutation reports are separate Python diagnostics.
No public version changed.

For an independent reader check, extract `rust` from `fcc5af8` with
`git archive`, use the same Cargo dependency lock and build the
`read_evidence` example with no default features in a separate target.
Both old and current Rust readers accepted 121 documents per build
with `--validate-only`. These comprise the 101 original and batch
reports, seven cached snapshots, three paired native reports and
ten control documents. Both readers agreed with the Python decode
reader on all 69 captured profiles. The current readers also accepted
the previous reports and retained the negative controls.

An isolated wheel run used an empty Hub cache and rejected Python
DNS and socket connections. It reproduced the five local or native
control summaries and seven documents, the V4.1 checkpoint inventory
and three Phi boundary documents from the previous phases. Across
builds, removing only the Transformers version from provenance gave
identical results for all ten control documents and all three paired
documents. The checks exercise selected metadata, local graphs and
synthetic CPU examples. They do not test learned values or GPU kernels.

## P104 Compare untested configuration keys

### Design and acceptance checks

At P103, [T322](#t322-results) lists five literal declarations without
a comparison. The frozen graphs contain the relevant projections for
Qwen4 and Granite. The two installed RWKV classes map one additional
key. Keep the 98 components, 1,666 positions and four inactive controls
fixed. Require a mismatch on a changed observation and unknown on
removal for every additional comparison. Compare the effective scope
of each key with the installed source in both builds. Do not infer
missing declarations from a graph or count an unused key as a match.

1. **T326**. Both builds label every Qwen4 text layer dense when given
   one expert or a legacy all-dense `mlp_layer_types` list. The
   [decoder](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
   always builds the routed bank and a single gated shared branch.
   Fix the folding choice and reuse the gated projection checks.
   Require the full stack, router inventory, gate and both directions
   of each projection. Compare only the two text widths. With 40 blocks,
   hidden size 2,048, 256 experts and both widths 512, expect
   32,212,254,720 routed, 20,971,520 router and 125,911,040 shared
   elements. Test unequal widths, missing projections, incorrect
   schedules, and a sibling vision declaration.
2. **T327**. The [Granite Hybrid decoder](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/granitemoehybrid/modeling_granitemoehybrid.py)
   keeps a shared MLP when routing is disabled. Compare its width
   independently of the existing FFN config observation. Require
   matching fused input and output shapes on every representative,
   explicit zero routed and router buckets, no routed projection and
   exact shared totals across modes. For Micro expect 40 × 3 ×
   2,048 × 8,192 = 2,013,265,920. Leave the routed width absent.
   Preserve Tiny and require a missing or transposed projection to
   lose the derived fields. Both shared counts remain derived only.
3. **T328**. Compare the [RWKV config](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/rwkv/configuration_rwkv.py)
   single-forward position limit through its native alias. Exercise
   conflicts, omitted keys, invalid values and a non-RWKV control.
   Check the Qwen3 MoE zero-width literal against the actual block.
   Keep it unscored if changing it leaves the complete module inventory
   unchanged and the class does not read the key.
4. **T329**. Raise the two mutation floors by the verified increments.
   Replay both offline batches and the conformance set on both builds,
   compare the original and current native documents by field, validate
   reader compatibility, and report every remaining untested literal.
   Reconcile the old and new scores, including the two observations
   of one Granite declaration. No new protocol field, class override,
   model promotion, or change to the 75-model denominator is planned.

### T326 results

The two builds initially failed five Python cases and the Rust projection
check. The full meta model kept a routed expert in every block with one
expert and with an unrelated dense schedule. Both folded and unfolded
plans now agree on all 40 positions. The pinned text model matched all
three predicted parameter buckets and both widths. The gated branch
count is derived. An unrelated dense width is ignored.

Run `python -m pytest -q tests/test_config.py tests/test_verify.py
tests/test_upstream.py -k qwen4` and `cargo test --offline
--manifest-path rust/Cargo.toml --features cli --test evidence expert_geometry`.
The unequal-width Rust control gave 32 routed and 96 shared channels.
Hiding a gate, up or down projection or moving router parameters to
another bucket suppressed the result. Re-exporting the original
Qwen4 graph added exactly three derived values with source pointers.
All 18 declared checks matched and all 16 eligible removals were
unknown. Both builds passed 410 focused Python cases, four Rust
geometry tests, Ruff, Pyright and Clippy.

### T327 results

Before the change, the native Micro export omitted the shared width
and the full inventory check accepted a wrong value of 48 for an
80-channel control. The corrected export requires a uniform shared
projection pair, the complete stack and matching parameter totals.
Both the input and output transpose controls lose the observation
even when only decode changes. Missing inventory buckets, a hidden
projection, an unexpected routed weight and a one-element transfer
to another parameter bucket also suppress the derived measurements.

Run `python -m pytest -q tests/test_config.py tests/test_verify.py
tests/test_generative_cohort.py -k "granite or expert or inventory or inactive or mutation"`
and the [geometry tests](#t326-results). Both builds passed 65 Python
checks and five Rust tests, Ruff, Pyright and Clippy. The offline
expansion replay matched the entire independent inventory for both
Granite 4.0 Hybrid pins. Tiny remained byte-identical to P103.
Micro gained one shared MLP with 8,192 channels, backed by 2,013,265,920
parameters. The FFN and shared projection observations each detected
a changed value and returned unknown after removal. They share one
configuration key. No routed width was supplied.

### T328 results

RWKV previously returned unknown for a supplied `context_length`.
A stray `seq_length=7` also claimed credit for a framework default
of 1,024. Both builds now recognize the single-forward alias and
preserve the default when the alias is absent. Both alias spellings
reject nulls, lists, booleans and nonpositive limits. A conflict
is visible in the comparator and fails loading. The offline
`RWKV/rwkv-4-169m-pile` document matched P103 byte for byte. Its
1,024-position claim passed, a modification failed and a removal
returned unknown. No bound on recurrent generation was inferred.

The [Qwen3 MoE block](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)
constructs a gate and routed experts. On the pinned
`Qwen/Qwen3-Coder-480B-A35B-Instruct` config, remove
`shared_expert_intermediate_size`, then repeat with zero and 512.
Construct each official causal class on meta. All three variants
had the same 875 named modules and 685 named parameters by name,
shape and dtype, totaling 480,154,875,392 elements. Increasing
`moe_intermediate_size` by one changed the inventory. Keep the
unused zero literal visible without scoring it as an agreement.

Run `python -m pytest -q tests/test_verify.py tests/test_config.py
tests/test_generative_cohort.py tests/test_meta_loader.py -k
"rwkv or expert or inventory or alias or qwen or declaration"`.
Eight RWKV checks failed before the fix. Both builds passed all 140
focused cases after the change. Ruff and Pyright passed.

### T329 results

Compare with P103 at `f5eb5e9` using the [two offline batches](#p73-generative-cohort),
[mutation commands](#p82-expansion-mutation-gate) and [saved graph replay](#t323-results).
The local checkout remained at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
Both builds produced identical scores for each cohort. The gates now
require the observed, changed and removed outcomes for each Qwen4
width, the RWKV limit and both Granite shared widths. Keeping the
aggregate score constant while removing a required outcome failed
the new checks. Both prior score files failed the raised floors.

| Cohort | Components | Positions | P103 matched | P104 matched | No comparable reference | Inactive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original and first batch | 44 | 748 | 460 | 463 | 285 | 0 |
| Second batch | 54 | 918 | 599 | 600 | 314 | 4 |
| Total | 98 | 1,666 | 1,059 | 1,063 | 599 | 4 |

All 1,063 matched observations returned mismatch after a change and
unknown after removal. Four more positions are now comparable.
Granite's configuration and shared projection checks use the same
declaration. The five former gaps with nonzero inventories became
three width comparisons and two derived shared counts. The RWKV limit
accounts for the fourth comparison. The remaining 599 positions include
389 zero inventories, 73 missing declarations, 57 graph schedules,
40 derived values, 27 effective settings, 12 framework defaults
and one config observation. The only untested literal in the scoped
key audit is the [Qwen3-Coder setting](#t328-results).

Within each build, 99 of the 101 reports matched P103 byte for byte.
The Qwen4 text and Granite Micro reports added exactly five measurements
with their source pointers. The original conformance set gained two
matches and two removal checks, reaching 325 and 268. The separate
seven-snapshot replay added the same three Qwen4 measurements and
preserved the other six documents. The audit digest changed with
the report bytes. Recomputing it from the sorted groups left every
operator row and total identical on 179 partially measured paths.

The historical P93 reader and the current Rust reader accepted all
101 exports in both environments. Both agreed with the Python reader
on the 69 captured decode profiles. The previous reports remain valid.
Requiring the new projection fields in strict mode identifies exactly
the missing fields on the older reports. Both schemas are unchanged.

The first batch retained 15/19 public passes and one gated exclusion.
The second retained 54/56. Both commands exited 1 with identical rows
to the respective P103 builds. The [same six inputs](#six-remaining-pins-by-source)
remain outside the 69 strict successes. All inter-build differences
matched P103, including the effective UMT5 config digest difference.
No weight payload, remote model code or downstream repository was used.

Python 3.12.9 and PyTorch 2.15.0 ran with Transformers 5.26.0 and
5.28.0.dev0. Each environment passed 1,003 Python tests, four extra
generation checks and Pyright on 47 files. The 19 reviewed warnings
matched P103 across eight tests. Ruff lint and formatting passed.
Each Rust run passed 48 no-default tests, 90 CLI-feature tests, two
reader tests and the 48 plus two packaged checks outside the checkout.
Rustfmt, three Clippy configurations, wasm32, tab and production
unwrap/expect checks passed.

## P105–P112 Verification depth

### Design and acceptance

At P104, all 138 traces in the 69 passing public reports have
`weights.status=absent`. The [sharded controls](#t312-paired-sharded-controls)
already cover two of those exact releases. In both cases the captured
and archived text components match after excluding only trace weights.
The archive lacks a captured revision. The [source guard](../src/llm_dag_tracer/repo_probe.py)
correctly rejects treating a local directory as the captured Hub source.
Keep that guard and the existing public formats. Use the two documents
as separate inputs to an offline audit, without altering a capture or
making the original batch depend on checkpoint availability.

1. **P105**. Freeze the P104 population using both manifests and the
   existing exclusion sets. Require the exact successful reports, native
   validation, declared raw identity, class, text component and the two
   batch-one profiles (prefill 8, decode 1 after 13). Count per-mode
   weight states including absence. Keep the six unresolved pins and
   the gated exclusion visible. Pair Qwen3-30B-A3B and Bamba-9B with
   independently pinned archived replays. Recheck configs, versions,
   inventories from the full official meta classes, index and shard
   digests, header totals and both modes. Separate trace dtype, stored
   dtype, archived direct layouts and matched inventory. Reject stale,
   missing, duplicate and cross-model inputs. Keep 67 unpaired models.
2. **P106**. Verify the conversion of the 96 Qwen3 expert banks across
   48 layers against all 18,432 stored matrices. Bind folded graph names,
   bank axes, expert indices, dtypes and byte spans to the actual headers.
   Check a late transpose, substitution, missing key and unsupported
   layout. Show converted geometry separately from direct native shape
   coverage. Retain the independent full-depth inventory and Bamba
   control. No weight values or learned equivalence can be inferred.
3. **P107**. Of 599 positions without a comparable declaration, 57
   schedules come from the graph and 27 from effective config. Compare
   per-position module structure against full official stacks, including
   hybrid and MoE transitions, then test order and folding mutations.
   Preserve unknowns for semantics that module structure cannot prove.
4. **P108**. A single offset cannot establish a cache slope. Measure
   multiple offsets and a family-specific boundary with official meta
   or tiny CPU references. Separate growing K/V, fixed state, windowing
   and cache replacement. Reject off-by-one and changed-state controls.
5. **P109**. Reassess the [six outstanding models](#six-remaining-pins-by-source)
   against pinned papers, inference code, model files and the framework.
   Start with V4.1 parent interfaces and Phi LongRoPE, then the two
   vision parents, xLSTM and OpenELM. Re-run the original strict check
   before counting any new success. Keep custom replays separately scored.
6. **P110**. The 175 Conv1d bias candidates span 71,771,392 expanded
   output elements. Count once only with proven shapes and matrix work.
   Re-rank remaining arithmetic on the saved graphs. Compare independent
   formulas, tiny CPU references and folded traces. No data-dependent
   exact counts or automatic promotion to complete coverage.
7. **P111**. Reconcile encoder, projection, token expansion, decoder
   and task heads on a pinned multimodal parent at two input sizes.
   Check aliases, missing children and boundary mutations. Do not sum
   overlapping children or generalize a component pass to its parent.
8. **P112**. Compare with P104 on both dependency builds. Require the
   original public denominator, field mutation gates, source exclusions,
   legacy readers and the 101 exports. Record changes on 179 paths,
   accepted warnings, new controls and limitations. Separate any extra
   probes from those totals. No merge, push, tag or release.

Run each engine change first against a failing case, then on the
locked and local Transformers builds. Keep the scope generative. Revisit
schema changes only when a verified result cannot be conveyed without
ambiguity using existing evidence plus the independent comparison.

### T330 results

Use the two report directories from the [original batches](#p73-generative-cohort)
with their corresponding binary. The command reads the saved documents
only. It checks cohort membership and native validation without rerunning
the official model or granting a fresh strict pass.

```sh
HF_HUB_OFFLINE=1 python tests/checkpoint_cohort.py "$BIN" "$FIRST/reports" "$SECOND/reports" > "$OUT/native.json"
```

Both P104 builds yielded identical JSON. Each of 69 prefill and 69
decode observations was `absent`. The six unresolved public pins remain
in the denominator of 75. One gated pin is listed outside it. Tests
rejected substitutions of identity, task, profile, filename and missing
or duplicate modes. Each build passed 74 focused tests, Ruff and Pyright.
Reusing the same membership check in the operator audit reproduced the
P104 output byte for byte on all 101 reports and 179 paths.

### T331 results

First run the [offline paired replay](#t312-paired-sharded-controls) in
the same environment as the captures. Then run the original audit with
the extra directory.

```sh
HF_HUB_OFFLINE=1 python tests/checkpoint_cohort.py "$BIN" "$FIRST/reports" "$SECOND/reports" --paired "$OUT/paired" > "$OUT/checkpoints.json"
```

Each build produced the same audit. Removing the two `archive` entries
reproduces T330. The other 67 captures lack a paired archive here.
The original identity, native status and independent archived layout
remain separate. Both comparisons include a new full meta inventory
and require identical component observations except for weights.

| Archive | Storage | Trace | Stored tensors | Bytes | Direct names per mode |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3-30B-A3B | BF16 | BF16 | 18,867 | 61,064,245,248 | 435/531 |
| Bamba-9B | FP16 | FP32 | 407 | 19,560,470,784 | 407/407 |

The Python comparator previously accepted changed storage claims with
an unchanged digest. Given pinned headers it now recomputes physical
bytes, tensor count, element count and dtype groups. It checks supplied
totals only for full shard observations. The physical count includes
stored aliases and auxiliary tensors. The unique count retains its
independent inventory requirements. No GraphIR or Model Evidence field
changed.

Changing both Bamba storage rows to BF16 without changing their digests
passed native document validation and failed the new comparison at
`text/decode/dtype_breakdown`. The clean 20-shard pair passed on
Transformers 5.26.0 and 5.28.0.dev0. Four paired artifacts matched
P103. The Phi inventory added only a BF16 group for all 1,957 tensors.
Both builds passed 310 focused tests, Ruff and Pyright.

### T332 conversion check

At P105, a direct match is impossible because one GraphIR weight can
correspond to 256 different matrices in the checkpoint. For the
unquantized all-routed Qwen3 causal layout, the pinned
[Transformers conversion](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py#L1560)
stacks experts on axis 0, then concatenates gate and up along axis 1.
Each group of 128 experts has two banks with shapes [128,1536,2048]
and [128,2048,768]. A [2048,768] matrix in an up slot must fail
even though its element count is unchanged.

Add a geometry-only comparison in the existing verifier. Check the
original layer partition, both representative banks and the exact set
of physical expert names, including projection order by name. Compare
bank elements and byte counts against the routed bucket and every
header span. Restrict the check to the observed uniform floating layout.
Compare storage and tracing dtypes separately and reject quantization.
T333 binds the inputs to the authenticated archive and re-exported
graphs. Neither step can detect swapped learned values in identically
shaped matrices. Keep direct shape coverage unchanged.

### T332 results

Run `HF_HUB_OFFLINE=1 python -m pytest -q tests/test_sharded_headers.py -k qwen3_moe_layout`.
The local prefill graph used one representative for 48 layers. Both
builds reconciled all 18,432 BF16 expert matrices with the 96 banks,
28,991,029,248 routed elements and 57,982,058,496 stored bytes. A late
axis swap, missing or extra key, expert 128 replacing 127, an FP16
substitution and a shortened span each located the affected matrix.
Graph mutations included a repeated layer, absent or duplicate bank,
stale routed total and unsupported layouts. A boolean sparse step
initially passed integer equality and is now rejected.

An independent two-layer CPU control stacked four FP16 experts per
layer, concatenated gate and up and compared the results with an
unfolded FP32 graph. Storage remained 24,576 bytes. These checks leave
native weight statuses intact. Both environments passed 275 focused
tests, Ruff and Pyright.

### T333 pairing and replay

Use the optional graph directory saved by T323. Require byte-identical
re-export of each original capture before loading its two graphs. Read
the indexed archives with their manifest digests. Recompute direct
coverage on graph copies, then reconcile the converted Qwen3 banks
against the residual counts for names, elements, tensors and bytes.
Bamba must reconcile with zero converted banks. Reject a falsified
coverage subtotal, even when both archived modes agree. Compare the
two graph modes and store a single conversion result per model to
avoid counting the same stored weights twice.

### T333 results

Use the [saved inputs](#t323-results) and the paired command from T331.

```sh
HF_HUB_OFFLINE=1 python tests/checkpoint_cohort.py "$BIN" "$FIRST/reports" "$SECOND/reports" --paired "$OUT/paired" --graphs "$TRACER_AUDIT_GRAPHS" > "$OUT/layouts.json"
```

The two JSON results matched byte for byte. Both Qwen3 traces gave
435 direct names plus 96 converted banks. The direct 1,541,093,376
elements and the 28,991,029,248 routed elements sum to the independently
verified 30,532,122,624. The 435 direct tensors and 18,432 separate
expert matrices reconcile with all 18,867 headers. The archived native
status stays `unverified_layout` and the original capture stays `absent`.
Bamba retained 407 direct names, zero conversions and an archived
`complete` status in both modes. Removing the replay and conversion
fields reproduced T331.

Both environments rejected a one-element increase in the direct subtotal
in **both** Qwen3 traces, despite successful document validation.
Deleting one saved graph also failed. The P93 and current Rust readers
accepted the 101 original documents plus the three native paired exports.
Both readers agreed with Python on all 69 captured decode profiles in
each build. Both passed 90 focused Python tests and Pyright on 49 files.
Ruff lint and formatting passed. The public schemas did not change.

## P107 Full layer order and folding

### T334 design

On the P104 lock, all 69 passing releases exposed one full-depth
ModuleList. The stacks are `model.layers`, `backbone.layers`,
`rwkv.blocks` or `transformer.h`. All 2,770 original positions matched
the names and axes of their prefill representative parameters. Current
batch checks compare global counts and selected local projections.
They do not detect a transpose in a late dense attention block or a
permutation of different blocks with unchanged aggregate counts.

Check the one-stack causal graphs in both modes. Derive equivalence
classes from the full meta model using relative submodule names and
classes, per-module window and rotary attributes and parameter shapes.
Only folded graphs use first-occurrence numbering. Require the exact
original partition and match each representative's parameter axes to
each corresponding block. Include a same-size transpose, changed
routing schedule, ambiguous stack and unfolded control. Do not infer
the attention mask from matching projection shapes.

### T335 initial observations

The locked graphs label all twelve RWKV positions as full attention
(including a first-block suffix). The [official implementation](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/rwkv/modeling_rwkv.py#L270)
calls recurrent linear attention. Phi-3-medium-4k and Phi-4-mini plus
all three StarCoder2 pins select a sliding mask using a non-null
`sliding_window` in both installed implementations, yet report full
attention. Eight Qwen2 pins and one Qwen2 MoE pin explicitly disable
that window. Preserve the distinction. Test the mask
choice against the official forward path. A window longer than a
sample prompt does not imply the prompt was truncated.
Separate independently supported labels from graph-only observations
in the two-batch audit. Retain config comparison scores separately.

### T334 results

Using the [saved graph replay](#t323-results), each environment
matched all 69 full-depth official causal classes to both modes.
There were 2,770 logical layers, 90 distinct signatures summed per
model, and 164 traced representatives summed per mode. The unfolded
Zamba model accounts for the 74 extra positions. Its 76 layers
remain distinct even though they have only two module signatures.
Parameter names and shapes matched in all four observed stack paths.

The regular batch now checks both graphs before writing evidence.
Run `python -m pytest -q tests/test_generative_cohort.py -k full_layer_structure`
to reproduce the folded Qwen2, alternating Qwen3 MoE, folded LFM2
and unfolded LFM2 controls. The verifier detected a transposed final
key projection, changed module order, swapped representative members,
wrong repeat count and an ambiguous second stack. Both builds passed
231 focused tests, Ruff and Pyright.

### T335 results

The [two batches](#p73-generative-cohort) now include a
`layer_structure` result on each success. The first and second batches
retained 15 and 54 passes. All 2,770 positions passed the independent
structural checks. The separate semantic checks use recognized module
types or an official mask branch tested on CPU. They confirmed 224 of
717 labels in the first batch and 945 of 2,053 in the second. The
remaining 1,601 labels are observations without that independent check.
No config mutation score changed.

For each verified position, compare its block against a one-row list
with index zero using `tests/generative_cohort.py::layer_semantics`.
Both replacing the label and removing it failed at all 1,169 positions.
Swapping the first and last differing labels failed on all 12 mixed
schedules. On the saved prefill graphs, exchange the last members of
the first and last groups where possible, otherwise duplicate the first
member in the last position. `layer_structure` rejected all 19 swaps
and 50 duplicates. The full-depth model and the clean decode path
remained unchanged.

Run `python -m pytest -q tests/test_config.py tests/test_generative_cohort.py`.
Both environments passed 243 cases. For a six-token CPU input and a
three-token window, the final eager attention mask allowed only the
last three positions on Mistral, Mixtral, Phi-3 and StarCoder2. An
absent window and the disabled Qwen2 control allowed all six. Invalid
limits and conflicting layer lists were rejected. Ruff and Pyright passed.

Across all 101 reports, 93 matched P104 byte for byte. In the public
batches 174 labels now report sliding attention and twelve RWKV labels
report linear attention, retaining the first-layer distinction. The
original Mistral-7B-v0.1 and Phi-3-mini-4k each corrected 32 sliding
labels. Only these 250 layer types changed. All 179 operator paths
matched apart from the audit digest.

One subsequent cache check found that RWKV had returned an unchanged
13-position K/V pair. The old 73,728-byte growth claim must not be
used for sizing. T336 and T337 address state ownership and growth.

### T336 acceptance

An unchanged K/V pair currently passes the legacy wrapper test and
escaped the RWKV public replay. Check both members at the decode
boundary against the requested offset and the next token, including
batch, heads, width and dtype. Use the actual cache layer's retention
limit for sliding attention. Compare folded and full graphs to independent
full-depth prefill and incremental forwards on GQA and compressed MLA.
Use BF16 and FP32 and divide the observed byte deltas by batch size.
An unchanged, shifted or recast pair must fail with its layer index.

### T336 results

Run `python -m pytest -q tests/test_config.py tests/test_upstream.py -k 'cache or decode'`.
Both environments passed 53 cases with clean Ruff and Pyright checks.
Both dynamic and tuple interfaces originally accepted all seven corrupt
steps. Each now rejects an offset mismatch, stale or extra value, dtype
change and changed batch, head count or width. The RWKV fallback will
therefore fail closed until its state interface is bound in T337.

On four-layer Qwen3 the official per-layer delta was 64 elements per
sequence and on DeepSeek-V3 it was 24 (16 latent and eight rotary).
The respective full-depth increments were 1,024 and 384 bytes at FP32
and 512 and 192 bytes at BF16. Graph inputs and returned pairs matched
official steps 1→2 and 5→6 at FP32 batch two and 13→14 at BF16 batch
one, including folded representatives. These are tiny meta controls.

### T337 acceptance

The pinned 12-layer RWKV has hidden width 768, FP32 and a six-layer
rescale period. Its official forward reads five state planes, mutates
them and returns `state`. Represent each plane by indexed recurrent
slots per layer. Stack into private storage before the call. Keep the
full stack if folding would skip a periodic rescale. Require 184,320
fixed bytes per sequence, zero token growth and match CPU logits and
every state plane against official incremental inference. Check mixed
precision, ownership and immutable inputs. Compare sliding and full
attention at the same offsets on either side of saturation. Check
replacement cache objects, unchanged saturated inputs and altered
fixed states. Replay both public batches and the independent readers.

### T337 additional fixed-state checks

The independent full model returned FP32 recurrent states for all 76
Zamba and 64 Falcon-Mamba layers. The P107 graphs lacked both sets.
Two Granite Hybrid pins and one Nemotron-H pin exposed BF16 state
where official prefill returned FP32. Check actual state owners,
shapes and dtypes at both sides of an official step independently of
the trace wrapper and reconcile byte counts. Include a BF16 Bamba
control, since the public FP32 capture cannot distinguish this fault.

### T337 results

Both public batches now run `check_cache_step` after the independent
model inventory and layer map. Reuse the T335 replay commands.
The full causal class takes 13 tokens and one incremental token with
the graph's requested dtype on meta. Compare inputs before advancing
the official cache because it mutates in place. Check returned slots
against every mapped original layer, including hybrid layers with
both K/V and fixed state. The runtime check measures geometry, not
pretrained values. A differently named cache format or another
indexed state requires an explicit reference before inclusion.

On each build the 69 successful replays covered 2,770 original layers.
Of these models 63 had token-growing storage, 16 had fixed state and
ten had both. The new check independently rejected all six affected
P107 graphs at layer zero. All six passed after the corrections below.
Values are bytes per sequence at the pinned runtime dtype.

| Model | P107 fixed | T337 fixed | T337 bytes per token |
| --- | ---: | ---: | ---: |
| RWKV-4-169m-pile | 0 | 184,320 | 0 |
| Zamba-7B-v1 | 4,513,792 | 40,624,128 | 386,048 |
| Falcon-Mamba-7B | 4,194,304 | 37,748,736 | 0 |
| Granite-4.0-H-Tiny | 29,270,016 | 57,581,568 | 8,192 |
| Granite-4.0-H-Micro | 39,002,112 | 76,750,848 | 8,192 |
| Nemotron-Nano-9B-v2 | 73,433,088 | 144,211,968 | 16,384 |

RWKV formerly claimed 73,728 bytes per token. The new graph contains
60 state inputs and 60 state outputs. Both traces retain divisions at
blocks six and twelve. Small four-layer CPU tests matched all updated
states and logits at FP32 and BF16 with batch two. Inputs were preserved.
The two shift planes follow the runtime dtype. The three recurrent
accumulators stay FP32. With scaling disabled the two representatives
still produce the correct expanded byte count.

In a two-layer Qwen3 control with a four-token window, offsets
1, 2, 3, 4 and 9 retained at most three positions on the sliding layer
while the full layer kept growing. The summary reports the unclipped
per-token rate. The boundary checks accepted a replacement cache
and rejected the original unchanged pair even at saturation. The
BF16 Bamba control also confirmed FP32 recurrence. These measurements
cover the installed PyTorch reference paths. Fused kernels may use
different layouts.

For each saved public decode graph, change the last returned state's
dtype, then restore it and append `_99` to the last input state's
owner. On a clean copy increment the cache offset by one for the 63
growing models or the fixed byte count by one for the six fixed-only
models. The full model rejected all 207 changes per build. Each of
the 69 original GraphIR cache summaries matched its native evidence
export. The original six strict failures are separate from the six
successful replays with corrected cache measurements.

The first batch retained 15 passes in 19 accessible releases, plus
one gated exclusion. The second retained 54 passes in 56. The 32
original reports and 63 public captures were byte-identical to P107.
All six changed captures preserved parameters and layer types. RWKV
now has twelve direct layers instead of two folded representatives.
The 179 paths retained 21,049,720,482,944 recorded FLOPs. Separately
the explicit scalar subtotal gained 13,824 operations per build, matching
two divisions of width 768 at eight prefill and one decode positions.
Arithmetic coverage remains partial. Field and mutation scores and the
paired checkpoint audit matched P107 and P106 respectively. The P93
and current Rust readers validated 104 documents and agreed with
Python on all 69 decode profiles in both environments.

Run `python tests/check_warnings.py -q -rs`. Transformers 5.26.0 and
5.28.0.dev0 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8` each
passed 1,107 tests under Torch 2.15.0. The same eight P104 cases
produced all 19 reviewed warnings. Ruff passed and both Pyright runs
reported zero errors or warnings across 49 files.

### T338 acceptance

The DeepSeek component checker compares output shapes but accepts
a changed DSpark boundary, an invalid cache window, a different
routing history width and recast logits. Check ordered input and
output signatures for the five existing local paths. Derive shapes
from the release and the fixed prompt. Compare the author's parent
and six kernel interfaces statically at the T304 and T306 hashes.
Do not import author files. For Phi compare actual release settings
through the maximum position, including reuse after a long request.
Keep the original class names and record both modes separately.

### T338 results

The pinned [parent](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L1186),
[kernel definitions](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/kernel.py)
and [Phi implementation](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/modeling_phimoe.py#L222)
matched the T304, T306 and T313 SHA-256 values. Parse as text with
`ast.parse`. For each imported kernel construct an `inspect.Signature`
from its declared parameters and defaults and bind the call's positional
and keyword nodes. All 15 sites bound. Adding an unknown keyword failed
at all 15. There were seven calls to `act_quant`, three to `fp4_act_quant`,
two to `sparse_attn` and one each to `fp4_gemm`, `fp8_gemm` and
`hc_split_sinkhorn`. This check covers static signatures only.

The inference parent is `Transformer`. Its forward consumes token IDs,
a start position and optional images and token types. It returns sampled
IDs, FP32 logits and concatenated pre-block features for DSpark. It
does not declare the requested `DeepseekV41ForCausalLM`. Both dependency
builds failed class mapping in both modes. The three local exports
remained byte-identical to P103. The checker now rejects a missing
backbone boundary, shortened window or history, wrong seed dtype and
recast logits. The earlier output-only check accepted a 40-boundary
input where 41 were required.

For Phi the original class failed resolution in both modes on both
builds. The CPU control used the actual release factors and magnitudes
in a single module at lengths 4,096, 4,097, 131,072 and 4,096 again.
Both long calls populated the long frequency buffer but returned
rotations different from the author's formula. Both short calls agreed.
The specialized tracer matched the installed implementation throughout.
No release received a strict pass. Both builds passed 121 tests in
`tests/test_deepseek_v41.py` and `tests/test_phimoe.py`, plus Ruff
and Pyright.

### T339 acceptance

Both OCR-family configs declare a vision subconfig named `vision`,
a projector type named `mlp_projector` and a head-first global view.
The local comparator does not locate changes to these keys. The two
authors actually concatenate crop features first in the tiled paths.
Keep these declarations separate from prompt observations. Reject
an empty image span, a displaced task, a missing insertion, and a
changed mask or image width even when the final logits still fit.

### T339 results

The two [OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/modeling_deepseekocr.py#L463)
and [SVG](https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/modeling_unlimitedsvg.py#L463)
sources each place local views before the global features and separator.
Both configs declare a 1,024-square resolution and a head-first view.
These declarations do not determine the runtime prompt order or
the SVG example size. The comparison now locates changes to seven
additional declarations, including the exact model types that select
the vision and projector subconfigs.

The original prefill and decode each failed at the missing
`deepseek_vl_v2` mapping on 5.26.0. The checkout recognized the root
and rejected the `vision` model type. Replacing this tower with a
different class would invalidate the pin. Neither path executed
remote code. The independent examples revalidated 2,710 stored
entries per release and reproduced both P103 evidence files byte
for byte on both builds. The local `ParentReplay` retains a separate
class identity. A second-position OCR declaration cannot select the
SVG task.

OCR and SVG reserved 273 and 1,057 positions respectively. For a
two-column tiled input both reserved 483. Four text tokens bring
the prefill lengths to 277, 1,061 and 487. The exported insertion
now requires one BF16 source matrix of width 1,280 and a broadcast
Boolean mask spanning exactly the text-plus-image sequence. A missing
node, empty image span, swapped primary class or changed input axis
failed independently.

Run the T317 offline commands. Both builds passed the 265 OCR and
verification tests and the edited files passed Ruff and Pyright.

### T340 acceptance

A native xLSTM graph currently accepts a different resolved class.
Changing a callable in the last block also escapes the kernel checks,
which only inspect names in the report. Require the declared and
executed local task and the actual inference bindings at every block.
Keep requested Triton kernels separate. Challenge the OpenELM custom
mapping and repeat both direct trace requests on all six release pins
using only their saved configs.

### T340 results

Trace each unedited, digest-checked pin directly with
`trace_model(repo, mode=mode, seq_len=8, cache_len=13, enrich=False)`
for both modes, even when the standard batch stops at configuration
or prefill. The two modes stopped at the same point for each release
on each build. All 24 direct attempts failed before a strict export.

| Release | 5.26.0 | 5.28.0.dev0 | Separate control |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | Unmapped root | Unmapped root | Five vision, history and draft paths, plus static signatures |
| Phi-3.5-MoE | Unsupported primary class | Unsupported primary class | Built-in class diverges at long positions |
| DeepSeek-OCR | Unmapped root | Rejected vision config | Local OCR prompt and direct step |
| Unlimited-SVG | Unmapped root | Rejected vision config | Local SVG prompt and direct step |
| xLSTM-7b | Rejected chunk kernel | Rejected chunk kernel | Native substitute kernels only |
| OpenELM-270M | Unmapped root | Unmapped root | Local full decoder and folded attention |

Both builds rejected the three xLSTM choices independently. The
requested values are `chunkwise--triton_xl_chunk`,
`native_sequence__triton` and `triton`. The control selects
`chunkwise--native_autograd`, `native_sequence__native` and `native`.
The native checker now examines the bound inference functions on
all 32 blocks, chunk size 64, BF16 autocast and FP32 recurrent state.
Changes to the last block, substituted classes and matching false
kernel labels in graph and report failed. The native class name
matches the release while the requested backend remains unverified.

OpenELM selects custom code through `AutoConfig` and
`AutoModelForCausalLM`. Replacing the latter with the replay class
or removing the mapping failed the pin check. Neither author module
was loaded. The two offline examples matched 483 and 130 entries
respectively and reproduced their P103 exports on both builds.
See the [six inventories](#six-remaining-pins-by-source) for separate
checkpoint counts.

The 70 xLSTM and OpenELM tests passed in each environment. Ruff
and both Pyright runs passed.

### T341 acceptance

P108 retains 171 ATen and four module Conv1d bias candidates with
71,771,392 expanded outputs. Count one addition per floating output
only after validating input axes, groups, stride, padding, dilation,
bias width and the existing matrix-only counter. Compare CPU convolutions
with and without bias and check an independent length formula over
saved graphs. Keep unrecognized layouts, collapsed work, an implicit
group count inconsistent with the weights and an already fused
counter outside the subtotal.

### T341 results

The six real CPU cases compared grouped, depthwise and regular
convolutions to a bias-free convolution followed by broadcast addition
at module and ATen granularities. Two batches of nine positions and
eight output channels used stride one or two and dilation one or two.
All six formerly returned zero bias work. Shape, group, attribute,
dtype, repeat and counter mutations are now rejected. Removing the
bias omits the row. Both builds passed the 43 operator tests and Ruff
and Pyright.

Run the P108 saved graphs through `tests/operator_gaps.py` and compare
each Conv1d length with
`1 + (length + 2*padding - 1 - dilation*(kernel-1)) // stride`.
All 175 biased convolutions matched output shapes and recorded
matrix work. Both 179-path audits added 71,771,392 scalar additions.
Of these, 11,925,504 belong to the original 41 paths checked by
`check_operator_work`. Matrix, SDPA, special functions, report digests
and path counts stayed fixed. Four addmm candidates remain uncounted.

### T342 acceptance

After T341 the largest floating gap by output volume is in-place
division. 70,778,880 of 70,821,310 elements target RWKV parameters.
Keep these weight updates out of recurring forward arithmetic. The
next gap is clamp. Whisper's finite bounds cover 61,440,000 elements.
Count two logical comparisons for verified two-sided finite clamps,
separately from floating additions and products. Retain nonfinite,
ambiguous and data-dependent operations as unmeasured.

### T342 results

On both builds the P108 saved graphs retained the T341 scalar
subtotal and native FLOPs. The Whisper FP16 clamp produced
122,880,000 additional comparisons in `expanded_other`. The reference
uses minimum and maximum separately on CPU. Integer index clamps
are non-floating. Bounds outside the dtype, infinite or missing bounds
and changed outputs remain unmeasured. The 48 in-place divisions on
RWKV weights are classified separately as `weight_update`. Their
70,778,880 elements cannot establish recurring forward work.

Both 179-path audits now have 769 remaining arithmetic-gap nodes.
Softplus accounts for 34,728,064 output elements and uses a value
threshold, so no single exact branch count is reported. The next
largest gaps are in-place addition and square. The two builds passed
all 44 operator tests, the 41 original formula checks, Ruff and Pyright.
The arithmetic report remains partial.

### T343 acceptance

P71 could establish the final projection width from tower results.
It did not execute image injection or the head. A direct full Qwen2.5-VL
meta call failed because the CPU patch grid supplies rotary positions
to a meta embedding. Place only those position indices on the consuming
device. Keep the small grid, token IDs and multimodal position schedule
on CPU for checks. Exercise an unpadded single image at 112×112 and
224×224 through the official parent and a cached continuation. Compare
patch counts, merger widths, image placeholders, decoder, logits and
all 80 cache layers with independent formulas. This observation stays
outside the original tower reports and does not measure numeric output.

### T343 results

Run `python -m pytest -q tests/test_verify.py -k 'qwen or image_grid'`.
Both environments passed 25 cases and Ruff and Pyright checks. The
[public fixture](../tests/fixtures/upstream/qwen2-5-vl-72b.json) was
digest-checked before constructing the full official conditional model.
The only device adjustment moves the vision rotary coordinates to
the device of the embeddings. Placeholder checks run on concrete
token IDs. The language model receives the parent's merged embeddings.

| Image | Patch rows | Image positions | Total prompt | RoPE delta | Cached after step |
| --- | ---: | ---: | ---: | ---: | ---: |
| 112×112 | 64 | 16 | 19 | −12 | 20 |
| 112×224 | 128 | 32 | 35 | −24 | 36 |
| 224×224 | 256 | 64 | 67 | −56 | 68 |

Each input row has 1,176 elements. The encoder produced width 1,280,
the merger consumed 5,120 channels and emitted 8,192 per visual
position. The prompt adds two delimiters and one ordinary token.
The task head returned 152,064 logits per position. Each step added
327,680 bytes across 80 BF16 K/V pairs and matched the independent
text decode graph. Incomplete grids failed. This is a scoped meta
forward with synthetic packed inputs. No new graph was included
in the 179-path subtotal.

### T344 acceptance

The T343 probe records dimensions but only checks the K/V tensors
at runtime. Check the other observed ports against the declared
geometry, reject missing vision configuration and conflicting image
markers, and compare the identity of the input and output tables
after BF16 conversion with the declared tie. Compare distinct
parameters with the independent parent inventory on the released
model and a synthetic tied control. Missing child evidence must
remain unknown, even after a successful full forward.

### T344 results

Both environments reproduced six failing cases before the fix.
In particular, a meta forward succeeded with the image token ID
equal to the vocabulary size. The probe now checks prompt indices
and distinct markers, projector width, visual merge and decoder
shapes, the RoPE delta, logit dimensions and actual parameter
sharing. Removing the vision config fails before construction.

The public 72B config has 73,410,777,344 distinct parameters,
including 1,245,708,288 exclusive to its output head. The tied
control has 72,165,069,056 with the same logit dimensions. Both
matched the independently constructed inventory. Removing vision
evidence kept the child comparison unknown and the parent count
available. An incorrect text count still produced a mismatch.
Both builds passed all 220 verification tests, Ruff and Pyright.

### T345 results

Compare P104 (`25aca63`) with the implementation through `783824f`.
Run the [CI commands](../.github/workflows/ci.yml) locally using
the installed locked environment and the clean Transformers checkout
at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Repeat the
[two offline batches](#p73-generative-cohort) with graph capture
enabled, the [paired replay](#t333-results), [field mutations](#t329-results)
and [operator audit](#t323-results). Both runs used Python 3.12.9
and PyTorch 2.15.0. These checks used no pretrained weight payloads
and did not execute remote model code.

| Per build | Transformers 5.26.0 | Transformers 5.28.0.dev0 |
| --- | ---: | ---: |
| First batch, accessible | 15/19 | 15/19 |
| Expansion, accessible | 54/56 | 54/56 |
| Independent layer structures | 2,770 | 2,770 |
| Independently verified labels | 1,169 | 1,169 |
| Changed reports relative to P104 | 13/101 | 13/101 |
| Recorded FLOPs on 179 paths | 21,049,720,482,944 | 21,049,720,482,944 |
| Separate expanded scalar FLOPs | 16,002,138,797 | 16,002,007,853 |

Both strict batch commands returned 1 as expected. Removing only the
new layer and cache diagnostics reproduced the respective P104 results,
including the gated Llama exclusion. Direct attempts at prefill and
decode reproduced the [six unresolved releases and their causes](#t340-results)
on each build. The additional controls and Qwen2.5-VL parent probes
remain outside the strict denominator.

#### Evidence and mutations

The 88 unchanged documents matched byte for byte. The other 13
contain the [250 corrected labels](#t335-results) and the
[six state fixes](#t337-results), with RWKV in both groups. All
101 documents matched P108 exactly. All 69 decode exports agreed with
their graph cache summaries. The two environments each rejected
207 state mutations, 1,169 changed and 1,169 missing verified
labels, and 12 reordered mixed schedules. Swapping members on 17
folded models with multiple groups and duplicating an index on the
other 52 failed the full model checks. The remaining 1,601 observed
labels still lack an independent semantic check.

Both field score files matched P104 exactly. Of 1,666 positions,
1,063 matched, became mismatches on change and became unknown on
removal. Another 599 lack a comparable reference and four are
inactive. All five archived artifacts matched P105. Replaying the
graphs reproduced the two archived layout checks, including 96
converted Qwen3 banks and 407 directly matched Bamba tensors.
The 138 native traces still report absent weights. The other 67
models have no paired archive in this audit.

#### Arithmetic and compatibility

The fresh audit matched the [T342 replay](#t342-results) byte for
byte on each build. The 41 original formula checks passed. Relative
to P104, the expanded scalar subtotal gained 71,771,392 Conv1d bias
additions across 175 nodes and 13,824 RWKV divisions. The independent
comparison count gained 122,880,000. The 31-path diagnostic gained
16,896 traced and 405,504 expanded additions, with one additional
non-floating classification on the locked build. All 179 paths remain
partial. There are 769 arithmetic gaps and four bias gaps. The 48
weight updates remain separate.

All seven cached snapshots matched P104. The two environments
retained ten original, eight batch and two cached measurement
differences. Nemotron's full and traced prefill activation bytes rose
by 212,336,640 and 7,864,320 respectively on both builds, preserving
the inter-build deltas. The effective UMT5 comparison again returned
1 solely for `/identity/config_sha256`. No coverage was gained or lost
between builds.

The P93 and current Rust readers validated the 101 reports and three
paired exports. Both agreed with Python on all 69 decode profiles.
The current reader also passed on the P104 reports. Generated GraphIR
and checked-in Model Evidence schemas were unchanged.

#### Local CI checks

Each environment passed 1,130 Python tests and four additional
generation checks. All 19 warnings matched P104 by test and normalized
message across eight cases. Pyright passed on 49 files. Ruff lint
and formatting, tab and production Rust unwrap/expect checks passed.
Each build passed rustfmt, wasm32, all three Clippy configurations,
90 CLI-feature tests, 48 no-default tests and two standalone reader
tests. The unpacked crate passed the 48 plus two tests outside the
checkout. These are local results. Hosted CI was not triggered.

## P113–P122 Parameter accuracy and independent evidence

### Baseline and scope

Start from [P112](#t345-results) at `1c6b7f1`. The
[task list](../TODOs.md#p113--correct-parameter-attribution) owns progress.
This section records the observed failures, comparison sources and acceptance
criteria. See [T370](#t370-results) for the final comparison.

* **RWKV-4-169m-pile**. On both P112 builds the full official meta model
  has 28,357,632 self-attention, 63,719,424 feed-forward and 39,936
  normalization parameters. The saved report has 92,078,592, zero and
  38,400 respectively. The `rwkv` ancestor in
  [classify_param_bucket](../src/llm_dag_tracer/meta_loader.py) captures
  the FFN and 1,536 `pre_ln` elements. The unique total survives.
* **Unassigned parameters**. The four LFM2 / LFM2 MoE reports put
  881,141,760 ShortConv parameters in `other`. Zamba-7B-v1 has 179,126,272
  there under `linear`. Identify the owning modules before changing any
  attribution. Neither a generic projection name nor a nonzero residual
  establishes an error. Phi-1.5's extra 51,200 output elements are bias.
* **DeepSeek-V3**. Start with the two [saved graphs](#t323-results) for
  this release. In both modes transfer 1,000,000 parameters from
  `dense_ffn` to `attention_or_ssm`. In a separate run supply 60 full
  labels followed by one sliding label. On both builds each mutation
  survives Rust export and validation, strict config evaluation and the
  [cohort checks](../tests/generative_cohort.py). Moving the same count
  to the router or swapping dense and routed group members already fails
  the independent checks. Keep those controls and the clean graph.
  Separately, changing only the last representative in a saved report
  escapes config comparison. Compare that report with its graph.

### Acceptance for P113 through P118

1. **P113–P114**. Exercise folded and unfolded controls in
   [test_meta_loader.py](../tests/test_meta_loader.py). Derive reference
   counts from full module ownership, parameter identities and projection
   dimensions independently of the classifier. Cover all nine existing
   categories. Count shared objects once, keep buffers separate and expose
   unresolved ownership. Repeat the DeepSeek transfer through export and
   [check_inventory](../tests/generative_cohort.py). Identify both affected
   categories. Missing independent evidence stays unknown. Preserve the
   config-only contract of [evaluate](../src/llm_dag_tracer/verify.py).
2. **P115**. Of 2,770 positions, 1,169 have verified semantics. Qwen2,
   Qwen3 MoE, Qwen3, Llama, DeepSeek V3 and V2 account for 340, 252, 196,
   158, 122 and 87 unknowns. The 1,155 positions are candidates. Require
   module inspection plus small official mask or attention controls before
   scoring. Distinguish index selection, windowing, cache layout and dense
   versus routed FFNs. Check every logical index against both graph modes,
   including the last position. Measure changed and missing labels separately
   from raw configuration coverage. Retain a genuinely unknown control.
3. **P116–P117**. In the full meta model verify Q/K/V and output axes,
   optional projections, normalization, bias and rotary dimensions. Exercise
   compressed MLA and a conventional grouped-query control. Use small CPU
   examples for window edges and routing, including group selection, shared
   experts, normalization and scale. Reject axis swaps and changed layer
   order at fixed totals. Separate experts available, selected per token
   and visited across a batch. Preserve both embedding conventions.
4. **P118**. Extend the [paired audit](../tests/checkpoint_cohort.py)
   from Qwen3-30B-A3B and Bamba-9B with a dense and an MLA candidate from
   the same manifests. Verify revision, raw digest, every shard, shapes,
   aliases, dtypes and byte counts against full inventories. Use approved
   header-only archives. Record unavailable pins and partial conversions.
   Keep native and archived observations separate and report both counts
   over all 69 P112 captures. A missing archive cannot pass by substitution.

### P119 sources for the six unresolved releases

The [original releases](#six-remaining-pins-by-source) already have header
inventories and [separate execution controls](#t340-results). The following
source inspection identifies additional checks. No external runtime was run.
The local vLLM and SGLang snapshots are under
`/Users/hal/build/ml/inference/{vllm,sglang}`. Use the linked revisions
as identities so a moved checkout cannot silently change an expectation.

* **OpenELM-270M**. [MLX-LM projections][p119-elm] use per-layer query
  and KV counts. Its [output path][p119-elm-head] can reuse the token
  table. [llama.cpp][p119-ggml] constructs per-layer QKV, Q/K norms
  and FFN tensors with GGML axes. Reconcile all 16 layers with
  [Apple's pinned control](#p100-openelm-270m), including rounding,
  sharing, the 130 stored entries and decode growth. Challenge a late
  head change and a duplicated output table. Keep conversion conventions
  separate from raw safetensors.
* **DeepSeek-V4.1-Flash**. [vLLM][p119-v41] wraps the text model in
  `DeepseekV41ForCausalLM`. [SGLang][p119-s41] flattens text and vision
  fields and maps the declaration to `DeepseekV4ForCausalLM`. Inspect
  the [DSpark capture points][p119-dspark], [MLX-LM cache sources][p119-kv]
  and [MLX-VLM vision and aligner][p119-mm]. Compare only matched paths
  to the [author's parent](#t338-results). Test nested field precedence,
  KV and index ownership, Engram history, image spans and pre-block
  draft boundaries. A name match alone cannot establish kernel execution.
* **Phi-3.5-MoE-instruct**. Both [vLLM][p119-phi] and [SGLang][p119-sphi]
  define `PhiMoEForCausalLM` and SparseMixer. Trace the selected rotary
  implementation from the raw pin. The inspected [vLLM variant][p119-vrope]
  uses the runtime maximum length, [SGLang][p119-srope] tests whether any
  position exceeds the original limit and [MLX-LM][p119-mphi] calls
  [SuScaledRoPE][p119-mrope] with a long-factor frequency table. Compare
  each branch to the [author formula](#t338-results) at lengths 4,096,
  4,097, 4,098 and 131,072, then return to short input. Record zero-based
  positions, configured maximum, mixed batches and cached continuation.
  Test top-two routing independently of LongRoPE. Preserve disagreements.
* **DeepSeek-OCR**. Compare the [author vLLM implementation][p119-docr],
  [vLLM][p119-vocr], [SGLang][p119-socr] and [MLX-VLM][p119-mocr].
  Trace SAM and CLIP fusion, projector, local/global order, row delimiters,
  separator naming and insertion into the text path. Check 273 and 483
  visual positions on the [original grids](#t339-results). Swap views
  at constant length. Exclude OCR2 and count shared implementation
  ancestry explicitly.
* **Unlimited-SVG**. [Baidu's recipe][p119-svg] modifies the vLLM 0.33.0
  OCR processor to use 2,048 pixels without tiling. It requests remote
  code. Inspect the recipe statically. The [versioned registry][p119-reg]
  lists OCR and Unlimited-OCR but lacks the primary `UnlimitedSVGForCausalLM`.
  Verify the resolution path separately from the secondary OCR declaration.
  Reconcile 1,024 patches, 32 newlines and one separator with the local
  1,057 visual positions. The 1,061-token control includes four synthetic
  text tokens. Check a wrong image size and a substituted parent.
* **xLSTM-7b**. Follow [NX-AI's kernel selection][p119-xlstm] through
  [mlstm_kernels][p119-kernels] for chunk, sequence and step. Compare
  with the [native control](#t340-results) at 63, 64 and 65 tokens.
  Check the 32 blocks, recurrent state axes and dtype. The community
  [xLSTM-metal port][p119-metal] is a candidate for recurrence checks
  only after layout and update equations match. Leave Triton execution
  unknown unless the requested kernels actually run.

For each claim record model revision and raw digest, source commit, file
digest and symbol, declaration, effective settings, actual class if observed,
and input conditions. Compare pinned text statically or use reviewed local
fixtures. Distinguish source inspection, synthetic execution and original
runtime observations. Do not load remote code, download weight payloads,
patch installed runtimes or add serving dependencies to the core. Count
ports sharing code as related evidence. Report missing, conflicting and
partial evidence per claim. Require a clean check, an altered claim and
missing evidence. Reject stale inputs. Use the existing model-specific
tests and [Phi controls](../tests/test_phimoe.py) before considering a
shared abstraction.

Only an unmodified original release passing both modes and all original
checks can improve the strict score in that build. Show cross-framework
findings in separate rows. For a new architecture retain the paper,
model repository, inference code and failure stage before selecting a
second implementation. Keep new candidates outside the frozen cohort.

### Acceptance for P120 through P122

* **P120**. Extend [parent verification](../src/llm_dag_tracer/verify.py)
  to a Qwen2.5-Omni Thinker input and the
  [generation controls](../tests/generation_components.py) to a pinned
  FLUX component boundary. Vary one input dimension. Challenge an
  equal-width source swap and a missing producer. Report each observed
  connection, shared object and uncovered stage with its scope.
* **P121**. Re-rank the [769 arithmetic gaps and four bias gaps](#t345-results).
  Test square and in-place addition against independent CPU formulas.
  Distinguish forward work, aliases, weight updates and data-dependent
  Softplus branches. Keep unknown work visible. Compare 179 paths and
  separate MACs, scalar operations and comparisons.
* **P122**. Follow [the P112 replay](#t345-results) and
  [CI commands](../.github/workflows/ci.yml) on the locked build and
  the recorded Transformers checkout. Reconcile all 101 reports, both
  public batches, 1,666 field positions, 2,770 layers, header availability,
  six unresolved releases, drift, warnings and old/current readers.
  Explain every changed value or exclusion. Keep new controls separate.
  Retain public schemas and the downstream boundary. Do not change
  `module-ai` or add classic-model loaders.

[p119-elm]: https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/openelm/layers.py#L23-L65
[p119-elm-head]: https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/openelm/model.py#L55-L65
[p119-ggml]: https://github.com/ggml-org/llama.cpp/blob/0e0a8c2e4f414ba22a5ce609c2d89dd62c0e7976/src/models/openelm.cpp#L20-L42
[p119-v41]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/deepseek_v41/nvidia/vl_model.py#L117-L177
[p119-s41]: https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/configs/deepseek_v41.py#L23-L40
[p119-dspark]: https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/models/deepseek_v4.py#L4508-L4519
[p119-kv]: https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/deepseek_v41/model.py#L38-L50
[p119-mm]: https://github.com/Blaizzy/mlx-vlm/blob/3786ac2fe3112c4e424bcfde8126ab1b061a898f/mlx_vlm/models/deepseek_v41/deepseek_v41.py#L35-L111
[p119-phi]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/phimoe.py
[p119-sphi]: https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/models/phimoe.py
[p119-vrope]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/layers/rotary_embedding/phi3_long_rope_scaled_rope.py#L51-L60
[p119-srope]: https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/layers/rotary_embedding/rope_variant.py#L141-L151
[p119-mphi]: https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/phimoe/layers.py#L37-L50
[p119-mrope]: https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/layers/rope.py#L56-L77
[p119-docr]: https://github.com/deepseek-ai/DeepSeek-OCR/blob/09eaf526153e7a01ed16c9dea8c96282aaea29c0/DeepSeek-OCR-master/DeepSeek-OCR-vllm/deepseek_ocr.py
[p119-vocr]: https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/deepseek_ocr.py#L479-L566
[p119-socr]: https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/models/deepseek_ocr.py#L1641-L1664
[p119-mocr]: https://github.com/Blaizzy/mlx-vlm/blob/3786ac2fe3112c4e424bcfde8126ab1b061a898f/mlx_vlm/models/deepseekocr/deepseekocr.py
[p119-svg]: https://github.com/baidu/Unlimited-SVG/blob/0ec023b0ef3e421fb431acb64d753d6d4928c1f2/README.md#L216-L258
[p119-reg]: https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/registry.py#L381-L395
[p119-xlstm]: https://github.com/NX-AI/xlstm/blob/b6ef486effc85e8160604a499c004abbd225b824/xlstm/xlstm_large/model.py
[p119-kernels]: https://github.com/NX-AI/mlstm_kernels/blob/12b08679bafb36830d27f579717a0c35a42d4af7/mlstm_kernels/torch/__init__.py
[p119-metal]: https://github.com/MLXPorts/xLSTM-metal/tree/42387cc0f7a05dd019485836067e2ce54e3a3275

### T346 results

On Transformers 5.26.0 and local 5.28.0.dev0 (`810061e9e7a4`, Torch
2.15.0), `pytest -q tests/test_meta_loader.py -k rwkv_block_ownership`
first produced the P112 discrepancy above. Removing the backbone name
from mixer detection and recognizing `pre_ln` gave 28,357,632 attention,
63,719,424 FFN and 39,936 norm elements. The 12-block control checks
the released rescaling schedule and a foldable variant with rescaling
disabled. An unidentified projection stays unassigned.

Replayed the pinned RWKV config in both modes via
`generative_cohort.replay`, Rust validation, strict evaluation and
`check_cache_step`. Outside the breakdown the report exactly matches
P112, including 169,342,464 unique parameters, 38,612,736 head elements
and 184,320 fixed bytes per sequence. Both builds passed 12 targeted
tests. Ruff and production Pyright passed. Comparing Pyright with
`b57efe2` on the whole test file gave the same ten prior diagnostics.

### T347 results

Both builds initially left 12,576 kernel and projection elements outside
the three dense control mixers. In `tests/test_meta_loader.py` the
`lfm2_shortconv` control now checks folded and full counts for dense and
MoE layers. Each ShortConv owns 4h² + kh elements, plus 5h when biased,
for hidden width h and depthwise kernel size k. Only the verified
ShortConv modules move into `attention_or_ssm`. The label stays `conv`.

Replayed the same two-mode checks as T346 on both builds. The four
transfers from `other` were 41,973,760 (350M), 167,833,600 (1.2B),
369,233,920 (2.6B) and 302,100,480 (8B-A1B). All other fields
matched P112. Zamba-7B-v1 kept 13 independent 3,712 × 3,712
transformer-to-Mamba projections in `other`. They sit outside both
`shared_transf` and `mamba_decoder` in `ZambaHybridLayer.forward`.
All five cache checks passed. Both builds passed four targeted tests,
production Pyright and the same test diagnostic comparison as T346.

### T348 results

The previous check missed changes outside the three expert categories
and raised a key error for a missing breakdown. The new inventory uses
sets of full official parameter objects, separates nested norms and shared
MLPs, and counts an aliased token table once. An output bias remains in
the head even with tied weights. Unresolved or overlapping owners fail the
cohort check with a diagnostic. Only observed Zamba bridge objects count
as residuals here. Buffer element and byte counts are independently checked
for persistent and non-persistent objects.

For each build, ran `generative_cohort.check_inventory` on the full meta
models for all 69 successful P112 releases, using the T346–347 recaptures
for those six pins and unchanged P112 reports elsewhere. All 621 category
values and 276 buffer totals matched per build, including the separate
51,200-element Phi-1.5 bias. Both builds passed 32 cohort tests and the
final seven inventory checks. Ruff and Pyright passed on the changed files.
This full-model check is separate from config-only verification.

### T349 results

On each build, copied the two P112 DeepSeek-V3 graphs into a temporary
directory. In both summaries moved 1,000,000 from `dense_ffn` to
`attention_or_ssm`, then repeated with `router` as the destination.
For each pair ran `evidence export`, `evidence validate`, strict captured
config verification and `check_inventory` against the pinned full model.
Native structural validation and config comparison still pass as expected.
The pre-T348 check at `46d53e4` accepted the attention transfer. The new
one rejects both transfers and reports both affected counts. Attention
changed from 11,413,422,080 to 11,414,422,080 and FFN from 1,189,085,184
to 1,188,085,184. Clean reports matched P112. A swapped dense/routed
representative still failed at layer 2. The layer-60 label is T351.

Repeating the check exposed a separate issue. Casting the reference model
during cached decode changed 59,392 persistent bytes to 29,696 on the next
inventory. The cache control now casts an isolated meta copy. The original
model passes repeated inventory checks. Both builds passed 33 cohort
tests, including one-element transfers, all nine omissions and a changed
tie flag on dense, MoE and alternating convolution/attention controls.
Ruff and Pyright passed.

### T350 results

Both builds initially failed 20 controls. On a six-token eager CPU
forward, Qwen2 and Qwen3 with a three-token window starting at layer 1
expose six positions to the final query in layer 0 and three in layer 1.
Qwen3 MoE exposes three in both, even with a supplied
`max_window_layers=1`. Llama exposes six in both. The generic fallback
had mislabeled Qwen3 MoE and Llama. Check every mask entry, including
disabled, null and omitted windows. Reject a sliding Qwen layer without
a positive window and conflicting schedules ignored by the forward.

Compared all 69 saved stacks with full official modules in both builds.
Verified 340 Qwen2, 196 Qwen3, 252 Qwen3 MoE and 158 Llama labels.
The running total is 2,115/2,770, with 655 unknown. The config and
cohort suites passed 289 tests per build, then the 24 focused tests,
Ruff and Pyright passed on the final change.

### T351 results

Both builds previously left V2/V3 labels unscored and allowed an
inconsistent V3.2 schedule. Small eager forwards show full causal masks
on both sides of the dense-to-MoE transition for V2 and V3, even with
injected sliding-window options. The V3.2 control requires the official
indexer and rejects its removal. Its 61 indexed positions remain distinct.

Repeated T349 with 60 full labels followed by one sliding label in the
metadata of both DeepSeek-V3 graphs. On both builds the cohort rejects
the exported report at layer 60. Clean and parameter controls still
behave as in T349. The full-model replay verifies 87 V2 and 122 V3 labels,
bringing the total to 2,324/2,770. Both builds passed 64 targeted tests,
Ruff and Pyright.

### T352 results

Run `verify.bind_layer_rows(doc, [prefill, decode])` on a validated
single-stack causal report, then `layer_structure` on each graph and
`generative_cohort.layer_semantics` on the full official stack. The cohort
now requires all three checks. The first verifies agreement with the two
source graphs and their identity, profile and folding metadata. The others
compare structure and supported semantics against independent modules.

Replayed 69 original P112 report/graph pairs on each build. Both modes
matched. At each of the 2,770 logical positions, changed the stack, index,
representative or label, then separately removed the label. All 13,850
report-only changes per build were detected, including the last DeepSeek-V3
representative. Both folded and unfolded tests reject duplicate modes,
profile changes, graph substitutions and wrong source digests.

Independent semantic checks caught changed and missing labels at 2,324
positions each (83.9%, previously 42.2%). The other 446 remain unknown.
The unresolved counts are Granite 80, OLMo2 72, Dots1 62, Falcon 60,
SmolLM3 36, Nemotron 32, Qwen2 MoE 24, Granite MoE 24, Phi 24, OLMo 16
and OLMoE 16. Raw configuration coverage was not rescored. Both builds
passed 276 verification and cohort tests, Ruff and Pyright.

### T353 results

The saved reports cannot distinguish permutations of equal-size K and V
weights. After `layer_structure`, the cohort now runs
`verify.attention_geometry` on both graphs. It checks full official
projections, optional low-rank queries, rotary and non-rotary dimensions,
norm and bias ownership, grouping, SDPA input axes and local parameter
origins. For the observed MLA layout, the value must use split output 1.
The key slices receive output 0 and the rotary branch. A missing mapping
or incompatible layout fails this check. Other families return no score.

Each build replayed 138 P112 inputs. The supported 27 pins had 1,155 logical
layers, with 62 representative SDPA operations across 44 GQA, two MHA
and eight MLA graphs. Exchanged K/V weight IDs on the 46 conventional
graphs and changed the value split port on all eight MLA graphs.
Detected every edit. Synthetic checks cover equal-product head changes,
compressed cache width, Q/K normalization, bias, projection axes and
both query layouts. Both builds passed nine targeted tests and Pyright.
Ruff passed. The other 84 graphs remain outside this geometry check.

### T354 results

Both builds failed dynamic Qwen3 export at the data-dependent frequency
update. For a fresh, contiguous trace only, run the official Qwen3 rotary
module on CPU at the last known position. Trace its original rotation with
that frequency table. Reject missing, shifted or malformed concrete position
IDs. GraphIR warnings state the assumed range and fresh state. This does
not model arbitrary padding, supplied positions or a previously enlarged
frequency cache.

A two-layer CPU control with window 4 and original context 8 compared
every allowed key and both rotary outputs against an independent formula
at lengths 3–5 and 7–9 in prefill and one-step decode, then returned to
3. A disabled control used full attention and fixed frequencies. After
length 10, a reused official rotary module keeps its grown table at 8
and resets at 7. A fresh module at 8 uses the original table. The graph
at 9 still reports the declared limit 8. These are synthetic controls.

The geometry check now uses the existing rotary and MLA path checks in
`semantics.check_paths`, including split ports and both key writes.
Removing a rotary operator fails. All T353 graph and mutation counts were
reproduced on both builds. Seven targeted tests, Pyright and Ruff passed.

### T355 results

The locked 5.26.0 and source 5.28.0.dev0 builds each passed 98
semantics and cohort tests, Ruff and targeted Pyright. The complete
offline run immediately before T355 passed 1,166 tests on each build.
All 19 warnings matched the T345 cases and messages across eight tests.

[CPU controls](../tests/test_semantics.py) use eight experts, two groups
and top-2 selection. DeepSeek V2 chose experts 0 and 1 by group maximum.
V3 chose 4 and 5 by the sum of the best two sigmoid scores. A correction
to expert 1 switched V3 to 0 and 1 while the weights retained the original
scores. Qwen2 MoE and Qwen3 MoE selected 0 and 4. Reconstructing the
weighted expert outputs including shared branches matched the official
blocks. V2 skips normalization even with the flag enabled in these builds.
Changing the score, top-k order, group budget, scatter value, reduction
axis, effective normalization or scale failed the policy check.

The [cohort](../tests/generative_cohort.py) now requires routing evidence
for these four families. Rechecking both P112 modes against the original
full configs passed 18/18 graphs per build, with shared aggregation in
10/10 applicable graphs. The eight Qwen3 MoE graphs have no shared
branch. These are structural checks. Actual token choices are observed
only on the small deterministic CPU inputs.

### T356 results

After T355, [expert_activity](../tests/generative_cohort.py) compares
each full MLP with the original layer schedule. Each bank contributes
`k` slices per token and the union of selected IDs across tokens when
selections are supplied. The fixed term includes dense, router and shared
parameters, counts tied objects once and supports both embedding
conventions. Cross-layer MLP sharing is unsupported.

On each build the nine P112 pairs agreed on all 485 positions (477 routed,
eight dense). DeepSeek V3 and R1 each have 37,552,282,624 active parameters
including embeddings and 36,625,603,584 excluding them. Batch visits remain
unknown for the public captures. Changing 26 representative FFN labels
and swapping the first and last positions in the eight mixed graphs each
failed at the affected layer.

The two-token DeepSeek V2 control with three routed layers of four
experts and top-2 selection checks repeated IDs and disjoint routes.
Changing only the final layer to disjoint selections adds 49,152 unique
parameters across the batch and leaves single-token activity unchanged.
Tied and untied heads agree folded and unfolded. Missing selections,
invalid IDs, duplicate experts within a token and a wrong embedding
convention fail. Both builds passed the 66 selected cohort and config
tests, Ruff and targeted Pyright.

### T357 results

The [Qwen2.5-3B index](https://huggingface.co/Qwen/Qwen2.5-3B/blob/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b/model.safetensors.index.json)
and two [pinned header digests](../tests/fixtures/headers/pins.json)
accompany the original raw configuration. Each shard used two exact
HTTP 206 ranges for the eight-byte length and JSON header. The final
offset agreed with the reported file size. No tensor data was requested.

The full official model ties the input and output objects. Direct coverage
has 435 names. The archive has 434 BF16 tensors, 3,085,938,688 unique
parameters and 6,171,877,376 bytes. The old one-to-one comparison rejected
this valid layout. The [paired audit](../tests/checkpoint_cohort.py)
requires both alias directions and only the stored embedding table here.
Missing shards, a changed revision, a false second table, a changed dtype
and one-sided sharing fail.

Both builds passed 55 checkpoint tests, Ruff and targeted Pyright.
The paired replay and saved graph audit from T331 and T332 now cover
three of the 69 public captures. Both modes pass complete archived
coverage for Qwen2.5-3B. Removing just its archive entry reproduces
the P112 audit, including all 138 native `absent` observations.

### T358 results

The [DeepSeek-V2-Lite index](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/604d5664dddd88a0433dbae533b7fe9472482de0/model.safetensors.index.json)
and four header prefixes used the T357 range checks. Both builds matched
5,291 BF16 tensors, 15,706,484,224 unique parameters and 31,412,968,448
bytes. All 27 layers have a 576 by 2,048 compressed projection, a
512-element norm and a 4,096 by 512 expansion. The inventory has zero
auxiliary scale bytes and no layers beyond index 26. This release cannot
establish storage behavior for a quantized release or extra prediction
layers.

The first comparison found 26 dtype differences. Both Transformers
builds explicitly keep the 26 router weights in FP32. The storage
hypothesis uses the declared BF16 for those entries and checks it against
the headers. The full model remains unchanged. The dense first layer has
no bank. Each mode matched 299 direct names and independently reconciled
52 packed banks to 4,992 matrices (14,394,851,328 elements). Changes to
the last KV expansion, router dtype, routed suffix, final expert and
extra tensor claims fail.

Re-run the offline `--paired-header` export and T332 `--graphs` audit.
Both builds passed 276 tests, Ruff and targeted Pyright. The four paired
inventories cover 4/69. Qwen2.5 and Bamba have complete direct layouts
(2/69). DeepSeek V2 Lite and Qwen3 MoE have partial direct layouts
(2/69) plus complete independent conversions. The other 65 have no
paired archive. Removing only the two new archive entries reproduces
the P112 audit, including Qwen3 and Bamba and all 138 original native
observations. The additional six unresolved releases and one gated
release remain outside this paired denominator.

### T359 results

For [Apple's pin](#p100-openelm-270m), the
[reviewed file digests](../tests/fixtures/upstream/openelm-270m/ports.sha256)
bind each path to a repository and commit. From a directory containing
those paths, run `shasum -a 256 -c "$MANIFEST"` with the absolute
manifest path. All five files matched. Removing or substituting MLX's
layers file returned nonzero. No external model code was imported.

| Claim | Pinned source and outcome |
| --- | --- |
| QKV and norms | [MLX ModelArgs](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/openelm/config.py), [Attention][p119-elm] and [llama.cpp load_arch_tensors][p119-ggml] use per-layer heads. At width 64, Q/KV counts 12/3, 16/4 and 20/5 give 1,152, 1,536 and 1,920 packed rows. Both Q/K norms have 64 elements. |
| FFN and output | [MLX MLP][p119-elm], [Model.__call__][p119-elm-head] and [llama.cpp OpenELMModel.modify_tensors](https://github.com/ggml-org/llama.cpp/blob/0e0a8c2e4f414ba22a5ce609c2d89dd62c0e7976/conversion/openelm.py) agree on rounded widths 768 through 5,120. Separating the gate and up matrices adds 16 logical entries, yielding 146 from 130. GGML input-first axes and reuse of the input table preserve 271,527,168 unique elements. This is a conversion calculation. No GGUF file was measured. |
| Cache | [MLX Attention](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/openelm/layers.py#L60-L78) rotates keys before cache update. The Apple control retains unrotated keys. [llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/0e0a8c2e4f414ba22a5ce609c2d89dd62c0e7976/src/models/openelm.cpp#L84-L118) rotates before the attention call. Physical cache allocation is unknown. |

The [local controls](../tests/test_openelm.py) cover batch one, prefill
eight and decode 13+1 with 32,256 FP32 bytes of logical KV growth per
token. Synthetic last-token results matched for all three KV widths
with offset 13 and differed at 12. A changed layer-15 split with equal
packed width, a missing Q norm and duplicate storage were detected.
Each Transformers build passed 41 tests, Ruff and targeted Pyright.
These ports share the Apple design. This evidence does not establish
native execution of either port or resolve the original mapping failure.

### T360 results

The [16 source digests](../tests/fixtures/upstream/deepseek-v41-flash/ports.sha256)
use the T359 check. All matched. An absent or substituted MLX-LM model
file failed the check. The [reviewed DeepSeek pair](#t338-results)
remains bound to its two original digests and revision. Comparisons
below use static inspection and [local controls](../tests/test_deepseek_v41.py).
No external framework, hash table, GPU kernel or draft engine ran.

* [vLLM's parent][p119-v41] keeps the declared class and contains
  `DeepseekV41LLMForCausalLM`, ViT and an aligner. Its
  [config](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/transformers_utils/configs/deepseek_v41.py#L32-L62)
  sets text fields before the base initializer and vision fields after it.
  [SGLang][p119-s41] rewrites the singleton class to
  `DeepseekV4ForCausalLM`. Its flat fields take precedence. The original
  text and vision widths are 5,120 and 1,024. With conflicting top-level
  widths 4,096, 800 (`vision_dim`) and 900 (`vision_hidden_size`), the
  local precedence controls yield 4,096/1,024 for vLLM, 4,096/800 for
  SGLang and 4,096/900 for [MLX-VLM](https://github.com/Blaizzy/mlx-vlm/blob/3786ac2fe3112c4e424bcfde8126ab1b061a898f/mlx_vlm/models/deepseek_v41/config.py#L87-L114).
  The base Transformers initializer was separately exercised in both builds.
* [MLX-LM ModelArgs](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/deepseek_v41/config.py#L57-L68)
  retains the nested text width and explicitly rejects Engram layers 1
  and 14. Its [shared-read rules][p119-kv] still provide a static
  comparison for 38 compressed backbone positions. The eight index
  producers read keys from four KV owners. Layer 20 produces candidates,
  then 24, 28, 32 and 36 read them. The MLX-VLM config trims the 43
  declared ratios to the 40 backbone layers. Changed, repeated, absent
  and out-of-scope source IDs were challenged separately.
* [MLX-VLM's merge][p119-mm] agreed with the author span for a 560 by
  574 image, 196 aligner rows and 16 delimiters. A reversed span failed.
  The [Engram lookback](https://github.com/Blaizzy/mlx-vlm/blob/3786ac2fe3112c4e424bcfde8126ab1b061a898f/mlx_vlm/models/deepseek_v41/engram.py#L246-L263)
  stops at the image. The [vLLM mask](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/models/deepseek_v41/common/mm_preprocess.py#L47-L56)
  tests equality to 129264. Treating adjacent token 129265 as an image
  incorrectly removed a text token from history.
* [vLLM DSpark](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu/spec_decode/eagle/eagle3_utils.py#L113-L123)
  preserves V4.1 target IDs. SGLang defaults to
  `hc_pre_from_prev_sublayer=True`, selecting the
  [pre-attention capture](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/models/deepseek_v4.py#L4234-L4239)
  through its [dispatch](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/models/deepseek_v4.py#L4468-L4489).
  The [post-block branch][p119-dspark] from the initial review is a
  separate path. Synthetic four-stream inputs at 37, 38 and 39 matched
  the author taps. Moving every boundary by one failed.

Both builds passed 136 OpenELM and DeepSeek tests, Ruff and targeted
Pyright. The full offline suite at T358 passed 1,182 tests per build.
All 19 warnings matched the P112 baseline across eight tests. T359 and
T360 added test controls and source records only. Neither changes the
six unresolved native cases.

### T361 results

The [Microsoft config](#p97-phi-35-moe) declares `PhiMoEForCausalLM`.
Raw SHA-256 `0b7d26ba176054d43f2b47012ec7cb01868ae7078693757f940e90c13e5bae15`.
The [ten source files](../tests/fixtures/upstream/phi-3.5-moe-instruct/ports.sha256)
passed the [T359](#t359-results) digest replay. Missing and changed inputs failed.
The [vLLM class][p119-phi] and [SGLang EntryClass][p119-sphi]
use that spelling. Their attention paths pass the normalized
`rope_parameters` through `get_rope` to `Phi3LongRoPEScaledRotaryEmbedding`.
On the release the normalized type is longrope, the threshold 4,096
and both magnitudes equal. [MLX-LM][p119-mphi] consumes raw scaling.

The [CPU controls](../tests/test_phimoe.py) compare prefill row indices
and last-token lookups without extra offsets. S and L denote tables.
The comparison is against the [author's total KV length](#t338-results).

| Source | 4,096 | 4,097 | 4,098 | 131,072 | Back to 4,096 |
| --- | --- | --- | --- | --- | --- |
| Microsoft | S | L | L | L | S |
| [vLLM][p119-vrope], runtime maximum 131,072 | L | L | L | L | L |
| [SGLang][p119-srope] | S | S then L row 0 | L | L | S |
| [MLX-LM][p119-mrope] | L | L | L | L | L |
| Built-in PhimoeForCausalLM, actual output frequencies | S | S | S | S | S |

A vLLM cap of 4,096 selects S and excludes longer requests.
SGLang switches the entire call only when any zero-based position
exceeds 4,096. Position 4,096 alone indexes phase zero in the concatenation.
Packing positions 9 and 4,097 changes the row for 9. A later switch
does not repair earlier keys. The author generation path rebuilds at
the crossing. These checks give no evidence of scheduler or kernel execution.

The three related SparseMixer implementations exclude the first winner
and apply a second masked softmax without renormalizing the pair.
Both serving callbacks fix epsilon at 0.01. MLX-LM and Microsoft read it
from config. The built-in CPU path matched two independent signed-score
examples and changed at 0.001. Both builds passed 34 Phi tests, Ruff
and Pyright. The original class rejection remains.

### T362 results

Compared the [OCR pin](#t339-results) with the [author port][p119-docr],
[vLLM][p119-vocr], [SGLang][p119-socr] and [MLX-VLM][p119-mocr].
All [nine static sources](../tests/fixtures/upstream/deepseek-ocr/ports.sha256)
matched their hashes. Missing and wrong-digest probes failed. The four
paths share the DeepEncoder design. They concatenate CLIP without CLS
then flattened SAM, project 2,048 to 1,280, and insert the tiled rows
before the global rows and one separator. vLLM can compute the global
features first. Execution order alone does not identify packing order.
MLX-VLM `sanitize` maps the stored `model.view_seperator` spelling
to `view_separator`.

The author calls `merge_multimodal_embeddings`. vLLM's
`SupportsMultiModal.embed_input_ids` writes at placeholder indices.
SGLang forward uses `general_mm_embed_routine` and ordered masked
insertion. Its `is_ocr2_config` selects a different path for DeepEncoderV2
or projector width 896. MLX-VLM writes the ordered positions in
`images_seq_mask`. Repeating the same placeholder ID can verify counts
but cannot establish which view supplied each position.

The [local controls](../tests/test_deepseek_ocr.py) enumerated all
16 × 17 + 1 = 273 positions and the extra 10 × 21 = 210 for a pair
of horizontal crops. Four graph replays previously accepted reordered
views. The checker now follows the insertion inputs through each row
marker and raster transform to the corresponding projection. It rejects
coherent input and edge swaps, wrong marker names, changed mask bounds
and a missing image edge. Both OCR2 selectors conflicted individually.
Both builds passed the 61 OCR/SVG tests, targeted reruns, Ruff and Pyright.
Only local CPU and meta controls ran. External kernels remain unmeasured.

### T363 results

Resolved the [v0.33.0 tag](https://github.com/vllm-project/vllm/commit/4ba787ec9959e566d3b587a796dff07673324da5)
and checked the [four digests](../tests/fixtures/upstream/unlimited-svg/ports.sha256).
Missing and altered entries failed. The [SVG pin](#t339-results) declares
`UnlimitedSVGForCausalLM` first and `DeepseekOCRForCausalLM` second.
The [registry][p119-reg] has the second and `UnlimitedOCRForCausalLM`.
It has no UnlimitedSVG entry even after checking suffix normalization.
With the original list and auto mode the all-unregistered fallback condition
is false. Both `inspect_model_cls` and `resolve_model_cls` try candidates
in order. OCR is eligible if import succeeds. The class actually loaded
is unknown. The [Baidu recipe][p119-svg] requests remote code.

Read the constants from the recipe and applied the substitutions only
to in-memory text, each matching once. The [processor](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/transformers_utils/processors/deepseek_ocr.py#L335-L386)
changes from 1,024/640/cropping to 2,048/2,048/no cropping.
[DeepseekOCRProcessingInfo](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/deepseek_ocr.py#L197-L250)
and the v1 tokenizer agree on ceil((2048 // 16) / 4) = 32,
1,024 patches + 32 newlines + one separator. The four surrounding
text tokens are synthetic. The declared 1,024 image size stays unchanged.

A 1,024-pixel substitution previously passed with the same 1,061-token
output. The [checker](../src/llm_dag_tracer/deepseek_ocr.py) now verifies
the external inputs and graph placeholders against the replay size and
grid. The two substitutions, missing pixels and OCR class substitution
failed. Both builds passed seven targeted tests, Ruff and Pyright.
No installed code was patched, no server ran and no primary class was promoted.

### T364 results

The [release check](../src/llm_dag_tracer/xlstm.py) binds NX-AI/xLSTM-7b
at `9dc507bd0939cf372a4a4f667335651d8e49dddb` and raw SHA-256
`e076b6652be700ebedc6a51090eb68b1e19be3db7d6dd62da92b326d9c432f88`.
All [ten static files](../tests/fixtures/upstream/xlstm-7b/ports.sha256)
passed digest checks. Altered and missing inputs failed.

[NX-AI][p119-xlstm] passes the three requested names to
`mLSTMBackendConfig`. The [registry][p119-kernels] resolves
`mlstm_chunkwise__xl_chunk`, `mlstm_recurrent_sequence__triton_step_fused_fw`
and `mlstm_recurrent_step__triton` conditional on imports. Crucially
[the inference binding](https://github.com/NX-AI/mlstm_kernels/blob/12b08679bafb36830d27f579717a0c35a42d4af7/mlstm_kernels/torch/backend_module.py#L105-L125)
uses [the padding wrapper](https://github.com/NX-AI/mlstm_kernels/blob/12b08679bafb36830d27f579717a0c35a42d4af7/mlstm_kernels/torch/kernel_wrappers.py#L321-L364).
It binds the sequence callback without invoking it. Q/K/V pad with zeros,
i with −25 and f with +25. It truncates outputs and returns the padded state.
The step source carries an upstream test warning. Its applicability to
this pin was not established.

| Tokens | Requested backend from source | Observed Transformers native calls |
| ---: | --- | --- |
| 1 | Step | Step |
| 63 | Chunk at 64 | Sequence of 63 |
| 64 | Chunk at 64 | Chunk at 64 |
| 65 | Chunk at 128 | Chunk at 64 then sequence of one |

[Metal's loop](https://github.com/MLXPorts/xLSTM-metal/blob/42387cc0f7a05dd019485836067e2ce54e3a3275/xlstm_metal/mlx_jit/blocks/mlstm/mlstm_chunkwise/mlstm_recurrent_kernel_cell.py#L393-L435)
has the same stabilized gate update, K outer V, scaled Q and denominator.
C and n axes agree. Its m is [B,H] and requires an explicit singleton
axis to compare with [B,H,1]. State precision must also be specified.

The [tests](../tests/test_xlstm.py) recorded actual calls in block 31
and checked small non-square CPU projections with nonzero initial states
against an independent FP64 recurrence. Both unpadded and emulated
padded FP32 paths matched outputs and all three states within 1e-6
absolute on these inputs. This does not establish universal padding
equivalence. The full-width T340 controls remain separate. Removing
epsilon from a bound callback previously passed. The checker now requires
1e-6 and state return on all 32 blocks. Both builds passed 34 tests,
Ruff and Pyright. No Triton or Metal kernel ran.

### T365 results

Replayed the unmodified [first](../tests/fixtures/generative-pins.json)
and [expansion](../tests/fixtures/generative-expansion.json) snapshots
for the six releases below. In each offline cache check that `refs/main`
equals the manifest revision, then verify the raw config hash, family
and first architecture before the two [T340 direct calls](#t340-results).
Use the appropriate `HF_HUB_CACHE` in separate processes. All six pins
matched each time. All 24 calls stopped before export (six releases ×
two modes × Transformers 5.26.0 and 5.28.0.dev0 at `810061e9e7a4`,
Torch 2.15.0). No new strict passes. This targeted replay leaves the
[P112](#t345-results) reference at 69/75 with one gated exclusion.

| Pin and inspected sources | Confirmed for this scope | Disagreement or limit | Original prefill and decode, lock / checkout |
| --- | --- | --- | --- |
| [OpenELM-270M](#t359-results) | Apple layout, MLX and GGML conversions agree on 16 layers and shared output | Key rotation occurs on opposite sides of the cache. Original task class and physical allocation unobserved | Unmapped openelm / same |
| [DeepSeek-V4.1-Flash](#t360-results) | Author KV sources, 38 compressed layers, image span and three pre-block taps have related static controls | vLLM retains the parent spelling, SGLang rewrites it. MLX-LM rejects Engram. Parent and kernels unobserved | Unmapped deepseek_v41 / same |
| [Phi-3.5-MoE-instruct](#t361-results) | Two-pass SparseMixer agrees at release epsilon. vLLM and SGLang retain the primary spelling | Built-in class spelling and long rotations diverge. vLLM and MLX can use long factors on short prompts. SGLang depends on packed positions | Unsupported PhiMoEForCausalLM / same |
| [DeepSeek-OCR](#t362-results) | OCR1 fusion, crop order, 273 or 483 positions and insertion agree in the local examples | OCR2 uses a different encoder path. Raw head-first declaration cannot determine view order. No original parent observed | Unmapped deepseek_vl_v2 / rejected vision |
| [Unlimited-SVG](#t363-results) | The documented processor change explains 1,057 visual positions | OCR fallback shares layout. It cannot verify UnlimitedSVGForCausalLM or the unmodified processor | Unmapped deepseek_vl_v2 / rejected vision |
| [xLSTM-7b](#t364-results) | Native state recurrence agrees on the tested inputs. Metal requires m-axis normalization | Requested backend pads. Built-in dispatch uses a sequence tail. No Triton execution | Rejected chunkwise_kernel / same |

Rechecked all 54 file references (53 distinct paths, shared vLLM
registry). Use the [T359 digest command](#t359-results) for each
`tests/fixtures/upstream/*/ports.sha256` against source files copied to
the listed paths at their exact commits. A missing file or digest drift
invalidates that file's claims. Review changes before updating a pin.
The six reviews link the source symbols, versions and test conditions.
Ports share the original designs, and the OCR and SVG controls share
a parent implementation. Count these as related observations. Keep
[header agreement](#six-remaining-pins-by-source), synthetic checks and
native runs separate. No serving runtime was installed or executed.

For a new architecture first freeze the author paper, release, raw
config and inference code. Record the earliest failure in each mode.
Choose a second implementation for a specific unresolved claim and
follow its registry, effective defaults and called path. Test a matched
case, a shape-preserving change and absent evidence. Preserve unknowns
where source or execution is missing. If either original trace starts
working, repeat [the cohort checks](../tests/generative_cohort.py).
Promotion requires the same revision, raw digest, primary class and
requested settings, both original exports and all strict checks in that
build. A new candidate stays outside this fixed denominator.

### T366 results

Ran [the image probe](../src/llm_dag_tracer/verify.py) on the
[digest-checked fixture](../tests/test_upstream.py) at
[ae9e1690](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/blob/ae9e1690543ffd5c0221dc27f79834d0294cba00/config.json).
The raw parent declares `Qwen2_5OmniModel` and the child declares
`Qwen2OmniNaViTThinkerForConditionalGeneration`. The observed official
class is `Qwen2_5OmniThinkerForConditionalGeneration`. This verifies a
Thinker image path, without certifying the root or rewriting either name.

| Packed image | Patches × 1,280 | Merger rows, 5,120 → 3,584 | Image positions | Prefill → next KV bytes |
| --- | ---: | ---: | --- | ---: |
| 112 × 112 | 64 | 16 | [1,17) | 1,089,536 → 1,146,880 |
| 112 × 224 | 128 | 32 | [1,33) | 2,007,040 → 2,064,384 |

Batch one, BF16 meta tensors, one image plus three text markers/tokens.
The probe follows the actual merger output through reindexing, split
and concatenate. It checks the concrete placeholder mask before its
meta transfer, both scatter sources and the scatter result at decoder
entry. The LM head emits 152,064 logits per position. Each new token
adds 28 × 2 × 4 × 128 × 2 = 57,344 KV bytes. The Thinker inventory
includes its unused audio tower. Sharing the output table in a synthetic
control removes 544,997,376 from 8,931,813,888 unique parameters.

Missing child configurations failed. A text-only evidence document
retained unknown vision coverage. Equal-shape replacement features and
a shifted mask both failed. Both builds passed 23 [targeted tests](../tests/test_verify.py)
including the VL control, Ruff and Pyright. No pixel processing, audio,
video, Talker, waveform synthesis or numerical model output was tested.

### T367 results

The [offline component tests](../tests/generation_components.py) verify
the [locked FLUX.1-schnell](diffusers-lock.json) index, both text
configurations and transformer config at
`169573f54945f633efbe126a40a5676b4228363c`. With Diffusers 0.43.0,
batch one and eight synthetic token IDs, the BF16 meta CLIPTextModel
pooler produced [1,768] and T5EncoderModel produced [1,8,4096].
Following the installed FluxPipeline port assignments, the full
FluxTransformer2DModel consumed those same objects at
`time_text_embed.text_embedder` and `context_embedder` respectively.
Using CLIP token zero instead of its pooler, substituting unrelated
T5 states and omitting either source failed at both sizes.

The pipeline packer transformed synthetic [1,16,8,4] and [1,16,8,8]
latents into [1,8,64] and [1,16,64]. The transformer returned those
shapes. This covers one explicit handoff and forward at each size.
Tokenization, prompt expansion, numerical conditioning, scheduler
iterations, VAE and image generation remain unobserved. Both builds
passed all six explicit tests including Wan, Stable Audio and XVLA,
plus Ruff and Pyright.

### T368 results

Ranked P112 by expanded output elements on both saved builds. The
largest arithmetic candidates were Softplus (34,728,064), in-place
addition (12,664,832), square (6,513,984) and unresolved multiply
(2,361,888). Four addmm bias sites cover 5,529,600 elements. The 48
RWKV weight updates cover 70,778,880 and remain outside forward work.

The [arithmetic check](../src/llm_dag_tracer/arithmetic.py) counts
28 explicit squares and five floating writes to verified contraction
outputs, three Falcon matmuls and two LongT5 einsums. The 95 integer
writes are non-floating. CPU FP32 and BF16 controls checked a residual
whose two returned tensors alias. Only the original write contributes.
Missing provenance, an expanded view, changed dtype, invalid in-place
broadcast, state updates and a prior positive counter were challenged.

The [179-path replay](../tests/operator_gaps.py) re-exported the same
101 reports in each build. Matrix work, SDPA and other units stayed
unchanged. The scalar gain was 19,178,816, reaching 16,021,317,613
on the lock and 16,021,186,669 on the checkout. There are 736 arithmetic
gaps and four bias gaps. All 41 independent formula checks and 46
targeted tests passed in each environment, along with Ruff and Pyright.

### T369 results

The [CPU controls](../tests/test_operator_work.py) compared Softplus
against log1p(exp(beta × x)) / beta at and below threshold, and identity
above it. They covered (beta, threshold) pairs (1,20) and (2,2).
Invalid parameters, shape changes and integer inputs cannot earn
comparisons. Nonempty [operator rows](../docs/model-evidence-v1.md#operator-work)
now have a null scalar value, `data_dependent_softplus` and an independent
comparison count. No activation values are present in the saved graphs.

The P112 re-export and audit covered 101 reports, 108 prefill and 71
decode paths in each build. All 327 sites (312 BF16, 15 FP32) remain
arithmetic gaps. Relative to T368 scalar and matrix deltas were zero.
Expanded comparisons rose by 34,728,064 to 175,094,695 and 175,065,127
respectively. Known exp, log and SDPA counts did not change. All paths
retain partial coverage with 736 arithmetic and four bias gaps in total.
Both builds passed 48 operator tests, 41 independent formula checks,
Ruff and Pyright.

### T370 results

On 2026-12-24, repeated [P112](#t345-results) at `cf2dd93` using Python
3.12.9, PyTorch 2.15.0 and the clean Transformers checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8` alongside the lock.
Use the [two offline batches](#p73-generative-cohort) and
[conformance export](../tests/evidence_conformance.py) with a fresh
`TRACER_AUDIT_GRAPHS` directory per build. Keep the same graph root for
the [operator audit](#t323-results) and [paired checks](#t333-results).

| Per build | Transformers 5.26.0 | Transformers 5.28.0.dev0 |
| --- | ---: | ---: |
| First public batch, prefill and decode | 15/19 | 15/19 |
| Expansion, prefill and decode | 54/56 | 54/56 |
| Strict passes / failed / unsupported | 69 / 2 / 4 | 69 / 4 / 2 |
| Independently verified layer labels | 2,324/2,770 | 2,324/2,770 |
| Reports with changed parameter breakdowns | 5/101 | 5/101 |
| Paired checkpoint inventories | 4/69 | 4/69 |
| Recorded FLOPs on 179 paths | 21,049,720,482,944 | 21,049,720,482,944 |
| Separate expanded scalar FLOPs | 16,021,317,613 | 16,021,186,669 |
| Separate expanded comparisons outside SDPA | 175,094,695 | 175,065,127 |

Both batch commands returned 1 on each build. Every release retained
its P112 status. Llama-3.1-8B-Instruct remains gated outside the 75.
The checkout reaches vision validation for OCR and SVG where the lock
stops at mapping. The [six original release checks](#t365-results)
explain all 24 unsuccessful mode requests. Cross-runtime source review,
local CPU controls, the [Omni image path](#t366-results) and the
[FLUX text handoff](#t367-results) are separate evidence. No serving
runtime, remote model code or pretrained weight payload was used.

#### Inventory and mutation checks

All 32 original and 64 of 69 additional reports matched P112 byte for
byte. Only 11 breakdown values changed. [RWKV](#t346-results) moved
63,719,424 elements to the FFN and 1,536 to normalization. The four
[LFM2 models](#t347-results) moved 881,141,760 ShortConv elements from
`other` to `attention_or_ssm`. Zamba retained its bridge projections.
All unique and active totals held. The full-model checks covered 621
category values and 276 buffer totals. The 69 decode summaries agreed
with their graphs. Each build rejected 207 cache edits covering 69
dtypes, 69 owners, 63 offsets and six fixed state sizes.

Both [field score files](#t329-results) matched P112 exactly. Of 1,666
positions, 1,063 matched, disagreed on change and became unknown on
removal. Another 599 lacked a comparison and four were inactive.
All [13,850 report edits](#t352-results) failed graph binding. Independent
checks caught 2,324 changes and 2,324 omissions, up from 1,169 each.
The [446 remaining labels](#t352-results) still lack an independent
interpretation. All 12 mixed schedule reorders, 17 group swaps and
52 duplicate indices failed. Projection checks covered 22 GQA, one MHA
and four MLA models. The other 42 have no geometry score. Nine routing
checks covered 477 routed and eight dense layers. Batch visits remain
unknown on the release traces.

All seven paired artifacts matched [T358](#t358-results). The five
earlier artifacts matched P112. Removing just the two new archive entries
reproduced the P112 layout audit. Two direct layouts and two partial
layouts with independent conversions leave 65 without paired archives.
All 138 native weight observations remain `absent`.

#### Graph and arithmetic differences

Compared all 108 prefill and 71 decode graphs per build. In addition to
the five breakdown corrections, 192 source locations shifted by 34 lines
in `meta_loader.py` and the embedding fixture used a fresh temporary
directory. The checkout also reversed the order of two OLMo 3 rotary
branches. Its `Olmo3Model.forward` iterates over a set of layer types.
Running `generative_cohort.replay` for `allenai/Olmo-3-1025-7B` in fresh
processes with `PYTHONHASHSEED=1` and `2` reproduced both orders in each
build with identical reports. In both modes the cosine and sine edges
retained the matching frequency buffer and scale at each consumer,
1.0 for sliding and 1.2079441541679836 for full attention. Substituting
the full scale in the sliding branch failed this local comparison.

The fresh audit matched [T369](#t369-results) except for the digest
of the corrected reports. Relative to P112, [squares and residuals](#t368-results)
added 19,178,816 scalar operations and Softplus added 34,728,064
comparisons. Recorded work and SDPA subtotals were unchanged. All
41 formula checks passed. The original 31-path diagnostic gained
36,352 traced and 1,163,264 expanded operations, one non-floating
classification and 302,592 comparisons across three unknown Softplus
sites. All 179 paths retain partial coverage. There are 736 arithmetic
gaps including 327 unknown Softplus branches, four bias gaps and 48
separately classified weight updates.

#### Compatibility and local tests

All seven cached snapshots and all six drift comparisons matched P112.
The ten original, eight batch and two cached measurement differences
persisted without gains or losses in coverage. Only effective UMT5
returned 1 for `/identity/config_sha256`. Generated GraphIR and checked-in
Model Evidence schemas were unchanged. Both P93 and current Rust readers
validated 101 reports and five paired exports and agreed with Python
on the 69 decode profiles. The current reader also read the P112 reports.

Each build passed 1,211 offline Python tests and six additional generation
checks. The 19 warnings matched P112 by normalized message and test across
eight cases. Ruff lint, formatting, tab and production Rust checks passed.
Each build passed rustfmt, wasm32, three Clippy configurations, 90 CLI
feature tests, 48 pure Rust tests and two reader example tests. The unpacked
crate passed the latter 48 plus two outside the checkout. Hosted CI was
not triggered.

The focused type check passed. A broader Pyright 1.1.414 run on
`src tests scripts examples/read_evidence.py` found 26 diagnostics in
four of 60 files. Running the same command on `1c6b7f1` in each
environment reproduced every diagnostic by file, source text and message.
They remain in `diffusers_loader.py` (5), `test_calibration_offline.py`
(9), `test_meta_loader.py` (10) and `test_tracer.py` (2). A separate run
on the other 56 files passed in each build.

## P123–P125 Decoder attention evidence

At P122 (`b14bb0e`), 13 of 69 passing releases supply all 446
uninterpreted labels. All 446 say `full_attention`. The agreement between
the report and its graphs does not establish that meaning. The generic
fallback can also follow a foreign `use_sliding_window` flag or preserve a
conflicting list on a decoder that constructs just one causal mask.

1. **T371**. Exercise Granite, Granite MoE, OLMo, OLMo2, OLMoE, Falcon,
   Nemotron and Phi on six CPU tokens. With the ordinary causal mask the
   final query sees six keys even when an unused flag requests three.
   Check every row, retain Falcon's distinct stack and test ALiBi separately.
   Check official causal modules against every original label. Reject
   conflicting schedules before folding. Scope results to the tested
   attention implementations, especially for optional backend arguments.
2. **T372**. Compare Dots1, Qwen2 MoE and SmolLM3 with effective windows
   off and on. For a three-token window a sliding final query sees keys
   3–5. Follow the actual per-layer selector. Check the SmolLM3 rotary
   flag separately, including the case where two full layers differ only
   in rotation. Reject invalid schedules and preserve the representatives.
3. **T373**. Only 27 of 69 releases have a geometry check. Extend the
   existing projection and SDPA checks to additional separate Q/K/V
   layouts. Test full-width versus per-head normalization, bias, head
   divisibility, output ownership and equal-shaped K/V substitutions.
   Require both modes, including the decode cache origins. Fused and
   mixed rotary paths stay unscored by this check unless independently
   established. Inspect the failing branch if a new family cannot pass
   `pytest -q tests/test_generative_cohort.py -k projection`.
4. **T374**. Qualify both P122 environments offline. Replay the original
   batches, report the six failures separately, compare the 101 reports,
   179 paths and field scores, then mutate each label and each supported
   geometry. Run the warning guard, Ruff and focused Pyright. Keep the
   75 public inputs, the gated exclusion and the separate field, layer
   and geometry denominators. No protocol changes or new dependencies.

### T371 results

Both builds initially failed 16 CPU controls. Eight had no independent
score. The other eight mislabeled the second layer when an extra
`use_sliding_window=True`, `sliding_window=3` and `max_window_layers=1`
were present. All eight eager decoders used full causal masks on six
tokens without cache. Falcon's ALiBi changes the allowed scores while
preserving reachability. Tested all heads in the supplied masks, both
folding modes, missing and replaced labels, loss of causality and
conflicting lists. The release replay verified 324 more original labels
and rejected 2,648 changes and 2,648 removals per build.

This label describes the mask selector. Cache retention has its own
evidence. With an explicit `DynamicCache(config=cfg)` and six tokens,
then one more, all eight unmodified small controls held six then seven
keys per layer. Injecting the three-token window without a layer list
left two keys in both layers after prefill. Seven retained two after the
step. In the synthetic Falcon ALiBi control the official decode failed
combining widths three and seven on both builds. None of the ten real
pins uses this injected window. No FlashAttention behavior was inferred
from the CPU controls. Each build passed 317 cohort and configuration
tests plus focused Pyright. Ruff passed.

### T372 results

Eleven controls failed on each build before the change. A short SmolLM3
rotary list and a zero interval reached framework indexing and modulo
errors. An overlong list and a nonbinary value passed. Validate these
before construction, and check effective schedules again before folding.
The four-layer eager controls exposed the following key counts to the
sixth query with a three-token window.

| Decoder | Window off | Window on |
| --- | --- | --- |
| Dots1, threshold 2 | 6, 6, 6, 6 | 6, 6, 3, 3 |
| Qwen2 MoE, first three layers eligible | 6, 6, 6, 6 | 3, 6, 3, 6 |
| SmolLM3, rotary interval 2 | 6, 6, 6, 6 | 6, 3, 6, 3 |

Compare every mask entry, module selector and window. With rotation cosine
−1 and sine 0, SmolLM3's cached keys equaled the negative projection on
layers 0 and 2 and the unrotated projection on 1 and 3. Full masks on all
four retained two representatives. Reject changes to the selector, an
invalid effective window or a sliding SmolLM3 mask with the switch off.

Added 62 Dots1, 24 Qwen2 MoE and 36 SmolLM3 positions to the P122 replay.
Each build caught all 2,770 substitutions and 2,770 omissions, including
these 122. Both passed 328 cohort and config tests and the final 11 focused
controls. Ruff and focused Pyright passed.

### T373 results

Both builds missed removed output bias references on Qwen3 and DeepSeek
V2/V3. They also accepted an MLA projection fed by the original input
instead of the same-width merged context. Check the local linear inputs
and follow layout operations back to the exact SDPA in each block.
The attention tests also reject changed normalization axes at constant
size, including the flat OLMo2, OLMo3 and OLMoE projections versus
per-head Dots1. Phi uses a biased `dense` output. Qwen2 MoE selects
`qkv_bias` independently of its unbiased output. Mixed SmolLM3
requires each full module's rotary selector, including the absence of
rotation on unrotated paths. Without those selectors the standalone
graph check returns unsupported.

The additional families are Granite, Granite MoE, OLMo, OLMo2, OLMo3,
OLMoE, Dots1, Qwen2 MoE, SmolLM3, StarCoder2, Phi, Nemotron, Mistral
and Mixtral. The loader rejects indivisible head groups before folding.
On each build the P122 replay covered 48 of 69 pins, 1,875 logical
layers and 110 representative operations in 96 graphs. Changed K/V
weight IDs on 94 representatives and the MLA value port on 16, then
removed 102 output weight references and eight output bias references
individually. All 220 edits failed. The other 21 pins received no
geometry score. The comparison checks the projection and rotary paths,
without establishing frequency values or numerical equivalence.

Both builds passed 618 config, cohort, semantics and verification tests,
then 46 focused controls including a negative SmolLM3 index. Ruff and
focused Pyright passed.

### T374 results

Replayed [P122](#t370-results) at `c5e33fd` on 2026-12-24. Used Python
3.12.9, Torch 2.15.0, Transformers 5.26.0 and the clean 5.28.0.dev0
source checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
Use [both manifests](#p73-generative-cohort) and the P122 capture
steps, keeping a separate graph directory for each build. Compare
`layer_structure.verified`, `layer_structure.unknown` and
`attention_geometry` on each passing row of the two batch outputs.
Every other batch field, including each failure stage, matched P122.

| Per build | P122 | P125 |
| --- | ---: | ---: |
| Strict public releases, prefill and decode | 69/75 | 69/75 |
| Original layer labels independently checked | 2,324/2,770 | 2,770/2,770 |
| Releases with a projection geometry score | 27/69 | 48/69 |
| Logical layers in those releases | 1,155 | 1,875 |
| Representative SDPA operations across both modes | 62 | 110 |
| Comparable raw field positions | 1,063/1,666 | 1,063/1,666 |

The two batch commands returned 1 on both builds, retaining 15/19 and
54/56 passes. The lock had two failures and four unsupported releases.
The checkout had four failures and two unsupported releases. OCR and
Unlimited-SVG reached vision validation only on the checkout. The
[other four](#t365-results) remain xLSTM-7b, DeepSeek-V4.1-Flash,
Phi-3.5-MoE-instruct and OpenELM-270M. The gated Llama release remains
outside the denominator. No remote code, serving runtime or weight
payload was used.

#### Layer and projection checks

The 446 new layer checks cover 13 releases. Repeated [T352](#t352-results)
on the fresh graphs. All 13,850 single report edits failed graph binding
per build. The independent full-module checks rejected 2,770 substitutions
and 2,770 omissions. Also rejected 12 schedule reorders, 17 group swaps,
52 duplicate indices and 207 cache edits. The mask tests use small CPU
controls. The release checks use full meta modules and folded graphs.

Both builds repeated [T373](#t373-results) with 35 GQA, nine MHA and four
MLA releases. All 220 geometry edits failed per build. The 895 layers
outside that check span 21 releases. These counts include every layer
of each stack, including the non-attention layers of hybrids.

| Reason for no score | Releases | Layers | Evidence in both modes |
| --- | ---: | ---: | --- |
| Hybrid stacks | 10 | 378 | Attention alongside convolution, recurrence or both |
| Fused QKV | 4 | 172 | Three Phi-3 and one Falcon with a packed projection |
| Indexed MLA | 1 | 61 | DeepSeek V3.2 has a separate indexer |
| Recurrent stacks | 6 | 284 | Four Mamba, Falcon Mamba and RWKV have no SDPA |

#### Compatibility and regression checks

All 101 reports were byte-identical to P122 in each environment. Of 179
graphs, 155 were byte-identical. The remaining differences were 192
locations shifted by 32 lines in `meta_loader.py` with matching source
text, plus the temporary Qwen3 embedding fixture path. Both OLMo3 rotary
orders reproduced under hash seeds 1 and 2. Changing the rotary scale
failed the local comparison. The operator audits and both field score
files matched P122 exactly. All 179 compute paths remain partial. The
599 unknown and four inactive field positions remain separate.

The seven paired artifacts and four layout checks matched T358. Current
and P93 Rust readers validated the reports and five paired exports.
Both agreed with Python on 69 decode profiles.

Per environment, the offline warning guard passed 1,261 tests, with
the same 19 normalized warnings across eight cases as P122. Six additional
generation checks passed. Rustfmt, wasm32, three Clippy configurations,
90 CLI feature tests, 48 pure Rust tests and two reader example tests
passed. Ruff, formatting, tab checks and focused Pyright passed. Full
Pyright reproduced all 26 pre-existing diagnostics in the same four
files listed under [P122](#t370-results). Hosted CI and a fresh package
build were outside this run.

## P126–P129 Indexed MLA and packed attention

P125 (`bf697b4`) supplied a counterexample on both builds. In the
DeepSeek-V3.2 decode graph, find the first indexer `aten.topk.default`
and inspect its score input. The last axis is 1 even though SDPA sees
14 keys. The wrapper restored the 13 previous latent and rotary entries
but skipped `DynamicCompressedLayer.compressed_states["indexer"]`.
The full-model comparison also skipped this dictionary. Agreement on
that incomplete inventory let the defect through. Prioritize this
correction over expanding the 48 projection scores.

1. **T375**. Replay a tiny official CPU prefill and one decode step,
   retaining the indexer history. Compare logits and all cache streams.
   Bind the actual rank-three indexer tensor per representative, validate
   growth and include it in the per-sequence cache summary. For the pin,
   expect 61 × (512 + 64 + 128) BF16 elements per token. Reject a missing
   stream and a wrong token axis. Verify Rust invariant checks, previously
   emitted reports and the unchanged V2/V3 layout.
2. **T376**. Require full MLA and indexer projection shapes, head counts
   and layer ownership on V3.2. Follow the scored history and top-k
   indices to the SDPA mask. Test both sides of the selection budget,
   wrong ports, projection or mask substitutions and absent history.
   Account for the two official locations of the selector weight.
3. **T377**. Check Phi-3's three contiguous slices against the packed
   linear output and each SDPA branch. For four query heads and two KV
   heads of width eight the boundaries are 0, 32, 48 and 64. An exchange
   of K and V preserves shapes. Require the original intervals, rotary,
   output and cache paths on both modes.
4. **T378**. Check Falcon-40B's grouped layout. Each group contains its
   query heads followed by key and value. Verify the actual transposed
   weights, local matrix products and group selectors. Keep unsupported
   Falcon variants separate unless directly tested. Do not infer group
   order from the total packed width.
5. **T379**. Repeat both offline suites and both public batches. Compare
   the 101 reports and 179 graphs to P125, isolate the V3.2 decode
   differences and check geometry mutations on both builds. Retain the
   original public denominator, exclusions and partial compute status.
   Check current and older readers separately. No model payloads,
   remote code or downstream changes.

Reproduce the controls with `pytest -q tests/test_generative_cohort.py
-k 'indexed or packed'` in each environment. A passing graph alone cannot
establish numerical equivalence on a release.

### T375 results

On both builds the two-layer control previously counted 12 elements
per token per layer instead of 20. The decode wrapper accepted four
state tensors where native prefill produced six. All three new Python
tests and the Rust integration test failed before the change.

The CPU replay used two five-token sequences, then one new token each.
Logits and all six returned tensors matched native execution. Inputs
were unchanged. Folded and unfolded BF16 controls grew by 80 bytes per
sequence per token. A missing input or a shortened output failed.
The Rust graph validator now requires V3.2 indexer history. Re-export
older V3.2 decode graphs before using this check. The evidence schema
and the two-stream V2/V3 convention are unchanged.

For the original DeepSeek-V3.2 pin, the two representative top-k inputs
now see 14 keys on decode and eight on prefill on both builds. The
independent native cache comparison covers 61 layers, 42,944 elements
and 85,888 BF16 bytes per token, up from 70,272 bytes. The 15,616-byte
increase is 61 × 128 × 2. Both strict two-mode replays passed, along
with 59 targeted Python cases, the Rust integration control, Ruff,
format checks and focused Pyright.

### T376 results

The two original V3.2 graphs per build now pass the MLA geometry check
after T375. Both implementations have 64 index heads of width 128 and
a 2,048-token budget. The lock uses a matrix product and a local scoring
weight. The checkout uses an einsum and a selector submodule. Require
the query residual, normalized index keys and head weights at their
respective operands. Follow selected indices through optional padding,
rank lookup and the scatter position input to the local SDPA mask.

A six-token control tested budgets three and nine. Both builds rejected
a score-for-index change, a wrong budget, a missing mask, a disconnected
key projection and a wrong history owner. The first check of mask
ancestry missed a scatter index bypass on the lock because a separate
validity input preserved the dependency. Checking the position operand
caught it on both builds. Invalid index widths, head counts and budgets
failed before folding. Transformers already rejects a null query rank.
Both builds passed 75 focused tests, Ruff and focused Pyright. These
checks establish data paths and shapes. They do not establish the
numerical ranking of release tokens.

### T377 results

Both builds initially lacked the three geometry scores in the small
controls and allowed eight query heads with three KV heads. The controls
now cover MHA, GQA, MQA and partial rotation. They reject an altered
module head count, wrong slice axis, exchanged K/V intervals, wrong
cache ownership and a missing packed weight.

The releases are Phi-3-medium-4k-instruct, Phi-4-mini-instruct and
phi-4. The medium and phi-4 projections split 7,680 rows into 5,120,
1,280 and 1,280. The mini splits 5,120 into 3,072, 1,024 and 1,024.
All six saved paths per build passed as GQA and all six exchanges of
equal-width K/V intervals failed. Both builds passed 53 targeted tests,
Ruff and focused Pyright.

### T378 results

Both builds verified Falcon-40B in both modes. Its 9,216 projected
rows form eight groups, each with 16 query heads, one key and one
value of width 64. The output uses a separate transposed weight.
Swapping the two selection indices failed on both release graphs.

Small controls rejected an indivisible group count, a module count
change, exchanged selectors, a wrong group view, a changed flatten axis,
a residual bypass and a substituted matrix. Legacy multi-query retains
one KV head even with an unused KV setting. Legacy, biased and ALiBi
controls received no geometry score. The first standalone check marked
ALiBi as a conflict. It now leaves an absent rotary branch unscored,
while the full RoPE check still requires both rotations. Each build
passed 59 focused tests, Ruff and focused Pyright.

### T379 results

Replayed [P125](#t374-results) at `bfa7a77` with Python 3.12.9,
Torch 2.15.0, Transformers 5.26.0 and the clean 5.28.0.dev0 checkout
at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. The two offline public
batches returned 1 with 15/19 and 54/56 passes in each environment.
The same [six releases](#t365-results) remain unresolved. The lock
reported two failures and four unsupported configurations. The checkout
reported four failures and two unsupported configurations. One gated
Llama release remains outside the denominator. No weights or remote
code were used.

| Per build | P125 | P129 |
| --- | ---: | ---: |
| Strict public passes | 69/75 | 69/75 |
| Independently checked layer labels | 2,770/2,770 | 2,770/2,770 |
| Releases with projection checks | 48/69 | 53/69 |
| Logical layers in those releases | 1,875 | 2,108 |
| Representative SDPA operations in both modes | 110 | 122 |
| Comparable positions in the fixed field audit | 1,063/1,666 | 1,063/1,666 |

Geometry covered 39 GQA, nine MHA and five MLA releases. The 16 others
are ten hybrids (378 layers) and six recurrent stacks without SDPA
(284 layers). Repeated T374's 13,850 report edits, 2,770 label changes,
2,770 omissions, 12 schedule reorders, 17 group swaps, 52 duplicate
indices and 207 cache edits. Both builds detected them all.

Each build also rejected **254** geometry edits on the 106 fresh graphs.
For every representative, exchange separate K/V weights (94), change
the MLA value port (20), exchange Phi intervals (6) or exchange Falcon
selectors (2). Then remove the output weight (114) or bias (8). On V3.2
replace the selected indices with scores (4), remove the mask (4) or
exchange the two decode history owners (2). Restore each edit in isolation
and require the original score again.

#### P125 differences

Only the DeepSeek-V3.2 decode trace changed in the 101 reports. Of 179
graphs, 154 were byte-identical. Besides the corrected decode graph,
24 graphs differed only in temporary fixture paths or 192 source line
locations with unchanged source text. Both OLMo3 rotary order controls
and the scale mutation passed. The two field audit files stayed identical,
with 599 unknown and four inactive positions.

For the original V3.2 pin (`a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`),
replay decode at batch one with 13 past tokens. The additional query-key
products and head reductions cost 2 × 61 × 13 × 64 × (128 + 1) =
13,094,016 matrix FLOPs. This raises the expanded count from
101,631,843,968 to 101,644,937,984. The separate scalar and comparison
counts each grow by 50,752. SDPA work stays constant. Expanded activation
bytes increase by 2,114,748 on the lock and 1,505,724 on the checkout.
The two traced index writes remain opaque. All 179 compute paths remain
partial, including 736 arithmetic gaps and four bias gaps.

The seven paired artifacts and four layout checks matched T358. Current
and P93 Rust example readers agreed with Python on 69 decode profiles.
Both read all 101 reports and the five paired exports. The current Rust
graph validator rejected the P125 V3.2 decode graph with
`missing present_indexer_0` and accepted the corrected graph. Both
reports passed structural document validation. Replaying the older
report through the Python source comparator also passed strict mode
despite its missing history. This last result motivates T380.

Each environment passed 1,280 offline tests with the same 19 normalized
warnings in eight cases, and six additional generation tests. Rustfmt,
wasm32, three Clippy configurations, 91 CLI feature tests, 48 pure Rust
tests and two reader example tests passed. Ruff, formatting and focused
Pyright passed. Broad Pyright reproduced the same 26 diagnostics as P125
in four files. Hosted CI and packaging were outside this run.

## P130 Verify indexed decode reports offline

At P129, run the strict source comparator on the P125 and P129 V3.2
reports with the same original config. Both returned success on each
build. The old 70,272-byte slope lacks all 61 index keys, so it cannot
support a strict indexed decode claim. A current GraphIR validator can
detect this, but a report consumer may no longer have the original graph.

**T380**. Compare the declared V3.2 widths with all three past/present
tensor pairs for every recorded representative in a text decode trace.
Use the trace batch and cache length. Check the per-layer sequence,
total elements and bytes against the original depth and observed dtype.
Reject an incorrect declaration, missing owner or reordered axes, including
the case where the aggregate was manually corrected. Keep absent evidence
distinct from mismatches. Strict decode must require a positive result.
Keep prefill and other families unchanged. Run the old and new strict
comparisons, the fixed 69 passing inputs and focused tests on both builds.
Do not change the wire format or the original 17-field audit denominator.

### T380 results

On both builds the P125 and P129 V3.2 reports originally returned 0
for the following command. Use the same pinned config file for both.

```sh
python -m llm_dag_tracer.verify "$REPORT" "$CONFIG" --tracer "$BIN" \
  --component text --strict --require-mode decode
```

After the change P125 returns 1 with `field:indexed_cache` and P129
returns 0. The original bytes and the reported 85,888 bytes per token
agree in both current exports. The check compares logical layer growth
and representative inputs and outputs separately. A corrected total
alone cannot conceal a missing indexer. The folded and unfolded controls
also rejected a duplicate input, changed sequence length, wrong axes,
owner and dtype, and inconsistent layer, element and fixed byte counts.
Missing cache or unknown input evidence failed strict replay and stayed
unknown in exploratory mode. The prefill-only control passed.

Both environments repeated strict config and identity checks for the
69 passing two-mode pins and reproduced the two P129 field audit files
byte for byte. This adds a trace-specific check outside the fixed
1,666-position audit. Each environment passed the 639 config, cohort,
semantics and verification tests, Ruff and focused Pyright. The complete
offline and Rust suites ran at T379 before this Python comparator change.

## P131–P134 Hybrid attention verification

At `ca681af`, replay both P129 graph sets with the pinned original
full-depth meta models. All ten hybrid releases return no geometry
score. Group the effective layer types by full attention (or Zamba
hybrid) and check the corresponding modules and SDPA namespaces in
each export. Both builds give the following counts.

| Release group | Logical layers | With SDPA | SDPA calls per mode |
| --- | ---: | ---: | ---: |
| LFM2 and LFM2 MoE | 86 | 26 | 4 |
| Bamba | 32 | 3 | 1 |
| Granite MoE Hybrid | 80 | 8 | 2 |
| Nemotron H | 56 | 4 | 1 |
| Qwen3 Next | 48 | 12 | 1 |
| Zamba | 76 | 13 | 13 |

Set `model.config.num_key_value_heads` to three (five for the 12-head
Granite) and repeat `plan_layer_folding(model.config)`. Only Qwen3 Next
rejects the invalid group on either build. The original inputs use
integer KV repetition. Resolve each architecture's native schedule
before applying that rule.

1. **T381**. Reject incompatible grouping on active hybrid schedules
   before folding, including native index lists, aliases and legacy
   names normalized by Transformers. Preserve all-recurrent controls.
2. **T382**. Check the first eight releases against the complete
   schedule, actual attention modules and representative graph. Require
   exactly the expected SDPA owners, projection and normalization axes,
   rotary policy and cache inputs. Include folded and unfolded paths,
   changed late owners, missing calls and equal-shape swaps.
3. **T383**. Check Qwen3 Next's per-head double-width Q projection.
   Require chunk zero for the normalized query and chunk one for the
   sigmoid multiplier before the output. Mutate the ports and gate.
4. **T384**. Check Zamba's concatenated input, doubled width and tied
   projection identities across calls. Verify the cache at each actual
   call site even when the export lifts just one shared weight.
5. **T385**. Replay the original public pins and compare the baseline
   under both installations. Count actual attention layers separately
   from logical depth, test isolated graph edits and run offline gates.

Retain the existing geometry result and graph/report formats. A missing
SDPA schedule earns no geometry score. The six purely recurrent stacks
and the remaining 312 hybrid positions have no standard attention
projection to score. Zamba's 13 hybrid calls also execute Mamba. This
work does not establish recurrent arithmetic or numerical equivalence.

### T381 results

Before the change all six new synthetic cases accepted invalid active
groups. After the change both builds rejected all ten original model
mutations above, including the existing Qwen3 Next control. All six
inactive schedules still accepted the unused ratio with and without
folding. Both builds passed 263 config tests, Ruff and focused Pyright.

### T382 results

Five positive synthetic controls returned no geometry at T381.
Both builds now pass those cases, the convolution-only unscored
control and 36 adjacent projection, hybrid and packed checks. Mutations
covered late owners, schedule changes, extra and missing SDPA calls,
swapped K/V inputs, LFM2 norm axes and Granite rotary selection.
Focused Pyright and Ruff passed.

On the original eight pins each installation returned GQA for both
modes. There are 41 attention positions across 254 logical layers and
eight SDPA calls per mode. The two Granite releases disable RoPE. A
synthetic Granite case enabled it. The graph-only path comparator
requires the full-model owner's rotary selection for a positive result.

### T383 results

The two new controls returned no score at T382. On the original
Qwen3-Next-80B-A3B-Instruct pin both builds now verify GQA at 12 of
48 positions using one full-attention call per mode. For 16 heads the
projection emits 16 × 2 × 256 = 8,192 values per token. Separate the
query and gate within each head before flattening the gate to 4,096.

Both builds rejected either swapped port, a different split axis, a
changed sigmoid, addition, a broadcast gate, a flattened norm input
and a truncated late Q weight. The broadcast control initially passed
until the product input widths were compared. The lock uses a second
type_as input where the checkout uses a dtype cast. Both passed 19
selected tests, Ruff and focused Pyright.

### T384 results

Both new controls returned no score at T383. Both builds now verify
13 unfolded Zamba-7B-v1 calls per mode with 16 heads of width 464.
The 3,712-wide state precedes the original embedding, giving 7,424
inputs to each shared projection. The export lifts layer 73's weights
for every call. Each role has one full-model parameter object and 13
graph names. The history owners are still the 13 distinct call indices.

Tests changed a shared parameter, tied different roles, removed an
alias, reordered inputs and substituted an earlier query or cache.
An isolated swap of two same-kind unfolded mappings initially passed
the geometry check. Requiring the original index on each unfolded
call caught it. Both builds passed 23 focused cases, Ruff and focused
Pyright.

### T385 results

At `53a7c22` on 2026-12-24, repeated the [P129 replay](#t379-results)
in offline mode. Both builds used Python 3.12.9 and Torch 2.15.0. The
locked Transformers version was 5.26.0. The clean source checkout was
5.28.0.dev0 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.

Use the [two public batches](#p73-generative-cohort) with separate graph
roots as in [P122](#t370-results). Both commands returned 1 per build.
Both retained 15/19 and 54/56 strict passes, with the same
[six unresolved pins](#t365-results). One gated Llama release remains
outside the 75. The lock has two failures and four unsupported inputs.
The checkout has four failures and two unsupported inputs.

#### Projection coverage

For each passing pin use the two captured graphs, batch one, eight
prefill tokens and one decode token after 13 cached tokens. Collect
each SDPA node's layer index from its namespace. Require exactly one
call per active representative. Expand the indices through
`original_layer_indices` and require the identical set in both modes.
For the ten hybrids, independently enumerate full blocks containing
query and value projections and check against the effective schedule.

| Per build | Releases | Logical depth | Positions executing SDPA | SDPA calls over both modes |
| --- | ---: | ---: | ---: | ---: |
| Attention at every layer | 53 | 2,108 | 2,108 | 122 |
| Mixed schedules | 10 | 378 | 66 | 44 |
| Mamba, Falcon Mamba and RWKV | 6 | 284 | 0 | 0 |
| Total | 69 | 2,770 | 2,174 | 166 |

The 63 scored releases comprise 48 GQA, ten MHA and five MLA.
Every observed SDPA representative passed projection verification.
The 596 positions without SDPA include convolution, recurrent and MLP
blocks. Zamba's hybrid layers also use recurrence. These numbers give
no additional coverage of recurrent arithmetic.

Both builds rejected **466** isolated geometry changes each. Repeated
the 254 [P129 edits](#t379-results). For each of 44 additional calls
exchange K/V weight IDs, remove the output weight and suppress the call
individually. Change the history owner for each of the 22 decode calls.
For Qwen3 Next change either chunk port or replace sigmoid with tanh
in each mode. For all 26 Zamba calls remove a Q alias or reverse the
concatenation. Restore the original graph and require its score again.
The adjacent checks also rejected 13,850 report edits, 2,770 changed
labels, 2,770 omissions, 12 schedule reorders, 17 group swaps, 52
duplicate indices and 207 cache edits per build.

#### Synthetic controls

Separately ran tiny CPU attention modules with FP32, seed 385 and
random local parameters. For Qwen3 Next use four 16-wide heads, two
KV heads, a biased projection, two sequences of five tokens, identity
rotation and a causal mask. Compare eager output with an independent
SDPA calculation using even and odd slices of the projection reshaped
to eight 16-wide vectors. The maximum absolute difference on each
build was 5.96e-8. Swapping query and gate gave 0.393 and taking the
first four vectors as queries gave 0.305.

For Zamba, use the six-layer configuration from
[the shared-call test](../tests/test_generative_cohort.py).
Feed independent 128-wide inputs to the shared attention weights
at layers 2 and 5. After five tokens and after one additional token,
compare each cache key with the concatenation of that owner's direct
K projections. Each matched its own history and differed from the
other owner's history. These controls use no checkpoint payloads.

#### P129 differences and reader checks

Only the ten `attention_geometry` scores changed across the batch rows.
Both builds reproduced all 101 v1 reports byte for byte, including the
corrected DeepSeek-V3.2 history. Of 179 graphs, 155 were byte-identical
on the lock and 154 on the checkout. Checked 192 source line shifts
against identical source text in each build. One local fixture changed
temporary paths. The checkout's OLMo3 prefill also changed the order of
its two rotary frequency branches. Replayed hash seeds 1 and 2 and
matched each branch to its mask, frequencies and scale. Both rejected
a substituted scale.

The two field audits were identical to P129, with 1,063 matches, 599
unknown and four inactive positions. The arithmetic audit also matched
on 108 prefill and 71 decode graphs. All 179 remain partial, with 736
arithmetic gaps and four bias gaps. The four paired layouts and seven
artifacts matched the earlier controls. The current and P93 Rust readers
accepted all 101 reports and five paired exports, and agreed with Python
on all 69 decode profiles.

Each build passed 1,298 offline tests and six additional generation
tests. The 19 warnings in eight cases matched P129 after normalizing
the ordering of tensor attribute names. Rustfmt, wasm32 and all three
Clippy runs passed, as did 91 CLI-feature tests, 48 pure Rust tests
and two reader example tests. Ruff and focused Pyright passed. The
broad Pyright run reproduced all 26 existing diagnostics in four
files. No hosted CI, fresh packaging, serving runtime, remote model
code or checkpoint payload was used.

## P135–P152 Generative model verification

### P135–P138 Single-step generation

At `f71249d`, group the P134 decode graphs by the leading dimensions of
`input_ids` and the primary output. Five of 71 graphs (five of the 69
public passes) turn one token into 14 logits positions after 13 cached
tokens. The other 66 have matching axes. Both installations reproduce
this. For the four state-spaces Mamba releases and Falcon Mamba,
`prepare_inputs_for_generation` clears the mask on cached steps. The
tracer passes the full history mask into an elementwise product,
broadcasting a single token. Omitting it in a local control reduces
recorded matrix work by a factor of 13.99–14.00. The existing cache
check accepts both. On tiny CPU models the last logit and both states
also differ. Treat these five P134 decode measurements as invalid.

1. T386. Match the two official cached calls. Keep prefill padding and
   other families' masks. Compare short and long histories, folded and
   full exports. Check intermediate widths and work before the head.
2. T387. Verify the primary input and output for single-token causal
   decode, using official full-model outputs as an independent oracle
   and raw declarations where available for portable evidence. Test
   wrong batch, step, width, dtype, duplicate, stale and missing data.
   Preserve base models, scoring tasks and old structural readers.
3. T388. Use tiny seeded FP32 models for two or more cached calls.
   Compare full-prefix logits, native state, consumed history and
   returned tensors. Include a corrupted history with unchanged shape.
4. T389. Repeat the T385 qualification on both installations. Inspect
   the five deltas and every unrelated change. Compare the new graph
   totals with independent mask-free calls. Preserve the 75 public
   inputs and the separate gated exclusion. Test the old reports
   through both structural and strict checks.

### P139–P143 Recurrent computation

On the 69 P134 public decode graphs, group past convolution and
recurrent slots by representative and expand their layer maps.
There are 237 slots on 103 representatives and 584 logical positions
across 16 releases. Thirteen Zamba positions also have SDPA. Exclude
25 MLP-only positions. Keep these denominators separate from the
2,174 attention positions. A fixed byte count cannot prove an update.

Follow the called tensor ports from the original state and new input
through the update to each returned state. Check the native module,
schedule and folded indices. Distinguish in-place writes from returning
unchanged storage. T390 covers selective updates, T391 grouped SSMs,
T392 gated delta updates, T393 short convolutions and T394 RWKV and
Zamba. For each, require the original, an isolated same-shape edit and
an omission. Use local CPU controls when aliasing obscures provenance.
Keep unsupported paths unscored. Keep the existing graph format while
the observed ports suffice.

### P144–P149 Independent sources

T395–T397 start with four paired public releases, 599 unknown field
positions and the existing expert activity checks. Prefer different
architectures with pinned complete header sets. Validate configuration
digests, tied identities and packed axes before comparing counts.
Record unavailable metadata and inactive values separately.

T398–T400 start from the [six original releases](#t365-results).
For each unresolved claim compare two executable paths or document
the precise unavailable operation. Use local reviewed code and tiny
inputs. Keep adaptations, static source evidence, optional runtimes
and original framework passes separate. Re-run both original trace
commands before any promotion. No model weights or remote code.

### P150–P152 Qualification

T401 uses the corrected operator audit, with separate matrix,
elementwise, comparison and state-write totals. T402 compares broad
Pyright and per-test warning baselines with T385. T403 repeats the
offline gates in both builds and records remaining differences,
partial coverage and reader compatibility. Keep downstream presentation
and unrelated classical networks outside this work.

### T386 results

Both builds failed all four new tests before the fix. With a five-token
history and batch two the output was [2, 6, 128]. The two cached calls
now pass no mask to the model, preserving the wrapper signature and
prefill mask. The new tests cover both families with and without folding,
histories of 5 and 13, [2, 1, 32] mixer projection inputs and [2, 1, 128]
logits. Recorded matrix work and cache summaries stayed constant between
lengths. Both installations passed 11 focused cases, Ruff and focused
Pyright.

### T387 results

Nine new checks failed on both builds before this change. The
[portable comparison](../docs/model-evidence-v1.md#strict-and-exploratory-replay)
checks the declared or resolved causal class and the original vocabulary.
The full-model cohort also checks the actual native dtype, including
FP32 promotion. The independent Qwen3 controls now challenge 15 fields,
including two trace checks. Unknown dimensions failed as mismatches
until a separate symbolic-axis case was added.

Replayed the P134 public reports in each installation. Exactly the
five affected reports failed with `field:decode_output`. For each of
the other 64, independently duplicate the primary input or output,
set its length to 14, change dtype to int8, remove it or use a symbolic
length. Strict replay rejected 640 edits per build. The two builds
passed 250 tests, the Qwen3 loss checks with Rust validation, Ruff
and focused Pyright. The fixed 17-field configuration audit retains
its original denominator.

### T388 results

Ran the new CPU test first against `git archive f71249d src` in
separate temporary directories. Both Mamba cases failed on step one
and Qwen2 passed in each installation. The corrected implementation
passes all three with seed 388, two independent sequences, five initial
tokens and three further steps. Each step feeds back the prior wrapper
outputs and checks logits against both an uncached prefix and native
incremental execution. All four returned states match the native cache,
the input history remains unchanged, and swapping batch histories
changes the logits. All eight selected tests passed in both installations
along with Ruff and focused Pyright. These are random tiny FP32 controls.

### T389 results

Repeated the [P134 offline gates](#t385-results) on 2026-12-25
at `d81d9e1` with Python 3.12.9, Torch 2.15.0 and Transformers
5.26.0 and 5.28.0.dev0 (clean checkout
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`). Each build kept
15/19 and 54/56 strict public passes. The same
[six releases](#t365-results) remain unresolved and one gated pin
remains separate. The first and second batches each return 1 because
they include unresolved inputs.

#### Independent work comparison

Use each digest-checked original config in the
[expansion](../tests/fixtures/generative-expansion.json) with its full
layer count, the trace dtype and no weights. The following control
runs on meta with `cfg` loaded from that local snapshot. The counter
covers only the new step. The exported graph uses layer folding.

```python
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForCausalLM
from llm_dag_tracer import trace_model

for batch, past in [(1, 13), (2, 128)]:
  graph = trace_model(cfg, mode="decode", batch_size=batch, cache_len=past, enrich=False)
  with torch.device("meta"), torch.no_grad():
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    model.eval().requires_grad_(False).to(dtype=getattr(torch, graph.model.dtype))
    ids = torch.ones((batch, past), dtype=torch.long)
    cache = model(input_ids=ids, use_cache=True).cache
    step = model.prepare_inputs_for_generation(
      ids[:, :1],
      cache=cache,
      use_cache=True,
      is_first_iteration=False,
      attention_mask=torch.ones((batch, past + 1), dtype=torch.long),
    )
    assert step.get("attention_mask") is None
    with FlopCounterMode(display=False) as counter:
      logits = model(**step).logits
  assert graph.outputs[0].shape == list(logits.shape) == [batch, 1, cfg.vocab_size]
  assert graph.summary.full_flops == counter.get_total_flops()
```

| Release | P134 batch 1 | Corrected batch 1 | Corrected batch 2 |
| --- | ---: | ---: | ---: |
| Mamba-370M | 10,398,302,208 | 743,129,088 | 1,486,258,176 |
| Mamba-790M | 22,203,482,112 | 1,586,552,832 | 3,173,105,664 |
| Mamba-1.4B | 38,412,681,216 | 2,744,549,376 | 5,489,098,752 |
| Mamba-2.8B | 77,499,842,560 | 5,537,013,760 | 11,074,027,520 |
| Falcon-Mamba-7B | 196,155,015,168 | 14,013,169,664 | 28,026,339,328 |

Both builds matched every counter exactly. These are recorded FLOPs
at two per MAC. Elementwise work remains separate. The 69 current
decode reports passed the new input and output checks. Repeating the
[T387 edits](#t387-results) rejected 690 changes per build. Both Rust
readers and the CLI could still read the five stale reports, which
failed strict source comparison.

#### P134 differences

Of 101 reports, 96 remained byte-identical per installation. Only
the five decode results above changed. Each had five changed fields,
the output sequence dimension, traced and expanded FLOPs, and traced
and expanded activation bytes. Inputs, weights, state layouts, cache
summaries and layer maps were unchanged. Of 179 graphs, 172 on the
lock and 170 on the checkout remained identical. The other differences
were 65 line offsets to identical code per build, temporary paths
and the checkout's two OLMo3 rotary orders. Rechecked hash seeds
1 and 2 and the wrong-scale control as in T385.

The 108 prefill and 71 decode paths remain partial. Recorded FLOPs
fell by 320,044,908,544 to 20,729,688,668,416 in each build.
Scalar subtotals are 14,429,969,452 and 14,429,838,508 respectively.
Removing the five decode paths from each audit reconciled the node
categories, recorded and scalar counts and other operation totals.
SDPA counts were unchanged. There are still 736 arithmetic gaps
(including 327 Softplus sites) and four bias gaps. These totals
describe the test corpus at its measured input sizes.

Both builds repeated the T385 layer, attention and cache mutations
with the same outcomes. The 1,666 field positions, four paired layouts
and seven paired artifacts matched P134. Conformance now checks
327 matches, 327 changes and 270 losses. A first pass incorrectly
required decode controls for the prefill-only Qwen3 embedding fixture.
After scoping the test to actual decode traces, both complete replays
passed, including the embedding and causal controls. Both P93 and
current Rust readers accepted 101 reports plus five paired exports
and agreed with Python on 69 decode profiles.

#### Test runs

Per installation, 1,313 offline tests and six additional generation
tests passed. The 19 warnings across eight cases matched P134.
The prefill regression case was added after collection. Re-ran all
239 verifier tests including this case in both installations. Ruff,
focused Pyright, Rustfmt, wasm32, three Clippy runs, 91 CLI-feature
tests, 48 pure Rust tests and two reader example tests passed. Broad
Pyright still has the 26 earlier diagnostics. No hosted CI, packaging,
remote model code, checkpoint payloads or accelerator kernels were used.

### T390 results

At T389 a same-shape edge from the recurrent history directly to
the returned state passed the original cache check. The five new cases
failed in both installations. An additional wrong gate port still
passed until the readout check followed the gate back to the second
chunk. The [operator checks](../docs/model-evidence-v1.md#operator-path-checks)
now require convolution history plus chunk zero, the same window for
the tail and kernel, the final convolution position, time step and
B/C split ports, prior state times decay plus the new input term,
the stored update and the gated readout. Only the value port of a
write proves its source. The wrapper clones inputs before state writes.

Replayed the two T389 graph sets against the corresponding original
full models with `check_cache_step`. Five decode representatives cover
272 positions through the existing folding maps. For each model,
replace either output with its history, write back the unchanged
recurrent value, replace the new input term with the retained term,
exchange B for C, or change the gate or convolution chunk port.
Both installations rejected all 35 edits per build. Removing each
output separately gave ten unsupported checks. Prefill stays unscored.
Tiny unfolded controls also exchanged layers and bypassed the current
layer's normalized input. Both builds passed 174 semantic and cohort
tests plus Ruff and focused Pyright. The full T389 offline run predates
these graph-only checks. This establishes connectivity on the explicit
reference path. Fused accelerator kernels remain unobserved.

### T391 results

The T390 cache comparison did not check B/C source ports, grouping or
the value written back on these mixed stacks. Both builds failed five
new tests before implementation. A second control preserved the B width
by changing two groups of eight to one of sixteen. Both accepted it until
the group and repeated head axes were checked explicitly.

Use the T389 public graphs and corresponding full models with
`check_cache_step` and [`grouped_state`](../docs/model-evidence-v1.md#operator-path-checks).
Check input and output projections, depthwise kernel and state width
from the effective head count, head dimension, group count and state
size. Check every original module index against the schedule. The four
decode representatives cover 29 Bamba, 36 Granite 4.0 H Micro, 36 Granite
4.0 H Tiny and 27 Nemotron Nano 9B v2 positions. Exclude 25 pure MLP
positions. Per installation, all 28 separate substitutions (history
for each returned state, stale write, lost drive, stale readout and
either B/C swap) failed. So did four full-module group edits. Eight
missing outputs stayed unsupported.

Both T389 environments passed 176 semantic and cohort tests, Ruff and
focused Pyright. The shared window check also passed the five T390
replays and their negative controls. These are explicit reference
decode paths with separate full-depth shape checks. No fused kernel or
prefill update is scored.

### T392 results

The T391 checks left the recurrent part of Qwen3 Next unscored. The
two new folded and unfolded controls failed on both installations.
An additional sign mutation passed a dependency-only check. Verify the
negative exponential and the per-head softplus term explicitly. Check
the Q/K replication factor, value correction, both key-axis reductions
and the selected write into the same output buffer consumed by the
gated norm. Verify the full model and `delta_state` together using
`check_cache_step` on the T389 Qwen3-Next-80B-A3B-Instruct graph.

One decode representative covers 36 original linear layers. Both builds
rejected 14 same-shape substitutions per graph (eight split ports, two
stale states, dropped drive, retained-only write, memory and readout),
two reduction axis changes and three omissions. The public head widths
are both 128. The two-sequence test deliberately uses a rectangular
16 by 8 matrix, swaps its axes, and changes a folded owner's index.
On a seeded CPU model three successive steps matched full-prefix and
native incremental logits, all updated states and unchanged input
tensors. Swapped histories changed the output.

Both T389 environments passed 179 targeted tests, Ruff, focused
Pyright and all four T391 public controls. No claim is made about
the chunked prefill or fused accelerator path.

### T393 results

Both T389 environments initially failed the two LFM2 path tests and
the attention-only control. Check each original ShortConv module and
its cache index against the effective schedule. The trace must append
the product of chunks zero and two to the same history that receives
the tail. Only the final depthwise position can feed the chunk-one
gate and output projection. A pure attention stack is unscored and
has zero fixed state bytes.

Use `check_cache_step` and `short_conv` with the four T389 LFM2 decode
graphs. The 350M, 1.2B and 2.6B pins cover 10, 10 and 22 positions.
8B-A1B adds two dense and 16 routed positions on distinct convolution
representatives. In each installation all five representatives matched.
Reject seven substitutions per representative (B, x, C, bypass, current
token, stale return and stale write), five first-position edits and
two cross-owner edits on 8B-A1B. Five omissions gave unsupported.
Both builds passed 182 semantic and cohort tests, Ruff and focused
Pyright. No prefill convolution or accelerated kernel is scored.

### T394 results

The original cache checks accepted same-shape substitutions. The new
RWKV and Zamba controls initially failed in both builds. A second pass
found that an otherwise valid state update could still feed a corrupt
weighted output or bypass a residual join. Require both paths.

For RWKV-4-169M, check two shift histories, the time-first readout,
the decayed numerator, denominator and maximum, and each plane's stack,
write and return index. Across all 12 blocks, each build rejected 240
edits (five return swaps, five input owner swaps, five stale writes,
three cross-plane substitutions and two readout changes per block).
Removing each of the 60 writes individually gave unsupported.

Zamba-7B-v1 returns a reference to its recurrent input in the trace.
The wrapper clones it before the call. Every FP32 head slice must have
a distinct matching update, readout and position in the concatenation.
Check all 76 calls, including 13 with shared attention. At the first
and last plain and first and last hybrid blocks, each build rejected
32 edits to history, write destination, value, B/C or head order and
detected eight omissions. CPU tests on six layers compared all returned
states and logits for three successive steps. Output storage was
disjoint across slots and from every input. Separate RWKV tests used
FP32 and BF16 inputs. These small CPU runs cover aliasing that the
exported tensor edges alone cannot establish.

Reproduce using both T389 installations and the corresponding decode
graphs. Select the 69 public passes, retain graphs with past convolution
or recurrent inputs, check the original full model with `layer_structure`,
`attention_geometry` where applicable and `check_cache_step`. Count
distinct slot owners and sum their mapping multiplicities once each.

| Decode path | Pins | Owners | Fixed slots | Logical layers |
| --- | ---: | ---: | ---: | ---: |
| Selective | 5 | 5 | 10 | 272 |
| Grouped | 4 | 4 | 8 | 128 |
| Gated DeltaNet | 1 | 1 | 2 | 36 |
| Short convolution | 4 | 5 | 5 | 60 |
| RWKV | 1 | 12 | 60 | 12 |
| Zamba | 1 | 76 | 152 | 76 |
| Total | 16 | 103 | 237 | 584 |

All rows matched per build. The remaining 53 passes have no such
slots. Thirteen Zamba positions overlap SDPA. Do not add those twice.
Prefill is unscored for these paths. Each build passed 186 semantic and
cohort tests plus three targeted RWKV upstream and configuration tests,
Ruff and focused Pyright. This reuses the T389 graphs. It does not
rerun the full suite, qualify fused kernels or change the six unresolved
public inputs.

### T395 results

The three new controls failed against the original four pairs. Each
[archive](../tests/fixtures/headers/pins.json) includes the exact raw
config, original index and just the length and JSON prefix of each
shard. Use the T357 two-range procedure. All nine shards returned
HTTP 206 for both ranges. The final offset plus the prefix matched the
file size. No tensor payload or repository code was fetched.

| Original index | Shards | BF16 tensors | Unique parameters | Stored bytes |
| --- | ---: | ---: | ---: | ---: |
| [Granite 4.0 H Micro](https://huggingface.co/ibm-granite/granite-4.0-h-micro/blob/d5f01a3ea75f088947be3aae039f4ad52837dfde/model.safetensors.index.json) | 2 | 466 | 3,191,396,096 | 6,382,792,192 |
| [Falcon Mamba 7B](https://huggingface.co/tiiuae/falcon-mamba-7b/blob/080ad94b3619e2c2d0afa59bafdc6113465b7006/model.safetensors.index.json) | 3 | 643 | 7,272,665,088 | 14,545,330,176 |
| [Nemotron Nano 9B v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/blob/6533e8de2c68e4536bf7c411d7a3ce5734111476/model.safetensors.index.json) | 4 | 341 | 8,888,227,328 | 17,776,454,656 |

Full, uncast meta parameters agree on every name, shape, dtype and byte
count after accounting for two details. Granite has 467 logical names
but stores its tied table once. Its index metadata reports zero for
`total_parameters`. The independent counts above come from framework
objects and the tensor shapes. Nemotron matched only the head (1/341)
until the check inverted the official `backbone.` to `model.` rename
in both Transformers builds. Require a uniform legacy namespace on a
Nemotron H text graph. A mixed-name substitution and a neighboring
family failed. Changed dtype, transposed shape and corrupt shard digest
failed on each pin. The LFM2-2.6B revision returned HTTP 404 for the
sharded index. It is outside this archive set.

Replay the [two offline commands](../README.md) with
the T389 captures. Both modes passed direct layout checks on all three
additions. Seven of 69 now have paired inventories. Five have complete
direct coverage and two retain separate expert conversions. The other
62 have no paired archive here. The 138 original native observations
remain absent. Removing the three new archive entries reproduced the
T389 audit exactly. Its seven exported artifacts were byte-identical.
Both builds passed 102 targeted tests, Ruff and focused Pyright.
Current and P93 Rust readers validated all eight paired reports per
build, including the separate Qwen2.5-0.5B control.

### T396 results

The initial comparator tests failed in both builds. Moving a whole
field group to a different family or dropping the expansion checks
also passed the old gate. The replay now checks each supplemental
group against the original family and field gap counts.

Use the two T389 `tests/evidence_mutations.py` commands in the matching
installation. For scalar observations without a raw comparison, the
driver constructs an independent full-depth meta backbone using the
same original configuration. It compares self-attention K/V projections
at every layer, the selected T5 feed-forward activations, rotary module
settings, OLMoE normalization and the presence of shared expert branches
on the audited implementations. A changed final packed projection, a
spurious shared branch and a different Transformers version failed.
The ALiBi control left RoPE unscored.

| Supplemental field | Original and first cohort | Expansion |
| --- | ---: | ---: |
| K/V heads | 19 | 1 |
| Shared expert count | 6 | 8 |
| Shared intermediate width | 4 | 5 |
| Rotary base | 3 | 2 |
| Activation | 2 | 0 |
| Maximum positions | 1 | 1 |
| Normalization epsilon | 0 | 1 |
| Total | 35 | 18 |

In each build, 40 derived values, 12 framework defaults and one
configuration observation matched. All 53 single changes mismatched
and all 53 omissions returned unknown. Unrelated results were stable.
Removing `framework_checks` reproduced both T389 score reports exactly.

Of 1,666 positions across 98 components, the original raw comparisons
still account for 1,063 matches and four inactive positions. The
supplement takes combined matches to 1,116. The remaining 546 positions
comprise 389 zero inventories, 73 missing declarations and 84 layer
schedules (57 graph and 27 effective config). Keep separate layer tests
out of this scalar score. Zero inventory alone cannot prove inactivity.
The portable strict verdict and v1 document are unchanged. Both builds
passed 383 verifier and cohort tests, Ruff and focused Pyright.

### T397 design

In the T389 captures, seven native full meta models contain BF16 and
FP32 parameters. The traced weights are uniformly BF16. The current
shape comparison does not bind graph dtypes, aliases or bytes to the
full parameter objects. For example, the 26 FP32 routers in DeepSeek
V2 Lite add 26 × 64 × 2,048 × 2 = 6,815,744 bytes over the cast graph.

Extend the existing single-stack comparison to project original names
onto representatives, checking identity before counting distinct
parameters. Bind both graph summaries to the independently verified
expert banks and shared branches. Compare native, cast and header byte
totals separately for the seven paired releases. Test wrong aliases,
same-size dtype changes, displaced expert counts and missing evidence.
Leave quantized storage unknown without matching headers.

### T397 results

Five new folded, unfolded and inventory controls failed on each build
before the changes. Both T389 graphs now agree with the independent
full model on all 69 releases in each environment. The comparison
covers 834 routed banks across 18 releases, 10 releases with shared
branches, 28 with tied embeddings and 136 additional parameter names.
Zamba accounts for 109 of those names. Count aliases per original model
once across both modes. Missing heads or reciprocal names, unexpected
aliases, FP16 substituted for BF16, changed sizes and displaced expert
counts all failed. The per-token total includes all shared parameters,
the routers and the selected slices. Public batch selections remain
unknown.

Seven models had mixed native dtypes. The cast graph removed two bytes
per FP32 element on Zamba, DeepSeek V2 Lite, V2, V3, V3.2, R1 and dots1.
These are floating-point graph measurements even for configs with
quantization settings. Physical sizes need an independent inventory.

Replay the T395 paired audit with `--graphs`. Removing the additional
`archive.parameters` entries reproduced its full result on both builds.
Five pairs have identical native, graph and stored sizes. The other two
illustrate why none of the three can substitute for the others.

| Pair | Unique parameters | Active incl. embeddings | Native bytes | Graph bytes | Stored tensor bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V2 Lite | 15,706,484,224 | 2,661,150,208 | 31,419,784,192 | 31,412,968,448 | 31,412,968,448 |
| Bamba 9B | 9,780,235,392 | 9,780,235,392 | 39,120,941,568 | 39,120,941,568 | 19,560,470,784 |

DeepSeek stores BF16 routers and Bamba stores FP16 weights. The Bamba
config omits a dtype. No estimate of checkpoint storage is assigned to
the other 62 releases. Both builds passed 444 verifier, cohort and
checkpoint tests, Ruff and focused Pyright.

### T398 replay design

At T397 the meta cache writes unnormalized latent rows and placeholders
for the projection and gate. A same-shape K/V substitution also survives
OpenELM's shape checks. Keep the existing component boundaries. Feed
projected values and gates to the V4.1 cache and compare both BF16 stores
before FP4 with a full-prefix CPU calculation. A ratio-two group ending
at token 5 must rotate at 4. Compare sequential pre-block captures to
the DSpark input. Check Apple's cache outputs and attention sources on
full and folded graphs and compare nonuniform Q/K norms over consecutive
updates with an independent rotate-before-append path. Require rejection
of displaced, missing and swapped sources. These controls use local
implementations of the [T304](#t304-results) and [T320](#t320-results)
sources and never import author files.

### T398 results

The two author source hashes and all 21 [port](#t359-results)
[references](#t360-results) matched. Run the two test files
`tests/test_deepseek_v41.py` and `tests/test_openelm.py` with offline
pytest. Both T389 builds initially failed ten cases. Both now pass
154 cases, Ruff and focused Pyright.

* For DeepSeek, batches of two used prefixes 1, 5, 6 and 127, then five
  single-token updates per ratio (1 and 2). A full-prefix sigmoid
  calculation and complex rotation agreed with the streaming 512-wide
  main and 128-wide index stores at BF16 tolerances (atol 0.02, rtol
  0.01). Pending FP32 pairs matched exactly. Moving the group position
  and projecting an already rotated latent changed the results. Missing
  gates, broken continuity and changes or omissions in seven settings
  failed. The 37/38/39 four-stream taps matched a sequential capture
  over a six-token prefix plus three steps with synthetic residuals.
* For OpenELM, all three KV widths matched full causal attention and
  an independent rotate-before-append calculation on two sequences at
  offsets 13–16. A one-token offset error changed every comparison.
  Full and folded prefill and decode each rejected six path edits,
  including a rotated returned key and an incorrect split port.

These local CPU and meta replays exclude learned checkpoint values,
DeepSeek FP4 kernels, full parent execution and native port runtimes.
Neither release gains an original strict pass.

### T399 replay design

At T398 the Phi tests stop at router scores and rotation tables.
Compare actual eager and batched expert outputs with a scalar two-pass
selection and independent gate/up projections. Cross 4,096 with a final
query and all keys, isolating a stale short cache from a full rebuild.
Check the last router in the original inventory. For the native xLSTM
control, verify the three decode writes against the actual inputs and
readout. Carry the [T364](#t364-results) FP64 reference through a second
chunk boundary with split calls and the emulated padding convention.
Challenge wrong states and gates without changing their shapes. Keep
both original releases outside strict success.

### T399 results

Both T389 installations initially accepted a changed Phi router and
a stale xLSTM write. Both now pass 73 tests across `tests/test_phimoe.py`
and `tests/test_xlstm.py`, Ruff and focused Pyright. The 20 port file
references and the [Microsoft source](#p97-phi-35-moe) matched their pins.

* Phi's 16-expert CPU control used width 16, intermediate width 7,
  four synthetic tokens, signed and tied scores, and two passes with
  epsilon 0.01. Eager and batched matrix multiplication matched the
  scalar selection, weights and projected output. Swapping gate and
  up changed both outputs. The full meta check requires one score per
  expert and an inference router at every layer.
* With one synthetic 128-wide head, built-in rotation plus SDPA agreed
  with the author's long-context formula at length 4,096 and diverged
  at 4,097 and 4,098. Reusing 4,096 short keys at the crossing also
  disagreed with a full rebuild. After rebuilding, appending the next
  long key matched. The [T361](#t361-results) discrepancy affects
  attention outputs even when the two magnitudes agree.
* Native xLSTM decode rejected seven mutations covering stale C, n
  and m, Q/K exchange, forget input, denominator epsilon and missing
  output. A 63 + 1 + 65 split with and without emulated padding matched
  the FP64 recurrence across 129 positions for output and all states
  to 1e-6 absolute on the [T364](#t364-results) small CPU geometry.
  The requested Triton kernels and Metal remained unexecuted.

The original task and kernel restrictions are unchanged.

### T400 replay design

The T399 image controls start after preprocessing. A nominally correct
shape can still contain a stretched SVG canvas, reordered crops or a
zero-sum view that the release would skip. Use synthetic Pillow inputs
and a second pixel calculation with torchvision. Follow [T339](#t339-results)
for the OCR crop threshold and raster order and [T363](#t363-results)
for the prepared SVG canvas. Keep one image and four synthetic text IDs.
Validate provenance, pixel consumers, insertion, logits and the 12 KV
pairs at both parent boundaries. An image bypass, a stale or mislabeled
cache and a changed resolution must fail independently. Repeat T340 on
all six original pins and compare the failure stages.

### T400 results

Both T389 builds passed 72 offline tests in `tests/test_deepseek_ocr.py`,
Ruff and focused Pyright. Both author hashes and all 13 port references
matched. Local `ParentReplay.prepare_prompt` accepts a Pillow image for
the selected grid and returns synthetic surrounding IDs, BF16 global
pixels and any local views. The tokenizer and remote code never run.

For both releases the CPU values agreed exactly with torchvision
normalization on separately assembled canvases and crops. The default
OCR example gave 273 slots. The [SVG recipe](#t363-results) composited
alpha onto white and padded to 2,048 square with RGB 127 for 1,057
slots. Stretching the image changed the values. The 2×1, 1×2 and 2×2
crop controls produced 483, 493 and 693 slots respectively. Tiled SVG
is a separate test of the default infer path. All eight synthetic inputs
also passed through the local meta parent with 24 cache outputs.
Mismatched grids and zero-sum inputs failed. These checks cover CPU
branch selection only. No CUDA reduction or original parent ran.

Four graph pairs rejected disconnected pixels, skipped insertion,
reversed final K/V sources, wrong dtype and absent cache output.
A separate decode check exposed a shared metadata object that allowed
an edited revision to change its own reference. Captures now isolate
the reference and reject changed digests, inputs and previous owners.

Rechecked every revision, config hash, family and first architecture,
then repeated [T340](#t340-results) in both modes and compared all 24
diagnostics with [T365](#t365-results). All stopped at the same stages.
The six original releases remain unverified. The last public strict
baseline remains 69/75 with one separate gated exclusion.

### T401 counting design

Rank the 179 T389 paths by expanded output size. Softplus leads with
17,901,696 elements at 327 sites. Its branch is unknown. The next
candidates are four GPT-2 XL addmm biases (5,529,600), complex products
(2,361,888), Qwen2-Audio average pooling (960,000) and RWKV maxima
(165,888). Check explicit unit-scale addmm with a verified 2MKN
matrix count, real expansions of rotary arithmetic and complete pooling
windows. Keep comparisons and named functions separate. Only read
static shapes, operands, overloads and counters. Require independent CPU
identities, invalid inputs and omitted evidence. Retain unknown writes
and nonfinite clamp bounds. Replay the original evidence byte for byte
and reconcile changes against hand totals before accepting the audit.

### T401 results

Replayed the T389 captures via `tests/operator_gaps.py` on each
installation. All 101 evidence exports matched byte for byte. The
179 paths retain their original matrix and SDPA counters. The separate
[operator diagnostic](../docs/model-evidence-v1.md#operator-work)
resolved 400 of the 736 arithmetic sites and all four bias sites.
The 48 weight updates remain excluded.

| Additional work | Expanded real scalar operations per installation |
| --- | ---: |
| Four GPT-2 XL bias additions | 5,529,600 |
| 2,361,312 complex products at six each | 14,167,872 |
| 576 real scales and 576 polar pairs at two each | 2,304 |
| Qwen2-Audio pooling over pairs | 1,920,000 |
| RWKV reverse subtraction | 92,160 |
| Division of top-k values or gathered activations | 42,430 |
| Reciprocal | 96 |
| Total increase | 21,754,462 |

The new scalar subtotals are 14,451,723,914 on the lock and
14,451,592,970 on the checkout. The separate units gained 246,634
comparisons, 576 sine and cosine calls each, 112 powers and 32 each
of abs and sign. The remaining 336 gaps are 327 data-dependent Softplus
sites, five scatter additions with unverified index values and four
nonfinite clamp upper bounds. All traces retain partial coverage.

Both builds passed 296 operator and verifier tests, 41 independent
formula replays, the aggregate delta checks above, Ruff and focused
Pyright. The pool controls include two legal width/stride pairs (2/2
and 3/1) with equal output size and different costs.

### T402 diagnostic design

Both full Pyright runs at T401 reproduced 26 errors in four files.
Resolve the five production errors by narrowing valid layer counts
and callable methods. Check malformed Boolean counts and absent
methods. Use concrete test config/output types and literal case tables
to remove the 21 fixture diagnostics. Keep the 19 T389 runtime warnings
visible. Limit repeats by reviewed test and warning category, allowing
a warning to disappear. Confirm that extra copies, altered origins and
attributes still fail without changing Python's warning filters.

### T402 results

Both builds went from 26 errors to zero diagnostics across all 60
files with `pyright --pythonpath "$VIRTUAL_ENV/bin/python" src tests
scripts examples/read_evidence.py`. Ruff check and format passed.
The two new tests failed before the change. A Boolean can no longer
enter a layer count as an integer. A single stream with three layers
still maps to three repeats. An absent or tensor-valued codec method
fails at the method boundary. Serialized FP8, AWQ and YaRN fields go
through the framework configuration reader.

Each installation passed 60 focused tests. Comparing by test, warning
category and message after sorting tensor names reproduced all 19
warnings across eight cases from T389. Twelve assignments involve
LSTM flat weights, three Mimi codebooks, two Oobleck convolution
weights and one RG-LRU state. The nineteenth is the Oobleck dependency
calling the deprecated Torch weight normalization API. Keep these
visible during export. The guard rejects changed paths, unknown
origins and counts above the reviewed per-test, per-category maxima.
Fewer warnings are allowed. These observations do not establish
runtime state equivalence for an exported module.

### T403 results

On 2026-12-25 at `f492d1d`, repeated the [offline captures](#t370-results)
with Python 3.12.9, Torch 2.15.0, locked Transformers 5.26.0 and a clean
5.28.0.dev0 checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
For each public pin, use the original task class, batch one, eight
prefill tokens and one decode token after 13 cached tokens.

| Check | Locked | Checkout |
| --- | ---: | ---: |
| First batch | 15/19 | 15/19 |
| Expansion | 54/56 | 54/56 |
| Strict passes / failed / unsupported | 69 / 2 / 4 | 69 / 4 / 2 |
| Layer labels verified | 2,770/2,770 | 2,770/2,770 |
| Paired checkpoint inventories | 7/69 | 7/69 |
| Recorded FLOPs across 179 paths | 20,729,688,668,416 | 20,729,688,668,416 |
| Separate scalar FLOPs outside SDPA | 14,451,723,914 | 14,451,592,970 |

Both public commands returned 1 in each environment. All 24 direct
requests for the [six unresolved releases](#t365-results) reproduced
their earlier errors. The checkout stops at vision validation on OCR
and SVG where the lock stops at model mapping. Keep gated
Llama-3.1-8B-Instruct outside the 75. The local [OpenELM and V4.1](#t398-results),
[Phi and xLSTM](#t399-results) and [OCR and SVG](#t400-results) controls
do not establish original parent execution.

#### Coverage and regression checks

* [Parameter and alias checks](#t397-results) agreed with both graphs
  for all 69 releases, including 834 expert banks and 136 additional
  parameter names. The [paired replay](#t395-results) reproduced all
  ten artifacts byte for byte. Seven releases have paired inventories.
  The extra Qwen2.5-0.5B control and the Phi inventory and OCR interface
  files are separate. Physical storage remains unknown for the other 62.
* [Field comparisons](#t396-results) reproduced 1,116 matches, four
  inactive positions and 546 unscored positions out of 1,666. Each
  build rejected 13,850 report edits, 2,770 changed and 2,770 omitted
  layer labels, 12 schedule reorders, 17 group swaps, 52 duplicate
  indices, 466 attention edits, 207 cache edits and 690 decode I/O edits.
* The [state checks](#t394-results) matched 237 decode slots on 16
  releases and 584 layer positions, including 13 hybrid positions.
  The [five Mamba work comparisons](#t389-results) matched full-depth
  meta execution for both batch and history pairs.
* All 101 reports matched T389 byte for byte within each installation.
  Graph differences were temporary directory names on the Qwen3
  embedding and two OLMo3 rotary traces on the checkout. Hash seeds
  1 and 2 reproduced both orders. Following sine and cosine back to
  their frequency buffers preserved the sliding and full layer
  assignments in both modes. All four controls rejected a unit scale
  substituted for the full-attention factor.
* The [operator audit](#t401-results) matched on all 108 prefill and
  71 decode paths. Comparing the two builds by report, component and
  mode localized the scalar difference to BLOOM (95,232) and GPT-Neo
  (35,712) prefill. The checkout uses SDPA for those operations.
  Recorded FLOPs were identical on each path. All 179 measurements
  remain partial, with 336 arithmetic gaps and 48 excluded weight updates.
* P93 and current Rust readers each accepted 101 reports plus eight
  paired exports and matched Python on all 69 text decode profiles.

Each environment passed 1,380 offline Python tests and six additional
generation checks. The [19 warnings](#t402-results) matched the prior
eight test origins and normalized messages. Ruff and Pyright passed
on 60 files. Rustfmt, wasm32, all three Clippy runs, 91 CLI-feature
tests, 48 pure Rust tests and two reader example tests passed per build.
No hosted CI, packaging, checkpoint payloads, remote model code or
accelerator kernels were used.

## P153–P155 Decoder paths and single-file checkpoints

### T404 design

At T403, changing the first OpenELM SiLU input from chunk output 0
to output 1 passes `check_graph` on the full prefill graph. Shapes,
parameter totals and rotary paths cannot tell the two halves apart.
Use the [reviewed decoder](#t398-results) and the exported tensor edges
to check token lookup, each residual and its RMS normalization, SDPA
mask selection and output projection, gated FFN and tied logits.
Check the folded attention control separately. Follow producer ports,
including Torch's reused FP32 casts. Require failures for a swapped
gate, skipped layer, missing operation, and changed mask or norm in both
modes. Keep the local identity and the original strict denominator.

### T405 design

The T403 cohort pairs seven indexed releases. The verifier already accepts
raw JSON headers but the cohort runner requires an index. LFM2-2.6B
returned 404 for that index at T395. Check its single-file release and
other small pinned dense and hybrid models. Request only the length
and header ranges as in [T357](#t357-results). Require a matching config
digest and pin each JSON header and full file size. Reject missing or
changed metadata and any extra archive bytes. Compare all tensor names,
shapes, dtypes, tied objects and byte totals with full uncast meta models.
Keep one file distinct from an indexed checkpoint. Reuse the existing
strict verifier and native header reader without changing public schemas.

### T406 design

On both installations, export paired evidence offline and join against
the saved T403 captures and graphs. Compare the previous seven results
and all native observations, validate both modes and run current and P93
readers. Test mismatched archive metadata and loss of coverage. Record
successful pairs and explicit gaps separately from the six unresolved
original tasks. Run the affected Python tests, Ruff and Pyright.

### T404 results

At T403 all 36 initial controls and four additional QKV split and
transpose controls failed to raise on both builds. The [local checker](../src/llm_dag_tracer/openelm.py)
now follows each projection, both residuals and the RMS operations
backwards from the shared output table. It checks SiLU on the first half
and the unactivated second half against the [port split](#t360-results).
Both modes rejected 20 edits apiece on the full 16-layer decoder.
Eight applicable edits also failed per folded attention graph, for 56
rejections per environment. The earlier rotary controls still pass.
The mask checks establish the slice and scaling of the causal buffer.
Meta tracing cannot establish its stored values.

With the T403 builds, `python -m pytest -q tests/test_openelm.py
tests/test_semantics.py` passed 128 tests each. Ruff and focused
Pyright passed. This remains a local path with no original task promotion.

### T405 results

Probed `model.safetensors` at 20 [public revisions](../tests/fixtures/generative-expansion.json).
For each of 15 successful requests, both byte ranges returned 206
and the same total length. Saved only the exact config and eight-byte
prefix plus JSON header. Compare the [header pins](../tests/fixtures/headers/pins.json)
with `https://huggingface.co/<repo>/resolve/<revision>/model.safetensors`.
The prefix, header length and contiguous offsets account for every byte
of the remote length. The two Granite 3.1 releases (2B and 8B), Mamba
1.4B and 2.8B and Qwen3-1.7B returned 404 at this single-file path.
That observation does not exclude sharded files.

The uncast official meta models matched 3,842 stored tensors across
14 releases, accounting for 38,220,854,144 bytes. This includes all
three LFM2 releases. The [2.6B snapshot](https://huggingface.co/LiquidAI/LFM2-2.6B/tree/36ed799f7024ef169ba92ffe184821835e15cc66)
has 266 tensors and 2,569,272,320 unique parameters. Two cases deserve
separate interpretation.

* [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
  stores both the embedding and output table. The official model ties
  the objects. Its 596,049,920 unique parameters correspond to 751,632,384
  stored BF16 elements. Dropping the logical alias adds 155,582,464
  false unique parameters. Values cannot be compared from headers.
* [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M/tree/1d461723eec654e65efdc40cf49301c89c0c92f4)
  declares BF16. The uncast meta model has 134,515,008 parameters.
  All 272 names and shapes agree, but every header entry is FP32.
  Preserve 538,060,032 observed bytes and a dtype mismatch, withhold
  the matched inventory and do not cast the model to force agreement.

All 16 new [tests](../tests/test_sharded_headers.py) initially stopped at
the missing shard map. Both builds passed 192 tests across the header,
Phi, xLSTM and visual parent suites. Rechecked the 16 new cases after a
type correction. Truncated, extended, missing and changed headers, wrong
revision or remote length, transposed and omitted tensors all failed as
expected. Ruff and focused Pyright passed.

### T406 results

Ran the two [offline archive commands](../README.md#checkpoint-shape-and-sharing-evidence)
on the T403 builds with their original public reports and saved GraphIR
directories. The 22 cohort archives agree across both installations.
The 15 additions use the [single-file pins](#t405-results). One further
single-file control, Qwen2.5-0.5B, is outside the 69.

| Outcome per installation | Releases |
| --- | ---: |
| Matched directly in both modes | 19 |
| Matched with independent expert conversions | 2 |
| Storage dtype mismatch on SmolLM-135M | 1 |
| No paired archive | 47 |
| Public strict passes examined | 69 |

For Qwen3-0.6B, count both stored tables while retaining the single shared
object. Both Mamba controls and all three LFM2 models store just one table.
Use full-model sharing when the standard config key is absent. Removing
one graph alias or changing coverage failed on all three test families.
Both modes now also require the archived sharing observation to agree
with the captured model. Changing or removing it in both modes initially
passed. The [verifier](../src/llm_dag_tracer/verify.py) now rejects
incorrect reported shard counts even when the inventory digest matches.
The single-file and indexed negative controls initially passed too.

After removing the new archive entries, both audits reproduced the
previous results including all 138 absent native observations. All ten
earlier artifacts matched byte for byte. Each current and P93 Rust
reader accepted all 23 evidence reports per installation. A valid
document can still fail the independent storage check. The SmolLM
mismatch remains separate under `archive_mismatch`.

Each build passed 495 focused Python tests across verifier, headers,
checkpoint cohort, repository probing, OpenELM and semantics. Ruff
and Pyright passed on all 60 files. No protocol revisions, tensor data,
remote model code or new original task captures were involved. This
targeted replay carries forward the [T403 result](#t403-results) of
69/75 with six unresolved tasks and one gated exclusion outside the 75.
It does not repeat the full Python and Rust suites.

## P156–P163 release evidence and coverage

At T406 the 69 strict passes include 21 independent inventory matches,
one storage conflict and 47 without paired storage. T403 still has six
unresolved originals, 546 unscored scalar positions and 336 arithmetic
gaps. Work from those exact denominators on both installations. Keep
the existing formats and compare archived replays to original captures.
A passing local substitute cannot change an original release score.

### T407 design

Subtract both archive outcomes from the T406 public rows. Probe the
canonical index at each pinned revision and check single-file alternatives
where appropriate. Use only original config bytes, indexes and exact
HTTP 206 ranges for the eight-byte prefix and JSON. Verify remote sizes,
pin digests, shard membership and offsets. Use full-depth, uncast official
meta models for directly comparable names, shapes, dtypes and sharing.
Reject faulty or missing shard evidence and mutated dimensions. Recheck
both archived modes against the original reports and GraphIR. Require the
old artifacts and native observations to stay unchanged. Keep index-only
cases, unresolved conversions and storage conflicts out of the match count.

### T408–T414 acceptance

* T408. Separate raw dtype, effective default, parameter objects and
  physical bytes. Compare both modes against the pinned conflict, a
  consistent sibling and changed or missing declarations. Keep strict
  storage failure when the bytes contradict expectations.
* T409. Group outstanding fields by implementation and source. Only
  score an observation when a separate reference can reject both a
  single edit and an omission. Preserve inactive and unknown fields.
* T410. Retry each original task in both modes. Check the precise
  blocker against a pinned implementation or released metadata and
  test executable differences independently of any local port.
* T411. Use the resulting evidence for routed, shared, recurrent and
  parent parameter totals. Test alias loss and incomplete inventories.
* T412. Reproduce the operator census, verify counts against small
  independent examples and keep runtime predicates explicit.
* T413. Exercise released generator configurations on meta. Verify
  actual interfaces and component counts, including a wrong dimension
  and an absent component for each supported path.
* T414. Repeat T403 with the expanded evidence, compare the previous
  artifacts in both readers, and record versions, warnings, failures
  and remaining gaps. Revisit formats only if an exercised case cannot
  be represented or a reader rejects a valid output.

### T407 results

Probed all 47 previously unpaired revisions from the two public batches.
The canonical path `model.safetensors.index.json` returned 44 indexes.
Of the other three, StarCoder2-3B had a single Safetensors file.
The pinned listings for [RWKV](https://huggingface.co/RWKV/rwkv-4-169m-pile/tree/46bdc280eb97b6141d5d51a935e0c4870ecaefcc)
and [Nemotron Mini](https://huggingface.co/nvidia/Nemotron-Mini-4B-Instruct/tree/791833e92ebddb0bc2c1007f6d2b6764f886a2ae)
had no Safetensors release. Did not read their PyTorch binaries.

To reproduce a [pinned archive](../tests/fixtures/headers/pins.json), use
`https://huggingface.co/<repo>/resolve/<revision>/<name>` and the exact
config digest in the [first batch](../tests/fixtures/generative-pins.json)
or [expansion](../tests/fixtures/generative-expansion.json). Check the raw
index digest, then each named shard. For a single file use
`model.safetensors`. Require HTTP 206 for bytes 0–7 and 8 through
7 + the little-endian header length. Both totals must equal 8 plus
the header length plus the last data offset. Hash only the JSON range
including padding. The compressed fixtures contain the original config,
the index where applicable and only those prefixes and JSON ranges.

The 32 additions include all five [single-file misses](#t405-results).
The 624 indexed headers and one single-file header contain 127,526
tensors (124,477 BF16 and 3,049 FP32). They describe 2,825,013,748,736
physical bytes. The two new double-stored tables on Qwen3-1.7B and
Falcon-40B each correspond to one shared object in the full meta model.
The expanded tests rejected a lost alias, changed dimension, omitted
tensor, altered last shard and missing last shard. Before implementation
the two builds failed on all 32 missing archives. The cohort check also
detected an omitted 480B pin before the last archive was added.

The [two archive commands](../README.md#checkpoint-shape-and-sharing-evidence)
on both T403 installations produced identical audits against the original
captures. Of 69 public passes, 47 matched directly and six matched with
independent expert conversions. SmolLM-135M retained its dtype mismatch.
The four new conversion cases account for another 526 packed banks.
The native graph still reports those banks as `unverified_layout`.

| Release | Shards | Routed layers | Expert matrices | Unique parameters |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-V2 | 55 | 59 | 28,320 | 235,741,434,880 |
| Qwen3-235B-A22B | 118 | 94 | 36,096 | 235,093,634,560 |
| Qwen3-Coder-30B-A3B-Instruct | 16 | 48 | 18,432 | 30,532,122,624 |
| Qwen3-Coder-480B-A35B-Instruct | 241 | 62 | 29,760 | 480,154,875,392 |

For DeepSeek-V2 the BF16 storage expectation comes from config. All 59
router objects are FP32 in the uncast model. Checked MLA on all 60 layers.
There were no extra layer indices or quantization auxiliaries.

Of the 15 unpaired releases, two lacked Safetensors and 13 require
separate layout or dtype work. These include LFM2 MoE, Qwen1.5 MoE,
Qwen3 Next, Zamba, OLMoE, R1, V3, V3.2, Granite 3.0 MoE, Granite
4.0 H Tiny, both Mixtrals and dots.llm1. Only candidates with established
independent conversions or direct checks were admitted. An accessible
index alone cannot verify storage.

The two builds each passed 546 tests across sharded headers, checkpoint
and generative cohorts, verification and repository probing. Ruff and
focused Pyright passed. The P93 and current readers accepted 55 evidence
reports per installation. All 25 prior artifacts were byte-identical to
T406 and all 138 native observations were unchanged. Original strict
coverage remains 69/75 with the same gated exclusion.

### T408 design

At T407 both builds produce 272 isolated `["dtype"]` issues for
SmolLM-135M and none for SmolLM2-360M. Removing the declaration in
an unpinned control changes the default model to FP32. It cannot
justify altering the release. Keep the existing per-name issues and
verdict. In the independent Python comparison only, group actual
differences by normalized expected and stored dtype and sum physical
bytes from the affected offsets. When reconciling a document include
its raw declaration paths and separate trace dtypes for context.
Do not infer storage from a trace override or equate a mixed precision
parameter policy with a storage error. Verify missing and conflicting
declarations, mixed tensors, and both real snapshots.

### T408 results

On both installations the [original SmolLM-135M config and header](#t405-results)
show the same discrepancy. The raw `/torch_dtype`, effective config,
uncast full-depth parameters and both traces are BF16. All 272 stored
tensors are FP32. The 273 logical names include the tied output head.
The independent count from the 30-layer configuration is

```text
49,152 × 576                                      =  28,311,552
30 × 2 × 576 × (576 + 3 × 64)                     =  26,542,080
30 × 3 × 576 × 1,536                              =  79,626,240
(2 × 30 + 1) × 576                                =      35,136
Total                                              = 134,515,008
```

This accounts for 269,030,016 bytes in the uncast meta model and
538,060,032 stored bytes. The header cannot establish why the publisher
used FP32, the training precision or the values. The independent
inventory still withholds `unique_params`. Strict inventory verification
fails with both `checkpoint` and `checkpoint:inventory`.

SmolLM2-360M matched all 290 BF16 tensors (723,642,240 bytes).
For both releases, removing the declaration in a local control produced
FP32 and specifying `dtype=float16` produced FP16 without changing
the parameter count. Neither control can authenticate as the original.
Five new checks failed before adding the [diagnostics](../docs/model-evidence-v1.md#source-binding-and-storage).
Mixed expectations, extra and missing names, missing declarations and
mode overrides now preserve the independent comparison.

The T407 suites plus six cases passed 552 tests per installation.
Ruff and focused Pyright passed. Both readers accepted 55 reports and
all 57 archive artifacts were byte-identical to T407 per installation.
The only audit delta was the three dtype diagnostics for SmolLM-135M.
All original and paired scores are unchanged.

### T409 design

The T403 score files still leave 389 zero expert inventories, 73 missing
declarations and 84 schedules after the T396 checks. The missing scalar
observations are eight activations, six intermediate widths, seven each
of normalization epsilon and maximum positions, 21 attention dimensions
and 24 rotary bases. The schedules have distinct layer tests.

Inspecting the current official meta stacks shows that 47 text components
across 15 families use one dense feed-forward module at every layer.
That yields 235 candidate expert fields. Require full depth, independent
linear projection shapes, distinct parameters, measured dense ownership
and framework evidence for the absence of routing and shared branches.
Reject an inserted expert, partial depth, a changed final projection,
a spurious reported expert and missing parameter evidence. Keep confirmed
inactivity separate from numeric matches. Require the 50 original and
185 expansion checks in the existing mutation replay. Leave other layouts
unscored until their own positive structural controls are exercised.

### T409 results

Repeated the T396 `tests/evidence_mutations.py` commands on the T403
captures with both environments. The two score files were identical
between builds. Removing just the added groups from `framework_checks`
reproduced both T403 files. The raw gap counts are unchanged.

The full meta models established dense feed-forward ownership on
47 components including Bamba, LFM2, Phi-3, Qwen2, Qwen3, Llama and
Mistral. Inspected the independent projection parameters and depth,
including the packed Phi-3 gate and adjusted LFM2 width. Verified
that each component has a matching dense total and framework evidence
of zero router, routed and shared expert elements. This supports the
absence of five expert fields per component. No zero value is inserted
into the original document.

| Positions out of 1,666 | Result |
| --- | ---: |
| Numeric or semantic matches including T396 | 1,116 |
| Previously verified inactive routing | 4 |
| New inactive fields in original and first cohort | 50 |
| New inactive fields in expansion | 185 |
| Remaining zero inventories without a supported structural check | 154 |
| Remaining missing declarations | 73 |
| Schedules outside the supplemental comparison | 84 |

All 235 new single-field edits produced mismatches. Removing the dense
total in each of 47 controls returned unknown for all 235 positions.
The two mutation gates require all 50 and 185 extra results in their
respective family and field groups. The baseline missed an omitted
check, a modified last projection, sharing across blocks, a spurious
shared branch, a router and a truncated stack. Further controls caught
a nested extra parameter and a conflicting source. Only the supplemental
comparison changes. The 311 open positions include all 84 schedules
even where the separate layer audits already cover them.

The same five suites as T408 passed 559 tests per build. Repository Ruff
and focused Pyright passed. No new public exports or schema changes.

### T410 design

The T365 direct probe reproduced all 24 original failures and all
54 pinned port references still matched. On both current builds the
OCR parent accepted a same-shape key substituted for the value input
of the final attention product, even though both returned states were
correct. The same eager text decoder runs in the SVG parent. Check the
actual query, returned K/V tensors, scaling, mask, softmax and output
projection at every layer on the logits path. Exercise both parents
and both modes with one edge or attribute changed at a time. Recheck
the other four local paths and preserve the original score.

### T410 results

The locked and source builds each reproduced both original failures
per release at eight prefill tokens and a 13-token decode history.
OpenELM and DeepSeek-V4.1-Flash still lacked root mappings. Phi-3.5
MoE still failed the released class spelling and xLSTM the Triton
chunkwise kernel. OCR and Unlimited-SVG still had an unmapped root
on the lock and a rejected vision subconfiguration on source.
All 54 references in the implementation manifests matched their pins.

Both builds rejected 12 individual edits per graph across eight local
OCR and SVG graphs, including the previously accepted key as value.
These tests follow all 12 layers, both modes and both image grids.
The default reports retained 273 and 1,057 image positions, 2,710
stored tensors, 3,336,106,240 unique parameters and 61,440 cache bytes
per token for each parent. Both Rust readers accepted both reports
per build. These remain structural controls with `parent_verified`
false. No numerical or original CUDA execution was established.
The six releases remain outside the 69/75 strict passes.

Each build passed 339 tests across the five affected suites and
focused Pyright. Repository Ruff checks passed.

### T411 design

The paired replay checks whole-inventory equality and the number of
converted expert elements. It does not check the ownership of those
physical elements independently of the framework report. Recount the
router, shared, active and attention or recurrent totals directly from
the audited storage names. Use one equal-sized subset of experts for
the per-token count only after every bank and its packing are proved.
Check a total-preserving transfer between roles, loss of a tied name,
an incomplete bank and a false active count. For OCR and SVG, bind the
reported full counts and bytes to all distinct parent objects even
when vision is bypassed. Require partial activity to stay unknown.

### T411 results

All eight new controls failed on the baseline in each build. The
corrected replay checked 17 complete archives in both modes. Four
Qwen3 MoE and two DeepSeek-V2 releases have equal-sized routed banks.
The other 11 cover Bamba, Granite Micro, Nemotron H, Falcon Mamba,
four Mamba releases and three LFM2 releases. Counting one subset of k
matrices per projection after checking every expert gives the per-token
parameter budget. It cannot identify the selected experts or a batch
union. Shared MLPs, routers, recurrent projections, normalization and
tied tables were counted separately. Invalid top-k, lost aliases,
incomplete experts and transfers between roles were rejected.

The two local image parents rejected changes to both count and byte
fields in both modes and unsupported activity claims on both grids.
All 54 paired results per build matched T408, including the storage
conflict. Each installation passed 190 tests and focused Pyright.
Repository Ruff checks passed.

### T412 design

T403 has four explicit two-bound clamps with floating inputs, a finite
lower bound and the exact ATen attribute string `inf` for the upper
bound. The scalar JSON parser correctly rejects nonfinite numbers.
Handle this one exported string locally, testing minimum after maximum
against eager PyTorch. Count both comparisons of the explicit formula
even if a kernel could remove the upper one. Keep malformed values,
overflow, integral inputs and nonfinite lower bounds unsupported.
Recount the 179 paths and require unchanged scalar, matrix and SDPA
subtotals. Keep the 327 Softplus branches and five scatter operations
open unless the trace proves the values or index ranges.

### T412 results

The explicit clamps on Bamba, two Granite releases and Nemotron H
expand to 128 calls on 89,600 elements per installation. The CPU
minimum-of-maximum reference agreed on FP16, BF16 and FP32 inputs
including infinities and NaN. All three new tests failed before the
change. Afterward both builds passed 312 operator and verifier tests,
focused Pyright and repository Ruff.

Replaying 101 exports and 179 paths added exactly 179,200 comparisons
on each build. Every other unit and every other operator stayed equal
to T403. The remaining 332 sites comprise 327 Softplus calls and five
floating scatter additions. The former expand to 1,230 calls over
17,901,696 elements. The latter expand to 132 calls with 90,752 source
elements and 100,992 destination elements. Neither the actual Softplus
branches nor scatter index validity follow from these shapes. Coverage
remains partial.

### T413 design

On each installation the pinned PixArt-Sigma XL, Wan 2.1 T2V 14B and
AudioLDM S configurations exported on meta. The path check returned
unsupported for PixArt and AudioLDM. Use PixArt's resolved class and
caption projection to reuse the existing cross-attention port checks.
For AudioLDM follow the class and timestep concatenation to the residual
projections and output. Check the conditioning width against the real
input and projection. Run full Diffusers forwards for one rectangular
latent size, compare unique parameters and shapes, and reject wrong
widths, rewiring and missing components. Exclude the rest of the pipeline
from these measurements.

### T413 results

All three new cases failed the original path checks on both installations.
PixArt and AudioLDM had no positive path evidence. Wan accepted a changed
condition width. The updated [offline tests](../tests/generation_components.py)
pin the index and component configuration digests for each revision.
Each full-depth Diffusers meta forward and trace agreed at batch one.

| Released component | Condition | Output | Unique parameters |
| --- | --- | --- | ---: |
| PixArt-Sigma XL 2 1024 MS | 8 × 4,096 | [1, 8, 8, 16] | 610,856,096 |
| Wan 2.1 T2V 14B | 8 × 4,096 | [1, 16, 2, 8, 16] | 14,288,491,584 |
| AudioLDM S Full v2 UNet | 512 class features | [1, 8, 8, 16] | 185,036,552 |

The PixArt configuration uses the legacy Transformer2DModel name.
Diffusers resolved PixArtTransformer2DModel and ignored four legacy
options. The test keeps the eight-channel output distinct from the
four-channel input. The two transformers checked cross-attention
on the traced representative. AudioLDM checked the order of time
and class conditioning at 22 residual projections. Wrong widths,
one wrong connection and a missing pipeline entry failed in all
three cases. These tests cover one denoising component per release.
They do not verify decoding, numerical output or end-to-end generation.

The generation, semantics and Diffusers suites passed 63 tests with
three reviewed warnings per build. Focused Pyright and Ruff passed.

### T414 results

Repeated the [T403 checks](#t403-results) at `3d7994e` on 2026-12-25.
Both installations used Python 3.12.9 and PyTorch 2.15.0. Compared
locked Transformers 5.26.0 to the clean 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. The public traces use
batch one, eight prefill tokens and one token after 13 cached tokens.

| Evidence | Lock | Checkout |
| --- | ---: | ---: |
| Public passes in the two batches | 15/19 + 54/56 | 15/19 + 54/56 |
| Passed / failed / unsupported | 69 / 2 / 4 | 69 / 4 / 2 |
| Native traces with absent storage | 138 | 138 |
| [Paired inventories](#t407-results) matched / conflicting / unpaired | 53 / 1 / 15 | 53 / 1 / 15 |
| [Fields](#t409-results) matched / inactive / unscored | 1,116 / 239 / 311 | 1,116 / 239 / 311 |
| Verified layer labels | 2,770 | 2,770 |
| Recorded FLOPs across 179 paths | 20,729,688,668,416 | 20,729,688,668,416 |
| Separate scalar FLOPs outside SDPA | 14,451,723,914 | 14,451,592,970 |
| Unresolved arithmetic sites | 332 | 332 |

Both public batch commands returned 1 on both builds. All 24 direct
probes reproduced the [six original blockers](#t410-results). Excluded
the gated Llama-3.1-8B-Instruct from the 75. The three new denoiser
references and the local image parents remain separate. The archived
replay reproduced the [SmolLM-135M conflict](#t408-results), the T408
inventory results and all 57 artifacts byte for byte.

* All 101 reports matched T403 byte for byte within each installation.
  In both builds three GraphIR files differed. The Qwen3 embedding
  used a fresh temporary path. Hash seeds 1 and 2 reproduced the two
  OLMo3 frequency orders in both modes. All four controls per build
  rejected a unit scale on the full-attention path.
* The P93 and current readers each accepted 156 reports per build
  (32 reference, 69 public and 55 archived). Both agreed with Python
  on all 69 text decode profiles. No schema changes were required.
* The full meta models agreed on 834 expert banks and 136 additional
  parameter names. Verified 2,174 attention positions on 63 releases.
  The other six of 69 use recurrent stacks without SDPA. State checks
  covered 237 decode slots on 16 releases. Each build rejected 13,850 layer
  report edits, 12 schedule reorders, 17 group swaps, 52 duplicate
  indices, 207 cache edits and 690 decode interface edits. The five
  Mamba references agreed at both batch and history pairs.
* The 108 prefill and 71 decode paths reproduced the [T412 audit](#t412-results).
  BLOOM and GPT-Neo prefill account for all 130,944 scalar operations
  that moved out of explicit arithmetic on the checkout. All paths
  retain partial compute coverage. The 48 weight updates stay excluded.

Each environment passed 1,495 offline Python tests and nine additional
generation checks. The 19 warnings matched the [eight reviewed origins](#t402-results)
by test, category and normalized message. Pyright passed on 60 files.
Repository Ruff checks, rustfmt, wasm32, all three Clippy configurations,
91 CLI-feature tests, 48 pure Rust tests and two reader example tests
passed per build. This was local verification without hosted CI, weight
payloads, remote model code or accelerator execution.

## P164–P167 MoE release layouts

At T414, 15 of the 69 public passes lack a paired checkpoint. Four have
complete header ranges from [T407](#t407-results) and load on meta in
both installations. Replaying their headers against the saved prefill
graphs leaves 48, 32 and 44 unverified expert banks on Qwen1.5 MoE,
OLMoE and LFM2 respectively. Granite H Tiny misses 120 original names.
Use the existing offline inventory and layer expansion checks. Keep the
same original captures, required evidence, GraphIR and Model Evidence.
No weights, remote code or downstream data are needed.

1. **T415.** Qwen2 MoE and OLMoE use the stack and concatenate
   operations in the [pinned conversion rules](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py).
   Check 24 × 60 and 16 × 64 expert triplets. Qwen uses
   `moe_intermediate_size`, OLMoE uses `intermediate_size`. Count
   Qwen's shared branch and its scalar gate on every token. Reject
   incomplete layers, incorrect widths, an altered final expert and
   a moved parameter even when the total is unchanged.
2. **T416.** For LFM2 verify 2 dense layers followed by 22 routed
   layers. Check w1/w3 then w2 on 32 experts per routed layer. Compare
   the stored FP32 corrections against the persistent meta buffers and
   expanded graph. Expect 22 × 32 × 4 bytes in addition to BF16
   parameter storage. Reject an omitted correction, a wrong dtype or
   a correction counted as a parameter.
3. **T417.** Granite's three official suffix renames preserve shapes.
   Bind them to the correct model and layer, including the last Mamba
   block. Test a missing tensor, an ambiguous duplicate, a transposed
   bank and an unrelated family. Cross-check 6 of 64 experts per token
   and the always-active shared MLP. Leave unrelated layouts unchanged.
4. **T418.** On the locked and source builds, reproduce the paired
   exports in fresh directories. Reconcile them with both modes of
   the T414 public captures. Require all previous rows to agree,
   including the SmolLM dtype conflict. Check both Rust readers,
   Python tests, warnings, types and formatting. Report the archive
   and strict denominators separately. Do not infer numerical behavior
   or an original strict pass from a converted layout.

### T415 results

Both T414 environments failed the two layout checks after the independent
inventories already matched. The new `verify.stacked_expert_layout`
reconciled all 7,392 matrices with 80 banks in both prefill and decode.
The archived traces retain `unverified_layout` for those banks.

| Release | Shards | Tensors | Unique parameters | Active per token including embeddings |
| --- | ---: | ---: | ---: | ---: |
| Qwen1.5-MoE-A2.7B | 8 | 4,659 | 14,315,784,192 | 2,689,173,504 |
| OLMoE-1B-7B-0924 | 3 | 3,219 | 6,919,161,856 | 1,282,017,280 |

Qwen's 830,521,344 shared parameters include 24 scalar gates with 2,048
inputs each. The tests independently subtract 56 of 60 or 56 of 64
expert triplets per layer. Wrong expert widths, dense exceptions, top-k
changes, a moved router parameter, an altered or omitted final expert
and a last-shard revision change were detected. Both builds passed 377
header, checkpoint and verifier tests, focused Pyright and Ruff.

### T416 results

Both builds replayed LFM2-8B-A1B in both modes. The full model has
8,339,929,856 unique parameters. The four archived headers include
2,302 tensors and 16,679,862,528 bytes. The input and output tables
share one object with only the input stored. The two dense layers
precede 44 packed banks backed by 2,112 matrices. Four of 32 experts
per routed layer yield 1,557,740,288 active parameters including
embeddings and 1,423,522,560 without.

The [official router](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/lfm2_moe/modeling_lfm2_moe.py#L196-L214)
uses a persistent correction on each routed layer. The 704 FP32
elements account for 2,816 bytes outside parameter storage. The
non-persistent rotary buffers remain outside the inventory. Counting
even the last bias as a parameter added 32 to the independent count
and failed reconciliation. Tests also rejected a swapped w2 projection,
a changed dense prefix, a missing or misplaced bias, a wrong dtype and
incorrect graph buffer roles or totals. The original layout reconciliation
failed both new cases. Each installation passed 416 tests covering
headers, the checkpoint cohort, verification and PhiMoE. Focused Pyright
and Ruff passed.

### T417 results

Before the change both builds matched only 467 of 587 logical parameter
names in Granite 4.0 H Tiny. The [official Granite renames](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py#L1013-L1026)
preserve the three axes on both expert banks and the two router axes.
The text audit now applies them to each of 40 original layers and
requests the corresponding representative shard names. Seeing both
names for one tensor raises an ambiguity error before annotating weights.

Three archived shards contain 586 BF16 tensors and 13,878,074,496 bytes.
The tied output accounts for the extra logical name. Both archived modes
reached complete shape coverage. The 6,939,037,248 unique parameters
include 6,039,797,760 routed parameters. Subtracting 58 of 64 experts
in each layer gives 1,465,470,528 active parameters with embeddings and
1,311,329,856 without. All shared MLPs stay active.

Both installations rejected the wrong family, conflicting names, swapped
bank axes and incorrect router or expert dimensions. An index entry alone
remained unverified and an absent last router remained missing. Each
build passed 567 tests across headers, model and checkpoint cohorts,
repository probing and verification. Focused Pyright and Ruff passed.

### T418 results

Replayed [T414](#t414-results) at `07618ef` on 2026-12-25 with Python
3.12.9 and PyTorch 2.15.0. Compared Transformers 5.26.0 and the clean
5.28.0.dev0 source checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
Used batch one, eight prefill tokens and a single token after 13 cached
tokens. Both public batches returned 1 as expected on both builds.
The [six unresolved releases](#t410-results) had unchanged individual
outcomes. The gated Llama-3.1-8B-Instruct remains outside the 75.

| Evidence | Lock | Checkout |
| --- | ---: | ---: |
| Original public passes | 15/19 + 54/56 | 15/19 + 54/56 |
| Passed / failed / unsupported | 69 / 2 / 4 | 69 / 4 / 2 |
| Original traces without storage | 138 | 138 |
| Matched archives among public passes | 57/69 | 57/69 |
| Direct / independently converted | 48 / 9 | 48 / 9 |
| Dtype conflict / unpaired | 1 / 11 | 1 / 11 |
| Full role and active counts from storage | 21 | 21 |
| Verified layer labels | 2,770 | 2,770 |

The [archive checks](../README.md#checkpoint-shape-and-sharing-evidence)
added four matches. Only those four rows changed. Both builds produced
identical checkpoint audits. The nine converted releases span 399 routed
layers with 798 banks and 145,536 matrices, counted once across modes.
The previous 57 archive artifacts, 32 reference reports and 69 public reports remained
byte-identical within each installation. The SmolLM-135M inventory
retains its [dtype conflict](#t408-results). The current and P93 Rust
readers each validated 160 reports per build, including 59 archived
reports with the Qwen2.5 control. Both agreed with Python on the 69
public decode profiles.

Checked 18 new header ranges, including length prefixes, totaling
1,331,544 bytes. The 10,744 BF16 and 22 FP32 entries describe
73,027,829,120 bytes of storage. Recomputed each contiguous offset and
checked the complete name-to-shard mapping and index total. For a third
comparison, ran the [official reverse conversion](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/core_model_loading.py#L2085)
on each full meta state dictionary. Removed the output name only for
the two tied releases with one stored table. Both builds reproduced
every archived name, shape and dtype. For the three stacked releases,
supplied the up projection before the gate to the official conversion
operations, with separate CPU tags on two experts. Both builds produced
the gate followed by the up projection on axis one. These controls check
the conversion rules and cannot establish how learned values were saved.

All 179 paths reproduced the [previous arithmetic counts](#t414-results)
including 332 unresolved sites. Both runs changed the temporary Qwen3
embedding path. The lock also produced the alternate OLMo3 frequency
order in both modes. Both orders matched T414 seed controls and rejected
a unit full-attention scale.

The 11 unpaired releases include the [two without Safetensors](#t407-results)
at the pinned revisions, RWKV-4-169M and Nemotron Mini. The remaining
nine are Qwen3 Next 80B, Zamba 7B, DeepSeek R1, V3 and V3.2, Granite
3.0 1B A400M, Mixtral 8x22B and 8x7B Instruct, and dots.llm1.base.
Their storage inventories still require independent verification.

Each installation passed 1,503 offline Python tests and nine generation
checks. The 19 warnings matched T414 by test, category and normalized
message across all eight [reviewed origins](#t402-results). Both passed
Pyright on 60 files, rustfmt, wasm32, three Clippy configurations,
91 CLI-feature tests, 48 pure Rust tests and two reader example tests.
Repository Ruff checks passed on 73 files. All runs were local, without
hosted CI, accelerators, remote model code or weight payloads.

## P168–P170 Mixtral and Granite release verification

At `136a42b` the [T418](#t418-results) audit lacks 11 checkpoint
pairs. On both installations, replaying the original graphs with all
80 pinned headers leaves 96 of 291 names missing for Mixtral 8x7B
Instruct, 168 of 507 for Mixtral 8x22B and 72 of 219 for Granite
3.0 1B A400M. Transformers' reverse conversion on the full meta
state dictionaries reproduces every stored name, shape and dtype.
The existing expert and alias checks can cover these releases without
a new backend or evidence field.

1. **T419**. Follow the [Mixtral conversion](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py#L1533-L1559)
   for text graphs only. Check routers directly. Leave both banks per
   layer unverified in native shape coverage. Independently require
   all eight sets of w1, w3 and w2 at each original layer, with the
   configured width, orientation and byte span. Recount top-two
   parameters. Reject missing or extra experts, conflicting namespaces,
   an invalid last matrix and incorrect top-k.
2. **T420**. Apply the [Granite renames](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/conversion_mapping.py#L1013-L1026)
   to the original Granite MoE family. Check 24 layers, packed axes,
   eight of 32 experts and the two stored names of one tied table.
   Distinguish an omitted dtype from the observed FP32. Exercise the
   last layer, wrong family, missing evidence and broken sharing.
3. **T421**. Run the offline suite and archive replay in both builds,
   compare each result with T418 and validate the reports with both
   readers. Keep the original 75 public outcomes separate from the
   69 successful captures and retain all discrepancies. Verify exact
   index membership, offsets and byte totals without reading payloads.

Use the [checkpoint replay commands](../README.md#checkpoint-shape-and-sharing-evidence)
with the T418 profiles. For focused regression run
`python -m pytest tests/test_sharded_headers.py tests/test_checkpoint_cohort.py`.
Only add a release after its fixed metadata and independent full model
agree in both modes. Never infer equal values from an alias or shape.

### T419 results

Both installations initially failed four Mixtral checks while the two
independent inventories already matched. For these releases the archive
test now calls Transformers' own `revert_weight_conversion` on a full
meta state dictionary. The graph check separately expands the folded
layers, maps `mlp` to `block_sparse_moe` and verifies the original w1
and w3 matrices against the gate/up bank and w2 against the down bank.

| Pinned release | Shards | Direct / logical names | Matrices | Unique parameters | Active including embeddings |
| --- | ---: | ---: | ---: | ---: | ---: |
| [8x7B Instruct](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/tree/602298b38fe326f77cfaa480a57cd0494aaf3bfb) | 19 | 227/291 | 768 | 46,702,792,704 | 12,879,925,248 |
| [8x22B](https://huggingface.co/mistralai/Mixtral-8x22B-v0.1/tree/e1cd34ff1747406fb2277635ed25242803009bc2) | 59 | 395/507 | 1,344 | 140,620,634,112 | 39,152,031,744 |

On both builds, replaying both T418 modes left exactly two
`unverified_layout` banks per layer in native coverage. The 995 and
1,739 stored BF16 tensors matched the two complete inventories. For
each layer, subtracting six of eight expert triplets removes
`6 × 3 × hidden_size × intermediate_size` parameters. Excluding input
embeddings gives 12,748,853,248 and 38,955,423,744 active parameters.
The two additions bring matched archives to 59 and independent storage
recounts to 23.

For a separate order check, supplied integer-tagged w3 before w1 for
eight 3 × 4 matrices each. Both versions of the official conversion
produced an 8 × 6 × 4 bank with w1 first on each expert. This checks
the loading convention, without inspecting trained values. Tests
rejected a mixed namespace, incorrect family, wrong top-k, altered
width, an extra expert and a missing or transposed final projection.
An index-only last router stayed unverified. Each environment passed 610
focused tests and Pyright. Ruff passed.

### T420 results

The two [Granite 3.0 1B A400M shards](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/tree/d91cbed802d85eb1b32374623331f6ab2b37403a)
store 219 FP32 tensors. Neither `dtype` nor `torch_dtype` appears in
the config. The full Transformer model shares its 49,152 × 1,024 input
table with the output head. Its reverse-converted state dictionary
and the headers both include the two names. One additional table
accounts for 201,326,592 of the 5,539,827,712 stored bytes. The
1,334,625,280 unique parameters count that object once.

Both builds failed two checks with just 147 of 219 verified names.
Reusing the three shape-preserving renames on the original Granite MoE
family raised this to 219/219 in prefill and decode. Removing
`24 × (32 − 8) × 3 × 512 × 1,024` inactive parameters leaves
428,655,616 per token including embeddings and 378,323,968 without.
Matched archives now cover 60 public passes. Storage recounts cover 24.

Both builds rejected a broken graph alias, conflicting router names,
swapped expert axes and a wrong top-k. Omitting the storage alias
increased the inventory count by exactly 50,331,648. An absent last
router and an index-only entry remained distinct. Each installation
passed 613 focused tests and Pyright. Ruff passed.

### T421 results

Replayed [T418](#t418-results) at `940af77` on 2026-12-25 with
Python 3.12.9 and PyTorch 2.15.0. Used Transformers 5.26.0 and the
clean 5.28.0.dev0 checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
The public profiles use batch one, eight prefill tokens and one
decode token after 13 cached tokens.

| Evidence | Lock | Checkout |
| --- | ---: | ---: |
| Original strict passes | 69/75 | 69/75 |
| Passed / failed / unsupported | 69 / 2 / 4 | 69 / 4 / 2 |
| Original traces with absent storage evidence | 138 | 138 |
| Matched archives among strict passes | 60/69 | 60/69 |
| Direct / independently converted | 49 / 11 | 49 / 11 |
| Dtype conflict / unpaired | 1 / 8 | 1 / 8 |
| Role and active counts from storage | 24 | 24 |
| Verified layer labels | 2,770 | 2,770 |

Both batches returned 1 as expected with 15/19 and 54/56 passing.
The [six unresolved releases](#t410-results) kept their individual
outcomes. The gated Llama-3.1-8B-Instruct stays outside the 75.
Both builds produced byte-identical checkpoint audits. Only three
rows changed from T418, each by adding an archive. The 11 independently
converted layouts cover 487 routed layers, 974 banks and 147,648
matrices counted once across modes. [SmolLM-135M](#t408-results)
retains its dtype conflict. The eight unpaired releases are Qwen3 Next
80B, Zamba 7B, DeepSeek R1, V3 and V3.2, dots.llm1.base and the
[two without Safetensors](#t407-results), RWKV-4-169M and Nemotron Mini.

Within each installation the 32 reference reports, 69 public reports
and 61 previous archive artifacts were byte-identical to T418. The
current and P93 Rust readers each validated 163 reports per build,
including 62 paired reports with the Qwen2.5 control. Both readers
agreed with Python on all 131 public and paired decode profiles.

The [179-path audit](#t414-results) was unchanged, including 327
Softplus and five scatter-add arithmetic gaps. Both runs changed only
the temporary path on the Qwen3 embedding graph. The lock also used
the other OLMo3 rotary frequency ordering in both modes. Both orderings
matched the T414 seed controls and rejected a unit full-attention scale.

Both installations passed 1,512 offline tests and nine generation checks.
All 19 warnings matched T418 by test, category and normalized message
across the [eight reviewed origins](#t402-results). Pyright passed on
60 files per build and Ruff on 73. Both passed rustfmt, wasm32, three
Clippy configurations, 91 CLI-feature tests, 48 pure Rust tests and
two reader example tests. All runs were local, without hosted CI,
accelerators, remote model code or weight payloads.

#### Independent checks on the three new archives

The 80 pinned shard prefixes and JSON headers total 379,576 bytes.
Recomputed each digest and checked that every offset starts at the
previous end, each span agrees with its dtype and shape, and the
mapping and total agree with the index. The 2,734 BF16 and 219 FP32
tensors describe 380,186,681,344 physical bytes.

As a separate check without Transformers, derive the three inventories
from the raw configs. Let H be hidden size, V vocabulary size, D depth,
E the number of local experts, W intermediate width and K the KV width
(`num_key_value_heads × H / num_attention_heads`). These three models
have bias-free projections, two norms per layer and one final norm.

| Parameter role | Unique elements |
| --- | ---: |
| Input embedding | V × H |
| Output projection | V × H for Mixtral, zero additional for Granite |
| Norms | (2D + 1) × H |
| Attention | 2D × H × (H + K) |
| Router | D × H × E |
| Routed experts | 3D × H × W × E |

For active counts replace E in the **expert row only** by the selected
expert count. Compare the physical shapes separately, including both
stored tables. The formulas reproduced every shape and all parameter
roles. Setting K equal to H broke exactly the key and value projections
with 64 mismatches for 8x7B, 112 for 8x22B and 48 for Granite 3.0.

## P171–P173 Zamba and Dots1 verification

At `24c498b`, both T421 builds resolve all 893 Zamba logical names
from 784 stored tensors. The archive comparison rejects the nine
cross-layer alias groups because it accepts only an embedding pair.
The 76 FP32 A_log parameters explain the 18,055,168 byte difference
between the uncast full model and BF16 storage.

For the original rednote-hilab dots.llm1.base pin the index lists
67 shards, but the pinned requests failed and the single-file response
has only 338 tensors. The [dots-studio release](https://huggingface.co/dots-studio/dots.llm1.base/tree/e73576bb6d3b810e616a949aa8f785d6940cbe51)
has the same raw config and index digests and a different revision.
A new release can verify the Dots1 architecture independently. It
cannot certify the original storage. Keep the original 75 and 69
denominators and never substitute one repository for the other.

1. **T422**. Check the [Zamba shared transformer](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/zamba/modeling_zamba.py)
   at every scheduled call, including FFN and norms. Require reciprocal
   aliases and one physical owner for each group. Check every A_log,
   the input/output tie, the private linear bridges and the independent
   role and active totals. Reject missing and extra names, changed
   shapes or dtypes, wrong owners and a broken tie.
2. **T423**. Pin dots-studio separately. Use the [official Dots1 model](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/dots1/modeling_dots1.py)
   and its reverse conversion to compare the dense prefix, stacked
   experts, router and persistent correction buffers against the
   independent graph and original matrices. Separate storage from
   native dtype and parameter counts. Reject wrong identity, layer
   schedule, top-k, matrix geometry and missing or misclassified buffers.
3. **T424**. Replay both builds and readers offline. Compare T421
   outcomes and previous artifacts, verify pinned digests, offsets,
   shapes and byte totals, and report the additional Dots1 control
   separately. Retain all conflicts and missing evidence.

Use the [archive commands](../README.md#checkpoint-shape-and-sharing-evidence)
and `python -m pytest tests/test_sharded_headers.py tests/test_checkpoint_cohort.py`.
Reuse the existing header, alias and buffer fields. Expand the original
cohort only when its own pinned headers, full model and both graphs
agree. No weight payloads, remote code, new protocol or consumer changes.

### T422 results

The pinned [Zamba 7B release](https://huggingface.co/Zyphra/Zamba-7B-v1/tree/b8c9e7ede2f60ef36c21328bcf578932318db771)
stores 784 BF16 tensors in three shards (14,464,980,992 bytes).
Both T421 graphs expanded 893 names. The previous check rejected
the extra alias groups and missed a broken FFN or norm tie in the
hybrid geometry check. Both builds reproduced four failing tests.

The 13 hybrid positions share four attention projections, three FFN
projections and two norms through the first owner at layer 2. Each
has its own 3,712 × 3,712 bridge. The release omits 9 × 12 repeated
names and the tied output head. All 76 A_log matrices are FP32 in
the uncast full model and BF16 on disk, explaining the extra
76 × 2 × 3,712 × 16 × 2 bytes in the framework. The raw `mamba`
schedule uses the existing `linear_attention` normalization.

Both modes on both builds verified all 893 logical names and
7,232,490,496 unique and active parameters, or 7,113,706,496 active
excluding embeddings. Recounted all roles from storage including
179,126,272 private bridge parameters under `other`. A missing,
duplicated or relocated storage owner, broken alias, shared bridge,
altered schedule, wrong role count, dtype or shape failed. Both builds
passed 18 focused tests, Pyright and the T421 graph pairing. Ruff passed.

### T423 results

The original rednote-hilab pin `da55f63a92cbe602f2d8afc04d24b6383b928d9e`
remains unpaired. Its index named 67 missing files during this check.
The separate [dots-studio release](https://huggingface.co/dots-studio/dots.llm1.base/tree/e73576bb6d3b810e616a949aa8f785d6940cbe51)
provided all 67 headers. The two raw configs and the two index files
were byte-identical, with SHA-256 digests
`981616c106166bae536a32635d9cc42b37a34ca6c82363f186e2221d86cb768e`
and `709cbeb2c162a514819a14c28f73221d5e84195547d26ac7f48593f916d878ba`
respectively. Binding the second archive to the first ID or revision
fails. The paired command exports `dots-studio--dots.llm1.base.json`
outside the original cohort.

The initial archive and layout tests failed on both builds. An extra
mutation exposed an unchecked shared projection. The verifier now
checks the dense FFN, 61 routers and 61 concatenated shared FFNs along
with the 23,424 routed matrices. Each routed layer selects six of 128
experts and always uses both shared experts. Official reverse conversion
on the full meta state supplied the independent shapes. The declared
BF16 hypothesis covered every tensor, including the FP32-in-memory
router weights and correction buffers.

| Observation | Both builds, both modes |
| --- | ---: |
| Direct names / graph names | 746 / 868 |
| Independently verified banks | 122 |
| Matched release tensors | 24,231 |
| Stored bytes including buffers | 285,548,763,392 |
| Buffer bytes on disk / in memory | 15,616 / 31,232 |
| Unique parameters | 142,774,373,888 |
| Active including / excluding embedding | 14,016,581,120 / 13,393,726,976 |

Native shape coverage retains `unverified_layout`. The independent
`inventory` gate passes, and requiring native `complete` fails. A
missing buffer classification adds 128 elements to the unique total
and fails reconciliation. A malformed last expert, dense or shared
projection, invalid routing schedule, incorrect top-k, extra router
or bad correction also fails. Both installations passed 42 focused
checks and Pyright. Ruff passed.

### T424 results

#### Independent storage and routing controls

Recomputed every pinned digest and verified the exact shard membership,
contiguous offsets, dtype byte spans and index totals for both new
releases. Their 70 prefixes and JSON headers occupy 3,110,168 bytes
and describe 25,015 BF16 tensors occupying 300,013,744,384 bytes.
All 65 earlier entries in the header manifest stayed unchanged.

A separate calculation from raw configuration, without Transformers,
reproduced every physical shape, parameter role and active total.

- Zamba has H = 3,712, expanded width 2H, two Mamba heads of width H,
  time rank R = 232 and state size S = 16. Every layer has an A_log
  of shape [2, H, S] and x projection of shape [2, R + 2S, H].
  Raising S by one changed exactly 152 shapes. The shared block uses
  three 2H × 2H attention inputs and an H × 2H output, a three-matrix
  FFN of width 14,848, and norms of widths 2H and H. Count that block
  once and the H × H bridges 13 times.
- Dots1 has H = 4,096, one dense FFN of width 10,944 and 61 routed
  layers. Each has 128 experts of width 1,408, two shared experts and
  a 128 × H router. For the active count subtract
  61 × (128 − 6) × 3 × 1,408 × H from the unique total. Dropping one
  shared expert changed exactly 183 projection shapes. Exclude all
  61 × 128 correction elements from both totals.

A separate synthetic CPU check used the official Dots1 conversion
and eager MoE with three tokens, H = 4, expert width 3, 128 experts,
top six, two shared experts and seed 343. Supplied up before gate,
biased expert 127 by +1 for selection, and normalized the original
sigmoid scores for weighting. A manual sum of the selected experts
and the two shared FFNs agreed with the module within 1.50e-8 in
both installations. Swapping gate and up raised the maximum absolute
error to 0.0261. This exercises the official conversion and routing
on synthetic inputs only.

#### Offline replay against T421

Python 3.12.9 and Torch 2.15.0 ran with the Transformers 5.26.0
lock and the clean 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Batch size was one
with eight prefill tokens and one decode token after 13 cached tokens.

| Evidence | Lock | Checkout |
| --- | ---: | ---: |
| Original strict passes | 69/75 | 69/75 |
| Passed / failed / unsupported | 69 / 2 / 4 | 69 / 4 / 2 |
| Verified layer labels | 2,770 | 2,770 |
| Matched archives among strict passes | 61/69 | 61/69 |
| Direct / independently converted | 50 / 11 | 50 / 11 |
| Dtype mismatch / unpaired | 1 / 7 | 1 / 7 |
| Counts by role and active parameters from storage | 25 | 25 |

Both public commands exited 1 as expected with 15/19 and 54/56
passes. The [six unresolved outcomes](#t410-results) and the gated
Llama-3.1-8B-Instruct exclusion were unchanged. All 138 original
traces retain absent storage evidence. The two checkpoint audits
were byte-identical across builds. Only Zamba gained an archive
compared to T421. The 11 converted layouts still account for 487
layers, 974 banks and 147,648 matrices. The two additional releases
in the paired directory, Qwen2.5-0.5B and dots-studio, are excluded
from all cohort counts.

[SmolLM-135M](#t408-results) retains its dtype mismatch. The seven
unpaired releases are Qwen3 Next 80B, DeepSeek R1, V3 and V3.2,
the original [rednote-hilab Dots1](#t423-results), RWKV-4-169M
and Nemotron Mini. The last two lack Safetensors at their pins.
The Qwen3 Next index lists 1,553 names under `mtp.` and the three
DeepSeek indexes include another decoder position at index 61.
These names alone do not establish additional tensor geometry,
active parameters or buffer ownership.

Within each installation the 32 reference reports, 69 original
reports and 64 earlier archive artifacts were byte-identical to
T421. Both the current and P93 Rust readers validated 165 reports
per build, including 64 paired Model Evidence reports. The two
other paired artifacts describe OCR interfaces and PhiMoE inventory.
Both readers matched Python on all 133 public and paired decode
profiles. Original graph differences were confined to the temporary
Qwen3 embedding source path and OLMo3 rotary ordering. Both modes
on both installations reproduced the T414 seed controls and rejected
a unit full-attention scale. The [179-path audit](#t414-results)
was unchanged, with 327 Softplus and five scatter-add arithmetic gaps.

Each installation passed 1,515 offline tests and nine generation
checks. All 19 warnings matched T421 by test, category and normalized
message across the [eight reviewed origins](#t402-results). Pyright
passed on 60 files per environment and Ruff on 73. Both builds passed
rustfmt, wasm32, three Clippy configurations, 91 CLI-feature tests,
48 pure Rust tests and two reader example tests. Runs were local
without hosted CI, accelerators, remote model code or weight payloads.

## P174–P176 Qwen3 Next release verification

At `58ecd90` both builds reverse the 48-layer model into 74,391
names and 159,348,782,592 bytes. The [pinned release](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/tree/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7)
has 41 shards with 75,944 names and 162,649,725,440 bytes. A blanket
exclusion of the extra names would miss a damaged predictor. Counting
them as decoder parameters would overstate the executed model by
1,650,471,424 elements. The [Transformers loader](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L1034)
ignores unexpected MTP names. The [vLLM predictor](https://docs.vllm.ai/en/v0.15.1/api/vllm/model_executor/models/qwen3_next_mtp/)
uses one full-attention block by default, three external norms and
a bias-free projection from 2H to H. The original config omits MTP depth.

1. **T425**. Keep the independent lock inventory exhaustive. Only
   separate the additional storage after an exact comparison and
   a second config-based check of every predictor name, axis and dtype.
   Bind the text class and reject unsupported depth, ownership, missing
   tensors, extra names and malformed geometry even with a matching lock.
   Keep the global digest and storage totals. Report predictor elements
   separately from framework unique parameters. Use a small official
   meta model for positive and negative controls.
2. **T426**. Archive only the pinned config, index and length-prefixed
   headers. Derive the lock from official reverse conversion and one
   full-attention layer as the predictor template. Check the hybrid
   schedule, all expert banks, routing and storage-based roles in both
   modes. Require the original direct audit to retain unresolved packed
   layouts. Reject wrong layer owners, a corrupted last expert or altered
   totals. Include the release in the paired cohort only after both
   builds reconcile every tensor.
3. **T427**. Independently recalculate physical and active counts from
   the raw config, replay both builds and readers offline, and compare
   retained artifacts with T424. Preserve every mismatch and exclusion.

Run `python -m pytest tests/test_verify.py tests/test_sharded_headers.py tests/test_checkpoint_cohort.py`
and the [archive commands](../README.md#checkpoint-shape-and-sharing-evidence).
No weights, remote execution, MTP execution claims, GraphIR or Model
Evidence changes. DeepSeek FP8 scales and extra decoder positions need
their own ownership evidence. The Qwen rule cannot classify them.

### T425 results

A synthetic four-layer model reproduced a false `conflict` on both
builds. The test uses the official reverse conversion with four experts
and a full-attention layer as the template. The independent check now
requires the predictor's exact names and shapes even when a modified
header and lock agree. It rejects missing or added tensors, transposed
axes, FP32 storage, alias or buffer reclassification, an incompatible
task, sparse routing or unsupported prediction depth. Counting the
predictor in the text parameter total still produces `conflict`.

For the release, both installations compared all 75,944 BF16 tensors
and found 81,324,862,720 physical elements. The predictor contributes
1,553 tensors, 1,650,471,424 elements and 3,300,942,848 bytes. The text
model contributes 79,674,391,296 unique parameters. The [Python inventory
result](../docs/model-evidence-v1.md#source-binding-and-storage) keeps
the complete digest and storage. Both builds passed all 256 verifier
tests and Pyright. Ruff passed.

### T426 results

Both installations initially failed the three checks for the
[release](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/tree/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7),
its layout and the paired set. An additional test caught a spurious
router at position 48. The two graph representatives own 36 linear
attention positions and 12 full-attention positions respectively.
An incorrect interval or swapped owners now fail even if every
position has the same expert shape.

| Observation | Both installations and modes |
| --- | ---: |
| Graph names verified directly / expected | 663 / 759 |
| Decoder banks / original routed matrices | 96 / 73,728 |
| Routed elements | 77,309,411,328 |
| Unique text parameters | 79,674,391,296 |
| Active including / excluding embeddings | 3,874,929,408 / 3,563,764,480 |
| Decoder / predictor tensors | 74,391 / 1,553 |
| Decoder / predictor bytes | 159,348,782,592 / 3,300,942,848 |

Replayed the original prefill and decode graphs with the pinned files.
All main model roles and both active totals agree independently.
The predictor's 1,536 routed matrices are outside the 96 banks.
Native layouts retain `unverified_layout` for both modes.
Wrong top-k, a missing last matrix in either scope, a transposed
projection, an incorrect byte span or shifting predictor elements
into decoder activity fails. Both builds passed 69 focused tests
and Pyright. Ruff passed.

### T427 results

#### Independent shape and routing checks

The 41 prefixes and JSON headers occupy 9,436,088 bytes before
compression. Their 75,944 BF16 tensors span 162,649,725,440 bytes.
A second pass checked every digest, indexed name, shard assignment,
contiguous offset and byte span. The index SHA-256 is
`0e5274f538d750abdd7fd55a36bad64100f9e881d59c65f6a59f364d2f8b6dd7`.
All 67 previous manifest entries stayed unchanged.

An independent calculation used only the [raw config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json)
and Python's standard library. It reproduced every stored shape and
the parameter breakdown in each build.

- Let H = 2,048, K = 16 × 128 = 2,048 and V = 32 × 128 = 4,096.
  Each linear layer has a (2K + 2V) × H projection, a 64 × H
  projection, a [2K + V, 1, 4] depthwise convolution, an H × V output,
  two vectors of length 32 and one norm of width 128.
- Every fourth decoder layer uses full attention. Its gated query has
  width 2 × 16 × 256 and each KV projection has width 2 × 256.
  The output consumes 16 × 256 channels. Both Q/K norms have width
  256. The single predictor has the same block geometry plus a
  2,048 × 4,096 projection and three norms of width 2,048. The
  [vLLM implementation](https://docs.vllm.ai/en/v0.15.1/api/vllm/model_executor/models/qwen3_next_mtp/)
  supplies the default depth. The pinned names and shapes support
  this reading without establishing runtime sharing or draft behavior.
- Every decoder block uses 512 routed experts of width 512, one
  shared expert of width 512, a 512 × H router and a 1 × H shared gate.
  Subtract 48 × (512 − 10) × 3 × 512 × H from the unique text total
  for the one-token active count. Excluding input embeddings removes
  151,936 × H more. The output head is independent.

Changing the convolution kernel to five, halving the shared width,
or halving the attention head dimension changed exactly 36, 147 or
78 shapes respectively. Reducing top-k to nine left the stored shapes
unchanged and reduced the active count by 150,994,944.

A synthetic CPU test ran the official conversion and eager
[Qwen3 Next MoE](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L875-L960)
on three tokens with H = 8, expert widths 3 and 5, seed 427,
512 experts and top ten. It exercised expert 511. The manually
weighted sum with a sigmoid-gated shared branch agreed within
1.50e-8 on both builds. Swapping gate and up, dropping the shared
gate or omitting the shared expert raised maximum errors to 0.0491,
0.0204 and 0.0192 respectively. All inputs were synthetic.

With the release widths on meta, a separate CPU check marked each
projected channel by its index and compared the [GatedDeltaNet split](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L688-L715)
with explicit indices in 16 groups. Within each group Q, K, V and Z
occupy 128, 128, 256 and 256 channels, with two entries each for B
and A in the other projection. All 12,352 entries for one token and
98,816 for eight tokens agreed on both builds. Splitting by role
across the whole projection instead of per group changed all six
outputs without changing any shape.

#### Strict CLI controls

Both CLI replays used the archived release, the independent lock,
`--strict --require-identity pinned --require-mode prefill --require-mode decode`
and the index as `--header`. The two checkpoint requirements distinguish
the exhaustive external inventory from native graph coverage.

| Check | Exit | Observation |
| --- | ---: | --- |
| `--require-checkpoint inventory` | 0 | All tensors matched |
| `--require-checkpoint complete` | 1 | 96 packed banks remain unresolved natively |
| Remove the last predictor expert's down projection from the lock | 1 | Unexpected tensor |
| Transpose its expected shape | 1 | Shape mismatch |
| Reclassify that parameter as a buffer | 2 | Invalid MTP ownership |
| Alter shard 41's digest | 2 | Pin verification failed |

Neither mismatched inventory emitted a unique count or predictor
subtotal. The paired document retained archived identity.
Both traces bind to the normalized header digest
`3177233711fa48e0ee1fb0a227723a94d4131af84081a45fc056dd8141166022`.
The 2,364,979,968 parameters covered directly plus the 77,309,411,328
routed elements equal the official decoder total.

#### Offline replay against T424

Both builds reproduced the 15/19 and 54/56 public outcomes, including
the [six unresolved releases](#t410-results). The gated Llama snapshot
remained excluded. Both public commands exited 1 as expected. Every
original trace still lacks native checkpoint evidence. All 2,770
layer labels matched. The 32 reference reports and 69 public reports
in each build matched T424 byte for byte. In the 179 raw graphs per
build, only the Qwen3 embedding temporary source directory differed.
The isolated Python and Rust reader tests agreed on all 69 public
decode profiles and retained the old-format checks.

| Evidence | Transformers 5.26.0 | Source 5.28.0.dev0 |
| --- | ---: | ---: |
| Strict passes / public candidates | 69 / 75 | 69 / 75 |
| Failed / unsupported | 2 / 4 | 4 / 2 |
| Matched inventories / strict passes | 62 / 69 | 62 / 69 |
| Direct / independently converted | 50 / 12 | 50 / 12 |
| Dtype discrepancy / unpaired | 1 / 6 | 1 / 6 |
| Recounted roles and active totals | 26 | 26 |

The two archive audits are byte-identical. Both contain 16 single-file
and 47 indexed releases, including the [SmolLM dtype conflict](#t408-results).
The 12 converted layouts cover 535 decoder layers, 1,070 banks and
221,376 matrices. Only Qwen3 Next gained a pairing. All 66 earlier
archive artifacts matched T424 exactly. Qwen2.5-0.5B and dots-studio
remain separate controls.

The six unpaired releases among the 69 passes are DeepSeek R1, V3
and V3.2, RWKV-4-169M, Nemotron Mini and rednote-hilab Dots1.
The three DeepSeek releases need independent verification of the
additional prediction layer, FP8 scales and storage totals. The
last three retain their [earlier limitations](#t424-results).

Each of the current and P93 readers validated 166 reports per
build and matched Python on all 134 public and paired decode
profiles. The [179-path audit](#t414-results) matched T424 in
each installation, including the 327 Softplus and five scatter-add
arithmetic gaps. Computation coverage remains partial.

Both installations used Python 3.12.9 and Torch 2.15.0. The clean
Transformers checkout was at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
Each passed 1,518 offline tests and nine generation checks. All
19 warnings matched T424 by [test, category and normalized message](#t402-results).
Ruff formatting, lint and both Pyright runs passed on 60 files.
Both builds passed rustfmt, wasm32, three Clippy configurations,
91 CLI-feature tests, 48 pure Rust tests and two reader example
tests. These were local CPU and meta checks. Hosted CI, accelerators,
model weights and remote code were outside the run.

## P177–P179 DeepSeek FP8 release verification

### Design and acceptance checks

In T427 three public captures had a full built-in decoder but no
independent storage inventory. On both builds, reversing Transformers'
weight conversion on meta gives 45,395 V3 or 45,700 V3.2 main state
entries, including router buffers. The V3 pin has 91,991 entries.
The first 163 complete header ranges describe 688,574,839,360 bytes,
while its pinned index declares 1,369,062,772,000. At T427 a clean
tensor lock could hide this discrepancy. A separate risk is counting
the extra layer as part of the 61 executed layers.

* **T428**. Compare a complete pinned index's optional byte declaration
  with the actual spans. Test 16 bytes against 16, 15 and 17, an omitted
  total, malformed totals and simultaneous tensor issues. Keep the two
  numbers and reject a contradiction even when unique counts agree.
* **T429**. Bind the original V3, R1 and V3.2 config, index and every
  shard digest. Derive independent lock shapes from built-in full meta
  serialization, then check against configuration equations, including
  the V3.2 indexer. A 576-row FP8 matrix requires five 128-row blocks.
  Distinguish scales, correction buffers, physically stored prediction
  weights and decoder parameters. Test corruptions shared by the lock
  and headers. Reconcile both graphs and count active and unique
  parameters independently. Preserve native coverage and classify
  index conflicts separately from matches and dtype mismatches.
* **T430**. Recount from original ranges without the verifier. Replay
  both installations offline, compare existing reports and graph
  coverage with T427, and exercise current and earlier evidence readers.
  Keep conflicts out of the matched numerator. No new wire fields.

The [official weight guide](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md)
and [technical report](https://arxiv.org/abs/2412.19437) describe
the appended predictor and shared tables. [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1)
uses the V3 architecture. The [V3.2 inference implementation](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py)
also specifies indexer projections. Metadata cannot establish equal
shared values, the numerical scale encoding, or predictor execution.
Test only this published layout. Reassess other quantization methods
when a complete pinned case fails the offline layout tests.

### T428 results

The 16-byte two-shard control returned `matched_inventory` for a
zero-byte declaration on both T427 builds. Now omitted and exact
totals pass. Declarations of 0, 15 and 17 retain both numbers and
fail strict inventory. A concurrent shape error still identifies the
tensor and suppresses unique parameters. Invalid declarations,
including a fractional byte count, fail before comparison. The
ordinary unpinned probe also stops truncating fractional counts.
Both installations passed 299 verifier and repository tests and
focused Pyright. Ruff and whitespace checks passed.

### T429 results

Replayed all three original public snapshots. Each compressed fixture
contains the pinned config and index plus 163 length prefixes and
JSON headers. Two bounded HTTP 206 reads per shard retrieved 11,888,393
bytes for each of V3 and R1, and 11,941,929 for V3.2. Each reported file
length equalled its prefix, JSON and final tensor offset. V3 and R1
have byte-identical indexes and headers at these pins. The config
hashes and revisions remain separate. No weight contents were read.

| Release and pinned revision | Entries | Index bytes | Header payload bytes |
| --- | ---: | ---: | ---: |
| [V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/tree/e815299b0bcbac849fa540c768ef21845365c9eb) | 91,991 | 1,369,062,772,000 | 688,574,839,360 |
| [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1/tree/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad) | 91,991 | 1,369,062,772,000 | 688,574,839,360 |
| [V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6) | 92,425 | 1,370,793,842,752 | 689,471,107,200 |

Every individual tensor matched the independent full meta serialization
and configuration geometry. The three byte contradictions remain
`archive_conflict`. All three fail a strict pinned inventory requirement.

| Count | V3 or R1 | V3.2 |
| --- | ---: | ---: |
| Decoder unique | 671,026,404,352 | 671,877,929,216 |
| Active including embedding | 37,552,282,624 | 38,403,807,488 |
| Active excluding embedding | 36,625,603,584 | 37,477,128,448 |
| Predictor tensors | 1,564 | 1,571 |
| Predictor stored parameter elements | 13,463,426,048 | 13,477,385,472 |
| Predictor total bytes | 15,424,227,552 | 15,438,725,568 |
| Archive scale tensors | 45,808 | 45,932 |
| Archive scale bytes | 166,161,984 | 166,366,336 |

Parameter elements in the last block include the two physical table
copies. No logical sharing or equality of their values was inferred
from identical shapes. All 59 FP32 correction buffers use 60,416
bytes per archive, including 1,024 in the predictor. The V3.2 norms
are FP32 and the indexer scoring projection is BF16. The declared
`ue8m0` scale format does not establish the numeric contents of FP32
scale tensors.

The first replay exposed 61 missing V3.2 projections on the source
build. Inverting the selector rename restored all 1,098 directly
verified parameters by name, compared with 793 for V3 and R1.
Each model retains 116 native `unverified_layout` banks in both modes.
The separate conversion checks 44,544 FP8 routed matrices per decoder.
All roles and active counts agree in prefill and decode on both builds.

Both builds passed 30 focused tests and Pyright on eight changed files.
Negative cases include a corrupted lock and header in agreement,
missing scales, a truncated last block, misplaced buffers, mixed selector
names, conflicting quantization, changed native auxiliary totals and a
wrong expert partition. Ruff and whitespace checks passed.

### T430 results

#### Independent release recount

Read the archived bytes and original HTTP range logs with the Python
standard library, without importing the tracer or Transformers. Verified
all 489 exact header lengths, pinned JSON digests, contiguous offsets,
shard memberships and file lengths. Every E4M3 matrix has one FP32
scale grid. Every grid has the expected shape after rounding both axes
up separately. For the [T429 releases](#t429-results), the declared
byte total exactly equals **twice the number of stored elements**,
including scales and correction buffers. This arithmetic observation
does not identify how the publishers generated the indexes.

| Release | All elements | FP8 bytes | BF16 bytes | FP32 bytes | Declared / measured |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 and R1, each | 684,531,386,000 | 680,571,043,840 | 7,837,573,120 | 166,222,400 | 1.988256 |
| V3.2 | 685,396,921,376 | 681,408,069,632 | 7,892,369,408 | 170,668,160 | 1.988182 |

A separate parameter calculation used two vocabulary tables, a final
norm, three dense layers and 58 routed layers. Each routed layer has
one router, one shared FFN and 256 routed FFNs. Count eight routed
FFNs for a token. Reducing top-k by one removes
`58 × 3 × 7,168 × 2,048 = 2,554,331,136` active elements and leaves
the unique count unchanged. Both builds keep 58 main router matrices
in FP32 on meta and store them as BF16. The predictor adds one full
routed layer, both stored vocabulary tables, three more norms and
a 2H-to-H matrix. All totals reproduced T429.

#### Partial FP8 blocks

Every release has 62 matrices with an incomplete final 128-row block.
All are `kv_a_proj_with_mqa`, including the predictor. The 512 latent
and 64 rotary rows give a 576 × 7,168 matrix with a 5 × 56 grid.
The [DeepSeek reference kernel](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/kernel.py)
rounds the launch grid up and masks the tail.

With synthetic CPU tensors in both builds, the Transformers
`_dequantize_fp8_weight` helper matched explicit indexing by
`(row // 128, column // 128)` exactly for 512, 576 and 640 rows.
The separate `Fp8Dequantize(None)._dequantize_one` conversion helper
matched at 512 and 640. At 576 it raised `ValueError` because five
does not divide 576. This test isolates a helper's limitation.
It does not establish loading behavior of a complete model. Preserve
the fifth scale row in the verifier.

In a second synthetic test, eight experts with 256 input channels,
128 intermediate channels and two routes per token used independent
scales. Both built-in expert implementations reproduced the explicit
per-token sum. Reversing gate and up projections changed the maximum
absolute error from zero to 0.04165. No published tensor values were used.

#### CLI controls

Both installations rejected the original V3.2 index with exit 1.
In a temporary synthetic copy with its own hash, changing only the
declared byte total to the measured sum passed the inventory gate
(exit 0). The native complete gate still failed on the unconverted
banks. A one-byte discrepancy returned exit 1 again. Removing the
predictor indexer's key scale from the lock suppressed its subtotal
and the unique count. Omitting a correction buffer or corrupting the
last shard digest returned exit 2. The original archive was unchanged.

#### Two-build replay against T427

Both original cohorts reproduced their previous reports and outcomes
byte for byte. The 15/19 and 54/56 commands exited 1 as expected.
Both builds verified all 2,770 layer labels. The [six unresolved
cases](#t410-results) remain separate from the missing archives.
Gated Llama remains excluded. All 138 original trace observations
still report absent native weights.

| Evidence | Transformers 5.26.0 | Source 5.28.0.dev0 |
| --- | ---: | ---: |
| Strict original passes / public candidates | 69 / 75 | 69 / 75 |
| Failed / unsupported | 2 / 4 | 4 / 2 |
| Same-revision archives / passes | 66 / 69 | 66 / 69 |
| Matched inventories / passes | 62 / 69 | 62 / 69 |
| Index conflicts / dtype mismatches | 3 / 1 | 3 / 1 |
| Unpaired | 3 | 3 |
| Parameter roles and active totals recounted | 29 | 29 |

The two archive audits were byte-identical. Of 16 single-file and
50 indexed releases, 50 matched directly and 12 matched after
independent layout conversion. The three additional DeepSeek
conversions have index conflicts. Across all 15 conversions, 709
routed layers cover 1,418 banks and 355,008 matrices. Each model
counts once across the two modes. SmolLM-135M retains its dtype
mismatch. RWKV-4-169M, Nemotron Mini and rednote-hilab Dots1 retain
their [earlier archive limitations](#t424-results).

All 32 reference reports, 69 public reports and 67 prior archive
artifacts were unchanged in each environment. Among 179 GraphIR files,
only the temporary Qwen3 embedding path changed. The operator audit
reproduced T427 for 108 prefill and 71 decode paths. Coverage remains
partial with 327 Softplus and five scatter-add gaps. Current and P93
Rust readers each validated 169 reports per build and agreed with Python
on all 137 public and paired decode profiles.

Both environments used Python 3.12.9 and Torch 2.15.0. The source
checkout was clean at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
Each passed 1,523 tests and nine additional generation checks. All
19 warnings matched T427 by test, category and normalized message
under the [existing warning policy](#t402-results). Ruff formatting
and lint and both Pyright runs passed on 61 files. Both Rust builds
passed rustfmt, the wasm32 check, three Clippy configurations, 91
CLI-feature tests, 48 pure Rust tests and two reader example tests.
These were local CPU and meta runs. Hosted CI, accelerators, remote
model code and published weights were outside the run.

## P180–P182 Indexed attention masks and compaction

At `c58f020` both T430 installations accepted four separate edits to
a two-layer DeepSeek-V3.2 export in prefill (six tokens) and decode
(five cached tokens). Left rank lookup, smallest-first top-k, clamping
the first slot to one and testing validity against one all returned
`mla`. Operand ancestry alone cannot establish the selected positions.
The same paths contain four of the five floating scatter gaps. Qwen4
MoE contributes the fifth. Both builds still have the [T410 blockers](#t410-results).
Keep original task identities and strict criteria intact.

### T431 design

Check the released rank convention against both installed Transformers
implementations. Follow the edges from SDPA through the Boolean selection
mask to the exact top-k index and value ports, masked scores, padding,
right-sided search and boundary adjustment. Verify the causal and padding
limits use the same cumulative counts as the rank lookup. For counts
`[0,0,1,2,2,3]` the physical columns for ranks zero and two must be
one and four. An unavailable rank must not make column zero visible.
Check both the integer scatter-add with validity flags and the Boolean
scatter with a discarded column. Exercise budgets above and below the
key count, a second batch row and single changes to ports and literals.

### T432 design

Verify that the two-dimensional mask feeds padded cumulative counts
and that the fresh scatter destination, relative slots, valid-token
filter and key source agree. Bind the DeepSeek compaction to scoring
and selection. Check the grouped Qwen4 prefill form separately.
For binary input each increment is zero or one, so subtracting the
previous prefix and one, then clamping at zero, gives a slot below
the query length. The grouped form can retain up to one group minus
one more slots. Validate the destination capacity and use the source
element count including zero writes. Show this conditional count only
on proven paths in the optional operator diagnostic. Leave the actual
mask values unknown and the unconditional FLOP totals untouched.
Reject wrong offsets, nonzero padding, missing evidence and state writes.

### T433 design

Use CPU inputs to check physical selections, repeated slots, padding
and bounds independently against the official helpers. Include a
nonbinary counterexample. Replay both installations against the T430
graphs and reports, compare both readers and review warning identities.
Record conditional and unconditional results separately. No changes to
GraphIR, Model Evidence, native support or the downstream consumer.

### T431 results

In both T430 environments the two new prefill and decode cases failed
before the change. Afterward the verifier rejected 11 separate edits
in prefill and 12 in decode per installation. The two-row decode case
has six keys and nine requested ranks. The source build discards a
seventh Boolean column. The lock accumulates integer flags into six
columns. Changes to the validity range, selected port, score mask,
causal bound, padding value or lookup side now fail at the indexer.

Both installations passed 403 tests in the generative cohort and
verifier suites, then all 11 indexed checks after retaining the original
uniqueness checks. Both T430 DeepSeek-V3.2 exports agreed with the
61-layer full meta model in each environment. Focused Ruff and Pyright
checks passed. This verifies the selection structure given a count
table. T432 checks the source of that table and the compacted keys.

### T432 results

The three new cases initially had no floating scatter row. The first
implementation worked on the small folded model but rejected the second
representative of the release. Unfolding the two-layer control reproduced
the failure. Both exporters reused an earlier `atleast_2d` view. Following
rank-preserving views to the original cumulative mask fixes that case.
A cyclic view invalidated the dependent row and left the independent
earlier compaction intact. Invalid slot, validity, destination, input,
source, repeat and group evidence suppressed the conditional count.

Both T430 installations passed 464 tests across the verifier, cohort
and operator suites, focused Ruff and Pyright, and the 61-layer
DeepSeek-V3.2 check in both modes. The independent work check originally
fixed the integer clamp upper bound at seven for prefill. Checking the
last KV column instead reproduced 13 in decode. On each build the five
floating sites expand to 132 calls. Under a binary mask DeepSeek-V3.2
contributes 62,464 prefill and 7,808 decode additions. Qwen4 MoE
contributes 20,480 prefill additions. The 90,752 source elements differ
from 100,992 destination elements. Actual mask values remain unavailable,
so these five rows are unknown and contribute no unconditional subtotal.

### T433 results

#### Independent physical positions

The [CPU controls](../tests/test_generative_cohort.py) enumerate all 256
binary masks for eight prefill positions and 16,384 masks for one new
token after 13 cached positions. For each query enumerate the visible
physical columns directly. Rank them by distinct synthetic scores with
budgets of three and two more than the key count. Both builds returned
the expected ordered indices, including every unavailable slot, and
the expected Boolean mask. Reversing the reference ordering caused
both checks to fail. Nonzero synthetic states also recovered the exact
valid keys and Qwen4 groups and tails. Changing just the final cumulative
count from two to three on a two-slot control caused an out-of-bounds
write in both builds. This is why the conditional work stays separate.

A second CPU run used the release budget of 2,048 and batches of 128
masks. With zero queries and keys and identity values, SDPA returned
the normalized visible columns, including all-zero padded queries.
Changing the search to left-sided lookup while retaining all valid
ranks changed the visible set on 1,024 of 2,048 prefill queries and
8,192 of 16,384 decode queries. A Torch dispatch check observed
BF16 source and destination sizes, a zero destination and in-range
indices at every floating write for 128-channel DeepSeek keys and
256-channel Qwen4 states. Half the source elements across the complete
binary set were zero after masking. They still participate in the
explicit additions.

In each installation, 22 individual mutations per original T430
DeepSeek-V3.2 graph failed at the indexer. Reverting each edit restored
the full-model check. These CPU and meta tests establish mask behavior
under controlled inputs. They do not establish the ranking of learned
scores.

#### Replay against T430

The CLI with `--with-operator-work --with-elementwise-flops` reproduced
the three T432 counts in both environments. The elementwise file had
no scatter rows. The only reference conformance counter change was
`work_unknown` from three to four as the Qwen4 scatter became visible.
The 179-path operator audit already classified this operation as an
arithmetic gap. That audit remained byte-identical in each build, with
327 data-dependent Softplus sites and five conditional scatter sites.
All 108 prefill and 71 decode paths retain partial coverage.

Both public batch results were byte-identical to T430. They exited 1
at 15/19 and 54/56, with gated Llama excluded. The [six original
blockers](#t410-results) remain. All 2,770 layer labels passed. The
two reader versions validated 169 reports per installation and agreed
with Python on 137 public and paired decode profiles. All 32 reference
reports, 69 public reports and 70 archive artifacts were unchanged.
The 66 paired releases still have 62 matches, three conflicting index
sizes and one dtype mismatch. All 138 native observations still have
absent weights.

Among 179 graphs per build, the Qwen3 embedding temporary directory
changed in each. The source checkout also produced the other observed
OLMo3 rotary ordering in both modes. Both old and fresh exports matched
the saved seed 1 or 2 controls byte for byte. Both orderings used the
correct full and sliding frequency sources and rejected a unit scale
on full attention in each mode.

Both builds ran on Python 3.12.9 and Torch 2.15.0, with Transformers
5.26.0 and the clean 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Each passed 1,532 tests
and nine generation checks. All 19 warnings matched T430 by test,
category and normalized message. Ruff and both Pyright checks passed
on 62 files. Both Rust builds passed rustfmt, the wasm32 check, three
Clippy configurations, 91 CLI-feature tests, 48 pure Rust tests and
two reader example tests. No accelerator, hosted CI, remote model
code or published weights were used.

## P183–P192 Generative architecture verification

### T434 design

Both T433 installations accepted three separate DeepSeek-V3.2 edits
per mode. Negation replaced ReLU or one of the two scales became
negative. Changing the top-k direction did fail. Validate the operands
of the actual reduction, following the query-key product through
inverse square root scaling by head width and ReLU, and the projected
head weights through scaling by head count. Check FP32 computation,
the official matmul and einsum layouts, missing attributes and
alternate ports. Compare against the full meta model and replay both
pinned exports. No public schema or consumer changes.

### T435 design

Changing the cache position divisor from one to two passed in both
exports. In a CPU control the new key overwrote slot six instead of
appending at 13. Follow the keys consumed by the score to the actual
compacted states. For decode verify that the write targets padded
history for the same layer using the previous valid count from the
same mask, explicit batch and sequence indices, and the returned
cache. Exercise one and two rows, padding and multiple representatives.

### T436–T443 acceptance

- T436. Check the official CPU scoring path against an independent
  scalar calculation with signed inputs, uneven head weights, padding,
  nontrivial selection and history. Detect wrong scales even when
  rank is unchanged. These synthetic inputs do not predict trained scores.
- T437. Probe Qwen4 grouped attention, MLA and hybrid attention with
  single-operand edits. Fix reproducible gaps within existing checks,
  keep unsupported paths explicit and rerun adjacent positive controls.
- T438. Reconcile 154 unproved zero inventories, 73 missing declarations
  and 84 schedules against available independent evidence. Count only
  fields with a matching positive and a failing negative control.
- T439. Extend the 29 role and active recounts on an additional
  compatible archive family. Require independent storage evidence,
  exact ownership, and total-preserving negative controls.
- T440. Recheck the six original failures and pinned implementation
  evidence. Separate controlled ports from native execution and record
  any changes to the blockers. Do not execute remote code.
- T441. Bound data-dependent Softplus work with explicit assumptions
  and CPU boundary controls. Keep unconditional totals unchanged.
- T442. Test a generative parent across component boundaries. Check a
  concrete projection, sharing or activity discrepancy with an isolated
  edit and preserve unknowns where inputs are insufficient.
- T443. Replay both installations, compare the public and reference
  reports, archive evidence, reader compatibility, warnings and
  operator audit with T433. Record version-specific differences.

### T434 results

Both new tests failed on T433 because changing ReLU to negation
still passed. Each build now rejects 12 individual graph edits per
mode and an incorrect selector scale on the last full-model layer.
The 61-layer release passed prefill and decode in both installations.
Each rejected the three original scoring edits in both modes. Changing
the cache divisor still passed, isolating the T435 failure. The focused
indexed, compaction and MLA suites passed 22 tests per installation.
Ruff and focused Pyright passed.

### T435 results

Both builds originally accepted the changed divisor in both two-layer
cases. An additional ATen export exposed a T434 assumption about the
module spelling of linear projections. Both exports now pass and both
builds reject 14 separate one-row edits and 13 two-row edits. The
one-row export flattens the single state before assignment. The source
build can also reuse the score's FP32 identity cast as the returned
state for FP32 histories. BF16 release histories returned the write
itself in both builds. The 61-layer comparison rejected the changed
divisor and restored the original result in each.

With 13 historical slots and one new token the official CPU cache
matched direct physical compaction on all 16,384 binary masks. Both
installations passed 24 focused tests, Ruff and focused Pyright.

### T436 results

The CPU test runs both official indexers with identity query and key
projections, identity rotary coefficients and signed head weights of
two and minus one. It records the input to top-k without replacing
any operator. Omitting the head-count normalization from the scalar
reference failed on 14 of 36 entries on each build. With both scales
the masked scores and ordered physical columns agreed for all six
queries and for a new token following five cached positions, including
an interior padding slot. Doubling the official scale changed the
scores and left every selected index unchanged. This checks synthetic
FP32 arithmetic, not learned parameters or specialized FP8 kernels.

Each build passed the 25 focused tests and the final targeted rerun.
Ruff and both focused Pyright checks passed.

### T437 design

Both T433 release replays accepted a negative SDPA scale for DeepSeek-V3.2
and LFM2 in both modes. Compare the explicit scale with every underlying
official attention module for MLA and supported hybrid families. This
preserves model-specific multipliers such as YaRN. Qwen4 is outside the
geometry score. Replacing its grouped ReLU with negation left the SDPA
arithmetic check unchanged. Add a separate check to the Qwen4 text
reference replay. Bind the grouped scoring and complete-group limits,
expanded ranks and unfinished tail to the pinned text configuration.
Reuse the two physical mask builders and prefix checks. Do not claim
complete Qwen4 geometry or decode support.

### T437 results

Both builds failed the five hybrid and two indexed controls on the
baseline. Each now rejects a missing or changed SDPA scale and a
mismatched original hybrid module, including folded layers. The pinned
DeepSeek-V3.2 and LFM2 prefill and decode exports passed before the
edit and rejected a scale of minus one in both installations.

The Qwen4 text reference represents ten indexed layers. Both builds
rejected edits to ReLU, summation, division, top-k, physical lookup,
attention scale, group mean and all six active group-size operands.
A seventh division computes a compression tail for future cache use.
It cannot reach prefill SDPA and remains an explicit negative control.
Changing budget, ratio, head count or width independently also failed.
For an independent CPU check enumerate all 1,024 ten-token masks with
group size four, group scores [2, 5, 1] and budgets four and twelve.
All 10,240 queries per budget matched the ordered completed groups and
the separate unfinished tail. Omitting that tail affects 4,216 queries
per budget. These results apply to the grouped selector and dynamic
mask only.

Both builds passed 473 tests in the generative cohort, verification
and operator suites. Ruff and both focused Pyright checks passed.

### T438 design

T409 left 154 zero inventories, 73 missing declarations and 84
schedules. Inspection of the 98 components shows seven BLOOM, Falcon,
GPT-Neo, GPT-NeoX and GPT-J backbones with the same two-projection
dense pattern. This covers 35 previously unscored expert positions
with the existing inventory check. Validate default and explicit widths,
Falcon's own linear class, biases and the full-depth stack. Preserve
the existing raw field ledger. Require the new checks on both passes
of the mutation scorer and compare the unchanged groups to T409.
Missing declarations and schedule labels need distinct evidence.

### T438 results

Five new cases initially had no supplemental expert checks.
Full-depth projection and ownership checks now prove the absence of
routing for seven more backbones. The two mutation commands from T409
passed on T433 reports in each environment, with byte-identical results
between builds. Removing the new comparison groups reproduced the
T409 ledgers exactly. All 30 original and five expansion additions
detected a changed expert field and became unknown without the
positive dense total. Each build passed 421 tests in the verifier
and generative cohort suites. Ruff and focused Pyright passed.

| Outcome | Positions |
| --- | ---: |
| Numeric or semantic match | 1,116 |
| Independently inactive | 274 |
| Zero inventories without sufficient structural checks | 119 |
| Missing declarations | 73 |
| Schedules outside this supplemental comparison | 84 |
| Total | 1,666 |

The remaining 276 positions include all 84 schedules even where
separate model and layer checks exist. The original reports and their
null fields are unchanged.

### T439 design

The T433 archives contain 36 more dense releases across 13 families
with matched inventories. Moving one parameter from the feed-forward
role to attention passed the independent storage check on all 72
graphs because these families returned early. Apply the existing
recount to every reconciled layout. Account for Falcon's packed
attention, norms and tied vocabulary and Phi's output bias. Compare
both active totals and all roles. Keep the SmolLM dtype mismatch and
three missing archives outside the recount. Retain all index conflicts.

### T439 results

All four new tests failed on the baseline. Falcon-40B omits the tie
key. Its official embedding and output weights are the same object
and both names have storage. The positive control uses that identity,
as in the paired replay. Phi-1.5 has a distinct output bias. The
recount includes it independently of whether the table is tied.

Checked 36 more releases across 13 families in each environment.
For every one of the 72 graphs, a one-element transfer between
attention and dense FFN and two separate changes to active totals
failed. Restoring the original values passed all 72. Replaying
`tests/checkpoint_cohort.py` on T433 with `--paired` and `--graphs`
reproduced the 115,295-byte layout audit exactly for each installation.
The independent role and activity check now covers 65 of 69 original
passes. That includes three FP8 index conflicts. One incompatible
inventory and three unpaired releases remain outside. Both builds
passed 110 header tests, Ruff and focused Pyright.

### T440 design

Inspect changes to upstream auto mappings and the T365 ports at
specific commits. A separate MLX-VLM implementation of PhiMoE uses
the maximum offset plus call length for its rotary decision. Pin that
call chain and the OpenELM path. Compare single sequences and mixed
offsets to the author at the boundary in the existing CPU controls.
No MLX or server execution, no change to native acceptance criteria.

### T440 results

Repeated the T365 pin and invocation checks. Both installations
reproduced all 12 original failures. Only the order of two names in
the locked Phi warning changed. The 339 controlled tests passed per
build. The [26 upstream commits](https://github.com/huggingface/transformers/compare/810061e9e7a4f93ba6278e33b05e996a84d1a4e8...f49b28caecaa62d8ada68f639d06aad8b2aea7b6)
changed auto mappings for unrelated models. This was a static review
of the file list and mappings. Only the original two installations
were executed.

The 54 original references matched their digests. Compared the
pinned paths with GitHub trees for four changed repositories.
The two llama.cpp and six MLX-VLM files were identical. Fourteen
of 15 vLLM paths and nine of ten SGLang paths differed, counting
separately the historical vLLM pins at different commits. Reviewed
the changed call sites without running the downloaded sources.

- [vLLM registration](https://github.com/vllm-project/vllm/blob/999a4e760afe903c0e887dbf1969166fb621f077/vllm/model_executor/models/registry.py#L392-L401)
  still distinguishes the two OCR classes and the V4.1 parent.
  No UnlimitedSVG class was found there. The
  [V4.1 decoder](https://github.com/vllm-project/vllm/blob/999a4e760afe903c0e887dbf1969166fb621f077/vllm/models/deepseek_v41/nvidia/model.py#L400-L418)
  selects Engram using the layer layout. [SGLang](https://github.com/sgl-project/sglang/blob/cd38544cc221367e73af2c1e362c609351f170c1/python/sglang/srt/configs/deepseek_v41.py#L32-L40)
  still rewrites the V4.1 class. Neither observation establishes an
  original Transformers export.
- MLX-LM, the two NX-AI repositories, xLSTM-metal and the OCR and
  SVG author repositories retained their reviewed commits. The
  [additional OpenELM path](https://github.com/Blaizzy/mlx-vlm/blob/a1d023773434adafc01e065689e3ad566d53497d/mlx_vlm/models/openelm/language.py#L74-L83)
  rotates keys before updating the cache and uses the input table
  as the shared output. Treat this as related evidence.
- [MLX-VLM PhiMoE](https://github.com/Blaizzy/mlx-vlm/blob/a1d023773434adafc01e065689e3ad566d53497d/mlx_vlm/models/phimoe/language.py#L32-L66)
  applies [SuScaledRoPE](https://github.com/Blaizzy/mlx-vlm/blob/a1d023773434adafc01e065689e3ad566d53497d/mlx_vlm/models/rope_utils.py#L170-L189)
  before cache update. The maximum offset plus query length selects
  the table for the entire call. Its contiguous row choices on the
  T361 inputs are S, L, L, L, S, matching the author. For single-token
  offsets 9 and 4,096 together both rows select L, whereas 9 alone
  selects S. This does not prove earlier cached keys are rebuilt.
  The [SGLang test](https://github.com/sgl-project/sglang/blob/cd38544cc221367e73af2c1e362c609351f170c1/python/sglang/srt/layers/rotary_embedding/rope_variant.py#L150-L166)
  uses a different boundary. [vLLM](https://github.com/vllm-project/vllm/blob/999a4e760afe903c0e887dbf1969166fb621f077/vllm/model_executor/layers/rotary_embedding/phi3_long_rope_scaled_rope.py#L46-L55)
  still uses the runtime maximum.

The two new row checks failed before adding the MLX-VLM rule.
Both builds then passed 120 OpenELM and Phi tests and focused Pyright.
Ruff passed. The expanded manifests verified 61 references across
60 distinct pinned paths. Changing a digest failed the check. These
are CPU controls and source comparisons only. No new strict passes.

### T441 design

T433 contains 327 Softplus sites on 24 paths in each installation.
They expand to 1,230 calls and 17,901,696 elements, all with default
attributes. Report inclusive per-site ranges in the optional operator
diagnostic. For N elements and M nonlinear evaluations, use the
mathematical expression with a reused beta product. M is between
zero and N. Count M calls each to exp and log1p. If beta differs from
one count N multiplications and M divisions, otherwise omit both unit
scalings. Retain N comparisons and the unknown unconditional branch
cost. Validate the threshold, both extremes, repeats, missing metadata
and invalid inputs. Do not infer executed GPU instructions.

### T441 results

Two missing-range assertions failed before implementation. Both builds
then passed 57 tests, Ruff and focused Pyright. Recomputing every
Softplus row from input dimensions and repeats on the 24 affected
T433 paths per build confirmed 327 sites, 1,230 expanded calls and
17,901,696 comparisons. With default beta the exp and log1p ranges
are each 0 to 17,901,696. The actual branch counts remain unknown.
The independent full operator checker is specific to the reference
set. Some public graphs use other floating clamp limits, so the
public replay checked Softplus directly without relaxing that checker.

### T442 design

In both T433 speech reports, transposing the last two dimensions of
Qwen2-Audio's [1, 750, 1280] hidden state left the parent comparison
unchanged. The parent-only linear map consumes 1,280 channels and
writes 4,096. Check the input against the audio tower and the output
against the language embedding width. Reuse the existing strict
projection check with the correct side of the map for each tower.
Keep a missing or dynamic observation unknown. Exercise the archived
report and a same-size transpose. The standalone tower cannot establish
that the parent ran.

A null component total or embedding count also gave a match. Require
observed integer counts for the corresponding inventory, role and buffer
checks. Test missing counts and the shared and untied Whisper controls.
Keep optional checks independent of the component total.

### T442 results

Four unit checks and the speech replay failed before the fix. Both
installations then passed all 381 verifier and upstream tests, the two
speech exports, Ruff and focused Pyright. Strict audio verification now
rejects a transposed output as mismatch and a dynamic width as unknown.
In a separate process, transposing only the official meta projector
weight preserved the parent total of 8,397,094,912 and projector count
of 5,246,976. Both installations reported `audio.projector_shape`.
The Whisper controls cover tied and untied heads, null buffer bytes,
missing parent counts and a boolean in place of a zero. Neither the
portable schema nor the traced component boundaries changed.

### T443 results

Repeated the [offline replay](#t370-results) with a fresh directory
per installation on 2026-12-25 at `0921961`. Python 3.12.9 and
PyTorch 2.15.0 were common to both. The source installation used the
clean checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
The newer mapping review in [T440](#t440-results) was static.

| Original public candidates | Transformers 5.26.0 | Transformers 5.28.0.dev0 |
| --- | ---: | ---: |
| First batch | 15/19 | 15/19 |
| Expansion | 54/56 | 54/56 |
| Strict passes / failed / unsupported | 69 / 2 / 4 | 69 / 4 / 2 |
| Native paths without weights | 138/138 | 138/138 |

Both commands returned 1 per installation. Each batch result matched
T433 byte for byte, including the six remaining blockers and the
separate gated Llama exclusion. Seven cached snapshot checks per build
also verified captured revision and config identity. They overlap the
reference cases and do not increase public coverage.

Both [mutation runs](#t438-results) on fresh reports matched T438
byte for byte across the two installations. The 1,666 positions still
include 1,116 matches, 274 independently inactive fields and 276
unscored positions. The strict audio CLI accepted the original Qwen2
report and returned 1 for each single edit. A swapped width failed
the inventory and projection checks. A dynamic width failed only the
projection requirement.

Both CLIs reproduced the [three conditional scatter counts](#t432-results).
The grouped Qwen4 prefill report also exposed two Softplus sites with
expanded bounds of 0 to 7,424 and 0 to 256 for exp and log1p each.
A separate calculation from shapes and repeats reproduced all 327
[T441 sites](#t441-results) per build. No conditional estimate was
added to the unconditional subtotal.

All 2,770 layer labels passed. All 32 reference reports, 69 public
reports and 70 archive artifacts matched T433 byte for byte within
each installation. The current and P93 Rust readers both validated
169 Model Evidence documents per build, including 68 of the archive
artifacts, and matched Python on 137 decode profiles.

The 115,295-byte layout result was identical across versions and to
T433. All 66 paired releases were checked in both modes. There were
50 direct matches, 12 converted matches, three FP8 index conflicts
and one dtype mismatch. Three releases still lacked paired metadata.
The [role and activity recount](#t439-results) covered 65 releases
including the three conflicts.

The reference counters and operator audit were unchanged per build.
All 179 paths (108 prefill and 71 decode) remain partial, with 327
Softplus and five floating scatter gaps. The recorded total remained
20,729,688,668,416 FLOPs. The separate expanded scalar subtotals were
14,451,723,914 on the lock and 14,451,592,970 on the checkout.

Three raw graphs per installation changed. For the Qwen3 embedding
both local source fields used a different temporary directory and all
other fields agreed. In both modes the OLMo3 graphs switched rotary
order. Each old and new export matched a saved seed 1 or 2 control
byte for byte for its own installation. Both orders bound the correct
frequency source to each attention type and rejected a unit scale
on full attention.

Each environment passed 1,548 tests and nine generation checks. All
19 warnings across eight tests matched T433 by test, category and
normalized message. Ruff and both Pyright runs passed on 62 files.
Both Rust builds passed rustfmt, wasm32, three Clippy configurations,
91 CLI-feature tests, 48 pure Rust tests and two reader example tests.
No accelerator, hosted CI, downloaded weight values, remote model code
execution or downstream integration was used.

## P193–P196 Speech evidence verification

At `61af268` both installations accepted all four unmodified speech
paths and **29 independent edits** after native validation and strict
source verification. T443's Qwen2-Audio and Whisper encoder reports
each accepted changes to the output role, dtype, rank, temporal length,
dynamic time and input batch. Whisper decoder prefill and a fresh
batch-two decode at cache length 13 also accepted an incorrect encoder
span. Decode accepted zero fixed bytes, a cross key truncated to the
self history and a present key that did not grow. The portable schema
cannot establish these model-specific facts on its own.

1. **T444** Verify fixed Mel encoder inputs and hidden states against
   batch, trace dtype and local declarations. Two convolution strides
   yield the declared source positions. Qwen2-Audio also pools adjacent
   pairs with floor rounding. Use the upstream meta encoders for even
   and odd position controls. Keep existing Mel fields independently
   queryable and the parent projection comparison separate.
2. **T445** Verify Whisper decoder token IDs, encoder memory and logits
   against the declared vocabulary, source extent and width. Prefill
   consumes the reported prompt length and decode consumes one token.
   Use the original prefill and a fresh cached report in each build.
3. **T446** Verify Whisper self and cross cache ports per traced layer
   and storage per full decoder layer. For width D, depth L, source S
   and scalar size B, growth is 2DL elements per token and fixed state
   is 2DLSB bytes per sequence. Exercise folded and full traces with
   unequal encoder and decoder depths. Reject a changed port, a
   non-growing history and a redistributed layer ledger.
4. **T447** Replay both installations and the isolated strict CLI on
   the original and mutated documents. Check fresh reports, existing
   readers, the full Python tests, warning baseline and static checks.
   Record the actual replay scope separately from the public census.

Add comparisons only for the selected speech component. Missing
declarations, dynamic dimensions or unavailable evidence must not
count as matches. Explicit contradictions fail even when another
dimension is unknown. Keep GraphIR and Model Evidence v1 unchanged.
No claim about the values in cross K/V or the numerical logits follows
from the shape checks. Packed Omni audio and unrelated decoders have
different contracts and remain outside these checks.

### T444 results

Before the change neither encoder had a speech port comparison. Both
installations now accept the two original T443 encoders and reject all
12 single edits under strict verification after native validation.
Independent batch-two meta encoders with 22 frames, eight bins and
width 16 returned 11 Whisper positions and five Qwen2-Audio positions.
Each build passed 19 focused checks, including missing declarations,
unavailable evidence, duplicate tensors, wrong dtypes and a known
contradiction beside a dynamic axis. The broader verifier and audio
run passed 277 tests before the last integer-dtype control. Ruff and
both focused Pyright runs passed.

### T445 results

All three new checks initially lacked speech comparisons. Each
installation then passed 269 verifier tests and rejected all seven
primary tensor edits per Whisper mode after native validation. Both
the T443 prefill and the new batch-two, 13-token history retained
strict passes. A missing source extent leaves only the memory side
incomplete. The BART control did not activate speech checks. Ruff and
both focused Pyright runs passed.

### T446 results

The two new full-model tests initially had no cache comparison. The
first implementation also accepted a recurrent layer label and an
unexpected representative on an unfolded layer. Both are now checked.
Each installation passed 271 verifier tests, Ruff and focused Pyright.
Batch-two, four-encoder/six-decoder meta models independently supplied
self and cross states. Both fresh FP32 exports at history five had
153,600 fixed bytes and 768 elements per step per sequence. The folded
graph exposed six inputs and three outputs. The full graph exposed 26
and 13 respectively. Each accepted its original and rejected seven
native-valid changes. Two further edits per graph failed native
validation first. The original FP16 Large v3 decode still passes and
the three remaining T443-based cache edits fail strict verification.

### T447 results

On 2026-12-25 the [T443](#t443-results) environments used Python 3.12.9
and PyTorch 2.15.0 with Transformers 5.26.0 and the clean 5.28.0.dev0
checkout at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
The [main CI run](https://github.com/yuxuetr/llm-dag-tracer/actions/runs/51795636690)
passed at `61af268`, before the speech changes. The results below are
local to the new branch.

Each build reproduced the same strict CLI results with two isolated
`python -I -m llm_dag_tracer.verify --batch` runs. The original batch
returned zero. The mutation batch returned one. Each changed document
passed native validation and failed exactly one source check.

| Path | Original | Mismatch | Unknown |
| --- | ---: | ---: | ---: |
| Qwen2-Audio encoder | 1 | 5 | 1 |
| Whisper encoder | 1 | 5 | 1 |
| Whisper decoder prefill | 1 | 6 | 1 |
| Whisper decoder decode | 1 | 9 | 1 |

The four unknowns were dynamic output lengths. Of the 25 contradictions,
seven concerned inputs, 17 concerned outputs and one concerned fixed
storage. The [offline replay](#t370-results) now runs these checks in
`tests/evidence_conformance.py`. The new `speech_port_rejections` counter
is 29 on both builds. Running this test with the published verifier
failed on the first renamed Whisper hidden state. Other conformance
counters were unchanged.

A separate two-mode Whisper Large v3 report had logits [2, 13, 51866]
and [2, 1, 51866]. Both file orders produced identical bytes. Changing
the time axis of either output to -1 affected only its own row. The
combined report, the isolated decode and the two smaller exports each
passed validation in both Rust readers. These are controls outside
the 32-report reference cohort.

The two public batches reproduced 15/19 and 54/56 strict passes, with
the same six blockers and separate gated exclusion. Both returned one
per installation. All 2,770 layer labels matched. Each build matched
its own T443 results byte for byte on 32 reference reports, 69 public
reports, 70 archive artifacts and the 115,295-byte layout inventory.
Of 66 paired releases, 62 matched, three had FP8 index conflicts and
one had a dtype mismatch. The 138 public traces used no weights.
All seven cached snapshot checks passed.

Cross-version drift checks retained ten known measurement differences
on 27 reports and none on two speech and two archived T5 reports.
The remaining effective UMT5 config comparison returned one solely
for its version-dependent digest, which matched each build separately.
The 179-path operator audit was unchanged. Raw graphs differed from
T443 in the Qwen3 embedding temporary path on both builds and OLMo3
rotary order on the source build. Saved seeds reproduced both rotary
orders and rejected incorrect scaling.

Current and P93 Rust readers validated 169 cohort reports per build
and agreed with Python on all 137 public and archived decode profiles.
Each build passed 1,555 Python tests plus nine generation checks.
All 19 warnings matched T443 by test, category and normalized message.
Ruff and both Pyright runs passed for 62 files. Both Rust builds passed
rustfmt, wasm32, three Clippy configurations, 91 CLI-feature tests,
48 pure Rust tests and two reader example tests. No accelerator,
weight values, remote model code or downstream integration was used.

## P197–P199 Causal text verification

At `52dd4c2` both T447 installations accepted six original documents
and 56 native-valid single edits under isolated strict replay. Four
reports (Qwen3-8B, GPT2-XL, Qwen4-35B-A3B and Mamba-130M) each accepted
12 edits to prompt IDs, masks and logits. Qwen3 also accepted eight
decode mask and position edits. The other controls were Qwen2.5-VL
and the Qwen3 embedding pipeline, using the exact reserialized config
from `write_sentence_repo` for the latter. The original Hub bytes
correctly failed its raw digest check. These are local checks on
stored reports, not additional public models.

1. **T448** Extend the existing causal comparison to prefill. Require
   ordered int64 token IDs and attention mask [B, S] and one floating
   logits tensor [B, S, V]. Take V from the selected config, including
   nested text configs. Include GPT2LMHeadModel. Preserve pooled
   embedding, classifier, masked LM and headless tower semantics. Check
   both modes independently, unequal batch and time, swapped or extra
   tensors, missing evidence and known errors next to dynamic axes.
2. **T449** Check the decode wrapper's int64 mask [B, H+1] and positions
   [B, 1] independently of the one-token inputs and logits. At H=13
   the mask must span 14 positions. RWKV carries recurrent states
   directly and must not acquire synthetic mask or position ports.
   Keep cache verification separate and exercise missing history,
   duplicate roles and changed ordering.
3. **T450** Replay the 56 isolated edits, add lasting native and strict
   regression checks, and rerun both installations, public cohorts and
   existing readers against T447. Distinguish newly rejected edits
   from changes to the original reports. Record exact totals and gaps.

Reuse the verifier's shape rows and strict policy. Contradictions
must fail in either mode. Incomplete evidence must never be a strict
match. Verify only wrapper tensor metadata. This does not establish
attention values, actual mask use inside each model or numerical
logits. Leave GraphIR, Model Evidence v1 and downstream code unchanged.

### T448 results

The 11 new tests initially failed in both installations. Six earlier
controls used only a mode label or relabeled a decode step as a prompt.
They now supply actual prompt-shaped tensors while retaining the
independent checkpoint and mode assertions. Each build passed 282
verifier tests, Ruff and focused Pyright. The 27 stored reference
reports exercised 17 causal prompts including GPT2-XL and Qwen4's
nested text vocabulary. Every changed or missing port affected its
own comparison.

The six unmodified CLI controls passed per build. Strict replay
rejected all 48 prefill edits (12 IDs, 12 masks and 24 logits).
An unknown time with a wrong vocabulary was a contradiction.
Four otherwise valid symbolic output times were unknown. The
eight decode context edits still passed, as expected before T449.

### T449 results

Nine new tests failed before the change. The first implementation
caught six contradictions but allowed two dynamic context axes
through strict evaluation. Requiring both new fields fixed this.
Both installations passed 291 verifier tests, Ruff and focused
Pyright. They accepted all six CLI controls and rejected all 56
native-valid edits, including four mask and four position changes
on decode. The missing argument controls remain unknown during
exploratory replay. Reordering two [1, 1] tensors still fails.

Each installation checked 481 causal tensors on the 69 stored public
reports bound to captured config snapshots. There were 207 prefill
and 138 primary decode matches, plus 68 masks and 68 position inputs.
The remaining model, RWKV-4-169M, supplies recurrent states instead.
These checks do not cover the contents of those states.

### T450 results

Both installations repeated the [offline replay](#t370-results) on
2026-12-25. They used Python 3.12.9, PyTorch 2.15.0 and Transformers
5.26.0 or the clean 5.28.0.dev0 source checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. All counts below are per
installation. No weights, accelerator or remote model code were used.

The isolated strict CLI accepted all six original controls (exit 0)
and rejected all 56 edited documents (batch exit 1). Each edit passed
native validation and failed one comparison. The same controls are
covered by `check_causal_ports` in the conformance replay for the four
edited models. Running that check against the archived T447 verifier
failed at the first edit on each model.

| Field | Contradiction | Unknown |
| --- | ---: | ---: |
| Prompt IDs | 12 | 0 |
| Prompt mask | 12 | 0 |
| Prompt logits | 20 | 4 |
| Decode mask | 3 | 1 |
| Decode positions | 3 | 1 |

The 27 main references include 17 causal prompts and one causal
decode. The 51 prompt and two context checks raised exact comparisons
and single-field contradiction detections from 327 to 380. Loss
checks rose from 270 to 323. The other counters, including the 29
speech rejections, were unchanged.

An independent batch-two check used seven prompt tokens. The 36-layer
Qwen3-8B meta model and exported graphs agreed on BF16 logits
[2, 7, 151936] and [2, 1, 151936]. All 36 cache lengths grew to eight.
The decode mask was [2, 8] and positions were [2, 1]. Reversing the
graph files gave identical evidence. GPT2-XL's 48-layer model agreed
on FP32 prompt logits [2, 7, 50257]. Both reader versions accepted
both extra reports.

The public batches returned 1 with the same 15/19 and 54/56 passes,
six blockers and separate access exclusion as [T447](#t447-results).
All 138 exported paths were weight-free and 2,770 layer labels matched.
A separate local stress check took each of the 481 tensors counted
in T449 from the fresh reports, changed axis 1 to its length plus one,
then independently to -1. Native validation accepted all 962 documents.
Strict source checks isolated 481 mismatches and 481 unknowns. This
exercise reuses public models and adds no new coverage to the census.

The [configuration mutation](#t438-results) scorecards reproduced
T443 byte for byte on all 1,666 positions. Each 179-path operator
audit matched T447, including 332 conditional arithmetic gaps. The
only raw graph differences were the temporary Qwen3 embedding path
and, on the source installation, the two OLMo3 rotary orderings.
Saved seeds reproduced both and rejected wrong scaling. Cross-build
drift retained ten known measurement differences on 27 references
and none on the two speech and two archived T5 reports. The effective
UMT5 digest still differed by framework version as expected. Seven
cached snapshots per installation passed identity checks.

Exploratory CLI replay still rejected the 50 contradictions and
returned the six incomplete comparisons as unknown. Restricting
the explicit strict field list to `hidden_size` did not waive any
of the 56 failures. A separate Mistral-7B-v0.1 batch-two control
used histories 4,094, 4,095, 4,096 and 4,103. All 32 official meta
layers retained at most 4,095 past positions. The wrapper masks
still spanned history plus one. Substituting physical length plus
one passed at the first two lengths where it was identical and
failed only `decode_mask` at the other two.

Against each build's T447 baseline, all 32 reference reports, 69
public reports and 70 archive artifacts were byte-identical. Of 66
paired releases, 62 matched, three had FP8 index conflicts and one
had a dtype mismatch. Both 115,295-byte layout inventories agreed.
The P93 and current Rust readers each validated 169 reports and
agreed with Python on all 137 public and archived decode profiles.

Each installation passed 1,575 Python tests and nine generation
checks. The same eight tests accounted for all 19 warnings, with no
change in category or normalized message from T447. Ruff formatting,
lint and both Pyright checks passed across 62 files. Both Rust builds
passed rustfmt, wasm32, three Clippy configurations, 91 CLI-feature
tests, 48 pure Rust tests and two reader example tests. These were
local checks. No downstream integration or hosted CI was run.

## P200–P209 Decode caches and independent evidence

At `38aad37`, strict replay in both T450 environments accepted all 48
standard KV reports and **384 modified copies per installation**. For
each captured report we changed one of eight things, resetting between
edits. Increase past key heads, present value length or present key
width by one, use int64 past values, rename the first past key to layer
999, shift one element from layer 0 to layer 1, replace past length with
-1 or remove the last value for owner 0. All passed native validation.
Changing the mask length failed on all 48 controls. The gap affects
replay of portable evidence. The full meta generation check already
compares actual states in `tests/generative_cohort.py`.

1. **T451** Compare ordered cache inputs and outputs in the existing
   source verifier. Select supported text families from the original
   config, independently of reported cache kind. Account for MHA,
   MQA and GQA, folded and unfolded layers, dtype, batch and one
   step of history. For Qwen3-8B a batch of one at H=13 needs key
   and value pairs [1, 8, 13, 128] and [1, 8, 14, 128]. Missing
   evidence or symbolic dimensions must fail strict replay. Preserve
   other trace modes and explicit contradiction diagnostics.
2. **T452** Recount 2 × KV heads × head width per original layer,
   total elements and bytes per token per sequence, plus fixed bytes
   and kind. The example above has 36 × 2,048 = 73,728 elements
   and 147,456 BF16 bytes. Reject redistributions preserving totals.
3. **T453** Compare physical lengths with the official sliding window
   at W-2, W-1, W and beyond, including mixed schedules and disabled
   windows. Preserve logical masks and unclipped rates. Compare batch
   two with native states and exercise conflicting owners.
4. **T454** Audit MLA, hybrid and linear states separately against
   T450 and native module shapes. Extend only the observed layouts,
   including fixed storage and FP32 recurrence. Keep V3.2 indexer
   evidence independent. Record unsupported cases explicitly.
5. **T455** Keep the mutations reproducible. Replay both installations,
   original public cohorts, archived pairs, conformance and readers.
   Compare to T450 and separate missing data from contradictions.
6. **T456** Revisit the 119 zero inventories, 73 absent declarations
   and 84 schedules in T438. Require an independent structural check
   and a failing edit before changing any score.
7. **T457** Check the three unpaired releases for revision-bound header
   evidence. Reconcile the three index conflicts and one dtype mismatch
   only with independent layout evidence. Keep unresolved cases visible.
8. **T458** Exercise Qwen4 beyond grouped prefill. Check full-depth
   single-step state, grouped attention and PLE against the official
   implementation. Report the first divergent tensor or unsupported op.
9. **T459** Recheck the six T440 releases against pinned upstream code,
   implementation and model sources. Re-run both modes on unmodified
   configs. Keep partial evidence distinct from strict passes.
10. **T460** Reconcile the 327 Softplus and five scatter gaps against
    independent operator controls. Report conditional ranges separately
    from measured arithmetic. Re-run the census and document limits.

Use existing Model Evidence v1 and GraphIR. No new backend, consumer
integration or weight download is needed to reproduce the failures.
For each change require an unmodified control, a contradiction and a
loss of evidence. Run both builds and update this record before closing
the task. Downstream card presentation remains external.

### T451 results

All 13 new cases failed on the baseline in both T450 installations.
Each now passes 304 verifier tests, Ruff and focused Pyright. Strict
replay accepted all 48 original standard reports. It rejected the 336
tensor edits, each at exactly one of `cache_input` or `cache_output`.
The 48 mask controls still failed only at `decode_mask`. The 48
equal-total transfers still passed at this stage.

Independent official meta models and exported graphs agreed at batch
two, history seven and one new token. Qwen3-8B used eight KV heads
of width 128 over 36 layers. Falcon-7B used one of width 64 over
32 layers. GPT2-XL used 25 of width 64 over 48 layers. Both builds
matched every past and present state with `check_cache_step`. The
temporary source environment lost its path files at midnight. Restored
its local Python paths and checked the same 5.28.0.dev0 checkout
at `810061e9e7a4` before repeating the checks.

### T452 results

Six new tests first failed per build. Both installations now pass
310 verifier tests, Ruff and focused Pyright. For the three official
batch-two controls from T451, the per-sequence slopes were 147,456
(Qwen3), 8,192 (Falcon) and 614,400 (GPT-2) bytes per token.

Using T450 captured configs and exported reports, all 48 originals
passed native and strict replay. All 384 modified reports passed
native validation but failed exactly one strict comparison per edit.
There were 192 cache input, 144 output and 48 storage failures per
installation. The separate 48 wrong-mask controls remained isolated.
The combined Qwen3 reference passed 23 independent contradiction
checks and 21 loss checks including null per-layer increments.

### T453 results

Five new cases exposed self-consistent incorrect layer labels and
cache lengths on both T452 builds. Both installations now pass 315
verifier tests, Ruff and focused Pyright. T452's strict replay counts
are unchanged. Official configs reproduced all 32 reports in the
eleven window-capable families, including disabled windows.

On each installation, a batch-two Mistral-7B-v0.1 control repeated
the four T450 histories. Physical lengths before and after were
4,094 → 4,095, then 4,095 → 4,095 for the other three steps. All
eight added length errors failed exactly the corresponding cache
comparison. The mask continued to span the logical history.

A separate synthetic Qwen3-8B schedule assigned the first 18 layers
full attention and the other 18 a window of six. The official meta
model agreed with the folded graph at batch two, H=7. The first
group grew to eight, the second retained five and the unclipped
rate stayed at 147,456 bytes. Changing the second group to full
attention and lengthening its tensors passed native validation
but failed both strict cache port comparisons.

### T454 results

At T453 both builds accepted all 21 other original reports. On each
one we increased the last past tensor's final dimension by one, set
the last output dtype to int64, increased fixed bytes by one and
set its final output dimension to -1, each on a separate copy.
DeepSeek-V3.2 rejected its four edits at `indexed_cache`. The other
20 reports accepted all 80 edits, including four compressed MLA,
ten hybrid and six linear-state releases in the original set.

The new layouts use raw source schedules, state sizes, trace precision
and original layer counts. Six new unit cases first failed on T453.
A separate run of the T438 scorecards exposed a duplicate diagnostic
on declared layer labels. Two additional controls reproduced that
failure. The verifier now checks declared labels separately and
requires the result in strict replay. With no declaration it compares
the labels directly against the effective cache schedule.

Both installations passed 479 verifier and generative cohort tests,
Ruff and focused Pyright. The 1,666-position scorecards reproduced
T450 exactly. Each installation accepted all 21 originals and rejected
84 native-valid edits including the four V3.2 controls. Expected
depth, fixed bytes and growth for the 20 newly checked reports matched
T450's official meta checks over 871 original layers in 12 families.
Other architectures, including Qwen4 PLE, are outside this check.

### T455 results

Repeated the [two offline batches](#p73-generative-cohort) and
[T370 checks](#t370-results) on 2026-12-26 with the T450 installations.
The [cohort runner](../tests/generative_cohort.py) now calls
[`check_cache_ports`](../tests/evidence_conformance.py) after the
official meta step and before saving a passing report. Each
`cache_rejections` unit is one native-valid copy that failed exactly
the intended strict comparison. Passing the same test to the archived
T450 verifier stopped on the first mutation of each of 68 reports.
V3.2 already rejected all four of its controls.

| Per installation | Captures | Original layers | Rejected copies |
| --- | ---: | ---: | ---: |
| Standard KV | 48 | 1,838 | 384 |
| Hybrid | 10 | 378 | 40 |
| Linear state | 6 | 284 | 24 |
| Compressed MLA including V3.2 | 5 | 270 | 20 |
| Total | 69 | 2,770 | 468 |

The batches still exited 1 with 15/19 and 54/56 original passes,
92 and 376 rejected edits and the same six blockers. Llama access
remained a separate exclusion. The 138 original traces had no weights.
Only the edit counter changed in the public result rows. The 27 main
references gained three exact comparisons and three contradiction
checks (380 → 383 each), and three loss checks (323 → 326).

An additional isolated CLI batch used the 69 original captures, then
four separate edits per report. Increment the byte rate, remove the
byte rate with an explicit unknown evidence entry, set the final
past tensor's batch to -1 or increase the last present tensor's batch
by one. Strict replay with captured identity, both modes and only
`hidden_size` on the explicit field list accepted all originals
(exit 0) and rejected all 276 copies (exit 1). Exploratory replay
rejected 139 contradictions and retained 137 unknowns. V3.2 uses
the pre-existing exact indexer contract, which treats a symbolic
axis as a mismatch. These exercises do not add new public models.

On the fresh public reports, a local sweep changed the last axis
of every cache tensor to its value plus one, then separately to -1.
Native validation accepted all 1,620 copies per build. The 399 inputs
and 399 outputs each gave one contradiction and one unknown. All
24 edits to V3.2's 12 ports failed at `indexed_cache`. A separate
Python-only sweep added one element to each original layer's rate in
turn and removed one from a different positive rate. All 2,486
same-total transfers failed only the storage or indexer requirement.
The 284 layers of linear-state models have no positive donor and were
excluded from the transfer experiment.

Relative to T450 each build reproduced 32 references, 69 public reports,
70 archive artifacts, both field scorecards and the 179-path arithmetic
audit byte for byte. Only the temporary embedding path changed in raw
graphs. The two known OLMo3 orderings rejected altered rotary scaling.
All seven cached snapshot checks passed. The P93 and current Rust
readers each accepted 169 reports and matched Python on 137 decode
profiles. The same 115,295-byte layout audit covered 66 release pairs
(16 single-file and 50 indexed), including three index conflicts and
one dtype mismatch. No new header evidence was retrieved. Cross-build
drift retained the ten existing measurement differences and the
expected UMT5 effective-config digest difference.

Both installations passed 1,605 Python tests and nine generation
checks. All 19 warnings matched T450 by test, category and normalized
message. Ruff formatting, lint and both Pyright checks passed across
62 files. Rustfmt, wasm32 and three Clippy configurations passed,
as did 91 CLI-feature tests, 48 pure Rust tests and two reader
examples in each installation. No hosted CI, accelerator execution,
downstream integration or numerical weight check was performed.

### T456 design

The T455 scorecards in both builds still have 90 + 29 zero-inventory
gaps and 41 + 32 missing declarations. The first group includes
SSM blocks without a positive dense projection inventory and component
layouts that do not use the audited projection ownership rule.
The second includes absent position, head, activation and normalization
observations. Neither a zero nor an omitted value proves inactivity.
Keep these 192 positions unscored until a positive ownership check
or an independent observation and its negative controls are available.

For the remaining 39 + 45 schedule gaps, the existing public cohort
checker reproduced 20 + 45 complete schedules on fresh official meta
backbones (2,572 layers) per installation. T455's framework field
comparison returned no schedule for any of these. Share the existing
per-block selector with the verifier and check all original positions,
including the last one. Require a version-matched full stack, reject
a changed label or owner, and leave lost labels unknown. Record a
supplemental match only where no raw schedule was scored. Removing
these groups from both new scorecards must reproduce T455. The other
19 components lack a supported selector or require a different stack
or tower. Do not infer full attention from depth alone.

### T456 results

Both T455 builds passed all 480 verifier and cohort tests, Ruff and
focused Pyright. The new Qwen3 control initially found no framework
schedule. An additional control showed that a known stack could hide
a conflicting child. Each original position now checks its label source
and index. Framework checks also require the canonical portable stack.

Both scorecards added exactly 20 + 45 matching schedules, each with
a rejected final-label edit and an unknown result after removing that
label. Omitting just these new framework groups reproduced both T455
scorecards exactly. Separately, for each of the 2,572 positions change
one label to a different attention type and then remove it, restoring
the original between positions. All edits isolated the correct index
and all removals were unknown in both runs. The 19 remaining schedules
include six positions in separate towers or wrappers and thirteen
without a supported full-stack selector.

| Outcome across 98 components | Positions |
| --- | ---: |
| Original declaration comparisons | 1,063 |
| Additional framework matches | 53 + 65 |
| Independently inactive | 274 |
| Unscored zero inventories, missing declarations and schedules | 119 + 73 + 19 |
| Total | 1,666 |

This gives 1,181 matches and 211 unscored positions. The 65 checks
reuse full meta evidence and do not add any new public releases.
No report, schema or portable strict requirement was added.

### T457 design

The seven affected T455 releases still resolve to the pinned config
digests. The original Dots1 revision lists one incompatible single
file alongside an index referring to 67 absent files. Compare that
standalone header with the expected shapes as a negative control.
Do not count it as the indexed checkpoint. For the three DeepSeek
conflicts, an independent count of all original tensor shapes gives
exactly half of each index total. The current result only gives the
two different byte totals. Show an exact positive integer ratio of
index bytes to physical elements when all tensors agree with the
lock. Include scales, buffers and stored copies. Never round a ratio,
infer a dtype or allow arithmetic agreement to clear a conflict.
Test zero, omitted and off-by-one totals, a simultaneous shape
disagreement and the three complete archives. Compare all 489 shard
sizes against the revision-specific release listings. Repeat the
SmolLM header and uncast full-model comparison in both builds.

### T457 results

Queried the Hub model API at each of the seven original revisions with
`blobs=true`. Checked repository ID, revision, raw config digest, every
available index digest and file membership. Only the single-file headers
needed two additional HTTP 206 ranges each. No payload was read.

- [RWKV](https://huggingface.co/RWKV/rwkv-4-169m-pile/tree/46bdc280eb97b6141d5d51a935e0c4870ecaefcc)
  and [Nemotron Mini](https://huggingface.co/nvidia/Nemotron-Mini-4B-Instruct/tree/791833e92ebddb0bc2c1007f6d2b6764f886a2ae)
  have no Safetensors files at these pins.
- [Dots1](https://huggingface.co/rednote-hilab/dots.llm1.base/tree/da55f63a92cbe602f2d8afc04d24b6383b928d9e)
  still lacks all 67 indexed shards. The separate 38,312-byte JSON
  header has digest `ddfa4c136dee76145f6a41cf33048587bf0715018c2f81cf4e1a9d180a901b82`.
  Compared its 338 FP32 entries with the 24,231 expected names using
  the [T423](#t423-results) serialization of the identical config.
  Of 173 shared names, all differ in shape and dtype. Its input table
  is [151936,1536] against [152064,4096]. There are 165 unexpected
  and 24,058 missing names. No original pair was added.
- [SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM-135M/tree/1d461723eec654e65efdc40cf49301c89c0c92f4)
  reproduced the archived prefix and JSON byte for byte. The
  [272 FP32 versus BF16 differences](#t408-results) remain.

For each [T429 DeepSeek revision](#t429-results) all 163 published
file sizes agreed individually with prefix + JSON + final offset.
Recalculated the following directly from all stored shapes, including
prediction heads, buffers and scales. Every tensor span had the expected
width and every name belonged to its declared shard.

| Release | Stored elements | Index minus payload bytes |
| --- | ---: | ---: |
| V3 and R1, each | 684,531,386,000 | 680,487,932,640 |
| V3.2 | 685,396,921,376 | 681,322,735,552 |

All three indexes equal two bytes times the stored elements. Thus the
excess equals FP8 elements minus twice FP32 elements. This equality
does not establish how the publisher computed the total. The 8-byte
index over four FP32 elements failed the new diagnostic test before
the change. It now reports a quotient of two and still fails strict
inventory. Both T455 builds passed 52 focused tests, Ruff and focused
Pyright. The full paired graph audit reproduced T455 exactly after
removing the three new quotients. Among 69 original public passes,
62 inventories match, three conflict, one differs in dtype and three
remain unpaired.

### T458 design

The full Qwen4-35B-A3B text model succeeds on meta for batch two at
H=11,12,13 on both T455 builds. At H=13 its first indexed block
(original 3, folded 2) retains [2,4,128] compressed keys and a
[2,4,256] tail in addition to K/V. T457 exports a decode without
either indexer input or output. Existing PLE shapes agree, including
the int64 context. This silently loses attention history.

Use the existing cache slots and restore both streams. Compare all
40 native layers before and after one token. Check group capacities
3→3, 3→4 and 4→4, the PLE convolution and token context, and the
attention path through the actual exported graph. Each 4-token
group contributes 128 stored elements per indexed layer, or 32 per
token amortized. Keep exact rounded capacities on the ports, add
10 × 4 × 256 × 2 fixed bytes for the tails and reject fractional
rates rather than rounding. Require Python and Rust to agree on
new graphs, reject missing and altered states, and replay the
existing prefill and DeepSeek controls. No wire fields change.

### T458 results

On both T455 builds the first new check failed at `past_indexer_2`.
The old Rust reader rejected the corrected GraphIR and the old
portable replay had no cache comparison for this family. A native
step from the full 40-layer [text model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
now agrees with exported past and present shapes and dtypes. At batch
two, histories 11, 12 and 13 give 3→3, 3→4 and 4→4 pooled keys per
indexed layer. At 12 we also compared the unfolded export. All four
graphs produced a single logit position. In the folded DAG both
indexer inputs and both PLE histories reach their corresponding
outputs and the top-k feeding SDPA.

Each of ten indexed layers contributes 1,024 KV elements plus
128/4 = 32 amortized index elements. The total is 21,120 BF16 bytes
per token per sequence. Actual index allocation increases in groups.
The 30 BF16 convolution and FP32 matrix pairs, one [8192,9] BF16
PLE convolution, two int64 context IDs and ten [4,256] BF16 tails
require 65,048,592 fixed bytes per sequence.

Re-exported the four graphs per build, checked strict config replay,
and compared current and P93 Model Evidence reader results. All
agreed. Changing each state width, removing either grouped state on
each side or changing a storage total isolated the corresponding
field on 27 × 3 + 247 = 328 copies per build. The original incomplete
GraphIR now fails export at the missing indexer. Re-trace it.
Both builds passed 64 focused tests, nine generation tests, Pyright
on 62 files, rustfmt, wasm32, all three Clippy profiles, 92 CLI
feature tests, 49 pure Rust tests and two reader tests. Ruff passed.
This covers the text stack on meta. It does not establish numerical
equivalence, the visual parent or a new public cohort pass.

### T459 design

T458 passed the full Python gate in both builds with 1,609 tests and
the same 19 warnings. The six [T440](#t440-results) blocked rows in
the T455 batches stop at mapping, configuration or the first replay
failure. They do not show whether an independent decode was attempted.
Keep the original failure and denominator. For those stages record
both direct mode outcomes on the already checked local snapshot,
without overrides, enrichment or remote code. Never attempt a gated,
missing or unverified config. An exportable mode is not a strict
pass. Exercise a split outcome, a changed digest and a skipped pin.
Repeat the T340 repository calls separately after checking the
offline main refs. Compare the two routes and recheck all six
source manifests and the architecture-specific controls.

### T459 results

The two new batch assertions failed before implementation. Both
T458 builds passed the three batch controls and 339 architecture
tests. Ruff and focused Pyright passed. The two mode results now
appear under `direct` in [the batch](../tests/generative_cohort.py)
only for mapping, official config or replay failures after verifying
the pin. A synthetic decode success following a prefill failure kept
the original failed row and wrote no report.

Rechecked the 61 T440 source digests across 60 distinct paths.
Adding a byte failed each digest. Reviewed the pinned OpenELM
key update, Phi rotary boundary, OCR insertion mask, SVG input
size, V4.1 Engram selection and xLSTM kernel choice. The [T365
limits](#t365-results) and [T440 port comparisons](#t440-results)
still apply to these revisions. No serving framework was executed.

Each installation resolved all six main refs and config digests
to the locked revisions. The checked snapshot paths and the [T340
repository calls](#t340-results) gave the same error class and
diagnostic prefix in all 12 cases per build. Both modes rejected
the xLSTM chunk kernel and Phi primary class, and could not map
OpenELM or DeepSeek-V4.1-Flash. DeepSeek-OCR and Unlimited-SVG
stop at the parent type on 5.26.0 and the vision subconfig on
5.28.0.dev0. The two routes test the same six releases. No
change to 69/75 strict passes or the gated exclusion.

### T460 design

The T455 census groups 327 Softplus and five floating scatter-add
sites as arithmetic gaps. It loses the valid per-row bounds from
T441 and T432. Sum expanded bounds and conditional source additions
in a separate section, retaining eligible site and call counts.
A missing or invalid premise must not contribute to that section.
Compare all other census fields with T455. Independently recompute
from shapes, repeats and CPU controls.

The four T458 Qwen4 decode graphs are outside the 179-path set.
Their grouped scatter-add currently returns `unverified_compaction`.
The historical tail replaces the zero-filled prefill destination.
For one query and binary cumulative counts, subtracting the previous
whole groups bounds the write slot to the current group. Verify the
exact tail owner, shape, dtype, padding and prefix before reporting
one conditional addition per source element. Test a wrong layer,
omitted tail and altered grouping. Leave the unconditional arithmetic
partial.

### T460 results

Before the change neither audit included the conditional estimates.
The new Qwen4 decode scatter also failed its row-level control.
Both T458 installations now pass 538 tests across the three affected
suites, Ruff and Pyright on 62 files. The [operator census](../tests/operator_gaps.py)
re-exported all 101 T455 reports from their recorded graph inputs.
Removing only `conditional` reproduces every prior census field.
The 108 prefill and 71 decode paths retain all 332 arithmetic gaps.

| Conditional work | Sites | Expanded calls | Expanded result |
| --- | ---: | ---: | --- |
| Softplus, default beta | 327 | 1,230 | 0–17,901,696 each for exp and log1p |
| Scatter-add, binary attention mask | 5 | 132 | 90,752 source additions |

Counting directly from input shapes and repeats reproduced 17,901,696
Softplus comparisons across 24 paths. The CPU controls cover the
threshold and both extremes for beta 1 and 2. The five scatters write
into 100,992 destination positions. Only the 62,464 + 7,808 DeepSeek
and 20,480 Qwen4 source elements establish a conditional count.
Nothing here raises the unconditional scalar subtotal.

Separately, the T458 single-token graphs each give 5,120 conditional
source additions (batch 2 × 256 channels × ten original layers).
Changing the retained layer, losing its input or altering the group
divisor suppresses that estimate. On CPU, enumerate all binary masks
of lengths 12, 13 and 14. Feed ascending position IDs as scalar values
to the official `prepare_compression_groups` for the history and then
one token. Independently retain only valid positions, remove completed
groups of four, append a valid query and pad the remainder with zeros.
All 28,672 candidate groups and output tails matched in both builds.
The four new graphs remain outside the fixed census.

Both installations passed the full warning gate with 1,610 tests
and the same 19 reviewed warnings. Fresh runs reproduced all 32
reference reports and 69 passing public reports byte for byte
against each build's T455 baseline. Both public batches still
exited 1 with the same six blockers across 75 accessible models.
The gated exclusion stayed separate. Each installation rejected
all 468 cache edits. The new captures reproduced both T456 field
scorecards exactly and the same 179-path census above.

## P210–P215 Recurrent paths and generative field coverage

At `919116b`, the native [xLSTM control](../src/llm_dag_tracer/xlstm.py)
accepted a 31-layer description of the 32-layer model, a one-channel
FFN, a different normalization epsilon and an all-attention schedule in
both modes. Replacing any prefill stabilizer maximum, either mode's
log-sigmoid, SiLU or any of the three tanh operations also passed.
The release still selects three unsupported kernels. Keep these
controls local and the six T459 failures in the public denominator.

1. **T461** Check metadata against the pinned dimensions and native
   kernel choice. Reconcile the representative's weights with the full
   parameter layout and component totals. An exchange between the
   projection and FFN totals must fail even when their sum is constant.
   Exercise swapped same-width IDs, missing bias and altered folding.
2. **T462** Trace the native equations in the [reviewed source](#t399-results)
   from the five projections through all eight prompt positions or one
   cached query. Require a matching time index, carry, gate cap, scaled
   query, readout, output block and three final writes. Check mutations
   at the beginning, middle and end against the independent CPU controls.
3. **T463** The two Qwen2.5 text towers account for ten unscored expert
   fields and two schedules. Select the official text model from the
   flat VL declaration or the Omni thinker, never the talker. Compare
   every index, mask selector, gate/up/down projection and the positive
   FFN total. An unrelated tower or missing layer cannot establish a match.
4. **T464** Four GPT-2 and OPT captures contribute twenty more unscored
   expert fields. Account for transposed Conv1D weights and the OPT
   decoder's own FFN. Check self-attention indices and causal selectors
   in these families, GPT-J and GPT-NeoX. Leave unsupported masks unknown.
5. **T465** T5 and BART contribute another twenty expert fields and four
   schedules. Compare each tower separately against the full meta model.
   Check cross-attention boundaries and T5's first-block bias. Reject
   missing projections, wrong towers and changes to the final layer.
6. **T466** Compare both scorecards to T460 after removing only new
   checks. Keep 98 components and 1,666 positions. Exercise the rejection
   gates with changed and missing evidence. Repeat the six controlled
   suites and both public batches, then run the complete warning gate
   in the T460 environments. Preserve exclusions and version differences.

These changes affect local validation only. No public schema, remote
code execution, checkpoint values or downstream model cards are needed.

### T461 results

Both new tests failed first on the false layer count, then on the
extra gate input. The local checker now reconciles 18 representative
parameters with all 483 native entries, including the two mandatory
gate biases, norm weights and the separate output head. The FFN
accounts for 32 × 3 × 4,096 × 10,944 = 4,303,355,904 parameters.
The 6,865,424,896 total did not change. Both T460 builds passed 38
xLSTM tests, including 23 independent edits per mode, Ruff and
focused Pyright. No release kernel or provenance was substituted
in the public runner.

### T462 results

Replacing log-sigmoid passed the original graph check in both modes.
The counter increment also survived the first round of edge checks.
The new native check follows operator inputs and scalar arguments,
including both occurrences of the forget sum, three carried states,
the ordered stack of eight normalized reads and the in-place offset.
It rejects an extra unconsumed write. Compare the [native equations](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/xlstm/modeling_xlstm.py#L388-L449)
with the independent FP64 recurrence in [test_xlstm.py](../tests/test_xlstm.py).

Both builds passed 40 xLSTM tests, Ruff and focused Pyright. On a fresh
native trace replace each operation in turn by negation (exp for an
existing negation), restore it, and recheck the original. Each build
rejected all 499 prefill and 130 decode changes. The CPU comparisons
still cover 1, 63, 64, 65 and 129 tokens. The edge checks are specific
to these two folded native exports and do not validate the requested
Triton kernels.

### T463 results

The VL fixture uses top-level text declarations. The Omni configuration
nests its text stack under the thinker and has no standalone AutoModel
mapping in either build. Both new cases failed before selecting the
actual language model from the same official parent used for inventory.
Removing the VL depth or Omni text config initially allowed defaults.
The scorecard now requires the explicit dimensions and thinker path.

Both T460 builds passed 483 verifier and cohort tests, then four focused
checks with the omission controls, Ruff and focused Pyright. The full
meta towers contained 80 × 726,663,168 = 58,133,053,440 and
28 × 203,685,888 = 5,703,204,864 FFN elements respectively.
Both scorecards added two matching schedules and ten independently
inactive positions. Every edit failed and every omission was unknown.
Excluding those twelve groups exactly reproduced the T460 results.
No speech generation or visual attention was scored as text.

### T464 results

Five new controls initially returned no supplemental schedule.
The GPT-2 FFN check compares [input, output] weights with output
biases. OPT owns fc1 and fc2 directly and its optional embedding
projection is outside the FFN. Two bias settings, a transposition,
a shared final projection and changed causal selectors were tested.

Both builds passed 26 focused tests, Ruff and focused Pyright. On
the T460 reports the original scorecard added seven schedules
(48 GPT-2, 60 OPT, 28 GPT-J and 50 GPT-NeoX layers) and twenty
independently inactive positions. All 27 edits and 27 omissions gave
the expected mismatch and unknown outcomes. Removing the 14 new
family/field groups reproduced the T463 result exactly.

### T465 results

All six controls initially lacked the schedule. Four additional
cross-tower substitutions passed when the T5 output projection of the
last FFN was tied to the other tower. The comparison now checks the
block parameters separately from the legitimately shared token table.
BART uses distinct encoder and decoder widths. For T5 the first self
attention owns the relative bias, the later blocks reuse it, and the
decoder cross-attention has no such table. Tests include asymmetric
depths, mismatched causal flags and ordinary and gated T5 projections.

Both builds passed 32 focused tests, Ruff and focused Pyright. The
four original towers contributed 24 layer positions. Both runs
added four schedule matches and twenty inactive expert fields.
All 24 edits were rejected and 24 omissions remained unknown. Dropping
only the twelve added family/field groups reproduced T464 exactly.

### T466 results

On 2026-12-26, repeated the [offline replay](#t455-results) from
`bfdd818` on Python 3.12.9 and PyTorch 2.15.0, with Transformers
5.26.0 and local 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. All counts are per
installation. No weights or remote model code were loaded.

After conformance and the two public batches, run the field checks
from the repository root. Use the original Hub cache for the first
batch and the [expansion cache](#p73-generative-cohort) for the second.

```sh
export HF_HUB_OFFLINE=1
python tests/evidence_mutations.py "$run/reports" "$run/e/reports"
HF_HUB_CACHE="$expansion_cache" python tests/evidence_mutations.py --expansion "$run/p73/reports"
```

| Outcomes across 98 components × 17 fields | T460 | T466 |
| --- | ---: | ---: |
| Raw matches | 1,063 | 1,063 |
| Additional framework matches | 118 | 131 |
| Independently inactive | 274 | 324 |
| Zero inventories without a structural check | 119 | 69 |
| Missing declarations | 73 | 73 |
| Schedules without a supported selector | 19 | 6 |
| Total | 1,666 | 1,666 |

There are now 1,194 matches and 148 unscored positions. The six
remaining schedules belong to BLOOM, BERT, DistilBERT, ELECTRA,
RoBERTa and XLM-RoBERTa. No new matches came from changing an
existing field or counting an inactive mechanism as a known value.
Dropping the 38 new family/field groups reproduced the first T460
scorecard. The second was byte-identical. Each of the 63 new checks
returned mismatch for an edit and unknown for a removal.

Separately, change each of the 318 new layer positions in turn to
sliding attention, then set its type to null. All changes isolated
the exact index and all omissions remained unknown. For the ten
new dense stacks, increment and then separately remove each of four
inventory roles. All 40 pairs produced mismatch and unknown for all
five expert fields. Decrementing any of 114 added result counters
failed the gate. The unmodified scorecards passed.

Both public batches exited 1 with 15/19 and 54/56 strict passes,
the same six [blocked releases](#t459-results) and one additional
access exclusion. Both modes still failed on each blocked release.
All 468 cache mutations were rejected. All 32 reference and 69
public passing reports matched their respective T460 baselines
byte for byte, as did the [179-path operator census](#t460-results).
All 332 conditional arithmetic gaps remain.

The five test files for the six blocked releases passed 343 tests
in each build. The [xLSTM example](../examples/verify_xlstm.py)
passed native CLI export and validation with all 483 tensors and
134,480,896 fixed state bytes. The maximum absolute error across
synthetic CPU comparisons at 63, 64 and 65 tokens was below 2.84e-7.
On the locked installation both original T460 native graphs passed
the new checks. Only local source line numbers differed on re-export.
Neither test executes the selected Triton kernels.

Both installations passed `python tests/check_warnings.py -q -rs`
with 1,627 tests and 19 reviewed warnings. Sorting the listed tensor
attribute names reproduced both T460 warning summaries exactly.
Ruff check and format passed. Pyright reported no diagnostics across
62 files in either environment. No protocol or downstream change
was required for these local comparisons.

## P216–P219 Recurrent parameter ownership

At `a3235cd` the independent Mamba comparison only returned a schedule.
On the 24-layer Mamba-130m fixture in both T466 environments the last
mixer still matched after setting its cache index to zero. Of the 148
unscored fields, 54 belong to six Mamba and Falcon-Mamba stacks and
nine to RWKV when considering only expert fields, attention heads,
head width and RoPE base. Zamba contributes five more expert fields.
A zero router count alone cannot prove which network is present.

1. **T467** Compare all Mamba and Falcon-Mamba blocks with the official
   full meta backbone, including cache index, state and time projections,
   grouped convolution, biases, disjoint ownership and final norm.
   Falcon-Mamba's three per-layer normalization buffers must stay out of
   the parameter count. Require a positive SSM total, the corresponding
   norms and zero FFN and expert roles before scoring the nine fields as
   inapplicable. Leave context limits open.
2. **T468** Check RWKV time mixing and channel mixing separately, with
   different attention and FFN widths and the first block's extra norm.
   Require both positive totals. Reuse the nine field comparisons only
   after checking all blocks. Preserve the declared single-forward limit.
3. **T469** Check the Zamba hybrid positions and the three shared FFN
   projections against the original stack. Thirteen uses of one set of
   weights count once. Reject a detached copy, an alias to another role,
   a misplaced projection and extra experts. Keep the check limited to
   expert fields since this hybrid uses attention.
4. **T470** Replay both T466 field batches offline on both installations.
   Compare every prior group, reject decremented results, exercise edits
   and omissions on real evidence, and repeat the complete warning and
   static gates. Report coverage separately from raw matches and strict
   public passes. No new export, schema, checkpoint or downstream change
   is necessary for these supplemental comparisons.

Use the existing field comparator and mutation scorecards. For all
three checks, require framework evidence for every inventory role.
An absent role leaves the result unknown, a competing source remains
a conflict and an invented value fails. The reference itself must
reject wrong shapes, incomplete depth or broken weight ownership.

### T467 results

Both T466 installations passed 24 focused checks, Ruff and focused
Pyright. The first fourteen new tests failed before implementation.
A fifteenth reproduced a real exception to the proposed width formula.
In the [pinned Falcon-Mamba-7B configuration](https://huggingface.co/tiiuae/falcon-mamba-7b/blob/080ad94b3619e2c2d0afa59bafdc6113465b7006/config.json)
`expand=16` coexists with a width of 8,192. Both official constructors
produced an input projection of [16,384, 4,096]. Omitting the explicit
width gave [131,072, 4,096]. The comparison checks the effective width
against all projection shapes. No declaration was rewritten.

For hidden width H, inner width W, state S, rank R and kernel K, each
mixer owns W × (3H + 3S + 2R + K + 2) elements before optional biases.
Add W for convolution bias and 2W + H for projection biases when present.
The two fixed vectors are D and the time-step bias. The 64 Falcon mixers
own 6,739,722,240 parameters. Their 526,336 non-persistent normalization
elements are separate. The six full stacks cover 296 layers.

Each installation added 54 independently inapplicable positions in 27
groups across the two T466 batches. Every value injection failed and each
removal of the positive state inventory left the result unknown. Deleting
only these groups restored both T466 scorecards. The six context limits
are still unknown.

### T468 results

All eleven new RWKV checks failed first. Both installations then passed
43 focused tests, Ruff and focused Pyright. For width H, time width A and
channel width F, each block contributes 4HA + 2A + 3H to time mixing and
2HF + H² + 2H to channel mixing. The extra layer-zero and final norms
contribute another 4H beyond the 4H per block. The 12-block RWKV-4-169M
report has 28,357,632 time, 63,719,424 channel and 39,936 norm parameters.
These three roles and the three zero expert roles are checked alongside
the total number of parameters in the independent backbone.

The new tests cover A = H and A ≠ H, swapped shift direction and
a shared same-shape receptance projection. All nine newly supported
fields rejected substitutions and became unknown without positive
recurrent evidence. The declared 1,024-token forward limit and all
other T467 results were unchanged on both installations.

### T469 results

All ten new Zamba cases failed before the change. The field check
and graph check now use the same test for exact parameter identities.
For Zamba-7B-v1 the full backbone has 76 state blocks, including 13
hybrid positions. Each uses the same nine transformer parameters
and a distinct bridge. The dense count is 3 × 3,712 × 14,848 =
165,347,328. Multiplying by 13 would overcount this shared stack.

Both installations passed 27 focused tests, Ruff and focused Pyright.
The tests rejected detached copies, tied roles, a shared bridge, extra
projections, wrong indices and omissions within each of the nine alias
groups. Removing the full alias observation gave unknown. An unrelated
token-table alias was allowed. Five more expert fields passed the
inactive, substitution and omission checks. Both scorecards matched
T468 after excluding these five groups.

### T470 omission control

At `ed197e6`, remove `/components/0/architecture` and its evidence
pointers from the T466 Qwen3-8B and Mamba-130m reports. This is the
same omission accepted by [the batch conformance case](../tests/evidence_conformance.py).
Both supplemental comparisons raised `KeyError`. The T470 omission
check must also cover a missing architecture object. Keep applicable
architecture comparisons unknown and preserve the separate layer
schedule. Individual omitted expert keys within a present architecture
still require the inventory checks above.

### T470 results

The [two T466 environments](#t466-results) used the same pinned snapshots
and offline caches on 2026-12-26. Repeat the [field commands](#t466-results)
after the [offline replay](#t455-results). Each installation had the
following outcomes for the same 98 components and 17 fields.

| Field outcomes | T466 | T470 |
| --- | ---: | ---: |
| Matching declarations | 1,063 | 1,063 |
| Additional framework matches | 131 | 131 |
| Independently inactive | 324 | 392 |
| Zero inventories without full structural evidence | 69 | 29 |
| Missing declarations without supplemental evidence | 73 | 45 |
| Schedules without a supported selector | 6 | 6 |
| Total | 1,666 | 1,666 |

The 68 additions comprise 40 expert fields and 28 head or RoPE fields.
This leaves 80 unscored positions. Coverage including inapplicable
positions rose from 1,518/1,666 (91.12%) to 1,586/1,666 (95.20%).
The number of matches remains 1,194. The six Mamba context limits
and RWKV's activation remain open. The 29 zero inventories include
25 positions across five text encoders, one in GraniteMoEHybrid and
three in Nemotron-H.

Removing the 41 new family/field groups across both batches reproduced
both T466 scorecards exactly. On the fresh reports, each of the 68
injected values mismatched and removing its positive inventory made
the result unknown. Decrementing any of 123 new counters failed the
gate. Additional checks on the eight full meta references and reports
gave the following results on each installation.

- Change each state owner index to the next index modulo depth.
  All 384 changes failed at the original layer.
- Increment each required role count, then remove it, then mark its
  evidence as conflicting, restoring the original between trials.
  All 46 triples returned mismatch, unknown and conflict respectively.
- Remove each Zamba alias in turn. All 117 changes failed.
- Omit the architecture and its evidence. All 68 new positions became
  unknown while independent schedules stayed unchanged. The Rust
  validator accepted these eight reports and Qwen3-8B with and without
  the block, and rejected all nine with dangling evidence pointers.

The reference replay reproduced all 32 reports. Public batches exited
1 with 15/19 and 54/56 strict passes. The same [six releases](#t459-results)
failed both modes, with the same difference in rejection stage for
Unlimited-SVG and DeepSeek-OCR. Llama-3.1-8B-Instruct remains a separate
access exclusion. The 69 passing reports and [179-path operator census](#t460-results)
matched T466 byte for byte. Both runs rejected all 468 cache changes
and retained all 332 conditional arithmetic gaps. No weight values or
remote code were used. The public protocol and downstream consumer
were unchanged.

The full `python tests/check_warnings.py -q -rs` run started at
`ed197e6` and passed 1,663 tests in each environment. The 19 reviewed
warnings reproduced T466 after sorting tensor attribute names. Both
new omission cases first raised `KeyError`. After the fix, the same
warning gate on `tests/test_verify.py tests/test_generative_cohort.py`
passed all 532 tests including these two, with no warnings. Replaying
the final scorecards on fresh reports gave identical JSON to the
pre-fix T470 run. Ruff check and format passed. Both Pyright runs
reported zero diagnostics across 62 files.

## P220–P235 Generative graph and field verification

At `1c30b49`, both T470 installations accepted two altered native
xLSTM graphs in each mode after JSON round-trip. At the first
`log_sigmoid`, replace the activation by a constant named `@<producer id>`
and clear both source fields. Alternatively change its output and all
consumers to shape [99, 99]. An unrelated name and a negated operator
were rejected. This affects the local control. T470's 69 public passes
exclude that release. In each T470 capture, `check_paths` also returned
`unsupported` on six Mamba prefill graphs and matched five decode graphs.

1. T471–T473. Check operand identity in the existing native comparison
   and validate intermediate metadata from the computation itself.
   Exercise valid graphs, conflicting roles, absent or incorrect ports,
   and coordinated producer/consumer edits. Probe the shared path walker
   before applying any general rule. Compare results on the saved
   179 paths. Keep opaque and missing observations distinct from failure.
2. T474–T475. Start with the explicit Mamba and Falcon-Mamba graph.
   Check the causal convolution, per-token decay, input and output
   factors, ordered state updates and readout. Compare split execution
   to an uninterrupted sequence on small CPU models. Test lengths
   around the convolution width and corrupt a single position or cache
   owner. Don't infer a returned cache from a logits-only export.
3. T476–T479. Audit the six missing FFN widths, eight activations,
   seven normalization settings, 17 rotary bases, six schedules and
   29 zero inventories by family. Prefer generative stacks. Require
   positive structural evidence for inactive fields and an independent
   source for effective defaults. Preserve seven unknown context limits
   absent new evidence. Count edits, omissions and conflicts separately.
4. T480–T482. Use the [original six releases](#t459-results). Compare
   named behavior with the author implementation and an independent
   pinned source. Include boundary crossings, reordered inputs and a
   missing premise. Distinguish static review, numerical controls and
   direct exports. Only unchanged original releases passing both modes
   qualify for the strict cohort.
5. T483–T484. Extend the existing joint VL and Omni controls to varied
   grid and audio lengths. Check token ordering, alignment and the
   parent interface into the next component. Reject incompatible but
   equal-size inputs. Identify the last observed generation stage.
6. T485–T486. Reconcile the 332 conditional sites and seven unresolved
   archive comparisons against T460 and T457. Keep conditional work
   outside exact totals. Repeat the T470 gates with both installations,
   retaining the 1,666-position denominator, 1,194 matches and 69/75
   public baseline. Reaching 97% coverage would require 31 more
   substantiated positions. This is a target, never an acceptance rule.

Use local pinned inputs and meta models without downloading weights
or executing remote code. Check each task on the locked and source
installations. Keep portable schemas and downstream behavior stable,
running protocol compatibility checks if an exported value changes.

### T471 results

The two new cases first accepted the constant substitution after
removing the matching graph edge. Both T470 installations now reject
that edit, an altered result role, missing counter binding, a counter
with an activation source, a mismatched constant dtype and an extra
constant in both modes. The native equations use separate activation
and constant keys. Only the pinned single-element INT64 sequence
counter can supply the lifted constant. Both builds passed all 42
xLSTM tests, Ruff and focused Pyright. No primary kernel was changed.

### T472 results

The two new tests first accepted the coordinated log-sigmoid edit.
Local equations now replay their own ATen calls on meta operands, using
previously checked geometry and dtypes. No report-provided function name
or argument selects the implementation. Only the resulting shape and
dtype are cached. This also checks the last in-place counter increment,
which has no consumer.

In each T470 environment, visit every operator on a fresh native trace.
Set the output, corresponding edges and consumer inputs to [99, 99],
restore them, then repeat with FP16. All 499 prefill and 130 decode
operators rejected each edit (1,258 failures per installation). Both
originals still passed. Both builds passed 44 xLSTM tests, Ruff and
focused Pyright. This verifies metadata for the two native paths and
does not certify the requested Triton kernels or numerical values.

### T473 results

At `68b8106`, call `check_paths` without supplemental arguments on the
179 T470 graphs. For each match below, independently set the first
input role to constant, output index to 999, shape to [99, 99], dtype
to INT8 and weight ID to an unrelated ID. Restore the input each time.
Each of the five edits still matched all 102 first SDPA queries, 43
first SwiGLU SiLU inputs and five first Mamba decode Softplus inputs
in each environment. A Qwen3 query parameter relabelled constant also
passed the new test before the fix.

The walker now follows unique activation edges with consistent ports,
roles, shapes and dtypes and checks projection bindings against the
inventory. The synthetic image injection fixture now supplies outputs
and edges like the real exports. An intermediate implementation lost
the grouped state mismatch on contradictory view shapes. An explicit
check for broken local inputs preserves this diagnosis.

Both installations rejected all 750 edits as mismatches and reproduced
all 179 original path results. Each passed 48 semantic tests and 199
OpenELM, DeepSeek-OCR and xLSTM tests, Ruff and focused Pyright. These
are checks of selected dependencies. Shape agreement across a general
edge does not independently establish the producer equation.

### T474 results

All four new module/folded and ATen/unfolded prefill tests were
unsupported before the change. An additional split-width edit initially
passed. The check now follows the live selective scan through each
ordered update and read, including the two masks, depthwise causal
convolution, split ports, skip, gate and output. The FP32 state carries
across positions. A BF16 read cast cannot replace that state. The locked
Falcon-Mamba RMS normalization uses `type_as`, whereas the source
checkout casts directly to the input dtype. Both require distinct
origins for time, B and C.

In both environments, replay T473's 179 graphs without extra arguments.
Only the five Mamba and one Falcon-Mamba prefill results changed, all
from unsupported to match. On each eight-token path change every
`select.int` index in turn to the next index modulo eight. All 192
edits mismatched. Replace each mixer stack, matrix product, exponential,
addition, product, Softplus, SiLU, convolution and reciprocal square
root individually with negation. There were 249 mismatches and six
unsupported scans after removing the stack. The remaining five
exponentials lie outside the logits ancestry, one on each Mamba graph.
They make no contribution to the verified path. The five existing
decode matches were unchanged.

Both builds passed all 52 semantic tests, Ruff and focused Pyright.
The checks apply to the explicit sequential scan and visible
representatives. These prefill graphs expose logits only.

### T475 results

The four folded and unfolded Mamba and Falcon-Mamba tests initially
returned no geometry result. Both modes now require the original
causal layer inventory and every mixer owner. The public batch checks
the prefill path in addition to the existing single decode step.
Both the graph boundary and the corresponding node must describe the
same cache tensor. Reject a wrong final mixer owner, a transposed
history or state, and a renamed node on a JSON round-trip.

On two-layer FP32 CPU models with batch two and a four-token convolution,
prefill lengths 1, 3, 4 and 5, then take three single-token steps.
At all 24 transitions the wrapper logits and all four updated tensors
matched native incremental execution and a fresh uninterrupted forward.
The input tensors stayed unchanged and the four outputs owned separate
storage. Replacing any one history with the other layer's history of
the same kind changed its corresponding output in all 96 trials.

Both T470 installations passed 542 verifier and cohort tests, Ruff and
focused Pyright. Replay the five Mamba expansion pins through
`tests/generative_cohort.py` with the T470 caches. All five reports
matched T470 byte for byte, covering 272 layers. Falcon-Mamba's fixed
cache per sequence is 64 × 8,192 × (4 × 2 + 16 × 4) = 37,748,736
bytes. No real weight values were used. The public prefill and decode
samples have different history lengths. Only the small CPU controls
measure continuity with an identical prefix.

### T476 design

At `df1062c` both builds returned null for all five dense widths in
the T470 reports. The full backbones have the following down-projection
input widths in every layer. Read the actual official module names
from `_DENSE_PROJECTIONS` and compare both projections independently.

| Pin | Layers | Width | Constructor input |
| --- | ---: | ---: | --- |
| BLOOM-560m | 24 | 4,096 | four times the effective hidden width |
| GPT-Neo-125M | 12 | 3,072 | intermediate_size or four times hidden |
| GPT-J-6B | 28 | 16,384 | n_inner or four times hidden |
| Falcon-7B | 32 | 18,176 | ffn_hidden_size |
| Falcon-40B | 60 | 32,768 | ffn_hidden_size |

Scope configuration inputs to their consuming class. Preserve the
difference between explicit values, defaults and derived widths.
Score absent declarations only through the independent module check.
Require both projection shapes throughout the stack. Challenge these
rules with unused aliases, custom widths, a changed last projection
and a report with no observed width. Check new and old v1 reports in
Rust and Python.

The sixth case is Qwen4-35B-A3B. Its text stack has 40 sparse blocks
and no separate dense FFN. Keep the field null. Require independent
routed, shared and router inventories and exact per-layer ownership
before marking the dense width inapplicable. Check missing inventory,
wrong counts, conflicts and a spurious width. Replay both scorecards
and account for every change from T470.

### T476 results

Both [T470 environments](#t470-results) verified all five widths on
156 original layers. Before the change, a 32-channel test model could
inherit 77 or 99 from an unused key despite a 128-channel projection.
The new controls also check a 48-channel override, zero, a missing
measurement and a changed final layer. Each Qwen4 text block owns
seven separate tensors. Across 40 blocks the totals are 20,971,520
router parameters, 32,212,254,720 routed and 125,911,040 shared,
including the shared gates. Altering, removing and marking any required
count as conflicting produced mismatch, unknown and conflict respectively.

Repeat the [T466 field replay](#t466-results). The 98 components still
supply 1,666 positions. The raw 1,063 matches stayed fixed. Additional
framework matches rose from 131 to 136 and inactive cases from 392 to
393. This covers 1,592 positions (95.56%) and leaves 74 unscored. The
six additions each rejected a wrong value and became unknown without
supporting evidence. Decrementing any of the 18 new counters failed
the gate. Removing the six groups and reverting the three derived and
two framework default sources reproduced both T470 scorecards exactly.

Both installations replayed 32 references and 69 public passes. The
strict batches returned 1 with 15/19 and 54/56 passes. The [same six
releases](#t459-results) failed prefill and decode. Llama-3.1-8B-Instruct
remains a separate access exclusion. All 2,770 layer labels and 468
cache rejections were preserved. Relative to T475 only four reference
reports and Falcon-40B changed, solely at the width and its evidence
pointer. Rust accepted all five old and new pairs. The Python comparator
returned unknown on the old versions and match on the new ones.
The standalone decode example gave identical output on both Falcon-40B
reports. The public schema and downstream consumer are unchanged.

The full warning gate at `df1062c` passed 1,686 tests per installation,
with the same 19 reviewed warnings as T470 after sorting attribute
names. At T476, run `pytest -q` on the verify, semantics, generative
cohort, meta loader and upstream test files. Each run passed 740
tests and exposed one outdated Falcon field set. Adding the expected
128-channel width to that fixture also exercises its change and
omission controls. Repeating `python tests/check_warnings.py -q
tests/test_verify.py tests/test_generative_cohort.py` passed all 547
cases without warnings on both builds. Ruff check and format passed,
and both full Pyright runs returned zero diagnostics.

### T477 design

At `49fdfdf`, replay the T476 scorecards and filter unscored `activation`
and `norm_eps` entries. Both installations have 15 null observations.
Set `hidden_act="tanh"` and `norm_eps=0.03125` on copies of these inputs.
The loader attributes all 15 to unused settings. The original modules
instead implement the following behavior.

| Field | Affected components | Independent check |
| --- | ---: | --- |
| Falcon activation | 2 | FFN activation selected by `activation` |
| BLOOM activation | 1 | BLOOM's tanh GELU approximation |
| RWKV activation | 1 | squared ReLU before the receptance gate |
| LFM2 and LFM2 MoE activation | 4 | SiLU on the gate, including routed experts |
| BART and OPT epsilon | 5 | all named LayerNorm sites, including cross-attention |
| DistilBERT epsilon | 1 | embedding and both block LayerNorms |
| OLMo epsilon | 1 | low-variance control through each parameterless norm |

Keep raw declarations separate from derived values. Exercise Falcon
defaults and explicit overrides. Use tiny deterministic substitutions
for functional FFNs on the full meta reference without reading model
weights. Check the last layer, missing roles, altered functions, evidence
conflicts, missing observations and older reports. Preserve the T476
denominator and require each new family and field in its original batch.
Replay strict public candidates, both scorecards, report validation and
the warning gate on both installations.

### T477 results

In each [T476 environment](#t476-results), all 12 new cases first
failed on unused activation or epsilon settings. A second control
kept the right activation registered but bypassed it in the caller.
This escaped the initial check on BLOOM, both Falcon variants and
the LFM2 MoE expert bank. The final comparator runs the corresponding
forward with four synthetic channels. Neutral RWKV time mixing and
a zero receptance logit yield half the squared ReLU. LFM2 uses
opposite signs for the gate and multiplier. A single selected expert
per routed block checks the packed gate path. The comparison does
not establish routing or numerical behavior on checkpoint weights.

Replay the [T466 field commands](#t466-results) on fresh reports.
Replace each FFN forward in turn with an identity, or half a ReLU
for RWKV. For a routed LFM2 block replace the expert bank's forward.
All 214 changes failed on the affected layer. Change each standard
LayerNorm epsilon to 1e-6 or substitute the corresponding functional
call in OLMo. All 200 changes failed. Restoring each reference
reproduced its match with all original parameter objects intact.

| New observations | Components | Result |
| --- | ---: | --- |
| Falcon | 2 | `gelu` from the framework default |
| BLOOM | 1 | `bloom_gelu` |
| RWKV | 1 | `relu2` |
| LFM2 and LFM2 MoE | 4 | `silu` |
| BART, OPT and OLMo | 6 | 1e-5 |
| DistilBERT | 1 | 1e-12 |

Each change, omission and conflict returned mismatch, unknown and
conflict respectively on all 15 positions. Decrementing any of the 30
new counters failed the gate. Removing the ten new family/field groups
and reverting the 13 derived and two default sources recovered both
T476 scorecards exactly. Of 1,666 positions, 1,063 matched declarations,
151 matched the independent framework and 393 were inapplicable.
This covers 1,607 (96.46%) and leaves 59 unscored.

Each installation reproduced 32 reference and 69 passing public
reports. Both strict batches exited 1 with 15/19 and 54/56 passes.
The [six unresolved releases](#t459-results) and separate gated
exclusion are unchanged. All 2,770 layer observations and 468 cache
rejections were retained. Only the 15 fields and corresponding source
pointers changed across 14 reports. Rust accepted all 14 pairs. Python
kept older observations unknown and the standalone reader gave identical
results for all seven affected decode pairs.

Pair all 179 graphs by config digest, component and mode. All path
results were unchanged. Graphs matched after accounting for the new
fields and sources in 22 traces, shifted source line numbers on 192
nodes and a temporary fixture directory in one graph.

Both full `python tests/check_warnings.py -q -rs` runs passed 1,703
tests. The 19 reviewed warnings matched T475 after ordering tensor
attribute names. These runs began before the last caller bypass control.
The final warning gate on `tests/test_verify.py` and
`tests/test_generative_cohort.py` passed all 559 cases without warnings
on each installation, including the four bypass cases. Ruff check,
format and both full Pyright runs passed.

### T478 design

At `e1aca35`, 17 rotary bases and six layer schedules remain unscored.
In both T477 installations, inject `rope_theta=88888` into copies of
the 16 reference components with unscored bases. The loader exports
that value and labels it declared in all 16. GPT-J actually builds a
fixed sinusoidal table. A four-position CPU instance with the original
64 rotary channels matches the base-10,000 formula at positions 0, 1
and 3 within 6e-8. Twelve other components use absolute embeddings,
two T5 towers share relative biases within each stack and BLOOM uses
ALiBi. Keep Nemotron-H open pending the separate hybrid inventory.

Reject unused rotary aliases on these implementations as evidence.
Validate the GPT-J table dimensions, per-layer selectors and numerical
frequencies. For inactive bases require the original position mechanism,
layer owners and a matching framework inventory. Check padded ALiBi
slopes, table offsets, T5 bias ownership and GPT-Neo local attention.
Use the original encoder and BLOOM blocks to check the remaining
schedules. Challenge each field with edits and omissions, including
missing inventory for null observations. Preserve strict public results
and verify the changed report with both readers in both installations.

### T478 rotary branch control

The T478 replay produced the opposite order of OLMo 3 frequency
branches on both installations. The [earlier order controls](#t370-results)
record a per-consumer check outside the strict comparator. Exercise
the same fault in `attention_geometry` on a two-layer reference.
Require the correct frequency buffer and sine and cosine scales for
each query and key based on the original attention owners. Preserve both
valid branch orders and reject a wrong coefficient, switched frequency
or a conflicting selector without relying on node order.

### T478 results

Both T477 installations failed all 14 initial controls on the unused
rotary key. On GPT-J, reversing the returned sine and cosine initially
escaped the check that reconstructed the frequency table. The comparator
now uses the original rotary module with a four-row synthetic buffer.
A single frequency pair cannot establish the base. For non-rotary
families the comparator requires the selected stack's embedding count
and, for T5, its complete attention count including one relative bias
table. This leaves an older GPT-J null unknown.

Run the [T466 field commands](#t466-results). Seven additional matches
cover GPT-J's base and the six BLOOM and encoder schedules. Fifteen
rotary bases are independently inactive. The 1,666 positions comprise
1,063 declaration matches, 158 supplemental matches, 408 inactive and
37 unscored positions. Coverage reached 1,629/1,666 (97.78%). The
remaining positions are 29 expert fields, seven context limits and the
Nemotron-H rotary base. No unobserved context length was inferred.

On both builds all 22 changed observations mismatched and all 22
omissions became unknown. Change the last label for each schedule or
the scalar for each applicable field. Remove the embedding count for
inactive bases. Reverting the 18 groups and GPT-J's source recovered
the T477 scorecards. Each of 54 counter decrements failed the gate.
On the 16 original components, change each layer's attention owner,
causal flag, rotary width or T5 bias selector in turn. All 286 changes
failed. The six schedules localized all 114 label edits. Removing,
incrementing or marking each of 17 inventory counts as conflicting
returned unknown, mismatch and conflict respectively.

For CPU controls, use two layers, three heads, width 24, tokens
[0, 4, 4, 4] and mask [0, 1, 1, 1] in eager evaluation. Padded BLOOM
slopes were 1/16, 1/256 and 1/4 on both blocks. The locked build
passed ALiBi separately and the source build included it in the mask.
Both GPT-J blocks used the expected eight-channel frequencies. Zeroing
the position lookup changed outputs in GPT-2, GPT-Neo, OPT and both
BART towers. Each T5 tower looked up the bias once and supplied it to
the next block.

Replay the [OLMo 3 order controls](#t370-results) with hash seeds 1
and 2. The original geometry check accepted a changed coefficient.
The new check follows both live query and key products to the
matching frequency source and scaling factor for the owners of each
folded representative. Both orders passed prefill and decode with
identical reports. Each installation rejected 16 individual scale
edits, four frequency buffer swaps and 128 layer selector changes.

All 179 path results matched T477. The graph comparison accounted
for both OLMo 3 orders, 192 shifted source locations, one temporary
fixture directory and GPT-J's new base and source. Only GPT-J changed
among 32 reference reports. Both old and new versions passed Rust
validation. Both public batches exited 1 with 15/19 and 54/56 passes.
All 69 passing reports were byte-identical and the same [six releases](#t459-results)
failed both modes. Llama-3.1-8B-Instruct remains a separate exclusion.
The final OLMo 3 addition was replayed on that pin in both orders.

Both warning gates on verify, generative cohort, schema and meta loader
passed 599 tests with one reviewed warning. After the OLMo 3 change,
both gates on verify, generative cohort and semantics passed 625 tests
without warnings. Ruff check and format and both full Pyright runs
passed. The last full-suite run was at T477.

### T479 design

At `8018913` the last Granite Hybrid block's `has_experts` switch
can be inverted on both 40-layer pins without losing the shared
expert match. Changing Nano's last block to MoE yields no framework
comparison. Both installations also put a 4 × 64 Nemotron-H gate
and two 64 ↔ 16 latent maps into attention and accept an unused
`rope_theta=88888` on Nano. A gate changes the router inventory by
256 and the latent maps contribute 2,048 always-active FFN elements.

1. Count the gate and the two optional dense projections by their
   Nemotron-H owner. Keep only the expert banks in the top-k discount.
   Exercise folding, bias, latent width and a neighboring mixer.
2. Compare every original block, its selector, projection axes, optional
   biases and unique ownership. Require exact dense, routed, shared and
   router counts with framework evidence. Test Granite Micro and Tiny,
   Nano and a synthetic mix of Mamba, attention, MLP and MoE. Missing
   active dimensions stay unknown. No new portable fields are required.
3. Check Nano's non-rotary attention separately against the full set of
   Q/K/V and output projections and the attention and state total.
   Preserve unknowns without a supporting owner. Verify the behavior on
   a small CPU attention block and reject contradictory evidence.
4. Run the T466 field commands in both T470 installations. Protect the
   four inactive expert positions and the Nano base with changed and
   omitted inputs. Test inventory conflicts, unchanged aggregate counts
   with displaced fields and source compatibility. Keep the real cohort
   separate from synthetic routed Nemotron-H tests.

#### T479 Granite position control

The T478 Micro and Tiny inputs both explicitly select `nope`, yet
the two old reports count a dormant `rope_theta=10000` as matching.
On both original stacks the effective rotary object is absent. Verify
the selector and actual sequence owners with the same inventory used
for Nano. Add an enabled Granite rotary control. These two positions
should move from raw matches to verified inapplicable, retaining both
observations in the denominator. Require two separate missing-evidence
and injected-value rejections before accepting the changed baseline.
Compare both versions of the two reports and recheck both modes.

#### T479 routed export control

On both builds the folded five-layer `M-*EE` control exposes the
corrected counts, but its native export omits all three projection
fields. The fused gate/up assumption does not hold here. Use the
existing v1 projection fields for the two ungated banks and the one
observed shared MLP. Check original layer ownership, the optional
two latent maps, biases, router, dense and expert totals with checked
arithmetic. Count the correction buffer outside parameters. Withhold
dimensions when any projection or required bucket is missing or wrong.
Exercise both the direct and latent paths, validate old and new outputs,
and require Python to corroborate all five expert fields.

### T479 results

Using both T470 installations, run the [T466 field checks](#t466-results)
on the new offline captures. All counts below are per installation.
The three public controls are Granite 4.0 H Micro and Tiny (40 layers
each) and NVIDIA Nemotron Nano 9B v2 (56 layers). No remote code or
checkpoint weights were loaded.

| Public control | Dense FFN | Router | Routed | Shared |
| --- | ---: | ---: | ---: | ---: |
| Micro | 0 | 0 | 0 | 2,013,265,920 |
| Tiny | 0 | 3,932,160 | 6,039,797,760 | 188,743,680 |
| Nano | 3,512,320,000 | 0 | 0 | 0 |

Micro's fused shared MLP remains active when its router is off.
Tiny has 64 experts, selects six and uses widths 512 and 1,024 for
the routed and shared branches. Nano has 25 dense MLPs, 27 Mamba
blocks and four attention blocks. Its unused expert defaults do not
create a bank. A three-token CPU attention check with nonconsecutive
positions reproduced Nano's unrotated attention on the small control.

Change each selector, owner, switch and top-k independently, restoring
the original module after each trial. Transpose each indicated matrix
without changing its element count. All 568 changes failed at the
edited layer.

| Edit | Cases |
| --- | ---: |
| Block type | 136 |
| Attention or Mamba owner index | 111 |
| Granite expert switch | 80 |
| Granite shared input axes | 80 |
| Nano block index | 56 |
| Tiny top-k and routed down axes | 40 each |
| Nano dense input axes | 25 |

For each pin, remove, increment, mark conflicting or replace the
framework source with a configuration source for each of the four FFN
roles and the sequence total. All 15 edits per category produced
unknown, mismatch, conflict and unknown respectively. Expert and position
comparisons stayed independent. The two Granite NoPE bases moved from
raw matches to verified inapplicable. Micro's routed width, Nano's three
expert fields and Nano's rotary base are newly covered. All 18 decrements
of the six new groups' pass, mutation and omission counters were rejected.
The tests also mix active and inactive observations for one family and
field without allowing one to replace the other.

| Outcome across 98 components | T478 | T479 |
| --- | ---: | ---: |
| Declaration matches | 1,063 | 1,061 |
| Supplemental matches | 158 | 158 |
| Verified inapplicable | 408 | 415 |
| Unscored | 37 | 32 |
| Covered out of 1,666 | 1,629 | 1,634 |

Coverage reached 98.08%. The remaining 32 positions comprise 25 expert
fields in five text encoders and seven context limits. The two field
scorecards were identical across installations. All 32 reference reports
and 67 public passes were byte-identical to T478. Only the Granite bases
and their evidence changed. Both versions passed native validation and
the standalone decode reader returned identical results. The full
framework comparator rejected the stale values. Both public batches
exited 1 as expected, with 15/19 and 54/56 passes, 468 rejected cache edits
and the same [six unresolved releases](#t459-results). Llama access remains
a separate exclusion. Re-exporting all 69 passing graph pairs with the
updated Rust binary reproduced their new reports byte for byte.

#### Routed Nemotron-H synthetic controls

Use the [native evidence test](../rust/tests/evidence.rs) configuration
`M-*EE` with two groups, top one group, four experts, top two experts
and widths 64, 48, 32 and 24 for hidden, dense, routed and shared.
Cross fold on/off, MLP bias on/off and latent width absent/16. Export
prefill length 8 and decode with cache length 13 together for each case.
Check the original causal model's parameter identities, buffer inventory,
active counts, both graphs and the independent framework fields. All
eight pairs passed. The two biased folded reports previously lacked
the three projection fields. Older reports still validate and return
unknown for those fields. The updated exports report all five expert
fields and eight correction buffer elements.

| Latent width | MLP bias | Unique parameters, folded and full |
| --- | --- | ---: |
| Absent | Off | 241,816 |
| Absent | On | 242,104 |
| 16 | Off | 221,336 |
| 16 | On | 221,784 |

For a separate FP32 CPU test, take a single `E` block in eager mode.
For each bias and latent setting, initialize the model with seed 479,
fill parameters uniformly in [-0.1, 0.1] and use router corrections
[0.03, -0.01, 0.02, 0.01]. Draw a normal input of shape [2, 3, 64].
Select the group by its sum of corrected sigmoid scores and normalize
the two original scores in that group. Evaluate each selected expert
separately with squared ReLU, including any latent projections around
the bank. Add the shared MLP. Both groups won at least one token per
case. The maximum absolute error was below 3.73e-8. These controls
do not increase the public cohort.

On the unfolded latent, biased graph, transpose the last two axes of
each dense, latent, gate, shared and bank matrix in turn. Each of the
16 native exports withheld the dimensions. Hiding just the final
router correction buffer withheld its aggregate. A separate non-Nemotron
mixer with the same three projection names retained all 96 elements in
the original attention bucket.

Both Rust CLI builds passed 93 tests each. The standalone no-default
build passed 27 evidence tests and two reader tests. Both Clippy
configurations passed with warnings denied. Both final Python warning
gates on the verifier, generative cohort, meta loader and schema passed
608 cases with one reviewed warning. Ruff check and format, Rust format
and both Pyright runs passed.

The first full run exposed an old Granite router-only fixture without
the original environment or shared FFN inventory. Replacing the fixture
with a one-block reference kept the original negative controls. The
full reruns passed 1,726 tests with 19 reviewed warnings each. Their
grouped warning messages matched T477 after sorting tensor names.
The final 608-case runs above include the subsequent routed export,
ownership and mixed active/inactive scorecard checks in Python.

### T480 design

At T479, deleting either `engram_compressed_vocab_size` or
`engram_pad_id` leaves the backbone inventory unchanged. The replay
stops at a four-ID history. Swapping the first two DSpark stages
preserves the reported 14,225,362,530 extra parameters. At 16,385
rows, increasing production scores and decreasing reindex scores
select position 136 first with the actual mask and offset 128. A
single broadcast flag or a missing mask silently selects 128.

* Share the two prime layouts between inventory and a CPU address
  check. Compare all 48 columns with a scalar calculation from the
  [author](#t307-text-backbone-routing-and-engram) and the pinned
  [MLX-VLM implementation](#t360-results). Require compressed IDs and
  an explicit mapped pad. Exercise distinct batches, image barriers,
  the maximum ID and every split of a short sequence. Keep tokenizer
  normalization and table contents outside this check.
* Bind candidate use to the index layer. Cross 2,048 blocks of eight
  and compare the four consumers with independently packed MLX-LM
  block flags. Include partial blocks, reversed rankings, a missing
  mask and a malformed one. Keep a short ratio-two control without
  candidates and retain the existing pre-FP4 tests.
* Verify stage order as well as shared objects. Compare valid DSpark
  rows from projected CPU inputs with a physical 128-slot ring over
  multiple single-token updates. Check the pre-block order and the
  five-position draft versus six IDs including the seed using the
  vLLM and SGLang pins from [T360](#t360-results).

Use the current component APIs and both offline builds. Repeat the
five local exports through the native evidence reader. Keep the
original release separate from synthetic numerical and static port
checks. No parent, GPU kernel or serving runtime is inferred.

### T480 results

Rechecked the [T304 model](#t304-results), [T307 Engram](#t307-text-backbone-routing-and-engram)
and all 16 [port digests](../tests/fixtures/upstream/deepseek-v41-flash/ports.sha256).
Each rejected an appended byte. All were read as text. Both builds
initially failed 15 of 17 focused cases, including calls to the new
interfaces. The independent ring check exposed a numerical bug after
the first implementation.

* [MLX-VLM](https://github.com/Blaizzy/mlx-vlm/blob/3786ac2fe3112c4e424bcfde8126ab1b061a898f/mlx_vlm/models/deepseek_v41/engram.py#L96-L265)
  and the author derive odd multipliers from each layer ID and the
  compressed vocabulary. The CPU check uses the eight fixed values.
  Independent PCG64 draws, successive primes and scalar lookbacks
  matched all 768 synthetic addresses (two batches of eight positions,
  two layers, 24 columns). All seven splits agreed given up to three
  previous IDs. A changed mapped pad affected only incomplete histories.
  Missing raw pad and vocabulary declarations, reversed tables or layers
  and invalid IDs failed. The separate five-path export still stops
  before hashing.
* [MLX-LM block transport](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/deepseek_v41/model.py#L219-L265)
  matched the expanded masks at 16,383, 16,384, 16,385, 16,392 and
  16,393 rows. Two opposite rankings checked layer 20 and all four
  reindexers. Exchanging batch masks changed the selected rows after
  eviction. Missing, unexpected, broadcast and integer masks failed.
  The local guard returns −1 for excluded top-k ties on a deliberately
  empty mask. The pinned producer always keeps the newest visible block.
  Three full meta prefill/decode pairs at 16,383–16,385 also matched
  the packed-byte formula and mask dimensions.
* DSpark had reshaped the batch dimension using the singleton rotary
  phase axis. With two sequences, two positions and three heads this
  misplaced 384 of 768 rotated values. The corrected query and KV
  paths agree with complex rotation. Three stage-specific projections
  on synthetic eight-channel inputs matched a 128-slot ring for both
  sequences at prefixes 1, 127, 128, 129 and 255 plus four updates
  each. Reordering stages failed in inventory, eager execution and
  export. [vLLM's entry taps](#t360-results) and
  [SGLang's configured block size](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/speculative/dspark_components/dspark_config.py#L289-L312)
  agree with three ordered inputs and a five-position draft. SGLang's
  [verification width](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/srt/speculative/dspark_components/dspark_config.py#L99-L134)
  is six without a runtime override. This checks widths only.

With Transformers 5.26.0 and 5.28.0.dev0
(`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`), each on Python 3.12.9
and Torch 2.15.0, the offline V4.1 tests passed 128 cases and the
generative and checkpoint cohorts passed 206 tests per build. Ruff
and full Pyright passed. Reran the [component example](../examples/verify_deepseek_v41.py)
with both native readers. Relative to `f33e4ce`, each build produced
three byte-identical Model Evidence files and a byte-identical summary.
Only DSpark source line numbers changed among the five batch-one
graphs. AutoConfig still rejected the original `deepseek_v41` root.
No serving code, checkpoint values or CUDA kernels were run. Strict
coverage remains 69/75.

### T481 design

At T480 the built-in PhiMoE inventory still maps all 1,957 tensors
when the last attention layer expands each KV head twice instead of
four times. OpenELM decode accepts [99, 99] for the final Q split or
FFN gate if every matching edge and consumer changes too. The xLSTM
CPU comparison passes at 63–65 tokens with the actual backend chunk
size changed to 32, even though the native graph check rejects that
dispatch.

1. Check the full PhiMoE cache projection shapes, grouping, scaling
   and layer ownership. Exercise real built-in cache writes with
   multiple new positions before, across and after 4,096. Check
   generation's rebuild separately from direct forward and compare
   the [author and port branches](#t361-results) on the same queries.
2. Validate OpenELM packed projection axes, Q/K/V and gate/up outputs
   against layer-specific widths and the rotary buffer owner. Exercise
   every full and folded representative in both modes. Keep the Apple
   header, [MLX and GGML references](#t359-results) independent.
3. Use the existing native dispatch check before numerical comparison.
   Check the release head widths around both 64 and 128 against single
   steps. Extend the [small FP64 and NX-AI padding control](#t399-results)
   to both sides of the second boundary. Challenge a changed and a
   missing chunk binding.

Keep all three local controls distinct from the original class,
mapping and kernel failures. Run both offline builds and recheck the
pinned reference bytes.

### T481 results

All three author references ([Microsoft](#p97-phi-35-moe),
[Apple](#t320-results), [NX-AI](#t318-results)) and 32 files in the
three port manifests matched their digests and rejected an appended
byte. Both T480 installations first failed seven of 15 focused cases.

* PhiMoE rejected a wrong query group count separately at all 32
  positions, plus a changed last-layer head width, scaling, projection
  or absent bias. All 1,957 storage names survived restoration. The
  built-in attention layers each wrote distinct meta K/V tensors with
  eight 128-wide heads at 4,093, 4,095, 4,098 and 4,100. Direct
  attention appended 2, 3 and 2 positions. Generation prepared the
  whole 4,098-token prefix and discarded the cache on the middle call
  only, as in [Microsoft's branch](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/modeling_phimoe.py#L1609-L1634).
  SGLang and MLX-VLM table choices agreed on these particular calls.
  The [4,097 discrepancy](#t361-results) and [frequency mismatch](#t399-results)
  remain.
* OpenELM rejected 178 coordinated shape edits per build. Each kept
  element counts and edge agreement at one split output. The two modes
  covered 16 full Q/K/V and gate/up splits and three folded attention
  profiles. Eight missing or foreign rotary buffer references failed.
  The [layout comparison](#t359-results) retains all 130 Apple tensors.
* The xLSTM control now checks the configured chunk size and actual
  per-block partials before comparing the first block's native backend
  to single steps. A changed binding, missing binding and changed
  configuration each failed. At 63–65 and 127–129 tokens the largest
  absolute difference over output, C, n and m was 2.981e−7 or less
  with eight heads of widths 256/512. The separate small FP64
  comparison passed at 1e−6 with native dispatch and emulated NX-AI
  padding. The native example matched 483 tensors across six shards
  and measured 134,480,896 fixed bytes per sequence.

Both builds passed 586 tests across the three decoder files and
`tests/test_verify.py`. The final three-file rerun passed 173 per
build. Ruff, Pyright and both native evidence examples passed.
The Phi class, OpenELM mapping and original xLSTM kernel exclusions
remain. No external inference port or remote model code ran.

### T482 design

At T481 the tiled OCR prompt passed after changing the CLIP slice
start from one to zero or the raster reshape from [10, 20, −1] to
[20, 10, −1]. Equal totals hide retained CLS tokens and misplaced row
boundaries. The fusion walker also follows edge IDs without checking
their tensor ports. The specialized insertion assumes two text tokens
on each side, even when actual IDs are available.

* Check the 640-pixel crop threshold and the area tie between 2×1 and
  4×2 on the [OCR processor](#t362-results). Give the same inputs to
  [SVG's uncropped canvas](#t363-results). Compare explicit synthetic
  markers with row-major tile assembly and test reordered IDs.
* Use the existing graph paths to verify the CLIP slice, common SAM
  patches, channel concatenation, projector, row transforms and both
  comparisons on the same position range. Bind local row and column
  counts to the selected grid. Reject missing and mismatched ports.
* Keep the four-token text scaffold, separate the tiled SVG control
  from the published recipe and only check concrete ID values when
  available. Compare prefill and decode with the pinned inventories
  and native evidence in both builds. No original tokenizer or parent
  execution is claimed.

### T482 results

The [two author parents and two encoder files](#t316-results) and
all 13 [OCR](#t362-results) and [SVG](#t363-results) reference paths
matched their digests and rejected an extra byte. These were static
checks. Each build first failed four of six cases and then both
additional projector substitutions. The final 81 OCR/SVG tests,
Ruff, Pyright and the native [paired example](../examples/verify_deepseek_ocr.py)
passed in both T480 environments.

* The [MLX-VLM processor](https://github.com/Blaizzy/mlx-vlm/blob/3786ac2fe3112c4e424bcfde8126ab1b061a898f/mlx_vlm/models/deepseekocr/processing_deepseekocr.py#L25-L79)
  and [author](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/modeling_deepseekocr.py#L155-L204)
  break equal aspect-ratio scores using half the proposed tile area.
  OCR inputs 640×640, 641×640, 1,810×905 and 1,812×906 selected
  1×1, 2×2, 2×1 and 4×2 with 273, 693, 483 and 1,093 slots.
  SVG's published 2,048-square canvas used 1,057 slots in all four
  cases. Ordered synthetic patch, newline and separator markers agreed
  at every slot for global-only, 2×1, 1×2, 4×2 and 3×3 layouts.
* Each tiled parent rejected ten attribute changes, four wrong output
  ports and two projector substitutions, including using the 1,280-wide
  newline vector as bias. Eager prefill rejected both one-token shifts
  and a floating ID array. Graph-only checks verify mask and feature
  producers without claiming knowledge of actual token values.
* Six additional local graph pairs per build (1×2, 4×2 and 3×3 on
  both parents) matched 493, 1,093 and 1,203 image positions. All 24
  cache outputs carried the four surrounding text positions and grew
  by one on decode. Tiled SVG is a default-path control only. The
  published recipes retained 2,710 tensors and 3,336,106,240 unique
  elements each, with 61,440 KV bytes per token.

Original offline AutoConfig stopped at custom code on 5.26.0 and
the vision subconfig on 5.28.0.dev0. No remote code, checkpoint
payload, tokenizer or external serving backend ran. Both reports
retain `parent_verified=false`. The strict baseline is still 69/75.

### T483 design

On the T482 Qwen2.5-VL and Omni Thinker probes an 84×140 input
still produced 15 image tokens and delta −10 after swapping the two
spatial axes in the multimodal positions and reversing the vision
window order. Both parents accepted the changes. The probe currently
accepts any reorder of the projected features via tensor indexing.

* Compare the concrete patch coordinates and three-axis positions
  against an independent row-by-row grid. For the 3×5 merged grid
  expect windows of 48 and 12 patch tokens. Check each actual block's
  cumulative lengths, ordered patch and rotary gathers and inverse
  gather before text injection. Contrast 5×3 with the same token total.
* Permit explicit left padding in the synthetic one-image prompt.
  Mask those positions during prefill and continuation. Distinguish
  physical KV length from the next logical position. Preserve the
  unpadded default and reject incomplete merge groups, excess context,
  wrong padding, a changed schedule or a missing inverse permutation.
* Exercise both public parents on both installations with synthetic
  packed pixels. Report only the observed image and text path.
  Keep graph schemas and downstream adapters unchanged.

### T483 results

Both Transformers 5.26.0 and 5.28.0.dev0 passed all 435 cases in
`python -m pytest -q tests/test_verify.py`, Ruff and full Pyright.
The original probes missed all ten equal-size corruptions. The new
checks reject changed patch order, swapped spatial axes, reversed
window indices, altered cumulative lengths and an extra gather after
restoration on both parents. Dropping the decode mask also fails.

| Packed pixels | Left pad | Patches per local window | Image span | Next position | KV slots |
| --- | ---: | --- | --- | ---: | --- |
| 84 × 140 | 0 | 48, 12 | [1,16) | 8 | 18 → 19 |
| 140 × 84 | 3 | 48, 12 | [4,19) | 8 | 21 → 22 |
| 140 × 168 | 2 | 64, 32, 16, 8 | [3,33) | 9 | 35 → 36 |

Batch one, BF16 meta, pinned Qwen2.5-VL-72B and Qwen2.5-Omni-7B
Thinker. The probe checks the patch and both rotary gathers, all
32 attention boundaries, the inverse permutation, actual injection
and the decoder's position and mask inputs. Each physical slot adds
327,680 and 57,344 bytes respectively. Padded runs select eager text
attention because SDPA reads a scalar from the meta mask. Positions
are supplied explicitly after checking the official CPU grid and
unmasked coordinates. This covers one packed image and one forced
token, excluding preprocessing, automatic generation and model values.
No changes to exported evidence or strict status.

### T484 design

The T483 packed encoder rounds a 203-frame preprocessor declaration
down to 200 and expands a 199-frame input to 200. The official
`chunk_and_pad_features` keeps [200, 3] for 203. Its stride-two CNN
and pair pooling produce 51 rows, versus 50 in the static path.
A direct experiment with both pinned Transformers builds reached the
Thinker and Talker caches, four DiT calls and the BigVGAN output
convolution on meta. Copying that waveform to CPU requires actual data.

* Preserve each input length and pad only the last chunk per item.
  Reuse the official index helpers with real lengths. Check short and
  partial inputs, multiples, invalid declarations and batch two.
  Keep the existing graph for exact multiples.
* Add a separate Qwen2.5-Omni verifier for one synthetic utterance.
  Compare packed CPU frames and pool offsets with an independent
  reference, observe the projected tensor at its placeholders, and
  force a text and codec continuation through the official full-depth
  children. Check marker domains, bridge identity and both KV lengths.
* Use two forced code IDs for one real RK4 interval with synthetic
  conditioning. Keep the two solver times concrete, check the four
  DiT inputs and stop at the vocoder output convolution before the
  unsupported CPU copy. Test equal-size substitutions. Keep the
  explicit bridge, forced tokens and synthetic speaker separate from
  automatic generation, numerical audio and strict root evidence.

### T484 results

On both 5.26.0 and 5.28.0.dev0, the old exporter changed five of six
requested lengths in a two-item test with 40-frame chunks. The repaired
exporter preserves every input and pads items independently. On the
pinned Omni 7B config, nine additional two-item GraphIR exports passed
Rust `validate --strict-static --strict-export --strict-warnings` per
build, using the following temporary `nb_max_frames` declarations.

| Frames per item | 3 | 199 | 200 | 201 | 203 | 399 | 400 | 401 | 403 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Total rows × 3,584 | 2 | 100 | 100 | 100 | 102 | 200 | 200 | 200 | 202 |

[The speech probe](../src/llm_dag_tracer/qwen_omni.py) separately used
one masked utterance of 199, 200, 201 or 203 frames. It checked concrete
chunk padding and order, convolution gathers, all 32 attention
boundaries, both pooling indices and projection delivery to the
Thinker. At 203 frames the audio has 51 rows. The BF16 Thinker has
54 → 55 cache slots in each of 28 layers. The explicit 3,584 → 896
handoff gives the eager Talker 56 → 57 slots across 24 layers. The
heads produce 152,064 and 8,448 logits respectively. Each codec and
text ID is checked against its receiving vocabulary.

Two forced codes, a synthetic speaker vector and a 100-frame reference
mel drive one FP32 Token2Wav interval. The four measured DiT calls
used times 0, 1/3, 2/3 and 1. The solver grid stayed on CPU. The
vocoder received [1,80,4] and its output convolution gave [1,1,960].
The probe stops there before clamping and CPU transfer. This does not
verify the root generation loop, speaker data, sampling or waveforms.
No changes to strict status, protocols or public cohort inputs.

Both builds passed 787 cases across test_verify, test_audio,
test_config and test_semantics. All nine warnings came from existing
EnCodec, Mimi and MusicGen tests. A final `python -m pytest -q
tests/test_audio.py -k omni` passed 27 controls per build, including
the missing child, incorrect marker domains, reordered convolution
and pool indices, shifted mask, substituted bridge and reversed codes.
Ruff and both Pyright runs passed.

### T485 design

At T484, a three-element Softplus with a fabricated `flops=3` was
accepted into recorded work by both operator censuses. The archived
SmolLM dtype mismatch also bypassed the geometry recount. Changing
the active count by one or setting inventory bytes to zero still
returned success from `reconcile_layout` in isolation. The upstream
checkpoint status remained mismatch.

* Reject nonzero recorded work on conditional Softplus and floating
  compaction sites in the census before classification can hide the
  conditional row. Recheck both correct bounds and injected totals.
* In the direct dtype-only case verify the stored bytes and physical
  names including omitted aliases, then recount logical roles and both
  active totals from the header. Never infer matching dtypes or promote
  the inventory. Exercise a bad total, alias and non-dtype issue.
* Replay the 179 paths and all original storage pairs offline in both
  builds. Compare conditional work, exclusions and conflicts with T460
  and T457. Keep samples, components and public totals unchanged.

### T485 results

Each build failed seven controls before the audit changes and then
passed 374 cases in test_operator_work, test_generative_cohort,
test_checkpoint_cohort and test_sharded_headers. Ruff and Pyright
passed. Only the offline checks and their tests changed.

* Replayed the [operator census](../tests/operator_gaps.py) on the
  101 T479 reports (108 prefill and 71 decode paths). Against T460
  only the aggregate evidence digest changed. Set each conditional
  node's recorded FLOPs to one in isolation. All 332 edits failed at
  the changed node. Independent source shapes and repeats reproduced
  17,901,696 comparisons across 327 Softplus sites and 90,752 possible
  additions across five floating scatters. The conditional work stays
  separate from recorded FLOPs.
* Replayed [checkpoint reconciliation](../tests/checkpoint_cohort.py)
  on the same captures, header archives and graph pairs used by T457.
  Both JSON reports matched their T457 baselines, including aliases,
  converted experts and active totals. Of the 69 captures, 62 match,
  three have an index conflict, one has a dtype mismatch and three
  lack a paired archive. SmolLM's 273 logical tensor names resolve to
  272 stored FP32 tensors and 538,060,032 bytes. Altering either active
  total, the omitted alias, issue type or byte count now fails without
  assigning a verified unique inventory.
* Rechecked the seven saved [T457](#t457-results) metadata snapshots
  against the original revisions offline. RWKV and Nemotron Mini have
  no Safetensors files. Dots1 lacks all 67 named shards. The SmolLM
  digest and size agree. Index excess remains 680,487,932,640 bytes
  each for DeepSeek-V3 and R1 and 681,322,735,552 for V3.2. No fresh
  remote metadata, weight values or replacement releases were used.

### T486 acceptance plan

Qualify the T485 tree on both installations. Replay Python including
the new failure controls under the reviewed-warning gate. Rebuild and
test the Rust CLI and standalone consumer offline, check formatting,
Clippy, Ruff and Pyright. Re-export the 32 reference reports and both
public batches to fresh directories. Check the revisions, failure
stages, cache edits and report bytes against T479. Run the field
mutations against those new reports and repeat the T485 operator
census. Investigate changes before accepting them. Preserve the
denominators, gated exclusion and limits of the auxiliary probes.

### T486 results

Qualified `a1043f2` offline on CPython 3.12.9, Torch 2.15.0 and
Transformers 5.26.0 and 5.28.0.dev0 (local checkout
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`). Counts below are per
installation except for the standalone Rust run.

| Gate | Result |
| --- | --- |
| `python tests/check_warnings.py -q -rs` | 1,810 passed, 19 reviewed warnings |
| Rust CLI, locked offline build and tests | 93 passed |
| Rust evidence and reader without default features | 27 + 2 passed |
| Ruff check and format, Pyright, Rust format and Clippy | Passed, including Clippy with warnings denied in both configurations |
| Reference conformance | 32 reports and the conformance summary reproduced T479 |
| Public batches | 15/19 and 54/56, 468 rejected cache changes |
| Operator census | 108 prefill and 71 decode paths reproduced T485 |

The warning identities and messages matched T479 after sorting tensor
attribute names. Nine came from audio, six from calibration, three
from Diffusers and one from meta loading. No warnings were suppressed.

Fresh reports used the [two public batches](#t479-results) and
[mutation commands](#t466-results) with new capture directories.
The 32 reference and 69 passing public reports matched T479 byte for
byte, as did both field scorecards. Across 98 components and 1,666
field positions, 1,061 matched declarations, 158 matched supplemental
evidence and 415 were verified inapplicable. This leaves 32 unscored
positions (25 encoder expert fields and seven context limits).
Coverage of 1,634/1,666 includes the inapplicable cases.

The two public commands exited 1 on each installation. Original pins
and rejection stages matched T479. DeepSeek-V4.1-Flash and OpenELM-270M
stopped at mapping, xLSTM-7b at official config and Phi-3.5-MoE-instruct
at replay. DeepSeek-OCR and Unlimited-SVG stopped at mapping on the lock
and official config on the checkout. Llama-3.1-8B-Instruct remains a
separate access exclusion. The [component checks](#t480-results) and
[forced speech path](#t484-results) do not qualify an original parent.
No model payloads, remote code, external serving backends or downstream
adapters were used. The strict result remains 69/75.

## P236–P262 Generative operator and architecture verification

At `425c652`, each [T486](#t486-results) installation has 126
attention graphs from 63 passing causal releases. For each graph
load the matching full meta model from the verified local pin. In
each of the 166 SDPA calls change only `scale` to `-1.0`, round-trip
the graph through JSON and call `attention_geometry`. Restore after
each edit. The checker accepts 102 edits and rejects 64. Setting
`arg_4` to `0.5` instead passes all 166. On 38 Qwen2, Qwen3 and
Llama graphs `check_paths` accepts all 76 residual additions with
`alpha=0` and again with `alpha=-1`. Subtraction fails all 76.
These are checker controls on altered graphs. They do not establish
that any original model is incorrect.

1. **T487–T491**. Extend the existing attention check to compare
   explicit scale with each represented layer, including custom scales.
   Verify inference arguments and the live mask source for the
   supported causal exports. Preserve the indexed and hybrid paths.
   Require unit residual coefficients, correct normalization axes,
   epsilon and gated FFN order on the three dense families. Use the
   full official model as the independent reference where needed.
   Require the checks in both modes of the public batch. Replay the
   edits above, valid defaults, broken edges and missing evidence.
2. **T492–T497**. Eighteen T486 passes contain routed parameters.
   Nine require router policy and per-layer activity in the batch.
   Start with both Mixtral pins, OLMoE and Qwen3-Next where routing
   edges already match. Then check DeepSeek-V3.2, Granite, LFM2 and
   Dots1 against their actual projection and selection policies.
   Test a changed bank, score, index, normalization and shared branch.
   Recount per-token activity independently. Only count batch visits
   when actual selections are supplied.
3. **T498–T503**. Revisit the six [blocked parents](#t459-results)
   at the same revisions. Compare author behavior, available port
   sources and executable local controls at each unresolved boundary.
   Preserve missing support or conflicting behavior in the record.
   Keep independent component checks separate from strict original
   prefill and decode. No config overrides to qualify a parent.
4. **T504–T508**. Extend the pinned multimodal, diffusion and action
   probes one boundary at a time. Check order, ownership and shape
   through the receiving component with variable lengths, equal-size
   substitutions and missing inputs. Identify the last executed stage.
5. **T509–T513**. Require positive dense structure before excluding
   any of the 25 encoder expert fields. Preserve seven unknown limits
   unless a reliable source establishes the relevant context semantics.
   Reconcile the seven storage exceptions and conditional arithmetic
   using recorded evidence, keeping estimates separate. Repeat both
   offline suites, report replay, mutations, warning and compatibility
   checks against T486. Keep the original denominators and access
   exclusion visible.

Work from the pinned inputs without model payloads or remote code.
Run each architecture change on the lock and the local Transformers
checkout. Keep GraphIR, Model Evidence and downstream rules independent.
Use existing checks where possible and record the observed failure
and acceptance conditions before extending a family.

### T487 results

Both T486 builds failed 13 initial projection controls, then passed
all 169 tests in `tests/test_generative_cohort.py`, Ruff and focused
Pyright. Reran the 13 controls after narrowing the numeric type.
The explicit scale must be finite, positive and equal to each original
layer's effective value. The Granite control uses 0.125 at width eight.
Also tested a changed last owner and coordinated nonpositive or
nonfinite scales in the official module and graph.

Replayed each T486 pin with the full meta model and both saved modes
as described above. All 96 GQA, 20 MHA and ten MLA graphs passed
before and after individual edits. Each build rejected all 166 negative
and 166 omitted scales at the affected representative. This checks
captured calls and does not predict attention scores.

### T488 design

On both T486 graph sets the 166 calls have four live inputs and
explicit scale. Standard masks use a Boolean intersection of causal
positions and indexed padding. Sliding masks also impose a strict
lower bound. DeepSeek-V3.2 has its own selection path. A two-item
Qwen3 probe with a window of three and five past tokens uses six full
keys but only three sliding keys, starting at absolute offset three.

Require inference defaults for dropout, the kernel causal flag and
kernel GQA since these graphs carry a mask and already expand KV.
Check the mask port, query and key ranges, window, comparison direction
and padding source on the live path. Test full and sliding attention
in the same graph, explicit defaults, missing edges and single edits.
Keep the indexed selector check and fail closed on unsupported layouts.

### T488 results

Both builds failed the two new Qwen3 controls before the fix. On
the T486 captures all 126 original mode graphs passed. Each build
rejected 166 edits apiece to dropout, the causal flag and kernel GQA
and all 332 T487 edits. The 162 standard mask checks follow the
query and key ranges, strict window bound where applicable, and
padding lookup through to the SDPA mask edge. Four indexed calls
kept their selection checks and require a live mask port.

An OLMo 3 selector edit first failed at the new mask check. Checking
the rotary selection first preserved the earlier diagnostic. After
the final ordering change both installations passed 171 cohort tests,
including two-item swaps of equal-size masks in prefill and a shifted
window start in decode. Ruff and focused Pyright passed. This covers
the explicit meta paths. Fused and implicit masks remain outside it.

### T489 results

Both T486 builds accepted the first bad coefficient before the fix.
The live join must have exactly two operands and default or explicit
unit alpha. A cast cannot hide a second branch input. Each build
passed 53 semantic tests, Ruff and focused Pyright. On all 38 dense
captures, 76 explicit unit coefficients passed and 76 zero coefficients,
76 negative coefficients and 76 subtractions failed individually
after JSON round-trip. The two-layer control also rejected fractional
and nonfinite alpha and a duplicated third operand with its own edge.

### T490 design

On a two-layer Qwen3 control, changing the RMS mean axis from -1
to 1 leaves the residual path matched in both module and ATen
exports. Residual connectivity alone does not check the arithmetic.
All 38 T486 dense captures declare SiLU and one of two epsilon values.

Add a separate `rms_norm` path for these causal decoders. Follow
the weighting, cast, FP32 square, last-axis mean, epsilon and rsqrt
back to the same input used by the product, including the final norm
and Qwen3 query and key norms. Require live sites and the expected
widths. Check SwiGLU projection operators and the declared activation
in addition to the existing gate order. Compare the graph's reference
fields with the complete official model in T491. Preserve missing
evidence and exercise both operator granularities.

### T490 results

Both builds failed the two new controls before implementation and
passed all 55 semantic tests afterward, plus Ruff and focused Pyright.
A two-layer Qwen3 control checked nine normalization sites under
module and ATen export. A second cast of equal size could not replace
the operand used by the square. Missing epsilon or activation left
the corresponding check unsupported.

All 38 T486 dense graphs passed the four path checks. In each build
the checker localized 134 changed mean axes, 134 wrong epsilons,
114 substituted FFN projections and 38 changed activation operators
after individual JSON round-trips. These are 420 edits on traced
representatives. They do not count the folded layers again.

### T491 design

T490 checks graph consistency. A coordinated edit of the captured
epsilon and every addend can still agree internally. Compare both
traces against every normalization site and SiLU module of the
original full-depth meta model, including untraced owners and the
final norm. Require each of the three path results in the public
batch after checking attention. Include a wrong coefficient, missing
activation, altered last module, coordinated edit and valid graph
pair. Rerun both public batches and compare exported v1 bytes and
failure stages with T486. Only the local batch summary gains counts.

### T491 results

On both T486 environments all three new family controls failed
before implementation. A missing final norm weight also initially
raised an attribute error. It now identifies the offending norm.
The three suites `test_generative_cohort`, `test_semantics` and
`test_verify` passed 664 tests per installation. Ruff and full
Pyright passed.

Ran the [public commands](#t479-results) with fresh capture directories.
The 19 Llama, Qwen2 and Qwen3 pairs passed all required paths against
1,799 normalization sites and 694 gated layers in each installation.
A separate replay of these 38 T486 graphs rejected an altered final
block epsilon and a disabled first residual for each mode. The 134
traced norm sites in T490 and the 1,799 full-model sites have different
denominators.

Both batch commands exited 1 with 15/19 and 54/56 passes, the same
six failing releases and one separate access exclusion as T486.
The cache checks rejected 468 edits. Removing just the 19 new
`dense_paths` entries reproduced the two T486 summaries. All 69
exported Model Evidence documents matched byte for byte. No changes
to GraphIR, the v1 schema or downstream adapters.

### T492 design

The Mixtral and OLMoE captures match top-k ports, but supplying
the official config to `check_paths` returns unsupported. In both
installed sources Mixtral casts the logits to FP32 before softmax
and always divides the selected weights by their sum. OLMoE requests
FP32 in softmax, follows `norm_topk_prob` and returns the weights in
the router dtype. The original OLMoE pin does not renormalize.

Extend the existing top-k check to these two branches and bind the
actual weight operand through reshape and broadcast to the corresponding
scores. Exercise independent CPU selection and weighted outputs,
single edits to the scoring precision, axis, selected count, reduction
and normalization, and both public modes. Require the two branches in
the existing batch and use the existing packed activity recount.

### T492 results

Before implementation the four new CPU comparisons agreed with
their independent outputs, but the config-aware graph checks were
unsupported. A subsequent mutation of OLMoE's first expert matrix
input showed that checking only the broadcast of probabilities
missed the other two unsqueeze axes. Now the two indexed matrix
products, split gate, repeated tokens, FP32 probabilities and final
reduction are checked together. The two builds passed 59 semantic
tests each, Ruff and focused Pyright.

Re-exported the twelve applicable pins with the original batch
function. Both builds reproduced the T491 evidence bytes and checked
589 layer positions including the 56 and 32 Mixtral blocks and
16 OLMoE blocks. For the eight ungrouped softmax pins, a final replay
of sixteen graphs rejected 48 wrong unsqueeze axes, 28 wrong
reduction axes, 16 wrong softmax axes, 16 changed top-k counts and
16 wrong cast dtypes per build. Selected token IDs and batch visits
remain unknown on meta.

### T493 design

The Qwen3-Next gate has the same softmax and packed expert paths
as Qwen2 MoE on the saved graphs, but its policy is unsupported.
The shared branch also accepts a zero coefficient on the merge.
Require the sigmoid gate and both shared input projections to consume
the router's flattened tokens. Require unscaled merging and a live
residual with the pre-MLP bypass. Test equal-size substitutions and
both normalization settings against the official CPU block. Recheck
the 48-layer pin in both modes and the neighboring shared experts.

### T493 results

Both builds failed four controls before implementation. Two more
missing-logits controls initially raised a lookup error and now leave
the aggregation unsupported. Both builds passed 61 semantic tests,
including official FP32 CPU block comparisons with and without
normalization, plus Ruff and focused Pyright.

Replayed Qwen3-Next-80B-A3B-Instruct and Qwen1.5-MoE-A2.7B through
the public batch on both installations. Their 48 and 24 layer activity
checks passed and the exports matched T491 byte for byte. Across
the four captured graphs every build rejected 46 changes to scoring,
reduction and broadcast and 12 zero coefficients at shared merges
or residuals. This brings the required routing and activity comparison
to 13 of the 18 public routed releases.

### T494 design

T493 scores V3 but treats V3.2's `indexed_attention|sparse` as
a missing routed representative. The gate subgraphs on the V3
and V3.2 pins both rank experts using a group sum of the two best
corrected sigmoid scores. The final gather uses uncorrected scores.
The existing V3 policy does not require the actual correction buffer
at the ranking addition.

Require the correct family-specific sparse label, the matching
FP32 buffer, unit correction coefficient, broadcast from the selected
groups and gather axis. Verify group, weight and index substitutions
against both DeepSeek policies. Compare official CPU outputs with
and without a correction that changes the winning group. Keep the
attention indexer top-k calls isolated from router top-k calls.

### T494 results

Both builds failed four controls before implementation, then passed
237 semantic and public cohort tests, Ruff and focused Pyright. On the
eight-expert CPU control, adding 0.8 to the second selection score
moved the winning pair from experts 4 and 5 to experts 0 and 1.
Only the original sigmoid scores entered the weighted sum. Tested
both normalization settings on V3 and V3.2.

Both builds re-exported all 14 required router pairs with the T491
evidence bytes. Of 698 layer positions, 687 have routed banks. The
V3.2 pair adds three dense and 58 sparse layers. On the six V3, R1
and V3.2 graphs each build rejected 72 individual changes covering
the correction coefficient, group masks, each top-k, sums, gather
axis and final scale. The attention indexer's independent selection
path remains required.

### T495 design

The Granite 3 and routed Granite 4 pins use
`block_sparse_moe.router`. Their FP32 top-k consumes logits directly
and softmax runs on the chosen values only. T494 looks for
`mlp.gate` and misses both. The hybrid's shared fused MLP belongs
to the enclosing layer and joins the routed result before applying
the residual multiplier. The Micro pin has no routed bank.

Bind both top-k ports to the existing packed expert checks. On
hybrids verify the common input, split order, addition and residual
scale. Reconcile each complete layer inventory including shared
parameters outside the routed block. Test altered logits, gate,
index or shared branch, both mixer kinds and disabled routing.

### T495 results

Both official Granite CPU controls initially returned unsupported.
With four logits [3, 1, 4, -2], both select IDs [2, 0] and apply
softmax to [4, 3]. The tests check port order, coefficient and
shared-branch substitutions, including the FP32 residual cast.

Both builds passed 65 semantic tests, Ruff and focused Pyright.
Fresh paired exports for the three Granite pins matched the saved
evidence bytes. Granite 3 contributes 24 routed layers and Granite 4
Tiny contributes 40, including 36 linear and four full-attention
layers. Micro has no routed bank. This brings policy coverage to
16 of 18 routed releases.

### T496 design

The two remaining T486 releases have 22 routed LFM2 layers and 61
routed Dots1 layers. The current lookup skips LFM2's `feed_forward`
and does not recognize Dots1's grouped gate. Both select on corrected
sigmoid scores but weight the outputs with the original scores. On
LFM2, disabling the bias removes the gather. Dots1 uses a separate
FP32 linear projection and adds a shared MLP.

Use the official CPU blocks with deliberately different selected
experts before and after correction. Trace the selected values through
optional normalization (1e-6 on LFM2, 1e-20 on Dots1), scale and
reduction. Check the common token source, packed experts and Dots1
shared branch. Require both families in the public pair check and
compare the layer counts and evidence bytes with the saved runs.

### T496 results

The four LFM2 controls (bias and normalization on or off) and
two Dots1 controls (normalization on or off) failed before support.
The LFM2 bias changes [0, 2] to [1, 0] while the weights continue
to use uncorrected sigmoid values. The grouped Dots1 control changes
[4, 5] to [0, 1]. Both official CPU block outputs match independent
weighted sums. A zero residual coefficient initially went undetected
on all six controls and is now rejected.

Both builds passed 71 semantic tests, Ruff and focused Pyright.
Fresh public pairs matched the T486 evidence bytes. The 24 LFM2
layers include two dense, six routed attention and 16 routed
convolution layers. Dots1 adds one dense and 61 routed layers.
All 18 routed releases now require policy checks.

### T497 design

T496 names the routed families explicitly in the batch. The full
inventory already checks both packed matrices and independently
subtracts unselected slices from all unique parameters. Use its
validated routed and shared counts to select the required checks,
so another family cannot pass with a bank and no policy evidence.
A positive shared count alone must not trigger a routing check.

The layer activity calculation can accept offsetting changes to two
top-k values or two packed first axes when run alone. Bind each
layer to the graph counts and check each bank axis before adding
per-token contributions. Exercise observed selections from two tiny
official CPU routers on a 2 by 2 token batch. Check repeated,
overlapping and disjoint visits by layer, leaving public visits
unknown. Re-export the public pins on both installations and compare
all passed evidence and failure stages with T491.

### T497 results

Both T486 installations passed 681 tests in the generative cohort,
semantics and verification suites. The five focused activity tests
also passed after selecting the eager CPU router with AutoModel.
Ruff (63 files) and full Pyright passed. When called independently,
the layer counter initially accepted [1, 3] in place of [2, 2] and
packed axes [3, 6] in place of [4, 4]. Both edits now identify the
first offending layer. The separate full inventory already checked
each projection. CPU selections visited two experts on layer zero
and two, three or four on layer one, with unchanged per-token counts.

Replayed both [public batches](#t479-results) offline on each build.
For every passed component with positive `moe_routed`, independently
compute one expert as `3 * hidden_size * moe_intermediate_size`.
Each routed layer contains N such experts. Subtracting (N - k)
experts per routed layer from unique parameters reproduces active
parameters including embeddings. Subtracting the embedding bucket
also matches the excluding count. All 18 releases matched across
848 layer positions including 834 routed banks. The two modes agree
on the per-layer inventory. Nine releases require shared aggregation.
No public run has observed batch selections.

Both commands exited 1 as at [T491](#t491-results). The two cohorts
passed 15/19 and 54/56, rejecting 468 cache edits per build. All 69
reports were byte-identical to T491. Removing only the nine new pairs
of policy and activity fields reproduced both batch summaries,
including the six original failures and separate access exclusion.
This is a targeted qualification. The full release suite remains
scheduled for T513.

### T498 design

At T497 the V4.1 component exporter checks vision parity, but
the native component observations cannot distinguish a permutation
of DSpark reads inside the 41-state input. Reversing the Engram
history or substituting a different KV source can also preserve
the component input and output shapes. The [T480 controls](#t480-results)
exercise the helpers and the pinned ports separately.

Use the validated root text declarations to check the actual two
exports. Follow the projected DSpark inputs to ordered pre-block
selects, and the history output to its compressed IDs and the image
barrier shared with routing. Bind the Engram tables to the specified
backbone rows. Independently replay the cache owner indices, compressed
rows, writes, unfinished pairs and ring slots from the root for both
modes. Require the same prefix and decode offset. Exercise equal-shape
edits and missing evidence. Re-run both native readers and preserve
the separate parent failure, synthetic pad convention and pre-hash
boundary. No new protocol fields.

### T498 results

Both T486 installations accepted a replacement that read the
three block outputs [38, 39, 40] instead of the declared inputs
[37, 38, 39] before the check. Both now reject it. Swapping the
visual and text correction inputs and removing the draft logits
also exposed gaps during implementation. The exporter now checks
the actual correction ports and requires both the window and
decode logits to depend on the ordered projection.

Rechecked the [author model](#t304-results), [Engram source](#t307-text-backbone-routing-and-engram)
and all 16 [port digests](../tests/fixtures/upstream/deepseek-v41-flash/ports.sha256)
offline. Appending a byte failed each digest. The author averages
the target inputs over the stream axis before calling the blocks
and concatenates the results in layer order. The image marker
blocks its own position and all older positions in the history.
The author maps the pad through the tokenizer. The pre-hash trace
uses 2 as a synthetic compressed pad, without claiming that mapping.

The 214-token prompt and one decode token matched all 40 owner
rows in each mode. Layers 2, 8 and 14 hold 107 complete pairs
and one pending token on decode. Layer 20 holds 215 rows. The
Engram tables at 1 and 14 match their separate declared sizes.
Changed sources, writes, pending counts, slots, history order,
table placement, taps, missing edges and offsets failed.

Both builds passed all 130 V4.1 tests, Ruff and full Pyright.
Each native [example](../examples/verify_deepseek_v41.py) reproduced
the T480 summary and three evidence reports byte for byte. The
vision graph was unchanged. Only source lines changed in the four
remaining graphs. These checks link local component observations.
The root remains unmapped in both builds, with no parent execution,
serving runtime or CUDA kernel claimed.

### T499 design

At `5b448ef` deleting Microsoft's AutoConfig entry still returns 1,957
tensors on both T486 builds. At length 4,097 replacing either factor
vector by 64 copies of 1e40 still specializes a forward. FP32 conversion
makes the corresponding inverse frequencies zero. Infinite theta also
passes. Check both task and config identities, then compare both FP32
frequency vectors with the declared formula and the selected native
buffer before comparing actual cosine and sine. Distinguish equivalent
tables from an observable branch choice. Keep the original class failure,
direct decode warning and long-frequency discrepancy visible. Recheck
the author and port pins statically and exercise real CPU and meta paths.

### T499 results

Both builds failed nine new cases first, then passed 158 PhiMoE
and sharded header tests each. Reran all 48 PhiMoE tests after
narrowing the short branch and test types. Ruff and full Pyright passed.
The [Microsoft source](#p97-phi-35-moe) and 14 [port files](#t361-results)
matched the pins and rejected an appended byte. No port was executed.

The 17-shard inventory now requires both original mappings. Missing
or miscapitalized AutoConfig, invalid FP32 scales, theta and collapsed
frequencies fail by field. Identical factor tables give no branch
attribution. At 4,097 the pinned built-in buffer selects long frequencies
while the actual rotation still uses short frequencies with long
magnitude. The author uses both long settings. The original class still
fails in both modes. Neither local replay nor a storage match qualifies it.

### T500 design

At `6f58705`, on each build's four T481 OpenELM graphs, change
only the sine coefficient to zero in each rotary add, or move each
half concatenation to axis 2. All 76 + 76 edits pass. The 108 changed
RMS reduction axes already fail. Against [Apple's pinned formula](#t320-results)
the negative exponent shortcut differs at 12 of 32 FP32 frequencies
on CPU (maximum absolute difference 1.491e−8). Missing config and
task mappings are reported together at `/auto_map`.

Use Apple's reciprocal order. Check the final 2,048th position for all
three profiles. Require both live rotary terms and last-axis halves
in both modes, retaining explicit unit adds. Report absent, conflicting
and extra parent mappings separately. Preserve the original mapping
failure, independent 130-tensor reference and pre-RoPE cache. Verify
the two source files and port pins, and replay the full and folded
examples through the native reader on both builds.

### T500 results

Both builds failed 11 new cases and then passed all 98 OpenELM tests,
Ruff and full Pyright. The two Apple sources and eight port files
matched the pinned digests and rejected an appended byte. The release
still requires custom code. A lost mapping now yields a field-level
unknown and a wrong or extra mapping yields a conflict. The independent
inventory retains 130 tensors and 271,527,168 unique elements.

The FP32 frequencies matched exactly across all three profiles.
A single query with 2,047 cached positions agreed with a complex
rotation and explicit softmax. On each build all 76 zero coefficients,
76 changed axes and 76 missing axes failed. Explicit unit coefficients
passed. Reran `examples/verify_openelm.py` with the respective reader.
The four graphs agree with T481 apart from source line numbers.
Evidence and summary bytes were unchanged. The native reader consumes
the two full graphs only. No custom class was executed.

### T501 design

At `1211c21` give block 31 a copy of its backend config and select
train mode there alone. Both builds still report the same maximum
129-token step error, 2.981e−7, from block zero. The wrapper uses the
backend's own mode before looking up its inference partial. Require
the full 32 blocks and their effective inference settings before
export, graph checking or numerical comparison. Challenge a missing
block, mode, state dtype and late contradictory declarations.

Extend the [T364 comparison](#t364-results) to eight 256/512-wide heads
with nonzero starting states. Compare one 129-token call against
63 + 1 + 65 using the last backend, with and without emulation of
the pinned padding rules. Challenge neutral-looking zero gate padding
and missing carry at 64. Check outputs and C, n and m individually.
Leave requested Triton execution unverified.

### T501 results

Both builds first accepted six late configuration edits and a missing
block. The installed config already prohibits the requested Triton step
name. All 55 xLSTM tests, Ruff, full Pyright and the two native examples
then passed. Against T481 the two summaries, Model Evidence and prefill
graphs were identical. Decode differed only in source locations.

The two NX-AI source files and ten [port references](#t364-results)
matched their digests and rejected an extra byte. The native backend
uses the configured inference mode, not just the presence of an
inference partial. Its step comparison and graph checks now require all
32 block configurations. Maximum absolute errors across outputs and
three final states were 2.981e−8 for native resumption and 1.491e−8
with emulated gate padding at release widths. Padding both gates with
zero broke all four comparisons. Resetting at 64 corrupted the next
output. This is a synthetic CPU comparison. No Triton or Metal kernel
ran and the original config still fails on both installations.

### T502 design

At `d36e6b0`, each T482 parent on both builds accepts stride one
at the patch projection or the final downsampler, and scale zero
on SAM block 11. The original vision config is already checked
against the [two builders](#t316-results). Bind the executed SAM
path to those declarations and the actual input of each view.
Follow the patch projection, 12 live attention calls and the two
compression convolutions reaching the projector. Check the four
global positions and the 14 × 14 window schedule separately. Require
the three distinct ports of each layer's packed projection. Challenge
equal-size K/V swaps, late parameter substitution and missing edges.
Replay both OCR and SVG including the independent tiled controls.
Keep the published SVG canvas distinct from the configured size.

### T502 results

The four new vision cases first failed on both builds. The paired
regression also exposed a parent parameter prefix missing when
checking a graph without a supplied insertion. After deriving the
prefix from the verified projector, all 81 cases, Ruff and full
Pyright passed per build. Each build rejected 72 altered SAM scales,
18 altered strides, eight coordinated K/V swaps, four late projection
substitutions and four lost relative-position inputs over six views.

The two parent and two encoder sources plus 13 port files matched
the [T482 pins](#t482-results) and rejected an appended byte. Both
native examples reproduced all eight T482 files byte for byte.
The installed code still rejects both original configs. On 5.26.0
the failure requires custom code. At 5.28.0.dev0 the unrecognized
vision subconfig blocks loading. The local controls preserve the
1,024-pixel declaration, the 2,048-pixel SVG recipe and the 640-pixel
tiles. No SAM numerical parity or original parent support is inferred.

### T503 design

At `55583d4` both T482 parents still pass after a coordinated K/V
swap in CLIP layer 23 or after setting the final CLIP attention
scale to zero. A decode reporting one byte per token, all-zero
per-layer rates or a fictional fixed state also passes. A shape-only
handoff in the example does not verify two consecutive decode steps.

Walk back from the live CLS removal through the 24 CLIP blocks to
the same SAM tokens. Bind the 16-head packed Q/K/V ports and both
residuals, norms and 4,096-wide QuickGELU branch. Validate the stored
class token. Require the per-layer BF16 cache rates and actual
output/input descriptors. Compare a previous prompt or decode with
the next single-token call, and use the check in the offline example.
Reject a skipped position, invalid cache summary, wrong last port and
missing or switched evidence. Preserve the 2,048-square SVG recipe
and the separate tiled path. This verifies structural continuation,
not token sampling or SVG rendering.

During T503, advancing just the RoPE offset, the query origin or the
key origin by one still passed the new cache checks on the two T482
parents in both modes. Require the actual ranges consumed by rotations
and the live causal mask to agree with the cache extent, including
the second decode. Reject a disabled mask or rotation coefficient.

A follow-up control removed just the position input edge at the
CLIP embedding sum. Both parents accepted the missing branch.
Trace the class and grid slices back to the same 257-row table,
verify its ID buffer and require [the author's resize order](#t316-results)
on the 10 × 10 and 32 × 32 grids. Preserve the unresized 16 × 16 case.

### T503 results

Both installations first failed eight cases, then two additional
position controls. All 284 tests across the four suites from T499–T503
passed. Removing the position input failed four new cases before the
final CLIP check. All 83 OCR/SVG tests then passed again on both
installations, with Ruff and full Pyright clean. The native example
reproduced both T482 evidence documents, summaries and decode graphs
byte for byte. Only source locations changed in the prefill graphs.

* Across six views per build, 144 equal-shape CLIP K/V swaps failed.
  The original 16 × 16 position grid stays intact on the 1,024-pixel
  canvas. Only the patch positions resize to 32 × 32 for the SVG
  recipe and 10 × 10 for tiles. A missing class token, lost position
  input, invalid ID buffer or edited resize setting fails separately.
* The 277- and 1,061-token prompts each continued for two steps.
  Each step added 61,440 BF16 cache bytes across 24 ports. Offset,
  rotation, mask, count and slot edits failed independently. Six more
  tiled probes per build at 1 × 2, 4 × 2 and 3 × 3 carried 493, 1,093
  and 1,203 image slots, four text positions and two continuations.
  These include separate SVG controls outside the published recipe.
* Repeated the [direct checks](#t340-results) after verifying cached
  revisions and digests. All 24 original requests stopped at the same
  boundaries. Both strict batches on each installation exited 1 as
  expected. The 69 passing reports were byte-identical to T497 and
  all 468 cache edits failed per installation. Results stayed at 15
  of 19 plus 54 of 56 public releases. The access-restricted Llama pin
  remains separate. No model payloads or remote code were used. The
  full release suites and wider compatibility run remain for T513.

### T504 design

At `e97d7b8` the [image probe](#t483-results) covers one image per
prompt. An offline experiment on the pinned Qwen2.5-VL-72B parent
used two rows of physical width 55, with 24 left padding slots on
row two. Place two images with 3 × 5 and 5 × 3 merged grids before
a 3 × 2 × 3 video on row one. Use one 4 × 2 image and a 2 × 3 × 3
video on row two. A pair of image slices each has 15 features and
both video slices have 18. Shape checks cannot tell which row receives
them. Use the fixed probe to test actual split, concatenation,
placeholder mask, scatter order and decoder consumption.

At 1.25 seconds per temporal group and two positions per second,
the first video's time coordinates start at 15, 17 and 20. The lock
advances by the maximum spatial side and places following text at
18 and 19. The checkout advances past the maximum of all three axes
and places it at 21 and 22. The two next positions are 21 and 23.
Both still return identically shaped logits and KV tensors.

Use the installed generation position helper and independently enumerate
all three coordinates and next logical positions. Require text after
a segment to follow its largest coordinate. Surface disagreement
without changing upstream positions. Use 0.5 and 1.0 seconds as the
agreeing control. Test swapped images, cross-row videos, shifted masks,
missing inserts, wrong timing and decoder input. Exercise BF16 meta
prefill plus one step, keeping the single-image probe and protocols
unchanged. Exclude raw frame preprocessing and sampling.

Before accepting the split, check the packed input window permutation
for patches and both rotary tables, per-frame full-attention boundaries,
local window boundaries and the inverse permutation of the projector
output. Otherwise the tower can mix two frames or hand a different
feature tensor to the split. Check the generation helper's separate
text lane on unmasked slots too.

### T504 results

Both builds passed all 451 cases in `python -m pytest -q tests/test_verify.py`,
including 16 new batch controls. Four extra corruptions passed a
split-only check in both environments. The final probe rejects reversed
window order, shifted frame boundaries, an unrelated restored tensor and
an altered text lane. It also rejects swapped same-size images or videos,
missing features, a shifted placeholder mask, altered video positions and
dropped decode positions. Ruff and full Pyright passed on both builds.

With `verify.qwen_vl_batch(config)` on the pinned Qwen2.5-VL-72B config,
row zero received images at [1,16) and [18,33). Row one received an
image at [25,33). Both videos occupied [35,53). For 0.5 and 1.0 seconds
per grid the observed time coordinates were [15,16,17] and [7,9].
Both parents continued at [20,12]. The BF16 meta logits went from
[2,55,152064] to [2,1,152064]. All 80 layers used 36,044,800 then
36,700,160 KV bytes in total, including padding.

With `seconds_per_grid=(1.25, 0.5)` the first conflict on 5.26.0
is row zero, column 53, time axis, expected 21 and observed 18.
The tested 5.28.0.dev0 checkout continued at [23,12]. The verifier
leaves upstream positions unchanged. This is a fixed synthetic
parent probe with eager text attention and one forced continuation.
No pixel preprocessing, sampling, numeric logits or strict status change.

### T505 design

At `bde5102` the image and speech probes drive the pinned Omni Thinker
separately. An offline joint experiment on both builds produced two
[15,3584] tensors for one 84 × 140 image and 59 speech frames. Replacing
one with the other preserves every input shape. Use one text-separated
image then one utterance, the opposite of the model's insertion order.
Reuse the speech packing checks, track both scatter sources and masks
from the actual text embedding to the decoder, and require the expected
image grid, projected rows and three position axes. Also try 203 frames
to cross the chunk boundary. Use the official generation helper on CPU
and the full BF16 meta Thinker with eager text attention.

The 59-frame prompt has 36 physical slots and 26 logical positions.
Require forced token IDs 8 and 9 to continue at 26 and 27 with 37
and 38 physical slots. Keep the previous tensors before cache update
and check the concatenations for every key and value, including the
second transition. Test same-size feature replacement, omitted inputs,
shifted positions, a modified final token and cache swaps. Limit the
joint claim to the Thinker. The separate [speech path](#t484-results)
still covers the Talker and Token2Wav.

A prefix-only check accepted a last-layer swap of the newly supplied
key and value at prefill and at either continuation in both builds.
Follow each projection through reshape and transpose, the key's
rotary multiplication and sum, and the resulting cache concatenation.
Check both operands as well as the tensor retained in each cache slot.

### T505 results

Transformers 5.26.0 and 5.28.0.dev0 each passed 505 cases in
`python -m pytest -q tests/test_audio.py tests/test_verify.py`.
The nine export warnings were confined to existing EnCodec, Mimi and
MusicGen tests. Ruff and both full Pyright checks passed.

The [joint probe](../src/llm_dag_tracer/qwen_omni.py) uses the pinned
7B parent config and a BF16 meta Thinker. The image occupied [1,16).
The prompt placed speech after the image, while the official model
inserted audio first. Both tensors were traced to their own placeholders
and the resulting input to the text decoder. One physical slot uses
57,344 cache bytes across the 28 text layers.

| Speech frames | Chunks | Audio span | Text positions after prompt | Physical KV slots |
| ---: | --- | --- | --- | --- |
| 59 | 59 | [19,34) | 26, 27 | 36 → 37 → 38 |
| 203 | 200, 3 | [19,70) | 62, 63 | 72 → 73 → 74 |

All 17 new tests passed, including missing media, crossed masks,
speech substituted for image features, shifted coordinates, a changed
last token and swapped prior cache slots. In a separate sweep, swap
the new key and value in `DynamicCache.update` for one layer at a
time, at prior lengths 0, 36 and 37. All 84 edits failed at the
affected step per build. The restored control continued at 26 and
27. This checks tensor provenance through the direct rotary term
and cache update. It excludes numerical logits, sampling, joint
speech synthesis and raw input processing. Strict evidence is unchanged.

### T506 design

On the T505 tree the pinned FLUX test stops at the transformer.
A local trial of Diffusers 0.43.0 ran the public FluxPipeline call
through two steps and AutoencoderKL on meta. Its cached index names
FlowMatchEulerDiscreteScheduler but the snapshot has no scheduler
config. Use that class with explicit synthetic sigmas 1 and 0.375.
Limit the claim to this interface exercise. Keep the earlier single
step checks and use the same verified CLIP, T5, transformer and VAE
files. No change to public evidence or strict scoring.

Follow both original text outputs to their projections on each step.
Check the timestep, prediction and sample received by the scheduler,
the signed Euler update, the next denoiser input and the actual unpack,
scale and shift reaching the VAE decoder. Exercise two aspect ratios,
missing roles, same-size substitutions, reversed updates, wrong patch
order and missing decode. Record the final observed shape. The
controls exclude prompt processing, learned values and pixel accuracy.

### T506 results

Both builds initially failed all 16 new cases. The expanded 18 cases
and the component, Diffusers and semantics suites passed together
(107 tests and three warnings per build). Ruff and full Pyright passed.
Run the [offline replay](../tests/generation_components.py) with
`-k flux_pipeline` to reproduce the new controls.

With the T367 pin, eight synthetic tokens and BF16 meta models,
[the probe](../src/llm_dag_tracer/generation.py) observed both
projection sources twice. Timesteps 1000 and 375 reached the time
projection through the pipeline's normalization and the model's
rescaling. Checked sigma selection, signed difference, multiplication
by that step's prediction, FP32 addition and BF16 return. A separate
CPU control with an ordered 512-element sample and two synthetic
predictions matched both updates exactly. Reversing the sign changed
509 and 507 elements respectively.

The final samples [1,8,64] and [1,16,64] were unpacked in 2 × 2
patch order, divided by 0.3611 and shifted by 0.1159. Decoder inputs
[1,16,8,4] and [1,16,8,8] reached tensor postprocessing through the
actual VAE outputs at 64 × 32 and 64 × 64. Stale or substituted
inputs, a skipped decoder and a replacement image all failed.
The synthetic schedule exercises the indexed scheduler class on
Diffusers 0.43.0. The release scheduler configuration remains unknown.

### T507 design

At 060be14, with both installations and the T367 Wan 2.1 1.3B
snapshot, requests for four and eight frames produced one and two
latent frames in each loader. Diffusers 0.43.0 WanPipeline produced
two and three instead, decoding five and nine frames. Correct just
the Wan frame convention and report adjusted lengths to the caller.
Keep other video families and the default unspecified frame count
unchanged. Check the values immediately around a compression boundary.

Use the pinned 1.3B and 14B configs, matching VAE files, a rectangular
grid and a synthetic one-step UniPC exercise. Compare independently
enumerated time, row and column rotations against the official CPU
tables. Trace those tables through Q and K to unmasked self-attention
over all patches at every block. Check the ordered VAE chunks and final
duration. Reject equal-size swaps, missing rotations, wrong attention
ports and inconsistent compression. Exclude text encoding, trained
predictions and release scheduling defaults.

### T507 results

Both builds failed four of seven loader cases before the change.
Wan now reports adjusted lengths on all three components. On each
installation, exported six pinned graphs using 64 × 96 pixels and
eight synthetic text tokens. At 1.3B, requesting four frames gave
five effective frames and two latent frames. At 14B, eight gave nine
and three. Transformer and decoder inputs agreed with encoder output
time in all cases. The 32 encoder channels describe distribution
parameters for 16 latent channels. Both VAE configs had the same
[verified digest](../tests/generation_components.py).

The official one-step pipeline used synthetic text features and a
default UniPC scheduler. The CPU tables agreed with a Cartesian grid
of 2 or 3 × 4 × 6 patches, with 44, 42 and 42 channels for time,
height and width. Their meta copies reached Q and K at all 30 or 40
self-attention blocks. Checked the interleaved rotation terms, all
three operand sources and unmasked attention. A first version missed
a Q/K swap before normalization. The updated checks rejected that
edit and all nine other mutations. The VAE read consecutive latent
slices and returned an initial frame then four frames per chunk.

Both builds passed 127 component, Diffusers and semantics tests plus
Ruff and full Pyright. Twelve UniPC NumPy deprecation warnings from
`scheduling_unipc_multistep.py:453` joined the three audio warnings
in this explicit run. No warnings were suppressed. This probe covers
geometry and connectivity, excluding predicted values and release
scheduler settings.

### T508 design

On cac4ee6 the pinned XVLA probe runs one separate prediction on
all-valid inputs. On the actual `generate_actions` method a CPU
camera mask lets meta tensors pass the view selection. Both builds
then call Tensor.item on a meta all-valid language mask, even when
given a CPU copy. Verify its all-ones producer and shape before
omitting only that redundant mask at encoder entry. A trial on
each build then completed consecutive steps on the original model.

Check camera selection and scatter, primary and auxiliary ownership
and the joined context on each invocation. Bind the action update
to original noise, the exact preceding prediction and descending
time. Check EE6D gripper indices, domain, all action blocks and
final postprocessing. Exercise the configured ten steps, a missing
middle view and same-size substitutions. Compare consecutive CPU
updates separately using the existing miniature control. This
does not turn the single-step graph into a policy cost estimate.

### T508 results

On both builds the [pinned control](../tests/generation_components.py)
ran LeRobot 0.7.0 XVLA Base at its T367 revision with three 224 × 224
camera slots and eight text tokens. Each active camera produced 50
tokens at width 1,024. The primary view and text formed 58 tokens.
Both auxiliary slots retained their order across 100 tokens even when
the middle camera was absent. Traced the projection outputs, action
prefix, positions and 32 soft prompts at the 220-token block input.

The all-valid run used the configured ten times from 1 to 0.1 and
240 block calls. The masked run used three times and 72 calls. Each
update bound both coefficients to the same time and checked the
original noise, zero initial state or previous head output and
the action segment reaching the next [1,30,20] prediction. Traced
zeroing channels 9 and 19 and applying sigmoid to these channels on
return. Both runs used FP32 meta parameters. The all-ones language
mask was checked then omitted as described above.

The first 17 cases failed before implementation. Two additional edits
initially escaped detection, changing the time frequency base to
1,000 and rolling the selected actions before normalization. Both now
fail, alongside the other 15 negative cases. The [miniature CPU
check](../tests/test_lerobot_vla.py) reproduced all three steps
exactly with the second camera masked. Both builds passed 155 tests
across the pinned component, LeRobot, Diffusers and semantics suites
with the 15 warnings from T507. Ruff and full Pyright passed. No
sampling quality, robot execution or whole-policy FLOPs are inferred.

### T509 design

At 87270b3 both T486 scorecards leave five zero expert observations
unscored on each of BERT Large, RoBERTa Large MNLI, BGE-M3, ELECTRA
Base and DistilBERT. The official models expose 90 encoder layers
in total. Four use intermediate.dense and output.dense, while
DistilBERT uses ffn.lin1 and ffn.lin2. Every pair has two biases.
Use the existing dense inventory and compare the complete per-layer
ownership against depth × (2 × hidden × intermediate + hidden +
intermediate). Check each actual projection, reject an added router
or shared tensor, and require framework evidence for the positive
dense count and all three zero counts.

Keep the raw comparisons intact. Require all 25 supplemental checks,
their unexpected-value controls and removal of the positive inventory.
Replay both mutation sets with the original sample denominators and
compare every other result to T486.

### T509 results

All five public controls originally returned no expert comparisons.
Both builds now check each original encoder stack. Widths and tensor
shapes, both biases, the two projection owners, disjoint parameters and
absence of expert branches are required. Removing a count, adding one,
conflicting sources, a config-only total and tying an FFN bias outside
its layer all failed to establish inactivity. A changed linear output
width initially passed with unchanged tensors. The check now requires
the live linear dimensions too.

| Full text backbone | Layers | Hidden × intermediate | Dense FFN elements |
| --- | ---: | ---: | ---: |
| BERT Large, RoBERTa Large MNLI and BGE-M3, each | 24 | 1,024 × 4,096 | 201,449,472 |
| ELECTRA Base | 12 | 768 × 3,072 | 56,669,184 |
| DistilBERT Base | 6 | 768 × 3,072 | 28,334,592 |

Replayed the [field mutations](../tests/evidence_mutations.py) on
the T486 reference and T503 public reports. Both installations
reproduced each other's scorecards byte for byte. Removing the 25
new groups restored T486 exactly. All 75 individual decrements of
the new unchanged, altered and omitted counters failed. Both builds
passed 456 verification tests plus Ruff and full Pyright.

Across 98 components, 1,061 declaration matches, 158 supplemental
matches and 440 independently inapplicable fields account for
1,659/1,666 positions (99.58%). The remaining seven are context
limits. The change does not qualify any additional public parent.

### T510 design

The seven T509 gaps are BLOOM-560m, the five state-spaces Mamba HF
sizes and Falcon-Mamba-7B. None of their pinned configs declares a
maximum position, and all seven evidence pointers are unknown. Neither
official build maps a native position alias on these three families.
At e48992a injecting 7 as any of seq_length, max_sequence_length,
n_positions or max_source_positions instead produced a reported
position limit of 7 despite the comparator finding no declaration.

Keep explicit max_position_embeddings as a raw declaration only.
Stop importing unrelated alias fields on those families. Test the raw
declaration and omitted field separately. Exercise CPU forwards beyond
the synthetic value, preserve the RWKV and GPT-2 native aliases and
replay all seven pinned reports. Dynamic ALiBi or recurrent state
supports no inference of an unlimited or training context.

### T510 results

On both installations all 12 [alias controls](../tests/test_config.py)
failed first, then passed with the rest of the config and verification
suites (731 tests). Ruff and full Pyright passed. Trace the two
[reference configs](../tests/test_upstream.py) and five [expansion
pins](../tests/fixtures/generative-expansion.json) using eight input
tokens each. The original reports contain unknown evidence at
`/components/0/architecture/max_position_embeddings`. All seven new
graphs have no position limit or source. No supplemental full model
row supplies one. Each pin passed the four inert alias edits and an
explicit declaration control on both installations.

For a CPU counterexample, construct two-layer AutoModel controls
with hidden width 32, vocab 64, four heads for BLOOM and state
width four for Mamba variants. Reset seed 510 on construction.
Use token IDs 0 through 12 without cache and inject each alias
separately with value seven. Outputs were identical to the
unmodified controls. Even the direct declaration did not cap those
forwards. This is evidence about these forward paths only. A raw
declaration is not a measured maximum. Training context, tokenizer
truncation and generation budget cannot fill the seven gaps.
Coverage remains 1,659/1,666.

### T511 design

At c2a686c the T457 paired files still match 58 of the 66 T503
captures in each environment. The other eight differ in executed
component observations, so replay those pairs with the current
exporter before comparing. Re-export the four disputed archives too.
Recheck the seven T457 listings and header-only material against
their exact pins. The three unavailable rows currently have the
same structure as an audit run without any pairing requested.
In paired mode only, include the reviewed unavailability reason
bound to each original revision. Reject an unreviewed identity or a
new missing pair. Keep native trace states, all three index conflicts,
the dtype discrepancy and the separate Dots1 revision independent.
Use local captures only. Do not loosen the execution comparison.

### T511 results

Both builds passed 149 checkpoint and shard tests after the initial
missing-helper failure, plus Ruff and full Pyright. Replayed the 66
paired reports per build against T503 graphs, refreshing eight stale
pairs and the four disputed pairs from the original archives. Removing
only the new unavailable reasons reproduced the T485 comparisons.
All 69 native inventories in each mode remain absent. The separate
paired audit found 62 matches and seven exceptions on both builds.

* Confirmed exact shard lengths, index membership and contiguous
  payload spans for all 489 DeepSeek shards. V3 and R1 each have
  91,991 tensors covering 688,574,839,360 bytes, 680,487,932,640
  bytes below the declared total. V3.2 has 92,425 tensors covering
  689,471,107,200 bytes, a difference of 681,322,735,552 bytes.
  All three conflicts remain visible.
* SmolLM-135M has 272 FP32 tensors against a BF16 declaration.
  Matching parameter shapes do not resolve this dtype mismatch.
* The pinned RWKV and Nemotron Mini listings provide PyTorch binary
  files only. Dots1 lacks 67 indexed shards. Its standalone file
  shares just 173 of its 338 names with the separate 24,231-name
  inventory. No substitute release or weight payload was used.

### T512 design

At cd9be87 on both builds, add one to either summary FLOP counter
on the T503 Qwen3-30B-A3B prefill graph, or move one FLOP from the
second expert BMM to the first. The operator census accepts all
three edits and reports 48,716,840,960 each time. The 179 paths
contain 90 packed expert products across 37 paths. These are already
in the recorded totals. Check both summary counters per path and
bind every routed pair to its selected weight shapes, token count,
top-k, repeats and full bank size. For the observed packed MLPs,
count two operations per selected matrix element per token. For
example two tokens, top two and three routed layers imply 12
assignments whether they reuse or change experts. Report the
recorded subset by path, keeping distinct visits unknown on meta.
Leave branch bounds and conditional additions outside the recorded
total. Test folded and unfolded paths, counter edits that cancel,
missing evidence and the original census on both builds.

The two expanded test runs also exposed a stale synthetic positive
control for T509. Its scorer now requires every encoder family but
the fixture still omits all 25 encoder positions. Add them to the
synthetic evidence and move eight synthetic derived cases from
activation to hidden width to keep each field group within its
denominator. Test a displaced encoder family. Keep the scorer and
the captured scorecards unchanged.

### T512 results

Seven initial controls failed on each build. Both then passed all
234 operator and cohort cases, Ruff and full Pyright after the
fixture correction and an additional missing-index control. Replayed
the 32 T486 references and 69 T503 public reports on each build.
With only the new `recorded_expert_bmm` rows removed, the entire
[T486 census](#t486-results) matched, including the report digest.

| Mode | Routed paths | BMM nodes | Expanded assignments | Included matrix FLOPs |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 19 | 48 | 48,032 | 2,714,335,444,992 |
| Decode | 18 | 42 | 5,684 | 337,278,664,704 |

The two matrix subtotals are part of the recorded 20,729,688,668,416
FLOPs across all 179 paths. These are shape counts with two FLOPs
per MAC. Actual distinct expert visits remain unknown. Repeated
and disjoint selections in the small DeepSeek control change the
parameter union without changing assignments. The 327 Softplus
and five conditional scatter sites still give the [T485
bounds](#t485-results), outside the recorded sum.

Each installation rejected 358 single summary edits, 90 changed
products, 45 cancelling pairs and 332 conditional increments.
Removing the first expert index producer reference on each of the
37 routed paths also failed. The full bank comparison uses
`expanded_flops * available == 2 * tokens * selected * routed_parameters`.
Router scoring and shared projections are outside this subset.

### T513 acceptance plan

Qualify 91e4655 against the T486 and T503 reports and the T509
scorecards in both installations. Build the offline CLI, run the
warning gate and optional generation checks separately, test the
Rust CLI and standalone consumers and check formatting, lints and
types. Capture the original and public cohorts to new directories.
Compare revisions, exclusion reasons, failure stages, report bytes,
cache controls, field mutations, storage pairs and T512 work by path.
Check both readers with the legacy sample and decode captures.
Investigate any differences without replacing a failed parent with
a probe. No protocol or downstream changes are planned.

### T513 results

Qualified 91e4655 offline with CPython 3.12.9, PyTorch 2.15.0,
Transformers 5.26.0 and the 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Results are per
installation unless marked standalone.

| Check | Outcome |
| --- | --- |
| `python tests/check_warnings.py -q -rs` | 1,927 passed with 19 reviewed warnings |
| `python -m pytest -q -rs tests/generation_components.py` | 59 passed with 12 Diffusers scheduler warnings |
| Rust CLI suite with locked offline dependencies | 93 passed |
| Standalone Rust evidence and reader | 27 and 2 passed |
| Ruff lint and format, Pyright, Rust format, Clippy and wasm32 check | Passed |
| Fresh reports and mutation scores | 32 reference and 69 public reports, 468 rejected cache edits |
| Operator replay | 108 prefill and 71 decode paths, all 862 edits rejected |

Compared with [T486](#t486-results) by test and message after sorting
attribute names, the default suite retained nine audio warnings, six
calibration warnings, three Diffusers warnings and one meta loading
warning. The separate generator checks reached the same NumPy
`__array__` deprecation in Diffusers 0.43.0 UniPC initialization
12 times. Neither run suppressed warnings. Clippy denied warnings
for all targets with default features, the CLI and no default features.

Use the [two offline installations](#reproduce-the-two-test-environments)
and distinct `TRACER_AUDIT_GRAPHS` capture roots per installation.
Run [conformance](#model-evidence-v1-conformance) and the [two public
batches](#t479-results) to fresh directories. All 101 reports in
each installation matched T486 byte for byte. Both batch summaries
matched T503, including original revisions and failure stages. The
Python and Rust [reader checks](../tests/evidence_readers.py) agreed
on the legacy example, selected reference profiles, negative controls
and all 69 public decode profiles. The independent Rust reader
validated all 32 references.

The [field mutations](#t466-results) exactly reproduced [T509](#t509-results).
Each build detected 1,655 changed fields and classified the corresponding
omissions as unknown. Four additional inactive router controls are
tracked separately. Across 98 components, 1,219 matches and 440 verified
inapplicable cases cover 1,659 of 1,666 positions. The seven context
limits remain unknown. Replaying the paired archive check gave identical
[T511](#t511-results) output. The fresh [T512](#t512-results) census
matched every path and retained the original partial compute totals.

Both public commands returned 1 in each environment. The strict
result remains **69/75** (15/19 and 54/56). DeepSeek-V4.1-Flash
and OpenELM-270M stopped at mapping, xLSTM-7b at official config
and Phi-3.5-MoE-instruct during replay. DeepSeek-OCR and Unlimited-SVG
stopped at mapping on the locked version and official config on the
checkout. Llama-3.1-8B-Instruct remains a separate access exclusion.
Component checks did not qualify these parents. No model weights,
remote code or downstream adapters were used.

## P263–P286 Rotary and generative verification

At `bd8b64b` replay the [T513](#t513-results) captures from both
installations. Select passing Llama (6), Qwen2 (8), Qwen3 (5) and
Mistral (3) pins. Recheck each raw config digest and revision, build
the full official causal LM on meta, and run `attention_geometry`
on each of 44 graphs. Also run `dense_decoder_paths` on eligible
pairs. Edit one node, round-trip JSON, check again and restore.
Both installations accepted all 88 zero coefficients on live Q/K
rotary additions and all 88 replacements of the right slice with
the left one. They rejected all 44 negative SDPA scales. The six
Mistral graphs also accepted 12 zero residual coefficients. These
measure gaps in the checks, not errors in the pinned models.

1. **T514**. Walk back from each live SDPA port through KV expansion
   and decode history. Verify the full-width split-half expression
   `x * cos + cat(-x[..., d/2:], x[..., :d/2]) * sin` using the same
   projected head on both branches. Check axis, bounds, sign, unit
   coefficient, shape, casts and trigonometric roles. Require correct
   bindings after renumbering. Reject a lost edge or a same-shape
   substitution. Preserve separate semantics for MLA, partial rotation
   and mixed stacks. Replay the 176 edits and the SDPA controls.
2. **T515**. Bind angles to the official frequency buffer and position
   source. Compare default and Llama 3 frequencies and sin/cos with an
   independent CPU calculation at prefill and cache offsets. Distinguish
   a decode placeholder from its values. Test changed scaling, ownership,
   angle concatenation, range and missing evidence.
3. **T516–T519**. Require existing dense checks for the three Mistral
   pins and 112 original layers. Then distinguish scaled, parallel and
   post-norm families using their actual operations. Compare long-context
   transitions and state across full, chunked and cached paths. Keep
   path coverage separate from the full inventory.
4. **T520–T526**. Follow each additional hybrid, vision, speech and
   diffusion boundary into its consumer. Change one source, component,
   time step or position at a time. Record real versus synthetic inputs
   and the last executed operation.
5. **T527–T532**. Revisit the same six original releases using new
   executable evidence where available. Require the original repository,
   revision, config digest, task class and both modes. Keep partial ports
   and component evidence separate. Record the exact remaining boundary
   when the parent cannot run.
6. **T533–T537**. Recount field, storage and dynamic work evidence with
   their denominators. Check optional warning attribution separately.
   Compare both offline installations, old reports and both readers with
   T513, retaining the access exclusion and any unresolved pins.

Use the [offline environments](#reproduce-the-two-test-environments).
No payloads, remote model code, downstream catalog rules or new protocol
versions are required. For each change run clean, altered and missing
evidence controls on both installations before advancing.

### T514 results

Both T513 installations passed 112 selected semantics, attention,
window and cohort cases. Before the fix, all eight new family and
mode combinations accepted `alpha=0`. The live Q/K checks now require
the head projection, Qwen3 normalization where present, complementary
slices, negation, ordered concatenation, both products and a unit sum.
Test controls include MHA, MQA, GQA, batch two, missing edges, swapped
equal-shape factors and changed node IDs. A mixed Qwen3 window kept
three previous keys in one layer and eight in the other at offset eight.

Per installation all 44 unmodified T513 captures passed. The same
round-trip replay rejected all 88 zero coefficients, 88 duplicate
slices and 44 negative SDPA scales. The 12 Mistral residual edits
still passed outside the rotary path. This check ends at the live
trigonometric operators. It does not establish their angle values.

### T515 design

At `c16e8fb` both builds accept 88 zero trigonometric multipliers,
44 wrong angle concatenation axes and 44 wrong position expansion
axes on the same captures. Extend the existing live path up to the
frequency buffer and position source. Compare the full official
module and configuration with the graph for default and Llama 3
rotations. Rebuild only the small official rotary module on CPU.
Calculate each inverse frequency independently using the number of
cycles over the original context for Llama 3 interpolation. Check
sine and cosine on the resulting float32 grid at prompt endpoints
and the midpoint or at the requested cache offset. Keep the probe
bounded for large contexts. A meta placeholder proves the decode
input binding only. Test a same-shaped token substitution and a
corrupted numeric reference separately.

### T515 results

Each T513 installation passed 116 selected cases and the 44 clean
captures. The 21 default and one Llama 3 release passed the FP64
frequency comparison (relative tolerance `1e-6`, zero absolute)
and float32 sine and cosine probes at positions 0, 4, 7 and 13.
Replaying the T514 and T515 edits rejected 352 rotary changes and
44 negative SDPA scales in each installation. The controls also
reject a shifted CPU implementation, a changed frequency bin,
a missing high-frequency cutoff, a substituted token input and
missing buffer ownership. Other scaling policies retain the T514
rotation check without this numerical qualification. Ruff and
Pyright passed. The wire formats are unchanged.

### T516 design

At `5a3ee23` all three Mistral pins use the existing pre-norm,
two-residual, RMSNorm and gated SiLU pattern. The live paths are
excluded by the family selection in the graph, full-model and batch
checks. Use one shared eligibility set for this exact combination.
Add Mistral to the existing two-mode test. Require both residuals
separately and test missing joins. Compare the three new summaries
with the original 112-layer inventory, and repeat the public batches
against T513 with the same pins and failure stages.

### T516 results

The new Mistral control initially failed on both installations with
`unsupported dense activation or family`. The offline public batches
now require all three dense checks for both modes of each Mistral
pin. The inventory totals below count original layers once per
release. The graphs still execute folded representatives.

| Release | Gated layers | RMSNorm sites including the final norm |
| --- | ---: | ---: |
| Mistral-7B-Instruct-v0.3 | 32 | 65 |
| Mistral-Nemo-Base-2407 | 40 | 81 |
| Mistral-Small-24B-Base-2501 | 40 | 81 |
| All 22 dense releases including [T491](#t491-results) | 806 | 2,026 |

In both T513 environments the six fresh Mistral graphs rejected
all 12 disabled residuals and 18 altered epsilon additions. For
each original layer separately, double the pre- or post-attention
epsilon, then replace SiLU with ReLU. Restore after each check.
All 224 epsilon and 112 activation edits failed against the original
pairs. All 44 fresh graphs also reproduced T515, including the 352
rotary and 44 SDPA rejections.

The semantics, generative cohort, verification and upstream suites
passed 835 tests per installation. Ruff and Pyright passed. Each
public command returned 1 as expected, with 54/56 and 15/19 passes,
468 cache edits rejected and the same six unresolved releases and
one access exclusion. Removing just the three Mistral `dense_paths`
entries reproduced both T513 summaries. All 69 public and 32
reference v1 reports matched T513 byte for byte per installation.
The conformance counts also matched.

### T517 design

At `8711178` the public batch checks projections on another ten
dense pins but omits their residual and FFN arithmetic. In each
T516 installation, replaying their 20 graphs as in T514 accepts
44 disabled joins, 50 altered RMSNorm epsilons, 28 altered LayerNorm
epsilons, 24 training-mode dropout flags and 16 changed Granite
embedding, branch or logit scales. Limit the scale census to the
embedding, decoder block and top-level logit operations.

Use the existing full-model comparison and edge walker. Start at
logits and follow both live joins to the embedding. Require
Granite's three configured scales, OLMo's parameter-free FP32
LayerNorm, OLMo 2/3 post-branch RMSNorm and flat Q/K normalization,
Phi's parallel branches and StarCoder2's serial ones. Check the
observed GELU variants and inference dropout separately from
SwiGLU. Verify original module counts and activation probes, and
check for equal-sized bypasses, missing edges and wrong scalars.
Keep these config-dependent checks out of the standalone pre-norm
score. Re-export the affected releases in both environments and
compare v1 bytes, summaries and failure stages with T516.

### T517 results

All six new family controls initially failed at the family gate.
The FP32 Granite control also exposed a valid reused cast on the
skip path. It is accepted only for the normalization site's own
FP32 input. Swapping equal-sized LayerNorm weights and biases
initially passed for Phi and StarCoder2. Both ports now require
the corresponding parameter identity, role and size.

| Family | Pins | Full normalization sites | Gated layers | GELU layers |
| --- | ---: | ---: | ---: | ---: |
| OLMo | 1 | 33 | 16 | 0 |
| OLMo 2 | 2 | 290 | 72 | 0 |
| OLMo 3 | 1 | 129 | 32 | 0 |
| Granite | 2 | 162 | 80 | 0 |
| Phi | 1 | 25 | 0 | 24 |
| StarCoder2 | 3 | 207 | 0 | 102 |
| T517 additions | 10 | 846 | 200 | 126 |
| With [T516](#t516-results) | 32 | 2,872 | 1,006 | 126 |

The 20 new prefill and decode graphs have 22 representative
blocks, including both OLMo 3 attention kinds. Each installation
rejected the 162 edits in the design, 22 altered live activations
and 22 LayerNorm parameter exchanges. Replacing the full model's
activation with ReLU at one original layer at a time rejected
326 more edits per installation. The Phi pin uses parallel branches
without Q/K LayerNorm. These config-dependent checks are separate
from the [22 split-half controls](#t515-results).

Both installations passed 841 tests across the T516 suites and
passed Ruff and Pyright. Both public commands returned 1 in each
environment. The pass counts remain 15/19 and 54/56. The 69 v1
reports matched T516 byte for byte. Removing the ten additional
`dense_paths` summaries reproduced both previous batch results,
including the failure stages, access exclusion and 468 cache edits.

### T518 design

At `0943fb4`, in both T513 environments, a two-layer Qwen3 GQA
control (head width 16, sliding window 4 then full attention)
accepts all 12 zero sine or cosine multipliers across dynamic NTK,
YaRN and LongRoPE at length nine in both modes. It also accepts
both disabled LongRoPE reciprocal products. Export warns about
the upstream lazy assignment to `long_inv_freq`.

Extend the existing full-width rotary walk and CPU comparison.
Use an original limit of eight. Exercise lengths seven, eight
and nine in both modes, with the same absolute positions in the
sliding and full layers. Use a static YaRN ramp even below the
limit. Recompute dynamic NTK only for fresh longer requests.
For standard LongRoPE bind the strict greater-than selector to
the same positions as the phase, both frequency sources, and
the live buffer update. Register the lazy table without changing
the official branch. Check the initial and selected CPU grids
separately. Compare graph scalars, sine and cosine against the
configured scaling. Change one scalar, selector, frequency or
source at a time and remove evidence. A lifted constant's values
remain unobservable in GraphIR. Keep Phi MoE and MLA separate.

### T518 results

Both [T513 installations](#t513-results) initially failed all 18 new
synthetic cases. After the change, all 18 pass with the LongRoPE
export warning treated as an error. Per build they reject 36 zero
trigonometric scales, six disabled reciprocals, 18 incorrect angle
axes, six wrong thresholds, six wrong bases and six substitutions
of the short branch for the long one. They also reject 18 deleted
frequency edges, 18 missing limits and 18 corrupted CPU grids.
The window retains three past positions at decode offsets 6–8.
The full layer retains the absolute prefix.

Eight additional synthetic decodes per installation use head width
128 at offset 4,096, original length 4,096, limit 32,768, integer
theta 10,000 and one GQA layer. Run Llama, Qwen2, Qwen3 and Mistral
with YaRN (factor 8, mscale 1.15 and all-dimension mscale 0.6) and
LongRoPE (short factors 1, long factors 2, inferred ratio). The
first LongRoPE replay exposed an integer versus float serialization
difference in the power base. All eight now pass with the original
scalar spelling.

The [T516](#t516-results) replay on T517 captures passed all 44
graphs again, rejecting the same 352 rotary and 44 SDPA changes.
This adds no new public pins or qualification of Phi-3.5-MoE.
The T516 suites plus `tests/test_phimoe.py` passed 907 tests per
installation. Ruff and full Pyright checks passed.

### T519 design

At `a76b1d1` replay T517 in both installations. Select the passing
decodes with standard key and value ports and a supported
`attention_geometry` result. For each representative replace
the incoming edge and source ID of its present key with the
corresponding value. Round-trip the graph as JSON and restore.
All 73 edits on 58 pins pass. A two-layer Qwen3 control with
window four also accepts stale or swapped sources at saturation.

Extend the existing SDPA walk. Require the same ordered KV
concatenations for attention and storage, before any grouped
head expansion. Full layers retain the whole update. Sliding
layers retain the last window minus one positions. Check both
boundary descriptors and the live edges. Test a missing edge,
a swapped owner, a stale cache and the wrong tail, including
before saturation when full and sliding shapes coincide. Leave
compressed MLA and recurrent state on their own checks.

Run a seeded CPU Qwen3 control with two sequences and mixed
attention. Compare chunks of two, three and two tokens with
fresh full forwards. Continue for three tokens with the stock
cache and the explicit decode wrapper feeding back its own
outputs. Check every logit, retained tensor and pre-step input.
Measure full-prefix equivalence separately. With dynamic NTK
or LongRoPE a new grid can change recomputed earlier keys at
length nine. Retain direct cached-forward evidence and flag
the limitation for these decodes. No new public mode or weights.

### T519 results

Each T513 environment now rejects all 73 key-to-value substitutions
as well as the reverse substitutions, 146 missing edges and 12 changed
slice bounds. The 58 original decodes include 67 full and six sliding
representatives. These are 304 separate edits. MHA, MQA and GQA
controls also reject stale tails and equal-sized cross-layer sources.
The original diagnostic for a mislabeled input key still fires before
the retained-output check.

Run `test_chunked_prefill_and_retained_decode` with seed 518, batch
two and no padding. At lengths 2, 5 and 7, the concatenated chunk
logits and both layers' states match the full forward in all four
cases. At lengths 8, 9 and 10 the explicit wrapper matches the native
continuation at every step, including all four returned tensors.
The oldest sliding position is evicted. The remaining history is
bitwise unchanged.

| CPU control | Largest absolute logit difference from full replay at length 9 |
| --- | ---: |
| Default | 1.79e-7 |
| YaRN | 2.68e-7 |
| Dynamic NTK | 0.00597 |
| Standard LongRoPE | 0.192 |

The table compares all nine accumulated logits positions on synthetic
inputs. The last two controls cross the original limit of eight.
Full replay rotates earlier keys on the new grid. The official direct
forward retains keys computed on the previous grid. A decode warning
now reports that distinction. This experiment does not simulate
higher-level generation policies or quantify pretrained model quality.

Both builds passed 914 cases in the T518 suites, Ruff and Pyright.
Fresh public batches returned 1 as expected. Both summaries and
all 69 passing v1 files matched T517 exactly, with 468 existing
cache edits rejected, six unresolved releases and one access
exclusion per installation.

### T520 design

At `92886fb` the Qwen3.5 multimodal control uses a synthetic MoE
configuration and separate text and vision traces. The two local
public snapshots below both execute the original conditional
generation class on meta with a 4 × 6 patch grid. Inferring the
continuation position from a meta cache raises `Tensor.item()`.
The parent emits concrete positions and a delta on the first
request. Supply the checked next position explicitly on the second.

Pin the original Qwen3.5-2B and Qwen3.5-35B-A3B config bytes in the
test fixtures. Keep this single-image parent probe independent of the
32-report export cohort. Feed 24 BF16 patch rows through the original
tower with official interpolation metadata. Require the merger's six
outputs and the CPU placeholder mask at the live scatter, then follow
that result into the text decoder. Check M-RoPE axes on a rectangular
grid. Require all original linear and full attention calls in order,
with the same cache returned for one additional token. Check each
old state by tensor identity, reads, writes, dtype and shape. Cross-check
fixed bytes and per-token growth with folded text traces. Reject
substituted features, positions, stale or cross-layer states and
missing declarations. No payload data, MTP weights or generation
policy are measured.

### T520 results

Both T513 builds ran the original parent classes from the following
[config pins](../tests/test_upstream.py). The independent component
test now loads both snapshots in place of the synthetic MoE substitute.
The new probe is separate from the causal release batch.

| Parent | Revision | Linear / full | Fixed state bytes | KV bytes per token | Bytes at 9 / 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` | 18 / 6 | 19,759,104 | 12,288 | 19,869,696 / 19,881,984 |
| Qwen/Qwen3.5-35B-A3B | `2508b2437e382c605eb0fc52b83f5545960f6b4a` | 30 / 10 | 64,880,640 | 20,480 | 65,064,960 / 65,085,440 |

Run `verify.qwen35_forward(public_config(name))` on the two
`JOINT_CONFIGS` keys. Each prompt has one opening marker, six
image tokens, one closing marker and one ordinary token. The merger
emits six rows of width 2,048. The three position axes end at five.
The parent reports a delta of −3, so the supplied continuation starts
at six. Both outputs have vocabulary width 248,320.

Each linear layer holds four BF16 convolution positions and an FP32
128 × 128 matrix per value head. With V value heads, the convolution
width is (32 + V) × 128. V is 16 and 32 respectively. Each full
layer adds two BF16 heads of width 256 for both key and value. The
folded text traces agree with the parent cache byte totals. Counts
exclude scalar bookkeeping, allocator overhead and prediction heads.
Both environments used the reference PyTorch kernels.

For each original linear layer separately, skip its recurrent write
on decode. For each full layer set the official attention scale to
zero. Each build rejected 48 skipped writes and 16 altered scales at
the correct layers. Both clean replays agreed. The unit tests also
reject a shifted mask, reversed feature rows, a changed first-block
input, reversed position axes, swapped KV state, a wrong write owner
and missing architecture or schedule evidence.

The first repeated probe revealed that both official config classes
rewrite the nested vision model type in place. The probe now passes
a deep copy. The field comparison preserves both parent declarations
and requires the corresponding effective vision type.
In each build the Rust CLI exported and validated both independent
vision graphs. Python matched the two corrected types with no field
mismatches. The verification and upstream suites passed 594 cases
per build. Ruff and full Pyright checks passed.

### T521 design

At `d09278c` both T513 installations still return ten from
`check_grouped_prefill` after changing the MoE top-k to two and
the PLE sigmoid to negation. This is the expected scope of that
selector check. The [T458](#t458-results) decode control proves
ancestry but cannot distinguish the returned tail from the old tail
by ancestry alone.

Add a joint text check against the original Qwen4-35B-A3B causal
meta model. Reuse `layer_structure`, the indexed selector and the
packed expert checks. Require the actual layer schedule, one-based
PLE IDs and valid edges. Follow the live residual injections into
logits. Bind the lookup, gate, dilated convolution and both updated
histories to their own layer. Require the router, selected banks,
shared SwiGLU and sigmoid gate to consume the same mixed streams.

For history H, batch B and group size G, check B independent writes
at floor(valid history / G) in ceil((H + 1) / G) slots. The score
and returned cache must use the same write. Select the tail at the
difference of the two complete-group counts. At H = 11, 12 and 13
the physical capacity changes 3→3, 3→4 and 4→4. Exercise both batch
one and two. Reject individual source swaps, stale outputs, altered
operations, wrong repetition and missing evidence. Retain the narrow
prefill interface. No new protocol fields, claims about the actual
expert IDs, hash values, or conditional-generation parent.

### T521 results

In both T513 environments, construct `Qwen4MoeForCausalLM` on meta
from the text config of the [T458 pin](#t458-results). Pass that
model before casting and each BF16 operator graph to
`verify.qwen4_hybrid_paths`. The original 40 blocks match the three
folded representatives. Ten indexed blocks use four query heads
and one compressed key head. The second block alone owns the PLE
table, two prior token IDs and nine prior convolution positions.

The unfolded batch-one traces agree with the folded counts. The two
versions place the selector budget on different modules and implement
the score product with matmul and einsum respectively.

| Mode | 5.26.0 nodes | 5.28.0.dev0 nodes | Expert projection MACs |
| --- | ---: | ---: | ---: |
| Eight-token prefill | 31,483 | 31,544 | 9,059,696,640 |
| One token after 12 | 9,583 | 9,634 | 1,132,462,080 |

Each token uses 40 × 3 × 2,048 × (8 × 512 + 512) projection MACs.
Compare the two packed BMM and three shared linear operation costs
with twice their respective MAC counts. Exclude router, shared gate,
PLE projections and all elementwise work. This is a structural count.
The actual selected expert IDs and hash values remain unknown.

For batch two, replay histories 1, 3, 4, 11, 12, 13, 14, 2,047,
2,048 and 2,049. The last three retain a top-k of 512 even as
physical capacity grows. For prefill and decode independently,
change each original router's top-k, each indexer's layer index
and the PLE history owner one at a time. Each build rejected all
102 changes. On the unfolded decode graph, substitute layer 35
for layer 39 at the mask, compression tail, returned keys, shared
gate input and index projection input. Each build rejected all
five substitutions. Clean graphs passed again after restoration.

Run `pytest -q tests/test_upstream.py -k qwen4` to include the
same-shape bigram for trigram substitution that initially escaped
both checks, stale writes, altered arithmetic and missing edges.
Both installations passed 883 tests across the upstream, semantics,
verification and generative cohort suites. Ruff and full Pyright
checks passed. The Rust CLI conformance replay reproduced all 32
reference reports byte for byte and the T513 totals per build.

### T522 design

At `c7dede2` the Gemma 3 inventory reconciles the projector as
6,194,304 parent-only parameters. Neither separate component executes
the image insertion. The local Gemma 3 27B IT cache has a revision
reference without config bytes. Reuse the existing dimension control
and the original `Gemma3ForConditionalGeneration` class. Keep it out
of the pinned release cohort.

Both T513 builds fail at `fast_all` when a meta padding mask is used
to infer the next mask. Call the parent's generation mask builder
on CPU for one left pad, an image between its delimiters, trailing
text and one cached continuation. Check every entry against causal
visibility or membership in the same image block, excluding padding.
For local layers additionally require key > query − window. With a
4,096 window and 4,098 prompt positions, the final query must lose
the first real token only locally. Feed these checked masks to the
original meta parent. Require the vision tower, pooled projection,
live image insertion, both rotary tables and attention masks at their
own layers and retained cache lengths. Exercise altered fusion,
mask entries, same-shape swaps and missing evidence. Check the two
installations separately. No release metrics or pixel values follow
from this dimension control.

### T522 results

Run `verify.gemma3_forward(GEMMA3_CONTROL)` from the upstream tests.
Both T513 builds executed the unmodified task class, with the same
62-layer text and 27-layer vision dimensions used by the parent
inventory. The 896 × 896 image yields 64 × 64 patches. Pooling with
kernel and stride four gives 16 × 16 features. The probe follows
those 256 rows through normalization and the 1,152 × 5,376 projection
to the actual placeholder scatter and the first text block.

| Phase | Visible local entries | Visible full entries | BF16 KV bytes |
| --- | ---: | ---: | ---: |
| Prompt of 4,098 positions | 8,427,392 | 8,427,393 | 2,080,112,640 |
| One cached text token | 4,096 | 4,098 | 2,080,194,560 |

Mask counts are per head and per layer. The leading pad is hidden.
The full prompt allows 4,097 × 4,098 / 2 causal entries and
256 × 255 / 2 future image entries. Local attention removes just
the first real key for the last prompt query. All 52 sliding layers
retain 4,095 columns. The ten global layers grow by one column of
two BF16 tensors with 16 heads of width 128, adding 81,920 bytes.
The sizes describe meta tensors. No KV payload is allocated.

The probe checks the selected rotary objects at the attention modules,
and the live mask, query work, KV length and scale at SDPA. Both builds
rejected reversing the mask inside each of 62 original attention calls
individually. Replacing 1/√256 with 1/√128 at decode layers 0, 5,
59 and 61 failed at the correct calls. Both clean runs agreed after
restoration. Tests also exercise a two-layer global-first control,
skipped normalization, changed image order, an incorrect local boundary,
missing declarations, and a swapped or stale same-size cache view.
The CPU mask comparison is bounded to a 4,096-position window.
This dimension-based result does not authenticate a repository
snapshot, measure image preprocessing or check logit values.
Both builds passed 611 upstream and verification cases, Ruff and
full Pyright checks.

### T523 design

At `f811055` the Scout component inventory excludes the 20,971,520
parameter projection. Reuse its dimension control with the original
`Llama4ForConditionalGeneration`. The local Hugging Face cache lacks
the config bytes for the original release. Both builds run the parent
and return all 48 router logits on two single-tile images and one
continuation. The tower produces two sets of 144 rows. The original
router selects one of 16 logits, then the eager reference scales
the repeated inputs and runs both matrix products across all banks.

Check image order at the live flatten, placeholder mask and scatter.
Keep two ordinary tokens between the delimited images. Require the
fused streams to reach the decoder and trace each local router,
shared path, two packed products and residual back to the same
tokens in both modes. Check the router outputs returned by the
parent. Distinguish the selection count from the executed bank rows.
Reject a swapped image, shifted mask, changed router operands, stale
expert inputs or missing branch. This checks the original framework
path with synthetic inputs, without asserting the actual winning
indices or the behavior of a different serving kernel.

### T523 results

Both T513 builds completed `verify.scout_forward(SCOUT_CONTROL)`
using the original conditional generation class and the inventory's
dimensions. Two 336 × 336 meta images each produce 24 × 24 patches
and 144 adapter rows of width 4,096 after the half-ratio shuffle.
The parent projects each row to width 5,120 and flattens the images
in order. The CPU placeholder check fixes the two physical spans
at [2, 146) and [150, 294). Only those 288 positions receive the
projected rows. The 296-token prompt and a single continuation both
return the final logits at width 202,048.

| Mode | Layers | Top-1 slots | Rows per packed product |
| --- | ---: | ---: | ---: |
| Prompt | 48 | 14,208 | 227,328 |
| Decode | 48 | 48 | 768 |

For each layer, the 16-way router scatters the selected logit over
negative infinity, then applies sigmoid in FP32. The result scales
the repeated inputs before the two batched matrix products. The
checks require the layer's own gate, up and down weights, the shared
SwiGLU, sum over the expert axis, residual and returned router logits.
For T tokens the two products each execute 48 × 16 × T rows, including
rows whose inputs are zeroed by routing. This differs from counting
48 × T chosen slots. No expert identities are inferred from meta data.

In each installation reverse the shared expert input in a single
layer during prefill. Repeat on the routed expert input during decode.
All 96 edits failed at the correct original layers and both restored
runs passed. Run `pytest -q tests/test_upstream.py -k scout` for
the full-dimension probe and the smaller depth controls, including
swapped tiles, shifted placeholders, substituted scores and reversed
logit ownership. These are synthetic controls. The probe omits the
processor, tiling policy, real image values and sampling.
The upstream and verification suites passed 628 cases per installation.
Ruff and both full Pyright runs passed.

### T524 design

At `cab02bc` the joint test stops at Qwen2.5-Omni text logits. The
Qwen3-Omni calibration fixture covers the Thinker alone. In both T513
builds a pinned Qwen3-Omni Talker prompt containing audio hits
`self.config.audio_config.n_window` in the shared RoPE helper.
The released Talker config has no such child. Keep this native failure
visible. Exercise the subsequent stages separately using explicit
positions checked against the Thinker helper for the same IDs.

* Pin the cached Instruct parent outside the export cohort. Run its
  original BF16 meta modules on 24 image patches and 101 mel frames.
  Check both scatters into 34 tokens, hidden layer 24, two cached
  steps, the user projections and the nine-slot assistant prefix.
* Follow three forced Talker frames through the official continuation
  helper. Run the five-layer predictor with a fresh cache per frame
  and 15 ordered output heads. Check the previous final state, code
  embeddings, remaining text, end marker, padding and each KV append.
* Use distinct CPU IDs for the known codebook rows and a three-step
  causal mask. Follow the 16 code streams to Code2Wav. Each decoder
  transposed convolution with kernel 2r and stride r crops r samples
  from each end, giving (length − 1) × r. Starting with 3 × 2 × 2
  gives 88, 435, 1736 and 5205 samples. Reject absent config, wrong
  layer, masks, state, group order or waveform source. Expose the
  assisted path separately from native generation and sampling.

### T524 results

Use `python -m pytest -q tests/test_audio.py -k qwen3_omni` with
the [Instruct parent](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/26291f793822fb6be9555850f06dfe95f2d7e695/config.json).
The fixture retains the original bytes with SHA-256
`eab5093d47807aaf894119506b238b2b1cee70d08456e894fee9a012d88f2e0d`.
Both T513 installations reproduced the missing Talker audio config
on the native position call. The [probe](../src/llm_dag_tracer/qwen_omni.py)
returns `native_position_error="talker_config.audio_config"` and
`automatic_generation=False`. The shared Thinker calculation for the
Talker IDs matches the independent grid exactly. Only this explicit
continuation uses the resulting positions and delta of −3.

| Stage | Layers | Checked sequence or output |
| --- | ---: | --- |
| Thinker | 48 | Image [4,10), audio [13,27), 34 → 36 physical slots, logical continuation 31, 32 |
| Talker | 20 | 31 user and 9 assistant slots, 40 → 43, logical continuation 37, 38, 39 |
| Predictor | 5 | Cache grows from 2 to 16 per frame, 15 heads per frame |
| Code2Wav transformer | 8 | [1,16,3] codes reach the decoder and [1,1,5205] clamped output |

The official user projection reads the multimodal rows of Thinker
state 24 and the other rows of state 0. Two forced text steps supply
the first assistant token and one more text embedding. The three
Talker continuations consume that embedding, EOS and padding in
order. The predictor's token-selection loop uses forced IDs 1–48,
including each frame's initial code. It calls all original prediction
forwards inside Talker input preparation. Boolean indices stay on CPU.
Code2Wav uses explicit code offsets and a three-slot causal mask.
This checks interfaces and provenance on BF16 meta. No raw media,
sampling, numerical audio, cross-chunk continuity or strict upgrade.

Three new-source K/V swaps passed the first history-only comparison.
Both builds now reject them. In a separate sweep, swap the returned
key and value in one cache layer at each step, check the error at that
layer and restore the pair. All 144 Thinker, 80 Talker and 225
predictor edits failed per build. The restored controls passed.
Reversing trailing text, the codebook mean or the final chunk initially
escaped shape checks. Each now fails at its consumer.

Audio and upstream tests passed 235 cases with nine existing codec
warnings per build before the last K/V addition. The final Omni
selection passed 69 tests per build, including all 25 new tests.
Ruff and full Pyright passed on both installations.

### T525 design

At `9d7ea86`, T504 checks Qwen2.5-VL integer ticks. The T524
Instruct Thinker retains fractional time. With 13 positions per
second, a half-second interval adds 6.5. Rounding to integers
changes the following text and cached step without changing any
tensor shape. A two-row trial gave next positions 20.5 and 16.5
on both builds.

Extend the pinned Thinker checks to two different orders of images
and videos with ten left pads in row one. Enumerate the three axes
per frame independently from the generation helper. Verify that the
text lane counts active tokens, and check the row-specific delta,
next position and actual rotary input. Follow the two tower calls,
equal-sized split order, both scatters and all three DeepStack
placements through the decoder. Test swapped same-area images,
cross-row video, wrong scale, padding, missing projections and a
lost fractional continuation. Keep raw processing, audio and
learned values outside this batch probe.

### T525 results

On the T524 Instruct pin with both T513 installations the two
BF16 meta Thinker prompts produced logits [2,31,152064] and
[2,1,152064]. The 48 layers appended to 31 physical slots per
row including padding. The probe keeps CPU grids, time and
placeholder masks and uses eager text attention.

| Row | Left pad | Image spans | Video span | Time coordinates | Delta | Next |
| --- | ---: | --- | --- | --- | ---: | ---: |
| 0 | 0 | [1,7), [23,29) | [9,21) | 6, 12.5 | −10.5 | 20.5 |
| 1 | 10 | [25,29) | [11,23) | 1, 4.25, 7.5 | −4.5 | 16.5 |

The first two images have 2 × 3 and 3 × 2 merged grids.
The third has 1 × 4. The two videos have 2 × 3 × 2 and 3 × 2 × 2
merged grids, both yielding 12 rows. All 64 image and 96 video
patches use the original tower. The verifier binds split offsets
and source objects separately for the main output and each
DeepStack level. It follows the six assignments to 40 joint
visual slots and the three indexed residual additions into the
next layers. Bypassing the addition or reversing its input or
output initially passed a decoder-entry check. All now fail.

Run `python -m pytest -q tests/test_audio.py -k qwen3_omni_batched`.
The 15 tests include dropped fractional time and an exchanged
rotary batch. This covers the inputs to the rotary operation,
the model's cache and tensor shapes. It excludes numerical logits,
raw frame processing and speech. Both installations passed the full
audio suite with 94 tests and nine existing codec warnings.
Ruff and full Pyright passed.

### T526 design

At `6b6f21b`, `wan_video` uses a default one-step UniPC scheduler.
The pinned official scheduler configs for
[1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers/blob/0fad780a534b6463e45facd96134c9f345acfa5b/scheduler/scheduler_config.json)
and [14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers/blob/38ec498cb3208fb688890f8cc7e94ede2cbd7f68/scheduler/scheduler_config.json)
were retrieved as JSON only and have identical SHA-256
`3fed2abbd9bbc301a74db01947198057ec5049808910dccab320925bf27bea6e`.
They specify flow prediction with shift 3 and order 2. The T367
FLUX scheduler file remains inaccessible at its pin (HTTP 401).
Keep that distinct synthetic control unchanged.

* Retain one exact fixture shared by both Wan pins. Require the
  supplied config and compare its values with the instantiated
  scheduler. No default fallback. Use three synthetic inference
  steps to exercise orders 1, 2, 1. Compare shifted flow sigmas,
  integer time IDs, current sample, prediction, converted history,
  predictor and corrector handoffs. Repeat every attention check.
* Require the third result at the actual VAE input and check all
  16 channel scales and means before the existing chunk checks.
  Keep layer depth distinct from total calls.
* Mutate individual settings, swap equal-shaped tensor sources and
  skip corrections. Include an independent CPU control with fixed
  synthetic predictions. Replay the optional generation tests in
  both builds. No changes to public protocol scoring.

### T526 results

The [Wan replay](../src/llm_dag_tracer/generation.py) now requires
`scheduler/scheduler_config.json`. The [fixture](../tests/fixtures/upstream/wan2.1-unipc.json)
preserves both T526 pins' exact bytes. The 1.3B and 14B runs used
Diffusers 0.43.0 with the recorded flow prediction, shift 3,
`bh2`, order 2 and zero terminal sigma. The choice of **three**
inference steps is a test control. It gives the following schedule
for both snapshots.

| Step | Time ID | Sigma (FP32) | Predictor order | Corrector order |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 999 | 0.99999899 | 1 | — |
| 1 | 857 | 0.85732651 | 2 | 1 |
| 2 | 600 | 0.60071945 | 1 | 2 |

For i = 0, 1, 2 start at u = 1 − 0.999i / 3 and shift to
3u / (1 + 2u). Subtract 10⁻⁶ from the first sigma before computing
the three integer times. Append zero solely for the final transition.
An independent CPU three-vector control uses the explicit two-variable
solution of the corrector system. All three predictions and stored
corrected samples matched within 5 × 10⁻⁷ absolute tolerance.

The BF16 transformer consumes the prior FP32 sample and supplies
the prediction for the current time. Follow their subtraction after
scaling the prediction by the selected sigma. A base-only check
missed a skipped correction. An order-counter check missed an
actual downgrade to first order and transiently lost history in
both second-order calls. The new checks follow the residual and
the difference between the two converted outputs. Require the
last result at the VAE through per-channel reciprocal standard
deviation, division and mean addition, then the T507 chunk checks.

At 64 × 96, 1.3B made 90 self-attention calls over 30 blocks and
14B made 120 over 40. Requests for 4 and 9 frames on 1.3B gave
5 and 9 frames. The 14B request for 8 gave 9. The pipeline used
synthetic text features and latents, no guidance branch and no
learned values. The synthetic T506 FLUX schedule is unchanged.

Both T513 installations passed 203 cases in
`python -m pytest -q tests/generation_components.py tests/test_diffusers.py tests/test_semantics.py`.
The three existing audio export warnings remain. Using flow sigmas
avoids the previous 12 UniPC NumPy warnings without filtering them.
Ruff and both full Pyright runs passed.

### T527 design

At `37d82f9` both builds reject the pinned `deepseek_v41` root in
AutoConfig before task selection. The CPU address check starts with
compressed IDs. The draft graph checks the three input taps but only
requires some dependency on the projection at the logits output.

* Read the [pinned tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer.json)
  locally. Bind the bytes before decoding every ID, including added
  tokens. Check first-occurrence assignment, space runs, partial UTF-8,
  accent and case aliases, cardinality, ordered map digest and mapped
  pad against the [author rule](#t307-text-backbone-routing-and-engram).
  Replay the image barrier and split decode with these IDs. Keep the
  low-level synthetic input API and default offline run independent of
  this 6 MB file.
* Trace the five greedy DSpark steps from the seed through each
  previous-token lookup, positional logit slice, bias, decision and
  confidence feature. Reject same-shape substitutions and missing
  edges. Keep these component checks separate from parent execution.

### T527 results

Both T526 installations initially failed the missing map and accepted a
changed DSpark logit slice. Both now pass 132 V4.1 tests, Ruff and full
Pyright. Each [native example](../examples/verify_deepseek_v41.py)
matched the T498 summary and three Model Evidence files byte for byte.

* The pinned tokenizer SHA-256 was
  `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`.
  Using tokenizers 0.23.3, the raw backend returned 128,000 base IDs,
  129,280 with additions and 1,484 replacement-character decodes.
  The author and [MLX-VLM rule](#t480-results) gave 99,092 keys with
  pad 2. SHA-256 of unsigned little-endian 32-bit IDs in raw order was
  `c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481`.
  Changing a byte, exchanging IDs 97 and 98, dropping the last entry
  or declaring only the base vocabulary failed. The small offline test
  uses a separate byte-fallback vocabulary. The full tokenizer is an
  optional local input to the [README example](../README.md).
* Used the 214-position [T498 prompt](#t498-results), then the four
  raw text IDs 455, 39922, 97 and 98. All 217 split steps with up to
  three preceding positions matched the full rows. Both layers and
  all image barriers agreed. The 218 × 2 × 24 row numbers in the same
  encoding gave SHA-256
  `8d4a754ee57d6d3fb415d1394d2f2d35c8ff8aa196ac5f5f2d377884c0acbc52`.
  No learned table values were read.
* The local greedy [draft path](#t309-dspark-speculative-forward)
  rejected 25 single-port substitutions, five zero coefficients and
  a missing confidence feature edge. Neither build recognized
  `deepseek_v41` at revision `314113f8a7dadb388215396ba5fbee2c610a04d6`
  with [the locked config digest](../tests/fixtures/generative-pins.json).
  Neither prefill nor decode reached `DeepseekV41ForCausalLM`.
  Strict coverage remains 69/75.

### T528 design

At `0c5c1ce` changing the built-in generation threshold to 4,095
or removing its value still yields 1,957 inventory rows. Zeroing the
live short frequency buffer also passes specialization because its
reference creates a fresh module. Both builds fail pure meta execution
at the data-dependent scalar decision in the built-in rotary forward.

1. Reject invalid literal limits before normalization and compare the
   effective generation and rotary limits, including the config used by
   the actual rotary module. Check materialized short and cached long
   grids before specialization. Keep meta shapes separate from CPU values.
2. Follow prepared inputs through the full built-in 32-layer model at
   lengths 4,095–4,098. Run only its weightless rotary module on CPU
   with explicit positions. Check cache identity, ownership, lengths,
   logits shape and actual BF16 rotations against both published tables.
   Exercise original class rejection at both target lengths in both modes.
   Retain separate conclusions for the Microsoft source, built-in control
   and direct cached trace.

### T528 results

Rechecked the [Microsoft source digest](#t313-results) for
`43688451b462a3351d8580625ebe1931adb3986d`, all 14 port digests and
the [original configuration](../tests/fixtures/generative-expansion.json)
with SHA-256
`0b7d26ba176054d43f2b47012ec7cb01868ae7078693757f940e90c13e5bae15`.
Both builds still reject `PhiMoEForCausalLM` for prefill and decode
at lengths 4,095, 4,096 and 4,097. The 17-shard, 1,957-tensor
comparison uses `PhimoeForCausalLM`. The two names remain distinct.

Six new cases failed initially. A seventh exposed an unclassified
exception for a missing active buffer. The checks reject conflicting
limits, non-integer positions, a detached rotary config, invalid
buffer shapes and corrupted materialized source grids. A previously
used, valid module can now be specialized again. Meta buffers only
establish shape and dtype.

The [built-in control](../tests/test_phimoe.py) used explicit positions
with the weightless native rotary module on CPU. It passed BF16 phase
shapes back to meta attention. Each full call returned one logit row
of width 32,064 and 64 distinct K/V storages across the 32 layers,
each shaped `[1, 8, length, 128]`. The table counts differing BF16
entries against the independent [author formula](#t314-results) in
each of cosine and sine. Both T526 environments gave identical counts.

| Length | Prepared tokens | Cache | Selected buffer | Cosine differences | Sine differences |
| ---: | ---: | --- | --- | ---: | ---: |
| 4,095 | 4,095 | new | short | 0 / 524,160 | 0 / 524,160 |
| 4,096 | 1 | append | short | 0 / 128 | 0 / 128 |
| 4,097 | 4,097 | rebuild | long | 472,640 / 524,416 | 498,652 / 524,416 |
| 4,098 | 1 | append | long | 120 / 128 | 122 / 128 |

The emitted rotations match the short grid throughout. Both release
magnitudes happen to coincide. The separate unequal-magnitude control
retains the long magnitude after crossing. No remote implementation
or learned values were used. The original task remains unresolved.

Both builds passed 165 PhiMoE and sharded-header cases. After the
active-buffer guard, all 56 PhiMoE cases, Ruff and full Pyright
passed again.

### T529 design

At `4452c51` both T500 sets of four OpenELM graphs accept 266
coordinated width changes. Doubling a head axis and halving the
64-channel axis leaves each element count and adjacent edge consistent.
This passes at 76 normalized Q/K outputs, 38 rotated K outputs, 38
attention transposes and 114 past or present cache slots. The same
38 edits at rotated Q already fail. Removing 38 V expansion edges
and 19 V append edges also passes because the checker reads their
descriptors without traversing the edges.

Bind the normalized, rotated, cached and merged tensors to the layer's
release profile. Require a unique live V port from the split through
the cache and grouped expansion. Test both modes and the three folded
profiles, retaining the original root mapping check and separate local
task identity. Recheck the two Apple files and eight port digests
and compare the native evidence against T500.

### T529 results

At `apple/OpenELM-270M` revision
`e2b9003235d55a404567faf06e74883081c65e65`, both [Apple source files](#t320-results)
and all eight [port files](../tests/fixtures/upstream/openelm-270m/ports.sha256)
matched their digests. Config SHA-256 was
`5b3dc45252114c1917555f89b0870000b5741d4a022c747a6861e8c296b279df`.
Both original mappings matched their declarations. AutoConfig still
required custom code on both installations. Neither mode reached
`OpenELMForCausalLM`. The 130-tensor match and the following evidence
remain local controls.

Both installations initially failed all four new cases. On full
and folded captures, the three profiles have 12/3, 16/4 and 20/5
query/KV heads for 5, 7 and 4 layers. K and V retain their own widths
before fourfold expansion. All 304 single width changes and 57 removed
edges now fail, including the 323 previously accepted edits. Replaying
the same edits on deserialized T500 graphs gave the same counts.
The checks cover prefill length 8 and one decode token after 13 cached
tokens. Folded diagnostics distinguish the traced index from its
original positions.

Each [native replay](../examples/verify_openelm.py) reproduced the
T500 summary, Model Evidence file and four graphs byte for byte.
The cache still totals 32,256 bytes per token.

Both builds passed 102 OpenELM tests, Ruff and full Pyright.

### T530 design

The T529 hosts are Darwin arm64 without CUDA, Triton or
`mlstm_kernels`. Both Transformers builds reject the three requested
kernel names individually. The [original state contract](#t364-results)
remains reviewable, including the in-place writes in NX-AI's
`xLSTMLargeBlockStack.forward`. The native cache is a separate control.

At `c66f7a7`, replace just one axis at block 31 by an expanded singleton.
All nine nontrivial C, n and m axes at batch two still report 268,961,792
bytes. The largest replacement uses only 16,384 bytes to represent an
8,388,608-byte C state. An in-place update cannot store independent
values there. Check the compact FP32 native allocation, then observe
every block's input and each in-place write at 63 + 1 + 65 tokens.
Use a CPU position counter with meta projections. Keep pinned Triton
and native execution status separate and retain the numerical CPU
controls.

### T530 results

Rechecked both NX-AI sources and the [ten pinned references](#t364-results).
The [original revision and config digest](#t364-results) matched.
Neither installation accepted the requested chunk, sequence or step
selector. CUDA was unavailable and no Triton or `mlstm_kernels`
installation was present. No requested kernel executed. Retest on a
CUDA installation with the pinned NX-AI implementation and all three
selectors available. The report retains `requested_backend_verified=false`.

Both native builds failed the new allocation test before the change.
All nine broadcasts and three oversized backing allocations now fail.
The native FP32 cache allocates 134,480,896 bytes per sequence and
stores the position separately. At batch two all 96 original state
objects persisted across 63 + 1 + 65 tokens. Backend hooks checked
each input owner. A Torch dispatch observer matched each of 288
in-place writes with the exact state returned by its backend. Giving
block 31 the same-shaped block-zero C, n or m result instead failed
at the copy in each case. The CPU counter advanced to 63, 64 and 129.
These are meta storage and transfer checks. Numerical comparisons
remain the separate [native and padded CPU controls](#t501-results).

Both builds passed 57 xLSTM tests, Ruff and full Pyright. Native
examples reproduced the T501 summary, Model Evidence and prefill
graph. The decode graphs differed only in source line numbers.

### T531 design

Both T530 parents check `config.json` and run a local Pillow recipe,
but the paired example never reads the release processor. At
`2578ef2` a concrete ID of 129,280 outside the embedding table still
produces meta logits on each build. The [OCR processor](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/processor_config.json)
and the [SVG processor](https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/processor_config.json)
are byte-identical. Store one shared fixture. Bind its digest, class,
normalization, image token and candidate resolution to the selected
parent and revision. Compare patch and compression strides with live
SAM modules and derive the number of image slots for this recipe.
Separate the 1,024 declaration from the SVG canvas. Reject invalid
concrete IDs before embedding. Preserve the existing local graphs
and keep processor declarations separate from the author task class.

### T531 results

The two pinned processor files have identical SHA-256
`0fe7ba9aa6b967a90e4af40d43c8030cbdd3dbcfbb387b8907625d5e54f0dbbe`.
The [paired example](../examples/verify_deepseek_ocr.py) checks a
[single shared copy](../tests/fixtures/upstream/deepseek-ocr-processor.json)
against each parent. Both declare DeepseekVLV2Processor, 1,024 square,
patch 16 and compression 4. The live projection and two downsamplers
match these strides. Normalization is enabled with mean and standard
deviation 0.5 in all three channels. The OCR canvas uses 273 slots.
The separate 2,048 SVG recipe uses 1,057. Horizontal and vertical
two-tile controls use 483 and 493 respectively.

All eight new cases first failed. Both builds then passed 91 OCR/SVG
tests, Ruff and Pyright. Changes and omissions of eight fields,
a changed revision, a changed byte, a missing file, all three stride
changes and a wrong slot count failed. Concrete IDs outside the
129,280-row table now fail on entry. The two native evidence documents
and decode graphs matched T503 byte for byte. Only source locations
changed in prefill and only the processor field was added to the summaries.

The pinned [OCR and SVG configs](#t482-results) still require custom
code on 5.26.0 and stop at the unrecognized `vision` subconfig on
5.28.0.dev0. Neither repository returned a separate
`preprocessor_config.json` or `generation_config.json` at these pins
(HTTP 404). These checks use the declared settings and a local
processor, with no original parent or remote code execution.

### T532 design

At `16affb9` both local parents always insert image features between
two pairs of text tokens. The pinned [Baidu example](https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/README.md)
instead uses one BOS, the image and two text IDs. The [OCR example](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/README.md)
uses one BOS and four suffix IDs after trimming. The author's plain
template adds no separators. Both pinned tokenizers assign the same
image ID but encode the SVG closing tag differently.

Keep the four-token scenario for regression. Add a release-prompt
path for the paired example using the recorded text IDs. Verify
them with each original tokenizer as an optional local file. Require
the exact mask bounds and concrete text positions, trace the last
image row and separator through the primary local replay, then
continue through the first two decode positions. Reject a swapped
tokenizer, shifted span, altered suffix and a one-position cache gap.
Keep template source checks, actual tokenization and forced token
continuation distinct from original class execution and generation.

### T532 results

The two pinned plain templates have the same SHA-256
`ec7b6ce89bcda643de1f43269ffa66a7b2e65dc3ed30e427958f776546b4ba03`.
Source review showed that trimming removes the final space from the
OCR prompt and keeps the space after the SVG image marker.
Using `tokenizers` 0.23.3 on the original JSON files gave the following
results with automatic special tokens disabled. Each local replay
prepends BOS 0 and expands marker 128815.

| Release | tokenizer.json SHA-256 | Text after image | Image positions, end exclusive | Prefill |
| --- | --- | --- | --- | ---: |
| [OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/tokenizer.json) | `a02f8fd5228c90256bb4f6554c34a579d48f909e5beb232dc4afad870b55a8b4` | 201, 21431, 126041, 16 | [1, 274) | 278 |
| [SVG](https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/tokenizer.json) | `1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad` | 125430, 28 | [1, 1058) | 1060 |

Both files expose 128,827 IDs including additions. The output tables
have 129,280 rows. OCR encodes `</svg>` as 1718, 63865, 32 and SVG as
127986. Swapped files, an extra byte and empty input all failed on
both builds. The [paired example](../examples/verify_deepseek_ocr.py)
produced byte-identical graphs and native Model Evidence with local
tokenizers and recorded IDs on each build. Only the prompt source
and tokenizer digest differed in the summaries. Both inventories
still matched 2,710 tensors each.

Both new tests failed before the change. Changes to BOS, either end
of the image span, a suffix ID, either mask bound or the decode
offset now fail. With a synthetic white image and forced IDs 4 and 5,
the 24 BF16 cache tensors grew to 280 or 1,062 positions at 61,440
bytes per token. Both builds passed 93 OCR/SVG tests, Ruff and Pyright.
The [original configuration blockers](#t531-results) remain. Neither
author task ran. The meta tensors show cache shapes and connections
only. No weights, remote code or generated text were used.

### T533 design

At `9643fb3`, bind the two T513 batches to the original revisions
and config bytes and call the Python comparator directly. On each
installation 53 zero fixed sizes, 16 growth vectors containing zero
and six zero totals in each unit still matched after replacing zero
with JSON false. All 12 declared schedules accepted false for the
first index. Python equates booleans with integers. In all seven
explicit rotary settings, changing one setting and deleting a second
produced unknown, masking the contradiction in non-strict evaluation.

Require integer cache counts, owner IDs and layer indices, including
the indexed cache. Keep numeric equivalence for valid rotary settings
and normalization epsilon. Check each present rotary value even when
a sibling is missing, preserving unknown for missing evidence alone.
Recount direct declaration checks, cache layouts and supplemental
framework checks separately on both installations. Retain the T513
17-field denominator and the distinction between native validation
and the independently callable Python comparator.

### T533 results

Both builds first failed eight controls, including the Qwen3 Next
and LFM2 hybrid schedules, folded and unfolded indexed caches,
nested RoPE settings and LongRoPE. After the fix both passed 471
verification tests, Ruff and Pyright. On the original 69 public
decode reports per build, the Python comparator rejected all 81
false-for-zero cache edits, 12 changed layer indices and seven mixed
RoPE changes. For the latter, change the first declared setting and
remove the second from the observation. Removing a setting alone
still yields unknown. These mutations bypass the native schema gate
to exercise Python directly.

| Public declaration or decode check | Matching reports | Denominator |
| --- | ---: | ---: |
| Normalization epsilon | 67 | 69 |
| Rotary base | 58 | 69 |
| Explicit rotary settings | 7 | 69 |
| Explicit layer schedule | 12 | 69 |
| Ordered inputs, outputs and storage, each | 68 | 68 |
| Indexed cache | 1 | 1 |

The [complete mutation scorecards](#t466-results) matched T513 byte
for byte in both environments. These include the reference components
and count three different sources of coverage separately.

| Field | Raw matches | Framework matches | Verified inactive | Components |
| --- | ---: | ---: | ---: | ---: |
| Rotary base | 67 | 6 | 25 | 98 |
| Normalization epsilon | 90 | 8 | 0 | 98 |
| Layer schedule | 14 | 84 | 0 | 98 |

All 13 heterogeneous explicit schedules rejected reordering. The
remaining explicit schedule is homogeneous. Cache and rotary settings
are separate controls outside the 1,659/1,666 score. The seven context
limits remain unknown. No protocol changes were needed.

### T534 design

At `c714cd5`, the T513 paired reports include predictor buffers
and scales in both `mtp.storage_bytes` and the corresponding whole
archive totals. Summing these values double counts 2,810,080 bytes
on DeepSeek V3 and R1 each and 2,813,376 on V3.2. Four releases also
store a second copy of a tied parameter. An alias count alone cannot
measure physical duplication.

For complete tensor matches, expose an additive breakdown in the
Python comparison. Count unique parameter bytes and stored alias
bytes from individual spans. Separate verified predictor parameters,
leaving all scales and buffers in their whole-archive buckets. Preserve
the historical inclusive measurements and every inventory status.
Report no partition for incomplete comparisons. Test stored and omitted
aliases, FP8, a BF16 predictor and missing or conflicting tensor data.
Reconcile both sets of 66 paired headers against T513 without changing
the portable documents.

### T534 results

Both builds initially failed five cases. Each then passed 620
verification, archive and shard tests, Ruff and Pyright. Replaying
all [T513 pairs](#t513-results) with graphs gave identical results
after removing only `storage_bytes_by_role`. All 65 complete tensor
matches sum exactly to the observed storage and to the dtype totals.
The three FP8 index conflicts are among these 65. SmolLM-135M remains
a dtype mismatch with an unknown partition. Three unavailable archives
stay outside the 66 paired comparisons.

Of the 65, 27 have logical aliases and only four store extra copies.
Qwen3 0.6B, Qwen3 1.7B, Granite 3.0 1B A400M and Falcon 40B store
311,164,928, 622,329,856, 201,326,592 and 1,065,353,216 additional
bytes respectively. Zamba's reused transformer contributes no extra
stored copies.

| Release | Decoder parameter bytes | Predictor parameter bytes | All buffer bytes | All scale bytes |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 Next | 159,348,782,592 | 3,300,942,848 | 0 | 0 |
| DeepSeek V3 and R1, each | 672,987,199,488 | 15,421,417,472 | 60,416 | 166,161,984 |
| DeepSeek V3.2 | 673,868,768,256 | 15,435,912,192 | 60,416 | 166,366,336 |

`compare_header` classifies supplied aliases, buffers and scales.
`verify_sources` further separates predictor parameter bytes when
its architecture and storage checks establish the predictor. Both
preserve physical storage totals. No additional execution or generated
tokens are inferred from the headers.

### T535 design

At `abf4786`, the standalone operator census checks that both packed
matrix products use a common index reshape. Across the T513 captures
it accepts 270 edits on each installation. For each of 45 pairs,
redirect the reshape to values, remove the source, change the top-k
axis or k, alter its repeat count or substitute another layer's gate.
Full model routing checks are separate and do not run in this census.

Require index port 1 of the local top-k on the expert axis with
consistent repeats, dtype and dimensions. For each independent bank
and T tokens, bound distinct visits by k and min(T × k, n). Count
the same expert index in different layers separately. Use the verified
matrices to bound the routed parameter union. Test repeated, overlapping
and disjoint selections on actual CPU gates and a one-token path.
Keep both bounds separate from observations, BMM FLOPs and conditional
Softplus and scatter work. Compare all paths with T513.

The first full census also failed the 32-report input check in both
installations. The Qwen3 Omni Thinker probe from T524 shares the
speech export list, but does not supply a Whisper encoder/decoder
pair. Move that pin to the joint inputs, preserve all its independent
checks and require the exact speech pair set. Keep the original
reference denominator.

### T535 results

Both builds first failed the five expert tests and the cohort
membership check. Following the fix, 241 operator, cohort and joint
input cases passed on each, including both Qwen3 Omni primary checks.
Ruff and both full Pyright checks passed. All 270 top-k edits now
fail. In the two-layer CPU Qwen3 MoE control, four tokens and top two
produced 16 assignments and 49,152 matrix FLOPs. The observed union
ranged from four to eight layer-specific experts with 1,536 elements
each. The one-token control has equal bounds but no observed IDs.

Replayed [the census](../tests/operator_gaps.py) on the 101 T513
reports in each installation. All 179 paths and both conditional
categories matched T513 exactly after removing only the new bounds.
Compared each of the 36 public rows to the full model inventory.
Qwen4 adds one separate reference prefill. The sums below are across
paths, not a single model's memory requirement.

| Mode | Paths with expert products | Assignments | Distinct layer-specific experts | Routed parameter union |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 19 | 48,032 | 6,004–46,560 | 169,645,965,312–1,175,571,136,512 |
| Decode | 18 | 5,684 | 5,684–5,684 | 168,639,332,352–168,639,332,352 |

The 327 Softplus and five conditional scatter sites retain the
[T512 limits](#t512-results). No conditional counts or additional
matrix work were added to recorded FLOPs.

### T536 design

At `b7f32ad` the default warning gate omits the pinned generator
suite. Running that file directly through pytest skips the warning
gate. The T513 review counted 19 default warnings, plus 12 optional
UniPC warnings before T526. The gate also accepts the same message
from an unrelated file at an approved test and gives no summary for
reviewed causes.

Add one opt-in offline run of the default tests and the pinned
generator file. Keep default CI independent of the local Hub cache.
Check the reporting file as well as the exact category, message,
test and frequency cap. Print per-test counts for export assignments
and legacy weight normalization. Treat an unexpected origin or
return of the optional warnings as a failure. Check collection,
exit codes and both environments with no warning filters.

### T536 results

Use `python tests/check_warnings.py --with-generation -q -rs` with
the pinned local snapshots. Both installations collected 2,088
default cases plus 77 optional cases. Passing a directory and the
optional filename together initially collected only the defaults.
The opt-in flag now enables offline mode and extends pytest's file
patterns. Removing the file causes a nonzero exit. The normal CI
command keeps its original scope.

After initial failures, both builds passed four guard tests and a
targeted replay of the 77 generator cases plus all eight tests with
reviewed warnings. Ruff and both full Pyright runs passed. There
were no generator warnings, including on the new Wan flow controls.
The remaining 19 all came from the eight default cases. The
[guard](../tests/check_warnings.py) checks the reporting basename
and prints counts for each test and cause. The 18 tensor assignments
were reported through `contextlib.py` and the one legacy weight
normalization warning through `weight_norm.py`. Assignment totals
were nine in audio, six in calibration, two in Diffusers and one
in the meta loader. The normalization warning came from the same
Diffusers test. A wrong reporting file, changed path, additional
copy or new generator warning failed. No warning was suppressed.

### T537 acceptance plan

Qualify `88bff2d` on the two T513 installations. Run the combined
offline suites, check test counts and compare warning causes with
T536. Rebuild the native CLIs. Run the locked Rust CLI, standalone
evidence and reader tests, format, Clippy, wasm32, Ruff and Pyright.
Re-export all reference and public reports to new directories.
Compare identities, stage counts, bytes and readers with T513.
Replay the field and cache controls, paired layouts, conditional work
and expert bounds with the new captures. Preserve original failures
and investigate changes without changing the evidence thresholds.

### T537 results

Replayed `88bff2d` on CPython 3.12.9, PyTorch 2.15.0, locked
Transformers 5.26.0 and the local 5.28.0.dev0 checkout at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Results below are per
installation except for the standalone Rust checks.

| Offline comparison | Result against [T513](#t513-results) |
| --- | --- |
| Combined Python suite | 2,165 passed, including 77 optional cases |
| Warning review | 19 default warnings on eight tests, zero optional warnings |
| Native exports | All 32 reference and 69 public documents identical byte for byte |
| Dense decoder checks | 32 public releases, up from 19 |
| Cache controls | All 468 changes rejected |
| [Field checks](#t533-results) | Identical scorecards and all 100 additional controls rejected |
| [Archive pairs](#t534-results) | 62 matches, three index conflicts and one dtype mismatch |
| [Operator census](#t535-results) | 108 prefill and 71 decode paths, 862 existing and 270 new edits rejected |
| Rust CLI including PyO3 | 93 tests passed |
| Standalone Rust evidence and reader | 27 and two tests passed |

Ran `python tests/check_warnings.py --with-generation -q -rs` on
both installations. The locked run took 666.65 seconds and the source
run 649.13 seconds. The [reviewed warnings](#t536-results) matched the
T513 default suite by test, category and message after sorting tensor
names. The 12 optional UniPC warnings did not recur. Ruff lint and
format, Pyright, Rust format, wasm32 and Clippy passed. Clippy denied
warnings on all targets for default, CLI and no default features.

The two batch summaries changed only by adding `dense_paths` to
13 entries across Mistral, Granite, OLMo, OLMo2, OLMo3, Phi and
StarCoder2. All revisions, identities, exclusions and failure stages
were unchanged. The two strict commands each exited 1, with 15/19
and 54/56 public releases passing. Llama-3.1-8B-Instruct is a
separate gated exclusion. The original six remain unresolved.

| Release | Last observed blocker |
| --- | --- |
| [DeepSeek-V4.1-Flash](#t527-results) | No built-in mapping for the declared parent |
| [Phi-3.5-MoE-instruct](#t528-results) | Original class rejected in replay. Built-in control diverges after 4,096 |
| [OpenELM-270M](#t529-results) | Original mapping needs custom code |
| [xLSTM-7b](#t530-results) | Official config rejects the requested kernels. Triton unavailable |
| [DeepSeek-OCR](#t531-results) and [Unlimited-SVG](#t532-results) | Mapping on 5.26.0, vision configuration on 5.28.0.dev0 |

Each native reader validated the 32 references. Python and Rust agreed
on the legacy sample, selected reference profiles, negative controls
and all 69 public decode profiles. The two [mutation scorecards](#t466-results)
retain 1,219 matches and 440 verified inactive fields across 1,666
positions. The seven [context limits](#t510-results) remain unknown.
The paired storage breakdown and operator census exactly reproduced
T534 and T535. No model weights, remote code or downstream adapters
were used.

## P287–P308 Generative attention and execution verification

At `c7b8b1f` the [T537](#t537-results) captures include 69 passing
releases. On input [1, 8, 8, d], replacing transpose(1, 2) with
transpose(1, 1) preserves every dimension but changes which tokens
share a head. Replacing negation of a sliced half with absolute
value also preserves its shape and both trigonometric ancestors.
Existing ancestry checks can accept both changes.

1. **T538**. Rebuild the official causal LM on meta from the pinned
   local config, check the identity and native export of each capture,
   then change one operator at a time. Recompute operator counts,
   round-trip GraphIR and compare live checks and native evidence.
   Require 232 sign and 56 axis edits. Count the union of the two sets
   of releases once. Clean and restored graphs must pass.
2. **T539–T541**. Follow existing validated edges from individual SDPA
   ports through head views, transposes, expansion and output flattening.
   Confirm the actual axes and operand order even when sizes coincide.
   Include separate, packed, grouped and gated projections, MHA bypass,
   decode history and missing edges. Keep other tasks independent.
3. **T542–T546**. Reuse split-half checks where the official expression
   agrees. Bind rotated and unrotated coordinates to the same source
   and layer policy. Follow the MLA and indexer branches independently.
   Require all 288 edits to fail on both installations and replay strict
   exports. Keep original failures and the access exclusion visible.
4. **T547–T552**. Measure angle values, residuals, normalization, expert
   arithmetic and mixed state handoffs separately. Compare asymmetric
   padded and incremental cases with official execution across windows.
5. **T553–T556**. For visual, audio, diffusion and speculative execution,
   verify the executed producer and consumer at each handoff. Record the
   actual inputs, modes, time steps, unsupported stages and counterexamples.
6. **T557–T559**. Separate levels of verification and recheck unresolved
   releases and storage evidence. Repeat the [offline suites](#reproduce-the-two-test-environments),
   public cohorts, legacy and native compatibility checks against T537.

Use one clean, one altered and one missing-evidence control for each
new check. Keep real and synthetic results separate. No weight downloads,
remote model code, catalog dependencies or protocol changes are needed.

### T538 results

Use each installation's T537 root containing `e/reports`,
`p73/reports` and `graphs`. Set `HF_HUB_CACHE` to the first batch's
local cache and pass the second cache separately.

```sh
HF_HUB_OFFLINE=1 python tests/attention_mutations.py "$BIN" "$ROOT" "$EXPANSION_CACHE"
```

The command checks all 69 reports, both modes and the pinned meta
models before reporting missed edits by repository, mode and node.
Exit 1 with a scorecard indicates remaining misses. A missing capture
or changed denominator aborts the comparison.

| Control | Distinct releases | Edits | Rejected | Missed |
| --- | ---: | ---: | ---: | ---: |
| Replace negation with absolute value | 55 | 232 | 88 | 144 |
| Replace transpose(1, 2) with transpose(1, 1) | 28 | 56 | 13 | 43 |
| Union | 56 | 288 | 101 | 187 |

Both T537 installations gave the same counts. The overlap is 27
releases. All 187 misses across 47 releases also passed applicable
dense and routing checks and produced byte-identical native evidence.
Each of four Qwen3 prefill edits changed only the selected node,
kept accurate operator counts and left the original graph intact.
These are controlled changes to copies of valid graphs.

### T539 results

On both T537 installations the five new equal-size controls first
accepted a wrong input permutation on Granite, Qwen3, OLMo2, Phi3
and Falcon. The checker now binds each live transpose to its projection,
head view and normalization site. Falcon splits grouped heads and
Qwen3 Next also splits off a gate. Missing links, altered view arguments
and renumbered IDs are covered.

Each installation passed 80 selected tests in `test_semantics.py` and
`test_generative_cohort.py`. All 138 public captures kept their original
classification. Following the SDPA edges classified the 56 T538 axis
edits as one Q, 27 K, 27 V and one output. All 55 input edits failed.
The remaining output belongs to `tiiuae/Falcon3-1B-Base` and is covered
by the T541 plan. The 144 sign misses remain separate.

### T540 results

On each T537 installation change the singleton insertion axis from
2 to 1 on each expanded K and V branch. Call the local attention
path check before and after each edit, with the original layer's
rotary policy. Across the public captures this initially rejected
21/98 edits in each mode. All 98 prefill and 98 decode edits now
fail. This comparison isolates the path check. The separate retained
cache check already rejected malformed decode expansions.

Both installations retained all 138 public classifications and
passed 100 selected tests. The six new Granite cases cover MHA bypass,
MQA, GQA, repeated groups, shape arguments, retained roles and missing
edges. Five initially accepted a changed axis or an invalid update.
The MHA prefill bypass remained valid.

### T541 results

Seven cases first accepted an output-axis or gate reshape edit on
each installation. Check the SDPA result as [batch, heads, tokens,
value width], the swap to token order and the flattening into the
projection. The official SDPA implementation uses the value width
even for MLA. With a singleton axis PyTorch can elide the contiguous
copy. Preserve an unsupported verdict for an opaque final consumer.

Both T537 installations passed 118 selected tests, including indexed
attention, grouped heads, gated context, missing edges and equal axes.
All 138 public classifications remained stable. Each run rejected
all 56 axis edits, including the Falcon3 output missed in T539.

### T542 results

At `222a2ed` twelve additional dense, grouped and alternating-layer
cases accepted changed rotary terms. On both installations all 42
selected tests passed after checking the two live products, slice
bounds, sign, ordered halves, unit sum and shared trig input. OLMo
uses float32 arithmetic and a final cast. OLMo 3's scale remains
layer-specific. Falcon uses the transformer's own rotary module.

All 138 public captures kept their classifications. Replacing negation
on the live branches now failed on 136 of the 232 T538 sign edits
per installation, up from 88. This extends arithmetic coverage on
Granite, Falcon, SmolLM3, StarCoder2, OLMo, OLMo2 and OLMo3.
Independent frequency values for the new paths remain separate.

### T543 results

All six new Phi and Phi3 controls first passed a changed sign.
Compare the partial factor with the full config, the derived even
width with the official buffer and Phi's per-layer width, and the
two slices with the same projected or normalized head. Phi3 can
export the full prefix directly and still concatenate an empty suffix.
Both the 50% and 75% cases require a nonempty unchanged suffix.

Each installation passed 48 selected tests, including missing tail
edges, invalid factors, wrong signs and changed join axes. All 138
public classifications held. All four Phi and twelve Phi3 sign
edits failed, bringing the running total to 152/232. The Phi3
LongRoPE capture exercises the original short range only.

### T544 results

Bind each supported rotary Q/K path to the arithmetic check after
selecting the active owner. Bamba, Nemotron and Qwen3 Next use
a rotated prefix. Layers without RoPE require the projected tensor
itself. Nine cases first accepted an incorrect sign. Test both the
sign and a missing incoming edge on each live representative. The
number of attention calls can exceed one even with folding enabled.

Both T537 installations passed 37 selected tests. All 138 original
graphs kept their classifications. The two runs rejected another
72 sign edits across eleven families. The remaining eight of 232
were on DeepSeek V3.2's indexer.

### T545 results

Eight cases first accepted an altered V2 complex conversion, a
V3 real component or half rotation, or a V3.2 indexer sign. Another
case accepted an inverted V3 `rope_interleave` flag. Follow the
actual Q and unexpanded K branches. Check complex multiply and
conversion in V2, the even and odd products in interleaved MLA,
and the two split outputs independently in the V3.2 selector.
The selector rotates the leading part and broadcasts on axis 2.
Its query reaches the score product and its key reaches compaction.

Two official V2 exports needed special care. A float32 head can
reuse the cast as its type reference and later blocks can reuse
a preceding complex device cast. Both still require the original
data operand. Each installation passed 62 selected tests and all
138 clean captures. Both builds rejected the last eight selector
edits, reaching 232/232 sign rejections in the direct path replay.

### T546 acceptance plan

Qualify `791d607` on both [T537 installations](#t537-results).
Replay T538 against the originals, then generate new captures under
an empty root. In each environment run the following offline.
The two cohort commands must each exit 1 with the expected original
failures. Check exact revisions, stages, denominators and exclusions
before accepting either batch.

```sh
export HF_HUB_OFFLINE=1 TRACER_AUDIT_GRAPHS="$ROOT/graphs"
mkdir -p "$ROOT/e" "$ROOT/p73"
HF_HUB_CACHE="$EXPANSION_CACHE" python tests/generative_cohort.py \
  "$BIN" "$ROOT/p73/reports" --expansion > "$ROOT/p73/result.json"
python tests/generative_cohort.py "$BIN" "$ROOT/e/reports" > "$ROOT/e/result.json"
python tests/evidence_conformance.py "$BIN" "$ROOT/reports" > "$ROOT/conformance.json"
python tests/attention_mutations.py "$BIN" "$ROOT" "$EXPANSION_CACHE"
python -m pytest -q tests/test_semantics.py tests/test_generative_cohort.py
python -m pytest -q tests/test_checkpoint_cohort.py \
  tests/test_upstream.py::test_window_and_rotary_positions_at_adjacent_lengths
```

Compare all public and reference reports byte for byte with T537.
Require both mutation commands on original and new captures to
exit zero and report all 232 sign and 56 axis edits rejected. Check
that an empty report directory aborts without a scorecard. Keep
the group-axis and additional MLA controls outside the 288 total.

### T546 results

Qualified `791d607` with CPython 3.12.9, PyTorch 2.15.0,
Transformers 5.26.0 and 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.
The following counts are per installation.

| Check | Result |
| --- | --- |
| T538 layout and sign controls | 56/56 axes and 232/232 signs rejected on both original and fresh captures |
| Unique releases edited | 56, with misses falling from 47 releases to zero |
| Additional KV singleton-axis edits | 98 prefill and 98 decode rejected |
| Additional public MLA controls | 48 stride, 24 subtraction and 16 complex conversion edits rejected |
| Cache controls | 468 rejected |
| Targeted pytest runs | 313 semantics and cohort cases plus 41 checkpoint and adjacent-length tests passed |
| Native reports | 69 public and 32 reference reports identical byte for byte to T537 |

The two strict commands returned 1 as expected. Both batch summaries
were byte-identical to their own baselines. The [T537 blockers](#t537-results)
and stages are unchanged, with 15/19 and 54/56 passes plus the
separate gated exclusion. Both conformance summaries matched. Missing
reports stopped the mutation replay without a scorecard. Ruff lint,
format and both Pyright checks passed.

The additional MLA controls change one live operator per copy on
the original DeepSeek V2, V3 and V3.2 captures. Replace
`view_as_real` with `abs`, change the real component subtraction
to addition or set a stride-two coordinate slice to stride one.
Require `mla_latent_rope` to reject the edit and accept the restored
graph. The T538 and T546 results measure sensitivity to these specific
controls. Full frequency coverage and the combined Python and Rust
release checks remain separate tasks.

### T547 design

At `f1b55d7`, replace each active full-model inverse-frequency
buffer with a CPU float32 zero tensor of the same shape. Check
prefill and decode separately and restore the original object.
The 59 active pins supply 60 tables per mode because OLMo 3 has
separate sliding and full grids. Only 44/120 replacements failed
on either installation. The ten remaining pins have no active
rotary SDPA path.

Reuse the existing independent float64 formula with the effective
rotated width. Select Falcon's parent, both OLMo 3 layer types
and the MLA rotary width explicitly. Compare DeepSeek V2's complex
outputs to the scalar cosine and sine components. Test missing and
wrong buffers, incorrect angles and range changes on both sides of
a partial LongRoPE transition. Keep inactive layers out of the
denominator and rerun the T546 controls.

### T547 results

On each T546 installation 25 cases first accepted a missing or zeroed
table. The independent check now covers the active standard, mixed,
partial and MLA rotations in the cohort. OLMo 3 checks each active
table separately, Falcon uses its transformer parent, and DeepSeek V2
uses the real and imaginary parts of the complex phase. Each check
compares the official CPU table with the formula at the effective
width. Meta tensors provide only shape and dtype. The zeroed controls
supply actual CPU data.

Both builds rejected 120/120 buffer replacements and retained all
original classifications. Each passed 360 targeted tests, including
six new partial LongRoPE cases at lengths 7, 8 and 9. Registering the
lazy Phi3 long table before export eliminated the six assignment
warnings. The tests treat that warning as an error. Ruff lint and
format, both Pyright runs and both 288-edit T546 replays passed.

Re-exported the three Phi3-family pins in each environment. All
three strict reports matched T546 byte for byte. For
`microsoft/Phi-4-mini-instruct` at
`cfbefacb99257ffa30c83adab238a50856ac3083`, traced prefill and
decode at total lengths 4,095, 4,096 and 4,097. The model rotates
96 of 128 coordinates. All six paths matched and all six thresholds
changed to 4,095 failed. Direct decode beyond the switch warns about
previous keys. This test does not establish cache equivalence across
the transition or resolve the separate [Phi-3.5-MoE case](#t528-results).

### T548 design

At `51c7e68` the T546 strict cohort calls the dense check on 32 pins.
The other six pure dense pins have attention checks only. On both builds
all 90 single edits survived that combination. In each prefill and decode
capture change one layer-zero residual alpha to zero, one layer norm
epsilon, RMS epsilon or Nemotron weight offset to 0.25, replace one MLP
GELU, SiLU or square with abs, or move a packed MLP split to axis zero.
The totals are 42 Phi3, 18 SmolLM3, 18 Nemotron and 12 Falcon.

Extend the paired dense check using the official meta stack and the
existing backwards walk. Check both ports of Phi3's packed gate, both
residual dropouts, SmolLM3's two pre-norm branches, Nemotron's weight
plus one and squared ReLU, and Falcon's parallel two-norm GELU branch
before its single residual. Keep alternative Falcon layouts unsupported.
Require all 38 original pairs, all 90 rejections, missing-edge controls
and changes outside a folded representative. Do not change GraphIR or
claim all layers executed in a folded capture.

### T548 results

Both environments first failed four new layout tests. A second red
case replaced the last official Nemotron squared ReLU with ReLU.
Both functions agree on all the old probe inputs, so the CPU test
now includes 2.0, giving 4.0 versus 2.0. The new graph checks retain
the activation, norm weight, branch, split port and dropout identities
in the traced blocks and check the full official module stack separately.

Using the T546 graphs and their pinned configs, the paired dense and
attention checks passed 38/38 pairs on each build. All 90 edits in
the design failed, and the restored graphs passed. Both builds passed
50 selected tests from `test_semantics.py` and `test_generative_cohort.py`
with `-k 'dense or falcon or packed_phi3 or smollm3 or nemotron'`.
Ruff lint, format and both Pyright runs passed. These six additions
deepen checks on existing passing pins. They do not change the number
of original strict passes or establish numerical equivalence of logits.

### T549 design

At `c3ae11a`, check each T546 routed graph against the required
`router_policy` keys with its original config. Across 18 public pins,
36 paths and 42 routed representatives on each build, only 468 of
672 single edits fail. The 204 misses are 110 DeepSeek product,
activation and layout edits, 68 output cast edits and 26 residual
edits. Each representative has two BMMs, two multiplies, SiLU, sum
(replace one with abs), three unsqueezes, two views, one repeat,
one chunk (change arg_1 to zero), two output casts (float64), and
one last layer add (alpha zero).

Reuse the packed product walk for DeepSeek V2, V3 and V3.2. Bind the
FP32 score projection and selected weights to the flattened tokens,
then verify both indexed matrices and both gate ports. Bind the two
casts, token layout, optional shared merge and residual to the actual
expert sum. Check projection and skip substitutions, missing edges,
both normalization settings and all 672 edits. Keep the independent
CPU expert comparisons and unconfigured structural checks separate.

### T549 results

On both installations 19 new controls first failed. The paired
strict routing checks now follow the two expert matrices, SiLU
gate, up branch, broadcast probabilities, reduction, both casts and
the family-specific route to the live residual. DeepSeek V2 uses
the selected softmax values directly before scaling. V3, V3.2 and
Dots gather uncorrected probabilities. Granite also checks the
residual multiplier. The shared path must use the same tokens.

Per installation the 18 T546 pairs passed before and after edits.
All 672 edits failed. Separately removing each incoming edge to the
expert subtree or final layer add rejected 1,134/1,134 deletions
(27 per representative). The two suites passed 76 selected cases
each from `test_semantics.py` and `test_generative_cohort.py` with
`-k 'router or expert or granite or moe or deepseek or dots1'`,
including tiny CPU expert calculations. Ruff and both Pyright
runs passed. Public routing is a graph check with the pinned
configuration, not an observation of real-weight expert IDs.

### T550 design

At `e95ac47` the attention, recurrent and configured routing checks
on ten T546 hybrid pins reject only 16 of 86 zero-alpha edits per
installation. Change each two-input add at a layer root in both modes.
For unfolded Zamba sample the first and last layer and both adds in
the first shared call. Attention ownership, state writes and a path
to logits can all survive a broken skip.

Walk the actual residual stream in reverse from final normalization
to the embedding. Bind each traced mixer's input norm, input mask if
present, output projection and feed-forward handoff to the same
representative. Check the shared Zamba injection separately from its
unmodified bypass. Keep the existing full schedule, projection, cache
and configured expert checks. Test both modes, folded and unfolded
stacks, same-width substitutions, missing edges and all 86 controls.
A prefill without state outputs still cannot prove cache continuity.

The same tests exposed a clean Nemotron-H rejection with eight
groups and eight heads at batch one. Both grouped branches omit
the contiguous copy when the repetition factor and batch are one.
At batch two the split views remain strided across examples and the
copy returns. Check both cases and the actual reshape and expansion
axes. Keep the two-group and eight-group controls.

### T550 results

Both installations first failed nine cases. The backward walk now
checks the actual residual coefficients, source projections, padding
mask, normalization inputs, feed-forward branches and final head in
both modes. The Qwen3-Next output of normalization uses type_as in
5.26.0 and to.dtype in 5.28.0.dev0. Following its consumer handles
both. Two further negative tests bypassed just the first feed-forward
input in Bamba and LFM2 while leaving the second connected.

Each build retained 20/20 T546 paths across ten pins and rejected all
86 residual edits. With tiny unfolded stacks, batch two, one input
token and decode history two, the first pass rejected seven clean
prefills and the equal-group Nemotron-H decode. The Transformers
mask helper skips single-token calls even during prefill. With the
correct mask and grouped layouts, all 14 paths passed in each build.
The existing decode checks still validate state writes independently.

Both builds passed all 323 tests in `test_semantics.py` and
`test_generative_cohort.py`. After consolidating the mask lookup,
both also passed the 28 targeted hybrid cases and repeated the
86-edit gate. Ruff and both Pyright runs passed. These are traced
handoffs, not a measurement of long-context state continuity.

### T551 design

At `b5c7abe`, serialize and reload two-layer Qwen3 prefill and
decode graphs with three rows, seven prompt tokens, six query heads,
eight coordinates per head and six, two or one KV heads. Changing
just the declared batch axis to one on each token, mask or position
port survives all 15 attention checks per environment. The evidence
reader has separate input checks. The live SDPA verifier should
reject disagreement between the boundary, placeholder and operator
inputs without relying on that reader.

Require ordered int64 token, mask and decode position inputs and
the actual token embedding edge. Compare a seeded tiny CPU model
and explicit wrapper with native full-prefix and cache execution.
Use left, right and no padding in the same batch. Separate physical
cache length from the next positional index, verify the live mask
and retained tensors, compare visible logits to unpadded examples,
and change only the mask row or position as a negative control.
This exercise uses standard full-context RoPE, not a moving window.

### T551 results

At the original baseline only the DeepSeek V3.2 indexer rejected
its two changed mask rows. After the change each installation
rejected 315/315 batch-axis edits to T546 graphs (126 token, 126
mask and 63 position ports). All 126 original SDPA paths across
63 pins passed before and after the mutations. The six recurrent-only
pins have no SDPA call and are outside this count.

In `test_asymmetric_padded_batch_and_decode` use independent config
copies so constructing SDPA cannot silently reconfigure the eager
reference. Seed 551 supplies the same small random CPU parameters
to both. At width seven the visible lengths are five, four and seven
and the next positions are seven, four and seven. The two attention
layers matched the explicit visibility matrices. Prefill and
single-step logits on visible tokens matched unpadded full reruns,
and all four KV tensors matched the native batched cache. Rotating
mask rows and substituting physical length seven for position four
each changed logits. This is a caller-provided position policy.

Both installations first failed all three graph cases. Each passed
47 selected tests across semantics, cohort, checkpoint and upstream
suites after the fix, including dtype, ordering, omission and missing
edge controls. Ruff and both Pyright runs passed.

### T552 design

At `9e9a3f7` the single-step wrapper accepts a multiple-token
continuation on fixed-state Mamba and Falcon-Mamba. The official
multi-token scan does not consume the previous recurrent state in
these installations. For a two-row CPU fixture (seed 552, seven
past tokens, three new) the maximum absolute logit differences
from full replay were 0.001188 and 0.108528 respectively.

For a Qwen3 mixed stack with window one and seven past tokens, the
official sliding cache slices from index zero and retains everything,
but its mask advertises one visible key during decode. Native and
wrapper execution can silently broadcast that mask. A single step
differed from full recomputation by 0.448417 in the seed 552 case,
and continuing a two-token prefix with three tokens raised a shape
error. The T551 attention gate already rejects the resulting graph.

Fail before executing invalid single-step calls and active one-token
sliding cache decodes. Keep valid prefill and full-attention paths.
Compare incremental and chunked state, every retained tensor, visible
logits and input immutability with small official CPU models across
63–65 and 127–129, using absolute Bamba positions. For selective
scans use one prefill followed by single-token updates, keeping
multi-token continuation outside the supported claim. Distinguish
physical window eviction and fixed state from full KV growth.

### T552 results

The first run failed three cases per installation. Both selective
models accepted three new tokens and an active window of one
produced an unverifiable decode. The wrapper now enforces one
token per batch row. The cache plan and wrapper reject active
window-one layers before execution. Prefill and models with an
inactive window-one setting still export.

Run `test_long_cache_continuity` and
`test_single_position_window_cannot_reuse_old_keys` in
`tests/test_generative_cohort.py`. Eight seeded FP32 CPU cases
use two sequences of length 133. Mixed Qwen3 (windows two and
five), LFM2, Bamba, Qwen3-Next and Zamba stop at 2, 5, 63, 64,
65 and 127, then at every length through 133. With explicit Bamba
positions, all chunk logits and cache tensors agree with fresh
prefix execution. Mamba and Falcon-Mamba start with one prefill
of 127 and continue one token at a time. This leaves chunked
selective continuation unverified by design.

Across the eight cases there were 86 native prefix comparisons
and 60 explicit wrapper steps per environment. Every wrapper
step preserved input values and matched native logits and cache
tensors. Swapping histories between rows at length 127 changed
the next logits in all eight cases. Both installations passed
59 targeted tests, Ruff lint and format, and Pyright. No public
checkpoint weights or remote code were used.

### T553 design

At `aaf7fc8` flipping the two columns of `get_vision_position_ids`
on Qwen2.5-VL-72B passed the batch probe on 5.26.0. The three images
and both videos retained the expected spans and cache sizes.
For each frame enumerate the unmerged row and column within each
merge group. Require the actual pixel view, window gather and
flattening of patch, cosine and sine rows, ordered block handoffs
and normalized merge input. Bind the initial scatter to the token
embedding, then check positions and fused embeddings at text rotary
and the first layer for both calls. Mutate individual edges, including
a frame reorder and missing coordinates. Preserve the T504 time
boundary difference and the public result format.

### T553 results

Both T546 installations originally accepted nine changed paths.
Removing one coordinate row instead raised a reshape error. Both now
reject all ten with a stage-specific error. Run
`python -m pytest -q tests/test_verify.py -k qwen_vl_batch`.
The 26 cases include two-layer controls for altered spatial axes,
missing positions, exchanged video frames, patch input, rotary order,
block handoff, merger, both text rotary calls and first decoder layer.

The original Qwen2.5-VL-72B configuration still passes the default
two-row prompt with 152 image and 144 video patches, 38 and 36 merged
rows, 32 visual blocks per view and continuation positions 20 and 12.
At 1.25 seconds per temporal group on row zero, 5.26.0 still fails
the position check and the source build gives 23 and 12. The checks
start at packed inputs, excluding raw preprocessing and learned values.
Both builds passed 62 related parent tests and full Pyright. Ruff passed.

### T554 design

At `02c12dd` both builds returned the same speech report after
reversing all 14 audio gather indices. The Code2Wav check accepts
only one call with the entire code sequence. Use the Instruct
configuration and forced sequence from T524. Give 101 CPU mel
frames distinct values and mask two extra frames. Check the two
padded inputs at the first convolution, the 13 + 1 valid rows and
the boundaries at every encoder layer before the audio scatter.

Replay the same three Talker frames with both default decoding and
a two-frame chunk with one frame of left context. Verify each codebook
lookup, mask length, actual clamped output, context crop and final
join. Each decoder pass loses 555 samples through the four cropped
upsamplers. The expected lengths are 5,205 and 4,650. Keep the native
Talker position failure visible. This is an interface control with
forced codes and meta tensors, excluding waveform values.

### T554 results

Run `python -m pytest -q tests/test_audio.py -k qwen3_omni`.
On both T546 builds the 100 + 1 real frames and padding reached
the checked convolution and the encoder consumed 14 rows as a
single attention segment at each of 32 layers. The original two
Thinker continuations and three forced Talker frames still pass.
The T524 native position failure remains.

Code2Wav consumed frames [0, 3) in one pass and [0, 2), [1, 3)
in a second test. In the latter case both calls produced 3,285
samples. The second dropped 1,920 for context, leaving 1,365
samples to append. The resulting 4,650 is 555 fewer than the
single pass. This short chunk size is a control. The probe checks
code indices, crop offsets and exact source views, without asserting
sample equivalence at boundaries. Both installations rejected
three encoder edits and four context, crop, order or missing-output
edits. The audio suite passed 102 cases with nine existing codec
warnings per build. Ruff and full Pyright passed.

### T555 design

At `977809d` reversing the text rows at the first Wan cross-attention
value projection passed on the T526 1.3B pin in both builds. The
probe runs only scale one. Keep that control and exercise both
Wan pins at scale five with distinct synthetic text tensors.

Require the positive projection and, when enabled, the negative
projection at every layer's cross-attention key and value. Both
calls at step i must use the same latent view and time. At the
actual UniPC input require U + 5 × (C − U), where C and U are
the outputs of that pair. Reject wrong or absent branches, swapped
inputs, changed coefficients and stale predictions. Keep the
existing history, final VAE and no-guidance checks. Report depth,
calls and scheduler steps separately.

### T555 results

Run `HF_HUB_OFFLINE=1 python -m pytest -q tests/generation_components.py -k wan`
with the T526 pins. Each T546 build passed 44 cases. The final
guidance and geometry rerun passed 24. Ruff and full Pyright passed.

| Wan 2.1 | Depth | Scale | Transformer calls | Self SDPA | Cross SDPA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.3B | 30 | 1 | 3 | 90 | 90 |
| 1.3B | 30 | 5 | 6 | 180 | 180 |
| 14B | 40 | 1 | 3 | 120 | 120 |
| 14B | 40 | 5 | 6 | 240 | 240 |

At scale five both five-frame requests delivered three guided
predictions at time IDs 999, 857, 600. The last sample reached
the VAE and produced chunks of one and four frames. Each branch
used its own eight text rows and shared the current latent and time.
A check before the projection missed two late changes. Both builds
now reject altered key or value inputs and a final K/V exchange
at SDPA. Reusing the positive prompt, omitting guidance, changing
the scale, reversing the difference, using the prior prediction
or changing the base also failed. Synthetic meta inputs provide
operator and source evidence only. The T526 solver control remains
a separate CPU measurement.

### T556 design

At `9ea28ef` a three-layer synthetic Llama and the official
`MtpModel` loader and greedy generation loop gave different final
target inputs on the T546 builds. Starting at 1 and asking for
11 new tokens, the last MTP call computed 10, 11, 12. Version
5.26.0 passed all three to the main model and capped its output.
The source build sent two, reserving the final position for the
target. Both strategies credited two matches on this step.

Use a tiny local CPU safetensors control with three predictor layers
and a single shared head. Set residual branches to zero and input
embeddings to basis vectors. The target advances one ID. Advance
an extra ID for layer zero at 6 and layer one at 8. This forces
full, zero and partial matches even when a later token coincides.
Compare each loaded predictor tensor, actual layer and head calls,
target inputs and positions, accepted prefix, target cache crop
and final greedy sequence. Exercise the budget boundary and reject
missing or substituted sources. Keep this calibration beside the
cohort cache checks. The synthetic MTP checkpoint supplies no
execution evidence for public Qwen or DeepSeek archives.

### T556 results

Run `python -m pytest -q tests/test_generative_cohort.py -k mtp`.
Both T546 installations loaded 39 local synthetic predictor tensors
with 8,688 FP32 elements across three layers. One embedding and
one output head are shared with the three-layer Llama target. The
probe checks actual layer calls, uses the unmodified Transformers
candidate and acceptance logic and reads the cache after each crop.

| New-token budget | Draft logits computed (locked / source) | Submitted (locked / source) | Accepted by both |
| ---: | ---: | ---: | ---: |
| 9 | 12 / 9 | 12 / 8 | 4 |
| 10 | 12 / 12 | 12 / 10 | 5 |
| 11 | 12 / 12 | 12 / 11 | 6 |
| 12 | 12 / 12 | 12 / 12 | 7 |

Each run includes five target calls. With budget 11 the counts
credited by the framework are 0, 3, 0, 1, 2 and the retained
target cache lengths are 4, 8, 9, 11, 14. The prefill and each
verification round contribute one additional target token. For
budget nine the source build sends only two of the third round's
three proposals, then skips drafting for the last call. Both
installations emitted the same tokens as ordinary greedy generation.
Copied shared heads, missing layers, changed proposals, substituted
target inputs and a prematurely cropped cache all failed.

Both builds passed 72 MTP and cache tests, Ruff and full Pyright.
This local control does not estimate a release's acceptance rate.
No downloaded weights or public release status changes.

### T557 design

At `f10e583` the public batch counts a pass only at the final
stage. Phi-3.5-MoE reaches the original config but fails replay.
A passing cache probe executes the original full model on meta
without numerical results. Neither fact can be read from the
aggregate pass count.

Extend only the offline batch summary. Count planned pins, explicit
access exclusions and eligible pins. Independently record the
original config load, paired layer structure, arithmetic census
on both graphs and the full-model meta cache step. Preserve unknown
and failed stages without inferring checks from a passing status.
Report label denominators and traced operator categories, including
gaps and opaque work, separately. Never convert an operator census
to complete FLOPs or meta execution to numerical inference. Reject
duplicate pins and inconsistent totals. Leave native evidence
unchanged and compare new counts in both installations.

### T557 results

Run the [two batch commands](#t546-acceptance-plan) and use
`verification_depth(first["rows"] + expansion["rows"])` in
[generative_cohort.py](../tests/generative_cohort.py) for the union.
The T546 installations returned the following counts over 75 eligible
pins out of 76. The gated Llama pin is listed under `excluded`.

| Stage | 5.26.0 observed / rejected / unknown | Source observed / rejected / unknown |
| --- | ---: | ---: |
| Original AutoConfig load | 70 / 1 / 4 | 70 / 3 / 2 |
| Full inventory and paired layer structure | 69 / 0 / 6 | 69 / 0 / 6 |
| Operator census in both modes | 69 / 0 / 6 | 69 / 0 / 6 |
| Full meta cache step | 69 / 0 / 6 | 69 / 0 / 6 |
| Numerical release inference | 0 / 0 / 75 | 0 / 0 / 75 |

Rejection means the named check failed. A missing mapping leaves
config loading unknown. Earlier failures leave later stages unknown.
The 70 loads include PhiMoE, which fails at replay. This count
measures parser acceptance. Field tests retain their own denominator.
All 2,770 original layer labels in the 69 successful pairs matched
their independent selectors. Six additional dense checks brought
the total to 38. All 468 cache mutations failed. The 69 public
documents were byte-identical to T546 on each build.

| Traced nodes | Total locked / source | Counted scalar nodes | Matrix category | SDPA | Arithmetic gaps | Opaque |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill | 35,644 / 35,636 | 11,414 | 2,389 | 83 | 164 | 34 |
| Decode | 22,215 / 22,205 | 6,692 | 1,266 | 83 | 164 | 36 |

These are selected categories from the [operator census](../tests/operator_gaps.py)
before expanding repeats. Totals include layout, data and mask nodes.
No complete FLOP count follows. Each row's mode total matched a
separate count of all operation nodes in the corresponding GraphIR.
The first expansion ran before splitting rejections out of unknowns.
An exact summary comparison caught that difference. Recomputing both
summaries from the saved rows preserved every observed count and
denominator. The focused 22 tests and final five batch checks passed
on both installations, as did Ruff and Pyright.

### T558 design

Use the new T557 strict replays and the original pins. Re-read
the model publishers' configuration declarations and compare with
the local original bytes where available. Distinguish a moving
reference from an immutable release, and a custom implementation
from a built-in mapping. Reconcile all T534 header pairs against
the new public reports. Check the three FP8 size conflicts and
SmolLM dtype separately, and recheck availability for the three
incomplete archives. No checkpoint payload downloads or remote
Python execution. Promote a release only if its unchanged original
declarations, both execution modes and missing evidence all pass.

### T558 results

On 2026-12-27, compared the publishers' current `config.json`
bytes and resolved revisions with the six original locks. Every
config matched its SHA-256. The T557 replays used the original
revisions throughout. Both strict batches still exit 1.

| Original configuration | 5.26.0 | Local 5.28.0.dev0 |
| --- | --- | --- |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) | Missing mapping | Missing mapping |
| [OpenELM-270M](https://huggingface.co/apple/OpenELM-270M/blob/e2b9003235d55a404567faf06e74883081c65e65/config.json) | Custom AutoConfig required | Same |
| [xLSTM-7b](https://huggingface.co/NX-AI/xLSTM-7b/blob/9dc507bd0939cf372a4a4f667335651d8e49dddb/config.json) | Kernel declaration rejected | Same |
| [Phi-3.5-MoE-instruct](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/config.json) | Original task rejected by tracer | Same |
| [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR/blob/9f30c71f441d010e5429c532364a86705536c53a/config.json) | Missing mapping | Vision config rejected |
| [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG/blob/b639846504cd82058351bd2db65da17c4a848b6c/config.json) | Missing mapping | Vision config rejected |

Only [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG/tree/63a509cb38ff64917dbc76662bf2fdf4856e47b2)
moved. Compared both file trees. The Python files, config, tokenizer,
processor and index kept their object IDs. The README and attributes
changed, a PDF appeared and the shard's LFS object changed from
`50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc`
to `d37b9687838eebfd01cb672ef35257e4aa8cddb3b43418545e4f3499b82f8282`.
Read bytes 0–7, then 0–334607 from each pinned shard using bounded
range requests. Both prefixes equal the existing fixture. The
334,600-byte JSON header has SHA-256
`ef39969cd84f241471fb65ba8c56bcf3c9fb066cda1b64b719e78afdcbd34245`.
All 2,710 BF16 tensors match the index and have contiguous ranges
covering 6,672,212,480 bytes. This does not establish equal values.

The [author paper, §3.1](https://arxiv.org/pdf/2612.24780#page=4)
independently supports the global 2,048-square view and 1,024
visual tokens. The [local parent](#t532-results) adds 32 row
markers and one separator for 1,057 physical slots. Its text
decoder has 2,934,734,080 parameters. The paper's approximate
active count does not establish an exact counting scope. The
decoder control yields 574,127,360 excluding the input embedding
and 739,605,760 including it. Parent activity remains unknown.

Both fresh archive comparisons matched T537 byte for byte. Of 66
pairs, 62 matched. All three publisher index digests still agree
with the archived indexes. The following size conflicts remain.

| Index | Declared bytes | Bytes from stored tensor ranges |
| --- | ---: | ---: |
| [V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/model.safetensors.index.json) and [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1/blob/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad/model.safetensors.index.json), each | 1,369,062,772,000 | 688,574,839,360 |
| [V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/model.safetensors.index.json) | 1,370,793,842,752 | 689,471,107,200 |

[SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M/blob/1d461723eec654e65efdc40cf49301c89c0c92f4/config.json)
retains its BF16 declaration and 272 stored FP32 tensors.
The current file lists at the pins for [RWKV](https://huggingface.co/RWKV/rwkv-4-169m-pile/tree/46bdc280eb97b6141d5d51a935e0c4870ecaefcc)
and [Nemotron Mini](https://huggingface.co/nvidia/Nemotron-Mini-4B-Instruct/tree/791833e92ebddb0bc2c1007f6d2b6764f886a2ae)
still lack Safetensors. [Dots](https://huggingface.co/rednote-hilab/dots.llm1.base/tree/da55f63a92cbe602f2d8afc04d24b6383b928d9e)
lists a single file and an index. None of the 67 shard names
referenced by its 24,231 entries appear in that listing. All three
remain outside the paired denominator.

Run `python -m pytest -q tests/test_deepseek_ocr.py tests/test_deepseek_v41.py tests/test_openelm.py tests/test_xlstm.py tests/test_phimoe.py`.
All 440 local controls passed per build. These are additional
component checks. Strict coverage stays at 69/75. No downloaded
weights, executed remote code or changed release locks.

### T559 acceptance plan

Qualify `cd45492` on both T546 installations. Run the offline Python
suite with the optional generator tests and review warning counts
against T537. Build and test the native CLIs, standalone Rust
evidence and reader. Check Rust formatting, Clippy, wasm32, Ruff and
Pyright. Re-run the T546 commands under fresh roots. Require the
same 69 public and 32 reference documents per build, unchanged
failure stages and exclusions, T557 depth totals, 468 cache edits
and all 288 T538 edits rejected. Compare Python and Rust readers,
legacy reports, field scores, archive layouts and operator counts
with T537. Investigate any drift before closing the plan.

### T559 results

Qualified `cd45492` offline on CPython 3.12.9, PyTorch 2.15.0,
locked Transformers 5.26.0 and local 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Results are per
installation unless marked standalone.

| Check | Result against [T537](#t537-results) |
| --- | --- |
| `python tests/check_warnings.py --with-generation -q -rs` | 2,253 passed, up 88, including 88 optional tests |
| Reviewed warnings | Same 19 on eight default tests, zero optional warnings |
| Native reports | All 69 public and 32 reference JSON files identical byte for byte |
| Paired dense checks | 38 public releases, up from 32 |
| Field scorecards | Unchanged across 98 components, with 1,219 matches, 440 verified inactive and seven unknown fields |
| [Archive comparison](#t558-results) | Same 66 pairs, with 62 matches, three index conflicts and one dtype mismatch |
| Operator census | Same 108 prefill and 71 decode paths including conditional work |
| Rust CLI with PyO3 | 93 tests passed |
| Standalone Rust evidence and reader | 27 and two tests passed, respectively |

Python took 703.80 seconds locked and 709.16 seconds from source.
The 18 `torch.export` assignment warnings and one legacy
`torch.nn.utils.weight_norm` warning matched the previous tests,
categories and messages after sorting tensor names. Ruff lint and
format, Pyright, Rust formatting, wasm32 without default features and
Clippy passed. Clippy denied warnings on all targets for default,
CLI and no default features.

Ran the [two batches](#t546-acceptance-plan) in fresh directories
with `HF_HUB_OFFLINE=1`. Both returned 1 as expected, with 15/19
and 54/56 strict passes, the same [six blockers](#t558-results) at
the same stages and the separate gated Llama exclusion. The fresh
summaries reproduced the [T557 breakdown](#t557-results) including
rejected and unknown configurations. Of 75 eligible pins, 70 loaded
their original config and 69 passed structural, operator and meta
cache checks. All 2,770 original layer labels in those 69 matched.
Numerical release inference remains unknown for all 75.

The Rust CLI validated the reports. Python and Rust readers agreed
on the reference and public profiles, legacy v1.0 and v1.1 reports
and invalid controls. Expert bounds held for 36 public modes and
the reference case. All 468 cache changes were rejected. Across 56
pins, all 288 attention changes were rejected, including 232 sign
and 56 axis changes. Separate probes on fresh captures rejected
all 2,581 additional edits across KV axes (196), MLA (88), dense
blocks (90), MoE arithmetic (672), missing MoE edges (1,134),
hybrid residuals (86) and batch axes (315). These counts describe
the tested edits only.

## P309–P336 Generative normalization and verification depth

At `6ead8e2`, changing only the epsilon in the last normalization
of a T559 graph to 0.25 preserves every shape and the native report.
Both installations reject 76 dense edits but miss 36 routed and 26
other edits. An internal sample also escapes detection in Qwen3 MoE,
DeepSeek V3 and Mamba. One graph with a correct epsilon elsewhere
cannot establish the value on the live normalized path.

1. **T560**. Reuse the pinned report and GraphIR replay checks from
   T538. Rebuild official full meta models offline, verify clean pairs,
   edit one scalar per mode, round-trip the graph and compare the Rust
   export. Abort on missing or ambiguous candidates or changed cohorts.
   Report the original 38 dense, 18 routed and 13 other pairs separately.
2. **T561–T563**. Use the official stack, effective configuration and
   folding map to locate normalization calls. Bind each representative
   to all original layers it covers. Check routed decoders first, then
   MLA low-rank and indexer paths and recurrent or hybrid layouts.
   Preserve local epsilon differences and shared modules. Reject
   missing sites, wrong width, wrong owner and disconnected operations.
3. **T564–T566**. Follow validated graph edges through RMSNorm or
   LayerNorm and the projection producing logits. Check reduction axis,
   casts, offset and gated scales, shared head and output coefficients.
   Require clean and restored pairs to pass, all 138 final mutations to
   fail and separate counts for internal and missing-evidence controls.
   Run both [offline builds](#t559-results) on new strict captures.
4. **T567–T574**. Extend executed-path comparisons to expert activity,
   long-context and recurrent state, prediction, raw visual input,
   streaming audio and video diffusion. Compare the same inputs across
   official and traced paths. Report measured and inferred work separately.
5. **T575–T580**. Check each [unresolved release](#t558-results) against
   pinned publisher code, configuration and papers. Use independent
   inference engines as corroboration where applicable. Only a successful
   original task qualifies for strict coverage.
6. **T581–T587**. Reconcile conditional and opaque arithmetic, storage
   discrepancies and context fields. Report verification depth by family,
   preserve the additional T559 controls and repeat the [full
   qualification](#t559-results) including compatibility and warnings.

For each new gate, test a clean case, an isolated alteration and missing
evidence. Keep graph checks separate from numerical claims. Retain the
existing public protocols, offline policy and downstream boundary.

### T560 results

Using the [T559](#t559-results) captures on Transformers 5.26.0 and
5.28.0.dev0, run the following once per build with its own root and CLI.

```sh
HF_HUB_OFFLINE=1 python tests/normalization_mutations.py "$BIN" "$ROOT" "$EXPANSION_CACHE"
```

Each original pair passed the pinned identity, meta and export checks.
The command reported 62 misses across 31 releases and exited 1 on both
builds. Dense paths rejected 76/76 changes. Routed paths missed 36/36
and the remaining paths missed 26/26. All 138 edited pairs reproduced
the original native report byte for byte. These are single-scalar
changes in the final active normalization, one per mode. Missing and
duplicate candidates abort the test. The shared capture loader also
reproduced all 288 T538 attention rejections on both builds.

### T561 acceptance plan

Reuse the dense RMSNorm expression for the routed families with the
same formula. Check full-depth module widths and epsilon against the
configuration, including the wider pre-split OLMoE query and key.
Match each live representative, retaining folded layers in the full
denominator. Test wrong epsilon, axis, owner, absent edges and drift
in a non-representative module. Recheck all public routed controls.

### T561 results

On both T559 installations the ten Qwen2/3 MoE, Mixtral, Dots,
Granite MoE and OLMoE releases passed full-depth checks for 1,602
module sites. Each mode had 46 representative calls. Changing the
scalar independently on every call rejected 20 final and 72 internal
edits per build. Clean and restored pairs passed. No other families
are counted here. The public cohort now checks both modes before
accepting a report.

Run `python -m pytest -q tests/test_semantics.py -k 'routed_normalization or rms_norm or dense_variant'`.
Each build passed 15 tests. The controls include folded module drift,
wrong weight, axis, missing edge and a nondefault epsilon. Ruff and
Pyright passed.

### T562 acceptance plan

DeepSeek V2, V3 and V3.2 construct the low-rank norms with the
framework default 1e-6, independent of the decoder epsilon. V3.2
also uses LayerNorm on the index key. Check these separately with
equal-sized latent and rotary branches, a distinct decoder epsilon,
and a query without low-rank projection. Bind the first split output
to the KV norm and the normalized query to both consumers where
applicable. Check the incoming cache and current slice independently.

### T562 results

On both T559 builds five additional DeepSeek pairs passed. The
full models contained 1,119 relevant normalization sites, with
45 calls per mode after folding. Each build rejected all ten new
final and 80 internal epsilon changes. Combined with T561 this is
30 final and 152 internal changes across 15 public releases.

Run `python -m pytest -q tests/test_semantics.py -k 'mla or routed_normalization'`.
All 18 cases passed on each build. Six new cases originally had no
normalization result. They cover unequal decoder and low-rank
epsilon, equal-width KV split swaps, bypassed query normalization
including the indexer, missing history and direct V2 queries.
Ruff and Pyright passed.

### T563 acceptance plan

Derive the remaining sites from the actual layer schedule. Check
original and folded modules separately, including Zamba aliases,
RWKV's fixed final epsilon, Falcon-Mamba's weightless mixer norms,
Qwen3-Next and grouped gated branches. Run isolated scalar changes
on all 31 non-dense releases and retain per-mode coverage. The next
step checks the full arithmetic of the exceptional gate layouts.

### T563 results

Both builds matched 31/31 non-dense pairs in T559. These include
16 new pairs with recurrence or mixed blocks. The original models
had 4,116 normalization sites counting shared calls by layer. Each
mode retained 294 calls. All 62 final and 526 internal epsilon
changes failed in isolation, with the original site in the error,
and restored graphs passed. The cohort rejects a missing layout.
These counts cover scalar and ownership checks. The extra arithmetic
controls follow in T564.

Run `python -m pytest -q tests/test_generative_cohort.py -k 'hybrid_attention_owners or recurrent_normalization_parameters or qwen3_next_gated_attention or zamba_shared_attention_calls or rwkv_state_paths'`.
Both builds passed all 14 cases after the 14 initial failures on
the locked build. The controls remove and alter scalars, use 7e-5
on recurrent blocks and check RWKV's independent 1e-5 final default
and affine ports. Ruff and Pyright passed.

### T564 acceptance plan

Follow the complete expression from the same FP32 source through
square, last-axis mean, epsilon, reciprocal square root and product.
Check the order of cast, affine scale, offset and SiLU in Qwen3-Next,
Nemotron-H and grouped state-space norms. Falcon-Mamba must retain
the weightless type reference. Mutate the operation or operand
without changing shape, then remove the corresponding edge. Require
clean controls and recheck every T563 scalar change.

### T564 results

Reran the T563 selection plus `routed_normalization`, `mla_normalization`,
`dense_variant` and `rms_norm` across both test files. Six locked
controls initially accepted altered operators. Both builds passed
35/35 tests after checking the actual normalized value and gate
order, with individual operator replacements and missing edges.
Qwen3-Next has an intermediate cast consumed on port one. Checking
all consumer ports distinguishes that cast from the returned result.
The source build casts explicitly in places where the locked build
uses type_as. Both layouts retained all 31 T563 pairs and rejected
62 final plus 526 internal edits per installation. Ruff and
Pyright passed.

### T565 acceptance plan

Start at the actual logits output in both modes. Check head weight
and bias ports against the full model, including the input embedding
identity, any required FP32 conversions and Granite scaling. Bind
the input to the checked final norm result, including post-scale
casts. Test an equal-width bypass, missing edge, changed head,
alias and scale. Recheck all 69 pairs independently of normalization
mutations.

### T565 results

Both T559 builds passed all 138 original output projections. The 69
releases comprise 28 sharing their input and output weights and 41
using independent parameters. Replacing each live linear operation
with absolute value rejected 138/138 changes per build. The strict
batch records the observed sharing only after both modes match the
official objects and the configured tying policy.

Run `python -m pytest -q tests/test_semantics.py -k output_projection`.
Each build passed eight new cases and all 43 cases combined with
T564. Controls bypass the final norm, remove the head edge, change
identity or alias evidence, remove Phi bias and alter scaling or
dtype. Ruff and Pyright passed.

### T566 acceptance plan

Repeat the [T546 commands](#t546-acceptance-plan) with fresh roots
on both T559 installations and compare all 101 native reports, the
original failures, layer counts and cache controls against T559.
Run T560 on original and fresh graphs. Require all 138 isolated
final changes to fail, including the 62 prior misses. Count every
internal epsilon change separately by group. Run the two affected
Python test files in full and compare the retained T538 controls.
A strict batch exit of 1 is expected only for the T559 blockers.

### T566 results

Qualified the T565 implementation at `2a67933` on the two offline
[T559 installations](#t559-results). Run the [T546 commands](#t546-acceptance-plan)
and the [T560 command](#t560-results) on both the original and fresh
roots. The latter now reports internal edits separately. They change
one live scalar in memory and restore it before the next check.
Final edits still round-trip GraphIR and reproduce the native report.

| Cohort | Releases | Final edits rejected | Internal edits rejected |
| --- | ---: | ---: | ---: |
| Dense | 38 | 76/76 | 194/194 |
| Routed | 18 | 36/36 | 192/192 |
| Other recurrent or hybrid | 13 | 26/26 | 334/334 |
| Total per installation and capture set | 69 | 138/138 | 720/720 |

Both original and fresh runs rejected all 858 edits with no failures
on clean graphs. An empty report directory aborted before printing
a scorecard. The 38 dense models had 3,358 full normalization sites
and 135 calls per mode. The other 31 had 4,116 sites and 294 calls
per mode. Counting each layer's use of a shared module separately,
this gives 7,474 sites and 429 traced calls per mode. Neither count
measures unique tensors.

Both fresh strict commands returned 1 per installation, with 15/19
and 54/56 passes, the same [six blockers](#t558-results) at the same
stages and the gated Llama exclusion. T559 row data matched after
excluding the two newly reported observations, `normalization` and
`output_tied`. The 2,770 verified layer labels, 468 cache rejections and
all 69 public and 32 reference native documents were unchanged. The
T538 probe rejected all 288 attention edits. Each build passed 366
tests across the two main files and 41 checkpoint and rotary tests.
Ruff and Pyright passed on the changed files. The full warning suite,
Rust unit tests and WASM build remain part of T587.

### T567 acceptance plan

A second probe on both fresh T566 sets reversed the activation
and weight inputs of one linear operation at a time, moving the
activation edge to the new port as well. All 30 direct router
changes failed, but 60/68 shared projection changes passed across
eight releases. Their GraphIR round-tripped and the Rust reports
were byte-identical. The routed checks accepted the same parents
independently of operand order.

Bind shared projection operands, operation, widths and ownership
to the correct layer and gate. Retain the existing routed
arithmetic, shared addition and residual checks. Test absent edges
and isolated role changes, both folded and explicit layouts.
Require all 36 clean routed modes and all 98 port rejections on
each build. Rerun the [T549 controls](#t549-results).

### T567 results

Both builds now reject all 68 shared and 30 direct router port
swaps across the 36 T566 routed modes. All clean and restored
graphs passed. The 60 former misses were in Qwen1.5 MoE, Qwen3-Next,
DeepSeek V2, V2 Lite, V3, R1, V3.2 and Dots. The gate, up and
down projections, the additional Qwen gate and Granite's fused pair
now check the weight on port one and the live activation on port
zero. Module and ATen layouts retain their own owner names.

Run `python -m pytest -q tests/test_semantics.py`. Both builds passed
172 tests including folded ATen and unfolded module controls.
Before the fix nine of ten targeted cases failed. Both builds also
rejected the 672 arithmetic changes and 1,134 missing edges from
T549. Ruff and Pyright passed.

### T568 acceptance plan

At `e8d714f`, the batch compares the same per-token inventory between
prefill and decode. Its operator census computes expert bounds but
drops them before saving the row. Compare the indexed products with
the independent full-layer banks and store the two modes separately.
For a bank of N experts, K choices and T tokens, count K through
min(N, T × K) distinct experts. Sum per-bank parameter bounds, adding
the fixed inventory once. Keep actual visits unknown without IDs,
including for a one-token decode. Use repeated, partially overlapping
and disjoint CPU choices as controls. Fail on changed assignments,
bounds or FLOPs even if the per-token count stays constant.

### T568 results

Ran the [T546 batch](#t546-acceptance-plan) on the nine routed
pins from each cohort in separate processes with the corresponding
offline cache. All 18 original pairs matched on both installations.
The new `expert_batch` entries agreed across builds for 36 modes.
Removing that field reproduced the T566 rows exactly and all 18
native documents remained byte-identical to T566.

For DeepSeek V3 with 58 routed layers, eight selections per token
give 464 assignments in decode and 3,712 for the eight-token
prefill. The latter visits between 464 and 3,712 layer-local
experts. Including embeddings, the per-token count is
37,552,282,624 and the prefill union is bounded above by
180,594,826,240. The indexed products cost 40,869,298,176 and
326,954,385,408 FLOPs respectively. These are expert matrix
products alone. Public graphs contain no observed expert IDs.
The bounds do not claim that either extreme occurs in inference.

`python -m pytest -q tests/test_generative_cohort.py` passed 198
tests on each build, including the five initially failing activity
controls. CPU gate choices covered repeated, overlapping and disjoint
sets. Edited assignments, FLOPs, bounds, invented observations and
cross-mode substitution were rejected. The T566 command still
rejected all 858 changes on each fresh set. Ruff and Pyright passed.

### T569 acceptance plan

The [T519 direct forward](#t519-results) retains earlier keys.
Phi3's generation helper can instead drop the cache and submit the
full prefix when switching from short to long factors. In both
builds a small Phi3 with limit eight submitted nine tokens at that
boundary. Changing only the live model's generation limit to ten
submitted one token with history. The first experiment reused a
configuration that the framework standardized in place. Test the
attention check independently with a fresh configuration.
Require agreement with the rotary selector, verify the
official rebuild and the following one-token continuation, and
keep direct decode distinct from generation. Use a seeded CPU model
and compare every returned layer state against full-prefix replay.

### T569 results

With independent models, a live generation limit of ten, a rotary
limit of eight and an explicit attention factor of 1.25, the old
gate accepted prefill and decode at lengths seven and eight. At
nine it instead reported inverse frequency drift. The CPU rotary
constructor can rewrite the nested limit from the top-level value.
The check now rejects a missing, noninteger or mismatched generation
limit before constructing that reference, preserving the selector.

On both builds, a seeded FP32 two-layer Phi3 CPU control used two
rows and a short limit of eight. Starting with seven tokens, the
official generation helper submitted one, nine and one tokens at
lengths eight, nine and ten. At nine it discarded the old cache
and the earlier keys changed. The retained and rebuilt states and
logits matched independent full forwards at each length. The
explicit wrapper matched the corresponding decode or prefill.
Changing the generation limit to ten independently suppressed
the rebuild at nine. Direct cached forward retains the limitation
in [T519](#t519-results).

Run `python -m pytest -q tests/test_semantics.py tests/test_upstream.py tests/test_phimoe.py -k 'longrope or chunked_prefill_and_retained_decode or window_and_rotary_positions_at_adjacent_lengths or phi3 or rotary_grid'`.
Each build passed 65 tests, including inferred and explicit scaling.
The six original Phi3-family modes from T566 passed. Both altered
Phi-4-mini limits failed and restored graphs passed. The public
captures remain below the transition. Ruff and Pyright passed.
This check does not resolve the original Phi-3.5-MoE task class.

### T570 acceptance plan

At T569, a two-row CPU probe with 257 previous tokens and seed 570
accepted a Qwen3 attention mask missing the current column and a
Mamba or Falcon-Mamba convolution history shortened from four slots
to three. The logits changed on both builds. Output size checks
alone can agree with an already truncated input.

Keep the previous 127-token controls and extend the eight fixtures
through 261 tokens, crossing 192 and 256 with mixed window and
recurrent layers. Restart selective scans with a fresh long prefill
because their cached step takes a single token. Compare every layer
and logits against full-prefix recomputation and the native cache.
Require the mask consumed by explicit decode to span history and
the current token. Reuse the cache plan's dimensions for convolution
and recurrent inputs before binding, including the layer number
in errors. Keep generation's mask omission for selective scans.
Use the same CPU tolerances in both Transformers environments.

### T570 results

At T569 the maximum absolute logit errors from the seed 570 probe
were 0.07290 for Qwen3 with a sliding window of five, 0.68831 for
Mamba and 0.66906 for Falcon-Mamba. The original wrapper accepted
each edit on both builds. All eight extended fixtures failed the
first rejection test before the fix. Requiring a mask unconditionally
also broke four unpadded Qwen multimodal controls. They still pass
`None` to the full meta decoder. When used, a supplied mask must now
cover the entire batch and prefix, including the new token.

Run `python -m pytest -q tests/test_generative_cohort.py tests/test_config.py tests/test_upstream.py -k 'long_cache_continuity or decode or chunked_prefill_and_retained_decode or phi3_longrope_generation_rebuild or single_position_window'`.
Both builds passed 112 tests. The eight two-row CPU controls from
[T552](#t552-results) extend through token 261. The six mixed paths
add stops at 191, 192, 193 and 255 before six more one-token steps.
Mamba and Falcon-Mamba use separate prefills of 127 and 255 tokens.
All 160 native checkpoints matched independent full forwards. The
120 explicit single-token steps matched native logits and every
returned state, preserving inputs. With 257 tokens of history, the
wrapper rejected a missing mask column or row on all six mixed paths
and shortened convolution or recurrent states at each planned layer.
Ruff and Pyright passed. These are seeded reference CPU results and
do not establish numerical equivalence for released checkpoints.

Using the [T546 commands](#t546-acceptance-plan) with the T566
pins that had positive `cache_step.fixed_state_bytes` and use the
common decoder (excluding RWKV), both builds reproduced three
original and twelve expansion reports byte for byte. All 60 cache
edits failed. Removing the [T568](#t568-results) expert bounds from
the comparison left all 15 verification rows identical to T566.
These public traces use a cache length of 13.

### T571 acceptance plan

At T570 the archived replay verifies predictor storage but never
calls a predictor for these four releases. Both installed
`MtpModel.get_mtp_weights_regex` implementations select all predictor
keys. However `get_mtp_config()` rejects DeepSeek V3.2 and Qwen3 Next
because the effective config lacks `num_mtp_layers`. V3.2 declares
`num_nextn_predict_layers` without the V3 alias. Qwen omits the depth.
A one-layer override alone still lacks the attention schedule.

In the offline checkpoint replay, bind the framework's selected keys
to the separately reconciled archive. Compare the actual predictor block
with the corresponding full decoder block, exclude the two duplicate
DeepSeek tables from its additional parameter count and check shared
objects. Use the original V3 and R1 configs. For the two blocked
configs, retain the original rejection and show the exact overrides
on a private copy as a separate diagnostic. Run the official target,
shift its input by one and check the predictor, shared head, cache
and logits on meta. Leave release acceptance unknown. Reject a missing
tensor, incorrect depth, substituted block or head and missing calls.

Separately perturb the hidden states entering the T556 CPU predictor.
Its basis-vector projections ignore the hidden half, so the same greedy
tokens can conceal a broken handoff. Compare the live inputs with the
retained target outputs, including replay after rejection. Keep the
two framework budget behaviors and four archived statuses unchanged.

### T571 results

Run the [archive replay](../README.md#checkpoint-shape-and-sharing-evidence)
or `python -m pytest -q tests/test_generative_cohort.py tests/test_checkpoint_cohort.py tests/test_sharded_headers.py tests/test_verify.py -k 'mtp or fp8_release or qwen3_next or cache_step or archive_must_match'`.
Both T566 builds passed 45 tests plus Ruff and Pyright. For each of
the four releases a fresh offline paired export reconciled with both
T566 graph modes and the pinned headers on each build.

| Release | Selected tensors | Additional parameters | Meta call |
| --- | ---: | ---: | --- |
| DeepSeek V3 | 1,564 | 11,610,067,968 | Original config |
| DeepSeek R1 | 1,564 | 11,610,067,968 | Original config |
| DeepSeek V3.2 | 1,571 | 11,624,027,392 | Diagnostic, indexed attention and sparse MLP |
| Qwen3 Next 80B A3B Instruct | 1,553 | 1,650,471,424 | Diagnostic, full attention |

The last two require `num_mtp_layers=1` and `mtp_layer_types`
on a copy. V3.2 also requires `mtp_mlp_layer_types`. Both unmodified
configs failed at the missing effective depth. The MTP layer and
target share the actual input and output modules. Each DeepSeek
header has two extra tables of 129,280 × 7,168 elements. Their
numerical equality remains unknown. Counting a decoder MLP again
when it was substituted into the predictor at the same shape
initially passed. The parameter comparison now excludes all shared
objects. Incorrect storage, depth, block, head and missing calls
also failed.

One full eight-token target prefill supplies the last hidden states
and shifted IDs to the BF16 meta predictor. Each produces a single
draft score row with 129,280 or 151,936 columns. The target and
draft caches both retain eight positions. Qwen's target length
comes from a full attention layer. This establishes a shape path
without loading FP8 weights or validating values. Three index size
conflicts remain. No release has an observed acceptance count.

In [T556](#t556-results), clearing only the first hidden row replayed
after rejection previously passed on both builds. The CPU control
now checks the retained target history at each draft. All four
original budget outcomes are unchanged.

### T572 acceptance plan

At T571 the [T553](#t553-results) control starts at empty packed
tensors. With a seeded CPU input (572) the first video frame pair
can be reversed inside its 24 packed rows. The old two-layer check
still returns the same spans and logits shapes. On each build 28,136
values then differ from the raw-frame reference by more than 1e-6.

Allow the existing Qwen2.5-VL batch probe to take the pinned
preprocessor settings. Use the three image and two video layouts
from T553, including a 137 × 83 resize and an odd five-frame video.
Call the installed processor with a small synthetic marker vocabulary.
Check normalized CPU rows by slicing the source pixels independently.
Verify token expansion, left padding, grids, modality labels and
sampling times against the existing layout before transferring the
actual outputs to the parent. Retain the packed-only path for users
without TorchVision. Test equal-size swaps, last-frame padding,
missing inputs and altered processor metadata in both builds.
This does not test natural-language tokenization or learned values.

### T572 results

The preprocessor [fixture](../tests/fixtures/upstream/qwen2-5-vl-72b/preprocessor_config.json)
came from the cached Qwen/Qwen2.5-VL-72B-Instruct revision
`89c86200743eec961a297729e7990e8f2ddbc4c5` with SHA-256
`f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0`.
The four vision marker IDs 151652, 151653, 151655 and 151656 come
from the same revision's tokenizer_config.json, SHA-256
`4abd3520120e266da84c0864fee064d1fb10806f02225911a47253dd38dc5f56`.
A synthetic six-entry vocabulary handles padding, the four markers
and one text token. It does not load the text vocabulary.

Run `python -m pytest -q tests/test_verify.py tests/test_upstream.py tests/test_semantics.py -k 'qwen_vl or qwen2_5_vl or qwen2_5_omni or qwen2-5-vl or qwen2-5-omni'`.
Both T566 environments with TorchVision 0.29.2 passed 77 tests.
Ruff and Pyright passed. The optional raw control uses TorchVision
and the installed image, video and parent processors. Both media
types use the same pinned size bounds, with the video pixel cap
enabled. The five inputs are decoded synthetic RGB arrays. The
second image resizes to 140 × 84. The first video repeats its fifth
frame and the second has four frames. At 4 and 2 fps the time steps
are 0.5 and 1 second per pair.

Both builds checked all 348,096 normalized scalar values across
152 image and 144 video rows. The maximum absolute error in the
CPU probe was 2.39e-7 against a tolerance of 1e-6. The actual grids,
38 image and 36 video tokens, two spans of video time, positions
20 and 12 and both cache sizes reproduced T553. The BF16 meta
transfer ends numerical coverage. Missing grids, changed times,
row exchanges, reversed frames and incorrect padding all failed.
Two additional misses were fixed. Using the parent's own marker IDs
as reference hid a swap. Mutating a video in place before processing
also changed the reference until the processor received a copy.

### T573 acceptance plan

At T572 adding one to the positions at the Talker rotary input
on every continuation still returns 37, 38 and 39 on both builds.
The earlier control checks the helper result before the forward.
Also, extending its BF16 counter directly to 803 frames gives
457 distinct values. The mask for 799 frames admits 802 entries.

Extend the existing 101-frame control within one convolution batch.
Keep lengths on the CPU as integers and encode indices in two
exact BF16 channels. Check each padded chunk at the convolution,
three stride-two reductions per chunk, gather order, and the
104-row attention boundaries at every encoder layer. Derive the
audio scatter, physical lengths and logical continuation positions
from the resulting rows. Test adjacent lengths at the 100-frame
and 800-frame boundaries and beyond two attention windows.

Check the actual position views entering Thinker and Talker rotary
and the tables and text positions used by their attention layers
on every step. Reject single substituted inputs and a shifted
boundary. Retain the native Talker configuration failure, forced
codes and the two Code2Wav controls. No numerical speech claim.

### T573 results

At T572 both builds missed all eight position substitutions at
rotary and attention. An initial check at the audio block also
missed an internal boundary change from 104 + 1 to 103 + 2.
The probe checks all three actual splits in each of the 32 audio
blocks. The 48 Thinker layers run three times and the 20 Talker
layers four times. Each call must receive the checked text lane
when present and the shared rotary result in layer order.

| Real mel frames | Valid rows after convolution | Cumulative attention boundaries |
| --- | ---: | --- |
| 1, 8 | 1 | 0, 1 |
| 9 | 2 | 0, 2 |
| 99, 100 | 13 | 0, 13 |
| 101 | 14 | 0, 14 |
| 200 | 26 | 0, 26 |
| 201 | 27 | 0, 27 |
| 799, 800 | 104 | 0, 104 |
| 801 | 105 | 0, 104, 105 |
| 1,601 | 209 | 0, 104, 208, 209 |
| 3,000 (additional replay) | 390 | 0, 104, 208, 312, 390 |

For a chunk of length n the three stride-two reductions yield
ceil(n / 8) rows. A full window contains eight chunks of 13 rows.
Each input uses two exact base-256 digits with a one-unit offset
and two masked tail frames. Reversing frames 799 and 800, changing
the last padded chunk, and shifting either internal or external
boundaries all failed. The additional 3,000-frame replay gave
Thinker continuation positions 407 and 408 and Talker positions
413, 414 and 415 on both builds. The missing native Talker audio
config from [T524](#t524-results) is still visible in every run.
The explicit positions and forced codes check one utterance within
a convolution batch. This does not establish automatic generation
or numerical streaming equivalence.

Run `python -m pytest -q tests/test_audio.py`. Each build passed
132 tests with the nine existing codec export warnings. Ruff and
Pyright passed. No original task coverage or model protocol changes.

### T574 acceptance plan

At T573 the [T555](#t555-results) Wan 1.3B control accepts a
time reversal in the fourth transformer call (the second negative
prediction). It also accepts a separate reversal of the final nine
frames. Both T566 builds return the original report at scale five.
The three-step control has a single second-order predictor, so it
cannot check replacement of its oldest entry between two consecutive
second-order predictions.

Extend the same probe to five guided steps on both pinned Wan
models. Keep the default three steps. Check the independently shifted
time grid and warmup, interior and terminal orders. Follow each
branch from its output projection through patch reconstruction to
the current guidance pair. At the other end, trace the returned
tensor through batch stacking, denormalization, RGB layout and the
VAE clamp to each ordered decoder result. Exclude the internal VAE
ops from the retained edges. Reject a stale late branch, history
loss, exchanged chunks, changed pixel scale or missing frame source.
Check the single-chunk path as well as two and three chunks.

### T574 results

Run `HF_HUB_OFFLINE=1 python tests/check_warnings.py -q tests/generation_components.py -k wan`.
Both T566 builds with Diffusers 0.43.0 passed 58 tests, Ruff and
Pyright. Five changes passed the original three-step run before
the fix. Reversed negative predictions, reversed final frames,
a missing video source, a changed RGB scale and swapped VAE chunks
now fail. Both runs also rejected using the fourth positive
prediction at step five and downgrading the fourth predictor.

On both [Wan pins](#t526-design), five guided updates at scale 5
used times 999, 923, 818, 667, 429 and orders 1, 2, 2, 2, 1.
Each of ten transformer calls reconstructs the temporal and
spatial axes of its own output projection. The 1.3B model made
300 self and 300 cross attention calls, the 14B model 400 each.
Nine output frames came from the decoder outputs in lengths 1,
4, 4. The check follows concatenation, clamping to [−1, 1], batch
selection, permutation, scaling by 0.5 and adding 0.5, clamping
to [0, 1] and stacking the returned batch. No pixel values were
materialized.

The two-step, one-frame control also passed. Additional 1.3B runs
at scale 2.5 with 1, 4 and 6 steps each retained four ordered
chunks for 13 frames. For each step count n from 1 to 1,000 we
separately called the pinned scheduler's `set_timesteps(n)` on CPU.
All FP32 sigma arrays and integer time IDs matched the T526 formula
with u = 1 − i × (0.999 / n). This sweep checks schedules only.
The numerical solver reference remains the three-step T526 case.

### T575 acceptance plan

The [T304 publisher snapshot](#t304-results) and T309
local traces both describe a post-projection Gate. In the T574 tree
changing the returned routing multiplier from 1.5 to 2.0 passed
`_check_boundaries` in prefill and decode. Checking bias selection
alone leaves the weight path unverified.

* Compare the pinned Gate, Expert, MoE and DSparkBlock forward methods
  as text, with no imports from the release. Follow top-k indices back
  from both the returned six experts and each draft's two indexed
  projections. Require the same pre-bias scores for gather, the live
  sum plus 1e-20 and the release scale. Check the weighted and shared
  SwiGLU branches meet at each draft's output.
* Check the released widths and epsilon of live draft RMSNorm calls,
  including both KV uses of each decode stage. Exercise same-shape
  substitutions, missing edges, changed constants and clean restoration.
* Compare the five graphs, native exports and summary with fresh T574
  captures under both installations. Retest the unmodified AutoConfig
  separately and keep the parent task and kernel limitations explicit.

### T575 results

Both T574 installations passed 134 tests in
`tests/test_deepseek_v41.py`. Ruff and Pyright passed on the two
changed Python files. The two new controls failed first on both
builds. Repeating the [native example](../README.md#export-v41-component-evidence-offline)
before and after the change gave byte-identical sets of five GraphIR
files, three validated Model Evidence files and one summary per build.

The local copy of [inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py)
matched the [T304 SHA-256](#t304-results). Static comparison of the
source with the exported operator paths found the following.

* Gate (lines 794–829) divides the FP32 projection by the default
  temperature of one. The supplied backbone projection and each of
  three local draft gates use sqrt(Softplus(x)). Only selection uses
  the additive bias. The backbone chooses 6 of 384, the text-only
  drafts 3 of 128. Each gather reads the original scores at the
  returned indices. The divisor is their sum plus a literal 1e-20
  and the final scale is 1.5. Missing edges, bias in the gather,
  changed indices, denominator and scale all failed.
* Expert and MoE (830–907) clamp the gate above at 10 and the up
  branch on both sides at ±10. Each draft checks both SwiGLU paths,
  routed weighting before the BF16 down projection, FP32 reduction
  and addition of the shared branch. Swapping same-shaped selections
  or weights across stages failed. This checks the packed local
  equivalent of the per-expert loop, without quantized kernels or
  distributed dispatch.
* DSparkAttention and DSparkBlock (1034–1159) use the same KV
  projection and scale on two distinct inputs during decode. The
  214-token main window preparation checks four RMSNorm calls.
  One-token continuation with five draft positions checks 17.
  All 42 independent width and epsilon edits failed. Feeding stage
  zero's KV projection into stage one's norm also failed in each mode.

A separate CPU check used NumPy default_rng(575), 512 rows per gate
in the order 384 then 128, uniform FP32 logits in [−30, 30] and two
uniform bias vectors in [−1, 1] per gate. Odd backbone rows used the
visual bias. Rows zero and one had constant logits −100 and −300.
All 4,608 indices agreed with an FP64 logaddexp and argsort reference.
The other 510 rows per gate had maximum absolute weight error below
9e-8. At −100, FP32 weight sums were 0.15934 and 0.08414 versus
0.15558 and 0.08205 in FP64. At −300 FP32 underflow produced zero
weights. The literal denominator offset matters in this regime.

Both offline AutoConfig calls on the unmodified root still rejected
`deepseek_v41` before reaching `DeepseekV41ForCausalLM`. The local
graphs start with supplied states or logits. They do not establish
end-to-end parent execution, publisher FP8/FP4 numerics, sparse
attention, fused Sinkhorn, or acceptance of any draft. No publisher
code was imported and no weights were fetched. The original strict
cohort receives no additional pass.

### T576 acceptance plan

At T575 the unmodified [Microsoft release](#t313-results) still
declares `PhiMoEForCausalLM`. AutoModel resolves `PhimoeForCausalLM`
without remote code. Independently changing the declared head bias,
tying flag, live vocabulary size or final LayerNorm epsilon still
returned the complete 1,957-entry mapping in both installations.

* Fail the inventory on inconsistent decoder or task class, embedding,
  vocabulary, tying, output projection or affine LayerNorm at any
  depth. Preserve exact class resolution for the original trace.
* Extend the T528 built-in replay and reuse it in the paired summary.
  Bind the last normalized position to the live head output. Report
  its dtype and actual rotations against the Microsoft source at
  4,095–4,098 and after a longer continuation. Keep observed counts
  distinct from the selected inverse frequency buffer and the release
  formula. Check the input to each live attention module.
* Reject same-shaped edits. Check the original still fails exact
  resolution and the diagnostic control still fails source binding.
  Compare the paired command against T559 under both installations.
  Do not change Model Evidence, relabel the parent or execute remote code.

### T576 results

The archived [Microsoft implementation](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct/blob/43688451b462a3351d8580625ebe1931adb3986d/modeling_phimoe.py)
matched the [T313 digest](#t313-results). Lines 218–237 select factors
by KV length, lines 1,455–1,466 define the task and biased output
projection, and lines 1,554–1,556 cast logits to FP32. Both built-in
installations resolve a different class. Their rotary forward calls
the frequency initializer without the runtime length after the
decorator updates the buffer. The built-in head returns the projected
BF16 row directly. Even on the short side the output dtype differs.
Changing just the class spelling cannot establish equivalence.

The inventory now requires the expected built-in decoder and config,
an untied biased head with consistent vocabulary and all 65 affine
LayerNorms with the configured epsilon. The earlier four edits and
an alias with a different Parameter object but the same storage failed.
The original 17-shard match remains 1,957 tensors and 41,873,153,344
unique parameters. Both original task modes still failed selection at
8,193. No original task code ran.

The [paired command](#t313-results) now records five observations
inside `built_in_control.generation`. Both builds reproduced the first
four [T528 rows](#t528-results). From 4,098 to 8,193 the generation
helper submitted 4,095 more positions and retained the cache. The
active buffer matched the long grid, the emitted BF16 phases matched
the short grid, and 497,780 cosine and 498,218 sine entries differed
from the Microsoft formula out of 524,160 each. Each call handed the
rotary outputs to all 32 attention layers and projected the last
normalized position. Replacing the phase at layer 31, cloning the head
input or selecting the first position at the same stride failed.
Only the weightless rotary ran on CPU. These observations concern
tensor identity, positions, shapes, dtypes and phases, not logit values.

Both builds passed 168 tests across the Phi and sharded-header suites
and all 58 Phi tests again after the storage-alias guard. Ruff and
Pyright passed. Replayed the paired command on an isolated T559
archive (`6ead8e2`), the pre-change tree and this revision. In each
installation 69 of 70 files matched byte for byte. Removing the one
new array gave equal Phi diagnostic JSON. The final inventory and
generation replay matched that updated file. The strict cohort and
public schemas are unchanged.

### T577 acceptance plan

At T576, changing only block 31's config to the accepted
`parallel--native_autograd` name, or adding 0.01 to its outgoing
stabilizer, left the reported 129-token error unchanged at 2.98e−7.
The native control runs a step comparison on block zero. The bound
chunk function and a late block's own selector can disagree.
Three 63 + 1 + 65 CPU continuations at the released head widths took
0.23 seconds on each installation.

Check the actual native selectors in the model and every block against
the three functions already verified by the control. Compare all 32
native backends on the same nonzero synthetic inputs and carried
states. Use an independent FP64 recurrence at eight heads, 256 key
and 512 value channels. Verify outputs and C, n, m at every handoff
including the 63-token sequence, one step, and mixed 64 + 1 call.
Reject independent corruption, non-finite values and stale settings.
Keep the six original step-versus-prefix errors separate from the
new per-handoff maxima. Recheck the pinned sources, the three
original selectors, both examples and graph exports. No claim of
Triton execution follows from this CPU comparison.

### T577 results

Both builds passed all 63 tests in `tests/test_xlstm.py` after
six new failures. The late selector contradicted the actual chunk
function even though its value passed the framework's config
validator. Changing the root selector together with the report also
failed. A non-finite output in block 1 and separate 0.01 changes to
C, n and m in blocks 2, 3 and 31 were detected at the affected call.

The [example](../examples/verify_xlstm.py) retains the T530 native
step comparison and adds `all_blocks_fp64_max_abs_error`. It replays
each of 32 native FP32 backends independently on the same synthetic
projections and nonzero C, n, m. Seed 731, batch one, eight heads,
Q/K width 256 and V width 512. The reference uses the [T364 recurrence](#t364-results)
with FP64 accumulation and no backend calls. Output maxima cover
every row of that call. State maxima cover the outgoing tensors
before the next call consumes them. All errors were below 1e-6.

| End position | Tokens | Output | C | n | m |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 63 | 63 | 2.033e−8 | 2.108e−8 | 1.170e−7 | 8.862e−9 |
| 64 | 1 | 5.074e−9 | 2.016e−8 | 9.061e−8 | 0 |
| 129 | 65 | 5.507e−9 | 7.064e−8 | 2.930e−7 | 3.884e−9 |

Both native examples still matched 483 tensors. Model Evidence and
prefill were byte-identical to T576, decode changed only five source
line numbers and the previous summary fields were identical. Ruff
format and lint passed for src, tests and examples. Full Pyright
passed. All ten [port digests](../tests/fixtures/upstream/xlstm-7b/ports.sha256)
matched. Both installations rejected each of the original three
selectors. CUDA was unavailable and neither Triton nor mlstm_kernels
was installed. The reference checks native CPU state evolution only.
The requested backend remains unverified.

### T578 acceptance plan

Both T577 installations accepted 348 of 386 single rank changes
in the four OpenELM example graphs. The edits added one singleton
axis to a producer and every outgoing edge and input, retaining all
element counts. Only the 38 outer products were already protected.
Apple's [pinned implementation](#t320-results) derives the rotary
table and mask from the key length and takes the query suffix. It
applies Swish to the first FFN half.

Check these intermediate dimensions and dtypes in the existing path
walk. Replay the whole sweep after deserialization. Separately compare
all 16 local blocks at release widths with a CPU reference using
independent normalization, grouped attention without repeated K/V,
complex rotation, Swish and two residual additions. Feed a short
prefix followed by multiple new positions. Use synthetic parameters
one block at a time. No Apple Python imports or checkpoint payloads.
Recheck both examples, source pins and the original mapping.

### T578 results

Both installations passed 105 tests in `tests/test_openelm.py`.
Ruff and Pyright passed. The two new rank cases failed first in
prefill and decode. Replaying on both fresh and deserialized
[T577 example outputs](../examples/verify_openelm.py) rejected 386
of 386 rank edits per installation, up from 38. The changes covered
84 slices, four casts, 38 each of the position ranges, outer
products, repeats, cosines and sines, 76 negations and 32 Swish
outputs. Declaring a BF16 position range while keeping FP32 tensor
descriptors failed on all four graphs. Restored inputs passed.

The [Apple sources](#t320-results) and all eight port files matched
their digests. Compared the forward order at lines 340–399, 456–460
and 503–523 of [modeling_openelm.py](https://huggingface.co/apple/OpenELM-270M/blob/e2b9003235d55a404567faf06e74883081c65e65/modeling_openelm.py)
against a seeded CPU control with two sequences of ten positions.
At each of the 16 published widths, the local FP32 block consumed
seven tokens then three with retained unrotated K/V. The FP64
reference consumed all ten, used complex phases and grouped queries
against an unexpanded key and value bank, and computed Swish as
x times sigmoid(x). Independent residual streams continued across
layers. All 48 output and K/V comparisons passed at absolute and
relative tolerance 1e-5. Parameters were synthetic.

Both native examples still matched all 130 stored tensor descriptors.
All four graph files, the native evidence and the summary matched the
pre-change run byte for byte. AutoConfig still requires custom code.
This local replay does not establish execution of the Apple task.

### T579 acceptance plan

At T578 the paired processor check accepts a changed second SAM
convolution padding. The decoder admits each of 25 separate epsilon
changes in both modes and both parents, even though the image
insertion remains an ancestor of the head. The two [T316 parent
files](#t316-results) and DeepEncoder sources matched their digests.
The OCR task uses the masked image embeddings as the decoder input
and explicitly converts projected logits to FP32.

Require the actual SAM kernel sizes, padding, dilation and strides
for the reviewed canvas. Reuse the existing live RMSNorm arithmetic
check on all 12 blocks and the final norm. Follow both residuals,
Q/K/V inputs, dense and shared projections and the exact head and
cast. Check the release prompt, clean decode, independent same-shape
substitutions and the previous 100 epsilon edits. Keep the original
processor declaration distinct from the local Pillow execution.
Recheck both pinned tokenizers and parent config outcomes.

### T579 results

Both builds first failed eight new cases, then passed 95 OCR/SVG
tests, Ruff and Pyright. Replaying the [T532 graphs](#t532-results)
rejected 100/100 epsilon changes per build, previously zero. Each
parent has 12 pre-attention, 12 pre-FFN and one final RMSNorm per
mode. Same-shaped substitutions at dense, shared and attention
inputs, the last residual, the pre-head state and the final cast
failed independently. The processor check rejected changed kernels,
padding, dilation and strides on the patch projection and the two
compression layers.

The two [decoder sources](#t315-results), [parent and DeepEncoder
files](#t316-results) and two [tokenizers](#t532-results) matched
their archived digests. The paired example with both real tokenizers
retained the 278- and 1,060-position prompts and both 2,710-tensor
inventory matches. Compared to isolated T578 exports, summaries,
Model Evidence and decode graphs were byte-identical. Prefill
differed only in source line numbers.

A separate OCR replay used a 1,280 × 640 RGB array from NumPy
default_rng(579) with uint8 values in [0, 200). Torchvision and an
independently padded canvas matched all 5,603,328 BF16 channel values
including both 640-pixel crops. The release text plus 483 visual
positions gave length 488. The projected inputs and all 24 meta
cache ports reached 489 after one forced text ID. The control
checks the local processor and meta graph, without materializing
learned features or logits.

On the unchanged roots, 5.26.0 still requires custom code and
5.28.0.dev0 rejects the vision subconfig. Neither author task was
executed. Both summaries retain `parent_verified=false`.

### T580 acceptance plan

On the T579 SVG replay, editing the first `topk` from six to five
passed the parent check in both modes. The parent total was identical
in both graphs despite 619 parameter references at prefill and 144
at decode. The two-crop control referenced 619 parameters 1,093 times.
The [archived SVG parent](#t316-results) uses the same visual modules
for crops and the global image and skips them for a cached text ID.

Keep the inventory and public graph fields intact. In the parent
check bind the two indexed expert products and their weighted sum
to the same six choices out of 64 for each position and routed layer.
Cross-check the parameters reachable from logits against the local
model, their storage identities and the matched checkpoint groups.
Count a repeated visual reference once. Exclude the unused CLIP patch
convolution even on prefill. Report per-call references and theoretical
bounds on distinct selected expert elements in the example summary.
Keep expert IDs and actual activation totals unknown.

Exercise both parents, both modes, the shared tiled path, missing
weights, same-storage aliases and altered routing. Repeat the
[T579](#t579-results) offline paired export with real tokenizers on
both builds and compare evidence and graph contents.

### T580 results

Repeated the [paired example](#t532-results) on both [T559
installations](#t559-results) with the pinned tokenizer bytes. The
[SVG parent](#t316-results) at `b639846504cd82058351bd2db65da17c4a848b6c`
uses a separate output head. Lines 403–494 of the archived
`modeling_unlimitedsvg.py` reuse the same SAM, CLIP and projector
for local and global views. The eval branch skips vision on a single
cached text ID. The [decoder](#t315-results) uses greedy top-six
selection without renormalization. This was a static comparison of
publisher sources with the local replay.

Both releases matched all 2,710 header entries. In the local model,
the 620 packed parameters have distinct storage. A tiled prefill has
1,093 uses of 619 parameters on the logits path. The global-only
prefill uses the same 619 once. SAM supplies the patches, leaving
the 602,112-element CLIP patch convolution unused. Decode references
144 decoder and output parameters. The following counts include
whole indexed tables. Each row reconciles with the 3,336,106,240
elements in its own checkpoint.

| Call | Referenced elements | Unreferenced elements | Expert selections | Distinct routed elements |
| --- | ---: | ---: | ---: | ---: |
| SVG, 1,060 positions | 3,335,504,128 | 602,112 | 69,960 | 227,082,240–2,422,210,560 |
| OCR, 278 positions | 3,335,504,128 | 602,112 | 18,348 | 227,082,240–2,422,210,560 |
| Either, one cached ID | 2,934,734,080 | 401,372,160 | 66 | 227,082,240 |

Each of 11 layers addresses six of 64 experts per position. Each
expert has three 896 × 1,280 projections. Only the [bounds](#t568-results)
on the union follow from these shapes. Actual IDs and whole-model
activation counts remain unknown. Both examples retained identical
Model Evidence and decode graphs relative to T579. Prefill differed
only in source lines. Only `parameter_activity` was added to each
summary. Neither replay establishes original parent execution.

In each environment all six selected cases failed before the change,
then passed. `python -m pytest -q tests/test_deepseek_ocr.py` passed
97 tests and the neighboring routing, shared expert and router
policy selection in `tests/test_semantics.py` passed 28. All 44
single-layer top-k edits failed as intended. Changed scale, cross-layer
expert IDs, missing banks, altered sizes, fictitious aliases and
separate parameters sharing storage also failed. Ruff and Pyright
passed.

### T581 acceptance plan

On both T559 captures, remove input edges by graph and destination
port while retaining the descriptors on the nodes. At `26c72ed`,
327/327 Softplus estimates and 15/15 floating scatter estimates
(five sites × three ports) survived removal of the relevant edge.
The formulas alone do not establish the source of their operands.

For Softplus, require a single matching activation edge or a verified
lifted tensor before granting any conditional range or comparisons.
For scatter, require consistent edges through the mask and slot
calculation as well as the three writes' inputs. Reuse the existing
GraphIR port checks. Exercise missing, duplicate and conflicting
edges, valid non-activation inputs and restored paths. Keep invalid
sites unknown and outside subtotals. Replay the 101 native exports
and independently reconcile conditional work per mode on all 179
paths. Preserve valid report contents including the unconditional
subtotals in each build.

### T581 results

On each [T559 installation](#t559-results), rebuilt the operator
census with the following command using the archived GraphIR
directory, 32 reference reports and the 15- and 54-report public
directories in that order.

```sh
HF_HUB_OFFLINE=1 python tests/operator_gaps.py "$tracer" "$root/graphs" \
  "$root/reports" "$root/e/reports" "$root/p73/reports"
```

All 101 native re-exports and the complete census matched T559
byte for byte. Independently multiplied the element count of each
producer output by the consumer repeat count. For Softplus the
count is comparisons. For the scatter it is additions conditional
on the mask, measured from input port 2 even when the destination
has extra capacity.

| Mode | Paths | Softplus sites / expanded | Comparisons | Scatter sites / expanded | Conditional additions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 108 | 165 / 642 | 15,269,888 | 3 / 71 | 82,944 |
| Decode | 71 | 162 / 588 | 2,631,808 | 2 / 61 | 7,808 |

All 327 Softplus sites have unit beta. The nonlinear branch takes
between zero and 17,901,696 exponentials and the same number of
log1p calls. The 90,752 scatter additions require binary masks.
No branch frequencies or mask values were inferred. Removing the
edges by graph and port now withholds all 342 affected estimates
in each build. Valid sibling rows remain available.

Each build first failed five targeted cases and then passed 259
tests across `tests/test_operator_work.py` and
`tests/test_generative_cohort.py`. An additional Softplus self-edge
control failed before the final guard. All seven targeted cases
and both full census replays passed again after it. Ruff and
Pyright passed.

### T582 acceptance plan

At `5708dca`, adding one recorded FLOP per opaque site and updating
both graph summaries to agree was accepted across all 76 locked
and 75 source sites when grouped by path and overload. BLOOM on
5.26.0 has a scaled `baddbmm` with a matrix counter. The checkout
uses SDPA. The differences in indexer namespaces
do not change the shapes of the searches and writes.

In the offline census, verify the observed signatures against live
input edges and the independent product dimensions. Report selected
value/index pairs once, query counts and indexed source writes.
Preserve unknown comparison and kernel costs. Verify the matrix
portion of the scaled add-product separately from output scaling
and addition. Preserve the existing operator categories, public
protocols and totals. Use a small PyTorch control, independent
counter and port edits, then replay both full T559 report sets.

### T582 results

Repeated the [179-path replay](#t581-results). Both builds matched
every T559 census field after removing only `expanded_work` from
the reviewed opaque rows. The 101 native reports on each build were
unchanged. The rows count logical items and keep total kernel FLOPs
null. Selection comparisons and search algorithms are unobserved.

| Operator | Sites | Expanded calls | Paths | Expanded work |
| --- | ---: | ---: | ---: | --- |
| topk | 68 | 2,898 | 37 | 93,194 value/index pairs |
| searchsorted | 5 | 132 | 3 | 1,288,432 queries |
| index_put_ | 2 | 61 | 1 | 7,808 elements written |
| baddbmm, 5.26.0 only | 1 | 24 | 1 | 3,145,728 recorded matrix FLOPs |

The first row includes both routing and sparse attention. These
counts cannot identify which experts ran. DeepSeek V3.2 decode
addresses one 128-wide row per layer. The other 13 cache rows are
outside that indexed write. The two-sample DeepSeek and Qwen4
controls use a separate value row per sample. A CPU control also
checks broadcasting one row across two distinct destinations.

On the locked BLOOM reference, 24 × 16 × 8 × 8 scores each have
a 64-wide inner product. The existing matrix total already includes
two FLOPs per MAC. Adding the broadcast bias and scaling the product
by 0.125 give 24,576 additions and 24,576 multiplications under the
output formula. These separate shape estimates do not increase the
recorded total or assert an instruction count. The source checkout
uses SDPA for this path.

On each site separately, incrementing the node and both matching
summaries was rejected, as was removing one input edge. All restored
paths passed. The locked build rejected 152 edits and the checkout
150.

The new synthetic control first failed for absent detail. The
initial check then missed the two valid batched write layouts and
the independent scale control. After correction, each installation
passed all 260 operator and generative cohort tests and the
`test_einsum_and_baddbmm_flops_parity_with_flop_counter_mode`
calibration. Ruff lint, formatting and full Pyright passed on both.

### T583 acceptance plan

At `e47f64e` the [archive check](#t558-results) preserves conflicting
totals. The V3 FP8 tensors alone would reduce a uniform two-byte
count by 680,571,043,840 bytes. The actual difference is only
680,487,932,640. Reconcile the offsetting FP32 contribution using
each original header span, including scales, buffers and predictor
storage. Require the raw index and the report to agree on the reference
and match all per-dtype rows even when changed rows cancel in aggregate.

For SmolLM-135M there is no conflicting index. Check the raw BF16
declaration and the FP32 spans separately. Report only the hypothetical
difference at the declared width using stored elements once per physical
entry. Require both trace profiles to agree with the declared dtype
in this control. Keep all four failures and the unknown unique inventory
for SmolLM. Extend the offline paired report only. Replay the four
header archives against both T559 graph pairs on each installation.

### T583 results

Repeated the [paired header check](../README.md#checkpoint-shape-and-sharing-evidence)
for SmolLM-135M and the three [T558 DeepSeek pins](#t558-results)
on both T559 installations. Re-exported the local paired documents,
validated the original captures, re-exported their saved graph pairs
and ran `pair_checkpoint`. Removing only the new delta and the
[T571 predictor](#t571-results) diagnostic reproduced the T559
records for all four. The signed difference below is the sum of
stored tensor spans minus the reference in bytes.

| Release | Reference bytes | FP8 difference | FP32 difference | Total difference |
| --- | ---: | ---: | ---: | ---: |
| V3 and R1, each | 1,369,062,772,000 | −680,571,043,840 | +83,111,200 | −680,487,932,640 |
| V3.2 | 1,370,793,842,752 | −681,408,069,632 | +85,334,080 | −681,322,735,552 |
| SmolLM-135M | 269,030,016 | No FP8 | +269,030,016 | +269,030,016 |

Each DeepSeek index equals two bytes per element over all 163
shards. BF16 contributes no difference. FP8 uses one byte less
per element and FP32 two more, including auxiliary tensors. This
explains the arithmetic without establishing how the publisher
generated the index. All three retain `conflict`. The SmolLM
reference is hypothetical. Its config and two traces use BF16,
while all 272 stored tensors use FP32. Its omitted tied head
contributes no additional span. The result remains `mismatch` with
a null verified unique count.

Four tests initially failed. Both builds passed the six selected
cases in `tests/test_checkpoint_cohort.py` and
`tests/test_sharded_headers.py` with
`-k 'dtype_conflict_still or deepseek_fp8_release or smollm_declared'`.
Offsetting dtype edits, missing or changed index evidence, a
conflicting declaration or trace and a spurious unique total failed.
Ruff and Pyright passed on the edited files.

### T584 acceptance plan

At `82fa8e2`, all seven [T510 context fields](#t510-results)
produce the same `unchanged.undeclared` mutation result after deleting
the architecture key, dropping its evidence pointer or inserting
2,048 as a supposed framework default. The first two edits also
leave the gap reason unchanged. These seven pins have explicit nulls
and an unavailable-metadata reason.

In the offline field audit, keep the undeclared classification for
a documented unknown on the three families. Flag invented limits,
missing values and missing or conflicting evidence. Exercise explicit
raw declarations separately. Recheck each configured official
backbone on both builds, including its effective configuration and
supplemental fields, two prompt lengths and a cached token. Preserve
the unknowns unless there is independent evidence of a maximum.
Compare the complete field scorecards against T559.

### T584 results

The three family controls failed first. Both [T559 installations](#t559-results)
then passed 19 context, alias and gap tests across
`tests/test_generative_cohort.py` and `tests/test_config.py`, plus
Ruff and Pyright. Repeated both [field audits](../tests/evidence_mutations.py).
Both original and expansion scorecards matched T559 byte for byte.
All 21 independent edits per installation to the seven reports now
yield `unverified_observation`. An explicit declaration still scores
against its source. A new effective framework limit will require
rechecking the seven unknowns.

Used the BLOOM-560m and Mamba-130M HF reference configs plus the
four additional state-spaces Mamba and Falcon-Mamba-7B expansion
configs. The latter five snapshot config files matched the pinned
header archive copies byte for byte. Built each complete
`AutoModel` with its original config on meta. Neither installed
configuration class mapping nor the live backbone supplied a
maximum through `compare_framework_fields`.

On each build, ran 17- and 33-token prefills with `use_cache=True`
followed by one additional token with the returned cache. All 14
pairs returned the expected hidden shapes. BLOOM's 24 ALiBi layers
grew their key history by one. The six recurrent models retained the
convolution and recurrent state shapes in all 296 layers. The Mamba
operations used PyTorch reference implementations. The two finite
lengths establish only those paths. There is no justified numerical
maximum or unlimited-context claim. Coverage stays at 1,659/1,666
with seven unknown limits.

### T585 acceptance plan

At `f2d99e8`, the [T557 summary](#t557-results) groups all 76 pins
together. The family table contains only terminal status. A recount
of T559 activation inputs including graph outputs found 45,601 prefill
and 26,856 decode ports in the lock, versus 45,583 and 26,836 in
source. The 69 pairs in each build have one matching edge per port.

Keep the terminal status table. In the batch summary report the same
stage denominators for the whole cohort and each declared family.
Record the actual full inventory before layer checks, distinguish
the number of nodes with explicit formulas or matched SDPA from all
traced operators, and count validated activation inputs separately
by mode. Count original layers checked at cache execution. A valid
port establishes agreement between the two descriptors and the edge.
It cannot establish that the chosen producer has the intended meaning.
Preserve failures, unknowns, the gated exclusion and the unobserved
numerical stage. Test displaced and incomplete measurements plus
missing and duplicated links. Compare both full batches with T559.

### T585 results

Rebuilt both batches offline on each installation. All 69 native
reports are byte-identical to T559. Added the measurements across
38 declared families and independently counted the destinations
of all edges in both graphs for every passing pin.

| Measurement | Lock | Source |
| --- | ---: | ---: |
| Original configs observed / rejected / unknown | 70 / 1 / 4 | 70 / 3 / 2 |
| Prefill activation ports | 45,601 | 45,583 |
| Decode activation ports | 26,856 | 26,836 |
| Prefill formula nodes / operators | 11,497 / 35,644 | 11,497 / 35,636 |
| Decode formula nodes / operators | 6,775 / 22,215 | 6,775 / 22,205 |

Each build counted 3,935,868,187,072 parameter elements summed
across the 69 independent inventories, 2,770 original cache layers
and 2,770 verified layer labels. All 468 cache edits failed. The
six unresolved pins and one gated exclusion are unchanged. None
of the 75 eligible pins has measured release-weight inference.
The focused tests failed first and all 203 cohort tests passed
afterwards in both environments. Ruff and Pyright passed.

### T586 acceptance plan

At `0122ca7` the T559 attention and normalization replays are
executable. The seven other totals depend on separate one-off
probes. Use the same offline pin, graph, native report and official
meta-model checks as the attention replay. For each edit require
a passing original, rejection by the intended check, restoration
even on exceptions and a passing restored graph. Fail if an edit
has no effect, the check is unavailable, a different error occurs
or counts drift within a group. Exercise these failure cases with
a small graph before replaying all 69 pairs in both installations.

Retain the T559 selectors, including the four sampled additions per
Zamba mode. Compare per-mode KV axes, per-operation MLA and expert
arithmetic, per-family dense, expert edge and hybrid sites and
per-input batch axes. No new verifier or protocol field is needed.

### T586 results

Use the [T546 captures](#t546-acceptance-plan) and both local
config caches in the environment that created them.

```sh
HF_HUB_OFFLINE=1 python tests/path_mutations.py "$BIN" "$ROOT" "$EXPANSION_CACHE"
```

Both builds returned identical output on the T585 captures. The
command rejected 2,581/2,581 edits per installation and verified
each original before and after the edit. The first replay exposed
two cases where a required check becomes unsupported on the edited
graph. Replacing the expert reduction removes the routing anchor.
Removing an input to a cast after the reduction can leave routing
intact but remove the evidence for shared aggregation. Require
these outcomes only at the corresponding sites.

| Isolated change | Rejected | Of which missing evidence |
| --- | ---: | ---: |
| KV repeat axis | 196 | 0 |
| MLA stride, subtraction or complex representation | 88 | 0 |
| Dense block | 90 | 0 |
| Expert arithmetic | 672 | 42 |
| Incoming expert or residual edge | 1,134 | 44 |
| Hybrid residual coefficient | 86 | 0 |
| Token, mask or position batch axis | 315 | 0 |

The other 2,495 edits produced explicit failures. The 86 cases
above are a subset of the rejections. Unavailable checks on clean
inputs always fail the replay. The two new tests first failed on
both installations. All 205 cohort tests then passed on each, as
did Ruff and Pyright. No learned weights were involved.

### T587 acceptance plan

Qualify `01e7a4e` against [T559](#t559-results) in the same two
offline installations. Run the warning-gated Python suite with
generator tests, Rust with PyO3 and standalone readers, wasm32
compilation, Clippy, formatting, Ruff and Pyright. Compare warning
sites, messages and categories. Require identical reference and
public native reports per build, original revisions, exclusions and
failure stages. Reconcile T585 depth totals, T586 controls, attention,
normalization and cache edits. Compare legacy and current reader
profiles, field scores, archive layouts and operator totals. Isolate
the new predictor, byte-delta and work measurements before comparing
older records. A new observation cannot upgrade a blocked release.

### T587 results

Checked `01e7a4e` offline on CPython 3.12.9 and PyTorch 2.15.0 with
Transformers 5.26.0 and local 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. All comparisons with
[T559](#t559-results) use the corresponding build. Counts below
are per installation unless marked standalone.

Ran the [two batches and reference export](#t546-acceptance-plan)
under new roots. Both batches returned 1, with 15/19 and 54/56
strict passes. The [six original blockers](#t558-results) retained
their revisions and failure stages. Gated Llama remained separate.
The 69 public and 32 reference reports matched T559 byte for byte.
The reference conformance counts were identical. The offline
batch rows now finish at `report` on success. Their new fields
cover 69 full parameter counts, activation port counts and output
sharing checks, 31 normalization results outside the 38 dense
decoders and 18 routed decoder batch estimates. All other successful
row fields matched T559.

* Recomputed the [T585 breakdown](#t585-results) across 38 families,
  including all 2,770 original layers. For each of 18 routed models,
  recomputed distinct expert and parameter bounds from original
  layer banks for eight prefill tokens and one decode token.
  All 36 paths agreed. Actual expert IDs remain unknown.
* Rejected 468 cache changes and 288 attention edits. The
  [normalization replay](#t560-results) rejected 138 final and 720
  internal edits. The [additional controls](#t586-results) reproduced
  all seven groups of rejections, including 86 losses of evidence.
  The suites can target the same sites.
* Python and Rust readers agreed on all 69 public decode profiles.
  Native validation, v1.0 and v1.1 examples and invalid inputs passed
  their expected checks. Both field scorecards were byte-identical
  to T559. Across 98 components, 1,219 fields matched, 440 were
  verified inactive and [seven limits](#t584-results) remain unknown.
* The 179-path census matched T559 after separating the new
  [opaque operator measurements](#t582-results). It covers 108
  prefill and 71 decode paths. Unknown kernel cost stays unknown.
* Of 70 offline paired files, 69 matched the T559 replay byte for
  byte. The only difference was the five new
  [Phi generation observations](#t576-results) in the built-in
  control. For the public cohort, 62 archives matched, three
  retained index conflicts, one retained its dtype mismatch and
  three were unavailable. Removing just the four new predictor
  and four byte-delta records reproduced the previous layout audit.

Rust passed 93 tests with CLI and PyO3 per build. The standalone
evidence and reader targets passed 27 and two tests. Rust formatting,
no-default-feature host and wasm32 checks and all-target Clippy with
warnings denied passed. Clippy covered default, CLI and standalone
builds. Ruff lint and format and both full Pyright runs passed.

The command `python tests/check_warnings.py --with-generation -q -rs`
passed 2,387 tests in each environment, up 134 from T559. This
included 102 optional generator cases, up 14. The locked run took
877.12 seconds and the source run 871.34 seconds while the separate
capture jobs ran concurrently. All 19 warnings on eight default
tests matched T559 by test, category and message after sorting
tensor names. There were 18 export assignment warnings and one legacy
weight normalization warning. Optional generation tests emitted none.

These checks qualify the observed structural and meta paths. Release
weight inference remains unknown on all 75 eligible public pins.

## P337–P343 Generative residual and embedding verification

At [T587](#t587-results) the public checks accept 113 isolated
changes on 21 of the 69 passing pins in each installation. These
are artificial edits to the captured graphs. They do not indicate
defects in the published models. A zero addition coefficient can
remove a branch without changing its dimensions. Moving SiLU from
gate to up preserves the operators and parameter counts. RWKV
prefill also accepts a mask as the embedding index.

1. Replay those edits with the existing offline cohort loader.
   Require identical native reports after editing and separately
   track four already detected Qwen2.5 controls. Reject changed
   denominators, broken originals and unrelated exceptions.
2. On non-hybrid routed decoders follow the two live normalization
   inputs, checking the skip, attention projections, Granite scales
   and inter-layer handoff. Reuse the existing SwiGLU check for
   dense blocks in mixed stacks and require their own down projection.
3. In recurrent verification check the Mamba residual cast and mixer
   output, then both RWKV additions, normalization and rescaling.
   Run the RWKV handoff in both modes. Keep decode state evidence
   separate from prefill.
4. Check the token lookup alongside the existing output and sharing
   checks. Reject a wrong input even with identical dimensions.
5. Run both Python suites, static checks and offline replays with
   the T587 locked and source installations. Require all 69 clean
   pairs to pass unchanged, 42 attention, 12 SwiGLU, ten selective,
   48 RWKV and one token-source mutation to fail, and four dense
   controls to stay rejected. Preserve all existing strict outcomes.

Use existing GraphIR edges, parameter ownership and the effective
configuration. No new evidence fields or framework dependencies
are needed. Missing required links cannot establish a match. Keep
the six original release failures and numerical inference outside
the claims of these structural tests.

### T588 results

Run against the corresponding [T587](#t587-results) captures
with the same offline Python and native CLI installations.

```sh
HF_HUB_OFFLINE=1 python tests/residual_mutations.py "$BIN" "$ROOT" "$EXPANSION_CACHE"
```

Before the fixes both runs returned 1 with 113 accepted edits on
21 pins. The four Qwen2.5-7B-Instruct controls failed as expected.
All 69 original pairs passed the targeted checks. For each of 117
edits the activation port count and exported native evidence were
unchanged. Replaying each original target after its edits passed.
The new test first failed without the replay helper, then passed
in both installations. Ruff and Pyright passed.

### T589 results

Both installations first accepted a zero attention coefficient
on an unfolded Qwen3-MoE graph. The new checks follow the two
weighted normalization inputs to the corresponding additions.
They also require the local attention inputs, output and Granite
multipliers. An FP32 identity cast can feed both paths.

All 16 focused tests passed per build, including missing edges,
wrong projections, reordered nodes and the MLA variants. The
[T588 replay](#t588-results) rejected 42/42 attention edits across
15 pins in nine families and all four controls. The other 71
edits remained detectable as misses. All originals, Ruff and
Pyright passed.

### T590 results

The folded Dots control accepted a gate/up swap before the fix.
Read every original MLP in the group to check the dense label,
including the configurable V3.2 schedule. Both projections must
consume the post-attention norm. SiLU must act on gate, and the
down projection must reach the live residual.

Both installations passed 24 focused tests, Ruff and Pyright.
The [T588 replay](#t588-results) rejected all 12 swaps on the six
mixed pins and retained the 42 attention and four control
rejections. All originals passed. There were 59 remaining misses.

### T591 results

A zero coefficient first passed on Falcon-Mamba. The unfolded
BF16 Mamba control exposed a separate false rejection. The
official mixer calls A_log.float() twice. FP32 exports reuse
the earlier cast, while BF16 exports read the parameter twice.
The live decay operand now establishes the parameter in both
modes independently of graph order. A same-shaped weight from
the preceding layer fails. The residual must preserve the stream
even when the norm casts down from FP32.

Both builds passed 20 focused tests, including reversed nodes,
missing edges, both residual precision policies, folded graphs
and direct ATen exports. The [T588 replay](#t588-results) rejected
ten selective residual edits with all 69 originals intact and
49 RWKV edits remaining. Ruff and Pyright passed.

### T592 results

Both builds initially accepted a zero coefficient in prefill.
The new traversal checks the two live additions in reverse from
ln_out, including the initial pre_ln, receptance gates, squared
ReLU, per-block output weights and periodic divisions. A second
negative control showed that merely finding the readout buffer
could miss a duplicated write. Prefill now requires one write per
position and checks that its ratio uses the current projected value.
This does not certify every step of the accumulator recurrence.
Decode retains its independent five-plane state checks.

Each build rejected 48/48 public residual edits, with one token
substitution remaining. Eleven focused tests passed, including
folded and unfolded controls, disabled rescaling, wrong divisors,
rewired skips and missing edges. Ruff and Pyright passed.

### T593 results

RWKV prefill initially accepted the mask as the embedding index.
The output projection check now binds its live lookup to the first,
unique input_ids declaration, the corresponding int64 placeholder
and its verified edge. Both builds passed 14 focused tests, Ruff
and Pyright. The [T588 replay](#t588-results) now exits zero on
both installations with all 113 edits and four controls rejected.

As a separate check on the same 69 pairs, redirected port 1 with
the replay helper to attention_mask for prefill and position_ids
for decode, restoring input_ids after each edit. Both builds
rejected 69 masks and 68 position inputs and accepted the restored
graphs. RWKV decode has no position_ids. The 137 substitutions
include the T588 token edit and are not additive.

### T594 RWKV batch probe

The two-row ATen control exposed a shape conflict in both
installations. The public [RWKV-4-169M](https://huggingface.co/RWKV/rwkv-4-169m-pile/tree/46bdc280eb97b6141d5d51a935e0c4870ecaefcc)
config reproduces it without loading weights. Keep the original
batch-one pass scoped to its input profile.

| Batch | Prefill logits | Decode logits for one token per row | Strict result |
| ---: | --- | --- | --- |
| 1 | [1, 8, 50277] | [1, 1, 50277] | pass |
| 2 | [2, 8, 50277] | [2, 2, 50277] | fail on `field:decode_output` |
| 3 | [3, 8, 50277] | [3, 3, 50277] | fail on `field:decode_output` |

Repeat [the public replay](../tests/generative_cohort.py) for the
RWKV pin with `batch_size` set to 1, 2 and 3 on **both** traces,
`seq_len=8`, `cache_len=13` and `enrich=False`. Export the pair
with the native CLI and run `verify_sources` and `evaluate` with
the same captured identity and both required modes. Native v1
validation passes for all three pairs. Strict verification rejects
the two expanded outputs independently of the GraphIR state check.

For an independent CPU shape check use a fresh seeded
`RwkvForCausalLM` with three layers, hidden size 32, intermediate
size 64, vocabulary 128 and `rescale_every=2`. Prefill seven
positions and pass the returned state to the model with one new
token per row. CPU and meta results both have shape [B, B, 128]
at the three tested batch sizes. In the first attention mix the
current term has shape [B, 1, 32] and the shifted term has shape
[1, B, 32]. The time dimension expands before the output head.
Preserve these observations even when the wrapper and the framework
agree. Slicing the final output cannot establish independent rows.

Run the [independent row test](../tests/test_upstream.py) with
`python -m pytest -q tests/test_upstream.py -k rwkv`. The first
direct comparison failed on [2, 2, 128] versus [2, 1, 128]. With
seed 19 and consecutive token IDs, decoding each row separately
matched the final position of a full forward pass within 0.000002.
Adding 31 to only the last row's seven history tokens changed the
first row's final logit vector by up to 0.446 at batch two and
0.833 at batch three. Both `output_projection` and
`recurrent_geometry` rejected the expanded graphs. These numerical
controls used a tiny randomly initialized model. They establish no
logit values for the public checkpoint.

### T594 results

Qualified `f46078e` offline with CPython 3.12.9, PyTorch 2.15.0,
Transformers 5.26.0 and 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Counts below are
per installation. Use the [T546 commands](#t546-acceptance-plan)
under fresh roots and the [T588 replay](#t588-results) against
both the original and new captures.

Both public batches returned 1 as expected. The summaries matched
[T587](#t587-results) byte for byte, including 15/19 and 54/56
strict passes, the failure stages of [six releases](#t558-results)
and the gated Llama exclusion. All 69 public and 32 reference
reports and the reference conformance summary were unchanged.
The 179 paths include prefill and decode for all 69 passing pins.

| Independent single edit | T587 misses | T594 rejected |
| --- | ---: | ---: |
| Zero attention residual coefficient | 42 | 42/42 |
| Exchange dense gate and up operands | 12 | 12/12 |
| Zero selective residual coefficient | 10 | 10/10 |
| Zero RWKV residual coefficient | 48 | 48/48 |
| Replace token IDs with the mask | 1 | 1/1 |
| Total across 21 public pins | 113 | 113/113 |

The four dense controls stayed rejected. On the original captures
we removed one edge at a time from the 100 affected additions
(two inputs each), the 12 dense down projections (activation) and
all 138 token lookups (indices). All 350 edits failed. All 200
explicit unit coefficients (`1` and `1.0`) and 42 reversed node
lists passed after restoring the edges. The controls overlap and
do not increase the public denominator.

The [attention](#t538-results), [normalization](#t566-results)
and [additional path](#t586-results) replays matched the T587
results exactly, rejecting 288, 858 and 2,581 edits respectively.
The replay checked 2,770 original cache layers and rejected all
468 cache edits.
The [operator census](../tests/operator_gaps.py) matched T587
across all 108 prefill and 71 decode graphs.

Of the 179 raw graph files, 176 were identical to T587. One Qwen3
embedding fixture had a new temporary directory. OLMo 3 exported
the two rotary tables in the opposite order in both modes. Each
consumer retained the correct frequency buffer and scale. In both
orders and modes we changed each of four sine and cosine inputs
one at a time. Swapping the source with its counterpart on the
other branch or substituting just the other scale produced 32
rejections. Restoring each input passed.

Additional two-row ATen traces used three unfolded layers, width
32, intermediate size 64, prefill length five and decode history
seven, in FP32 and BF16. Granite MoE, DeepSeek V3.2 with a
sparse/dense/sparse schedule, Mamba and Falcon-Mamba passed both
modes. RWKV passed prefill. The [RWKV batch probe](#t594-rwkv-batch-probe)
explains the two decode conflicts outside the original profile.
These 20 traces are synthetic controls.

Both field scorecards matched T587. Of 1,666 fields, 1,219 matched
and 440 were verified inactive. The [seven context limits](#t584-results)
remain unknown. Python and Rust readers agreed on all 69 public
decode profiles. Legacy v1.0 and v1.1 examples and invalid controls
retained their expected outcomes.

Rust passed 93 CLI and PyO3 tests per build. For the offline mock
module tests, set `HF_MODULES_CACHE` to a fresh writable directory
before running Cargo. The default cache was read-only on the first
attempt. The standalone Rust suite passed 22 unit and 27 evidence
tests and the standalone reader passed two. Host and wasm32 checks,
Clippy with warnings denied, Rust formatting, Ruff lint and format
and both full Pyright runs passed.

The full `python tests/check_warnings.py --with-generation -q -rs`
run passed 2,420 tests including 102 optional generator cases in
each environment. It took 946.73 seconds on the lock and 956.87
seconds on the source build. All 19 warnings matched T587 across
eight tests by origin, category and message after sorting tensor
names. There were 18 assignment warnings during export and one
legacy weight normalization warning.

The RWKV independent row test was added after collection. A separate
`python tests/check_warnings.py -q -rs tests/test_upstream.py` run
passed all 164 tests including that case on each installation. Final
collection lists 2,421 distinct tests with all 2,387 T587 cases
retained. No public weights were loaded. Structural verification
does not establish numerical equivalence on trained weights.

## P344–P351 Recurrent arithmetic and state verification

At [T594](#t594-results), setting the coefficient of the second
operand of one floating tensor addition or subtraction to zero
escaped detection in 193 of 618 sampled locations per installation.
These synthetic edits on 12 public pins preserved native evidence.
An independent RWKV edit also replaced a previous numerator with
the denominator of the same shape. Native summaries and shape
checks alone cannot distinguish these changes.

1. Repeat the bounded sample on the same authenticated offline
   graph pairs. Keep the 193 recurrent examples, already detected
   controls and the extra edge substitution separate. Require
   original pairs to pass and changed native evidence to fail the
   experiment. Do not expand the public denominator.
2. Check the actual bias, update and readout branches of Mamba
   and Falcon-Mamba, Mamba2 grouped blocks, Gated DeltaNet and
   Zamba. Include prefill chunk operations and unfolded heads.
   Require the expected sign and default or explicit unit alpha.
   Exercise missing inputs and same-shape substitutions separately.
3. On RWKV follow each output write back through the ratio, stable
   exponentials and previous state. Distinguish the current-token
   bonus from the decay used in the next state. Check decode cache
   planes and the ordered zero-state scan independently. Do not
   require a terminal write that logits-only prefill omits.
4. Compare fresh public captures, reference reports and regression
   tests on locked and source Transformers. Require all edits to
   fail in the intended checks, unchanged strict outcomes and
   clean unit-coefficient controls. No protocol, dependency or
   downstream edits. This verifies the sampled graph structure.
   Numerical equivalence on trained weights remains unknown.

### T595 results

Use the [T594](#t594-results) environments and captures.

```sh
HF_HUB_OFFLINE=1 python tests/recurrent_mutations.py "$BIN" "$ROOT" "$EXPANSION_CACHE"
```

Both runs returned 1. All 69 original pairs passed. For each of
12 target pairs sample the first eight floating binary additions
or subtractions per mode, relative module scope, operation and
second operand role (20 for RWKV). This retains 250 of the 618
original probes. The 368 excluded controls were outside these
recurrent scopes. The two installations each rejected 40 selective
prefill and 17 RWKV controls. Both missed 15 selective, 28 grouped,
15 DeltaNet, 32 Zamba and 103 RWKV edits. Substituting the previous
denominator in the numerator of the second RWKV read also passed.
All 251 native reports and activation port counts stayed unchanged.
The isolated mutation test passed in both builds after adding
the missing replay. Ruff and Pyright passed.

### T596 results

Both builds accepted zero on the first decode addition before
the fix. Follow the softplus input, cache write and gated D
feedthrough in the official selective update. The FP32 graph
reuses a cast while BF16 reads the uncast signal. Repeating the
retained term as the drive now gives a mismatch. Both builds
passed 25 selective tests, the five original pairs and both
explicit units. Each rejected all 55 sampled edits including the
15 decode misses. Ruff and Pyright passed.

### T597 results

The original Bamba prefill accepted a missing term. Check the
cumulative tail difference, diagonal and carried reads and D
skip on the projection path. Decode also checks the input shared
with the drive. Each installation passed 12 grouped and hybrid
tests and rejected all 28 coefficient edits on Bamba, two Granite
hybrids and Nemotron-H. Both explicit unit spellings passed.
Ruff and Pyright passed.

### T598 results

Both builds accepted zero on the decode bias before the fix.
The prefill check follows all solved rows by destination and
matches the state used to read and correct each chunk. A synthetic
65-token trace rejects returning to the initial state at the second
chunk. Both builds passed 34 focused tests and the Qwen3-Next
originals with implicit and explicit unit coefficients. All 12
sampled prefill edits and three decode edits failed in each
installation. Ruff and Pyright passed.

### T599 results

The first prefill bias edit passed on T598. Both builds now
check the common scan on every head and reject all 16 prefill
and 16 decode edits on Zamba-7B-v1. Both unit spellings pass.
Unfolded six-layer controls replace the second head's D branch
with the first in ordinary and hybrid layers. Each installation
passed 33 Zamba and selective tests. Ruff and Pyright passed.

### T600 results

The original second-token substitution escaped both installations.
For each written output, recover the incoming numerator, denominator
and peak from the two stable exponentials. Check the transition
that feeds the next read and the FP32 initial values. An unused
terminal update is outside this logits-only claim. Each build
passed 13 focused tests including a single-token BF16 control.
All 60 coefficient edits and the independent history substitution
failed on the original prefill, and both unit spellings passed.
Ruff and Pyright passed.

### T601 results

The original decode accepted a zero time bonus coefficient.
The stable read and the stored update now independently recover
the same incoming cache planes. Check each shifted term against
its own complement and check the destination of the ratio write.
Both builds passed 15 focused tests with FP32 and BF16 controls,
rejected all 60 decode edits and retained the 61 prefill rejections.
Both explicit unit spellings passed. Ruff and Pyright passed.

### T602 additional controls

On the T594 pairs, change each sampled sign and remove each
operand separately. Reverse the node list without changing any
links. At T601, both builds detected all 250 sign changes but
missed three of 500 operand removals in RWKV prefill when calling
`recurrent_geometry` directly. The whole cohort checks activation
ports separately. Seven of 24 original graphs failed after reversal.
Zamba and the two Granite hybrids reused the output parameter
at the embedding. The grouped BF16 decay can read its parameter
twice. Resolve both by their actual use, check both terms of the
shifted mix and require all of these controls to pass before T602
closes.

### T602 results

Both installations used CPython 3.12.9 and PyTorch 2.15.0. The
lock used Transformers 5.26.0 and the source build used 5.28.0.dev0
at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Follow the
[T546 commands](#t546-acceptance-plan) for the two public batches
and conformance, using fresh directories, then the
[T595](#t595-results) and [T588](#t588-results) replays.

The extra controls first failed five synthetic cases per build.
The embedding consumer no longer overwrites the tied LM projection.
The grouped decay follows the live exponential back to its parameter.
Both shifted RWKV terms now require the correct complementary weight.
The repaired checks passed the 24 reversed node lists and both
explicit units on each sampled coefficient. For the same 250 sites
in the original captures, swapping addition and subtraction failed
250 times. Removing one activation edge or clearing one weight ID
failed 458 and 42 times respectively. These are direct calls to
`recurrent_geometry`, separate from native report validation.

| T595 replay on fresh captures per build | Rejected | Previously missed |
| --- | ---: | ---: |
| Mamba and Falcon-Mamba | 55 | 15 |
| Bamba, Granite MoE Hybrid and Nemotron-H | 28 | 28 |
| Qwen3-Next | 15 | 15 |
| Zamba | 32 | 32 |
| RWKV coefficients | 120 | 103 |
| RWKV history substitution | 1 | 1 |
| Total | 251 | 194 |

All 251 edits preserved the native report bytes and activation
port counts. Separate prefill checks set one coefficient at a time
to zero on the T594 captures. The DeltaNet check rejected all 70
binary additions and subtractions, including 63 row corrections.
Zamba rejected all 1,520 additions on 152 heads in 76 layers.
RWKV rejected 1,080 additions and subtractions on the live
two-dimensional accumulator paths in 12 layers. The samples
overlap and do not add releases to the public cohort.

The public batches returned 1 with the expected outcomes. Running
both batches again after the additional fixes preserved the T594
summaries and all 69 public native reports byte for byte. The
strict results are 15/19 and 54/56 with the [same six unresolved
releases](#t558-results) and one separate gated exclusion. The 32
reference reports, conformance summary and operator census over
179 paths matched T594. Of 179 raw graphs, 176 matched byte for
byte. The Qwen3 fixture changed temporary paths and OLMo 3 emitted
the two frequency tables in the opposite order in both modes,
retaining the correct scales. The 117 residual and embedding controls
also retained their expected rejections.

Both runs of each command passed without warnings. The two
selections covered 646 and 805 tests per installation.

```sh
python tests/check_warnings.py -q -rs tests/test_semantics.py \
  tests/test_generative_cohort.py tests/test_checkpoint_cohort.py tests/test_upstream.py
python tests/check_warnings.py -q -rs tests/test_deepseek_ocr.py \
  tests/test_lerobot_vla.py tests/test_verify.py tests/test_xlstm.py tests/test_deepseek_v41.py
```

Ruff lint and formatting and both Pyright checks passed. The
full optional generation sweep and Rust unit suites were not
rerun. The native CLI was used for evidence replay. These
offline checks used no trained model weights and do not
establish numerical equivalence.

## P352–P357 recurrent numerical verification

### T603–T608 acceptance plan

T602 verifies the recorded operators. Existing CPU prefix vs cache
tests also compare two paths in the same implementation. On both
installations, seed 603, the two-layer 32-wide Mamba fixture and two
six-token rows, temporarily zeroing D inside `mamba_scan_forward`
on both paths changed logits by up to 0.7982195. The last-token
difference between the altered paths was only 4.77e-7. Both cache
planes in both layers still agreed. A common mistake can pass that
comparison.

Add offline synthetic controls alongside the other calibration
programs in `tests`. Use tiny seeded CPU inputs and parameters, no
trained weights, remote code or public evidence changes. Compare
official FP32 mixers with independent FP64 calculations from the raw
inputs and parameters. Derive convolution windows and states from
scratch. Require matching dimensions and finite values before checking
errors. Compare every prefill output and the returned state after
prefill and consecutive single-token steps. Include short inputs,
chunk boundaries, independent rows, and deliberate one-term changes.
Report the family, stage and failing tensor. Count only exercised
profiles and keep synthetic observations outside release denominators.

1. T603 covers the selective state equation, the direct D path,
   time bias and Falcon-Mamba normalization. Reject a shared skip
   omission even when both official paths agree.
2. T604 adds Zamba's independent per-head parameters and interleaved
   input. Test a same-shape head swap.
3. T605 exercises grouped state updates and gated group normalization
   in three implementations. Check before, at and after a chunk end.
4. T606 compares the chunk algorithm with a token-wise gated delta
   recurrence including grouped key heads and unequal dimensions.
5. T607 derives RWKV scores from all prior keys and ages. Keep
   single-row decode and the known multi-row failure separate.
6. T608 runs exported decode on real CPU tensors, compares logits
   and state handoffs, and separates precision-specific comparisons
   from the FP64 reference. Report unsupported paths explicitly.

Run each selection on the locked and source installations. Finish with
the existing recurrent and generative regression tests, Ruff and
Pyright. Revisit a public numerical evidence field only when there is
a reproducible numerical observation on the identified release.

### T603 results

Both installations passed the 13 initial tests in
`tests/test_recurrent_numerics.py`. Eight two-row profiles with
prefixes 1, 3, 4 and 5 checked the first mixer, using seed 603.
The independent calculation rebuilds the causal window and
applies the decay and input outer product at every position. It
includes the Falcon-specific unweighted RMS steps. The per-element
budget is 2e-6 absolute plus 2e-5 times the absolute reference.
All 72 tensor comparisons had maximum absolute error below 1e-5.
The shared D omission still passes model prefix vs step, and fails
the independent prefill output check. Missing, broadcastable,
non-finite and sign-changed observations were rejected.

### T604 results

Both builds passed the 17 cumulative tests. The Zamba two-head
fixture uses distinct seeded input and time projections. A zero
projection would hide a cross-head substitution. Prefix lengths
1, 4 and 9 added 27 tensor comparisons below 1e-5 absolute error.
Reversing only the two input projection heads during decode
failed on the first recurrent state, with dimensions intact.

### T605 results

Both builds passed 35 cumulative tests. Bamba, Granite MoE
Hybrid and Nemotron-H used eight heads, two groups and an
eight-token chunk. Prefills of 7, 8, 9 and 17 tokens and two
single-token updates added 108 tensor comparisons below 1e-5
absolute error. Swapping the two B groups failed the retained
state check in all three families. Swapping only the C groups
preserved that state but failed the projected output in all three.

### T606 results

Both builds passed 41 cumulative tests. Qwen3-Next used two
16-wide key heads and four 8-wide value heads. The reference
applies the transition exp(g) (I − β k kᵀ) and adds β k vᵀ.
It uses neither the triangular chunk solver nor the framework
decode routine. Prefills of 1, 63, 64, 65 and 129 tokens and
the two subsequent steps added 45 comparisons below 1e-5
absolute error. Adding the previous prediction to the value
to cancel the correction failed the first decode state check.

### T607 results

Both installations passed all 51 cumulative tests. For block 1
(zero-based), compute a causal score matrix from token ages and
apply the current-key bonus only to the read. Rebuild the stored
peak, numerator and denominator separately and evaluate the
feed-forward branch. Prefixes 1, 5 and 17 with one row added 54
comparisons below 1e-5 absolute error. Erasing any of the five
planes failed at that plane on the first step. With two and three
rows, prefill agreed but the first decode returned [B,B,32] for
[B,1,32] on both builds. These two detected conflicts are excluded
from the successful numerical profiles.

### T608 results

Both runs used CPython 3.12.9 and PyTorch 2.15.0 on CPU. The locked
Transformers was 5.26.0. The 5.28.0.dev0 source tree was
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8` at
`/Users/hal/build/google-ai/transformers`. Run from the repository
root with each environment activated. Use a separate output path for
each run.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python tests/check_warnings.py -q -rs tests/test_recurrent_numerics.py
python tests/check_warnings.py -q -rs tests/test_semantics.py \
  tests/test_generative_cohort.py tests/test_checkpoint_cohort.py tests/test_upstream.py
python tests/recurrent_numerics.py > recurrent.json
```

The last command intentionally exits 1 when any comparison is in
conflict or unavailable. Inspect the JSON before interpreting the
exit code. Both builds returned identical records for all 57
synthetic profiles, including the same two [RWKV conflicts](#t607-results).
An unavailable operator is unknown. Counts below include only completed
comparisons in successful profiles. Each group uses distinct inputs
and methods.

| Check per installation | Profiles passed | Compared tensors | Largest absolute error |
| --- | ---: | ---: | ---: |
| Official FP32 block or mixer vs independent FP64 history | 31/33 | 306 | 3.121e-6 or less |
| FP32 exported programs vs eager execution | 8/8 | 158 | 1.491e-7 or less |
| BF16 exported programs vs eager execution | 8/8 | 158 | 0 |
| FP16 exported programs vs eager execution | 8/8 | 158 | 0 |
| Additional isolated-row logits on those FP32 export profiles | same 8 | 16 | 4.769e-7 or less |

The first group covers the individual modules in T603–T607.
The export group uses all eight tiny models with all layers, one
row for RWKV and two for the others. Seed 608 supplies the same
initial model parameters to native execution and a separate copy
bound to the tracer's prepared wrappers. Check each input shape,
name and dtype against the meta plan. Export with different token
IDs and zero cache examples, then execute the static programs with
the real fixture inputs. Prefill compares five positions without
cache output. Native prefill supplies the initial history separately.
The first exported decode returns the history for the second.
The check compares every named output with the official model and
rejects input mutation. FP32 decode additionally compares each row
with its own full prefix. No draft export was accepted.

These programs test wrapper and PyTorch export behavior. They do
not execute serialized GraphIR, measure reduced-precision accuracy
against FP64, or establish checkpoint inference quality. The
fixtures use no release weights or remote code. The original
69/75 strict public result remains a separate T602 measurement.

All 68 numerical tests and 646 related regression tests passed
without warnings per installation. Failure controls include swapped
layer states, a wrong dtype, a missing output and erased history.
Ruff lint and format passed across 84 files. Pyright passed on
`src tests` in both environments. The full optional generation
sweep, public release batches and Rust suites were not rerun.
No protocol or production code changed.

## P358–P362 attention numerical verification

### T609–T613 acceptance plan

At T608 the recurrent references cover individual mixers. The long-cache
checks compare decoder calls that share the same attention implementation.
On both builds, a two-layer Qwen3 with seed 609, width 48, four 16-wide
heads, two KV heads, theta 4096 and two seven-token rows illustrates the
gap. Doubling layer 0's score scale in both calls left the last-token
logits within 1.193e-7 of each other. Compared with the original, the
largest probability and logit changes were 0.273704 and 0.090092.

Keep the controls offline in tests. Use fresh full prefixes and raw
seeded parameters to derive FP64 expectations without calling framework
attention, rotary, router or cache code. Check official FP32 execution
on two distinct rows at prefill and two single-token steps. Use T603's
tensor and error checks. Locate disagreements by stage, layer and field,
distinguish unavailable evidence and keep the synthetic denominator
separate from release counts.

1. T609 uses complex phase multiplication, grouped score products and
   both residual branches through the vocabulary head. Check every
   layer and challenge scale, head order and missing probabilities.
2. T610 derives legal keys from physical indices and padding separately
   from rotary positions. Exercise mixed Qwen3 layers before, at and
   after eviction. For width four, the fifth query can read positions
   1–4 and the next step retains 2–4. Exclude fully padded queries.
3. T611 reconstructs DeepSeek-V3 latent and shared rotary cache slots
   separately from expanded keys and values. Cross direct and low-rank
   Q with split-half and interleaved rotary inputs.
4. T612 adds one routed layer. Rank groups by their two best corrected
   scores and weight selected experts from uncorrected scores. Compare
   selections independent of top-k ordering and expose a wrong group,
   wrong weight or missing shared output.
5. T613 executes the tracer's static CPU programs with live inputs,
   checks named handoffs against the independent calculation and reports
   scope, versions, config digests, errors and failures as JSON.

Run positive and single-change cases on both local installations.
Finish with the recurrent and generative regressions, Ruff and Pyright.
No checkpoint weights, remote code or public evidence schema changes.

### T609 results

Both installations passed nine tests. Prefixes 1, 6 and 17 on
Llama and Qwen3 supplied 126 tensor comparisons below 1e-5 absolute
error. The fixture deliberately decouples the 48-wide residual from
four 16-wide query heads. The reference uses FP64 complex rotation,
a separate group axis per KV head, two residual additions per layer,
RMS normalization and the untied vocabulary projection. It caught
the common scale change at prefill probabilities even though cached
and full calls still agreed. Repeating the whole KV head list instead
of repeating each head also failed there. Missing probabilities
were unavailable.

### T610 results

Both builds passed all 18 cumulative tests. Five Qwen3 prefixes
(3, 4, 5, 9 and 17) with a four-position window in layer 0 and full
attention in layer 1 added 105 comparisons below 1e-5. One row has
left padding, the other a masked interior token. Both use nonzero
IDs there and distinct position offsets. Shapes include padding.
Numerical checks exclude padded queries and stored padded slots,
but check all key probabilities for each real query. Dropping the
mask, enabling one expired key, crossing row positions and rotating
the evicted value history each failed at its expected field.

### T611 results

All 34 cumulative tests passed on each build. Four DeepSeek-V3
fixtures crossed direct and rank-20 query projections with both
rotary layouts. Prefixes 1, 7 and 17 added 396 comparisons below
1e-5. Check the 12-wide latent and eight-wide shared rotary key
independently. Contract separate slices of the KV projection with
the latents to derive 14-wide keys and 10-wide values. Compare these
with expansion of the actual returned cache and check attention
probabilities and logits on the live calls. Changing the rotary
layout, shifting the query projection, reversing latent channels
or swapping expanded value heads each failed at the intended field.
These are eager CPU paths. No GPU latent kernel was evaluated.

### T612 results

All 50 tests passed in each environment. Six profiles cover
normalized and unnormalized routing on 1, 7 and 17 token prefixes.
The second layer has 12 experts in four groups, selecting two
groups and three experts. Two shared experts use one wider MLP.
Evaluate all tiny expert outputs in FP64 before gathering. Match
expert IDs exactly after sorting the ID and weight pairs. The
306 comparisons include raw router logits, IDs, uncorrected score
weights scaled by 1.75, routed and shared contributions and their
sum. Both builds rejected bypassing group selection, dropping
choice bias, using corrected weights, dropping scale, and zeroing
each branch or the sum. Joint reversal of weights and IDs passed.
Group or expert gaps of 1e-6 or less at the selection boundary
are inconclusive. Ties at both cutoffs were tested.

### T613 results

Both runs used CPython 3.12.9 and PyTorch 2.15.0 on CPU. The locked
Transformers version was 5.26.0. The 5.28.0.dev0 source checkout at
`/Users/hal/build/google-ai/transformers` was
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. Run from the repository
root once per activated environment, keeping separate output files.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python tests/attention_numerics.py > attention.json
python tests/check_warnings.py -q -rs tests/test_attention_numerics.py \
  tests/test_recurrent_numerics.py tests/test_semantics.py \
  tests/test_generative_cohort.py tests/test_checkpoint_cohort.py tests/test_upstream.py
python tests/recurrent_numerics.py > recurrent.json
```

Each report command exits 1 for any conflict or unavailable computation.
The attention reports exited 0 and matched on all 38 profile records.
The nine full configuration digests differed between installations.
Comparing the serialized fields found only the Transformers version changed.

| FP32 vs independent FP64 per build | Profiles passed | Tensor comparisons | Largest absolute error |
| --- | ---: | ---: | ---: |
| Eager attention and live caches | 29/29 | 933 | 1.193e-6 or less |
| Static exported SDPA programs | 9/9 | 99 | 4.013e-7 or less |

All fixtures use seed 609, two rows and two layers. Each stage
recomputes the prefix independently. Floating point agreement requires
absolute error at most 2e-6 plus 2e-5 times the absolute reference
value per element. The largest logit difference was below 1.742e-7.
The largest eager difference was the second decode's first-layer
Qwen3 sliding key with a 17-token prefill. For export it was the
second decode's second-layer DeepSeek-V3 latent with low-rank
queries and interleaved rotary input.

The export check binds copied CPU parameters and nonpersistent rotary
buffers to the prepared model without replacing its backend. It uses
unfolded SDPA layers and batched matrix products for routed experts.
The seven-token prefill takes the default physical positions and returns
only logits. The first decode takes FP64 reference history rounded to
FP32. The second takes the actual first decode outputs. Positions jump
by different offsets per row. Export examples use different IDs, all
ones for masks and zeros for positions and caches. The live sliding
fixture includes padding. The controls caught constant positions,
ignored padding, swapped second-step latent rows and a missing output.
Only non-strict PyTorch exports were accepted. This does not execute
serialized GraphIR or establish trained checkpoint accuracy.

Both recurrent reports exited 1 and reproduced T608 exactly, including
the two RWKV batch conflicts. All 62 attention tests, 68 recurrent tests
and 646 related tests passed without warnings per build. Ruff checked
and verified formatting for 86 files. Pyright passed on `src tests`
in both environments. No production or protocol changes were made.
The full optional sweep, release batches and Rust tests were not rerun.

## P363 multimodal numerical verification

### T614 acceptance plan

T572 verifies CPU pixels through the transfer to a meta model. T504
detects the video position difference. Neither measures how a misplaced
projected vector or a shifted position affects decoder values. At T613,
rolling the tiny Qwen2.5-VL merger output by one row changed the language
input by up to 0.133744 while the text slots stayed identical. The final
hidden state changed by 4.40217, with all dimensions intact. A separate
mixed video and image probe gave next positions [12, 12] on the lock and
[13, 16] on the checkout.

Use two 17-token rows with opposite media order. Recompute the first
language inputs from the observed last vision block with FP64 RMS,
four-patch packing, two projections, exact GELU, inverse window order and
explicit token spans. Reuse T609's group products and MLP to reconstruct
the language block, rotary keys, values and vocabulary logits through
two decode calls. Use independent temporal, height and width positions,
advancing after the maximum of the three axes as in T504. Test a short
interval and one exceeding the spatial span. Keep the official execution
unchanged and record position conflicts separately from their numerical
effects. Include equal-shape mutations and unavailable evidence on both
builds. This covers a tiny projector and language decoder, excluding
the vision encoder before the merger and any trained checkpoint.

### T614 results

Use the [T613 environments](#t613-results). Run each command from
the repository root and write separate reports for the two installations.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python tests/check_warnings.py -q -rs tests/test_multimodal_numerics.py \
  tests/test_verify.py tests/test_upstream.py tests/test_semantics.py \
  -k 'multimodal_numerics or qwen_vl or qwen2_5_vl or qwen2_5_omni or qwen2-5-vl or qwen2-5-omni'
python tests/multimodal_numerics.py > multimodal.json
```

Each FP32 profile has 15 comparisons. Both rows have six image
and four video tokens. Row one starts with an image, row two with
video. The first image spans two windows in a 2 × 3 merged grid.
The independent calculation starts with the official vision block's
output. It computes the normalized merger, both affine maps and GELU
in FP64 and restores patch order. It checks the two modalities and
the language input, then reconstructs one decoder layer through the
vocabulary head. The rotary frequency pairs use two temporal, three
height and three width channels in each half. All logits, positions
and KV entries are checked during prefill and both single-token steps.

At four positions per second and 0.25 seconds per grid for both
videos, both builds continued at [12, 12]. The largest error was
below 2.475e-7. At 0.5 and 1.25 seconds, the source checkout continued
at [13, 16] and passed with the same error bound. Transformers 5.26.0
advanced by the largest spatial extent. It continued at [12, 12].
The JSON reports one conflict out of two profiles on the lock
(exit 1) and two passes on the checkout (exit 0).

| Lock, longer intervals | Position error | Largest key error | Largest logit error |
| --- | ---: | ---: | ---: |
| Prefill | 4 | 0.675602 | 0.00307913 |
| First decode | 4 | 0.675602 | 0.00112357 |
| Second decode | 4 | 0.675602 | 0.00090349 |

The projected features, language inputs and value cache agreed in
the conflicting profile. A separate diagnostic supplied only the
independently enumerated positions at the language model boundary.
All comparisons then passed on both builds. The report never applies
that intervention. This quantifies the [T504](#t504-results) issue
on a seeded fixture. It provides no trained model quality estimate.

Both environments passed 87 selected tests including ten new controls.
They cover bypassed GELU, video row shifts, crossed language inputs,
reversed sine, shifted decode positions, and missing features or
positions. Ruff passed across 88 files and Pyright passed for
`src tests` on both builds. No release counts or public fields changed.

## P364–P366 visual encoder numerical verification

At T614 the reference starts at the observed final vision block. On both
builds, rolling the output of `patch_embed` by one row in the short timing
profile changed prefill logits by up to 0.829100. Rolling the first
attention output instead changed them by 0.0255325. Both mutations
passed all 15 comparisons. This leaves the visual encoder unchecked.

Use the same two mixed-media rows and synthetic seed. Compare the live
FP32 parent against calculations from the original packed pixels, grid
and a separate FP64 parameter copy before the first forward.

1. **T615** Compute one dot product per patch and output channel. Reuse
   the independent window enumeration in `verify._vision_windows`.
   Check projected rows, reordered block inputs, actual attention cuts
   and axial cosine and sine. A 2 × 3 merged image visits cells
   [0, 1, 3, 4, 2, 5], with 16 and 8 patches in its two windows.
2. **T616** Use complex rotation and a dense equivalence mask for
   noncausal attention. Check the fused projection, attention output,
   gated MLP and residuals. Restore raster order and drive T614 from
   these independent states. Preserve the two original timing cases.
3. **T617** Add a short-interval control with temporal kernel two and
   a second layer attending to each entire frame. Reverse the temporal
   axis, remove a window boundary, conflate frames and compare a clean
   neighbor. Report the actual scope, dimensions, errors and counts.

For each step run correct, single-change and missing-evidence controls
on the locked and source installations in [T613](#t613-results). Run the
combined regressions and CLI reports at T617. Keep the existing tolerance
and nonzero exits on unknowns or conflicts. These checks begin at packed
pixels. Raw media preprocessing, trained weights and public model
verification retain their separate evidence and denominators.

### T615 results

Both installations passed 17 tests in `tests/test_multimodal_numerics.py`.
Before the change the six image mutations and a missing tap all passed
the old numerical check. Now the first conflict identifies the projection,
windowed input, cut vector or rotary factor. Bypassing the patch hook
alone produces an unknown. The checks use the real int32 cut vectors
and the factors consumed by attention. The largest absolute patch error
was 1.833e-8 or less over 48 image and 32 video rows. The largest
factor error was below 5.090e-8. Both timing profiles ran 25 comparisons
each and retained the T614 verdicts. Ruff and both Pyright checks passed
on the changed files.

### T616 results

Both builds passed 24 tests and the targeted Ruff and Pyright checks.
All five block mutations had previously passed. Each now conflicts first
at the affected fused projection, attention output, MLP or residual and
also changes both KV tensors and all three sets of logits. Doubling
the visual scale on the lock produced an image attention error of
0.000227697 and prefill logit error of 0.00112834. A separate mutation
to only the returned final hidden state now flags only that field.
Bypassing the MLP hook leaves an unknown.

Each timing case now compares 35 tensors. Across both builds the largest
fused QKV error was below 1.196e-7, attention error below 3.366e-9 and
final vision error below 2.322e-8. The long-interval lock discrepancy
still starts at the decoder positions.

### T617 results

Run in each [T613 environment](#t613-results) from the repository root.
The checkout was at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`
(5.28.0.dev0), the lock at 5.26.0. Both used Python 3.12.9 and Torch 2.15.0.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python tests/check_warnings.py -q -rs tests/test_multimodal_numerics.py \
  tests/test_attention_numerics.py tests/test_recurrent_numerics.py \
  tests/test_verify.py tests/test_upstream.py tests/test_semantics.py \
  -k 'numerics or qwen_vl or qwen2_5_vl or qwen2_5_omni or qwen2-5-vl or qwen2-5-omni'
python tests/multimodal_numerics.py > multimodal.json
```

The first two profiles use the T614 inputs and weights. The third has
two time samples per 2 × 2 RGB patch (24 values per packed row).
Its first block uses 16, 8, 16 and 8 image rows per window. The second
uses two groups of 24. Both blocks keep four video groups of eight
rows separate. The FP64 reference uses the intended segmentation even
when the live configuration is perturbed.

| Seconds per grid | Temporal kernel | Comparisons | Lock | Source |
| --- | ---: | ---: | --- | --- |
| 0.25, 0.25 | 1 | 35 | verified | verified |
| 0.5, 1.25 | 1 | 35 | conflict | verified |
| 0.25, 0.25 | 2 | 51 | verified | verified |

All 121 comparisons ran in each installation. Verified profiles
had maximum absolute error below 2.726e-7. The nine timing-related
conflicts on the lock retain the [T614](#t614-results) pattern,
including prefill logit error 0.00307913. The scripts exited 1 and 0
respectively. Results cover synthetic CPU FP32 computations with
seed 614 and exclude checkpoint quality or public coverage.

The 238 selected tests passed per build, including 31 multimodal
numerical tests. Reversing only video temporal samples, joining video
groups or changing the window policy caused localized failures and
changed second-step logits. The neighboring modality remained within
tolerance. A missing second attention produced an unknown. Changing
just the configured temporal size left arithmetic intact but failed
the new kernel check. Ruff passed across 88 files and Pyright passed
on `src tests` in both environments.

## P367–P368 PixArt numerical verification

At T617 the pinned [T413](#t413-results) PixArt-Sigma test verifies
meta shapes and conditioning paths. It cannot observe batch ownership
numerically. In a seeded two-layer Diffusers 0.43.0 probe on both
installations, swapping the two captions changed the output by up
to 0.197503. Swapping the timesteps changed it by 0.389460. Both
outputs retained shape [2, 8, 8, 12]. CPU replay of the existing
unrolled wrapper agreed exactly with unmodified eager execution.
Both could share a fault.

1. **T618** Start with two four-channel latents, five caption tokens
   per row and timesteps 7 and 31. Reconstruct patch and sinusoidal
   embeddings, adaptive normalization, self and cross attention, gated
   feed-forward residuals and the eight output channels in FP64. Check
   intermediate FP32 outputs from the official model. Include distinct
   caption masks, an invisible masked change and a missing measurement.
2. **T619** Exercise the project's static export with inputs different
   from its examples on 8 × 8 and 8 × 12 latents. Assert explicit input
   and output contracts and compare to the same independent formula.
   Include a corrupted replay, fail on conflict or unavailable evidence,
   and run the Diffusers, numerical and pinned generator regressions.

Use the T617 installations, the existing per-element tolerance and
synthetic seed 618. Diffusers is an optional dependency shared by both
environments. Keep masked tests on eager execution because the current
PixArt export exposes three inputs without a mask. This covers one
denoiser call per profile, excluding trained weights, schedulers,
guidance, text encoders and VAE decoding.

### T618 results

Both environments passed 16 tests in `tests/test_diffusion_numerics.py`
and targeted Ruff and Pyright checks. The three eager cases ran 14
comparisons each. Maximum sample errors were 5.530e-7 or less on
8 × 8 latents, 4.061e-7 on 8 × 12 and 4.951e-7 on 8 × 12 with distinct
caption masks. The reference encodes width before height,
constructs the timestep basis separately,
and uses four heads of width eight. Pixel shuffle restores the final
eight-channel tensor independently of the framework's einsum.

Swapping, shifting or dropping a visible operand failed at the affected
stage. Changes limited to ignored caption tokens in the cross-attention
input passed. Bypassing the first cross-attention measurement returned
unknown. Truncating both paths to the same one-layer model originally
passed, so the measurement now requires the intended two layers.

### T619 results

Run from the repository root with the optional Diffusers dependencies
and the [pinned generation fixtures](../tests/generation_components.py)
in the offline cache. The T617 installations share Diffusers 0.43.0.
The two runs vary Transformers only.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
python tests/check_warnings.py --with-generation -q -rs --tb=short \
  tests/test_diffusers.py tests/generation_components.py \
  tests/test_attention_numerics.py tests/test_recurrent_numerics.py \
  tests/test_multimodal_numerics.py tests/test_diffusion_numerics.py
python tests/diffusion_numerics.py > diffusion.json
```

The export checks use the unrolled `prepare_diffusers_config_dict`
wrapper, its declared names, shapes and dtypes, the seeded parameters
and the nonpersistent position buffer. Both programs used non-strict
export on zeros followed by independent nonzero inputs. Each final
sample was checked against the FP64 calculation. Maximum absolute
errors were 5.530e-7 or less for 8 × 8 and 4.061e-7 for 8 × 12.
Both reports passed all 44 comparisons in five profiles (exit 0)
and repeated byte for byte within each installation. Swapping the two
live timesteps or renaming an input or output produced conflicts.
The export lacks a caption mask port. Requesting it returned unknown.
Simulating a missing Diffusers installation yielded five unknowns
and exit 1.

Both installations passed 302 selected tests including 23 diffusion
numerical tests. Each emitted the same three reviewed Oobleck warnings
(two export assignments and one deprecated weight normalization call).
Ruff passed across 90 files. Pyright passed on `src tests` twice.

Replayed all four CPU reports after the shared replay change. Each
profile counts once regardless of its tensor count or comparison
method. The recurrent export profiles compare to same-dtype eager
execution. See [T608](#t608-results) for the method split.

| Synthetic profiles verified | 5.26.0 | 5.28.0.dev0 |
| --- | ---: | ---: |
| Recurrent | 55/57 | 55/57 |
| Attention and routing | 38/38 | 38/38 |
| Multimodal | 2/3 | 3/3 |
| PixArt | 5/5 | 5/5 |
| Total | 100/103 | 101/103 |

The recurrent command exited 1 on both builds. RWKV at batch two and
three returned [B, B, 32] on the first decode instead of [B, 1, 32].
The lock also retained the [T617 timing conflict](#t617-results).
All other commands exited 0. No public model verdict, CLI contract or
GraphIR field changed.

## P369–P371 PixArt size conditioning

At T619, Diffusers 0.43.0 on both T617 builds accepts the tiny two-layer
denoiser directly on meta with two additional inputs. Our wrapper passes
two nulls. Both `sample_size=128` with the flag omitted and
`use_additional_conditions=True` at sample size eight fail on
`None.flatten()`. The explicit false override at 128 and the original
fixture work. Supplying the inputs in a probe restored export, but
changing the public aspect ratio shape from [2, 1] to [2, 5] still
returned a conditioning match. The existing checks cover caption attention.

Use the installed `PixArtTransformer2DModel`, `AdaLayerNormSingle`,
`PixArtAlphaCombinedTimestepSizeEmbeddings` and `PixArtAlphaPipeline`
as the reference. Keep the wrapper generic and the new branch specific
to this denoiser. No schema changes, pipeline invocation or downloads.

1. T620. Use the effective switch on the model and the existing
   `added_cond_keys` binding. Preserve the original three inputs when
   off. When on, append floating [B, 2] height and width in pixels
   and [B, 1] height divided by width. Compare folded and unrolled
   outputs and parameter counts against a separately built full model.
   Include the legacy class alias and a lower precision case.
2. T621. Extend the existing seeded two-layer fixture to six heads
   of width eight. The 48-wide timestep receives 16 features for
   each of height, width and ratio. Compute the sinusoidal bases,
   projections, concatenation and sum independently in FP64. Compare
   intermediate embeddings and the output on CPU, then replay the real
   export on nonzero tensors. Preserve T619 and its tolerances. Swap
   each live condition separately and simulate absent measurements.
3. T622. Require the public inputs and their graph nodes to agree,
   identify the sources of all three projections, and follow the
   ordered size join into timestep addition and active modulation.
   Test swapped or bypassed paths and missing evidence on real graphs.
   Keep three-input PixArt and neighboring families covered. Rerun
   the offline report, pinned components, lints and both type checks.

The numerical comparison addresses a single denoiser invocation.
Per-row size variations are synthetic controls. These tests do not
validate pipeline bin selection, a checkpoint or an image.

### T620 results

Run the T619 warning command on `tests/test_diffusers.py`,
`tests/generation_components.py` and `tests/test_diffusion_numerics.py`
with `-k 'pixart or release_conditioning or image_diffusion or diffusion_numerics'`.
Both installations passed 31 selected tests. Ruff and both targeted
Pyright checks passed. Before the fix, the enabled cases failed at
the input list and the two disabled cases passed.

For batch two and 8 × 12 latents, the two-layer model has 110,384
parameters without size inputs and 119,152 with them. The difference
is two pairs of biased projections, 2 × (257 × 16 + 17 × 16).
The folded and full graphs agreed with the independently constructed
meta model and returned [2, 8, 8, 12]. Full FLOPs agreed between exports.
The effective default at sample size 128 and explicit true at size
eight exposed both new inputs. The latter was tested in BF16. Explicit
false at 128 kept three inputs, including the pinned Sigma case.

### T621 results

Run the [T619 report](#t619-results) and
`python tests/check_warnings.py -q tests/test_diffusion_numerics.py`
with the same offline settings. Both installations passed 38 tests,
Ruff and targeted type checks. The report verified 7/7 profiles and
62 tensors in each installation. It repeated byte for byte within
each installation. All original measurements stayed identical.

The added eager profile checks 17 tensors. Resolution rows [64, 96]
and [80, 48] give height-to-width ratios 2/3 and 5/3. The first
negative control used mirrored rows, which did not change the flattened
sequence when reversed. Four distinct scalars make the fault observable.
The resolution and ratio projection errors were below 3.374e-7 and
7.942e-8. Maximum sample error was below 8.574e-7 in eager and
unrolled export. The same pointwise tolerances apply.

Swapping resolution rows, height and width, or the two aspect ratios
each failed export replay. Changed projections and a shifted sum
failed at their first affected measurement. An integer aspect ratio
initially passed through both paths. The fixture now rejects wrong
input precision, layout and conditioning mode before inference.
Absent size inputs or measurements remain unknown. Simulating missing
Diffusers on the lock produced seven unknowns and exit 1.

### T622 results

The initial 13 cases passed through the old caption-only check
despite corrupted inputs, missing evidence or substituted operations.
The new check validates the declared and observed ports, each first
projection's exclusive input source and its SiLU connection to the
second projection. It follows the two ordered size embeddings into
the timestep sum and the six modulation vectors into each traced
block. The output uses the combined embedding before modulation.
Missing ports, slots or named weights cannot establish a match.
The numerical reference separately checks the sinusoidal calculation.
No new GraphIR field or path status was introduced.

On Python 3.12.9 with PyTorch 2.15.0 and Diffusers 0.43.0, both
Transformers 5.26.0 and source 5.28.0.dev0 at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8` passed the following
offline selection. Use separate temporary directories when running
the two installations concurrently. A shared pytest cleanup emitted
a directory-not-empty warning during the first focused run.

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export TMPDIR="$(mktemp -d)"
python tests/check_warnings.py --with-generation -q -rs --tb=short \
  tests/test_semantics.py tests/test_diffusers.py tests/generation_components.py \
  tests/test_attention_numerics.py tests/test_recurrent_numerics.py \
  tests/test_multimodal_numerics.py tests/test_diffusion_numerics.py
```

Each run passed 542 tests, with only the three reviewed Oobleck
warnings from T619. A subsequent control swapped equal-shaped weight
IDs while keeping the two table operators in place. That edit initially
passed. Binding each table to its owning namespace rejected it. Both
builds passed the final 23 selected tests with `-k 'pixart or
release_conditioning'` on the first three files above. These selections
overlap. Ruff checked all 90 files and both Pyright runs passed on
`src tests`.

For the separate repository probe, copy only the pinned Sigma index
and transformer config from [T413](#t413-results) into a temporary
directory. The revision is `e102b3591cc82e97071b8b4cb90d834d0c487207`.
For the synthetic control remove only `use_additional_conditions`
and write the config with `json.dumps(cfg, sort_keys=True)`.
Both module and ATen traces matched independent full meta counts at
batch two with sequence length eight and a 64 × 128 pixel request.

| Configuration | Inputs | Parameters | Folded module ops |
| --- | ---: | ---: | ---: |
| Published PixArt-Sigma-XL-2-1024-MS | 3 | 610,856,096 | 133 |
| Synthetic default at sample size 128 | 5 | 611,349,152 | 177 |

The synthetic config SHA-256 is
`50102be8af916d978995c8b15eed0979ae77d773c341018583891f9227092b34`.
Diffusers logged four unused legacy config keys in both cases.
The existing Rust CLI exported both directories on each installation
with `--component transformer --batch-size 2 --seq-len 8 --height 64
--width 128 --no-enrich --format ir --stdout`. Rust validation with
`--strict-export --strict-static --strict-weights --strict-warnings`
passed, followed by Python JSON readback and a conditioning match.
This tests graph compatibility without checkpoint coverage.

All four numerical reports were regenerated. Attention stayed at
38/38, recurrent at 55/57 and PixArt reached 7/7 in both builds.
Multimodal remained 2/3 on the lock and 3/3 on source. Synthetic
totals are 102/105 and 103/105. The two RWKV decode conflicts and
the lock's long-video position conflict persisted, with the same exit
codes as T619. No public model verdict changed.

## P372–P375 Recurrent and diffusion numerical coverage

### Design and acceptance checks

At `551f369` the [T594 probe](#t594-rwkv-batch-probe) already catches
expanded RWKV logits and state geometry. T607 stops at the first
wrong output. Running block 1 with seed 607 and five prefix tokens
on both builds showed a second problem. At batch two, the first
decode key input has shape [2,2,32]. Four stored planes differ from
the explicit history by 0.52 to 1.77 despite retaining shape [2,32].
Compare that projection input first and record each available plane
even when the output shape is wrong. Stop before reusing bad state.
Keep one row and a single altered plane as controls. A missing hook
cannot pass. No slicing, upstream patches or additional public fields.

[The generation fixtures](../tests/generation_components.py) cover
pipeline boundaries on meta. T621 computes PixArt cross-attention.
Neither exercises the values of two streams merged into one in FLUX
or time and spatial axes in Wan. Stay within the existing offline
calibration suite and use tiny seeded models and independent tensor
formulas. No new runtime dependency or model registry.

1. T623 keeps 57 recurrent profiles. Require [B,1,32] for each
   decode key input. Distinguish a known mismatch from a missing
   measurement and retain the original batch conflict count.
2. T624 uses two joint and two single blocks on a 2 × 3 packed
   grid. Check separate text and image projections, per-head Q/K
   normalization, three rotary axes, both residual branches and the
   final image projection. Include guided and unguided inputs. In a
   seed 624 probe with guidance 1.5 and 3.5, pure FP64 sinusoids
   differed at the guidance MLP by up to 6.615e-6, outside tolerance
   for 7 of 64 values. Report this sensitivity separately. Explicitly
   reproduce the documented calculation boundary in Diffusers 0.43.0
   (`embeddings.py`, FP32 frequency and angle arithmetic), then use
   independent FP64 trigonometry and downstream math. Keep a pure
   FP64 low-phase control. Do not increase the comparison tolerance.
3. T625 addresses a silent error observed in the installed
   `WanAttnProcessor`. It assigns the last 512 context positions to
   text when added K/V projections are active. In a synthetic meta
   forward with 16 image tokens, text lengths 5, 508, 512 and 520
   sent 0, 12, 16 and 24 tokens to the image projection respectively.
   All returned the expected video shape. Fail closed on incompatible
   inputs, keep the requested text length explicit and cover paired
   image embeddings with a configured positional table. Leave text-only
   lengths independent. Verify the actual projected lengths, not only
   the public output.
4. T626 uses a rectangular latent video, multiple frames and rows,
   and separate text-only and image-conditioned runs. Derive the
   ordered 3D patch grid, axis phases, across-head Q/K normalization,
   attention, timestep gates, residuals and output layout. Independently
   attend to image and text for the added K/V case. Check live unrolled
   exports with different example values and preserve missing or
   conflicting results.

For each step first demonstrate a failing test, then check valid,
mutated and missing evidence where applicable. Run the locked and
source installations offline with the existing elementwise bound
`2e-6 + 2e-5 * abs(reference)`. Record versions, profile counts and
remaining gaps. Changes to synthetic diagnostics never upgrade public
checkpoint verdicts.

### T623 results

Repeat the commands from [T608](#t608-results) in the same two builds
(Python 3.12.9, PyTorch 2.15.0, Transformers 5.26.0 and 5.28.0.dev0
at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`). The targeted gate
`tests/test_recurrent_numerics.py tests/test_upstream.py -k 'rwkv or
test_recurrent_numerics'` passed 74 tests per installation. The
15-test RWKV and unknown selection also passed after cleanup.
Both reports exited 1 with 55/57 verified. The 31 successful independent
profiles now compare 315 tensors. Dropping a hook or a plane produced
unknown. Swapping rows at the key projection failed at prefill.

At the first decode in block 1 the official single-token branch
selects the previous attention shift as [B,32]. Multiplication by
[1,1,32] aligns B with the sequence axis. Combining with [B,1,32]
expands the key input and the block output to [B,B,32]. The attention
shift itself matched. The remaining absolute errors were as follows.

| Batch | Feed-forward shift | Numerator | Denominator | Peak |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.520356 | 1.168911 | 0.938676 | 1.770708 |
| 3 | 0.468072 | 2.660540 | 1.832362 | 1.500047 |

The independent reference uses the full prefix, including the
previous token along the sequence axis. No second decode was
attempted on these corrupted states. The strict graph checks from
T594 already reject this execution.

### T624 results

Use the T623 environments with Diffusers 0.43.0. Run
`python tests/check_warnings.py -q tests/test_diffusion_numerics.py`
and `python tests/diffusion_numerics.py > diffusion.json` under
`HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1`. Both builds passed 64 tests
and 11 profiles, including the original seven PixArt profiles.
The test report now records the seed per family. Public protocols
are unchanged.

The FLUX fixture uses two rows with six image tokens and five text
tokens. A complex phasor rotates adjacent pairs with widths 4, 6
and 6. Both joint blocks preserve separate text and image paths.
The two single blocks concatenate attention and GELU features before
projection. Unguided inputs use zero text IDs and timesteps 1/128
and 1/32. Guided inputs exercise distinct first-axis text positions,
timesteps 0.125 and 0.875 and guidance 1.5 and 3.5. Each unrolled
program sees zeros at export and real fixture inputs at replay.

| FLUX comparison | Tensors | Largest absolute error |
| --- | ---: | ---: |
| Unguided eager vs FP64 | 24 | 4.639e-7 |
| Unguided export vs FP64 | 1 | 2.518e-7 |
| Guided eager vs FP64 with FP32 scalar angles | 25 | 6.045e-7 |
| Guided export vs FP64 with FP32 scalar angles | 1 | 2.458e-7 |

The guided reference computes frequencies and scaled angles in FP32,
then applies trigonometry and all subsequent operations in FP64.
Against a separate all-FP64 calculation, 7/64 guidance features and
4/64 combined conditioning features exceeded tolerance. Both final
samples stayed within tolerance at all 192 elements, with maximum
absolute error 2.192e-6. These sensitivity measurements remain
separate from the 51 comparisons above. The same-shape swaps of
pooling, guidance, timestep and both ID inputs all failed replay.
A one-element guidance tensor previously broadcast to both rows.
The input check now rejects that case and wrong dtypes and records
missing or non-finite inputs as unknown before JSON serialization.

### T625 results

The T624 environments each passed 87 tests using
`python tests/check_warnings.py -q tests/test_diffusers.py tests/generation_components.py -k 'wan or video_diffusion'`.
The first controls produced 15 failures. Diffusers then silently
ignored two removed configuration keys in a second set of controls.
The loader now checks declared and effective image dimensions and
positional length. For added image K/V it requires an image input,
projection width equal to the hidden width and 512 text positions.
Text-only and shared K/V paths also passed at length five.

With the tiny `WAN_IMAGE` configuration in `tests/test_diffusers.py`,
request 9 frames, 32 × 48 pixels and 512 text tokens. Inspect each
block's four cross-attention K/V inputs. At batches one and two,
folded and full graphs agreed on projected lengths and full FLOPs.
Both matched the independent official meta parameters.

| Image input | Image K/V length | Text K/V length | Full parameters |
| --- | ---: | ---: | ---: |
| [B,16,20], synthetic length | 16 | 512 | 42,972 |
| [2B,7,20], positional length 14 | 14 | 512 | 43,252 |

For the CLI check place the config and class under `transformer/`
and reference it in a local `WanImageToVideoPipeline` index.
Both existing Rust CLI builds extracted the two configurations
with `--component transformer --batch-size 2 --height 32 --width 48
--num-frames 9 --seq-len 512 --no-enrich --format ir --stdout`.
Both passed `validate --strict-export --strict-static --strict-weights`
and Python readback. Only the synthetic length failed
`--strict-warnings`, as intended. At length 508 both CLIs refused
the paired export. These checks do not cover an upstream image
encoder or learned weights. The current GraphIR conditioning check
expects one attention call per cross-attention module and reports
`unsupported` for the two-call image path.

### T626 results

Run the [T624 commands](#t624-results) and the [T622 regression
selection](#t622-results) in separate offline environments. Each used
Python 3.12.9, PyTorch 2.15.0 and Diffusers 0.43.0. Transformers was
5.26.0 on the lock, or 5.28.0.dev0 from
`/Users/hal/build/google-ai/transformers` at
`810061e9e7a4f93ba6278e33b05e996a84d1a4e8`.

The seed 626 Wan fixture starts with two FP32 videos of shape
[4,3,4,6] and integer timesteps 7 and 31. An FP64 contraction with
1 × 2 × 2 patch weights gives a 3 × 2 × 3 grid. Cartesian coordinates
drive 8, 4 and 4 rotary channels. The reference normalizes Q and K
across heads, evaluates image and text attention independently before
addition, then reconstructs each frame with pixel shuffle. For paired
images the positional table is seeded with nonzero values. The
reference joins even and odd input rows. Separate hooks compare each
block's projected image and text keys and values. The export checks
only the final sample with all inputs live.

| Wan conditioning | Eager tensors | Maximum eager error | Export sample error |
| --- | ---: | ---: | ---: |
| Five text positions | 20 | 3.602e-7 | 3.602e-7 |
| 512 text and 16 synthetic image positions | 25 | 6.177e-7 | 5.633e-7 |
| 512 text and two groups of seven image positions | 25 | 7.001e-7 | 3.904e-7 |

All six Wan profiles passed on both builds. The tests caught reversed
frames, crossed endpoints, rolled temporal phases, missing projections,
an incorrect text length and changed inputs during replay. Suppressing
the image value hook gave unknown. In an isolated interpreter, setting
`sys.modules["diffusers"] = None` before running the script yielded
17 unknown profiles and exit 1. Repeating the T625 CLI probe with
`--granularity aten --dtype bfloat16` gave the same parameter counts,
image shapes and warning behavior. That probe checks graph metadata.
The numerical video comparisons above use FP32 execution.

All four scripts reproduced their respective JSON files byte for
byte within each environment. Diffusion accounted for 186 comparisons
in 17 profiles, including 62 PixArt, 51 FLUX and 73 Wan comparisons.
The 17 diffusion profiles were identical between installations.
The table counts synthetic profiles only.

| Group | Lock | Source |
| --- | ---: | ---: |
| Attention | 38/38 | 38/38 |
| Multimodal | 2/3 | 3/3 |
| Recurrent | 55/57 | 55/57 |
| Diffusion | 17/17 | 17/17 |
| Total | 112/115 | 113/115 |

Both recurrent scripts exited 1 for the two [T623](#t623-results)
conflicts. The locked multimodal script exited 1 for the long-video
position conflict from [T617](#t617-results). The remaining scripts
exited 0. No released weights, media preprocessing, scheduler steps or
VAE decoding were used in the new numerical controls.

The targeted regression gate passed 627 tests per installation with
the three reviewed Oobleck warnings from T622. Both Pyright runs on
`src tests` and Ruff lint and formatting on all 90 files passed.
This selection excludes the full repository suite, the Rust unit
suites and a new public-cohort qualification.

## P376–P378 conditioning paths and numerical controls

On T626 the Wan graph check requires one cross-attention call per
block. It returns unsupported for two calls. With shared K/V and
16 text and 16 image tokens, replacing the image operand with text
still returned match. The two numerical conflict reports identify
the first wrong values but do not test whether changing only the
suspected cause explains them on the very same inputs. Stable Audio
has shape and parameter checks without an independent sample check.

1. **T627**. Check the image port and its embedding through the
   ordered context join. Verify paired views and positions, slice
   intervals, K/V projections, shared latent query and both attention
   results up to the output projection. Cover shared K/V without
   assuming 512 text tokens there. Reject same-shape substitutions
   and changed attributes. Missing observations cannot pass. Keep
   text-only and non-Wan paths working.
2. **T628**. Keep the unmodified official runs as the verdict. Use
   the same weights and inputs to run RWKV one row at a time and
   Qwen2.5-VL with explicit independent coordinates. Start fresh
   caches, compare through two decode steps and check that incomplete
   or broken controls stay visible. Do not count controls as extra
   profiles or patch upstream code.
3. **T629**. Use seeded CPU StableAudioDiTModel fixtures. Compare
   explicit FP64 projections, attention, residuals and audio output
   with eager observations. Distinguish the component's four-input
   export from the pipeline's rotary arguments. Exercise different
   sequence lengths and head groups, missing evidence, mutations and
   repeatability. Keep optional imports offline.

Use both T626 installations for targeted tests and the final warning
gate. Repeat the numerical reports and check both Rust CLI outputs
for Wan. Do not change the public protocols or public qualification
counts. No learned weights or media downloads are needed.

### T627 results

Both [T626](#t626-results) builds passed 81 checks with
`python tests/check_warnings.py -q tests/test_semantics.py tests/test_diffusers.py -k 'wan or diffusion_conditioning or pixart'`.
Before the change, 23 of 24 new cases failed. Three additional
mutations exposed a previous block's query input and identity
substitutions for a projection and a norm. All are now rejected.

The 27 Wan cases include folded and unrolled module graphs with
one image, paired endpoints and shared K/V. At equal text and image
lengths of 16, replacing either operand of the shared join now gives
mismatch. A missing image port or opaque second attention gives
unsupported. For separate calls the check walks back from the output
projection through an unscaled sum to the two distinct attention
results. It checks the actual data operand of each cast separately
from its dtype reference.

Both existing Rust CLI builds repeated the T625 probes with
`--granularity aten --dtype bfloat16`. Python readback returned
match for both 42,972 and 43,252 parameter cases. The synthetic
length warning and refusal at 508 text tokens were unchanged.
The graph result concerns connectivity in the traced blocks.
It does not certify image preprocessing or real checkpoint values.

### T628 results

Run `python tests/check_warnings.py -q tests/test_recurrent_numerics.py tests/test_multimodal_numerics.py`
and the recurrent and multimodal scripts from the README. The two
T626 environments each passed 109 tests. All seven new tests failed
before implementation. They check identical input rows and token IDs,
in-place modification of explicit positions, missing evidence and
control-only failures. A failed control also causes a nonzero script
exit. The primary status and denominator remain independent.

| Control per installation | Comparisons | Maximum absolute error |
| --- | ---: | ---: |
| RWKV two rows, replayed separately | 42 | 9.511e-7 |
| RWKV three rows, replayed separately | 63 | 9.511e-7 |
| Qwen2.5-VL with explicit positions | 35 | 2.682e-7 |

Each RWKV `row_controls` entry runs the original row with a fresh
state through prefill and both decode steps. Overlapping rows in
the two seeded batches are repeated observations. Batched native
decode still fails on both builds, consistent with the broadcast
identified in T623. Both recurrent commands exited 1.

For the unequal video intervals of 0.5 and 1.25 seconds per grid,
`explicit_position_control` passes the full three-axis coordinates
to the original model interface starting with an empty cache. The
first decode uses [13, 16] on both builds. Native positions remain
[12, 12] on the lock and [13, 16] on source. The respective command
exit codes were 1 and 0. Supplying positions resolves all observed
differences in this fixture. The comparison does not change upstream
code or establish accuracy on other grids.

Removing the new nested entries reproduced both T626 JSON objects
exactly in each installation. Native counts remain 55/57 recurrent
and 2/3 or 3/3 multimodal.

### T629 results

The T626 installations each passed all 35 new Stable Audio tests.
Run `python tests/check_warnings.py -q tests/test_diffusion_numerics.py -k audio`
and `OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python tests/diffusion_numerics.py`.
The first implementation exposed a test hook reading positional
arguments instead of keyword inputs, and a Diffusers deprecation
warning for the default result object. Using the same tuple return
as the component export avoided that deprecated interface.

Seed 629 supplies two eight-channel latents, timesteps 0.125 and
0.875, five text tokens and two synthetic start/end embeddings.
The latter are appended separately to the context and concatenated
into one global feature. The FP64 reference computes Fourier
features, pointwise channel projections, the prepended token, two
blocks of self-attention, grouped cross-attention and SwiGLU, and
the output after removing the prefix. Grouped contractions avoid
repeating keys or values. Self-attention has four heads of width
16. For eager pipeline-style inputs only, the first eight channels
rotate in split-half pairs over the prefix and all audio positions.

Maximum absolute errors across the measured tensors per run follow.

| Cross K/V heads | Latent length | Eager | Eager with partial rotation | Export |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 4.211e-7 | 4.211e-7 | 2.222e-7 |
| 2 | 11 | 6.394e-7 | 4.550e-7 | 2.840e-7 |
| 1 | 17 | 5.017e-7 | 4.439e-7 | 1.855e-7 |

These nine profiles contributed 99 comparisons, giving 285 in 26
diffusion profiles per installation. The other 17 rows were unchanged.
Swapping any one of the four live inputs failed export replay.
Requesting rotary replay from the component gave unknown. Disabling
Diffusers in a separate process returned 26 unknowns and exit 1.
This check starts with embeddings and measures a single denoising
step. It excludes raw time encoding, scheduling and waveform decoding.

The four numerical scripts reproduced their respective JSON files
byte for byte. Counts below use the primary synthetic profiles only.
Recurrent exited 1 on both builds and multimodal exited 1 on the
lock, for the native conflicts described in T628.

| Group | Lock | Source |
| --- | ---: | ---: |
| Attention | 38/38 | 38/38 |
| Multimodal | 2/3 | 3/3 |
| Recurrent | 55/57 | 55/57 |
| Diffusion | 26/26 | 26/26 |
| Total | 121/124 | 122/124 |

The T622 regression selection passed 696 tests per build with
the same three reviewed Oobleck warnings. Ruff lint and formatting
on 90 files and Pyright on `src tests` in both builds passed.
The full repository and Rust unit suites were outside this selection.
These numerical inputs explicitly specify audio lengths. The separate
default-length probe is recorded under P379.

## P379 Stable Audio effective input dimensions

T629 used explicit audio lengths. On the same code, an offline
check of the pinned Stable Audio Open configuration exposed a
separate default-path bug. Diffusers accepts `sample_size=1024.0`.
The tracer's integer-only fallback silently used 64. A strict CLI
validation passed both that graph and an explicit 1024-frame graph.
At eight context tokens, full counted FLOPs were 133,710,954,752
and 2,246,429,065,472 respectively. The same bug affects omitted
sample size. Also, a synthetic configuration declaring a cross
projection width of 32 and omitting its input width exposed a
[16,32] by [768,32] matrix error.

**T630**. Read Stable Audio input dimensions from the instantiated
component. Accept positive integer-valued sample sizes such as
1024.0, preserve explicit positive frame overrides and reject
invalid lengths. Keep generic sizing and other models unchanged.
Cover effective defaults, distinct context and projection widths,
malformed declarations and conflicting effective values. Compare
the pinned default with an explicit 1024-frame trace, a full
unrolled graph and an independent MAC calculation. Update the two
matching transformer FLOP expectations at the calibration CLI
default of 16 context tokens. Distinguish local expectations from
live mirror measurements.

### T630 results

The default-length check uses the local index and transformer
config from `stabilityai/stable-audio-open-1.0` revision
`f21265c1e2710b3bd2386596943f0007f55f802e`. It verifies both file
digests from `tests/generation_components.py`. On T629, 21 of the 23
new tests failed. After fixing the loader only the old calibration
value still failed. The new tests include an independent meta
constructor for omitted dimensions. A 32-wide projected context can
have 768 input features. The loader now uses each effective input
dimension and rejects an ignored declaration. Invalid sample sizes
are rejected even with an override. A positive integer
`--num-frames` selects a different latent length for this component.

Run the following offline with both T626 environments.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python tests/check_warnings.py --with-generation -q \
  tests/test_diffusers.py tests/generation_components.py \
  tests/test_diffusion_numerics.py tests/test_semantics.py \
  -k 'audio or diffusion_conditioning or pinned_generation_component or test_diffusers or test_diffusion_numerics'
```

At batch one, let L be latent length, N = L + 1 include the global
prefix, T be context length, D = 1536 and C = 768. The pinned fixture
has 24 blocks and 12 cross K/V heads of width 64. Independent MACs
for the counted operations are

- Conditioning projections and the Fourier product use
  `2 T C² + 3 D² + 256 D + 128`.
- Pointwise audio convolutions and latent projections use
  `2 L × 64² + (L + N) × 64 D`.
- Each block uses `18 N D² + 2 T C² + 2 N (N + T) D`.
  The first term combines four self-attention projections, two
  cross-attention projections and three width-4D MLP projections.

The test doubles the sum of these MACs. The result excludes other
arithmetic such as normalization and softmax. At T = 16, the full
24-layer graph, folded default and explicit 1024 trace all matched.
The count of 1,056,939,136 parameters was unchanged.

| CLI latent length at T = 16 | Output | Counted FLOPs |
| --- | --- | ---: |
| Default after correction | [1,64,1024] | 2,248,110,063,872 |
| Explicit 1024 | [1,64,1024] | 2,248,110,063,872 |
| Explicit 64, previous default | [1,64,64] | 134,259,491,072 |

Both existing Rust CLI builds reproduced this table from the two
local files with `--component transformer --seq-len 16 --no-enrich
--format ir --compact --stdout`. All six graphs passed strict static,
export, weights and warnings validation and conditioning readback.
The Hugging Face and ModelScope transformer FLOP expectations in
`hf_matrix.json` were corrected offline using the pinned Hugging Face
config. No live mirror or gated refresh was run. The historical live
timestamp and all other expected measurements remain unchanged.

Both installations passed the 208 selected tests with the three
reviewed Oobleck warnings. All 23 new cases passed separately.
The 26 diffusion profiles were byte-identical to T629 in each build.
Ruff and both full Pyright checks passed.

## P380–P386 Generative conditioning and generation checks

At T630 four separate edits to the pinned Stable Audio graph still
gave `diffusion_conditioning=match` on both installations. Replacing
either summand of the prefix by the other, bypassing text SiLU or
taking [0,1024) instead of [1,1025) preserves the shapes. Also,
both a 64-wide identity and a 64-to-32 text projection exported only
one of the three official outputs. Time parameters were counted but
neither time tensor could be followed into the denoiser.

Work in task order with the two offline T626 environments. Keep
GraphIR v1, the public strict criteria and component boundaries.
Check one corruption per copy and retain an untouched positive case.
Missing proof must not pass. Use synthetic CPU tensors only for
numerics, local configs for real architectures and no remote code.

1. T631. Trace the active prefix back to independent time and global
   branches, verify Fourier order, the two text projections and the
   crop between projection and output residual. Exercise full and
   folded graphs, reordered IDs and T630 captures at both granularities.
2. T632. Bind the three projected tensors as separate named outputs
   using the existing multi-output IR. Require the text path to stay
   first, each time branch to own its output and counts to agree with
   official meta construction and arithmetic. Check a prior report and
   new reports with the Rust reader.
3. T633. Use seeded nonidentical start/end values and text, compute
   normalized seconds, sinusoidal features and linear products
   independently. Compare three tensors and the ordered context and
   global inputs through a denoising step. Exercise both projection
   modes and live replay. Keep the original T629 measurements separate.
4. T634. Examine ordered Q/K/V joins, time and text inputs on tiny
   FLUX, Wan and PixArt graphs. Add targeted negative tests and fix
   the observed gaps only. Recheck the other diffusion families.
5. T635. Compare several consecutive flow steps with a manual Euler
   recurrence, including timestep order and feedback. Check a
   multi-token cached continuation against full-prefix attention and
   verify that stale or swapped histories cannot pass.
6. T636. Rerun the pinned T602 public batches on both builds. Inspect
   the first failing stage per original release against T558. Record
   the six outcomes independently of any diagnostic adapters.
7. T637. Audit full offline Python tests, Rust tests and static checks.
   Reconcile public releases, synthetic profiles, known conflicts and
   warning categories separately. Do not infer waveform quality,
   pretrained values or live publisher status from these tests.

### T631 results

Both T626 builds passed 128 tests with
`python tests/check_warnings.py --with-generation -q tests/test_semantics.py tests/generation_components.py -k 'audio or diffusion_conditioning or wan or pinned_generation_component'`.
The new tests initially accepted all 15 edits in each of the two
synthetic graphs. Folded BF16 and full FP32 now distinguish a missing
time port or edge from a valid path and reject altered projections,
Fourier phase/order, global merge, prefix axis, crop and residual.
The correct graphs still pass after renumbering. Ruff and targeted
Pyright passed.

In each installation the saved module and ATen graphs for the pinned
Stable Audio transformer passed. Duplicating either input of the
global addition, feeding the first text linear directly into the
second, or moving the final length-L slice to [0,L) gave four
mismatches per graph after JSON round-trip. This path checks the
single-prefix component interface, not a waveform.

### T632 results

Four output tests initially found only the text tensor. Six
invalid configuration cases also passed preparation, including a
zero denominator. The model now exports its native structured output
in the existing GraphIR v1 list. Widths must be positive integers
and the normalization interval finite and increasing. Both T626
builds passed `python tests/check_warnings.py -q tests/test_diffusers.py`
(73 tests, three reviewed Oobleck warnings). The ten new tests also
passed separately. Ruff and targeted Pyright passed.

At batch two and five tokens the identity and learned projection
cases agreed with independent meta construction in FP32 and BF16.
The two time paths each project 257 values for each row. For batch
one, eight tokens, input width 64 and output widths 64 and 32 the
counts remained 33,280 and 18,848 parameters and 65,792 and 65,664
counted FLOPs respectively. Each graph gained two output edges.
In both installations the existing Rust CLI accepted the old and new
JSONs with `validate --strict-static --strict-export --strict-weights --strict-warnings`.
Reading a legacy graph does not recover its omitted outputs.

### T633 results

The 13 new controls first failed without the measurement.
Both installations passed all 146 tests in
`python tests/check_warnings.py -q tests/test_diffusion_numerics.py`.
Running the T629 diffusion script gave 30/30 verified rows, including
the unchanged 26 original profiles. Ruff and targeted Pyright passed.

Seed 633 supplies two rows of five tokens at width 24 or 32. The
fixture interval [2,34] includes both endpoints. Start times are
[2,8.5] and end times [17.25,34]. The independent double-precision
calculation uses the normalized scalar, 128 sine and 128 cosine
features, then separate projection weights. It checks the ordered
text, start and end outputs, both joins and the final sample from
the T629 two-K/V-head denoiser at length 11. Both direct and exported
execution passed. Across the 24 new comparisons the maximum errors
were 3.937e-7 at width 24 and 2.657e-7 at width 32. The export uses
two separate programs with different example and live inputs.
Timing and text are synthetic, with no text encoder, classifier-free
guidance, scheduler or waveform decoding in these four rows.

### T634 results

At T633, swapping equal-length text and image streams on each joint
Q/K/V join or on the position IDs gave a false match. So did changing
the split output, axis, scalar input or pooled activation. In Wan and
PixArt the first caption linear could bypass GELU or change its
approximation. Of 28 new cases, 24 initially failed. Positive tests
also caught a missing dtype conversion in the first draft of the
FLUX output norm check. The revised check follows the cast, allowing
both a direct split and a contiguous copy with the same output port.

Both T626 builds passed 191 checks using
`python tests/check_warnings.py --with-generation -q tests/test_semantics.py tests/generation_components.py -k 'flux or caption_operands or pixart or wan or audio_prefix or diffusion_conditioning or pinned_generation_component'`.
Separate folded BF16 ATen traces of guided FLUX, text Wan and sized
PixArt at batch two also matched on each build. Ruff and targeted
Pyright passed. This tests ordered conditioning in the observed joint
blocks. It does not certify arbitrary attention kernels.

### T635 results

Both T626 installations passed 222 tests in
`python tests/check_warnings.py -q tests/test_attention_numerics.py tests/test_diffusion_numerics.py`.
Sixteen new or updated controls initially failed. Rerun the two
numerical commands from the README. All original 38 attention and 30
diffusion profiles were unchanged. Ruff and targeted Pyright passed.

With a five-token prefix and successive chunks of lengths 2, 3 and 1,
fresh FP64 prefixes agreed with the live CPU cache on Llama, mixed
window Qwen3, DeepSeek-V3 latent attention and its MoE variant. Their
28, 28, 44 and 68 comparisons respectively gave a maximum error of
6.281e-7. Tests changed one history at the second continuation,
covering a batch exchange, a stale value layout and a missing cache.
These are eager runs. Existing exported decode profiles remain
single-token.

A FlowMatchEulerDiscreteScheduler with shift 1 uses [1,0.75,0.25,0]
and model times [1000,750,250] divided by 1000. The reference uses
the T624 FP32 scalar phases, FP64 denoiser arithmetic and its own
latent updated by the predicted velocity times the sigma difference.
The scheduler and reference share only the initial sample and model
inputs. Comparing both schedules, three predictions and three updated
latents per run gave maximum errors 3.019e-7 without guidance and
2.783e-7 with guidance embeddings. Changing one time, terminal sigma,
prediction or feedback state failed. NaN remained unknown. The new
totals are 42/42 attention and 32/32 diffusion.

### T636 results

Replayed the two [T546 batches](#t546-acceptance-plan) at T635
on both T626 environments. The previous temporary expansion cache
had dangling symlinks for all 56 configs. The first attempt correctly
reported missing snapshots. We discarded that run, restored only
config bytes with the pinned SHA-256 and verified a fresh cache built
solely from repository fixtures against the restored files. Use
the following before the expansion command. The first batch still
uses the local Hub cache. Temporary refs point at the pinned
revisions and do not describe current publisher branches.

```sh
export EXPANSION_CACHE="$(mktemp -d)"
python - <<'CONFIGS'
import hashlib, json, os, tarfile
from pathlib import Path

fixtures = Path("tests/fixtures")
configs = {}
for archive in (fixtures / "headers").glob("*.tar.xz"):
  with tarfile.open(archive) as bundle:
    if "config.json" in bundle.getnames():
      raw = bundle.extractfile("config.json").read()
      configs[hashlib.sha256(raw).hexdigest()] = raw
raw = (fixtures / "upstream/openelm-270m/config.json").read_bytes()
configs[hashlib.sha256(raw).hexdigest()] = raw
for pin in json.loads((fixtures / "generative-expansion.json").read_bytes()):
  cache = Path(os.environ["EXPANSION_CACHE"]) / ("models--" + pin["repo"].replace("/", "--"))
  snapshot = cache / "snapshots" / pin["revision"]
  snapshot.mkdir(parents=True)
  (snapshot / "config.json").write_bytes(configs[pin["sha256"]])
  (cache / "refs").mkdir()
  (cache / "refs/main").write_text(pin["revision"])
CONFIGS
```

The two batches each returned 1 per installation. Both summaries
and all 69 passing native reports matched T602 byte for byte.
There were 15/19 and 54/56 strict passes and a separate gated
Llama exclusion. The six original revisions from [T558](#t558-results)
stopped at the following stages.

| Release | 5.26.0 | 5.28.0.dev0 |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | No root mapping | No root mapping |
| DeepSeek-OCR | No root mapping | Vision subconfig rejected |
| Unlimited-SVG | No root mapping | Vision subconfig rejected |
| OpenELM-270M | No built-in mapping | No built-in mapping |
| xLSTM-7b | Original kernel rejected | Original kernel rejected |
| Phi-3.5-MoE-instruct | Exact task rejected at replay | Exact task rejected at replay |

The [T558 component command](#t558-results) passed 457 tests per
build with the warning guard. These controls cannot replace the
original task. In particular [the Phi variant](#t576-results)
differs in rotary behavior and logits dtype. No weights or remote
code were loaded and no current Hub state was inferred.
