# Offline architecture verification

The 2026-12-21 run used engine commit `e6e243e`, Python 3.12.9, PyTorch 2.15.0
and two Transformers builds. The locked build was 5.26.0. The source build was
5.28.0.dev0 at `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`. No weight payloads,
remote model code or downstream card values were needed.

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
| Decode cache | GQA, MLA and hybrid tensors agree at lengths 5 and 13. DeepSeek-V3 has 35,136 main-stack elements per token. | Swapping hybrid layers at equal total size fails. Fixed recurrent state stays independent of length. |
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
uv run --no-sync pytest -q -rs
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
  python -m pytest -q -rs
)
```
