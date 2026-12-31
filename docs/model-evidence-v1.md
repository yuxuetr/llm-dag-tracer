# Model Evidence v1

**Model Evidence 1.1.0.** The JSON document describes what
one extraction established about one model. It lets a consumer compare a
specific field with an independent expectation and inspect the evidence
behind it. The [offline walkthrough](../README.md#model-evidence-v1-for-offline-consumers)
uses the native CLI and the two example readers.

## Boundary and ownership

In tracer 0.18.0 with the [T131 verification changes](../calibration/verification.md),
[GraphIR v1](../rust/src/schema.rs) retains effective configuration, folded
layer mappings, operator wiring and cache inputs. The existing
[AtlasSummary](../rust/src/atlas.rs) keeps cache totals but drops the ordered
increments and much of the configuration. Two hybrid schedules can have
identical totals while assigning memory to different layers.

Build the public document from validated GraphIR files. Reuse graph grouping,
coverage checks and existing measurements in the pure Rust library. Preserve
GraphIR, `schema`, `inspect --atlas-summary` and `diff` for their current callers.
Keep layer diagrams, comparison tolerances, presentation labels and verdicts
in each consumer. A consumer can request the original graph separately when
it needs operator wiring.

## Document and identity

The exporter writes `schema = "model-evidence"` and `schema_version = "1.1.0"`.
The v1 reader also accepts 1.0 documents. Expert geometry, parameter identity
and the MAC convention are optional. Leave absent claims unverified.
Use UTF-8 JSON. The unit of exchange is one model at one compatible set of
revisions and trace settings. Each component occurs once, each mode at most
once within it. Sort components by ID, traces by mode and layers by stack and
original index before assigning evidence pointers.

| Location | Meaning and source |
| --- | --- |
| `identity` | Portable model ID, repository source, model revision, normalized config SHA-256 and whether the input was declared or effective. Keep raw file hashes distinct. |
| `provenance` | Input GraphIR version, tracer, PyTorch and framework versions. Record a framework commit only when captured for this run. |
| `components[]` | Component ID, model type, declared architectures, resolved class, output roles and shapes per trace. Keep task selection separate from the declaration. |
| `components[].architecture` | Effective widths, layer and head counts, FFN, expert routing, activation, norm, vocabulary, position limit and RoPE fields as available. |
| `components[].layers[]` | Stack, zero-based original index, layer type and representative index when folded. Preserve non-contiguous schedules. |
| `components[].parameters` | Unique component parameters, breakdown, active counts with inclusion rules, sparse lookups, buffers and exclusions. |
| `parent_parameters` | Optional independently established parent inventory with shared and parent-only parameters. |
| `components[].traces[]` | Mode, dtype, batch, sequence and cache lengths, granularity, export strategy, folding, inputs and outputs. Keep `cache`, `compute` and `weights` under the trace that produced them. |
| `evidence` | Map from JSON Pointer to observation state and source records. |
| `diagnostics[]` | Stable code, affected pointer and reason for missing, conflicting or limited evidence. |

Validate each graph and the full set before projection or redaction. Reject
empty input, duplicate component/mode pairs and incompatible model identities
or trace settings. For the same component, reject disagreement between modes
on the resolved class, unique count or complete header digest. Prefill and
decode may have different sequence lengths. A local path or a family name alone cannot
identify a public checkpoint. Preserve missing revision information and
report weak identity. Never infer the producer's revision from the machine
reading the graph.

Export only portable identifiers and structured diagnostics. Exclude local
paths, credentials, free-form commands, raw warnings and unfiltered config
objects. Do not copy tensor payloads. A digest identifies the recorded
material within its documented scope.

## Field evidence

Each reported measurement needs a source. An entry may cover a homogeneous
array or object whose descendants share the same sources and state. A more
specific pointer takes precedence. Pointers resolve in the serialized
document. Source locators refer to a named input, such as a config key or
a GraphIR field within a specific component and mode.

This excerpt shows how a reader finds the original key for a width in the
[pinned Qwen3 config](../tests/fixtures/upstream/qwen3-8b.json).

```json
{
  "components": [
    {"id": "text", "architecture": {"hidden_size": 4096}}
  ],
  "evidence": {
    "/components/0/architecture/hidden_size": {
      "state": "known",
      "sources": [{"kind": "config", "locator": "hidden_size"}]
    }
  }
}
```

| GraphIR origin or observation | Public source rule |
| --- | --- |
| `declared:<key>`, `default`, `config` | Use `config` with the original key, `framework_default`, or `effective_config` respectively. Keep nested paths and aliases. |
| `override`, `fallback`, `inferred`, `derived` | Preserve the distinction. Record the rule and inputs for a derivation. |
| Official model instance, traced input or operation, header | Use `framework_model`, `graph` or `checkpoint_header` only where that observation was recorded. |
| Independent publication | Reserve `external_reference` for explicit citations. A config position limit cannot establish a published context claim. |

Keep multiple observations with their individual origins. A recomputation
from a config has the same underlying source. A passing calibration test
on a different model or revision adds no evidence to this run.

- `known` requires a value and at least one source. Zero is a value.
- Use `unknown` for missing evidence, `unsupported` for an observation the
  producer cannot make and `not_applicable` for a field outside the task.
  All three use JSON null and a reason. An omitted optional field conveys
  no claim. Never turn an absent legacy field into an observed zero through
  a deserializer default.
- `conflict` preserves incompatible observations of the same fact and
  scope, each with its value and origin. Leave the resolved value null.
  Mixing unrelated models is an invalid input set and fails before this step.

## Field and source matrix

Expand `C` to `/components/0`, `A` to `C/architecture`, `T` to
`C/traces/0` and `K` to `T/cache`. Replace array indices after sorting.
Input names use GraphIR paths, with `m` for model, `s` for summary and
`sf` for enrichment.safetensors. Braces enumerate sibling fields.
R is required, O optional, B required inside its optional block.
A nullable measurement marked unknown requires a reason in evidence.
Omitted blocks assert nothing. Structural identifiers must be unambiguous.

| Output pointer | GraphIR input | Unit | Scope | Need | Origin | Missing rule |
| --- | --- | --- | --- | --- | --- | --- |
| `/identity/model_id` | m.model_id | identifier | model | R | graph | null for private path or family alone |
| `/identity/{source,source_revision}` | enrichment.source, m.source_revision | identifier | repository | O | graph | omit unsafe values, flag weak identity |
| `/identity/config_sha256` | m.config_sha256 | SHA-256 | normalized root | R | graph | null if unavailable |
| `/identity/raw_config_sha256` | m.config_sources.raw_config_sha256 | SHA-256 | exact config bytes | O | graph | omit when original bytes are unavailable |
| `/identity/config_origin` | m.config_sources.config_sha256 | declared/effective | normalized root | O | graph | omit without tag |
| `/provenance/graph_ir_version` | schema_version | integer | graph set | R | graph | GraphIR v1 compatibility default |
| `/provenance/{tracer_version,torch_version,transformers_version}` | trace.*_version | version | run | O | graph | omit, never substitute local install |
| `C/id` | m.component | identifier | component | R | graph | v1 compatibility default text |
| `C/model_type` | m.model_type | family | component | R | graph | reject invalid name |
| `C/architectures` | m.architectures | class list | declaration | O | graph | empty list makes no head claim |
| `C/resolved_class` | m.resolved_class and source tag | class | actual task | O | framework_model + selection | unknown if missing |
| `A/{hidden_size,intermediate_size,head_dim}` | same m fields | channels | component | O | config_sources | unknown |
| `A/{num_hidden_layers,num_attention_heads,num_key_value_heads}` | same m fields | layers or heads | component | O | config_sources | unknown, avoid copying Q to KV |
| `A/{num_experts,num_experts_per_tok}` | same m fields | experts | router | O | config_sources | unknown unless inapplicable |
| `A/{activation,norm_eps}` | m.activation, m.norm_eps | name, scalar | component | O | hidden_act, rms_norm_eps or aliases | unknown |
| `A/{moe_intermediate_size,shared_intermediate_size,num_shared_experts}` | named gate, up and down projections | channels per routed expert, aggregate shared channels, experts | uniform routed or shared blocks | O | derived from framework parameter shapes | omit for opaque or inconsistent layouts |
| `A/{vocab_size,max_position_embeddings}` | same m fields | entries, positions | config | O | config_sources | unknown |
| `A/{rope_theta,rope_scaling}` | same m fields | base, settings | config | O | config_sources | omit unavailable settings |
| `C/layers/0/{stack,index,representative}` | layer_folding.mappings | stack, indices | original layer | B | derived from mapping | omit representative if unfolded |
| `C/layers/0/type` | m.layer_types, mapping archetype | label | original layer | B | effective_config or graph | unknown |
| `C/parameters/unique` | s.full_param_count | parameters | component | B | framework_model | reject missing count |
| `C/parameters/tie_word_embeddings` | m.config_sources.tie_word_embeddings | boolean | registered input and output parameter pair | O | framework_model | omit unless both objects are observed |
| `C/parameters/{breakdown,buffers}` | s.param_breakdown, s.buffers | parameters, elements and bytes | component | O | framework_model | omit unmeasured inventory |
| `C/parameters/{active_incl_embedding,active_excl_embedding,sparse_ple_params}` | s.active_param_count_*, s.sparse_ple_params | parameters | component per token | O | derived | unknown routing leaves activity unknown |
| `/parent_parameters` | s.seq2seq_params | parameters | full parent | O | framework_model | omit without inventory |
| `T/mode` | trace.mode | phase | trace | R | graph | v1 compatibility default prefill |
| `T/{batch_size,seq_len,cache_len}` | trace.* | sequences, tokens, past tokens | trace | O | graph | unknown if omitted |
| `T/{granularity,export_strategy,folded,dtype}` | trace.*, layer_folding.folded, m.dtype | settings | trace | O | graph, dtype source | unknown if omitted |
| `T/{inputs,outputs}` | inputs, outputs | names, dimensions and dtype | trace boundary | O | graph | omit missing tensors |
| `K/cache_kind` | s.kv_cache.cache_kind | layout | decode | B | graph | omit cache on prefill |
| `K/per_layer_elems_per_token` | s.kv_cache and past inputs | elements/token/sequence | original layers | B | derived | unknown without ordering |
| `K/{total_elems_per_token,total_bytes_per_token}` | s.kv_cache | elements or bytes/token/sequence | decode | B | derived | unknown without measurements |
| `K/fixed_state_bytes` | s.kv_cache.fixed_state_bytes | bytes/sequence | decode | B | derived | unknown, preserve measured zero |
| `T/compute/{traced_flops,full_flops}` | s.*_flops | FLOPs | trace, expanded | O | graph | unknown, mark limited coverage |
| `T/compute/flops_per_mac` | tracer counting convention | FLOPs/MAC | trace | O | derived | omit when unmeasured |
| `T/compute/{traced_activation_bytes,full_activation_bytes}` | s.*_activation_bytes | bytes | trace, expanded | O | graph | unknown |
| `T/weights/status` | weight_coverage_status() | coverage | component | B | graph | absent without sf |
| `T/weights/{header_sha256,coverage}` | sf.header_sha256, sf.coverage | SHA-256, tensor counts | checkpoint, component | O | checkpoint_header | omit missing audit fields |
| `T/weights/{total_bytes,dtype_breakdown}` | sf.total_bytes, sf.dtype_breakdown | storage bytes and counts | parsed shards | O | checkpoint_header | omit without headers |

### Independent controls

Run `pytest -q tests/test_upstream.py -k 'qwen3_decode_evidence or sentence_pipeline or decode_inputs_match'`.
These [offline tests](../tests/test_upstream.py) use explicit framework classes on
the meta device, pinned config bytes and a synthetic pooling declaration.

* Qwen3-8B has width 4,096, FFN 12,288, Q/KV heads 32/8 and head dimension
  128. The pre-folding config digest starts with `fd4b10f2`, the file hash
  with `f7c4eadf`. Removing `architectures` selects the same class with
  `inferred` origin. Its 8,190,735,360 parameters prove no header coverage.
* Qwen3-Embedding-8B declares Qwen3ForCausalLM. Config alone yields
  `logits [1, 8, 151665]` and 8,188,515,328 parameters. With
  `declared:modules.json` and last-token pooling the same root digest yields
  Qwen3Model, `sentence_embedding [2, 4096]` and 7,567,295,488 parameters.
  The different batch sizes belong to these two probes.
* The four-layer Qwen3.5 control has representatives [0, 2] and [1, 3].
  At both 5 and 13 tokens the upstream tensors give [0, 64, 0, 64] elements
  per token, 256 bytes/token plus 5,632 fixed bytes per sequence.

GraphIR v1 alone cannot recover the original config bytes or file digest,
a framework commit, the full pooling manifest, a complete inventory of
untraced components, a reliable sliding-window cap for every layer, or
unsupported operator costs. It cannot certify a published context window,
numerical accuracy, benchmark results or release metadata. Keep external
observations separate and leave missing claims open.


## Measurement rules

| Field group | Comparison contract |
| --- | --- |
| Layers and cache | Expand folded representatives to the original stack order. In decode, report unclipped KV elements and bytes per token per sequence, ordered per-layer increments, cache kind and fixed state bytes per sequence. Track sliding windows separately. Prefill alone cannot establish decode growth. |
| Parameters | Count unique parameter objects once per scope. Keep shared aliases, buffers, routing assumptions, embedding inclusion and storage separate. Never add prefill to decode. Use the parent inventory for shared encoder/decoder models. |
| Compute | Report traced and expanded FLOPs with two FLOPs per MAC, activation bytes and exact execution conditions. Mark incomplete operator coverage. Optimized inference estimates require a separate method. |
| Weights | Preserve header SHA-256, shard and tensor coverage, dtype storage, quantization auxiliaries, shape discrepancies and sharing evidence. Use GraphIR's component coverage states. Complete shape evidence establishes no tensor values or numerical equivalence. |

Use exact nonnegative integers for counts and bytes. Readers must preserve
integer precision or reject values outside their exact range. Reject overflow,
non-finite numbers and ambiguous units. Report estimates explicitly.

**Worked controls.** For Qwen3-8B at batch 1, decode length 1 and cache
length 13, each of 36 layers adds `2 × 8 × 128` = 2,048 elements per token.
That gives 73,728 elements or 147,456 bytes in bfloat16. A config-only run
has absent weight coverage. For DeepSeek-V3, compressed MLA adds
`61 × (512 + 64)` = 35,136 elements. Swapping a recurrent and a KV layer in
a hybrid schedule must be detectable even when the total stays constant.
Detecting the swap needs the original graph or an independent schedule.

## Versioning and validation

The [Draft 7 schema](../rust/schema/model-evidence-v1.json) is the sole
wire-format authority. All references resolve within this file. Use the
[offline examples](../rust/tests/fixtures/evidence) and replay the invalid
cases by replacing the given pointer in the named base document, or deleting
the member when the case has no value. Run
`cargo test --manifest-path rust/Cargo.toml --no-default-features --test evidence`.
Counts use unsigned 64-bit integers from 0 through 18446744073709551615.
Write them as decimal integers. The native CLI rejects duplicate JSON
members, including escaped aliases, and floating point count encodings.
Rust callers can use `evidence::read_json` before `validate_evidence` to
detect duplicates before a generic JSON parser discards them.
Tensor dimensions also allow the dynamic
sentinel -1. Component IDs are unique within the document, modes within a
component, (stack, index) pairs within a component and evidence pointers
within the root map. Never use an array offset as a cross-document key.

Version the public document independently of GraphIR and the tracer package.
The v1 schema accepts a string with three decimal components, beginning
with `1.` and without leading zeros, suffixes or whitespace. For example,
`1.12.5` is syntactically valid. A patch preserves wire semantics.
A minor version may add optional fields.
Older readers ignore unfamiliar optional fields and decline claims they
cannot interpret. Removing or retyping a field, changing scope, units or
required states needs a new major version. Reject an unsupported major.

For `parameters.breakdown`, sum only the nine required buckets listed in
the schema. They partition `parameters.unique`. A future optional subtotal
may overlap them. Adding it into the sum could count parameters twice or
hide a deficit in a required bucket.

In locked causal replay, `sparse_ple_params` counts only the distinct
ngram embedding tables at the declared one-based PLE layer IDs.
The Qwen4 conditional parent's text component is checked against a
local full-depth causal text model. The subset excludes the regular
token table, projections and convolutions. A missing count for a
present table fails strict replay. A positive count on a model with
no such tables is a mismatch.

For a single trace, compare each pair of recorded counters independently.
Every measured operation contributes at least once to expanded work, so
`full_flops` must be at least `traced_flops`. The same rule applies to
`full_activation_bytes` and `traced_activation_bytes`. Partial coverage
still counts the same measured operations on both sides. An absent
counter remains unknown. The folding flag alone gives no per-op repeats.
These checks establish neither full operator coverage nor parent costs.

The native CLI reads a file or a directory of `graph_ir*.json`.
The explicit export subcommand keeps file names separate from actions.

```sh
llm-dag-tracer evidence schema -o model-evidence.schema.json
llm-dag-tracer evidence export out/qwen3 -o model.evidence.json
llm-dag-tracer evidence validate model.evidence.json
```

Schema checks cover shape, types and required fields. Semantic checks cover
unique keys, pointer resolution, source/state consistency, layer alignment,
count conservation and coverage claims. Return 0 for a well-formed,
internally consistent report, 1 for invalid data and 2 for usage or I/O
errors. Preserve valid reports with explicit evidence gaps. Consumers decide
which fields must be known to pass their own checks.

## Consuming a report offline

For a text decode profile, copy [read_evidence.py](../examples/read_evidence.py)
and point `BIN` at the native CLI built in the
[walkthrough](../README.md#model-evidence-v1-for-offline-consumers). Run the
following from the checkout to try the example before copying it.

```sh
python3 -I -S examples/read_evidence.py --tracer "$BIN" examples/qwen3-8b.evidence.json
```

The script reads the file once, sends its bytes to `evidence validate -`
and parses them only on success. It needs no Python packages. Consume
stdout only on exit 0. The path-only form assumes prior validation of the
same bytes. The [Rust example](../rust/examples/read_evidence.rs) performs
both steps in-process. Both examples require component `text`, mode
`decode` and known width. They select by ID and mode within this report.

| Input | Native validation | Decode profile |
| --- | --- | --- |
| Checked-in 1.0 Qwen3 report | Pass | Width 4096, partial compute, `flops_per_mac` null |
| Current 1.1 Qwen3 export | Pass | Width 4096, partial compute, `flops_per_mac` 2 |
| Later v1 with optional overlapping subtotals | Pass if required buckets still balance | Same known fields |
| Omitted parameter inventory | Pass | `unique` null |
| Prefill only, or missing or conflicting width | Pass with consistent observations | Unavailable, exit 1 |
| Duplicate JSON member, malformed version, unsupported major or invalid count | Fail | No profile |

Use the full report when the distinction between omitted, unknown,
unsupported, inapplicable and conflicting measurements matters. The
profile is a query result. Its `width_evidence` key locates all observations
for the width in the original evidence map. Neither a readable profile
nor a model ID authenticates the source. For the example, a requirement
for a captured revision fails even though the declared width agrees.

To accept arbitrary components from Rust, add this dependency under
`[dependencies]` in a crate beside the tracer checkout.

```toml
llm-dag-tracer-rs = { path = "../llm-dag-tracer/rust", default-features = false }
```

This `src/main.rs` prints one component ID per line after validation.
Reading the original input preserves duplicate-key detection.

```rust
use llm_dag_tracer_rs::evidence::{read_json, validate_evidence};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let data = std::io::read_to_string(std::io::stdin().lock())?;
  let report = read_json(&data)?;
  validate_evidence(&report)?;
  for component in report["components"].as_array().ok_or("missing components")? {
    println!("{}", component["id"].as_str().ok_or("missing component ID")?);
  }
  Ok(())
}
```

From that crate, run `cargo run --offline --quiet < ../llm-dag-tracer/examples/qwen3-8b.evidence.json`
with cached dependencies. The expected line is `text`. The
[compatibility replay](../tests/evidence_readers.py) also compares both
decode examples against fresh reports and altered inputs.

### Checking local distributions

With cached dependencies, start at a clean checkout. Set `REPORTS` to the
absolute directory written by `tests/evidence_conformance.py`. Use Python
3.12 or 3.13 with the framework dependencies installed. The temporary
environment below reuses that interpreter's dependencies. Do not add
the tracer source directory to its search path.

```sh
work="$(mktemp -d)"
export CARGO_TARGET_DIR="$work/target" HF_HUB_OFFLINE=1
uv build --offline --out-dir "$work/dist"
cargo package --offline --manifest-path rust/Cargo.toml --no-default-features
deps="$(python -c 'import site; print(site.getsitepackages()[0])')"
python -m venv --without-pip "$work/env"
cd "$work"
py="$work/env/bin/python"
uv pip install --offline --no-deps --python "$py" dist/*.whl
site_dir="$("$py" -I -c 'import site; print(site.getsitepackages()[0])')"
printf '%s\n' "$deps" > "$site_dir/framework.pth"
"$py" -I -c 'import llm_dag_tracer as m, sys, pathlib; assert pathlib.Path(m.__file__).is_relative_to(sys.prefix)'
tar -xzf dist/*.tar.gz
tar -xzf target/package/*.crate
export VIRTUAL_ENV="$work/env" LLM_DAG_TRACER_VENV="$work/env"
cd llm-dag-tracer-rs-*/
cargo test --offline --no-default-features
cargo test --offline --no-default-features --example read_evidence
cargo build --offline --no-default-features --example read_evidence
cargo build --offline --features cli
cd "$work"/llm_dag_tracer-*/
bin="$CARGO_TARGET_DIR/debug/llm-dag-tracer"
"$py" -I -S tests/evidence_readers.py "$bin" "$CARGO_TARGET_DIR/debug/examples/read_evidence" "$REPORTS"
"$py" -I -m llm_dag_tracer.verify examples/qwen3-8b.evidence.json \
  tests/fixtures/upstream/qwen3-8b.json --component text --strict --tracer "$bin"
```

Use a regular, installed Transformers dependency for these commands.
For a local Transformers checkout, put its absolute `src` path on a
separate line **before** the dependency directory in `framework.pth`.
The wheel supplies the Python verifier. Pass the native executable
explicitly because the wheel's same-named command handles extraction.
The crate includes the schema and pure reader fixtures. Run framework
integration tests from the repository, where the shared configs live.
The source archive supplies the two reader replay inputs and test driver.

## Independent configuration checks

The Python `compare_config(config, doc, component)` function in
[verify.py](../src/llm_dag_tracer/verify.py) expects an already validated v1
document. Its source pointers refer to a separate config. The observed pointers
refer to the evidence document. Compare the two after pairing the inputs.
For a present measurement, look up its exact evidence pointer first and
then walk toward the root until a covering entry is found. An explicit
null needs its own observation and reason. An omitted architecture block
leaves its measurements unknown even if the component has a source.
The default strict check fails on missing width and depth. Exploratory
checks still compare available declarations such as the model type.
RoPE groups with no recognized settings cannot establish a match.
If other settings are comparable, the row lists only the keys compared.
LongRoPE settings include `short_factor`, `long_factor`, `short_mscale`
and `long_mscale` when present. A missing declared setting in an older
report leaves the comparison unknown. Settings describe configuration.
Which frequencies contribute to a forward must be tested separately,
as in the [Phi MoE boundary check](../calibration/verification.md#t314-results).

For the [supplemental field audit](../calibration/verification.md#t479-results),
call `compare_framework_fields(model, doc, component)` from the same module.
Build an independent, full-depth Transformers meta backbone from the paired
original config in the recorded Transformers version. Pass both towers for
BART and T5 and select one by component ID. The comparator checks supported
module attributes and projection shapes. For example, Falcon's packed
projection must fit the actual key/value head count even in multi-query
mode. Falcon with ALiBi leaves the rotary base unscored. An unsupported field has no
row. A missing observation for a supported field is unknown. An inconsistent
reference or version raises `ValueError`. Keep these comparisons separate
from the raw declaration score and the portable strict check.
Omitting the entire architecture leaves its fields unknown, including
otherwise inapplicable ones. Layer labels are checked separately.

The [activation and normalization checks](../calibration/verification.md#t477-results)
use the FFN activation. Falcon reads `activation`, including its framework
default. The fixed names `bloom_gelu`, `relu2` and `silu` denote BLOOM's
tanh GELU approximation, RWKV's squared ReLU and the LFM2 or LFM2 MoE
gate respectively. The comparator exercises each block with small
deterministic inputs and synthetic projections. For routed LFM2 it selects
one expert per block. This check covers the activation independently of
the router's token selection.

For BART, OPT and OLMo, the fixed normalization epsilon is `1e-5`.
DistilBERT uses `1e-12`. The audit checks every normalization site in
the selected backbone or tower. For OLMo it compares the parameterless
operation on a low-variance input. Values fixed by the implementation
use `derived` evidence. Older reports with null observations remain
unknown until re-exported.

The [position checks](../calibration/verification.md#t478-results)
verify GPT-J's fixed base of 10,000 when multiple frequency pairs
are observable. An older report with a null base remains unknown.
For the audited absolute position tables, BLOOM's ALiBi and T5's
relative bias, the comparator requires a complete stack and matching
embedding inventory before returning `not_applicable` for a null
`rope_theta`. T5 also requires the attention parameter count. Missing
evidence leaves the result unknown. An unused rotary setting in the
config cannot establish a match.

For OLMo 3, `attention_geometry` follows each representative's live
query and key paths to the frequency buffer and scaling factor chosen
by the original layers. The full and sliding branches can be exported
in either order.

On [supported text backbones](../calibration/verification.md#t456-results),
the supplemental `layer_types` row reads every original block, including
folded copies. The expected schedule comes from the attention, mask or
state modules. Compare it to the portable `layers` stack in index order.
A shortened reference raises `ValueError`. An unrecognized selector or
missing label leaves the schedule unknown. A conflicting label source
overrides a covering source. Count the supplemental check only once,
where the raw declaration was absent.

For Qwen2.5-VL and Qwen2.5-Omni, pass the text module at
`parent.model.language_model` from the full VL or Thinker task and
select `text`. The [tower checks](../calibration/verification.md#t463-results)
use the text mask selector and the original layer indices. The Omni
talker is outside this comparison.

For BART and T5, select `text_encoder` or `decoder` on the same full
backbone. The [two-tower checks](../calibration/verification.md#t465-results)
distinguish causal self-attention from noncausal cross-attention.
T5 labels the first block of each stack `relative_bias_attention`
because it owns the bias table used throughout that stack.
The comparison allows shared token embeddings and requires separate
block weights in these audited configurations.

When a declaration and parameter inventory are available, source replay
rebuilds the full local base or generation model for BART, Marian, M2M100,
Pegasus-X, T5, mT5, UMT5 and LongT5. The verifier's `multimodal` result
compares the component totals, shared names, parent-only parameters and
the unique parent count. It counts each parameter object once. A mismatch
fails verification with `component_inventory`. A missing tower leaves the
inventory `unknown` and appears in `missing_components`. The other tower
and any reported parent fields are still checked. Role and buffer coverage
are separate. M2M100's sinusoidal buffer bytes depend on each component's
trace dtype. Conflicting or absent dtypes leave those bytes unknown.
An effective-only digest cannot authenticate the original declaration.

For [verified dense text stacks](../calibration/verification.md#t409-results),
five expert fields can receive `not_applicable`. The check requires the
full set of independent dense projections at every layer and framework
evidence for the corresponding dense parameter total and zero router,
routed and shared expert counts. Removing that evidence leaves the
result unknown. A reported expert dimension on such a stack is a mismatch.
The document retains its original nulls and omitted keys. A zero count
alone never supplies a missing scalar.

The [dense projection checks](../calibration/verification.md#t464-results)
account for the input-first weight axes in GPT-2 Conv1D. OPT and BART
own their two FFN projections directly on each layer. T5 supports
both one and two input projections, according to the gating setting.

For [BLOOM, GPT-J, GPT-Neo and Falcon](../calibration/verification.md#t476-results),
the comparator verifies both FFN projections in every layer. BLOOM uses
four times the hidden width. GPT-J and GPT-Neo use the same expansion
when `n_inner` and `intermediate_size`, respectively, are unset. These
derived widths remain distinct from Falcon's `ffn_hidden_size`, which
can come from a framework default. A null width in an older report
remains unknown. Re-export to record the effective width and its source.

For Qwen4 MoE text, a null dense `intermediate_size` can receive
`not_applicable` when every block has the expected routed and shared
projections and gates. The check also requires matching parameter
counts for all three expert roles and zero dense FFN parameters.
Removing a required count leaves the result unknown. The routed and
shared expert widths are compared separately.

For [Mamba and Falcon-Mamba](../calibration/verification.md#t467-results)
and [RWKV](../calibration/verification.md#t468-results), the full
recurrent structure can establish that the five expert fields, query
and KV head counts, head dimension and RoPE base are inapplicable.
The comparison checks original layer indices, state and projection
shapes, parameter ownership and the reported counts for recurrent,
FFN, normalization and expert roles. RWKV has a separate channel mixer.
The Mamba families have no separate FFN. These checks leave context
limits to independent declarations. In particular, neither the state
size nor the convolution width supplies a token limit.

For [Zamba](../calibration/verification.md#t469-results), the hybrid
positions reuse one transformer. The five expert fields require
a verified unique FFN total, distinct bridges and zero expert counts.
When several layers share the transformer, the reported alias groups
must agree with the full backbone. Removing the alias evidence leaves
the comparison unknown. The attention fields remain applicable.

For GPT-Neo and Qwen4 the schedule row preserves original labels alongside
the expected effective types. Qwen4MoeTextConfig maps full attention to indexed
attention. Changes at the same total depth are reported by logical index.

The loader checks nested component dimensions using the official config
class's aliases, including towers that omit their own model type. Per-stage
arrays retain their entries. Norm epsilon and rotary bases must be finite
and positive. The verifier checks the supplied declarations independently
of framework defaults. A numeric RoPE factor of `1` agrees with `1.0`.
A boolean `true` in its place fails, including inside a factor array.

For width, depth, head counts, FFN size and positions, the verifier
resolves the scoped class from the original path and the local Transformers
registry. It reads alias names and native fields without instantiating the
config. The pinned BLOOM `n_embed` and T5 and LongT5 `n_positions` remain supported.
If no class can be resolved, generic aliases still apply. A BERT config with
`hidden_size=64` and `n_embd=96` declares 64 channels. Removing `hidden_size`
leaves that width unknown for both the field and the encoder task. GPT-2
treats the same pair as a conflict and cannot derive its head width from it.
DistilBERT uses its own positive integer `hidden_dim` for the FFN. Omitting it
leaves a framework default, while an explicit null or zero fails validation.

RWKV maps `max_position_embeddings` to `context_length`. This limit
describes a single forward call. It does not cap the number of tokens
processed across successive recurrent steps. A separate `seq_length`
does not establish the limit. Both aliases must agree when supplied.

T5, mT5, UMT5 and LongT5 read FFN width from `d_ff`. An omitted `d_kv`
leaves head width independently unknown even when the hidden width divides
evenly by the head count. For `feed_forward_proj`, strip the `gated-` prefix
and map the historical `gated-gelu` spelling to `gelu_new`. The comparison
retains the original spelling in `declared`. A contradictory `dense_act_fn`
produces a conflict. The tested framework versions force shared embeddings
for these families. On the decoder, a raw false tying flag remains visible
in `declared`. The expected value is true and an independent measurement
of the embedding and head must still agree. A missing observation remains
unknown. This check concerns the framework model only.

For routed Granite MoE and Granite MoE Hybrid, Mixtral, OLMoE and Phi MoE,
`intermediate_size` supplies the per-expert width. Dense Granite Hybrid
uses `shared_intermediate_size` as the FFN width and has no routed width.
The shared projection measurement checks the same declaration independently
using every representative and the expanded shared parameter total.
Disabled routing requires explicit zero routed and router inventories.
For LFM2 MoE, Qwen2 MoE, Qwen3-MoE, Qwen3-Next, Qwen4 MoE text, DeepSeek V2/V3/V3.2
and Dots1, compare `moe_intermediate_size` separately. Use
`shared_expert_intermediate_size` for Qwen2 MoE, Qwen3-Next and Qwen4 MoE text.
Granite Hybrid uses `shared_intermediate_size`. DeepSeek and Dots1
require both `n_shared_experts` and the routed width to derive the
aggregate shared width. Missing declarations leave the comparison unknown.
The Qwen3 MoE block ignores `shared_expert_intermediate_size` even
when a release supplies zero. The projection inventory establishes
the absence of the shared branch independently.

The following fields still require evidence beyond this configuration check.

| Claim | Required observation and remaining gap |
| --- | --- |
| Projection bias and QK normalization | Inspect projection biases and Q/K norm modules or complete checkpoint entries. No per-projection facts in v1. |
| Sliding window length | A sliding layer type establishes a schedule, not the window size. |
| Gating and norm kind | Verify producer paths and module classes. Activation and epsilon alone cannot establish either. |
| Shared experts | DeepSeek V2/V3/V3.2 and Dots1 concatenate equal-width experts. Qwen2 MoE, Qwen3-Next and Qwen4 MoE text each use one gated shared MLP. Granite MoE Hybrid has one shared MLP with a fused input projection even when routing is disabled. Qwen3-MoE, Mixtral, LFM2 MoE, OLMoE, Phi MoE and Granite MoE need an explicit zero shared count. No routing policy follows from dimensions. |
| Weight tying | Before counting parameters, compare the official input embedding and output projection by object identity. GraphIR records `shared_parameter` or `distinct_parameters` for an observed compatible pair. A matching alias proves sharing. Missing aliases or a missing head alone cannot establish separation. |
| Output head and MTP | Check the selected task, output roles and actual traced head. A declared architecture or MTP depth alone is insufficient. |

### Comparing compute

Use `verify.compare_flops(reference, component, mode)` after pairing and
validating the report. The independent reference is a flat dictionary with
`component` (component ID), `resolved_class`, any applicable `pooling`,
`mode`, `batch_size`, `seq_len`, `cache_len`, `dtype`, `granularity`,
`inputs` and `outputs` (ordered tensor names, shapes and dtypes), `coverage`,
`flops_per_mac` and `full_flops`. Both sides must report complete operator
coverage. Missing conditions or dynamic dimensions yield `unknown`. Different
execution conditions yield `scope_mismatch`. Only aligned measurements can
match or disagree on the expanded FLOP count.

The native exporter requires explicit operator counts, repeat counts and
static tensor shapes. Only a reviewed set of ATen layout operations such
as `aten.view.default`, `aten.transpose.int` and `aten.slice.Tensor` can
contribute an explicit zero to complete coverage. For positive counts the
exporter independently checks the axes, floating dtypes and two FLOPs per
MAC for matrix products (`mm`, `bmm`, equal-batch matrix `matmul`) and
two-input linear projections. An unsupported operator, inconsistent
counter, overflow, missing measurement or opaque fused kernel leaves
coverage partial. The counters are preserved for inspection. A standalone
report lacks the operator geometry needed to repeat this export check.
Counting arithmetic does not measure data movement or latency.

The Python diagnostic `verify.elementwise_flops(graph)` reads the original
GraphIR. It replays `aten.add.Tensor` with unit alpha and `aten.mul.Tensor`
on PyTorch meta tensors. Each operand needs a static shape and known
dtype. Alongside real inputs, multiplication supports matching complex64
or complex128 tensors and a real scalar multiplying a complex tensor.
A single tensor requires a finite numeric `arg_1` literal.
Both the broadcast shape and the promoted dtype must agree with the
recorded output. A floating output contributes one FLOP per element.
A scalar contributes one and an empty tensor contributes zero.

| Row status | Contribution to the two subtotals |
| --- | --- |
| `counted` | Real scalar operations for the trace, multiplied by `repeat_count` for the expanded graph |
| `non_floating` | Zero for an integral or Boolean output |
| `unknown` | Excluded with a reason, including missing counters, attributes or repeats, unsupported scaling and inconsistent tensor metadata |
| `already_counted` | Excluded because the node already has a positive counter |

The diagnostic covers only these explicit operators. Fused internals and
other operator families are outside its scope. Its JSON is optional and
separate from Model Evidence 1.1. Neither subtotal is a valid replacement
for `compute.full_flops` in a comparison.

### Operator work

The optional `verify.operator_work(graph)` report includes the add and
multiply rows above. It also checks subtraction, true division, special
functions, reductions, normalization and activations. Run Python extraction
with `--with-operator-work` to save one report per trace in
`operator_work.json`. Preserve the associated GraphIR for review.
This diagnostic is separate from Model Evidence 1.1.

For floating `aten.scatter_add_.default`, the diagnostic checks the
DeepSeek-V3.2 dynamic key compaction and the Qwen4 MoE grouped window
in prefill and single-token decode. It follows the mask input through
a padded cumulative sum, relative slots and a validity filter. Each
activation input along this path requires a unique matching graph
edge, including the destination, index and source of the write. Qwen4
decode must also pad the matching layer's retained tail by one group.
For a binary attention mask these paths add once per **source** element,
including zero additions to repeated slots. The Qwen4 example adds
8 × 256 elements to a 12 × 256 window. The extra group adds no writes.

The row remains `unknown` with null FLOPs because the export carries
no actual mask values. A verified path has reason
`requires_binary_attention_mask` and an `if_binary_attention_mask`
object with `traced_flops` and `expanded_flops`. Both subtotals exclude
this conditional work. An unverified path has reason
`unverified_compaction` and no conditional count. Integer writes used
to construct a Boolean attention mask have no floating scatter row.

Each counted row uses a formula evaluated on tensor shapes. A scalar
add, subtract, multiply or divide costs one FLOP. Ignore casts and constant
preparation. Count explicit sign changes, special function calls and
comparisons in their own units. For a reduction or normalization over
`N` elements in `G` independent groups, each group has width `N/G`.
For pointwise operations, `N` is the output element count.

| Explicit operation | Scalar FLOPs | Other work |
| --- | ---: | --- |
| Floating add or subtract with unit alpha, multiply or true divide | N | |
| In-place floating addition to a verified contraction result | N | |
| Linear, Conv1d or addmm bias with verified matrix work | N | |
| Floating baddbmm with verified matrix work and broadcast bias | N additions plus N per nonunit scale | |
| Complex product or real scaling of a complex tensor | 6N or 2N | |
| Polar coordinates to complex values | 2N | N sin, N cos |
| Unpadded average pooling over complete windows of width K | K per output | |
| Reverse subtraction, reciprocal or verified in-place routing division | N | |
| Pointwise maximum or finite lower clamp | 0 | N comparisons |
| Explicit two-bound floating clamp | 0 | 2N comparisons |
| Maximum along one axis with index output | 0 | N − G comparisons |
| Absolute value, sign or power with tensor exponent | 0 | N corresponding calls |
| Floating `aten.neg.default` | 0 | N neg |
| Sum or sequential inclusive cumulative sum | N − G | |
| Mean including division | N | |
| LayerNorm without affine parameters | 5N + G | G rsqrt |
| LayerNorm with weight and bias | 7N + G | G rsqrt |
| L2 vector norm | 2N − G | G sqrt |
| Explicit square, or scalar power of two or three | N or 2N | |
| Stable softmax | 3N − G | N exp, N − G comparisons |
| Softplus on nonempty input | unknown | N comparisons |
| Sigmoid or SiLU | 2N or 3N | N exp |
| GELU with erf or tanh approximation | 4N or 8N | N erf or N tanh |
| ReLU | 0 | N comparisons |
| Explicit sin, cos, log, sqrt, exp, tanh or rsqrt | 0 | N corresponding calls |

For `baddbmm`, require matching inputs shaped [B, 1, K], [B, Q, D]
and [B, D, K], a [B, Q, K] result, and a recorded cost of 2ND for
N = BQK. Only the output arithmetic enters the scalar subtotal.
Use the ATen defaults of one for omitted alpha or beta in a present
attribute map. Zero scales, missing operand evidence and conflicting
matrix counters leave this work unknown. Counts follow the output
formula even if a kernel folds a scale into another operation.

Softplus needs one matching activation edge or a matching entry for
a lifted parameter, buffer or constant. Missing or conflicting source
evidence gives `unverified_softplus_input` without bounds or comparisons.
For valid, nonempty Softplus inputs, the optional operator diagnostic
includes `softplus_bounds` for `traced` and `expanded` work. Each pair
is an inclusive [minimum, maximum]. For N elements let M be the number
that take the nonlinear branch. The linear branch requires
`beta * x > threshold`, so equality takes the nonlinear branch. In
`log1p(exp(beta * x)) / beta` count M calls to each special function
and reuse the product from the comparison. For nonunit beta, N products
and M divisions give [N, 2N] scalar FLOPs. For unit beta both scalings
are omitted. Both special functions have range [0, N] with the same
unknown M. This is a mathematical work model. Kernel instructions and
branch outcomes are unobserved. Only the comparisons enter known totals.

The [operator census](../calibration/verification.md#t460-results)
keeps expanded ranges in `conditional.softplus` and source additions
in `conditional.if_binary_attention_mask`. Each entry reports eligible
sites and expanded calls. Missing premises leave the site in the gap
count and exclude it from that estimate. Neither entry contributes
to the unconditional scalar subtotal.

For `aten.linear.default` or a single such operation in `nn.Linear`,
require input `[..., K]`, weight `[O, K]`, bias `[O]` and output
`[..., O]` in the same floating dtype. The recorded positive counter
must equal `2 × K × N`. For Conv1d, K is the per-group input width
times kernel length. Check the group and output geometry first.
For linear, Conv1d and addmm, require one valid edge per activation
and matching metadata for each lifted operand. A missing operand or
ambiguous edge leaves the bias work unknown.
Count the bias once, leaving the matrix measurement intact. Bias-free
pairs have no row. Extra operations, invalid bias shapes and counters
that could include the addition yield `unknown`. The addmm case requires
default scaling, a bias vector [O], and matrices [M, K] and [K, O].
Complex multiplication uses four real products and two additions.
Scaling both components by a real scalar uses two products.

For `aten.add_.Tensor` require a writable activation from a matrix
product or multi-input einsum with positive contraction work, or
a fresh two-input `aten.mul.Tensor` with verified pointwise work.
Check the operands of both calls and the destination port, shape
and dtype. Count the write once even
if multiple outputs alias the result. Exclude weight and buffer updates
and leave unverified floating destinations unknown. A separate
`aten.square.default` costs one multiplication per floating element.

For `aten.sub.Tensor` and `aten.div.Tensor`, count the broadcast output
after type promotion. Integer subtraction contributes zero. True division
of two integer tensors normally produces floating results and contributes
one FLOP per element. Boolean subtraction stays unknown because CPU eager
execution rejects inputs that meta can promote. Scalar literals must be
finite. A floating `aten.clamp.default` also accepts the exact exported
upper attribute string `inf` with a finite, representable lower bound.
The reference counts the explicit maximum and minimum even if an
optimized kernel can omit the latter. For in-place division require a fresh activation from the
values port of top-k or a gather output, with matching shape and dtype.
Floor division and rounding-mode overloads are outside this report.
One special function call per output element is a
shape-based estimate. It makes no claim about the values of the operands.

For `aten.softplus.default` with positive beta and finite threshold,
`beta × x > threshold` selects the linear branch. Equality uses the
nonlinear formula. The graph lacks input values, so nonempty rows
retain `unknown` with reason `data_dependent_softplus` and null FLOPs.
Only the comparison count enters the other-work subtotal. Neither
branch frequencies nor exp and log1p counts can be inferred from shape.

For `aten.neg.default`, count one sign change per floating output element
in `traced_other.neg` and scale by the layer repeat in `expanded_other.neg`.
Integer negation stays `non_floating`. Boolean negation stays `unknown`.
Do not infer sign changes hidden inside a fused kernel.

LayerNorm reuses centered values for variance and scaling. It adds
epsilon once per group. For SiLU, multiply the input by the sigmoid.
For tanh GELU, evaluate the cube with two multiplies. These choices
define a reproducible formula count. Optimized kernels may use different
algorithms or collapse multiple operations.

Meta execution must reproduce the recorded shape and dtype. An empty
sum or mean domain, malformed axis, unsupported exponent or inconsistent
affine parameters yields `unknown`. A single LayerNorm affine tensor is
ambiguous because GraphIR omits positional `None` arguments. A Boolean
mask normally accumulates into int64 and contributes zero FLOPs. An
explicit Boolean cumulative sum stays unknown because eager CPU execution
rejects the accumulator type accepted by meta. Operators outside the supported
set have no row. An empty list of unknowns cannot establish full coverage.

`traced_subtotal` and `expanded_subtotal` contain scalar FLOPs only.
`traced_other` and `expanded_other` group the other units by name, with
per-row details when applicable. Expansion multiplies each contribution
by its verified positive repeat count. No work is inferred inside a fused
attention kernel. Do not combine this report with the narrower add/multiply
report or use it to replace the original MAC measurement.

### Fused attention

Python `--with-sdpa-work` saves one diagnostic per graph in `sdpa_work.json`.
The same `verify.sdpa_work(graph)` inspects only
`aten.scaled_dot_product_attention.default`. Other kernels and decomposed
attention have no rows. An empty report gives no evidence of a match.

For the batch B and heads H of the QK product after broadcasting,
query length L and key length S, define G = B × H × L groups and
N = G × S scores. Grouped attention uses the query head count.
Let O be the number of elements in the replayed output. Broadcasting
only the value tensor can increase O without adding softmax groups.

| Unit | Dense reference per invocation |
| --- | --- |
| `matrix_flops` | 2 × (N × query width + S × O), already in the graph counter |
| `scalar_flops` | 3N − G for stable softmax, plus N for non-unit scale and N for a floating mask |
| `exp` | N |
| `comparisons` | N − G |

Default scale is the reciprocal square root of query width. A Boolean mask
or causal flag adds no floating bias. Include all scores even if masked.
The reference excludes mask construction, dropout and kernel optimizations.
It cannot prove numerical equivalence or the presence of an omitted optional mask.

Only `match` rows contribute to `traced` and repeat-weighted `expanded` totals.
Require static positive rank-four Q/K/V, compatible masks and dtypes, a
matching PyTorch meta output and the recorded matrix count. Contradictions
give `mismatch`. Missing observations, asymmetric grouped key and value heads,
unsupported layouts, nonzero dropout and ambiguous attributes give `unknown`.
Each excluded row carries a reason. Keep this diagnostic separate from
the explicit operator report, GraphIR counters and Model Evidence.

### Declaration matrix

Each number counts matches out of 29 components in 27 pinned configs per build.
The comparison requires a source value or an explicit derivation. Unspecified
settings remain unknown even when the framework supplies an effective value.

| Observation | Config or derivation | Unit | Matches |
| --- | --- | --- | ---: |
| Model type, architecture list | Selected type and declared class names | class | 28, 29 |
| Width, depth | Scoped dimensions, including GPT and stack aliases | channels, layers | 29, 29 |
| Vocabulary, position limit | vocab_size and position aliases | tokens, positions | 29, 26 |
| Query heads, KV heads | Direct or stack-specific keys | heads | 28, 9 |
| Head width | Explicit, MLA sum or exact width division | channels | 28 |
| Dense FFN width | intermediate_size, stack aliases, GPT-2 default or DistilBERT hidden_dim | channels | 24 |
| Activation, epsilon | Named activation and norm aliases | function, epsilon | 25, 23 |
| Rotary base, settings | Top-level or scoped RoPE dictionaries | base, settings | 9, 3 |
| Experts, top-k | Routing aliases | experts | 1, 1 |
| Schedule | Explicit layer_types or GPT-Neo attention_layers | ordered types | 2 |

The [conformance replay](../tests/evidence_conformance.py) checks each declared
value and changes exactly one observed field at a time. With Transformers 5.26.0
and 5.28.0.dev0 at commit `810061e9e7a4f93ba6278e33b05e996a84d1a4e8`,
each build yielded 323 matches, 170 unknowns and 323 detected mutations.
Distinct from the earlier availability counts, DistilBERT now exposes FFN
width 3072 and GELU. The Qwen4 export retains the boolean interleaving flag.
No checkpoint payload was used.

The verifier selects `audio_config` before `audio_encoder`, checking the
root and then the `thinker_config` and `vlm_config` wrappers for each key.
It reads encoder depth, attention heads, FFN width and source limit in
that scope. A conflicting head count also prevents deriving a head width.
For BART and Whisper, the generic layer and attention head counts are
encoder aliases. Omitted decoder counts remain unknown. BART shares
`max_position_embeddings` across stacks. Whisper declares separate
`max_source_positions` and `max_target_positions`.

The replay checks Qwen2.5-Omni audio separately from the 27 reports.
The pinned Thinker audio config declares 32 layers, 20 query heads,
1,280 hidden channels, 5,120 FFN channels and 1,500 source positions.
Dividing 1,280 by 20 gives 64 channels per head. On both builds the
full official parent on meta confirmed these dimensions across all 32
layers and 639,647,232 unique audio encoder parameters. The export also
reports 20 KV heads, but the config lacks an independent KV declaration.
Requiring that field fails strict verification. The audio check covers
the encoder only and leaves the Talker and speech generation unverified.

For dense LFM2, `intermediate_size` is the channel count of the constructed
feed-forward block. When `block_auto_adjust_ff_dim` is true, the graph
uses all representative w1, w3 and w2 projections and reports a derived
value. For independent verification take `block_ff_dim` or `intermediate_size`
as the input. If both are supplied they must agree. Truncate two thirds
of the input, multiply by `block_ffn_dim_multiplier`, truncate again and
round up to `block_multiple_of`. Missing adjustment controls leave the
comparison unknown. Explicitly disabling adjustment uses the input
directly. LFM2 MoE uses separate dense and expert widths.

For Nemotron-H, `activation` names the MLP or expert function
(`mlp_hidden_act`). The Mamba mixer has a separate `mamba_hidden_act`.
Normalization uses `layer_norm_epsilon`. A schedule containing no MoE
blocks leaves both router dimensions null. The comparator reports
`not_applicable` only with a declared dense schedule and known zero
router and routed parameter counts. Positive counts contradict it.
The framework's default bank dimensions alone cannot establish routing.

### Hybrid expert inventories

The [hybrid checks](../calibration/verification.md#t479-results) use
`compare_framework_fields` with the full official meta backbone.
They verify layer ownership, distinct parameters, projection shapes and
the four counts `dense_ffn`, `router`, `moe_routed` and `moe_shared`.
Missing counts or counts without framework evidence leave a matching
field unknown. Incorrect or conflicting counts prevent confirmation.

* Granite MoE Hybrid runs a shared MLP in every block. With routing
  disabled the bank width and router dimensions are inapplicable.
  The shared width and one shared branch still need positive evidence.
* Nemotron-H selects one mixer per layer. A dense MLP contributes two
  projections. An MoE layer uses an ungated expert bank, one shared
  MLP and a router. The configuration keys `moe_intermediate_size`
  and `moe_shared_expert_intermediate_size` supply the two widths only
  when a routed layer is selected. The shared count describes the
  physical MLP observed in the framework. The two optional latent
  projections count as dense FFN parameters because every token uses
  them. Only the routed bank receives a top-k discount.

The native exporter withholds Nemotron-H projection dimensions if
the gate, paired projections, optional biases, layer expansion or
parameter counts disagree. Re-trace older routed graphs to correct
the parameter breakdown. An omitted dimension remains unknown.

For Granite with RoPE disabled and for Nemotron-H, the full-layer
check can confirm a null `rope_theta` as inapplicable when attention
is present and the combined attention and state inventory agrees.
An old report containing a dormant base fails this comparison.
Re-trace the original configuration to clear the unused value.

Hybrid schedules are compared in original layer order. Bamba uses
`attn_layer_indices`, LFM2 uses `full_attn_idxs` and Qwen3-Next uses
`full_attention_interval`. Index lists are zero-based. An interval selects
every Nth layer starting at N. These expansions require declared depth.
An explicit `layer_types` takes precedence for LFM2 and Qwen3-Next.
Zamba and Nemotron-H also accept `layers_block_type`, including legacy
`mamba` and `attention` labels. When neither list is present, Nemotron-H
reads `hybrid_override_pattern`. Its `M`, `*`, `-` and `E` blocks select Mamba,
attention, a dense MLP and MoE respectively. Comparisons preserve the
original spelling and the indices of disagreeing blocks.

### Source binding and storage

Call `verify_sources(config_bytes, validated_doc, component, lock, header_bytes)`
from `llm_dag_tracer.verify`. The last two arguments are optional. The raw
configuration must reproduce a declared normalized digest. An independent lock
specifies `model_id`, a 40-character lowercase Git `revision` and the original
file's `raw_sha256`. Treat a matching lock without a graph revision as archived.
It does not upgrade the graph's own provenance.

The exporter preserves a portable branch or tag but reports
`weak_identity/mutable_revision` unless the revision is a 40-character
lowercase hexadecimal commit. An absent ID, revision or digest yields
`incomplete_origin`. A portable enrichment source that differs from the
model ID yields `conflicting_repository` and fails source binding even
without a lock. When tracing a standalone PEFT adapter, the base config's
revision cannot establish the revision of the adapter repository.

For locked text reports the verifier compares a declared causal or base
class with the local Transformers mapping and `resolved_class`. Nested
text declarations take precedence over the parent. A pooled embedding
uses the corresponding base model. An ambiguous or unsupported causal
declaration cannot satisfy strict replay. Use `--require-field resolved_class`
to require proof even when there is no such declaration.

For a locked standalone causal declaration the same command builds
the full registered model on meta with remote code disabled. Rows
from `framework:AutoModelForCausalLM` compare unique parameter objects,
input/output sharing, alias groups and buffer counts and bytes by
persistence. Strict replay requires these observations, including
alias names when parameters are shared. A missing local implementation
is reported as unsupported. Each trace must also supply a `folded` flag
consistent with the component's layer map. Folded layers all have a
representative. Full-depth layers omit it. Mixed layouts fail and a
missing map or missing flag cannot establish a strict match.
The `representative` row compares the whole original stack with the
local full model. Blocks with identical named module classes, window
and rotary settings and parameter layouts share the rank of their first
occurrence when folded. For full depth the original index is the owner.
The diagnostic lists the zero-based original indices in disagreement.
It also checks every attention or recurrent label against the official
block, including prefill-only reports. On label changes `wrong_types`
maps each affected index to the expected label. Missing module selectors
leave the comparison unsupported.

When the raw source lacks a supported setting, the locked verifier
can add a separate row such as `effective.activation`. The original
declaration row stays unknown. A `resolution` of `framework_default`
marks defaults checked against the loaded modules, including Phi KV
heads, OLMoE epsilon, Bamba rotary base and Falcon settings. A value of
`module` marks an implementation choice such as the LFM2 or RWKV
activation or OLMo normalization epsilon. These rows require a matching
Transformers version and a recorded observation in strict replay.
They cannot satisfy a demand for a missing raw declaration.

For [RecurrentGemma](../calibration/verification.md#t849-results),
locked replay checks supported defaults for embedding and stack
dimensions, activation, normalization and layer types. With active
attention, it also checks head counts, head width and rotary settings.
`effective.rope_scaling` describes the local modules. The offline
matrix additionally requires both runtime paths before confirming
the effective rotation. A window size supplies no maximum context.

For sparse RecurrentGemma configurations the locked verifier also
compares affected trace measurements with the full local model.
A missing vocabulary adds `effective.prefill_output` or
`effective.decode_output` for each recorded mode after checking
the embedding table and output head. Missing depth, hidden width
or active attention head count triggers `effective.cache_input`,
`effective.cache_output` and `effective.cache_storage` for decode.
The same port and storage formulas apply to the independent module
dimensions. These comparisons can expose a contradiction even
without archived graphs. They leave the original trace checks in
force, including strict failures for missing raw dimensions.

For a recurrent stack, a missing raw depth leaves aggregate fixed
bytes unresolved even when all reported layers have known widths.
The reader can still check individual tails, KV heads and per-layer
growth. With known depth and an explicit LRU width, missing hidden
width can leave KV growth unknown while fixed bytes remain testable.
RecurrentGemma uses floor division of hidden width by query head
count when no head width is supplied. An explicit `head_dim` can
override that value. The verifier checks it against the module's
projections, scaling and KV history. Grouped recurrent gates use
`lru_width / num_attention_heads` independently.

For each original recurrent layer the verifier checks both biased
input projections from hidden size to LRU width, the reverse output
projection, depthwise convolution and bias, recurrence vector and
both grouped gate pairs. Each parameter must have its own owner
in the reference model. An invalid or shared tensor blocks the
framework comparison, including cache dimensions that depend on
framework defaults. The raw declaration remains independently
testable. See the [projection controls](../calibration/verification.md#t866-results).

For sliding attention the original module must be causal and agree
with the configured window and hidden size. Query, key and value
projections follow `attention_bias`. The output projection always
has a hidden-size bias. The [sparse attention checks](../calibration/verification.md#t868-results)
verify these parameters even without archived graphs.
The [ownership checks](../calibration/verification.md#t870-results)
include the full model. The input and output embeddings may share
weights with each other. Neither can supply a query projection,
even if the matrix dimensions agree. Window size, layer index, head
counts, grouping and channel dimensions must be exact integers.

For RecurrentGemma's default partial rotary embedding, let
`d = int(head_dim * partial_rotary_factor)`. Frequencies use the
even indices below `d` divided by `d`. The physical prefix spans
`2 * ceil(d / 2)` channels and must fit the head. With head width 14
and factor 0.5 the exponent denominator is seven, the rotated prefix
has eight channels and the last six channels pass through.
The [table checks](../calibration/verification.md#t869-results)
require separate FP32 buffers for the active and original grids in
each layer. Meta tensors establish shape, dtype and object identity
only. For materialized buffers the verifier checks both sets of
frequencies against the configured base and denominator. A fresh
CPU rotary calculation in the graph check cannot establish the
contents of a meta buffer.

For Qwen2-Audio text, request `--require-field effective.hidden_size`
and `--require-field effective.num_hidden_layers` when the nested Qwen2
declaration omits both. The locked verifier reads width from the input
embedding and depth from the full language stack. The default strict
request still checks the two raw declarations.

An older UMT5 configuration can omit `model_type` while explicitly
declaring `is_encoder_decoder: true` and only
`UMT5ForConditionalGeneration`. The loader uses the built-in UMT5 class
for that case, excluding custom and versioned dispatch. Use the original
config file or snapshot as input. The locked verifier compares
`effective.model_type` while leaving `model_type` unknown. With the same
Transformers version, the verification result includes
`effective_config_sha256` recomputed from the official configuration.
This value can differ across versions. The original raw file digest and
normalized declaration digest retain their separate meanings. A report
exported from a preconstructed config alone cannot establish either.

A header match still describes only the
stored inventory. Without a lock this full causal check is skipped.

The same model provides a disjoint breakdown by module ownership.
Tied output weights belong to the embedding table. Internal Q/K norms
belong to normalization, while shared expert branches have their own
category. A transfer between two categories produces two field failures.
Overlapping or unassigned parameters leave the breakdown unsupported,
even when the reported sum equals the full parameter count.

For each packed expert bank, compare the router, top-k and projection
dimensions with the full model. Only unused routed slices are subtracted
from the unique count. Shared branches, routers and dense layers remain
active. Subtract the embedding category once for `active_excl_embedding`.
These are per-token parameter counts. They do not measure distinct experts
visited by a batch or the physical storage used by an inference backend.

To require a particular text head, add a `task` object to the source lock.
For example, the BGE-M3 dense embedding control uses
`{"name":"embedding","resolved_class":"XLMRobertaModel","pooling":"cls_token"}`.
Use `{"name":"masked_lm","resolved_class":"BertForMaskedLM"}` for masked
prediction or `{"name":"classifier","resolved_class":"RobertaForSequenceClassification"}`
for the MNLI classifier. Embedding pins require either `cls_token` or
`lasttoken`. Other tasks omit pooling. Choose the lock from an independent
task description and the pooling declaration at the same revision.

For sequence classifiers, the loader checks the original `num_labels`,
legacy `_num_labels`, `id2label` and `label2id` declarations before constructing
the selected local configuration. The verifier reconciles them independently
when a classifier or reranker is requested. Supplied counts must be positive
integers and agree. An explicit null count is invalid.
Indices cover zero through the number of labels minus one, using integers
or their canonical decimal strings. Two maps must be inverses. Only
`num_labels` and `id2label` directly specify the width. Auxiliary fields
alone leave it unknown even when the observed size agrees with a default.
A reranker additionally requires a single score. Shape checks establish
no ranking quality.

A locked task applies even when the CLI omits `--task`. A different request,
an incompatible class, a different pooling mode or a wrong output fails
verification. At batch size 1 and sequence length 8 the public controls
expect BERT logits of shape [1, 8, 30522], a BGE vector of shape [1, 1024]
and RoBERTa logits of shape [1, 3]. The BGE fixture uses a minimal local
pooling declaration. The lock checks the selected mode. It cannot attest
the bytes of a complete pipeline, normalization or retrieval quality.

Resolve task dimensions from the selected text component in the original
config. Look for `text_config`, `language_config`, then `llm_config`. For
each key, try the root, `thinker_config`, then `vlm_config`. A standalone
model uses the root. Once a child is selected, a missing width stays
unknown even when the parent declares a matching value. Use the child’s
hidden width for encoding and pooling, its vocabulary for masked prediction
and its label declaration for classification and reranking.

The `text_encoder` component supports the encoder task with the same input
contract. It uses `text_encoder` or `text_encoder_config` when present, or
the root for a shared configuration such as T5. For the `bart` and `t5`
families require `BartEncoder` and `T5EncoderModel` respectively. The mT5,
UMT5 and LongT5 variants require `MT5EncoderModel`, `UMT5EncoderModel`
and `LongT5EncoderModel` respectively. Even when two classes produce the
same width and parameter count, their attention paths can differ. A vision or
audio component cannot satisfy a text task by matching its output shape.

The BART and T5-family text encoders, Whisper encoder and their decoders
check the resolved class and ordered ports even without a task flag.
Use `--task encoder` with `text_encoder` or Whisper's `encoder`, and
`--task decoder` with `decoder`. A task lock can also pin the exact class.
The declared base or generation head determines whether the decoder
returns hidden states or logits. A changed Whisper class cannot disable
the parent inventory check. A component-only report can still leave
the parent inventory incomplete.

For text tasks a lock or explicit `--task` checks the text prefill wrapper.
It emits `input_ids` and `attention_mask` once each as int64 tensors of shape
`[batch_size, seq_len]`. Match both axes to the trace, including for a pooled
vector or sequence score. The single floating-point output must have the
requested role, batch size, token axis when present and expected width.
Missing inputs, missing dimensions and dynamic axes yield `unknown`.
Wrong roles, repeated inputs, wrong types and incompatible sizes yield
`mismatch`. Either status fails a requested task. Other text heads use the
class family unless the task lock pins a class. Without either request, architecture
verification does not require a text prefill trace.

For Hugging Face repositories, one request shares the framework's resolved
commit across file discovery, configuration, manifests and checkpoint
header reads for each repository. A pinned lookup uses the index and
individual shard headers since the aggregate endpoint follows the default
branch. For large sharded models use `--all-shards` to request every header.
Unresolved requests retain weak identity.

The default conformance test uses a seeded Qwen3 cache. To check seven
existing Hub snapshots separately, use the repository IDs and revisions
in `tests/test_upstream.py` and run the following with the native CLI built.

```bash
HF_HUB_OFFLINE=1 python tests/evidence_conformance.py \
  rust/target/debug/llm-dag-tracer out/captured --cached-snapshots
```

The command requires the reviewed config bytes at the cached default
refs. It fails on a missing snapshot, changed revision or digest.
It verifies the observed config identity only. The cache itself and
separately obtained weights remain unauthenticated.
An ordinary directory, a mapping and a preconstructed config cannot
establish capture through a path name or an inline `_commit_hash`.

The optional raw digest covers the file bytes or the UTF-8 input string
before applying a model ID override. A mapping or an effective config
has no original bytes. If the report supplies the raw digest, even a
whitespace-only change fails pairing. Mixed raw digests or partial raw
digest coverage across a graph set fail export. The normalized digest
still excludes the root location and revision. Versioned configuration
dispatch and custom remote code do not claim the raw root file as the
selected config.

For an optional single-component header, store its JSON bytes separately,
without the eight-byte length or payload. Add a `header` object to the lock
with the same `component`, JSON byte `sha256` and an independent `tensors` map
from stored name to `[shape, dtype]`. Optional `aliases` map a stored parameter
to its canonical stored name. List persistent buffer names in `buffers`.
Build the inventory from the unfolded meta model and known storage layout.
Do not generate expectations from the header under test.

The header inherits the lock's repository and revision. If its own
`model_id` or `revision` is present, it must agree. Verify each component
with its own header. The raw header hash binds the supplied bytes. The
separate `header_sha256` covers sorted tensor names, normalized dtypes,
shapes and byte sizes. Each fully parsed inventory digest recorded for
that component must agree across prefill, decode and the supplied header.
The digest is independent of shard boundaries. When a fully parsed trace
reports `num_shards` or `parsed_shards`, each count must also match the
supplied index or equal one for a single archived JSON header.
Partial observations cannot establish this equality. Omitting the header
keeps the independent checkpoint comparison absent.

For an indexed checkpoint, pass `--header /path/to/model.safetensors.index.json`
or a Python `Path` as the header argument. In the same `header` lock object
set `sha256` to the exact index digest and add `shards` keyed by indexed
basename. Each entry requires the lock's `revision` and the `sha256` of
the original JSON header bytes including padding, excluding the eight-byte
prefix. Keep the independent `tensors` map for the complete component.
The index binds each name to its shard. A missing file, extra or missing pin,
wrong digest or different revision prevents a comparison. A tensor in the
wrong shard also fails, including a duplicate name across shards.

Place each shard beside the index. Files containing only the original
eight-byte little-endian length and JSON header suffice. The reader stops
after the header even when a payload exists. A successful result reports
the parsed shard count. It cannot establish the presence or contents of
any tensor payload. Use `--strict --require-checkpoint inventory` to require
a comparable and complete inventory.

A pinned index may omit `metadata.total_size`. When present it must
be a nonnegative integer or a decimal digit string. The Python verifier
compares it with the sum of tensor payload spans, excluding headers.
Even a one-byte difference blocks an inventory match. The verifier
retains the conflicting `checkpoint.index_total_size` alongside the measured
`checkpoint.storage_bytes`. Tensor mismatches still take precedence.
If every tensor agrees with the lock and the conflicting total divided
by the number of stored elements is a positive integer, the diagnostic
`checkpoint.index_bytes_per_element` gives that quotient. Both sides
include stored copies, buffers and scales. The quotient describes the
index only. It cannot establish a dtype or clear the contradiction.
See the [mixed FP8 controls](../calibration/verification.md#t457-results).

The report separates physical storage, buffer bytes, quantization auxiliaries
and unique parameter elements. Missing tensors and extra names prevent a
complete inventory. A matched inventory verifies only the supplied metadata
and count. The payload is never read. Keep native per-trace weight coverage
separate. Do not compare an entire multi-tower header to one tower.

For a BF16 Qwen3 Next release with a single multi-token predictor (MTP),
include every `mtp.` tensor in the independent lock. Build the decoder
inventory by reversing the official model conversion. Use one full-attention
block, three hidden-width norms and a projection from 2H to H for MTP.
The verifier checks the full header first, then checks the predictor
against the raw dimensions. The Python result reports its `tensors`,
`elements` and `storage_bytes` under `checkpoint.mtp`. The full header
digest, matched tensor count and physical totals include MTP.
`checkpoint.unique_params` counts only the text model. The traces provide
no evidence of predictor execution or its active parameter count.

For the [DeepSeek V3, R1 and V3.2 FP8 layouts](../calibration/verification.md#t429-results),
include every stored tensor. List each routed block's
`mlp.gate.e_score_correction_bias` in `buffers`, including the predictor.
Leave `aliases` empty. The Python verifier checks each E4M3 projection
and its FP32 inverse scales with both matrix axes rounded up to 128-wide
blocks. Fully parsed traces must agree on any reported auxiliary counts,
elements and bytes. V3.2 has additional indexer projections and stores
normalization tensors in FP32.

The appended block at `model.layers.<num_hidden_layers>` has its own
physical subtotal under `checkpoint.mtp`. Its `elements` count includes
stored copies of the embedding and head, excluding scale and buffer
elements. The block's `storage_bytes` include its `quant_aux_bytes` and
`buffer_bytes`. All three are subsets of the corresponding archive totals.
Only the main decoder contributes to `unique_params`. The published
indexes disagree with the actual tensor spans, so an accurate decoder
count still yields `conflict`.

For a dtype mismatch, the Python verifier groups affected stored tensors
by normalized `expected` and `stored` types in `checkpoint.dtype_mismatches`.
Each group reports `tensor_count` and `storage_bytes` from the header
offsets. Only names present in both inventories contribute. A shape
error on the same tensor remains visible in `issues`. The expected dtype
comes from the independent inventory. The report also gives the raw
root and selected component `declared_dtypes` by config path and the
observed `trace_dtypes` by mode. An empty declaration map means neither
scope supplied a dtype key. These details belong to the verification
result and leave GraphIR and Model Evidence unchanged.

### Paired causal graph replay

For one captured standalone causal text component, retain both original
GraphIR files. At capture time, put their SHA-256 digests in the independent
source lock under `graph_sha256.prefill` and `graph_sha256.decode`, alongside
`model_id`, `revision` and `raw_sha256`. Hash the exact bytes before storage.
Keep the lock separate from the inputs being checked. This optional replay
does not change either public schema.

```sh
python -m llm_dag_tracer.verify evidence.json config.json --component text \
  --tracer "$binary" --strict --lock source.lock.json \
  --prefill-graph graph_ir_prefill.json --decode-graph graph_ir_decode.json
```

Batch entries take `prefill_graph` and `decode_graph` paths relative to
the manifest. The CLI validates each graph through the native exporter
on stdin. Python callers pass the same validated bytes to
`verify_sources(..., graphs={"prefill": prompt_bytes, "decode": step_bytes})`.
Providing either pins or graphs requires both complete pairs. Pairing
checks the captured revision, configuration, task class, ordered layer map,
execution settings and recorded framework versions. Invalid pairings
are input errors. The result includes the checked `graph_sha256` pair.
Rows such as `graph_prefill_outputs` check the exact ordered names,
shapes and dtypes of every port, including cache inputs and outputs.
The model dtype and output dtype are separate observations. A promoted
head is valid when the output node and graph boundary agree. These
rows describe the exported path. They do not establish kernel precision.
The `graph_prefill_coverage` and `graph_decode_coverage` rows replay
the v1 static layout and matrix rules against the actual nodes. A
matching `partial` classification confirms the limitation. It cannot
establish a complete FLOP measurement.
The same replay reconstructs `traced_flops`, `full_flops`,
`traced_activation_bytes` and `full_activation_bytes` from explicit
operators. Layer multiplicity comes from original layer membership.
Each measured output contributes its static tensor size, including
views. This measures output volume, not peak allocated memory.
The MAC convention is two FLOPs per product and accumulation. Supported
products include linear, batched and broadcast matrices, Conv1d, SDPA
and simple two-input einsums with one shared reduction axis. Scalar work
is tracked separately. Missing observations or unsupported positive
counters leave their subtotals unknown. Partial graphs keep their
coverage classification even when every measured counter agrees.
With no pins and no graph files, only the usual source checks run.

### Paired OCR and SVG release graphs

The same graph arguments and lock format support `--component model`
for the [two reviewed local parents](../calibration/verification.md#t721-results).
Both captures must be full-depth, non-draft ATen graphs. The original
configuration selects the primary task through its AutoModel mapping
and, for SVG, AutoModelForCausalLM. Strict verification requires
evidence for the model type, the ordered architecture list including
each entry, and the executed local class `ParentReplay`.

With both graph pins, the verifier checks the uncropped release prompt
and one-token handoff, the visual and decoder paths, the unfolded
layer indices, unique parameters and untied embedding and head. It
also replays the port and compute checks above, including ordinary
ATen Conv2d products with explicit stride and padding or their defaults.
The checked prompt lengths are 1,060 for SVG and 278 for OCR. A tiled
or synthetic control can satisfy the separate report-only checks.
Those checks require a source lock without `graph_sha256` and cannot
establish which internal operations ran. Neither mode establishes
the original task implementation or the values of generated tokens.

### Strict and exploratory replay

Run in the Python environment with the native CLI built with the cli feature.
Use the same binary path as the conformance replay. The subprocess receives the
exact report bytes on stdin and validates them before the Python comparison.

```sh
binary="$(cargo metadata --manifest-path rust/Cargo.toml --no-deps --format-version 1 | python -c 'import sys,json;print(json.load(sys.stdin)["target_directory"])')/debug/llm-dag-tracer"
python -m llm_dag_tracer.verify examples/qwen3-8b.evidence.json tests/fixtures/upstream/qwen3-8b.json \
  --tracer "$binary" --component text
python -m llm_dag_tracer.verify examples/qwen3-8b.evidence.json tests/fixtures/upstream/qwen3-8b.json \
  --tracer "$binary" --component text --strict --require-mode decode --require-field vocab_size
```

Both runs return JSON. Exit 0 means the specified comparisons passed, 1 means
a disagreement, conflict or failed requirement, and 2 indicates bad input,
unpaired sources or usage. The strict default requires width and depth.
Repeat `--require-field` to supply a different required set. Repeat
`--require-mode` to require both modes. An available mode alone says nothing about
its cache. Use `--require-identity pinned` with `--lock` for a source lock or
`captured` for an observed immutable revision. Use `--require-checkpoint complete`
for complete native coverage on every selected trace or `inventory` for the
separately pinned `--header` check. The example has no checkpoint or revision.
It must fail either checkpoint requirement.

Strict replay requires `cache_len` to be zero for prefill, including
one-token prompts. Past and present state ports are forbidden in prefill.
For decode, `decode_history` checks that a nonnegative
integer length was recorded. The mask and cache ports independently
constrain this length when they grow with history. Fixed recurrent state
alone cannot prove the number of preceding tokens.

For causal text prefill, strict replay checks `prefill_input`,
`prefill_mask` and `prefill_output`. The wrapper takes int64 `input_ids`
and `attention_mask` in that order, both [batch, seq_len]. Its only
output is floating `logits` [batch, seq_len, vocab_size]. The vocabulary
comes from the selected text config. This includes GPT2LMHeadModel and
causal heads inside composite models. Sentence pooling on a base model
uses the embedding task contract. A wrapper input does not prove the
underlying model used its values.

For causal text decode, strict replay checks `decode_input` and
`decode_output`. The first tensors must be unique int64 `input_ids`
of shape [batch, 1] and floating `logits` of shape [batch, 1, vocab_size].
Before any cache inputs, `decode_mask` and `decode_position` require
int64 `attention_mask` [batch, cache_len + 1] and int64 `position_ids`
[batch, 1], in that order. The RWKV wrapper takes the token and recurrent
states directly, without those two tensors. The mask spans the logical
history even when a cache holds fewer physical positions.
The vocabulary comes from the source configuration. A symbolic dimension
leaves that comparison unknown. The public cohort also compares the
exact output dtype with a native cached step. Re-export older Mamba and
Falcon Mamba graphs with multiple output positions per decode token.
Trimming the logits cannot undo a broadcast inside the recurrence.

For standard text decode in the separate-QKV families, Phi-3, Falcon
and GPT-2, strict replay also requires `cache_input` and `cache_output`.
For each traced owner, the wrapper takes ordered `past_key_i` and
`past_value_i` and returns `present_key_i` and `present_value_i`.
Both have the trace dtype and shape [batch, KV heads, physical length,
head width]. The verifier uses the selected source dimensions, including
Falcon's single-head multi-query mode. A missing tensor or dynamic axis
leaves the comparison unknown. A duplicate, wrong role, wrong dtype or
contradictory static axis fails even exploratory replay.

For causal ports and cache measurements, a covering source applies to
present descendants unless a more specific entry overrides it. Check
names, dtypes, shapes and individual axes at their original argument
indices, including the non-cache arguments. The same rule applies to
individual growth rates at original layer indices. An explicit evidence
gap prevents a match. A separate contradictory value still fails.

Trace comparisons also depend on the source of the request values.
Token ports use mode, batch and sequence length. A decode mask and
growing state depend on history length. State ports require dtype
and folding evidence, while per-sequence cache storage uses the
trace dtype independently of batch and folding. On the wire,
unknown measurements must be null where the schema allows null.
Rust validation rejects a non-null value marked unknown. Direct
Python comparisons also withhold credit on such evidence overrides.

Window selection follows the installed Transformers configuration for
the selected family and layer. For a dynamic sliding window W greater
than one, past and present physical lengths are min(H, W − 1) and
min(H + 1, W − 1). Full attention in the same model retains H and
H + 1. Changing a layer label and its tensors together cannot override
the source schedule.

The separate `cache_storage` comparison checks `standard_kv`, zero
fixed bytes, the ordered per-layer rates and both totals. Each original
layer adds 2 × KV heads × head width elements per token per sequence.
Multiply the sum by bytes per trace element, without multiplying by batch
size or clipping to a sliding window. This rate describes unbounded
growth before saturation. It cannot predict total device memory.

When a source dimension is absent, verification can still check the
individual rates for the listed layers. In the comparison result,
`[0, 0, null, 0]` means that only layer 2 has unresolved growth.
A positive rate at layer 0 contradicts the recurrent schedule.
A missing depth or unknown rate leaves the full growth totals
unverified. The layer table alone cannot establish original depth.

The same three cache comparisons cover the following specialized
layouts. The layer schedule selects which planes exist. A declared
schedule is checked by `layer_types` separately. Missing required
dimensions or an unresolved hybrid schedule cannot pass strict replay.

| Family | Per-token growth and fixed state |
| --- | --- |
| DeepSeek V2 and V3 | One compressed latent and one rotary key per layer, with widths `kv_lora_rank` and `qk_rope_head_dim`. |
| Mamba and Falcon Mamba | Convolution at trace dtype and FP32 selective state. |
| LFM2 and LFM2 MoE | Short convolution on conv layers, KV on attention layers. |
| Qwen3-Next | Projected convolution and an FP32 matrix per value head on linear layers, KV on full attention layers. |
| Qwen4 MoE text | Linear states as above, extra convolution and int64 context on PLE layers, KV plus grouped index keys and an unpooled tail on indexed layers. |
| Bamba, Granite MoE Hybrid and Nemotron-H | Grouped convolution and FP32 scan state on recurrent layers. Standalone MLP and MoE layers have no cache. |
| Zamba | Recurrent state on every layer and additional KV on hybrid positions. |
| RWKV | Two shift vectors at trace dtype and three FP32 accumulator vectors on each original layer. |

Fixed storage uses each plane's own element size. Only the growing
planes contribute to per-token counts. These checks do not establish
state values or kernel equivalence.

For [Qwen4 grouped decode](../calibration/verification.md#t458-results),
let G be the compression ratio and D the index head width. Each indexed
layer reserves ceil(H/G) groups at history H and ceil((H+1)/G) after
one token. Its per-token rate includes D/G elements, amortized over
a group. Fractional rates are unsupported. Use the tensor shapes for
the actual allocation at a particular step. Each fixed tail stores
G rows of a raw key and two rotary vectors. PLE uses one-based layer
IDs. Its additional convolution keeps (kernel − 1) × n-gram size
positions per stream and its token context keeps n-gram size − 1 IDs.

For DeepSeek-V3.2 text reports that include decode, strict replay also
requires `indexed_cache` to match. The check uses the original config,
trace dtype, batch and sequence lengths, layer representatives and all
three state pairs. Missing evidence stays unknown during exploratory
replay. Incorrect cache growth or tensor layout fails both modes. An
older report can pass structural validation and still fail this check.
See [migrating older graphs](#migrating-older-graphs).

When both `--require-identity captured` and `--require-checkpoint complete`
are selected, every trace must also supply the same full native header
digest. The comparison reports it as `native_header_sha256`. Different
fully parsed inventories for one component fail even without a lock.
Re-enriching a graph with a captured revision requires the same repository
and revision. Check a separate local archive through `--lock` and `--header`.

Coverage counts distinct models, applicable component fields and source
availability separately. Repeated rows cannot increase coverage. Supply all
expected model IDs to the Python `coverage` function to retain missing models
in the denominator. For anonymous configs use the normalized digest.

A component's optional `parameters.buffers.router_bias_elements` counts observed
`model.layers.<index>.mlp.gate.e_score_correction_bias` buffers with one element
per expert. For Nemotron-H the path uses `mixer.gate` and requires a
buffer on every routed representative. The exporter expands representative
layers and bounds the count by
persistent elements. Missing evidence leaves this field absent. Other buffers
cannot be substituted for the identified routing corrections.

### Component and decode scope

For Qwen2.5-VL, the independent meta parent check includes the visual merger
inside vision. The LM head remains outside both component counts. A missing
component gives an unknown comparison. Matching counts alone cannot verify
the visual injection path.

For both Qwen2.5-VL and the Qwen2.5-Omni Thinker, `breakdown_status`
records the nine parameter roles separately for each reported tower.
The verifier partitions the official full modules by parameter identity.
The visual merger contributes to normalization and dense FFN. Under v1
the audio tower's final projection, delimiters and convolutions belong
to `other`. An unsupported partition or missing evidence for a reported
tower fails locked strict verification with `breakdown:<tower>`. Moving
counts between roles fails even at a constant total. A text-only report
can verify the text tower while `missing_components` lists unobserved
towers and the parent status stays unknown. The Thinker count excludes
Talker and Token2Wav. It includes its LM head, which the text tower
does not execute.

The independent inventory reports the parent's `token_embedding` count and
checks the language component's `role_status` separately from its total.
Whisper decoder embedding counts include learned positions. Its output head
adds only untied parameters, and a missing observed tie leaves the role
check unknown. Qwen2.5-VL text has no traced output projection. Attributing
the parent head or its tying status to this tower fails verification, even
when the total stays constant.

The strict Whisper conditional decoder checks `speech_input` and
`speech_output` against the ordered tensors. Integer `decoder_input_ids`
and floating `logits` share the batch and target length. Logits span
the declared vocabulary. The separate `encoder_hidden_states` tensor
spans `max_source_positions` by `d_model` per sequence in both modes.
The target length is the reported prompt length for prefill and exactly
one for cached decode.

For cached decode, the wrapper reuses cross-attention keys and values and appends one position
to each self-attention cache. Per-sequence fixed bytes include the cross K/V
tensors only once per decoder layer, independent of decode length. For the
32-layer Whisper Large v3 example at 1,500 encoder positions and FP16, that
is 245,760,000 fixed bytes and 81,920 new self-attention elements per token.
Strict verification checks `whisper_cache` over all decoder layers, even
when the graph uses one representative. The two speech tensor comparisons
also check the ordered self and cross K/V inputs and the growing self K/V
outputs against the batch, decoder heads, per-head width and dtype.
The returned ports exclude the unchanged cross K/V. Cache contents and
the numerical values of the logits remain unverified.

#### Multimodal component controls

For a Whisper large-v3 encoder or Qwen2-Audio-7B-Instruct audio tower,
use the corresponding original `config.json` and a fresh speech report.
For example, from the distribution check above, with `WHISPER_CONFIG`
pointing at the pinned upstream bytes, run

```sh
"$py" -I -m llm_dag_tracer.verify "$REPORTS/speech/whisper-large-v3.json" \
  "$WHISPER_CONFIG" --component encoder --strict --tracer "$bin" \
  --require-field num_mel_bins --require-field input_frames
```

Use `speech/qwen2-audio-7b.json`, its own config and `--component audio`
for Qwen2-Audio. Both fixed-length inputs have 128 Mel bins and 3,000
frames. Changing the last dimension to 2,999 fails `field:input_frames`
with exit 1. Missing dimensions also fail the strict requirements. A
report with full FLOPs below traced FLOPs fails native validation before
comparison and the Python verifier exits 2. Packed audio and raw
waveforms use different input conventions.

For both fixed Mel encoders, strict checks require `speech_input` and
`speech_output` even when requesting individual fields. The wrapper
receives floating `input_features` shaped [batch, Mel bins, frames]
and returns `last_hidden_state` in the trace dtype. Its shape is
[batch, source positions, d_model] for Whisper. Qwen2-Audio pools
pairs, rounding down, so 1,500 positions produce 750 states. The
trace's text sequence length does not determine the audio span.
Unknown dimensions prevent strict agreement.

For Qwen2-Audio the audio tower returns a hidden state **before** the
parent projection. Strict audio verification checks the observed last
dimension against the input width of that projection. For the pinned
7B release the map takes 1,280 channels to 4,096, with 5,246,976
parent-only parameters including bias. A missing or dynamic width
cannot satisfy `projection_width`. A tower trace alone does not establish
that the parent executed this projection. Qwen2.5-Omni includes its
projection inside the tower, so its observed width is checked on the
output side. Missing counts keep the corresponding inventory, role or
buffer check unknown, even when the expected count is zero.

The following observations use batch 1, eight text positions and a second
run with 16 past positions and one new token. Text entries give the output
role and final dimension for both modes. Vision and audio entries are
prefill shapes. Requesting decode on a static tower raises an error.

| Configuration (raw SHA-256 prefix) | Text | Vision | Audio |
| --- | --- | --- | --- |
| Gemma 3 27B `cabd884f5` | logits 262208 | [1, 4096, 1152] | absent |
| Llama 4 Scout `4e355708c` | logits 202048 | [1, 144, 4096] | absent |
| Qwen3.5-2B `ed1c17232` | logits 248320 | [64, 2048] | absent |
| Qwen3.5-35B-A3B `5e4d7f74f` | logits 248320 | [64, 2048] | absent |
| Qwen4-35B-A3B `14f1a7430` | logits 248320 | [64, 2048] | absent |
| Qwen2.5-Omni 7B `f85f5a078` | last_hidden_state 3584 | [64, 3584] | [100, 3584] |

Both Transformers builds agreed with full-depth meta forwards on these
19 traces, including per-layer decode state shapes. The Qwen vision inputs
use 256 patches and the Omni audio input uses 400 frames. For both
Qwen3.5 parents the original vision type is preserved in `declared`
alongside the effective type from the official configuration class.
The public tests use shape reproductions for Gemma and Llama.

The [Gemma 3 joint check](../calibration/verification.md#t522-results)
uses the same dimension control and the original parent. It follows
the image projector through the first text block and counts visible
mask entries for one head of each attention type. It checks the local
window, global history and the returned KV tensors on continuation.
The component inventory still excludes the projector. The two probes
give different kinds of evidence about the same parent module.

The [Scout control](../calibration/verification.md#t523-results)
traces the two single-tile images to disjoint half-open token spans.
It checks the routing inputs and outputs on the same parent call.
`selected_routes` counts top-k slots over all layers.
`expert_rows_per_product` counts rows in each of the two batched
matrix products over the same layers. Both lists give the prompt
followed by one cached token. These counts describe this Transformers
implementation. They do not identify a winning expert or predict
the work of a sparse dispatch kernel.

The [Qwen3-Omni speech check](../calibration/verification.md#t524-results)
records a native Talker position error separately from the forced
continuation. The latter checks the hidden layer, code groups, cached
updates and waveform shape with explicit positions. Neither result
changes the strict status of a v1 export.

The [Qwen3-Omni media batch](../calibration/verification.md#t525-results)
reports half-open spans as row, start and end in the padded prompts.
Video positions and the first continuation are logical floating-point
coordinates. Integer truncation changes the rotary inputs. The probe
checks DeepStack placement and the next block's residual for each of
the three levels separately from the main image and video projections.

The separate [Qwen3.5 joint check](../calibration/verification.md#t520-results)
uses 24 patches, six image placeholders and three text positions. It
follows the merger through insertion into the first decoder layer and
requires the full hybrid stack to reuse the same cache. The direct
continuation supplies the checked next position explicitly. The probe
does not cover the processor, video, sampling or auxiliary prediction
heads. These observations are separate from v1 tower exports.

Two upstream warnings remain visible.

- Scout specifies equal RoPE frequency factors of 1.0. No point on the
  observed 64-frequency grid lands on the interpolation boundary. All
  returned frequencies are finite. This check covers that grid only.
- Omni's Talker has 8448 codec entries. The seven text and modality
  markers exceed that range but lie within the Thinker's 152064 text
  entries. The upstream generation path embeds text EOS and padding via
  the Thinker. The Talker codec IDs are in range. The text trace stops
  before the language head. Speech generation and Token2Wav remain unchecked.

### Operator path checks

Use validated operator GraphIR from the exact input being compared. A summary
or a count of operators cannot distinguish rewired inputs.

```python
from llm_dag_tracer import extract_graph
from llm_dag_tracer.semantics import check_paths

graph = extract_graph("tests/fixtures/upstream/qwen3-8b.json", seq_len=8, enrich=False)
paths = check_paths(graph)
assert paths["qkv_rope"] == paths["pre_norm_residual"] == "match"
assert paths["rms_norm"] == paths["swiglu"] == "match"
```

The Python result is separate from the v1 document. Each entry is
`match`, `mismatch` or `unsupported`. Require a positive match for each
requested path. Dense Qwen2, Qwen3, Llama and Mistral controls follow
the three SDPA inputs and the layout path to each output projection.
Both Q and K must apply `x * cos + cat(-right, left) * sin` using the
same projected head and complementary half-width slices. For default,
Llama 3, dynamic NTK, YaRN and standard LongRoPE, both factors must
use the duplicated position and inverse-frequency product and the
expected multiplier. [The attention check](../calibration/verification.md#t518-results)
compares the initial and selected official CPU grids with independent
frequencies. YaRN uses a fixed ramp. LongRoPE selects its extended
table only above the original length. The Qwen3 dynamic probe assumes
a fresh contiguous request. Decode positions and lifted constant
values remain unobservable in a meta graph. These checks do not
qualify separate Phi MoE and MLA implementations.

Residual checks follow the token table through both joins into the
next traced block or final normalization.
Each join requires exactly two live terms and a unit addition coefficient.
The separate `rms_norm` check follows the FP32 square, last-axis mean,
epsilon, inverse root, multiplication and return to input precision
for each layer norm, the final norm and Qwen3 Q/K norms on the logits path.
It compares the arithmetic with GraphIR's epsilon. The three FFN
projections must be linear and the declared SiLU must act on the gate
before multiplication. These checks cover the observed
representative blocks. They cannot prove numerical equality of full
outputs or execution of every folded layer. Fused operators can hide these paths.

For 38 dense releases the public batch runs
`verify.dense_decoder_paths(model, [prefill, decode])` after layer and
attention verification. The [22 Llama, Qwen2, Qwen3 and Mistral releases](../calibration/verification.md#t516-results)
require all three dense checks described above. For the
[ten additional releases](../calibration/verification.md#t517-results),
the same function follows the residual stream from logits to embeddings
using the original configuration. Granite scales the embedding, both
branches and logits. OLMo uses parameter-free LayerNorm. OLMo 2 and 3
normalize branch outputs and apply RMSNorm to flat Q/K projections.
Phi feeds attention and the MLP in parallel from one normalized input.
StarCoder2 uses a second LayerNorm after the attention residual.
Both GELU families require inference dropout and ordered LayerNorm
weight and bias inputs. The Phi check covers the pinned architecture
with Q/K LayerNorm disabled. The [remaining six releases](../calibration/verification.md#t548-results)
cover SmolLM3, Falcon, Nemotron and Phi3.

The batch compares epsilon with the full module inventory and tests
each activation on a small fixed CPU input. Its local summary counts
normalization sites and gated or GELU layers separately from the
number of traced operator instances. The v1 document is unchanged.

For the other 31 releases, run `verify.normalization_paths(model, graph)`
after layer and attention verification. For non-hybrid routed stacks
it checks the skip and projected attention output at the input to
the next norm. On mixed DeepSeek and Dots stacks it also compares
the dense representatives with the full model and follows the
activated gate and unactivated up projection into the residual.

In both modes, `verify.output_projection(model, graph)` checks that
the live token lookup reads the unique declared `input_ids` and
that the final normalization reaches the logits head. Its Boolean
result records whether the weights are shared. An invalid path
raises `ValueError`. The [offline controls](../calibration/verification.md#t588-results)
show why these checks require the original graph and full meta model
even when the native evidence report is unchanged.

The path walker follows an activation only when exactly one edge binds
the consumer port to the reported producer port. Both endpoints and
the edge must agree on shape and dtype. A weight lookup also requires
the corresponding inventory role, shape and dtype. A graph with omitted
edges cannot establish the affected path from input names alone.
This checks consistency along observed dependencies. The separate
[native xLSTM control](../calibration/verification.md#t472-results)
also infers each intermediate shape and dtype from its local equations.

Pass the original effective config as `router_config` to require routing
policy checks. Mixtral casts logits to FP32 before softmax and always
renormalizes the selected values. OLMoE, Qwen2 MoE, Qwen3 MoE and Qwen3-Next use
FP32 softmax, apply the configured normalization and cast the selected
weights back to the logit dtype. The check follows these values through
the broadcast and the weighted sum over experts. It checks that both
packed matrix products use the selected indices and that the repeated
inputs come from the router's tokens. Real batch visits
remain unknown without a record of selected IDs.

Granite MoE and routed Granite MoE Hybrid select the largest FP32
logits first and then normalize only those values. In the hybrid,
the fused shared MLP consumes the same unflattened hidden states.
Its output joins the routed branch before the residual multiplier.
Granite Micro has no routed bank and remains outside this comparison.

LFM2 MoE uses sigmoid scores. With expert bias enabled, the bias
changes which experts are selected. The weights still come from the
uncorrected scores. Without the bias, the gate uses the top-k values
directly. Dots1 uses FP32 grouped selection with a correction buffer
and a separate shared SwiGLU branch. The optional normalization adds
1e-6 to the selected sum on LFM2 and 1e-20 on Dots1. Both checks
follow the scaled weights to the expert sum and require a live
residual addition with unit coefficient.

The public causal replay requires `expert_routing` whenever the
independently checked parameter inventory contains a routed bank.
For those releases a positive shared count also requires
`shared_expert_aggregation`. Each layer's gate width, top-k and both
packed expert axes must agree with the graph. Per-token activity
includes the fixed parameters once and k expert slices per routed
layer. The batch count uses the union of actual IDs at each layer
and stays unknown if the selections are unavailable.

| Path | Evidence required in the trace |
| --- | --- |
| `qkv_rope` | Check separate projections or the exact Phi-3 intervals and Falcon grouped selectors. Follow Q/K rotary branches and the unrotated value to their SDPA ports and the context to its output projection. |
| `expert_routing` | Top-k output ports, indexed expert banks and weighted reduction for each sparse representative. DeepSeek V3 and V3.2 use the FP32 correction buffer for group and expert selection, then gather uncorrected scores with the final indices. V3.2 uses the sparse layer label and checks attention index selection separately. |
| `shared_expert_aggregation` | The routed sum joins the shared SwiGLU output and reaches the residual. Qwen2 MoE and Qwen3-Next share the router's tokens with the sigmoid gate and shared projections and require a live unit residual. DeepSeek V2, V3 and V3.2 use the shared output directly. |
| `mla_latent_rope` | DeepSeek compressed KV splits into normalized latent and rotary branches. Check which outputs reach attention and, in decode, the cache. |
| `selective_state` | For Mamba and Falcon-Mamba prefill, check zero initialization, masked causal convolution, step, B and C projections, every ordered state update and read, D skip and gate. Decode checks history, convolution tail, update, readout, gate and cache writes. Opaque scans remain unsupported. A logits-only prefill cannot prove a returned cache. |
| `grouped_state` | For Bamba, Granite MoE Hybrid and Nemotron H decode, check grouped B/C expansion, decay, update, readout, gate and both cache writes. Use `verify.recurrent_geometry(model, graph)` with the original full model to check the schedule, widths and owner indices as well. |
| `delta_state` | Qwen3 Next decode splits Q/K/V/Z and beta/decay, repeats Q/K by value head, applies the gated correction and reads the updated matrix along the key axis. Check the selected output buffer write and Z gate as well as the returned state. |
| `short_conv` | LFM2 and LFM2 MoE decode must append B × x to this block's history, save the tail, and gate the last depthwise convolution position with C before output projection. Full-attention blocks are excluded. |
| `rwkv_state` | Follow the separate feed-forward and attention shifts, the current weighted output and the next numerator, denominator and maximum. Check the layer index in each stacked plane, selected write and return. |
| `zamba_state` | Each head must update a different slice of this layer's FP32 cache. Check head order, convolution and gate, B/C ports, selective readout and the shared attention contribution on hybrid calls. |

Run [`check_cache_step`](../tests/generative_cohort.py) on the original
full-depth meta model and the matching decode graph to combine the checks
with native input and output layouts. In-place updates can leave an
output edge pointing to a history or buffer node. The explicit reference
graphs require the corresponding writes. Storage isolation is tested
separately on small CPU models.

For Mamba and Falcon-Mamba, `verify.recurrent_geometry(model, graph)`
checks the live mixer output, skip and configured residual precision
in both modes against the original full causal meta model. A
decode representative consumes and returns one convolution history
in the traced dtype and one FP32 recurrent state. The strict cohort
checks the explicit eight-token prefill independently from the
13-token history used for the single decode step. The [continuation
test](../calibration/verification.md#t475-results) compares actual
states on small randomly initialized CPU models.

The [recurrent arithmetic checks](../calibration/verification.md#p344p351-recurrent-arithmetic-and-state-verification)
require the expected addition or subtraction and a unit coefficient
on the second operand. The traced reference implementations can
omit this coefficient or record `1` or `1.0`. The offline cohort uses
`verify.recurrent_geometry` to check grouped prefill chunk decay
and readout, the Qwen3-Next triangular solve and correction across
chunks, and each Zamba prefill head. These prefill checks do not
establish a returned cache. The corresponding decode-only path
keys remain unsupported on prefill.

For RWKV the same function checks both residuals, the initial
normalization and periodic inference scaling. Prefill links each
readout to the preceding numerator, denominator and peak, starting
from the FP32 zero accumulators and a peak of −10³⁸. It returns
`None` because it has no returned state. Decode separately requires
`rwkv_state`. The output uses `time_first` and the next state uses
`-exp(time_decay)`. Both must read the same incoming state.
The [RWKV-4 batch probe](../calibration/verification.md#t594-rwkv-batch-probe)
passed strict replay at batch size one. At batch sizes two and three
the framework broadcast a single step across extra positions and
strict replay rejected `decode_output`. Comparing the wrapper only to
the same framework step would miss this shape error.

| Path | Evidence required in the trace |
| --- | --- |
| `cross_attention` | Whisper decoder queries use encoder states for keys and values. Cached K/V alone cannot prove their source. |
| `diffusion_conditioning` | FLUX joint attention and Wan, PixArt and Stable Audio cross-attention require separate latent and encoder streams. Each observed block must connect Q/K/V to the correct SDPA ports and reach the sample. Wan and PixArt also check the input width at the first text projection. For AudioLDM's class-conditioned UNet, check the class input, time and class concatenation order, residual projections and sample output. |
| `action_prediction` | For a LeRobot X-VLA policy, require noisy action dimensions, domain-selected projection and bias, visual and language features, proprioception and timestep to reach the predicted action. |
| `visual_injection` | A connected scatter with explicit text, mask and image inputs. For a joint Qwen2.5-VL or Omni Thinker trace pass the configured `image_token_id` to check the image mask, merger and downstream text projection. |
| `audio_injection` | On the joint Omni Thinker graph pass `audio_token_id` to check the input features, convolutions, first attention projections, final norm, projection and audio mask. With both inputs, the audio scatter must feed the image scatter on its text port before the first text query. |

For DeepSeek-V3.2, `mla_latent_rope` covers the main MLA path. The
[full-model comparison](../tests/generative_cohort.py) also calls
`verify.attention_geometry(model, graph)` to check the indexer projection
weights, scoring operands and selected positions reaching the SDPA mask.
Both tested implementations compute FP32 dot products, scale them by
the inverse square root of the index head width and apply ReLU. The
verifier checks this order and the projected head weights scaled by
the inverse square root of the head count before reduction.
For the two tested DeepSeek-V3.2 implementations it checks that key
compaction and ranking share the same cumulative mask. Decode must append
the new compacted keys after each row's valid history and use that updated
cache for both scoring and the corresponding layer output. It follows causal rank
limits, both top-k ports, invalid selections and right-sided lookup into
physical KV columns. It checks the validity flags on the integer mask or
the extra column discarded from the Boolean mask. This is a structural
check. The actual ranking depends on the weights and inputs.
It requires a full official model on the meta device and the corresponding
operator graph for each mode.

For each supported causal stack, `attention_geometry` requires an explicit,
finite positive SDPA scale matching every original attention module
represented by that call. It also [checks the modules independently](../calibration/verification.md#t977-results)
against the effective configuration. For head width d the usual
scale is d raised to −0.5. Falcon computes `1 / sqrt(d)` in that
order, Zamba uses `(d / 2) ** -0.5`, and Granite variants require
a finite positive `attention_multiplier`. DeepSeek MLA uses the
full Q/K width and the squared all-dimension gain. The checked
inference calls have zero dropout, expanded KV heads and an explicit
mask. The kernel causal and GQA flags must be off. For standard meta
exports the checker follows the padding lookup and absolute causal
bounds, including the lower bound for sliding attention. DeepSeek-V3.2
uses the indexed mask check described above.

The [rotary reference check](../calibration/verification.md#t979-results)
compares the graph settings, the rotary module's own configuration
and the live gain against the decoder settings and derived gain.
Numeric RoPE factors can use equivalent integer and floating-point
representations. A boolean cannot stand in for a numeric factor.

For supported split-half rotary policies, the [live path check](../calibration/verification.md#t984-results)
follows the cosine and sine inputs through the repeated FP32 angle
product to the frequency buffer and the requested positions. The
buffer and its consumer must both be FP32 even when projections use
lower precision. Bamba builds its prefill range directly. OLMo 3
uses named tables for full and sliding attention. Use the full
model comparison to check which table each layer selects.

For standard KV decode, `attention_geometry` follows both attention inputs
back through head repetition. Each returned tensor must come from the
same concatenation of that layer's history and current token. A full
layer returns the entire update. A sliding layer returns its last
`window - 1` positions. [Chunked CPU controls](../calibration/verification.md#t519-results)
compare the explicit wrapper with the original cache across three
steps. A direct cached forward can retain keys rotated on an earlier
grid. Dense dynamic NTK and LongRoPE traces beyond the original
limit flag that distinction. No prefix reconstruction is implied.

For [Qwen4-35B-A3B text](../calibration/verification.md#t521-results),
pass the original full-depth `Qwen4MoeForCausalLM` on meta and one
BF16 graph to `verify.qwen4_hybrid_paths(model, graph)`. It checks
the layer mapping, live expert banks and gated shared branch, PLE
lookup and convolution, and grouped attention. The selector uses
one KV index head and a dynamic binary mask. On single-token decode,
the new group and the returned keys must come from the same write.
The check also follows the unfinished group and both PLE histories
to their output ports.

The returned layer counts overlap. The indexed and PLE layers also
run experts. `expert_projection_macs` counts routed and shared FFN
matrix products over all tokens and original layers, excluding router,
shared gate and elementwise operations. Actual selections depend on
inputs and weights. The narrower `indexed_attention.check_grouped_prefill`
still accepts a graph and raw text config and returns only the number
of covered indexed layers. Neither check scores the vision parent.

For hybrid decoders, run `verify.layer_structure(model, graph)` and
`verify.attention_geometry(model, graph)` together. The latter checks
the active projections against the original schedule, including the
rotary selection for each representative. A standalone `check_paths`
without that selection leaves `qkv_rope` unsupported. A geometry result
such as `gqa` describes only the SDPA calls. A stack without any such
calls receives no geometry score.

For these single-stack causal graphs, `layer_structure` also reports
`parameters` from the full floating-point meta model. Pass it before
casting the weights. `unique` counts elements once per parameter object
and `aliases` counts additional names for those objects. The verifier
checks the projected names and tied aliases against every representative.
`framework_elements` groups native elements by dtype and `framework_bytes`
sums their sizes. `graph_bytes` applies the trace dtype at full depth.
Use the separate paired header inventory for actual stored bytes.
For example, [T397](../calibration/verification.md#t397-results) found
FP32 router objects stored as BF16 and an FP32 trace with FP16 storage.
The cohort checks per-token activity separately using each bank's
top-k and full shared branches. Batch visits require observed expert IDs.

| Hybrid | Additional evidence |
| --- | --- |
| LFM2 and LFM2 MoE | Per-head Q/K normalization and the attention branch's `out_proj` |
| Bamba and Granite MoE Hybrid | Attention positions among Mamba layers and the effective rotary policy |
| Nemotron H | Attention calls inside `mixer`, excluding MLP and recurrent calls |
| Qwen3 Next | Within each head, port zero supplies Q and port one gates the context through sigmoid |
| Zamba | Original embeddings follow the previous state in the concatenation. Shared projection aliases must resolve to the local call and its own cache |

These checks require the original modules and the operator graph. A
standalone v1 report cannot establish the connections or prove the
arithmetic of the other branches. See the [two-build replay](../calibration/verification.md#t385-results)
for counts by layer and call.

The [joint controls](../tests/test_semantics.py) use pinned configs with
representative layers, a static patch grid and one full audio chunk. They
retain the official towers and parent scatter operations. Dynamic padding,
token counts, the Talker and waveform generation are outside these checks.
Separate tower exports cannot establish either connection.

For diffusion, this checks a single denoiser invocation. FLUX uses both
streams on every attention port in the joint blocks. Wan and Stable Audio
use the latent query and independent K and V projections of a common
encoder stream. Fused projections, FLUX single-stream internals, separate
image conditioning for Wan, guidance strength, audio duration in seconds,
schedulers and end-to-end generation are outside this check.

The separate [Wan pipeline replay](../calibration/verification.md#t526-results)
uses the pinned scheduler and three synthetic inference steps.
`self_attention_layers` counts distinct blocks and `self_attention_calls`
counts all three passes. The final zero in `sigmas` is the end of
the schedule. The replay does not multiply costs in single-call reports.

X-VLA checks one denoising step with all views valid. Its predicted chunk
can exceed the number of actions executed. The internal action width may
differ from the configured environment feature. A training loss or a
standalone text expert cannot establish an action prediction. See the
[CPU control](../calibration/verification.md#x-vla-action-prediction).

Node numbering has no semantic meaning. Missing labels, hidden operators
or an absent representative can leave a path unsupported. Each result
applies only to its named path in the supplied mode. A set of matching
paths cannot certify the whole graph, every token position, a teaching
diagram, training details or benchmark claims.

### Batch verification

Run from the checkout root. The CLI must be built with the `cli` feature.
Set `BIN` to its path. The [sample manifest](../examples/verify-batch.json)
resolves input paths relative to its own directory.

```sh
python -m llm_dag_tracer.verify --batch examples/verify-batch.json \
  --strict --require-mode decode --tracer "$BIN"
```

Supply a nonempty JSON array. Each object requires `report`, `config` and
`component`. Optional keys are `task`, `lock` and `header`. Requirements
apply to every input. Only use trusted local manifests because entries
specify files to open. The output keeps input order and zero-based
`index` values, including duplicates. Inspect `result.failures` for a
failed comparison or `reason` for a missing, invalid or unsupported input.
Exit 0 requires all entries to pass. Exit 1 includes per-entry outcomes.
An unusable manifest, CLI invocation or validator is an execution error
(exit 2). A successful comparison does not imply checkpoint coverage.

### Migrating older graphs

Re-trace Qwen4 MoE text decode graphs missing either the `indexer_i`
or `compression_tail_i` past and present pairs. Earlier exports could
omit the grouped history while retaining the ordinary keys and values.
The prefill path is unchanged.

DeepSeek-V3.2 decode graphs need one `past_indexer_i` and one
`present_indexer_i` per representative, along with the latent and rotary
states. The indexer shape is `[batch, tokens, index_head_dim]`. Its
width contributes once per logical layer to `mla_compressed` growth.
Re-trace older graphs that lack these tensors. Editing a cache total
cannot restore the missing candidates in the scoring operation.

Keep the original GraphIR files. Validate and export each separately when
their recorded identities differ. A common basename or parameter count
cannot establish a shared source. For example, two historical Qwen3-8B
graphs recorded different local model IDs for prefill and decode. Combining
them failed. Individual exports succeeded on all 91 historical graphs.

```sh
"$BIN" evidence export graph_ir_decode_text.json -o migrated.json
python examples/read_evidence.py --tracer "$BIN" migrated.json
cargo run --manifest-path rust/Cargo.toml --no-default-features \
  --example read_evidence -- migrated.json
```

The example readers require a text decode trace. They agreed on the
historical and current Qwen3-8B fixtures, including 8,190,735,360 parameters
and 36 per-layer cache counts. For other components, use the Rust reader's
`--validate-only` option with one or more report paths. In Rust library
code, call `llm_dag_tracer_rs::evidence::read_json` followed by
`validate_evidence`. In Python, validate natively before calling
`verify_sources`. An old graph without a declared config digest remains
readable but cannot pass source binding. Re-extract from the original
config to supply this observation. Preserve unknowns during migration.

### Coverage by pinned family

The following groups have identical gaps across both builds. Counts
are matched declarations per component out of the 17 in the declaration
matrix. “Routing” covers expert count and top-k. “Rotary” covers the base
and scaling. A gap can reflect an inapplicable mechanism or a missing
declaration. These figures apply to the pinned fixtures only. The
[supplemental framework audit](../calibration/verification.md#t470-results)
scores additional positions separately from this declaration matrix.

| Fixtures | Matches | Fields without an independent match |
| --- | ---: | --- |
| BART (both stacks), DistilBERT, OPT (3 sizes) | 10 | KV heads, routing, epsilon, schedule, rotary |
| BERT, BGE-M3, ELECTRA, GPT-NeoX, GPT-2, Pythia, RoBERTa | 11 | KV heads, routing, schedule, rotary |
| BLOOM, Falcon | 8 | KV heads, FFN width, routing, position limit, activation, schedule, rotary |
| GPT-J | 10 | KV heads, FFN width, routing, schedule, rotary |
| GPT-Neo | 11 | KV heads, FFN width, routing, rotary |
| Mamba | 8 | Query and KV heads, head width, routing, position limit, schedule, rotary |
| Mistral, Phi-2, Phi-3, Qwen2.5, Qwen3, Qwen3-Embedding | 13 | Routing, schedule, rotary scaling |
| Qwen2.5-Omni text | 14 | Routing, schedule |
| Qwen2.5-VL text | 13 | Model type, routing, schedule |
| Qwen4 MoE text | 16 | Dense FFN width |
| T5 (both stacks) | 10 | KV heads, routing, activation, schedule, rotary |
