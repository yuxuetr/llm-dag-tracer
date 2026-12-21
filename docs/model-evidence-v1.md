# Model Evidence v1

**Design draft for T132–T145.** The proposed JSON document describes what
one extraction established about one model. It lets a consumer compare a
specific field with an independent expectation and inspect the evidence
behind it. The schema and commands below are planned work in the
[roadmap](../TODOs.md). No v1 artifact has been released.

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

The envelope carries `schema = "model-evidence"` and `schema_version = "1.0.0"`.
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

Maintain one versioned JSON Schema and shared pass/fail fixtures. Version
the public document independently of GraphIR and the tracer package. A
patch preserves wire semantics. A minor version may add optional fields.
Older readers ignore unfamiliar optional fields and decline claims they
cannot interpret. Removing or retyping a field, changing scope, units or
required states needs a new major version. Reject an unsupported major.

The planned native CLI reads a file or a directory of `graph_ir*.json`.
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

Python and Rust examples will read the same offline fixture. A standalone
validator can check internal consistency. Confirming a claim against its
source requires replaying that source or comparing independent observations.
