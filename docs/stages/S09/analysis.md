# Stage S09 / Round 1 — Analysis

Stage: **S09 — Delta manager and compatibility analyzer**. Role: analysis (paired with the
implementation in `implementation.md`; neither is a review and neither approves a gate).

Objective, from the specification: *represent changes and verify compatibility before fusion.*
Prerequisites: S03, S08.

## 1. Existing evidence

- Base commit at the start of this stage: `9ea28e8` ("S08: candidate generation that cannot
  overwrite its base"). The tree moved to `429ba6a` while this stage was being written, because
  other stage agents are committing in parallel (`f15b46e` = S10 part 1, `429ba6a` = the central
  traceability merger). The S09 change is **uncommitted** working-tree content on top of `429ba6a`.
- **No `evidence/SXX/gate.json` exists for any stage**, including the S03 and S08 prerequisites this
  stage depends on. `ls evidence/*` shows `commands.json`, `tests.json` and unittest logs for S01–S08
  and nothing else. S09 is therefore delivered against unmet prerequisites under ADR-009, exactly as
  S03 recorded for itself; this is reported as a finding, not worked around.
- Contracts reused unchanged, read before writing anything:
  `domain/canonical.py` (`digest_of`, `canonical_json`, `is_digest`), `domain/errors.py`
  (`ReasonCode`, `InvariantViolation`, `PolicyViolation`, `is_retryable`), `domain/artifacts.py`
  (`ArtifactKind`, `ArtifactRef`), `domain/model_artifact.py` (`ModelArtifact`, `IntegrityError`),
  `domain/candidate.py` (`CandidateSpec`/`CandidateReport` and the ADR-005 "base is never modified"
  invariant), `domain/resources.py` (`ResourceRequest`, `EstimateSource`, `WorkloadClass.FUSION`),
  and `infrastructure/schema_validation.py` (the only validator; it raises on unknown keywords).
- The specification's own words for this stage (section 17, S09 block) were extracted from
  `LLM_Optimizer_Engineering_Specification_V2_EN.html` rather than paraphrased from memory:
  implement "DeltaManifest, validated conversion for supported artifacts, finite checks,
  reconstruction tests, streamed per-tensor or sampled statistics, and strict rejection of
  unsupported representation"; "reuse PEFT and Safetensors APIs; do not implement a second
  unsupported merging backend"; "define conflict statistics as **advisory**"; mandatory coverage
  "all synthetic cases pass; compatibility and reconstruction checked; unknown or incompatible
  candidates rejected"; gate acceptance "delta inventory, compatibility matrix, conflict report and
  resource estimates".

## 2. Requirements and assumptions

Requirements covered (existing ids only; this stage does not invent requirements):

| Requirement | Why S09 touches it |
|---|---|
| FR-04 — merge compatible weights/adapters | S09 decides *what may be merged* and refuses the rest |
| R-04 — weight integrity: original SHA, lineage, reconstruction | per-tensor digests and the reconstruction check |
| NFR-01 — core imports no Torch/Transformers/vendored package | the analyzer is metadata-only, so it can stay stdlib |
| NFR-05 — machine-readable contracts validate | `schemas/delta_manifest.json` |
| NFR-04 — every requirement maps to a test ID | the S09 traceability self-test |

Acceptance ids declared: **S09-T01 … S09-T07**, described in `test_ids.json`.

Assumptions, each of which is a refusal if it turns out false rather than a default:

1. **Values arrive from outside core.** A worker subprocess owns safetensors/torch and hands core
   plain floats. Core never opens a weight file. Consequence: everything here is testable with lists.
2. **A base is identified by `base_id` *and* `base_digest`.** Two deltas are deltas of the same model
   only when both agree; there is no "probably the same base" path.
3. **Weight tying is a claim until verified.** A model that ties embedding and head is only safe to
   patch if that tie was checked on the real weights. Unverified tying is refused.
4. **No quantisation scheme is validated.** `SUPPORTED_QUANTIZATION` is deliberately the empty set,
   so every quantised delta is refused by name until a scheme is actually validated on a real host.
5. **No GPU exists on this host.** Every byte figure this stage emits is `EstimateSource.ESTIMATED`
   from declared metadata. No measured peak and no merge throughput is claimed anywhere.

## 3. Technical analysis

**Why metadata and not tensors.** The stage sits between S08 (which produces candidates) and S10
(which merges them). The decision it has to make — *may these be combined?* — is a function of
declared structure: base identity, architecture, tensor names, shapes, dtypes, vocabulary, tokenizer,
tying and finiteness. None of that needs a tensor in memory. Keeping the decision in metadata is what
lets the whole analyzer live in stdlib core (NFR-01) and lets a manifest be produced by streaming a
model larger than RAM. The cost is real and is stated rather than hidden: magnitudes without
direction cannot tell reinforcing changes from cancelling ones, so overlap statistics are advisory —
which is exactly what the specification asks for.

**Exact vs approximate reconstruction.** `delta = candidate - base` in binary64 is not generally
invertible: `base + fl(candidate - base) != candidate` whenever the subtraction loses bits. A
measured example used in the tests: `base = 0.1`, `candidate = 1e-08` gives
`delta = -0.09999999000000001` and `base + delta = 9.999999994736442e-09`, which differs from the
candidate. Any design that reports one verdict for reconstruction would therefore either reject
legitimate deltas or quietly accept lossy ones. The design splits them: exact mode compares digests
and nothing else, approximate mode requires a positive tolerance and the candidate values to measure
an error against, and `ReconstructionCheck.exact` is a *derived* property that is false for every
approximate check regardless of how well it passed.

**Digests.** Per-tensor digests must be streamable, so they cannot go through `digest_of` on a list
of values. They are a rolling SHA-256 over a canonical header (`{name, shape, dtype}`) plus one
`float.hex()` per element — exact round-trip, no decimal rendering, and bound to the tensor's
identity so the same numbers under a different name do not collide. Negative zero is normalised to
`+0.0` so a signed zero cannot fake a reconstruction mismatch. Manifest-level identity stays
`digest_of` on canonical JSON, as the project requires; `hash()` is never used.

**Non-finite values.** `canonical_json` refuses NaN/inf, so a non-finite statistic is literally not
representable in a manifest. That is the right default but it would make a poisoned candidate
unreportable, so the producer has two modes: refuse at the first non-finite element (default), or
count them and compute norms over the finite elements only, so the candidate can be *inventoried*
and then refused by the analyzer. Accumulator overflow is treated the same way as a NaN input: an
integrity failure, not a number to publish.

**Failure cases enumerated before coding** (each became a named `DeltaReason`): unsupported kind,
runtime-only vector, unknown quantisation, unsupported source format, schema version mismatch, base
identity mismatch, architecture mismatch, unknown tensor, shape mismatch, vocabulary mismatch,
tokenizer mismatch, incompatible dtype, non-finite statistics, unverified tied weights, diverged tied
weights, digest mismatch, empty delta. Each maps to exactly one `ReasonCode` — `INTEGRITY_ERROR` for
the corruption-shaped three, `UNSUPPORTED_MODEL` for the rest — and neither is retryable, which a
test asserts over the whole enum rather than per case.

**Estimated resources for the stage itself.** Pure-Python metadata work on synthetic fixtures: the
S09 suite runs in well under a second on CPU and needs no GPU, no network and no dataset.

## 4. Proposed implementation

Scope paths, and nothing else:

| Path | Contents |
|---|---|
| `src/llm_optimizer/domain/delta.py` | `DeltaKind`, `DType`, `StatMode`, `ReconstructionMode`, `DeltaReason` + `ReasonCode` map, `DeltaRejected`/`UnsupportedRepresentation`/`DeltaIntegrityError`, `ReasonDetail`, `TensorSpec`, `TensorDelta`, `BaseModelProfile`, `DeltaManifest`, `ReconstructionCheck`, `merge_dtype` |
| `infrastructure/fusion/delta_manifest.py` | streamed digests and statistics, source-format conversion gate, manifest builder, document load/validate, `apply_delta`, `verify_reconstruction`, `reconstruct_all` |
| `infrastructure/fusion/compatibility.py` | `check_against_base`, `check_pair`, `CompatibilityMatrix`, `delta_inventory`, `estimate_resources` |
| `infrastructure/fusion/conflict.py` | `TensorOverlap`, `ConflictReport`, `conflict_document` — advisory only |
| `schemas/delta_manifest.json` | the machine-readable manifest contract |
| `tests/unit/test_s09_delta.py` | S09-T01 … S09-T07 |
| `docs/stages/S09/{analysis,implementation}.md`, `test_ids.json` | this report and the id declaration |

Explicitly **not** done: no merging backend, no strategy selection, no tensor library, no
`configs/requirements/traceability.json` edit (the stage lead merges `test_ids.json`), no
`evidence/S09/gate.json`.

## 5. Actual results

See `implementation.md` section 5. Summary: 85 tests, 84 passing, 1 failing — and that one fails by
design until the lead merges the traceability block.

## 6. Review findings and fixes

See `implementation.md` section 6.

## 7. Gate decision

**BLOCKED — pending independent review.** No agent approves its own gate (AGENTS.md rule 6) and
`evidence/S09/gate.json` is intentionally absent.

### Open decisions for the owner

- **D-S09-1 · Quantised deltas are refused outright.** `SUPPORTED_QUANTIZATION` is empty, so GGUF and
  any int8 delta is refused with `unknown_quantization`. Conservative default; validating a scheme
  needs a real host and a dequantisation reference. Fails closed.
- **D-S09-2 · Weight tying must be verified by both sides.** The base profile *and* the delta's
  producer must both assert `tying_verified`. This will refuse real PEFT outputs until a verifier
  exists in a worker package. Fails closed.
- **D-S09-3 · Mixed fp16/bf16 promotes to fp32 rather than being refused.** Both are 16-bit but have
  different exponent ranges, so promotion is the safe arithmetic. It is reported as an advisory, and
  it increases the resource estimate. This is the one place S09 *permits* something rather than
  refusing it; a reviewer should confirm the promotion is acceptable.
- **D-S09-4 · Default reconstruction tolerance.** None is shipped. Approximate mode requires the
  caller to pass a positive tolerance, so no project-wide "acceptable error" is implied. S10 will
  need one and it should be an owner decision in `configs/policies/`, not a constant here.
