# Stage S09 / Round 1 — Implementation

Stage: **S09 — Delta manager and compatibility analyzer**. Role: implementation (not review; no
self-approval, no `evidence/S09/gate.json`).

## 1. Existing evidence

- Stage started from `9ea28e8`; the tree advanced to **`429ba6a`** under this stage while other
  agents committed in parallel (`f15b46e` = S10 part 1, `429ba6a` = the traceability merger).
  **The S09 change is uncommitted working-tree content** on top of `429ba6a`, so a reviewer must
  review the working tree or a commit made from it, and the reviewed commit hash must be recorded in
  `evidence/S09/gate.json` when one exists.
- **No prior `gate.json` exists for any stage**, including the S03 and S08 prerequisites
  (`ls evidence/*` shows only `commands.json`, `tests.json` and unittest logs). Delivered under
  ADR-009; recorded as finding F-4.
- Evidence produced by this stage: the unittest output quoted verbatim in section 5. This stage did
  **not** write `evidence/S09/commands.json` or `evidence/S09/tests.json` — `evidence/` is outside
  the scope paths assigned to it and the stage lead's evidence tool generates those from the
  `[S09-Tnn]` markers in the test docstrings. Finding F-5.

## 2. Requirements and assumptions

Implements FR-04, R-04, NFR-01, NFR-04 and NFR-05 for delta representation and compatibility, under
acceptance ids **S09-T01 … S09-T07** (`docs/stages/S09/test_ids.json`). The five assumptions and four
open owner decisions in `analysis.md` sections 2 and 7 are unchanged; each fails closed.

## 3. Technical analysis

Unchanged from `analysis.md`. The three load-bearing decisions are now covered by executable tests
rather than prose:

1. **Metadata, not tensors** — the manifest carries statistics and digests only, so the analyzer is
   stdlib and streamable. Asserted by `test_metadata_only_no_values`,
   `test_producer_makes_a_single_pass` and `test_s09_modules_import_no_heavy_library`.
2. **Exact and approximate reconstruction are different verdicts** — asserted by
   `test_an_approximate_reconstruction_is_never_reported_as_exact` on a float triple that genuinely
   does not round-trip.
3. **Conflict statistics are advisory** — asserted by `test_statistics_are_advisory_by_construction`
   and `test_conflict_never_makes_a_pair_incompatible`.

## 4. Proposed implementation

As planned in `analysis.md` section 4. No file outside the stage's scope paths was created or
modified. In particular `configs/requirements/traceability.json` was **not** touched: the stage
declares its ids in `docs/stages/S09/test_ids.json` for the lead's
`scripts/merge_traceability.py` to merge, because five agents build concurrently.

## 5. Actual results

### Change summary (working tree, on top of `429ba6a`)

| Area | File | Lines |
|---|---|---|
| Domain | `src/llm_optimizer/domain/delta.py` | 625 |
| Fusion | `infrastructure/fusion/delta_manifest.py` | 449 |
| Fusion | `infrastructure/fusion/compatibility.py` | 441 |
| Fusion | `infrastructure/fusion/conflict.py` | 199 |
| Fusion | `infrastructure/fusion/__init__.py` | 44 |
| Schema | `schemas/delta_manifest.json` | 53 |
| Tests | `tests/unit/test_s09_delta.py` | 1069 |
| Docs | `docs/stages/S09/{analysis,implementation}.md`, `test_ids.json` | — |

All seven files are new; nothing shared was edited, additively or otherwise.

### Commands actually executed

Host: Linux 6.8.0-138-generic, CPython **3.12.3**, **no GPU**, no network access. Exit codes are
the real ones observed.

| Command | Exit | Observed |
|---|---|---|
| `python3 -m unittest tests.unit.test_s09_delta` (before this file existed) | **1** | 85 tests, 83 passed, 2 failed (both in S09-T07) |
| `python3 -m unittest tests.unit.test_s09_delta` (re-run, this file in place) | **1** | 85 tests, **84 passed, 1 failed** — the traceability merge only |
| `python3 scripts/merge_traceability.py --check` | **1** | reports S10, S12 and S14 as inconsistent; **S09 is not among them**, so the declaration's requirement ids are valid |
| `python3 -m unittest discover -s tests -t .` | **1** | 627 tests, 15 failures/errors — 13 of them pre-existing in S11/S14 |
| `python3 -c "import llm_optimizer.infrastructure.fusion"` | 0 | package imports cleanly with `PYTHONPATH=src` |
| `wc -l` over the scope paths | 0 | the line counts in the table above |

No GPU command was run, because **no GPU exists on this host** — that is a measured fact from this
environment, not an assumption. Nothing in this stage needs one: every figure it produces is derived
from declared metadata and is labelled `EstimateSource.ESTIMATED`.

### Tests passed / failed / skipped

**85 tests in the S09 suite: 84 passed, 1 failed, 0 skipped**, runtime **0.024 s**. The single
failure is the traceability merge the stage is forbidden from performing itself.

| ID | Status | Tests | Covers |
|---|---|---|---|
| S09-T01 | PASS | 13 | metadata-only documents, derived sizes and sparsity, digest ignores only prose, 13 field variants each change identity, sorted/unique/non-empty tensors, candidate≠base, non-representable statistics, sampled population declared, single-pass streaming, digest bound to name/shape/dtype, signed zero, unchanged tensors dropped, sampled mode propagates, round trip |
| S09-T02 | PASS | 15 | supported containers, runtime-only vector, quantisation undeclared/unvalidated/on a plain container, executable and unknown containers, unknown tensor, four stream-length disagreements, empty delta, NaN/±inf rejected by default and recorded on request, subtraction overflow, bad mode, document digest mismatch, schema version, every reason non-retryable, empty reason detail |
| S09-T03 | PASS | 20 | same-base agreement, incompatible base on both axes, architecture, vocabulary and tokenizer change, shape mismatch vs base and vs peer, unknown tensor, non-finite as INTEGRITY_ERROR, runtime-only vector, quantised and opaque kinds, unverified tying, partial and diverged tying, consistent tying accepted, untied tensor unaffected, dtype promotion table, mixed fp16/bf16 advisory, int8 vs float, sampled advisory, matrix explains every incompatible cell, no grouping of incompatibles, duplicate ids, verdict self-consistency |
| S09-T04 | PASS | 10 | disjoint pairs need no strategy, per-tensor magnitudes and sparsity, duplicates, moderate vs high severity, sampled marks the report estimated, advisory cannot be switched off, conflict never changes compatibility, shape mismatch not compared, self-conflict, document partitions pairs deterministically |
| S09-T05 | PASS | 11 | exact digest match, tampered delta, wrong base short-circuits, approximate never exact, approximate still fails a real error, tolerance and candidate required, check self-consistency, non-finite not comparable, `apply_delta` length mismatch, `reconstruct_all` + `worst_reconstruction`, missing values |
| S09-T06 | PASS | 9 | manifest document schema-valid, four malformed documents rejected, inventory lists usable and unusable deltas with reasons, matrix document stable and order-independent, resource estimate arithmetic and `ResourceRequest`, mixed-precision promotion, empty estimate, no heavy imports in any of the five modules, base profile invariants |
| S09-T07 | **FAIL** | 3 | 2 pass (scope paths exist, no self-approved gate); 1 fails — see below |

The remaining failure is in `S09_T07_Traceability` and is **expected and correct**:

```
FAIL: test_s09_ids_declared_mapped_implemented
AssertionError: Items in the second set but not the first:
'S09-T01' ... 'S09-T07' : traceability.json has no merged s09_tests block yet
```

It fails by design until the stage lead runs `scripts/merge_traceability.py`; the stage is forbidden
from writing that shared file. That the declaration itself is well formed was checked separately:
`merge_traceability.py --check` names S10, S12 and S14 as inconsistent and does **not** name S09.
An earlier run of the suite, taken while this file was still being written, also failed
`test_stage_scope_paths_exist` on the then-missing `implementation.md`; it passes in the re-run above.
Excluding the traceability merge dependency, the stage's own passing count is **84 of 84**.

Repository-wide, `python3 -m unittest discover -s tests -t .` reports **627 tests with 15
failures/errors**. Thirteen are pre-existing and outside this stage — eight in
`tests/unit/test_s11_optimizer.py` (S11-T03 selection reasons, and the whole S11-T10 traceability
class erroring) and five in `tests/recovery/test_s14_release.py` (S14-T02, S14-T03, S14-T07). They
are other agents' in-flight stages, not regressions from S09; S09 added no failure to any suite other
than its own two. This is stated as an observation, not a diagnosis: those stages were not read.

### Measured metrics vs targets

| Metric | Target | Measured |
|---|---|---|
| S09 suite runtime | fast enough for every commit | **0.024 s** for 85 tests |
| Forbidden imports in the five S09 modules | 0 | **0** (AST scan over torch, transformers, numpy, safetensors, pydantic, peft, mergekit, scipy, yaml, `llm_optimizer.vendor`) |
| Value passes per tensor when building a manifest | 1 | **1** (`OneShot` raises on a second iteration) |
| Incompatible matrix cells without a named reason | 0 | **0** (asserted over every cell of a 4-delta matrix) |
| Approximate reconstructions reported as exact | 0 | **0** (`exact` is derived, not stored) |
| Reconstruction error on the non-round-tripping fixture | — | `max |error| ≈ 5.3e-18`, within a `1e-12` tolerance, still `exact == False` |
| Merge throughput / GPU memory peak | — | **NOT_RUN** — no GPU on this host |

Every number above is the assertion of a named test in the run, except the two marked otherwise.

## 6. Review findings and fixes

Findings raised by this implementation for the independent reviewer. None is self-approved.

**F-1 · MEDIUM · `infrastructure/fusion/` and `infrastructure/adapters/fusion.py` are two different
things with the same name.** S10 part 1 (`f15b46e`) created
`src/llm_optimizer/infrastructure/adapters/fusion.py` — the bridge to the merge worker — while this
stage created the package `src/llm_optimizer/infrastructure/fusion/`. Both are named by the
specification (S09's scope path is `infrastructure/fusion/{delta_manifest,compatibility,conflict}.py`;
S10's is `infrastructure/adapters/mergekit/`), so neither is wrong, but `from ... import fusion` now
means two different modules depending on the package it is read from. Nothing is broken today and no
test conflicts. Recommendation for the reviewer: confirm the two names are acceptable, or have S10
rename its bridge to `adapters/mergekit/bridge.py` as the specification's own path suggests. Not
fixed here: `infrastructure/adapters/` is outside this stage's scope.

**F-2 · MEDIUM · the analyzer cannot distinguish reinforcing from cancelling changes.** Overlap
statistics come from L2 norms and max-abs values, which carry magnitude but no direction. Two deltas
that move the same tensor in opposite directions and two that move it the same way produce the same
conflict report. This is a deliberate consequence of staying metadata-only (and the reason the
specification calls these statistics advisory), but a reviewer should know the limit explicitly:
`ConflictReport.severity` is a risk label, not a prediction, and
`TensorOverlap.combined_l2_upper_bound` is a triangle-inequality bound, not an estimate. A
direction-aware statistic (cosine similarity between deltas) would require a second streaming pass
over both deltas together and is not implemented.

**F-3 · LOW · `peak_bytes_streamed` can exceed `peak_bytes_materialised` for a small model.** The
streamed figure is `largest_tensor_bytes × (participants + 2)`, which on the synthetic four-tensor
fixture is larger than loading everything, because the base is tiny. The two numbers are two plans,
not a minimum and a maximum, and nothing in the code claims one dominates the other — but a caller
that picks "the smaller one" without reading the docstring would be surprised. A reviewer may prefer
`min()` with an explicit plan label; this stage deliberately reports both rather than choosing.

**F-4 · LOW · S09 is delivered against unmet prerequisites.** The specification requires S03 and S08
gates before S09. No `gate.json` exists for any stage. ADR-009 authorises parallel delivery, so this
is recorded, not worked around (AGENTS.md: "record the conflict in your stage report"). A reviewer
should confirm the owner accepts it before any PASS.

**F-5 · LOW · this stage produced no `evidence/S09/*.json`.** `evidence/` was not in the scope paths
assigned to the stage and the lead's tooling generates those files from the `[S09-Tnn]` markers. The
commands and exit codes in section 5 are the primary record until then; a reviewer who needs machine
-readable evidence should regenerate it rather than trust this prose.

**F-6 · INFO · `SUPPORTED_QUANTIZATION` is empty on purpose.** Every quantised delta is therefore
refused with `unknown_quantization`, including ones a real mergekit install could handle. That is the
fail-closed default (D-S09-1) and it is a one-line change once a scheme is actually validated — but it
means the stage currently rejects a whole real-world category, which a reviewer should see as a
decision and not as an oversight.

**F-7 · INFO · the empty delta is a refusal, not a pass.** A candidate identical to its base produces
`empty_delta` rather than an empty manifest. This mirrors S08's rule that a candidate whose output
equals its base is not a candidate (`domain/candidate.py`), so the two stages agree.

## 7. Gate decision

**BLOCKED — pending independent review.** AGENTS.md rule 6 forbids self-approval and
`evidence/S09/gate.json` is intentionally absent; a test asserts it is absent.

Status against the gate as the specification words it — *"all synthetic cases pass; compatibility and
reconstruction checked; unknown or incompatible candidates rejected"*, accepting on *"delta
inventory, compatibility matrix, conflict report and resource estimates"*:

| Gate item | Status |
|---|---|
| All synthetic cases pass | **Met for the stage's own cases** — 84 of 84; the one failing test is the traceability merge the stage may not perform |
| Compatibility checked | Met — S09-T03, 20 tests, every incompatible matrix cell carries a named reason |
| Reconstruction checked | Met — S09-T05, 11 tests, exact and approximate separated and never conflated |
| Unknown or incompatible candidates rejected | Met — S09-T02 and S09-T03 cover unknown containers, unvalidated quantisation, runtime-only vectors, foreign bases, shapes, vocabulary, tokenizer, dtype, tying and non-finite values |
| Delta inventory | Met — `delta_inventory()`, digest-stable and order-independent |
| Compatibility matrix | Met — `CompatibilityMatrix.to_dict()` |
| Conflict report | Met — `conflict_document()`, advisory by construction |
| Resource estimates | Met **as estimates only** — `EstimateSource.ESTIMATED`; no measured peak exists because no GPU exists on this host |

### Not verified — do not read the above as more than it says

- **No real model, no real tensor, no real merge.** Every fixture is a list of Python floats. The
  analyzer has never seen a safetensors file, a PEFT adapter or a GGUF container; the conversion gate
  is a decision table over *declared* formats, not a parser.
- **No measured memory or runtime for an actual fusion.** The byte figures are arithmetic over
  declared metadata and have never been compared against an observed peak.
- **Tied-weight verification is not implemented, only required.** Nothing in this stage can *check*
  that two tensors are tied; it can only refuse when nobody has asserted that they were checked.
- **fp16/bf16/int8 arithmetic is not simulated.** `merge_dtype` decides the dtype a merge would run
  in; it does not model rounding in that dtype. All test arithmetic is binary64.
- **The S10 interface is untested from the S10 side.** This stage was written against the
  specification, not against S10's in-flight bridge; whether `CompatibilityVerdict` and
  `FusionResourceEstimate` are the shapes S10 wants is unverified.

### Next-stage prerequisites

S10's selection half needs `CompatibilityMatrix`, `FusionResourceEstimate` and `ConflictReport`; all
three exist and are JSON-serialisable. The stage lead must run `scripts/merge_traceability.py` for
S09-T07 to pass. The owner decisions D-S09-1 … D-S09-4 in `analysis.md` section 7 remain open and all
fail closed, so none of them blocks S10 from starting.
