# Stage S10 / Round 1 — Implementation

Stage: **S10 — Fusion engine and selection**. Role: implementation (no self-approval).

## 1. Existing evidence
- Built in two parts: `f15b46e` (worker, bridge, exact oracle) and this round (planning and
  selection), because the selection half consumes S09's compatibility types and waited for them.
- No prerequisite gate files for S07 or S09. Delivered under ADR-009.
- Evidence: `evidence/S10/commands.json`, `evidence/S10/tests.json`,
  `evidence/S10/unittest-verbose.log`.
- **No merge was executed and no tensor was touched.** Fixtures are Python float lists.

## 2. Requirements and assumptions
Implements FR-04, R-04, R-05, NFR-01, NFR-03 and FR-05 for fusion and selection, under acceptance ids
S10-T01 … S10-T07. Open decisions D-S10-1 … D-S10-3 remain, plus S09's inherited D-S09-4.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing decisions: `no_merge` is a first-class outcome that
must name its reason; selection refuses any gate that is not dev-stage; the comparison rule is hashed
into every decision; and the bridge independently re-checks what the worker claims.

## 4. Proposed implementation
As planned. One shared file was touched beyond the scope list: `configs/requirements/traceability.json`,
merged centrally by `scripts/merge_traceability.py` from `docs/stages/S10/test_ids.json` — the same
mechanism every parallel stage used this round.

## 5. Actual results

### Change summary

| Area | Files | Lines |
|---|---|---|
| Worker (GPU-side, never imported) | `worker-packages/fusion/run_merge.py`, `requirements.in` | 252 |
| Adapter + oracle | `infrastructure/adapters/mergekit.py` | 228 |
| Application | `application/select_fusion.py` | 331 |
| Tests | `tests/integration/test_s10_fusion.py` | 700 |

### Commands actually executed
From `evidence/S10/commands.json` (Linux 6.8.0-138-generic, CPython 3.12.3, **no GPU**,
`network_mode: offline`):

| Command | Exit |
|---|---|
| `python3 -m unittest tests.integration.test_s10_fusion` | 0 |
| `python3 -m unittest discover -s tests -t .` | 0 |

### Tests passed / failed / skipped
**51 tests, 51 passed, 0 failed, 0 skipped.**

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S10-T01 | PASS | 8 | **exact linear oracle**; non-finite rejection in arithmetic |
| S10-T02 | PASS | 4 | unsupported strategies; same-base requirement for task vectors |
| S10-T03 | PASS | 9 | OOM, timeout, dishonest OK, output escape |
| S10-T04 | PASS | 7 | real worker refuses; core imports no merge engine |
| S10-T05 | PASS | 6 | compatible-only planning; shape/base mismatch excluded with reasons |
| S10-T06 | PASS | 10 | **fusion success or explicit no-merge**; **final choice satisfies the preregistered comparison** |
| S10-T07 | PASS | 7 | **critical/safety gates pass before release**; rollback preserved |

Reviewer-named cases from the spec, and where each is covered:

| Spec case | Test |
|---|---|
| synthetic compatible tiny merge | `test_disjoint_compatible_deltas_are_planned` + `test_successful_merge_is_accepted` |
| exact linear oracle | `S10_T01_ExactOracle` (8 tests, including task-vector round trips) |
| nonfinite rejection | `test_malformed_inputs_are_refused`, `test_non_finite_output_is_rejected_even_when_the_worker_says_ok` |
| same-base and shape mismatch | `test_an_incompatible_base_excludes_the_delta_with_a_reason` (via S09's matrix) |
| unsupported strategies | `test_unsupported_strategy_is_refused`, `test_unsupported_strategy_is_refused_by_the_worker` |
| OOM | `test_oom_is_reported_not_retried_here` |
| failed dev | `test_a_fusion_without_a_dev_evaluation_is_not_eligible`, `test_an_unpassed_critical_metric_excludes_a_fusion` |
| failed holdout | `test_a_failing_holdout_blocks_the_selection` |
| no promotion without evidence | `test_promotion_requires_confirmation_and_a_bound_approval` |
| source file hashes | inherited from S09's manifests; S10 adds no new hashing |

### Measured metrics vs targets
| Metric | Target | Measured |
|---|---|---|
| Oracle exactness on fixtures | bit-for-bit | **exact** (`math.fsum`) |
| Strategies with an in-core implementation | 1 (linear, verification only) | **1** |
| Planning determinism across input orders | identical | **identical** |
| Fusions selected without a dev gate | 0 | **0** |
| Release-stage gates read during selection | 0 (raises) | **0** |
| Merges executed | n/a on this host | **0** |

## 6. Review findings and fixes
**F-26 · MEDIUM (fixed this round) · I created a module-name collision.** Part 1 added
`infrastructure/adapters/fusion.py` while S09 created the package `infrastructure/fusion/`. Two
unrelated modules then answered to "fusion". The S09 agent raised it; I renamed mine to
`adapters/mergekit.py`, which is also what the spec's S10 scope path says
(`infrastructure/adapters/mergekit/`). Re-ran the suite: 28/28 then, 51/51 now.

**F-27 · MEDIUM · selection cannot be reached from any shipped entry point.** `SelectFusion` is
constructed with callables for gate lookup and scoring, and nothing in the CLI or SDK wires them to
the real registry and evaluator yet. It is tested through those seams, so the logic is verified but
the integration is not. S12 owns the wiring.

**F-28 · MEDIUM · a "best" fusion is best only over strategies and participant sets.** Weights are
fixed at 1.0 each. Searching weights is S11's job, so any selection here is a local choice, not an
optimum. Stated so that the report cannot be read as stronger than it is.

**F-29 · LOW · the oracle verifies linear only.** A wrong slerp/ties/dare result would be caught only
by the non-finite check and the dev gate — not by arithmetic. That is the deliberate consequence of
not building a second backend, and it is the main reason the first real merge needs careful review.

**F-30 · INFO · four defective test expectations were mine, and were corrected, not the code.**
(a) `DType.FLOAT32` does not exist — S09 names it `FP32`. (b) A missing `PolicyViolation` import.
(c) My `gate()` fixture built a PASS decision carrying a FAIL metric; **S07 correctly refused to
construct it** (`PASS is incompatible with reject reasons or failing metrics`), so the fixture now
derives status from its metrics. That refusal is S07 working exactly as designed. (d) `DeltaKind`
member names.

## 7. Gate decision
**BLOCKED — pending independent review.** `evidence/S10/gate.json` is intentionally absent.

Against this stage's gate ("Fusion lineage, settings, evidence and decision reason; rollback tested")
and its mandatory coverage ("Fusion success or explicit no-merge decision; final choice beats or
satisfies preregistered comparison; all critical/safety gates pass before release"):
- All three mandatory items are covered by passing tests. `fusion_report` carries lineage, the
  compatibility verdicts, the conflict records, the decision reason and the rollback note.
- Rollback is covered by construction rather than by execution: selection never moves the registry
  pointer, and a test asserts the report says so. The pointer swap and its restore are S03's,
  already tested there (`[S03-T04]`).
- Not satisfied: **no merge has ever run**, so "fusion success" is proven only for an orchestrated
  fake worker; F-27 means nothing is wired end to end; F-28 bounds what "best" means; and the
  prerequisite gates for S07 and S09 do not exist.
