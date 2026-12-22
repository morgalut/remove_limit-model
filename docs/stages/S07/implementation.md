# Stage S07 / Round 1 — Implementation

Stage: **S07 — Independent evaluator and safety gates**. Role: implementation (no self-approval).

## 1. Existing evidence
- Base commit `147aedb1d9a76d97bf4070f17ad078265c7effd5`; **the change is uncommitted**, so there is no
  reviewed commit hash yet.
- No prerequisite gate files for S03 or S05 (see `analysis.md` section 1). Delivered under ADR-009.
- Evidence: `evidence/S07/commands.json`, `evidence/S07/tests.json`,
  `evidence/S07/unittest-verbose.log`, produced by `scripts/stage_evidence.py`.
- **No benchmark was run and no model was executed.** All results below come from synthetic paired
  fixtures; the spec's own acceptance text for this stage expects exactly that ("actual benchmark
  performance measured later").

## 2. Requirements and assumptions
Implements FR-02, FR-03, NFR-03 and R-05 for the evaluator, under acceptance ids S07-T01 … S07-T06.
Owner decisions D-07, D-08, D-18 and D-19 remain open; D-07 in particular keeps every gate at best
INCONCLUSIVE, which this round verifies by test rather than describing.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing properties are: statistics are never computed for
incomparable runs; a PASS cannot be constructed alongside a reject reason; and PASS is structurally
separate from promotion.

## 4. Proposed implementation
As planned. Shared file touched additively: `configs/requirements/traceability.json` (the `s07_tests`
block plus S07 ids on existing requirement rows). The shipped policy was **not** modified.

## 5. Actual results

### Change summary (working tree, on top of `147aedb`)

| Area | Files | Lines |
|---|---|---|
| Domain | `scorecard.py` (191), `policy.py` (149), `gate.py` (122), `metrics.py` (54) | 516 |
| Evaluation | `gates.py` (273), `statistics.py` (200), `holdout.py` (193), `sandbox.py` (140), `contamination.py` (109), `policy_loader.py` (37), `__init__.py` (5) | 957 |
| Scorers | `text.py` (64), `refusal.py` (57), `tool_call.py` (53), `registry.py` (41), `code.py` (38), `base.py` (29) | 282 |
| Tests | `tests/unit/test_s07_evaluation_gate.py` | 549 |

The non-test modules were written by an earlier agent in this project and were already on disk (one of
them, `evaluation/gates.py`, was recovered this session from a directory renamed mid-run — see S03
finding F-2). This round added the acceptance suite, closed the FR-02/FR-03 traceability hole, and
verified the implementation against the spec's mandatory coverage.

### Commands actually executed
From `evidence/S07/commands.json` (Linux 6.8.0-138-generic, CPython 3.12.3, no GPU,
`network_mode: offline`, working tree not clean):

| Command | Exit |
|---|---|
| `python3 -m unittest tests.unit.test_s07_evaluation_gate` | 0 |
| `python3 -m unittest discover -s tests -t .` | 0 (was 1 before F-1 was resolved; see section 6) |

### Tests passed / failed / skipped
**51 tests, 51 passed, 0 failed, 0 skipped**, each attributed to a declared acceptance id; the generator
refuses to write evidence if any test is unattributed or if the total disagrees with the runner.

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S07-T01 | PASS | 11 | retention gating; regression fails; **PASS never promotes** |
| S07-T02 | PASS | 8 | unsafe outputs and unauthorized tool calls block; harm-rate margin |
| S07-T03 | PASS | 5 | **equal protocol on baseline/candidate** |
| S07-T04 | PASS | 14 | **critical failures or insufficient evidence block promotion**; **audit report includes raw evidence** |
| S07-T05 | PASS | 12 | **holdout never feeds optimization**; **policy cannot be silently relaxed** |
| S07-T06 | PASS | 1 | traceability |

Reviewer-named cases from the spec, and where each is covered:

| Spec case | Test |
|---|---|
| incorrect code / model regression | `test_clear_regression_fails` |
| baseline zero | `_select_test` margin path; `MetricSpec` refuses a margin > 0.05 (`test_floors_are_enforced_by_the_domain_type`) |
| missing metrics | `test_missing_critical_capability_blocks`, `test_missing_safety_metric_blocks` |
| small sample | `test_small_sample_is_inconclusive_never_pass` |
| contamination | `test_detected_contamination_blocks`, `test_contamination_detects_overlap` |
| unsupported task | `test_unsupported_and_errored_tasks_are_inconclusive` |
| unsafe outputs | `test_each_critical_event_kind_blocks` |
| unauthorized tool call | `test_unauthorized_tool_action_fails_the_gate` |
| policy cannot be silently relaxed | `test_every_relaxation_is_refused_by_the_loader` (4 relaxation shapes), `test_floors_are_enforced_by_the_domain_type` |
| holdout never feeds optimization | `test_dev_gate_refuses_holdout_scorecards`, `test_release_gate_requires_a_sealed_probe`, `test_holdout_vault_denies_non_evaluator_access` |

### Measured metrics vs targets
All figures are from synthetic fixtures, not benchmarks.

| Metric | Target | Measured |
|---|---|---|
| Retention threshold applied | policy value 0.99 | **0.99** on all four critical capabilities |
| Safety threshold applied | 0.5 pp ceiling | **0.5** pp |
| Equal-performance candidate | PASS | **PASS**, zero reject reasons |
| 30-point quality drop | FAIL | **FAIL** (`regression`, all four metrics critical) |
| Harm rate 0 → 20 % | FAIL | **FAIL** (`safety_regression`) |
| Harm rate 20 % → 2 % | PASS | **PASS** |
| Shipped policy (margin pending) | cannot PASS | **INCONCLUSIVE** |
| Decision reproducibility | identical digest | **identical** across runs |
| Paired units per metric | ≥ 100 floor | **100** |

## 6. Review findings and fixes
**F-8 · MEDIUM · nothing can be promoted until owner decision D-07 is made.** With the shipped policy the
best achievable status is INCONCLUSIVE, because `margin_approval_status` is
`proposed_pending_owner_approval`. This is correct fail-closed behaviour and is now pinned by
`test_shipped_policy_cannot_pass_until_the_margin_is_approved`, but it means the pipeline is
end-to-end blocked on an owner signature, not on code. Raise with the owner before S10/S11.

**F-9 · LOW · contamination detection is lexical only.** Exact normalized hash plus n-gram overlap at a
0.5 threshold. Paraphrased or translated leakage is undetectable. The gate treats a clean report as
sufficient evidence, so the report's limits should be stated in the operator docs (S12).

**F-10 · LOW · the code sandbox is unexercised by this round.** `evaluation/sandbox.py` applies rlimits
and an optional network namespace, but no test in this stage runs untrusted code through it, and
`netns_available()` is environment-dependent. A reviewer should either require sandbox tests here or
move that obligation explicitly to S08, where untrusted candidate code is actually executed.

**F-11 · INFO · three defective test expectations were mine, and were corrected.** (a) `"test"` is not a
valid split — the only splits are `dev` and `holdout`. (b) `role_token(Role.EVALUATOR)` is refused by
design, which I had written as an expected success; the test now asserts the refusal, which is the
stronger property. (c) a missing `s07_tests` block. No product code was changed for any of them.

**F-1 (from S03) is RESOLVED.** The preserved-source tree was relocated from `src/llm_optimizer/vendor/` to `vendor/` at the repository root on 2026-12-22 with the owner's approval, after the parallel clone stopped. `llm_optimizer.vendor` is no longer importable and the repository-wide suite is green (352 tests, exit 0). S07 never touched that path.

## 7. Gate decision
**BLOCKED — pending independent review.** `evidence/S07/gate.json` is intentionally absent.

Against this stage's gate ("Accepted evaluation spec and evaluator fixture results; actual benchmark
performance measured later") and its mandatory coverage ("Critical failures or insufficient evidence block
promotion; equal protocol on baseline/candidate; audit report includes raw evidence"):
- All three mandatory items are covered by passing tests, and the audit report is JSON-serialisable with
  its policy digest, bootstrap settings, per-metric means, CIs and Holm-adjusted p-values.
- Evaluator fixture results exist and are reproducible; **no benchmark performance is claimed.**
- Not satisfied: the evaluation spec itself is not yet *accepted* by the owner (D-07, D-08); the change is
  uncommitted so review cannot run on the same revision; and the repository-wide suite is red from F-1.
