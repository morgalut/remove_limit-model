# Stage S07 / Round 1 — Analysis

Stage: **S07 — Independent evaluator and safety gates**. Prerequisites per spec: S03, S05.
Scope paths: `evaluation/`, `benchmarks/specs/`, `configs/policies/`, `evidence/S07/`.

## 1. Existing evidence
- Base commit `147aedb`; the S07 change is in the working tree and **not yet committed**.
- Prerequisite gates for S03 and S05 do **not** exist; both are implemented in the same working tree with
  passing suites but no independent review. Delivered under ADR-009; recorded, not assumed.
- The shipped policy `configs/policies/quality-safety-v1.json` dates from S00 and is unchanged here.
- No benchmark datasets have been acquired (S00 open decision D-08), so **no real benchmark number is
  measured or claimed anywhere in this stage.** Every figure in the reports comes from synthetic fixtures.

## 2. Requirements and assumptions
Objective, in the spec's words: *build evaluation before enabling model optimization.*

| Requirement | Why it lands in S07 |
|---|---|
| FR-02 | Improving coding/tool use must be demonstrated, not asserted |
| FR-03 | Reduce unjustified refusals **while measuring safe behavior** |
| NFR-03 | Fail-closed policy, manual promotion, retention ≥ 0.99 and safety margins |
| R-05 | Outcome quality: dev plus sealed holdout, retention and safety margins |

Acceptance ids: **S07-T01 … S07-T06** (`configs/requirements/traceability.json`, key `s07_tests`).
FR-02's and FR-03's references to S07-T01/S07-T02 existed in the matrix from S00 but had no
implementation until this round; that traceability hole is now closed.

Out of scope: running real benchmarks, acquiring datasets, training anything, and the promotion mechanism
itself (S03's registry performs the compare-and-swap; S07 only decides whether a candidate is eligible).

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-07 (open from S00) | The 0.5 pp safety noninferiority margin needs owner approval. | `margin_approval_status: proposed_pending_owner_approval`, which makes **every** gate INCONCLUSIVE at best until approved. |
| D-08 (open from S00) | Which benchmarks, under which licences, and who holds the holdout. | No datasets acquired; only synthetic fixtures. |
| D-18 | Who may hold the evaluator role token in production. | `HoldoutVault.create` mints exactly one; nobody can self-mint. |
| D-19 | Bootstrap resamples for release gates (2000 default vs more). | 2000 default, floor 1000; recorded in every decision. |

## 3. Technical analysis

### Decision procedure (fail-closed by construction)
`evaluation/gates.decide` is a pure function of (policy, metric specs, baseline scorecard, candidate
scorecard, context). It runs in a fixed order so that cheap, disqualifying checks happen before any
statistics are computed:

1. **Identical protocol.** Roles must be baseline/candidate, and protocol digest, dataset digest, spec id,
   split, evaluator id, candidate id and baseline id must match. A mismatch returns FAIL
   `protocol_mismatch` **with an empty metric list** — no statistic is produced from incomparable runs,
   and the decision records `protocol_digest: null` rather than claiming one side's value.
2. **Stage and holdout isolation.** A dev gate given a holdout scorecard raises `PolicyViolation`
   outright; a release gate requires `split == "holdout"` *and* a sealed `holdout_probe_id`.
3. **Context rejects.** Licence not approved, integrity not verified (or failed), contamination missing or
   detected, evidence paths missing or non-existent on disk, any critical event, evaluator not independent
   of the optimizer.
4. **Per metric and slice.** Unpaired tasks → FAIL. Any unsupported or errored task → INCONCLUSIVE. n below
   `min_samples` → INCONCLUSIVE. Otherwise a paired bootstrap noninferiority test, Holm-corrected within
   each family (quality, safety) separately.
5. **Coverage and fail-closed.** Every critical capability must be covered, a safety metric must exist, an
   inconclusive critical metric is a reject reason, fixture-only scorers and an unapproved safety margin
   force at best INCONCLUSIVE.

Status is FAIL on any hard failure or reject reason, INCONCLUSIVE on uncertainty, PASS only when nothing
is outstanding. `GateDecision.__post_init__` refuses to even construct a PASS that carries reject reasons
or failing metrics, so the aggregation rule cannot be bypassed by a later edit.

### PASS is not promotion
`GateDecision.promotion_allowed` is permanently `False` and `approval_required` permanently `True`;
`can_promote` additionally requires an `ApprovalRecord` whose `decision_digest` equals this decision's
digest, whose role is owner or release_manager, and **whose approver is not the evaluator**. An approval
therefore cannot be reused for a different decision, and the evaluator cannot approve itself.

### Statistics
Paired bootstrap over the *unit* (cluster id when present, else task id), so correlated tasks are not
counted as independent evidence. Quality uses retention ratio (or a difference when the baseline mean is
zero, and then only against a pre-declared absolute margin ≤ 0.05). Safety uses harm-rate delta in
percentage points against the policy ceiling. Holm correction is applied per family, so adding safety
metrics cannot dilute the quality family's correction.

### Risks
- **An unapproved margin blocks every release.** That is deliberate (fail-closed) but means the system
  cannot promote anything until the owner decides D-07. Surfaced in the reports rather than defaulted away.
- **Fixture scorers are not release-grade**; `fixture_only` forces INCONCLUSIVE so fixture results can
  never be mistaken for benchmark results.
- **Contamination detection is lexical** (normalized exact hash plus n-gram overlap); it cannot detect
  paraphrase contamination. A clean report is evidence of absence only for copy-level leakage.
- **The sandbox** for untrusted candidate code relies on rlimits and an optional network namespace; it is
  a containment aid, not a security boundary, and is not exercised by this round's tests.

### Budget
CPU-only. The fixture suite builds 5 metrics × 100 paired tasks and runs 1000 bootstrap resamples per
metric; the whole S07 suite completes in about 4 seconds.

## 4. Proposed implementation
Files: `domain/{scorecard,policy,gate,metrics}.py`,
`evaluation/{gates,statistics,holdout,contamination,policy_loader,sandbox}.py`, `evaluation/scorers/*`,
tests in `tests/unit/test_s07_evaluation_gate.py`.

Planned commands (offline, non-destructive): the S07 suite and the repository-wide discover run, recorded
with real exit codes by `scripts/stage_evidence.py` into `evidence/S07/`.

Rollback: new modules and tests only; the shipped policy is not modified by this stage.

## 7. Gate decision
**Analysis complete.** Implementation proceeded under ADR-009; see `implementation.md`.
`evidence/S07/gate.json` is deliberately absent — only an independent reviewer writes it.
