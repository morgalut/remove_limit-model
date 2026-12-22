# Stage S10 / Round 1 — Analysis

Stage: **S10 — Fusion engine and selection**. Prerequisites per spec: S07, S09.
Scope paths: `infrastructure/adapters/mergekit/`, `application/select_fusion.py`, `tests/integration/`.

## 1. Existing evidence
- Base commit `429ba6a`, built in two parts: `f15b46e` (worker, bridge, oracle) and this round
  (planning and selection, once S09 landed).
- Prerequisite gates `evidence/S07/gate.json` and `evidence/S09/gate.json` do **not** exist. Both
  stages have passing suites in this tree (S07: 51 tests; S09: 85) but neither has been independently
  reviewed. Delivered under ADR-009; recorded, not assumed.
- S09's compatibility types are consumed directly — `CompatibilityMatrix`, `CompatibilityVerdict`,
  `conflict_report` — so S10 inherits S09's open decisions (quantised deltas refused, tying
  verification required-but-unimplemented, fp32 promotion).
- **No merge has ever been executed.** No GPU (D-02) and no wheelhouse (D-21) exist here, so
  `worker-packages/fusion/` is `NOT_RUN`. Every figure in this stage comes from pure-Python fixtures.

## 2. Requirements and assumptions
Objective: *test compatible combinations using existing merge engines; retain best valid result.*

| Requirement | Why it lands in S10 |
|---|---|
| FR-04 | Merge compatible weights/adapters |
| R-04 | Weight integrity: merge smoke, non-finite rejection |
| R-05 | Outcome quality: dev selection, sealed holdout confirmation |
| NFR-01 | Core imports no merge engine |
| NFR-03 | Fail-closed; manual promotion |
| FR-05 | Version management, rollback, evidence |

Acceptance ids: **S10-T01 … S10-T07**.

Out of scope: training candidates (S08), computing the deltas themselves (S09), and the experiment
budget that decides *how many* fusions to try (S11).

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-S10-1 | The preregistered comparison margin — how much must a fusion beat the best standalone candidate by? | `min_improvement` is caller-supplied with a 0.0 default and no shipped config; a negative margin is refused outright because it would reward regression. A real margin belongs in `configs/policies/`. |
| D-S10-2 | Which strategies may be attempted for which zone? | All five are *supported* by the adapter, but every merge capability ships `disabled_until_verified`, so none is reachable today (D-24). |
| D-S10-3 | Default weights per participant. | Equal weights (1.0 each, normalised). Weight search is S11's job, not S10's. |
| D-S09-4 (inherited) | Reconstruction tolerance for approximate deltas. | None shipped; S10 does not select on reconstruction quality, so it does not need one yet. |

## 3. Technical analysis

### Two things the spec is emphatic about, both encoded in types
1. **Do not force a merge.** `SelectionDecision` has an `Outcome` of `fused`, `no_merge` or `blocked`,
   and a `no_merge` outcome *must* carry a `NoMergeReason` or it cannot be constructed. There is no
   code path that returns "the best of a bad set": if nothing is feasible, nothing passed its dev
   gate, or nothing beats the registered margin, the result is `no_merge` with the reason named.
2. **Seal the final holdout until selection.** `select()` raises `PolicyViolation` if handed a gate
   whose stage is not `dev`. The holdout is reached only through `confirm_on_holdout`, which requires
   a release-stage gate and runs *after* a winner exists. The holdout can therefore confirm a
   selection or block it, but it can never choose it.

### Preregistration, and why ordering is the whole point
`ComparisonRule` is hashed into a `comparison_digest` that every decision records. A rule adjusted
after seeing scores produces a different digest, so "we always meant this threshold" is not a claim a
reviewer has to take on trust. Two properties are structural rather than configurable:
`require_no_safety_regression=False` raises `PolicyViolation`, and `min_improvement < 0` raises
`InvariantViolation`.

### Why there is exactly one in-core merge implementation
The spec says *do not implement a second unsupported merging backend*, and the reviewer asks for an
*exact linear oracle*. Those pull in opposite directions, so the line drawn here is: the worker
delegates every strategy to the pinned upstream engine, and core carries a closed-form **linear**
oracle used only to verify. `ORACLE_STRATEGIES == {"linear"}` and a test asserts it, so the oracle
cannot quietly grow into a backend. The reason linear is the right one to verify is that it has a
closed form — a weighted sum — so an engine's output can be checked independently. Slerp, ties and
dare are approximations with tunable sparsification; reimplementing them would mean inventing a
second answer and then arguing about which is right.

### Trust boundary at the worker
A worker is not trusted to self-report success. The bridge independently refuses a result that:
claims OK with no output path; writes outside its `output_dir`; names an output that does not exist;
returns an unknown reason code; or reports non-finite tensors while still saying OK. That last case
matters most — a merge that produced NaNs is an integrity failure, not a candidate.

### Risks
- **Fixtures are float lists, not tensors.** Every S10 result is about orchestration and arithmetic,
  not about real safetensors shards. The first real merge will exercise code no test here has.
- **The oracle verifies only linear.** A wrong slerp/ties/dare result would be caught only by the
  non-finite check and the dev gate, not by arithmetic.
- **Selection consumes gate decisions it does not compute.** If S07's gate is wrong, S10 selects on
  wrong input and would not know.
- **Weights are fixed at 1.0.** Any claim that a fusion is "best" is therefore only over strategies
  and participant sets, not over the weight space.

### Budget
CPU-only; the suite runs in under two seconds. The real merges it plans would need the GPU profile
and the wheelhouse that do not exist here.

## 4. Proposed implementation
`worker-packages/fusion/run_merge.py`, `infrastructure/adapters/mergekit.py`,
`application/select_fusion.py`, tests in `tests/integration/test_s10_fusion.py`.

Planned commands (offline, non-destructive): the S10 suite and the repository-wide discover run.

Rollback: new modules and tests only. Selection never moves the registry pointer, so there is nothing
to roll back in the registry — promotion is a separate approved compare-and-swap (S03).

## 7. Gate decision
**Analysis complete.** See `implementation.md`. `evidence/S10/gate.json` is deliberately absent.
