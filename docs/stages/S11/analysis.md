# Stage S11 / Round 1 — Analysis

Stage: **S11 — Multi-objective experiment optimization**. Prerequisites per spec: S05, S06, S07, S10.
Scope paths: `application/planner.py`, `application/optimizer.py`, `configs/optimization/`,
`evidence/S11/` (plus `schemas/experiment_report.json` and `tests/unit/test_s11_optimizer.py` as new
files agreed for this round).

## 1. Existing evidence
- Base commit `429ba6a` ("tooling: central traceability merger for parallel stage agents"). The S11
  change is in the working tree and **not yet committed**, so there is no reviewed revision yet.
- **No prerequisite gate exists.** `evidence/*/gate.json` is absent for every stage, S05, S06, S07 and
  S10 included (`ls evidence/*/gate.json` → no match). S10 is being built in a parallel session in the
  same working tree; `docs/stages/S10/` does not exist yet. S11 therefore depends on code that has
  passing suites but no independent review. Delivered under ADR-009; recorded, not assumed.
- Four stages (S09, S11, S13, S14) were implemented concurrently in this tree, and the shared
  traceability matrix is merged centrally by the lead (`scripts/merge_traceability.py`), so each stage's
  own traceability test failed until that merge ran. It ran during this round; the suite is green again.
- Reusable, already on disk and relied on here: `domain/{canonical,errors,job,experiments,objective,
  policy,resources,scorecard,gate}.py`, `infrastructure/compute/{ledger,cache_store,singleflight}.py`
  (S05), `infrastructure/memory/scheduler.py` (S06), `evaluation/{gates,holdout,policy_loader}.py` (S07).
- **Nothing in this stage runs a model, a benchmark or a GPU.** This host has no GPU
  (`ResourceScheduler.gpu_validation_status()` returns `blocked_no_device`), no benchmark dataset has
  been acquired (open decision D-08), and the shipped acceptance policy still carries
  `margin_approval_status: proposed_pending_owner_approval` (D-07). Every number in this stage's tests
  is a fixture input chosen to exercise a rule.

## 2. Requirements and assumptions
Objective, in the spec's words: *optimize allocation, budget and selection without benchmark leakage.*

| Requirement | Why it lands in S11 |
|---|---|
| R-02 | Unique candidate work: a trial is identified by the eleven-field S05 semantic key |
| R-03 | Allocation goes through S06 admission; no trial runs on an unknown estimate |
| R-05 | Selection must use dev evidence only; the sealed holdout stays the evaluator's |
| R-06 | The chosen plan and its ordering must be byte-identical across runs |
| NFR-03 | Fail closed: the trial that would exceed a cap is refused, not clipped afterwards |
| NFR-05 | The experiment report is a machine-readable contract that validates |
| FR-05 | The report is the evidence a reviewer and a later rollback need |

Acceptance ids **S11-T01 … S11-T10** (declared in `test_ids.json`).

Explicitly **excluded** from this stage:
- Promotion. A `PlanDecision` is a proposal; promotion needs an S07 `GateDecision` plus a human approval
  bound to its digest (`domain.gate.can_promote`). Nothing here can produce or stand in for either.
- Statistical inference. The paired bootstrap, Holm correction and confidence intervals are S07's and
  are not reimplemented. The optimizer screens on plain dev ratios and says so.
- Any change to `configs/policies/`. The optimizer's constraints are checked *against* the policy and
  may only be tighter.
- Real resource measurement. Costs come from the executor port; no peak is measured here.

### Unknowns requiring an owner decision
- **D-07 (still open)** keeps every gate at best INCONCLUSIVE, so even a selected candidate cannot be
  promoted. S11 is therefore exercisable end-to-end but not *useful* end-to-end until D-07 is decided.
- **New: the screening statistic.** Pruning and ordering use a plain dev ratio, while the gate uses a
  bootstrap CI. A candidate can be ranked first on the screening statistic and still be INCONCLUSIVE at
  the gate. Whether that divergence is acceptable, or whether the optimizer must consume S07's
  per-metric decisions instead, is an owner decision (recorded as **D-21** in `implementation.md`, F-1).
- **New: `max_trials` counts executed trials, not configurations.** A cache hit costs nothing and is not
  charged. That is the behaviour a reviewer should either confirm or reject (**D-22**).
- `implementation` in the shipped config is `trl-peft@unpinned`, matching the existing capability
  contracts. Until a provider commit is pinned (S02/S04), the semantic key cannot distinguish provider
  revisions (**D-23**, raised as F-2).

## 3. Technical analysis

### Optuna versus deterministic bounded search
The spec allows "Optuna **or** deterministic bounded search". AGENTS.md rule 1 forbids any third-party
import in core. Optuna is in the catalog on the `preferred` track, but as preserved source only:
`manifests/repositories/catalog.json` records it `executable: false` with `license_decision: pending`,
and its capability contract `configs/capabilities/search.optuna.json` is `PROPOSED` /
`disabled_until_verified` with an empty `allowed_objectives`. So it may not be imported into core, and
it could not legally or operationally be executed today even out of process.
The deterministic bounded search is therefore the only option that satisfies both documents, and it is
also the stronger one for this stage's mandatory coverage: a reproducible decision rule is an assertion
about a total order, which a TPE sampler would only ever satisfy by seeding luck. An Optuna study can
later propose configurations from **out of process** (a `worker-packages/search` adapter emitting
`TrialRequest`-shaped work); the core would still own budget, admission, pruning and selection. No code
in this stage imports it, and `S11-T10` asserts that by reading the two module sources.

### Search space, objectives and hard constraints
- **Space**: a finite grid. Parameters are stored sorted by name and enumerated in odometer order, so
  registration order cannot move a configuration. `max_configurations` bounds the grid; a larger space
  raises `SearchSpaceTooLarge` at construction, so an unbounded search is not representable.
- **Objectives** (optimized, traded off): quality retention ↑, harm-rate delta ↓, cost units ↓.
- **Hard constraints** (never traded off): `min_quality_retention`, `max_harm_rate_delta_pp`,
  `max_cost_units`, `min_dev_units`. They are checked *before* domination, so an infeasible candidate
  can never reach the front by being cheap.
- **Anti-relaxation**: `OptimizationConstraints.assert_not_relaxed(policy)` refuses constraints weaker
  than the acceptance policy, and the config schema repeats the spec's floors (`min_quality_retention`
  ≥ 0.99, `max_harm_rate_delta_pp` ≤ 0.5). Two independent barriers, as in S07's policy loader.
- **Pruning may not be stricter than the gate**: `min_dev_quality_retention ≤ min_quality_retention`
  and `max_dev_harm_rate_delta_pp ≥ max_harm_rate_delta_pp` are enforced in `OptimizationConfig`, so
  early pruning can never discard a candidate the gate would have accepted.

### Budget units and stopping criteria
Budget reuses `domain.experiments.RunBudget` (`max_trials`, `max_wall_seconds`, `max_gpu_hours`,
`max_attempts_per_trial`). Accounting is in **integer milli-units, rounded up** at the boundary, so
float representation can never create budget. A trial is *reserved* at its full ceiling before it runs
and *settled* with its actual cost afterwards; `reserve` refuses the trial that would exceed any cap and
names every cap it would exceed. Spend plus outstanding reservations is re-asserted against the caps
after every mutation, so an overspend is an `InvariantViolation` rather than a number in a report.

Stopping criteria, in order: search space exhausted · budget refusal (stops the run; the refused trial
and every untried configuration are reported as skipped) · an executor that exceeded its ceiling (a port
contract violation: the ceiling is charged and the run stops). A resource refusal does **not** stop the
run, because a cheaper configuration may still be admissible.

### Leakage: why it is structural, not documented
Three independent barriers, each testable:
1. `TrialObservation` refuses any split but `dev`, so a holdout measurement cannot be *constructed*.
   `CandidateMetrics` and `PruningRules` repeat the check on the selection side.
2. `DeterministicOptimizer.REQUESTER_SCOPE` is a class constant, `CacheScope.OPTIMIZER`; there is no
   constructor argument for it. Reading an evaluator-private key therefore raises `CacheScopeViolation`
   in the *shipped* S05 ledger, not in a test double.
3. `assert_dev_only` refuses any non-dev `ScoreCard` handed to the planner, before it is read.

### Seeds and reuse
The seed is part of the semantic key, so two seeds are two cache entries. Trial results are reused only
under the full eleven-field key, which means a changed base digest, config, policy, protocol, provider,
runtime or hardware semantics all miss. Reuse of a stochastic result still needs S05's `ReusePolicy`;
the optimizer does not weaken that.

### Risks and failure cases considered
| Failure case | Handling |
|---|---|
| Next trial would exceed a cap | Refused before it runs; reported as skipped with the cap named |
| Executor ignores its ceiling | Ceiling charged, trial failed, run stopped (`executor_exceeded_reservation`) |
| Crash between reserve and settle | On resume the reservation is settled in full and the trial is failed, never re-run |
| Repeated configuration | Deduplicated by digest; recorded as `duplicate_config`, costs nothing |
| No feasible candidate | Explicit `KEEP_BASE` decision with a reason per exclusion |
| Resources refused | That one trial is skipped with the scheduler's reasons; the search continues |
| Transient worker failure | Retried through `Trial.retry`, which allows only OOM/TIMEOUT and enforces the attempt budget |
| Corrupt/foreign cache payload | Refused (`InvariantViolation`), never screened |
| Holdout scorecard handed in | Refused at ingestion |

### Resources
Core only: no GPU, no network, no new dependency. The suite creates SQLite ledgers and CAS directories
in a temporary directory and runs in well under a second.

## 4. Proposed implementation
Files: `application/optimizer.py` (search space, budget ledger, dev observations, ports, config
loading, trial records, resumable state, `DeterministicOptimizer`), `application/planner.py`
(constraints, Pareto front, tie-break, `PlanDecision`, `ExperimentPlanner`, experiment report),
`configs/optimization/{config.schema.json,conservative-v1.json}`, `schemas/experiment_report.json`,
`tests/unit/test_s11_optimizer.py`, `docs/stages/S11/{analysis,implementation,test_ids}`.

No shared file is modified: `configs/requirements/traceability.json` is merged by the lead from
`docs/stages/S11/test_ids.json`, and `cli/main.py` is untouched because S11 exposes no command yet
(S12 owns the CLI surface).

Planned commands (offline, non-destructive): `python3 -m unittest tests.unit.test_s11_optimizer`,
`python3 -m unittest discover -s tests -t .`, `python3 scripts/merge_traceability.py --check`.

Rollback: new files only, plus no behaviour change to any existing module — deleting the five new files
restores the previous state exactly.

## 7. Gate decision
**Analysis complete.** Implementation proceeded under ADR-009; see `implementation.md`.
`evidence/S11/gate.json` is deliberately absent — only an independent reviewer writes it.
