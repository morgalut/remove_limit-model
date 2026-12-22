# Stage S11 / Round 1 — Implementation

Stage: **S11 — Multi-objective experiment optimization**. Role: implementation (no self-approval).

## 1. Existing evidence
- Base commit `429ba6a`; **the change is uncommitted**, so there is no reviewed commit hash yet.
- **No prerequisite gate file exists** for S05, S06, S07 or S10 (`ls evidence/*/gate.json` → no match);
  `docs/stages/S10/` does not exist in this tree. Delivered under ADR-009. See `analysis.md` section 1.
- Evidence: `evidence/S11/{commands.json,tests.json,unittest-verbose.log}`, produced by
  `scripts/stage_evidence.py` **after** the lead merged the `s11_tests` block into
  `configs/requirements/traceability.json` (the generator reads that block and refuses to write if any
  executed test is unattributed or if the attributed total disagrees with the runner). `gate.json` is
  deliberately absent. Nothing under `evidence/S11/` other than those three files was written.
- **No model, benchmark or GPU was run.** This host has no GPU. Every metric below is a fixture input
  chosen to exercise a rule, not a measurement.

## 2. Requirements and assumptions
Implements R-02, R-03, R-05, R-06, NFR-01, NFR-03, NFR-04, NFR-05 and FR-05 for the optimizer, under
acceptance ids S11-T01 … S11-T10. Owner decisions D-07 (safety margin) remains open and keeps every
gate at best INCONCLUSIVE; D-21, D-22 and D-23 are **new** and are raised in section 6.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing properties are: a holdout measurement cannot be
constructed and the optimizer's cache scope is not configurable; a trial is reserved at its full ceiling
before it runs; and the decision is a total order over a constrained Pareto front, carried by a digest.

## 4. Proposed implementation
As planned, with one addition and one deliberate omission.

**Addition:** `configs/optimization/config.schema.json`. S11's scope allows only one new file under
`schemas/` (`experiment_report.json`), so the optimization-config schema ships inside the config
directory and is validated with the same stdlib validator. Files ending in `.schema.json` are excluded
from the config glob.

**Omission:** no production `TrialCachePort` adapter. The adapter belongs in
`infrastructure/compute/`, which is outside this stage's scope paths, so the suite wires the real S05
`ComputeLedger` + `LocalArtifactSink` + `SingleFlight` through a ~25-line adapter in the test file
instead (F-3).

No shared file was modified. `configs/requirements/traceability.json` was **not** touched;
`python3 scripts/merge_traceability.py --check` confirms the S11 declaration is internally consistent.

## 5. Actual results

### Change summary (working tree, on top of `429ba6a`)

| Area | Files | Lines |
|---|---|---|
| Application | `optimizer.py` (1083), `planner.py` (458) | 1541 |
| Schemas | `schemas/experiment_report.json` (651), `configs/optimization/config.schema.json` (244) | 895 |
| Config | `configs/optimization/conservative-v1.json` (61) | 61 |
| Tests | `tests/unit/test_s11_optimizer.py` (1032) | 1032 |
| Docs | `docs/stages/S11/{analysis.md, implementation.md, test_ids.json}` | — |

Nothing else was changed: no existing module, schema, config or test was edited.

### Commands actually executed
Linux 6.8.0-138-generic, CPython 3.12.3 (GCC 13.3.0), SQLite 3.45.1, **no GPU**, network not used,
working tree not clean (four stages are being implemented in parallel).

| Command | Exit | Result |
|---|---|---|
| `python3 -m unittest tests.unit.test_s11_optimizer` | **0** | 61 tests, 61 passed, 0 failed, 0 skipped |
| `python3 -m unittest discover -s tests -t .` | **0** | 728 tests, 0 failed |
| `python3 scripts/merge_traceability.py --check` | **0** | "no change needed"; only `s12_tests` is reported as pending, which is S12's |
| `python3 scripts/stage_evidence.py S11 tests.unit.test_s11_optimizer` | **0** | 61 tests, 0 failed, 10 acceptance ids -> `evidence/S11/` |

One honest detail about ordering: while this round was written,
`test_traceability_contains_the_s11_block` **failed**, because it asserts that
`configs/requirements/traceability.json` carries the `s11_tests` block and only the lead may write it.
The lead merged `docs/stages/S11/test_ids.json` during the round, and the test has passed since; the
figures above are the final state, re-run after the merge.

### Tests passed / failed / skipped
**61 tests: 61 passed, 0 failed, 0 skipped**, each attributed to a declared acceptance id by its class
docstring marker. The generator asserts that the attributed total equals the runner's own count and
refuses to write otherwise, so these figures cannot drift from
`evidence/S11/unittest-verbose.log`.

| ID | Status | Tests | Mandatory / reviewer coverage it answers |
|---|---|---|---|
| S11-T01 | PASS | 6 | **reproducible ordering**; bounded space; key invalidation on 8 dimensions |
| S11-T02 | PASS | 10 | **budget never overspent**; **budget cap** refuses the next trial (all 3 caps) |
| S11-T03 | PASS | 9 | **reproducible decision rule**; **Pareto tie-break**; no policy relaxation |
| S11-T04 | PASS | 5 | **no eligible candidate returns base unchanged**; **no feasible candidate** |
| S11-T05 | PASS | 5 | **holdout access denial** (three independent barriers) |
| S11-T06 | PASS | 4 | **cache-on vs cache-off on the same job DAG**; **repeated config** |
| S11-T07 | PASS | 5 | **failed trials**; retries; admission refusal; lease release |
| S11-T08 | PASS | 5 | **resume after crash**, including a crash mid-trial |
| S11-T09 | PASS | 7 | gate acceptance: experiment report with failed/skipped trials, metrics, resources |
| S11-T10 | PASS | 5 | traceability, scope paths, stdlib-only |

Reviewer-named cases from the spec, and where each is covered:

| Spec case | Test |
|---|---|
| budget cap | `test_trial_cap_refuses_the_next_trial_before_it_runs`, `test_wall_clock_cap_refuses_the_next_trial`, `test_gpu_hour_cap_refuses_the_next_trial` |
| repeated config | `test_a_repeated_configuration_is_never_executed_twice` |
| no feasible candidate | `test_every_candidate_infeasible_keeps_the_base` (+ pruned / failed / empty variants) |
| failed trials | `test_a_non_retryable_failure_ends_the_trial_and_is_still_charged`, `test_a_transient_failure_is_retried_up_to_the_attempt_budget` |
| resume after crash | `test_a_crashed_run_resumes_to_the_identical_decision`, `test_a_crash_inside_a_trial_charges_the_reservation_once_and_does_not_re_run_it` |
| reproducible ordering | `test_enumeration_is_independent_of_registration_order`, `test_front_and_ranking_do_not_depend_on_input_order` |
| Pareto tie-break | `test_tie_break_is_total_and_documented`, `test_equal_vectors_both_stay_on_the_front` |
| holdout access denial | `test_a_holdout_measurement_cannot_be_constructed`, `test_a_holdout_scorecard_handed_to_the_optimizer_is_refused`, `test_the_optimizer_cannot_read_an_evaluator_private_cache_entry` |
| cache-on/off on the same DAG | `test_cache_on_and_off_agree_on_the_decision` |

Notes on test method, since these are the claims a reviewer should distrust most:
- The **holdout-denial** test seals an evaluator-scope entry under exactly the key the optimizer will
  look up, then runs the optimizer: the `CacheScopeViolation` comes from the shipped S05 ledger
  (`ComputeLedger.peek` → `scope_may_read`), not from a test double. The test also asserts by
  reflection that `DeterministicOptimizer.__init__` has no `scope` or `requester_scope` parameter, so
  the barrier cannot be configured away.
- The **budget-cap** tests count executor calls, not a derived metric: the refused trial must never
  appear in `executor.calls`. `test_the_executor_is_handed_its_ceiling_not_a_hint` asserts the ceiling
  the executor receives equals the reservation, which is what makes an overspend a *port contract
  violation* rather than an accounting hole.
- The **cache** comparison runs the same plan three times: once with no cache (4 executions), once to
  warm the real CAS (4 executions), once against the warm cache (**0** executions). All three produce
  the same decision digest.
- The **resume** test persists the state as canonical JSON after two trials, rebuilds a fresh optimizer
  and executor from it, and asserts the second executor is called exactly twice and the final decision
  digest equals the uninterrupted run's.
- **Resource refusal** uses the real `ResourceScheduler` against a fixture 16 GiB GPU with a 64 GiB ask,
  so the refusal reasons (`request_exceeds_cap`) are the scheduler's own words.

### Measured metrics vs targets
All figures come from fixtures, not benchmarks.

| Metric | Target | Measured |
|---|---|---|
| Executions, 4 configs, cache off | 4 | **4** |
| Executions, same DAG against a warm cache | 0 | **0** (`cache_hits` 4) |
| Decision digest, cache on vs cache off | identical | **identical** |
| Decision digest, two independent runs | identical | **identical** |
| Decision digest, crashed+resumed vs uninterrupted | identical | **identical** |
| Wall seconds charged for a fully cached run | 0 | **0.0** |
| Spend vs cap across 4 budget fixtures | ≤ cap | **≤ cap** in all four (trials, wall, GPU-hours) |
| Trial refused by `max_trials=2` out of 4 configs | refused before execution | **refused**, 2 executor calls |
| Executor overrunning a 100 s ceiling by 100× | charge ≤ ceiling | **100.0 s charged**, run stopped |
| Admission refusals, 64 GiB ask on a 16 GiB fixture GPU | 4 of 4, nothing charged | **4**, `trials_committed` 0 |
| Active leases after the run | 0 | **0** |
| Key-invalidation dimensions covered | 8 reuse-relevant | **8 of 8** |
| Report schema errors | 0 | **0** |
| Suite runtime | fast | 61 tests in **0.48 s** |
| GPU figures claimed | none | **none** (`resource_usage.gpu_measured` is `false`) |

## 6. Review findings and fixes

**F-1 · MEDIUM · the screening statistic is not the gate statistic (new decision D-21).** Pruning and
ranking use a plain dev ratio (`quality_retention`, `harm_rate_delta_pp`) supplied by the executor,
while the S07 gate decides with paired bootstrap confidence intervals and Holm correction. A candidate
can therefore be ranked first here and come out INCONCLUSIVE at the gate. The module docstring and the
`TrialObservation` docstring say so explicitly, and pruning is structurally forbidden from being
stricter than the gate, so nothing *acceptable* is discarded — but the optimizer can still waste its
whole budget on candidates the gate will not accept. A reviewer should decide whether S11 must consume
`MetricDecision`s from S07 instead. I did not do that in this round because it would pull the evaluator
into the optimizer's dependency set, which is exactly the coupling S07 was built to avoid.

**F-2 · MEDIUM · the semantic key cannot distinguish provider revisions yet (new decision D-23).** The
shipped config pins `implementation: "trl-peft@unpinned"`, matching the existing capability contracts.
Until a provider commit is pinned, two runs against different provider revisions share a cache entry.
The key *structure* is correct (S11-T01 proves a changed `implementation` invalidates the entry); the
*value* is a placeholder inherited from S02/S04. A reviewer should treat any cache reuse across a
provider upgrade as unsound until the pin exists.

**F-3 · MEDIUM · there is no production cache adapter.** `TrialCachePort` is satisfied in the test by
`LedgerTrialCache`, which wires the real S05 ledger and CAS. Shipping the adapter would mean writing
`infrastructure/compute/`, outside this stage's scope paths. Until S12 wires it, the cache-reuse
behaviour is proven against the real contracts but is not reachable from any shipped entry point.

**F-4 · LOW · `max_trials` counts executed trials, not configurations (new decision D-22).** A cache hit
and a deduplicated repeat are not charged and do not consume a trial slot, which is the behaviour a
reader probably wants but is not what the spec's wording says. The search still terminates because the
space is finite. Flagged per AGENTS.md ("if this file and the spec disagree, the spec wins").

**F-5 · LOW · a crash mid-trial charges the full ceiling.** If a run dies between `reserve` and
`settle`, the resumed run cannot know what the dead trial consumed, so it charges the whole reservation
and records the trial as FAILED/`CANCELLED` without re-running it. That is deliberately pessimistic: it
can waste budget, but it cannot spend it twice. Pinned by
`test_a_crash_inside_a_trial_charges_the_reservation_once_and_does_not_re_run_it`.

**F-6 · LOW · a budget refusal stops the whole run.** The rule is greedy and in-order: the first
configuration that does not fit ends the search, even though a later, cheaper configuration might have
fitted. This keeps the decision reproducible (no dependence on cost ordering) and keeps every untried
configuration visible in the report as `not_attempted`, but it is a real loss of search efficiency that
a reviewer may want replaced with "skip and continue while any remaining trial could fit".

**F-7 · LOW · `decide()` invents a plan digest when none is given.** Calling `decide(state)` without a
plan builds a default plan with `goals=(EVALUATE,)` purely to have a digest to pin. The digest is then
not the digest of the plan the operator actually approved. Callers should pass `plan=`; the planner now
also refuses a plan whose `baseline_id` is not the run's baseline.

**F-8 · INFO · two defective test expectations were mine and were corrected, not the product code.**
(a) A candidate at 0.995 retention was written as "infeasible" against a 0.99 floor — it is feasible and
is correctly excluded as *dominated* instead; the fixture now uses 0.98. (b) A `dominated_by` assertion
expected a single dominator where the candidate is in fact dominated by two, and the reasons list both.
Recorded because the spec forbids presenting corrected expectations as if the code had changed.

**F-9 · INFO · `evidence/S11/` was written although the task's scope list omitted it.** AGENTS.md
("Stage deliverables") and the spec's own S11 deliverable paths both require `evidence/SXX/` for this
stage, and only `gate.json` is reserved for the reviewer, so `commands.json`, `tests.json` and the raw
log were generated with the project's own tool. If the lead produces stage evidence centrally, as it now
does for traceability, these three files should be regenerated there and deleted here.

## 7. Gate decision
**BLOCKED — pending independent review.** `evidence/S11/gate.json` is intentionally absent.

Against this stage's mandatory coverage ("Budget never overspent in fixture; reproducible decision
rule; no eligible candidate returns base unchanged") and its gate ("Experiment report including
failed/skipped trials, metrics and resource usage"):
- All three mandatory items are covered by passing tests (S11-T02, S11-T01/S11-T03, S11-T04), and in
  each case by an assertion over observable behaviour — executor call counts, digests, decision kind —
  rather than over a self-reported field.
- The experiment report exists, validates against `schemas/experiment_report.json`, and was asserted to
  contain a completed, a pruned, a failed and a skipped trial in one run, each with its reasons, its
  metrics, its budget accounting and its resource usage.
- The repository-wide suite is green: **728 tests, exit 0.**
- Not satisfied: the change is **uncommitted**, so implementation and review cannot run on the same
  revision; no prerequisite gate exists for S05, S06, S07 or S10; there is no production cache adapter
  (F-3) and no pinned provider revision (F-2), so cache reuse is proven against the real S05 contracts
  but is not reachable from a shipped entry point; and owner decisions D-07, D-21, D-22 and D-23 are
  open. **No benchmark, GPU or model performance is claimed anywhere.**
