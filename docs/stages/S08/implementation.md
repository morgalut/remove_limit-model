# Stage S08 / Round 1 — Implementation (reconstructed)

This report is reconstructed by the independent reviewer from commit `9ea28e8`, actual source,
tests, checked-in evidence, and current test execution. Claude’s implementation report was not
present. No implementation claim below exceeds observed files or commands.

## 1. Existing evidence

The implementation commit is `9ea28e8`; review was run at current HEAD
`889d0488c8f37e73570cf214744f5c81e7b113`. Relevant files are the candidate domain and
orchestration, training adapter, worker package, schemas, dataset specs, and S08 integration
tests. The repository is not treated as a clean working tree because unrelated untracked
evidence exists.

## 2. Requirements and assumptions

The code targets S08-T01–S08-T06 and preserves the core/worker boundary. A fake subprocess is
acceptable as contract evidence; it is not evidence that a real PEFT/TRL/Unsloth provider or
licensed training corpus is available.

## 3. Technical analysis

The observed path validates the candidate spec before worker launch, refuses policy-invalid
requests, runs the worker in a bounded subprocess, verifies the base digest, registers a new
artifact with lineage, and writes an evidence report. Retry is limited to retryable OOM/TIMEOUT
classes. The real worker preflight returns `OFFLINE_MISSING_DEP` when torch is unavailable and
does not pretend to train.

## 4. Proposed implementation

The implementation consists of immutable candidate contracts, generation orchestration, a
subprocess training adapter, the training worker entry point, worker/result schemas, six
unacquired dataset specifications, and integration tests. No unrelated source path was changed
by this reconstruction.

## 5. Actual results

Commands actually run:

| Command | Exit | Result |
|---|---:|---|
| `python3 -m unittest tests.performance.test_s06_scheduler tests.unit.test_s07_evaluation_gate tests.integration.test_s08_candidates` | 0 | 131 tests, OK |
| `python3 -m unittest discover -s tests -t .` | 0 | 794 tests, OK |
| `git rev-parse HEAD` | 0 | `889d0488c8f...` |

The checked-in S08 evidence attributes 41 tests to S08-T01–S08-T06, all passing, including
fake-worker end-to-end generation and real-worker refusal checks. The evidence also records no
GPU and offline mode. No real candidate training artifact from a supported heavy provider was
observed.

## 6. Review findings and fixes

* **HIGH — environment/data blocker:** the real worker is dependency/hardware blocked and all
  dataset specs are unacquired. Therefore the required supported candidate workflow is proven
  only with a fake worker, not with real training or approved data.
* **MEDIUM — prerequisite blocker:** S08 depends on S04, S06, and S07, but this repository has
  no independent gate files for those prerequisites at review time. The S08 contract tests do
  not waive that prerequisite condition.
* **LOW — evidence freshness:** checked-in evidence was generated at an older commit; this
  report records the current live commands separately.

No scoped code fix was made because the blockers require hardware, dependencies, data/license
decisions, or prerequisite approvals rather than a demonstrated code defect.

## 7. Gate decision

**BLOCKED pending independent review and real-provider prerequisites.** The contract suite is
green, lineage/evidence/base immutability are covered, and refusal behavior is honest. A real
supported training workflow and candidate catalog per distinct engine are not observed.
