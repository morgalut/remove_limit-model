# Stage S05 / Round 1 — Independent Review

Reviewer: reviewer 2 of 5. Reviewed revision: `889d0488c8c8f37e73570cf214744f5c81e7b113`.

## 1. Existing evidence

- Scope reviewed: `src/llm_optimizer/domain/job.py`, `src/llm_optimizer/domain/dag.py`,
  `src/llm_optimizer/infrastructure/compute/`, `src/llm_optimizer/ports/{cache,lease,worker}.py`,
  `schemas/job.json`, and S05 unit/concurrency tests.
- The current repository is clean at the reviewed commit. `evidence/S05/commands.json:10-16` instead
  records commit `a3d4e1d...` and a dirty tree; that record is historical.
- `evidence/S03/gate.json` and `evidence/S04/gate.json` are absent, as acknowledged by
  `docs/stages/S05/analysis.md:7-12`. `evidence/S05/gate.json` was absent before this review.

## 2. Requirements and assumptions

- Reviewed S05-T01 through S05-T07 against the section 10 eleven-field semantic key, deterministic
  DAG planning, singleflight, fencing, cache isolation/invalidation, integrity, eviction, telemetry,
  and the section 17 gate.
- This is local single-host compute only; GPU scheduling, worker packages, and distributed caching are
  out of scope.
- Passing synthetic fixtures prove the contracts exercised by those fixtures, not production workload
  performance or a verified GPU profile.

## 3. Technical analysis

- `SemanticKeyFields` requires all eleven fields and uses canonical SHA-256 (`src/llm_optimizer/domain/job.py:18-31,114-131`).
  `ComputeLedger` uses a unique key, transactional claim, monotonic fencing tokens, lease expiry, and
  append-only attempts/events (`src/llm_optimizer/infrastructure/compute/ledger.py:6-14,164-213`).
- `SingleFlight` publishes and verifies bytes before success and routes stale/corrupt results through
  recomputation (`src/llm_optimizer/infrastructure/compute/singleflight.py:77-135`). The targeted and
  full test reruns support the mandatory same-key, waiter, isolation, and cache-on/off claims.
- One documented spec conflict remains: `CacheClass.OPERATIONAL` is an implementation extension not
  listed in the section 10 cache-class table (`src/llm_optimizer/domain/job.py:136-147`; prior report
  `docs/stages/S05/implementation.md:91`). It does not appear to weaken the tested isolation rules,
  but it requires explicit acceptance or removal because the spec wins over an undocumented extension.

## 4. Proposed implementation

- No source correction was made. Before a PASS, record the owner decision for the operational cache
  class, regenerate evidence on the reviewed commit, and obtain independent S03/S04 gates.
- Do not enable stochastic reuse or change cache/privacy thresholds as a workaround.

## 5. Actual results

Commands actually run from the repository root, offline:

| Command | Exit | Result |
|---|---:|---|
| `python3 -m unittest tests.unit.test_s03_cas_registry tests.concurrency.test_s03_registry_concurrency tests.recovery.test_s03_recovery tests.unit.test_s04_router tests.contract.test_s04_capability_contracts tests.unit.test_s05_keys_dag tests.concurrency.test_s05_singleflight` | 0 | 167 tests passed |
| `python3 -m unittest discover -s tests -t .` | 0 | 794 tests passed |
| `git rev-parse HEAD` | 0 | `889d0488c8c8f37e73570cf214744f5c81e7b113` |
| `git status --short` | 0 | clean |

The current rerun independently covers the S05 suites; the historical S05 evidence reports 50/50
acceptance tests passing. No GPU, network, distributed cache, or destructive operation was run.

## 6. Review findings and fixes

1. **BLOCKER — S03 and S04 prerequisite gates are absent.** `docs/stages/S05/analysis.md:7-12`
   records both missing gates. Reproduction: `test -e evidence/S03/gate.json` and
   `test -e evidence/S04/gate.json` return false. Impact: S05 cannot pass the mandatory dependency
   gate, even with passing local tests. Recommendation: complete those independent reviews/gates.
   Fix: none made.

2. **HIGH — historical evidence is stale for the reviewed commit.** `evidence/S05/commands.json:10-16`
   names `a3d4e1d...` with a dirty tree, while the review observed clean `889d048...`. Reproduction:
   compare the JSON with `git rev-parse HEAD` and `git status --short`. Impact: prior logs do not
   prove the reviewed revision. The current rerun passed; regenerate the evidence before PASS.

3. **MEDIUM — owner decisions D-14 through D-17 remain open.** They are listed in
   `docs/stages/S05/analysis.md:30-36` (quota/pinning, lease timing, retry count, stochastic reuse).
   Reproduction: inspect that table. Impact: conservative defaults support the fixtures but do not
   resolve production policy. Recommendation: record decisions before downstream execution.

4. **LOW — spec conflict over `OPERATIONAL` cache class.** `src/llm_optimizer/domain/job.py:136-147`
   adds a cache class that section 10 does not enumerate. Reproduction: compare the enum with the
   spec table and the implementation report's F-6. Impact: contract ambiguity for downstream nodes;
   require explicit owner/spec disposition. Fix: none, because removing it would exceed this review's
   authorized scope.

No source defect was found that justified a scoped correction.

## 7. Gate decision

**BLOCKED.** S05-T01 through S05-T07 are supported by the current rerun, but S03/S04 prerequisite
 gates and D-14 through D-17 are unresolved; the operational cache-class conflict also needs disposition.
`next_stage_allowed` is false.
