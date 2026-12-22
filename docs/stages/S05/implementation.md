# Stage S05 / Round 1 — Implementation

Stage: **S05 — Computation DAG, cache and idempotency**. Role: implementation (no self-approval).

## 1. Existing evidence
- Base commit `147aedb1d9a76d97bf4070f17ad078265c7effd5`; **the change is uncommitted**, so there is no
  reviewed commit hash yet.
- No prerequisite gate files (see `analysis.md` section 1). Delivered under ADR-009.
- Evidence: `evidence/S05/commands.json`, `evidence/S05/tests.json`,
  `evidence/S05/unittest-verbose.log`, all produced by `scripts/stage_evidence.py`.

## 2. Requirements and assumptions
Implements R-02, R-05, R-06, NFR-03 and FR-05 for the compute layer, under acceptance ids
S05-T01 … S05-T07. Owner decisions D-14 … D-17 remain open with conservative defaults.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing decisions are the eleven-field semantic key, the
plan-time use of upstream *keys* as input identity, and fencing tokens on every lease.

## 4. Proposed implementation
As planned. Shared files touched additively: `configs/requirements/traceability.json` (the `s05_tests`
block and S05 ids on existing requirement rows). `scripts/stage_evidence.py` was added as a new,
stage-agnostic tool rather than as ad-hoc commands, so the evidence for S03 and S05 is produced the same
way and can be regenerated.

## 5. Actual results

### Change summary (working tree, on top of `147aedb`)

| Area | Files | Lines |
|---|---|---|
| Domain | `domain/job.py` (234), `domain/dag.py` (312) | 546 |
| Ports | `ports/cache.py` (42), `ports/lease.py` (61), `ports/worker.py` (37) | 140 |
| Compute | `ledger.py` (380), `cache_store.py` (168), `singleflight.py` (143), `telemetry.py` (109), `cache_keys.py` (53), `dag.py` (38), `__init__.py` (2) | 893 |
| Tests | `tests/unit/test_s05_keys_dag.py` (281), `tests/concurrency/test_s05_singleflight.py` (474) | 755 |
| Tooling | `scripts/stage_evidence.py` | 160 |

The non-test modules were written by an earlier agent in this project and were already on disk; this
round added the two test suites, the acceptance-id mapping and the evidence tooling, and verified the
implementation against the spec's mandatory coverage.

### Commands actually executed
From `evidence/S05/commands.json` (Linux 6.8.0-138-generic, CPython 3.12.3, SQLite 3.45.1, no GPU,
`network_mode: offline`, working tree not clean):

| Command | Exit |
|---|---|
| `python3 -m unittest tests.unit.test_s05_keys_dag` | 0 |
| `python3 -m unittest tests.concurrency.test_s05_singleflight` | 0 |
| `python3 -m unittest discover -s tests -t .` | 0 (was 1 before F-1 was resolved; see section 6) |

### Tests passed / failed / skipped
**50 tests, 50 passed, 0 failed, 0 skipped**, each attributed to a declared acceptance id. The generator
asserts that the attributed total equals the runner's own count and refuses to write otherwise, so these
figures cannot drift from `evidence/S05/unittest-verbose.log`.

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S05-T01 | PASS | 21 | deterministic same-key result; eleven-field key; DAG order, cycle path, shared-ancestor dedup |
| S05-T02 | PASS | 3 | **>1 waiter gets one execution** (8 threads, 1 execution, 1 digest) |
| S05-T03 | PASS | 5 | stale worker cannot publish; tokens strictly increase; heartbeat extends |
| S05-T04 | PASS | 5 | **no incorrect cross-model/holdout reuse**; 7 invalidation dimensions; scope violation raises |
| S05-T05 | PASS | 5 | corrupt artifact rejected and recomputed, never served |
| S05-T06 | PASS | 8 | **cache-on/off fixture equivalence**; retry/exhaustion; eviction of pinned artifacts refused |
| S05-T07 | PASS | 3 | traceability and scope paths |

Notes on test method, since these are the claims a reviewer should distrust most:
- The eight-waiter test releases the winner only after the others have settled into `wait`, then asserts
  the execution list has length 1 — it counts actual `compute` entries, not a derived metric.
- Lease expiry uses an **injected clock**, so "the lease expired" is a controlled fact rather than a sleep,
  and the test cannot pass by timing luck.
- The corrupt-cache test overwrites the published blob on disk and asserts the second call both recomputed
  *and* returned different bytes, so serving the stale value would fail the assertion.
- Cache-on/off equivalence compares the digests produced by three uncached executions with three cached
  calls: same digest set, 3 executions vs 1.

### Measured metrics vs targets
| Metric | Target | Measured |
|---|---|---|
| Executions for 8 concurrent identical requests | 1 | **1** |
| Distinct digests returned to those 8 callers | 1 | **1** |
| Extra ledger attempts caused by waiting | 0 | **0** |
| Cache hit rate after one miss and one hit | 0.5 | **0.5** (`by_class.model_artifact.hit_rate`) |
| Key-invalidation dimensions covered | 11 of 11 fields | **11 of 11** |
| Suite runtime | fast | 50 tests in **1.4 s** |

## 6. Review findings and fixes
**F-5 · INFO · two defective test expectations were found and corrected, not the product code.**
(a) A dedup test expected 3 unique nodes where the correct answer is 2 — the two consumer nodes were also
identical, so the whole duplicated branch collapses. The behaviour is right; the fixture was wrong. A
second test was added to pin the full-collapse case explicitly.
(b) A telemetry assertion used key names the snapshot does not publish. Corrected to the real
`by_class` structure. Recorded because both were *my* errors during this round, and the spec forbids
presenting corrected expectations as if the code had changed.

**F-6 · LOW · `CacheClass.OPERATIONAL` extends the spec's table.** Spec section 10 does not list it; the
code documents it as an S05 extension for control nodes (resource preflight, compatibility checks). Flagged
per AGENTS.md ("if this file and the spec disagree, the spec wins; record the conflict"). A reviewer
should confirm the extension is acceptable or require its removal. It does not weaken any gate: operational
entries are ordinary optimizer-scope cache entries.

**F-7 · LOW · wall-clock lease expiry.** A backwards clock jump can expire a live lease early. Fencing
makes that safe rather than incorrect (the reclaimed worker cannot commit), but a long GPU job would be
re-run. S06 should set a realistic TTL (D-15).

**F-1 (from S03) is RESOLVED.** The preserved-source tree was relocated from
`src/llm_optimizer/vendor/` to `vendor/` at the repository root on 2026-12-22 with the owner's approval,
after the parallel clone stopped. `llm_optimizer.vendor` is no longer importable and the
repository-wide suite is green (352 tests, exit 0). S05 never touched that path.

## 7. Gate decision
**BLOCKED — pending independent review.** `evidence/S05/gate.json` is intentionally absent.

Against the spec's gate for this stage ("Cache profile, hit/miss metrics, execution counts and failure
evidence") and its mandatory coverage ("Deterministic same-key result; >1 waiter gets one execution; no
incorrect cross-model/holdout reuse; cache-on/off fixture equivalence"):
- All four mandatory items are covered by passing tests (S05-T01, S05-T02, S05-T04, S05-T06).
- Hit/miss metrics and execution counts are exposed by `ComputeTelemetry.snapshot()` and asserted, not
  described.
- Not yet satisfied: the change is **uncommitted**, so implementation and review cannot yet run on the
  same committed revision as the spec requires; the repository-wide suite is red because of F-1; and the
  prerequisite gates for S03 and S04 do not exist.
