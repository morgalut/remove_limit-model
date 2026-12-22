# Stage S05 / Round 1 — Analysis

Stage: **S05 — Computation DAG, cache and idempotency**. Prerequisites per spec: S03, S04.
Scope paths: `infrastructure/compute/`, `cache/`, `schemas/job.json`, `tests/concurrency/`.

## 1. Existing evidence
- Base commit `147aedb`; the S05 change is in the working tree and **not yet committed**.
- Prerequisite gates `evidence/S03/gate.json` and `evidence/S04/gate.json` do **not exist**. S03 and S04
  are implemented in the same working tree and their own suites pass, but neither has been through
  independent review. Delivered under ADR-009 (owner-instructed parallel delivery); recorded, not assumed.
- S05 consumes S03's and S04's contracts at the type level only (`ArtifactRef`, `ReasonCode`,
  `CacheClass`), so a change to either during review would not silently invalidate S05's results.

## 2. Requirements and assumptions
Objective: reuse exact computations across engines without stale results or duplicate jobs.

| Requirement | Why it lands in S05 |
|---|---|
| R-02 | Unique candidate work: a shared ancestor is computed once, not once per consumer |
| R-05 | Outcome quality: holdout results must never leak into the optimizer's cache |
| R-06 | Reproducibility: pinned commits, runtimes and seeds are part of the identity |
| NFR-03 | Fail-closed: corrupt or missing results are never served |
| FR-05 | Evidence: cache hit/miss and execution counts are measurable |

Acceptance ids: **S05-T01 … S05-T07** (`configs/requirements/traceability.json`, key `s05_tests`).

Out of scope: the resource scheduler and GPU memory (S06), worker processes themselves (S08), and any
network or distributed cache. All work here is local and single-host (ADR-004, ADR-006).

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-14 | Cache quota in bytes, and what gets pinned. | No default quota; `evict_to_quota` is called explicitly, pinned entries are never evicted even if the quota stays unmet. |
| D-15 | Lease TTL and heartbeat interval for long GPU jobs (hours). | 30 s TTL with heartbeat; S06 revisits for real job durations. |
| D-16 | `max_attempts` for retryable failures. | 3. |
| D-17 | Whether any stochastic operation may ever be reused in production. | Off unless a config states a rationale; the rationale is required by the type. |

## 3. Technical analysis

### The semantic key is the identity of a computation
Spec section 10 fixes **eleven** fields: operation, implementation, runtime, inputs, config, schema, seed,
policy, evaluation_protocol, authorization_scope, hardware_semantics. The implementation requires all
eleven — a missing field is an error, and `null` is an explicit value, so a key can never be computed from
a partially-specified job. `inputs` is an *ordered* sequence of digests, so swapping two inputs changes the
identity. Keys are `digest_of(canonical_json(...))`; `hash()` is never used.

The consequence that matters for correctness: **every one of the eleven fields is a cache-invalidation
dimension.** Changing the pinned implementation commit, the runtime/driver, the policy or the
authorization scope produces a different key, so a result computed under different weights, a different
runtime or a different access scope cannot be served.

### Reuse eligibility
`reuse_decision` encodes spec section 10: deterministic operations may reuse a verified result;
a stochastic operation may be reused only with a fixed seed **and** an explicit `ReusePolicy` carrying a
rationale. `ReusePolicy` refuses to exist with `allow_stochastic_reuse=True` and no rationale, so the
"documented" part is enforced by the type rather than by review.

### Plan-time identity of an upstream input
A node's output digest is unknown at plan time, so a node's key uses the *semantic keys* of its upstream
nodes as the stand-in for their outputs. This is sound exactly for reusable upstreams, where the key
determines the output. A changed ancestor therefore invalidates the whole downstream subtree, and two
structurally identical branches collapse to one.

### Singleflight, leases and fencing
`ComputeLedger` is a SQLite table keyed by semantic key. `claim` returns one of four outcomes —
`won` / `hit` / `wait` / `failed` — in a single transaction, so of N concurrent callers exactly one gets
`won`. Every claim carries a strictly increasing **fencing token**. A worker whose lease expired is
reclaimed by a newer token, and its later `commit_success` / `commit_failure` / `heartbeat` are refused
with `StaleLeaseError`. That is what stops a paused-then-resumed worker from overwriting a newer result.

Result publication is CAS-style: write to tmp, fsync, rename, then verify the digest **before** the
ledger commit, so the ledger never points at bytes that do not hash to their digest.

| Failure | Behaviour |
|---|---|
| waiter times out | `ComputeFailed(TIMEOUT)`; the winner is unaffected |
| cached bytes corrupt or missing | entry marked `corrupt`, telemetry records a stale lookup, work recomputed under a new attempt; never served |
| worker raises | recorded as a non-retryable failure with the exception type; `ComputeFailed` raised |
| retryable failure (OOM/TIMEOUT) | new attempt under the same key, bounded by `max_attempts` |
| non-retryable failure | entry stays `failed`; later callers get `failed` without re-running |
| lease expired mid-flight | reclaimed by a new token; the old worker cannot commit |

### Holdout isolation
`CacheScope.EVALUATOR` entries are private: `scope_may_read` lets the evaluator read optimizer-scope
entries but never the reverse, and both `claim` and `peek` raise `CacheScopeViolation` for an
optimizer-scope requester. Combined with `authorization_scope` being inside the key, a holdout result
cannot be reached either by key collision or by direct lookup.

### Risks
- **Clock dependence.** Lease expiry uses a wall clock; a large backwards jump could expire leases early.
  Mitigated by fencing (an early reclaim is safe — the old worker simply cannot commit) and by injecting
  the clock, which the tests exercise deterministically.
- **SQLite as the only coordinator** limits this to one host, as ADR-004 and ADR-006 intend.
- **Quota eviction counts a digest once**; two keys sharing identical bytes keep the blob alive until the
  last reference is evicted. Verified by test rather than assumed.

### Budget
CPU-only; the ledger is a single SQLite file. The S05 suite uses kilobyte payloads and an injected clock,
so no test sleeps for a lease to expire.

## 4. Proposed implementation
Files: `domain/{job,dag}.py`, `ports/{cache,lease,worker}.py`,
`infrastructure/compute/{ledger,singleflight,leases,cache_store,cache_keys,dag,telemetry}.py`,
tests in `tests/unit/test_s05_keys_dag.py` and `tests/concurrency/test_s05_singleflight.py`.

Planned commands (offline, non-destructive): the two S05 suites and the repository-wide discover run,
recorded with real exit codes in `evidence/S05/commands.json` by `scripts/stage_evidence.py`.

Rollback: new modules and new tests only; reverting the working tree to `147aedb` removes them. The
ledger schema is created by `ComputeLedger` itself and is independent of S03's `migrations/`.

## 7. Gate decision
**Analysis complete.** Implementation proceeded under ADR-009; see `implementation.md`. The gate is not
self-approved and `evidence/S05/gate.json` is deliberately absent.
