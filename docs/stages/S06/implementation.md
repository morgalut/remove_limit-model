# Stage S06 / Round 1 — Implementation

Stage: **S06 — Resource scheduler and memory engine**. Role: implementation.

## 1. Existing evidence
- Base commit `a3accca`; this round's change is in the working tree.
- No prerequisite gate files for S02, S03 or S05. Delivered under ADR-009.
- Evidence: `evidence/S06/commands.json`, `evidence/S06/tests.json`,
  `evidence/S06/unittest-verbose.log`.
- **No GPU exists on this host and none was simulated as working.** Device inventories in the tests are
  explicit fixtures; the scheduler's own `gpu_validation_status()` returns a blocked status.

## 2. Requirements and assumptions
Implements R-03, R-02 and NFR-05 for the scheduler and memory engine, under acceptance ids
S06-T01 … S06-T06. Owner decisions D-02, D-15, D-26 and D-27 remain open.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing decisions are: overcommit is unrepresentable in the policy
type, an unknown estimate is refused, admission is one immediate transaction, and the KV key digests the
weights and adapter.

## 4. Proposed implementation
As planned. Shared file touched additively: `configs/requirements/traceability.json` (the `s06_tests`
block and S06 ids on existing requirement rows). No migration was added; the `resource_leases` table from
`migrations/0001_initial.sql` is used as-is.

## 5. Actual results

### Change summary — new code, written in this round

| Area | Files | Lines |
|---|---|---|
| Domain | `domain/resources.py` | 214 |
| Memory engine | `scheduler.py` (338), `kv_cache.py` (106), `supervisor.py` (101), `__init__.py` (7) | 552 |
| Tests | `tests/performance/test_s06_scheduler.py` | 476 |

### Commands actually executed
From `evidence/S06/commands.json` (Linux 6.8.0-138-generic, CPython 3.12.3, SQLite 3.45.1, **no GPU**,
`network_mode: offline`):

| Command | Exit |
|---|---|
| `python3 -m unittest tests.performance.test_s06_scheduler` | 0 |
| `python3 -m unittest discover -s tests -t .` | 0 (was 1 before F-1 was resolved; see section 6) |

### Tests passed / failed / skipped
**39 tests, 39 passed, 0 failed, 0 skipped.**

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S06-T01 | PASS | 6 | **resource contracts** typed; overcommit unrepresentable |
| S06-T02 | PASS | 9 | **no overcommit in fixtures**, including under concurrency |
| S06-T03 | PASS | 8 | exclusive GPU for training; stale leases; OOM recovery |
| S06-T04 | PASS | 8 | **no cross-weight KV reuse**; cold/warm; adapter isolation |
| S06-T05 | PASS | 7 | worker teardown; **GPU validation explicitly blocked** |
| S06-T06 | PASS | 1 | traceability |

Reviewer-named cases from the spec, and where each is covered:

| Spec case | Test |
|---|---|
| fake device admission / overcommit | `test_admission_respects_headroom`, `test_concurrent_admissions_cannot_both_fit` |
| OOM | `test_oom_releases_and_informs_the_next_estimate` |
| stale lease | `test_expired_lease_is_reclaimed_and_frees_capacity`, `test_a_stale_holder_cannot_heartbeat` |
| child exit | `test_a_crashing_worker_reports_its_exit_code`, `test_teardown_releases_the_lease` |
| unsupported backend | `test_missing_device_class_is_explained` (`no_device: host has no gpu device`) |
| distinct adapter prefix isolation | `test_two_adapters_on_one_base_do_not_share_a_prefix` |
| cache cold/warm behaviour | `test_cold_then_warm` |
| compare measured vs estimated peaks | `test_oom_releases_and_informs_the_next_estimate` (measured peak overrides the estimate) |
| GPU tests only where available | none run; `test_gpu_validation_is_blocked_without_a_device` asserts the blocked status |

The hanging-worker test is not a mock: the child spawns a grandchild, records the process-group id, and
the test asserts with `killpg(pgid, 0)` that **no process survives in the group** after `supervise`
returns.

### Measured metrics vs targets
| Metric | Target | Measured |
|---|---|---|
| Device committed beyond usable capacity, any test | 0 bytes | **0** |
| Concurrent admissions for >½ capacity that succeeded | 1 of 2 | **1 of 2** |
| Admissions granted with an unknown estimate | 0 | **0** |
| KV key variants that reuse another's entry | 0 of 6 | **0 of 6** |
| Processes surviving a worker-group teardown | 0 | **0** |
| GPU profiles reported as validated | 0 | **0** (`blocked_no_device`) |
| Peak VRAM / TTFT / tokens-per-second measured | n/a on this host | **none produced** |

## 6. Review findings and fixes
**F-22 · MEDIUM (fixed in this round) · per-device refusal reasons leaked into the decision.** My first
implementation appended a reason for every device it skipped while searching, then refused the request if
*any* reason existed. With two GPUs, one exclusively held by training, an inference request that gpu1
could serve was refused with `gpu_exclusively_held: gpu0`. Found by
`test_a_second_gpu_is_still_available`. Fixed by collecting per-candidate reasons separately and
surfacing them only when no device of that kind fits
(`infrastructure/memory/scheduler.py`, `admit`). Re-ran the suite: 39/39.

**F-23 · HIGH (open, by design) · the scheduler is an accountant, not an enforcer.** It tracks what
workers declare they will use; nothing stops a worker exceeding its lease and OOMing the device. Real
enforcement needs cgroups, `CUDA_VISIBLE_DEVICES` partitioning or per-process device limits, none of
which is implemented. A reviewer must not read "no overcommit in fixtures" as "no OOM in production".
This is the single most important limit of this stage.

**F-24 · MEDIUM · no GPU path has ever been executed.** Exclusive leases, VRAM accounting and the KV
cache are verified against fixture devices only. `worker-packages/inference/` — the actual vLLM paged-KV
integration named in this stage's scope — **does not exist**; this round implements the core-side
contracts it would plug into, not the integration. The stage's gate asks for a memory report with peak
VRAM, TTFT and tokens/s; none of those can be produced here, so the honest status is blocked on hardware
(D-02).

**F-25 · LOW · two defective test expectations were mine.** I asserted against `usable_bytes` where the
admission limit for a single request is `per_request_cap` (usable × `max_device_fraction`). Corrected in
the tests, and the distinction is now asserted explicitly. No product code changed for this.

**F-1 (from S03) is RESOLVED.** The preserved-source tree was relocated from `src/llm_optimizer/vendor/` to `vendor/` at the repository root on 2026-12-22 with the owner's approval, after the parallel clone stopped. `llm_optimizer.vendor` is no longer importable and the repository-wide suite is green (352 tests, exit 0).

## 7. Gate decision
**BLOCKED — pending independent review, and blocked on hardware.**
`evidence/S06/gate.json` is intentionally absent.

Against this stage's gate ("Memory report: peak VRAM/host RSS, TTFT, tokens/s, I/O, cold/warm results; no
universal speedup claim") and its mandatory coverage ("Resource contracts, no overcommit in fixtures, no
cross-weight KV reuse, documented GPU validation or explicit blocked status"):
- Resource contracts, no-overcommit-in-fixtures and no-cross-weight-KV-reuse all pass, and GPU validation
  is reported with an explicit blocked status rather than a claim — all four mandatory items are met in
  the form the spec allows on a host without a GPU.
- **The memory report the gate asks for cannot be produced**: peak VRAM, TTFT, tokens/s and I/O need a
  GPU and a real inference worker, neither of which exists here. A test asserts the usage report contains
  no such figure, so the absence cannot be mistaken for a measurement.
- No speedup is claimed anywhere.
- Not satisfied: F-23 (accounting is not enforcement), F-24 (`worker-packages/inference/` missing), the
  change is uncommitted, and the repository-wide suite is red from F-1.
