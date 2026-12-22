# Stage S13 / Round 1 — Implementation

Stage: **S13 — Benchmarks, load testing and optimization review**. Role: implementation.

## 1. Existing evidence
- Base commit `9ea28e8`; HEAD `429ba6a` by the end of the round (parallel stages landed meanwhile).
  This round's change is in the working tree and uncommitted.
- No prerequisite gate files for S06, S07, S11 or S12. Delivered under ADR-009.
- **No GPU exists on this host and none was simulated as working.** The host probe stats five device
  paths (`/dev/nvidia0`, `/dev/nvidiactl`, `/proc/driver/nvidia/version`, `/dev/kfd`,
  `/sys/class/kfd`) and records each result in the report. All five are absent.
- `worker-packages/inference/` still does not exist (S06 finding F-24 remains open), so no
  generation, latency or throughput figure exists anywhere in this stage.

## 2. Requirements and assumptions
Implements R-03, R-02, R-05, R-06, FR-05 and NFR-01/02/03/04/05 for benchmarking, under acceptance
ids S13-T01 … S13-T10. Owner decisions D-02 remains open; D-28 and D-29 are raised new in
`analysis.md`.

### Conflict with AGENTS.md, recorded as required
AGENTS.md section "Stage deliverables" requires `evidence/SXX/{commands,tests}.json`, and the spec's
S13 scope paths include `evidence/S13/`. **The scope paths assigned to this round do not include
`evidence/S13/`**, and the instruction was to touch nothing else. I therefore wrote no evidence
files, and the commands and exit codes that would populate them are in section 5 of this report
verbatim.

This resolved itself during the round: the lead's tooling generated `evidence/S13/commands.json`,
`evidence/S13/tests.json` and `evidence/S13/unittest-verbose.log` from an actual run of this stage's
suite. I did not write, edit or supply those files, and a reviewer should treat them as the lead's
evidence rather than mine. Their figures (75 tests, exit 0, 7.5 s) agree with what I observed and
recorded independently in section 5. Note that their repository-wide line records a later snapshot
than mine — parallel stages were landing throughout — so the two repo-wide counts differ legitimately
and neither supersedes the other.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing decisions are: a metric is either measured-with-a-
value or blocked-with-a-reason and nothing else; `Metric.measured()` refuses hardware-gated names
while the probe says the hardware is absent; a comparison cannot exist without a `ClaimScope`; no
verdict below five repetitions per side; and every reported statistic is recomputable from a
retained raw trace.

## 4. Proposed implementation
As planned, with one design change forced by the harness's own A/A control mid-round: paired
scenarios are now interleaved rather than run as blocks, and the significance floor is calibrated
from the control instead of being a constant. See F-31.

No shared file was touched. `configs/requirements/traceability.json` was deliberately **not** edited
(the lead merges it); `docs/stages/S13/test_ids.json` carries the declaration instead. No migration,
no CLI command, no change to `domain/` or `ports/`.

## 5. Actual results

### Change summary — new code, written in this round

| Area | Files | Lines |
|---|---|---|
| Measurement primitives | `infrastructure/benchmarks/metrics.py` | 426 |
| Harness | `infrastructure/benchmarks/harness.py` (918), `__init__.py` (58) | 976 |
| Runner and fixtures | `benchmarks/performance/runner.py` (287), 2 fixture JSON files | 287 + 18 |
| Contract | `schemas/performance_report.json` | 666 |
| Tests | `tests/performance/test_s13_benchmarks.py` | 886 |
| Docs | `docs/performance/README.md` (191), `docs/stages/S13/` | 191 + 27 |

### Commands actually executed
Linux 6.8.0-138-generic, CPython 3.12.3, 12 logical CPUs, **no GPU**, `network_mode: offline`.

| Command | Exit |
|---|---|
| `python3 benchmarks/performance/runner.py --out /tmp/s13out --quick --repetitions 6` | 0 |
| `python3 benchmarks/performance/runner.py --out /tmp/s13full --repetitions 8` | 0 |
| `python3 benchmarks/performance/runner.py --out /tmp/s13v2 --repetitions 8` | 0 |
| `python3 benchmarks/performance/runner.py --out /tmp/s13r{1..5} --repetitions 8` (5 runs, stability) | 0 (×5) |
| `python3 benchmarks/performance/runner.py --out /tmp/s13q{1..3} --quick --repetitions 8` (3 runs) | 0 (×3) |
| `python3 benchmarks/performance/runner.py --out /tmp/s13final --repetitions 8` | 0 |
| `python3 benchmarks/performance/runner.py --out /tmp/s13x --quick --repetitions 5` (pre-populated dir) | 2 (refused, as designed) |
| `python3 -m unittest tests.performance.test_s13_benchmarks` (before the traceability merge) | 1 (one expected pre-merge failure) |
| `python3 -m unittest tests.performance.test_s13_benchmarks` (after it) | 0 |
| `python3 -m unittest discover -s tests -t .` (before the merge) | 1 (four pre-merge traceability failures across S09/S11/S13/S14) |
| `python3 -m unittest discover -s tests -t .` (after it) | 0 |

### Tests passed / failed / skipped
`python3 -m unittest tests.performance.test_s13_benchmarks` — **75 tests, 75 passed, 0 failed, 0
skipped.**

This needs one note, because it was not true for most of the round. `S13_T10_Traceability.
test_s13_ids_declared_mapped_implemented` asserts that `configs/requirements/traceability.json`
contains a merged `s13_tests` block. This round did not edit that file — the lead merges it — so the
test failed by design, and the suite stood at **74 passed, 1 failed**. The lead's central
traceability merger (commit `429ba6a`) picked up `docs/stages/S13/test_ids.json` while this round
was still running, and the id block and all eleven requirement mappings were merged **verbatim**
(verified by diffing the merged block against the declaration). The test passes as a result, and no
code or declaration was changed to make it pass.

Repository-wide: `python3 -m unittest discover -s tests -t .` — **728 tests, 728 passed, 0 failed.**
Before the merge it stood at 703 tests with 4 failures, all of them the same pre-merge traceability
pattern in S09, S11, S13 and S14. S13 introduced no regression in any other stage's suite.

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S13-T01 | PASS | 13 | **untested GPU status prominent**; no unmeasured field populated |
| S13-T02 | PASS | 9 | sample size and dispersion review |
| S13-T03 | PASS | 7 | **no universal speedup claim** |
| S13-T04 | PASS | 6 | **evidence for savings or explicit no improvement** |
| S13-T05 | PASS | 6 | result integrity, raw data retained |
| S13-T06 | PASS | 7 | cache cold/warm |
| S13-T07 | PASS | 6 | duplicate jobs, cache thrash, **no shared prefix** |
| S13-T08 | PASS | 9 | **no quality/safety regression** |
| S13-T09 | PASS | 10 | acceptance: schema, reproducibility, offline CPU runner |
| S13-T10 | PASS | 2 | NFR-04 traceability |

Reviewer-named cases from the spec, and where each is covered:

| Spec review task | Where |
|---|---|
| audit result integrity | `test_the_summary_is_recomputed_from_the_trace_alone`, `test_a_tampered_trace_is_detected_by_its_digest`, `test_the_runner_executes_end_to_end_and_passes_its_own_audit` |
| rerun a representative fixture | `test_the_fixtures_are_deterministic_and_verify_against_their_recorded_result`; both fixtures carry an `expected_result` the runner re-verifies every run |
| available hardware profiles | `test_this_host_really_has_no_gpu_and_no_inference_worker`; the probe is recorded, so the profile is auditable |
| test cache thrash | `test_eviction_under_a_quota_forces_re_execution`, `test_thrash_is_measured_against_the_real_ledger_and_object_store` |
| test no shared prefix | `test_distinct_keys_share_nothing_the_no_shared_prefix_control`, `test_distinct_labels_really_produce_distinct_semantic_keys` |
| review sample size | S13-T02 (9 tests), including a tenfold difference withheld at n=2 |
| review negative findings | S13-T04, and the measured regression in `--quick` runs |
| review missing data | S13-T01, in particular "silence is not a status" |
| review resource constraints | section 6 findings F-33/F-34 and `docs/performance/README.md` section 8 |

### Measured metrics vs targets

| Metric | Target | Measured |
|---|---|---|
| Hardware-gated metrics populated on this host | 0 of 14 | **0 of 14** (all `null` with a reason) |
| GPU profiles reported as validated | 0 | **0** (`blocked_no_device`, D-02) |
| Peak VRAM / GPU-seconds / TTFT / tokens-per-second measured | n/a on this host | **none produced** |
| Model quality / safety findings measured | n/a on this host | **0 of 3** (`blocked`) |
| Comparisons emitted without a scope | 0 | **0** |
| Comparisons emitted below n=5 per side | 0 | **0** |
| Reported statistics not reconstructable from a raw trace | 0 | **0** |
| A/A control verdict over 5 consecutive runs | `no_measurable_difference` | **5 of 5** |
| A/A control observed relative error | below the 5 % floor | **0.13 % – 1.38 %** |

### What was actually measured
`python3 benchmarks/performance/runner.py --out /tmp/s13final --repetitions 8`, fixture
`cpu_digest_chain_v1` (`sha256:df7e327a…`), host `sha256:3f90c23a…`. **These figures apply to this
fixture on this host at n=8 and to nothing else.**

| Scenario | n | median | MAD | CV | peak process RSS | write bytes |
|---|---|---|---|---|---|---|
| `direct_a` (A/A arm) | 8 | 0.023708 s | 0.000308 s | 0.031 | 24 170 496 | 0 |
| `direct_b` (A/A arm) | 8 | 0.023601 s | 0.000153 s | 0.013 | 24 170 496 | 0 |
| `cold_cache` | 8 | 0.049182 s | 0.002507 s | 0.135 | 25 034 752 | 1 146 880 |
| `warm_cache` | 8 | 0.007259 s | 0.000946 s | 0.222 | 25 038 848 | 524 288 |

RSS is a process high-water mark, cumulative across the whole run; it is not attributable to a
scenario and is labelled as such in the report.

| Comparison | Verdict | Median ratio |
|---|---|---|
| `aa_control_direct_a_vs_direct_b` | `no_measurable_difference` | not emitted |
| `cold_cache_vs_warm_cache` | `faster` | 6.77× |
| `direct_execution_vs_warm_cache_hit` | `faster` | 3.27× |

Calibration from this run: A/A relative error 0.454 %, significance floor applied 5.0 %.

| Cache experiment | executed | requested | unique keys | hits | evictions |
|---|---|---|---|---|---|
| `cold_then_warm` | 1 | 2 | 1 | 1 | 0 |
| `duplicate_jobs_shared_ancestor` (8 concurrent callers) | 1 | 8 | 1 | 7 | 0 |
| `no_shared_prefix` (8 distinct keys) | 8 | 8 | 8 | 0 | 0 |
| `cache_thrash_under_quota` (6 entries, quota for ~1) | 11 | 12 | 6 | 1 | 5 |

All counts are from S05's own `ComputeTelemetry` snapshot over the real SQLite ledger; a test asserts
the report's figures equal the snapshot's, so there is one source of truth.

## 6. Review findings and fixes

**F-31 · HIGH (fixed in this round) · the first version of this harness reported noise as a 6.3 %
speedup, and its own A/A control caught it.** The original design ran paired scenarios as blocks —
all of arm A, then all of arm B. That confounds the condition with elapsed time: CPU frequency
scaling and interpreter warm-up drift during a run and the benefit lands on whichever arm ran
second. The A/A control, two arms of a *bit-for-bit identical* workload, came out
`faster`: medians 0.023964 s vs 0.022450 s, a 6.3 % difference, which the significance rule then
reported as a real improvement with a ratio. Had the A/A control not been in the design, the
cold/warm numbers would have carried that same bias silently.

Two fixes, both in `infrastructure/benchmarks/harness.py`:
1. `run_interleaved` runs paired arms round-robin, and for independent arms alternates which goes
   first on odd repetitions (`alternate_order`). It is deliberately *not* alternated for cold/warm,
   where one arm must precede the other by construction.
2. `compare_timings` takes a `relative_floor`, and the runner sets it from `relative_bias` measured
   by the A/A control rather than trusting the 5 % constant. A floor below the host's own
   measurement error turns noise into a reported speedup.

After the fix the A/A control reported `no_measurable_difference` on 5 of 5 consecutive runs, with
observed error 0.13 %–1.38 % against a 5 % floor. `test_a_block_design_bias_would_be_visible_as_an_
aa_control_failure` asserts the control can still fail, so the guard is not vacuous.

**F-32 · MEDIUM (open, measured) · the compute cache is a net loss for cheap jobs on this host.**
With `--quick` (a ~1.7 ms job) `direct_execution_vs_warm_cache_hit` reports **`slower`**,
reproducibly: ~5.6 ms to serve a verified hit against ~1.7 ms to recompute, 3 of 3 runs. Serving a
hit costs an S05 ledger transaction (`BEGIN IMMEDIATE`, `synchronous=FULL`) plus a full re-hash of
the stored object — roughly 4 ms here. The break-even is therefore around 4 ms of work per job on
this host; the 29 ms fixture is comfortably above it and the 1.7 ms fixture comfortably below.
This is a real negative finding about shipped S05 behaviour, not about the benchmark. It is
reported, not worked around, and nothing here establishes where that break-even sits for real
training or inference work.

**F-33 · HIGH (open, scope gap) · the stage's headline comparison was not run.** The spec's S13
analysis prompt asks to preregister "baseline sequential scheduler vs new DAG/cache". This round
benchmarked **only the S05 compute cache**. The S07 DAG scheduler, the S11 optimizer and the S12
CLI — three of this stage's four named prerequisites — were not benchmarked at all, and no
sequential baseline exists to compare the DAG against. A reviewer must not read "cold/warm cache
measured" as "the optimizer was benchmarked". This is the largest gap in the stage.

**F-34 · MEDIUM (open, by design) · host RSS cannot be attributed to a scenario.** `VmHWM` is a
process high-water mark: cumulative, monotonically non-decreasing, and shared by every scenario in
the run. The report therefore cannot say what any one scenario cost in memory, only what the process
peaked at. Per-scenario memory accounting needs a subprocess per scenario, which this round did not
implement. The spec's R-03 "profile peaks" is consequently only partially answered on the host side
and not at all on the device side.

**F-35 · MEDIUM (open) · the integrity audit ships in the same module as the code it audits.**
`integrity_violations` and `trace_consistency_violations` live in `harness.py` and are written by the
same author as the report builder. A clean-room reimplementation would catch a shared blind spot;
this cannot. The reviewer should re-derive at least one scenario's statistics from the raw JSONL by
hand rather than trusting `trace_consistency_violations`.

**F-36 · MEDIUM (open) · the significance rule is a heuristic, not a statistical test.** "Medians
differ by more than the summed MAD and a relative floor" has no stated false-positive rate, and at
n=8 it cannot have a meaningful one. It was chosen because it is explainable without SciPy (which
the core may not import) and because it is conservative. It should not be described as significance
testing, and no confidence interval is reported anywhere.

**F-37 · LOW (fixed in this round) · a crashed run left a directory that could not be re-entered
cleanly.** The overwrite guard originally checked only for `report.json`. A run that died after
writing raw traces but before the report would hit `RawTrace`'s own immutability check later and
exit with a traceback instead of the intended message. `main()` now also refuses when `raw/*.jsonl`
exists and exits 2 with an explanation. Verified by running against a pre-populated directory.

**F-38 · LOW (fixed in this round) · my own offline test was wrong.** The first version of
`test_the_runner_opens_no_network_api` substring-matched module names against the whole source text
and failed on `warm_requests_served_from_cache` (matching `requests.`) and on a comment that reads
"no subprocess". It now matches import statements only, and is renamed accordingly. No product code
changed for this.

**F-39 · LOW (open) · the fixture is a proxy and proves nothing about real workloads.** A chained
SHA-256 over 4 KiB is pure CPU with no allocation, no I/O and no memory pressure. It was chosen for
determinism and verifiability, not realism. Every statement in this stage is scoped to it by
construction, but a reader skimming "6.77× faster" could still over-read it. `docs/performance/
README.md` section 8 states plainly what the report does not establish.

**F-23 and F-24 (from S06) remain open and are reconfirmed here.** The scheduler is still an
accountant rather than an enforcer, and `worker-packages/inference/` still does not exist. S13 adds
no GPU coverage whatsoever.

## 7. Gate decision
**BLOCKED — pending independent review, and blocked on hardware.**
`evidence/S13/gate.json` is intentionally absent and was not written.

Against this stage's mandatory coverage ("Evidence for savings or explicit no improvement; no
quality/safety regression; untested GPU status prominent") and its gate ("Performance report with
raw data and reproducibility instructions"):

- **Evidence for savings or explicit no improvement — met, in both directions.** A measured saving
  (warm cache, 6.77× on the 29 ms fixture, scoped to that fixture and host at n=8), a measured
  *regression* (`slower` on the 1.7 ms fixture, F-32), and a measured `no_measurable_difference` (the
  A/A control) are all produced by the same runner and all reported.
- **No quality/safety regression — not demonstrable here, and reported as blocked.** No model was
  loaded, so all three quality and safety findings carry `source: blocked`, no values and
  `verdict: blocked`. The reporting path for a regression is tested with explicitly
  `source: fixture` values, which are not evidence and are labelled as not evidence.
- **Untested GPU status prominent — met.** It is the first line of `headline_findings`, a dedicated
  `gpu_status` block with the probe attached, and 14 blocked metric records. A test asserts it is
  first, and another asserts no hardware-gated metric can be populated here.
- **Raw data and reproducibility instructions — met for what was measured.** Every repetition is in
  an append-only trace with a recorded digest, every statistic is recomputable from it, and
  `docs/performance/README.md` carries the exact commands, fixture digests, host profile digest and
  the measurable/blocked split.
- **The performance report the gate asks for cannot be produced on this host.** The metrics the spec
  names first — peak VRAM, GPU-seconds, TTFT, throughput, model quality and safety — need a GPU and a
  real worker, neither of which exists here (D-02, F-24). They are `null` with reasons, never
  estimates.
- **No universal speedup is claimed anywhere**, and no code path can emit an unscoped ratio.

Not satisfied: **F-33** (the S07 DAG scheduler, the S11 optimizer and the S12 CLI were not
benchmarked at all, and no sequential baseline exists), F-34 (no per-scenario or device memory
attribution), F-35 (the audit is not independent of the code it audits), F-36 (the significance rule
is a heuristic), F-39 (the fixture is a proxy), and the change is uncommitted.
