# Stage S13 / Round 1 — Analysis

Stage: **S13 — Benchmarks, load testing and optimization review**. Prerequisites per spec: S06, S07,
S11, S12. Scope paths assigned this round: `benchmarks/performance/`,
`src/llm_optimizer/infrastructure/benchmarks/`, `docs/performance/`,
`tests/performance/test_s13_benchmarks.py`, `docs/stages/S13/`, `schemas/performance_report.json`.

## 1. Existing evidence
- Base commit `9ea28e8`; HEAD moved to `429ba6a` during the round as parallel stages landed. This
  round's change is in the working tree.
- No prerequisite gate files exist for S06, S07, S11 or S12. Delivered under ADR-009.
- Reused rather than reimplemented:
  - `infrastructure/compute/telemetry.py` — `ComputeTelemetry` supplies every hit, miss, execution,
    duplicate and eviction count in the report, and its `percentile` is the only percentile
    implementation used. No second set of cache counters was created.
  - `infrastructure/compute/{ledger,singleflight,cache_store}.py` — the cache experiments drive the
    real SQLite ledger, the real singleflight and the real content-addressed sink. Nothing is mocked.
  - `infrastructure/memory/scheduler.py` — S06's `gpu_validation_status()` already establishes the
    house pattern for reporting GPU absence as a status rather than a number; S13 extends the same
    discipline to every GPU-gated metric.
  - `domain/canonical.py` (`digest_of`, `sha256_hex`) for fixture, host-profile and trace identity;
    `domain/job.py` (`semantic_key`) so the cache experiments use real eleven-field keys.
- **This host has no GPU.** Owner decision D-02 is still open. S06 recorded the same constraint as
  findings F-23/F-24, and F-24 additionally records that `worker-packages/inference/` does not exist
  in this tree. Both remain true: `worker-packages/` contains only `training/` and a README.

## 2. Requirements and assumptions
Objective per spec: *measure actual benefits and regressions without exaggerated performance claims.*

| Requirement | Why it lands in S13 |
|---|---|
| R-03 | Memory efficiency: profile peaks |
| R-02 | Unique candidate work: duplicate jobs execute once |
| R-05 | Outcome quality: retention and safety margins |
| R-06 | Reproducibility: deterministic fixtures, pinned inputs |
| FR-05 | Evidence reports; compare against the original |
| NFR-01/02/05 | Stdlib-only core, offline, machine-readable contract |
| NFR-03/04 | Fail-closed retention thresholds; every id mapped |

Acceptance ids: **S13-T01 … S13-T10**, declared in `docs/stages/S13/test_ids.json`.

Out of scope this round: any GPU measurement (no device), any model quality or safety evaluation (no
worker, no weights), and the S07 DAG scheduler and S11 optimizer benchmarks (see F-33).

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-02 (open from S00) | No GPU, so peak VRAM / TTFT / tokens/s cannot be measured. | Recorded as `null` with a blocked reason. Never estimated. The gate cannot be met on this host. |
| D-28 (new) | What is the minimum acceptable sample size and significance rule for a reported comparison? | 5 repetitions per side minimum; medians must differ by more than the summed MAD and a calibrated relative floor. Conservative; relaxing it is visible in a diff. |
| D-29 (new) | Is a CPU-bound SHA-256 chain an acceptable proxy fixture for benchmarking the cache? | Used, and labelled a proxy everywhere. It establishes nothing about training or inference work. |

## 3. Technical analysis

### The failure mode this stage exists to prevent
A benchmark stage on a host that cannot run the workload has exactly one way to fail: produce
figures anyway. The three shapes that takes are a zero that reads as a measurement, a scoped result
that reads as a general one, and a regression that quietly does not get written down. Each is
answered structurally rather than by review discipline.

1. **Blocked is not zero.** Every figure is a `Metric` that is either measured-with-a-value or
   blocked-with-a-reason; `__post_init__` makes a half-populated record unconstructable. On top of
   that, `Metric.measured()` consults the host probe and *refuses* to populate any name in
   `GPU_REQUIRED_METRICS` or `MODEL_REQUIRED_METRICS` while the hardware is absent — including with
   the value `0`. On this host peak VRAM is not merely unpopulated, it is unpopulatable. A separate
   check rejects a hardware-gated metric that is simply *missing*: silence is not a status.
2. **No comparison without a scope.** `Comparison` cannot be constructed without a `ClaimScope`
   naming the fixture, its digest, the host-profile digest and both sample sizes, and every scope
   serialises `generalisable: false`. There is no code path that emits a bare ratio.
3. **No comparison below a minimum n.** Under five repetitions per side the verdict is
   `insufficient_samples` and the ratio is `None`, regardless of effect size. A tenfold difference
   at n=2 still reports nothing.
4. **A regression is a verdict, not an omission.** `slower` and `regression` are ordinary outcomes,
   and the integrity audit fails a report that holds one without surfacing it in
   `headline_findings`.

### Measurement, and its honest limits
`time.monotonic`, `time.process_time`, `/proc/self/io` deltas and `/proc/self/status` `VmHWM` are
the whole toolkit. The RSS figure is a **process** high-water mark: cumulative, monotonically
non-decreasing, and therefore not attributable to one scenario. It is reported with that caveat
attached to the number rather than buried in prose.

GPU presence is decided by stat'ing five device paths and recording each result, so the conclusion
is auditable and repeatable. No `nvidia-smi` subprocess, no network.

### What is genuinely measurable here
Cold versus warm cache is a real experiment on this host: the same deterministic job run twice
through the S05 singleflight, where the second call must not execute. So are duplicate jobs (one
shared ancestor, many concurrent callers), the no-shared-prefix negative control (distinct keys must
never reuse), and cache thrash (a quota that forces eviction must force re-execution). These use the
real ledger, so they test the shipped behaviour rather than a model of it.

### Raw traces as the source of truth
Every repetition is appended to a JSONL trace before any summary exists, and the report carries each
trace's SHA-256. `trace_consistency_violations` re-hashes the trace and recomputes n, mean, median
and p95 from it, comparing against the report. A reported number that cannot be reconstructed from
raw data is a defect by construction.

## 4. Planned test coverage

| ID | What it proves | Mandatory coverage it answers |
|---|---|---|
| S13-T01 | An unmeasured figure cannot be populated, including as zero; forged, zeroed and missing records are caught | untested GPU status prominent |
| S13-T02 | n and dispersion on every timing; no verdict or ratio below the minimum n | sample size review |
| S13-T03 | Every comparison is scoped; universal phrasing is rejected | no universal speedup claim |
| S13-T04 | `slower` and `no improvement` are reported, and a hidden regression is caught | evidence for savings or explicit no improvement |
| S13-T05 | Every statistic is recomputed from the retained trace; tampering is detected | raw data, result integrity |
| S13-T06 | Cold/warm through the real singleflight | cache cold/warm |
| S13-T07 | Shared ancestor executes once; distinct keys never reuse; eviction re-executes | duplicate jobs, cache thrash, no shared prefix |
| S13-T08 | Quality/safety blocked here; a supplied regression is gate-blocking | no quality/safety regression |
| S13-T09 | Schema, GPU status, reproduction instructions, offline CPU runner | acceptance: raw data + reproducibility |
| S13-T10 | Every id declared, mapped and implemented | NFR-04 |

`configs/requirements/traceability.json` is not edited by this round; the declaration goes in
`docs/stages/S13/test_ids.json` and the lead merges it, so S13-T10 is expected to fail until then.

## 5. Failure cases considered
- A GPU metric populated with 0 → refused at construction (S13-T01).
- A blocked metric carrying a value → unconstructable (S13-T01).
- A hardware-gated metric omitted entirely → audit violation (S13-T01).
- A verdict asserted from two samples → `insufficient_samples`, no ratio (S13-T02).
- Noise reported as a speedup → the A/A control sets the floor (S13-T02, F-31).
- A comparison without a scope, or with universal phrasing → audit violation (S13-T03).
- A regression deleted from the findings → audit violation (S13-T04, S13-T08).
- A tampered or missing raw trace → digest mismatch and recomputation mismatch (S13-T05).
- A changed fixture → changed digest, and `verify()` raises (S13-T09).
- A rerun into a directory that already holds results → exit 2, nothing overwritten (S13-T09).

## 6. Estimated resources
CPU only, offline. The full runner completes in about 2 s wall; the test suite in about 7 s. No
GPU-seconds, no network, no model weights, no disk beyond a few hundred kilobytes of traces and
cache objects.

## 7. Analysis gate
**Proceed to implementation**, with the stage gate itself recorded as blocked on hardware from the
outset: the spec's S13 acceptance ("performance report with raw data and reproducibility
instructions") can be met for the CPU and cache metrics, but the metrics the spec names first —
peak VRAM, TTFT, throughput, model quality and safety — cannot be produced on this host at all, and
will be reported as blocked rather than estimated.
