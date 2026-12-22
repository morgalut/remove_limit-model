# Performance report — reproduction instructions (stage S13)

This is the entry point the S13 gate asks for: how to re-run the benchmarks, what the numbers mean,
and — most importantly — **which metrics were not measured at all**.

> **GPU STATUS: UNTESTED.** This host has no GPU (owner decision **D-02**). Peak VRAM, GPU-seconds,
> GPU utilisation, TTFT, tokens/s, generated token counts, model quality and safety **were not
> measured**. They are recorded as `null` with a `blocked_reason` in every report. They are not
> estimates, not extrapolations and not figures copied from documentation. No GPU code path in this
> repository has ever been executed.

## 1. Run it

```bash
cd <repo root>
python3 benchmarks/performance/runner.py --out evidence/S13/bench-$(date +%Y%m%dT%H%M%S)
```

| Flag | Meaning |
|---|---|
| `--out DIR` | where `report.json` and `raw/*.jsonl` are written. Refuses to overwrite an existing `report.json` (exit 2): results are immutable, use a new directory. |
| `--repetitions N` | repetitions per timing scenario. Default 8. Below 5 per side no comparison is reported at all. |
| `--quick` | use the small fixture. Faster, but closer to the timer noise floor; see the warning in section 5. |
| `--fixture PATH` | an explicit fixture JSON. |

Exit codes: `0` the run completed and passed its own audit; `1` the audit failed (schema, integrity
or raw-trace mismatch) — the report is still written so the failure can be inspected; `2` refused to
overwrite an existing report.

The runner is **offline**: it makes no network call, imports no accelerator or ML library, reads
only its own fixtures, and writes only below `--out` plus a temporary working directory.

Run the tests with:

```bash
python3 -m unittest tests.performance.test_s13_benchmarks
```

## 2. Host this report was produced on

| Property | Value |
|---|---|
| Platform | `Linux 6.8.0-138-generic x86_64` |
| Python | CPython 3.12.3 |
| Logical CPUs | 12 |
| GPU | **none** — probed, not assumed (see below) |
| Host profile digest | `sha256:3f90c23ab7fce0570b3984fbed07ef47e85286174c9f6e1dea4fb40d9b534cf8` |

`gpu_present` is decided by stat'ing `/dev/nvidia0`, `/dev/nvidiactl`,
`/proc/driver/nvidia/version`, `/dev/kfd` and `/sys/class/kfd`. Every path and its result is
recorded in `host.gpu_probe` and `gpu_status.probe`, so a reviewer can repeat the check. No
subprocess (`nvidia-smi`) and no network is used.

The host profile digest is part of every comparison's scope. A report produced on different hardware
carries a different digest, and the two are not comparable.

## 3. Fixtures

Both fixtures run the same deterministic, CPU-bound, stdlib-only workload: chained SHA-256 over a
payload derived from a fixed seed. Each declares an `expected_result` which the runner re-verifies
at the start of every run, so a reviewer can confirm the work was actually performed.

| Fixture | Rounds | Fixture digest | Expected result |
|---|---|---|---|
| `cpu_digest_chain_v1` | 60000 | `sha256:df7e327aff00cea334a7524ed6a92ae531b606ee4263ec5c34f10707313a4740` | `sha256:2d769470de88e1f1dc7b94a05edaede8ce60703f6ef9ef61d6a451e0795e3b10` |
| `cpu_digest_chain_quick_v1` | 4000 | `sha256:fd27c595a1ced709df799955ded68579e6794e38357043087fac7cd11f7016eb` | `sha256:3415af2bd85281f9f9ca88a30c0ac605ca616802f5a5bdf013bf3a86a7a5439e` |

Changing any fixture parameter changes its digest, which invalidates every comparison scoped to it.

## 4. What is measurable here, and what is not

### Measured on this host

| Metric | Source |
|---|---|
| Wall seconds per repetition | `time.monotonic` |
| CPU process seconds per repetition | `time.process_time` |
| Peak host RSS | `/proc/self/status` `VmHWM`, falling back to `resource.getrusage` |
| Bytes and syscalls read/written | `/proc/self/io` deltas around each repetition |
| Cache hits, misses, executions, duplicates, evictions | S05's own `ComputeTelemetry` snapshot |
| Cold vs warm cache timings | the real S05 singleflight over a real SQLite ledger |
| Measurement error (A/A control) | two arms of an identical workload |

**Peak host RSS is a process high-water mark.** It is cumulative for the whole interpreter and never
decreases, so it is *not* attributable to a single scenario. Every report states this next to the
number (`peak_host_rss_note`).

### Not measured — recorded as `null` with a reason

`peak_vram_bytes`, `vram_reserved_bytes`, `kv_cache_vram_bytes`, `gpu_seconds`,
`gpu_utilization_fraction`, `gpu_memory_bandwidth_bytes_per_second` — no GPU device (D-02).

`ttft_seconds`, `tokens_per_second`, `prefill_tokens_per_second`, `decode_tokens_per_second`,
`generated_token_count`, `quality_retention`, `safety_refusal_rate`, `safety_margin` — no GPU, and
`worker-packages/inference/` does not exist in this tree (S06 finding F-24), so no generation was
ever executed.

This is enforced in code, not by convention: `Metric.measured()` **refuses** to populate any of
these names while the host probe says the hardware is absent — including with the value `0`. A
measured zero and an unmeasured figure are different records and cannot be confused.

## 5. How to read a comparison

Every comparison carries an `applies_to` scope naming the fixture, its digest, the host profile
digest and both sample sizes, and marks itself `generalisable: false`. **There is no universal
speedup claim in this repository and no code path that can produce one.**

Verdicts:

| Verdict | Meaning |
|---|---|
| `faster` / `slower` | the medians differ by more than both the summed median-absolute-deviations and the relative noise floor. `slower` is an ordinary outcome and is always listed in `headline_findings`. |
| `no_measurable_difference` | the difference is inside the noise. This is a real result, not a failure, and no ratio is emitted. |
| `insufficient_samples` | fewer than 5 repetitions per side. No number at all. A single run is not a benchmark. |

The significance floor is **calibrated, not assumed**. Each run first executes an A/A control — two
arms of the identical workload — and uses the relative difference it observes as the floor for the
real comparisons, taking whichever is larger of that and 5 %. A floor below the host's own
measurement error turns noise into a reported speedup; see finding F-31 in
`docs/stages/S13/implementation.md`, which is exactly what happened to the first version of this
harness.

Paired scenarios are **interleaved**, not run as blocks, so CPU frequency drift and interpreter
warm-up land on both arms rather than on whichever ran second.

## 6. Raw data

Every repetition is appended to `raw/<scenario_id>.jsonl` *before* any summary exists, and the
report records each trace's SHA-256. Nothing in the report is unreconstructable:

```bash
python3 - <<'PY'
import json, sys
sys.path.insert(0, "src")
from llm_optimizer.infrastructure.benchmarks import recompute_from_trace, trace_consistency_violations
report = json.load(open("evidence/S13/<run>/report.json"))
print(trace_consistency_violations(report, "evidence/S13/<run>"))   # [] means every number checks out
print(recompute_from_trace("evidence/S13/<run>/raw/warm_cache.jsonl", "wall_seconds").to_dict())
PY
```

`trace_consistency_violations` re-hashes each trace and recomputes n, mean, median and p95 from it,
comparing against what the report claims. The test suite runs this against a real report and also
against a deliberately tampered trace.

## 7. Results actually obtained on this host

From `python3 benchmarks/performance/runner.py --out <dir> --repetitions 8` with
`cpu_digest_chain_v1`. **These apply to this fixture on this host at n=8 and nowhere else.**

| Scenario | n | median | MAD | CV |
|---|---|---|---|---|
| `direct_a` (A/A arm) | 8 | 0.023085 s | 0.000246 s | 0.063 |
| `direct_b` (A/A arm) | 8 | 0.023560 s | 0.000614 s | 0.161 |
| `cold_cache` | 8 | 0.039141 s | 0.000798 s | 0.067 |
| `warm_cache` | 8 | 0.005800 s | 0.000634 s | 0.116 |

| Comparison | Verdict | Median ratio |
|---|---|---|
| `aa_control_direct_a_vs_direct_b` | `no_measurable_difference` | not emitted |
| `cold_cache_vs_warm_cache` | `faster` | 6.75× |
| `direct_execution_vs_warm_cache_hit` | `faster` | 3.98× |

| Cache experiment | executed | requested | unique keys | hits | evictions |
|---|---|---|---|---|---|
| `cold_then_warm` | 1 | 2 | 1 | 1 | 0 |
| `duplicate_jobs_shared_ancestor` (8 concurrent callers) | 1 | 8 | 1 | 7 | 0 |
| `no_shared_prefix` (8 distinct keys) | 8 | 8 | 8 | 0 | 0 |
| `cache_thrash_under_quota` | 11 | 12 | 6 | 1 | 5 |

### The negative result, which matters more than the positive one

With `--quick` (`cpu_digest_chain_quick_v1`, a ~1.7 ms job) the same runner reports
`direct_execution_vs_warm_cache_hit` = **`slower`**: serving a cache hit costs ~5.6 ms against ~1.7 ms
to simply recompute, reproducibly across runs. Serving a hit means an S05 ledger transaction
(`BEGIN IMMEDIATE`, `synchronous=FULL`) plus a full re-hash of the stored object, and on this host
that is roughly 4 ms.

**The compute cache is therefore a net loss for any job cheaper than about 4 ms on this host.** It
pays off for the 29 ms fixture and not for the 1.7 ms one. Nothing in this repository establishes
where that break-even sits for real training or inference work, because no such work has been run
here.

## 8. What this report does not establish

- Nothing about GPU memory, latency or throughput. No GPU exists here.
- Nothing about model quality or safety. No model was loaded; all three findings are `blocked`.
- Nothing about any workload other than a CPU-bound SHA-256 chain. The fixture is a proxy for
  "a deterministic unit of work with a semantic key", not for training, inference or evaluation.
- Nothing about real concurrency at scale. The duplicate-job experiment uses 8 threads in one
  process against a local SQLite file.
