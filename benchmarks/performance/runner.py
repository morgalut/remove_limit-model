#!/usr/bin/env python3
"""S13 benchmark runner. Offline, CPU-only, stdlib-only.

    python3 benchmarks/performance/runner.py --out <dir> [--repetitions N] [--quick]

Writes ``<dir>/report.json`` plus one append-only raw trace per scenario under ``<dir>/raw/``, then
validates the report against ``schemas/performance_report.json`` and audits it for the failure modes
S13 is most tempted by (an unmeasured figure that looks measured, a comparison without a scope, a
hidden regression, a universal speedup claim). It exits non-zero if either check fails.

What this host can actually measure, and what it cannot, is decided by probing - never assumed. On a
host with no GPU every accelerator figure is written as ``null`` with a blocked reason. See
``docs/performance/README.md`` for the reproduction instructions and the full measurable/blocked
split.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.infrastructure.benchmarks import (  # noqa: E402
    MIN_SAMPLES_FOR_COMPARISON,
    RELATIVE_NOISE_FLOOR,
    Arm,
    CacheBench,
    Fixture,
    HostProfile,
    PerformanceReport,
    blocked_quality_findings,
    compare_timings,
    integrity_violations,
    relative_bias,
    run_interleaved,
    trace_consistency_violations,
)
from llm_optimizer.infrastructure.schema_validation import load_schema, validate  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DEFAULT_REPETITIONS = 8
THRASH_ENTRIES = 6
DUPLICATE_CALLERS = 8


# --------------------------------------------------------------------------- scenarios
def timing_scenarios(report: PerformanceReport, fixture: Fixture, raw_dir: Path, *,
                     repetitions: int, work_root: Path) -> tuple[dict[str, object], float]:
    """Cold vs warm cache on one identical deterministic job, plus a self-calibrating A/A control.

    Both experiments are interleaved rather than run as blocks, so drift in CPU frequency and
    interpreter warm-up is spread across the arms instead of landing on whichever ran second.

    Returns the scenario results and the relative noise floor measured by the A/A control, which is
    then used as the significance floor for the real comparisons.
    """
    results: dict[str, object] = {}

    # --- A/A control: two arms of the identical direct workload, order alternating per repetition.
    # Whatever difference this finds is pure measurement error on this host, so it sets the floor
    # below which no later comparison is allowed to claim anything.
    control = run_interleaved(
        [Arm("direct_a", "Reference workload executed directly, no cache in the path "
                         "(arm A of an A/A control)", lambda _i: {"result": fixture.run()}),
         Arm("direct_b", "The identical workload again (arm B of an A/A control); any difference "
                         "between the arms is measurement error, not an effect",
             lambda _i: {"result": fixture.run()})],
        fixture.fixture_id, repetitions=repetitions, raw_dir=raw_dir, warmup=2,
        alternate_order=True)
    results.update(control)
    measured_floor = relative_bias(control["direct_a"], control["direct_b"]) or 0.0

    # --- Cold vs warm, paired per trial against a freshly created ledger and object store.
    # The arms cannot alternate: a cache must be filled before it can be warm.
    benches: dict[int, CacheBench] = {}

    def fresh(i: int) -> None:
        benches[i] = CacheBench(work_root / f"trial-{i}", fixture)

    pair = run_interleaved(
        [Arm("cold_cache",
             "First request for a semantic key against an empty S05 ledger: the job is executed, "
             "published to the content-addressed sink and committed under a fencing token",
             lambda i: {"source": benches[i].request("shared-ancestor")}, before=fresh),
         Arm("warm_cache",
             "Second request for the same semantic key against the same ledger: the result is "
             "served from the cache after hash verification, and the job is not executed again",
             lambda i: {"source": benches[i].request("shared-ancestor")})],
        fixture.fixture_id, repetitions=repetitions, raw_dir=raw_dir, warmup=1)
    results.update(pair)

    warm = pair["warm_cache"]
    executed_on_warm = sum(1 for s in warm.samples if s.extras.get("source") == "executed")
    report.add_cache_outcome("cold_then_warm", benches[0].outcome(
        trials=len(benches),
        warm_requests_that_executed=executed_on_warm,
        warm_requests_served_from_cache=len(warm.samples) - executed_on_warm,
        note=("counts are from trial 0's own S05 ComputeTelemetry snapshot; the warm_* figures are "
              "across all trials"),
    ))
    return results, measured_floor


def cache_scenarios(report: PerformanceReport, fixture: Fixture, work_root: Path) -> None:
    """Duplicate jobs, the no-shared-prefix negative control, and cache thrash under a quota."""
    # --- Duplicate jobs: many concurrent callers, one shared ancestor key.
    dup = CacheBench(work_root / "duplicates", fixture)
    detail = dup.duplicates("shared-ancestor", DUPLICATE_CALLERS)
    report.add_cache_outcome("duplicate_jobs_shared_ancestor", dup.outcome(**detail))

    # --- Negative control: distinct keys share no ancestor, so nothing may be reused.
    distinct = CacheBench(work_root / "no-shared-prefix", fixture)
    sources = [distinct.request(f"distinct-{i}") for i in range(DUPLICATE_CALLERS)]
    report.add_cache_outcome("no_shared_prefix", distinct.outcome(
        callers=DUPLICATE_CALLERS, sources=sorted(sources),
        note="distinct semantic keys: every job must execute, and no hit may be recorded"))

    # --- Cache thrash: a quota too small for the working set forces eviction and re-execution.
    thrash = CacheBench(work_root / "thrash", fixture)
    for i in range(THRASH_ENTRIES):
        thrash.request(f"thrash-{i}")
    filled = thrash.snapshot()["executed_jobs"]
    used = thrash.used_bytes()
    per_entry = max(1, used // max(1, THRASH_ENTRIES))
    eviction = thrash.evict_to(per_entry)  # room for about one entry
    re_sources = [thrash.request(f"thrash-{i}") for i in range(THRASH_ENTRIES)]
    after = thrash.snapshot()["executed_jobs"]
    report.add_cache_outcome("cache_thrash_under_quota", thrash.outcome(
        entries=THRASH_ENTRIES,
        executions_before_eviction=filled,
        used_bytes_before_eviction=used,
        executions_after_re_request=after,
        re_executions_caused_by_eviction=after - filled,
        re_request_sources=sorted(re_sources),
        **{f"eviction_{k}": v for k, v in eviction.items()},
    ))


# --------------------------------------------------------------------------- report assembly
def build_report(out_dir: Path, fixture: Fixture, *, repetitions: int, command: str) -> dict:
    host = HostProfile.probe(ROOT)
    report = PerformanceReport(host, command=command, notes=[
        f"Fixture {fixture.fixture_id} digest {fixture.digest()}; expected result "
        f"{fixture.expected_result} is re-verified at the start of every run.",
        f"Repetitions per timing scenario: {repetitions}. No comparison is reported below "
        f"{MIN_SAMPLES_FOR_COMPARISON} repetitions per side; below that the verdict is "
        f"'insufficient_samples' and no ratio is emitted.",
        "Host RSS is a process high-water mark (VmHWM), cumulative and not attributable to a single "
        "scenario. I/O deltas come from /proc/self/io.",
        "No network access of any kind; the runner reads only its own fixtures and writes only "
        "below --out and a temporary working directory.",
    ])
    report.add_fixture(fixture)

    verified = fixture.verify()
    report.record_measured("fixture_verification_matches_expected_result", 1, unit="boolean",
                           note=f"re-ran the fixture and obtained {verified}")

    raw_dir = out_dir / "raw"
    with tempfile.TemporaryDirectory(prefix="s13-bench-") as tmp:
        work_root = Path(tmp)
        scen, measured_floor = timing_scenarios(report, fixture, raw_dir,
                                                repetitions=repetitions, work_root=work_root)
        for res in scen.values():
            report.add_scenario(res)  # type: ignore[arg-type]
        cache_scenarios(report, fixture, work_root)

        direct_a, direct_b = scen["direct_a"], scen["direct_b"]
        cold, warm = scen["cold_cache"], scen["warm_cache"]
        floor = max(measured_floor, RELATIVE_NOISE_FLOOR)
        report.record_measured("aa_control_relative_median_difference", measured_floor,
                               unit="fraction",
                               note=("observed between two arms of an identical workload; this is "
                                     "this host's measurement error and is used as the significance "
                                     "floor for every comparison below"))
        report.record_measured("significance_relative_floor_applied", floor, unit="fraction")
        report.add_comparison(compare_timings(
            "aa_control_direct_a_vs_direct_b", direct_a, direct_b,  # type: ignore[arg-type]
            scope=report.scope_for(fixture, direct_a, direct_b),    # type: ignore[arg-type]
            relative_floor=floor))
        report.add_comparison(compare_timings(
            "cold_cache_vs_warm_cache", cold, warm,                 # type: ignore[arg-type]
            scope=report.scope_for(fixture, cold, warm),            # type: ignore[arg-type]
            relative_floor=floor))
        # The question a cache actually has to answer: is serving a hit cheaper than recomputing?
        # For a cheap job it is not - the ledger transaction and the hash verification cost more
        # than the work. This comparison is included precisely because it can come out negative.
        report.add_comparison(compare_timings(
            "direct_execution_vs_warm_cache_hit", direct_a, warm,   # type: ignore[arg-type]
            scope=report.scope_for(fixture, direct_a, warm),        # type: ignore[arg-type]
            relative_floor=floor))

    # Quality and safety cannot be evaluated here: there is no model worker and no GPU.
    for finding in blocked_quality_findings(host):
        report.add_quality(finding)

    report.record_measured("benchmark_repetitions_per_scenario", repetitions, unit="count")
    io = report.host.procfs_io_available
    report.record_measured("procfs_io_counters_available", 1 if io else 0, unit="boolean")
    return report.to_dict()


def audit(report: dict, out_dir: Path) -> list[str]:
    schema = load_schema(ROOT / "schemas", "performance_report")
    problems = [f"schema: {e}" for e in validate(report, schema)]
    problems += [f"integrity: {p}" for p in integrity_violations(report)]
    problems += [f"trace: {p}" for p in trace_consistency_violations(report, out_dir)]
    return problems


def print_summary(report: dict) -> None:
    print(f"report_id        : {report['report_id']}")
    print(f"host             : {report['host']['description']}")
    gpu = report["gpu_status"]
    print(f"gpu status       : {gpu['status']} ({gpu['owner_decision']}) - {gpu['reason']}")
    print(f"blocked metrics  : {len(report['blocked_metrics'])} recorded as null with a reason")
    print("scenarios        :")
    for s in report["scenarios"]:
        w = s["wall_seconds"]
        cv = w["coefficient_of_variation"]
        print(f"  {s['scenario_id']:<26} n={w['n']:<3} median={w['median']:.6f}s "
              f"mad={w['mad']:.6f}s cv={'n/a' if cv is None else format(cv, '.3f')}")
    print("comparisons      :")
    for c in report["comparisons"]:
        print(f"  {c['comparison_id']:<34} {c['verdict']}")
        print(f"      {c['rationale']}")
    print("cache results    :")
    for name, outcome in report["cache_results"].items():
        print(f"  {name}: executed={outcome['executed_jobs']} requested={outcome['requested_jobs']} "
              f"unique_keys={outcome['unique_semantic_keys']} hits={outcome['hits']} "
              f"evictions={outcome['evictions']}")
    print("headline findings:")
    for f in report["headline_findings"]:
        print(f"  - {f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S13 offline CPU benchmark runner")
    parser.add_argument("--out", required=True, type=Path, help="output directory for report.json and raw/")
    parser.add_argument("--repetitions", type=int, default=DEFAULT_REPETITIONS,
                        help=f"repetitions per timing scenario (default {DEFAULT_REPETITIONS})")
    parser.add_argument("--quick", action="store_true",
                        help="use the small fixture; faster, but closer to the timer noise floor")
    parser.add_argument("--fixture", type=Path, default=None, help="explicit fixture JSON path")
    args = parser.parse_args(argv)

    fixture_path = args.fixture or FIXTURES / (
        "cpu_digest_chain_quick.json" if args.quick else "cpu_digest_chain.json")
    fixture = Fixture.load(fixture_path)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    existing_traces = sorted((out_dir / "raw").glob("*.jsonl"))
    if report_path.exists() or existing_traces:
        # Both are checked: a run that crashed after writing traces but before the report would
        # otherwise fail later, inside RawTrace, with a traceback instead of this message.
        leftover = report_path.name if report_path.exists() else existing_traces[0].name
        print(f"refusing to write into {out_dir}: it already holds {leftover}. Benchmark results "
              "are immutable, use a new --out directory.", file=sys.stderr)
        return 2

    command = (f"python3 benchmarks/performance/runner.py --out {out_dir} "
               f"--repetitions {args.repetitions}" + (" --quick" if args.quick else ""))
    report = build_report(out_dir, fixture, repetitions=args.repetitions, command=command)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    problems = audit(report, out_dir)
    print_summary(report)
    print(f"\nreport written   : {report_path}")
    if problems:
        print(f"\nAUDIT FAILED ({len(problems)} problem(s)):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("audit            : schema OK, integrity OK, raw traces reproduce every summary")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
